"""
Fall Detection – Hybrid approach: CNN + YOLOv8 Pose Heuristics.

This detector combines two powerful methods:
1. MobileNetV2 CNN: Trained specifically on overhead camera data (UR Fall Dataset).
2. YOLOv8 Pose: Detects human skeletal joints. Extremely reliable for standard
   front/side camera angles (webcams, security cameras).

Logic:
  - If YOLO detects a person and their pose is horizontal/fallen → FALL
  - If YOLO detects a person and their pose is upright → NOT FALL (overrides CNN)
  - If YOLO detects NO person (common in overhead views) → defer to CNN
"""

import collections
import os
import sys
from typing import Deque

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    # If ultralytics isn't installed yet
    YOLO = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class RealtimeDetector:
    """Hybrid fall detector: CNN + YOLOv8 Pose."""

    def __init__(self, model_path=None, backbone='mobilenetv2', device=None,
                 buffer_size=8, fall_thresh=0.40, persist_frames=3):
        self.buffer: Deque = collections.deque(maxlen=buffer_size)
        self.fall_thresh = fall_thresh
        self.persist_frames = persist_frames

        # Motion analysis state
        self.prev_gray = None
        self.motion_buffer: Deque = collections.deque(maxlen=10)

        # Load YOLO pose model
        if YOLO is not None:
            # Will automatically download yolov8n-pose.pt if missing
            self.pose_model = YOLO('yolov8n-pose.pt')
            print("RealtimeDetector: YOLOv8-Pose model loaded")
        else:
            self.pose_model = None
            print("WARNING: ultralytics not installed. YOLO pose disabled.")

        # Load CNN model
        self.model = None
        self.device = device
        self.model_path = model_path
        self.backbone = backbone
        if model_path:
            self._load_cnn_model()

    # ── Model Loading ────────────────────────────────────────────────────

    def _load_cnn_model(self):
        try:
            import torch
            import torch.nn as nn
            from torchvision import transforms, models

            class FallDetector(nn.Module):
                def __init__(self, num_classes=2, dropout=0.3):
                    super().__init__()
                    backbone = models.mobilenet_v2(weights=None)
                    self.features = backbone.features
                    self.pool = nn.AdaptiveAvgPool2d(1)
                    self.classifier = nn.Sequential(
                        nn.Dropout(p=dropout),
                        nn.Linear(1280, num_classes),
                    )
                def forward(self, x):
                    x = self.features(x)
                    x = self.pool(x)
                    x = torch.flatten(x, 1)
                    return self.classifier(x)

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = dev
            state = torch.load(self.model_path, map_location=dev, weights_only=False)

            try:
                m = FallDetector(num_classes=2, dropout=0.3)
                m.load_state_dict(state)
                self._model_type = 'new'
            except Exception:
                try:
                    from model import get_backbone
                except ImportError:
                    from src.model import get_backbone
                m = get_backbone(self.backbone, num_outputs=2, pretrained=False)
                m.load_state_dict(state)
                self._model_type = 'old'

            m.to(dev).eval()
            self.model = m
            self.torch = torch
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            print(f"RealtimeDetector: CNN model loaded ({self._model_type})")
        except Exception as e:
            print(f"RealtimeDetector: CNN load failed: {e}")
            self.model = None

    # ── Signal 1: CNN Score ──────────────────────────────────────────────

    def _get_cnn_score(self, frame):
        """Get CNN fall probability (0-1)."""
        if self.model is None:
            return 0.0
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = self.transform(rgb).unsqueeze(0).to(self.device)
            with self.torch.no_grad():
                logits = self.model(x)
                sm = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
            if getattr(self, '_model_type', 'new') == 'new':
                return float(sm[1])  # [normal, fall]
            else:
                return float(sm[0])  # [fall, intrusion]
        except Exception:
            return 0.0

    # ── Signal 2: YOLO Pose Heuristics ───────────────────────────────────

    def _yolo_pose_check(self, frame):
        """Analyze skeleton keypoints to detect falls.
        Returns: (is_fallen, person_detected)
        """
        if self.pose_model is None:
            return False, False

        results = self.pose_model(frame, verbose=False)
        person_detected = False
        is_fallen = False

        for r in results:
            if r.keypoints is None or len(r.keypoints.data) == 0:
                continue
            if r.boxes is None or len(r.boxes.data) == 0:
                continue

            person_detected = True

            # Check each person in frame
            for i in range(len(r.keypoints.data)):
                kpts = r.keypoints.data[i]
                bbox = r.boxes.xyxy[i]
                
                x1, y1, x2, y2 = bbox
                w, h = (x2 - x1), (y2 - y1)
                
                # Pose landmarks (index 0 is nose, 5/6 shoulders, 11/12 hips)
                nose = kpts[0]
                l_sh, r_sh = kpts[5], kpts[6]
                l_hip, r_hip = kpts[11], kpts[12]

                # Get average Y position of shoulders and hips (fallback to single side if one is hidden)
                sh_y = (l_sh[1] + r_sh[1]) / 2 if (l_sh[2]>0.3 and r_sh[2]>0.3) else l_sh[1] if l_sh[2]>0.3 else r_sh[1] if r_sh[2]>0.3 else 0
                hip_y = (l_hip[1] + r_hip[1]) / 2 if (l_hip[2]>0.3 and r_hip[2]>0.3) else l_hip[1] if l_hip[2]>0.3 else r_hip[1] if r_hip[2]>0.3 else 0

                aspect = w / (h + 1e-6)

                if hip_y == 0:
                    # If we can't see the hips, the person is cropped (e.g. sitting close to a webcam).
                    # It is unreliable to guess a fall here. Assume they are upright to avoid false positives.
                    continue

                # Full body is visible
                head_hip_diff = nose[1] - hip_y
                if aspect > 1.15 or head_hip_diff > -50:
                    is_fallen = True

        return is_fallen, person_detected

    # ── Signal 3: Motion Analysis (for live video) ───────────────────────

    def _get_motion_score(self, frame):
        """Detect sudden-motion-then-stillness pattern typical of falls."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        gray = cv2.resize(gray, (160, 120))

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0

        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray

        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        motion_pct = float(np.count_nonzero(thresh)) / thresh.size
        self.motion_buffer.append(motion_pct)

        if len(self.motion_buffer) < 3:
            return 0.0

        vals = list(self.motion_buffer)
        peak = max(vals)
        recent = vals[-2:]

        burst_score = min(peak / 0.10, 1.0)
        calm_score = 1.0 - min(np.mean(recent) / 0.05, 1.0)
        motion_score = burst_score * calm_score * 0.5

        return float(min(motion_score, 1.0))

    # ── Prediction Methods ───────────────────────────────────────────────

    def predict_image(self, frame):
        """Predict a single image using CNN + YOLO Pose override."""
        cnn = self._get_cnn_score(frame)
        yolo_fall, yolo_person_detected = self._yolo_pose_check(frame)

        if yolo_person_detected:
            if yolo_fall:
                fall_prob = max(cnn, 0.85)
            else:
                fall_prob = min(cnn * 0.15, 0.25)
        else:
            # Check if it's just a giant face close to the camera (YOLO often misses these)
            face_detected = False
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
                if len(faces) > 0:
                    face_detected = True
            except Exception:
                pass
                
            if face_detected:
                # A face is clearly visible but YOLO missed the body -> sitting very close to camera
                fall_prob = min(cnn * 0.15, 0.25)
            else:
                # No person and no face detected (e.g. overhead camera distortion).
                # Trust the CNN since it was trained for this exact scenario.
                fall_prob = cnn

        normal_prob = 1.0 - fall_prob
        probs = [round(fall_prob, 4), round(normal_prob, 4)]
        is_fall = fall_prob >= self.fall_thresh

        return probs, bool(is_fall)

    def predict_frame(self, frame):
        """Predict live video frame."""
        cnn = self._get_cnn_score(frame)
        yolo_fall, yolo_person_detected = self._yolo_pose_check(frame)
        motion = self._get_motion_score(frame)

        if yolo_person_detected:
            if yolo_fall:
                fall_prob = max(cnn, 0.85)
            else:
                fall_prob = min(cnn * 0.15, 0.25)
        else:
            face_detected = False
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
                if len(faces) > 0:
                    face_detected = True
            except Exception:
                pass
                
            if face_detected:
                fall_prob = min(cnn * 0.15, 0.25)
            else:
                fall_prob = cnn

        # Boost lightly with motion analysis
        fall_prob = min(fall_prob + (0.15 * motion), 1.0)

        # Temporal smoothing
        self.buffer.append(fall_prob)
        if len(self.buffer) >= 1:
            vals = np.array(self.buffer)
            mean_recent = float(vals.mean())
            count_high = int((vals > self.fall_thresh).sum())
            is_fall = (mean_recent > self.fall_thresh * 0.9) and \
                      (count_high >= self.persist_frames)
        else:
            is_fall = False

        normal_prob = 1.0 - fall_prob
        probs = [round(fall_prob, 4), round(normal_prob, 4)]

        return probs, bool(is_fall)

    def reset(self):
        self.buffer.clear()
        self.motion_buffer.clear()
        self.prev_gray = None
