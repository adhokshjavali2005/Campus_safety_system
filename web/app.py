import argparse
import os
import sys
import io
import time
from flask import Flask, Response, render_template, jsonify, request, send_from_directory
import cv2
from collections import deque
import smtplib
import threading
import winsound
from email.mime.text import MIMEText
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.infer import RealtimeDetector

app = Flask(__name__)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
RESULT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


DETECTOR = None
EVENTS = []
CAP = None

# Hardware Siren Configuration
SIREN_PLAYING = False

def trigger_hardware_siren():
    global SIREN_PLAYING
    if SIREN_PLAYING:
        return
    SIREN_PLAYING = True
    
    def _siren():
        # Play a loud alternating dual-tone emergency siren 3 times
        for _ in range(3):
            winsound.Beep(900, 400)
            winsound.Beep(700, 400)
        global SIREN_PLAYING
        SIREN_PLAYING = False
        
    threading.Thread(target=_siren, daemon=True).start()

# Email configuration
LAST_EMAIL_TIME = 0
EMAIL_COOLDOWN = 60 # Send at most 1 email every 60 seconds

def send_email_alert():
    global LAST_EMAIL_TIME
    current_time = time.time()
    
    # Check cooldown to prevent spamming
    if current_time - LAST_EMAIL_TIME < EMAIL_COOLDOWN:
        return
        
    LAST_EMAIL_TIME = current_time
    
    def _send():
        # --- EMAIL SETUP INSTRUCTIONS ---
        # 1. Put a sender Gmail address below.
        # 2. You MUST use a Google "App Password" here, not your normal password!
        #    (Go to Google Account -> Security -> 2-Step Verification -> App Passwords)
        sender_email = "javaliadhoksh22005@gmail.com"
        sender_password = "borhzlkcoulttkzh"
        recipient = "adhokshjavali11@gmail.com"
        
        msg = MIMEText("CRITICAL ALERT: A fall has been detected by the Smart Campus Safety camera.")
        msg['Subject'] = '🚨 FALL DETECTED: Smart Campus Safety'
        msg['From'] = sender_email
        msg['To'] = recipient

        try:
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
                server.login(sender_email, sender_password)
                server.send_message(msg)
            print("Alert email sent successfully to", recipient)
        except Exception as e:
            print(f"Failed to send alert email. Did you configure the sender email/password? Error: {e}")
            
    # Send email in background so the video feed doesn't freeze
    threading.Thread(target=_send, daemon=True).start()


def gen_frames(source=0):
    global CAP
    if CAP is not None and CAP.isOpened():
        CAP.release()
    CAP = cv2.VideoCapture(source)
    if not CAP.isOpened():
        raise RuntimeError('Could not open video source')
    
    try:
        while True:
            ret, frame = CAP.read()
            if not ret or frame is None or frame.size == 0:
                break
            
            probs, is_fall = (None, False)
            if DETECTOR:
                probs, is_fall = DETECTOR.predict_frame(frame)

            h, w = frame.shape[:2]
            if probs is not None:
                fall_p, normal_p = probs[0], probs[1]
                label_text = f'Fall: {fall_p:.2f}  Normal: {normal_p:.2f}'
                cv2.putText(frame, label_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if is_fall:
                    cv2.putText(frame, 'ALERT: FALL', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    EVENTS.append({'time': time.time(), 'event': 'fall', 'score': float(fall_p)})
                    send_email_alert()
                    trigger_hardware_siren()

            ret2, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        if CAP is not None:
            CAP.release()
            CAP = None


def safe_name(name):
    base = os.path.basename(name)
    keep = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    cleaned = "".join(c if c in keep else "_" for c in base)
    return cleaned or "upload"


def annotate_frame(frame, probs, is_fall):
    h, w = frame.shape[:2]
    if probs is None:
        return frame
    fall_p, normal_p = probs[0], probs[1]
    label_text = f"Fall: {fall_p:.2f}  Normal: {normal_p:.2f}"
    cv2.putText(frame, label_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if is_fall:
        cv2.putText(frame, "ALERT: FALL DETECTED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return frame


@app.route('/')
def index():
    return render_template('index.html', result=None)


@app.route('/video_feed')
def video_feed():
    src = request.args.get('src', 0)
    try:
        src = int(src)
    except Exception:
        pass
    return Response(gen_frames(src), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/events')
def events():
    return jsonify(EVENTS[-100:])


@app.route('/files/<path:filename>')
def files(filename):
    return send_from_directory(RESULT_DIR, filename)

@app.route('/api/status')
def api_status():
    current_time = time.time()
    recent_fall = False
    # Check if there was a fall event in the last 2 seconds
    if EVENTS and (current_time - EVENTS[-1]['time'] < 2.0):
        recent_fall = True
    return jsonify({'fall_detected': recent_fall})


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return render_template('index.html', result={'error': 'No file provided'})
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', result={'error': 'Empty filename'})

    name = safe_name(file.filename)
    upload_path = os.path.join(UPLOAD_DIR, name)
    file.save(upload_path)

    ext = os.path.splitext(name)[1].lower()
    is_image = ext in ('.jpg', '.jpeg', '.png')
    is_video = ext in ('.mp4', '.avi', '.mov', '.mkv')

    if not DETECTOR:
        return render_template('index.html', result={'error': 'Model not loaded'})

    if is_image:
        frame = cv2.imread(upload_path)
        if frame is None:
            return render_template('index.html', result={'error': 'Failed to read image'})
        if hasattr(DETECTOR, 'reset'):
            DETECTOR.reset()
        if hasattr(DETECTOR, 'predict_image'):
            probs, is_fall = DETECTOR.predict_image(frame)
        else:
            probs, is_fall = DETECTOR.predict_frame(frame)
        frame = annotate_frame(frame, probs, is_fall)
        out_name = f"result_{name}.jpg"
        out_path = os.path.join(RESULT_DIR, out_name)
        cv2.imwrite(out_path, frame)
        return render_template('index.html', result={
            'type': 'image',
            'file': out_name,
            'fall_prob': None if probs is None else float(probs[0]),
            'normal_prob': None if probs is None else float(probs[1]),
            'is_fall': bool(is_fall)
        })

    if is_video:
        cap = cv2.VideoCapture(upload_path)
        if not cap.isOpened():
            return render_template('index.html', result={'error': 'Failed to read video'})

        if hasattr(DETECTOR, 'reset'):
            DETECTOR.reset()

        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_name = f"result_{os.path.splitext(name)[0]}.mp4"
        out_path = os.path.join(RESULT_DIR, out_name)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        max_fall = 0.0
        total_frames = 0
        fall_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            probs, is_fall = DETECTOR.predict_frame(frame)
            frame = annotate_frame(frame, probs, is_fall)
            writer.write(frame)
            total_frames += 1
            if probs is not None:
                max_fall = max(max_fall, float(probs[0]))
            if is_fall:
                fall_frames += 1

        cap.release()
        writer.release()

        return render_template('index.html', result={
            'type': 'video',
            'file': out_name,
            'max_fall': float(max_fall),
            'fall_frames': int(fall_frames),
            'total_frames': int(total_frames),
            'is_fall': bool(fall_frames > 0)
        })

    return render_template('index.html', result={'error': 'Unsupported file type'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=None, help='PyTorch model (.pth)')
    parser.add_argument('--keras-model', default=None, help='Keras model (.h5)')
    parser.add_argument('--backbone', default='resnet18')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--buffer', type=int, default=8)
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--img-size', type=int, default=64)
    args = parser.parse_args()

    if args.keras_model:
        from tensorflow.keras.models import load_model

        class KerasDetector:
            def __init__(self, model_path, img_size=64, threshold=0.6, buffer_size=8, persist=3):
                self.model = load_model(model_path)
                self.img_size = img_size
                self.threshold = threshold
                self.buffer = deque(maxlen=buffer_size)
                self.persist = persist

            def predict_frame(self, frame):
                resized = cv2.resize(frame, (self.img_size, self.img_size))
                resized = resized.astype('float32') / 255.0
                input_data = resized.reshape(1, self.img_size, self.img_size, 3)
                pred = float(self.model.predict(input_data, verbose=0)[0][0])
                self.buffer.append(pred)
                mean_pred = float(sum(self.buffer) / len(self.buffer))
                count_high = sum(1 for v in self.buffer if v > self.threshold)
                is_fall = (mean_pred > self.threshold * 0.9) and (count_high >= self.persist)
                return [pred, 0.0], bool(is_fall)

        DETECTOR = KerasDetector(args.keras_model, img_size=args.img_size, threshold=args.threshold, buffer_size=args.buffer)
    else:
        DETECTOR = RealtimeDetector(model_path=args.model, backbone=args.backbone, buffer_size=args.buffer, fall_thresh=args.threshold)

    app.run(host=args.host, port=args.port, threaded=True)
