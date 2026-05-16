"""Test the new multi-signal fall detection on various images."""
import sys, os, cv2, time
sys.path.insert(0, 'src')
from infer import RealtimeDetector

det = RealtimeDetector(model_path='models/model.pth', backbone='mobilenetv2', device='cpu')

# Test on dataset images
dataset_root = r'C:\Users\javal\.cache\kagglehub\datasets\shahliza27\ur-fall-detection-dataset\versions\1\UR_fall_detection_dataset_cam0_rgb'

tests = [
    ('NORMAL adl-01-001', os.path.join(dataset_root, 'adl-01-cam0-rgb', 'adl-01-cam0-rgb-001.png')),
    ('NORMAL adl-01-050', os.path.join(dataset_root, 'adl-01-cam0-rgb', 'adl-01-cam0-rgb-050.png')),
    ('NORMAL adl-01-100', os.path.join(dataset_root, 'adl-01-cam0-rgb', 'adl-01-cam0-rgb-100.png')),
    ('FALL   fall-01-001', os.path.join(dataset_root, 'fall-01-cam0-rgb', 'fall-01-cam0-rgb-001.png')),
    ('FALL   fall-01-020', os.path.join(dataset_root, 'fall-01-cam0-rgb', 'fall-01-cam0-rgb-020.png')),
    ('FALL   fall-01-050', os.path.join(dataset_root, 'fall-01-cam0-rgb', 'fall-01-cam0-rgb-050.png')),
]

print("=" * 70)
print(f"{'Label':<20} {'Fall':>6} {'Normal':>7} {'Detected':>9} {'Time':>8}")
print("=" * 70)

for label, path in tests:
    if not os.path.exists(path):
        print(f"  {label}: FILE NOT FOUND")
        continue
    frame = cv2.imread(path)
    t0 = time.time()
    probs, is_fall = det.predict_image(frame)
    dt = time.time() - t0
    marker = "OK" if (('FALL' in label) == is_fall) else "WRONG"
    print(f"  {label:<18} {probs[0]:>6.3f} {probs[1]:>7.3f} {str(is_fall):>9} {dt*1000:>6.0f}ms {marker}")

print("\nDone!")
