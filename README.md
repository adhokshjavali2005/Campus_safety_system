# Smart Campus Safety — Fall & Intrusion Detection

This project provides a simple end-to-end scaffold for training a multi-label frame-level classifier (fall / intrusion) and a lightweight Flask frontend to stream inference from a webcam or video file.

Quick start

1. Create a CSV dataset at `dataset/labels.csv` with columns: `image_path,fall,intrusion` where `fall` and `intrusion` are 0/1. Image paths should be relative to the CSV.
	- For UR Fall dataset, you can auto-generate a CSV with:

```bash
python src/prepare_urfall.py --download --out dataset/urfall/labels.csv
```
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Train a model (example):

```bash
python src/train.py --csv dataset/urfall/labels.csv --epochs 10 --batch-size 16 --out models/model.pth --pretrained
```

4. Run the frontend + inference (loads `models/model.pth`):

```bash
python web/app.py --model models/model.pth
```

Open http://127.0.0.1:5000 to see the video stream and live predictions.

Notes
- The training script uses a ResNet18 backbone and outputs two logits (fall, intrusion).
- `web/app.py` performs frame-level inference — for production you'd want temporal smoothing and an object detector.
