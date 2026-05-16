"""Quick diagnostic on the newly trained model."""
import os, sys, torch, cv2
import numpy as np
from PIL import Image
from torchvision import transforms

sys.path.insert(0, 'src')

# Check model structure first
print("=" * 60)
print("MODEL CHECKPOINT INSPECTION")
print("=" * 60)
state = torch.load('models/model.pth', map_location='cpu', weights_only=False)

if isinstance(state, dict):
    keys = list(state.keys())
    print(f"Type: state_dict with {len(keys)} keys")
    print(f"First 5 keys: {keys[:5]}")
    print(f"Last 3 keys:  {keys[-3:]}")

    # Check if it has the new FallDetector structure (classifier.0 = Dropout, classifier.1 = Linear)
    # vs old structure (classifier.1 = Linear directly from mobilenetv2)
    if 'classifier.0.weight' in state:
        print(f"\nClassifier structure: classifier.0 is a layer with weights")
    if 'classifier.1.weight' in state:
        w = state['classifier.1.weight']
        b = state['classifier.1.bias']
        print(f"\nClassifier head: classifier.1.weight shape = {w.shape}")
        print(f"Classifier head: classifier.1.bias = {b}")
    elif 'classifier.weight' in state:
        w = state['classifier.weight']
        b = state['classifier.bias']
        print(f"\nClassifier head: classifier.weight shape = {w.shape}")
        print(f"Classifier head: classifier.bias = {b}")
else:
    print(f"Type: {type(state)}")

# Try loading with the new FallDetector architecture
print("\n" + "=" * 60)
print("LOADING MODEL")
print("=" * 60)

from torchvision import models
import torch.nn as nn

class FallDetector(nn.Module):
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        in_features = 1280
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

try:
    model = FallDetector(num_classes=2, dropout=0.3)
    model.load_state_dict(state)
    model.eval()
    print("Loaded with NEW FallDetector architecture (Dropout + Linear)")
    arch = "new"
except Exception as e1:
    print(f"FallDetector failed: {e1}")
    try:
        from model import get_backbone
        model = get_backbone('mobilenetv2', num_outputs=2, pretrained=False)
        model.load_state_dict(state)
        model.eval()
        print("Loaded with OLD get_backbone architecture")
        arch = "old"
    except Exception as e2:
        print(f"Old architecture also failed: {e2}")
        sys.exit(1)

# Test on dataset images
print("\n" + "=" * 60)
print("LOGIT DIAGNOSTICS")
print("=" * 60)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(img_path):
    frame = cv2.imread(img_path)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        raw = logits[0].numpy()
        sm = torch.softmax(logits, dim=1)[0].numpy()
        sig = torch.sigmoid(logits)[0].numpy()
    return raw, sm, sig

# Find test images
import csv
csv_path = os.path.join('dataset', 'urfall', 'labels.csv')
falls, normals = [], []
with open(csv_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        p = os.path.join('dataset', 'urfall', row['image_path'])
        if not os.path.exists(p):
            continue
        if row['fall'] == '1' and len(falls) < 3:
            falls.append(p)
        elif row['fall'] == '0' and len(normals) < 3:
            normals.append(p)
        if len(falls) >= 3 and len(normals) >= 3:
            break

print("\nNORMAL images:")
for p in normals:
    raw, sm, sig = predict(p)
    print(f"  {os.path.basename(p)}")
    print(f"    Logits:  [{raw[0]:+.3f}, {raw[1]:+.3f}]")
    print(f"    Softmax: [normal={sm[0]:.4f}, fall={sm[1]:.4f}]")

print("\nFALL images:")
for p in falls:
    raw, sm, sig = predict(p)
    print(f"  {os.path.basename(p)}")
    print(f"    Logits:  [{raw[0]:+.3f}, {raw[1]:+.3f}]")
    print(f"    Softmax: [normal={sm[0]:.4f}, fall={sm[1]:.4f}]")

print(f"\nArchitecture used: {arch}")
print(f"Done!")
