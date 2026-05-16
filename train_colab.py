"""
==========================================================================
 Fall & Intrusion Detection – Colab Training Script
 Model: MobileNetV2 (ImageNet-pretrained) with 2-class head
 Dataset: UR Fall Detection (auto-downloaded via kagglehub)
==========================================================================

HOW TO USE IN GOOGLE COLAB:
  1. Upload this file to Colab or paste into a cell
  2. Set your Kaggle credentials (see below)
  3. Run!  The trained model is saved as 'model.pth'
  4. Download model.pth and place it in  models/model.pth  locally
"""

# ── 0. Install dependencies (run once) ──────────────────────────────────
# !pip install kagglehub torchvision tqdm scikit-learn matplotlib

import os, sys, csv, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from tqdm.auto import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ── 1. Configuration ────────────────────────────────────────────────────

class CFG:
    seed         = 42
    epochs       = 30
    batch_size   = 32
    lr           = 3e-4
    weight_decay = 1e-4
    img_size     = 224
    val_split    = 0.15
    num_workers  = 2
    device       = 'cuda' if torch.cuda.is_available() else 'cpu'
    label_smoothing = 0.1       # softens labels to prevent overconfidence
    dropout      = 0.3          # dropout before classifier
    freeze_epochs = 5           # freeze backbone for first N epochs
    model_save   = 'model.pth'

print(f"Device: {CFG.device}")

# ── 2. Seed everything ──────────────────────────────────────────────────

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG.seed)

# ── 3. Download dataset via kagglehub ────────────────────────────────────

import kagglehub
dataset_path = kagglehub.dataset_download("shahliza27/ur-fall-detection-dataset")
print(f"Dataset downloaded to: {dataset_path}")

# ── 4. Build labels from directory structure ─────────────────────────────
#    UR Fall dataset structure:
#      UR_fall_detection_dataset_cam0_rgb/
#        fall-XX-cam0-rgb/   → fall=1
#        adl-XX-cam0-rgb/    → fall=0  (activities of daily living)

def build_dataset_entries(root_dir):
    """Walk the dataset directory and auto-label based on folder names."""
    entries = []
    rgb_dir = None

    # Find the cam0_rgb folder
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if 'cam0_rgb' in os.path.basename(dirpath).lower() or \
           'cam0_rgb' in dirpath.lower():
            for d in dirnames:
                full = os.path.join(dirpath, d)
                if not os.path.isdir(full):
                    continue
                # Determine label from folder name
                folder_lower = d.lower()
                if folder_lower.startswith('fall'):
                    label = 1  # fall
                elif folder_lower.startswith('adl'):
                    label = 0  # normal activity
                else:
                    continue

                # Collect all images in this folder
                for fname in sorted(os.listdir(full)):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                        entries.append({
                            'path': os.path.join(full, fname),
                            'label': label
                        })
    return entries

entries = build_dataset_entries(dataset_path)
fall_count = sum(1 for e in entries if e['label'] == 1)
normal_count = sum(1 for e in entries if e['label'] == 0)
print(f"Total images: {len(entries)}  |  Falls: {fall_count}  |  Normal: {normal_count}")

# ── 5. Train / Val split (stratified) ───────────────────────────────────

from sklearn.model_selection import train_test_split

train_entries, val_entries = train_test_split(
    entries, test_size=CFG.val_split, random_state=CFG.seed,
    stratify=[e['label'] for e in entries]
)
print(f"Train: {len(train_entries)}  |  Val: {len(val_entries)}")

# ── 6. Data augmentation ────────────────────────────────────────────────
#    Heavy augmentation to prevent overfitting and improve generalization
#    to different camera angles, lighting, etc.

train_transform = transforms.Compose([
    transforms.Resize((CFG.img_size + 32, CFG.img_size + 32)),
    transforms.RandomCrop(CFG.img_size),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(degrees=15),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.4),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transform = transforms.Compose([
    transforms.Resize((CFG.img_size, CFG.img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── 7. Dataset class ────────────────────────────────────────────────────

class FallDataset(Dataset):
    def __init__(self, entries, transform=None):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        img = Image.open(entry['path']).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = entry['label']
        return img, label

train_ds = FallDataset(train_entries, train_transform)
val_ds = FallDataset(val_entries, val_transform)

# ── 8. Weighted sampler (handle class imbalance) ────────────────────────

train_labels = [e['label'] for e in train_entries]
class_counts = np.bincount(train_labels)
class_weights = 1.0 / class_counts
sample_weights = [class_weights[l] for l in train_labels]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, sampler=sampler,
                          num_workers=CFG.num_workers, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False,
                        num_workers=CFG.num_workers, pin_memory=True)

# ── 9. Model ────────────────────────────────────────────────────────────
#    MobileNetV2 with ImageNet-pretrained backbone + custom head with dropout

class FallDetector(nn.Module):
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        # Global average pooling is built into mobilenetv2's classifier
        self.pool = nn.AdaptiveAvgPool2d(1)
        in_features = backbone.classifier[1].in_features  # 1280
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

model = FallDetector(num_classes=2, dropout=CFG.dropout).to(CFG.device)

# ── 10. Loss, optimizer, scheduler ──────────────────────────────────────
#    CrossEntropyLoss with label smoothing (matches softmax inference)

criterion = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)

optimizer = optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.epochs, eta_min=1e-6)

# ── 11. Training loop ───────────────────────────────────────────────────

def freeze_backbone(model):
    for param in model.features.parameters():
        param.requires_grad = False
    print("  → Backbone FROZEN (training classifier head only)")

def unfreeze_backbone(model):
    for param in model.features.parameters():
        param.requires_grad = True
    print("  → Backbone UNFROZEN (fine-tuning all layers)")

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="  Train", leave=False)
    for imgs, labels in pbar:
        imgs = imgs.to(CFG.device)
        labels = labels.to(CFG.device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  Val  ", leave=False):
        imgs = imgs.to(CFG.device)
        labels = labels.to(CFG.device)

        outputs = model(imgs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = correct / total
    # Fall recall (class 1)
    fall_true = sum(1 for l in all_labels if l == 1)
    fall_correct = sum(1 for p, l in zip(all_preds, all_labels) if p == 1 and l == 1)
    fall_recall = fall_correct / max(fall_true, 1)

    return total_loss / total, acc, fall_recall, all_preds, all_labels


# ── 12. Run training ────────────────────────────────────────────────────

best_val_acc = 0.0
best_fall_recall = 0.0
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'fall_recall': []}

# Freeze backbone for initial epochs
freeze_backbone(model)

for epoch in range(CFG.epochs):
    print(f"\nEpoch {epoch+1}/{CFG.epochs}  (lr={optimizer.param_groups[0]['lr']:.6f})")

    # Unfreeze backbone after freeze_epochs
    if epoch == CFG.freeze_epochs:
        unfreeze_backbone(model)
        # Reset optimizer with lower lr for backbone
        optimizer = optim.AdamW([
            {'params': model.features.parameters(), 'lr': CFG.lr * 0.1},
            {'params': model.classifier.parameters(), 'lr': CFG.lr},
        ], weight_decay=CFG.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CFG.epochs - CFG.freeze_epochs, eta_min=1e-6
        )

    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc, fall_recall, preds, labels = validate(model, val_loader, criterion)
    scheduler.step()

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    history['fall_recall'].append(fall_recall)

    print(f"  Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}")
    print(f"  Val   Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  Fall Recall: {fall_recall:.4f}")

    # Save best model (prioritize fall recall, then accuracy)
    improved = (fall_recall > best_fall_recall) or \
               (fall_recall == best_fall_recall and val_acc > best_val_acc)
    if improved:
        best_fall_recall = fall_recall
        best_val_acc = val_acc
        torch.save(model.state_dict(), CFG.model_save)
        print(f"  ★ Saved best model (fall_recall={fall_recall:.4f}, val_acc={val_acc:.4f})")

# ── 13. Final evaluation ────────────────────────────────────────────────

print("\n" + "=" * 60)
print("FINAL EVALUATION (best model)")
print("=" * 60)

model.load_state_dict(torch.load(CFG.model_save, map_location=CFG.device))
val_loss, val_acc, fall_recall, preds, labels = validate(model, val_loader, criterion)

print(f"\nVal Accuracy: {val_acc:.4f}")
print(f"Fall Recall:  {fall_recall:.4f}")
print(f"\nClassification Report:")
print(classification_report(labels, preds, target_names=['Normal', 'Fall']))
print(f"Confusion Matrix:")
print(confusion_matrix(labels, preds))

# ── 14. Plot training curves ────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['val_loss'], label='Val')
axes[0].set_title('Loss')
axes[0].legend()

axes[1].plot(history['train_acc'], label='Train')
axes[1].plot(history['val_acc'], label='Val')
axes[1].set_title('Accuracy')
axes[1].legend()

axes[2].plot(history['fall_recall'], label='Fall Recall', color='red')
axes[2].set_title('Fall Recall')
axes[2].legend()

plt.tight_layout()
plt.savefig('training_curves.png', dpi=100)
plt.show()
print("\nTraining curves saved to training_curves.png")

# ── 15. Test with a quick sanity check ──────────────────────────────────

print("\n" + "=" * 60)
print("SANITY CHECK: Raw logit ranges")
print("=" * 60)

model.eval()
sample_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
all_logits = []
with torch.no_grad():
    for imgs, _ in sample_loader:
        out = model(imgs.to(CFG.device))
        all_logits.append(out.cpu())
all_logits = torch.cat(all_logits, dim=0)
print(f"  Logit range: [{all_logits.min():.2f}, {all_logits.max():.2f}]")
print(f"  Logit mean:  {all_logits.mean():.2f}")
print(f"  Logit std:   {all_logits.std():.2f}")
print(f"  (Healthy range: logits should be roughly [-5, +5], not [-16, +16])")

print(f"\n✅ Model saved as '{CFG.model_save}'")
print(f"   Download it and place in: models/model.pth")
print(f"\n⚠️  IMPORTANT: After replacing the model, also update infer.py:")
print(f"   The new model uses CrossEntropyLoss (softmax), not BCE (sigmoid)")
print(f"   The confidence gate in infer.py should still work correctly.")
