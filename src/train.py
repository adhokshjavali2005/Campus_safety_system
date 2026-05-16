import argparse
import os
import torch
from torch.utils.data import DataLoader, Subset
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import ImageLabelDataset
from model import get_backbone


def train(args):
    base_ds = ImageLabelDataset(args.csv, augment=False)
    val_size = int(len(base_ds) * args.val_split)
    train_size = len(base_ds) - val_size
    indices = torch.randperm(len(base_ds)).tolist()
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]

    train_ds = Subset(ImageLabelDataset(args.csv, augment=args.augment), train_idx)
    val_ds = Subset(base_ds, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_backbone(args.backbone, num_outputs=2, pretrained=args.pretrained).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float('inf')
    best_val_fall_recall = -1.0

    for epoch in range(args.epochs):
        model.train()
        loop = tqdm(train_loader, desc=f"Train E{epoch}")
        train_loss = 0.0
        for imgs, labels in loop:
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        fall_correct = 0
        fall_total = 0
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                out = model(imgs)
                loss = criterion(out, labels)
                val_loss += loss.item() * imgs.size(0)

                probs = torch.sigmoid(out)
                fall_pred = probs[:, 0] >= 0.5
                fall_true = labels[:, 0] >= 0.5
                total_correct += int((fall_pred == fall_true).sum().item())
                total_samples += int(imgs.size(0))
                fall_correct += int(((fall_pred == 1) & (fall_true == 1)).sum().item())
                fall_total += int(fall_true.sum().item())
        val_loss /= len(val_loader.dataset)
        val_acc = total_correct / max(total_samples, 1)
        val_fall_recall = fall_correct / max(fall_total, 1)

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_fall_recall={val_fall_recall:.4f}"
        )

        improved = (val_fall_recall > best_val_fall_recall) or (
            val_fall_recall == best_val_fall_recall and val_loss < best_val_loss
        )
        if improved:
            best_val_fall_recall = val_fall_recall
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save(model.state_dict(), args.out)
            print(f"Saved best model to {args.out} (val_fall_recall={val_fall_recall:.4f})")
            if args.export_script:
                try:
                    example = torch.randn(1, 3, 224, 224).to(device)
                    traced = torch.jit.trace(model, example)
                    script_path = os.path.splitext(args.out)[0] + '.pt'
                    traced.save(script_path)
                    print(f"Exported TorchScript model to {script_path}")
                except Exception as e:
                    print("TorchScript export failed:", e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--val-split', type=float, default=0.1)
    parser.add_argument('--out', default='models/model.pth')
    parser.add_argument('--backbone', default='resnet18', help='resnet18 or mobilenetv2')
    parser.add_argument('--pretrained', action='store_true', help='use ImageNet-pretrained weights')
    parser.add_argument('--export-script', action='store_true', help='export TorchScript (.pt) alongside state_dict')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--pin-memory', action='store_true')
    parser.add_argument('--augment', action='store_true', help='enable training data augmentation')
    args = parser.parse_args()
    train(args)
