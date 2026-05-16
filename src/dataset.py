import csv
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch


def build_transforms(augment=False):
    if augment:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


class ImageLabelDataset(Dataset):
    """CSV format: image_path,fall,intrusion (labels 0/1). image_path is relative to csv file."""

    def __init__(self, csv_file, transform=None, img_root=None, augment=False):
        self.rows = []
        self.csv_dir = os.path.dirname(csv_file)
        self.img_root = img_root or self.csv_dir
        with open(csv_file, newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            for r in reader:
                if not r:
                    continue
                path = r[0]
                labels = [int(x) for x in r[1:3]]
                self.rows.append((path, torch.tensor(labels, dtype=torch.float32)))

        self.transform = transform or build_transforms(augment=augment)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, labels = self.rows[idx]
        full = path if os.path.isabs(path) else os.path.join(self.img_root, path)
        img = Image.open(full).convert('RGB')
        img = self.transform(img)
        return img, labels
