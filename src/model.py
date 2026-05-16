import torch.nn as nn
from torchvision import models


def get_resnet18(num_outputs=2, pretrained=True):
    m = models.resnet18(pretrained=pretrained)
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_outputs)
    return m


def get_mobilenet_v2(num_outputs=2, pretrained=True):
    m = models.mobilenet_v2(pretrained=pretrained)
    in_f = m.classifier[1].in_features
    m.classifier[1] = nn.Linear(in_f, num_outputs)
    return m


def get_backbone(name: str, num_outputs=2, pretrained=True):
    name = name.lower()
    if name in ("resnet18", "resnet"):
        return get_resnet18(num_outputs=num_outputs, pretrained=pretrained)
    if name in ("mobilenetv2", "mobilenet"):
        return get_mobilenet_v2(num_outputs=num_outputs, pretrained=pretrained)
    raise ValueError(f"Unknown backbone: {name}")
