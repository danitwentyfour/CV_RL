from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models

import config


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    if arch == "resnet18":
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "resnet50":
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown arch: {arch}")


def save_checkpoint(path, model: nn.Module, arch: str, classes, seed: int, tag: str, method: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "state_dict": state,
        "arch": str(arch),
        "classes": list(classes),
        "img_size": config.IMG_SIZE,
        "seed": int(seed),
        "tag": str(tag),
        "method": str(method),
    }
    torch.save(ckpt, p)


def load_checkpoint(path):
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
