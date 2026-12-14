import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _last_conv(model: nn.Module) -> nn.Module:
    target = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            target = m
    if target is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")
    return target


def gradcam(model: nn.Module, x: torch.Tensor, class_idx: int) -> np.ndarray:
    model.eval()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    acts, grads = [], []
    layer = _last_conv(model)
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        model.zero_grad()
        logits = model(x)
        score = logits[:, class_idx].sum()
        score.backward()
        a = acts[0].detach()
        g = grads[0].detach()
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        mx = float(cam_np.max())
        if mx > 1e-8:
            cam_np = cam_np / mx
        return cam_np.astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def leaf_attention(cam: np.ndarray, mask: np.ndarray) -> float:
    total = float(cam.sum())
    area = float((mask > 0).mean())
    if total <= 1e-8 or area <= 1e-8:
        return 0.0
    share = float(cam[mask > 0].sum()) / total
    return share / area


def lesion_attention(cam: np.ndarray, disc_mask: np.ndarray) -> float:
    total = float(cam.sum())
    area = float((disc_mask > 0).mean())
    if total <= 1e-8 or area <= 1e-8:
        return 0.0
    share = float(cam[disc_mask > 0].sum()) / total
    return share / area
