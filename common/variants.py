import cv2
import numpy as np

import config


def _solid_gray(shape) -> np.ndarray:
    h, w = shape[:2]
    return np.full((h, w, 3), config.GRAY_RGB, dtype=np.uint8)


def background_of(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate((mask > 0).astype(np.uint8), k, iterations=2)
    if np.all(dilated > 0):
        return _solid_gray(rgb.shape)
    return cv2.inpaint(rgb, dilated * 255, 5, cv2.INPAINT_TELEA)


def _paste(rgb: np.ndarray, mask: np.ndarray, bg: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if bg.shape[:2] != (h, w):
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    out = alpha * rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _sample_bg(bg_bank, rng: np.random.Generator, shape, label=None, mode: str = "any") -> np.ndarray:
    if not bg_bank:
        return _solid_gray(shape)
    if isinstance(bg_bank, dict):
        if mode == "same" and label in bg_bank and bg_bank[label]:
            pool = bg_bank[label]
        elif mode == "other" and label is not None:
            pool = [img for k, imgs in bg_bank.items() if k != label for img in imgs]
            if not pool:
                pool = [img for imgs in bg_bank.values() for img in imgs]
        else:
            pool = [img for imgs in bg_bank.values() for img in imgs]
    else:
        pool = list(bg_bank)
    if not pool:
        return _solid_gray(shape)
    idx = int(rng.integers(0, len(pool)))
    return pool[idx]


def make_view(kind: str, rgb: np.ndarray, mask: np.ndarray, bg_bank, rng: np.random.Generator, label=None) -> np.ndarray:
    if kind == "original":
        return rgb.copy()
    if kind == "leaf_only":
        return _paste(rgb, mask, _solid_gray(rgb.shape))
    if kind == "bg_blur":
        bg = cv2.GaussianBlur(background_of(rgb, mask), (31, 31), 0)
        return _paste(rgb, mask, bg)
    if kind == "background_only":
        return background_of(rgb, mask)
    if kind == "bg_swap":
        bg = _sample_bg(bg_bank, rng, rgb.shape, label=label, mode="any")
        return _paste(rgb, mask, bg)
    if kind == "swap_other_class":
        bg = _sample_bg(bg_bank, rng, rgb.shape, label=label, mode="other")
        return _paste(rgb, mask, bg)
    if kind == "swap_same_class":
        bg = _sample_bg(bg_bank, rng, rgb.shape, label=label, mode="same")
        return _paste(rgb, mask, bg)
    raise ValueError(f"Unknown view kind: {kind}")
