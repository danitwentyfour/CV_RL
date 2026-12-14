import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


def _fallback_ellipse(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (max(1, int(w * 0.38)), max(1, int(h * 0.38))), 0, 0, 360, 1, -1)
    return mask


def leaf_mask(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    h, w = rgb.shape[:2]
    mx = max(1, int(round(w * 0.05)))
    my = max(1, int(round(h * 0.05)))
    rect = (mx, my, max(2, w - 2 * mx), max(2, h - 2 * my))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gc = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(bgr, gc, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        return _fallback_ellipse(h, w), False

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_labels > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == best).astype(np.uint8)
    fg = binary_fill_holes(fg > 0).astype(np.uint8)
    frac = float(fg.mean())
    if 0.05 <= frac <= 0.97:
        return fg, True
    return _fallback_ellipse(h, w), False
