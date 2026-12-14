import argparse
import shutil
import cv2
import numpy as np

import config

CLASSES = {
    "bacterial_blight": ((145, 95, 55), True),
    "curl_virus": ((185, 165, 110), True),
    "fusarium_wilt": ((65, 70, 95), True),
    "healthy": ((150, 175, 195), False),
}


def _make_sample(rng: np.random.Generator, bg_rgb, diseased: bool) -> np.ndarray:
    h = w = config.IMG_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = float(rng.uniform(-18, 18))
    gy = float(rng.uniform(-18, 18))
    grad = ((xx / w - 0.5) * gx + (yy / h - 0.5) * gy)[..., None]
    noise = rng.normal(0, 10, (h, w, 3))
    bg = np.array(bg_rgb, dtype=np.float32) + grad + noise
    for _ in range(3):
        bx = int(rng.integers(0, w))
        by = int(rng.integers(0, h))
        rad = int(rng.integers(20, 45))
        delta = float(rng.uniform(-22, 22))
        blob = (((xx - bx) ** 2 + (yy - by) ** 2) < rad ** 2)[..., None]
        bg = bg + blob * delta
    img = np.clip(bg, 0, 255).astype(np.uint8)

    cx = w // 2 + int(rng.integers(-22, 23))
    cy = h // 2 + int(rng.integers(-20, 21))
    ax1 = int(rng.integers(42, 66))
    ax2 = int(rng.integers(58, 82))
    ang = float(rng.uniform(-45, 45))

    leaf_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(leaf_mask, (cx, cy), (ax1, ax2), ang, 0, 360, 1, -1)
    leaf_g = int(rng.integers(120, 165))
    leaf_r = int(rng.integers(45, 75))
    leaf_b = int(rng.integers(35, 65))
    leaf_tex = rng.normal(0, 7, (h, w, 3))
    leaf_col = np.clip(np.array([leaf_r, leaf_g, leaf_b], dtype=np.float32) + leaf_tex, 0, 255).astype(np.uint8)
    img[leaf_mask > 0] = leaf_col[leaf_mask > 0]
    cv2.line(img, (cx, cy - ax2 + 12), (cx, cy + ax2 - 12), (70, min(255, leaf_g + 25), 55), 2)

    if diseased:
        n_spots = int(rng.integers(4, 9))
        for _ in range(n_spots):
            dx = int(rng.integers(-ax1 // 2, ax1 // 2 + 1))
            dy = int(rng.integers(-ax2 // 2, ax2 // 2 + 1))
            rad = int(rng.integers(7, 16))
            col = (int(rng.integers(15, 40)), int(rng.integers(12, 32)), int(rng.integers(8, 25)))
            spot = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(spot, (cx + dx, cy + dy), rad, 1, -1)
            hit = (spot > 0) & (leaf_mask > 0)
            img[hit] = col

    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=25)
    ap.add_argument("--duplicates", type=int, default=2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    if config.RAW_DIR.exists():
        shutil.rmtree(config.RAW_DIR)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    total = 0
    for cls, (bg_rgb, diseased) in CLASSES.items():
        cls_dir = config.RAW_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        unique_n = max(1, args.n_per_class - args.duplicates)
        saved = []
        for i in range(unique_n):
            img = _make_sample(rng, bg_rgb, diseased)
            out = cls_dir / f"{cls}_{i:03d}.png"
            cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            saved.append(img)
            total += 1
        for d in range(min(args.duplicates, len(saved))):
            dup_img = cv2.flip(saved[d], 1)
            out = cls_dir / f"{cls}_dup_{d:02d}.png"
            cv2.imwrite(str(out), cv2.cvtColor(dup_img, cv2.COLOR_RGB2BGR))
            total += 1

    print(f"Generated {total} synthetic images across {len(CLASSES)} classes in {config.RAW_DIR}")


if __name__ == "__main__":
    main()
