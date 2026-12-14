import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common.data import read_mask, read_rgb

THRESH_PATH = config.ROOT / "data" / "disc_thresholds.json"
DEFAULT_THRESH = {"v_thresh": 65.0, "v_brown": 100.0, "s_min": 55.0, "disc_thresh": 0.05}


def _eroded_inner(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode((mask > 0).astype(np.uint8), k)
    if int(inner.sum()) < 20:
        return (mask > 0).astype(np.uint8)
    return inner


def _load_thresh() -> dict:
    if THRESH_PATH.exists():
        with open(THRESH_PATH, "r", encoding="utf-8") as f:
            return {**DEFAULT_THRESH, **json.load(f)}
    return dict(DEFAULT_THRESH)


def calibrate_thresholds(train_df: pd.DataFrame) -> dict:
    df = train_df[train_df["split"] == "train"] if "split" in train_df.columns else train_df
    healthy = df[df["label"].astype(str).str.lower().str.contains("healthy")]
    if healthy.empty:
        THRESH_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(THRESH_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_THRESH, f, indent=2)
        return dict(DEFAULT_THRESH)

    v_vals = []
    brown_v = []
    for _, row in healthy.iterrows():
        rgb = read_rgb(row["img"])
        mask = read_mask(row["mask"])
        inner = _eroded_inner(mask) > 0
        if not np.any(inner):
            continue
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h = hsv[..., 0][inner]
        s = hsv[..., 1][inner]
        v = hsv[..., 2][inner]
        v_vals.append(v)
        b_idx = ((h <= 24) | (h >= 165)) & (s >= 55)
        if np.any(b_idx):
            brown_v.append(v[b_idx])

    if not v_vals:
        return dict(DEFAULT_THRESH)
    all_v = np.concatenate(v_vals)
    p2_v = float(np.percentile(all_v, 2))
    v_thresh = float(np.clip(p2_v - 10.0, 25.0, 85.0))
    if brown_v and sum(len(x) for x in brown_v) >= 100:
        all_bv = np.concatenate(brown_v)
        v_brown = float(np.clip(np.percentile(all_bv, 5) - 10.0, 30.0, 110.0))
    else:
        v_brown = float(np.clip(p2_v - 5.0, 40.0, 110.0))

    thresh = {"v_thresh": v_thresh, "v_brown": v_brown, "s_min": 55.0, "disc_thresh": 0.05}
    THRESH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(THRESH_PATH, "w", encoding="utf-8") as f:
        json.dump(thresh, f, indent=2)
    return thresh


def discoloration(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    th = _load_thresh()
    leaf = (mask > 0).astype(np.uint8)
    leaf_area = max(1, int(leaf.sum()))
    inner = _eroded_inner(leaf) > 0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dark = v < th["v_thresh"]
    brown = ((h <= 24) | (h >= 165)) & (s >= th["s_min"]) & (v < th["v_brown"])
    cand = (inner & (dark | brown)).astype(np.uint8)

    min_area = max(20, int(0.002 * leaf_area))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    clean = np.zeros_like(cand)
    for i in range(1, n_labels):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area:
            clean[labels == i] = 1
    disc_frac = float(clean.sum()) / float(leaf_area)
    return clean, disc_frac


def run_discoloration(df: pd.DataFrame) -> pd.DataFrame:
    th = calibrate_thresholds(df)
    disc_dir = config.ROOT / "data" / "disc224"
    disc_dir.mkdir(parents=True, exist_ok=True)
    out_dir = config.RESULTS_DIR / "part1"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    healthy_train_fracs = []
    for _, row in df.iterrows():
        rgb = read_rgb(row["img"])
        mask = read_mask(row["mask"])
        disc_mask, disc_frac = discoloration(rgb, mask)
        out_path = disc_dir / f"{row['id']}.png"
        cv2.imwrite(str(out_path), disc_mask * 255)
        rel = out_path.relative_to(config.ROOT).as_posix()
        records.append({"id": row["id"], "disc_frac": round(disc_frac, 6), "disc_path": rel})
        if row.get("split") == "train" and "healthy" in str(row["label"]).lower():
            healthy_train_fracs.append(disc_frac)

    if healthy_train_fracs:
        th["disc_thresh"] = float(max(0.01, np.percentile(healthy_train_fracs, 95)))
        with open(THRESH_PATH, "w", encoding="utf-8") as f:
            json.dump(th, f, indent=2)

    disc_df = pd.DataFrame(records)
    disc_df.to_csv(config.DISC_CSV, index=False)

    merged = df.merge(disc_df, on="id")
    print("Discoloration per class (mean / median disc_frac):")
    for cls, grp in merged.groupby("label"):
        print(f"  {cls}: mean={grp['disc_frac'].mean():.4f} median={grp['disc_frac'].median():.4f}")

    classes = sorted(merged["label"].unique())
    per_cls = max(1, 12 // max(1, len(classes)))
    picked = []
    for cls in classes:
        sub = merged[merged["label"] == cls].head(per_cls)
        picked.append(sub)
    qa_df = pd.concat(picked).head(12)

    n = len(qa_df)
    cols = 3
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 4.5, rows * 2.4))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for idx, (_, row) in enumerate(qa_df.iterrows()):
        r, c = divmod(idx, cols)
        rgb = read_rgb(row["img"])
        dmask = read_mask(row["disc_path"])
        overlay = rgb.copy()
        overlay[dmask > 0] = (0.35 * overlay[dmask > 0] + 0.65 * np.array([255, 40, 40])).astype(np.uint8)
        axes[r, c * 2].imshow(rgb)
        axes[r, c * 2].set_title(f"{row['label']}", fontsize=8)
        axes[r, c * 2 + 1].imshow(overlay)
        axes[r, c * 2 + 1].set_title(f"disc={row['disc_frac']*100:.1f}%", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "discoloration_qa.png", dpi=140)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    data = [merged[merged["label"] == c]["disc_frac"].values for c in classes]
    ax2.boxplot(data, tick_labels=classes)
    rng = np.random.default_rng(config.SEED)
    for i, vals in enumerate(data, start=1):
        xs = rng.normal(i, 0.05, size=len(vals))
        ax2.scatter(xs, vals, alpha=0.5, s=14)
    ax2.set_ylabel("Discolored Leaf Fraction")
    ax2.set_title("Discoloration Fraction by Class")
    ax2.tick_params(axis="x", rotation=15)
    fig2.tight_layout()
    fig2.savefig(out_dir / "disc_by_class.png", dpi=140)
    plt.close(fig2)

    return disc_df
