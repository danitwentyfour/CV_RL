import argparse
import multiprocessing as mp
import os
import shutil
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from common.bgbank import build_bg_bank
from common.data import read_mask, read_rgb
from common.discoloration import run_discoloration
from common.masks import leaf_mask

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dhash64(gray: np.ndarray) -> np.uint64:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = (small[:, 1:] > small[:, :-1]).astype(np.uint8).ravel()
    bits = np.packbits(diff, bitorder="big")
    return np.frombuffer(bits.tobytes(), dtype=">u8")[0].astype(np.uint64)


def _dihedral_hashes(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hashes = []
    cur = gray
    for _ in range(4):
        hashes.append(_dhash64(cur))
        hashes.append(_dhash64(np.fliplr(cur)))
        cur = np.rot90(cur)
    return np.array(hashes, dtype=np.uint64)


def _process_one(task):
    img_id, src_str, cache_str, mask_str = task
    bgr = cv2.imread(src_str)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(cache_str, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    mask, ok = leaf_mask(rgb)
    cv2.imwrite(mask_str, mask * 255)
    hashes = _dihedral_hashes(rgb)
    return (img_id, bool(ok), float(mask.mean()), hashes)


def _group_duplicates(hashes_mat: np.ndarray, max_dist: int = 4) -> np.ndarray:
    n = len(hashes_mat)
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    base = hashes_mat[:, 0]
    for i in range(n - 1):
        xor = base[i + 1:, None] ^ hashes_mat[i, None, :]
        xor_bytes = xor.view(np.uint8).reshape(-1, 8, 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2).min(axis=1)
        matches = np.nonzero(dists <= max_dist)[0]
        for m in matches:
            union(i, i + 1 + int(m))

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, inv = np.unique(roots, return_inverse=True)
    return inv


def _assign_splits(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    n_groups = len(np.unique(groups))
    n_splits = min(10, n_groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    splits = np.empty(len(labels), dtype=object)
    folds = list(sgkf.split(np.zeros(len(labels)), labels, groups))
    test_idx = folds[0][1]
    val_idx = folds[1][1] if len(folds) > 1 else folds[0][1]
    splits[:] = "train"
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    return splits


def _save_mask_qa(df: pd.DataFrame) -> None:
    out_dir = config.RESULTS_DIR / "part1"
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted(df["label"].unique())
    per_cls = max(1, 12 // max(1, len(classes)))
    qa_df = pd.concat([df[df["label"] == c].head(per_cls) for c in classes]).head(12)

    cols = 4
    rows = max(1, (len(qa_df) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = np.atleast_2d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for idx, (_, row) in enumerate(qa_df.iterrows()):
        rgb = read_rgb(row["img"])
        mask = read_mask(row["mask"])
        vis = rgb.copy()
        vis[mask == 0] = (vis[mask == 0] * 0.45).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 80), 2)
        axes[idx].imshow(vis)
        axes[idx].set_title(f"{row['label']}\nok={row['mask_ok']} f={row['mask_frac']:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "mask_qa.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    if not config.RAW_DIR.exists():
        raise FileNotFoundError(f"RAW_DIR not found: {config.RAW_DIR}")

    raw_files = sorted(
        p for p in config.RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not raw_files:
        raise RuntimeError(f"No images found under {config.RAW_DIR}")

    for d in (config.CACHE_DIR, config.MASK_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    tasks = []
    meta = {}
    for idx, p in enumerate(raw_files):
        label = p.parent.name.strip().lower().replace(" ", "_")
        img_id = f"img_{idx:05d}"
        cache_p = config.CACHE_DIR / f"{img_id}.jpg"
        mask_p = config.MASK_DIR / f"{img_id}.png"
        tasks.append((img_id, str(p), str(cache_p), str(mask_p)))
        meta[img_id] = {
            "path": p.relative_to(config.ROOT).as_posix(),
            "img": cache_p.relative_to(config.ROOT).as_posix(),
            "mask": mask_p.relative_to(config.ROOT).as_posix(),
            "label": label,
        }

    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            results = pool.map(_process_one, tasks)
    else:
        results = [_process_one(t) for t in tasks]

    results = [r for r in results if r is not None]
    classes = sorted({meta[r[0]]["label"] for r in results})
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    hashes = np.stack([r[3] for r in results], axis=0)
    groups = _group_duplicates(hashes)
    labels_arr = np.array([cls_to_idx[meta[r[0]]["label"]] for r in results])
    splits = _assign_splits(labels_arr, groups)

    rows = []
    for (img_id, ok, frac, _), grp, sp in zip(results, groups, splits):
        m = meta[img_id]
        rows.append({
            "id": img_id,
            "path": m["path"],
            "img": m["img"],
            "mask": m["mask"],
            "label": m["label"],
            "label_idx": cls_to_idx[m["label"]],
            "split": sp,
            "group": int(grp),
            "mask_ok": bool(ok),
            "mask_frac": round(frac, 4),
        })

    df = pd.DataFrame(rows)
    grp_splits = df.groupby("group")["split"].nunique()
    assert (grp_splits == 1).all(), "Group leakage detected across splits"

    config.SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SPLITS_CSV, index=False)

    n_groups = int(df["group"].nunique())
    grp_sizes = df["group"].value_counts()
    n_multi = int((grp_sizes > 1).sum())
    dup_imgs = int(len(df) - n_groups)
    print(f"Prepared {len(df)} images across {len(classes)} classes")
    print(f"Mask success rate: {df['mask_ok'].mean()*100:.1f}% ({int(df['mask_ok'].sum())}/{len(df)})")
    print(f"Duplicate groups: {n_groups} unique groups, {n_multi} multi-image groups ({dup_imgs} extra copies)")
    if n_multi > 0:
        print(f"WARNING: detected {n_multi} near-duplicate/augmented groups; kept together in splits.")
    print("Per-class split counts:")
    print(pd.crosstab(df["label"], df["split"]))

    _save_mask_qa(df)
    build_bg_bank(df[df["split"] == "train"])
    run_discoloration(df)


if __name__ == "__main__":
    main()
