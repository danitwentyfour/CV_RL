import inspect
import subprocess
import sys
import time
import pandas as pd

import config
from common import bgbank, data, discoloration, evaluate, gradcam, masks, models, variants


def _run(step: str, cmd: list[str]) -> None:
    t0 = time.time()
    print(f"[smoke] running {step}...")
    res = subprocess.run(cmd, cwd=config.ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Smoke test failed at step: {step}")
    print(f"[smoke] {step} ok ({time.time() - t0:.1f}s)")


def _check_contract() -> None:
    req_files = [
        "config.py",
        "PROJECT.md",
        "requirements.txt",
        "predict.py",
        "common/masks.py",
        "common/variants.py",
        "common/bgbank.py",
        "common/discoloration.py",
        "common/data.py",
        "common/models.py",
        "common/evaluate.py",
        "common/gradcam.py",
        "part1_data/prepare_data.py",
        "part1_data/train_baseline.py",
        "part1_data/train_augce.py",
        "part2_rl/train_rl.py",
        "part3_eval/audit.py",
        "part3_eval/compare.py",
        "tools/make_synthetic_data.py",
        "tools/smoke_test.py",
    ]
    for rel in req_files:
        if not (config.ROOT / rel).exists():
            raise AssertionError(f"Missing contract file: {rel}")

    sigs = [
        (data.load_splits, ["split"]),
        (data.class_names, []),
        (data.read_rgb, ["rel"]),
        (data.read_mask, ["rel"]),
        (data.make_loader, ["ds", "bs", "shuffle", "workers"]),
        (variants.make_view, ["kind", "rgb", "mask", "bg_bank", "rng"]),
        (bgbank.build_bg_bank, ["train_df"]),
        (bgbank.load_bg_bank, []),
        (discoloration.discoloration, ["rgb", "mask"]),
        (masks.leaf_mask, ["rgb"]),
        (models.build_model, ["arch", "num_classes", "pretrained"]),
        (models.save_checkpoint, ["path", "model", "arch", "classes", "seed", "tag", "method"]),
        (models.load_checkpoint, ["path"]),
        (evaluate.evaluate_variants, ["model", "df", "device", "seed"]),
        (evaluate.summarize, ["result"]),
        (gradcam.gradcam, ["model", "x", "class_idx"]),
        (gradcam.leaf_attention, ["cam", "mask"]),
        (gradcam.lesion_attention, ["cam", "disc_mask"]),
    ]
    for fn, expected in sigs:
        params = list(inspect.signature(fn).parameters.keys())
        if params[:len(expected)] != expected:
            raise AssertionError(f"Signature mismatch for {fn.__name__}: {params} vs {expected}")


def main():
    py = sys.executable
    _check_contract()

    _run("make_synthetic_data", [py, "-m", "tools.make_synthetic_data", "--n-per-class", "25", "--duplicates", "2"])
    _run("prepare_data", [py, "-m", "part1_data.prepare_data", "--workers", "2"])

    splits_df = pd.read_csv(config.SPLITS_CSV)
    exp_cols = ["id", "path", "img", "mask", "label", "label_idx", "split", "group", "mask_ok", "mask_frac"]
    assert list(splits_df.columns) == exp_cols, f"splits.csv columns mismatch: {list(splits_df.columns)}"
    assert (splits_df.groupby("group")["split"].nunique() == 1).all(), "Group leakage in splits.csv"

    disc_df = pd.read_csv(config.DISC_CSV)
    assert list(disc_df.columns) == ["id", "disc_frac", "disc_path"], f"discoloration.csv columns mismatch: {list(disc_df.columns)}"
    merged = splits_df.merge(disc_df, on="id")
    healthy_mean = float(merged[merged["label"] == "healthy"]["disc_frac"].mean())
    diseased_mean = float(merged[merged["label"] != "healthy"]["disc_frac"].mean())
    print(f"[smoke] disc_frac healthy_mean={healthy_mean:.4f} diseased_mean={diseased_mean:.4f}")
    assert diseased_mean > healthy_mean + 0.02, "Diseased disc_frac not clearly higher than healthy"

    _run("train_baseline", [py, "-m", "part1_data.train_baseline", "--epochs", "1", "--bs", "16", "--workers", "0", "--no-pretrained"])
    _run("train_augce", [py, "-m", "part1_data.train_augce", "--epochs", "1", "--bs", "16", "--workers", "0", "--no-pretrained"])
    _run("train_rl", [py, "-m", "part2_rl.train_rl", "--epochs", "1", "--bs", "16", "--workers", "0", "--no-pretrained"])

    for tag in ("baseline", "augce", "rl"):
        ckpt_p = config.CKPT_DIR / f"{tag}_resnet18.pt"
        _, ck = models.load_checkpoint(ckpt_p)
        for key in ("state_dict", "arch", "classes", "img_size", "seed", "tag", "method"):
            assert key in ck, f"Missing checkpoint key {key} in {ckpt_p}"

    _run("audit_baseline", [py, "-m", "part3_eval.audit", "--ckpt", str(config.CKPT_DIR / "baseline_resnet18.pt"), "--tag", "baseline", "--max-cam", "5"])
    _run("compare", [py, "-m", "part3_eval.compare"])

    sample_img = str(config.ROOT / splits_df.iloc[0]["img"])
    _run("predict", [py, "-m", "predict", "--ckpt", str(config.CKPT_DIR / "baseline_resnet18.pt"), "--image", sample_img, "--out", str(config.RESULTS_DIR / "predict_sample.png")])
    print("[smoke] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
