import argparse
import csv
import itertools
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from part2_rl.train_rl import run_rl_training


FOCUSED_GRID = [
    (0.3, 0.5, "ema", "reinforce"),
    (0.0, 0.5, "ema", "reinforce"),
    (1.0, 0.5, "ema", "reinforce"),
    (0.3, 0.0, "ema", "reinforce"),
    (0.3, 0.5, "group", "reinforce"),
    (0.0, 0.5, "group", "reinforce"),
    (0.3, 0.0, "group", "reinforce"),
    (0.3, 0.5, "ema", "ppo"),
    (0.3, 0.5, "group", "ppo"),
]

FAST_GRID = [
    (0.3, 0.5, "ema", "reinforce"),
    (0.3, 0.5, "group", "reinforce"),
    (0.3, 0.5, "ema", "ppo"),
]


def get_grid(full_grid: bool, fast: bool) -> list[tuple[float, float, str, str]]:
    if fast:
        return list(FAST_GRID)
    if full_grid:
        return list(itertools.product((0.0, 0.3, 1.0), (0.0, 0.5), ("ema", "group"), ("reinforce", "ppo")))
    return list(FOCUSED_GRID)


def save_ablation_plot(rows: list[dict], out_path: Path) -> None:
    labels = [r["config"] for r in rows]
    y = np.arange(len(labels))
    h = 0.25

    fig_h = max(4.5, 0.65 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(y - h, [r["best_val_acc"] for r in rows], height=h, label="val_orig_acc")
    ax.barh(y, [r["best_val_swap_acc"] for r in rows], height=h, label="val_swap_acc")
    ax.barh(y + h, [r["final_consistency_rate"] for r in rows], height=h, label="consistency")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Score (Validation Only)")
    ax.set_title("Part B RL Ablation Study (Validation Metrics)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_false", dest="pretrained", default=True)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--pg-w", type=float, default=1.0)
    ap.add_argument("--ent-w", type=float, default=0.01)
    ap.add_argument("--ppo-clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--full-grid", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    out_dir = config.RESULTS_DIR / "part2"
    tmp_ckpt_dir = out_dir / "tmp_ckpts"
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    grid = get_grid(args.full_grid, args.fast)
    rows = []
    for idx, (ce_final, beta, baseline, algo) in enumerate(grid, start=1):
        name = f"{algo}_{baseline}_ce{ce_final}_b{beta}"
        print(f"[ablate] ({idx}/{len(grid)}) {name}")
        run_args = argparse.Namespace(
            arch=args.arch,
            epochs=args.epochs,
            bs=args.bs,
            lr=args.lr,
            seed=args.seed,
            tag=name,
            workers=args.workers,
            pretrained=args.pretrained,
            beta=beta,
            ce_final=ce_final,
            pg_w=args.pg_w,
            ent_w=args.ent_w,
            baseline=baseline,
            group=args.group,
            algo=algo,
            ppo_clip=args.ppo_clip,
            ppo_epochs=args.ppo_epochs,
        )
        res = run_rl_training(
            run_args,
            ckpt_path=tmp_ckpt_dir / f"{name}.pt",
            res_dir=runs_dir / name,
            eval_test=False,
        )
        rows.append({
            "config": name,
            "ce_final": ce_final,
            "beta": beta,
            "baseline": baseline,
            "algo": algo,
            "best_val_acc": res["best_val_acc"],
            "best_val_macro_f1": res["best_val_macro_f1"],
            "best_val_swap_acc": res["best_val_swap_acc"],
            "final_mean_reward": res["final_mean_reward"],
            "final_consistency_rate": res["final_consistency_rate"],
        })

    fieldnames = [
        "config", "ce_final", "beta", "baseline", "algo",
        "best_val_acc", "best_val_macro_f1", "best_val_swap_acc",
        "final_mean_reward", "final_consistency_rate",
    ]
    csv_path = out_dir / "ablation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    png_path = out_dir / "ablation.png"
    save_ablation_plot(rows, png_path)
    print(f"[ablate] saved {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
