import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix

import config
from common.data import MultiViewDataset, class_names, load_splits, make_loader
from common.models import build_model, load_checkpoint, save_checkpoint
from part1_data._trainer import _eval_split, make_parser, seed_all
from part2_rl.trainer import RLTrainer, RLTrainerConfig, eval_orig_and_swap


def build_rl_parser(default_tag: str = "rl"):
    ap = make_parser(default_tag)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--ce-final", type=float, default=0.3)
    ap.add_argument("--pg-w", type=float, default=1.0)
    ap.add_argument("--ent-w", type=float, default=0.01)
    ap.add_argument("--baseline", default="ema", choices=["ema", "group"])
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--algo", default="reinforce", choices=["reinforce", "ppo"])
    ap.add_argument("--ppo-clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    return ap


def save_curves(rows: list[dict], out_path: Path, title: str = "RL Training Curves") -> None:
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(title, fontsize=12)

    ax = axes[0, 0]
    ax.plot(epochs, [r["train_loss"] for r in rows], marker="o", label="total")
    ax.plot(epochs, [r["ce_loss"] for r in rows], marker="s", label="ce")
    ax.plot(epochs, [r["pg_loss"] for r in rows], marker="^", label="pg")
    ax.set_title("Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    l1 = ax.plot(epochs, [r["mean_reward"] for r in rows], marker="o", color="tab:blue", label="mean_reward")
    ax.set_title("Reward & Consistency")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Reward", color="tab:blue")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    l2 = ax2.plot(epochs, [r["consistency_rate"] for r in rows], marker="s", color="tab:green", label="consistency")
    ax2.set_ylabel("Consistency Rate", color="tab:green")
    ax2.set_ylim(-0.05, 1.05)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right")

    ax = axes[1, 0]
    ax.plot(epochs, [r["val_acc"] for r in rows], marker="o", label="val_orig_acc")
    ax.plot(epochs, [r["val_swap_acc"] for r in rows], marker="s", label="val_swap_acc")
    ax.plot(epochs, [r["val_macro_f1"] for r in rows], marker="^", linestyle="--", label="val_macro_f1")
    ax.set_title("Validation Accuracy & F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    l1 = ax.plot(epochs, [r["entropy"] for r in rows], marker="o", color="tab:purple", label="entropy")
    ax.set_title("Policy Entropy & CE Weight")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Entropy", color="tab:purple")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    l2 = ax2.plot(epochs, [r["ce_w"] for r in rows], marker="s", color="tab:orange", linestyle="--", label="ce_w")
    ax2.set_ylabel("CE Weight", color="tab:orange")
    ax2.set_ylim(-0.05, 1.1)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_rl_training(args, ckpt_path: Path = None, res_dir: Path = None, eval_test: bool = True) -> dict:
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = class_names()

    train_ds = MultiViewDataset(load_splits("train"), kinds=config.TRAIN_VIEWS, train=True, seed=args.seed)
    val_ds = MultiViewDataset(load_splits("val"), kinds=("original", "swap_other_class"), train=False, seed=args.seed)
    train_loader = make_loader(train_ds, args.bs, True, args.workers)
    val_loader = make_loader(val_ds, args.bs, False, args.workers)

    model = build_model(args.arch, len(classes), pretrained=args.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    cfg = RLTrainerConfig(
        beta=args.beta,
        ce_final=args.ce_final,
        pg_w=args.pg_w,
        ent_w=args.ent_w,
        baseline=args.baseline,
        group=args.group,
        algo=args.algo,
        ppo_clip=args.ppo_clip,
        ppo_epochs=args.ppo_epochs,
    )
    trainer = RLTrainer(model, opt, device, cfg)

    res_dir = Path(res_dir) if res_dir is not None else (config.RESULTS_DIR / args.tag)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(ckpt_path) if ckpt_path is not None else (config.CKPT_DIR / f"{args.tag}_{args.arch}.pt")

    best_f1 = -1.0
    best_row = None
    rows = []

    for epoch in range(1, args.epochs + 1):
        tr = trainer.train_epoch(train_loader, epoch=epoch, total_epochs=args.epochs)
        sched.step()
        va = eval_orig_and_swap(model, val_loader, device)
        row = {
            "epoch": epoch,
            "ce_w": round(tr["ce_w"], 4),
            "train_loss": round(tr["loss"], 5),
            "ce_loss": round(tr["ce_loss"], 5),
            "pg_loss": round(tr["pg_loss"], 5),
            "entropy": round(tr["entropy"], 5),
            "mean_reward": round(tr["mean_reward"], 4),
            "consistency_rate": round(tr["consistency_rate"], 4),
            "val_acc": round(va["val_acc"], 4),
            "val_macro_f1": round(va["val_macro_f1"], 4),
            "val_swap_acc": round(va["val_swap_acc"], 4),
        }
        rows.append(row)
        print(
            f"[{args.tag}] epoch {epoch}/{args.epochs} "
            f"loss={row['train_loss']:.4f} rew={row['mean_reward']:.4f} "
            f"cons={row['consistency_rate']:.4f} val_acc={row['val_acc']:.4f} "
            f"val_swap={row['val_swap_acc']:.4f} val_f1={row['val_macro_f1']:.4f}"
        )
        if va["val_macro_f1"] > best_f1:
            best_f1 = va["val_macro_f1"]
            best_row = row
            save_checkpoint(ckpt_path, model, args.arch, classes, args.seed, args.tag, "rl")

    fieldnames = [
        "epoch", "ce_w", "train_loss", "ce_loss", "pg_loss", "entropy",
        "mean_reward", "consistency_rate", "val_acc", "val_macro_f1", "val_swap_acc",
    ]
    with open(res_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    save_curves(rows, res_dir / "curves.png", title=f"{args.tag} ({args.algo}, {args.baseline}, beta={args.beta}, ce_final={args.ce_final})")

    summary = {
        "tag": args.tag,
        "best_val_acc": best_row["val_acc"] if best_row else 0.0,
        "best_val_macro_f1": best_row["val_macro_f1"] if best_row else 0.0,
        "best_val_swap_acc": best_row["val_swap_acc"] if best_row else 0.0,
        "final_mean_reward": rows[-1]["mean_reward"] if rows else 0.0,
        "final_consistency_rate": rows[-1]["consistency_rate"] if rows else 0.0,
    }

    if eval_test:
        test_ds = MultiViewDataset(load_splits("test"), kinds=("original",), train=False, seed=args.seed)
        test_loader = make_loader(test_ds, args.bs, False, args.workers)
        best_model, _ = load_checkpoint(ckpt_path)
        best_model = best_model.to(device)
        test_acc, test_f1, y_true, y_pred = _eval_split(best_model, test_loader, device)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
        metrics = {
            "tag": args.tag,
            "arch": args.arch,
            "seed": args.seed,
            "method": "rl",
            "test_acc": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "classes": classes,
            "confusion_matrix": cm,
        }
        with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[{args.tag}] test_acc={test_acc:.4f} test_macro_f1={test_f1:.4f}")
        summary.update({"test_acc": metrics["test_acc"], "test_macro_f1": metrics["test_macro_f1"]})

    return summary


def main():
    args = build_rl_parser("rl").parse_args()
    run_rl_training(args)


if __name__ == "__main__":
    main()
