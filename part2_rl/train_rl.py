import csv
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

import config
from common.data import MultiViewDataset, class_names, load_splits, make_loader
from common.models import build_model, load_checkpoint, save_checkpoint
from part1_data._trainer import _eval_split, make_parser, seed_all


def main():
    args = make_parser("rl").parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = class_names()

    train_ds = MultiViewDataset(load_splits("train"), kinds=config.TRAIN_VIEWS, train=True, seed=args.seed)
    val_ds = MultiViewDataset(load_splits("val"), kinds=("original",), train=False, seed=args.seed)
    test_ds = MultiViewDataset(load_splits("test"), kinds=("original",), train=False, seed=args.seed)

    train_loader = make_loader(train_ds, args.bs, True, args.workers)
    val_loader = make_loader(val_ds, args.bs, False, args.workers)
    test_loader = make_loader(test_ds, args.bs, False, args.workers)

    model = build_model(args.arch, len(classes), pretrained=args.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()

    res_dir = config.RESULTS_DIR / args.tag
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.CKPT_DIR / f"{args.tag}_{args.arch}.pt"

    ema_baseline = 0.0
    best_f1 = -1.0
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_rew, total_n = 0.0, 0.0, 0
        for batch in train_loader:
            y = batch["y"].to(device)
            views = config.TRAIN_VIEWS
            logits_list = [model(batch["views"][k].to(device)) for k in views]
            ce_loss = sum(crit(lg, y) for lg in logits_list) / len(views)

            probs_list = [F.softmax(lg, dim=-1) for lg in logits_list]
            actions = [torch.distributions.Categorical(p).sample() for p in probs_list]
            log_probs = [torch.log(p.gather(1, a[:, None]).squeeze(1).clamp_min(1e-8)) for p, a in zip(probs_list, actions)]

            actions_stack = torch.stack(actions, dim=0)  # V x B
            rewards = []
            for v_idx in range(len(views)):
                correct = torch.where(actions[v_idx] == y, 1.0, -1.0)
                disagree = (actions_stack != actions[v_idx][None, :]).float().sum(dim=0) / max(1, len(views) - 1)
                rewards.append(correct - 0.5 * disagree)
            r_all = torch.stack(rewards, dim=0)
            ema_baseline = 0.9 * ema_baseline + 0.1 * float(r_all.mean().item())
            adv = (r_all - ema_baseline).detach()
            pg_loss = -(adv * torch.stack(log_probs, dim=0)).mean()
            loss = 0.5 * ce_loss + pg_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * y.shape[0]
            total_rew += float(r_all.mean().item()) * y.shape[0]
            total_n += int(y.shape[0])

        sched.step()
        val_acc, val_f1, _, _ = _eval_split(model, val_loader, device)
        rows.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, total_n), 5),
            "mean_reward": round(total_rew / max(1, total_n), 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(f"[{args.tag}] epoch {epoch}/{args.epochs} loss={rows[-1]['train_loss']:.4f} rew={rows[-1]['mean_reward']:.4f} val_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(ckpt_path, model, args.arch, classes, args.seed, args.tag, "rl")

    with open(res_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "mean_reward", "val_acc", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(rows)

    best_model, _ = load_checkpoint(ckpt_path)
    best_model = best_model.to(device)
    test_acc, test_f1, y_true, y_pred = _eval_split(best_model, test_loader, device)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "tag": args.tag,
            "arch": args.arch,
            "seed": args.seed,
            "method": "rl",
            "test_acc": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "classes": classes,
            "confusion_matrix": cm,
        }, f, indent=2)


if __name__ == "__main__":
    main()
