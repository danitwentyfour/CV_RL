import argparse
import csv
import json
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config
from common.data import MultiViewDataset, class_names, load_splits, make_loader
from common.models import build_model, load_checkpoint, save_checkpoint


def make_parser(default_tag: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--tag", default=default_tag)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_false", dest="pretrained", default=True)
    return ap


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval_split(model: nn.Module, loader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x = batch["views"]["original"].to(device)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        ys.append(batch["y"].numpy())
        ps.append(preds)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return acc, macro_f1, y_true, y_pred


def run_ce_training(args, method: str, p_bg: float = 0.0) -> None:
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = class_names()
    train_df = load_splits("train")
    val_df = load_splits("val")
    test_df = load_splits("test")

    kinds = config.TRAIN_VIEWS if p_bg > 0.0 else ("original",)
    train_ds = MultiViewDataset(train_df, kinds=kinds, train=True, seed=args.seed)
    val_ds = MultiViewDataset(val_df, kinds=("original",), train=False, seed=args.seed)
    test_ds = MultiViewDataset(test_df, kinds=("original",), train=False, seed=args.seed)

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

    rng = np.random.default_rng(args.seed)
    bg_choices = tuple(k for k in config.TRAIN_VIEWS if k != "original")
    best_f1 = -1.0
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for batch in train_loader:
            y = batch["y"].to(device)
            if p_bg > 0.0 and bg_choices:
                b = y.shape[0]
                xs = []
                for i in range(b):
                    if rng.random() < p_bg:
                        k = bg_choices[int(rng.integers(0, len(bg_choices)))]
                    else:
                        k = "original"
                    xs.append(batch["views"][k][i])
                x = torch.stack(xs, dim=0).to(device)
            else:
                x = batch["views"]["original"].to(device)

            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * y.shape[0]
            total_n += int(y.shape[0])

        sched.step()
        val_acc, val_f1, _, _ = _eval_split(model, val_loader, device)
        train_loss = total_loss / max(1, total_n)
        rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(f"[{args.tag}] epoch {epoch}/{args.epochs} loss={train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(ckpt_path, model, args.arch, classes, args.seed, args.tag, method)

    with open(res_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_acc", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(rows)

    best_model, _ = load_checkpoint(ckpt_path)
    best_model = best_model.to(device)
    test_acc, test_f1, y_true, y_pred = _eval_split(best_model, test_loader, device)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
    metrics = {
        "tag": args.tag,
        "arch": args.arch,
        "seed": args.seed,
        "method": method,
        "test_acc": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "classes": classes,
        "confusion_matrix": cm,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{args.tag}] test_acc={test_acc:.4f} test_macro_f1={test_f1:.4f}")
