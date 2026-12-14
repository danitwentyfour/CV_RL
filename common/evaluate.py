import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

import config
from common.data import MultiViewDataset, make_loader


@torch.no_grad()
def evaluate_variants(model, df, device, seed: int = config.SEED) -> dict:
    model = model.to(device)
    model.eval()
    ds = MultiViewDataset(df, kinds=config.EVAL_VIEWS, train=False, seed=seed)
    loader = make_loader(ds, bs=32, shuffle=False, workers=0)

    ys = []
    preds_by_view = {v: [] for v in config.EVAL_VIEWS}
    examples = {}

    for batch in loader:
        ys.append(batch["y"].numpy())
        for v in config.EVAL_VIEWS:
            x = batch["views"][v].to(device)
            preds_by_view[v].append(model(x).argmax(dim=1).cpu().numpy())
            if v not in examples and x.shape[0] > 0:
                examples[v] = x[0].cpu()

    y_true = np.concatenate(ys)
    metrics = {}
    for v in config.EVAL_VIEWS:
        y_pred = np.concatenate(preds_by_view[v])
        metrics[v] = {
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "n": int(len(y_true)),
        }

    counts = np.bincount(y_true)
    n_classes = max(1, int(df["label_idx"].nunique()))
    chance = {
        "uniform": 1.0 / float(n_classes),
        "majority": float(counts.max()) / float(max(1, len(y_true))),
    }
    return {"metrics": metrics, "chance": chance, "examples": examples}


def summarize(result: dict) -> dict:
    m = result["metrics"]
    maj = result["chance"]["majority"]
    orig_acc = m["original"]["acc"]
    orig_f1 = m["original"]["macro_f1"]
    bg_acc = m["background_only"]["acc"]
    denom = orig_acc - maj
    if abs(denom) < 1e-8:
        brs = 0.0
    else:
        brs = float(np.clip((bg_acc - maj) / denom, 0.0, 1.0))

    drop_other = orig_acc - m["swap_other_class"]["acc"]
    drop_same = orig_acc - m["swap_same_class"]["acc"]
    swap_gap = float(drop_other - drop_same)
    return {
        "brs": brs,
        "swap_gap": swap_gap,
        "acc": float(orig_acc),
        "macro_f1": float(orig_f1),
    }
