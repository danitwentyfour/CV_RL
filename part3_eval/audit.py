import argparse
import json
import numpy as np
import torch

import config
from common.data import MultiViewDataset, load_splits, read_mask
from common.evaluate import evaluate_variants, summarize
from common.gradcam import gradcam, leaf_attention
from common.models import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-cam", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(args.ckpt)
    df = load_splits(args.split)

    res = evaluate_variants(model, df, device, seed=ck.get("seed", config.SEED))
    summary = summarize(res)

    ds = MultiViewDataset(df.head(args.max_cam), kinds=("original",), train=False, seed=config.SEED)
    leaf_atts = []
    model = model.to(device)
    for i in range(len(ds)):
        item = ds[i]
        x = item["views"]["original"].unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1).item())
        cam = gradcam(model, x, pred)
        mask = read_mask(df.iloc[i]["mask"])
        leaf_atts.append(leaf_attention(cam, mask))

    out_dir = config.RESULTS_DIR / f"{args.tag}_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": args.tag,
        "split": args.split,
        "summary": summary,
        "metrics": res["metrics"],
        "chance": res["chance"],
        "mean_leaf_enrichment": float(np.mean(leaf_atts)) if leaf_atts else 0.0,
    }
    with open(out_dir / "audit.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[audit:{args.tag}] acc={summary['acc']:.4f} brs={summary['brs']:.4f} swap_gap={summary['swap_gap']:.4f}")


if __name__ == "__main__":
    main()
