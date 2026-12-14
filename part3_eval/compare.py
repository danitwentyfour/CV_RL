import pandas as pd
import torch

import config
from common.data import load_splits
from common.evaluate import evaluate_variants, summarize
from common.models import load_checkpoint


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = load_splits("test")
    rows = []
    for p in sorted(config.CKPT_DIR.glob("*.pt")):
        model, ck = load_checkpoint(p)
        res = evaluate_variants(model, test_df, device, seed=ck.get("seed", config.SEED))
        s = summarize(res)
        rows.append({
            "tag": ck.get("tag", p.stem),
            "arch": ck.get("arch", "unknown"),
            "seed": ck.get("seed", config.SEED),
            "method": ck.get("method", "unknown"),
            "acc": round(s["acc"], 4),
            "macro_f1": round(s["macro_f1"], 4),
            "brs": round(s["brs"], 4),
            "swap_gap": round(s["swap_gap"], 4),
        })

    out_dir = config.RESULTS_DIR / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
