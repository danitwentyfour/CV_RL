# Part B → Part C Integration & Handoff Guide

> **From:** Part B (`part2_rl/`, branch `partB`) · **To:** Part C (`part3_eval/`, `common/{evaluate,gradcam}.py`, `predict.py`, `tools/`) · **Status:** Stage 5 (Local implementation & verification complete; ready for Colab GPU run)

---

## 1. What Part B Delivers

Part B implements and trains **Model M3 (`rl`)**—the exact same `resnet18` architecture as Member 1's M1 (`baseline`) and M2 (`augce`), trained with Cross-Entropy + Policy-Gradient consistency correction.

**Important for Part C:** You do **not** need to import anything from `part2_rl/` to evaluate or run inference on M3. The saved checkpoint is a plain classifier identical in format to M1 and M2.

---

## 2. Files & Artifacts Part C Needs

| Artifact | Path | Notes |
| --- | --- | --- |
| **Primary M3 checkpoint** | `checkpoints/rl_resnet18.pt` | Seed `42`, `tag="rl"`, `method="rl"`, plain `resnet18` weights |
| **Extra seeds (if run)** | `checkpoints/rl_s43_resnet18.pt`, `checkpoints/rl_s44_resnet18.pt` | Same `method="rl"`, distinct `seed` and `tag` |
| **Training log** | `results/rl/train_log.csv` | Per-epoch loss, reward, consistency, val accuracy |
| **Test metrics** | `results/rl/metrics.json` | Test accuracy, macro-F1, confusion matrix on `test` split |
| **Training curves** | `results/rl/curves.png` | Summary plot of M3 training |

*(Ablation checkpoints are intentionally kept out of `checkpoints/`—under `results/part2/tmp_ckpts/`—so `part3_eval/compare.py` will not accidentally evaluate ablation runs.)*

---

## 3. Setup & How Part C Loads & Evaluates M3

Install the shared project dependencies from the repo root (no extra packages are required for M3):
```bash
pip install -r requirements.txt
```

```python
from common.models import load_checkpoint

model, ck = load_checkpoint("checkpoints/rl_resnet18.pt")
# ck keys: state_dict, arch, classes, img_size, seed, tag, method
assert ck["method"] == "rl"
```

CLI integration examples:
```bash
python -m part3_eval.audit --ckpt checkpoints/rl_resnet18.pt --tag rl --split test
python -m part3_eval.compare
python -m predict --ckpt checkpoints/rl_resnet18.pt --image <path/to/leaf.jpg>
```

---

## 4. Dataset & Split Parity Requirement

For paired statistical tests in `part3_eval/compare.py` (McNemar test and paired bootstrap 95% CI comparing M3 vs. M2), all three checkpoints (`baseline_resnet18.pt`, `augce_resnet18.pt`, `rl_resnet18.pt`) **must** be evaluated on the exact same `data/splits.csv` generated from `seroshkarim/cotton-leaf-disease-dataset`.

---

## 5. Current Handoff Status & Checklist for Part C

- [x] Part B implementation complete and verified locally (`part2_rl/test_rl.py` 7/7 passing, `tools/smoke_test.py` passing, 5-epoch synthetic progression & `--fast` ablation verified)
- [ ] `partB` branch pushed to `origin`
- [ ] Real-data `checkpoints/rl_resnet18.pt` trained on Colab T4 GPU and shared
- [ ] Part C runs `part3_eval.audit --ckpt checkpoints/rl_resnet18.pt --tag rl`
- [ ] Part C runs `part3_eval.compare` with M1, M2, and M3 checkpoints in `checkpoints/`
- [ ] Part C runs `part3_eval.discoloration_agreement` and optional `part3_eval.eval_external`
