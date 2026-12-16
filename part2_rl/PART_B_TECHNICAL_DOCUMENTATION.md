# Part B — Technical Documentation

> **Component:** `part2_rl/` · **Branch:** `partB` (from `main` `517a799`) · **Status:** Stage 5 (Local implementation & verification complete; ready for Colab GPU run)

---

## 1. Architecture & File Responsibilities

Per `PROJECT.md`, Part B owns **only** `part2_rl/`. Shared files (`config.py`, `common/models.py`, `PROJECT.md`, `requirements.txt`), Part A (`common/{masks,variants,bgbank,discoloration,data}.py`, `part1_data/`), and Part C (`common/{evaluate,gradcam}.py`, `part3_eval/`, `predict.py`, `tools/`) are not modified.

| File | Status | Responsibility |
| --- | --- | --- |
| `part2_rl/__init__.py` | Existing (`main`) | Package marker |
| `part2_rl/train_rl.py` | **Implemented & verified (Stage 4)** | Full CLI trainer (`build_rl_parser`, `save_curves`, `run_rl_training`), plain classifier checkpoint, `train_log.csv`, `metrics.json`, `curves.png` |
| `part2_rl/rewards.py` | **Implemented (Stage 2)** | `compute_rewards(actions, y, beta=0.5)`, `consistency_rate(actions)` |
| `part2_rl/trainer.py` | **Implemented (Stage 3)** | `ce_weight_for_epoch`, `RLTrainerConfig`, `RLTrainer` (REINFORCE/PPO, EMA/Group), `eval_orig_and_swap` |
| `part2_rl/ablate.py` | **Implemented & verified (Stage 5)** | Focused 9-config default sweep (`--full-grid` for 24, `--fast` for 3), val-only (`eval_test=False`), writes `results/part2/ablation.csv` & `ablation.png` |
| `part2_rl/test_rl.py` | **Implemented & passing (Stage 3)** | 7 deterministic tests: rewards, annealing, pure-PG learning, PG/CE gradient alignment, PPO updates |
| `part2_rl/PART_B_COLAB.ipynb` | **Created (Stage 5)** | Ready-to-run Google Colab T4 GPU notebook for real-data M3 training, split parity check, and 9-config ablation |
| `part2_rl/PART_B_VIVA_PREPARATION.md` | **Maintained** | Personal learning guide, equations, and viva Q&A |
| `part2_rl/PART_B_TECHNICAL_DOCUMENTATION.md` | **Maintained** | Technical architecture, commands, schemas, and verification log |
| `part2_rl/PART_B_TO_PART_C_HANDOFF.md` | **Maintained** | Integration and checkpoint handoff guide for Part C |

---

## 2. Part A Integration (Read-Only Dependencies)

- `common.data.load_splits(split)` — reads `data/splits.csv` (`train`, `val`, `test`).
- `common.data.class_names()` — ordered class list matching `label_idx`.
- `common.data.MultiViewDataset(df, kinds, train, seed)` — generates aligned views across `config.TRAIN_VIEWS = ("original", "bg_swap", "bg_blur", "leaf_only")` in train mode (identical random crop/flip/rotation per sample) and deterministic views (`seed + idx`) in eval mode.
- `common.data.make_loader(ds, bs, shuffle, workers)` — PyTorch `DataLoader`.
- `common.models.{build_model, save_checkpoint, load_checkpoint}` — plain classifier construction and checkpoint I/O.
- `part1_data._trainer.{make_parser, seed_all, _eval_split}` — shared fair-comparison CLI parser and seeding.

---

## 3. Environment Setup

- Local Python version: `3.13.7` (Windows).
- Virtual environment: `CV_RL/.venv` (already excluded by `.gitignore`).
- Dependencies: `requirements.txt` (`torch`, `torchvision`, `numpy`, `pillow`, `opencv-python-headless`, `pandas`, `scikit-learn`, `matplotlib`, `scipy`).

```powershell
# From CV_RL/
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Commands & Verification Log

*(Recorded only after actual execution.)*

- **Stage 1 baseline smoke test (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m tools.smoke_test`
  - Result: **PASSED** (`[smoke] ALL CHECKS PASSED`, 5m02s).
  - Baseline stub `train_rl` output (1 epoch, synthetic): `loss=-0.1442`, `rew=-0.3914`, `val_f1=1.0000`, `compare`: `acc=0.9091`, `macro_f1=0.8810`, `brs=0.8571`, `swap_gap=0.7273`.
- **Stage 2 reward unit tests (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m part2_rl.test_rl`
  - Result: **PASSED** (`[test_rl] Stage 2 reward tests passed` — exact reward values, `beta=0`, `V=1`, `(G, V, B)` group shapes, `consistency_rate`).
- **Stage 3 full RL trainer & math tests (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m part2_rl.test_rl`
  - Result: **PASSED** (`[test_rl] ALL RL TESTS PASSED`, 20s — 7/7 tests passing: exact rewards, `beta=0`/`V=1`, group shape, CE annealing, pure-PG above-chance learning for `ema` and `group`, PG-vs-CE cosine similarity `> 0.5`, PPO updates for `ema` and `group`).
- **Stage 4 smoke test with upgraded `train_rl.py` (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m tools.smoke_test`
  - Result: **PASSED** (`[smoke] ALL CHECKS PASSED`, 5m05s).
- **Stage 4 5-epoch synthetic progression check (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m part2_rl.train_rl --epochs 5 --bs 16 --workers 0 --no-pretrained --tag rl_synth`
  - Result: **PASSED** (5m28s). Mean reward rose `-0.4177 -> +0.2542`, consistency rate rose `0.1266 -> 0.3418` (peak `0.3797`), entropy decreased `0.9217 -> 0.3211`, `curves.png` visually verified.
- **Stage 5 fast ablation verification (2026-12-16, local CPU, `CV_RL/.venv`):**
  - Command: `.\.venv\Scripts\python.exe -m part2_rl.ablate --epochs 1 --bs 16 --workers 0 --no-pretrained --fast`
  - Result: **PASSED** (4m32s). Completed `reinforce_ema`, `reinforce_group`, and `ppo_ema`; verified `results/part2/ablation.csv` and `results/part2/ablation.png`; confirmed zero ablation checkpoints written to `checkpoints/`.

---

## 5. Checkpoint, Output Formats & Reproduction Commands

### Output Schemas
- **Checkpoint:** `checkpoints/<tag>_<arch>.pt` (default `checkpoints/rl_resnet18.pt`) with exact keys:
  `state_dict`, `arch`, `classes`, `img_size`, `seed`, `tag`, `method` (`"rl"`).
- **Training log (`results/<tag>/train_log.csv`):**
  `epoch, ce_w, train_loss, ce_loss, pg_loss, entropy, mean_reward, consistency_rate, val_acc, val_macro_f1, val_swap_acc`
- **Test metrics (`results/<tag>/metrics.json`):**
  `tag`, `arch`, `seed`, `method`, `test_acc`, `test_macro_f1`, `classes`, `confusion_matrix`
- **Training curves:** `results/<tag>/curves.png` (2×2 grid: Losses, Reward & Consistency, Val Acc/F1 Original vs. Swap, Entropy & CE Weight)
- **Ablation table (`results/part2/ablation.csv`):**
  `config, ce_final, beta, baseline, algo, best_val_acc, best_val_macro_f1, best_val_swap_acc, final_mean_reward, final_consistency_rate`
- **Ablation chart:** `results/part2/ablation.png` (temporary ablation checkpoints are stored in `results/part2/tmp_ckpts/`, never `checkpoints/`).

### Key CLI Commands (from `CV_RL/` root)
```bash
# 1. Run all 7 RL unit & math sanity tests
python -m part2_rl.test_rl

# 2. Run end-to-end team smoke test on synthetic data
python -m tools.smoke_test

# 3. Train M3 (real data, fair-comparison defaults)
python -m part2_rl.train_rl --arch resnet18 --epochs 8 --bs 32 --lr 3e-4 --seed 42 --tag rl --workers 2

# 4. Run focused 9-config ablation (val-only; add --full-grid for all 24 or --fast for 3)
python -m part2_rl.ablate --arch resnet18 --epochs 4 --bs 32 --lr 3e-4 --seed 42 --workers 2
```

### Google Colab GPU Workflow (`part2_rl/PART_B_COLAB.ipynb`)
1. Upload `part2_rl/PART_B_COLAB.ipynb` to Google Colab (`File -> Upload notebook`).
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run cells 1–9 in order:
   - Clones `CV_RL`, checks out `partB`, installs `requirements.txt`, and runs `part2_rl.test_rl`.
   - Downloads `seroshkarim/cotton-leaf-disease-dataset` using Member 1's exact deterministic folder flattening (`{n:06d}{suffix}`) and runs `part1_data.prepare_data --workers 2`.
   - Enforces **mandatory exact split parity** (Cell 5) against Member 1's `cotton_partA/splits.csv` (uploaded to `/content/member1_splits.csv` or mounted from Google Drive), verifying every image `id`, `path`, `label`, `label_idx`, and `split` matches row-for-row before training M3.
   - Trains M3 (`--epochs 8 --seed 42`) and runs the 9-config ablation (`--epochs 4`).
   - Packages `checkpoints/rl_resnet18.pt`, `data/splits.csv`, `results/rl/`, and `results/part2/` into `cotton_partB_outputs.zip` for Google Drive backup and browser download.

---

## 6. Actual Experiment Results

- *Pending Phase 3 Colab GPU runs.*

---

## 7. Known Limitations & Reproducibility Notes

1. **Unseeded training RNG in Part A's `common/data.py` (line 71):** `MultiViewDataset.__getitem__` uses `np.random.default_rng()` without a seed when `train=True`. Because `common/data.py` is owned by Part A, Part B does not modify it; minor run-to-run training variance may occur even with fixed `--seed`. Validation and test splits (`train=False`) are fully deterministic (`seed + idx`).
2. **One-step bandit RL:** Policy gradient on a static dataset has higher variance than cross-entropy and may tie M2 (`augce`).
