# Part B — Personal Learning & Viva Preparation Guide

> **Owner:** Part B (RL Trainer) · **Branch:** `partB` · **Status:** Stage 5 (Local implementation & verification complete; ready for Colab GPU run)

---

## 1. Project & Part B Objectives (Plain English)

Our team is building a **Cotton Leaf Disease classifier** (4 classes: `bacterial_blight`, `curl_virus`, `fusarium_wilt`, `healthy`). A common problem in agricultural computer vision is **shortcut learning**: a neural network can look at the soil, lighting, or field background instead of the diseased leaf itself.

To test whether Reinforcement Learning (RL) helps fix this, our team trains **three versions of the exact same ResNet18 classifier** under identical settings:

| Model | Tag | Owner | How It Trains |
| --- | --- | --- | --- |
| **M1** | `baseline` | Part A | Cross-entropy on normal leaf images |
| **M2** | `augce` | Part A | Cross-entropy on background-randomized leaf views (control) |
| **M3** | `rl` | **Part B (You)** | Cross-entropy + RL policy-gradient consistency reward on the same views as M2 |

**The real scientific question is M3 vs. M2:** M2 already sees background-swapped images. Comparing M3 to M2 proves whether the RL reward itself improves background robustness—not just data augmentation.

---

## 2. RL Concepts & Methodology Used

### Why This Is a Contextual Bandit (1-Step MDP)
In classic RL (like Atari or robotics), an action changes the environment state over many steps. In our image classification task, the network sees an image, picks a disease class once, gets a reward, and the episode ends. That is a **one-step MDP**, also called a **contextual bandit**.

- **State ($s_v$):** One normalized $224 \times 224$ RGB view $x_v$ of a leaf (`original`, `bg_swap`, `bg_blur`, or `leaf_only`).
- **Policy ($\pi_\theta(a \mid x_v)$):** Softmax probabilities over the 4 classes from the ResNet18 logits.
- **Action ($a_v$):** A predicted class index sampled from $\pi_\theta(\cdot \mid x_v)$.
- **Why combine Cross-Entropy (CE) + RL?** For plain 1-step classification, CE gives a clean gradient for every class probability, while RL only gets a noisy scalar reward from a single sampled guess. Blending CE + RL (and annealing CE down over training) lets CE teach visual features steadily while RL pushes for cross-view background consistency.

---

## 3. Important Equations & What They Mean

### Reward Function (`part2_rl/rewards.py:4-21`)
$$r_v = \bigl(\mathbb{I}[a_v = y] - \mathbb{I}[a_v \neq y]\bigr) - \beta \cdot \frac{1}{V - 1}\sum_{u \neq v}\mathbb{I}[a_u \neq a_v]$$

- **First term (`+1` or `-1`):** Rewards getting the disease class right.
- **Second term (`-beta * disagree_share`):** Penalizes flipping the prediction when only the background changes (default $\beta = 0.5$).

### Advantage & Baselines (`part2_rl/trainer.py:52-69`)
Raw policy gradients have high variance. Subtracting a baseline $b$ gives the **advantage** $A_v = r_v - b$, which lowers variance without biasing the expected gradient:
- **EMA baseline (`--baseline ema`):** Running average of recent batch rewards ($b_t = 0.9\,b_{t-1} + 0.1\,\bar{r}_t$), initialized to the first batch mean to avoid cold-start bias.
- **Group baseline (`--baseline group --group 4`):** Samples $G$ guesses from the *same* logits for each view and subtracts that view's own mean reward across the $G$ samples:
  $$A_{g,v} = r_{g,v} - \frac{1}{G}\sum_{g'=1}^{G} r_{g',v}$$

### Combined Training Loss — REINFORCE (`part2_rl/trainer.py:83-89`)
$$\mathcal{L} = w_{\text{ce}}(e)\,\mathcal{L}_{\text{CE}} - w_{\text{pg}}\,\mathbb{E}\!\left[\operatorname{sg}(A_v)\,\log \pi_\theta(a_v \mid x_v)\right] - w_{\text{ent}}\,\mathbb{E}\!\left[H(\pi_\theta(\cdot \mid x_v))\right]$$

- $w_{\text{ce}}(e)$ (`ce_weight_for_epoch`, `part2_rl/trainer.py:12-16`) anneals linearly from `1.0` to `ce_final` (`0.3`) over training.
- $\operatorname{sg}(A_v)$ (`.detach()`) stops gradients from flowing through the reward/baseline.
- Entropy bonus ($H$, `ent_w = 0.01`) prevents the policy from becoming overconfident too early.

### Optional PPO Clipped Objective (`part2_rl/trainer.py:90-107`)
With `--algo ppo`, we freeze old log-probabilities $\log \pi_{\text{old}}(a_v \mid x_v)$, actions, and advantages from an initial rollout (`torch.no_grad()`), then run `ppo_epochs = 2` updates using the probability ratio $\rho_v = \exp(\log \pi_\theta - \log \pi_{\text{old}})$ clipped to $[1-\epsilon, 1+\epsilon]$ ($\epsilon = 0.2$):
$$\mathcal{L}_{\text{PG}}^{\text{PPO}} = -\mathbb{E}\!\left[\min\!\left(\rho_v A_v,\; \operatorname{clip}(\rho_v, 1-\epsilon, 1+\epsilon)\,A_v\right)\right]$$

---

## 4. Modules & Functions (Updated Per Stage)

- `part2_rl/rewards.py` *(Implemented & tested in Stage 2)*:
  - `compute_rewards(actions, y, beta=0.5)`: pure vectorized PyTorch function taking sampled actions of shape `(V, B)` (EMA) or `(G, V, B)` (group) and ground-truth labels `(B,)`. Computes `+1/-1` correctness minus `beta` times the fraction of the other `V - 1` views that predicted a different class.
  - `consistency_rate(actions)`: fraction of images where all `V` views predict the exact same class.
- `part2_rl/trainer.py` *(Implemented & tested in Stage 3)*:
  - `ce_weight_for_epoch(epoch, total_epochs, ce_final, ce_start=1.0)`: linearly anneals CE weight from `1.0` to `ce_final` (`0.3`).
  - `RLTrainerConfig`: dataclass holding all RL hyperparameters (`beta`, `ce_final`, `pg_w`, `ent_w`, `baseline`, `group`, `algo`, `ppo_clip`, `ppo_epochs`, `ema_decay`, `grad_clip`).
  - `RLTrainer`: implements `_forward_views`, `_sample_and_advantage` (EMA with first-batch init, or Group baseline sampling `G` actions from a single forward pass), `train_step` (both REINFORCE and clipped PPO), and `train_epoch`.
  - `eval_orig_and_swap(model, loader, device)`: evaluates `val_acc` and `val_macro_f1` on `"original"` plus `val_swap_acc` on `"swap_other_class"` without touching the test split.
- `part2_rl/test_rl.py` *(All 7 tests passing in Stage 3)*: verifies exact rewards, CE annealing, pure-PG learning above chance (`ema` and `group`), positive PG-vs-CE gradient cosine similarity (`> 0.5`), and PPO updates.
- `part2_rl/train_rl.py` *(Upgraded & verified in Stage 4)*:
  - `build_rl_parser(default_tag="rl")`: extends Part A's `make_parser` with RL flags (`--beta`, `--ce-final`, `--pg-w`, `--ent-w`, `--baseline`, `--group`, `--algo`, `--ppo-clip`, `--ppo-epochs`).
  - `save_curves(rows, out_path, title)`: generates a 2×2 `curves.png` plot (Losses, Reward & Consistency, Validation Accuracy/F1 Original vs. Swap, Policy Entropy & CE Weight).
  - `run_rl_training(args, ckpt_path=None, res_dir=None, eval_test=True)`: trains M3 with `AdamW` + `CosineAnnealingLR`, keeps the best `val_macro_f1` plain classifier checkpoint, writes `train_log.csv` + `curves.png`, and evaluates `test` once for `metrics.json` (can disable `eval_test` for ablations).
- `part2_rl/ablate.py` *(Implemented & verified in Stage 5)*:
  - Runs a focused **9-config default grid** covering `ce_final` (`0.0, 0.3, 1.0`), `beta` (`0.0, 0.5`), `baseline` (`ema, group`), and `algo` (`reinforce, ppo`), plus `--full-grid` (24 configs) and `--fast` (3 configs).
  - Calls `run_rl_training(..., eval_test=False)` so ablations **never touch the test split** and saves temporary checkpoints inside `results/part2/tmp_ckpts/` (keeping `checkpoints/` clean for Part C).
  - Writes `results/part2/ablation.csv` and `results/part2/ablation.png`.

---

## 5. Actual Results & Experiments

- **Stage 1 baseline smoke test (local CPU, starter stub):** Passed end-to-end (`[smoke] ALL CHECKS PASSED`, 5m02s) on 100 synthetic images, confirming our local `.venv` works with Part A and Part C before we start modifying `part2_rl/`.
- **Stage 3 unit/math tests (`part2_rl/test_rl.py`):** 7/7 tests passed (20s) — reward math, CE annealing, pure-PG learning above chance (`ema` and `group`), PG-vs-CE gradient cosine similarity `> 0.5`, and PPO updates.
- **Stage 4 upgraded `train_rl.py` verification (local CPU, synthetic data):**
  - `python -m tools.smoke_test`: **PASSED** (`[smoke] ALL CHECKS PASSED`, 5m05s).
  - 5-epoch synthetic run (`--tag rl_synth`): mean reward rose from `-0.4177` (epoch 1) to `+0.2542` (epoch 5), consistency rate rose from `0.1266` to `0.3418` (peak `0.3797` at epoch 3), policy entropy decreased smoothly from `0.9217` to `0.3211`, and `results/rl_synth/curves.png` was visually verified as readable.
- **Stage 5 ablation runner check (`--fast`, local CPU, synthetic data):** **PASSED** (4m32s) — ran `reinforce_ema`, `reinforce_group`, and `ppo_ema`, wrote `results/part2/ablation.csv` and `results/part2/ablation.png` (visually verified as clean and readable), and kept `checkpoints/` free of ablation files.
- *Colab GPU real-data training & ablations:* Pending Phase 3 (Stage 6).

---

## 6. Challenges Encountered & How We Resolved Them

- *Stage 1:* Confirmed `.venv/` is already ignored in `.gitignore`, so local testing stays cleanly outside Git without touching shared root files.

---

## 7. Technical Decisions & Why We Made Them

- **Kept all Part B files inside `part2_rl/`:** Prevents merge conflicts with Part A and Part C under `PROJECT.md`.
- **Plain classifier checkpoints:** Keeping RL logic outside the saved `state_dict` guarantees Part C can load `rl_resnet18.pt` identically to `baseline_resnet18.pt` and `augce_resnet18.pt`.

---

## 8. Potential Viva Questions & Plain-English Answers

1. **Q: Why is this a contextual bandit rather than a full multi-step MDP?**
   **A:** Each image requires one classification decision and immediately returns a reward—our action does not transition us to a new image state.
2. **Q: Why not train purely with RL instead of mixing Cross-Entropy and RL?**
   **A:** Policy gradient estimates gradients by sampling actions and receiving a scalar reward, which has much higher variance than cross-entropy on supervised classification. Mixing CE + RL gives stable feature learning plus an explicit multi-view consistency incentive.
3. **Q: Why do we compare M3 (`rl`) against M2 (`augce`) instead of only M1 (`baseline`)?**
   **A:** M3 sees background-swapped views during training. If we only compared M3 to M1, we wouldn't know whether any improvement came from RL or simply from seeing swapped backgrounds. M2 controls for the augmentation.
4. **Q: What if M3 does not beat M2 on accuracy?**
   **A:** First, Member 1's M1 and M2 already score ~98% on original images, so the real test is background robustness (`swap_gap` and `BRS`). Second, if M3 ties M2, that is still an honest, valid scientific finding because 1-step policy gradient is a noisier cousin of cross-entropy.
