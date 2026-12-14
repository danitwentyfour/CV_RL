# Cotton Leaf Project

## Contract

```
RUN: from project root as modules, e.g. python -m part1_data.prepare_data. Every package dir has __init__.py.

config.py: ROOT, RAW_DIR=data/raw, CACHE_DIR=data/cache224, MASK_DIR=data/masks224, BG_DIR=data/bg_bank,
  SPLITS_CSV=data/splits.csv, DISC_CSV=data/discoloration.csv, CKPT_DIR=checkpoints, RESULTS_DIR=results,
  IMG_SIZE=224, SEED=42, GRAY_RGB=(124,116,104), IMAGENET_MEAN, IMAGENET_STD,
  TRAIN_VIEWS=("original","bg_swap","bg_blur","leaf_only"),
  EVAL_VIEWS=("original","leaf_only","background_only","swap_other_class","swap_same_class")

data/splits.csv: id, path, img, mask, label, label_idx, split(train/val/test), group, mask_ok, mask_frac
  img/mask are paths relative to ROOT (224px jpg / png with 255 = leaf). Use df["mask"], never df.mask.
data/discoloration.csv: id, disc_frac (0..1 of leaf area), disc_path (png, 255 = discolored pixel)

common/data.py
  load_splits(split=None) -> DataFrame; class_names() -> list[str]
  read_rgb(rel) -> uint8 HxWx3; read_mask(rel) -> uint8 HxW in {0,1}
  MultiViewDataset(df, kinds, train, seed) -> item = {"views": {kind: float32 3x224x224 normalized}, "y": int, "id": str}
    in train mode ONE random crop/flip/rotation is applied identically to all views of a sample
  make_loader(ds, bs, shuffle, workers)
common/variants.py: make_view(kind, rgb, mask, bg_bank, rng) -> uint8 rgb; kinds = TRAIN_VIEWS + EVAL_VIEWS
common/bgbank.py: build_bg_bank(train_df) (TRAIN images only, cached in BG_DIR); load_bg_bank()
common/discoloration.py: discoloration(rgb, mask) -> (disc_mask uint8 {0,1}, disc_frac float)
common/models.py
  build_model(arch in resnet18/resnet50/efficientnet_b0, num_classes, pretrained) -> nn.Module returning logits (B,C)
  save_checkpoint(path, model, arch, classes, seed, tag, method); load_checkpoint(path) -> (model, ck)
  checkpoint = dict(state_dict, arch, classes, img_size, seed, tag, method), file checkpoints/<tag>_<arch>.pt
  tags: baseline, augce, rl. Checkpoints are plain classifiers: the RL trainer keeps any extra parts out of them.
common/evaluate.py: evaluate_variants(model, df, device, seed) -> {metrics:{view:{acc,macro_f1,n}}, chance:{uniform,majority}, examples}
  summarize(result) -> {brs, swap_gap, acc, macro_f1}
common/gradcam.py: gradcam(model, x, class_idx) -> HxW map; leaf_attention(cam, mask); lesion_attention(cam, disc_mask)

FAIR-COMPARISON RULE: every trainer takes the same args and defaults:
  --arch resnet18 --epochs 8 --bs 32 --lr 3e-4 --seed 42 --tag X --workers 2 --no-pretrained
  AdamW + cosine schedule, best val macro-F1 checkpoint kept, ImageNet init. Test split never touched in training, tuning or reward.
  Outputs: results/<tag>/train_log.csv and results/<tag>/metrics.json (test acc, macro-F1, confusion matrix).

METRICS (defined once)
  Background Reliance Score = clip((bg_only_acc - majority_chance) / (orig_acc - majority_chance), 0, 1)
  Swap gap = accuracy drop with other-class background minus drop with same-class background
  Robustness gap = original accuracy minus accuracy on shifted sets
  Grad-CAM leaf enrichment = share of CAM mass inside leaf / leaf area share
  Lesion enrichment = share of CAM mass on discolored pixels / discolored area share

RESULTS LAYOUT: results/<tag>/ per model, results/final/ for the comparison, results/part<N>/ for part-specific outputs.
```

## Ownership

| Owner | Files |
| --- | --- |
| Part A | `common/{masks,variants,bgbank,discoloration,data}.py`, `part1_data/`, `tools/make_synthetic_data.py` |
| Part B | `part2_rl/` |
| Part C | `common/{evaluate,gradcam}.py`, `part3_eval/`, `predict.py`, `tools/` (excluding `make_synthetic_data.py`) |
| Shared (frozen) | `config.py`, `common/models.py`, `PROJECT.md`, `requirements.txt` |

## Merge rules

1. One person runs Prompt 0 and pushes to `main`. Everyone then works on branch `partA`, `partB` or `partC`.
2. Edit only your own directories. Changing the contract needs all three of you and a pull request labelled `contract`.
3. Prompt 0 ships small working versions of everything, so each part runs end to end from day 1. Your part replaces its stubs in place with the same signatures.
4. `python -m tools.smoke_test` must pass before every merge.
5. Rebuild or fix a part by re-running its prompt with the latest zip attached. Each prompt says to touch only its own files.
