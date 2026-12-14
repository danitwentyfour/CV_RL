from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache224"
MASK_DIR = ROOT / "data" / "masks224"
BG_DIR = ROOT / "data" / "bg_bank"
SPLITS_CSV = ROOT / "data" / "splits.csv"
DISC_CSV = ROOT / "data" / "discoloration.csv"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

IMG_SIZE = 224
SEED = 42
GRAY_RGB = (124, 116, 104)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN_VIEWS = ("original", "bg_swap", "bg_blur", "leaf_only")
EVAL_VIEWS = ("original", "leaf_only", "background_only", "swap_other_class", "swap_same_class")
