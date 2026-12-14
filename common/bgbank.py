import shutil
import cv2
import pandas as pd

import config
from common.data import read_mask, read_rgb
from common.variants import background_of

_CACHE = None


def build_bg_bank(train_df: pd.DataFrame) -> dict:
    global _CACHE
    if "split" in train_df.columns:
        train_df = train_df[train_df["split"] == "train"]
    if config.BG_DIR.exists():
        shutil.rmtree(config.BG_DIR)
    config.BG_DIR.mkdir(parents=True, exist_ok=True)
    for _, row in train_df.iterrows():
        rgb = read_rgb(row["img"])
        mask = read_mask(row["mask"])
        bg = background_of(rgb, mask)
        out_dir = config.BG_DIR / str(row["label"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{row['id']}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    _CACHE = None
    return load_bg_bank()


def load_bg_bank() -> dict:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    bank = {}
    if not config.BG_DIR.exists():
        _CACHE = bank
        return bank
    for cls_dir in sorted(p for p in config.BG_DIR.iterdir() if p.is_dir()):
        imgs = []
        for img_path in sorted(cls_dir.glob("*.jpg")):
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if imgs:
            bank[cls_dir.name] = imgs
    _CACHE = bank
    return bank
