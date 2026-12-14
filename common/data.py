import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

import config


def load_splits(split: str = None) -> pd.DataFrame:
    df = pd.read_csv(config.SPLITS_CSV)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def class_names() -> list[str]:
    df = pd.read_csv(config.SPLITS_CSV)
    ordered = df[["label", "label_idx"]].drop_duplicates().sort_values("label_idx")
    return ordered["label"].tolist()


def read_rgb(rel) -> np.ndarray:
    path = config.ROOT / str(rel)
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(rel) -> np.ndarray:
    path = config.ROOT / str(rel)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return (m > 127).astype(np.uint8)


class MultiViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, kinds, train: bool = False, seed: int = config.SEED):
        self.df = df.reset_index(drop=True)
        self.kinds = tuple(kinds)
        self.train = bool(train)
        self.seed = int(seed)
        self._bg_bank = None
        self._needs_bg = any(
            k in ("bg_swap", "swap_other_class", "swap_same_class") for k in self.kinds
        )

    def _get_bg_bank(self):
        if self._bg_bank is None and self._needs_bg:
            from common.bgbank import load_bg_bank
            self._bg_bank = load_bg_bank()
        return self._bg_bank

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        from common.variants import make_view

        row = self.df.iloc[idx]
        rgb = read_rgb(row["img"])
        mask = read_mask(row["mask"])
        bg_bank = self._get_bg_bank()

        if self.train:
            rng = np.random.default_rng()
            t_dummy = torch.empty((3, rgb.shape[0], rgb.shape[1]))
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                t_dummy, scale=(0.8, 1.0), ratio=(0.9, 1.1)
            )
            do_hflip = bool(rng.random() < 0.5)
            do_vflip = bool(rng.random() < 0.5)
            angle = float(rng.uniform(-20.0, 20.0))
        else:
            rng = np.random.default_rng(self.seed + idx)

        views = {}
        for kind in self.kinds:
            v_rgb = make_view(kind, rgb, mask, bg_bank, rng, label=row["label"])
            t = torch.from_numpy(v_rgb).permute(2, 0, 1).float() / 255.0
            if self.train:
                t = TF.resized_crop(
                    t, i, j, h, w, [config.IMG_SIZE, config.IMG_SIZE],
                    interpolation=InterpolationMode.BILINEAR, antialias=True
                )
                if do_hflip:
                    t = TF.hflip(t)
                if do_vflip:
                    t = TF.vflip(t)
                t = TF.rotate(t, angle, interpolation=InterpolationMode.BILINEAR)
            elif t.shape[1] != config.IMG_SIZE or t.shape[2] != config.IMG_SIZE:
                t = TF.resize(
                    t, [config.IMG_SIZE, config.IMG_SIZE],
                    interpolation=InterpolationMode.BILINEAR, antialias=True
                )
            t = TF.normalize(t, config.IMAGENET_MEAN, config.IMAGENET_STD)
            views[kind] = t

        return {"views": views, "y": int(row["label_idx"]), "id": str(row["id"])}


def make_loader(ds: Dataset, bs: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
