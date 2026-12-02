"""Carinthia-S dataset, fold logic, augmentation and class-balanced sampler.

Splits: fold 0 is the locked test set. get_split(val_fold=k) validates on fold k (1-3) and trains on
the other two of folds 1-3; get_split(val_fold=None) trains on all of folds 1-3 (final model).
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "carinthia_s" / "raw" / "data"
SPLITS = ROOT / "data" / "splits.csv"
BLACK_THR = 10     # same definition of "black border column" as eda.py
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_split(val_fold=None, test=False):
    """Return (train_df, eval_df). eval_df is the test fold if test=True, else the validation fold (None -> empty)."""
    df = pd.read_csv(SPLITS)
    dev = df[df.fold != 0]
    if test:
        return dev, df[df.fold == 0]
    if val_fold is None:
        return dev, df.iloc[0:0]
    assert val_fold in (1, 2, 3), "val_fold must be 1, 2 or 3 (fold 0 is the locked test set)"
    return dev[dev.fold != val_fold], dev[dev.fold == val_fold]


def fix_border(img):
    """Replace black right-edge columns (column max <= BLACK_THR) with the last real column.

    Known limitation: this only catches ~10% of images. Most images keep a 2-3 px dark strip (column mean ~5 with a few
    brighter pixels), whose width is a class-6 cue (2 px on most class 6 images, 3 px elsewhere). Neutralising the strip at
    inference on validation folds did not change class 6 recall/precision, so the trained models do not rely on it.
    Overwriting the last 3 columns for every image would remove it, but the trained weights depend on the current behaviour.
    """
    dark = img.max(axis=0) <= BLACK_THR
    w = 0
    while w < len(dark) and dark[-1 - w]:
        w += 1
    if 0 < w < img.shape[1]:
        img = img.copy()
        img[:, -w:] = img[:, -w - 1 : -w]
    return img


def train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def eval_transform():
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class CarinthiaS(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = fix_border(cv2.imread(str(DATA / r.image_path), cv2.IMREAD_GRAYSCALE))
        mask = (cv2.imread(str(DATA / r.mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)  # some masks are RGB(A) on disk
        out = self.transform(image=np.repeat(img[..., None], 3, axis=2), mask=mask)   # grey -> 3 channels for the pretrained encoder
        return {"image": out["image"], "mask": out["mask"].float().unsqueeze(0), "label": int(r.label), "filename": r.filename}


def make_sampler(df, power=0.5):
    """WeightedRandomSampler with per-image weight 1/count(class)**power (0.5 = inverse sqrt frequency)."""
    counts = df.label.map(df.label.value_counts()).to_numpy()
    w = 1.0 / counts**power
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True)


def make_loaders(val_fold=None, test=False, batch_size=8, num_workers=4, seed=0):
    train_df, eval_df = get_split(val_fold, test)
    g = torch.Generator().manual_seed(seed)
    sampler = make_sampler(train_df)
    sampler.generator = g
    train_dl = DataLoader(CarinthiaS(train_df, train_transform()), batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, drop_last=True, pin_memory=True)
    eval_dl = DataLoader(CarinthiaS(eval_df, eval_transform()), batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True) if len(eval_df) else None
    return train_dl, eval_dl


if __name__ == "__main__":      # smoke test: python src/dataset.py
    for vf in (1, 2, 3):
        tr, ev = get_split(vf)
        print(f"val_fold={vf}: train {len(tr)} val {len(ev)} | train per class {tr.label.value_counts().sort_index().to_dict()}"
              f" | val per class {ev.label.value_counts().sort_index().to_dict()}")
    train_dl, val_dl = make_loaders(val_fold=1, num_workers=0)
    seen = np.zeros(7, int)
    for b in train_dl:
        for l in b["label"].tolist():
            seen[l] += 1
    print("classes drawn in one epoch (sampler):", dict(enumerate(seen[1:], 1)))
    b = next(iter(train_dl))
    print("batch:", b["image"].shape, b["image"].dtype, b["mask"].shape, b["mask"].unique().tolist())
    raw = cv2.imread(str(DATA / train_dl.dataset.df.image_path[0]), 0)
    print("border fix: columns <=BLACK_THR before/after:", int((raw.max(0) <= BLACK_THR).sum()), int((fix_border(raw).max(0) <= BLACK_THR).sum()))
