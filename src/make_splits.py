"""Validate the Carinthia-S table and write a stratified 4-fold split to data/splits.csv.

Fold roles used everywhere else: fold 0 = test (locked), fold 1 = validation, folds 2-3 = train.
K=4 because the rarest class (5) has only 4 images; StratifiedKFold needs >= K per class.

Run:  .venv/bin/python src/make_splits.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "carinthia_s" / "raw" / "data"
OUT = ROOT / "data" / "splits.csv"
K = 4
SEED = 0
ROLE = {0: "test", 1: "val", 2: "train", 3: "train"}
VALID_LABELS = {1, 2, 3, 4, 5, 6}


def validate(df):
    assert list(df.columns) == ["image_path", "mask_path", "filename", "label"], f"unexpected columns {list(df.columns)}"
    assert df.notna().all().all(), "missing values in CSV"
    assert df.filename.is_unique, "duplicate filenames"
    assert set(df.label) <= VALID_LABELS, f"unexpected labels {set(df.label) - VALID_LABELS}"
    missing = [p for p in list(df.image_path) + list(df.mask_path) if not (DATA / p).exists()]
    assert not missing, f"{len(missing)} missing files, e.g. {missing[:3]}"
    counts = df.label.value_counts()
    assert counts.min() >= K, f"class {counts.idxmin()} has {counts.min()} images, need >= K={K}"


def main():
    df = pd.read_csv(DATA / "carinthia-s.csv", sep=";")
    validate(df)
    print(f"table OK: {len(df)} rows, classes {sorted(df.label.unique())}")

    df["fold"] = -1
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    for fold, (_, idx) in enumerate(skf.split(df, df.label)):
        df.loc[df.index[idx], "fold"] = fold
    df["role"] = df.fold.map(ROLE)

    # post-split checks
    assert (df.fold >= 0).all() and df.filename.is_unique
    per_fold = pd.crosstab(df.label, df.fold)
    assert (per_fold > 0).all().all(), "a class is missing from a fold"
    print("\nimages per class per fold:\n" + per_fold.to_string())
    print("\nimages per class per role:\n" + pd.crosstab(df.label, df.role)[["train", "val", "test"]].to_string())

    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
