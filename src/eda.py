"""Exploratory analysis of Carinthia-S (SEM defect images + binary masks).

Run from anywhere:  python3 src/eda.py
Writes figures to reports/figures/, per-image features to reports/eda_features.csv
and a text summary to reports/eda_summary.txt.
"""
import hashlib
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "carinthia_s" / "raw" / "data"
FIG = ROOT / "reports" / "figures"
SEED = 0
BLACK_THR = 10          # a column/row counts as "black border" if its max pixel <= this (JPEG noise)
GRID_COLS = 8
NO_DEFECT_CLASS = 6     # SEM misaligned, no defect visible (per dataset description)

lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def trailing_black(profile):
    """Number of consecutive True values at the end of a boolean array."""
    n = 0
    for v in profile[::-1]:
        if not v:
            break
        n += 1
    return n


def overlay(img, mask):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cnts, -1, (255, 0, 0), 2)
    return rgb


def read_img(rel):
    return cv2.imread(str(DATA / rel), cv2.IMREAD_GRAYSCALE)


def read_mask(rel):
    return cv2.imread(str(DATA / rel), cv2.IMREAD_GRAYSCALE) > 127


# --------------------------------------------------------------------------- 1. load + per-image features
def compute_features(df):
    rows = []
    for r in df.itertuples():
        raw = (DATA / r.image_path).read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        mask_raw = cv2.imread(str(DATA / r.mask_path), cv2.IMREAD_GRAYSCALE)
        mask = mask_raw > 127
        f = {"filename": r.filename, "label": r.label, "md5": hashlib.md5(raw).hexdigest()}
        f.update(h=img.shape[0], w=img.shape[1], mask_h=mask.shape[0], mask_w=mask.shape[1])
        f.update(mean=img.mean(), std=img.std(), p1=np.percentile(img, 1), p99=np.percentile(img, 99))

        # black borders on each side (JPEG so allow small values)
        f.update(
            border_right=trailing_black(img.max(axis=0) <= BLACK_THR),
            border_left=trailing_black((img.max(axis=0) <= BLACK_THR)[::-1]),
            border_bottom=trailing_black(img.max(axis=1) <= BLACK_THR),
            border_top=trailing_black((img.max(axis=1) <= BLACK_THR)[::-1]),
        )

        # near-duplicate hash: 16x16 average-hash
        small = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA)
        f["ahash"] = np.packbits(small > small.mean()).tobytes().hex()

        # mask geometry
        area = mask.mean()
        lab, n = ndi.label(mask)
        f.update(mask_area=area, n_components=n)
        if n:
            sizes = ndi.sum(mask, lab, range(1, n + 1))
            ys, xs = np.nonzero(mask)
            f.update(
                largest_comp_frac=sizes.max() / mask.sum(),
                bbox_h=ys.max() - ys.min() + 1,
                bbox_w=xs.max() - xs.min() + 1,
                cy=ys.mean() / mask.shape[0],
                cx=xs.mean() / mask.shape[1],
                touches_edge=float(ys.min() == 0 or xs.min() == 0 or ys.max() == mask.shape[0] - 1 or xs.max() == mask.shape[1] - 1),
            )
        f["mask_soft"] = bool(set(np.unique(mask_raw)) - {0, 255})     # anti-aliased edges, not strictly 0/255
        f["mask_nonzero_frac"] = (mask_raw > 0).mean()
        rows.append(f)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def sample_grid(df, fname, with_mask, per_class=GRID_COLS):
    rng = np.random.default_rng(SEED)
    classes = sorted(df.label.unique())
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.8, len(classes) * 1.9))
    for ax in axes.ravel():
        ax.axis("off")
    for i, c in enumerate(classes):
        sub = df[df.label == c]
        pick = sub.iloc[rng.permutation(len(sub))[:per_class]]
        for j, r in enumerate(pick.itertuples()):
            img = read_img(r.image_path)
            axes[i, j].imshow(overlay(img, read_mask(r.mask_path)) if with_mask else img, cmap="gray")
        axes[i, 0].set_title(f"class {c} (n={len(sub)})", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)


def show_list(df, idxs, titles, fname, ncols=6):
    nrows = int(np.ceil(len(idxs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 2.2), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i, t in zip(axes.ravel(), idxs, titles):
        r = df.loc[i]
        ax.imshow(overlay(read_img(r.image_rel), read_mask(r.mask_rel)))
        ax.set_title(t, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)


def class_boxplot(df, col, fname, title, log=False):
    classes = sorted(df.label.unique())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot([df[df.label == c][col].dropna() for c in classes], tick_labels=[str(c) for c in classes], showfliers=True)
    ax.set_xlabel("class")
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "carinthia-s.csv", sep=";")
    meta["label"] = meta["label"].astype(int)

    # ---- Step 1: integrity
    say("=== 1. Integrity ===")
    missing = [p for p in list(meta.image_path) + list(meta.mask_path) if not (DATA / p).exists()]
    say(f"rows: {len(meta)} | missing files: {len(missing)}")
    feat = compute_features(meta)
    df = meta.merge(feat.drop(columns=["label"]), on="filename")
    df["image_rel"], df["mask_rel"] = df.image_path, df.mask_path
    say(f"image sizes: {df.groupby(['h', 'w']).size().to_dict()} | mask sizes: {df.groupby(['mask_h', 'mask_w']).size().to_dict()}")
    say(f"masks with soft (non 0/255) edge values: {int(df.mask_soft.sum())} -> we binarise at >127")
    odd = df[(df.mask_nonzero_frac - df.mask_area).abs() > 0.01]
    say(f"masks where faint non-zero pixels cover >1% of the image beyond the >127 mask: {len(odd)} {odd.filename.tolist()[:5]}")
    dup_exact = df[df.duplicated("md5", keep=False)]
    dup_near = df[df.duplicated("ahash", keep=False)]
    say(f"exact duplicate files: {len(dup_exact)} images in {dup_exact.md5.nunique()} groups")
    say(f"near-duplicate (16x16 average hash) images: {len(dup_near)} in {dup_near.ahash.nunique()} groups")
    conflicts = dup_exact.groupby("md5").label.nunique()
    say(f"exact-duplicate groups with conflicting labels: {int((conflicts > 1).sum())}")
    confirmed = 0
    for _, g in dup_near.groupby("ahash"):
        a, b = (read_img(x).astype(float) for x in g.image_path.iloc[:2])
        confirmed += np.abs(a - b).mean() < 2.0
    say(f"  of those hash groups, truly near-identical (mean abs pixel diff < 2): {confirmed} "
        f"(the 16x16 hash is coarse, so the rest are just similar-looking images)")

    # ---- Step 2: class distribution
    say("\n=== 2. Class distribution ===")
    counts = df.label.value_counts().sort_index()
    say(pd.DataFrame({"n": counts, "pct": (100 * counts / len(df)).round(2)}).to_string())
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_yscale("log")
    for x, v in zip(counts.index.astype(str), counts.values):
        ax.text(x, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("class")
    ax.set_ylabel("images (log)")
    ax.set_title("Carinthia-S class distribution")
    fig.tight_layout()
    fig.savefig(FIG / "class_counts.png", dpi=110)
    plt.close(fig)

    # ---- Step 3: intensity statistics
    say("\n=== 3. Image intensity by class ===")
    say(df.groupby("label")[["mean", "std", "p1", "p99"]].agg(["mean", "std"]).round(1).to_string())
    class_boxplot(df, "mean", "intensity_mean_by_class.png", "Mean pixel intensity per image")

    # ---- Step 4: borders (possible shortcut for class 6)
    say("\n=== 4. Black borders ===")
    for side in ("right", "left", "top", "bottom"):
        say(f"border_{side} width by class:\n" + pd.crosstab(df.label, df[f"border_{side}"]).to_string())
    is6 = df.label == NO_DEFECT_CLASS
    tab = pd.DataFrame({
        "n_images": df.groupby("border_right").size(),
        "n_class6": df[is6].groupby("border_right").size(),
    }).fillna(0).astype(int)
    tab["pct_of_width_that_is_class6"] = (100 * tab.n_class6 / tab.n_images).round(1)
    say("\nright-border width vs class 6:\n" + tab.to_string())
    best = max(
        ((w, ((df[is6].border_right == w).mean() + (df[~is6].border_right != w).mean()) / 2) for w in df.border_right.unique()),
        key=lambda t: t[1],
    )
    say(f"best single-width rule for class 6: 'border == {best[0]}' -> balanced accuracy {best[1]:.3f} (0.5 = useless, 1.0 = perfect shortcut)")
    say("Only the right border is ever black (left/top/bottom are always 0). Crop it before training either way.")

    # ---- Step 5: example grids
    sample_grid(df, "grid_images.png", with_mask=False)
    sample_grid(df, "grid_overlay.png", with_mask=True)
    say("\n=== 5. Saved grid_images.png and grid_overlay.png ===")

    # ---- Step 6: mask statistics
    say("\n=== 6. Mask statistics ===")
    empty = df[df.mask_area == 0]
    say(f"empty masks per class: {empty.label.value_counts().sort_index().to_dict()}")
    ne = df[df.mask_area > 0]
    area = ne.groupby("label").mask_area.describe()[["min", "25%", "50%", "75%", "max"]] * 100
    say("mask area (% of image) per class, non-empty masks:\n" + area.round(2).to_string())
    say("number of connected components per mask:\n" + ne.groupby("label").n_components.describe()[["min", "50%", "max"]].to_string())
    say(f"masks touching the image edge: {ne.groupby('label').touches_edge.mean().round(2).to_dict()}")
    off = np.hypot(ne.cy - 0.5, ne.cx - 0.5)
    say("centroid offset from image centre (fraction of image side), median per class: "
        + off.groupby(ne.label).median().round(3).to_dict().__repr__())
    class_boxplot(ne, "mask_area", "mask_area_by_class.png", "Mask area (fraction of image)", log=True)
    say(f"masks below 0.5% of the image: {int((ne.mask_area < 0.005).sum())} | above 50%: {int((ne.mask_area > 0.5).sum())}")

    # ---- Step 7: mask quality - look at the extremes and oddities
    say("\n=== 7. Extremes for manual inspection ===")
    picks, titles = [], []
    for name, sel in [
        ("smallest", ne.nsmallest(6, "mask_area")),
        ("largest", ne.nlargest(6, "mask_area")),
        ("most components", ne.nlargest(6, "n_components")),
        (f"class {NO_DEFECT_CLASS} non-empty", df[is6 & (df.mask_area > 0)]),
    ]:
        for i, r in sel.iterrows():
            picks.append(i)
            titles.append(f"{name}\nc{r.label} {r.mask_area * 100:.2f}% n={int(r.n_components)}")
    show_list(df, picks, titles, "mask_extremes.png")
    say(f"Saved mask_extremes.png ({len(picks)} images)")
    say(f"class {NO_DEFECT_CLASS} non-empty masks: {df[is6 & (df.mask_area > 0)].filename.tolist()}")

    # ---- Step 8: simple per-class feature summary (before any model)
    say("\n=== 8. Per-class feature summary ===")
    cols = ["mean", "std", "mask_area", "n_components", "bbox_h", "bbox_w"]
    say(df.groupby("label")[cols].median().round(3).to_string())

    # ---- Step 9: what a stratified split would look like
    say("\n=== 9. Split planning: images per class per fold (stratified, K=4) ===")
    rng = np.random.default_rng(SEED)
    fold = np.empty(len(df), int)
    for c in counts.index:
        idx = np.flatnonzero(df.label.values == c)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % 4
    say(pd.crosstab(df.label, fold).to_string())
    say("Classes with fewer than ~20 images will have per-class metrics too noisy to trust; report them separately.")

    df.drop(columns=["md5", "ahash", "image_rel", "mask_rel"]).to_csv(ROOT / "reports" / "eda_features.csv", index=False)
    (ROOT / "reports" / "eda_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
