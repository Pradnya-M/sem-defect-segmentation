"""Qualitative results on the locked test fold (fold 0): image | ground truth | prediction, with class and measurements.

  .venv/bin/python src/visualize_test.py --ckpt runs/mt_r18_final/last.pt --confirm

Uses the same model, class-6 gate and min component area as test_pipeline.py; nothing is re-tuned here.
Writes PNG galleries to results/test_fold0/ : class_<c>_examples_*.png (random examples per class, seed 0),
misclassified_*.png (every wrong class prediction) and worst_dice_*.png (lowest-Dice defect images).
Yellow boxes are the bounding box of the largest component. Measurements are in pixels.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from dataset import DATA, SPLITS, fix_border
from eval_measure import NO_DEFECT_CLASS, predict
from measure import measure_mask, summarize_image

ROOT = Path(__file__).resolve().parents[1]
GT_COLOR, PRED_COLOR = "#00e676", "#ff3b30"
NO_DEFECT_MSG = "No defect visible in image.\nPossible SEM misalignment.\nRe-image recommended."
ROWS_PER_FIG = 4
EXAMPLES_PER_CLASS = 4


def describe(s):
    """Text lines for an image-level measurement summary (see measure.summarize_image)."""
    if s["n_comp"] == 0:
        return "no defect mask"
    extra = f" ({s['n_comp']} components)" if s["n_comp"] > 1 else ""
    return f"area {s['area']} px, diameter {s['eq_diam']:.1f} px{extra}\nbox x={s['x']} y={s['y']} w={s['w']} h={s['h']}"


def panel(ax, img, mask, color, summary, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if mask.any():
        ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([color]), alpha=0.4)
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=0.8)
    if summary is not None and summary["n_comp"] > 0:
        ax.add_patch(Rectangle((summary["x"], summary["y"]), summary["w"], summary["h"], fill=False, edgecolor="yellow", linewidth=1.2))
    ax.set_title(title, fontsize=8, loc="left")
    ax.axis("off")


def gallery(items, path_stem, out_dir):
    """Save items as one or more PNGs with ROWS_PER_FIG rows each: image | ground truth | prediction."""
    for k in range(0, len(items), ROWS_PER_FIG):
        chunk = items[k:k + ROWS_PER_FIG]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(13, 4.7 * len(chunk)), squeeze=False)
        for row, it in zip(axes, chunk):
            gated = it["pred_class"] == NO_DEFECT_CLASS
            ok = "correct" if it["pred_class"] == it["label"] else "WRONG"
            panel(row[0], it["img"], np.zeros_like(it["gt"]), GT_COLOR, None, f"image | true class {it['label']} | {it['filename'][:8]}")
            panel(row[1], it["img"], it["gt"], GT_COLOR, it["gt_s"], f"ground truth\n{describe(it['gt_s'])}")
            tail = NO_DEFECT_MSG if gated else describe(it["pr_s"]) + (f"\nDice {it['dice']:.3f}" if it["gt"].any() else "")
            panel(row[2], it["img"], it["pred"] if not gated else np.zeros_like(it["pred"]), PRED_COLOR, it["pr_s"],
                  f"prediction | predicted class {it['pred_class']} ({ok})\n{tail}")
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.3)      # keep the multi-line titles clear of the row above
        suffix = f"_{k // ROWS_PER_FIG + 1}" if len(items) > ROWS_PER_FIG else ""
        fig.savefig(out_dir / f"{path_stem}{suffix}.png", dpi=100)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mt_r18_final/last.pt")
    ap.add_argument("--min-area", type=int, default=25)
    ap.add_argument("--confirm", action="store_true", help="required: fold 0 is the locked test set")
    args = ap.parse_args()
    if not args.confirm:
        raise SystemExit("Fold 0 is the locked test set. Re-run with --confirm to use it.")

    out_dir = ROOT / "results" / "test_fold0"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = pd.read_csv(SPLITS).set_index("filename").image_path

    items = []
    for p in predict(ROOT / args.ckpt, test=True):
        tp = int((p["pred"] & p["gt"]).sum())
        gated = p["pred_class"] == NO_DEFECT_CLASS     # class 6 gate: no measurements when the classifier says "no visible defect"
        items.append(dict(p, img=fix_border(cv2.imread(str(DATA / paths[p["filename"]]), cv2.IMREAD_GRAYSCALE)),
                          gt_s=summarize_image(measure_mask(p["gt"], args.min_area)),
                          pr_s=summarize_image([] if gated else measure_mask(p["pred"], args.min_area)),
                          dice=2 * tp / max(2 * tp + int((p["pred"] & ~p["gt"]).sum()) + int((~p["pred"] & p["gt"]).sum()), 1)))
    print(f"{len(items)} test images")

    rng = np.random.default_rng(0)
    for c in range(1, 7):
        members = [it for it in items if it["label"] == c]
        pick = rng.choice(len(members), size=min(EXAMPLES_PER_CLASS, len(members)), replace=False)
        gallery([members[i] for i in pick], f"class_{c}_examples", out_dir)

    wrong = [it for it in items if it["pred_class"] != it["label"]]
    gallery(wrong, "misclassified", out_dir)
    defects = sorted((it for it in items if it["label"] != NO_DEFECT_CLASS), key=lambda it: it["dice"])
    gallery(defects[:8], "worst_dice", out_dir)
    print(f"{len(wrong)} misclassified, worst 8 Dice: {[round(it['dice'], 3) for it in defects[:8]]}")
    print("saved:", *sorted(f.name for f in out_dir.glob("*.png")), sep="\n  ")


if __name__ == "__main__":
    main()
