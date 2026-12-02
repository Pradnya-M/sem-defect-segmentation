"""Compare defect measurements from predicted masks with the same measurements on ground-truth masks (stage 3).

  .venv/bin/python src/eval_measure.py --ckpt runs/mt_r18/best.pt --val-fold 1

The multi-task model gives mask and class. If the class head says 6 (no visible defect), no measurements are made.
Ground truth is measured with the same function, so errors come from the mask only. Everything is in pixels.
For each --min-area the script prints per-class errors on the largest component (area, equivalent diameter,
bounding-box IoU) plus component-count agreement. Develop on a validation fold; the locked test fold is not used here.
Outputs: reports/measurements_val<fold>.csv (per image, chosen min_area), reports/figures/measure_area_scatter.png.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd
import segmentation_models_pytorch as smp
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import make_loaders
from measure import box_iou, measure_mask, summarize_image

ROOT = Path(__file__).resolve().parents[1]
NO_DEFECT_CLASS = 6
MIN_AREAS = [0, 10, 25, 50, 100]
SMALL_AREA_FRAC = 0.005


@torch.no_grad()
def predict(ckpt, val_fold=None, test=False, device="cuda"):
    """-> list of dicts (filename, label, pred_class, gt mask, pred mask) for the validation fold (or fold 0 if test=True)."""
    _, dl = make_loaders(val_fold=val_fold, test=test, batch_size=8, num_workers=4)
    model = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=1, aux_params=dict(classes=6, dropout=0.2)).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    out = []
    for b in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            seg, cls = model(b["image"].to(device))
        pred = (torch.sigmoid(seg.float()) > 0.5)[:, 0].cpu().numpy()
        gt = (b["mask"][:, 0] > 0.5).numpy()
        for i, f in enumerate(b["filename"]):
            out.append(dict(filename=f, label=int(b["label"][i]), pred_class=int(cls[i].argmax()) + 1, gt=gt[i], pred=pred[i]))
    return out


def measure_all(preds, min_area):
    rows = []
    for p in preds:
        g = summarize_image(measure_mask(p["gt"], min_area))
        # class 6 gate: no measurements when the classifier says "no visible defect"
        q = summarize_image([] if p["pred_class"] == NO_DEFECT_CLASS else measure_mask(p["pred"], min_area))
        rows.append(dict(filename=p["filename"], label=p["label"], pred_class=p["pred_class"],
                         **{f"gt_{k}": v for k, v in g.items()}, **{f"pr_{k}": v for k, v in q.items()},
                         box_iou=box_iou((g["x"], g["y"], g["w"], g["h"]), (q["x"], q["y"], q["w"], q["h"]))))
    d = pd.DataFrame(rows)
    d["area_err_pct"] = 100 * (d.pr_area - d.gt_area) / d.gt_area.clip(lower=1)
    d["diam_err_px"] = d.pr_eq_diam - d.gt_eq_diam
    d["diam_err_pct"] = 100 * d.diam_err_px / d.gt_eq_diam.clip(lower=1)
    d["total_area_err_pct"] = 100 * (d.pr_total_area - d.gt_total_area) / d.gt_total_area.clip(lower=1)
    d["count_match"] = d.pr_n_comp == d.gt_n_comp
    d["small"] = d.gt_total_area < SMALL_AREA_FRAC * 480 * 480
    return d


def table(d):
    """Per-class error summary on images that have a ground-truth defect."""
    g = d[d.label != NO_DEFECT_CLASS].groupby("label")
    t = pd.DataFrame({
        "n": g.size(),
        "med_abs_area_err_%": g.area_err_pct.apply(lambda s: s.abs().median()),
        "med_signed_area_err_%": g.area_err_pct.median(),
        "med_abs_diam_err_px": g.diam_err_px.apply(lambda s: s.abs().median()),
        "med_abs_diam_err_%": g.diam_err_pct.apply(lambda s: s.abs().median()),
        "med_box_iou": g.box_iou.median(),
        "count_match": g.count_match.mean(),
        "missed": g.pr_n_comp.apply(lambda s: (s == 0).sum()),
    })
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mt_r18/best.pt")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--min-area", type=int, default=25, help="min component area (px) used for the saved CSV / scatter")
    args = ap.parse_args()
    pd.set_option("display.width", 220)

    preds = predict(ROOT / args.ckpt, args.val_fold)
    print(f"{len(preds)} validation images")

    n_gated = sum(p["label"] != NO_DEFECT_CLASS and p["pred_class"] == NO_DEFECT_CLASS for p in preds)
    n_false6 = sum(p["label"] == NO_DEFECT_CLASS and p["pred_class"] != NO_DEFECT_CLASS for p in preds)
    print(f"gate: {n_gated} defect images wrongly gated as class 6; {n_false6} class 6 images not gated")

    print("\nmin_area sweep (all defect images): median |area err| %, median |diam err| px, mean box IoU, count match")
    for ma in MIN_AREAS:
        d = measure_all(preds, ma)
        x = d[d.label != NO_DEFECT_CLASS]
        print(f"  min_area={ma:>3}: {x.area_err_pct.abs().median():6.2f}%  {x.diam_err_px.abs().median():5.2f}px  "
              f"{x.box_iou.mean():.3f}  {x.count_match.mean():.3f}")

    d = measure_all(preds, args.min_area)
    print(f"\nPer-class errors, min_area={args.min_area} (largest component; pixels):")
    print(table(d).round(3).to_string())
    print("\nSmall defects only (total GT area < 0.5% of the image):")
    print(table(d[d.small]).round(3).to_string())

    x = d[d.label != NO_DEFECT_CLASS]
    ratio = x.pr_area / x.gt_area.clip(lower=1)
    print(f"\nlargest-component area ratio pred/GT: <0.25 on {(ratio < 0.25).sum()} images, >4 on {(ratio > 4).sum()} images, "
          f"within +-20% on {((ratio > 0.8) & (ratio < 1.2)).mean():.1%}")

    out = ROOT / "reports"
    d.to_csv(out / f"measurements_val{args.val_fold}.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for c, s in x.groupby("label"):
        ax.scatter(s.gt_area.clip(lower=1), s.pr_area.clip(lower=1), s=10, alpha=0.6, label=f"class {c}")
    lim = [1, x[["gt_area", "pr_area"]].max().max() * 1.5]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="ground-truth area (px)", ylabel="predicted area (px)", title="largest-component area")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures" / "measure_area_scatter.png", dpi=120)
    print(f"\nwrote reports/measurements_val{args.val_fold}.csv and reports/figures/measure_area_scatter.png")


if __name__ == "__main__":
    main()
