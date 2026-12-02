"""One-shot evaluation of the full pipeline on the locked test fold (fold 0).

  .venv/bin/python src/test_pipeline.py --ckpt runs/mt_r18_final/last.pt --confirm

Run this once, after every setting is frozen (loss, epochs, class-6 gate, min component area, threshold 0.5).
Segmentation (Dice/IoU per class), classification (per-class recall, balanced accuracy, confusion matrix) and
measurements (area, equivalent diameter, bounding box, in pixels) are all computed from one forward pass.
Outputs: reports/test_results.txt, reports/measurements_test.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from eval_measure import NO_DEFECT_CLASS, measure_all, predict, table
from metrics import summarize
from metrics_cls import summarize_cls

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mt_r18_final/last.pt")
    ap.add_argument("--min-area", type=int, default=25)
    ap.add_argument("--confirm", action="store_true", help="required: fold 0 is the locked test set and should be scored once")
    args = ap.parse_args()
    if not args.confirm:
        raise SystemExit("Fold 0 is the locked test set. Re-run with --confirm to score it.")
    pd.set_option("display.width", 220)

    lines = []

    def out(s=""):
        print(s)
        lines.append(str(s))

    preds = predict(ROOT / args.ckpt, test=True)
    out(f"checkpoint: {args.ckpt}   test images (fold 0): {len(preds)}   min_area: {args.min_area}")

    rows = []
    for p in preds:
        tp = int((p["pred"] & p["gt"]).sum())
        rows.append(dict(filename=p["filename"], label=p["label"], tp=tp, fp=int(p["pred"].sum()) - tp,
                         fn=int(p["gt"].sum()) - tp, n_pix=p["gt"].size))
    seg_t, macro = summarize(rows)
    out(f"\nSEGMENTATION  macro Dice (classes 1-5): {macro:.4f}")
    out(seg_t.round(3).to_string())

    y_true, y_pred = [p["label"] for p in preds], [p["pred_class"] for p in preds]
    cls_t, cm, sc = summarize_cls(y_true, y_pred)
    out(f"\nCLASSIFICATION  balanced acc {sc['bal_acc']:.4f}  macro-F1 {sc['macro_f1']:.4f}  plain acc {sc['acc']:.4f}")
    out(cls_t.round(3).to_string())
    out("\nconfusion (rows = true):\n" + cm.to_string())

    d = measure_all(preds, args.min_area)
    x = d[d.label != NO_DEFECT_CLASS]
    out(f"\nMEASUREMENTS (pixels, largest component, min_area={args.min_area})")
    out(f"gate: {sum(p['label'] != NO_DEFECT_CLASS and p['pred_class'] == NO_DEFECT_CLASS for p in preds)} defect images wrongly gated as class 6; "
        f"{sum(p['label'] == NO_DEFECT_CLASS and p['pred_class'] != NO_DEFECT_CLASS for p in preds)} class 6 images not gated")
    out(table(d).round(3).to_string())
    out("\nsmall defects only (total GT area < 0.5% of the image):")
    out(table(d[d.small]).round(3).to_string())
    ratio = x.pr_area / x.gt_area.clip(lower=1)
    out(f"\nmedian |area err| {x.area_err_pct.abs().median():.2f}%   within +-20%: {((ratio > 0.8) & (ratio < 1.2)).mean():.1%}   "
        f"<0.25x on {(ratio < 0.25).sum()} images, >4x on {(ratio > 4).sum()} images")

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "test_results.txt").write_text("\n".join(lines) + "\n")
    d.to_csv(ROOT / "reports" / "measurements_test.csv", index=False)
    out("\nwrote reports/test_results.txt and reports/measurements_test.csv")


if __name__ == "__main__":
    main()
