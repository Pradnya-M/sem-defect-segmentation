"""Per-image segmentation counts and per-class summaries.

Dice/IoU are per-image means within each class (so class 3, 87% of the data, cannot hide weak classes).
Class 6 (no visible defect, SEM misaligned) has empty masks, so Dice is undefined there: we report the
false-positive rate instead (fraction of images where more than FP_MIN_PIXELS pixels are predicted).
"""
import numpy as np
import pandas as pd
import torch

NO_DEFECT_CLASS = 6
FP_MIN_PIXELS = 50
SMALL_AREA_FRAC = 0.005      # "small defect" = mask below 0.5% of the image
CLASSES = [1, 2, 3, 4, 5, 6]


def batch_counts(logits, mask, labels, filenames, thr=0.5):
    """Return a list of per-image dicts with pixel counts."""
    pred = (torch.sigmoid(logits) > thr).flatten(1)
    gt = (mask > 0.5).flatten(1)
    tp = (pred & gt).sum(1).cpu().numpy()
    fp = (pred & ~gt).sum(1).cpu().numpy()
    fn = (~pred & gt).sum(1).cpu().numpy()
    n = gt.shape[1]
    return [dict(filename=f, label=int(l), tp=int(a), fp=int(b), fn=int(c), n_pix=n)
            for f, l, a, b, c in zip(filenames, labels.tolist(), tp, fp, fn)]


def summarize(rows):
    """rows: list of per-image dicts from batch_counts -> (per-class DataFrame, macro Dice over classes 1-5)."""
    d = pd.DataFrame(rows)
    d["gt_area"] = (d.tp + d.fn) / d.n_pix
    d["pred_px"] = d.tp + d.fp
    d["dice"] = 2 * d.tp / (2 * d.tp + d.fp + d.fn).clip(lower=1)
    d["iou"] = d.tp / (d.tp + d.fp + d.fn).clip(lower=1)
    out = []
    for c in CLASSES:
        s = d[d.label == c]
        if s.empty:
            continue
        r = {"class": c, "n": len(s)}
        if c == NO_DEFECT_CLASS:
            r.update(fp_rate=(s.pred_px > FP_MIN_PIXELS).mean(), mean_pred_px=s.pred_px.mean())
        else:
            small = s[s.gt_area < SMALL_AREA_FRAC]
            r.update(dice=s.dice.mean(), iou=s.iou.mean(),
                     precision=s.tp.sum() / max(s.tp.sum() + s.fp.sum(), 1),
                     recall=s.tp.sum() / max(s.tp.sum() + s.fn.sum(), 1),
                     n_small=len(small), dice_small=small.dice.mean() if len(small) else np.nan)
        out.append(r)
    table = pd.DataFrame(out).set_index("class")
    macro = table.loc[[c for c in table.index if c != NO_DEFECT_CLASS], "dice"].mean()
    return table, macro
