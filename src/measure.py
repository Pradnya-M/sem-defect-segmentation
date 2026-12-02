"""Defect measurements from a binary mask (stage 3). Everything is in pixels: Carinthia-S has no scale metadata.

measure_mask() splits the mask into 8-connected components, drops components smaller than min_area, and returns
per-component area, equivalent diameter (diameter of the circle with the same area) and bounding box.
summarize_image() reduces that list to the image-level numbers used for evaluation.
"""
import cv2
import numpy as np


def measure_mask(mask, min_area=0):
    """mask: (H, W) bool/uint8 -> list of dicts (area, eq_diam, x, y, w, h), largest component first."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = []
    for x, y, w, h, area in stats[1:]:                      # row 0 is the background
        if area >= max(min_area, 1):
            comps.append(dict(area=int(area), eq_diam=float(np.sqrt(4 * area / np.pi)), x=int(x), y=int(y), w=int(w), h=int(h)))
    return sorted(comps, key=lambda c: -c["area"])


def summarize_image(comps):
    """Image-level summary: component count, total area, and the largest component's area / diameter / box."""
    if not comps:
        return dict(n_comp=0, total_area=0, area=0, eq_diam=0.0, x=0, y=0, w=0, h=0)
    big = comps[0]
    return dict(n_comp=len(comps), total_area=sum(c["area"] for c in comps), **big)


def box_iou(a, b):
    """IoU of two (x, y, w, h) boxes; 0 if either is empty."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0
