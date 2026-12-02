"""Segmentation losses. All take raw logits and a {0,1} mask of shape (B, 1, H, W).

Dice and Tversky are computed over the whole batch (not per image) so that images with an empty mask
(class 6) do not produce an undefined 0/0 term; BCE still penalises false positives on those images.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, w_bce=0.5, w_dice=0.5, eps=1.0):
        super().__init__()
        self.w_bce, self.w_dice, self.eps = w_bce, w_dice, eps

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        dice = 1 - (2 * (p * target).sum() + self.eps) / (p.sum() + target.sum() + self.eps)
        return self.w_bce * F.binary_cross_entropy_with_logits(logits, target) + self.w_dice * dice


class BCEFocalTverskyLoss(nn.Module):
    """alpha weights false positives, beta false negatives (beta > alpha favours recall); gamma < 1 focuses on hard cases."""

    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, w_bce=0.5, w_ft=0.5, eps=1.0):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.w_bce, self.w_ft, self.eps = alpha, beta, gamma, w_bce, w_ft, eps

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        tp = (p * target).sum()
        fp = (p * (1 - target)).sum()
        fn = ((1 - p) * target).sum()
        ti = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return self.w_bce * F.binary_cross_entropy_with_logits(logits, target) + self.w_ft * (1 - ti) ** self.gamma


LOSSES = {"bce_dice": BCEDiceLoss, "bce_focal_tversky": BCEFocalTverskyLoss}
