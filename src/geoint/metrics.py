"""Evaluation metrics for binary change masks."""

from __future__ import annotations

import numpy as np
import torch


def iou_score(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    """Intersection-over-union between two binary {0,1} masks."""
    pred = pred_mask.bool()
    gt = gt_mask.bool()
    intersection = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    if union == 0:
        return 1.0  # both empty -> perfect agreement
    return intersection / union


def pixel_accuracy(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    pred = pred_mask.bool()
    gt = gt_mask.bool()
    correct = (pred == gt).sum().item()
    total = gt.numel()
    return correct / total


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def batch_iou_accuracy(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """IoU + pixel accuracy averaged over a batch, from raw logits + {0,1} targets."""
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    ious, accs = [], []
    for p, t in zip(preds, targets):
        ious.append(iou_score(p, t))
        accs.append(pixel_accuracy(p, t))
    return float(np.mean(ious)), float(np.mean(accs))
