"""Segmentation evaluation metrics including Multiscale IoU (MIoU) and AP@IoU."""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _average_precision(
    scores: Sequence[float], matches: Sequence[bool], num_ground_truth: int
) -> float:
    if num_ground_truth == 0:
        return float("nan")

    scores_arr = np.asarray(scores, dtype=np.float32)
    matches_arr = np.asarray(matches, dtype=np.float32)
    order = np.argsort(-scores_arr)
    matches_arr = matches_arr[order]

    tp = np.cumsum(matches_arr)
    fp = np.cumsum(1.0 - matches_arr)
    precision = tp / np.maximum(tp + fp, 1e-7)
    recall = tp / num_ground_truth

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    changed = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def _binary_contour(mask: torch.Tensor) -> torch.Tensor:
    eroded = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    return (mask - eroded).clamp(0.0, 1.0)


def _box_downsample(mask: torch.Tensor, delta: int) -> torch.Tensor:
    if delta <= 1:
        return mask
    return F.max_pool2d(mask, kernel_size=delta, stride=delta, ceil_mode=True)


def compute_multiscale_iou(
    predictions: torch.Tensor,
    masks: torch.Tensor,
    deltas: Sequence[int],
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute per-image Multiscale IoU (MIoU) on morphological contours."""
    gt_contour = _binary_contour(masks)
    pred_contour = _binary_contour(predictions)

    dims = (1, 2, 3)
    ratios = []
    for delta in deltas:
        gt_cells = _box_downsample(gt_contour, delta)
        pred_cells = _box_downsample(pred_contour, delta)
        intersection = (gt_cells * pred_cells).sum(dim=dims)
        gt_count = gt_cells.sum(dim=dims)
        ratios.append(intersection / (gt_count + eps))

    ratio_curve = torch.stack(ratios, dim=0)
    norm_delta = torch.linspace(0.0, 1.0, steps=len(deltas), device=ratio_curve.device)
    if len(deltas) == 1:
        return ratio_curve[0]
    return torch.trapz(ratio_curve, x=norm_delta, dim=0)


def evaluate_edgeattnet(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    mask_threshold: float = 0.5,
    hit_iou_threshold: float = 0.5,
    ap_thresholds: Sequence[float] = (0.30, 0.50, 0.70),
    miou_deltas: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Compute IoU, Precision, Recall, Hit/Miss Rate, MIoU, and AP@IoU."""
    model.eval()
    total_tp = total_fp = total_fn = 0.0
    sum_miou = 0.0
    target_count = hit_count = 0
    prediction_scores: List[float] = []
    image_ious: List[float] = []
    usable_deltas = list(miou_deltas)

    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            probs = torch.sigmoid(model(images))
            preds = (probs >= mask_threshold).float()

            dims = (1, 2, 3)
            tp = (preds * masks).sum(dim=dims)
            fp = (preds * (1 - masks)).sum(dim=dims)
            fn = ((1 - preds) * masks).sum(dim=dims)
            per_image_iou = (tp + eps) / (tp + fp + fn + eps)
            has_target = masks.sum(dim=dims) > 0

            if usable_deltas and usable_deltas[-1] > masks.shape[-1]:
                usable_deltas = [d for d in miou_deltas if d <= masks.shape[-1]]

            per_image_miou = compute_multiscale_iou(preds, masks, usable_deltas, eps=eps)

            total_tp += tp.sum().item()
            total_fp += fp.sum().item()
            total_fn += fn.sum().item()
            sum_miou += per_image_miou[has_target].sum().item()
            target_count += int(has_target.sum().item())
            hit_count += int((per_image_iou[has_target] >= hit_iou_threshold).sum().item())

            for prob, pred, has_gt, img_iou in zip(probs, preds, has_target, per_image_iou):
                if not has_gt.item():
                    continue
                fg_probs = prob[pred.bool()]
                score = fg_probs.mean().item() if fg_probs.numel() else 0.0
                prediction_scores.append(score)
                image_ious.append(img_iou.item())

    hit_rate = hit_count / max(target_count, 1)
    ap_metrics = {
        f"AP@{t:.2f}": _average_precision(
            scores=prediction_scores,
            matches=[iou >= t for iou in image_ious],
            num_ground_truth=target_count,
        )
        for t in ap_thresholds
    }

    return {
        "IoU": total_tp / (total_tp + total_fp + total_fn + eps),
        "Precision": total_tp / (total_tp + total_fp + eps),
        "Recall": total_tp / (total_tp + total_fn + eps),
        "Hit Rate": hit_rate,
        "Miss Rate": 1.0 - hit_rate,
        "MIoU": sum_miou / max(target_count, 1),
        **ap_metrics,
    }


def find_best_mask_threshold(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.20, 0.71, 0.05), 2)),
    eps: float = 1e-7,
) -> Tuple[float, List[Dict[str, float]]]:
    """Select validation threshold maximizing global IoU."""
    model.eval()
    stats = {float(t): {"tp": 0.0, "fp": 0.0, "fn": 0.0} for t in thresholds}

    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            probs = torch.sigmoid(model(images))
            for t in thresholds:
                t = float(t)
                preds = (probs >= t).float()
                stats[t]["tp"] += (preds * masks).sum().item()
                stats[t]["fp"] += (preds * (1 - masks)).sum().item()
                stats[t]["fn"] += ((1 - preds) * masks).sum().item()

    results = []
    for t in thresholds:
        t = float(t)
        tp, fp, fn = stats[t]["tp"], stats[t]["fp"], stats[t]["fn"]
        results.append(
            {
                "threshold": t,
                "IoU": tp / (tp + fp + fn + eps),
                "Precision": tp / (tp + fp + eps),
                "Recall": tp / (tp + fn + eps),
            }
        )
    best = max(results, key=lambda r: r["IoU"])
    return best["threshold"], results
