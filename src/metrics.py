"""Pooled binary metrics and one-to-one region detection."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SIZE_NAMES = ("small", "medium", "large")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def pixel_summary(tp, fp, fn):
    return {
        "iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
    }


def region_counts(truth, prediction, iou_limit, cutoffs=(13, 88)):
    true_count, true_labels, true_stats, _ = cv2.connectedComponentsWithStats(
        truth.astype(np.uint8), connectivity=8
    )
    pred_count, pred_labels, pred_stats, _ = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8), connectivity=8
    )
    areas = true_stats[1:, cv2.CC_STAT_AREA]
    bins = np.searchsorted(cutoffs, areas, side="left")
    totals = np.bincount(bins, minlength=3)
    matched = np.zeros(3, dtype=int)
    if true_count > 1 and pred_count > 1:
        overlap = (true_labels > 0) & (pred_labels > 0)
        pairs = true_labels[overlap] * pred_count + pred_labels[overlap]
        intersections = np.bincount(pairs, minlength=true_count * pred_count)
        intersections = intersections.reshape(true_count, pred_count)[1:, 1:]
        union = areas[:, None] + pred_stats[None, 1:, cv2.CC_STAT_AREA] - intersections
        iou = intersections / union
        valid = iou >= iou_limit
        score = np.where(valid, min(iou.shape) + 1 + iou, 0)
        rows, cols = linear_sum_assignment(score, maximize=True)
        matched = np.bincount(bins[rows[valid[rows, cols]]], minlength=3)
    return totals, matched


def evaluate(probabilities, masks, threshold, regions=True):
    truth = masks.astype(bool)
    predicted = probabilities >= threshold
    summary = pixel_summary(
        np.count_nonzero(truth & predicted), np.count_nonzero(~truth & predicted),
        np.count_nonzero(truth & ~predicted),
    )
    empty = ~truth.any(axis=(1, 2))
    empty_count = int(empty.sum())
    alarms = int(predicted[empty].any(axis=(1, 2)).sum())
    summary.update(empty_tiles=empty_count, empty_alarms=alarms,
                   empty_alarm_rate=ratio(alarms, empty_count))
    if regions:
        for limit in (0.25, 0.50):
            totals, matched = np.sum(
                [region_counts(t, p, limit) for t, p in zip(truth, predicted)], axis=0
            ).tolist()
            for name, total, hits in zip(SIZE_NAMES, totals, matched):
                prefix = f"region_iou{int(limit * 100)}_{name}"
                summary.update({f"{prefix}_total": total, f"{prefix}_matched": hits,
                                f"{prefix}_missed": total-hits, f"{prefix}_recall": ratio(hits, total)})
    return summary


def select_threshold(rows):
    return max(rows, key=lambda row: (row["f1"] or 0,
               -abs(round(row["threshold"] * 100) - 50), row["threshold"]))
