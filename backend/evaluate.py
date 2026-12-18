"""Genuine evaluation metrics, curves, and error distributions for Fraud Autoencoder."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 160) -> list[dict[str, float]]:
    """Downsample curve points uniformly while always keeping endpoints."""
    n = len(x)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    return [
        {"x": round(float(x[i]), 5), "y": round(float(y[i]), 5)}
        for i in indices
    ]


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full binary classification + ranking metrics from reconstruction error scores."""
    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, scores))
    pr_auc = float(average_precision_score(y_true, scores))

    specificity = float(tn / max(tn + fp, 1))
    fpr_val = float(fp / max(fp + tn, 1))
    fnr_val = float(fn / max(fn + tp, 1))

    return {
        "accuracy": round(accuracy * 100.0, 4),
        "precision": round(precision * 100.0, 4),
        "recall": round(recall * 100.0, 4),
        "f1_score": round(f1 * 100.0, 4),
        "roc_auc": round(roc_auc * 100.0, 4),
        "pr_auc": round(pr_auc * 100.0, 4),
        "specificity": round(specificity * 100.0, 4),
        "false_positive_rate": round(fpr_val * 100.0, 4),
        "false_negative_rate": round(fnr_val * 100.0, 4),
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "total_samples": int(len(y_true)),
        "predicted_normal": int((y_pred == 0).sum()),
        "predicted_suspicious": int((y_pred == 1).sum()),
        "actual_normal": int((y_true == 0).sum()),
        "actual_fraud": int((y_true == 1).sum()),
    }


def compute_full_evaluation_report(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    split_name: str = "test",
) -> dict[str, Any]:
    """Build complete evaluation payload including ROC, PR curves, confusion matrix, and error histograms."""
    metrics = compute_classification_metrics(y_true, scores, threshold)
    y_pred = (scores >= threshold).astype(np.int64)

    # ROC Curve
    fpr_arr, tpr_arr, _ = roc_curve(y_true, scores)
    roc_points = [
        {"fpr": pt["x"], "tpr": pt["y"]}
        for pt in _downsample_curve(fpr_arr, tpr_arr, max_points=160)
    ]

    # Precision-Recall Curve
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, scores)
    # Reverse so recall increases monotonically for clean charting
    pr_points = [
        {"recall": pt["x"], "precision": pt["y"]}
        for pt in _downsample_curve(rec_arr[::-1], prec_arr[::-1], max_points=160)
    ]

    # Classification Report
    cls_rep = classification_report(
        y_true,
        y_pred,
        target_names=["Legitimate (0)", "Fraudulent (1)"],
        output_dict=True,
        zero_division=0,
    )

    # Reconstruction error distribution (clip upper 99.5th percentile of fraud for readable histogram)
    normal_scores = scores[y_true == 0]
    fraud_scores = scores[y_true == 1]

    # Use log10(score + 1e-8) bins so both tight normal errors and huge fraud errors are visible
    log_norm = np.log10(np.clip(normal_scores, 1e-6, None))
    log_fraud = np.log10(np.clip(fraud_scores, 1e-6, None))
    min_log = float(min(log_norm.min(), log_fraud.min()))
    max_log = float(max(np.percentile(log_norm, 99.5), log_fraud.max()))
    bins = np.linspace(min_log, max_log, 28)

    n_hist, _ = np.histogram(log_norm, bins=bins)
    f_hist, _ = np.histogram(log_fraud, bins=bins)
    n_pct = (n_hist / max(len(log_norm), 1)) * 100.0
    f_pct = (f_hist / max(len(log_fraud), 1)) * 100.0

    error_distribution = []
    for i in range(len(bins) - 1):
        center_val = float(10.0 ** ((bins[i] + bins[i + 1]) / 2.0))
        error_distribution.append(
            {
                "bin_center": round(center_val, 4),
                "bin_label": f"{center_val:.3f}",
                "normal_pct": round(float(n_pct[i]), 3),
                "fraud_pct": round(float(f_pct[i]), 3),
                "normal_count": int(n_hist[i]),
                "fraud_count": int(f_hist[i]),
            }
        )

    score_summary = {
        "normal": {
            "mean": round(float(normal_scores.mean()), 6),
            "median": round(float(np.median(normal_scores)), 6),
            "p95": round(float(np.percentile(normal_scores, 95)), 6),
            "p99": round(float(np.percentile(normal_scores, 99)), 6),
            "max": round(float(normal_scores.max()), 6),
        },
        "fraud": {
            "mean": round(float(fraud_scores.mean()), 6),
            "median": round(float(np.median(fraud_scores)), 6),
            "p5": round(float(np.percentile(fraud_scores, 5)), 6),
            "p25": round(float(np.percentile(fraud_scores, 25)), 6),
            "max": round(float(fraud_scores.max()), 6),
        },
    }

    target_status = {
        "accuracy_met": metrics["accuracy"] >= 90.0,
        "precision_met": metrics["precision"] >= 90.0,
        "recall_met": metrics["recall"] >= 90.0,
        "f1_score_met": metrics["f1_score"] >= 90.0,
        "roc_auc_met": metrics["roc_auc"] >= 90.0,
        "pr_auc_met": metrics["pr_auc"] >= 90.0,
    }

    return {
        "split_name": split_name,
        "metrics": metrics,
        "target_status": target_status,
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "pr_auc_trapz": round(float(auc(rec_arr, prec_arr)) * 100.0, 4),
        "classification_report": cls_rep,
        "error_distribution": error_distribution,
        "score_summary": score_summary,
    }
