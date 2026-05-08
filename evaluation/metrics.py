"""Evaluation metric helpers."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Standard supervised metrics + FPR. y_score is optional (needed for AUC)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, _fn, _tp = cm.ravel()
        denom = tn + fp
        metrics["false_positive_rate"] = float(fp / denom) if denom else 0.0
    else:
        metrics["false_positive_rate"] = 0.0

    if y_score is not None and len(np.unique(y_true)) == 2:
        try:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["auc_roc"] = float("nan")
    else:
        metrics["auc_roc"] = float("nan")

    return metrics


def latency_benchmark(predict_fn: Callable, X, n_runs: int = 100) -> dict:
    """Mean / std inference latency in ms per call to `predict_fn(X)`.

    Pass a callable so this works with any model (sklearn, torch, custom).
    Includes a small warm-up phase to dodge JIT / first-call overhead.
    """
    # Warm-up
    for _ in range(3):
        predict_fn(X)

    timings_ms = np.empty(n_runs, dtype=float)
    for i in range(n_runs):
        start = time.perf_counter()
        predict_fn(X)
        timings_ms[i] = (time.perf_counter() - start) * 1000.0

    return {
        "latency_ms_mean": float(timings_ms.mean()),
        "latency_ms_std": float(timings_ms.std()),
        "n_samples": int(len(X)),
        "n_runs": int(n_runs),
    }
