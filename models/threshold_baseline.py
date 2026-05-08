"""Z-score threshold baseline detector."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LOGGER = logging.getLogger("threshold_baseline")
SEED = 42
np.random.seed(SEED)


@dataclass
class ThresholdState:
    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str]


class ThresholdDetector:
    """Flag a sample if any feature's z-score exceeds k."""

    def __init__(self, k: float = 3.0) -> None:
        self.k = k
        self._state: ThresholdState | None = None

    @staticmethod
    def _to_matrix(X) -> tuple[np.ndarray, list[str]]:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=float), list(X.columns)
        arr = np.asarray(X, dtype=float)
        return arr, [f"f{i}" for i in range(arr.shape[1])]

    def fit(self, X) -> "ThresholdDetector":
        mat, names = self._to_matrix(X)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        std = np.where(std < 1e-9, 1e-9, std)  # avoid divide-by-zero
        self._state = ThresholdState(mean=mean, std=std, feature_names=names)
        LOGGER.info("Fitted ThresholdDetector on %d samples, %d features", mat.shape[0], mat.shape[1])
        return self

    def _check_fit(self) -> ThresholdState:
        if self._state is None:
            raise RuntimeError("ThresholdDetector is not fitted. Call .fit(X) first.")
        return self._state

    def score(self, X) -> np.ndarray:
        """Return max absolute z-score per sample."""
        state = self._check_fit()
        mat, _ = self._to_matrix(X)
        z = np.abs((mat - state.mean) / state.std)
        return z.max(axis=1)

    def predict(self, X) -> np.ndarray:
        """1 = anomaly, 0 = normal."""
        return (self.score(X) > self.k).astype(int)

    def tune_threshold(self, X, y, k_values: np.ndarray | None = None) -> dict:
        """Sweep k values, return best by F1."""
        if k_values is None:
            k_values = np.arange(1.0, 6.05, 0.1)
        scores = self.score(X)
        y = np.asarray(y).astype(int)
        best = {"k": self.k, "f1": -1.0, "all": []}
        for k in k_values:
            preds = (scores > k).astype(int)
            f1 = f1_score(y, preds, zero_division=0)
            best["all"].append((float(k), float(f1)))
            if f1 > best["f1"]:
                best["k"] = float(k)
                best["f1"] = float(f1)
        self.k = best["k"]
        LOGGER.info("Tuned threshold: k=%.2f F1=%.4f", best["k"], best["f1"])
        return best
