"""Isolation Forest wrapper for anomaly detection."""
from __future__ import annotations

import logging
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score

LOGGER = logging.getLogger("isolation_forest")
SEED = 42
np.random.seed(SEED)


class IsolationForestDetector:
    """Trains on normal data only; predicts 1=anomaly, 0=normal."""

    def __init__(self, n_estimators: int = 100, contamination: float | str = "auto",
                 random_state: int = SEED) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.model: IsolationForest | None = None

    @staticmethod
    def _as_array(X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(self, X_train) -> "IsolationForestDetector":
        mat = self._as_array(X_train)
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(mat)
        LOGGER.info("Fitted IsolationForest n_estimators=%d contamination=%s on %d samples",
                    self.n_estimators, self.contamination, mat.shape[0])
        return self

    def _check_fit(self) -> IsolationForest:
        if self.model is None:
            raise RuntimeError("IsolationForestDetector is not fitted.")
        return self.model

    def predict(self, X) -> np.ndarray:
        model = self._check_fit()
        raw = model.predict(self._as_array(X))  # +1 normal, -1 anomaly
        return (raw == -1).astype(int)

    def score(self, X) -> np.ndarray:
        """Higher = more anomalous."""
        model = self._check_fit()
        return -model.decision_function(self._as_array(X))

    def tune(self, X, y, param_grid: dict | None = None) -> dict:
        """Grid search over n_estimators and contamination, picking best F1."""
        if param_grid is None:
            param_grid = {
                "n_estimators": [50, 100, 200],
                "contamination": [0.05, 0.1, 0.2, "auto"],
            }
        X_arr = self._as_array(X)
        y_arr = np.asarray(y).astype(int)

        best = {"params": None, "f1": -1.0, "all": []}
        for n_est, cont in product(param_grid["n_estimators"], param_grid["contamination"]):
            model = IsolationForest(
                n_estimators=n_est,
                contamination=cont,
                random_state=self.random_state,
                n_jobs=-1,
            )
            normal_only = X_arr[y_arr == 0]
            if len(normal_only) == 0:
                normal_only = X_arr
            model.fit(normal_only)
            preds = (model.predict(X_arr) == -1).astype(int)
            f1 = f1_score(y_arr, preds, zero_division=0)
            entry = {"n_estimators": n_est, "contamination": cont, "f1": float(f1)}
            best["all"].append(entry)
            if f1 > best["f1"]:
                best["f1"] = float(f1)
                best["params"] = {"n_estimators": n_est, "contamination": cont}

        if best["params"]:
            self.n_estimators = best["params"]["n_estimators"]
            self.contamination = best["params"]["contamination"]
            normal_only = X_arr[y_arr == 0] if (y_arr == 0).any() else X_arr
            self.fit(normal_only)
        LOGGER.info("Tuned IsolationForest best=%s F1=%.4f", best["params"], best["f1"])
        return best

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._check_fit(), path)
        LOGGER.info("Saved IsolationForest to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        model = joblib.load(path)
        det = cls(n_estimators=getattr(model, "n_estimators", 100),
                  contamination=getattr(model, "contamination", "auto"))
        det.model = model
        return det
