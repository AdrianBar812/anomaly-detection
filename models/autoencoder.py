"""PyTorch Autoencoder anomaly detector (CPU-friendly for Pi)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LOGGER = logging.getLogger("autoencoder")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class _AE(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    def __init__(self, input_dim: int | None = None, threshold: float | None = None) -> None:
        self.input_dim = input_dim
        self.threshold = threshold
        self.model: _AE | None = None
        self.device = torch.device("cpu")

    @staticmethod
    def _as_tensor(X) -> torch.Tensor:
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy(dtype=np.float32)
        else:
            X = np.asarray(X, dtype=np.float32)
        return torch.from_numpy(X)

    def fit(self, X_train, epochs: int = 100, lr: float = 1e-3,
            batch_size: int = 32, verbose: bool = True) -> "AutoencoderDetector":
        X = self._as_tensor(X_train)
        if self.input_dim is None:
            self.input_dim = X.shape[1]
        elif self.input_dim != X.shape[1]:
            raise ValueError(f"input_dim mismatch: {self.input_dim} vs {X.shape[1]}")

        self.model = _AE(self.input_dim).to(self.device)
        loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.model.train()
        for epoch in range(1, epochs + 1):
            running = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optim.zero_grad()
                recon = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                optim.step()
                running += loss.item() * batch.size(0)
            avg = running / len(loader.dataset)
            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                LOGGER.info("epoch %3d/%d  loss=%.6f", epoch, epochs, avg)
        return self

    def _check_fit(self) -> _AE:
        if self.model is None:
            raise RuntimeError("AutoencoderDetector is not fitted.")
        return self.model

    @torch.no_grad()
    def score(self, X) -> np.ndarray:
        model = self._check_fit()
        model.eval()
        X_t = self._as_tensor(X).to(self.device)
        recon = model(X_t)
        err = ((recon - X_t) ** 2).mean(dim=1)
        return err.cpu().numpy()

    def predict(self, X, threshold: float | None = None) -> np.ndarray:
        thr = threshold if threshold is not None else self.threshold
        if thr is None:
            raise ValueError("No threshold available. Pass `threshold=` or call find_threshold().")
        return (self.score(X) > thr).astype(int)

    def find_threshold(self, X_val, y_val, n_steps: int = 200) -> dict:
        scores = self.score(X_val)
        y = np.asarray(y_val).astype(int)
        lo, hi = float(scores.min()), float(scores.max())
        if hi <= lo:
            hi = lo + 1e-6
        candidates = np.linspace(lo, hi, n_steps)
        best = {"threshold": float(lo), "f1": -1.0}
        for thr in candidates:
            preds = (scores > thr).astype(int)
            f1 = f1_score(y, preds, zero_division=0)
            if f1 > best["f1"]:
                best = {"threshold": float(thr), "f1": float(f1)}
        self.threshold = best["threshold"]
        LOGGER.info("Tuned AE threshold=%.6f F1=%.4f", best["threshold"], best["f1"])
        return best

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._check_fit().state_dict(),
            "input_dim": self.input_dim,
            "threshold": self.threshold,
        }, path)
        LOGGER.info("Saved Autoencoder to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "AutoencoderDetector":
        ckpt = torch.load(path, map_location="cpu")
        det = cls(input_dim=ckpt["input_dim"], threshold=ckpt.get("threshold"))
        det.model = _AE(det.input_dim)
        det.model.load_state_dict(ckpt["state_dict"])
        det.model.eval()
        return det
