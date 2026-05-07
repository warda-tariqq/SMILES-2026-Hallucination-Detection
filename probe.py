from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


class HallucinationProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._scaler = StandardScaler()
        self._pca: PCA | None = None
        self._models: list[LogisticRegression] = []
        self._threshold: float = 0.5

    def _transform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if fit:
            Xs = self._scaler.fit_transform(X)
            n_components = min(128, Xs.shape[0] - 1, Xs.shape[1])
            self._pca = PCA(n_components=n_components, random_state=42)
            return self._pca.fit_transform(Xs)

        Xs = self._scaler.transform(X)
        if self._pca is None:
            raise RuntimeError("PCA was not fitted. Call fit() first.")
        return self._pca.transform(Xs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("This probe uses sklearn classifiers; call predict/predict_proba.")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        y = y.astype(int)
        Xz = self._transform(X, fit=True)

        self._models = []
        for C in [0.05, 0.1, 0.3, 1.0, 3.0]:
            clf = LogisticRegression(
                C=C,
                penalty="l2",
                solver="lbfgs",
                class_weight="balanced",
                max_iter=5000,
                random_state=42,
            )
            clf.fit(Xz, y)
            self._models.append(clf)

        return self

    def fit_hyperparameters(self, X_val: np.ndarray, y_val: np.ndarray) -> "HallucinationProbe":
        probs = self.predict_proba(X_val)[:, 1]

        candidates = np.unique(
            np.concatenate([
                np.linspace(0.05, 0.95, 181),
                probs,
            ])
        )

        best_t = 0.5
        best_acc = -1.0

        for t in candidates:
            pred = (probs >= t).astype(int)
            acc = accuracy_score(y_val, pred)
            if acc > best_acc:
                best_acc = acc
                best_t = float(t)

        self._threshold = best_t
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._models:
            raise RuntimeError("Probe is not fitted yet.")

        Xz = self._transform(X, fit=False)

        probs = np.zeros(Xz.shape[0], dtype=np.float64)
        for clf in self._models:
            probs += clf.predict_proba(Xz)[:, 1]

        probs /= len(self._models)
        probs = np.clip(probs, 1e-6, 1 - 1e-6)

        return np.stack([1.0 - probs, probs], axis=1)