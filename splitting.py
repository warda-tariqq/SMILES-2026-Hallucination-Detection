from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:

    y = np.asarray(y).astype(int)
    idx = np.arange(len(y))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    splits = []

    for fold, (idx_train_val, idx_test) in enumerate(skf.split(idx, y)):
        relative_val = val_size / (1.0 - test_size)

        idx_train, idx_val = train_test_split(
            idx_train_val,
            test_size=relative_val,
            random_state=random_state + fold,
            stratify=y[idx_train_val],
        )

        splits.append((idx_train, idx_val, idx_test))

    return splits