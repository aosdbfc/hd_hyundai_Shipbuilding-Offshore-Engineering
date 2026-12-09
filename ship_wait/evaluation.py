"""Use the same clipping, units and holdout metrics for every model."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SAMPLE_ID, TARGET, Dataset


def nonnegative(predictions: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Each prediction must be one finite number of hours.")
    return np.maximum(values, 0)


def evaluate(target: pd.Series, predictions: np.ndarray) -> dict:
    residual = nonnegative(predictions) - target.to_numpy()
    absolute = np.abs(residual)
    long_wait = target.to_numpy() >= 72
    return {
        "rows": len(residual),
        "mae_h": absolute.mean(),
        "rmse_h": np.sqrt(np.mean(residual ** 2)),
        "median_ae_h": np.median(absolute),
        "bias_h": residual.mean(),
        "rows_wait_ge_72h": int(long_wait.sum()),
        "mae_wait_ge_72h": absolute[long_wait].mean() if long_wait.any() else np.nan,
    }


def permutation_importance(
    predict: Callable, features: pd.DataFrame, target: pd.Series, seed: int,
    max_rows: int, repeats: int = 3,
) -> pd.DataFrame:
    sample = features.sample(n=min(max_rows, len(features)), random_state=seed)
    actual = target.loc[sample.index].to_numpy()
    reference = np.abs(nonnegative(predict(sample)) - actual).mean()
    rng = np.random.default_rng(seed)
    shuffled = sample.copy()
    rows = []
    for column in sample:
        deltas = []
        for _ in range(repeats):
            shuffled[column] = sample[column].array.take(rng.permutation(len(sample)))
            mae = np.abs(nonnegative(predict(shuffled)) - actual).mean()
            deltas.append(mae - reference)
        shuffled[column] = sample[column]
        rows.append({"feature": column, "mae_increase_h": np.mean(deltas),
                     "std_h": np.std(deltas), "rows": len(sample), "repeats": repeats})
    return pd.DataFrame(rows).sort_values("mae_increase_h", ascending=False)


def write_submission(data: Dataset, predictions: np.ndarray, output: Path) -> None:
    ordered = pd.Series(nonnegative(predictions), index=data.test[SAMPLE_ID])
    submission = data.submission.copy()
    submission[TARGET] = submission[SAMPLE_ID].map(ordered)
    if submission[TARGET].isna().any():
        raise ValueError("Missing predictions after aligning submission sample IDs.")
    submission.to_csv(output / "submission.csv", index=False)
