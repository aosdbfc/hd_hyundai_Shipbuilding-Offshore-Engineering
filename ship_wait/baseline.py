"""Median benchmark, LightGBM baseline and a fixed feature-group ablation."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TARGET, Dataset
from .evaluation import evaluate, permutation_importance, write_submission
from .features import ALL_FEATURES, CATEGORICAL_FEATURES, FEATURE_GROUPS, RAW_FEATURES, FeatureSplits


def encode_categories(features: FeatureSplits) -> FeatureSplits:
    levels = {
        column: pd.Index(features.fit[column].unique())
        for column in CATEGORICAL_FEATURES
    }

    def encode(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for column, categories in levels.items():
            result[column] = pd.Categorical(frame[column], categories=categories)
        return result

    return FeatureSplits(
        encode(features.fit), encode(features.tune), encode(features.holdout),
        None if features.test is None else encode(features.test),
    )


def make_lightgbm(seed: int, threads: int, iterations: int):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        objective="regression_l1", n_estimators=iterations, learning_rate=0.08,
        num_leaves=31, min_child_samples=80, importance_type="gain", random_state=seed,
        n_jobs=threads, deterministic=True, force_col_wise=True, verbosity=-1,
    )


def lightgbm_fit_options(tune: pd.DataFrame, target: pd.Series) -> dict:
    from lightgbm import early_stopping

    return {
        "eval_set": [(tune, target)],
        "eval_metric": "l1",
        "callbacks": [early_stopping(35, verbose=False)],
    }


def run_baseline(
    data: Dataset, features: FeatureSplits, output: Path, seed: int,
    threads: int, iterations: int, importance_rows: int,
) -> None:
    features = encode_categories(features)
    y_fit, y_tune, y_holdout = (part[TARGET] for part in (data.fit, data.tune, data.holdout))
    median = y_fit.median()
    scores = [{
        "model": "training_median", "variant": "constant", "fit_seconds": 0,
        "tune_mae_h": evaluate(y_tune, np.full(len(y_tune), median))["mae_h"],
        **evaluate(y_holdout, np.full(len(y_holdout), median)),
    }]
    variants = {
        "raw": RAW_FEATURES,
        "all": ALL_FEATURES,
        **{f"raw+{name}": (*RAW_FEATURES, *columns) for name, columns in FEATURE_GROUPS.items()},
        "all_without_dist": tuple(column for column in ALL_FEATURES if column != "DIST"),
    }
    for name, columns in variants.items():
        cols = list(columns)
        model = make_lightgbm(seed, threads, iterations)
        print(f"Training LightGBM {name} ({len(cols)} features)", flush=True)
        start = perf_counter()
        model.fit(
            features.fit[cols], y_fit, **lightgbm_fit_options(features.tune[cols], y_tune),
        )
        elapsed = perf_counter() - start
        score = {
            "model": "lightgbm", "variant": name, "fit_seconds": elapsed,
            "tune_mae_h": evaluate(y_tune, model.predict(features.tune[cols]))["mae_h"],
            "tree_count": model.best_iteration_, "version": version("lightgbm"),
            **evaluate(y_holdout, model.predict(features.holdout[cols])),
        }
        scores.append(score)
        print(f"{name} holdout MAE = {score['mae_h']:.4f} h, fit {elapsed:.1f} s", flush=True)
        pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False, float_format="%.6f")
        if name == "all":
            importance = permutation_importance(
                model.predict, features.holdout[cols], y_holdout, seed, importance_rows,
            )
            native = pd.Series(model.feature_importances_, index=cols)
            importance["lightgbm_gain"] = importance["feature"].map(native)
            importance.to_csv(output / "feature_importance.csv", index=False, float_format="%.6f")
            plot_importance(importance, output)
            if features.test is not None:
                write_submission(data, model.predict(features.test[cols]), output)

    ablation = pd.DataFrame(scores).loc[lambda rows: rows["model"].eq("lightgbm")].copy()
    raw_mae = ablation.loc[ablation["variant"].eq("raw"), "mae_h"].item()
    ablation["delta_vs_raw_h"] = ablation["mae_h"] - raw_mae
    ablation[["variant", "tune_mae_h", "mae_h", "delta_vs_raw_h", "tree_count"]].to_csv(
        output / "ablation.csv", index=False, float_format="%.6f",
    )


def plot_importance(table: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = table.head(15).iloc[::-1]
    fig, axis = plt.subplots(figsize=(8.6, 5.4), layout="constrained")
    axis.barh(top["feature"], top["mae_increase_h"], xerr=top["std_h"],
              color="#16847f", error_kw={"ecolor": "#385766", "capsize": 2})
    axis.axvline(0, color="#385766", linewidth=0.8)
    axis.set(xlabel="Increase in holdout MAE (hours)",
             title="LightGBM permutation importance, top 15")
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "feature_importance.png", dpi=170)
    plt.close(fig)
