"""Train explicit regressors and select a submission by chronological tuning MAE."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from .baseline import encode_categories, lightgbm_fit_options, make_lightgbm
from .data import TARGET, Dataset
from .evaluation import evaluate, nonnegative, write_submission
from .features import CATEGORICAL_FEATURES, FeatureSplits


MODEL_NAMES = ("ridge", "random_forest", "lightgbm", "xgboost", "catboost")


@dataclass
class ModelSpec:
    estimator: Any
    features: FeatureSplits
    fit_options: dict


@dataclass
class Candidate:
    name: str
    fit_seconds: float
    tune: np.ndarray
    holdout: np.ndarray
    test: np.ndarray | None


def build_models(
    features: FeatureSplits, y_tune: pd.Series, seed: int, threads: int, iterations: int,
) -> dict[str, ModelSpec]:
    from catboost import CatBoostRegressor
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBRegressor

    categorical = list(CATEGORICAL_FEATURES)
    numerical = [col for col in features.fit if col not in categorical]
    typed = encode_categories(features)
    typed_validation = [(typed.tune, y_tune)]
    raw_validation = (features.tune, y_tune)

    def sklearn_pipeline(regressor: Any) -> Any:
        # Fitted by the pipeline on fit rows only. Rare and unseen levels share a bin.
        preprocess = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerical),
            ("cat", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=30, max_categories=32,
                dtype=np.float32,
            ), categorical),
        ], sparse_threshold=1.0)
        return make_pipeline(preprocess, regressor)

    ridge = sklearn_pipeline(Ridge(alpha=10.0, solver="lsqr"))
    forest = sklearn_pipeline(RandomForestRegressor(
        n_estimators=120, max_depth=14, min_samples_leaf=24, max_features=0.65,
        max_samples=0.65, n_jobs=threads, random_state=seed,
    ))
    lightgbm = make_lightgbm(seed, threads, iterations)
    xgboost = XGBRegressor(
        objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
        enable_categorical=True, n_estimators=iterations, max_depth=6, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85, early_stopping_rounds=35,
        n_jobs=threads, random_state=seed,
    )
    catboost = CatBoostRegressor(
        loss_function="MAE", eval_metric="MAE", iterations=iterations, depth=6,
        learning_rate=0.10, max_ctr_complexity=1, cat_features=categorical,
        early_stopping_rounds=35, random_seed=seed, thread_count=threads,
        allow_writing_files=False, verbose=False,
    )
    return {
        "ridge": ModelSpec(ridge, features, {}),
        "random_forest": ModelSpec(forest, features, {}),
        "lightgbm": ModelSpec(lightgbm, typed, lightgbm_fit_options(typed.tune, y_tune)),
        "xgboost": ModelSpec(xgboost, typed, {"eval_set": typed_validation, "verbose": False}),
        "catboost": ModelSpec(catboost, features, {"eval_set": raw_validation}),
    }


def fit_candidate(name: str, spec: ModelSpec, y_fit: pd.Series) -> Candidate:
    """Train one model and produce predictions shared by comparison and submission."""
    features = spec.features
    start = perf_counter()
    spec.estimator.fit(features.fit, y_fit, **spec.fit_options)
    seconds = perf_counter() - start
    return Candidate(
        name, seconds,
        nonnegative(spec.estimator.predict(features.tune)),
        nonnegative(spec.estimator.predict(features.holdout)),
        None if features.test is None else nonnegative(spec.estimator.predict(features.test)),
    )


def tune_top_two(first: Candidate, second: Candidate, target: pd.Series) -> tuple[Candidate, dict]:
    """Select positive weights on tuning labels alone, keeping both models in the blend."""
    start = perf_counter()
    actual = target.to_numpy()
    grid = np.arange(1, 20) / 20
    weight = float(min(grid, key=lambda w: np.abs(w * first.tune + (1 - w) * second.tune - actual).mean()))

    def blend(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return weight * left + (1 - weight) * right

    tune = blend(first.tune, second.tune)
    holdout = blend(first.holdout, second.holdout)
    test = None if first.test is None else blend(first.test, second.test)
    return Candidate("weighted_blend", perf_counter() - start, tune, holdout, test), {
        first.name: weight, second.name: round(1 - weight, 2),
    }


def compare_candidates(
    candidates: list[Candidate], data: Dataset,
) -> tuple[pd.DataFrame, Candidate, dict[str, float]]:
    """Choose the candidate on tuning before using holdout labels for reporting."""
    y_tune, y_holdout = data.tune[TARGET], data.holdout[TARGET]
    tuning_scores = {candidate.name: evaluate(y_tune, candidate.tune)["mae_h"] for candidate in candidates}
    ranked = sorted(candidates, key=lambda candidate: tuning_scores[candidate.name])
    weights = {}
    if len(ranked) > 1:
        blend, weights = tune_top_two(ranked[0], ranked[1], y_tune)
        ranked.append(blend)
        tuning_scores[blend.name] = evaluate(y_tune, blend.tune)["mae_h"]
    best = min(ranked, key=lambda c: tuning_scores[c.name])
    rows = [{
        "model": candidate.name, "selected_for_submission": candidate.name == best.name,
        "tune_mae_h": tuning_scores[candidate.name], "fit_seconds": candidate.fit_seconds,
        **evaluate(y_holdout, candidate.holdout),
    } for candidate in ranked]
    return pd.DataFrame(rows).sort_values("tune_mae_h", kind="stable"), best, weights


def run_modeling(
    data: Dataset, features: FeatureSplits, output: Path, models: tuple[str, ...],
    seed: int, threads: int, iterations: int,
) -> None:
    specs = build_models(features, data.tune[TARGET], seed, threads, iterations)
    candidates = []
    for name in models:
        print(f"Training {name} on {len(data.fit):,} rows", flush=True)
        candidate = fit_candidate(name, specs[name], data.fit[TARGET])
        tune_score = evaluate(data.tune[TARGET], candidate.tune)["mae_h"]
        print(f"{name} tuning MAE = {tune_score:.4f} h, fit {candidate.fit_seconds:.1f} s", flush=True)
        candidates.append(candidate)
    scores, best, weights = compare_candidates(candidates, data)
    scores.to_csv(output / "metrics.csv", index=False, float_format="%.6f")
    if weights:
        pd.Series(weights, name="weight").to_csv(output / "blend_weights.csv", index_label="model")
    if best.test is not None:
        write_submission(data, best.test, output)
    print(scores[["model", "tune_mae_h", "mae_h"]].to_string(index=False), flush=True)
    print(f"Selected by tuning MAE: {best.name}", flush=True)
