"""AutoML backends selected on the same chronological tuning set."""

from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TARGET, Dataset
from .evaluation import evaluate, write_submission
from .features import CATEGORICAL_FEATURES, FeatureSplits


PACKAGES = {"mljar": "mljar-supervised", "autogluon": "autogluon.tabular", "pycaret": "pycaret"}


def train_mljar(
    fit: pd.DataFrame, tune: pd.DataFrame, output: Path, seed: int, threads: int,
    time_budget: int,
) -> tuple[Callable, pd.DataFrame, str]:
    from supervised.automl import AutoML

    combined = pd.concat([fit, tune], ignore_index=True)
    fit_indices = np.arange(len(fit))
    tune_indices = np.arange(len(fit), len(combined))
    model = AutoML(
        results_path=str(output / "models"),
        mode="Explain", ml_task="regression", eval_metric="mae",
        algorithms=["LightGBM", "Xgboost", "CatBoost"],
        validation_strategy={"validation_type": "custom"},
        total_time_limit=time_budget, train_ensemble=True, stack_models=False,
        explain_level=0, golden_features=False, features_selection=False,
        n_jobs=threads, random_state=seed,
    )
    model.fit(combined.drop(columns=TARGET), combined[TARGET], cv=[(fit_indices, tune_indices)])
    leaderboard = model.get_leaderboard()
    best = leaderboard.sort_values("metric_value").iloc[0]["name"]
    return model.predict, leaderboard, str(best)


def train_autogluon(
    fit: pd.DataFrame, tune: pd.DataFrame, output: Path, seed: int, threads: int,
    time_budget: int,
) -> tuple[Callable, pd.DataFrame, str]:
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor(
        label=TARGET, problem_type="regression", eval_metric="mean_absolute_error",
        path=str(output / "models"),
    ).fit(
        fit, tuning_data=tune, time_limit=time_budget, num_cpus=threads, num_gpus=0,
        presets="medium_quality", num_bag_folds=0, num_stack_levels=0,
        hyperparameters={
            "GBM": {"objective": "regression_l1", "seed": seed, "num_boost_round": 500},
            "CAT": {"loss_function": "MAE", "random_seed": seed, "iterations": 450},
            "XGB": {"objective": "reg:absoluteerror", "random_state": seed, "n_estimators": 350},
        },
    )
    leaderboard = predictor.leaderboard(silent=True)
    leaderboard["selection_mae_h"] = -leaderboard["score_val"]
    return predictor.predict, leaderboard, predictor.model_best


def train_pycaret(
    fit: pd.DataFrame, tune: pd.DataFrame, output: Path, seed: int, threads: int,
    time_budget: int,
) -> tuple[Callable, pd.DataFrame, str]:
    from lightgbm import LGBMRegressor
    from pycaret.regression import RegressionExperiment

    experiment = RegressionExperiment()
    experiment.setup(
        data=fit, test_data=tune, target=TARGET, index=False, session_id=seed,
        data_split_shuffle=False, categorical_features=list(CATEGORICAL_FEATURES),
        max_encoding_ohe=10, numeric_imputation="median",
        n_jobs=threads, use_gpu=False, html=False, verbose=False,
        system_log=str(output / "pycaret.log"), memory=False,
    )
    lightgbm = LGBMRegressor(
        objective="regression_l1", n_estimators=350, n_jobs=threads, random_state=seed,
        verbosity=-1,
    )
    model = experiment.compare_models(
        include=[lightgbm, "ridge", "dt"], sort="MAE", cross_validation=False,
        budget_time=time_budget / 60, errors="raise", verbose=False,
    )
    leaderboard = experiment.pull().reset_index(names="candidate")
    if model is None or leaderboard.empty:
        raise RuntimeError("PyCaret did not finish any candidate model within the budget.")

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return experiment.predict_model(model, data=frame, verbose=False)["prediction_label"].to_numpy()

    return predict, leaderboard, model.__class__.__name__


def run_automl(
    name: str, data: Dataset, features: FeatureSplits, output: Path,
    seed: int, threads: int, time_budget: int,
) -> None:
    train = {"mljar": train_mljar, "autogluon": train_autogluon, "pycaret": train_pycaret}[name]
    fit = features.fit.assign(**{TARGET: data.fit[TARGET].to_numpy()})
    tune = features.tune.assign(**{TARGET: data.tune[TARGET].to_numpy()})
    print(f"Training {name} on {len(fit):,} rows; tuning on {len(tune):,} rows", flush=True)
    start = perf_counter()
    predict, leaderboard, selected = train(fit, tune, output, seed, threads, time_budget)
    elapsed = perf_counter() - start
    leaderboard.to_csv(output / "candidates.csv", index=False, float_format="%.6f")
    score = {
        "model": name, "variant": "all", "selected_model": selected,
        "fit_seconds": elapsed, "version": version(PACKAGES[name]),
        "tune_mae_h": evaluate(data.tune[TARGET], predict(features.tune))["mae_h"],
        **evaluate(data.holdout[TARGET], predict(features.holdout)),
    }
    pd.DataFrame([score]).to_csv(output / "metrics.csv", index=False, float_format="%.6f")
    print(f"{name}: {selected}, holdout MAE = {score['mae_h']:.4f} h, fit {elapsed:.1f} s",
          flush=True)
    if features.test is not None:
        write_submission(data, predict(features.test), output)
