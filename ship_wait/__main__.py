"""Run one benchmark in its own Python environment."""

import argparse
import json
from pathlib import Path

from .data import load_dataset, split_summary
from .modeling import MODEL_NAMES


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="HD Hyundai berth waiting-time experiments")
    parser.add_argument("experiment", choices=("eda", "baseline", "modeling", "mljar", "autogluon", "pycaret"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=6)
    parser.add_argument("--iterations", type=positive_int, default=300, help="Maximum trees for boosting models")
    parser.add_argument("--importance-rows", type=positive_int, default=8000)
    parser.add_argument("--time-budget", type=positive_int, default=240, help="AutoML target seconds")
    parser.add_argument("--predict-test", action="store_true", help="Write competition CSV locally")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="Modeling candidates")
    args = parser.parse_args()
    if args.models and args.experiment != "modeling":
        parser.error("--models is only valid for modeling")
    if args.models and len(set(args.models)) != len(args.models):
        parser.error("--models must contain distinct model names")
    models = tuple(args.models or MODEL_NAMES)
    if args.experiment == "eda" and args.predict_test:
        parser.error("--predict-test is only valid for training commands")

    data = load_dataset(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    split_summary(data).to_csv(args.output / "splits.csv", index=False)
    (args.output / "config.json").write_text(json.dumps({
        "experiment": args.experiment, "seed": args.seed, "threads": args.threads,
        "iterations": args.iterations, "importance_rows": args.importance_rows,
        "time_budget_s": args.time_budget, "purged_fit_rows": data.purged_fit,
        "purged_tune_rows": data.purged_tune,
        **({"models": models} if args.experiment == "modeling" else {}),
    }, indent=2) + "\n", encoding="utf-8")

    if args.experiment == "eda":
        from .eda import run_eda
        run_eda(data, args.output)
        return

    from .features import prepare_features
    features = prepare_features(data, args.predict_test)
    if args.experiment == "baseline":
        from .baseline import run_baseline
        run_baseline(data, features, args.output, args.seed, args.threads,
                     args.iterations, args.importance_rows)
    elif args.experiment == "modeling":
        from .modeling import run_modeling
        run_modeling(data, features, args.output, models, args.seed, args.threads, args.iterations)
    else:
        from .automl import run_automl
        run_automl(args.experiment, data, features, args.output, args.seed,
                   args.threads, args.time_budget)


if __name__ == "__main__":
    main()
