"""Load the revised contest files and split labelled arrivals in time order."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "CI_HOUR"
SAMPLE_ID = "SAMPLE_ID"
CATEGORICAL = ("ARI_CO", "ARI_PO", "SHIP_TYPE_CATEGORY", "ID", "SHIPMANAGER", "FLAG")
WEATHER = ("U_WIND", "V_WIND", "AIR_TEMPERATURE", "BN")
NUMERIC = (
    "DIST", "BREADTH", "BUILT", "DEADWEIGHT", "DEPTH", "DRAUGHT", "GT",
    "LENGTH", *WEATHER, "ATA_LT", "PORT_SIZE",
)
RETIRED = {"DUBAI", "BRENT", "WTI", "BDI_ADJ"}


@dataclass
class Dataset:
    train: pd.DataFrame
    fit: pd.DataFrame
    tune: pd.DataFrame
    holdout: pd.DataFrame
    test: pd.DataFrame
    submission: pd.DataFrame
    purged_fit: int
    purged_tune: int


def read_arrivals(path: Path, labelled: bool) -> pd.DataFrame:
    frame = pd.read_csv(
        path, encoding="utf-8-sig",
        dtype={column: "string" for column in (SAMPLE_ID, *CATEGORICAL)},
    )
    retired = RETIRED.intersection(frame.columns)
    if retired:
        raise ValueError(f"{path.name}: use the revised DACON ZIP (found {sorted(retired)}).")
    columns = [SAMPLE_ID, "ATA", *CATEGORICAL, *NUMERIC]
    if labelled:
        columns.append(TARGET)
    elif TARGET in frame:
        raise ValueError(f"{path.name}: inference data must not contain {TARGET}.")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns {sorted(missing)}.")
    frame = frame[columns].copy()
    frame["ATA"] = pd.to_datetime(frame["ATA"], format="mixed", utc=True, errors="coerce")
    if frame["ATA"].isna().any():
        raise ValueError(f"{path.name}: ATA contains missing or invalid timestamps.")
    validate_ids(frame, path.name)
    for column in (*NUMERIC, TARGET) if labelled else NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise").replace(
            [np.inf, -np.inf], np.nan,
        )
    if labelled and (frame[TARGET].isna() | frame[TARGET].lt(0)).any():
        raise ValueError(f"{path.name}: {TARGET} must be finite and non-negative.")
    return frame


def validate_ids(frame: pd.DataFrame, name: str) -> None:
    ids = frame[SAMPLE_ID]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError(f"{name}: {SAMPLE_ID} must be present and unique.")


def chronological_split(
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, int]:
    """Keep ATA ties together and use only labels known at each fitting cutoff."""
    ordered = train.sort_values("ATA", kind="stable", ignore_index=True)
    tune_start = ordered["ATA"].iloc[len(ordered) * 70 // 100]
    holdout_start = ordered["ATA"].iloc[len(ordered) * 85 // 100]
    is_fit = ordered["ATA"].lt(tune_start)
    is_tune = ordered["ATA"].ge(tune_start) & ordered["ATA"].lt(holdout_start)
    # The label is observed at berthing. This timestamp is used only to purge rows.
    label_known_at = ordered["ATA"] + pd.to_timedelta(ordered[TARGET], unit="h")
    fit = ordered.loc[is_fit & label_known_at.lt(tune_start)].reset_index(drop=True)
    tune = ordered.loc[is_tune & label_known_at.lt(holdout_start)].reset_index(drop=True)
    holdout = ordered.loc[ordered["ATA"].ge(holdout_start)].reset_index(drop=True)
    if any(part.empty for part in (fit, tune, holdout)):
        raise ValueError("Not enough distinct, label-mature arrivals for the temporal split.")
    return fit, tune, holdout, int(is_fit.sum()) - len(fit), int(is_tune.sum()) - len(tune)


def load_dataset(directory: Path) -> Dataset:
    train = read_arrivals(directory / "train.csv", labelled=True)
    test = read_arrivals(directory / "test.csv", labelled=False)
    submission = pd.read_csv(
        directory / "sample_submission.csv", encoding="utf-8-sig", dtype={SAMPLE_ID: "string"},
    )
    validate_ids(submission, "sample_submission.csv")
    if set(submission.columns) != {SAMPLE_ID, TARGET}:
        raise ValueError("sample_submission.csv must contain SAMPLE_ID and CI_HOUR.")
    if set(test[SAMPLE_ID]) != set(submission[SAMPLE_ID]):
        raise ValueError("Inference and submission files have different sample IDs.")
    if train[SAMPLE_ID].isin(test[SAMPLE_ID]).any():
        raise ValueError("The training and inference files share sample IDs.")
    fit, tune, holdout, purged_fit, purged_tune = chronological_split(train)
    return Dataset(train, fit, tune, holdout, test, submission, purged_fit, purged_tune)


def split_summary(data: Dataset) -> pd.DataFrame:
    parts = ("train", "fit", "tune", "holdout", "test")
    return pd.DataFrame([
        {"split": name, "rows": len(frame), "ata_min_utc": frame["ATA"].min(),
         "ata_max_utc": frame["ATA"].max()}
        for name in parts
        for frame in [getattr(data, name)]
    ])
