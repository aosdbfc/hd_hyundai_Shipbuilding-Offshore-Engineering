"""Arrival-time features shared by the baseline and all AutoML frameworks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC, WEATHER, Dataset


FEATURE_GROUPS = {
    "calendar": ("ata_month", "ata_weekday", "ata_weekend", "local_hour_sin", "local_hour_cos"),
    "vessel_port": ("port_key", "port_ship_type", "ship_footprint_m2",
                    "length_to_breadth", "draught_to_depth", "ship_to_port_area"),
    "weather": ("wind_speed_mps", "weather_missing_count"),
    "traffic": ("port_arrivals_24h", "port_arrivals_7d", "port_traffic_ratio"),
}
RAW_FEATURES = (*CATEGORICAL, *NUMERIC, "ata_elapsed_days")
ALL_FEATURES = (*RAW_FEATURES, *(col for cols in FEATURE_GROUPS.values() for col in cols))
CATEGORICAL_FEATURES = (*CATEGORICAL, "port_key", "port_ship_type")
DAY_NS = 86400 * 10**9


def port_key(frame: pd.DataFrame) -> pd.Series:
    return frame["ARI_CO"].fillna("<unknown>") + "/" + frame["ARI_PO"].fillna("<unknown>")


def positive_ratio(top: pd.Series, bottom: pd.Series) -> pd.Series:
    """An unavailable or invalid dimension stays missing."""
    return top.where(top > 0).div(bottom.where(bottom > 0))


class ArrivalHistory:
    """Index observed training arrivals without storing any waiting-time labels."""

    def __init__(self, arrivals: pd.DataFrame):
        timestamps = arrivals["ATA"].astype("int64").to_numpy()
        self.by_port = {
            key: np.sort(timestamps[positions])
            for key, positions in arrivals.groupby(port_key(arrivals), sort=False).indices.items()
        }

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        timestamps = frame["ATA"].astype("int64").to_numpy()
        daily = np.zeros(len(frame), dtype=np.int32)
        weekly = np.zeros(len(frame), dtype=np.int32)
        for key, positions in frame.groupby(port_key(frame), sort=False).indices.items():
            previous = self.by_port.get(key)
            if previous is None:
                continue
            current = timestamps[positions]
            # Left side excludes the current arrival and all arrivals at the same ATA.
            end = np.searchsorted(previous, current, side="left")
            daily[positions] = end - np.searchsorted(previous, current - DAY_NS)
            weekly[positions] = end - np.searchsorted(previous, current - 7 * DAY_NS)
        return daily, weekly


def make_features(frame: pd.DataFrame, history: ArrivalHistory) -> pd.DataFrame:
    features = frame[[*CATEGORICAL, *NUMERIC]].copy()
    ata = frame["ATA"]
    features["ata_elapsed_days"] = ata.astype("int64") / DAY_NS
    features["ata_month"] = ata.dt.month
    features["ata_weekday"] = ata.dt.dayofweek
    features["ata_weekend"] = ata.dt.dayofweek.ge(5).astype("int8")
    local_hour = frame["ATA_LT"].where(frame["ATA_LT"].between(0, 23))
    hour_angle = 2 * np.pi * local_hour / 24
    features["local_hour_sin"] = np.sin(hour_angle)
    features["local_hour_cos"] = np.cos(hour_angle)

    features["port_key"] = port_key(frame)
    features["port_ship_type"] = (
        features["port_key"] + "/" + frame["SHIP_TYPE_CATEGORY"].fillna("<unknown>")
    )
    footprint = frame["LENGTH"].where(frame["LENGTH"] > 0) * frame["BREADTH"].where(
        frame["BREADTH"] > 0,
    )
    features["ship_footprint_m2"] = footprint
    features["length_to_breadth"] = positive_ratio(frame["LENGTH"], frame["BREADTH"])
    features["draught_to_depth"] = positive_ratio(frame["DRAUGHT"], frame["DEPTH"])
    features["ship_to_port_area"] = positive_ratio(footprint, frame["PORT_SIZE"] * 1_000_000)
    features["wind_speed_mps"] = np.hypot(frame["U_WIND"], frame["V_WIND"])
    features["weather_missing_count"] = frame[list(WEATHER)].isna().sum(axis=1)

    daily, weekly = history.transform(frame)
    features["port_arrivals_24h"] = daily
    features["port_arrivals_7d"] = weekly
    features["port_traffic_ratio"] = (1 + daily) / (1 + weekly / 7)

    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].fillna("<unknown>").astype(object)
    numerics = features.columns.difference(CATEGORICAL_FEATURES, sort=False)
    features[numerics] = features[numerics].astype("float32")
    return features[list(ALL_FEATURES)]


@dataclass
class FeatureSplits:
    fit: pd.DataFrame
    tune: pd.DataFrame
    holdout: pd.DataFrame
    test: pd.DataFrame | None


def prepare_features(data: Dataset, predict_test: bool) -> FeatureSplits:
    history = ArrivalHistory(data.train[["ARI_CO", "ARI_PO", "ATA"]])
    return FeatureSplits(
        make_features(data.fit, history),
        make_features(data.tune, history),
        make_features(data.holdout, history),
        make_features(data.test, history) if predict_test else None,
    )
