from __future__ import annotations

from typing import Iterable

import pandas as pd

CROP_FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
CROP_TARGET = "label"

CLUSTER_FEATURES = [
    "N",
    "P",
    "K",
    "ph",
    "rainfall",
]

YIELD_FEATURES = [
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
    "Year",
]
YIELD_TARGET = "hg/ha_yield"


def ensure_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(f"{dataset_name} missing columns: {missing_list}")


def iqr_clip(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    clipped = df.copy()
    for col in columns:
        series = pd.to_numeric(clipped[col], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        clipped[col] = series.clip(lower, upper)
    return clipped


def preprocess_crop_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    ensure_columns(df, CROP_FEATURES + [CROP_TARGET], "Crop recommendation dataset")
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    for col in CROP_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    cleaned = iqr_clip(cleaned, CROP_FEATURES)
    return cleaned


def preprocess_crop_yield(df: pd.DataFrame) -> pd.DataFrame:
    ensure_columns(df, YIELD_FEATURES + [YIELD_TARGET], "Crop yield dataset")
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    for col in YIELD_FEATURES + [YIELD_TARGET]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    cleaned = iqr_clip(cleaned, YIELD_FEATURES)
    return cleaned
