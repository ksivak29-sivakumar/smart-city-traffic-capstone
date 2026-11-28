"""Task 2 - Feature engineering with NumPy and pandas (ML-ready features + congestion target).
Usage (from part2_python/):  python feature_engineering.py [--debug]
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import WEATHER_SEVERITY

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CLEAN_CSV = HERE / "data" / "processed" / "traffic_clean.csv"
FEATURES_CSV = HERE / "data" / "processed" / "traffic_features.csv"

SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]              # also used by the Part 3 proxy risk label
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]
PRECIP_WEATHER = ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]
CONGESTION_LABELS = ["Low", "Medium", "High", "Severe"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["date_time"]
    df["year"], df["month"], df["hour"] = dt.dt.year, dt.dt.month, dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek                     # Monday=0 ... Sunday=6
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    # Cyclical encodings so 23:00 and 00:00 (Sunday/Monday, Dec/Jan) are neighbours, not opposite ends
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df["hour"] / 24), np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * df["day_of_week"] / 7), np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * df["month"] / 12), np.cos(2 * np.pi * df["month"] / 12)
    df["is_rush_hour"] = ((df["is_weekend"] == 0) & df["hour"].isin([6, 7, 8, 15, 16, 17])).astype(int)
    # The raw 'holiday' column is set only on the first hour of a holiday, so flag the whole calendar date
    holiday_dates = set(df.loc[df["holiday"] != "None", "date_time"].dt.date)
    df["is_holiday"] = df["date_time"].dt.date.isin(holiday_dates).astype(int)
    logger.debug("Holiday dates found: %d; hours flagged is_holiday=1: %d", len(holiday_dates), int(df["is_holiday"].sum()))
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    dummies = pd.get_dummies(df["weather_main"], prefix="wx", dtype=int)
    df = pd.concat([df, dummies], axis=1)
    logger.debug("One-hot weather columns created: %s", list(dummies.columns))
    df["weather_severity"] = df["weather_main"].map(WEATHER_SEVERITY).fillna(0).astype(int)   # ordinal 0-6
    df["is_precip"] = ((df["rain_1h"] > 0) | (df["snow_1h"] > 0) | df["weather_main"].isin(PRECIP_WEATHER)).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["rain_log1p"] = np.log1p(df["rain_1h"])               # rain is extremely right-skewed
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_c"] = df["temp"] - 273.15
    mean, std = df["temp_c"].mean(), df["temp_c"].std(ddof=0)
    df["temp_z"] = (df["temp_c"] - mean) / std                         # z-score
    logger.debug("temp_c scaling parameters: mean=%.4f std=%.4f", mean, std)
    lo, hi = df["clouds_all"].min(), df["clouds_all"].max()
    df["clouds_minmax"] = (df["clouds_all"] - lo) / (hi - lo)         # min-max to [0, 1]
    logger.debug("clouds_all scaling parameters: min=%s max=%s", lo, hi)
    return df


def add_congestion_target(df: pd.DataFrame) -> pd.DataFrame:
    """Data-driven congestion category from quartiles of traffic_volume (the same rule the brief uses in Part 3).

    Low <= Q1 < Medium <= Q2 (median) < High <= Q3 < Severe. Each class holds ~25% of hours -> a balanced multi-class target whose
    thresholds are learned from the data. A second absolute flag (is_congested: volume > 5,500) keeps continuity with Part 1.
    """
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).to_numpy()
    logger.debug("Quartile thresholds for congestion_category: Q1=%.1f Q2=%.1f Q3=%.1f", q1, q2, q3)
    df["congestion_category"] = pd.cut(df["traffic_volume"], bins=[-np.inf, q1, q2, q3, np.inf], labels=CONGESTION_LABELS).astype(str)
    df["is_congested"] = (df["traffic_volume"] > 5500).astype(int)
    logger.debug("congestion_category counts: %s", df["congestion_category"].value_counts().to_dict())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Feature engineering - shape BEFORE: %d rows x %d columns", *df.shape)
    logger.info("BEFORE columns: %s", ", ".join(df.columns))
    logger.info("BEFORE null cells: %d", int(df.isna().sum().sum()))
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["holiday"] = df["holiday"].fillna("None")   # pandas reads the string "None" back from CSV as NaN
    original = set(df.columns)
    for step in (add_time_features, add_weather_features, add_scaled_features, add_congestion_target):
        before_cols = set(df.columns)
        df = step(df)
        logger.info("Step %s done (now %d columns); added: %s", step.__name__, df.shape[1], ", ".join(c for c in df.columns if c not in before_cols))
    logger.info("Feature engineering - shape AFTER: %d rows x %d columns", *df.shape)
    logger.info("AFTER: %d new engineered columns; original columns kept: %s", df.shape[1] - len(original), original <= set(df.columns))
    logger.info("AFTER null cells: %d", int(df.isna().sum().sum()))
    return df


def main(argv=None) -> int:
    from log_config import setup_logging
    parser = argparse.ArgumentParser(description="Feature engineering")
    parser.add_argument("--input", type=Path, default=CLEAN_CSV)
    parser.add_argument("--output", type=Path, default=FEATURES_CSV)
    parser.add_argument("--log-file", type=Path, default=HERE / "pipeline.log")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.log_file, debug=args.debug, mode="a")
    try:
        df = engineer_features(pd.read_csv(args.input, parse_dates=["date_time"]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        logger.info("Saved engineered features to %s", args.output.name)
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Feature engineering failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
