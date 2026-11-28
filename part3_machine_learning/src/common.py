"""Shared paths, data loading, feature construction and the proxy accident-risk label (Part 3).

``make_model_features`` is used for training AND serving (Flask API, recommender) so there is no training/serving skew.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
PART2 = ROOT / "part2_python"
FEATURES_CSV = PART2 / "data" / "processed" / "traffic_features.csv"
MODELS_DIR, RESULTS_DIR, FIG_DIR, MLRUNS_DIR = P3 / "models", P3 / "results", P3 / "figures", P3 / "mlruns"
RANDOM_STATE = 42

sys.path.insert(0, str(PART2))                       # reuse Part 2 definitions so the proxy label is identical across the repo
from feature_engineering import SEVERE_WEATHER, LOW_VISIBILITY_WEATHER, PRECIP_WEATHER  # noqa: E402
from pipeline import WEATHER_SEVERITY  # noqa: E402

WEATHER_CATEGORIES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend", "is_rush_hour", "is_holiday"]
WEATHER_FEATURES = [f"wx_{w}" for w in WEATHER_CATEGORIES] + ["is_precip", "is_low_visibility", "is_severe_weather", "weather_severity", "temp_c", "rain_log1p", "snow_1h", "clouds_all"]
FEATURE_COLUMNS = TIME_FEATURES + WEATHER_FEATURES

# Feature GROUPS: grouped Shapley explanations treat hour_sin/hour_cos/is_rush_hour as one "Hour of day" feature
FEATURE_GROUPS = {
    "Hour of day": ["hour_sin", "hour_cos", "is_rush_hour"],
    "Day of week": ["dow_sin", "dow_cos", "is_weekend"],
    "Month / season": ["month_sin", "month_cos"],
    "Holiday": ["is_holiday"],
    "Weather type": [f"wx_{w}" for w in WEATHER_CATEGORIES] + ["is_precip", "is_low_visibility", "is_severe_weather", "weather_severity"],
    "Temperature": ["temp_c"],
    "Rain / snow": ["rain_log1p", "snow_1h"],
    "Cloud cover": ["clouds_all"],
}
TRAIN_END_YEAR = 2017       # chronological split: train 2012-2017, test 2018 (forecasting the future)


def congestion_thresholds(volume: pd.Series) -> tuple:
    q1, q2, q3 = volume.quantile([0.25, 0.5, 0.75]).to_numpy()
    return float(q1), float(q2), float(q3)


def add_proxy_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Brief's congestion quartile categories + PROXY accident-risk label (NOT real accidents)."""
    q1, q2, q3 = congestion_thresholds(df["traffic_volume"])

    def bucket(v):
        return "Low" if v <= q1 else "Medium" if v <= q2 else "High" if v <= q3 else "Severe"

    df = df.copy()
    df["congestion_category"] = df["traffic_volume"].apply(bucket)
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy label: high_risk prevalence %.2f%% (%d of %d hours); thresholds Q1=%.0f Q2=%.0f Q3=%.0f",
                100 * df["high_risk"].mean(), int(df["high_risk"].sum()), len(df), q1, q2, q3)
    return df


def make_model_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Model matrix from RAW inputs: date_time, weather_main, temp_c, rain_1h, snow_1h, clouds_all, (is_holiday)."""
    out = pd.DataFrame(index=raw.index)
    dt = pd.to_datetime(raw["date_time"])
    hour, dow, month = dt.dt.hour, dt.dt.dayofweek, dt.dt.month
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_rush_hour"] = ((out["is_weekend"] == 0) & hour.isin([6, 7, 8, 15, 16, 17])).astype(int)
    out["is_holiday"] = raw["is_holiday"].astype(int) if "is_holiday" in raw else 0
    wm = raw["weather_main"].astype(str)
    for w in WEATHER_CATEGORIES:
        out[f"wx_{w}"] = (wm == w).astype(int)               # unknown categories -> all zeros
    out["is_precip"] = ((raw["rain_1h"] > 0) | (raw["snow_1h"] > 0) | wm.isin(PRECIP_WEATHER)).astype(int)
    out["is_low_visibility"] = wm.isin(LOW_VISIBILITY_WEATHER).astype(int)
    out["is_severe_weather"] = wm.isin(SEVERE_WEATHER).astype(int)
    out["weather_severity"] = wm.map(WEATHER_SEVERITY).fillna(0).astype(int)
    out["temp_c"] = raw["temp_c"].astype(float)
    out["rain_log1p"] = np.log1p(raw["rain_1h"].astype(float))
    out["snow_1h"] = raw["snow_1h"].astype(float)
    out["clouds_all"] = raw["clouds_all"].astype(float)
    return out[FEATURE_COLUMNS]


def load_dataset() -> pd.DataFrame:
    """Load the Part 2 engineered dataset (running Part 2 first if missing) and add proxy labels."""
    if not FEATURES_CSV.exists():
        logger.warning("Part 2 features not found - running the Part 2 pipeline first")
        import pipeline, feature_engineering
        feature_engineering.engineer_features(pipeline.run_pipeline()).to_csv(FEATURES_CSV, index=False)
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date_time"])
    df["holiday"] = df["holiday"].fillna("None")
    logger.info("Loaded Part 2 features: %d rows x %d columns (%s -> %s)", *df.shape, df.date_time.min().date(), df.date_time.max().date())
    return add_proxy_labels(df)


def temporal_split(df: pd.DataFrame):
    train, test = df[df["date_time"].dt.year <= TRAIN_END_YEAR], df[df["date_time"].dt.year > TRAIN_END_YEAR]
    logger.info("Chronological split: train=%d rows (<= %d), test=%d rows (> %d)", len(train), TRAIN_END_YEAR, len(test), TRAIN_END_YEAR)
    return train, test
