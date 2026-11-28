"""Task 1 - Data pipeline: load -> validate schema -> clean -> save.

Every cleaning step is its own function with its own log message(s). Library code uses ``logging.getLogger(__name__)``;
handlers are configured only in the entry point (log_config.py).

Usage (from part2_python/):  python pipeline.py [--input CSV] [--output CSV] [--debug]
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
RAW_CSV = HERE.parent / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
CLEAN_CSV = HERE / "data" / "processed" / "traffic_clean.csv"

EXPECTED_COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "weather_description", "date_time", "traffic_volume"]
TEMP_VALID_K = (200.0, 330.0)     # Minneapolis-St Paul: -73 C to +57 C. 0 K (-273 C) is a sensor fault.
RAIN_MAX_MM_PER_H = 500.0         # record hourly rainfall is ~300 mm; the brief's 9,000 mm example is far beyond this
CLOUDS_VALID = (0, 100)           # percent
# Used to keep the MOST ADVERSE reported condition when one timestamp has several weather records.
WEATHER_SEVERITY = {"Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Fog": 3, "Drizzle": 3,
                    "Rain": 4, "Snow": 5, "Thunderstorm": 6, "Squall": 6}


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(HERE))
    except ValueError:
        return str(path)


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot continue; caught by the entry point for a graceful exit."""


# ----------------------------------------------------------------------------- load + validate
def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw CSV, translating low-level I/O and parsing failures into PipelineError."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise PipelineError(f"Input file not found: {path}") from exc
    except PermissionError as exc:
        raise PipelineError(f"No permission to read: {path}") from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise PipelineError(f"Could not parse CSV {path}: {exc}") from exc
    logger.info("Loaded raw file %s: %d rows, %d columns", Path(path).name, df.shape[0], df.shape[1])
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Fail fast if expected columns are missing - runs before any other processing."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise PipelineError(f"Schema validation failed; missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema has %d unexpected extra column(s) that will be ignored: %s", len(extra), extra)
    logger.info("Schema validated: all %d expected columns present", len(EXPECTED_COLUMNS))


# ----------------------------------------------------------------------------- cleaning steps
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace, fix case variants ('Sky is Clear' vs 'sky is clear', 'SQUALLS') and label non-holidays."""
    df = df.copy()
    before = df["weather_description"].astype("string")
    df["weather_description"] = before.str.strip().str.lower()
    n_desc = int((before != df["weather_description"]).sum())
    logger.warning("Standardised weather_description to lower case for %d rows (inconsistent capitalisation, e.g. 'Sky is Clear')", n_desc)

    before = df["weather_main"].astype("string")
    df["weather_main"] = before.str.strip().str.title()
    n_main = int((before != df["weather_main"]).sum())
    logger.info("Standardised weather_main whitespace/case: %d rows changed; categories=%s", n_main, sorted(df["weather_main"].dropna().unique()))

    n_hol = int(df["holiday"].isna().sum())
    df["holiday"] = df["holiday"].astype("string").str.strip().fillna("None")
    logger.warning("Filled holiday with 'None' for %d rows (blank means no holiday)", n_hol)
    return df


def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date_time; drop rows that cannot be parsed; sort chronologically."""
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    bad = int(df["date_time"].isna().sum())
    if bad:
        df = df.dropna(subset=["date_time"])
        logger.warning("Dropped %d rows with unparseable date_time", bad)
    else:
        logger.info("Parsed date_time for all %d rows (0 invalid)", len(df))
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    logger.info("Date range %s -> %s", df["date_time"].min(), df["date_time"].max())
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n = int(df.duplicated().sum())
    if n:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.warning("Dropped %d exact duplicate rows", n)
    else:
        logger.info("No exact duplicate rows found")
    return df


def resolve_duplicate_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Several rows can share one hour (one per weather description) with identical traffic_volume.

    Modelling needs one observation per hour, so keep the record with the most adverse weather (WEATHER_SEVERITY,
    ties broken by higher rain+snow) - the conservative choice for congestion/safety use.
    """
    df = df.copy()
    n_before = len(df)
    n_dup_ts = int(df.duplicated("date_time", keep=False).sum())
    df["_sev"] = df["weather_main"].map(WEATHER_SEVERITY).fillna(0)
    df["_precip"] = df["rain_1h"].fillna(0) + df["snow_1h"].fillna(0)
    conflicting = int((df.groupby("date_time")["traffic_volume"].nunique() > 1).sum())   # sanity: traffic must agree across duplicates
    if conflicting:
        logger.warning("%d timestamps have conflicting traffic_volume across duplicate rows", conflicting)
    df = (df.sort_values(["date_time", "_sev", "_precip"], ascending=[True, False, False], kind="stable")
            .drop_duplicates("date_time", keep="first").drop(columns=["_sev", "_precip"]).reset_index(drop=True))
    logger.warning("Collapsed duplicate timestamps to one row per hour: dropped %d rows (%d rows shared a timestamp; kept most adverse weather)",
                   n_before - len(df), n_dup_ts)
    return df


def impute_by_month(df: pd.DataFrame, bad: pd.Series, column: str, reason: str) -> pd.DataFrame:
    """Replace flagged values with the median of valid values in the SAME calendar month (explicit loop, not one global mean)."""
    df = df.copy()
    n_bad = int(bad.sum())
    if n_bad == 0:
        logger.info("%s: no invalid values found", column)
        return df
    months = df["date_time"].dt.month
    global_median = float(df.loc[~bad, column].median())
    for month in sorted(months[bad].unique()):
        in_month = months == month
        pool = df.loc[in_month & ~bad, column]
        fill = float(pool.median()) if len(pool) else global_median          # conditional fallback
        rows = bad & in_month
        df.loc[rows, column] = fill
        logger.debug("%s: month %02d -> %d rows imputed with monthly median %.3f", column, month, int(rows.sum()), fill)
    logger.warning("Imputed %d rows in '%s' with the median of the same calendar month (reason: %s)", n_bad, column, reason)
    return df


def handle_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Detect physically impossible sensor readings and fix them."""
    df = df.copy()
    bad_temp = (df["temp"] < TEMP_VALID_K[0]) | (df["temp"] > TEMP_VALID_K[1]) | df["temp"].isna()
    df = impute_by_month(df, bad_temp, "temp", f"temperature outside plausible {TEMP_VALID_K} K (e.g. 0 K sensor fault)")
    bad_rain = (df["rain_1h"] > RAIN_MAX_MM_PER_H) | (df["rain_1h"] < 0) | df["rain_1h"].isna()
    df = impute_by_month(df, bad_rain, "rain_1h", f"rain_1h outside 0-{RAIN_MAX_MM_PER_H:.0f} mm per hour")
    bad_snow = (df["snow_1h"] < 0) | df["snow_1h"].isna()
    df = impute_by_month(df, bad_snow, "snow_1h", "negative or missing snowfall")
    bad_cloud = (df["clouds_all"] < CLOUDS_VALID[0]) | (df["clouds_all"] > CLOUDS_VALID[1]) | df["clouds_all"].isna()
    df = impute_by_month(df, bad_cloud, "clouds_all", f"cloud cover outside {CLOUDS_VALID} %")
    bad_tv = (df["traffic_volume"] <= 0) | df["traffic_volume"].isna()     # target: drop, never impute
    n_tv = int(bad_tv.sum())
    if n_tv:
        df = df.loc[~bad_tv].reset_index(drop=True)
        logger.warning("Dropped %d rows with traffic_volume <= 0 (counter outage; target values are not imputed)", n_tv)
    else:
        logger.info("traffic_volume: no zero/negative readings")
    return df


# ----------------------------------------------------------------------------- orchestration
def run_pipeline(input_path: Path = RAW_CSV, output_path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Run all stages. Any failure is logged at ERROR with traceback and re-raised as PipelineError."""
    try:
        df = load_raw_data(input_path)
        validate_schema(df)                                   # before ANY other processing
        n_start = len(df)
        df = standardise_categoricals(df)
        df = parse_datetime(df)
        df = remove_exact_duplicates(df)
        df = resolve_duplicate_timestamps(df)
        df = handle_impossible_values(df)
        for col in ("temp", "rain_1h", "snow_1h"):
            df[col] = df[col].astype(float)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Pipeline complete: %d -> %d rows (%d removed in total); cleaned file saved to %s",
                    n_start, len(df), n_start - len(df), _rel(output_path))
        return df
    except PipelineError:
        logger.error("Pipeline cannot continue", exc_info=True)
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("Unexpected failure inside pipeline: %s", exc, exc_info=True)
        raise PipelineError(str(exc)) from exc


def main(argv=None) -> int:
    from log_config import setup_logging                      # handlers live in the entry point only
    parser = argparse.ArgumentParser(description="Traffic data cleaning pipeline")
    parser.add_argument("--input", type=Path, default=RAW_CSV)
    parser.add_argument("--output", type=Path, default=CLEAN_CSV)
    parser.add_argument("--log-file", type=Path, default=HERE / "pipeline.log")
    parser.add_argument("--debug", action="store_true", help="also log DEBUG intermediate values")
    args = parser.parse_args(argv)
    setup_logging(args.log_file, debug=args.debug)
    try:
        run_pipeline(args.input, args.output)
    except PipelineError:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
