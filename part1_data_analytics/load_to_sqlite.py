"""Task 1.1 - Load the Metro Interstate traffic CSV into SQLite and verify the load.
Usage (from repo root):  python part1_data_analytics/load_to_sqlite.py
"""
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
DB_PATH = Path(__file__).resolve().parent / "database" / "traffic.sqlite"
EXPECTED_COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "weather_description", "date_time", "traffic_volume"]


def load(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> None:
    df = pd.read_csv(csv_path)
    logger.info("Read %s: %d rows x %d columns", csv_path.name, *df.shape)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {sorted(missing)}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        df.to_sql("traffic", con, if_exists="replace", index=False)     # replace -> idempotent
        con.execute("CREATE INDEX IF NOT EXISTS idx_traffic_dt ON traffic(date_time)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_traffic_weather ON traffic(weather_main)")
        db_rows = con.execute("SELECT COUNT(*) FROM traffic").fetchone()[0]
        db_cols = len(con.execute("PRAGMA table_info(traffic)").fetchall())
    if db_rows != len(df):
        raise RuntimeError(f"Row count mismatch: csv={len(df)} db={db_rows}")
    logger.info("Verified SQLite table 'traffic': %d rows, %d columns -> %s", db_rows, db_cols, db_path.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    try:
        load()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        logger.error("Load failed: %s", exc, exc_info=True)
        sys.exit(1)
