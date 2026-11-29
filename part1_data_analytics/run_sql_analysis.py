"""Run every .sql file in sql/ against the SQLite database and save each result set to results/*.csv.
Usage (from repo root):  python part1_data_analytics/run_sql_analysis.py
"""
import logging
import math
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
DB_PATH, SQL_DIR, OUT_DIR = HERE / "database" / "traffic.sqlite", HERE / "sql", HERE / "results"


def _sqrt(x):
    """SQLite-compatible SQRT: NULL for NULL or negative input."""
    return None if x is None or x < 0 else math.sqrt(x)


def connect(path=DB_PATH) -> sqlite3.Connection:
    """Open the database with SQRT available. Some SQLite builds (e.g. Anaconda's) are compiled without math functions."""
    con = sqlite3.connect(path)
    con.create_function("SQRT", 1, _sqrt, deterministic=True)
    return con


def split_statements(text: str):
    stmts, buf = [], []
    for line in text.splitlines():
        buf.append(line)
        if line.rstrip().endswith(";") and not line.strip().startswith("--"):
            stmts.append("\n".join(buf))
            buf = []
    return [s for s in stmts if re.search(r"^\s*(SELECT|WITH|PRAGMA)", s, re.I | re.M)]


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    with connect() as con:
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            for i, stmt in enumerate(split_statements(sql_file.read_text()), start=1):
                df = pd.read_sql_query(stmt, con)
                out = OUT_DIR / f"{sql_file.stem}_q{i}.csv"
                df.to_csv(out, index=False)
                logger.info("%s query %d -> %d rows -> %s", sql_file.name, i, len(df), out.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    try:
        main()
    except (sqlite3.Error, OSError) as exc:
        logger.error("SQL analysis failed: %s", exc, exc_info=True)
        sys.exit(1)
