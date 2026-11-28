"""Task 4 - Mini Traffic Analytics command-line application.

Commands (run from part2_python/):
    python -m mini_app.traffic_cli at --datetime "2017-05-10 17:00"        traffic + weather at a date/time
    python -m mini_app.traffic_cli peak --top 5 [--day-type weekday]       highest-traffic hours of the day
    python -m mini_app.traffic_cli compare                                 weekday vs weekend traffic
    python -m mini_app.traffic_cli recommend --day-type weekday [--weather Rain] [--window 1]
    python -m mini_app.traffic_cli weather --condition Rain                weather vs traffic summary

Logging: every invocation is logged at INFO with its arguments; invalid input is logged as a clear ERROR (no traceback).
print() is used ONLY for the answer shown to the user. Logs go to the console (stderr) and mini_app/app.log.
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
FEATURES_CSV = HERE.parent / "data" / "processed" / "traffic_features.csv"
LOG_FILE = HERE / "app.log"
DAY_TYPES = {"weekday": 0, "weekend": 1}


class UserInputError(ValueError):
    """Invalid user input (malformed date, unknown weather, ...). Reported as a clean ERROR line."""


def load_data(path: Path = FEATURES_CSV) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, parse_dates=["date_time"])
    except FileNotFoundError as exc:
        raise UserInputError(f"Processed data not found at {path}. Run 'python run_all.py' first.") from exc
    df["holiday"] = df["holiday"].fillna("None")
    logger.debug("Loaded %d rows from %s", len(df), path)
    return df


def _match_weather(df: pd.DataFrame, name: str) -> str:
    known = sorted(df["weather_main"].unique())
    match = [w for w in known if w.lower() == name.lower()]
    if not match:
        raise UserInputError(f"Unknown weather '{name}'. Choose from: {', '.join(known)}.")
    return match[0]


def _subset(df: pd.DataFrame, day_type):
    if day_type is None:
        return df
    if day_type not in DAY_TYPES:
        raise UserInputError(f"Unknown day type '{day_type}'. Choose 'weekday' or 'weekend'.")
    return df[df["is_weekend"] == DAY_TYPES[day_type]]


def cmd_at(df, args) -> str:
    try:
        ts = pd.to_datetime(args.datetime, format="%Y-%m-%d %H:%M")
    except (ValueError, TypeError) as exc:
        raise UserInputError(f"Malformed date/time '{args.datetime}'. Use 'YYYY-MM-DD HH:MM', e.g. '2017-05-10 17:00'.") from exc
    row = df[df["date_time"] == ts.floor("h")]
    if row.empty:
        near = df.iloc[(df["date_time"] - ts).abs().argsort()[:1]]["date_time"].iloc[0]
        raise UserInputError(f"No record for {ts:%Y-%m-%d %H:00}. The data has gaps; the nearest recorded hour is {near}.")
    r = row.iloc[0]
    return (f"{r.date_time:%A %Y-%m-%d %H:%M}\n  Traffic volume : {int(r.traffic_volume):,} vehicles/h ({r.congestion_category})\n"
            f"  Weather        : {r.weather_main} ({r.weather_description})\n  Temperature    : {r.temp_c:.1f} C\n"
            f"  Rain / snow    : {r.rain_1h:.1f} mm / {r.snow_1h:.1f} mm      Cloud cover: {int(r.clouds_all)}%\n  Public holiday : {'yes' if r.is_holiday else 'no'}")


def cmd_peak(df, args) -> str:
    if not 1 <= args.top <= 24:
        raise UserInputError("--top must be between 1 and 24.")
    prof = _subset(df, args.day_type).groupby("hour").traffic_volume.agg(["mean", "count"]).sort_values("mean", ascending=False).head(args.top)
    lines = [f"Top {args.top} highest-traffic hours ({args.day_type or 'all days'}):"]
    lines += [f"  {i}. {h:02d}:00-{h:02d}:59  avg {r['mean']:,.0f} vehicles/h  (n={int(r['count']):,})" for i, (h, r) in enumerate(prof.iterrows(), 1)]
    return "\n".join(lines)


def cmd_compare(df, args) -> str:
    g = df.groupby("is_weekend").traffic_volume.agg(["mean", "median", "max"])
    cong = df.groupby("is_weekend").is_congested.mean() * 100
    wd, we = g.loc[0], g.loc[1]
    return (f"Weekday vs weekend traffic (vehicles/h)\n  Weekday: mean {wd['mean']:,.0f} | median {wd['median']:,.0f} | max {wd['max']:,.0f} | congested hours {cong[0]:.1f}%\n"
            f"  Weekend: mean {we['mean']:,.0f} | median {we['median']:,.0f} | max {we['max']:,.0f} | congested hours {cong[1]:.1f}%\n"
            f"  Weekend traffic is {100 * (1 - we['mean'] / wd['mean']):.0f}% lower on average.")


def cmd_recommend(df, args) -> str:
    sub = _subset(df, args.day_type)
    if args.weather:
        wx = _match_weather(df, args.weather)
        sub = sub[sub["weather_main"] == wx]
        if sub["hour"].nunique() < 20:
            raise UserInputError(f"Too little data for {wx} on a {args.day_type or 'typical'} day to recommend reliably.")
    if not 1 <= args.window <= 6:
        raise UserInputError("--window must be between 1 and 6 hours.")
    lo, hi = args.earliest, args.latest
    if not 0 <= lo < hi <= 24:
        raise UserInputError("--earliest/--latest must satisfy 0 <= earliest < latest <= 24.")
    prof = sub.groupby("hour").traffic_volume.mean()
    candidates = []
    for h in range(lo, hi - args.window + 1):                              # sliding window over the allowed hours
        hours = range(h, h + args.window)
        if all(x in prof.index for x in hours):
            candidates.append((sum(prof[x] for x in hours) / args.window, h))
    if not candidates:
        raise UserInputError("No complete windows available for those settings.")
    candidates.sort()
    best, worst = candidates[0], candidates[-1]
    wxt = f" in {args.weather} weather" if args.weather else ""
    return (f"For a {args.day_type or 'typical'} journey{wxt}, consider travelling between {best[1]:02d}:00 and {best[1] + args.window:02d}:00, when historical traffic averages "
            f"{best[0]:,.0f} vehicles/h (searched {lo:02d}:00-{hi:02d}:00). Avoid {worst[1]:02d}:00-{worst[1] + args.window:02d}:00, which averages {worst[0]:,.0f} vehicles/h "
            f"({worst[0] / best[0]:.1f}x busier). Based on {len(sub):,} historical hours.")


def cmd_weather(df, args) -> str:
    wx = _match_weather(df, args.condition)
    sub = df[df["weather_main"] == wx]
    return (f"{wx}: {len(sub):,} hours recorded\n  Avg traffic {sub.traffic_volume.mean():,.0f} vehicles/h (all hours: {df.traffic_volume.mean():,.0f})\n"
            f"  Congested (>5,500) in {100 * sub.is_congested.mean():.1f}% of those hours\n  Avg temperature {sub.temp_c.mean():.1f} C | avg rain {sub.rain_1h.mean():.2f} mm/h | avg cloud cover {sub.clouds_all.mean():.0f}%")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="traffic_cli", description="Query the processed Minneapolis I-94 traffic dataset")
    p.add_argument("--debug", action="store_true", help="show DEBUG logs")
    sub = p.add_subparsers(dest="command")                     # optional: no command -> show help (see main)
    sub.add_parser("at", help="traffic and weather at a date/time").add_argument("--datetime", required=True, help="'YYYY-MM-DD HH:MM'")
    k = sub.add_parser("peak", help="highest-traffic hours"); k.add_argument("--top", type=int, default=5); k.add_argument("--day-type", choices=list(DAY_TYPES))
    sub.add_parser("compare", help="weekday vs weekend")
    r = sub.add_parser("recommend", help="recommended travel window")
    r.add_argument("--day-type", choices=list(DAY_TYPES), default="weekday"); r.add_argument("--weather"); r.add_argument("--window", type=int, default=1)
    r.add_argument("--earliest", type=int, default=6); r.add_argument("--latest", type=int, default=22)
    sub.add_parser("weather", help="weather vs traffic").add_argument("--condition", required=True)
    return p


COMMANDS = {"at": cmd_at, "peak": cmd_peak, "compare": cmd_compare, "recommend": cmd_recommend, "weather": cmd_weather}


def main(argv=None) -> int:
    import importlib.util

    log_config_path = HERE.parent / "log_config.py"
    spec = importlib.util.spec_from_file_location("log_config", log_config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load logging configuration from {log_config_path}")
    log_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_config)
    setup_logging = log_config.setup_logging             # entry point configures handlers
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:                                   # run with no command: show usage instead of failing
        parser.print_help()
        return 0
    setup_logging(LOG_FILE, debug=args.debug, mode="a")
    arg_text = {k: v for k, v in vars(args).items() if k not in ("command", "debug") and v is not None}
    logger.info("Command invoked: %s | arguments: %s", args.command, arg_text)
    try:
        result = COMMANDS[args.command](load_data(), args)
    except UserInputError as exc:
        logger.error("Invalid input: %s", exc)                  # clear ERROR, no raw traceback
        return 2
    print(result)                                              # answer for the end user (CLI output, not status reporting)
    return 0


if __name__ == "__main__":
    sys.exit(main())
