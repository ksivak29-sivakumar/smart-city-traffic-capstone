"""Task 3 - Matplotlib visualisations. Each figure is saved to figures/ and logged at INFO with its path.
Interpretation text is computed from the data so it always matches the plotted numbers.
Usage (from part2_python/):  python visualizations.py [--debug]
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FEATURES_CSV = HERE / "data" / "processed" / "traffic_features.csv"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CONG_COLORS = {"Low": "#9ecae1", "Medium": "#6baed6", "High": "#fd8d3c", "Severe": "#d94801"}


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path.relative_to(HERE))
    return path


def fig_hourly_weekday_weekend(df: pd.DataFrame) -> str:
    prof = df.groupby(["is_weekend", "hour"]).traffic_volume.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(prof.index, prof[0], marker="o", label="Weekday", color="#1f78b4")
    ax.plot(prof.index, prof[1], marker="s", label="Weekend", color="#e31a1c")
    ax.set(title="Average traffic volume by hour: weekday vs weekend", xlabel="Hour of day", ylabel="Vehicles per hour", xticks=range(0, 24, 2))
    ax.grid(alpha=.3); ax.legend()
    _save(fig, "fig1_hourly_weekday_vs_weekend.png")
    return (f"Weekdays show a double commuter peak (morning ~{prof[0].loc[7]:.0f} at 07:00; afternoon peak {prof[0].max():.0f} at {prof[0].idxmax()}:00) with a trough of "
            f"{prof[0].min():.0f} at {prof[0].idxmin()}:00. Weekends have no sharp rush hours: one broad midday-afternoon hump peaking at {prof[1].idxmax()}:00 "
            f"({prof[1].max():.0f}). Weekday traffic at 07:00 is {prof[0].loc[7] / prof[1].loc[7]:.1f}x the weekend level.")


def fig_heatmap_hour_dow(df: pd.DataFrame) -> str:
    grid = df.pivot_table(index="day_of_week", columns="hour", values="traffic_volume", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set(title="Mean traffic volume: day of week x hour", xlabel="Hour of day", yticks=range(7), xticks=range(0, 24, 2))
    ax.set_yticklabels(DAYS); ax.set_xticklabels(range(0, 24, 2))
    fig.colorbar(im, ax=ax, label="Vehicles per hour")
    _save(fig, "fig2_heatmap_day_hour.png")
    peak = grid.stack().idxmax()
    wk = grid.loc[0:4, 16]
    return (f"Monday-Friday carry intense morning and late-afternoon bands, while Saturday and Sunday are pale. The single busiest slot is {DAYS[peak[0]]} {peak[1]}:00 "
            f"({grid.stack().max():.0f} vehicles/h). At 16:00 the weekday range is only {wk.min():.0f} ({DAYS[int(wk.idxmin())]}) to {wk.max():.0f} ({DAYS[int(wk.idxmax())]}), "
            f"versus {grid.loc[5, 16]:.0f} on Saturday and {grid.loc[6, 16]:.0f} on Sunday.")


def fig_weather(df: pd.DataFrame) -> str:
    g = df.groupby("weather_main").traffic_volume.agg(["mean", "sem", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(g.index, g["mean"], xerr=1.96 * g["sem"].fillna(0), color="#41ab5d", ecolor="#333", capsize=3)
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        ax.text(m + 40, i, f"n={n:,}", va="center", fontsize=8)
    ax.set(title="Average traffic volume by weather condition (95% CI)", xlabel="Vehicles per hour")
    _save(fig, "fig3_traffic_by_weather.png")
    big = g[g["count"] >= 100]
    diff = g.loc["Clouds", "mean"] - g.loc["Clear", "mean"]
    return (f"Averages range from {big['mean'].min():.0f} ({big['mean'].idxmin()}) to {big['mean'].max():.0f} ({big['mean'].idxmax()}) among conditions with at least 100 hours. "
            f"Cloudy hours average {diff:.0f} vehicles more than clear hours, but the hours differ in time-of-day mix (Part 1: the odds ratio is ~1 once hour of day is held fixed), "
            f"so weather labels alone should not be read as a cause. Squall (n={g.loc['Squall', 'count']}) is too small to interpret.")


def fig_temperature(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    hb = ax.hexbin(df.temp_c, df.traffic_volume, gridsize=45, cmap="viridis", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log10(hours)")
    m = df.groupby(pd.cut(df.temp_c, bins=np.arange(-30, 45, 5)), observed=True).traffic_volume.mean()
    ax.plot([iv.mid for iv in m.index], m.values, color="red", marker="o", label="5 C band mean")
    ax.set(title="Temperature vs traffic volume", xlabel="Temperature (C)", ylabel="Vehicles per hour"); ax.legend()
    _save(fig, "fig4_temperature_vs_traffic.png")
    return (f"Correlation is weak (r = {df.temp_c.corr(df.traffic_volume):.2f}). The mean line is roughly flat from -20 C to 20 C, then climbs: hours above 25 C average "
            f"{df[df.temp_c > 25].traffic_volume.mean():.0f} vehicles versus {df.traffic_volume.mean():.0f} overall. The horizontal bands (~0 and ~5,000) come from the day/night cycle, which dominates the cloud of points.")


def fig_distribution(df: pd.DataFrame) -> str:
    q = df.traffic_volume.quantile([.25, .5, .75]).to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(df.traffic_volume, bins=60, color="#6a51a3", alpha=.85)
    for v, lab in zip(q, ["Q1", "Median", "Q3"]):
        ax.axvline(v, color="k", ls="--", lw=1); ax.text(v, ax.get_ylim()[1] * .93, f" {lab}\n {v:.0f}", fontsize=8)
    ax.axvline(5500, color="red", lw=1.5); ax.text(5520, ax.get_ylim()[1] * .6, "5,500\n(Part 1\ncongestion)", color="red", fontsize=8)
    ax.set(title="Distribution of hourly traffic volume", xlabel="Vehicles per hour", ylabel="Hours")
    _save(fig, "fig5_traffic_distribution.png")
    return (f"The distribution is not bell-shaped: a large spike near zero (night hours; {np.mean(df.traffic_volume < 1000):.0%} of hours are under 1,000) and a broad second mass "
            f"between roughly 4,000 and 6,000. Quartile cut-points are {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}; only {df.is_congested.mean():.1%} of hours exceed the 5,500 congestion threshold, "
            f"so congestion is a concentrated, predictable rush-hour phenomenon.")


def fig_congestion_over_time(df: pd.DataFrame) -> str:
    ym = df.date_time.dt.to_period("M")
    share = df.groupby(ym).is_congested.mean() * 100
    share = share[df.groupby(ym).size() >= 200]              # sparse months are not shown
    cat = df.groupby(["hour", "congestion_category"]).size().unstack(fill_value=0)
    cat = cat.div(cat.sum(axis=1), axis=0)[["Low", "Medium", "High", "Severe"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(share.index.to_timestamp(), share.values, width=25, color="#d94801")
    axes[0].set(title="Share of hours above 5,500 vehicles, by month (months with >=200 hours)", ylabel="% of hours")
    axes[0].tick_params(axis="x", rotation=30)
    bottom = np.zeros(24)
    for c in cat.columns:
        axes[1].bar(cat.index, cat[c], bottom=bottom, color=CONG_COLORS[c], label=c); bottom += cat[c].to_numpy()
    axes[1].set(title="Congestion category mix by hour of day", xlabel="Hour", ylabel="Share of hours")
    axes[1].legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(fig, "fig6_congestion_patterns.png")
    sev_hours = cat.index[cat["Severe"] > .5].tolist()
    slope = np.polyfit(np.arange(len(share)) / 12.0, share.to_numpy(), 1)[0]
    return (f"Monthly congestion share (months with enough data) ranges from {share.min():.0f}% ({share.idxmin()}) to {share.max():.0f}% ({share.idxmax()}); a straight-line fit gives "
            f"{slope:+.1f} percentage points per year, small relative to the month-to-month spread, though gaps in the record (mid-2014 to mid-2015) limit how far this can be trusted. "
            f"By hour, 'Severe' (top-quartile volume) dominates at {', '.join(f'{h}:00' for h in sev_hours)}, while night hours are almost entirely 'Low'.")


def make_all_figures(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    out = {fn.__name__: fn(df) for fn in (fig_hourly_weekday_weekend, fig_heatmap_hour_dow, fig_weather, fig_temperature, fig_distribution, fig_congestion_over_time)}
    lines = ["# Figure interpretations (generated by visualizations.py)\n"]
    for i, (name, text) in enumerate(out.items(), start=1):
        lines.append(f"**Figure {i} - {name.replace('fig_', '').replace('_', ' ')}.** {text}\n")
    (FIG_DIR / "INTERPRETATIONS.md").write_text("\n".join(lines))
    logger.info("Saved %d figures and interpretations to %s", len(out), FIG_DIR.relative_to(HERE))
    return out


def main(argv=None) -> int:
    from log_config import setup_logging
    parser = argparse.ArgumentParser(description="Create traffic figures")
    parser.add_argument("--input", type=Path, default=FEATURES_CSV)
    parser.add_argument("--log-file", type=Path, default=HERE / "pipeline.log")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.log_file, debug=args.debug, mode="a")
    try:
        make_all_figures(pd.read_csv(args.input, parse_dates=["date_time"]))
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Visualisation failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
