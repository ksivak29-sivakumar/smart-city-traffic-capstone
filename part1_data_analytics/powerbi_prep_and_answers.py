"""Task 4 support - reproduce the Power Query preparation in pandas, answer the dashboard questions numerically and render a layout preview.
Power BI Desktop (.pbix) is a Windows GUI application and cannot be generated from a script; powerbi/ therefore holds the M script,
DAX measures, build guide, prepared data, verified answers and a preview PNG.
Usage (from repo root):  python part1_data_analytics/powerbi_prep_and_answers.py
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
PBI = Path(__file__).resolve().parent / "powerbi"


def traffic_category(v: float) -> str:
    """Task 4.1 rule: <4,500 Low; 4,500-5,500 Medium; >5,500 High."""
    return "Low" if v < 4500 else ("Medium" if v <= 5500 else "High")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_time"] = pd.to_datetime(out["date_time"])
    out["holiday"] = out["holiday"].fillna("None")
    out["hour"], out["date"], out["year"] = out["date_time"].dt.hour, out["date_time"].dt.date, out["date_time"].dt.year
    out["temp_c"] = (out["temp"] - 273.15).round(2)
    out["traffic_category"] = out["traffic_volume"].map(traffic_category)
    return out


def main() -> None:
    PBI.mkdir(exist_ok=True)
    raw = pd.read_csv(CSV)
    logger.info("Loaded raw data: %d rows x %d columns", *raw.shape)
    df = prepare(raw)
    df.to_csv(PBI / "traffic_prepared_for_powerbi.csv", index=False)
    quality = {"rows": len(raw), "columns": raw.shape[1], "null_counts": {k: int(v) for k, v in raw.isna().sum().items() if v},
               "null_note": "Only 'holiday' has nulls: null means 'not a holiday' and is replaced with 'None'.",
               "dtypes_in_csv": {k: str(v) for k, v in raw.dtypes.items()},
               "temp_zero_kelvin_rows": int((raw.temp <= 0).sum()), "rain_gt_100mm_rows": int((raw.rain_1h > 100).sum()),
               "duplicate_full_rows": int(raw.duplicated().sum()), "rows_sharing_a_timestamp": int(raw.duplicated("date_time", keep=False).sum()),
               "traffic_category_counts": df.traffic_category.value_counts().to_dict()}
    daily = df[df.year.isin([2015, 2016, 2017])].groupby(["year", "date"]).traffic_volume.mean().reset_index()
    daily.to_csv(PBI / "visualA_daily_average_2015_2017.csv", index=False)
    h17 = df[df.year == 2017].groupby("hour").traffic_volume.mean().round(1)
    h17.to_csv(PBI / "visualB_hourly_average_2017.csv", header=["avg_traffic"])
    w = df.groupby("weather_main").traffic_volume.agg(["mean", "count"]).round(1).sort_values("mean", ascending=False)
    w.to_csv(PBI / "visualC_weather_average_traffic.csv")
    w_big = w[w["count"] >= 100]
    valid = df[df.temp > 0]
    bins = pd.cut(valid.temp_c, bins=range(-30, 45, 5))
    tbin = valid.groupby(bins, observed=True).traffic_volume.agg(["mean", "count"]).round(0)
    tbin.to_csv(PBI / "visualD_temperature_band_traffic.csv")
    ok = tbin[tbin["count"] >= 100]
    answers = {
        "visual_A": {"yearly_mean_of_daily_avg": daily.groupby("year").traffic_volume.mean().round(0).to_dict(), "days_covered": daily.groupby("year").size().to_dict()},
        "visual_B": {"2017_peak_hour": int(h17.idxmax()), "2017_peak_avg": float(h17.max()), "2017_lowest_hour": int(h17.idxmin()), "2017_lowest_avg": float(h17.min())},
        "visual_C": {"highest": {"weather": w.index[0], "avg": float(w.iloc[0]["mean"]), "n": int(w.iloc[0]["count"])},
                     "lowest": {"weather": w.index[-1], "avg": float(w.iloc[-1]["mean"]), "n": int(w.iloc[-1]["count"])},
                     "difference": float(w.iloc[0]["mean"] - w.iloc[-1]["mean"]),
                     "lowest_among_groups_with_n_ge_100": {"weather": w_big.index[-1], "avg": float(w_big.iloc[-1]["mean"])},
                     "difference_n_ge_100": float(w_big.iloc[0]["mean"] - w_big.iloc[-1]["mean"])},
        "visual_D": {"pearson_r": float(valid.temp.corr(valid.traffic_volume)), "best_5C_band_n_ge_100": str(ok["mean"].idxmax()), "best_band_avg": float(ok["mean"].max()),
                     "bands_with_fewer_than_100_rows": [str(b) for b in tbin[tbin["count"] < 100].index], "outlier_zero_kelvin_rows": int((df.temp <= 0).sum())},
        "kpis": {"total_hours_analysed": len(df), "distinct_hours": int(df.date_time.nunique()), "avg_traffic": round(df.traffic_volume.mean(), 1), "avg_temp_c": round(valid.temp_c.mean(), 2)}}
    (PBI / "powerbi_verified_answers.json").write_text(json.dumps({"data_quality": quality, "answers": answers}, indent=2, default=str))
    logger.info("Wrote verified answers JSON")

    fig = plt.figure(figsize=(16, 9.5))
    fig.suptitle("Smart City Traffic Intelligence - dashboard layout preview (matplotlib rendering of the Power BI visuals)", fontsize=13, fontweight="bold")
    gs = fig.add_gridspec(3, 6, height_ratios=[0.45, 1.5, 1.5], hspace=0.5, wspace=0.6)
    for i, (label, val) in enumerate([("Total hours analysed (records)", f"{len(df):,}"), ("Average traffic volume", f"{df.traffic_volume.mean():,.0f}"), ("Average temperature (C)", f"{valid.temp_c.mean():.1f}")]):
        ax = fig.add_subplot(gs[0, i * 2:(i + 1) * 2]); ax.axis("off")
        ax.text(0.5, 0.62, val, ha="center", va="center", fontsize=24, fontweight="bold", color="#1f4e79"); ax.text(0.5, 0.12, label, ha="center", fontsize=11)
        ax.add_patch(plt.Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, ec="#999", transform=ax.transAxes))
    ax = fig.add_subplot(gs[1, :4])
    for y, g in daily.groupby("year"):
        g = g.assign(d=pd.to_datetime(g.date)); ax.plot(g.d.dt.dayofyear, g.traffic_volume.rolling(7, min_periods=1).mean(), label=str(y), lw=1)
    ax.set_title("A. Daily average traffic (7-day smoothed), 2015-2017"); ax.set_xlabel("Day of year"); ax.legend()
    ax = fig.add_subplot(gs[1, 4:]); ax.bar(h17.index, h17.values, color="#2e75b6"); ax.set_title("B. Average traffic by hour, 2017"); ax.set_xlabel("Hour")
    ax = fig.add_subplot(gs[2, :2]); ws = w.sort_values("mean"); ax.barh(ws.index, ws["mean"], color="#70ad47"); ax.set_title("C. Average traffic by weather"); ax.tick_params(labelsize=8)
    ax = fig.add_subplot(gs[2, 2:4]); ax.scatter(valid.temp_c, valid.traffic_volume, s=2, alpha=.15, color="#c55a11"); ax.set_title("D. Temperature vs traffic"); ax.set_xlabel("Temp (C)"); ax.set_ylabel("Vehicles/h")
    ax = fig.add_subplot(gs[2, 4:]); ax.axis("off"); ax.text(0, 0.95, "Slicers (page-level)", fontweight="bold")
    ax.text(0, 0.6, "[ Hour range: 0 ---o======o--- 23 ]\n\n[ Weather condition:  v ]\n\n[ Traffic category: Low | Medium | High ]", fontsize=10, va="top")
    fig.savefig(PBI / "dashboard_preview.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved dashboard_preview.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Power BI prep failed: %s", exc, exc_info=True)
        sys.exit(1)
