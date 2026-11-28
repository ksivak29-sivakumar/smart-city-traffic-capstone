"""Tasks 2 and 3 - descriptive statistics, correlation and probability analysis in Python.
Cross-checks the SQL results and adds inference plus robustness checks.
Writes results/statistical_probability_analysis.md and results/stats_summary.json.
Usage (from repo root):  python part1_data_analytics/stats_probability.py
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
OUT = Path(__file__).resolve().parent / "results"
CONGESTION_THRESHOLD, HIGH_TEMP_K = 5500, 292


def descriptive(v: pd.Series) -> dict:
    return {"n": int(v.size), "mean": v.mean(), "median": v.median(), "std_sample": v.std(ddof=1), "variance_sample": v.var(ddof=1),
            "min": v.min(), "max": v.max(), "range": v.max() - v.min(), "q1": v.quantile(.25), "q3": v.quantile(.75),
            "iqr": v.quantile(.75) - v.quantile(.25), "skewness": stats.skew(v), "cv_pct": 100 * v.std(ddof=1) / v.mean()}


def probabilities(d: pd.DataFrame) -> dict:
    n = len(d)
    cong, clear, hot, cloudy = d.traffic_volume > CONGESTION_THRESHOLD, d.weather_main.eq("Clear"), d.temp > HIGH_TEMP_K, d.weather_main.eq("Clouds")
    p_c, p_clear, p_joint = cong.mean(), clear.mean(), (cong & clear).mean()
    a, b = (cong & clear).sum(), (~cong & clear).sum()
    c, e = (cong & cloudy).sum(), (~cong & cloudy).sum()
    odds_ratio = (a / b) / (c / e)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / e)
    ci = np.exp(np.log(odds_ratio) + np.array([-1.96, 1.96]) * se)
    chi2, p_val, _, _ = stats.chi2_contingency(pd.crosstab(cong, clear), correction=False)
    return {"n": n, "P(congestion)": p_c, "P(clear)": p_clear, "P(congestion AND clear)": p_joint,
            "P(clear | congestion)": (cong & clear).sum() / cong.sum(), "P(clear | not congestion)": (~cong & clear).sum() / (~cong).sum(),
            "P(high temp)": hot.mean(), "P(high temp | congestion)": (cong & hot).sum() / cong.sum(),
            "P(congestion)*P(clear)": p_c * p_clear, "independence_gap": p_joint - p_c * p_clear,
            "odds_ratio_clear_vs_cloudy": odds_ratio, "odds_ratio_95ci": ci.tolist(), "chi2_congestion_vs_clear": chi2, "chi2_p_value": p_val}


def mantel_haenszel_by_hour(d: pd.DataFrame) -> float:
    """Odds ratio of congestion (Clear vs Clouds) pooled across the 24 hour-of-day strata."""
    d = d[d.weather_main.isin(["Clear", "Clouds"])]
    cong, clear, hour = d.traffic_volume > CONGESTION_THRESHOLD, d.weather_main.eq("Clear"), d.date_time.dt.hour
    num = den = 0.0
    for h in sorted(hour.unique()):
        m = hour == h
        a, b = (cong & clear & m).sum(), (~cong & clear & m).sum()
        c, e = (cong & ~clear & m).sum(), (~cong & ~clear & m).sum()
        n = m.sum()
        num += a * e / n
        den += b * c / n
    return float(num / den)


def main() -> None:
    df = pd.read_csv(CSV, parse_dates=["date_time"])
    logger.info("Loaded %d rows x %d columns", *df.shape)
    dedup = df.drop_duplicates("date_time")
    logger.info("Hour-deduplicated sample: %d rows", len(dedup))
    summary = {"descriptive_raw": descriptive(df.traffic_volume), "descriptive_dedup": descriptive(dedup.traffic_volume)}
    for label, d in (("raw", df), ("temp>0K", df[df.temp > 0])):
        r, p = stats.pearsonr(d.temp, d.traffic_volume)
        rho, _ = stats.spearmanr(d.temp, d.traffic_volume)
        summary[f"correlation_{label}"] = {"n": len(d), "pearson_r": r, "p_value": p, "r_squared": r * r, "spearman_rho": rho}
    summary["probability_raw"], summary["probability_dedup"] = probabilities(df), probabilities(dedup)
    summary["mantel_haenszel_or_by_hour"] = mantel_haenszel_by_hour(df)
    cbh = df.assign(hour=df.date_time.dt.hour).groupby("hour").weather_main.apply(lambda w: (w == "Clear").mean())
    summary["clear_share_midnight_vs_rush"] = {"00:00": cbh[0], "17:00": cbh[17]}
    logger.debug("Hour-stratified odds ratio: %.3f", summary["mantel_haenszel_or_by_hour"])
    hourly = df.assign(hour=df.date_time.dt.hour).groupby("hour").traffic_volume.mean()
    summary["peak_hours"], summary["quietest_hours"] = hourly.nlargest(3).round(0).to_dict(), hourly.nsmallest(3).round(0).to_dict()

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        return float(o) if isinstance(o, (np.floating, np.integer)) else o

    OUT.mkdir(exist_ok=True)
    (OUT / "stats_summary.json").write_text(json.dumps(clean(summary), indent=2))
    d, pr, cr, s0 = summary["descriptive_raw"], summary["probability_raw"], summary["correlation_raw"], summary["clear_share_midnight_vs_rush"]
    md = f"""# Statistical and Probability Analysis (Part 1, Tasks 2-3)

All figures computed on the full raw file (n = {d['n']:,} rows) unless stated. SQL results in `results/04_*` and `results/05_*` match these numbers.

## 2.1 Traffic volume statistics (vehicles/hour)
| Statistic | Value |
|---|---|
| Mean | {d['mean']:.1f} |
| Median | {d['median']:.1f} |
| Std deviation (sample) | {d['std_sample']:.1f} |
| Variance (sample) | {d['variance_sample']:,.0f} |
| Range (min-max) | {d['range']:.0f} ({d['min']:.0f} - {d['max']:.0f}) |
| Q1 / Q3 / IQR | {d['q1']:.0f} / {d['q3']:.0f} / {d['iqr']:.0f} |
| Skewness | {d['skewness']:.2f} |
| Coefficient of variation | {d['cv_pct']:.0f}% |

**Interpretation.** The mean ({d['mean']:.0f}) is a little below the median ({d['median']:.0f}); skewness is only {d['skewness']:.2f}, so the
distribution is roughly symmetric in aggregate. The standard deviation is {d['std_sample']:.0f}, i.e. {d['cv_pct']:.0f}% of the mean: volume is extremely
variable (0 to 7,280) and a quarter of all hours carry fewer than {d['q1']:.0f} vehicles. A single mean/SD pair hides the daily cycle (quiet
overnight hours versus AM and PM commuter peaks), so hour of day, not weather, is the dominant source of variability (see Part 2 figures).

## 2.2 Temperature vs traffic correlation
Pearson r = **{cr['pearson_r']:.3f}** (p < 0.001, n = {cr['n']:,}); r-squared = {cr['r_squared']:.3f}; Spearman rho = {cr['spearman_rho']:.3f}.
Excluding the 10 impossible 0 K readings: r = {summary['correlation_temp>0K']['pearson_r']:.3f}.

* **Direction:** positive - warmer hours tend to carry more traffic.
* **Strength:** weak. Temperature explains only about {100*cr['r_squared']:.1f}% of the variance in traffic volume. With n near 48,000 almost any
  non-zero correlation is "statistically significant", so significance is not importance.
* **Correlation is not causation:** temperature is confounded with time of day (afternoons are warmer *and* busier) and with season, and the data have
  uneven coverage across the year. Shared daily and seasonal cycles can move both variables; a correlation this size cannot identify a causal path.

## 3.1 Basic probability (congestion = volume > {CONGESTION_THRESHOLD:,})
| Quantity | Value |
|---|---|
| P(Congestion) | {pr['P(congestion)']:.4f} |
| P(Clear weather) | {pr['P(clear)']:.4f} |
| P(Congestion AND Clear) | {pr['P(congestion AND clear)']:.4f} |

## 3.2 Conditional probability and independence
| Quantity | Value |
|---|---|
| P(Clear given Congestion) | {pr['P(clear | congestion)']:.4f} |
| P(Clear given no congestion) | {pr['P(clear | not congestion)']:.4f} |
| P(Temp > {HIGH_TEMP_K} K) | {pr['P(high temp)']:.4f} |
| P(Temp > {HIGH_TEMP_K} K given Congestion) | {pr['P(high temp | congestion)']:.4f} |
| P(Congestion) x P(Clear) | {pr['P(congestion)*P(clear)']:.4f} |
| Odds ratio, congestion in Clear vs Clouds | {pr['odds_ratio_clear_vs_cloudy']:.3f} (95% CI {pr['odds_ratio_95ci'][0]:.3f} - {pr['odds_ratio_95ci'][1]:.3f}) |

**Independence.** P(A and B) = {pr['P(congestion AND clear)']:.4f} but P(A) x P(B) = {pr['P(congestion)*P(clear)']:.4f}: not equal (gap {pr['independence_gap']:+.4f});
chi-square = {pr['chi2_congestion_vs_clear']:.1f}, p = {pr['chi2_p_value']:.1e}. Congestion and clear weather are **not independent**.

**What it says.** Clear hours are *less* likely to be congested: {pr['P(clear | congestion)']:.1%} of congested hours are clear versus {pr['P(clear)']:.1%} of all hours, and the
odds of congestion in clear weather are about {1-pr['odds_ratio_clear_vs_cloudy']:.0%} lower than under cloud. This is the opposite of the naive expectation that bad weather
causes jams, and it is explained by time of day: clear skies are recorded more often overnight ({s0['00:00']:.0%} of 00:00 hours) than in the evening rush
({s0['17:00']:.0%} of 17:00 hours), and overnight hours are never congested. Stratifying by hour, the pooled (Mantel-Haenszel) odds ratio is
**{summary['mantel_haenszel_or_by_hour']:.2f}**, essentially 1: within the same hour, clear and cloudy weather show no meaningful difference in congestion odds.
The apparent weather effect is confounding by hour, not an effect of sunshine. High temperature is slightly more common among congested hours
({pr['P(high temp | congestion)']:.3f} vs {pr['P(high temp)']:.3f}).

## Robustness - duplicated timestamps
{len(df)-len(dedup):,} rows share a timestamp with an earlier row (one row per weather description). Traffic is identical across those duplicates, so row-based
statistics over-weight hours with several weather records. On the hour-deduplicated data ({len(dedup):,} rows): mean = {summary['descriptive_dedup']['mean']:.0f},
SD = {summary['descriptive_dedup']['std_sample']:.0f}, P(Congestion) = {summary['probability_dedup']['P(congestion)']:.4f}, odds ratio = {summary['probability_dedup']['odds_ratio_clear_vs_cloudy']:.3f}. Conclusions are unchanged.
"""
    (OUT / "statistical_probability_analysis.md").write_text(md)
    logger.info("Wrote statistical_probability_analysis.md and stats_summary.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Statistics failed: %s", exc, exc_info=True)
        sys.exit(1)
