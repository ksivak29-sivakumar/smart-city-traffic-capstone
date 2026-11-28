"""Task 7 evidence - how do model errors and data coverage vary across conditions and time periods?
Writes results/error_by_group.csv, results/coverage_by_year.csv and results/proxy_label_audit.csv.
Usage (from part3_machine_learning/):  python -m src.fairness_analysis
"""
import logging
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, precision_score, recall_score

from . import common
from .common import MODELS_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)


def main() -> int:
    from .log_config import setup_logging
    setup_logging(common.P3 / "pipeline_part3.log", mode="a")
    try:
        df = common.load_dataset()
        train, test = common.temporal_split(df)
        X = common.make_model_features(test)
        reg = joblib.load(MODELS_DIR / "hist_gradient_boosting_regressor_v3.joblib")
        clf = joblib.load(MODELS_DIR / "hist_gradient_boosting_classifier_v3.joblib")
        t = test.assign(pred=reg.predict(X), risk_pred=(clf.predict_proba(X)[:, 1] >= 0.5).astype(int))
        t["abs_err"] = (t.pred - t.traffic_volume).abs()
        t["signed_err"] = t.pred - t.traffic_volume
        h = t.date_time.dt.hour
        t["period"] = np.select([h.between(6, 9), h.between(15, 18), h.between(22, 23) | h.between(0, 5)], ["AM peak 06-09", "PM peak 15-18", "Night 22-05"], default="Midday/evening")
        t["day_type"] = np.where(t.is_weekend == 1, "weekend", "weekday")
        t["weather_group"] = np.select([t.weather_main.isin(["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]), t.weather_main.isin(["Mist", "Fog", "Haze", "Smoke"]), t.weather_main.eq("Clouds")],
                                       ["precipitation", "low visibility", "cloudy"], default="clear")
        t["month"] = t.date_time.dt.strftime("%Y-%m")
        rows = []
        for dim in ("period", "day_type", "weather_group", "month"):
            for val, g in t.groupby(dim):
                pos = g[g.high_risk == 1]
                rows.append({"dimension": dim, "group": val, "n_hours": len(g), "mae": round(g.abs_err.mean(), 1), "mean_signed_error": round(g.signed_err.mean(), 1),
                             "mape_pct": round(100 * (g.abs_err / g.traffic_volume).mean(), 1), "n_proxy_high_risk": len(pos),
                             "risk_recall": round(recall_score(g.high_risk, g.risk_pred, zero_division=0), 3) if len(pos) >= 5 else np.nan,
                             "risk_precision": round(precision_score(g.high_risk, g.risk_pred, zero_division=0), 3) if g.risk_pred.sum() >= 5 else np.nan})
        out = pd.DataFrame(rows)
        out.to_csv(RESULTS_DIR / "error_by_group.csv", index=False)
        logger.info("Error by group:\n%s", out.drop(columns="dimension").head(12).to_string(index=False))

        df["year"] = df.date_time.dt.year
        cov = df.groupby("year").agg(hours_recorded=("traffic_volume", "size"), mean_volume=("traffic_volume", "mean"), share_clear=("weather_main", lambda s: (s == "Clear").mean()),
                                     share_proxy_high_risk=("high_risk", "mean")).round(3)
        cov["pct_of_year_covered"] = (100 * cov.hours_recorded / np.where(cov.index == 2012, 2160, np.where(cov.index == 2018, 6552, 8760))).round(1)
        cov.to_csv(RESULTS_DIR / "coverage_by_year.csv")
        logger.warning("Coverage varies from %.0f%% to %.0f%% of hours per year; proxy high-risk labels are %d total", cov.pct_of_year_covered.min(), cov.pct_of_year_covered.max(), int(df.high_risk.sum()))

        audit = pd.DataFrame({"high_risk_hours": df.groupby("weather_main").high_risk.sum(), "hours": df.groupby("weather_main").size()})
        audit["share_flagged"] = (audit.high_risk_hours / audit.hours).round(3)
        audit.to_csv(RESULTS_DIR / "proxy_label_audit.csv")
        by_hour = df.groupby(df.date_time.dt.hour).high_risk.mean().round(3)
        logger.info("Proxy high-risk share by weather:\n%s\nPeak hours for proxy label: %s", audit.to_string(), by_hour.nlargest(4).to_dict())
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Fairness analysis failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
