"""Tasks 6.4-6.5 - model monitoring and alerting simulation.

The regression model is trained on 2012-2017. The 2018 months are replayed as if they were arriving in production and compared with the training
reference on (a) prediction-error drift (monthly MAE vs a threshold) and (b) feature-distribution drift (Population Stability Index, PSI).
Feature drift is measured against the SAME calendar month in the training years (temperature is strongly seasonal, so comparing one month with the
whole-year distribution would raise a false alarm every month). A second scenario injects a faulty temperature sensor + a warm shift to show how an ALERT is raised.
Status per window: PASS / Normal, WARNING, or ALERT / Requires investigation.
Rule of thumb for PSI: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift.
Usage (from part3_machine_learning/):  python -m src.monitoring [--debug]
"""
import argparse
import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):          # run as a plain script (e.g. VS Code "Run/Debug Current File"): make `src` importable as a package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import src                         # noqa: F401,E402
    __package__ = "src"

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from . import common
from .common import MODELS_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)
MAE_ALERT_FACTOR = 1.5        # monthly MAE above 1.5 x reference MAE -> ALERT
MAE_WARN_FACTOR = 1.25
PSI_WARN, PSI_ALERT = 0.10, 0.25
MIN_WINDOW_ROWS = 100
MONITORED = ["temp_c", "clouds_all", "rain_log1p", "weather_severity", "hour_sin"]


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with quantile bins fitted on the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                           # near-constant feature (e.g. rain): use distinct values
        edges = np.unique(np.concatenate([[reference.min() - 1e-9], np.unique(reference)[1:], [reference.max() + 1e-9]]))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / max(len(current), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _level(value, warn, alert):
    return "ALERT" if value > alert else "WARNING" if value > warn else "PASS"


def evaluate_window(name, X_ref, X_cur, y_cur, pred_cur, ref_mae) -> dict:
    """Two independent signals: prediction-ERROR drift (MAE ratio) and FEATURE drift (max PSI). Overall status = the worse of the two."""
    mae = mean_absolute_error(y_cur, pred_cur)
    psis = {f: psi(X_ref[f], X_cur[f]) for f in MONITORED}
    worst_f = max(psis, key=psis.get)
    error_status = _level(mae / ref_mae, MAE_WARN_FACTOR, MAE_ALERT_FACTOR)
    drift_status = _level(psis[worst_f], PSI_WARN, PSI_ALERT)
    order = ["PASS", "WARNING", "ALERT"]
    status = max(error_status, drift_status, key=order.index)
    reasons = []
    if error_status != "PASS":
        reasons.append(f"error drift: MAE {mae:.0f} = {mae / ref_mae:.2f} x reference {ref_mae:.0f}")
    if drift_status != "PASS":
        reasons.append(f"feature drift: PSI({worst_f})={psis[worst_f]:.2f}")
    label = {"PASS": "PASS / Normal", "WARNING": "WARNING / Watch", "ALERT": "ALERT / Requires investigation"}[status]
    if status != "PASS":
        logger.warning("Monitoring %s: %s - %s", name, label, "; ".join(reasons))
    else:
        logger.info("Monitoring %s: %s (MAE %.0f, max PSI %.3f on %s)", name, label, mae, psis[worst_f], worst_f)
    return {"window": name, "rows": len(y_cur), "mae": round(float(mae), 1), "mae_ratio": round(float(mae / ref_mae), 2), "error_status": error_status,
            "max_psi_feature": worst_f, "max_psi": round(psis[worst_f], 3), "drift_status": drift_status, "status": status, "label": label, "reasons": "; ".join(reasons)}


def run_monitoring() -> pd.DataFrame:
    df = common.load_dataset()
    train, test = common.temporal_split(df)
    model = joblib.load(MODELS_DIR / "hist_gradient_boosting_regressor_v3.joblib")
    X_tr, X_te = common.make_model_features(train), common.make_model_features(test)
    pred_te = model.predict(X_te)
    ref_mae = mean_absolute_error(test["traffic_volume"], pred_te)       # reference error level = overall 2018 hold-out MAE
    logger.info("Reference MAE (2018 hold-out) = %.1f; thresholds: warn %.1f, alert %.1f", ref_mae, MAE_WARN_FACTOR * ref_mae, MAE_ALERT_FACTOR * ref_mae)
    rows = []
    months = test["date_time"].dt.to_period("M")
    for m in sorted(months.unique()):
        idx = (months == m).to_numpy()
        if idx.sum() < MIN_WINDOW_ROWS:
            logger.warning("Window %s skipped: only %d rows (< %d)", m, int(idx.sum()), MIN_WINDOW_ROWS)
            continue
        ref_idx = (train["date_time"].dt.month == m.month).to_numpy()      # seasonal-aware reference: same calendar month in the training years
        rows.append(evaluate_window(f"2018-{m.month:02d} (real)", X_tr[ref_idx], X_te[idx], test["traffic_volume"][idx], pred_te[idx], ref_mae))

    # ---- simulated incident: faulty temperature sensor stuck at -40 C for half the window + warm shift for the rest, and a sensor stuck at zero volume
    sim = test.sample(600, random_state=common.RANDOM_STATE).copy()
    raw = sim.assign(is_holiday=sim["is_holiday"])
    Xs = common.make_model_features(raw)
    Xs["temp_c"] = np.where(np.arange(len(Xs)) % 2 == 0, -40.0, Xs["temp_c"] + 12)
    y_sim = sim["traffic_volume"].to_numpy() * np.where(np.arange(len(sim)) % 3 == 0, 0.0, 1.0)     # counter outage on a third of hours
    rows.append(evaluate_window("SIMULATED incident (temp sensor fault + counter outage)", X_tr, Xs, y_sim, model.predict(Xs), ref_mae))
    # ---- control window: random hours from the training period vs the training reference (no drift expected -> demonstrates the PASS path).
    #      NOTE: the model has seen these rows, so this is a plumbing check of the PASS path, not a generalisation estimate.
    ctl_idx = train.sample(600, random_state=common.RANDOM_STATE).index
    ctl_pos = train.index.get_indexer(ctl_idx)
    rows.insert(0, evaluate_window("CONTROL (random training-period hours, no drift expected)", X_tr, X_tr.iloc[ctl_pos], train["traffic_volume"].iloc[ctl_pos], model.predict(X_tr.iloc[ctl_pos]), ref_mae))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "monitoring_report.csv", index=False)
    real = out[out["window"].str.contains("(real)", regex=False)]
    overall = "ALERT" if (real["status"] == "ALERT").any() else "WARNING" if (real["status"] == "WARNING").any() else "PASS"
    summary = {"overall_real_data_status": overall, "windows_real": int(len(real)), "alerts_real": int((real["status"] == "ALERT").sum()),
               "warnings_real": int((real["status"] == "WARNING").sum()), "real_windows_error_status_counts": real["error_status"].value_counts().to_dict(),
               "real_windows_drift_status_counts": real["drift_status"].value_counts().to_dict(), "control_status": out.iloc[0]["label"],
               "simulated_incident_status": out.iloc[-1]["label"], "reference_mae": round(float(ref_mae), 1),
               "thresholds": {"mae_warn_factor": MAE_WARN_FACTOR, "mae_alert_factor": MAE_ALERT_FACTOR, "psi_warn": PSI_WARN, "psi_alert": PSI_ALERT}}
    (RESULTS_DIR / "monitoring_status.json").write_text(json.dumps(summary, indent=2))
    logger.info("Overall status on real 2018 windows: %s (%d alerts, %d warnings); simulated incident -> %s", overall, summary["alerts_real"], summary["warnings_real"], summary["simulated_incident_status"])
    return out


def main(argv=None) -> int:
    from .log_config import setup_logging
    p = argparse.ArgumentParser(description="Model monitoring simulation"); p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="a")
    try:
        out = run_monitoring()
        print(out[["window", "rows", "mae", "error_status", "max_psi_feature", "max_psi", "drift_status", "label"]].to_string(index=False))      # user-facing table
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Monitoring failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
