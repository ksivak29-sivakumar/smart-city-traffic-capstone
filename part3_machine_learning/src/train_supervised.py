"""Task 1 (+ 6.1 versioning, 6.2 tracking) - supervised models.

Regression    : predict hourly traffic_volume           -> LinearRegression (baseline), RandomForest, HistGradientBoosting
Classification: PROXY accident-risk label (high_risk)    -> LogisticRegression (baseline), RandomForest, HistGradientBoosting
Chronological split (train 2012-2017, test 2018). Regression metrics: MAE, R2. Classification: accuracy, precision, recall, F1, ROC AUC.
Usage (from part3_machine_learning/):  python -m src.train_supervised [--debug]
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import common
from .common import FEATURE_COLUMNS, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from .tracking import Tracker

logger = logging.getLogger(__name__)


def regression_models() -> dict:
    return {
        "linear_regression": ("v1", make_pipeline(StandardScaler(), LinearRegression()), "baseline"),
        "random_forest_regressor": ("v2", RandomForestRegressor(n_estimators=120, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE), "ensemble"),
        "hist_gradient_boosting_regressor": ("v3", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=RANDOM_STATE), "ensemble"),
    }


def classification_models() -> dict:
    return {
        "logistic_regression": ("v1", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), "baseline"),
        "random_forest_classifier": ("v2", RandomForestClassifier(n_estimators=120, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE), "ensemble"),
        "hist_gradient_boosting_classifier": ("v3", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=RANDOM_STATE), "ensemble"),
    }


def _params(model) -> dict:
    est = model[-1] if hasattr(model, "steps") else model
    keep = ("n_estimators", "min_samples_leaf", "max_iter", "learning_rate", "class_weight", "C")
    return {k: v for k, v in est.get_params().items() if k in keep}


def _register(registry, task, name, version, path, metrics, model, data_hash):
    registry.append({"task": task, "model": name, "version": version, "file": path.name, "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
                     "params": {k: str(v) for k, v in _params(model).items()}, "size_mb": round(path.stat().st_size / 1e6, 2), "data_hash": data_hash,
                     "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def main(argv=None) -> int:
    from .log_config import setup_logging
    parser = argparse.ArgumentParser(description="Train supervised models")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="w")
    try:
        df = common.load_dataset()
        train, test = common.temporal_split(df)
        Xtr, Xte = common.make_model_features(train), common.make_model_features(test)
        logger.info("Model matrix: %d features | train %s | test %s", len(FEATURE_COLUMNS), Xtr.shape, Xte.shape)
        data_hash = hashlib.sha256(pd.util.hash_pandas_object(Xtr, index=False).to_numpy().tobytes()).hexdigest()[:12]
        MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
        tracker = Tracker(common.MLRUNS_DIR)
        registry, rows = [], []

        # ---------------------------------------------------------------- regression
        ytr, yte = train["traffic_volume"], test["traffic_volume"]
        lookup = ytr.groupby([train.date_time.dt.hour, train.date_time.dt.dayofweek]).mean()      # context baseline (not a registered model)
        naive = np.array([lookup.get(k, ytr.mean()) for k in zip(test.date_time.dt.hour, test.date_time.dt.dayofweek)])
        base = {"mae": mean_absolute_error(yte, naive), "r2": r2_score(yte, naive)}
        logger.info("[regression] seasonal-naive baseline (mean by hour x weekday) MAE=%.1f R2=%.3f", base["mae"], base["r2"])
        rows.append({"task": "regression", "model": "seasonal_naive_hour_x_weekday", "version": "baseline-only", "mae": round(base["mae"], 4), "r2": round(base["r2"], 4)})
        for name, (version, model, role) in regression_models().items():
            t0 = time.perf_counter()
            with tracker.start_run("traffic-volume-regression", f"{name}-{version}", {"task": "regression", "model_version": version, "role": role}) as run:
                model.fit(Xtr, ytr)
                secs = time.perf_counter() - t0
                pred = model.predict(Xte)
                m = {"mae": mean_absolute_error(yte, pred), "r2": r2_score(yte, pred), "train_mae": mean_absolute_error(ytr, model.predict(Xtr)), "train_seconds": secs}
                run.log_params({"algorithm": name, "n_features": len(FEATURE_COLUMNS), "train_rows": len(Xtr), "data_hash": data_hash, **_params(model)})
                run.log_metrics(m)
                path = MODELS_DIR / f"{name}_{version}.joblib"
                joblib.dump(model, path, compress=3)
                run.log_artifact(path)
            logger.info("[regression] %-34s MAE=%.1f R2=%.3f (train MAE %.1f) in %.1fs", name, m["mae"], m["r2"], m["train_mae"], secs)
            _register(registry, "regression", name, version, path, m, model, data_hash)
            rows.append({"task": "regression", "model": name, "version": version, "mae": round(float(m["mae"]), 4), "r2": round(float(m["r2"]), 4)})

        # ---------------------------------------------------------------- classification (proxy label)
        ytr_c, yte_c = train["high_risk"], test["high_risk"]
        logger.warning("Classification target is a PROXY label (high congestion AND severe/low-visibility weather), not real accidents. Test prevalence %.2f%%", 100 * yte_c.mean())
        logger.info("[classification] majority-class baseline accuracy would be %.3f", 1 - yte_c.mean())
        for name, (version, model, role) in classification_models().items():
            t0 = time.perf_counter()
            with tracker.start_run("high-risk-proxy-classification", f"{name}-{version}", {"task": "classification", "model_version": version, "role": role, "label": "proxy"}) as run:
                model.fit(Xtr, ytr_c)
                secs = time.perf_counter() - t0
                proba = model.predict_proba(Xte)[:, 1]
                pred = (proba >= 0.5).astype(int)
                m = {"accuracy": accuracy_score(yte_c, pred), "precision": precision_score(yte_c, pred, zero_division=0), "recall": recall_score(yte_c, pred, zero_division=0),
                     "f1": f1_score(yte_c, pred, zero_division=0), "roc_auc": roc_auc_score(yte_c, proba), "train_seconds": secs}
                run.log_params({"algorithm": name, "n_features": len(FEATURE_COLUMNS), "train_rows": len(Xtr), "data_hash": data_hash, **_params(model)})
                run.log_metrics(m)
                path = MODELS_DIR / f"{name}_{version}.joblib"
                joblib.dump(model, path, compress=3)
                run.log_artifact(path)
            logger.info("[classification] %-36s acc=%.3f prec=%.3f rec=%.3f F1=%.3f AUC=%.3f in %.1fs", name, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], secs)
            _register(registry, "classification", name, version, path, m, model, data_hash)
            rows.append({"task": "classification", "model": name, "version": version, **{k: round(float(v), 4) for k, v in m.items() if k != "train_seconds"}})

        pd.DataFrame(rows).to_csv(RESULTS_DIR / "supervised_metrics.csv", index=False)
        (MODELS_DIR / "registry.json").write_text(json.dumps(registry, indent=2))
        logger.info("Saved %d model versions to models/ and registry.json; metrics table -> results/supervised_metrics.csv", len(registry))
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Supervised training failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
