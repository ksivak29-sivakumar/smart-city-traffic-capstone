"""Task 6.3 - Flask deployment mock-up serving the registered models.

Endpoints
  GET  /health          liveness + loaded model versions
  POST /predict         JSON {date_time, weather_main, temp_c, rain_1h, snow_1h, clouds_all, [is_holiday]} -> predicted volume, congestion category,
                        PROXY high-risk probability
  POST /recommend       JSON {day_type, [weather], [window], [earliest], [latest]} -> plain-language travel-timing recommendation
  GET  /monitor/status  PASS / WARNING / ALERT summary from results/monitoring_status.json (see src/monitoring.py)

Run (from part3_machine_learning/):  python deployment/app.py        then e.g.
  curl -X POST localhost:5000/predict -H 'Content-Type: application/json' -d '{"date_time":"2018-10-15 17:00","weather_main":"Rain","temp_c":12,"rain_1h":1.2,"snow_1h":0,"clouds_all":90}'
Logging: handlers are attached only here (entry point); modules use logging.getLogger(__name__). Log file: deployment/api.log
"""
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
sys.path.insert(0, str(P3))
from src import common                         # noqa: E402
from src.log_config import setup_logging       # noqa: E402
from src.recommender import RecommenderError, TravelRecommender   # noqa: E402

logger = logging.getLogger(__name__)
REQUIRED = ["date_time", "weather_main", "temp_c", "rain_1h", "snow_1h", "clouds_all"]


def best_models() -> dict:
    """Pick the best registered version per task from models/registry.json (lowest MAE / highest ROC AUC) - simple model-registry lookup."""
    registry = json.loads((common.MODELS_DIR / "registry.json").read_text())
    reg = min((r for r in registry if r["task"] == "regression"), key=lambda r: r["metrics"]["mae"])
    clf = max((r for r in registry if r["task"] == "classification"), key=lambda r: r["metrics"]["roc_auc"])
    return {"regression": reg, "classification": clf}


def create_app(history: pd.DataFrame | None = None) -> Flask:
    app = Flask(__name__)
    chosen = best_models()
    reg_model = joblib.load(common.MODELS_DIR / chosen["regression"]["file"])
    clf_model = joblib.load(common.MODELS_DIR / chosen["classification"]["file"])
    hist = history if history is not None else common.load_dataset()
    q1, q2, q3 = common.congestion_thresholds(hist["traffic_volume"])
    recommender = TravelRecommender(hist, reg_model)
    logger.info("API ready: regression=%s %s, classification=%s %s", chosen["regression"]["model"], chosen["regression"]["version"],
                chosen["classification"]["model"], chosen["classification"]["version"])

    @app.get("/")
    def index():
        return jsonify(service="Smart City Traffic API",
                       endpoints={"GET /health": "liveness + loaded model versions",
                                  "POST /predict": "JSON {date_time, weather_main, temp_c, rain_1h, snow_1h, clouds_all, [is_holiday]}",
                                  "POST /recommend": "JSON {day_type, [weather], [window], [earliest], [latest]}",
                                  "GET /monitor/status": "PASS / WARNING / ALERT monitoring summary"})

    @app.get("/health")
    def health():
        return jsonify(status="ok", models={k: f"{v['model']} {v['version']}" for k, v in chosen.items()})

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            logger.error("Bad request: body is not a JSON object")
            return jsonify(error="body must be a JSON object"), 400
        missing = [k for k in REQUIRED if k not in body]
        if missing:
            logger.error("Bad request: missing fields %s", missing)
            return jsonify(error=f"missing fields: {missing}"), 400
        try:
            row = pd.DataFrame([{**body, "is_holiday": int(body.get("is_holiday", 0))}])
            row["date_time"] = pd.to_datetime(row["date_time"])
            if body["weather_main"] not in common.WEATHER_CATEGORIES:
                raise ValueError(f"weather_main must be one of {common.WEATHER_CATEGORIES}")
            for k in ("temp_c", "rain_1h", "snow_1h", "clouds_all"):
                row[k] = row[k].astype(float)
            if not -60 <= float(row["temp_c"].iloc[0]) <= 50 or not 0 <= float(row["clouds_all"].iloc[0]) <= 100 or float(row["rain_1h"].iloc[0]) < 0:
                raise ValueError("temp_c must be in [-60, 50], clouds_all in [0, 100], rain_1h >= 0")
            X = common.make_model_features(row)
        except (ValueError, TypeError) as exc:
            logger.error("Bad request: %s", exc)
            return jsonify(error=str(exc)), 422
        vol = float(max(reg_model.predict(X)[0], 0.0))
        category = "Low" if vol <= q1 else "Medium" if vol <= q2 else "High" if vol <= q3 else "Severe"
        risk = float(clf_model.predict_proba(X)[0, 1])
        logger.info("Prediction served: %s -> %.0f vehicles/h (%s), proxy risk %.2f", body["date_time"], vol, category, risk)
        return jsonify(predicted_volume=round(vol), congestion_category=category, high_risk_probability=round(risk, 3),
                       note="high_risk is a PROXY label (congestion + severe/low-visibility weather), not a prediction of real accidents",
                       model_versions={k: f"{v['model']} {v['version']}" for k, v in chosen.items()})

    @app.post("/recommend")
    def recommend():
        body = request.get_json(silent=True) or {}
        try:
            result = recommender.recommend(day_type=body.get("day_type", "weekday"), weather=body.get("weather"), window=int(body.get("window", 1)),
                                           earliest=int(body.get("earliest", 6)), latest=int(body.get("latest", 22)))
        except (RecommenderError, ValueError, TypeError) as exc:
            logger.error("Bad recommendation request: %s", exc)
            return jsonify(error=str(exc)), 422
        logger.info("Recommendation served for %s", body)
        return jsonify(result)

    @app.get("/monitor/status")
    def monitor_status():
        path = common.RESULTS_DIR / "monitoring_status.json"
        if not path.exists():
            return jsonify(error="no monitoring report yet; run `python -m src.monitoring`"), 404
        status = json.loads(path.read_text())
        if status["overall_real_data_status"] != "PASS":
            logger.warning("Monitoring status requested: %s", status["overall_real_data_status"])
        return jsonify(status)

    return app


if __name__ == "__main__":
    setup_logging(HERE / "api.log", debug=False, mode="a")
    create_app().run(host="127.0.0.1", port=5000)
