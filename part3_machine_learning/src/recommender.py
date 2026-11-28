"""Task 5 - Travel-timing recommendation system.

The data describe ONE corridor, so the system recommends WHEN to travel, not which route. It combines
  (1) the historical average volume for each hour (same day type, optionally same weather), and
  (2) the gradient-boosting regression model's prediction for a concrete date and forecast weather,
then ranks sliding windows by blended volume and returns a plain-language recommendation with a risk note.
Usage (from part3_machine_learning/):
    python -m src.recommender --day-type weekday [--weather Rain] [--window 1] [--earliest 6 --latest 22] [--date 2018-10-15]
"""
import argparse
import json
import logging
import sys
from datetime import date as Date

import joblib
import numpy as np
import pandas as pd

from . import common
from .common import MODELS_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)
TYPICAL_WEATHER = {"Clear": (10.0, 0.0, 0.0, 5), "Clouds": (10.0, 0.0, 0.0, 75), "Rain": (12.0, 1.5, 0.0, 90), "Snow": (-5.0, 0.0, 0.3, 90),
                   "Fog": (8.0, 0.0, 0.0, 40), "Mist": (8.0, 0.0, 0.0, 75), "Thunderstorm": (20.0, 3.0, 0.0, 90), "Drizzle": (10.0, 0.3, 0.0, 90), "Haze": (15.0, 0.0, 0.0, 20)}


class RecommenderError(ValueError):
    pass


class TravelRecommender:
    def __init__(self, history: pd.DataFrame | None = None, regressor=None):
        self.history = history if history is not None else common.load_dataset()
        self.model = regressor if regressor is not None else joblib.load(MODELS_DIR / "hist_gradient_boosting_regressor_v3.joblib")

    def _hist_profile(self, day_type: str, weather: str | None) -> pd.Series:
        h = self.history[self.history["is_weekend"] == (1 if day_type == "weekend" else 0)]
        if weather:
            sub = h[h["weather_main"] == weather]
            if sub["hour"].nunique() >= 20 and len(sub) >= 200:
                return sub.groupby("hour").traffic_volume.mean()
            logger.warning("Only %d historical hours for %s on a %s - falling back to all-weather profile", len(sub), weather, day_type)
        return h.groupby("hour").traffic_volume.mean()

    def _model_profile(self, day_type: str, weather: str | None, on: Date) -> pd.Series:
        t, rain, snow, clouds = TYPICAL_WEATHER.get(weather or "Clear", TYPICAL_WEATHER["Clear"])
        rows = pd.DataFrame({"date_time": [pd.Timestamp(on) + pd.Timedelta(hours=h) for h in range(24)], "weather_main": weather or "Clear",
                             "temp_c": t, "rain_1h": rain, "snow_1h": snow, "clouds_all": clouds, "is_holiday": 0})
        return pd.Series(self.model.predict(common.make_model_features(rows)), index=range(24))

    def recommend(self, day_type="weekday", weather=None, window=1, earliest=6, latest=22, on: Date | None = None) -> dict:
        if day_type not in ("weekday", "weekend"):
            raise RecommenderError("day_type must be 'weekday' or 'weekend'")
        if weather is not None and weather not in common.WEATHER_CATEGORIES:
            raise RecommenderError(f"unknown weather '{weather}'; choose from {common.WEATHER_CATEGORIES}")
        if not 1 <= window <= 6 or not 0 <= earliest < latest <= 24 or latest - earliest < window:
            raise RecommenderError("invalid window/earliest/latest")
        if on is None:                                              # a representative date of the right day type
            on = Date(2018, 10, 15) if day_type == "weekday" else Date(2018, 10, 20)
        if (on.weekday() >= 5) != (day_type == "weekend"):
            raise RecommenderError(f"{on} is not a {day_type}")
        blend = 0.5 * self._hist_profile(day_type, weather).reindex(range(24)).interpolate(limit_direction="both") + 0.5 * self._model_profile(day_type, weather, on)
        wins = sorted(((float(blend.loc[h:h + window - 1].mean()), h) for h in range(earliest, latest - window + 1)))
        (best_v, best_h), (worst_v, worst_h) = wins[0], wins[-1]
        q1, q2, q3 = common.congestion_thresholds(self.history["traffic_volume"])
        level = "Low" if best_v <= q1 else "Medium" if best_v <= q2 else "High" if best_v <= q3 else "Severe"
        risky = weather in ("Fog", "Mist", "Haze", "Smoke", "Snow", "Thunderstorm", "Squall")
        wx_txt = f" in {weather.lower()} conditions" if weather else ""
        text = (f"For a {day_type} journey{wx_txt}, consider travelling between {best_h:02d}:00 and {best_h + window:02d}:00, when expected traffic is about {best_v:,.0f} vehicles/h "
                f"({level.lower()} congestion). Avoid {worst_h:02d}:00-{worst_h + window:02d}:00 (about {worst_v:,.0f} vehicles/h, {worst_v / best_v:.1f}x busier).")
        if risky:
            text += " Visibility or road conditions may be poor in this weather, so allow extra time and drive carefully."
        return {"day_type": day_type, "weather": weather, "best_window": f"{best_h:02d}:00-{best_h + window:02d}:00", "best_volume": round(best_v), "congestion_level": level,
                "worst_window": f"{worst_h:02d}:00-{worst_h + window:02d}:00", "worst_volume": round(worst_v), "recommendation": text, "caveat": "Historical corridor data (2012-2018); not a live forecast."}


def main(argv=None) -> int:
    from .log_config import setup_logging
    p = argparse.ArgumentParser(description="Travel timing recommender")
    p.add_argument("--day-type", default="weekday", choices=["weekday", "weekend"]); p.add_argument("--weather"); p.add_argument("--window", type=int, default=1)
    p.add_argument("--earliest", type=int, default=6); p.add_argument("--latest", type=int, default=22)
    p.add_argument("--date", type=Date.fromisoformat, help="YYYY-MM-DD"); p.add_argument("--examples", action="store_true", help="write results/recommendation_examples.md")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="a")
    try:
        rec = TravelRecommender()
        if args.examples:
            cases = [dict(day_type="weekday"), dict(day_type="weekday", window=2), dict(day_type="weekday", weather="Rain"), dict(day_type="weekday", weather="Snow", window=2),
                     dict(day_type="weekend"), dict(day_type="weekend", weather="Fog", earliest=8, latest=20), dict(day_type="weekday", earliest=6, latest=10)]
            lines = ["# Example recommendations (generated by src/recommender.py --examples)\n"]
            for c in cases:
                r = rec.recommend(**c)
                logger.info("Recommendation %s -> %s", c, r["best_window"])
                lines.append(f"* `{c}`\n  {r['recommendation']}\n")
            (RESULTS_DIR / "recommendation_examples.md").write_text("\n".join(lines))
            logger.info("Wrote results/recommendation_examples.md")
        else:
            r = rec.recommend(args.day_type, args.weather, args.window, args.earliest, args.latest, args.date)
            logger.info("Recommendation produced for %s", {k: v for k, v in vars(args).items() if v is not None and k != "debug"})
            print(r["recommendation"])
    except RecommenderError as exc:
        logger.error("Invalid input: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
