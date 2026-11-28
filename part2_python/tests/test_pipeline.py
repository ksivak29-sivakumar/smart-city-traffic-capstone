"""Unit tests (stdlib unittest): python -m unittest discover -s tests -v   (run from part2_python/)"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feature_engineering as fe   # noqa: E402
import pipeline as pl              # noqa: E402


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "holiday": [None, None, "Labor Day", None, None], "temp": [280.0, 0.0, 285.0, 285.0, 281.0],
        "rain_1h": [0.0, 0.0, 9831.3, 0.0, 0.0], "snow_1h": [0.0] * 5, "clouds_all": [10, 90, 40, 40, 0],
        "weather_main": ["Clear ", "Clouds", "Rain", "Rain", "clear"],
        "weather_description": ["Sky is Clear", "overcast clouds", "light rain", "light rain", "sky is clear"],
        "date_time": ["2017-01-02 08:00:00", "2017-01-02 09:00:00", "2017-01-02 10:00:00", "2017-01-02 10:00:00", "2017-01-02 11:00:00"],
        "traffic_volume": [5000, 4000, 4500, 4500, 0]})


def cleaned() -> pd.DataFrame:
    df = pl.parse_datetime(pl.standardise_categoricals(sample_frame()))
    return pl.handle_impossible_values(pl.resolve_duplicate_timestamps(df))


class PipelineTests(unittest.TestCase):
    def test_schema_validation_fails_on_missing_column(self):
        with self.assertRaises(pl.PipelineError):
            pl.validate_schema(sample_frame().drop(columns=["temp"]))

    def test_missing_file_raises_pipeline_error(self):
        with self.assertRaises(pl.PipelineError):
            pl.load_raw_data(Path("/nonexistent/file.csv"))

    def test_cleaning_chain(self):
        df = pl.standardise_categoricals(sample_frame())
        self.assertEqual(df.weather_main.tolist()[0], "Clear")
        self.assertEqual(df.weather_main.tolist()[4], "Clear")
        self.assertEqual(df.holiday.iloc[0], "None")
        df = pl.resolve_duplicate_timestamps(pl.parse_datetime(df))
        self.assertEqual(len(df), 4)                       # duplicate hour collapsed
        df = pl.handle_impossible_values(df)
        self.assertGreater(df.temp.min(), 200)             # 0 K imputed
        self.assertLess(df.rain_1h.max(), 500)             # 9,831 mm imputed
        self.assertEqual(len(df), 3)                       # zero-traffic row dropped


class FeatureTests(unittest.TestCase):
    def test_features(self):
        out = fe.engineer_features(cleaned())
        for col in ("hour_sin", "hour_cos", "is_weekend", "congestion_category", "temp_z", "is_holiday"):
            self.assertIn(col, out.columns)
        self.assertTrue(np.allclose(out.hour_sin ** 2 + out.hour_cos ** 2, 1.0))
        self.assertEqual(int(out.is_holiday.sum()), len(out))   # holiday label on one row flags the whole date


if __name__ == "__main__":
    unittest.main()
