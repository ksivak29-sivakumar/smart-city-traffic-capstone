"""API tests with Flask's test client: python -m unittest discover -s tests -v   (run from part3_machine_learning/)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deployment"))
from app import create_app   # noqa: E402

GOOD = {"date_time": "2018-10-15 17:00", "weather_main": "Rain", "temp_c": 12, "rain_1h": 1.2, "snow_1h": 0, "clouds_all": 90}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_health(self):
        self.assertEqual(self.client.get("/health").get_json()["status"], "ok")

    def test_predict_rush_hour_is_busy(self):
        r = self.client.post("/predict", json=GOOD).get_json()
        self.assertGreater(r["predicted_volume"], 4500)                       # Monday 17:00
        self.assertIn(r["congestion_category"], ("High", "Severe"))
        night = self.client.post("/predict", json={**GOOD, "date_time": "2018-10-16 03:00"}).get_json()
        self.assertLess(night["predicted_volume"], 1500)

    def test_proxy_risk_needs_congestion_and_risky_weather(self):
        fog_rush = self.client.post("/predict", json={**GOOD, "weather_main": "Fog"}).get_json()
        fog_night = self.client.post("/predict", json={**GOOD, "weather_main": "Fog", "date_time": "2018-10-16 03:00"}).get_json()
        rain_rush = self.client.post("/predict", json=GOOD).get_json()          # Rain is not 'severe/low-visibility' in the proxy definition
        self.assertGreater(fog_rush["high_risk_probability"], 0.5)
        self.assertLess(fog_night["high_risk_probability"], 0.1)
        self.assertLess(rain_rush["high_risk_probability"], 0.1)

    def test_validation_errors(self):
        self.assertEqual(self.client.post("/predict", json={"date_time": "2018-10-15 17:00"}).status_code, 400)
        self.assertEqual(self.client.post("/predict", json={**GOOD, "weather_main": "Hail"}).status_code, 422)
        self.assertEqual(self.client.post("/predict", json={**GOOD, "date_time": "not a date"}).status_code, 422)
        self.assertEqual(self.client.post("/predict", json={**GOOD, "temp_c": 900}).status_code, 422)

    def test_recommend(self):
        r = self.client.post("/recommend", json={"day_type": "weekday"}).get_json()
        self.assertIn("consider travelling between", r["recommendation"])
        self.assertEqual(self.client.post("/recommend", json={"day_type": "someday"}).status_code, 422)

    def test_monitor_status(self):
        self.assertIn(self.client.get("/monitor/status").status_code, (200, 404))


if __name__ == "__main__":
    unittest.main()
