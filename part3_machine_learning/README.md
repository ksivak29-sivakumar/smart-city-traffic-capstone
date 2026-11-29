# Part 3 - Machine Learning and AI

> **Accident data: none was provided; a documented PROXY label is used.** `high_risk` = (High or Severe congestion) AND (Thunderstorm / Snow / Squall / Fog / Mist / Haze / Smoke). It does not measure real accidents (see `reports/bias_and_fairness_report.md`).

## Structure
| Path | Content |
|---|---|
| `src/common.py` | paths, shared feature construction (used for training and serving), proxy labels, chronological split |
| `src/train_supervised.py` | Task 1: regression (linear, random forest, gradient boosting) and classification (logistic, forest, boosting) |
| `src/unsupervised.py` | Task 2: K-means and Apriori association rules |
| `src/deep_learning.py`, `src/explain.py` | Task 3: MLP neural network + Shapley-value explanations |
| `src/quantisation.py` | Task 4 advanced technique: INT8 post-training quantisation of the neural net (accuracy vs size) |
| `src/tracking.py`, `src/mlflow_summary.py` | Task 4 / 6.1-6.2: experiment tracking (MLflow API; file-store fallback), model versions |
| `src/recommender.py` | Task 5: travel-timing recommendations |
| `deployment/app.py` | Task 6.3: Flask API (`/predict`, `/recommend`, `/monitor/status`, `/health`) |
| `src/monitoring.py` | Tasks 6.4-6.5: drift checks and PASS / WARNING / ALERT |
| `src/fairness_analysis.py`, `reports/bias_and_fairness_report.md` | Task 7 |
| `models/` | `*.joblib` models + `registry.json` | 
| `mlruns/` | tracked experiments (11 runs, 4 experiments) |
| `results/`, `figures/` | metrics, rules, clusters, Shapley values, monitoring, charts |
| `notebooks/03_part3_ml_mlops_deployment.ipynb` | executed guided tour with live re-training and API calls |
| `reports/Final_Capstone_Report.*` | methodology and findings for every task |
| `pipeline_part3.log` | sample log of a complete run |

## Run
```bash
# needs part2_python outputs (created automatically if missing)
cd part3_machine_learning
bash run_part3.sh                 # all steps + tests (about 1 minute)
python -m src.recommender --day-type weekday --weather Rain
python deployment/app.py          # then: curl -X POST localhost:5000/predict -H 'Content-Type: application/json' \
   -d '{"date_time":"2018-10-15 17:00","weather_main":"Fog","temp_c":8,"rain_1h":0,"snow_1h":0,"clouds_all":40}'
```
Optional: `pip install mlflow shap` - `src/tracking.py` then logs to real MLflow (`mlflow ui --backend-store-uri mlruns`).

## Models
Chronological split: train 2012-2017, test 2018.
Regression test MAE (vehicles/h): linear 594, random forest 221, **gradient boosting 220**, neural net 270 (hour x weekday average baseline 265).
Classification (proxy) ROC AUC: logistic 0.996, forest 0.997, **gradient boosting 0.998**; caution - the label is a rule of congestion and weather, so the score shows it is learnable, not that accidents are predictable.

## Logging
Same scheme as Part 2 (`src/log_config.py`): `getLogger(__name__)` in modules, console + file handlers in entry points, INFO for milestones (data loaded, model saved, run tracked), WARNING for noteworthy events (proxy-label notice, monitoring alerts, skipped windows, coverage), ERROR for failures. Log: `pipeline_part3.log`; API log: `deployment/api.log`. `print()` only for CLI answers.
