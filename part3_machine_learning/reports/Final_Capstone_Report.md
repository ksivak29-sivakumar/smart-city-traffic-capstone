# Final Capstone Report - Smart City Traffic Intelligence
*Methodology and findings across all tasks (Parts 1-3). Corridor: I-94 westbound, Minneapolis-St Paul; 48,204 hourly rows (2012-2018).*

## 0. Honest summary of what was and was not built
| Item | Status |
|---|---|
| SQLite analysis, statistics, probability | Done and verified (SQL and Python agree) |
| Power BI dashboard | **Not produced as a .pbix** (a GUI file this environment cannot create). Delivered instead: Power Query M script, DAX measures, build guide, prepared data, verified answers and a layout preview |
| Python pipeline, features, figures, CLI, logging | Done; logs show the levelled trail; unit tests pass |
| Supervised, unsupervised, neural net, explainability | Done |
| Explainability library | **`shap`/`lime` could not be installed** (no network). Replaced by a NumPy implementation of permutation-sampling Shapley values (the estimator SHAP's PermutationExplainer uses), verified exact on additivity and against brute-force Shapley values on a toy model (`tests/test_explain.py`) |
| Deep learning | **MLP neural network (scikit-learn)**, not an LSTM: PyTorch/TensorFlow could not be installed |
| MLflow | **`mlflow` could not be installed.** `src/tracking.py` uses real MLflow when it is present and otherwise writes MLflow's file-store layout (params / metrics / tags per run). That layout was written from MLflow's documented format and **has not been opened in the MLflow UI**; run `pip install mlflow` and re-run the training scripts to get genuine MLflow runs |
| Accident data | **None provided; a documented proxy label is used** (see Task 1 and the bias report) |
| GitHub | Local git repository with incremental commits; pushing to GitHub needs your account (instructions in the root README) |

## 1. Data and the proxy label
Part 2 cleaning gives 40,573 hourly rows x 43 features (`part2_python/data/processed/traffic_features.csv`). Congestion categories use data quartiles of volume (Q1 = 1,249; Q2 = 3,428; Q3 = 4,952). The proxy label `high_risk` = (High or Severe congestion) AND (Thunderstorm, Snow, Squall, Fog, Mist, Haze or Smoke): 3,134 hours (7.7% overall, 9.1% in 2018). It is **not an accident measure**.

## 2. Task 1 - Supervised models (chronological split: train 2012-2017 = 34,040 rows, test 2018 = 6,533)
Feature set (28): cyclical hour / weekday / month, weekend, rush-hour, holiday, weather one-hots and flags, severity, temperature, log-rain, snow, cloud cover.

| Regression (traffic volume) | MAE | R2 |
|---|---|---|
| Seasonal-naive baseline (mean by hour x weekday) | 265 | 0.944 |
| Linear regression (v1) | 594 | 0.852 |
| Random forest (v2) | 221 | 0.964 |
| **Gradient boosting (v3)** | **220** | **0.965** |
| Neural network MLP 64-32 (v4) | 270 | 0.953 |

| Classification (proxy high-risk) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression (v1) | 0.976 | 0.793 | 0.998 | 0.884 | 0.996 |
| Random forest (v2) | 0.984 | 0.860 | 0.990 | 0.920 | 0.997 |
| **Gradient boosting (v3)** | **0.985** | **0.867** | **0.990** | **0.924** | **0.998** |

**Interpretation.** Non-linear models cut MAE by about 63% against linear regression, because the hour-of-day pattern is non-linear. But a lookup of the average by hour and weekday is already strong (MAE 265, R2 0.944): the tree models improve on it by only 17% (MAE 220), and the neural net (270) does not beat it. Most of the predictability is the daily cycle. For classification, accuracy must be read against a 0.909 majority-class baseline, and the near-perfect AUC arises because the label is a deterministic rule of congestion and weather (see bias report section 2). The classifier is trained with class weights; the 0.5 decision threshold was not tuned.

## 3. Task 2 - Unsupervised learning
**K-means (k = 8)** on hour (sin/cos), volume, weather severity and weekend flag. Silhouette rises slowly from 0.30 (k = 2) to 0.40 (k = 10) with no clear peak, so k = 8 (0.371) was chosen for interpretability and this is a judgement, not a statistical optimum.

| Cluster | Share | Interpretation |
|---|---|---|
| 1 | 15.9% | Weekday morning peak (06-12 h), ~5,190 veh/h, normal weather |
| 5 | 13.9% | Weekday afternoon peak (13-18 h), ~5,440 veh/h, normal weather |
| 0 | 9.6% | Weekday daytime in rain/snow (7-17 h), ~4,940 veh/h: congestion persists in bad weather |
| 3 | 12.0% | Weekday evening (19-23 h), ~2,530 veh/h |
| 4 | 14.2% | Weekday night (0-5 h), ~880 veh/h |
| 7 | 13.2% | Weekend daytime (10-20 h), ~3,940 veh/h |
| 2 | 11.8% | Weekend quiet hours (mostly early morning), ~1,220 veh/h |
| 6 | 9.5% | Bad weather, mostly off-peak (night/weekend), ~1,530 veh/h |

**Association rules (Apriori, min support 1%, min confidence 50%; 129 rules, 110 redundant ones pruned).** Highest-lift rules in plain language:
* On a weekday morning peak (06-09 h) in spring, congestion is "Severe" (top quartile of volume) in 90% of hours, 3.6x the 25% base rate; in autumn 88% (3.5x); in low visibility 88% (3.5x). Without season or weather: 82% (3.3x; 3,925 hours).
* Weekday afternoons (15-18 h): "Severe" in 72% of hours (2.9x).
* Night (22-05 h): "Low" congestion in 70% of hours (2.8x), 75% in low visibility (3.0x).
* **Weather alone has little power:** lifts of each congestion level against weather-only conditions range 0.64-1.41 and are mostly near 1 for precipitation (0.92-1.04); the strongest "rules" all hinge on time of day and weekday. Cloudy hours look slightly more congested (1.15x High) and clear hours less (0.88x), the same time-of-day confounding found in Part 1.

## 4. Task 3 - Neural network and explainability
MLP (64-32 ReLU, early stopping, standardised inputs): MAE 270, R2 0.953 (train MAE 282 vs test 270, so no overfitting). Explanations use grouped Shapley values on 400 random 2018 hours with 300 training hours as background, applied **directly to the neural network** (so no surrogate model is needed) and, for comparison, to gradient boosting. Mean |Shapley| (vehicles/h):

| Feature group | Neural network | Gradient boosting |
|---|---|---|
| Hour of day | 1,621 | 1,672 |
| Day of week | 283 | 194 |
| Weather type | 85 | 23 |
| Temperature | 78 | 63 |
| Month / season | 72 | 75 |
| Rain / snow | 66 | 12 |
| Holiday | 56 | 48 |
| Cloud cover | 42 | 21 |

Both models agree that **hour of day dominates (about 20 times the weather groups)**; weekday type is second. The neural net assigns more weight to weather than gradient boosting does (e.g. rain/snow 66 vs 12), which is consistent with it over-reacting to weather inputs rather than evidence that weather matters more. Figures: `figures/explainability_shapley.png` (global importance, hour-of-day dependence, a local explanation) and `explainability_weekend_nights.png`. Additivity (base + sum of contributions = prediction) holds to 1e-12.

## 5. Task 4 - Advanced AI technique: INT8 model quantisation (plus experiment tracking)
**Why.** A demand model that must run at the roadside or in a city dashboard benefits from being small and cheap to run (the sustainability angle of Task 7). Post-training quantisation is the advanced technique that tests this directly: how much accuracy is lost when the 64-32 neural network's weights are stored as 8-bit integers?

**How** (`src/quantisation.py`, tests in `tests/test_quantisation.py`). Weights are quantised symmetrically to int8 with one scale per output neuron; biases stay float32. Four variants are scored on the 2018 test year, and every variant is logged as a tracked run in the experiment `advanced-technique-quantisation`:

| Variant | Test MAE (veh/h) | R2 | Stored size | Largest single-hour change |
|---|---|---|---|---|
| float64 (original) | 269.9 | 0.9532 | 30.6 KiB (100%) | - |
| float16 weights | 269.9 | 0.9532 | 7.9 KiB (26%) | 1.6 |
| INT8 weights | 270.9 | 0.9531 | 4.5 KiB (15%) | 287 |
| INT8 weights + INT8 activations (integer matmul, per-row scale) | 271.9 | 0.9530 | 4.5 KiB (15%) | 923 |

**Value.** INT8 keeps 99.3-99.6% of the accuracy (MAE +1.0 to +2.0 vehicles/h) at 15% of the storage, and the quantised model is saved and registered as `v4-int8`. A first attempt that used one activation scale for the whole batch lost far more accuracy (MAE 360), so per-row scaling matters; this is the kind of failure quantisation is known for.

**Limitations.** (1) Average error is barely affected, but a few individual hours move by hundreds of vehicles, so an INT8 model would need its own monitoring. (2) The network has only about 3,900 parameters, so the absolute saving (about 26 KiB) is trivial; the benefit would matter for much larger models. (3) The integer arithmetic is simulated in NumPy; the 8x slower latency in the results file reflects NumPy's int32 matrix multiply, not what real integer hardware would do, so no speed claim is made. (4) Gradient boosting, the best model (MAE 220), cannot be quantised this way and stays the deployed model; the INT8 network is a registered alternative.

**Experiment tracking (MLflow-style).** `src/tracking.py` wraps `start_run / log_params / log_metrics / log_artifact`. In this build the real MLflow package was unavailable, so the file store (same on-disk layout as MLflow) was used and has not been opened in the MLflow UI; 11 runs in 4 experiments are collated into `results/experiment_runs.csv` and `results/model_versions.md`. With `mlflow` installed, the same code uses it automatically.

## 6. Task 5 - Travel-timing recommendation system
`src/recommender.py` blends the historical hourly profile for the day type (and weather, if at least 200 hours exist) with the gradient-boosting prediction for a representative date, ranks sliding windows and adds a risk note in fog/mist/haze/snow/thunderstorm. Examples (full list in `results/recommendation_examples.md`):
* Weekday: "consider travelling between 21:00 and 22:00, when expected traffic is about 2,520 vehicles/h (medium congestion). Avoid 16:00-17:00 (about 6,311 vehicles/h, 2.5x busier)."
* Weekday morning window only (06-10 h): best 09:00-10:00 (about 4,900 vehicles/h, high congestion) - the system says honestly when no quiet window exists.
* Weekend: 06:00-07:00 (about 1,240 vehicles/h); avoid 13:00-14:00.
It gives timing advice for a single corridor, from historical averages, not live forecasts. The rain/snow adjustment comes from the model, which over-predicts volume in precipitation (see bias report).

## 7. Task 6 - MLOps and deployment simulation
* **6.1 Versioning:** `models/registry.json` + `results/model_versions.md` (v1 linear, v2 forest, v3 boosting, v4 neural net; training-data hash identical for all).
* **6.2 Tracking:** `mlruns/` (see Task 4).
* **6.3 Deployment:** Flask API `deployment/app.py` (`/health`, `/predict`, `/recommend`, `/monitor/status`). It chooses the best registered model per task, validates input (400 for missing fields, 422 for bad values) and logs each request. 9 automated tests pass (`tests/test_api.py`). FastAPI was not installed; Flask is explicitly allowed by the brief.
* **6.4 Monitoring (`src/monitoring.py`):** monthly replay of 2018 against the training reference: error drift (MAE ratio vs reference 219.9; warn 1.25x, alert 1.5x) and feature drift (PSI against the **same calendar month** in training years; warn 0.10, alert 0.25).
* **6.5 Alerting:** PASS / WARNING / ALERT per window.

| Window set | Error status | Feature-drift status | Overall |
|---|---|---|---|
| Control (random training hours) | PASS | PASS | **PASS / Normal** |
| 9 real 2018 months | 7 PASS, 2 WARNING (Jan 1.38x, Apr 1.38x) | 9 ALERT | **ALERT / Requires investigation** |
| Simulated incident (temp sensor fault + counter outage) | ALERT (MAE 1,320) | ALERT | **ALERT** |

**Reading the result.** The model's error is stable in 2018, so predictions are still usable; but inputs have shifted, mostly `clouds_all` (PSI up to 1.9) and rain, which reflects the changing sensor coding noted in the bias report, and temperature in some months (PSI around 0.5, which may be ordinary year-to-year weather variation). The thresholds were fixed before looking at results and not tuned to obtain a green status; a production system would add per-feature thresholds and a longer reference window. The control window runs on training data, so it only demonstrates the PASS path.

## 8. Task 7 - Responsible and sustainable AI
Full discussion in `bias_and_fairness_report.md`. Main points: single-corridor and uneven coverage (41-99.5% of hours by year); the proxy label is a deterministic congestion-and-weather rule that excludes rain; errors are worse for precipitation (MAE 303, +101 bias), weekends and nights (MAPE 14-16% vs 7-9%); advisory-only use with independent validation and monitoring ownership; small models chosen to limit compute.

## 9. Limitations and next steps
Real accident data; LSTM and real SHAP/MLflow once packages are installable; a Power BI `.pbix` built from the guide; threshold tuning for the risk classifier; per-feature drift thresholds; coverage gap investigation; live weather feeds for forecasting.
