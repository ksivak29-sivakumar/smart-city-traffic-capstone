# Bias, Fairness, Governance and Sustainability Report (Part 3, Task 7)

**Scope.** Models: gradient boosting for hourly traffic volume (regression) and a PROXY high-risk classifier. All numbers below are chronological hold-out results (train 2012-2017, test 2018; `results/error_by_group.csv`, `coverage_by_year.csv`, `proxy_label_audit.csv`).

## 1. Sampling and coverage limitations
* **Single corridor, single detector, one metro area.** Nothing here generalises to other roads, cities or climates. There is no information on lanes, incidents, construction, events or vehicle types.
* **Uneven coverage over time.** Recorded hours per year as a share of the calendar: 2012 97%*, 2013 83%, 2014 **51%**, 2015 **41%**, 2016 90%, 2017 99.5%, 2018 99.7% (*2012 covers only Oct-Dec). Mid-2014 to mid-2015 is largely missing, so annual trends and seasonal patterns lean on the better-covered years.
* **Duplicated hours.** 13,042 rows shared a timestamp (one per weather description). Part 2 keeps one row per hour with the most adverse weather, which slightly over-represents bad weather relative to a random choice.
* **Sensor coding drift.** The `clouds_all` column uses different sets of values in different years (e.g. 0 and 64 appear in some years but not 2017-2018; 1 and 5 dominate later). The monitoring step detects this as feature drift (PSI > 0.25 in all nine 2018 months). It is a data-collection change, not a change in the weather, and it means weather inputs are less trustworthy than time inputs.
* **Cleaned-away values.** 10 temperature readings of 0 K and one 9,831 mm rain reading were imputed; 2 zero-traffic hours were dropped. Small in number, but outages and sensor faults may not be random.

## 2. The proxy label and its risks
No accident data were provided. `high_risk = (High or Severe congestion) AND (Thunderstorm/Snow/Squall OR Fog/Mist/Haze/Smoke)`. It **does not measure accidents** and must not be presented as accident prediction.
* **It is a deterministic rule of two inputs.** Congestion is largely determined by hour of day and weather is a feature, so the classifier is mostly re-learning the rule. The very high scores (ROC AUC 0.998, F1 0.92) show that the rule is learnable, not that accidents are predictable. A majority-class predictor already reaches 0.909 accuracy because only 9.1% of 2018 hours are positive.
* **Its definition builds in choices.** Rain and drizzle never count as risky weather (0 of 4,512 rain hours are flagged), whereas Snow (45% of hours), Haze (59%), Mist (39%), Thunderstorm (43%) and Fog (33%) are. Heavy rain at rush hour therefore scores about zero risk. Hours are labelled risky only if they are also congested, so a dangerous, quiet, icy night is never flagged.
* **Real accident risk is driven by other factors** (speed, road surface, lighting, incidents, driver behaviour) that are absent. Acting on this label could misdirect enforcement or messaging.
* **Recommended safeguards:** label the output "congestion-in-bad-weather index", obtain police crash records for the corridor, and re-validate against them before any safety claim.

## 3. Uneven errors across conditions and time periods (regression, 2018 hold-out)
| Group | Hours | MAE (veh/h) | Mean signed error | MAPE |
|---|---|---|---|---|
| AM peak 06-09 | 1,087 | 254 | +22 | 7.9% |
| PM peak 15-18 | 1,092 | 312 | +16 | 8.2% |
| Night 22-05 | 2,170 | 142 | +4 | **14.9%** |
| Weekday | 4,671 | 198 | +20 | 8.5% |
| Weekend | 1,862 | **275** | +6 | **14.3%** |
| Clear | 2,328 | 189 | -6 | 9.7% |
| Cloudy | 1,996 | 211 | -16 | 6.8% |
| Low visibility | 605 | 149 | -20 | 8.0% |
| Precipitation | 1,604 | **303** | **+101** | **15.8%** |

* In absolute terms the largest errors are in the PM peak and in precipitation; in relative terms weekends, nights and precipitation are the worst-served (MAPE 14-16% versus 7-9% for weekday peaks). Anyone relying on forecasts for weekend or wet-weather planning gets less reliable guidance.
* The model **over-predicts demand in precipitation by about 100 vehicles/h on average**, so it would understate the traffic-reducing effect of rain and snow. Monthly bias varies (April 2018: +103).
* Weather categories with very few hours (Squall, Smoke, Drizzle) have too little data for the models to say anything reliable.
* The classifier's recall is high (0.98-0.99) in every group with enough positives, but precision is lower at weekends (0.67) and midday/evening (0.83) than in the AM peak (0.96), so false alarms fall unevenly on weekend travellers. Night-time has only one positive hour, so no conclusion is possible.
* **Fairness in the demographic sense cannot be tested**: the data contain no information about people, neighbourhoods or access. A real deployment must check whether recommendations (e.g. "travel at 21:00") disadvantage shift workers or people with no flexibility on timing, and whether interventions shift congestion onto residential streets.

## 4. Governance: oversight before trusting the model
1. **Decision scope:** advisory timing suggestions only; no automated enforcement, tolling or signal control until validated against real incident data.
2. **Independent validation and sign-off** by a traffic engineer and a data-protection officer; documented acceptance thresholds (e.g. MAE by group, not just overall).
3. **Model card and registry:** versions, training-data hash, metrics by subgroup, intended use (`results/model_versions.md`).
4. **Monitoring with human escalation:** the PASS / WARNING / ALERT mechanism (`src/monitoring.py`) must have a named owner, response times and a rollback plan. In this build, input-drift ALERTs on the real 2018 data demonstrate why: they should trigger investigation of the data feed before any retraining.
5. **Transparency and recourse:** publish the recommendation logic, show uncertainty and data age, give the public a way to report errors.
6. **Privacy:** the data are aggregate counts, so low privacy risk, but any extension to connected-vehicle or camera data needs a privacy impact assessment.

## 5. Sustainability
* Models are small: gradient boosting trains in about 1 s and is 0.4 MB; the neural network takes about 10 s and 0.1 MB; the random forest is 17 MB with no accuracy advantage. Choosing the smaller gradient-boosting model rather than the forest or a large deep network saves compute and storage at no cost in accuracy.
* The explainability method needs about 108,000 row-level model evaluations per model for 400 explained rows (30 permutations x 9 prediction passes x 400 rows), a few seconds in total, which is negligible offline; running it for every API request would not be.
* Rebuilding and re-tracking after every monitoring alert would add training energy; retrain on a schedule or on confirmed performance drift, not on every feature alert.
* Wider effects matter more than compute: timing advice that spreads peak demand could reduce idling emissions, but it could also induce more car travel, so benefits should be measured rather than assumed.
