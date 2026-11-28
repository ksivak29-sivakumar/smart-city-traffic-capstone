# Part 2 Report - Reproducible Traffic Analytics Pipeline
*I-94 westbound, Minneapolis-St Paul, hourly records 2012-10-02 to 2018-09-30*

## Methodology
**Pipeline (`pipeline.py`).** Load raw CSV (file/parse errors caught as specific exceptions, no bare `except`) -> validate schema (all 9 columns, before anything else) -> clean in separate, individually logged steps -> save `data/processed/traffic_clean.csv`. A failure is logged at ERROR with traceback and the program exits with a non-zero code instead of an unhandled crash.

| Cleaning step | Finding in the data | Action (logged at WARNING) |
|---|---|---|
| Standardise categoricals | 1,730 `weather_description` rows differ only in case ("Sky is Clear", "SQUALLS") | lower-cased; `holiday` blanks (48,143) labelled "None" |
| Exact duplicates | 17 identical rows | dropped |
| Duplicate timestamps | 13,042 rows share an hour (one row per weather description) with identical traffic | collapsed to one row per hour, keeping the most adverse weather (dropped 7,612) |
| Impossible values | 10 temperatures of 0 K; 1 rainfall of 9,831 mm/h | replaced with the median of the **same calendar month** (explicit per-month loop, not one global mean) |
| Invalid target | 2 hours with zero traffic (counter outage) | dropped (the target is never imputed) |

Result: 48,204 -> **40,573 rows**. Thresholds for "impossible" (200-330 K; 0-500 mm/h) are documented constants; the brief's 9,000 mm example is far outside any physically plausible range, so 500 mm/h is a deliberately generous cap.

**Feature engineering (`feature_engineering.py`)**: 9 -> **43 columns**. Time: hour, day of week, weekend flag, rush-hour flag, whole-day holiday flag (the raw holiday label sits only on the first hour of a holiday), and cyclical sin/cos encodings of hour, weekday and month. Weather: one-hot `weather_main`, ordinal severity, precipitation / low-visibility / severe flags, log-rain. Scaled: temperature z-score and cloud-cover min-max. Target: `congestion_category` from data quartiles of volume (Q1 = 1,249, Q2 = 3,428, Q3 = 4,952 -> Low / Medium / High / Severe, ~25% each) plus the Part 1 absolute flag (volume > 5,500). Quartile thresholds and scaling parameters are logged at DEBUG only (9 DEBUG lines appear in `pipeline_debug_sample.log`, none in `pipeline.log`).

**Logging.** `logging.getLogger(__name__)` in every module; handlers (console + file, format `timestamp | level | module | message`) are attached only in entry points (`log_config.setup_logging`). `print()` appears once, for CLI answers.

## Findings (figures in `figures/`, text in `figures/INTERPRETATIONS.md`)
1. **Two commuter peaks on weekdays**: 6,061 vehicles/h at 07:00 and 6,241 at 16:00 versus about 300 at 02:00; weekdays average 3,557 vs 2,624 at weekends (26% lower) and 20.9% of weekday hours exceed 5,500 compared with 0.4% of weekend hours. The weekend profile is a single midday hump peaking at 13:00 (4,408).
2. **Busiest slot**: Wednesday 16:00 (6,414); at 16:00 the Monday-Friday range is only 5,967-6,414.
3. **Weather labels differ in average volume but hours differ in time-of-day mix**: Clouds average about 560 more than Clear, yet in Part 1 the hour-stratified odds ratio is 1.01. Squall (n = 1 after cleaning) cannot be interpreted.
4. **Temperature** is only weakly related to volume (r = 0.14); hours above 25 C average 4,464 vehicles but are a small, daytime/summer-biased group.
5. **Congestion is concentrated and predictable**: 15.1% of hours exceed 5,500; "Severe" dominates 06-08 and 14-17 h. Monthly congestion share shows no clear trend (about -0.4 percentage points/year), but the data has a large gap (mid-2014 to mid-2015) that limits trend conclusions.

## Mini application (`mini_app/traffic_cli.py`)
Five commands (`at`, `peak`, `compare`, `recommend`, `weather`); each invocation is logged at INFO with its arguments, and invalid input (malformed date, unknown weather, missing hour, bad window) gives a one-line ERROR and exit code 2, not a traceback. Transcript in `mini_app/demo_output.txt`.

## Limitations
Hours recorded by year range from 41% (2015) to 99.5% (2017) coverage; keeping the most adverse of several weather records is a conservative choice that slightly over-represents bad weather; unit tests cover cleaning and features (`tests/`), not the plots.
