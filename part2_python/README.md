# Part 2 - Reproducible Python Pipeline

## Structure
```
part2_python/
├── pipeline.py              Task 1: load -> validate schema -> clean (each step logged separately)
├── feature_engineering.py   Task 2: time / cyclical / weather / scaled features, congestion target (9 -> 43 columns)
├── visualizations.py        Task 3: 6 Matplotlib figures + data-driven interpretations
├── mini_app/traffic_cli.py  Task 4: command-line app with 5 commands
├── log_config.py            logging setup (called only from entry points)
├── run_all.py               runs the three stages end to end
├── figures/  data/processed/  tests/  reports/
├── pipeline.log             sample log of a normal run (INFO and above)
├── pipeline_debug_sample.log sample log with --debug (adds 9 DEBUG lines)
└── mini_app/demo_output.txt  transcript of the CLI incl. an invalid-input example
```

## Run
```bash
cd part2_python
python run_all.py            # normal run; writes pipeline.log
python run_all.py --debug    # also logs DEBUG intermediate values
python -m unittest discover -s tests -v
```
CLI (needs `data/processed/traffic_features.csv`, created by `run_all.py`):
```bash
python -m mini_app.traffic_cli at --datetime "2017-05-10 17:00"
python -m mini_app.traffic_cli peak --top 3 --day-type weekday
python -m mini_app.traffic_cli compare
python -m mini_app.traffic_cli recommend --day-type weekday --weather Rain --window 2
python -m mini_app.traffic_cli weather --condition Fog
```

## Logging configuration
* Every module: `logger = logging.getLogger(__name__)`. Handlers are attached **only** by `log_config.setup_logging()` in entry points (`run_all.py`, `pipeline.py`, `feature_engineering.py`, `visualizations.py`, the CLI), writing to the console and to a file with the format `YYYY-MM-DD HH:MM:SS | LEVEL | module | message`.
* Files: `pipeline.log` (pipelines; overwritten by `run_all.py`), `mini_app/app.log` (CLI; appended).
* Levels: **DEBUG** fine-grained values (monthly imputation medians, quartile thresholds, scaling parameters) shown only with `--debug`; **INFO** milestones (rows/columns loaded, schema validated, step done, shape before/after feature engineering, figure saved with path, CLI command and arguments); **WARNING** recoverable data changes (rows dropped or imputed, with count and reason); **ERROR** the pipeline cannot continue (with traceback, then a non-zero exit) or a CLI input error (one line, exit code 2).
* `print()` is only used for answers shown to the CLI user.

## Feature-engineering log (before / after)
`logs/feature_engineering_INFO.log` (normal run) and `logs/feature_engineering_DEBUG.log` (`--debug`) show the shape, columns and null count BEFORE, the columns added by each step, and the shape and null count AFTER (9 -> 43 columns).
The 40,520 "null cells" before are the holiday column: the text "None" is read back from CSV as missing and is refilled as "None" at the start of the stage. The same lines appear in `pipeline.log`. Regenerate: `python feature_engineering.py --log-file logs/feature_engineering_INFO.log`.
