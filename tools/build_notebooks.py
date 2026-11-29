"""Writes the three project notebooks (unexecuted). Run tools/run_notebooks.py afterwards to execute them and store the outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def write(path, cells):
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print("wrote", Path(path).relative_to(ROOT))


# ------------------------------------------------------------------ Part 1
p1 = [
 md("""# Part 1 - Data Analytics: SQLite, statistics and probability
Metro Interstate Traffic Volume (I-94 westbound, Minneapolis-St Paul), 2012-2018.
Run top to bottom. Needs `database/traffic.sqlite` (rebuild with `python load_to_sqlite.py`)."""),
 code("""import re, sqlite3, sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from IPython.display import display, Markdown
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
P1 = Path('..').resolve()
sys.path.insert(0, str(P1))
from run_sql_analysis import split_statements, connect
import stats_probability as sp
con = connect(P1 / 'database' / 'traffic.sqlite')   # registers SQRT (missing in some SQLite builds, e.g. Anaconda)
raw = pd.read_csv(P1.parent / 'data' / 'raw' / 'Metro_Interstate_Traffic_Volume.csv', parse_dates=['date_time'])
print('SQLite tables:', [r[0] for r in con.execute("select name from sqlite_master where type='table'")])
print('CSV rows x cols:', raw.shape, '| SQLite rows:', con.execute('select count(*) from traffic').fetchone()[0])"""),
 md("## Task 1 - SQL analysis (SQLite)\nEach SQL file in `sql/` is executed here; the same queries are saved as CSV in `results/` by `run_sql_analysis.py`."),
 code("""def run_sql_file(name):
    for i, stmt in enumerate(split_statements((P1 / 'sql' / name).read_text()), start=1):
        display(Markdown(f'**{name} - query {i}**'))
        display(pd.read_sql_query(stmt, con))
run_sql_file('01_load_and_verify.sql')"""),
 md("### 1.2 Annual trends (window functions)"), code("run_sql_file('02_annual_trends.sql')"),
 md("### 1.3 Holidays and temperature"), code("run_sql_file('03_holiday_temperature.sql')"),
 md("### 1.4 Descriptive statistics in SQL"), code("run_sql_file('04_descriptive_stats.sql')"),
 md("### 1.5 Probability in SQL"), code("run_sql_file('05_probability.sql')"),
 md("## Task 2 - Descriptive statistics and correlation in Python"),
 code("""dedup = raw.drop_duplicates('date_time')
pd.DataFrame({'raw (48,204 rows)': sp.descriptive(raw.traffic_volume), 'one row per hour (40,575)': sp.descriptive(dedup.traffic_volume)}).round(2)"""),
 code("""for label, d in (('all rows', raw), ('temp > 0 K (sensor faults removed)', raw[raw.temp > 0])):
    r, p = stats.pearsonr(d.temp, d.traffic_volume); rho, _ = stats.spearmanr(d.temp, d.traffic_volume)
    print(f'{label}: n={len(d):,}  Pearson r={r:.3f} (r2={r*r:.3f}, p={p:.2g})  Spearman rho={rho:.3f}')"""),
 md("## Task 3 - Probability, odds ratio, chi-square and confounding by hour"),
 code("""pr = sp.probabilities(raw)
pd.Series(pr).to_frame('value')"""),
 code("""mh = sp.mantel_haenszel_by_hour(raw)
print(f'Crude odds ratio (Clear vs Clouds): {pr[\"odds_ratio_clear_vs_cloudy\"]:.3f}')
print(f'Hour-stratified Mantel-Haenszel OR: {mh:.3f}  -> the apparent protective effect of clear weather disappears once hour of day is held fixed')"""),
 code("""hourly = raw.assign(hour=raw.date_time.dt.hour).groupby('hour').traffic_volume.mean()
ax = hourly.plot(kind='bar', figsize=(9, 3.5), color='#4c78a8', title='Mean traffic volume by hour of day (all years)')
ax.set_ylabel('vehicles / hour')"""),
 md("## Task 4 - Power BI\nThe Power Query script, DAX measures, build guide and the `.pbip` project are in `powerbi/`. The numbers every visual should show:"),
 code("""print(json.dumps(json.load(open(P1 / 'powerbi' / 'powerbi_verified_answers.json')), indent=1)[:2500])"""),
 code("""from IPython.display import Image
Image(filename=str(P1 / 'powerbi' / 'dashboard_preview.png'))"""),
]
write(ROOT / "part1_data_analytics/notebooks/01_part1_sql_stats_probability.ipynb", p1)

# ------------------------------------------------------------------ Part 2
p2 = [
 md("""# Part 2 - Python data pipeline, feature engineering and visualisation (with logging)
Runs the real modules end to end. Logging is configured **once, here (the entry point)**; the modules only call `logging.getLogger(__name__)`."""),
 code("""import subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import display, Markdown, Image
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 50)
P2 = Path('..').resolve(); sys.path.insert(0, str(P2))
from log_config import setup_logging
LOG = P2 / 'logs' / 'notebook_run.log'
setup_logging(LOG, debug=False)                      # INFO and above -> console + file
import pipeline, feature_engineering, visualizations
import logging; logger = logging.getLogger('notebook'); logger.info('notebook started')"""),
 md("## 1. Cleaning pipeline"),
 code("""raw = pd.read_csv(pipeline.RAW_CSV)
print('RAW   :', raw.shape, '| duplicate timestamps:', int(raw.duplicated('date_time').sum()), '| temp==0 K rows:', int((raw.temp == 0).sum()), '| max rain_1h:', raw.rain_1h.max())
clean = pipeline.run_pipeline()
print('CLEAN :', clean.shape, '| duplicate timestamps:', int(clean.duplicated('date_time').sum()), '| temp==0 K rows:', int((clean.temp == 0).sum()), '| max rain_1h:', clean.rain_1h.max())
clean.head()"""),
 md("## 2. Feature engineering - INFO log before / after"),
 code("""features = feature_engineering.engineer_features(clean)
new_cols = [c for c in features.columns if c not in clean.columns]
print(len(new_cols), 'new columns:', new_cols)
features[['date_time', 'traffic_volume', 'hour_sin', 'hour_cos', 'is_rush_hour', 'is_holiday', 'temp_c', 'congestion_category']].head()"""),
 code("""features.congestion_category.value_counts().to_frame('hours')"""),
 md("## 3. Visualisations (6 figures with interpretations)"),
 code("""features.to_csv(feature_engineering.FEATURES_CSV, index=False)
figs = visualizations.make_all_figures(features)
for f in sorted((P2 / 'figures').glob('fig*.png')):
    display(Markdown('**' + f.name + '**'))
    display(Image(filename=str(f)))"""),
 code("""Markdown((P2 / 'figures' / 'INTERPRETATIONS.md').read_text())"""),
 md("## 4. Mini traffic analytics command-line app"),
 code("""def cli(*args):
    r = subprocess.run([sys.executable, '-m', 'mini_app.traffic_cli', *args], cwd=P2, capture_output=True, text=True)
    print('$ traffic_cli', ' '.join(args), f'(exit code {r.returncode})'); print(r.stdout.strip() or '(no stdout)'); print()
cli('at', '--datetime', '2017-05-10 17:00')
cli('peak', '--top', '3', '--day-type', 'weekday')
cli('compare')
cli('recommend', '--day-type', 'weekday', '--weather', 'Rain')
cli('at', '--datetime', 'not-a-date')               # invalid input -> clean ERROR, exit code 2"""),
 md("## 5. Logging evidence\nThe notebook's own INFO log (console + file). Note there are no DEBUG lines at INFO level; `--debug` adds them (`logs/feature_engineering_DEBUG.log`)."),
 code("""print(LOG.read_text())"""),
 code("""print((P2 / 'logs' / 'feature_engineering_INFO.log').read_text())"""),
 md("## 6. Unit tests"),
 code("""r = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=P2, capture_output=True, text=True)
print(r.stdout[-600:])"""),
]
write(ROOT / "part2_python/notebooks/02_part2_pipeline_features_logging.ipynb", p2)

# ------------------------------------------------------------------ Part 3
p3 = [
 md("""# Part 3 - Machine learning, explainability, MLOps and deployment
Reads results produced by `bash run_part3.sh`, and re-trains / re-queries live where it is cheap.
**Accident risk is a documented PROXY label (high congestion AND risky weather), not real accidents.**"""),
 code("""import json, sys, joblib, logging
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display, Markdown, Image
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
P3 = Path('..').resolve(); R, F = P3 / 'results', P3 / 'figures'
sys.path.insert(0, str(P3))
from src import common"""),
 md("## 1. Supervised learning - temporal split (train 2012-2017, test 2018)"),
 code("""df = common.add_proxy_labels(common.load_dataset())
train, test = common.temporal_split(df)
pd.read_csv(R / 'supervised_metrics.csv')"""),
 code("""# live re-training of the best regressor, to show the saved result is reproducible
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
Xtr, Xte = train[common.FEATURE_COLUMNS], test[common.FEATURE_COLUMNS]
m = HistGradientBoostingRegressor(learning_rate=0.08, min_samples_leaf=20, max_iter=300, random_state=common.RANDOM_STATE).fit(Xtr, train.traffic_volume)
pred = m.predict(Xte)
print(f'Re-trained gradient boosting on 2012-2017: test MAE={mean_absolute_error(test.traffic_volume, pred):.1f} vehicles/h, R2={r2_score(test.traffic_volume, pred):.3f}')"""),
 md("## 2. Unsupervised: K-means regimes and association rules"),
 code("""display(pd.read_csv(R / 'kmeans_cluster_profiles.csv')); display(Image(filename=str(F / 'kmeans_clusters.png')))
pd.read_csv(R / 'association_rules_top.csv')[['plain_language']].head(8)"""),
 md("## 3. Neural network and explainability (grouped Shapley values)"),
 code("""display(pd.read_csv(R / 'shapley_global_importance.csv').rename(columns={'Unnamed: 0': 'feature group'}))
display(Image(filename=str(F / 'explainability_shapley.png')))"""),
 md("## 3b. Advanced technique - INT8 quantisation of the neural network"),
 code("""display(pd.read_csv(R / 'quantisation_results.csv').drop(columns=['mode']).round(3))
Image(filename=str(F / 'quantisation_tradeoff.png'))"""),
 md("## 4. Recommender"),
 code("""Markdown((R / 'recommendation_examples.md').read_text())"""),
 md("## 5. MLOps - experiment tracking and model registry"),
 code("""runs = pd.read_csv(R / 'experiment_runs.csv')
print(len(runs), 'tracked runs across', runs.experiment.nunique(), 'experiments')
runs[['experiment', 'run_name', 'param.algorithm', 'param.data_hash', 'metric.mae', 'metric.r2', 'metric.roc_auc']].round(3)"""),
 code("""reg = json.loads((P3 / 'models' / 'registry.json').read_text())
pd.DataFrame([{'task': r['task'], 'model': r['model'], 'version': r['version'], 'file': r['file'], 'size_mb': r['size_mb'], 'trained_at': r['trained_at'][:19], **{k: v for k, v in r['metrics'].items() if k in ('mae', 'roc_auc')}} for r in reg])"""),
 md("## 6. Deployment - the Flask API exercised in-process (Flask test client)"),
 code("""sys.path.insert(0, str(P3 / 'deployment'))
import app as api
client = api.create_app().test_client()
print('GET /health ->', client.get('/health').get_json())
for wx in ('Clear', 'Fog'):
    r = client.post('/predict', json={'date_time': '2018-10-15 17:00', 'weather_main': wx, 'temp_c': 8.0, 'rain_1h': 0.0, 'snow_1h': 0.0, 'clouds_all': 40})
    print(f'POST /predict ({wx}) ->', r.get_json())
print('POST /predict (bad input) -> HTTP', client.post('/predict', json={'weather_main': 'Clear'}).status_code)
print('POST /recommend ->', client.post('/recommend', json={'day_type': 'weekday', 'weather': 'Rain'}).get_json())"""),
 md("## 7. Monitoring (drift + error) with PASS / WARNING / ALERT"),
 code("""display(pd.read_csv(R / 'monitoring_report.csv')[['window', 'rows', 'mae', 'error_status', 'max_psi_feature', 'max_psi', 'drift_status', 'label']])
json.loads((R / 'monitoring_status.json').read_text())"""),
 md("## 8. Bias and fairness check - error by condition"),
 code("""pd.read_csv(R / 'error_by_group.csv').query("dimension != 'month'")"""),
 md("## 9. Logging evidence for Part 3"),
 code("""print('\\n'.join((P3 / 'pipeline_part3.log').read_text().splitlines()[:25]))"""),
]
write(ROOT / "part3_machine_learning/notebooks/03_part3_ml_mlops_deployment.ipynb", p3)
