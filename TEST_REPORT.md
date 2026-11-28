# Test report (fresh `git clone`, 28 Nov 2026)

| Area | How it was tested | Result |
|---|---|---|
| SQLite (`part1_data_analytics/database/traffic.sqlite`, `traffic_full_dump.sql`) | Rebuilt from CSV (`make part1`); dump restored into an empty DB; all 5 SQL files executed | Pass: 48,204 rows, same volume total as the original |
| Part 1 statistics / Power BI prep | `stats_probability.py`, `powerbi_prep_and_answers.py` | Pass (exit 0) |
| Part 2 pipeline, features, figures, CLI, **logging** | `make part2`; `pytest` (4 tests); feature-engineering INFO and DEBUG logs written | Pass; 48,204 -> 40,573 rows, 9 -> 43 columns |
| Part 3 ML, MLOps, monitoring | `bash run_part3.sh`; `unittest` (9 tests incl. API) | Pass; GB MAE 219.9, monitoring ALERT on real data (documented drift) |
| Deployment | Real Flask server started; `curl` to /health, /predict (valid and invalid), /monitor/status | Pass (HTTP 200 / 400 as designed); requests logged to `deployment/api.log` |
| Notebooks (3 .ipynb) | Executed top to bottom in the fresh clone; outputs and figures saved in the files | Pass: 35 code cells, 0 errors |
| Power BI `.pbip`, Orange `.ows` | JSON / XML syntax parsed | Syntax only. **Not opened in Power BI Desktop or Orange** |
| `Dockerfile`, GitHub Actions `ci.yml` | Not run (no Docker daemon / GitHub runner available) | **Untested** |

Notebooks were executed with `tools/run_notebooks.py` (a small runner) because Jupyter could not be installed; with Jupyter you can re-run them normally.
