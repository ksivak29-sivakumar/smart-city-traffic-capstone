# Part 1 - Data Analytics

| Task | Where |
|---|---|
| 1.1 Load into SQLite and verify | `load_to_sqlite.py`, `sql/01_load_and_verify.sql`, `database/traffic.sqlite` |
| 1.2 Annual trends 2012-2017 | `sql/02_annual_trends.sql` -> `results/02_annual_trends_q1.csv` (raw totals, YoY change) and `_q2.csv` (coverage-adjusted) |
| 1.3 Holiday temperature | `sql/03_holiday_temperature.sql` |
| 2 Statistics and correlation | `sql/04_descriptive_stats.sql`, `stats_probability.py` |
| 3 Probability | `sql/05_probability.sql`, `stats_probability.py` -> `results/statistical_probability_analysis.md` |
| 4 Power BI | `powerbi/` (M script, DAX, build guide, verified answers, preview) - **.pbix must be built in Power BI Desktop** |
| Report | `reports/Data_Analytics_Insights_Report.docx` |

**Two observations on annual trends (Task 1.2).** (1) Raw yearly totals swing from 8.2M (2012) to 35.4M (2017), e.g. +243% in 2013, -44% in 2014, +108% in 2016, because hours recorded per year vary from 41% to 99.5% of the calendar: totals track data coverage. (2) Per-hour averages are stable (3,194-3,377 vehicles/h), so real demand changed little; 2017 is the highest.
Holiday result (Task 1.3): New Year's Day averaged about -6 C in 2016 and -1 C in 2017 (2015 has no data); Labor Day 22.2, 21.6 and 17.5 C in 2015-2017. Holiday traffic stayed between about 1,800 and 2,500 vehicles/h, so the temperature differences do not appear relevant.

Run order: `load_to_sqlite.py` -> `run_sql_analysis.py` -> `stats_probability.py` -> `powerbi_prep_and_answers.py` (from the repository root).
