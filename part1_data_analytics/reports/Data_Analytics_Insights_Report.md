# Data Analytics Insights Report (Part 1)
**Smart City Mobility Analytics Team - Minneapolis-St Paul I-94 westbound, hourly records 2012-10 to 2018-09 (48,204 rows)**

## Headline findings
1. **Time of day drives traffic, weather barely does.** Volume swings from about 380 vehicles/h at 03:00 to about 5,800 at 16:00 (2017). Mean 3,260, SD 1,987 (CV 61%). All congestion (> 5,500 vehicles) falls in commuter windows: 06-08 and 15-17.
2. **Congestion is 14.7% of recorded hours** (7,100 rows). P(Clear) = 0.278; P(Congestion and Clear) = 0.037.
3. **Weather looks protective but is confounded.** Congestion is less likely under clear skies (odds ratio 0.74 vs clouds), yet once hour of day is held fixed the odds ratio is 1.01. Clear skies are simply more common at night, when roads are empty. Do not treat weather as a lever on congestion.
4. **Temperature has a weak positive link** with volume (r = 0.13; about 1.7% of variance). Hours above 25 C average 4,400+ vehicles, but few hours are that warm and warmth is tied to daytime and summer.
5. **Annual totals are dominated by data coverage, not demand.** Raw totals: 2012 8.2M, 2013 28.2M (+243%), 2014 15.7M (-44%), 2015 14.2M (-10%), 2016 29.5M (+108%), 2017 35.4M (+20%). Coverage varied from 41% (2015) to 99.5% (2017) of hours; per-hour averages are stable at 3,190-3,380 vehicles/h. On that basis year-on-year change in demand is small (roughly -2% to +6%, with 2017 the highest).
6. **Holiday temperatures swing widely** (New Year's Day 2015 has no records, so only 2016-2017 can be compared; New Year's Day 2016 about -6 C vs 2017 about -1 C; Labor Day 22 C in 2015, 21.6 C in 2016, 17.5 C in 2017) while holiday traffic stays around 1,800-2,500 vehicles/h - temperature differences of this size do not appear to drive holiday traffic.

## Data-quality notes
10 rows with 0 K temperature, 1 rain reading of 9,831 mm, 17 exact duplicate rows and 7,629 additional rows sharing a timestamp (one per weather description); large gaps (notably mid-2014 to mid-2015). Cleaning is automated in Part 2.

## Implications for the mobility team
* Focus interventions (signal timing, ramp metering, staggered work hours, transit incentives) on **weekday 06:00-09:00 and 15:00-18:00**; elsewhere capacity is ample.
* Use **timing advice** (travel before 06:00 / after 19:00, or midday) rather than weather-based triggers.
* Fix sensor/data coverage before using year-on-year totals for planning; report per-hour averages instead.
* Next step: build the Power BI dashboard (guide in `powerbi/`) for non-technical stakeholders and validate holiday effects with more years of data.

*Full numbers: `results/` (SQL outputs, `statistical_probability_analysis.md`) and `powerbi/powerbi_verified_answers.json`.*
