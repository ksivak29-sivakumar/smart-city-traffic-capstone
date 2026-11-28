# Statistical and Probability Analysis (Part 1, Tasks 2-3)

All figures computed on the full raw file (n = 48,204 rows) unless stated. SQL results in `results/04_*` and `results/05_*` match these numbers.

## 2.1 Traffic volume statistics (vehicles/hour)
| Statistic | Value |
|---|---|
| Mean | 3259.8 |
| Median | 3380.0 |
| Std deviation (sample) | 1986.9 |
| Variance (sample) | 3,947,615 |
| Range (min-max) | 7280 (0 - 7280) |
| Q1 / Q3 / IQR | 1193 / 4933 / 3740 |
| Skewness | -0.09 |
| Coefficient of variation | 61% |

**Interpretation.** The mean (3260) is a little below the median (3380); skewness is only -0.09, so the
distribution is roughly symmetric in aggregate. The standard deviation is 1987, i.e. 61% of the mean: volume is extremely
variable (0 to 7,280) and a quarter of all hours carry fewer than 1193 vehicles. A single mean/SD pair hides the daily cycle (quiet
overnight hours versus AM and PM commuter peaks), so hour of day, not weather, is the dominant source of variability (see Part 2 figures).

## 2.2 Temperature vs traffic correlation
Pearson r = **0.130** (p < 0.001, n = 48,204); r-squared = 0.017; Spearman rho = 0.133.
Excluding the 10 impossible 0 K readings: r = 0.132.

* **Direction:** positive - warmer hours tend to carry more traffic.
* **Strength:** weak. Temperature explains only about 1.7% of the variance in traffic volume. With n near 48,000 almost any
  non-zero correlation is "statistically significant", so significance is not importance.
* **Correlation is not causation:** temperature is confounded with time of day (afternoons are warmer *and* busier) and with season, and the data have
  uneven coverage across the year. Shared daily and seasonal cycles can move both variables; a correlation this size cannot identify a causal path.

## 3.1 Basic probability (congestion = volume > 5,500)
| Quantity | Value |
|---|---|
| P(Congestion) | 0.1473 |
| P(Clear weather) | 0.2778 |
| P(Congestion AND Clear) | 0.0366 |

## 3.2 Conditional probability and independence
| Quantity | Value |
|---|---|
| P(Clear given Congestion) | 0.2483 |
| P(Clear given no congestion) | 0.2829 |
| P(Temp > 292 K) | 0.2438 |
| P(Temp > 292 K given Congestion) | 0.2630 |
| P(Congestion) x P(Clear) | 0.0409 |
| Odds ratio, congestion in Clear vs Clouds | 0.735 (95% CI 0.689 - 0.785) |

**Independence.** P(A and B) = 0.0366 but P(A) x P(B) = 0.0409: not equal (gap -0.0043);
chi-square = 36.1, p = 1.9e-09. Congestion and clear weather are **not independent**.

**What it says.** Clear hours are *less* likely to be congested: 24.8% of congested hours are clear versus 27.8% of all hours, and the
odds of congestion in clear weather are about 26% lower than under cloud. This is the opposite of the naive expectation that bad weather
causes jams, and it is explained by time of day: clear skies are recorded more often overnight (36% of 00:00 hours) than in the evening rush
(22% of 17:00 hours), and overnight hours are never congested. Stratifying by hour, the pooled (Mantel-Haenszel) odds ratio is
**1.01**, essentially 1: within the same hour, clear and cloudy weather show no meaningful difference in congestion odds.
The apparent weather effect is confounding by hour, not an effect of sunshine. High temperature is slightly more common among congested hours
(0.263 vs 0.244).

## Robustness - duplicated timestamps
7,629 rows share a timestamp with an earlier row (one row per weather description). Traffic is identical across those duplicates, so row-based
statistics over-weight hours with several weather records. On the hour-deduplicated data (40,575 rows): mean = 3291,
SD = 1985, P(Congestion) = 0.1505, odds ratio = 0.736. Conclusions are unchanged.
