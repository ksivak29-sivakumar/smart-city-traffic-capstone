-- Task 2 : descriptive statistics and correlation in pure SQLite
WITH s AS (
    SELECT COUNT(*) AS n, AVG(traffic_volume) AS mean_v, AVG(1.0 * traffic_volume * traffic_volume) AS mean_sq,
           MIN(traffic_volume) AS min_v, MAX(traffic_volume) AS max_v FROM traffic
)
SELECT n, ROUND(mean_v, 2) AS mean_volume,
       ROUND((mean_sq - mean_v * mean_v) * n / (n - 1), 2) AS sample_variance,
       ROUND(SQRT((mean_sq - mean_v * mean_v) * n / (n - 1)), 2) AS sample_std,
       min_v, max_v, max_v - min_v AS value_range
FROM s;

WITH ranked AS (SELECT traffic_volume AS v, ROW_NUMBER() OVER (ORDER BY traffic_volume) AS rn, COUNT(*) OVER () AS n FROM traffic)
SELECT AVG(v) AS median_volume FROM ranked WHERE rn IN ((n + 1) / 2, (n + 2) / 2);

SELECT 'all rows' AS subset, COUNT(*) AS n,
       ROUND((AVG(1.0*temp*traffic_volume) - AVG(temp)*AVG(traffic_volume)) /
       (SQRT(AVG(1.0*temp*temp) - AVG(temp)*AVG(temp)) * SQRT(AVG(1.0*traffic_volume*traffic_volume) - AVG(traffic_volume)*AVG(traffic_volume))), 4) AS pearson_r
FROM traffic
UNION ALL
SELECT 'temp > 0 K', COUNT(*),
       ROUND((AVG(1.0*temp*traffic_volume) - AVG(temp)*AVG(traffic_volume)) /
       (SQRT(AVG(1.0*temp*temp) - AVG(temp)*AVG(temp)) * SQRT(AVG(1.0*traffic_volume*traffic_volume) - AVG(traffic_volume)*AVG(traffic_volume))), 4)
FROM traffic WHERE temp > 0;
