-- Task 1.2 : annual traffic trends 2012-2017
WITH yearly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS yr,
           SUM(traffic_volume) AS total_volume, COUNT(*) AS n_rows
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY yr
)
SELECT yr, n_rows, total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY yr) AS abs_change,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY yr))
             / LAG(total_volume) OVER (ORDER BY yr), 1) AS pct_change
FROM yearly ORDER BY yr;

-- Coverage-adjusted view: duplicated timestamps and big gaps mean raw totals mostly track coverage.
WITH hourly AS (SELECT date_time, MAX(traffic_volume) AS tv FROM traffic GROUP BY date_time)
SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS yr,
       COUNT(*) AS distinct_hours_recorded, SUM(tv) AS total_volume_dedup,
       ROUND(AVG(tv), 1) AS avg_volume_per_hour,
       ROUND(100.0 * COUNT(*) / (CASE WHEN strftime('%Y', date_time) IN ('2012') THEN 2160 ELSE 8760 END), 1) AS approx_pct_of_year_covered
FROM hourly
WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP BY yr ORDER BY yr;

-- Monthly coverage (hours recorded per month)
SELECT strftime('%Y-%m', date_time) AS ym, COUNT(DISTINCT date_time) AS hours_recorded
FROM traffic GROUP BY ym ORDER BY ym;
