-- Task 3 : probability and congestion analysis. Congestion = traffic_volume > 5500
WITH b AS (
    SELECT COUNT(*) AS n, SUM(traffic_volume > 5500) AS c, SUM(weather_main = 'Clear') AS clear_n,
           SUM(traffic_volume > 5500 AND weather_main = 'Clear') AS c_and_clear,
           SUM(traffic_volume > 5500 AND temp > 292) AS c_and_hot, SUM(temp > 292) AS hot_n
    FROM traffic
)
SELECT n, c AS congestion_rows, ROUND(1.0 * c / n, 4) AS p_congestion, ROUND(1.0 * clear_n / n, 4) AS p_clear,
       ROUND(1.0 * c_and_clear / n, 4) AS p_congestion_and_clear, ROUND(1.0 * c_and_clear / c, 4) AS p_clear_given_congestion,
       ROUND(1.0 * c_and_hot / c, 4) AS p_hot_given_congestion, ROUND(1.0 * hot_n / n, 4) AS p_hot,
       ROUND(1.0 * clear_n * c / n / n, 4) AS p_congestion_x_p_clear
FROM b;

-- Odds ratio: congestion in Clear vs Clouds
WITH t AS (
    SELECT weather_main AS w, SUM(traffic_volume > 5500) AS cong, SUM(traffic_volume <= 5500) AS not_cong
    FROM traffic WHERE weather_main IN ('Clear', 'Clouds') GROUP BY weather_main
)
SELECT a.cong AS clear_cong, a.not_cong AS clear_not, b.cong AS cloud_cong, b.not_cong AS cloud_not,
       ROUND((1.0 * a.cong / a.not_cong) / (1.0 * b.cong / b.not_cong), 3) AS odds_ratio_clear_vs_cloudy
FROM t a, t b WHERE a.w = 'Clear' AND b.w = 'Clouds';

-- Congestion rate by weather
SELECT weather_main, COUNT(*) AS n, SUM(traffic_volume > 5500) AS congested,
       ROUND(100.0 * SUM(traffic_volume > 5500) / COUNT(*), 2) AS pct_congested, ROUND(AVG(traffic_volume), 0) AS avg_traffic
FROM traffic GROUP BY weather_main ORDER BY pct_congested DESC;
