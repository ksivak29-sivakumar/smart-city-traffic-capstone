-- Task 1.3 : temperature around New Year's Day and Labor Day, 2015-2017
-- 'holiday' is set only on the first hour of the holiday, so take the DATE from that flag and aggregate all hours on that date.
-- Kelvin -> Celsius = K - 273.15 ; temp > 0 excludes the 0 K sensor faults.
WITH hol AS (
    SELECT DISTINCT date(date_time) AS d, holiday FROM traffic
    WHERE holiday IN ('New Years Day', 'Labor Day') AND strftime('%Y', date_time) IN ('2015', '2016', '2017')
)
SELECT h.holiday, strftime('%Y', h.d) AS yr, h.d AS holiday_date, COUNT(*) AS hours_recorded,
       ROUND(AVG(t.temp), 2) AS avg_temp_k, ROUND(AVG(t.temp) - 273.15, 2) AS avg_temp_c,
       ROUND(MIN(t.temp) - 273.15, 2) AS min_temp_c, ROUND(MAX(t.temp) - 273.15, 2) AS max_temp_c,
       ROUND(AVG(t.traffic_volume), 0) AS avg_traffic
FROM hol h JOIN traffic t ON date(t.date_time) = h.d AND t.temp > 0
GROUP BY h.holiday, h.d ORDER BY h.holiday, h.d;

-- Reference: ordinary (non-holiday) January / September in the same years
SELECT strftime('%Y', date_time) AS yr,
       CASE WHEN strftime('%m', date_time) = '01' THEN 'January' ELSE 'September' END AS month_name,
       ROUND(AVG(temp) - 273.15, 2) AS avg_temp_c, ROUND(AVG(traffic_volume), 0) AS avg_traffic
FROM traffic
WHERE strftime('%Y', date_time) IN ('2015','2016','2017') AND strftime('%m', date_time) IN ('01','09') AND temp > 0 AND holiday IS NULL
GROUP BY yr, month_name ORDER BY month_name, yr;
