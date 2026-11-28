-- Task 1.1 : verify the load (table is created by load_to_sqlite.py)
PRAGMA table_info(traffic);

SELECT COUNT(*) AS n_rows, MIN(date_time) AS first_ts, MAX(date_time) AS last_ts,
       COUNT(DISTINCT date_time) AS distinct_timestamps
FROM traffic;

-- holiday is NULL on non-holiday hours by design
SELECT SUM(holiday IS NULL) AS holiday_null, SUM(temp IS NULL) AS temp_null,
       SUM(rain_1h IS NULL) AS rain_null, SUM(snow_1h IS NULL) AS snow_null,
       SUM(clouds_all IS NULL) AS clouds_null, SUM(weather_main IS NULL) AS weather_main_null,
       SUM(weather_description IS NULL) AS weather_desc_null, SUM(date_time IS NULL) AS dt_null,
       SUM(traffic_volume IS NULL) AS tv_null
FROM traffic;

SELECT * FROM traffic ORDER BY date_time LIMIT 5;
