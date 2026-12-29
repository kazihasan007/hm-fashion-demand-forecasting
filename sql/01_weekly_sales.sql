-- One row per product type and full week (Monday to Sunday).
-- Weeks with no sales are kept as zero; part weeks at either end are dropped.
CREATE OR REPLACE TABLE weekly_sales AS
WITH limits AS (
    SELECT MIN(t_dat) AS first_day, MAX(t_dat) AS last_day FROM transactions
),
weeks AS (
    SELECT UNNEST(GENERATE_SERIES(
               DATE_TRUNC('week', first_day)::TIMESTAMP,
               DATE_TRUNC('week', last_day)::TIMESTAMP,
               INTERVAL 7 DAY))::DATE AS week
    FROM limits
),
full_weeks AS (
    SELECT week FROM weeks, limits
    WHERE week >= first_day AND week + 6 <= last_day
),
types AS (
    SELECT DISTINCT product_type_name FROM transactions JOIN articles USING (article_id)
),
sold AS (
    SELECT DATE_TRUNC('week', t_dat)::DATE AS week, product_type_name, COUNT(*) AS units
    FROM transactions JOIN articles USING (article_id)
    GROUP BY ALL
)
SELECT week, product_type_name, COALESCE(units, 0) AS units
FROM full_weeks CROSS JOIN types LEFT JOIN sold USING (week, product_type_name)
ORDER BY product_type_name, week;
