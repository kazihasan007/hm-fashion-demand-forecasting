-- name: units_by_month_and_channel
SELECT DATE_TRUNC('month', t_dat)::DATE AS month, sales_channel_id, COUNT(*) AS units
FROM transactions GROUP BY ALL ORDER BY ALL;

-- name: top_product_types
SELECT product_type_name, COUNT(*) AS units,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct
FROM transactions JOIN articles USING (article_id)
GROUP BY product_type_name ORDER BY units DESC, product_type_name LIMIT 15;

-- name: sales_concentration
-- What share of units comes from the best-selling 10% of articles that sold?
WITH sold AS (SELECT article_id, COUNT(*) AS units FROM transactions GROUP BY article_id),
ranked AS (SELECT units, NTILE(10) OVER (ORDER BY units DESC, article_id) AS tenth FROM sold)
SELECT tenth, SUM(units) AS units,
       ROUND(100.0 * SUM(units) / SUM(SUM(units)) OVER (), 1) AS share_pct
FROM ranked GROUP BY tenth ORDER BY tenth;

-- name: selling_life
-- How long do articles sell for? Articles seen in the first or last 28 days are
-- left out, because their full selling life is not in the data.
WITH life AS (
    SELECT article_id, MIN(t_dat) AS first_sale, MAX(t_dat) AS last_sale
    FROM transactions GROUP BY article_id
),
limits AS (SELECT MIN(t_dat) AS lo, MAX(t_dat) AS hi FROM transactions)
SELECT product_group_name, COUNT(*) AS articles,
       MEDIAN(last_sale - first_sale + 1) AS median_days_on_sale
FROM life JOIN articles USING (article_id), limits
WHERE first_sale >= lo + 28 AND last_sale <= hi - 28
GROUP BY product_group_name ORDER BY articles DESC, product_group_name;

-- name: seasonality
-- Units in each calendar month compared with that product type's average month.
WITH monthly AS (
    SELECT product_type_name, DATE_TRUNC('month', week) AS m, SUM(units) AS units
    FROM weekly_sales GROUP BY ALL
)
SELECT product_type_name, MONTH(m) AS month,
       ROUND(AVG(units) / NULLIF(AVG(AVG(units)) OVER (PARTITION BY product_type_name), 0), 2) AS index
FROM monthly GROUP BY product_type_name, MONTH(m) ORDER BY ALL;
