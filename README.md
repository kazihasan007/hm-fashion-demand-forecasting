# Fashion demand forecasting with H&M sales data

Forecasts weekly unit sales of clothing for the next four weeks, by product type, and checks whether a machine learning model really beats simple rules.

> **Status: the code is complete and tested. Results on the H&M data are not published yet.** The tests use a small made-up dataset, and no numbers from it are shown here as findings.

## The business question

A fashion planner has to decide how much of each product type to order before knowing what will sell. Order too much and it is marked down; too little and sales are lost. How far off would a four-week forecast be, and is a model worth using over "same as last month"?

## How it works

| Step | What happens | Where |
| --- | --- | --- |
| 1. Load | Reads the two CSV files into DuckDB, keeping only the columns needed. Customer IDs are not loaded. | `demand.py` |
| 2. Weekly table | SQL builds one row per product type and full week, with zero for weeks without sales | `sql/01_weekly_sales.sql` |
| 3. Explore | Five questions in SQL: channels, best sellers, sales concentration, selling life, seasonality | `sql/02_business_questions.sql` |
| 4. Forecast | Three simple rules and one LightGBM model | `demand.py` |
| 5. Backtest | Repeats the forecast from six past dates and compares it with what sold | `demand.py` |

## Making the test fair

- **No looking ahead.** The model and the choice of the 20 biggest product types use only weeks before each forecast. A test changes the future data and checks that the inputs stay the same.
- **Simple rules first.** The model has to beat last week, the four-week average and the same weeks last year.
- **One clear measure.** WMAPE is total error divided by total units sold. Bias shows whether forecasts run high or low.

## Run it

**On Kaggle (easiest, the data is already there):** import [`run_on_kaggle.ipynb`](run_on_kaggle.ipynb), add the competition data and choose Run All.

**On your computer:**

```bash
pip install -r requirements.txt
python demand.py --data path/to/kaggle/files --out results
```

**Tests** (no H&M data needed): `pip install pytest && pytest`

## Data and limits

- Data: [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) on Kaggle, September 2018 to September 2020. It is for non-commercial and academic use and is **not included here**.
- The period includes the 2020 pandemic, so the last test weeks are unusual.
- The files show sales, not stock. When an item sold out, true demand was higher than the data shows.
- With only two years of data, the yearly pattern has been seen just once before most forecasts.
- This is an independent project and is not connected to H&M.

## Next step

Turn the forecast into an order plan with a budget and minimum order quantities, using PuLP.

## Author

**Kazi Md Hasanul Hoque**, MSc Textile Science & Engineering · [GitHub profile](https://github.com/kazihasan007)
