"""Weekly demand forecasting for H&M product types.

python demand.py --data <folder with the Kaggle CSV files> --out results
"""
import argparse
import re
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
HORIZON = 4          # forecast the next 4 weeks
FOLDS = 6            # repeat from 6 different starting points
TOP_TYPES = 20       # biggest product types, chosen on past data only
LAGS = [0, 1, 2, 3, 7, 11]   # weeks before the forecast is made


def load(data: Path) -> duckdb.DuckDBPyConnection:
    """Load the CSV files and build the weekly table."""
    con = duckdb.connect()
    # Only the columns used below are kept: customer IDs are not needed.
    # article_id starts with a zero, so it must stay as text.
    for table, file, columns in [
        ("transactions", "transactions_train.csv", "t_dat, article_id, sales_channel_id"),
        ("articles", "articles.csv", "article_id, product_type_name, product_group_name"),
    ]:
        path = str(data / file).replace("'", "''")
        con.execute(f"CREATE TABLE {table} AS SELECT {columns} FROM "
                    f"read_csv('{path}', types={{'article_id': 'VARCHAR'}})").fetchall()
    con.execute((HERE / "sql/01_weekly_sales.sql").read_text()).fetchall()
    return con


def business_questions(con) -> dict[str, pd.DataFrame]:
    text = (HERE / "sql/02_business_questions.sql").read_text()
    parts = re.split(r"-- name: (\w+)\n", text)[1:]
    return {name: con.sql(query.strip().rstrip(";")).df()
            for name, query in zip(parts[::2], parts[1::2])}


def features(sales: pd.DataFrame, origin: int, step: int) -> pd.DataFrame:
    """What is known at week number `origin` for a forecast `step` weeks ahead.

    `sales` has one row per week and one column per product type. Everything is
    divided by recent sales, so big and small product types can share a model.
    """
    recent = sales.iloc[origin - 3:origin + 1].mean().clip(lower=1)
    X = pd.DataFrame({f"lag_{k}": sales.iloc[origin - k] / recent for k in LAGS})
    X["trend_12"] = recent / sales.iloc[origin - 11:origin + 1].mean().clip(lower=1)
    week = sales.index[0] + pd.Timedelta(weeks=origin + step)
    angle = 2 * np.pi * week.dayofyear / 365.25
    X["season_sin"], X["season_cos"] = np.sin(angle), np.cos(angle)
    # Sales in the same week last year, compared with the weeks before it.
    last_year = origin + step - 52
    if last_year >= 0 and origin - 55 >= 0:
        base = sales.iloc[origin - 55:origin - 51].mean().clip(lower=1)
        X["last_year_change"] = sales.iloc[last_year] / base
    else:
        X["last_year_change"] = np.nan
    X["step"], X["recent"] = step, recent
    return X


def forecast_lightgbm(sales: pd.DataFrame) -> pd.DataFrame:
    """Train on `sales` only and forecast the HORIZON weeks after it ends."""
    X, y, weight = [], [], []
    for origin in range(11, len(sales) - 1):
        for step in range(1, HORIZON + 1):
            if origin + step < len(sales):
                f = features(sales, origin, step)
                X.append(f)
                y.append(sales.iloc[origin + step] / f["recent"])
                weight.append(f["recent"])
    X, y, weight = pd.concat(X), pd.concat(y), pd.concat(weight)
    model = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.03,
                              num_leaves=15, min_child_samples=30, subsample=0.8,
                              subsample_freq=1, random_state=42, verbose=-1)
    columns = [c for c in X if c != "recent"]
    model.fit(X[columns], y, sample_weight=weight)
    rows = []
    for step in range(1, HORIZON + 1):
        f = features(sales, len(sales) - 1, step)
        rows.append(pd.Series(model.predict(f[columns]), index=f.index) * f["recent"])
    return pd.DataFrame(rows).clip(lower=0)


def forecast_all(sales: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Three simple rules and one model. All see past weeks only."""
    def repeat(row):
        return pd.DataFrame([row] * HORIZON)
    out = {
        "Last week again": repeat(sales.iloc[-1]),
        "Average of last 4 weeks": repeat(sales.iloc[-4:].mean()),
        "Same weeks last year": sales.iloc[len(sales) - 52:len(sales) - 52 + HORIZON],
        "LightGBM": forecast_lightgbm(sales),
    }
    index = sales.index[-1] + pd.to_timedelta(7 * np.arange(1, HORIZON + 1), unit="D")
    return {name: f.set_axis(index) for name, f in out.items()}


def backtest(sales: pd.DataFrame) -> pd.DataFrame:
    """Forecast from FOLDS past dates and compare with what really sold."""
    rows = []
    for fold in range(FOLDS, 0, -1):
        cut = len(sales) - fold * HORIZON
        past, actual = sales.iloc[:cut], sales.iloc[cut:cut + HORIZON]
        types = past.iloc[-52:].sum().nlargest(TOP_TYPES).index
        for name, f in forecast_all(past[types]).items():
            long = pd.DataFrame({"actual": actual[types].stack(), "forecast": f.stack()})
            rows.append(long.rename_axis(["week", "product_type"]).reset_index()
                        .assign(method=name, fold=FOLDS - fold + 1))
    return pd.concat(rows, ignore_index=True)


def score(predictions: pd.DataFrame, by=("method",)) -> pd.DataFrame:
    """WMAPE: total error as a share of total units. Bias: over (+) or under (-)."""
    p = predictions.assign(error=lambda d: d["forecast"] - d["actual"])
    g = p.groupby(list(by))
    total = g["actual"].sum()
    return pd.DataFrame({
        "WMAPE_pct": (100 * p["error"].abs().groupby([p[c] for c in by]).sum() / total).round(1),
        "bias_pct": (100 * g["error"].sum() / total).round(1),
    }).sort_values("WMAPE_pct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    con = load(args.data)
    for name, table in business_questions(con).items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    weekly = con.sql("SELECT * FROM weekly_sales").df()
    sales = weekly.pivot(index="week", columns="product_type_name", values="units").astype(float)
    sales.index = pd.to_datetime(sales.index)
    needed = 52 + HORIZON * (FOLDS + 1)
    if len(sales) < needed:
        raise SystemExit(f"Need at least {needed} full weeks of data, found {len(sales)}")
    predictions = backtest(sales)
    predictions.to_csv(args.out / "backtest_predictions.csv", index=False)
    score(predictions).to_csv(args.out / "scores.csv")
    score(predictions, ("fold", "method")).to_csv(args.out / "scores_by_fold.csv")
    print(f"{len(sales)} full weeks, {sales.index[0].date()} to {sales.index[-1].date()}")
    print(score(predictions).to_string())


if __name__ == "__main__":
    main()
