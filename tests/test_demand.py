"""All numbers here come from a small made-up dataset, never from H&M data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import demand


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    """Made-up files with the same columns as the Kaggle ones."""
    folder = tmp_path_factory.mktemp("made_up")
    rng = np.random.default_rng(0)
    types = ["Trousers", "Dress", "Sweater", "Rare hat"]
    articles = pd.DataFrame({
        "article_id": [f"0{100 + i}" for i in range(40)],
        "product_type_name": [types[0]] * 13 + [types[1]] * 13 + [types[2]] * 13 + [types[3]],
        "product_group_name": "Garment"})
    days = pd.date_range("2018-09-20", "2020-09-22")
    season = 1 + 0.5 * np.sin(2 * np.pi * days.dayofyear / 365.25)
    parts = []
    for day, s in zip(days, season):
        n = rng.poisson(20 * s)
        parts.append(pd.DataFrame({"t_dat": day.date(), "customer_id": "x", "price": 0.02,
                                   "article_id": rng.choice(articles["article_id"][:39], n),
                                   "sales_channel_id": rng.integers(1, 3, n)}))
    parts.append(parts[0].head(1).assign(article_id="0139", t_dat=days[100].date()))
    pd.concat(parts).to_csv(folder / "transactions_train.csv", index=False)
    articles.to_csv(folder / "articles.csv", index=False)
    return folder


@pytest.fixture(scope="session")
def con(data):
    return demand.load(data)


@pytest.fixture(scope="session")
def sales(con):
    weekly = con.sql("SELECT * FROM weekly_sales").df()
    out = weekly.pivot(index="week", columns="product_type_name", values="units").astype(float)
    out.index = pd.to_datetime(out.index)
    return out


def test_only_full_weeks_are_kept(sales):
    assert sales.index[0] == pd.Timestamp("2018-09-24")   # the first Monday
    assert sales.index[-1] == pd.Timestamp("2020-09-14")  # last week that ends in the data
    assert (sales.index.to_series().diff().dropna() == pd.Timedelta(weeks=1)).all()


def test_weekly_totals_match_the_raw_file(data, sales):
    raw = pd.read_csv(data / "transactions_train.csv", parse_dates=["t_dat"])
    inside = raw["t_dat"].between(sales.index[0], sales.index[-1] + pd.Timedelta(days=6))
    assert sales.to_numpy().sum() == inside.sum()


def test_weeks_without_sales_are_zero(sales):
    assert sales["Rare hat"].sum() == 1 and sales["Rare hat"].notna().all()


def test_leading_zero_in_article_id_survives(con):
    assert con.sql("SELECT MIN(article_id) AS a FROM articles").df()["a"][0] == "0100"


def test_business_questions_run(con):
    answers = demand.business_questions(con)
    assert len(answers) == 5 and all(len(a) for a in answers.values())
    assert answers["sales_concentration"]["share_pct"].sum() == pytest.approx(100, abs=0.5)


def test_training_rows_do_not_change_when_the_future_does(sales):
    changed = sales.copy()
    changed.iloc[71:] = 9999
    for step in range(1, demand.HORIZON + 1):
        pd.testing.assert_frame_equal(demand.features(sales, 70, step),
                                      demand.features(changed, 70, step))


def test_same_weeks_last_year_lines_up(sales):
    past = sales.iloc[:80]
    f = demand.forecast_all(past)["Same weeks last year"]
    np.testing.assert_array_equal(f.iloc[0], sales.iloc[80 - 52])
    assert f.index[0] == sales.index[80]


def test_scores():
    p = pd.DataFrame({"method": "a", "actual": [10, 30], "forecast": [12, 26]})
    assert demand.score(p).loc["a"].tolist() == [15.0, -5.0]


def test_backtest_covers_every_fold(sales):
    p = demand.backtest(sales)
    assert p.notna().all().all()
    assert p["week"].nunique() == demand.FOLDS * demand.HORIZON
    assert p["method"].nunique() == 4
