"""The bitcoin module on made-up prices whose truth is known, and the look-ahead check on the real ones."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import crypto as C


def made_up(n=600, rate=0.12, seed=1, drift=0.0):
    """A table as table() gives it: the future is the coin plus exactly `rate` a year until its expiry; a new month every 21 rows."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-02", periods=n)
    coin = 10_000 * np.exp(np.cumsum(rng.normal(drift, 0.03, n)))
    block = np.arange(n) // 21
    end = pd.Series(days, days).groupby(block).transform("last").to_numpy() + pd.Timedelta(days=30)
    left = np.array([(pd.Timestamp(e) - t).days for e, t in zip(end, days)])
    fut = coin * np.exp(rate * left / 365)
    back = np.r_[np.nan, [coin[t - 1] * np.exp(rate * (pd.Timestamp(end[t]) - days[t - 1]).days / 365) for t in range(1, n)]]
    change = np.r_[block[1:] != block[:-1], False].astype(float)
    return pd.DataFrame({"coin": coin, "fut": fut, "month": block, "back": back, "change": change, "left": left, "gap": rate, "bill": 0.0}, days)


def test_basis_earns_the_gap_and_nothing_of_the_price():
    d = made_up()
    r = C.basis(d)
    years = (d.index[-1] - d.index[0]).days / 365
    assert abs(r["gross"].sum() / years - (C.SHARE * 0.12 - C.SHARE * C.KEEPING)) < 0.01          # half of the money earns the gap, less the safe-keeping
    move = d["coin"].pct_change().fillna(0)
    assert abs(np.cov(r["gross"], move)[0, 1] / move.var()) < 0.02                                # same number of coins on both sides: only the gap itself moves with the price
    assert r["cost"].sum() > 0 and np.allclose(r["net"], r["gross"] - r["cost"])
    assert abs(C.basis(d.assign(bill=0.05))["gross"].sum() / years - (C.SHARE * 0.12 - C.SHARE * (C.KEEPING + 0.05))) < 0.011   # money in coins earns no bills


def test_basis_by_hand():
    days = pd.bdate_range("2021-01-04", periods=4)
    d = pd.DataFrame({"coin": [100.0, 100.0, 110.0, 220.0], "fut": [103.0, 102.0, 111.0, 221.0], "back": [np.nan, 103.0, 102.0, 111.0], "month": 1.0, "change": 0.0, "left": 30,
                      "gap": 0.2, "bill": 0.0}, days)
    r = C.basis(d)
    n = 0.5 / 100
    fee = C.side(days)[0]
    assert r["gross"].iloc[1] == 0 and np.isclose(r["cost"].iloc[1], n * (100 * C.COIN_COST + fee))                       # known on the first row, traded at the second
    left = 1 - r["cost"].iloc[1]
    assert np.isclose(r["gross"].iloc[2], n * (10 - 9 - 100 * C.KEEPING / 365) / left)
    now = left + n * (10 - 9 - 100 * C.KEEPING / 365)
    after = now + n * (110 - 110 - 110 * C.KEEPING / 365)
    goal = 0.5 * after / 220                                                                                              # coins worth 109% of the equity: back to half
    assert np.isclose(r["cost"].iloc[3], (n - goal) * (220 * C.COIN_COST + fee) / now)


def test_rich_waits_for_the_gap():
    d = made_up()
    d["gap"] = np.where(np.arange(len(d)) < 200, 0.02, np.where(np.arange(len(d)) < 400, 0.08, -0.01))
    held = C.basis(d, 0.05, 0.01)["gross"].ne(0).to_numpy()
    assert not held[:201].any() and held[202:400].all() and not held[402:].any()
    assert C.basis(d, 0.05, 0.01, lag=3)["gross"].ne(0).to_numpy()[:204].sum() == 0


def test_unknown_price_at_the_change_is_flat_and_costs_a_round_trip():
    d = made_up()
    t = int(np.flatnonzero(d["change"])[5]) + 1
    d.iloc[t, d.columns.get_loc("back")] = np.nan
    r = C.basis(d)
    assert r["gross"].iloc[t] == 0 and np.isfinite(r).all().all()


def test_ride_sizes_and_costs():
    d = made_up(1500, rate=0.0)
    r = C.ride(pd.Series(1.0, d.index), d)
    assert 0.08 < r["gross"].iloc[200:].std() * 252**0.5 < 0.12
    with lab.stressed(cost=2.0):
        assert np.isclose(C.ride(pd.Series(1.0, d.index), d)["cost"].sum(), 2 * r["cost"].sum())
    late = C.ride(pd.Series(1.0, d.index), d, lag=2)
    with lab.stressed(delay=1):
        assert np.allclose(C.ride(pd.Series(1.0, d.index), d), late)
    ahead = np.sign(d["fut"].shift(-1) / d["fut"] - 1)                       # tomorrow's move known today: worthless, because it is traded a day later
    assert abs(C.ride(ahead, d)["gross"].mean() / C.ride(ahead, d)["gross"].std() * 252**0.5) < 1.5
    assert C.ride(ahead.shift(-1), d)["gross"].mean() / C.ride(ahead.shift(-1), d)["gross"].std() * 252**0.5 > 8


def _world(monkeypatch, tmp_path, late_from="2019-03-01"):
    """Futures bars = the coin of the true minute x 1.01; from `late_from` on the stamps name the end of the bar. Two months per quarter."""
    first = pd.Timestamp("2018-12-01")
    rng = np.random.default_rng(3)
    close = 5000 * np.exp(np.cumsum(rng.normal(0, 0.0006, 200 * 1440)))
    ends = pd.date_range("2018-12-03 01:00", "2019-06-10", freq="h")
    ny = ends.tz_localize("UTC").tz_convert("America/New_York")
    ends = ends[(ny.weekday < 5) & (ny.hour != 18)]
    stamp = (ends - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=5)
    stamp = stamp + np.where(ends >= late_from, 1, 0) * pd.Timedelta(hours=1)
    c = C.pick(first, close, ends)
    month = np.where(ends < "2019-01-20", 20190200, np.where(ends < "2019-04-20", 20190500, 20190800)).astype(float)
    nxt = np.where(ends < "2019-01-20", 20190500, 20190800).astype(float)
    nxt[ends >= "2019-04-20"] = 20191100
    level = {20190200.0: 1.01, 20190500.0: 1.03, 20190800.0: 1.06, 20191100.0: 1.10}
    x = pd.DataFrame({"CARRY": c * [level[m] for m in nxt], "CARRY_CONTRACT": nxt, "PRICE": c * [level[m] for m in month], "PRICE_CONTRACT": month}, stamp)
    x.loc[x.index.hour == 23, ["CARRY", "PRICE"]] = 1.0                                         # the daily closes: must not be used
    x["FORWARD"], x["FORWARD_CONTRACT"] = x["CARRY"], x["CARRY_CONTRACT"]
    (tmp_path / "multiple_prices_csv").mkdir()
    x.rename_axis("DATETIME").to_csv(tmp_path / "multiple_prices_csv" / "BITCOIN.csv")
    monkeypatch.setattr(C, "pst_dir", lambda: tmp_path)
    monkeypatch.setattr(C, "coin", lambda end=C.DEV: (first, close))
    return level


def test_bars_find_the_true_minute(monkeypatch, tmp_path):
    level = _world(monkeypatch, tmp_path)
    x = C.bars("2019-06-30")
    ratio = x["near"] / x["coin"] / x["month"].map(level)
    wrong = (ratio - 1).abs() > 1e-6
    assert len(x) > 2000 and wrong.sum() < 60                                                   # only while the new habit of the stamps is being noticed
    assert not wrong[x["at"] < "2019-03-01"].any() and not wrong[x["at"] > "2019-03-07"].any()
    bill = pd.DataFrame({"close": 2.0}, pd.bdate_range("2018-01-01", "2019-06-28"))
    monkeypatch.setattr(C, "daily", lambda t, end: bill if (t, end) == ("^IRX", C.DEV) else pytest.fail("no test may use the network"))
    d = C.table("2019-06-30", x)
    assert d["change"].sum() == 2 and np.allclose((np.log(d["fut"] / d["back"]) - np.log(d["coin"]).diff()).dropna()[lambda s: (s.index < "2019-03-01") | (s.index > "2019-03-08")], 0, atol=1e-6)


def test_locked_years_are_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (C.bars, C.coin, C.table, C.run):
        with pytest.raises(PermissionError):
            f("2022-06-30")


def _real():
    try:
        return C.bars()["ny"].iloc[-1] > pd.Timestamp("2021-06-30")             # a copy of the files that ends in 2018 has nothing for the dates below
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _real(), reason="needs the futures data set up to 2021 and the coin's minutes")
def test_nothing_knows_the_future_on_real_prices():
    assert not any(lab.peek(C.run, cuts=("2019-06-28", "2020-12-31"), end=C.DEV).values())


def test_a_bill_rate_that_ends_years_earlier_is_refused(monkeypatch):
    """The raw files of the other topics end in 2018. With them the rate of their last day stood for the next three years."""
    at = pd.date_range("2019-01-07 20:00", periods=60, freq="D")
    x = pd.DataFrame({"at": at, "ny": at - pd.Timedelta(hours=5), "month": 20190300.0, "near": 4000.0, "month2": 20190600.0, "later": 4010.0, "coin": 3990.0}, index=at)
    rate = lambda days: pd.DataFrame({"close": 2.4, "dividend": 0.0}, pd.bdate_range("2018-01-02", days))                      # noqa: E731
    monkeypatch.setattr(C, "daily", lambda t, end: rate("2018-12-31"))
    with pytest.raises(ValueError, match="bill rate ends"):
        C.table(x=x)
    monkeypatch.setattr(C, "daily", lambda t, end: rate("2019-03-06"))
    assert np.allclose(C.table(x=x)["bill"], 0.024)
