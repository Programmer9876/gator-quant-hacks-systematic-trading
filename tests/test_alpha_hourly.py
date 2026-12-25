"""The hourly module on made-up prices whose truth is known, and the look-ahead checks on them (and on the real files where they are there)."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme import hourly_bars as B
from src.cme.alpha import hourly as H

SYM = ["YM", "RTY", "UB", "TN", "6C", "6E", "SI", "HO", "RB", "KE", "ZW", "DAX", "BRENT"]


@pytest.fixture(autouse=True)
def spreads(monkeypatch):
    monkeypatch.setattr(B, "half_spread", lambda c: c.tick / 2)


def moments(days):
    """All hours at which a price is made, in UTC, for trading days in New York."""
    out = []
    for d in days:
        out += [d + pd.Timedelta(hours=h - 24 if h >= 18 else h) for h in B.SLOTS]
    return pd.DatetimeIndex(out).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def made_up(n=320, seed=3, start="2016-01-04", bump=None):
    rng = np.random.default_rng(seed)
    t = moments(pd.bdate_range(start, periods=n))
    out = {}
    for k, s in enumerate(SYM):
        r = rng.normal(0, 0.002, len(t))
        if bump:
            bump(s, r)
        out[s] = pd.DataFrame({"price": 100 * np.exp(np.cumsum(r)), "contract": 1.0}, index=t)
    return out


def table(prices):
    return B._finish(B.grid(prices), [s for s in SYM if s not in ("DAX", "BRENT")])


def test_grid_keeps_new_york_hours_in_summer_and_winter():
    g = table(made_up())
    assert g["P"].shape == (320, len(B.SLOTS), len(SYM)) and np.isfinite(g["P"]).all()
    p = made_up()["YM"]["price"].to_numpy().reshape(320, -1)
    assert np.allclose(g["P"][:, :, 0], p)


def test_zone_reads_the_daily_break():
    days = pd.bdate_range("2017-06-01", "2017-06-30")
    begin = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24) if h != 17]).tz_localize("America/New_York")
    utc = begin.tz_convert("UTC").tz_localize(None).sort_values()
    five = (begin.tz_localize(None) + pd.Timedelta(hours=5)).sort_values()
    no23 = lambda t: t[(t.hour != 23) & (t < "2017-07-01")]
    assert not B.zone(no23(utc)).any() and B.zone(no23(five)).all()
    grain = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(9, 15)]).tz_localize("America/New_York")
    assert not B.zone(grain.tz_convert("UTC").tz_localize(None)).any() and B.zone(grain.tz_localize(None) + pd.Timedelta(hours=5)).all()
    winter = pd.date_range("2017-01-09", periods=100, freq="h")
    assert not B.zone(winter).any()                                             # both clocks are the same then


def test_zone_does_not_judge_by_a_lone_friday():
    """Until 2015 stock futures traded again from 16:30 to 17:15: bars at 20:00 and 21:00 UTC. November 1, 2013 was a Friday (no 18:00), the clocks changed two days later."""
    days = pd.bdate_range("2013-10-01", "2013-11-01")
    begin = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24) if h != 19 and not (d.weekday() == 4 and h > 17)]).tz_localize("America/New_York")
    utc = begin.tz_convert("UTC").tz_localize(None).sort_values()
    utc = utc[utc.hour != 23]
    assert not B.zone(utc[utc < "2013-11-01"]).any() and not B.zone(utc).any()
    thin = utc[(utc.hour != 22) | (utc.day % 4 == 0)]                            # a quiet market: only now and then a bar at 18:00
    assert not B.zone(thin).any()


def test_an_old_close_that_is_repeated_at_night_is_no_price():
    t = pd.to_datetime(["2014-06-12 21:00", "2014-06-12 22:00", "2014-06-12 23:00", "2014-06-13 01:00", "2014-06-13 02:00", "2014-06-13 03:00", "2014-06-13 04:00"])
    m = pd.DataFrame({"PRICE": [3.04, 3.05, 2.98, 2.98, 3.05, 2.98, 3.06]}, index=t)
    assert B.echoes(m).tolist() == [False, False, False, True, False, False, False]        # 03:00 is a new trade that happens to be at the old price
    assert not B.echoes(m.iloc[:2]).any()


def test_simulator_by_hand():
    g = table(made_up(120))
    d = H.Day(g)
    w = np.full(d.shape, np.nan)
    j, t, a, b = 0, 100, B.SLOTS.index(9), B.SLOTS.index(15)
    w[t, a, j], w[t, b, j] = 1.0, 0.0                                          # decided at 9 and 15, traded at 10 and 16
    P = g["P"][t, :, j]
    n = np.isfinite(g["unit"][t, g["trade"]]).sum()
    size = g["unit"][t, j]
    r = P[B.SLOTS.index(11):B.SLOTS.index(16) + 1] / P[B.SLOTS.index(10):B.SLOTS.index(16)] - 1
    raw = size * r.sum() / n
    cost = size * (g["cost"][t, B.SLOTS.index(10), j] + g["cost"][t, B.SLOTS.index(16), j]) / n
    w2 = w.copy()
    w2[:60, a, j], w2[:60, b, j] = 1.0, 0.0                                    # earlier trades, so that there is a volatility to size by
    x = B.simulate(w2, g)
    assert x["gross"].iloc[t] != 0 and np.isclose(x["cost"].iloc[t] / x["gross"].iloc[t], cost / raw)
    assert x["gross"].iloc[t + 1:].eq(0).all()
    with lab.stressed(cost=3.0):
        y = B.simulate(w2, g)
    assert np.isclose(y["cost"].iloc[t] / y["gross"].iloc[t], 3 * cost / raw)


def test_idle_days_do_not_blow_up_the_size():
    g = table(made_up(400))
    w = np.full(H.Day(g).shape, np.nan)
    w[200:, B.SLOTS.index(15), :3] = 1.0
    x = B.simulate(w, g)["net"]
    assert x.iloc[:200].eq(0).all() and 0.05 < x.iloc[245:].std() * 252**0.5 < 0.2


def test_roll_earns_nothing_and_costs_two_sides():
    p = made_up(150)
    x = p["YM"]
    k = 100 * len(B.SLOTS)
    x.iloc[k:, 0] *= 1.5                                                         # the new contract is 50% dearer
    x.iloc[k:, 1] = 2.0
    g = table(p)
    assert np.abs(g["r"][:, :, 0]).max() < 0.02 and g["roll"][:, :, 0].sum() == 1
    w = np.full(H.Day(g).shape, np.nan)
    w[:, 15, 0] = 1.0
    c = B.simulate(w, g)["cost"]
    assert c.iloc[100] > 10 * c.iloc[60:99].max()


def test_a_planted_effect_is_found_and_only_there():
    slots = len(B.SLOTS)

    def night(s, r):
        if s in ("YM", "RTY"):
            r.reshape(-1, slots)[:, :B.SLOTS.index(10) + 1] += 0.0004           # stocks rise between 17 and 10
    r = H.variants(table(made_up(420, bump=night)), "gross")                    # at a made-up price of 100 a tick of YM would cost 1%
    s = H.sharpe(r)
    assert s["night_stocks"] > 3 and s["night_stocks"] > s["fade_night"]
    assert H.sharpe(H.variants(table(made_up(420)), "gross"))["night_stocks"] < 2.5


def test_no_variant_sees_the_future():
    p = made_up(330)
    true = H.variants(table(p))
    cut = 250
    rng = np.random.default_rng(0)
    q = {s: d.copy() for s, d in p.items()}
    for d in q.values():
        d.iloc[cut * len(B.SLOTS):, 0] *= np.exp(rng.normal(0, 0.05, len(d) - cut * len(B.SLOTS)))
    junk = H.variants(table(q))
    assert np.allclose(true.iloc[:cut], junk.iloc[:cut], rtol=1e-9, atol=1e-14)
    lively = true.iloc[cut:].abs().sum() > 0
    assert (true.iloc[cut:] - junk.iloc[cut:]).abs().sum()[lively].gt(0).all()


def test_a_trade_never_uses_the_price_it_was_decided_on():
    """Junk from one moment on: positions held up to that moment, and so every profit up to it, stay as they were."""
    p = made_up(200)
    g = table(p)
    t, k = 150, B.SLOTS.index(10)
    for name, w in H.first_list(H.Day(g)).items():
        q = {s: d.copy() for s, d in p.items()}
        for d in q.values():
            d.iloc[t * len(B.SLOTS) + k + 1:, 0] *= 1.03                        # everything after 10:00 of day t
        v = H.first_list(H.Day(table(q)))[name]
        assert np.allclose(w[:t], v[:t], equal_nan=True) and np.allclose(w[t, :k + 1], v[t, :k + 1], equal_nan=True), name


def test_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f, end in ((H.run, "2019-01-02"), (H.run_yahoo, "2025-11-01"), (B.files, "2020-01-01"), (B.download, "2025-11-03")):
        with pytest.raises(PermissionError):
            f(end)


def test_a_day_that_is_not_over_is_not_downloaded(monkeypatch):
    """The file of an end date is never asked for again, so a bar that is still running would stay in it for good."""
    today = str(pd.Timestamp.now(tz="America/New_York").date())
    monkeypatch.setattr(B, "YAHOO_END", "2999-01-01")
    monkeypatch.setattr(B, "_yahoo_file", lambda *a: pytest.fail("it began to download"))
    with pytest.raises(ValueError, match="not over"):
        B.download(str(pd.Timestamp(today) + pd.Timedelta(days=1))[:10])


def test_real_files_do_not_see_the_future(monkeypatch):
    monkeypatch.undo()
    try:
        B.pst_dir()
    except FileNotFoundError:
        pytest.skip("the futures files are not here")
    assert lab.peek(H.run, cuts=("2016-06-30",)) == {"2016-06-30": []}
