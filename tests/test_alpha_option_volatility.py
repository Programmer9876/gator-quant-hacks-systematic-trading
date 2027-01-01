"""The volatility topic (src/cme/alpha/option_volatility.py) on made-up prices and option chains: no real data, no network. First the lists A to C, then D to H."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from src.cme import alpha_lab as lab, engine
from src.cme.alpha import option_volatility as ov

DAYS = pd.bdate_range("2010-01-04", periods=1500)


def fund(seed: int = 0, days=DAYS) -> pd.DataFrame:
    """Prices with calm and wild times that follow each other slowly."""
    rng = np.random.default_rng(seed)
    x = np.zeros(len(days))
    for t in range(1, len(x)):
        x[t] = 0.98 * x[t - 1] + rng.normal(0, 0.1)
    sd = 0.01 * np.exp(x)
    steps = rng.normal(0, 1, (len(days), 8)) * (sd / 8**0.5)[:, None]
    path = np.exp(np.cumsum(steps.ravel()).reshape(steps.shape))
    before = np.r_[1.0, path[:-1, -1]]
    d = pd.DataFrame({"open": before, "high": np.maximum(path.max(1), before), "low": np.minimum(path.min(1), before), "close": path[:, -1]}, days) * 100
    return d.assign(dividend=0.0, split=1.0, true=100 * sd * 252**0.5)


def test_forecasts_follow_volatility_and_not_the_future():
    d = fund()
    f = ov.forecasts(d, d["true"])
    late = f.dropna()
    assert len(late) > 500 and list(f) == [*ov.FORECASTS, "avg"]
    assert (late.corrwith(np.log(d["true"])) > 0.5).all() and (late.mean() / d["true"].loc[late.index].mean()).between(0.6, 1.6).all()
    z = d.copy()
    z.iloc[1200:] *= np.exp(np.random.default_rng(1).normal(0, 0.2, (300, 1)))
    pd.testing.assert_frame_equal(f.iloc[:1200], ov.forecasts(z, z["true"]).iloc[:1200])


def test_rolling_fit_finds_the_rule():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"x": rng.normal(size=1500)}, DAYS)
    y = 0.5 + 2 * X["x"]
    np.testing.assert_allclose(np.log(ov.rolling_fit(X, y, 10).dropna()), (0.5 + 2 * X["x"]).iloc[ov.WARM + 10:], atol=1e-9)


def test_hedge_takes_the_stocks_out():
    rng = np.random.default_rng(3)
    es = rng.normal(size=1500)
    chg = pd.DataFrame({"ES": es, "VX": -0.8 * es + 0.6 * rng.normal(size=1500)}, DAYS)
    w = ov.hedged({"chg": chg, "ok": chg * 0 + 1}, pd.Series(-10.0, DAYS)).dropna()
    assert w.index[0] == DAYS[252]                                             # the simulator holds the VIX future from its 253rd quote on: no hedge without it
    assert (w["VX"] == -10).all() and w["ES"].mean() == pytest.approx(-8, abs=0.5)
    pnl = (w * chg.loc[w.index]).sum(axis=1)
    assert abs(pnl.corr(chg["ES"])) < 0.1


def black(F, K, sd, put):
    d = np.log(F / K) / sd + sd / 2
    call = F * ndtr(d) - K * ndtr(d - sd)
    return np.where(put, call - F + K, call)


def made_chain(sym: str, d: pd.DataFrame, iv: float) -> dict:
    """Third Fridays, strikes from 70% to 130% of 100, quotes of 2 cents around Black and Scholes without interest."""
    fridays = pd.date_range(d.index[0], d.index[-1] + pd.Timedelta(days=200), freq="WOM-3FRI")
    rows, count = [], []
    for t, c in d["close"].items():
        for e in fridays[(fridays >= t) & (fridays <= t + pd.Timedelta(days=130))]:
            sd = iv * max((e - t).days / 365, 1e-6) ** 0.5
            K = np.round(c * 0.7 / 2) * 2 + np.arange(0, round(c * 0.6 / 2) + 1) * 2
            for put in (0, 1):
                v = black(c, K, sd, put)
                rows.append(np.column_stack([np.full(len(K), int(e.strftime("%Y%m%d"))), K * 1000, np.full(len(K), put), np.maximum(np.rint(v * 1e4) - 100, 0), np.rint(v * 1e4) + 100]))
        count.append(sum(map(len, rows)))
    q = np.vstack(rows).astype("<i4")
    from src.cme.option_data import DAY_COLUMNS
    days = pd.DataFrame(0.0, d.index, DAY_COLUMNS).assign(**{k: d[k] for k in ("open", "high", "low", "close")}, vix=100 * iv, vix3m=100 * iv)
    n = len(q)
    return {"sym": sym, "days": days, "first": np.array([0, *count], "<i8"), "expiry": q[:, 0], "strike": q[:, 1], "put": q[:, 2], "bid": q[:, 3], "ask": q[:, 4], "oi": np.ones(n, "<i4"), "volume": np.ones(n, "<i4")}


def test_last_day_of_an_option():
    days = pd.DatetimeIndex(["2008-03-20", "2014-04-17", "2014-08-15", "2015-03-20"])      # Good Friday, Good Friday, the Friday of a Saturday, a Friday
    assert list(ov.last_day(np.array([20080322, 20140419, 20140816, 20150320]))) == [(d - pd.Timestamp(1970, 1, 1)).days for d in days]


def test_implied_volatility_is_read_back():
    d = fund(4, DAYS[:60])
    iv = ov.implied(made_chain("SPY", d, 0.25)).dropna()
    assert len(iv) > 40 and np.allclose(iv, 25, atol=0.6)


@pytest.fixture
def made(tmp_path, monkeypatch):
    """All three funds move with about 16% a year; their options cost 40%, 20% and 30%."""
    if engine.binary(build=False) is None:
        pytest.skip("engine not built")
    from src.cme.option_data import save
    rng = np.random.default_rng(5)
    quotes = {}
    for k, (s, iv) in enumerate((("SPY", 0.40), ("QQQ", 0.20), ("IWM", 0.30))):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1500)))
        o = np.r_[100, c[:-1]]
        d = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c}, DAYS)
        quotes[s] = d.assign(dividend=0.0, split=1.0)
        save(made_chain(s, d.iloc[900:], iv), tmp_path / f"{s}_dev")
    x = pd.Series(20 + rng.normal(size=1500), DAYS)
    for s in ("^VIX", "^VXN", "^SKEW"):
        quotes[s] = pd.DataFrame({k: x for k in ("open", "high", "low", "close")}).assign(dividend=0.0, split=1.0)
    monkeypatch.setattr("src.cme.option_data.daily", lambda t: quotes[t])
    monkeypatch.setattr(lab, "_chain_stem", lambda s, end: tmp_path / f"{s}_dev")


def test_dear_options_are_sold_and_the_seller_earns(made):
    assert ov.have_chains("2018-12-31")
    r = pd.DataFrame(ov.with_options("2018-12-31"))
    assert len(r.columns) == 3 * 7 + 3 and {"spy_strip", "iwm_fwd", "rel_iwm_qqq"} <= set(r)
    s = r.mean() / r.std() * 252**0.5
    assert s[["spy_rich", "spy_strip", "spy_both"]].min() > 2                # 40% paid for 16%
    f = ov.fund_signals("SPY", "2018-12-31")
    assert f["gap30"].dropna().gt(50).all()


OLDER = pd.bdate_range("2004-01-05", periods=1800)


def quotes(vol, seed: int = 0) -> pd.DataFrame:
    """Made-up daily prices with the given volatility a day (a number or one per day)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1, len(OLDER)) * vol
    c = 100 * np.exp(np.cumsum(r))
    o = c * np.exp(-r / 2)
    hi, lo = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.3, len(OLDER))) * vol), np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.3, len(OLDER))) * vol)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "dividend": 0.0, "split": 1.0}, index=OLDER)


# ------------------------------------------------------------------------------------------------ option prices
def test_volatility_of_a_price_and_back():
    rng = np.random.default_rng(1)
    F, sd = np.full(500, 100.0), rng.uniform(0.02, 0.6, 500)
    K = 100 * np.exp(rng.normal(0, 1, 500) * sd)
    put, D = K < F, np.full(500, 0.99)
    assert np.allclose(ov._sd(D * black(F, K, sd, put), F, K, D, put), sd, atol=1e-6)
    one = np.ones(1)
    assert np.isnan(ov._sd(5 * one, 100 * one, 110 * one, one, np.array([True])))[0]          # cheaper than exercise: no volatility fits


@pytest.fixture
def flat_chain():
    """Thirty days of quotes from one smile: 20% at the forward, puts dearer, calls cheaper; expiries every 14 days."""
    days = pd.bdate_range("2016-03-01", periods=30)
    table = pd.DataFrame({"close": 100 + np.sin(np.arange(30)), "rate": 0.01}, index=days)
    rows = []
    for t, (day, S) in enumerate(zip(days, table["close"])):
        for e in pd.date_range("2016-03-04", "2016-08-19", freq="14D"):
            left = (e - day).days
            if left < 1:
                continue
            years = left / 365
            for K in np.arange(70, 131, 1.0):
                F, D = S * np.exp(0.01 * years), np.exp(-0.01 * years)
                vol = 0.20 - 0.10 * np.log(K / F) / (0.20 * np.sqrt(years)) * 0.2
                for put in (0, 1):
                    mid = float(D * black(F, K, max(vol, 0.05) * np.sqrt(years), put == 1))
                    rows.append((t, int(e.strftime("%Y%m%d")), int(K * 1000), put, int(max(mid - 0.005, 0) * 1e4), int((mid + 0.005) * 1e4), 100 + 100 * (put == 0), 10 + 20 * put))
    q = pd.DataFrame(rows, columns=["row", "expiry", "strike", "put", "bid", "ask", "oi", "volume"])
    first = np.searchsorted(q["row"], np.arange(31))
    return {"days": table, "first": first, **{k: q[k].to_numpy() for k in q.columns[1:]}}


def test_surface_finds_the_smile(flat_chain, monkeypatch):
    monkeypatch.setattr(ov.lab, "chain", lambda s, e: flat_chain)
    x = ov.surface("SPY")
    assert np.allclose(x[["iv30", "iv60", "iv90"]].to_numpy(), 20, atol=0.25)
    assert (x["p25"] > 20.8).all() and (x["c25"] < 19.2).all() and (x["p10"] > x["p25"]).all() and (x["c10"] < x["c25"]).all()
    assert x["term"].between(23, 37).all()
    assert (x["gamma"].between(0.25, 0.4)).all()                                # twice as many calls as puts are open: (2 - 1) / 3
    assert np.allclose(x["rush"], np.log(3), atol=0.01)


# ------------------------------------------------------------------------------------------------ forecasts
def test_learn_finds_the_weights_without_the_future():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(3000), rng.normal(0, 1, (3000, 2))])
    e = rng.normal(0, 0.2, 3000)
    y = X @ [1.0, 0.5, -0.3] + e
    b = ov.learn(X, y, ahead=21, least=500)
    assert np.isnan(b[519]).all() and np.isfinite(b[520]).all()                 # row 499 is known 21 rows later
    assert np.allclose(b[-1], [1.0 + e.var() / 2, 0.5, -0.3], atol=0.02)
    late = y.copy()
    late[2000:] = 1e6
    assert np.array_equal(ov.learn(X, late)[:2021], b[:2021], equal_nan=True) and not np.allclose(ov.learn(X, late)[2021], b[2021])


def test_forecasts_of_the_lists_d_to_h_follow_the_volatility_and_not_the_future(monkeypatch):
    vol = np.where((np.arange(len(OLDER)) // 150) % 2 == 0, 0.006, 0.018)
    d = quotes(vol)
    junk = d.copy()
    junk.iloc[1500:, :4] *= 1.7
    for f in (ov.har, ov.garch):
        out = []
        for q in (d, junk):
            monkeypatch.setattr(ov.lab, "yahoo", lambda t, e, q=q: q)
            out.append(f(ov.moves("X")))
        a, b = out
        a, b = a.loc[:OLDER[1499]], b.loc[:OLDER[1499]]
        assert np.allclose(a, b, equal_nan=True, rtol=1e-12)
        quiet, wild = a.iloc[1430:1490], a.iloc[1330:1345]                       # rows 1350 to 1499 are wild (0.018), those before are quiet
        assert quiet.mean() > 1.5 * wild.mean()


def test_fair_volatility_of_a_normal_world():
    """If the past months were normal and the forecast is right, options at the forecast volatility are fair, and dearer ones are called dear."""
    r = pd.Series(np.random.default_rng(5).normal(0, 0.01, 30000), index=pd.bdate_range("1900-01-01", periods=30000))
    level = 100 * 0.01 * 252**0.5
    s = pd.DataFrame({"p25": level, "iv30": level * 1.1, "c25": level, "term": 30.0}, index=r.index[-50:])
    f = ov.fair(pd.DataFrame({"r": r}), pd.Series(level, index=r.index), s)
    assert abs(f["p"].mean()) < 0.05 and abs(f["c"].mean()) < 0.05 and 0.05 < f["a"].mean() < 0.15


# ------------------------------------------------------------------------------------------------ dates
def test_calendars_reach_the_end_of_2026():
    d = ov.decisions()
    assert d.is_monotonic_increasing and d.is_unique and set(d.year.value_counts()) == {8} and (d.year.min(), d.year.max()) == (2008, 2026)
    assert (d.dayofweek < 5).all() and pd.Timestamp("2018-12-19") in d
    f = ov.third_friday(pd.DatetimeIndex(["2018-03-01", "2018-06-30", "2026-05-31"]))
    assert list(f.strftime("%Y%m%d")) == ["20180316", "20180615", "20260515"]


def test_conditions_made_of_dates():
    d = pd.DatetimeIndex([x for x in pd.bdate_range("2018-01-02", "2018-04-30") if str(x.date()) not in ("2018-01-15", "2018-02-19", "2018-03-30")])
    c = ov.calendar(d)
    on = lambda k: set(c.index[c[k] > 0].strftime("%m%d"))                      # noqa: E731
    assert {"0103", "0110", "0117"} <= on("break2")                             # Wednesdays: sold at Thursday's close, over the week-end
    assert "0327" in on("break2") and "0328" not in on("break2")                # Good Friday: the break begins a day earlier
    assert {"0328", "0327", "0111"} <= on("break1") and not {"0329", "0112", "0116"} & on("break1")
    assert on("fomc") == {"0129", "0319", "0430"}                               # decisions of 31 January, 21 March and 2 May: two sessions before
    assert on("opex") == {"0111", "0208", "0308", "0412"}                       # the week of the third Friday begins two sessions later
    early = d[d <= "2018-03-09"]
    assert ov.calendar(early).equals(c.loc[early])                              # the last days guess the next sessions


def test_expiry_of_the_vix_future():
    """The contract is counted from the marked rolls: March 2007 on the first day, one month more on the day after each mark."""
    d = pd.bdate_range("2006-12-01", "2008-04-30")
    roll = pd.DataFrame({"VX": 0.0}, index=d)
    roll.loc[["2006-12-20", "2007-01-22", "2007-02-20"], "VX"] = 1.0           # what happened before the first day does not count
    ends = {"2007-01-22": "2007-03-21", "2007-01-23": "2007-04-18", "2007-02-20": "2007-04-18", "2007-02-21": "2007-05-16"}     # the Wednesdays on which they expired
    roll.loc[pd.bdate_range("2007-03-01", "2007-11-30", freq="BMS"), "VX"] = 1.0
    ends["2008-01-15"] = "2008-02-19"                                           # nine months later; the options of March 2008 ended on a Thursday, before Good Friday
    left = ov.vx_left({"roll": roll})
    assert left.index[0] == pd.Timestamp("2007-01-03") and all(left[a] == (pd.Timestamp(b) - pd.Timestamp(a)).days for a, b in ends.items())


# ------------------------------------------------------------------------------------------------ risk, the second hedge, the pools
def test_scaling_knows_the_past_only():
    rng = np.random.default_rng(8)
    r = pd.Series(rng.normal(0, 0.004, 1800) * np.where(np.arange(1800) < 900, 1, 3), index=OLDER)
    r.iloc[600:700] = 0.0                                                         # out of the market: the risk estimate stands still
    a = ov.scaled(r)
    assert abs(a.iloc[200:600].std() * 252**0.5 - 0.10) < 0.02 and abs(a.iloc[1300:].std() * 252**0.5 - 0.10) < 0.02
    late = r.copy()
    late.iloc[1000:] *= 50
    b = ov.scaled(late)
    assert np.array_equal(a.iloc[:1000], b.iloc[:1000]) and np.allclose(b.iloc[1000:1002], 50 * a.iloc[1000:1002])     # known two days before
    assert np.allclose(ov.scaled(late, lag=2).iloc[1000:1003] / late.iloc[1000:1003], ov.scaled(r, lag=2).iloc[1000:1003] / r.iloc[1000:1003])


def test_second_hedge_removes_the_answer_of_the_volatility():
    rng = np.random.default_rng(9)
    fund = pd.Series(rng.normal(0, 0.01, 1800), index=OLDER)
    vega = pd.Series(-0.0012 * (1 + 0.3 * np.sin(np.arange(1800) / 20)), index=OLDER)        # share of the equity per volatility point
    own = pd.Series(rng.normal(0.0001, 0.0002, 1800), index=OLDER)
    r = own + vega.shift().fillna(0) * -100 * fund                                             # one point more volatility per 1% down
    h = ov.minvar(r, vega, fund, cost=0)
    assert np.allclose(h.iloc[:252], r.iloc[:252]) and abs(np.corrcoef(h.iloc[300:], fund.iloc[300:])[0, 1]) < 0.15 < abs(np.corrcoef(r.iloc[300:], fund.iloc[300:])[0, 1])
    assert np.allclose(h.iloc[600:], own.iloc[600:], atol=2e-4)
    assert ov.minvar(r, vega, fund, cost=1).sum() < h.sum()


def test_every_idea_becomes_a_column():
    rng = np.random.default_rng(10)
    ls = ov.lines()
    acc = {s: pd.DataFrame(rng.normal(0, 0.003, (600, len(ls))), index=OLDER[:600], columns=ls) for s in ov.FUNDS}
    acc["QQQ"] = acc["QQQ"].iloc[200:]                                             # a fund that starts later
    sig = {s: pd.DataFrame({"level": 20.0}, index=OLDER[:600]) for s in ov.FUNDS}
    futures = [*ov.VX, *ov.VX_CHECKS]
    vx = pd.DataFrame(rng.normal(0, 0.006, (600, len(futures))), index=OLDER[:600], columns=futures)
    d = ov.variants(acc, sig, vx=vx)
    assert set(d) == {*ov.WITH_OPTIONS, *ov.PAIRS, *futures, "everything", "second_all", "book"} and set(ov.CANDIDATES) <= set(d)
    assert d.notna().all().all() and (d["calls"].iloc[:40] == 0).all()            # no position before the risk is known
    a, b = ov.scaled(acc["SPY"][ov.CALLS]), ov.scaled(acc["IWM"][ov.CALLS])
    assert np.allclose(d["calls"].iloc[60:200], (a + b).iloc[60:200] / 2)          # two funds while the third does not exist
    assert np.allclose(d["book"], ov.scaled((d["calls"] + d["vx_gap_week"]) / 2))
    fewer = ov.variants({s: a.drop(index=OLDER[400], errors="ignore") for s, a in acc.items()}, sig, vx=vx)
    assert np.isclose(fewer["vx_gap"][OLDER[401]], vx["vx_gap"].iloc[400:402].sum())      # a day without option quotes: the future's profit counts on the next one
    lists = (ov.WITH_OPTIONS, ov.PAIRS, ov.VX, ov.VX_CHECKS)
    assert all(sign in "+0" and why for x in lists for sign, _, why in x.values())


def test_gap_of_the_vix_future(monkeypatch):
    """No gap while the future stands at the forward volatility; 10% above it the gap is log(1.1), whatever the curve and however it is measured."""
    d, left = OLDER[:60], 60.0
    curve = {"^VIX": 16.0, "^VIX3M": 18.0, "^VIX6M": 19.0, "^VVIX": 100.0}
    three = dict(zip((30, 93, 184), curve.values()))
    total = lambda t: sum(v**2 * k * np.prod([(t - o) / (k - o) for o in three if o != k]) for k, v in three.items())                                  # noqa: E731
    forward = np.sqrt((total(left + 30) - total(left)) / 30)
    assert 18.0 < forward < 20.5
    table = lambda x: pd.DataFrame({"VX": x, "ES": 1.0}, index=d)                                                                                      # noqa: E731
    swap = pd.DataFrame([(day, t, (20 + t / 40)**2 * t) for day in d for t in (25, 53, 60, 90, 180)], columns=["date", "left", "w"])
    monkeypatch.setattr(ov.lab, "prices", lambda e: {"price": table(forward * 1.1), "ok": table(1.0)})
    monkeypatch.setattr(ov.lab, "yahoo", lambda t, e: pd.DataFrame({"close": curve[t]}, index=d))
    monkeypatch.setattr(ov, "vx_left", lambda p: pd.Series(left, index=d))
    monkeypatch.setattr(ov, "swaps", lambda s, e: swap)
    g = ov.vx_gaps()
    own = np.log(forward * 1.1 / np.sqrt(((20 + 90 / 40)**2 * 90 - (20 + 60 / 40)**2 * 60) / 30))
    assert np.allclose(g["family"], np.log(1.1)) and np.allclose(g["fair"], np.log(1.1) + 30 / 365 / 2)
    assert np.allclose(g["exact"], own) and np.allclose(g["smooth"], own)
    monkeypatch.setattr(ov, "vx_left", lambda p: pd.Series(np.where(np.arange(60) < 30, left, left - 30), index=d))      # a roll without a mark: one month too early
    with pytest.warns(UserWarning, match=f"in 30 days on {d[30].date()}"):
        ov.vx_gaps()


def test_variance_swap_of_a_flat_smile(monkeypatch):
    """Made of options that all have a volatility of 25%, a variance swap costs 25% squared until every expiry."""
    days = pd.bdate_range("2016-03-01", periods=3)
    rows = []
    for t, day in enumerate(days):
        for e in ("20160415", "20160617", "20160916"):
            years = (pd.Timestamp(e) - day).days / 365
            K = np.arange(45, 160, 0.5)
            for put in (0, 1):
                mid = black(100.0, K, 0.25 * np.sqrt(years), put == 1)
                rows.append(pd.DataFrame({"row": t, "expiry": int(e), "strike": (K * 1000).astype(int), "put": put, "bid": np.maximum(mid * 1e4 - 5, 0).astype(int), "ask": (mid * 1e4 + 5).astype(int), "oi": 1, "volume": 1}))
    q = pd.concat(rows)
    c = {"days": pd.DataFrame({"close": 100.0, "rate": 0.0}, index=days), "first": np.searchsorted(q["row"], np.arange(4)), **{k: q[k].to_numpy() for k in q.columns[1:]}}
    monkeypatch.setattr(ov.lab, "chain", lambda s, e: c)
    w = ov.swaps()
    assert len(w) == 9 and np.allclose(np.sqrt(w["w"] / w["left"]), 25, atol=0.15)


def test_accounts_feel_cost_delay_and_junk(made):
    """The lists D to H go through the common simulator call: stressed() reaches the options and the second hedge, peek() reaches the quotes."""
    end, first = "2018-12-31", DAYS[900]
    sig = {s: pd.DataFrame({"level": 20.0, "half": np.arange(600) % 40 < 20}, index=DAYS[900:]) for s in ov.FUNDS}
    timed = f"{ov.CALLS} if=half>0"
    want = [ov.CALLS, ov.CALLS + ov.MINVAR, timed]

    def run(e=end):
        return pd.concat([a[want].set_axis([f"{s} {k}" for k in range(3)], axis=1) for s, a in ov.accounts(sig, e, want).items()], axis=1)
    normal = run()
    assert normal.index[0] >= first and normal.notna().any().all()
    with lab.stressed(cost=2):
        assert (run().sum() < normal.sum()).all()
    with lab.stressed(delay=1):
        assert not np.allclose(run()["SPY 2"], normal["SPY 2"])
    assert lab.peek(run, cuts=(str(DAYS[1200].date()),)) == {str(DAYS[1200].date()): []}


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        ov.run("2019-01-31")
