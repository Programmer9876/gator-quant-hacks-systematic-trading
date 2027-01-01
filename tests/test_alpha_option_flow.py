"""The option-flow module on made-up chains and prices whose truth is known. No real data, no network."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.cme import alpha_lab as lab, cross_data, engine, option_data as od, synthetic
from src.cme.alpha import option_flow as F
from src.cme.data import DEV_END, save_panel

DAYS = pd.bdate_range("2016-06-01", periods=420).drop("2017-07-04")
CUT = "2017-10-31"


def price(S, K, vol, T, put):
    d1 = np.log(S / K) / (vol * T**0.5) + vol * T**0.5 / 2
    call = S * norm.cdf(d1) - K * norm.cdf(d1 - vol * T**0.5)
    return call - (S - K) * put


def made_up(sym="SPY", days=DAYS, seed=1, vol=0.2, hole=50):
    """Monthly and weekly expiries, no interest, one volatility for all strikes; open interest and volume at random. Day `hole` has no quotes."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol / 252**0.5, len(days))))
    d = pd.DataFrame(20.0 + rng.normal(0, 1, (len(days), len(od.DAY_COLUMNS))), days, od.DAY_COLUMNS)
    d["close"], d["open"], d["high"], d["low"], d["dividend"], d["rate"] = close, close * np.exp(rng.normal(0, 0.003, len(days))), close * 1.02, close * 0.98, 0.0, 0.0
    d.index.name = "date"
    fridays = pd.date_range(days[0], days[-1] + pd.Timedelta(days=70), freq="W-FRI")
    parts = []
    for t, (day, S) in enumerate(zip(days, close)):
        left = np.array([(e - day).days for e in fridays])
        for e, n in zip(fridays, left):
            if t == hole or not (0 <= n <= 63) or (n > 14 and not 15 <= e.day <= 21):
                continue
            K = np.arange(np.ceil(S * 0.8 / 2) * 2, S * 1.2, 2.0)
            for put in (0, 1):
                v = price(S, K, vol, n / 365, put) if n else (K - S) * (2 * put - 1)
                v = np.maximum(v, 0)
                parts.append(pd.DataFrame({"row": t, "expiry": int(e.strftime("%Y%m%d")), "put": put, "strike": np.rint(K * 1000), "bid": np.floor(v * 10000), "ask": np.ceil(v * 10000) + 10,
                                           "oi": rng.integers(1, 5000, len(K)), "volume": rng.integers(0, 900, len(K))}))
    q = pd.concat(parts, ignore_index=True).astype("int32")
    first = np.r_[0, np.cumsum(np.bincount(q["row"], minlength=len(days)))].astype("<i8")
    return {"sym": sym, "days": d, "first": first, **{c: q[c].to_numpy("<i4") for c in ("expiry", "strike", "put", "bid", "ask", "oi", "volume")}}


@pytest.fixture(scope="module")
def c():
    return made_up()


def one(q, c, day, expiry, strike, put):
    x = q[(q["day"] == day) & (q["strike"] == strike) & (q["put"] == put) & (c["expiry"] == expiry)]
    assert len(x) == 1
    return x.iloc[0]


def test_greeks_against_the_formula(c):
    q = F.greeks(c)
    S = c["days"]["close"].iloc[10]
    expiry = 20160715
    K = round(S * 1.04 / 2) * 2
    T = (pd.Timestamp(str(expiry)) - DAYS[10]).days / 365
    for put in (0, 1):
        x = one(q, c, 10, expiry, K, put)
        assert x["vol"] == pytest.approx(0.2, rel=0.01)
        eps = 1e-3
        delta = lambda S=S, vol=0.2, T=T: (price(S + eps, K, vol, T, put) - price(S - eps, K, vol, T, put)) / (2 * eps)         # noqa: E731, B023
        assert x["delta"] == pytest.approx(delta(), abs=0.004)
        assert x["gamma"] == pytest.approx((delta(S=S + 0.01) - delta(S=S - 0.01)) / 0.02, rel=0.02)
        assert x["vanna"] == pytest.approx((delta(vol=0.201) - delta(vol=0.199)) / 0.002, rel=0.05)
        assert x["charm"] == pytest.approx((delta(T=T - 0.5 / 365) - delta(T=T + 0.5 / 365)), rel=0.05)                          # tomorrow less today


def test_open_interest_is_that_of_the_row_before(c):
    q = F.greeks(c)
    oi = pd.DataFrame({"day": q["day"], "e": c["expiry"], "p": c["put"], "k": c["strike"], "oi": c["oi"]}).set_index(["day", "e", "p", "k"])["oi"]
    assert q.loc[q["day"] == 0, "oi1"].isna().all() and q.loc[q["day"] == 1, "oi2"].isna().all()
    for day, before, more in ((20, 19, 18), (51, 49, 48)):                         # day 50 has no chain: the row before it counts
        rows = np.flatnonzero(q["day"] == day)[::7]
        for i in rows:
            name = (c["expiry"][i], c["put"][i], c["strike"][i])
            np.testing.assert_equal([q["oi1"].iloc[i], q["oi2"].iloc[i]], [oi.get((before, *name), np.nan), oi.get((more, *name), np.nan)])


def test_an_option_without_a_quote_for_a_day_was_not_opened_anew(c):
    """Cleaning leaves out single quotes (2018-03-28: hundreds). The day after, all their contracts must not count as opened."""
    keep = np.ones(len(c["oi"]), bool)
    keep[c["first"][200]:c["first"][201]] = np.arange(c["first"][201] - c["first"][200]) % 2 == 0
    z = dict(c, first=np.r_[0, np.cumsum(keep)][c["first"]], **{k: c[k][keep] for k in ("expiry", "strike", "put", "bid", "ask", "volume")})
    z["oi"] = np.full(keep.sum(), 1000, "<i4")
    assert F.gauges(z)["new_delta"].iloc[199:205].abs().max() < 1e-12


def test_options_whose_strikes_were_lowered_were_not_opened_anew(c):
    """QQQ on 2014-02-27: all strikes fell by 0.37, and for two days no option had any open interest the day before."""
    z = dict(c, oi=np.full(len(c["oi"]), 1000, "<i4"), strike=c["strike"] - np.where(np.arange(len(c["oi"])) >= c["first"][200], 370, 0).astype("<i4"))
    z["days"] = c["days"].assign(strike_cut=np.where(np.arange(len(DAYS)) == 200, 0.37, 0.0))
    q, old = F.greeks(z), F.greeks(dict(c, oi=z["oi"]))
    assert q["oi1"].equals(old["oi1"]) and q["oi2"].equals(old["oi2"])


def test_an_option_dated_on_good_friday_ends_on_thursday():
    days = pd.bdate_range("2014-03-03", "2014-04-30").drop("2014-04-18")
    z = made_up(days=days, hole=-1)
    q = F.greeks(z)
    for expiry, last in ((20140418, "2014-04-17"), (20140411, "2014-04-11")):
        assert q.loc[(z["expiry"] == expiry) & (q["day"] == days.get_loc(last)), "left"].unique() == [0]


def test_a_change_of_todays_open_interest_changes_nothing_today(c):
    g, z = F.gauges(c), dict(c)
    a, b = c["first"][200], c["first"][201]
    z["oi"] = c["oi"].copy()
    z["oi"][a:b] *= 3
    z["oi"][a] += 100_000
    h = F.gauges(z)
    pd.testing.assert_frame_equal(g.iloc[:201], h.iloc[:201])
    assert not np.allclose(g.iloc[201].dropna(), h.iloc[201].dropna())


def test_signs_of_the_dealers_position(c):
    calls, puts = dict(c), dict(c)
    calls["oi"], puts["oi"] = np.where(c["put"] == 0, c["oi"], 0), np.where(c["put"] == 1, c["oi"], 0)
    a, b = F.gauges(calls).iloc[60:], F.gauges(puts).iloc[60:]
    assert np.allclose(a["gamma"], 1) and np.allclose(b["gamma"], -1)              # they own the calls and are short the puts
    far = dict(c)
    K, S = c["strike"] / 1000, np.repeat(c["days"]["close"].to_numpy(), np.diff(c["first"]))
    far["oi"] = np.where((c["put"] == 1) & (K < S * 0.96) | (c["put"] == 0) & (K > S * 1.04), 1000, 0)
    g = F.gauges(far).iloc[60:]
    assert (g["charm"].dropna() > 0).mean() > 0.95 and (g["vanna"] > 0).all()       # options far away decay: dealers buy; volatility falls: dealers buy


def test_wall_is_the_strike_with_the_largest_open_interest(c):
    z = dict(c)
    day = int(np.flatnonzero(DAYS == pd.Timestamp("2017-03-16"))[0])
    S = c["days"]["close"].iloc[day]
    K = np.round(S * 1.02 / 2) * 2
    z["oi"] = c["oi"].copy()
    z["oi"][c["first"][day - 1]:c["first"][day]] = np.where((c["strike"] == K * 1000) & (c["expiry"] == 20170317), 10**6, 1)[c["first"][day - 1]:c["first"][day]]
    g = F.gauges(z)
    assert g["wall"].iloc[day] == pytest.approx(K / S - 1) and g["wall_share"].iloc[day] > 0.99
    monday = int(np.flatnonzero(DAYS == pd.Timestamp("2017-03-20"))[0])
    assert g["wall"].iloc[monday - 1:monday + 1].isna().any() and np.isnan(g["wall"].iloc[50])       # the expiry day itself no longer pulls; no chain, no wall


def test_third_fridays():
    f = F.third_fridays(pd.DatetimeIndex(["2008-01-02", "2014-12-31"]))
    assert pd.Timestamp("2008-03-20") in f and pd.Timestamp("2014-04-17") in f       # Good Friday: the Thursday before it
    assert pd.Timestamp("2012-06-15") in f and len(f) == 8 * 12


def test_vix_settlements():
    f = F.vix_settlements(pd.DatetimeIndex(["2016-01-04", "2018-12-31"]))
    for d in ("2017-06-21", "2018-01-17", "2018-02-14", "2018-11-21", "2018-12-19"):
        assert pd.Timestamp(d) in f


def test_steady_and_score():
    x = pd.Series([0.0, 0.05, 0.2, 0.25, 0.35, np.nan, 0.02])
    assert list(F.steady(x)) == [0, 0, 0.2, 0.2, 0.35, 0, 0]
    y = pd.Series(np.random.default_rng(0).normal(size=600))
    late = y.copy()
    late[400:] = 99.0
    assert F.score(y).abs().max() <= 1 and F.score(y)[:400].equals(F.score(late)[:400])


@pytest.fixture
def market(monkeypatch, tmp_path, c):
    """Everything run() reads, made up: three chains, Yahoo prices, a panel with ES and VX."""
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    chain = {"SPY": c, "QQQ": made_up("QQQ", seed=2), "IWM": made_up("IWM", seed=3)}
    quotes = {s: x["days"][["open", "high", "low", "close", "dividend"]].assign(split=1.0) for s, x in chain.items()}
    rng = np.random.default_rng(9)
    for t in ("^VIX", "^SKEW", "^VVIX", "^IRX", "VIXY", "IEF", "^PUT"):
        p = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS))))
        quotes[t] = pd.DataFrame({"open": p * 1.001, "high": p * 1.01, "low": p * 0.99, "close": p, "dividend": 0.0, "split": 1.0}, DAYS)
    quotes["^IRX"][["open", "high", "low", "close"]] = 1.0
    monkeypatch.setattr("src.cme.option_data.daily", lambda t: quotes[t].copy())
    for s, x in chain.items():
        od.save(x, tmp_path / s)
    monkeypatch.setattr(lab, "_chain_stem", lambda sym, end: lab.guard(end) or tmp_path / sym)
    p = synthetic.make_panel(len(DAYS), 1, 2, missing=0.0, start=str(DAYS[0].date()))
    p["dates"], p["sym"] = DAYS, ["ES", "VX"]
    save_panel(p, tmp_path / "panel")
    monkeypatch.setattr(lab, "_stem", lambda end: lab.guard(end) or tmp_path / "panel")
    return quotes


def test_session_by_hand(market):
    w = pd.DataFrame({"SPY": 0.0}, DAYS)
    w.iloc[10] = -0.5
    q = market["SPY"]
    side = max(0.01 / q["close"].iloc[11], 0.0002)
    day = F.session(w)
    assert day.iloc[11] == pytest.approx(-0.5 * (q["close"].iloc[11] / q["open"].iloc[11] - 1) - side) and day.drop(DAYS[11]).eq(0).all()
    night = F.session(w.abs(), part="night")
    assert night.iloc[12] == pytest.approx(0.5 * (q["open"].iloc[12] / q["close"].iloc[11] - 1) - max(0.01 / q["close"].iloc[12], 0.0002)) and night.drop(DAYS[12]).eq(0).all()
    with lab.stressed(cost=2, delay=1):
        assert F.session(w).ne(0).to_numpy().nonzero()[0].tolist() == [12]


@pytest.mark.skipif(engine.binary() is None, reason="the C++ engine is not built")
def test_run_works_and_knows_nothing_of_tomorrow(market):
    r = F.run()
    names = [w.split()[0] for w in F.__doc__.split("FIRST LIST")[1].splitlines() if w.startswith("  ") and w[2] != " "]
    listed = {n.strip(",") for n in names} | {"charm_day"}
    assert set(r) == listed                                                          # what is tested is what was written down
    assert r.notna().any().all() and (r.abs().sum() > 0).sum() >= len(r.columns) - 3, r.abs().sum()
    bad = F.lab.peek(F.run, cuts=(CUT,))
    assert [n for n in bad[CUT] if "did not reach" not in n] == []
    with lab.stressed(cost=2):
        dear = F.run()
    assert (dear.sum() <= r.sum() + 1e-9).mean() > 0.8


@pytest.mark.skipif(engine.binary() is None, reason="the C++ engine is not built")
def test_attack_puts_every_number_in_its_own_row(market, monkeypatch):
    monkeypatch.setattr(lab, "peek", lambda run: {"2017-01-02": ["charm"]})
    a, r = F.attack(F.run, F.small_base()), F.run()
    assert set(a.index) == set(r) and F._kept is None and list(a.index[a["peeks"] == "2017-01-02"]) == ["charm"]
    x = r["charm"][r["charm"].fillna(0).ne(0).cumsum() > 0]
    assert a.loc["charm", "sharpe"] == pytest.approx(x.mean() / x.std() * 252**0.5)
    best = x.groupby(x.index.year).sum().idxmax()
    y = x[x.index.year != best]
    assert a.loc["charm", "no_best_year"] == pytest.approx(y.mean() / y.std() * 252**0.5)


def test_signs_of_the_signals():
    """The last day is unusual in one gauge at a time: which way does each variant point?"""
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2010-01-04", periods=400)
    names = ["gamma", "vanna", "charm", "put_volume", "put_open", "crash_oi", "new_delta", "short_share", "expired", "vol", "skew", "wall", "wall_share"]
    g = pd.DataFrame(1 + 0.01 * rng.normal(size=(400, len(names))), days, names)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), days)
    close.iloc[-1] = close.iloc[-2] * 1.02                                          # a rise on the last day
    for gauge, name, want in (("gamma", "gamma_low", -1), ("gamma", "gamma_turn", -1), ("vol", "vanna_calm", 1), ("charm", "charm", 1), ("put_volume", "put_volume", 1), ("put_open", "put_open", 1),
                              ("crash_oi", "crash_puts", -1), ("new_delta", "new_delta", 1), ("skew", "skew_up", -1), ("wall_share", "wall", 1)):
        z = g.copy()
        z.iloc[-20:, z.columns.get_loc(gauge)] += np.linspace(0.01, 0.5, 20)
        assert np.sign(F.positions(z, close)[name].iloc[-1]) == want, name


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (F.run, F.calendar, F.chains):
        with pytest.raises(PermissionError):
            f("2019-06-28")
