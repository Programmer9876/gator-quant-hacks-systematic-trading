"""Option income (src/cme/alpha/option_income.py) on made-up markets: option chains whose premium we know, and a PutWrite index made by hand."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.cme import alpha_lab as lab
from src.cme import option_data as od
from src.cme.alpha import option_income as oi

DAYS = pd.bdate_range("2003-01-02", "2010-06-30", name="date")
START = "2008-01-02"
VOL = 0.18


def black(F, K, s, D, put):
    a = np.log(F / K) / s + s / 2
    return D * np.where(put, K * norm.cdf(s - a) - F * norm.cdf(-a), F * norm.cdf(a) - K * norm.cdf(a - s))


def fund(seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed).normal(0, VOL / 252**0.5, len(DAYS))
    close = 100 * np.exp(np.cumsum(r - r.mean()))
    return pd.DataFrame({"open": close, "high": close * 1.007, "low": close * 0.993, "close": close, "dividend": 0.0, "split": 1.0}, index=DAYS)


def make_chain(sym: str, d: pd.DataFrame, implied: float) -> dict:
    """Fridays as expiries up to 70 days away, one implied volatility for all strikes, a narrow bid-ask gap."""
    d = d.loc[START:]
    first, parts = [0], []
    for day, S in d["close"].items():
        fri = pd.date_range(day + pd.Timedelta(days=1), day + pd.Timedelta(days=70), freq="W-FRI")
        K = np.arange(np.ceil(S * 0.8), S * 1.2)
        e, p, k = (x.ravel() for x in np.meshgrid(np.arange(len(fri)), [0, 1], K, indexing="ij"))
        years = np.asarray((fri - day).days)[e] / 365
        mid = black(S, k, implied * np.sqrt(years), 1.0, p == 1)
        q = pd.DataFrame({"expiry": fri.strftime("%Y%m%d").astype(int).to_numpy()[e], "strike": np.rint(k * 1000), "put": p,
                          "bid": np.floor(np.maximum(mid - 0.01, 0) * 100) * 100, "ask": np.ceil((mid + 0.01) * 100) * 100, "oi": 100, "volume": 10})
        parts.append(q)
        first.append(first[-1] + len(q))
    q = pd.concat(parts)
    days = d[["open", "high", "low", "close", "dividend"]].assign(rate=0.0, **{k: 100 * implied for k in od.INDEXES if k != "rate"})
    return {"sym": sym, "days": days[od.DAY_COLUMNS], "first": np.array(first), **{c: q[c].to_numpy("<i4") for c in ("expiry", "strike", "put", "bid", "ask", "oi", "volume")}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """SPY's options are dear (24% for a fund that moves 18%), QQQ's fair, IWM's cheap (14%)."""
    folder, mp = tmp_path_factory.mktemp("cme"), pytest.MonkeyPatch()
    mp.setattr(od, "CME_DATA", folder)
    quotes = {s: fund(i) for i, s in enumerate(oi.SYMS)}
    flat = quotes["SPY"].assign(open=20.0, high=20.0, low=20.0, close=20.0)
    quotes |= {"^VIX": flat, "^VXN": flat, "^IRX": flat * 0 + 1e-9}
    mp.setattr(od, "daily", lambda t, refresh=False: quotes[t].copy())
    for s, iv in zip(oi.SYMS, (0.24, 0.18, 0.14)):
        od.save(make_chain(s, quotes[s], iv), od.stem(s))
    yield quotes
    mp.undo()


@pytest.fixture(scope="module")
def parts(world):
    return {s: oi.fund_part(s, oi.DEV_END) for s in oi.SYMS}


# ------------------------------------------------------------------------------------------------ building blocks
def test_expiry_days():
    days = pd.bdate_range("2008-01-02", "2008-04-30").drop(pd.Timestamp("2008-03-21"))         # Good Friday
    assert [str(d.date()) for d in days[oi.expiries(days)]] == ["2008-01-18", "2008-02-15", "2008-03-20", "2008-04-18"]
    nxt = oi._next_expiry(pd.DatetimeIndex(["2008-01-17", "2008-01-18", "2008-12-22"]))
    assert [str(d.date()) for d in nxt] == ["2008-01-18", "2008-02-15", "2009-01-16"]


def test_forecast_finds_the_level_and_never_looks_ahead():
    d = fund(3)
    f = oi.forecast(d)
    assert abs(f.iloc[1000:].mean() - 100 * VOL) < 1.5
    z = d.copy()
    z.iloc[1500:, :4] *= 3
    z.iloc[1500:, 3] *= np.linspace(1, 2, len(z) - 1500)
    pd.testing.assert_series_equal(oi.forecast(z).iloc[:1500], f.iloc[:1500])


def test_choice_by_expected_value():
    moves = np.random.default_rng(0).normal(0, 1, 20000)
    K = np.arange(80.0, 121.0)
    def side(iv, put):                                                                     # noqa: E306
        mid = black(100.0, K, iv * (30 / 365) ** 0.5, 1.0, put)
        return pd.DataFrame({"strike": K, "bid": np.maximum(mid - 0.02, 0), "ask": mid + 0.02})
    for put in (True, False):
        assert oi.choose(side(0.15, put), 100.0, 1.0, 30 / 365, 0.20, moves, put) == (0, 0.0)            # too cheap: sell nothing
        want, score = oi.choose(side(0.25, put), 100.0, 1.0, 30 / 365, 0.20, moves, put)
        assert want in oi.DELTAS and score > 0
    only = side(0.15, True)
    only.loc[(K >= 95) & (K <= 98), ["bid", "ask"]] += 1.0                                   # only strikes of about 20 to 40 delta are dear
    assert oi.choose(only, 100.0, 1.0, 30 / 365, 0.20, moves, True)[0] in (20, 30)


def test_implied_volatility_at_the_money(world):
    for s, iv in zip(oi.SYMS, (24, 18, 14)):
        x = oi._own_iv(lab.chain(s))
        assert abs(x.median() - iv) < 0.3 and (x - iv).abs().max() < 1.5


# ------------------------------------------------------------------------------------------------ part 2 in a world that we know
def test_dear_options_pay_and_fair_ones_do_not(parts):
    year = {s: p[0].mean() * 252 for s, p in parts.items()}
    assert year["SPY"]["roll_hold"] > 0.04 > abs(year["QQQ"]["roll_hold"]) and year["IWM"]["roll_hold"] < 0
    assert year["SPY"]["ev_puth"] > 0.01
    for name in ("ev_put", "ev_puth", "edge_2"):                                              # nothing is sold where nothing is to be gained
        assert (parts["IWM"][0][name] != 0).mean() < 0.05, name
    assert set(oi.PLAIN) <= set(parts["SPY"][0])


def test_a_monthly_choice_opens_at_most_one_position(world):
    x = oi.signals("SPY", oi.DEV_END)
    at = oi.expiries(x.index)
    chosen = x["pick_p"].dropna()
    assert len(chosen) > 80 and chosen.groupby(np.searchsorted(at, x.index.get_indexer(chosen.index), side="right")).nunique().max() == 1
    r = lab.options(" ; ".join(f"{k}: {v}" for k, v in oi.MONTHLY.items() if k.startswith("put") and "h" not in k), "SPY", extra=x)
    assert ((r != 0).sum(axis=1) <= 1).mean() > 0.99


def test_dear_against_cheap(world, parts):
    r = oi.chain_part(oi.DEV_END)
    assert r["all_dear_cheap"].mean() * 252 > 0.05
    assert r["all_roll_hold"].iloc[300] == pytest.approx(np.mean([parts[s][0]["roll_hold"].iloc[300] for s in oi.SYMS]))
    assert {f"{p}_{n}" for p in ("spy", "qqq", "iwm", "all") for n in parts["SPY"][0]} | {"all_dear_cheap"} == set(r)


def test_size_of_the_month_earns_from_the_day_after_the_trade():
    x = pd.Series(np.nan, DAYS[:12])
    x.iloc[3:6] = 0.5                                                                      # chosen at the close of day 3, traded on day 4
    assert list(oi.spread(x)[:7]) == [0, 0, 0, 0, 0, 0.5, 0.5]
    with lab.stressed(delay=1):
        assert list(oi.spread(x)[:7]) == [0, 0, 0, 0, 0, 0, 0.5]


def test_chain_part_does_not_know_the_future(world, parts, monkeypatch, tmp_path):
    """lab.peek() spoils our signals, but the engine still reads the true quotes. So here another future is written into the files themselves."""
    cut = pd.Timestamp("2009-10-30")
    other = fund(77)["close"]
    d = world["SPY"].copy()
    late = d.index > cut
    swap = (other / other[cut] * d["close"][cut])[late]
    for k, f in (("open", 1), ("high", 1.02), ("low", 0.98), ("close", 1)):
        d.loc[late, k] = swap * f
    quotes = world | {"SPY": d}
    monkeypatch.setattr(od, "daily", lambda t, refresh=False: quotes[t].copy())
    monkeypatch.setattr(od, "CME_DATA", tmp_path)
    od.save(make_chain("SPY", d, 0.24), od.stem("SPY"))
    a, b = parts["SPY"][0], oi.fund_part("SPY", oi.DEV_END)[0]
    assert np.allclose(a.loc[:cut], b.loc[:cut], rtol=1e-9, atol=1e-13)
    traded = [k for k in a if a[k].loc[cut:].abs().sum() > 0]
    assert len(traded) > 12 and not any(np.allclose(a[k].loc[cut:], b[k].loc[cut:]) for k in traded)


# ------------------------------------------------------------------------------------------------ part 1
@pytest.fixture
def index(monkeypatch):
    """A PutWrite index made by the rules from a known volatility (dear: 24% against 18%), so its hedged part must earn the difference."""
    d = fund(11)
    S, at, day = d["close"], oi.expiries(DAYS), pd.Series(DAYS)
    until = oi._next_expiry(DAYS)
    level, value, K, cash = 100.0, np.full(len(DAYS), 100.0), None, 0.0
    for t in range(len(DAYS)):
        if K is not None:
            years = (last - DAYS[t]).days / 365
            worth = max(K - S.iloc[t], 0) if years <= 0 else float(black(S.iloc[t], K, 0.24 * years**0.5, 1.0, True))
            level = units * (cash - worth)
        value[t] = level
        if t in at:
            K, last = np.floor(S.iloc[t] / 5) * 5, until[t]
            got = float(black(S.iloc[t], K, 0.24 * ((last - DAYS[t]).days / 365) ** 0.5, 1.0, True))
            cash = K + got
            units = level / K
    flat = lambda v: d.assign(open=v, high=v, low=v, close=v)                               # noqa: E731
    q = {"^PUT": d.assign(close=value), "^GSPC": d, "^SP500TR": d, "^VIX": flat(24.0), "^VIX3M": flat(25.0), "^VXTH": d, "^IRX": flat(0.0)}
    monkeypatch.setattr(od, "daily", lambda t: q[t].copy())
    assert len(day) == len(value)
    return q


def test_the_hedge_leaves_the_price_of_insurance(index):
    r = oi.index_part()
    stock = index["^GSPC"]["close"].pct_change().fillna(0)
    put = index["^PUT"]["close"].pct_change().fillna(0)
    assert put.corr(stock) > 0.7 and abs(r["ix_hedged"].corr(stock)) < 0.15
    assert r["ix_hedged"].mean() * 252 > 0.03 and r["ix_hedged"].std() < 0.4 * put.std()
    assert np.allclose(r["ix_calm"], r["ix_hedged"]) or (r["ix_calm"] != 0).mean() > 0.9        # always calm here
    with lab.stressed(cost=2):
        assert oi.index_part()["ix_hedged"].mean() < r["ix_hedged"].mean()


def test_index_part_does_not_know_the_future(index):
    assert lab.peek(oi.index_part, ["2007-06-29"])["2007-06-29"] == []


def test_the_false_close_is_repaired(monkeypatch):
    days = pd.DatetimeIndex(["2015-08-20", "2015-08-21", "2015-08-24"])
    monkeypatch.setattr(od, "daily", lambda t: pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": [1502.53, 1563.709961, 1424.09], "dividend": 0.0, "split": 1.0}, index=days))
    assert list(oi.put_index()) == [1502.53, 1463.71, 1424.09]
    whole = od.daily("^PUT")
    monkeypatch.setattr(od, "daily", lambda t: whole.drop(days[1]))                        # the real loader leaves the day out: a sale took place on it
    assert list(oi.put_index()) == [1502.53, 1463.71, 1424.09] and list(oi.put_index().index) == list(days)


def test_months_after_a_loss_are_chosen_in_a_delay_test_too(index):
    """With one more day of delay these two rules were out of the market for good."""
    for delay in (0, 1, 2):
        with lab.stressed(delay=delay):
            r = oi.index_part()[["ix_hedged", "ix2_loss", "ix2_gain"]]
        both = r["ix2_loss"] + r["ix2_gain"]
        begun = both.ne(0).cumsum() > 0
        assert begun.mean() > 0.9 and np.allclose(both[begun].iloc[2 + delay:], r["ix_hedged"][begun].iloc[2 + delay:], atol=5e-4)      # but for the shares traded at a change
        assert min(r["ix2_loss"].ne(0).mean(), r["ix2_gain"].ne(0).mean()) > 0.02


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (oi.run, oi.run_index, oi.index_part, oi.covered_fund, oi.stand_in):
        with pytest.raises(PermissionError):
            f("2019-01-31")
