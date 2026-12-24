"""The volatility topic (src/cme/alpha/option_volatility.py) on made-up prices and option chains: no real data, no network."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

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
    assert (w["VX"] == -10).all() and w["ES"].mean() == pytest.approx(-8, abs=0.5)
    pnl = (w * chg.loc[w.index]).sum(axis=1)
    assert abs(pnl.corr(chg["ES"])) < 0.1


def bs(F, K, sd, put):
    d1 = np.log(F / K) / sd + sd / 2
    call = F * norm.cdf(d1) - K * norm.cdf(d1 - sd)
    return call - (F - K) * put


def made_chain(sym: str, d: pd.DataFrame, iv: float) -> dict:
    """Third Fridays, strikes from 70% to 130% of 100, quotes of 2 cents around Black and Scholes without interest."""
    fridays = pd.date_range(d.index[0], d.index[-1] + pd.Timedelta(days=200), freq="WOM-3FRI")
    rows, count = [], []
    for t, c in d["close"].items():
        for e in fridays[(fridays >= t) & (fridays <= t + pd.Timedelta(days=130))]:
            sd = iv * max((e - t).days / 365, 1e-6) ** 0.5
            K = np.round(c * 0.7 / 2) * 2 + np.arange(0, round(c * 0.6 / 2) + 1) * 2
            for put in (0, 1):
                v = bs(c, K, sd, put)
                rows.append(np.column_stack([np.full(len(K), int(e.strftime("%Y%m%d"))), K * 1000, np.full(len(K), put), np.maximum(np.rint(v * 1e4) - 100, 0), np.rint(v * 1e4) + 100]))
        count.append(sum(map(len, rows)))
    q = np.vstack(rows).astype("<i4")
    from src.cme.option_data import DAY_COLUMNS
    days = pd.DataFrame(0.0, d.index, DAY_COLUMNS).assign(**{k: d[k] for k in ("open", "high", "low", "close")}, vix=100 * iv, vix3m=100 * iv)
    n = len(q)
    return {"sym": sym, "days": days, "first": np.array([0, *count], "<i8"), "expiry": q[:, 0], "strike": q[:, 1], "put": q[:, 2], "bid": q[:, 3], "ask": q[:, 4], "oi": np.ones(n, "<i4"), "volume": np.ones(n, "<i4")}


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


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        ov.run("2019-01-31")
