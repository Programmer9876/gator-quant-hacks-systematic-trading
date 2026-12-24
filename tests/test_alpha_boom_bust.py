"""boom_bust.py on made-up data: clocks, timing, neutrality, and no look into the future."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import boom_bust as B


def days(n):
    return pd.bdate_range("1995-01-02", periods=n)


def made_up(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    names = [*B.CLASS, "VX", "_VIX"]
    d = days(n)
    common = rng.normal(size=(n, 1))
    z = pd.DataFrame(0.5 * common + rng.normal(size=(n, len(names))), d, names)
    line = z.cumsum()
    vix = 20 * np.exp(0.02 * z["_VIX"].ewm(span=40).mean().cumsum().sub(0) / 5)
    price = (1000 + line).assign(_VIX=vix)
    sd = pd.DataFrame(np.tile(1.0 + 0.3 * np.sin(np.arange(n) / 90)[:, None], (1, len(names))), d, names)
    return {"price": price, "chg": z, "ok": z * 0 + 1, "sd": sd, "z": z, "line": line, "roll": pd.DataFrame(rng.normal(size=z.shape), d, names).rolling(20, min_periods=1).mean()}


def cut(b, t):
    return {k: v.iloc[:t] for k, v in b.items()}


def test_hold_counts_restarts_and_stops():
    s = pd.DataFrame({"a": [0, 1, 0, 0, 0, 1, 1, 0]}, dtype=bool)
    e = pd.DataFrame({"a": [0, 0, 0, 0, 0, 0, 0, 1]}, dtype=bool)
    assert B.hold(s, e, 2)["a"].tolist() == [0, 1, 1, 0, 0, 1, 1, 0]


def test_panic_is_over_once_and_only_after_a_peak_above_30():
    calm = pd.Series([15.0] * 30 + [28.0] * 5 + [15.0] * 30)
    storm = pd.Series([15.0] * 30 + [45.0] * 5 + [31.0, 29.0, 28.0] + [27.0] * 10)
    assert not B.panic_over(calm).any()
    assert np.flatnonzero(B.panic_over(storm)).tolist() == [36]              # 29 is the first close below two thirds of 45


def test_drawdown_sizes():
    r = pd.Series([0.01, -0.05, -0.05, 0.03, 0.04, 0.05, 0.0])
    assert B.dd_half(r, 0.08, 0.04).tolist() == [1, 1, 0.5, 0.5, 1, 1, 1]
    assert np.isclose(B.dd_slope(r).iloc[2], 1 - 0.75 * 0.10 / 0.15)
    assert B.dd_slope(pd.Series([-0.5])).iloc[0] == 0.25


def test_overlay_trades_one_day_after_the_decision():
    r = pd.Series(0.01, days(6))
    size = pd.Series([1, 1, 0.5, 0.5, 0.5, 0.5], r.index)                  # decided on day 2, traded at the close of day 3, earns from day 4
    got = B.overlay(r, size)
    assert np.allclose(got, [0.01, 0.01, 0.01, 0.01 - 0.5 * B.SIZE_COST, 0.005, 0.005])
    with lab.stressed(cost=2, delay=1):
        assert np.allclose(B.overlay(r, size), [0.01, 0.01, 0.01, 0.01, 0.01 - B.SIZE_COST, 0.005])


def test_sizing_starts_at_the_first_real_trade():
    rng = np.random.default_rng(1)
    r = pd.Series(np.r_[np.full(100, 1e-8), rng.normal(0, 0.01, 400)], days(500))
    x = B.started(r)
    assert x.index[0] == r.index[100]
    assert x.abs().max() < 0.05


def test_vix_forecast_returns_to_the_mean_and_does_not_look_ahead():
    rng, n = np.random.default_rng(3), 2600
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.97 * x[t - 1] + rng.normal(0, 0.06)
    v = pd.Series(20 * np.exp(x), days(n))
    f = B.vix_forecast(v)
    high = f.notna() & (v > 28)
    assert high.sum() > 20 and (f[high] < v[high]).mean() > 0.95
    w = v.copy()
    w.iloc[1800:] *= 3
    assert np.allclose(B.vix_forecast(w).iloc[:1800], f.iloc[:1800], equal_nan=True)


@pytest.mark.parametrize("build", [B.paid_hedge, B.boom, B.pairs, B.panics, B.cycle_turn, B.cheapest_shield, B.crisis_trend, B.regimes])
def test_books_do_not_change_when_the_data_stop_earlier(build):
    b = made_up()
    full, part = build(b), build(cut(b, 1300))
    if not isinstance(full, dict):
        full, part = {"x": full}, {"x": part}
    for k in full:
        assert np.allclose(full[k].iloc[:1300].astype(float), part[k].astype(float), equal_nan=True), k


def test_pairs_are_as_long_as_short_in_every_class():
    for x in B.pairs(made_up()).values():
        assert x.abs().to_numpy().max() > 0
        for c, t in B.CLASSES.items():
            assert np.allclose(x[t.split()].sum(axis=1), 0, atol=1e-9)


def test_paid_hedge_is_paid_and_protects():
    b = made_up()
    x = B.paid_hedge(b)
    c = B.corr_with(b["z"], "ES", 504)[list(x)]
    held = (x.fillna(0) != 0).to_numpy()
    assert held.any()
    assert ((x * c).to_numpy()[held] < 0).all() and ((x * b["roll"][list(x)]).to_numpy()[held] > 0).all()


def test_absorption_rises_when_markets_move_as_one():
    rng, n = np.random.default_rng(5), 900
    one, own = rng.normal(size=(n, 1)), rng.normal(size=(n, 20))
    z = pd.DataFrame(np.where(np.arange(n)[:, None] < 450, own, 0.9 * one + 0.4 * own), days(n))
    a = B.absorption(z)
    assert a.iloc[440] < 0.45 and a.iloc[-1] > 0.8


def test_locked_years_are_refused():
    with pytest.raises(PermissionError):
        B.run("2024-01-31")
