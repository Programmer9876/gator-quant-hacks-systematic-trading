"""The macro module on made-up markets: signs, neutrality, and that junk in the future changes no earlier position."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import macro as M

T = 3200
GAUGES = ["_VIX", "_IRX", "_FVX", "_TNX", "_DX", "_SPX", "_HYG", "_IEF", "_LQD"]


def world(seed=1, junk_after=None, monkeypatch=None):
    """A World of random walks with one common factor; trade() hands back the table instead of a back-test."""
    rng = np.random.default_rng(seed)
    days, names = pd.bdate_range("1995-01-02", periods=T), M.FUTURES + ["VX"] + GAUGES
    e = 0.5 * rng.standard_normal((T, 1)) + rng.standard_normal((T, len(names)))
    if junk_after is not None:
        e[junk_after + 1:] = np.random.default_rng(99).standard_normal((T - junk_after - 1, len(names))) * 3
    chg = pd.DataFrame(e, days, names)
    w = M.World.__new__(M.World)
    w.end, w.days, w.price, w.ok = "2018-12-31", days, 500 + chg.cumsum(), chg * 0 + 1
    w.carry = chg.rolling(50, min_periods=1).mean()
    w.z = M.deviations(chg, w.ok)
    w.path = w.z.fillna(0).cumsum().where(w.z.ffill().notna())
    w.live = pd.DataFrame(True, days, M.FUTURES + ["VX"])
    w.index = pd.DataFrame({t: w.path[s] for t, s in zip([*M.HOME_INDEX.values(), *M.LOOK], M.FUTURES)})
    w.gauges = w._gauges()
    w._table = lambda what: w.path[M.FUTURES].diff(50).reindex(columns=names)
    w.trade = lambda table, direct=True: table
    w._bonds = {"path": w.path[["ZB", "ZN", "ZF"]].set_axis(["6E", "6B", "6J"], axis=1).shift(), "roll": w.carry[["ZB", "ZN", "ZF"]].set_axis(["6E", "6B", "6J"], axis=1).shift()}
    if monkeypatch is not None:
        monkeypatch.setattr(lab, "prices", lambda end: {"chg": chg})
    return w


ON_FUTURES = [k for k in M.RULES if not k.startswith("credit") and k != "chooser"]


@pytest.mark.parametrize("name", [k for i, k in enumerate(ON_FUTURES) if i % 3 == 1])
def test_junk_in_the_future_changes_no_earlier_position(name, monkeypatch):
    cut = 2800
    a = M.RULES[name](world(monkeypatch=monkeypatch))
    b = M.RULES[name](world(junk_after=cut, monkeypatch=monkeypatch))
    x, y = a.iloc[:cut + 1].to_numpy(float), b.iloc[:cut + 1].to_numpy(float)
    assert np.isfinite(x).any() and np.nansum(np.abs(x)) > 0
    assert np.allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert not np.allclose(a.iloc[cut + 50:].to_numpy(float), b.iloc[cut + 50:].to_numpy(float), equal_nan=True)


def test_signs_of_the_two_candidates():
    w = world()
    up, down = np.arange(T) * 0.1, -np.arange(T) * 0.1
    w.path["ZN"], w.path["ES"] = up, up
    x = M.bonds_stocks(w, 63).iloc[-1]
    assert x["ES"] > 0 > x["ZN"]
    w.path["_IRX"] = down
    x = M.policy_curve(w, 252).iloc[-1]
    assert x["ZF"] > 0 and np.isclose(x["ZF"], -x["ZB"])


def test_neutral_books_have_nothing_along_the_common_factors():
    w = world()
    f = w.factors(3)
    out = f.without(np.random.default_rng(0).standard_normal((T, len(M.FUTURES))))
    t, on, V = f.parts[-1]
    assert np.allclose(out[t, on] @ V[:, :3], 0, atol=1e-10)
    market = np.ones(len(on)) / len(on) ** 0.5
    assert abs(V[:, 0] @ market) > 0.95                                   # the made-up common factor is found


def test_many_gauges_learn_a_true_link_and_only_that():
    w = world()
    g = w.gauges["move CL"].fillna(0).to_numpy()
    z = w.z.copy()
    z["ZR"] = np.r_[0, 0, g[:-2]] * 0.3 + z["ZR"].fillna(0)                # rice follows oil
    w.z = z
    f = M.many(w, 21).iloc[1500:]
    c = [np.corrcoef(f[s].fillna(0), g[1500:])[0, 1] for s in ("ZR", "ZO")]
    assert c[0] > 0.6 and c[0] > abs(c[1])


def test_month_ends_and_move():
    d = pd.bdate_range("2001-01-29", periods=5)
    assert list(M.month_ends(d)) == [False, False, False, True, False]
    assert np.isclose(M.move(pd.Series(np.arange(10.0)), 4).iloc[-1], 2.0)


def test_later_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        M.run("2020-12-31")
