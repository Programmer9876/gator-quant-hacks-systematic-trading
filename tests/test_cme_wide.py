"""The study on 79 markets (src/cme/wide.py) and the engine's option --teach, on made-up data."""
import numpy as np
import pandas as pd
import pytest

from src.cme import engine, wide
from src.cme.data import save_panel

pytestmark = pytest.mark.skipif(engine.binary(build=False) is None, reason="the engine is not built")


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    home, rng, T, N = tmp_path_factory.mktemp("wide"), np.random.default_rng(1), 2600, 8
    chg = rng.normal(0.01, 1.0, (T, N))
    chg[:, 1] = 0.7 * chg[:, 0] + 0.7 * chg[:, 1]
    chg[0] = 0
    p = {"dates": pd.bdate_range("1985-01-01", periods=T), "sym": list("ABCDEFGH"), "cls": ["RATES"] * 4 + ["EQUITY"] * 4, "price": 500 + np.cumsum(chg, 0), "chg": chg,
         "carry": rng.normal(0, 2, (T, N)), "ok": np.ones((T, N)), "roll": np.zeros((T, N)), "mult": np.full(N, 100.0), "tick": np.full(N, 0.01), "fee": np.full(N, 0.1), "hs": np.full(N, 0.001)}
    save_panel(p, home / "p")
    return home, p


def league(home, out, **more):
    engine.run("league", "quick", panel=home / "p", agents=",".join(wide.FIVE), out=home / out, every=2, **more)
    return {a: engine.read_table(home / f"{out}_{a}.forecast") for a in wide.FIVE}


def test_teachers(panel):
    """All teach = no option at all. With some, the outcomes of the others may be anything as far as the lessons go."""
    home, _ = panel
    plain, everybody, some = league(home, "a"), league(home, "b", teach="A,B,C,D,E,F,G,H"), league(home, "c", teach="A,B,C")
    for a in wide.FIVE:
        np.testing.assert_array_equal(plain[a], everybody[a])
        assert not np.array_equal(plain[a], some[a], equal_nan=True), a
    with pytest.raises(RuntimeError, match="no such market"):
        league(home, "d", teach="A,X")


def test_dear_markets(panel):
    home, p = panel
    q = wide.Panel(home / "p")
    d = wide.too_dear(q, 0.2)
    assert not d.any()                                                          # a round trip costs 0.6 of 100 dollars of daily risk even before 1995
    q.p = q.p | {"fee": np.r_[np.full(7, 0.1), 50.0]}
    d = wide.too_dear(q, 0.2)
    assert d[:, 7].any() and not d[:, :7].any()
    change = np.flatnonzero(np.diff(d[:, 7].astype(int)))[0] + 1
    assert q.dates[change].month != q.dates[change - 1].month
    s = q.sig.copy()
    q.sig[1500:] *= 100
    np.testing.assert_array_equal(wide.too_dear(q, 0.2)[:1501], d[:1501])         # nothing knows the future
    q.sig = s


def test_another_calendar():
    days = pd.bdate_range("2000-01-03", periods=10)
    f = pd.DataFrame({"A": np.arange(9.0)}, index=days.delete(4))
    g = wide.on_days(f, days)
    assert g["A"].iloc[4] == 3.0 and g["A"].iloc[5] == 4.0 and len(g) == 10
    assert wide.on_days(g, days.delete(4)).equals(g.drop(days[4]))
