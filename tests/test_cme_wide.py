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


def test_a_forecast_knows_its_panel(panel, tmp_path):
    home, p = panel
    league(home, "k", teach="A,B")
    f = home / "k_ridge.forecast"
    assert engine.table_id(f) == engine.panel_id(p)                             # the same number as the engine's
    np.testing.assert_array_equal(engine.read_table(f), engine.read_table(f, engine.panel_id(p)))
    for change in ({"price": p["price"] + 1e-9}, {"dates": p["dates"] + pd.Timedelta(days=1)}, {"sym": list("ABCDEFHG")}, {"hs": np.full(8, 0.002)}):
        with pytest.raises(ValueError, match="was not made from this panel"):
            engine.read_table(f, engine.panel_id(p | change))
    x = engine.read_table(f)
    engine.write_table(tmp_path / "plain", x)                                   # a table without a fingerprint
    np.testing.assert_array_equal(engine.read_table(tmp_path / "plain"), x)
    assert engine.table_id(tmp_path / "plain") is None
    with pytest.raises(ValueError, match="was not made from this panel"):
        engine.read_table(tmp_path / "plain", engine.panel_id(p))


def test_a_run_is_made_again_when_its_panel_changed(panel, tmp_path, monkeypatch):
    """New prices, the same days and markets: before, the old opinions were given the new names and nobody noticed."""
    _, p = panel
    save_panel(p, tmp_path / "p")
    monkeypatch.setattr(wide, "FOLDER", tmp_path / "wide")
    monkeypatch.setattr(wide, "STEMS", {k: tmp_path / "p" for k in ("core", "both")})
    monkeypatch.setattr(wide, "FIVE", ["ridge"])
    monkeypatch.setitem(wide.PLAN, "traders", ["human_mix", "human_long"])
    monkeypatch.setitem(wide.PLAN, "council", ["human_mix", "human_long"])
    runs, run = [], engine.run

    def quick(command, *flags, **options):
        if command in ("league", "arena"):
            runs.append(command)
        return run(command, "quick", *flags, **options, every=2) if command == "league" else run(command, *flags, **options)
    monkeypatch.setattr(wide.engine, "run", quick)

    def again() -> list[str]:
        runs.clear()
        wide.train(["both", "from_core"])
        return list(runs)
    assert again() == ["league", "arena", "league"] and again() == []
    old = wide.opinion("both", "council_equal", wide.Panel(tmp_path / "p"))
    chg = p["chg"][::-1].copy()
    chg[0] = 0
    save_panel(p | {"chg": chg, "price": 500 + np.cumsum(chg, 0)}, tmp_path / "p")
    q = wide.Panel(tmp_path / "p")
    for name in ("both", "from_core"):
        with pytest.raises(ValueError, match="was not made from this panel"):
            wide.opinion(name, "council_equal" if name == "both" else "ridge", q)
    assert again() == ["league", "arena", "league"] and again() == []
    assert not wide.opinion("both", "council_equal", q).equals(old)
    (tmp_path / "wide" / "both_council_equal.forecast").unlink()                 # a run that broke off half-way
    assert again() == ["league", "arena"]


def test_a_loss_on_the_first_day_is_part_of_the_worst_fall():
    from src.cme.alpha import learners
    days = pd.bdate_range("2011-01-03", "2014-12-31")
    x = pd.Series(np.random.default_rng(2).normal(0.0005, 1e-4, len(days)), days)
    x.iloc[0] = -0.10
    assert wide.line(pd.DataFrame({"net": x, "gross": x, "cost": 0.0}))["worst fall %"] == pytest.approx(10.0)
    assert learners.compare(pd.DataFrame({"a": x, "champion": x[::-1].to_numpy()}))["worst fall"]["a"] == pytest.approx(0.10)
