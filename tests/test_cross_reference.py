"""
test_cross_reference.py -- the strategies across markets and the simulator's position mode against a second version.

The second version (src/cme/cross_reference.py) was written from the texts first. Here both run on made-up markets with missing
quotes, late starts, rolls and gauges. With the real panel cross_dev on this machine the same rules are compared there as well.
Run:  python -m pytest tests/test_cross_reference.py -q
"""
import re
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cme import cross_reference as X
from src.cme import engine
from src.cme import reference as ref
from src.cme.data import CME_DATA, load_panel, save_panel
from src.cme.synthetic import make_panel

SYMBOLS = {"EQUITY": "ES NQ YM RTY EMD", "RATES": "ZT ZF ZN ZB SR3", "FX": "6A 6B 6C 6E 6S 6N", "METALS": "GC SI HG PL PA",
           "ENERGY": "CL NG RB HO", "GRAINS": "ZC ZW KE ZS ZM ZL ZO", "MEATS": "HE LE GF", "VOL": "VX",
           "GAUGE": "_VIX _VIX3M _IRX _TNX _HYG _IEF"}
NAMES = [*X.RULES, "mix_hedged", *X.SIGNALS, "spread_season"]


@pytest.fixture(scope="module", autouse=True)
def program() -> None:
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("cross")


@cache
def world(stem, seed: int = 5, T: int = 1700) -> dict:
    """Late 2003 to 2010 or longer, so that Fed meetings, both kinds of auction years and a change of trading costs lie inside."""
    sym = [(s, g) for g, text in SYMBOLS.items() for s in text.split()]
    r = np.random.default_rng(seed)
    parts = [make_panel(T, 3, 4, seed=seed + 1 + i, start="2003-11-03", missing=0.03) for i in range(-(-len(sym) // 12))]
    p = parts[0] | {k: np.concatenate([q[k] for q in parts], axis=-1)[..., :len(sym)] for k in ("price", "chg", "carry", "ok", "roll", "mult", "tick", "fee", "hs")}
    p["sym"], p["cls"] = [s for s, _ in sym], [g for _, g in sym]
    for j, (s, g) in enumerate(sym):
        p["hs"][j] *= 0.1
        if g == "GAUGE":                              # levels that cross each other: calm and panic, steep and inverted curves
            days = np.arange(T)
            base = 20 * np.exp(0.5 * np.sin(days / 90) + 0.02 * r.standard_normal(T)) * (1 + 0.15 * np.sin(days / 40 + j))
            x = np.where(p["ok"][:, j] == 1, base, np.nan)
            quotes = np.flatnonzero(p["ok"][:, j] == 1)
            p["chg"][:, j] = 0.0
            p["chg"][quotes[1:], j] = np.diff(base[quotes])
            p["price"][:, j] = np.nan
            for a, b in zip(quotes, [*quotes[1:], T]):
                p["price"][a:b, j] = x[a]
            p["carry"][:, j], p["roll"][:, j], p["mult"][j], p["fee"][j], p["hs"][j] = np.nan, 0.0, 1.0, 0.0, 1e12
        if s == "VX":
            p["carry"][:, j] = np.where(r.random(T) < 0.3, np.nan, 60 * np.sin(np.arange(T) / 50) + 8 * r.standard_normal(T))
    save_panel(p, stem)
    return load_panel(stem)


def same(mine: np.ndarray, theirs: np.ndarray) -> None:
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    size = np.nan_to_num(np.abs(theirs)).max(axis=0)
    assert (np.nan_to_num(np.abs(mine - theirs)) <= 1e-8 * np.maximum(size, 1e-6)).all()


def dump(stem, name: str, out) -> np.ndarray:
    engine.run("dump", panel=stem, what=name, out=out, threads=1, **{"from": 20031103})
    return engine.read_table(out)


@cache
def second(stem) -> X.World:
    return X.World(load_panel(stem))


def compare(stem, name: str, folder) -> np.ndarray:
    w = second(stem)
    theirs = dump(stem, name, folder / name) / 10
    mine = X.hedged(w, dump(stem, "combo_all", folder / "all")) if name == "mix_hedged" else X.rule(w, name)
    same(mine, theirs)
    return mine


@pytest.mark.parametrize("name", NAMES)
def test_rule_on_made_up_markets(name, folder):
    world(folder / "world")
    mine = compare(folder / "world", name, folder)
    assert (np.nan_to_num(mine) != 0).any(axis=1).sum() > 20, "a comparison of empty books proves nothing"


@pytest.mark.parametrize("name", NAMES)
def test_rule_on_the_real_panel(name, folder):
    stem = CME_DATA / "cross_dev"
    if not stem.with_suffix(".bin").exists():
        pytest.skip("no real panel on this machine")
    compare(stem, name, folder)


def test_a_year_without_quotes_does_not_join_two_years(folder):
    """Hogs rest from the middle of March to the middle of March: the halves of these two months are not one month."""
    p = dict(world(folder / "long", T=2600))
    j, day = p["sym"].index("HE"), p["dates"]
    rest = (day >= "2006-03-15") & (day < "2007-03-15")
    p |= {k: p[k].copy() for k in ("price", "chg", "carry", "ok", "roll")}
    p["ok"][rest, j], p["chg"][rest, j], p["roll"][rest, j], p["carry"][rest, j] = 0, 0, 0, np.nan
    p["price"][rest, j] = p["price"][np.flatnonzero(rest)[0] - 1, j]
    save_panel(p, folder / "rest")
    mine = compare(folder / "rest", "spread_season", folder)
    assert (np.nan_to_num(mine[:, j]) != 0).sum() > 100


@pytest.mark.parametrize("name", ["mix_hedged", "vx_roll_hedged", "spread_carry", "small_january"])
def test_prices_that_stand_still_and_legs_that_never_meet(name, folder):
    """Some markets do not move for their first 1100 days: no z. Small stocks stop before large ones begin: no spread."""
    p = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in world(folder / "world").items()}
    p["chg"][:1100, [p["sym"].index(s) for s in ("ZN", "GC", "CL", "VX")]] = 0
    p["ok"][800:, p["sym"].index("RTY")] = p["ok"][:900, p["sym"].index("ES")] = 0
    p["chg"][p["ok"] == 0] = 0
    p["carry"][p["ok"] == 0], p["roll"][p["ok"] == 0] = np.nan, 0
    p["price"][:900, p["sym"].index("ES")] = np.nan
    save_panel(p, folder / "still")
    compare(folder / "still", name, folder)


def test_the_path_of_a_price_that_stands_still_begins_with_the_volatility(folder):
    """A half-year move needs a path of half a year, so it matters when that path begins: with the 41st change, moved or not."""
    p = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in world(folder / "world").items()}
    p["chg"][:400] = 0
    save_panel(p, folder / "flat")
    theirs = dump(folder / "flat", "xsmom_126", folder / "trend")
    mine = ref.rule(p, "xsmom_126")
    assert np.isfinite(mine[400:520]).any()
    same(mine, theirs)


@pytest.mark.parametrize("options", [{}, {"lag": 0}, {"lag": 3, "cost": 2, "buffer": 0.3}, {"buffer": 0}])
def test_a_table_of_positions(options, folder):
    """Markets with small and large positions, flat stretches, missing opinions and sizes over the limit."""
    p, r = world(folder / "world"), np.random.default_rng(1)
    T, N = p["chg"].shape
    size = np.repeat(r.normal(size=(T // 15 + 1, N)), 15, axis=0)[:T] * r.choice([2, 10, 80, 700], N)
    f = np.where(np.repeat(r.random((T // 15 + 1, N)) < 0.3, 15, axis=0)[:T], 0.0, size)
    f[r.random((T, N)) < 0.02] = np.nan
    engine.write_table(folder / "given", f)
    engine.run("sim", "direct", panel=folder / "world", forecast=folder / "given", out=folder / "sim", **{"from": 20031103}, **options)
    mine = X.simulate_direct(p, f, options.get("lag", 1), options.get("buffer", 0.1), options.get("cost", 1))
    same(mine.held, engine.read_table(folder / "sim.held"))
    days = engine.read_series(folder / "sim.csv")
    for k in ("net", "gross", "cost"):
        np.testing.assert_allclose(getattr(mine, k), days[k], atol=1e-10)
    assert (mine.held != 0).any(axis=1).sum() > 1000


def test_a_rule_that_is_out_leaves_nothing_behind(folder):
    """0 keeps a tenth of a usual position to save costs, a missing number closes it. The rules of the calendar must use the second."""
    p = world(folder / "world")
    w = X.World(p)
    t = X.rule(w, "fed_day") * 10
    j = [w.find(s) for s in X.STOCKS]
    assert not (t[:, j] == 0).any()
    out, rest = X.simulate_direct(p, t).held[:, j], X.simulate_direct(p, np.nan_to_num(t)).held[:, j]
    assert (out != 0).any(axis=1).mean() < 0.06 and (rest != 0).any(axis=1).mean() > 0.5


def test_days_of_the_federal_reserve():
    """Both lists by themselves: eight scheduled meetings a year, seven in 2020, when the one of 17 and 18 March was given up."""
    text = (Path(engine.__file__).parents[2] / "cpp/cme_engine/src/rules_cross_flow.cpp").read_text()
    theirs = pd.to_datetime(re.findall(r"\d{8}", re.search(r"kFed = \{(.*?)\};", text, re.S)[1]))
    assert (theirs == pd.DatetimeIndex(X.FED)).all() and theirs.is_monotonic_increasing and theirs.is_unique
    years = theirs.year.value_counts()
    assert set(years.index) == set(range(1994, 2027)) and set(years[years != 8].index) == {2020} and years[2020] == 7
    assert list(theirs[~theirs.dayofweek.isin([1, 2, 3])].strftime("%Y-%m-%d")) == ["1994-02-04"]          # Tuesday to Thursday, but for one Friday
    between = "1994-04-18 1998-10-15 2001-01-03 2001-04-18 2001-09-17 2007-08-17 2008-01-22 2008-10-08 2019-10-11 2020-03-03 2020-03-15 2020-03-18 2020-03-23 2020-08-27 2025-08-22"
    assert not theirs.isin(pd.to_datetime(between.split())).any()


@pytest.mark.parametrize("name", ["fed_day", "fed_weeks"])
def test_the_rules_of_the_federal_reserve_go_on_after_2018(name, folder):
    """The same made-up market with other dates: decisions of 2017 to 2022 are traded, those between the meetings are not."""
    p = dict(world(folder / "world")) | {"dates": pd.bdate_range("2017-01-02", periods=1700)}
    save_panel(p, folder / "late")
    out = folder / f"late_{name}"
    engine.run("dump", panel=folder / "late", what=name, out=out, threads=1, **{"from": 20170102})
    theirs = engine.read_table(out) / 10
    same(X.rule(X.World(load_panel(folder / "late")), name), theirs)
    on = pd.Series((np.nan_to_num(theirs) != 0).any(axis=1), p["dates"])
    assert (on.groupby(on.index.year).sum()[lambda n: n.index.isin([2019, 2020, 2021, 2022])] >= (7 if name == "fed_day" else 100)).all()
    if name == "fed_day":                                # decided two weekdays before the day that earns
        assert on["2019-01-28"] and on["2020-04-27"] and not on["2020-03-01":"2020-04-24"].any()
