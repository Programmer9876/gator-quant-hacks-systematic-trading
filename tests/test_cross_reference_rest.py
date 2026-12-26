"""
test_cross_reference_rest.py -- the strategies across markets that test_cross_reference.py leaves out, against their second version.

Until now nothing but their look-ahead was tested: twice the threshold, a lag of one day or a wrong market went unnoticed.
"""
from functools import cache

import numpy as np
import pytest

from src.cme import cross_reference as X, cross_reference_rest as rest, engine
from src.cme.data import CME_DATA, load_panel, save_panel
from src.cme.synthetic import make_panel
from tests.test_cross_reference import SYMBOLS, dump, same

MORE = SYMBOLS | {"FX": SYMBOLS["FX"] + " 6J 6L 6M", "MEATS": SYMBOLS["MEATS"] + " DC", "GAUGE": SYMBOLS["GAUGE"] + " _DX _FVX"}
NAMES = [*rest.RULES, "trend_hedged", "carry_hedged"]


@pytest.fixture(scope="module", autouse=True)
def program() -> None:
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("rest")


def world(seed: int, T: int = 2000) -> dict:
    """Late 2003 to 2011: markets with long trends, and gauges with quiet years and panics."""
    sym = [(s, g) for g, text in MORE.items() for s in text.split()]
    r, day = np.random.default_rng(seed), np.arange(T)
    parts = [make_panel(T, 3, 4, seed=1000 * seed + i, start="2003-11-03", missing=0.03, trend=2.0) for i in range(-(-len(sym) // 12))]
    p = parts[0] | {k: np.concatenate([q[k] for q in parts], axis=-1)[..., :len(sym)] for k in ("price", "chg", "carry", "ok", "roll", "mult", "tick", "fee", "hs")}
    p["sym"], p["cls"] = [s for s, _ in sym], [g for _, g in sym]
    p["hs"] *= 0.1
    fear = np.zeros(T)
    for t in range(1, T):
        fear[t] = 0.93 * fear[t - 1] + 0.05 * r.standard_normal() + (r.uniform(0.4, 1.0) if r.random() < 0.008 else 0)
    for j, (s, g) in enumerate(sym):
        if s == "VX":
            p["carry"][:, j] = np.where(r.random(T) < 0.3, np.nan, 60 * np.sin(day / 50) + 8 * r.standard_normal(T))
        if g != "GAUGE":
            continue
        base = 18 * np.exp(fear) if s == "_VIX" else 20 * np.exp(0.5 * np.sin(day / 90) + 0.02 * r.standard_normal(T)) * (1 + 0.15 * np.sin(day / 40 + j))
        quotes = np.flatnonzero(p["ok"][:, j] == 1)
        p["price"][:, j], p["chg"][:, j] = np.nan, 0.0
        p["price"][quotes[0]:, j] = base[quotes[np.searchsorted(quotes, day[quotes[0]:], side="right") - 1]]
        p["chg"][quotes[1:], j] = np.diff(base[quotes])
        p["carry"][:, j], p["roll"][:, j], p["mult"][j], p["fee"][j], p["hs"][j] = np.nan, 0.0, 1.0, 0.0, 1e12
    return p


def silent(p: dict, sym: str, a: int, b: int) -> None:
    """No quote on the days a to b; what happened in between comes with the next one."""
    j = p["sym"].index(sym)
    rest_of_it = p["chg"][a:b, j].sum()
    after = a + int(np.flatnonzero(p["ok"][b:, j] == 1)[0]) + b - a
    p["ok"][a:b, j] = p["roll"][a:b, j] = p["chg"][a:b, j] = 0
    p["carry"][a:b, j], p["price"][a:b, j] = np.nan, p["price"][a - 1, j]
    p["chg"][after, j] += rest_of_it


@cache
def stem(folder, damaged: bool):
    p = world(3)
    if damaged:                                     # markets and gauges leave, some come back after days, months, years
        for sym, a, b in (("_VIX", 700, 712), ("_VIX", 900, 1010), ("_HYG", 1200, 1206), ("ES", 1300, 1304), ("ES", 1500, 1540), ("ZN", 1100, 1400),
                          ("CL", 800, 1100), ("GC", 1000, 1008), ("SI", 1000, 1300), ("ZC", 1310, 1900), ("6A", 1700, 1750), ("_TNX", 1600, 1630)):
            silent(p, sym, a, b)
    save_panel(p, folder / f"world{damaged}")
    return folder / f"world{damaged}"


@cache
def second(s) -> X.World:
    return X.World(load_panel(s))


def compare(s, name: str, folder) -> np.ndarray:
    theirs = dump(s, name, folder / name) / 10
    mix = {"trend_hedged": "combo_trend", "carry_hedged": "combo_carry"}.get(name)
    mine = X.hedged(second(s), dump(s, mix, folder / "mix")) if mix else rest.RULES[name](second(s))
    same(mine, theirs)
    return mine


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_rule_on_made_up_markets(name, damaged, folder):
    mine = compare(stem(folder, damaged), name, folder)
    assert (np.nan_to_num(mine) != 0).any(axis=1).sum() > 20, "a comparison of empty books proves nothing"


@pytest.mark.parametrize("name", NAMES)
def test_rule_on_the_real_panel(name, folder):
    s = CME_DATA / "cross_dev"
    if not s.with_suffix(".bin").exists():
        pytest.skip("no real panel on this machine")
    compare(s, name, folder)


def grid(p: dict, sym: str, step: np.ndarray) -> None:
    """Quoted every day, moving by the given steps."""
    j = p["sym"].index(sym)
    p["ok"][:, j], p["roll"][:, j], p["chg"][:, j], p["chg"][0, j] = 1, 0, step, 0
    p["price"][:, j] = 1000 + np.cumsum(p["chg"][:, j])


def test_ties_are_decided_by_the_rule_and_not_by_rounding(folder):
    """A volatility of exactly three quarters of its peak is not "a quarter below" it, and a dead straight path does not bend."""
    p = world(4)
    down = -np.ones(700) + np.tile([1.5, -1.5], 350)
    wild_then_quieter = np.r_[down, np.tile([4.0, -4.0], 30), np.tile([3.0, -3.0], 50), np.tile([4.0, -4.0], 570)]
    ties, straight = "CL HO RB ZC ZW ZS GC SI HG PL".split(), ["NG", "ZL"]
    for i, sym in enumerate(ties):
        grid(p, sym, wild_then_quieter * (0.1 + 0.07 * i))
    for sym, step in zip(straight, (0.1, -0.7)):
        grid(p, sym, np.full(2000, step))
    save_panel(p, folder / "ties")
    bent, bought = (np.nan_to_num(compare(folder / "ties", k, folder)) for k in ("parabola_fade", "crash_rebound"))
    assert not bent[:, [p["sym"].index(s) for s in straight]].any()
    assert not bought[700:860, [p["sym"].index(s) for s in ties]].any()


def test_the_month_after_a_panic_ends_although_the_vix_is_silent(folder):
    """The S&P is bought for 21 sessions. When the VIX fell silent the count stood still, and the rest of the month was held a quarter later."""
    p = world(6)
    level = np.r_[np.full(1000, 15.0), 40, 40, 40, np.full(997, 20.0)]
    grid(p, "_VIX", np.r_[0, np.diff(level)])
    p["price"][:, p["sym"].index("_VIX")] = level
    grid(p, "ES", p["chg"][:, p["sym"].index("ES")])
    silent(p, "_VIX", 1010, 1110)
    save_panel(p, folder / "panic")
    held = np.nan_to_num(compare(folder / "panic", "vix_spike_to_stocks", folder)[:, p["sym"].index("ES")])
    assert np.flatnonzero(held).tolist() == list(range(1003, 1024))


def test_a_spread_that_stands_still_has_no_distance_from_its_average(folder):
    """Two notes without a move for half their life. Rounding is no distance: the reference bet on it, the engine did not."""
    p = world(7)
    for sym, seed in (("ZT", 1), ("ZN", 2)):
        grid(p, sym, np.where(np.arange(2000) < 1000, np.random.default_rng(seed).normal(0, 0.1, 2000), 0.0))
    save_panel(p, folder / "still")
    k = X.make_basket(second(folder / "still"), ["ZT", "ZN"], [1, -1], "risk")
    assert np.isfinite(X.spread_rev_60(k.s, "risk")).sum() > 800 and not np.isfinite(X.spread_rev_60(k.s, "risk")[k.s.t > 1060]).any()
    same(X.spreads(second(folder / "still"), X.spread_rev_60), dump(folder / "still", "spread_rev_60", folder / "rev") / 10)
    compare(folder / "still", "spread_rev_10", folder)
    # Its value is then a tie with every day before, and a tie counts half.
    k = X.make_basket(second(folder / "still"), ["ZT", "ZN"], [1, -1], "value")
    assert not k.s.chg[k.s.t > 1001].any() and X.spread_value_3y(k.s, "value")[-1] == 0
    same(X.rule(second(folder / "still"), "spread_value_3y"), dump(folder / "still", "spread_value_3y", folder / "value") / 10)
