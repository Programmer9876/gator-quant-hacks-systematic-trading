"""
test_cme_parity.py -- the C++ engine against a second version of the same rules (src/cme/reference.py).

The second version was written from cpp/cme_engine/README.md alone, so a mistake would have to be made twice to stay
hidden. Volatility, live markets, forecasts, contracts, profits, costs and turnover must agree up to rounding, on made-up
markets that cover the corners and on the real panel (up to 2018) when it is on this machine.

The engine is found, or built once, by src/cme/engine.py ($CME_ENGINE chooses another one).
Run:  python -m pytest tests/test_cme_parity.py -q
"""
import os
import re
import warnings
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cme import engine
from src.cme import reference as ref
from src.cme.data import CME_DATA, DEV_END, load_panel, save_panel
from src.cme.synthetic import make_panel

REAL = CME_DATA / "panel_dev"
TOL = 1e-9                                  # allowed difference as a share of the largest value of the same market


@pytest.fixture(scope="module", autouse=True)
def program() -> None:
    """Skip without an engine, and never check another engine than the one that was meant."""
    given = os.environ.get("CME_ENGINE")
    assert not given or Path(given).is_file(), f"CME_ENGINE={given} is not a file"
    exe = engine.binary()
    if exe is None:
        pytest.skip("cme_engine is not built and there is no bash or g++ here to build it")
    if not given and any(f.stat().st_mtime > exe.stat().st_mtime for f in (engine.HOME / "src").iterdir()):
        warnings.warn("cme_engine is older than its source files: build it again, or these tests check the old engine")


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cme")


def same(mine: np.ndarray, theirs: np.ndarray, what: str) -> None:
    """Missing in the same places and equal up to rounding, judged per market (or over all days of a daily series)."""
    mine, theirs = np.asarray(mine, float), np.asarray(theirs, float)
    assert mine.shape == theirs.shape, f"{what}: shape {mine.shape}, engine {theirs.shape}"
    hole = np.argwhere(np.isnan(mine) != np.isnan(theirs)).tolist()
    assert not hole, f"{what}: {len(hole)} values are missing in one version only, first at {hole[0]}"
    size = np.nan_to_num(np.abs(theirs)).max(axis=0)
    gap = np.nan_to_num(np.abs(mine - theirs)) / np.where(size > 0, size, 1.0)
    at = tuple(np.argwhere(gap == gap.max())[0].tolist())
    assert gap[at] <= TOL, f"{what}: {(gap > TOL).sum()} differ, worst at {at}: {mine[at]:.12g}, engine {theirs[at]:.12g}"


def backtest(folder: Path, panel: dict, stem: Path, name: str, table=None, whole=False, **options) -> None:
    """One backtest in both versions: a rule by its name, or a given forecast table (then `name` is only a label).
    Options have the names of the engine's command line."""
    out, given, flags = folder / "out", table is not None, ["whole"] * whole
    options = {"from": panel["dates"][0].strftime("%Y%m%d"), "panel": stem, "out": out} | options
    if given:
        engine.write_table(folder / "given", table)
        printed = engine.run("sim", *flags, forecast=folder / "given", **options)
    else:
        table = ref.rule(panel, name)
        engine.run("dump", *flags, what=name, **options)
        same(table, engine.read_table(out), name)
    first = int(panel["dates"].searchsorted(pd.Timestamp(str(options["from"]))))
    r = ref.simulate(panel, table, options.get("lag", 1), options.get("buffer", 0.10), options.get("cost", 1.0), whole,
                     options.get("capital", 10e6), options.get("vol", 0.10), first)
    assert (r.held != 0).any(axis=1).sum() > 150, "a comparison of empty books proves nothing"
    same(r.held, engine.read_table(f"{out}.held"), f"{name} contracts")
    days = engine.read_series(f"{out}.csv")
    assert list(days.index) == list(panel["dates"][first:])
    for k in ("net", "gross", "cost"):
        same(getattr(r, k)[first:], days[k], f"{name} {k}")
    if given:
        said = {k: float(v) for k, v in re.findall(r"(net Sharpe|turnover) (-?[\d.]+)", printed)}
        assert said["net Sharpe"] == pytest.approx(days["net"].mean() / days["net"].std() * 252 ** 0.5, abs=0.001)
        assert said["turnover"] == pytest.approx(r.turnover, abs=0.051)
    else:
        same(r.by_market, engine.read_table(f"{out}.pnl"), f"{name} profit per market")
        engine.run("rules", *flags, rules=name, **options)
        assert r.turnover == pytest.approx(pd.read_csv(f"{out}_rules.csv")["turnover"][0], rel=1e-5)    # six digits


# ---------------------------------------------------------------------------------------------------- made-up markets
def rough(p: dict, seed: int) -> dict:
    """Worse than real life: gaps of 4 to 9 days, days without any quote, price changes and rolls on days without a quote
    (the real panel has two such days), a price that does not move for its first 300 days, and huge carry."""
    r = np.random.default_rng(seed)
    T, N = p["ok"].shape
    for j in range(N):
        for a in r.integers(260, T - 10, 12):
            p["ok"][a:a + r.integers(4, 10), j] = 0.0
    p["ok"][r.integers(260, T, 25)] = 0.0
    p["roll"] = (r.random((T, N)) < 0.03).astype(float)
    p["chg"][:300, 0] = 0.0
    p["carry"] *= 10
    return p


PANELS = {
    "plain": lambda: make_panel(1450, 3, 4, seed=1),                        # long enough for the slow volatility weight
    "many missing": lambda: make_panel(1100, 4, 3, seed=2, missing=0.2),
    "1995 cost step": lambda: make_panel(900, 3, 3, seed=3, start="1993-03-01"),
    "2005 cost step": lambda: make_panel(900, 3, 3, seed=4, start="2003-03-03"),
    "rough": lambda: rough(make_panel(1400, 4, 3, seed=5, missing=0.05), seed=5),
    "small": lambda: make_panel(700, 4, 2, seed=6),
    "one market": lambda: make_panel(1050, 1, 1, seed=7),           # its first forecast comes with exactly the 500th value
}


@cache
def made_up(name: str, folder: Path) -> tuple[dict, Path]:
    panel, stem = PANELS[name](), folder / name.replace(" ", "_")
    save_panel(panel, stem)
    return panel, stem


def tables(folder: Path, panel: dict, stem: Path) -> None:
    sig = ref.volatility(panel)
    for what, mine in (("sig", sig), ("cumz", ref.scaled_moves(panel, sig)[1]), ("live", ref.live(panel, sig))):
        engine.run("dump", panel=stem, what=what, out=folder / "out")
        same(mine, engine.read_table(folder / "out"), what)


@pytest.mark.parametrize("name", PANELS)
def test_volatility_and_live_markets(folder, name):
    tables(folder, *made_up(name, folder))


CASES = [*product([n for n in PANELS if n != "one market"], ["ewmac_16", "carry_20", "xsmom_63"]), ("one market", "ewmac_4"),
         *product(["plain"], ["ewmac_2", "ewmac_64", "carry_5", "carry_120", "xsmom_21", "xsmom_252"])]


@pytest.mark.parametrize("name, rule", CASES)
def test_rules(folder, name, rule):
    backtest(folder, *made_up(name, folder), rule)


@pytest.mark.parametrize("lag", [0, 1, 3])
@pytest.mark.parametrize("buffer", [0, 0.1, 0.3])
@pytest.mark.parametrize("other", [{"cost": 1}, {"cost": 2, "whole": True}], ids=["cost 1", "cost 2, whole contracts"])
def test_trading_options(folder, lag, buffer, other):
    backtest(folder, *made_up("small", folder), "ewmac_8", lag=lag, buffer=buffer, **other)


@pytest.mark.parametrize("options", [{"from": 20040103}, {"capital": 1e6, "whole": True}, {"vol": 0.2, "whole": True}],
                         ids=["start 2004", "small capital", "more risk"])
def test_start_day_capital_and_risk(folder, options):
    """A start in the middle (a Saturday) must trade at the close of its first day; small capital makes rounding matter."""
    backtest(folder, *made_up("rough", folder), "carry_20", **options)


@pytest.mark.parametrize("whole", [False, True])
def test_any_forecast_table(folder, whole):
    """A table made elsewhere: zeros, holes, values beyond the limits and values for markets that are not live."""
    panel, stem = made_up("plain", folder)
    r = np.random.default_rng(6)
    f = r.normal(0, 15, panel["ok"].shape)
    f[r.random(f.shape) < 0.3] = 0.0
    f[r.random(f.shape) < 0.1] = np.nan
    f[700:720] = 0.0                                    # nobody holds anything
    backtest(folder, panel, stem, "given table", table=f, whole=whole)


# ---------------------------------------------------------------------------------------------------- real data up to 2018
@pytest.fixture(scope="module")
def real() -> dict:
    if not REAL.with_suffix(".bin").is_file():
        pytest.skip("no real panel here: python -m src.cme.data build")
    panel = load_panel(REAL)
    assert panel["dates"][-1] <= pd.Timestamp(DEV_END), "panel_dev must end before the locked holdout"
    return panel


def test_real_volatility_and_live_markets(folder, real):
    tables(folder, real, REAL)


@pytest.mark.parametrize("rule, options", [
    ("ewmac_16", {}),
    ("carry_60", {"whole": True, "capital": 1e6, "from": 19850101}),
    ("xsmom_126", {"lag": 3, "cost": 2, "buffer": 0.3})], ids=["ewmac_16", "carry_60", "xsmom_126"])
def test_real_rules(folder, real, rule, options):
    backtest(folder, real, REAL, rule, **options)
