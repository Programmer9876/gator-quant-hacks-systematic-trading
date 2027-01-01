"""Choosing between countries, on made-up markets: balance, signs, yields, and that junk in the future changes no earlier position."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab, engine, world as markets
from src.cme.alpha import countries as K
from src.cme.data import load_panel, save_panel
from src.cme.synthetic import make_panel

T, CUT = 2600, 2300
NAMES = sorted({*K.STOCKS, *K.BONDS, *(m for c in K.CURVES.values() for m in c), "EURIBOR", "6C"})


def world(junk=False):
    days = pd.bdate_range("2003-01-02", periods=T)
    rng, late = np.random.default_rng(1), np.random.default_rng(2)
    move, roll, bill = 0.4 * rng.standard_normal((T, 1)) + rng.standard_normal((T, len(NAMES))), rng.standard_normal((T, len(NAMES))), rng.standard_normal(T)
    if junk:
        n = T - CUT - 1
        move[CUT + 1:], roll[CUT + 1:], bill[CUT + 1:] = 3 * late.standard_normal((n, len(NAMES))), late.standard_normal((n, len(NAMES))), late.standard_normal(n)
    w = K.World.__new__(K.World)
    w.end, w.days = "2018-12-31", days
    w.chg = pd.DataFrame(0.3 * move, days, NAMES)
    w.price, w.ok, w.live = 130 + w.chg.cumsum(), w.chg * 0 + 1, w.chg.notna()
    w.carry, w.bill = pd.DataFrame(roll, days, NAMES).rolling(30, min_periods=1).mean(), pd.Series(5 + 0.01 * bill.cumsum(), days)
    w.prepare()
    return w


@pytest.fixture(scope="module")
def two():
    return world(), world(junk=True)


@pytest.mark.parametrize("name", K.POSITIONS)
def test_junk_in_the_future_changes_no_earlier_position(name, two):
    a, b = (K.POSITIONS[name](w).to_numpy(float) for w in two)
    assert np.nansum(np.abs(a[:CUT + 1])) > 0
    assert np.allclose(a[:CUT + 1], b[:CUT + 1], rtol=1e-9, atol=1e-9, equal_nan=True)
    assert not np.allclose(a[CUT + 30:], b[CUT + 30:], equal_nan=True)


@pytest.mark.parametrize("name", [k for k in K.POSITIONS if not k.startswith("bonds_stocks")])
def test_as_much_long_as_short(name, two):
    x = K.POSITIONS[name](two[0]).dropna(how="all")
    assert np.allclose(x.fillna(0).sum(axis=1), 0, atol=1e-9)


def test_ranks_buy_the_high_and_need_three_markets(two):
    w = two[0]
    s = pd.DataFrame({"ES": 1.0, "FTSE": 2.0, "DAX": 3.0, "CAC": np.nan}, w.days)
    x = K.ranks(w, s).iloc[-1]
    assert np.allclose(x[["ES", "FTSE", "DAX"]], [-1, 0, 1])
    assert not K.ranks(w, s[["ES", "FTSE", "CAC"]]).notna().any().any()


def test_yields():
    n = np.arange(1, 11)
    price = (4 * 1.025 ** -n).sum() + 100 * 1.025 ** -10
    p = pd.Series([100.0, price, np.nan])
    y = K.bond_yields(p, np.full(3, 4.0), 10)
    assert np.allclose(y[:2], [4.0, 2.5], atol=1e-6) and np.isnan(y[2])


def test_signs_of_the_older_rules():
    w = world()
    up = np.arange(T) * 0.1
    for m in ("FTSE", "GILT", "EURIBOR"):
        w.path[m] = up
    x = K.bonds_stocks(w, ["GB"], 63).iloc[-1]
    assert x["FTSE"] > 0 > x["GILT"]
    x = K.policy_curve(w, ["DE"], 252).iloc[-1]                              # a dearer rate future = a lower rate: the curve steepens
    assert x["BOBL"] > 0 > x["BUND"]
    w.path["FTSE"] = 0.0
    w.path["ES"] = up                                                        # the leader has run ahead
    x = K.follow(w, [("ES", "FTSE")], 21).iloc[-1]
    assert x["FTSE"] > 0 and np.isclose(x["FTSE"], -x["ES"])


def test_later_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        K.run("2020-12-31")
    assert set(K.CANDIDATES) <= set(K.POSITIONS) and lab.DEV_END == K.DEV_END


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A made-up panel of the five pairs on disk, as World reads it."""
    p = make_panel(900, 5, 2, seed=3, start="2010-01-04")
    p["sym"] = [m for side in zip(*K.PAIRS.values()) for m in side]
    monkeypatch.setattr(markets, "CME_DATA", tmp_path)
    monkeypatch.setattr(lab, "yahoo", lambda t, end: pd.DataFrame({"close": 2.0}, p["dates"]))
    save_panel(p, tmp_path / "both_dev")
    return p, tmp_path


def test_a_file_that_goes_on_after_its_name_is_refused(files):
    p, folder = files
    save_panel(p | {"dates": pd.bdate_range("2016-01-04", periods=900)}, folder / "both_dev")
    with pytest.raises(ValueError, match="after 2018-12-31"):
        K.World(K.DEV_END)


def test_a_market_that_ends_early_is_named(files):
    p, folder = files
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    for quiet in (19, 40):
        p["ok"][-quiet:, 3] = 0.0
        save_panel(p, folder / "both_dev")
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            K.World(K.DEV_END)
        assert [str(w.message).count(p["sym"][3]) for w in seen if "no quote in the last" in str(w.message)] == ([1] if quiet == 40 else [])


@pytest.mark.filterwarnings("ignore:no quote in the last")
def test_in_a_peek_test_the_engine_reads_the_junk_too(files, monkeypatch):
    p, folder = files
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    cut, worlds = p["dates"][700], []

    def rule(end, ahead=0):
        w = K.World(end)
        worlds.append(w)
        out = K.bonds_stocks(w, list(K.PAIRS), 63)
        return pd.DataFrame({"x": w.trade(out.where(w.live[out.columns].shift(-ahead, fill_value=True), 0.0))})
    assert lab.peek(rule, [cut]) == {str(cut.date()): []}
    true, spoiled = worlds
    assert true.stem == folder / "both_dev" and spoiled.stem != true.stem
    q = load_panel(spoiled.stem)
    for k in ("price", "chg", "carry", "ok", "roll"):
        assert np.array_equal(q[k][:701], p[k][:701], equal_nan=True) and not np.array_equal(q[k][701:], p[k][701:], equal_nan=True), k
    # Who can be traded comes from the engine: a rule that knows it early was not caught while the engine read the true file. The junk leaves more
    # than a week without a quote nowhere, so a market that falls silent the day after the cut is live in the junk and not in the truth.
    p["ok"][695:, 0], p["chg"][695:, 0], p["roll"][695:, 0] = 0.0, 0.0, 0.0
    p["price"][695:, 0] = p["price"][694, 0]
    save_panel(p, folder / "both_dev")
    assert lab.peek(rule, [cut]) == {str(cut.date()): []}
    assert lab.peek(lambda end: rule(end, ahead=5), [cut])[str(cut.date())]
