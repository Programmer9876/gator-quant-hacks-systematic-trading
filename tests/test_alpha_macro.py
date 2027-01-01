"""What one market says about another (src/cme/alpha/macro.py) on made-up markets: right signs, clean hedges, and no look into the future."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import macro as M
from src.cme.cross_data import GAUGES, VX
from src.cme.data import save_panel
from src.cme.synthetic import make_panel
from src.cme.universe import UNIVERSE

FUTURES = [c for c in UNIVERSE if c.cls != "CRYPTO"]
N = 2900


def made_up_panel() -> dict:
    """43 futures, the VIX future and ten gauges with positive prices; every contract moves about 1000 dollars a day."""
    names = [c.sym for c in FUTURES] + [VX.sym] + list(GAUGES)
    p = make_panel(N, per_group=9, groups=6, seed=3)
    assert len(names) == len(p["sym"])
    low = np.nanmin(p["price"], axis=0)
    return p | {"sym": names, "cls": [c.cls for c in FUTURES] + ["VOL"] + ["GAUGE"] * len(GAUGES), "price": p["price"] - np.minimum(low, 0) * 1.2 + 40 * p["tick"],
                "mult": 25 / p["tick"]}


def made_up_quotes(days: pd.DatetimeIndex) -> dict:
    out = {}
    for i, t in enumerate(dict.fromkeys([*M.TOTAL_RETURN, *M.SHARES, *M.HOME.values(), "VFINX", *M.HOME_INDEX.values(), *M.LOOK, *M.SLOW, "SPY", "^IRX"])):
        close = 100 * np.exp(np.random.default_rng(100 + i).normal(0, 0.008, len(days)).cumsum())
        d = pd.DataFrame({k: close for k in ("open", "high", "low", "close")}, index=days).assign(dividend=0.0, split=1.0)
        if t == "^IRX":
            d[["open", "high", "low", "close"]] = 3.0
        d.iloc[20::63 if t == "VFINX" else 21, d.columns.get_loc("dividend")] = 0.5
        out[t] = d.iloc[i:]                     # each starts on its own day: series of the same length get the same junk from peek(), and their ratio none
    return out


@pytest.fixture(scope="module")
def market():
    """The made-up panel and quotes in place of the files, and paper trading in place of the simulator."""
    p = made_up_panel()
    quotes = made_up_quotes(p["dates"])
    move = pd.DataFrame(p["chg"], index=p["dates"], columns=p["sym"]) / (40 * p["tick"])

    def paper(table: pd.DataFrame, end: str, **settings) -> pd.DataFrame:
        return pd.DataFrame({"net": (table.fillna(0.0).shift(2) * move[table.columns]).sum(axis=1) / 1000})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lab, "load_panel", lambda stem: p)
        m.setattr(M, "load_panel", lambda stem: dict(p))
        m.setattr("src.cme.option_data.daily", lambda t: quotes[t])
        m.setattr(lab, "futures", paper)
        abroad = {c.sym: pd.DataFrame({k: p[k][:, i] for k in ("price", "chg", "carry")}, index=p["dates"]) for i, c in enumerate(M.BONDS.values())}
        m.setattr("src.cme.data.clean_market", lambda c, end: abroad[c.sym])
        yield quotes


@pytest.fixture(scope="module")
def world(market) -> M.Drivers:
    return M.Drivers()


def test_no_variant_looks_ahead(market):
    """Both parts, the engine's tables included; the days are the first of a month and the first of a year: on them the rules that act seldom act."""
    days = made_up_panel()["dates"]
    first = [d for d, new in zip(days[2300:], (days.month[1:] != days.month[:-1])[2299:]) if new]
    for cut in (first[1], next(d for d in first if d.month == 1)):
        (found,) = lab.peek(M.run, [str(cut.date())]).values()
        assert not [c for c in found if "did not reach" not in c]
        assert len(found) <= 2                  # these markets are independent: a rule that looks at a correlation or at a sign may stay as it was


def test_the_engine_gets_the_junk_of_a_peek_test_too(market, monkeypatch):
    """The classic mixes come from the engine. It read the true file even in a peek test, which therefore said nothing about the rules made of them."""
    cut = 2500
    true = M.World().classic
    monkeypatch.setattr(lab, "_junk_after", made_up_panel()["dates"][cut])
    monkeypatch.setattr(lab, "_junk_files", {})
    junk = M.World().classic
    for k, x in true.items():
        a, b = x[M.FUTURES].to_numpy(), junk[k][M.FUTURES].to_numpy()
        assert np.nansum(np.abs(a[:cut + 1])) > 0 and np.allclose(a[:cut + 1], b[:cut + 1], equal_nan=True) and not np.allclose(a[cut + 1:], b[cut + 1:], equal_nan=True)


def test_the_junk_gives_no_quote_to_a_market_without_a_price(market, monkeypatch):
    """The junk of the quote flags also hits markets that start later; the engine refuses a quoted day without a price."""
    p, cut = made_up_panel(), 2500
    j = p["sym"].index("TN")
    for k, nothing in (("price", np.nan), ("carry", np.nan), ("chg", 0.0), ("ok", 0.0), ("roll", 0.0)):
        p[k][:2700, j] = nothing
    monkeypatch.setattr(lab, "load_panel", lambda stem: p)
    monkeypatch.setattr(M, "load_panel", lambda stem: dict(p))
    true = M.Markets().tables["ok"]
    assert np.array_equal(true.to_numpy(), p["ok"])                             # the true flags are never touched
    monkeypatch.setattr(lab, "_junk_after", p["dates"][cut])
    monkeypatch.setattr(lab, "_junk_files", {})
    w = M.World()
    assert lab.prices()["ok"]["TN"].iloc[:2700].eq(0).all() and w.ok["TN"].iloc[:2700].eq(0).all()
    assert np.isfinite(w.classic["combo_trend"]["ZN"].iloc[-1])


def test_which_markets_can_be_held_is_the_same_in_python_and_in_the_engine(market, tmp_path):
    from src.cme import engine
    w = M.World()
    save_panel(w.panel, tmp_path / "p")
    engine.run("dump", panel=tmp_path / "p", what="live", out=tmp_path / "live")
    everything = M.Markets()
    assert np.array_equal(engine.read_table(tmp_path / "live") == 1, everything.live.to_numpy()) and w.live.equals(everything.live[M.FUTURES + ["VX"]])


def test_a_part_of_the_variants_is_the_same_as_all_of_them(market):
    some = ["bonds_stocks_63", "macro_mom"]
    x = M.run(names=some)
    assert list(x) == some and x.abs().sum().gt(0).all() and M.run(names=some[:1])["bonds_stocks_63"].equals(x["bonds_stocks_63"])


def test_run_gives_every_variant(market, world):
    every, wide, families = M.tables(world)
    assert set(wide) <= set(every) and set(sum(families, [])) <= set(wide) and not set(M.AVERAGES) & set(wide)
    assert not set(every) & set(M.RULES) and set(M.CANDIDATES) <= set(M.RULES) | {"macro_book_all_slow"} and M.TRIED >= len(M.RULES) + len(every) + 8


@pytest.mark.parametrize("driver", ["growth", "inflation", "tightening", "dollar", "appetite"])
def test_a_rising_driver_moves_each_class_the_right_way(world, driver):
    idea = "policy_mom" if driver == "tightening" else f"{driver}_mom"
    w = copy.copy(world)
    w.m = pd.DataFrame({k: float(k.startswith(driver)) for k in world.m}, index=world.days)
    held = M.momentum_ideas(w)[idea].iloc[-1]
    for c, signs in M.SIGNS.items():
        units = held[M.CLASSES[c]].fillna(0.0)
        assert np.sign(units.sum()) == signs.get(driver, 0) and (units * signs.get(driver, 0) >= 0).all(), c
    assert held[M.CLASSES["crops"] + M.CLASSES["meats"]].fillna(0.0).eq(0).all()


def test_strong_credit_buys_stocks_and_sells_notes(world):
    w = copy.copy(world)
    w.credit = pd.Series(0.2, index=world.days) + 0.1 * world.credit.fillna(0.0)
    held = M.stock_bond_ideas(w)["credit_leads"].iloc[-1].dropna()
    assert held["ES"] > 0 and held["ZN"] == -held["ES"] and held.drop(["ES", "ZN"]).eq(0).all()


def test_carry_from_a_frozen_neighbour_is_left_out():
    days = pd.bdate_range("2010-01-04", periods=300)
    price = pd.DataFrame({"A": 100 + np.random.default_rng(1).normal(0, 1, 300).cumsum()}, index=days)
    neighbour = price["A"] - 0.5 + np.random.default_rng(2).normal(0, 0.01, 300)
    neighbour.iloc[100:160] = neighbour.iloc[100]                               # nobody quotes it for three months
    kept = M.Drivers._fresh_carry(price, ((price["A"] - neighbour) * 4).to_frame("A"))[:, 0]
    assert np.isnan(kept[101:160]).all() and np.isfinite(kept[1:101]).all() and np.isfinite(kept[160:]).all()


def test_residual_takes_out_what_is_known_and_uses_yesterdays_regression():
    r = np.random.default_rng(5)
    x = pd.DataFrame(r.normal(size=(1500, 2)))
    e = pd.Series(r.normal(size=1500))
    y = 2 * x[0] - x[1] + e
    z = M.residual(y, x, 250)
    assert z.iloc[400:].corr(e.iloc[400:]) > 0.99
    y.iloc[-1] += 1000
    assert M.residual(y, x, 250).iloc[:-1].equals(z.iloc[:-1]) and M.residual(y, x, 250).iloc[-1] == pytest.approx(z.iloc[-1] + 1000)


def test_momentum_of_a_fund_with_stale_prices_is_not_exaggerated():
    """Moves that arrive in five small steps add up: against its own past months such a fund is as unremarkable as any other."""
    r = pd.Series(np.random.default_rng(6).normal(size=4000))
    stale = r.rolling(5).sum().fillna(0.0) / 5**0.5
    a, b = M.mom(r, (63, 126)), M.mom(stale, (63, 126))
    assert a.iloc[:125].isna().all() and a.abs().max() <= 2
    assert abs(b.iloc[500:].std() / a.iloc[500:].std() - 1) < 0.15 and a.iloc[500:].corr(b.iloc[500:]) > 0.95


def test_hedge_leaves_no_co_movement(world):
    book = world.hold({"energy": 1.0, "stocks": 0.5})
    z = world.z[world.sym].fillna(0.0)

    def co(t: pd.DataFrame, a: str) -> pd.Series:
        return (t.fillna(0.0) * M.slow(z.mul(z[a], axis=0), world.beta)).sum(axis=1).iloc[-500:]
    hedged = world.hedge(book)
    assert co(book, "ES").abs().min() > 0.01
    assert all(co(hedged, a).abs().max() < 1e-6 for a in ("ES", "ZN"))
    others = [s for s in world.sym if s not in ("ES", "ZN")]
    pd.testing.assert_frame_equal(hedged[others], book[others])


def test_common_movements_are_taken_out(world):
    live = world.live[world.sym].iloc[-1].to_numpy()
    keep, inverse = world.keep[-1], world.inverse[-1]
    assert np.allclose(keep @ keep, keep) and np.trace(keep[np.ix_(live, live)]) == pytest.approx(live.sum() - 5)
    # The mix by the inverse promises more for its risk than the signals themselves.
    s, inside = np.random.default_rng(7).normal(size=live.sum()), inverse[np.ix_(live, live)]
    c = np.linalg.inv(inside)
    assert s @ inside @ s / np.sqrt((inside @ s) @ c @ (inside @ s)) >= s @ s / np.sqrt(s @ c @ s)


def test_an_idea_does_not_come_back_from_a_pause_with_many_times_its_risk(world):
    on = pd.Series(1.0, index=world.days)
    on.iloc[1500:2500] = 0.0
    scale = world.unit(world.hold({"stocks": on}))["ES"] / world.hold({"stocks": 1.0})["ES"]
    assert scale.iloc[2501] == pytest.approx(scale.iloc[1499], rel=0.01) and 0.7 < scale.iloc[2501] < 1.4


def test_patience_is_the_average_of_a_month(world):
    t = world.hold({"bonds": pd.Series(np.random.default_rng(8).normal(size=N), index=world.days)})
    slow = world.patient(t)
    assert slow["ZN"].iloc[-1] == pytest.approx(t["ZN"].iloc[-21:].mean())
    assert slow["ZN"].diff().abs().sum() < 0.2 * t["ZN"].diff().abs().sum()


def test_yield_is_the_sum_of_the_last_payments(world, market):
    q = market["VFINX"]
    assert world.yields["VFINX"].iloc[-1] == pytest.approx(100 * 4 * 0.5 / q["close"].iloc[-1])
    assert world.yields["VWEHX"].iloc[-1] == pytest.approx(100 * 12 * 0.5 / market["VWEHX"]["close"].iloc[-1])


def test_settings_reach_the_world(market):
    w = M.Drivers(slow=(32, 63), beta=60, factors=120, history=1000)
    assert (w.slow, w.beta, w.factors, w.history) == ((32, 63), 60, 120, 1000)
    with pytest.raises(ValueError):
        M.Drivers(typo=1)


def test_an_old_file_is_refused_not_ignored(market, monkeypatch):
    """A fund that ends years before the futures would only make some ideas silent."""
    monkeypatch.setitem(market, "TIP", market["TIP"].iloc[:-60])
    with pytest.raises(ValueError, match="TIP ends"):
        M.Drivers()


def test_a_price_that_really_ends_later_does_not_use_up_the_one_test(world):
    w = copy.copy(world)
    w.end = "2020-06-30"
    with pytest.warns(UserWarning, match="ends"):
        w.too_short("it ends")


def test_old_and_absent_files_are_named_before_the_one_test(monkeypatch, tmp_path):
    def file(name: str, last: str, **more) -> None:
        (tmp_path / f"{name}.json").write_text(json.dumps({"chart": more | {"result": [{"timestamp": [int(pd.Timestamp(last).timestamp())]}]}}))
    monkeypatch.setattr("src.cme.option_data.raw_folder", lambda: tmp_path)
    assert {"SPY", "^FTSE", "TIP", "XLB"} <= set(M.missing("2015-12-31"))                              # nothing is there
    for t in M.missing("2015-12-31"):
        file(t.replace("^", "_"), "2015-12-31")
    assert M.missing("2015-12-31") == []
    file("_FTSE", "2014-05-01")
    file("TIP", "2014-05-01", locked_after="2014-05-01")                        # cut at the lock: the book completes it
    (tmp_path / "SPY.json").unlink()
    assert M.missing("2015-12-31") == ["^FTSE", "SPY"]


# ------------------------------------------------------------------------------------------------ part one, the rules
LONG = 3200


def rules_world() -> M.World:
    """A World of random walks with one common factor; trade() hands back the table instead of a back-test."""
    rng = np.random.default_rng(1)
    days, names = pd.bdate_range("1995-01-02", periods=LONG), M.FUTURES + ["VX", "_VIX", "_IRX", "_FVX", "_TNX", "_DX", "_SPX", "_HYG", "_IEF", "_LQD"]
    chg = pd.DataFrame(0.5 * rng.standard_normal((LONG, 1)) + rng.standard_normal((LONG, len(names))), days, names)
    w = M.World.__new__(M.World)
    w.days, w.price, w.ok = days, 500 + chg.cumsum(), chg * 0 + 1
    w.z = M.deviations(chg, w.ok)
    w.path = w.z.fillna(0).cumsum().where(w.z.ffill().notna())
    w.live = pd.DataFrame(True, days, M.FUTURES + ["VX"])
    w.index = pd.DataFrame({t: w.path[s] for t, s in zip([*M.HOME_INDEX.values(), *M.LOOK], M.FUTURES)})
    w.gauges = w._gauges()
    w.trade = lambda table, direct=True: table
    return w


def test_no_candidate_is_an_outer_setting_of_a_list_of_three():
    """Rule 3 of the lab: a setting is never picked because it was the best. The one in the middle is the usual one."""
    for name in M.CANDIDATES:
        family, _, n = name.rpartition("_")
        others = sorted(int(k.rpartition("_")[2]) for k in M.FIRST if k.rpartition("_")[0] == family)
        assert name not in M.FIRST or int(n) == others[len(others) // 2], name


def test_signs_of_bonds_stocks_and_of_the_policy_curve():
    w = rules_world()
    up, down = np.arange(LONG) * 0.1, -np.arange(LONG) * 0.1
    w.path["ZN"], w.path["ES"] = up, up
    x = M.bonds_stocks(w, 63).iloc[-1]
    assert x["ES"] > 0 > x["ZN"]
    w.path["_IRX"] = down
    x = M.policy_curve(w, 252).iloc[-1]
    assert x["ZF"] > 0 and np.isclose(x["ZF"], -x["ZB"])


def test_neutral_books_have_nothing_along_the_common_factors():
    w = rules_world()
    f = w.factors(3)
    out = f.without(np.random.default_rng(0).standard_normal((LONG, len(M.FUTURES))))
    t, on, V = f.parts[-1]
    assert np.allclose(out[t, on] @ V[:, :3], 0, atol=1e-10)
    market = np.ones(len(on)) / len(on) ** 0.5
    assert abs(V[:, 0] @ market) > 0.95                                   # the made-up common factor is found


def test_many_gauges_learn_a_true_link_and_only_that():
    w = rules_world()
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


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (M.run, M.neighbours):
        with pytest.raises(PermissionError):
            f("2019-01-31")
