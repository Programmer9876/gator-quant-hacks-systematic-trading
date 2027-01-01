"""Curves (src/cme/alpha/curves.py) on made-up markets: the traps of the raw files make no profit, no rule sees tomorrow, and the profit of a spread is that
of the same two contracts. First part 3 of the module, then parts 1 and 2."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme import engine
from src.cme.alpha import curves as C
from src.cme.data import daily_rows, save_panel
from src.cme.universe import BY_SYM, Contract

DAYS = pd.bdate_range("2000-01-03", periods=1900)
HOURS = [15, 16, 17, 18, 19, 20, 23]
END = str(DAYS[-1].date())
LABEL = lambda m: m // 12 * 10000 + (m % 12 + 1) * 100      # noqa: E731    months since year 0 -> yyyymm00


def raw(seed: int = 0, frozen: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """A file like those of the data set, and the true price of one month more. Months cost level + slope x months ahead, so a spread of
    one month is worth -slope. frozen = rows for which FORWARD shows the old contract's last price under the new contract's name."""
    rng, n = np.random.default_rng(seed), len(DAYS) * len(HOURS)
    t = (DAYS.repeat(len(HOURS)) + pd.to_timedelta(np.tile(HOURS, len(DAYS)), unit="h"))
    now = (t.year * 12 + t.month - 1).to_numpy()
    held, clock = now + 2 + (t.day >= 15), now + (t.day.to_numpy() - 1) / 31
    level, slope = 90 + np.cumsum(rng.normal(0, 0.15, n)), 0.3 + np.cumsum(rng.normal(0, 0.15, n))
    price = lambda m: np.round(level + slope * (m - clock - 2), 2)                  # noqa: E731
    d = pd.DataFrame({"CARRY": price(held - 1), "PRICE": price(held), "FORWARD": price(held + 1)}, index=t)
    for k, m in (("CARRY", held - 1), ("PRICE", held), ("FORWARD", held + 1)):
        d[k + "_CONTRACT"] = LABEL(m)
    age = d.groupby((d["FORWARD_CONTRACT"] != d["FORWARD_CONTRACT"].shift()).cumsum()).cumcount()
    first = d["FORWARD_CONTRACT"] == d["FORWARD_CONTRACT"].iloc[0]
    d["FORWARD"] = d["FORWARD"].where((age >= frozen) | first).fillna(d["FORWARD"].shift().where(age == 0)).ffill()
    d["PRICE_CONTRACT"] = d["PRICE_CONTRACT"].astype(int)
    return d.assign(ADJ=level), pd.Series(slope, index=t)


@pytest.fixture
def made_up(monkeypatch):
    """Three markets on made-up files and a fourth one that is not in the lab's panel; the lab's prices are the middle column."""
    files = {s: raw(i, frozen=25)[0] for i, s in enumerate(("NG", "HE", "CL", "SB"))}

    def prices(end):
        p = {k: {} for k in ("price", "chg", "ok")}
        for s, m in list(files.items())[:3]:
            x = m[m.index.hour == 20].set_axis(DAYS)
            p["price"][s], p["chg"][s], p["ok"][s] = x["PRICE"], x["ADJ"].diff().fillna(0.0), pd.Series(1.0, DAYS)
        p["price"]["_IRX"] = pd.Series(3.0, DAYS)
        return {k: (lab._spoil(pd.DataFrame(v)) if k != "ok" else pd.DataFrame(v)).loc[:end] for k, v in p.items()}
    monkeypatch.setattr(C, "MARKETS", [BY_SYM[s] for s in ("NG", "HE", "CL")])
    monkeypatch.setattr(C, "OTHERS", [c for c in C.OTHERS if c.sym == "SB"])
    monkeypatch.setattr(C, "_file", lambda c, path: files[c.sym])
    monkeypatch.setattr(C, "half_spread", lambda c: c.tick)
    monkeypatch.setattr(lab, "prices", prices)
    C._book.cache_clear()
    yield files
    C._book.cache_clear()


# ------------------------------------------------------------------------------------------------ quotes
def test_a_placeholder_is_no_quote():
    m, slope = raw(1, frozen=30)
    q = C.legs(m, daily_rows(m), "PRICE", "FORWARD")
    truth = -slope[slope.index.hour <= 20].groupby(lambda t: t.normalize()).apply(lambda s: s.iloc[-4:].median())
    wrong = (q["s"] - truth).abs() > 0.05
    x = C.check(q.assign(file=0, slot=1), 0.01, pd.Series(0.3, DAYS)).set_index("day").sort_index()
    assert wrong.sum() > 200                                    # the file is full of them ...
    assert not (x["good"] & wrong).any() and x["good"][~wrong].mean() > 0.95
    first = x.groupby("pid").head(1)
    assert first["d"].isna().all()                              # ... and a new pair of contracts brings no profit by its name
    for _, p in x[x["good"]].groupby("pid"):
        assert p["d"].sum() == pytest.approx(p["s"].iloc[-1] - p["s"].iloc[0])


def test_one_leg_asleep_and_copies_are_no_quotes():
    n = 40
    near = 50 + np.arange(n) * 0.3
    q = pd.DataFrame({"near": near, "far": near - 1, "s": 1.0, "cn": 20000300.0, "cf": 20000400.0, "file": 0, "slot": 0}, index=DAYS[:n])
    q.iloc[20, 1] = q.iloc[19, 1]                               # the far leg sleeps for a day
    q.iloc[30:32, 0] = q.iloc[30:32, 1]                         # a copy of the other leg for two days
    good = C.check(q, 0.01, pd.Series(0.3, DAYS))["good"]
    assert np.flatnonzero(~good).tolist() == [0, 20, 31]


def test_out_before_the_month_of_delivery():
    days = pd.DatetimeIndex(["2008-08-29", "2008-09-02"])
    assert C.days_left(days, pd.Series([20080900.0, 20080900.0])).tolist() == [3, -1]


# ------------------------------------------------------------------------------------------------ the book
def test_two_prices_of_different_days_are_not_traded(made_up):
    true, late = C.book(END), C.book(END, late=1)
    old = slice(700, None)
    assert true.live[old].mean() > 0.9 and late.live[old].mean() < 0.1
    easy = -np.nan_to_num(late.z[:-1]) * np.nan_to_num(late.z[1:])                    # "buy what fell": a gold mine that nobody can dig
    assert easy[old].mean() > 0.3 and abs((np.nan_to_num(true.z[:-1]) * np.nan_to_num(true.z[1:]))[old].mean()) < 0.1


def test_a_market_that_is_not_in_the_panel(made_up):
    m, w = made_up["SB"], C.book(END, world=True)
    assert w.cols == ["NG1", "NG2", "HE1", "HE2", "CL1", "CL2", "SB1", "SB2"] and w.live[700:, 6:].mean() > 0.9
    p = C.price_of(C.OTHERS[0], END, DAYS)
    own = m[m.index.hour == 23].set_axis(DAYS)
    same = own["PRICE_CONTRACT"].eq(own["PRICE_CONTRACT"].shift())
    pd.testing.assert_series_equal(p["chg"][same], own["PRICE"].diff()[same], check_names=False, check_freq=False)      # within a contract: its own change
    assert p["ok"].all() and p["chg"].abs().max() < 5            # and no jump from one contract to the next


def test_no_rule_sees_tomorrow(made_up, monkeypatch):
    def everything():
        C._book.cache_clear()
        b, w = C.book(END), C.book(END, world=True)
        h, first = C.hedged(b), C.forecasts(b)
        out = first | C.hedged_forecasts(h, b) | {k: f for k, (f, _) in C.second_list(b, h, first).items()} | C.third_list(b, first) | C.learned_plans(b, "learned") | C.learned_plans(w, "world")
        return out | {k: f.to_numpy() for k, f in C.outright_list(b).items()}
    a = everything()
    monkeypatch.setattr(lab, "_junk_after", DAYS[1500])
    z = everything()
    changed = 0
    for k in a:
        np.testing.assert_array_equal(a[k][:1501], z[k][:1501], err_msg=k)
        changed += not np.array_equal(a[k][1501:], z[k][1501:], equal_nan=True)
    assert changed > 30                                         # the junk did arrive


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (C.run, C.book, C.panel):
        with pytest.raises(PermissionError):
            f("2019-01-31")


# ------------------------------------------------------------------------------------------------ the simulator
def random_book(T: int, N: int, seed: int = 3) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    vol = np.array([0.02, 1.5, 0.4, 3.0, 0.1])[:N]
    ok = rng.random((T, N)) > 0.03
    ok[0] = True
    total = np.cumsum(rng.normal(0, 1, (T, N)) * vol, axis=0)
    seen = pd.DataFrame(np.where(ok, total, np.nan)).ffill().to_numpy()
    d = np.vstack([np.full(N, np.nan), np.where(ok[1:], seen[1:] - seen[:-1], np.nan)])
    none = np.zeros((T, N))
    return SimpleNamespace(days=pd.bdate_range("1993-01-04", periods=T), cols=[f"X{j}" for j in range(N)], sym=list("ABCDE")[:N], grp=["ENERGY", "ENERGY", "GRAINS", "MEATS", "VOL"][:N],
                           slot=np.ones(N, int), mult=np.array([42000, 500, 4000, 500, 10000.0])[:N], fee=np.full(N, 3.0), hs=np.array([2e-4, 0.05, 0.005, 0.05, 0.002])[:N], extra=0.0, d=d,
                           chg=np.nan_to_num(d), new=none > 0, kept=none > 0, partner=np.full(N, -1), h2=none, hn=none, gap=none + 1, good=ok, ok=ok, pid=none)


def test_same_numbers_as_the_engine(tmp_path, monkeypatch):
    """Without a change of contracts a spread is a future like any other: the C++ engine must find the same profits and costs."""
    if engine.binary(build=False) is None:
        pytest.skip("cme_engine is not built")
    monkeypatch.setattr(C, "NOISE_LUCK", 9)                     # the engine knows no cost of bouncing quotes
    T, N = 2000, 5
    b = C._tradable(random_book(T, N))
    f = 20 * np.tanh(np.cumsum(np.random.default_rng(5).normal(0, 3, (T, N)), axis=0) / 20)
    mine = C.simulate(f, b, start="1993-01-04")
    # One commission that holds the whole cost of a spread, no half-spread.
    p = {"dates": b.days, "sym": b.sym, "cls": b.grp, "price": np.cumsum(b.chg, axis=0) + 500, "chg": b.chg, "carry": np.zeros((T, N)), "ok": b.ok.astype(float), "roll": np.zeros((T, N)),
         "mult": b.mult, "tick": 2 * b.hs, "fee": 2 * b.fee + b.hs * b.mult, "hs": np.zeros(N)}
    save_panel(p, tmp_path / "p")
    engine.write_table(tmp_path / "x", f)
    engine.run("sim", panel=tmp_path / "p", forecast=tmp_path / "x", out=tmp_path / "r", **{"from": "19930104"})
    r = pd.read_csv(tmp_path / "r.csv", index_col=0)
    r = r.set_axis(pd.to_datetime(r.index.astype(str))).reindex(mine.index)
    assert mine["cost"].sum() > 0.01 and mine["net"].std() > 0.004
    for k in ("net", "gross", "cost"):
        np.testing.assert_allclose(mine[k], r[k], atol=1e-12, err_msg=k)


def test_a_pair_that_moves_up_is_not_paid_for():
    """On day 800 the names change. Kept: the second pair becomes the first one, so one place is closed and one opened. Not kept: both are."""
    T, paid = 1000, []
    for kept in (True, False):
        b = random_book(T, 2)
        b.grp, b.mult, b.fee, b.hs = ["ENERGY"] * 2, np.array([500.0, 500.0]), np.zeros(2), np.array([0.05, 0.05])
        b.d, b.ok = np.where(np.arange(T)[:, None] > 0, np.random.default_rng(1).normal(0, 1.5, (T, 2)), np.nan), np.ones((T, 2), bool)
        b.good, b.chg = b.ok, np.nan_to_num(b.d)
        b.pid = np.where(np.arange(T)[:, None] < 800, [0.0, 1.0], [1.0, 2.0])
        b.new, b.kept = b.new.copy(), b.kept.copy()
        b.new[800] = True
        if kept:
            b.partner, b.kept[800, 0] = np.array([1, -1]), True
        r = C.simulate(np.full((T, 2), 10.0), C._tradable(b), start="1993-01-04", buffer=100.0)
        assert b.live[700:].all() and r["cost"].iloc[700:799].sum() == 0
        paid.append(r["cost"].loc[b.days[800]:].sum())
    assert paid[0] == pytest.approx(paid[1] / 2, rel=0.15)


def test_costs_and_delay_count():
    b = C._tradable(random_book(1500, 3))
    f = np.where(np.arange(1500)[:, None] // 20 % 2, 10.0, -10.0) * np.ones((1, 3))
    one, two, late = (C.simulate(f, b, start="1993-01-04", **k) for k in ({}, {"cost": 2}, {"lag": 2}))
    np.testing.assert_allclose(two["cost"], 2 * one["cost"], rtol=1e-12)
    np.testing.assert_allclose(one["net"], one["gross"] - one["cost"], atol=1e-15)
    assert not np.allclose(one["gross"].iloc[1:], late["gross"])


# ------------------------------------------------------------------------------------------------ plans and calendars
def test_once_asks_a_pair_only_once():
    T = 100
    b = SimpleNamespace(ok=np.ones((T, 2), bool), live=np.ones((T, 2), bool), new=np.zeros((T, 2), bool), kept=np.zeros((T, 2), bool), partner=np.array([1, -1]))
    b.new[30], b.kept[30, 0] = True, True
    f = np.arange(T)[:, None] * np.ones((1, 2))
    x = C.once(f, b, every=60)
    assert (x[:30] == 0).all()
    assert (x[30:61, 0] == 0).all() and x[61, 0] == 61          # moved from the second place on day 30, renewed when it was 60 days old
    assert (x[30:91, 1] == 30).all() and x[91, 1] == 91


def test_a_plan_trades_only_when_it_pays():
    T, H = 5, 10
    b = SimpleNamespace(live=np.ones((T, 1), bool), ok=np.ones((T, 1), bool), new=np.zeros((T, 1), bool), kept=np.zeros((T, 1), bool), partner=np.array([-1]), sig=np.ones((T, 1)),
                        mult=np.ones(1), side=np.full((T, 1), 0.4))
    flat = lambda g: np.full((T, 1, H), g)                                           # noqa: E731
    assert (C.plan(flat(0.07), b, risk=0.0) == 0).all()         # 10 days x 0.07 = 0.70 do not pay for two trades of 0.40
    assert (C.plan(flat(0.09), b, risk=0.0) == 20).all()        # 0.90 do, and without a price of risk the position is the largest one
    assert (C.plan(flat(-0.09), b, risk=0.0) == -20).all()
    assert (C.plan(flat(0.2), b, risk=0.2)[0] == 5).all()       # 10 x (0.2 x p - 0.1 x p^2) - 0.8 x p is largest at p = 0.6, and 0.5 is next to it on the grid


def test_index_funds_calendar_reaches_the_end_of_2026():
    year, month = np.repeat(np.arange(1990, 2027), 12), np.tile(np.arange(1, 13), 37)
    for sym, letters in C.GSCI.items():
        held = C.index_contract(sym, year, month)
        assert len(letters) == 12 and (held >= year * 12 + month - 1).all() and (np.diff(held) >= 0).all(), sym
    k = C.calendar(pd.DatetimeIndex(["2026-12-01", "2026-12-31"]))
    assert k.no.tolist() == [1, 23] and k.left.tolist() == [22, 0]


# ------------------------------------------------------------------------------------------------ parts 1 and 2
MAR, JUN, SEP, DEC = 20100300, 20100600, 20100900, 20101200


def rows(*r) -> pd.DataFrame:
    """Each row: price, contract, carry, contract, forward, contract. An evening with other prices goes before them: a contract counts only once it has moved."""
    cols = ["PRICE", "PRICE_CONTRACT", "CARRY", "CARRY_CONTRACT", "FORWARD", "FORWARD_CONTRACT"]
    r = [tuple(v + 1 if k % 2 == 0 else v for k, v in enumerate(r[0])), *r]
    return pd.DataFrame(r, columns=cols, index=pd.bdate_range("2010-01-04", periods=len(r))).astype(float)


def test_profit_is_that_of_the_same_contracts_through_a_roll():
    x = rows((100, MAR, 103, JUN, 103, JUN), (101, MAR, 103.5, JUN, 103.5, JUN), (105, JUN, 102, MAR, 107, SEP), (106, JUN, np.nan, MAR, 107.5, SEP))
    s = C.spread_market(x, 0.1)
    assert s["level"].tolist() == [-3, -2.5, -3, -1.5]
    assert s["chg"].tolist() == pytest.approx([0, 0.5, -0.5, 0])           # the last night: A has no quote, B - C is a new pair
    assert s["roll"].tolist() == [0, 0, 0, 1] and s["lost"].tolist() == [0, 0, 0, 1]
    assert s["slope"].iloc[0] == pytest.approx(-12)


def test_an_old_leg_is_no_quote_and_its_move_is_booked_later():
    x = rows((100, MAR, 103, JUN, 103, JUN), (104, MAR, 103, JUN, 103, JUN), (104.5, MAR, 107.5, JUN, 107.5, JUN))
    s = C.spread_market(x, 0.1)
    assert len(s) == 2 and s["chg"].tolist() == [0, 0]                     # not +4 and then -4
    quiet = rows((100, MAR, 103, JUN, 103, JUN), (100.1, MAR, 103, JUN, 103, JUN))
    assert len(C.spread_market(quiet, 0.1)) == 2                      # one tick is no contradiction


def test_the_last_price_of_another_contract_under_a_new_name_is_no_quote():
    """Gasoline, 3 October 2011: the far column had shown 2.74 for days, then the first real price of its contract, 2.42. No spread earned these 32 cents."""
    x = rows((101, JUN, 102, MAR, 99, SEP), (101, JUN, 102, MAR, 130, DEC), (101.1, JUN, 102.1, MAR, 130, DEC), (100, JUN, 101, MAR, 98, DEC), (100.5, JUN, 101.5, MAR, 98.7, DEC))
    s = C.spread_market(x, 0.1, legs=3)
    assert s["chg"].abs().max() < 1 and x.index[2] not in s.index and x.index[4] in s.index
    assert s["level"].iloc[-1] == pytest.approx(101.5 - 201 + 98.7, abs=1.0)


def test_butterfly_weights_and_profit():
    x = rows((100, JUN, 98, MAR, 103, SEP), (101, JUN, 98.5, MAR, 103.5, SEP))
    s = C.spread_market(x, 0.1, legs=3)
    assert s["level"].iloc[0] == pytest.approx(98 - 200 + 103) and s["chg"].iloc[1] == pytest.approx(0.5 - 2 + 0.5)
    assert s["slope"].iloc[0] == pytest.approx(-8) and s["slope2"].iloc[0] == pytest.approx(-12)


def made_up_pairs(n: int = 1500, k: int = 6, seed: int = 3) -> dict:
    rng, days = np.random.default_rng(seed), pd.bdate_range("2006-01-02", periods=n)
    per = []
    for _ in range(k):
        chg = rng.normal(0, 0.2, n)
        level = np.cumsum(chg)
        roll = np.zeros(n)
        roll[40::60] = 1
        per.append(pd.DataFrame({"level": level, "chg": chg, "slope": 4 * level, "slope2": 2 * level + rng.normal(0, 1, n), "near": 50 + np.cumsum(rng.normal(0, 1, n)), "roll": roll, "lost": 0.0}, days))
    cls = ["ENERGY", "GRAINS", "METALS", "MEATS", "RATES", "VOL"]
    return C.assemble(per, [Contract(f"S{i}", "", "", cls[i % 6], 1000, 0.01, 2.5, "") for i in range(k)], [0.01] * k)


def test_simulator_by_hand():
    p = made_up_pairs(k=1)
    want = pd.DataFrame(1.0, p["chg"].index, p["chg"].columns)
    r, dear = C.simulate_pairs(want, p), C.simulate_pairs(want, p, cost=2, slack=0.25)
    assert r["gross"].equals(dear["gross"]) and np.allclose(dear["cost"], 2 * r["cost"]) and r["cost"].sum() > 0
    assert r["gross"].std() * 252**0.5 == pytest.approx(0.10, rel=0.15)
    first = np.flatnonzero(r["cost"])[0]
    assert r["gross"].iloc[:first + 1].eq(0).all()                         # nothing is earned before the first order is filled
    with lab.stressed(cost=2, delay=1):
        s = C.simulate_pairs(want, p)
    assert np.flatnonzero(s["cost"])[0] == first + 1


def test_perfect_foresight_of_the_same_day_earns_nothing_and_of_the_day_after_a_lot():
    p = made_up_pairs()
    same = C.simulate_pairs(np.sign(p["chg"]), p, cost=0, slack=0)["net"]
    ahead = C.simulate_pairs(np.sign(p["chg"].shift(-2)), p, cost=0, slack=0)["net"]
    assert abs(lab.regression(same.to_numpy(), np.empty((len(same), 0)))[0][0] / same.std() * 252**0.5) < 1.5
    assert ahead.mean() / ahead.std() * 252**0.5 > 10


def test_no_signal_reads_the_future():
    p, f = made_up_pairs(), made_up_pairs(seed=4)
    cut = 1000
    a = C.futures_wants(p, f)
    q, g = ({k: v.copy() for k, v in x.items()} for x in (p, f))
    for x in (q, g):
        for k in ("level", "chg", "slope", "slope2", "near"):
            x[k].iloc[cut:] = x[k].iloc[cut:] * -7 + 3
    b = C.futures_wants(q, g)
    assert len(a) > 30
    for k in a:
        pd.testing.assert_frame_equal(a[k][0].iloc[:cut], b[k][0].iloc[:cut], obj=k)
        x, y = C.simulate_pairs(*a[k][:2])["net"], C.simulate_pairs(*b[k][:2])["net"]
        assert np.allclose(x.iloc[:cut], y.iloc[:cut], atol=1e-15), k


def test_bouncing_quotes_are_not_trusted():
    p = made_up_pairs(k=2)
    noise = np.random.default_rng(1).normal(0, 1, len(p["chg"]))
    p["chg"]["S0"] += np.diff(noise, prepend=0.0)                          # quotes of unequal moments: the error comes back the next day
    t = C.trusted(p["chg"], p["ok"]).iloc[600:]
    assert not t["S0"].any() and t["S1"].all()


def test_calendar():
    k = C.calendar(pd.DatetimeIndex(["2010-03-01", "2010-03-05", "2010-03-08", "2010-03-31"]))
    assert k.no.tolist() == [1, 5, 6, 23] and k.left.tolist() == [22, 18, 17, 0]


def test_hedge_finds_the_weights():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (400, 2)), columns=["a", "b"])
    h = C.hedge(0.5 * X["a"] - 2 * X["b"], X)
    assert np.allclose(h.iloc[100:], [0.5, -2])


# ------------------------------------------------------------------------------------------------ both groups: junk, dials and files
def test_the_junk_of_a_peek_test_reaches_the_raw_prices_of_the_pairs(made_up, monkeypatch):
    """The quotes are made junk before any rule about quotes sees them; up to the last hour of the day of the test nothing may change."""
    monkeypatch.setattr(C, "markets", lambda: [BY_SYM[s] for s in ("NG", "HE", "CL")])
    cut = DAYS[1500]
    a = {n: C.panel(END, n) for n in (2, 3)}
    raw_true = C._raw(BY_SYM["NG"], None, END)
    monkeypatch.setattr(lab, "_junk_after", cut)
    z = {n: C.panel(END, n) for n in (2, 3)}
    raw_junk = C._raw(BY_SYM["NG"], None, END)
    late = raw_true.index.normalize() > cut
    for k in ("CARRY", "PRICE", "FORWARD"):
        assert (raw_true[k] == raw_junk[k])[~late].all() and (raw_true[k] != raw_junk[k])[late].mean() > 0.99
    first, second = (raw_junk.loc[late, "PRICE"] / raw_true.loc[late, "PRICE"], raw_junk.loc[late, "CARRY"] / raw_true.loc[late, "CARRY"])
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.05          # other junk in every column, or their spread would keep its sign
    for n in (2, 3):
        for k in ("level", "chg", "slope", "near"):
            pd.testing.assert_frame_equal(a[n][k].loc[:cut], z[n][k].loc[:cut])
            assert not np.allclose(a[n][k].loc[cut:].iloc[1:].fillna(0), z[n][k].loc[cut:].iloc[1:].reindex(a[n][k].loc[cut:].index[1:]).fillna(0))


def test_the_dials_of_the_lab_work_in_both_simulators_and_positions_are_noted(monkeypatch):
    b = C._tradable(random_book(1500, 3))
    f = np.where(np.arange(1500)[:, None] // 20 % 2, 10.0, -10.0) * np.ones((1, 3))
    p = made_up_pairs()
    want = pd.DataFrame(1.0, p["chg"].index, p["chg"].columns)
    noted = []
    monkeypatch.setattr(lab, "_note", noted.append)
    for run, slow in ((lambda **k: C.simulate(f, b, start="1993-01-04", **k), {"lag": 2}), (lambda **k: C.simulate_pairs(want, p, **k), {"lag": 2})):
        with lab.stressed(cost=2, delay=1):
            hard = run()
        pd.testing.assert_frame_equal(hard, run(cost=2, **slow))
    assert len(noted) == 4 and noted[0].shape == f.shape and noted[2].shape == want.shape


def test_a_market_without_a_file_or_before_its_first_day_is_empty(monkeypatch):
    monkeypatch.setattr(C, "_file", lambda c, path: raw(0)[0])
    early = str((DAYS[0] - pd.Timedelta(days=30)).date())
    c = BY_SYM["NG"]
    p = C.price_of(c, early, DAYS[:5])
    assert p["ok"].eq(0).all() and p["chg"].eq(0).all() and p["price"].isna().all()
    assert C.market(c, early, DAYS[:5]) == [] and len(C._pairs(c, early, 2)) == 0


def test_a_newer_file_takes_over_and_the_change_is_paid(monkeypatch):
    """From the day in SWITCH on the rows come from the newer file; the first evening of the new one counts as a change of contracts."""
    m, c, switch = raw(0)[0], C.VX, DAYS[1000]
    newer = m.assign(**{k: m[k] + 5.0 for k in ("CARRY", "PRICE", "FORWARD", "ADJ")})
    monkeypatch.setattr(C, "SWITCH", {"VX": str(switch.date())})
    monkeypatch.setattr(C, "newer_file", lambda c: "newer")
    monkeypatch.setattr(C, "_file", lambda c, path: newer if path else m)
    s, p = C._pairs(c, END, 2), C.price_of(c, END, DAYS)
    assert s.index.is_unique and s["roll"].loc[DAYS[1001]] == 1.0
    assert s["near"].loc[DAYS[1001]] > 5 + m["CARRY"].loc[:switch].iloc[-1] - 3
    assert p["price"].iloc[1001] - p["price"].iloc[1000] > 3 and p["chg"].abs().iloc[1001] < 3      # the jump between the files is no profit
    monkeypatch.setattr(C, "newer_file", lambda c: None)
    assert C._pairs(c, END, 2).index[-1] == switch               # without the newer file the market ends there


def test_the_book_is_told_which_newer_files_are_missing(monkeypatch):
    """Without them VX and SR3 just end, and the only test of the locked years would be made without them."""
    monkeypatch.setattr(C, "newer_file", lambda c: None)
    assert C.missing("2024-03-28") == ["SR3", "VX"] and C.missing("2017-06-30") == ["SR3"] and C.missing("2016-12-30") == []
    monkeypatch.setattr(C, "newer_file", lambda c: "there")
    assert C.missing("2024-03-28") == []


def test_eleven_markets_have_the_terms_of_the_shared_list():
    own = {c.sym: c for c in C.OTHERS}
    assert len(own) == 20 and own["SW"].since == "1994-01-01" and own["EBM"].since == "2007-01-01"
    assert own["CCL"].mult == 16 and own["RS"].mult == 17 and own["BZ"].mult == 1000 and own["V2X"].mult == 120
    assert {c.sym for c in C.OTHERS if c.cls == "SOFTS"} == {"CC", "CCL", "KC", "RC", "CT", "SB", "SW", "OJ"}


def test_a_row_of_a_spread_does_not_change_when_later_days_arrive():
    """The cost of a roll used to stand on the last evening before it, where nobody knew of it yet."""
    m = raw(3, frozen=25)[0]
    x = daily_rows(m[m.index < DAYS[150]])
    for n in (2, 3):
        whole = C.spread_market(x, 0.01, n)
        assert whole["roll"].sum() > 3
        for t in range(20, len(x), 7):
            part = C.spread_market(x.iloc[:t], 0.01, n)
            pd.testing.assert_frame_equal(part, whole.loc[:x.index[t - 1]], check_freq=False)


def test_the_season_does_not_know_which_coming_days_are_holidays(made_up):
    b = C.book(END)
    gone = np.isin(np.arange(len(DAYS)), [1612, 1620, 1621, 1640])
    half = lambda keep: SimpleNamespace(days=b.days[keep], sym=b.sym, **{k: getattr(b, k)[keep] for k in ("near_month", "far_month", "z", "d")})      # noqa: E731
    now = np.arange(len(DAYS)) < 1610
    a, z = C.season_curve(half(~gone)), C.season_curve(half(now))
    assert np.abs(z).max() > 0
    np.testing.assert_array_equal(a[:1610], z)
