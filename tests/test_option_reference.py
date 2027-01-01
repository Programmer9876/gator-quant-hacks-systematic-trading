"""
The C++ option simulator (opt_sim.cpp) against the second version of its rules (src/cme/option_reference.py), day by day on made-up chains with
holes: days without a chain, expiries and single quotes that are missing, bids of zero, expiries dated on a Saturday, dividends, holidays.
"""
import math
import subprocess
from functools import cache

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, option_data as od, option_reference as ref

SPECS = [
    "legs=-1P:d30 dte=30",
    "legs=-1P:d20,-1C:d20 dte=45 exit=21",
    "legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=10 tp=50 sl=200",
    "legs=-1C:atm@20,+1C:=@50",
    "legs=+1P:m95,-1C:free dte=40 exit=5",
    "legs=-1P:d30 dte=40 exit=5 ladder=3",
    "stock=1 legs=-1C:d30 dte=30 if=vix>15",
    "legs=-1P:atm,-1C:atm dte=30 hedge=daily",
    "legs=-1P:atm,-1C:atm dte=30 hedge=0.1",
    "legs=-1P:atm dte=30 calm=18 while=vix<20",
    "stock=1 legs=-1C:m97 dte=30 monthly",
    "legs=-1P:atm size=4 dte=30 M",
    "stock=1 legs=+1P:m95 dte=30 monthly",
    "stock=1.6",
    "legs=+1C:d60 dte=20",
    "stock=1 legs=+1P:m95,-1P:-10,-1C:free dte=60 exit=20",
    "legs=-1P:d5 dte=7",
    "legs=-1P:d30,+2P:d10 dte=45 exit=10",
    "stock=1 legs=-1P:d25,+2P:d10 dte=60 exit=30 M",
    "legs=-1P:atm size=6 dte=30 M",
    "legs=-1P:d30,-1C:d30 size=5 dte=30 hedge=daily M",
    "stock=1 legs=-1C:m97 dte=7 hedge=daily",
    "legs=+1C:d80@120,-1C:d30@30 dte=30",
    "legs=-1C:m95 dte=45 tp=30 sl=100 ladder=4",
    "stock=0.5 legs=-1P:d30,+1P:d15 size=3 dte=45 exit=21 ladder=2 while=vix<22 M",
    "legs=-1C:d40 size=3 dte=30 hedge=0.2 M",
    "stock=1 legs=+1P:atm,-1C:atm dte=30",
    "legs=-1P:atm size=6 dte=30 tp=60 sl=150 ladder=2 M",
    "legs=-1P:m103@33,+2C:atm@28 dte=30",
    "legs=-1P:d30,-1C:d30 size=8 dte=30 tp=40 sl=150 hedge=0.2 M",
    "legs=-1P:d30,-1C:d30 size=8 dte=30 tp=40.1 sl=150.1 hedge=0.2 M",
    "stock=3 legs=-1C:d30 dte=30 M",
    "legs=-1P:atm size=5 dte=20 hedge=0.2 M",
    "legs=-1P:d30,-1C:d30 size=5 dte=30 hedge=daily S",
    "stock=2 legs=-1P:atm,+1P:-5 size=6 dte=30 ladder=2 S",
    "legs=-1P:atm,-0.5C:atm size=3 dte=20 tp=50 M W",
    "stock=1 legs=+1P:m95,-1C:free dte=40 exit=5 ladder=2 W",
    "stock=0.5 legs=-1C:d30 dte=30 ladder=2; y: stock=0.5 legs=-1P:atm,-1C:= dte=20 hedge=daily size=2",
    "legs=-1P:d25,+1P:-5 size=4 dte=45 exit=10 ladder=4; y: legs=-1C:atm@20,+1C:=@50 size=3 hedge=0.1; z: legs=+1P:d25 dte=60 M",
]


@pytest.fixture(scope="module", autouse=True)
def program() -> None:
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and there is no bash or g++ here to build it")


def made_up(seed: int, T: int = 300, rate: float = 0.02) -> dict:
    """The arrays of option_data.build for a fund near 100 with a smile, weekly expiries and a dividend every quarter."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-06-02", periods=T)
    days = days[rng.random(T) > 0.03]
    vol, S, col, rows = 0.18, 100.0, {k: [] for k in od.DAY_COLUMNS}, []
    for t, d in enumerate(days):
        vol = max(0.08, vol + 0.05 * (0.18 - vol) + 0.012 * rng.normal())
        gift = 0.6 if t % 63 == 40 else 0.0
        S = round(S * math.exp(0.0003 + vol / 15.87 * rng.normal()) - gift, 2)
        now = {"dividend": gift, "rate": rate + 0.01 * math.sin(t / 90), "vix": 100 * vol, "vix3m": 50 * vol + 9} | dict.fromkeys(("open", "high", "low", "close"), S)
        for k in od.DAY_COLUMNS:
            col[k].append(now.get(k, 20.0))
        if rng.random() < 0.01:
            continue
        friday = d + pd.Timedelta(days=4 - d.day_of_week)
        for week in (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17):
            end = friday + pd.Timedelta(weeks=week)
            years = (end - d).days / 365
            if rng.random() < 0.01:
                continue
            D = math.exp(-now["rate"] * years)
            name = end + pd.Timedelta(days=int(end < pd.Timestamp("2015-02-01") and ref.is_monthly(int(end.strftime("%Y%m%d")))))
            for K in range(int(S * 0.75), int(S * 1.25) + 1):
                sd = vol * (1 - 1.2 * math.log(K / S)) * math.sqrt(years)
                for put in (0, 1):
                    p = ref.black(S / D, K, sd, D, bool(put))
                    half = 0.01 + 0.012 * p
                    if rng.random() > 0.01 and p + half >= 0.012:
                        rows.append((t, int(name.strftime("%Y%m%d")), K * 1000, put, round(1e4 * max(0.0, math.floor(100 * (p - half)) / 100)), round(1e4 * math.ceil(100 * (p + half)) / 100)))
    return arrays(pd.DataFrame(col, index=pd.DatetimeIndex(days, name="date")), rows)


def arrays(days: pd.DataFrame, rows: list) -> dict:
    q = pd.DataFrame(rows, columns=["row", "expiry", "strike", "put", "bid", "ask"]).sort_values(["row", "expiry", "put", "strike"])
    return {"sym": "MADE", "days": days, "first": np.r_[0, np.cumsum(np.bincount(q["row"], minlength=len(days)))],
            **{k: q[k].to_numpy("<i4") for k in ("expiry", "strike", "put", "bid", "ask")}, "oi": np.full(len(q), 5, "<i4"), "volume": np.full(len(q), 5, "<i4")}


def flat(quotes: list, days: int = 5, rate: float = 0.036) -> dict:
    """A fund that stays at 100. quotes: (day of the last trade, C or P, strike, bid, ask), the same every day."""
    index = pd.bdate_range("2018-01-02", periods=days, name="date")
    table = pd.DataFrame({k: 100.0 for k in od.DAY_COLUMNS}, index=index).assign(dividend=0.0, rate=rate, vix=20.0)
    return arrays(table, [(t, int(index[e].strftime("%Y%m%d")), int(k * 1000), int(c == "P"), round(b * 1e4), round(a * 1e4)) for t in range(days) for e, c, k, b, a in quotes if t <= e])


@cache
def chain_of(seed: int) -> tuple[dict, ref.Chain]:
    c = made_up(seed)
    return c, ref.Chain(c)


def both(chain: dict, spec: str, folder, margin: str = "none", parsed: ref.Chain | None = None, whole: bool = False, **settings):
    od.save(chain, folder / "c")
    engine.run("options", "book", *(["whole"] if whole else []), chain=folder / "c", specs=f"x: {spec}", out=folder / "r", margin=margin, threads=1, **settings)
    e = engine.read_series(f"{folder}/r_days.csv").rename(columns=lambda c: c.removeprefix("book."))
    e["excess"] = engine.read_series(f"{folder}/r.csv")["book"]
    mine, trades = ref.simulate(parsed or ref.Chain(chain), f"x: {spec}", margin=margin, whole=whole, **settings)
    return mine.set_axis(e.index), trades, e, pd.read_csv(f"{folder}/r_trades.csv")


@pytest.mark.parametrize("spec", SPECS)
def test_every_day_is_the_same(spec, tmp_path, lag=1):
    seed, whole, text = 11 + SPECS.index(spec) % 3, spec.endswith(" W"), spec.removesuffix(" W")               # W: whole contracts, M and S: margin of a broker or an exchange
    margin = {"M": "broker", "S": "scan"}.get(text[-1], "none")
    mine, trades, e, theirs = both(chain_of(seed)[0], text.removesuffix(" M").removesuffix(" S"), tmp_path, margin, chain_of(seed)[1], whole, lag=lag)
    for k in ("equity", "excess", "cost", "delta", "broker", "scan"):
        gap = (mine[k] - e[k]).abs() / (1e6 if k == "equity" else 1.0)
        assert mine[k].isna().equals(e[k].isna()) and gap.max() < 1e-8, f"{k}: {gap.max():.3g} on {gap.idxmax().date()}: {mine[k][gap.idxmax()]:.10g}, engine {e[k][gap.idxmax()]:.10g}"
    done = theirs[theirs["to"] > 0]
    trades = trades.sort_values(["from", "spec"], kind="stable") if len(trades) else trades
    assert list(trades["why"] if len(trades) else []) == list(done["why"])
    if len(trades):
        np.testing.assert_allclose(trades[["shares", "premium", "pnl"]].to_numpy(float), done[["shares", "premium", "pnl"]].to_numpy(float), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("spec", [s for s in SPECS if "stock=1.6" not in s])
def test_every_day_is_the_same_when_all_is_done_later(spec, tmp_path):
    test_every_day_is_the_same(spec, tmp_path, lag=2 + SPECS.index(spec) % 2)


@pytest.mark.parametrize("spec", ["stock=1 legs=-1C:m97 dte=30", "legs=-1P:d30,-1C:d30 dte=45 exit=10 hedge=daily", "legs=-1C:atm@20,+1C:=@50", "legs=+1C:d80@120,-1C:d30@30 dte=30"])
def test_all_strikes_are_lowered_after_a_special_dividend(spec, tmp_path):
    """QQQ on 2014-02-27: a dividend of 0.37 and every strike 0.37 lower. Options that are held go on with the new strike."""
    c = made_up(15)
    row = np.repeat(np.arange(len(c["days"])), np.diff(c["first"]))
    gift = np.flatnonzero(c["days"]["dividend"])
    c["days"]["strike_cut"] = np.where(np.isin(np.arange(len(c["days"])), gift), 0.37, 0.0)
    c["strike"] = (c["strike"] - 370 * np.searchsorted(gift, row, side="right")).astype("<i4")
    mine, trades, e, theirs = both(c, spec, tmp_path)
    assert (mine["equity"] - e["equity"]).abs().max() < 1e-2 and list(trades["why"]) == list(theirs.loc[theirs["to"] > 0, "why"])
    held = theirs[[any(f < g <= t for g in c["days"].index[gift].strftime("%Y%m%d").astype(int)) for f, t in zip(theirs["from"], theirs["to"])]]
    assert len(held) >= 3


def test_a_lag_of_two_trades_one_session_later(tmp_path):
    """Deals without signals as well: the lag moved only what if=, while= and calm= look at, and "one day later" was the normal result again."""
    c, parsed = chain_of(12)
    row = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(c["days"].index)}

    def deals(spec, lag):
        x = both(c, spec, tmp_path, parsed=parsed, lag=lag)[3]
        return x["from"].map(row).tolist(), x["to"].map(row).tolist()
    for spec in ("legs=-1P:atm dte=30", "legs=-1P:atm dte=30 calm=18"):
        (a, z), (a2, z2) = deals(spec, 1), deals(spec, 2)
        assert a2[0] == a[0] + 1 and a2[1] == z2[0] + 1 and a[1] == z[0]               # expiry cannot wait, the next deal can
    (a, z), (a2, z2) = deals("legs=-1P:atm dte=45 exit=21", 1), deals("legs=-1P:atm dte=45 exit=21", 3)
    assert a2[0] == a[0] + 2 and z2[0] == z[0] + 2 and a2[1] == z2[0]                  # closed two sessions later, and the next deal with it
    one, late = (both(c, "legs=-1P:atm dte=45 tp=30", tmp_path, parsed=parsed, lag=lag)[3] for lag in (1, 2))
    assert "t" in set(one["why"]) and "t" in set(late["why"]) and one["pnl"].iloc[0] != late["pnl"].iloc[0]


def test_two_ends_on_one_evening(tmp_path):
    """The near call expires on the evening before an ex-day, and the far one, deep in the money without time value, is exercised on the same evening."""
    c = flat([(2, "C", 90, 10.0, 10.0), (12, "C", 90, 9.5, 10.6)], 14, 0.0)
    c["days"].iloc[3, c["days"].columns.get_loc("dividend")] = 0.5
    mine, trades, e, theirs = both(c, "legs=-1C:m90@2,+1C:=@16 dte=2", tmp_path, capital=100000, fee=0, stock_half=0)
    assert e["equity"].iloc[2] == pytest.approx(100000 - 1000 * 0.6) and mine["equity"].iloc[2] == pytest.approx(e["equity"].iloc[2])      # bought at 10.60, worth 10, not sold at 9.50
    assert trades["pnl"].iloc[0] == pytest.approx(-600) and theirs["pnl"].iloc[0] == pytest.approx(-600)


@cache
def spoiled(seed: int) -> tuple[dict, ref.Chain]:
    """A made-up chain in which every twentieth quote says nothing: far too wide, or left over from another day."""
    c = dict(chain_of(seed)[0])
    rng = np.random.default_rng(seed)
    bid, ask = c["bid"].copy(), c["ask"].copy()
    wide, old = rng.random(len(bid)) < 0.03, rng.random(len(bid)) < 0.02
    bid[wide], ask[wide] = (bid[wide] * rng.random(wide.sum()) ** 2 // 100 * 100).astype("<i4"), (ask[wide] * (1 + 3 * rng.random(wide.sum())) // 100 * 100 + 100).astype("<i4")
    shift = 0.4 + 1.2 * rng.random(old.sum())
    bid[old], ask[old] = (bid[old] * shift // 100 * 100).astype("<i4"), (ask[old] * shift // 100 * 100 + 300).astype("<i4")
    c |= {"bid": bid, "ask": ask, "volume": rng.integers(0, 4, len(bid)).astype("<i4")}
    return c, ref.Chain(c)


@pytest.mark.parametrize("spec", ["legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=21", "stock=1 legs=+1P:m95,-1C:free dte=40 exit=5 ladder=2", "legs=-1P:d30 dte=30 ladder=4", "legs=+1P:atm,-2P:-5,+1P:-5 dte=45 exit=14",
                                  "legs=-1C:atm@20,+1C:=@50 hedge=daily"])
def test_quotes_that_say_nothing_are_not_chosen(spec, tmp_path):
    """Between good quotes stood some like bid 0.04, ask 4.89 (QQQ, 13 November 2015). Their middle price has the wanted delta, so just they were chosen, and an option
    worth 1.50 was sold for 0.04. Nobody sells a put for less than a put with a lower strike brings."""
    c, parsed = spoiled(12)
    mine, trades, e, theirs = both(c, spec, tmp_path, parsed=parsed)
    assert (mine["equity"] - e["equity"]).abs().max() < 1e-2 and list(theirs[theirs["to"] > 0]["why"]) == list(trades.sort_values("from", kind="stable")["why"])
    good = both(chain_of(12)[0], spec, tmp_path, parsed=chain_of(12)[1])[3]
    assert len(theirs) > 5 and (theirs["premium"].mean() - good["premium"].mean()) > -0.12


def test_the_strikes_of_the_special_dividend_go_down(tmp_path):
    """QQQ on 27 February 2014: a dividend of 0.373 and all strikes 0.37 lower. Without that the holder of the old strike had no quotes any more and was paid for a wrong strike."""
    index, close = pd.bdate_range("2014-02-24", periods=10, name="date"), np.array([90.0, 90.2, 90.2, 90.4, 90.3, 89.7, 91.0, 91.2, 91.1, 91.0])
    days = pd.DataFrame({k: close for k in od.DAY_COLUMNS}, index=index).assign(dividend=0.0, rate=0.01, vix=20.0)
    days["strike_cut"] = 0.0
    days.loc["2014-02-27", ["dividend", "strike_cut"]] = 0.373, 0.37
    rows = []
    for t, S in enumerate(close):
        for K in range(80, 101):
            k, sd = 1000 * K - 370 * (t >= 3), 0.02 * math.sqrt(10 - t)
            rows += [(t, 20140307, k, put, round(1e4 * p) - 100, round(1e4 * p) + 100) for put in (0, 1) if (p := ref.black(S, k / 1000, sd, 1.0, bool(put))) > 0.02]
    c = arrays(days, rows) | {"sym": "QQQ"}
    for spec in ("stock=1 legs=-1C:atm dte=11", "legs=-1P:atm,-1C:atm dte=11 exit=3 hedge=daily", "legs=+1P:m98,-1C:m96 dte=11"):
        mine, trades, e, theirs = both(c, spec, tmp_path)
        assert (mine["equity"] - e["equity"]).abs().max() < 1e-3 and theirs["from"].iloc[0] == 20140224
        assert theirs["to"].iloc[0] == (20140304 if "exit" in spec else 20140307) and list(theirs["why"])[:1] == (["d"] if "exit" in spec else ["e"])
        assert spec[0] != "s" or theirs["pnl"].iloc[0] == pytest.approx(theirs["shares"].iloc[0] * (theirs["premium"].iloc[0] - (91.0 - 89.63) - 0.005), abs=0.1)


def test_a_hedge_on_borrowed_money_pays_for_the_loan(tmp_path):
    """The fund for all the capital and a sold call hedged with half as many shares again: that half is borrowed, at the bill rate and 1.5 points."""
    c = flat([(4, "C", 100, 2.0, 2.0), (4, "P", 100, 2.0, 2.0)])
    _, _, e, _ = both(c, "stock=1 legs=-1C:atm dte=6 hedge=daily", tmp_path, capital=100000, fee=0, stock_half=0)
    m = ref.Chain(c).smile(0, 20180108)
    delta = ref.black_delta(m.F, 100, m.sd(100000), False)
    debt = 1000 * delta * 100 - 2000
    # The sold call keeps its price; the hedge does not move.
    assert e["equity"].iloc[1] - e["equity"].iloc[0] == pytest.approx(-debt * (0.036 + 0.015) / 360, abs=1e-6)


def test_shares_of_an_exercise_belong_to_the_hedge(tmp_path):
    """A sold option ends far in the money: the shares held against the call are handed over, or those received for the put close the short. Nothing is
    bought or sold in the market. Without a hedge they must be traded."""
    index = pd.bdate_range("2018-01-02", periods=8, name="date")
    for S, put in ((130.0, 0), (70.0, 1)):
        days = pd.DataFrame({k: 100.0 for k in od.DAY_COLUMNS}, index=index).assign(dividend=0.0, rate=0.0, vix=20.0)
        days.iloc[1:, days.columns.get_indexer(["open", "high", "low", "close"])] = S
        c = arrays(days, [(t, int(index[3].strftime("%Y%m%d")), 100000, put, 300000 if t else 20000, 300000 if t else 20000) for t in range(4)])
        for hedge, paid in ((" hedge=daily", 0.0), ("", 10.0)):
            _, _, e, trades = both(c, f"legs=-1{'CP'[put]}:atm dte=3{hedge}", tmp_path, capital=100000, fee=0, stock_half=0.01)
            assert trades["why"].iloc[0] == "e" and e["cost"].iloc[3] * e["equity"].iloc[2] == pytest.approx(paid, abs=1e-3)


def test_shares_sold_short_for_a_hedge_cost_their_fee(tmp_path):
    for spec in ("legs=-1P:atm,-1C:atm dte=30 hedge=daily", "stock=0.5 legs=-1P:atm dte=20 hedge=daily size=2"):
        for borrow in (0.0, 0.05):
            mine, _, e, _ = both(chain_of(11)[0], spec, tmp_path, parsed=chain_of(11)[1], borrow=borrow)
            assert np.allclose(mine["equity"], e["equity"], rtol=1e-9)
    c = flat([(4, "C", 100, 2.0, 2.0), (4, "P", 100, 2.0, 2.0)], rate=0.0)
    e = [both(c, "legs=-1P:atm dte=6 hedge=daily", tmp_path, capital=100000, fee=0, stock_half=0, borrow=b)[2]["equity"].iloc[1] for b in (0.0, 0.036)]
    m = ref.Chain(c).smile(0, 20180108)
    assert e[0] - e[1] == pytest.approx(-ref.black_delta(m.F, 100, m.sd(100000), True) * 1000 * 100 * 0.036 / 360, abs=1e-6)


def test_every_spread_finds_its_own_cover(tmp_path):
    """Two put spreads. The first sold put would also be covered by the bought one of the later month, but that one is needed there."""
    H = ref.Held
    o = [H(-1, 95, True, 30, 1.5), H(1, 89, True, 30, 0.5), H(-1, 94, True, 60, 2.0), H(1, 90, True, 60, 1.0)]
    assert ref.broker_margin(o, 0.0, 100.0) == pytest.approx(6 + 4 - 1 - 1)
    text = "a: legs=-1P:m95,+1P:-6 dte=7; b: legs=-1P:m94,+1P:-4 dte=28"
    c = flat([(4, "P", 95, 1.5, 1.5), (4, "P", 89, 0.5, 0.5), (19, "P", 94, 2.0, 2.0), (19, "P", 90, 1.0, 1.0)], 25)
    od.save(c, tmp_path / "c")
    engine.run("options", "book", chain=tmp_path / "c", specs=text, out=tmp_path / "r", capital=100000, fee=0)
    d = engine.read_series(tmp_path / "r_days.csv")
    assert (d["book.broker"] * d["book.equity"]).iloc[0] == pytest.approx(1000 * 8.0)


def test_the_margin_is_the_least_of_all_covers(tmp_path):
    """The dearest sold put must leave the put at 85 to the other one: 25 wide less 10.32 is little better than 20, nothing wide much better than 8.50."""
    H = ref.Held
    assert ref.broker_margin([H(-2, 110, True, 30, 10.32), H(-2, 85, True, 30, 0.03), H(1, 85, True, 60, 0.22)], 0.0, 100.0) == pytest.approx(0.22 + 2 * 20 + 8.5 - 0.03)
    assert ref.broker_margin([H(-1, 100, False, 30, 3.0), H(-1, 90, True, 30, 0.4), H(1, 70, True, 30, 0.02)], 0.0, 100.0) == pytest.approx(20 - 0.4 + 0.02)


@pytest.mark.parametrize("spec", ["legs=-1P:atm if=nonsense>1", "legs=-1P:atm while=vix>1&nonsense<1"])
def test_an_unknown_signal_is_an_error_with_a_message(spec, tmp_path):
    od.save(flat([(4, "P", 100, 2.0, 2.0)]), tmp_path / "c")
    r = subprocess.run([str(engine.binary()), "options", "--chain", str(tmp_path / "c"), "--specs", f"x: {spec}"], capture_output=True, text=True)
    assert r.returncode == 1 and "error: no signal named nonsense" in r.stderr and "terminate" not in r.stderr


def test_each_part_of_a_split_table_counts_its_own_deals(tmp_path):
    """--split: both halves showed the deals, the premium, the calls and the share won of all years; the premium a year of a short second part was many times too high.
    Its first day was left out as well, and an account ruined later was called ruined in the first half."""
    c = chain_of(12)[0]
    od.save(c, tmp_path / "c")
    day = int(c["days"].index[220].strftime("%Y%m%d"))

    def table(spec="x: legs=-1P:atm dte=30", **split):
        text = engine.run("options", **split, chain=tmp_path / "c", specs=spec, out=tmp_path / "r")
        lines = [x.split() for x in text.splitlines() if x.startswith("x ")]
        return [dict(zip(("deals", "sharpe", "year", "vol", "fall", "worst", "skew", "beta", "alpha", "t", "won", "premium", "cost", "margin", "most", "calls", "model"), map(float, x[1:18]))) | {"ruined": x[-1] == "RUINED"} for x in lines]
    whole, (one, two) = table()[0], table(split=day)
    deals, back = pd.read_csv(tmp_path / "r_trades.csv"), engine.read_series(tmp_path / "r.csv")["x"]
    late = deals[deals["from"] >= day]
    over = deals[deals["to"] >= day]
    n = len(back) - 220
    assert one["deals"] + two["deals"] == whole["deals"] == len(deals) and two["deals"] == len(late) > 2
    assert two["won"] == pytest.approx(100 * (over["pnl"] > 0).mean(), abs=0.6)
    assert two["premium"] == pytest.approx(100 * (late["premium"] * late["shares"] / late["equity"]).sum() / (n / 252), abs=0.06)
    assert two["year"] == pytest.approx(100 * back.iloc[220:].mean() * 252, abs=0.06) and two["worst"] == pytest.approx(100 * min(back.iloc[220:].min(), 0), abs=0.06)
    table(spec="x: legs=-1P:atm dte=30 size=30")
    ruin = engine.read_series(tmp_path / "r_days.csv")["x.equity"]
    end = int(np.flatnonzero(ruin <= 0)[0])
    assert 5 < end < len(ruin) - 5
    big = table(spec="x: legs=-1P:atm dte=30 size=30", split=int(c["days"].index[end - 1].strftime("%Y%m%d")))
    assert [x["ruined"] for x in big] == [False, True] and big[1]["margin"] > 0                          # after the ruin there is no margin; the average is that of the days before
