"""
The intraday strategy (version 2) rebuilt from its written rules, and one trade worked out by hand.

The real program (src/mft/backtest.py, src/bot/inventory.py, src/mft/data.py) and `rebuilt` below, which uses none of them, get the same
invented minute bars: minutes without a trade, quiet spells, two 13:00 closes, trades outside the session, a kill window, dividends, shorts
held over night and events of all four sources. Every fill and the profit of every day must agree. Then all bars after some moment are
changed: no decision taken before it may move.

No private data. Run from the project root:  python -m pytest -q tests/test_v2_money.py
"""
import math
import shutil
from types import SimpleNamespace

import src  # noqa: F401  (memory guard first)
import numpy as np
import pandas as pd
import pytest

from src.bot import inventory as inv
from src.mft import backtest as bt, costs, data
from tests.test_repair_mft import attach, event_rows, new_process, write_world

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
HALF = {"MGM": 1.2, "WYNN": 1.6, "RRR": 3.1, "BYD": 2.8}                  # half-spread in bp
SHARE = 0.2                                                              # part of all trading that is in the bars
EARLY = {"2024-11-29", "2024-12-24"}                                     # the exchange closes at 13:00
KILLED = [("MGM", "2024-12-09 11:10", "2024-12-13 12:00")]
DIVIDENDS = [("2024-11-08", "WYNN", 0.25), ("2024-11-22", "RRR", 0.25), ("2024-12-10", "MGM", 0.50), ("2024-12-16", "BYD", 0.17)]
FROM, TO = "2024-10-16", "2025-01-24"
TAU = {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}
RULES = dict(tier=0.05, part_cap=0.05, gross_cap_usd=800_000.0, k_stop=2.0, theta=0.0)


# ------------------------------------------------------------------------------------------------
# One trade by hand
# ------------------------------------------------------------------------------------------------
def test_one_round_trip_by_hand():
    """Three sessions of three minutes (Thursday, Friday, Monday). 100 MGM are bought at 40.00 in the second minute and sold at 42.00 in the
    second minute of Monday; MGM pays 0.50 on Friday. 200 RRR are sold short at 50.00 in the second minute and bought back at 49.00 in
    the first minute of Monday. Every trade costs 10 dollars."""
    days = pd.DatetimeIndex(["2024-12-05", "2024-12-06", "2024-12-09"])
    mgm = [39.0, 40.0, 41.0, 40.4, 40.6, 40.8, 41.5, 42.0, 43.0]
    rrr = [51.0, 50.0, 50.5, 50.0, 50.0, 48.0, 49.0, 47.0, 47.0]
    mark = np.column_stack([[39.0] + mgm, np.full(10, 90.0), [51.0] + rrr, np.full(10, 60.0)])          # first row: the close before the start
    mkt = SimpleNamespace(n_min=9, n_sess=3, mark=mark, sess_dates=days, sess_offs=np.array([0, 3, 6]), sess_len=np.array([3, 3, 3]),
                          stock_index={s: j for j, s in enumerate(STOCKS)})
    fills = [(1, 0, 100.0, 40.0, 10.0, 0), (1, 2, -200.0, 50.0, 10.0, 0), (6, 2, 200.0, 49.0, 10.0, 0), (7, 0, -100.0, 42.0, 10.0, 0)]
    paid = pd.DataFrame({"date": [days[1]], "ticker": ["MGM"], "dividend": [0.5]})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bt, "_dividends", lambda: paid)
        daily = bt.account(mkt, {"fills": fills})["daily"].set_index("date")
    # Thursday: MGM 40 -> 41 on 100, RRR 50 -> 50.5 on -200, two trades
    # Friday:   MGM 41 -> 40.8 on 100 and 50 of dividend, RRR 50.5 -> 48 on -200, borrow on 200 x 50.5 for one night
    # Monday:   MGM 40.8 -> 42 on 100, RRR 48 -> 49 on -200, two trades, borrow on 200 x 48 for three nights
    borrow = [0.0, 10_100 * 0.005 / 365, 9_600 * 0.005 * 3 / 365]
    assert daily["borrow"].tolist() == pytest.approx(borrow, abs=1e-12)
    assert daily["dividends"].tolist() == [0.0, 50.0, 0.0] and daily["cost"].tolist() == [20.0, 0.0, 20.0]
    assert daily["pnl"].tolist() == pytest.approx([100 - 100 - 20, -20 + 50 + 500 - borrow[1], 120 - 200 - 20 - borrow[2]], abs=1e-9)
    assert daily["pnl"].sum() == pytest.approx((42 - 40) * 100 + 50 + (50 - 49) * 200 - 40 - sum(borrow), abs=1e-9)        # = the two trades themselves
    assert daily["long"].tolist() == pytest.approx([4100, 4080, 0]) and daily["short"].tolist() == pytest.approx([10_100, 9_600, 0])


# ------------------------------------------------------------------------------------------------
# The invented market
# ------------------------------------------------------------------------------------------------
def with_holes(bars, seed):
    """Take away minutes (RRR a quarter, the others 6%), quiet spells of eight minutes from a decision minute on, and add trades outside the session."""
    rng = np.random.default_rng(seed)
    local = bars["ts"].dt.tz_localize(None)
    day, minute = local.dt.normalize(), local.dt.hour * 60 + local.dt.minute
    keep = rng.random(len(bars)) > (0.25 if seed == 2 else 0.06)
    for d in day.unique():
        if rng.random() < 0.25:
            start = int(rng.choice([600, 660, 720, 750, 870]))
            keep &= ~((day == d) & (minute >= start) & (minute < start + 8)).to_numpy()
    outside = []
    for d in day.unique():                                               # one share at a silly price: before the open, and after a 13:00 close
        price = bars.loc[day == d, "close"].iloc[-1] * 1.3
        for hhmm, regular in [("08:15", False), ("16:20", False)] + ([("13:20", True)] if str(d.date()) in EARLY else []):
            outside.append(dict(ts=pd.Timestamp(f"{d.date()} {hhmm}", tz=NY), open=price, high=price, low=price, close=price, volume=1, rth=regular))
    return pd.concat([bars[keep], pd.DataFrame(outside)]).sort_values("ts").reset_index(drop=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    W = write_world(tmp_path_factory.mktemp("v2") / "world", "2024-10-01", "2025-01-31", seed=4)
    for i, s in enumerate(STOCKS):
        path = W / "raw" / f"{s}.parquet"
        with_holes(pd.read_parquet(path), i).to_parquet(path, index=False)
    known = pd.read_parquet(W / "events.parquet")                         # one event is stamped with the very minute of a decision: not known yet
    pd.concat([known, pd.DataFrame(event_rows("A", "now", "2024-11-14 11:00", -1.8))]).to_parquet(W / "events.parquet", index=False)
    pd.DataFrame(DIVIDENDS, columns=["date", "ticker", "dividend"]).to_csv(W / "dividends.csv", index=False)
    (W / "kill_manual.csv").write_text("stock,announce_ts_et,clear_ts_et,note\n" + "".join(f"{s},{a},{b},\n" for s, a, b in KILLED))
    return W


def real(monkeypatch, W, params=None, **kw):
    """The project's own run. Only the two private tables (half-spread, venue share) are replaced by constants."""
    attach(monkeypatch, W)
    monkeypatch.setattr(data, "venue_share_series", lambda stock, days: (np.full(len(days), SHARE), np.zeros(len(days), bool)))
    monkeypatch.setattr(costs, "cost_bps_array", lambda stock, ts, usd, volume: np.full(len(ts), 1.0 + HALF[stock]))
    mkt = bt.Market(FROM, TO)
    res = bt.run(mkt, bt.load_prepared("hedged"), params, "hedged", **kw)
    daily = bt.account(mkt, res)["daily"].set_index("date")
    fills = []
    for f in res["fills"]:
        i = int(np.searchsorted(mkt.sess_offs, f[0], side="right")) - 1
        fills.append((mkt.sess_dates[i], 570 + int(f[0] - mkt.sess_offs[i]), STOCKS[f[1]], f[2], f[3], f[4]))
    return mkt, res, sorted(fills, key=lambda f: f[:3]), daily


# ------------------------------------------------------------------------------------------------
# The rebuild
# ------------------------------------------------------------------------------------------------
def rebuilt(W, **rules):
    """Fills [(day, minute, stock, shares, price, cost)] and the profit of each day, from the rules in README and docstrings."""
    r = {**RULES, **rules}
    ev = pd.read_parquet(W / "events.parquet")
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(TAU)].sort_values("info_ts", kind="stable")
    close, day_usd, hour_usd = {}, {}, {}
    for s in STOCKS:
        b = pd.read_parquet(W / "raw" / f"{s}.parquet")
        close[s], day_usd[s], hour_usd[s] = {}, {}, {}
        for ts, px, n, regular in zip(b["ts"], b["close"], b["volume"], b["rth"]):
            day, minute = str(ts.date()), ts.hour * 60 + ts.minute
            if not regular or (day in EARLY and minute >= 780):
                continue
            close[s].setdefault(day, {})[minute] = px
            day_usd[s][day] = day_usd[s].get(day, 0.0) + px * n / SHARE
            hour = (day, minute // 60)
            hour_usd[s][hour] = hour_usd[s].get(hour, 0.0) + px * n / SHARE * (2 if minute < 600 else 1)       # half an hour before ten o'clock
    days = sorted(close["MGM"])
    shut = {d: 780 if d in EARLY else 960 for d in days}
    last = {s: [close[s][d][max(close[s][d])] for d in days] for s in STOCKS}

    def clock(ts):
        """Trading sessions gone by: whole ones before the day, and the part of the day's own."""
        ts = ts.tz_convert(NY)
        day, whole = str(ts.date()), sum(d < str(ts.date()) for d in days)
        if day not in shut:
            return float(whole)
        return whole + min(max((ts.hour * 60 + ts.minute - 570) / (shut[day] - 570), 0.0), 1.0)

    news = {}
    for e in ev.itertuples():
        news.setdefault((e.source, e.stock), []).append((e.info_ts, clock(e.info_ts), e.strength * e.direction))
    dividends = {(d, s): x for d, s, x in DIVIDENDS}
    kills = [(s, pd.Timestamp(a, tz=NY), pd.Timestamp(b, tz=NY)) for s, a, b in KILLED]
    held, paid, stop = dict.fromkeys(STOCKS, 0.0), dict.fromkeys(STOCKS, 0.0), {}
    fills, daily = [], {}
    for i, day in enumerate(days):
        if not FROM <= day <= TO:
            continue
        before = {s: last[s][i - 1] for s in STOCKS}
        nights = (pd.Timestamp(day) - pd.Timestamp(days[i - 1])).days
        money = -sum(held[s] * before[s] for s in STOCKS)                                    # the book as if bought at last night's closes
        for s in STOCKS:
            money += held[s] * dividends.get((day, s), 0.0) - max(-held[s] * before[s], 0.0) * 0.005 * nights / 365
            paid[s] += dividends.get((day, s), 0.0) if day > FROM else 0.0
        volume = {s: sum(day_usd[s][d] for d in days[i - 5:i]) / 5 for s in STOCKS}
        sigma = {}
        for s in STOCKS:
            moves = [math.log(b / a) for a, b in zip(last[s][:i - 1], last[s][1:i])][-20:]
            mean = sum(moves) / len(moves)
            sigma[s] = math.sqrt(sum((m - mean) ** 2 for m in moves) / (len(moves) - 1))
        traded = {}
        for minute in range(600, (750 if day in EARLY else 930) + 1, 30):
            now = pd.Timestamp(f"{day} {minute // 60}:{minute % 60:02d}", tz=NY)
            price, hourly, want = {}, {}, dict.fromkeys(STOCKS, 0.0)
            for s in STOCKS:
                known = [m for m in close[s][day] if m < minute]
                price[s] = close[s][day][max(known)] if known else before[s]
                full = [d for d in days[:i] if shut[d] >= (minute // 60 + 1) * 60][-5:]       # the last five sessions that were open this whole hour
                hourly[s] = sum(hour_usd[s].get((d, minute // 60), 0.0) for d in full) / 5
            for (source, s), items in news.items():
                seen = [x for x in items if x[0] < now]
                if not seen:
                    continue
                z = sum(x[2] * 0.5 ** ((clock(now) - x[1]) / TAU[source]) for x in seen)
                state = stop.get((source, s))
                if state is None or state["event"] != seen[-1][0]:
                    state = stop[source, s] = dict(event=seen[-1][0], price=price[s], paid=paid[s], hit=False)
                gain = (price[s] + paid[s] - state["paid"]) / state["price"] - 1
                state["hit"] = state["hit"] or (gain if z > 0 else -gain) < -r["k_stop"] * sigma[s]
                if not state["hit"] and not any(k == s and a <= now < b for k, a, b in kills) and abs(z) >= r["theta"]:
                    want[s] += 100_000 * z
            have = {s: held[s] * price[s] for s in STOCKS}
            limit = {s: r["tier"] * hourly[s] * 6.5 for s in STOCKS}
            want = {s: min(max(want[s], -limit[s]), limit[s]) for s in STOCKS}
            # first everything that makes the book smaller (a change of side goes through zero); the rest needs room under the cap
            keep, more = {}, {}
            for s in STOCKS:
                if have[s] * want[s] < 0:
                    keep[s], more[s] = 0.0, want[s]
                elif abs(want[s]) <= abs(have[s]):
                    keep[s] = want[s]
                else:
                    keep[s], more[s] = have[s], want[s] - have[s]
            room, short_of_room, target = max(r["gross_cap_usd"] - sum(map(abs, keep.values())), 0.0), False, dict(keep)
            for s in sorted(more, key=lambda s: (abs(have[s]) / limit[s], s)):
                part = min(abs(more[s]), room)
                short_of_room |= part < abs(more[s])
                room -= part
                target[s] = keep[s] + math.copysign(part, more[s])
            # longs and shorts must match within 5% of the book: the larger side comes down to the smaller one
            side = {+1: sum(max(x, 0.0) for x in target.values()), -1: sum(max(-x, 0.0) for x in target.values())}
            if abs(side[1] - side[-1]) > 0.05 * (side[1] + side[-1]):
                big = 1 if side[1] > side[-1] else -1
                small, large = side[-big], side[big]
                mine = [s for s in STOCKS if target[s] * big > 0]
                if not short_of_room:
                    for s in mine:
                        target[s] *= small / large
                else:                                                                        # give back what this step added, sell what is held only if it must be
                    base = sum(abs(keep[s]) for s in mine)
                    added = (small - base) / (large - base) if base < small else 0.0
                    stay = small / base if base - small > 0.05 * (base + small) else 1.0
                    for s in mine:
                        target[s] = keep[s] * stay + (target[s] - keep[s]) * added
            for s in STOCKS:
                usd = min(max(target[s] - have[s], -r["part_cap"] * hourly[s]), r["part_cap"] * hourly[s])
                shares = -held[s] if target[s] == 0 and usd == -have[s] else usd / price[s]
                at = [m for m in close[s][day] if minute <= m <= minute + 5]
                if shares == 0 or not at:
                    continue
                px = close[s][day][min(at)]
                q, sofar = abs(shares) * px, traded.get((s, shares > 0), 0.0)
                # fee and half-spread, and 0.7 x sigma x sqrt(Q / day's volume) on the day's total Q in this direction
                cost = q * (1 + HALF[s]) / 1e4 + 0.7 * sigma[s] / math.sqrt(volume[s]) * ((sofar + q) ** 1.5 - sofar ** 1.5)
                traded[s, shares > 0] = sofar + q
                held[s] += shares
                money -= shares * px + cost
                fills.append((pd.Timestamp(day), min(at), s, shares, px, cost))
        daily[pd.Timestamp(day)] = money + sum(held[s] * last[s][i] for s in STOCKS)
    return sorted(fills, key=lambda f: f[:3]), pd.Series(daily)


SETTINGS = {
    "the standard setting": {},
    "small limits": {"tier": 0.002, "part_cap": 0.004},
    "little room": {"gross_cap_usd": 250_000.0},
    "a tight stop and a threshold": {"k_stop": 1.0, "theta": 0.4},
}


@pytest.mark.parametrize("name", SETTINGS)
def test_the_real_program_and_the_rebuild_agree(world, monkeypatch, name):
    mkt, res, fills, daily = real(monkeypatch, world, SETTINGS[name])
    try:
        fills2, daily2 = rebuilt(world, **SETTINGS[name])
        assert [f[:3] for f in fills] == [f[:3] for f in fills2]
        got, want = np.array([f[3:] for f in fills]), np.array([f[3:] for f in fills2])
        assert np.abs(got - want).max(axis=0) == pytest.approx([0, 0, 0], abs=1e-6)          # shares, price, cost in dollars
        assert daily["pnl"].to_numpy() == pytest.approx(daily2.to_numpy(), abs=1e-5)
        # the run must have met the rules it is supposed to check
        d, side = res["diag"], np.nan_to_num(res["diag"]["cur"])
        assert len(fills) > 500 and res["unfilled"] > 5 and res["skipped_steps"] == 0
        assert (daily["borrow"] > 0).sum() > 30 and (daily["dividends"] > 0).any() and (daily["dividends"] < 0).any()
        assert mkt.kill.any(axis=1).sum() > 30 and (d["stops_on"] > 0).sum() > 50 and (d["neutral"] == 1).any() and (d["neutral"] == 2).any()
        assert ((side[1:] * side[:-1]) < 0).any()                                            # a position changed sides
        assert {"small limits": d["limit_cut"].any(axis=1).sum() > 100 and d["capped"].any(axis=1).sum() > 100,
                "little room": d["room_short"].sum() > 100}.get(name, True)
    finally:
        new_process()


@pytest.mark.parametrize("moment", ["2024-11-06 11:00", "2024-11-29 12:30", "2024-12-10 10:00", "2024-12-20 15:30"])
def test_no_decision_moves_when_all_later_prices_and_volumes_change(world, monkeypatch, tmp_path, moment):
    mkt, res, _, _ = real(monkeypatch, world)
    W = tmp_path / "world"
    shutil.copytree(world, W, ignore=shutil.ignore_patterns("cache"))
    (W / "cache").mkdir()
    cut, rng = pd.Timestamp(moment, tz=NY), np.random.default_rng(5)
    for s in STOCKS:
        b = pd.read_parquet(W / "raw" / f"{s}.parquet")
        late = (b["ts"] >= cut).to_numpy()
        b.loc[late, "close"] *= rng.uniform(0.7, 1.3, late.sum())
        b.loc[late, "volume"] = (b.loc[late, "volume"] * rng.uniform(0.2, 5.0, late.sum())).astype("int64") + 1
        b.to_parquet(W / "raw" / f"{s}.parquet", index=False)
    mkt2, res2, _, _ = real(monkeypatch, W)
    try:
        early = np.asarray(mkt.step_ts <= cut)
        assert early.sum() > 100 and mkt.step_ts[early][-1] == cut                           # the decision of that very minute counts too
        for key in ("net", "limit", "cur", "target", "stops_on"):
            assert np.array_equal(res["diag"][key][early], res2["diag"][key][early], equal_nan=True), key
        assert not np.array_equal(res["diag"]["target"][~early], res2["diag"]["target"][~early])
    finally:
        new_process()


def test_the_rebuild_uses_the_numbers_of_the_real_program():
    """The rules above are written out as numbers; they must be the ones the program uses by default."""
    p = inv.with_defaults(None)
    assert {k: p[k] for k in RULES} == RULES and p["tau_sessions"] == TAU
    assert (p["unwind_hours"], p["neutral_tol"], p["base_usd"]) == (6.5, 0.05, 100_000.0)
    assert (costs.FEE_BPS, costs.IMPACT_COEF, bt.BORROW_ANNUAL, bt.MAX_FILL_WAIT) == (1.0, 0.7, 0.005, 5)
