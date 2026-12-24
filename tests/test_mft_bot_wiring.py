"""
Independent verifier (round 1) of the bot wiring of the v2 inventory strategy (`run_bot.py --inventory`,
src/bot/strategy.py replay_inventory) and of its published replays in results/bot/inventory_replay/.

Nothing here reuses the builder's helpers for the checks themselves: allocate(), the decayed signal, the ledger,
borrow and dividends are re-implemented from the contract text (C1, C3-C5) and compared with the published CSVs
of BOTH windows, every step and every fill.

  * default OFF: without --inventory the CLI goes down the v1 path (the v1 byte-for-byte parity test of
    tests/test_mft_bot_fix.py is run in the same pytest process by the verifier)
  * decision clock: 10:00..15:30 every 30 min (12:30 last on early closes), never the open / close
  * every step: signal (own decay sum, info_ts < t), kill flags, limits, allocate (own implementation), orders
  * every fill: raw-file open / mark, whole shares, cost_bps, part cap
  * ledger: shares, cash, borrow, dividends and close marks rebuilt -> daily P&L and the summary json
  * no look-ahead on real data: an event stamped at the decision minute and bars after it change nothing before
  * the README / HTML numbers are the json numbers
"""
import src  # noqa: F401  (always first: memory guard)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SOURCES = ("A", "B_live", "C20", "weekly")
OUT = ROOT / "results" / "bot" / "inventory_replay"
WINDOWS = {"2024": OUT / "replay_2024", "2025_26": OUT / "replay_2025_26"}
RAW = ROOT / "data" / "raw" / "databento" / "ohlcv-1m"
EVENTS = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
DEFAULTS = {"tier": 0.05, "unwind_hours": 6.5, "gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05,
            "tau_sessions": {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}, "base_usd": 100000.0, "theta": 0.0}


def _ns(values) -> np.ndarray:
    """Timestamps (strings with offsets / tz-aware) -> int64 UTC nanoseconds."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def pub():
    """The published files of both windows."""
    out = {}
    for key, folder in WINDOWS.items():
        if not (folder / "inventory_steps.csv").exists():
            pytest.skip(f"{folder} not published")
        steps = pd.read_csv(folder / "inventory_steps.csv")
        orders = pd.read_csv(folder / "inventory_orders.csv")
        daily = pd.read_csv(folder / "inventory_daily.csv")
        steps["t_ns"] = _ns(steps["ts"])
        orders["t_ns"] = _ns(orders["ts"])
        js = json.loads((folder / "replay_summary.json").read_text(encoding="utf-8"))
        out[key] = {"steps": steps, "orders": orders, "daily": daily, "json": js, "folder": folder}
    return out


@pytest.fixture(scope="module")
def raw():
    """Raw regular-session minute bars per stock (the Databento file, not the cache): UTC ns, open, close."""
    out = {}
    for s in STOCKS:
        r = pd.read_parquet(RAW / f"{s}.parquet", columns=["ts", "open", "close", "rth"])
        r = r[r["rth"] & (r["ts"] >= pd.Timestamp("2023-12-01", tz=NY))].sort_values("ts")
        out[s] = (pd.DatetimeIndex(r["ts"]).tz_convert("UTC").as_unit("ns").asi8,
                  r["open"].to_numpy(float), r["close"].to_numpy(float))
    return out


# ------------------------------------------------------------------------------------------------ own C1 allocate
def own_allocate(net, cur, lim, p):
    """Contract C1 allocate(), written from the contract text. Returns (target, info)."""
    names = list(net)
    clipped = {}
    for s in names:
        L = lim[s] if (lim[s] == lim[s] and lim[s] >= 0) else 0.0
        n = net[s] if net[s] == net[s] else 0.0
        clipped[s] = n if abs(n) <= L else np.sign(n) * L
    level, req = {}, {}
    for s in names:
        c, t = cur[s], clipped[s]
        if c != 0 and np.sign(t) == -np.sign(c):          # sign change: to 0 first, the rest is an increase
            level[s], req[s] = 0.0, abs(t)
        elif abs(t) <= abs(c):                             # decrease or hold
            level[s] = t
        else:
            level[s], req[s] = c, abs(t) - abs(c)
    room0 = p["gross_cap_usd"] - sum(abs(v) for v in level.values())
    room = max(room0, 0.0)
    order = sorted(req, key=lambda s: (abs(cur[s]) / lim[s], s))
    tgt, grant = dict(level), {}
    for s in order:
        g = min(req[s], room)
        room -= g
        grant[s] = g
        tgt[s] = clipped[s] if g >= req[s] else level[s] + np.sign(clipped[s]) * g
    lo = sum(v for v in tgt.values() if v > 0)
    sh = -sum(v for v in tgt.values() if v < 0)
    side = ""
    short_of = [s for s in req if grant[s] < req[s]]
    if lo + sh > 0 and abs(lo - sh) > p["neutral_tol"] * (lo + sh):
        side, big, small = ("long", lo, sh) if lo > sh else ("short", sh, lo)
        larger = [s for s in names if (tgt[s] > 0 if lo > sh else tgt[s] < 0)]
        held = sum(abs(level[s]) for s in larger)
        for s in larger:
            if not short_of:                               # every increase fitted: one factor for the whole side
                tgt[s] *= small / big
            elif held < small:                             # room ran short: this step's increases give way first
                tgt[s] = level[s] + (tgt[s] - level[s]) * (small - held) / (big - held)
            elif held - small <= p["neutral_tol"] * (held + small):
                tgt[s] = level[s]
            else:                                          # what is held is too much by itself
                tgt[s] = level[s] * small / held
    tie = False
    if short_of and len(req) >= 2:                         # would most-allocated-first split the room differently?
        r2, alt = max(room0, 0.0), {}
        for s in reversed(order):
            alt[s] = min(req[s], r2)
            r2 -= alt[s]
        tie = any(abs(alt[s] - grant[s]) > 1e-9 for s in req)
    return tgt, {"clipped": clipped, "room_short": bool(short_of), "tie": tie, "neutral": side}


def test_own_allocate_least_allocated_first_hand_case():
    """Sanity of the verifier's own allocate on a hand case: room 100 short; B is least allocated and gets it."""
    p = dict(DEFAULTS, gross_cap_usd=1000.0, neutral_tol=10.0)
    tgt, info = own_allocate({"A": 600.0, "B": 300.0}, {"A": 500.0, "B": 100.0}, {"A": 1000.0, "B": 1000.0}, p)
    # room = 1000 - 600 = 400; order B (0.1) then A (0.5): B +200 (full), A +100 of 100 requested -> full too
    assert tgt == {"A": 600.0, "B": 300.0} and not info["room_short"]
    tgt, info = own_allocate({"A": 900.0, "B": 600.0}, {"A": 500.0, "B": 100.0}, {"A": 1000.0, "B": 1000.0}, p)
    # room 400: B asks 500 -> gets 400; A gets nothing
    assert tgt == {"A": 500.0, "B": 500.0} and info["room_short"] and info["tie"]


# ------------------------------------------------------------------------------------------------ default OFF
def test_without_inventory_flag_the_cli_takes_the_v1_path(monkeypatch):
    from src.bot import run_bot, strategy
    calls = []
    monkeypatch.setattr(run_bot, "_run_replay_cli", lambda args, limits: calls.append(("v1", args.label)) or 0)
    monkeypatch.setattr(run_bot, "_run_inventory_cli", lambda args: calls.append(("v2",)) or 0)
    monkeypatch.setattr(strategy, "replay_inventory", lambda *a, **k: pytest.fail("v2 replay reached without --inventory"))
    assert run_bot.main(["--mode", "replay", "--start", "2024-01-02", "--end", "2024-01-05"]) == 0
    assert calls == [("v1", "v1")]
    calls.clear()
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2024-01-02", "--end", "2024-01-05"]) == 0
    assert calls == [("v2",)]


def test_inventory_needs_unlock_for_2025_and_refuses_after_holdout(monkeypatch, capsys):
    from src.bot import run_bot, strategy
    monkeypatch.setattr(strategy, "replay_inventory", lambda *a, **k: pytest.fail("must be refused before replaying"))
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2025-01-01", "--end", "2025-02-01"]) == 2
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2025-01-01", "--end", "2026-10-30"]) == 2
    assert "REFUSED" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ published runs
@pytest.mark.parametrize("key", list(WINDOWS))
def test_published_run_used_the_contract_defaults(pub, key):
    js = pub[key]["json"]
    for k, v in DEFAULTS.items():
        assert js["params"][k] == v, k
    assert js["label"] == "v2" and js["variant"] == "hedged" and js["use_kill"] and not js["use_stops"]
    assert js["min_order_usd"] == 0 and js["first_step"] == 600


@pytest.mark.parametrize("key", list(WINDOWS))
def test_decision_clock_every_session_quiet_hours_only(pub, key):
    from src.lib import calendar as cal
    steps, daily = pub[key]["steps"], pub[key]["daily"]
    early = set(cal.EARLY_CLOSES)
    days = sorted(daily["date"])
    want = set(pd.DatetimeIndex(cal.trading_days(days[0], days[-1])).strftime("%Y-%m-%d"))
    assert set(days) == want                                       # one daily row per official session
    for d, g in steps.groupby("date"):
        last = 750 if d in early else 930
        assert list(g["minute"]) == list(range(600, last + 1, 30)), d
    o = pub[key]["orders"]
    m = pd.to_datetime(o["ts"], utc=True).dt.tz_convert(NY)
    mins = m.dt.hour * 60 + m.dt.minute
    assert mins.min() >= 600 and mins.max() <= 930 and (mins % 30 == 0).all()
    assert set(o["t_ns"]) <= set(steps["t_ns"])                     # fills only at decision minutes
    assert o.groupby("t_ns").size().reindex(steps["t_ns"]).fillna(0).astype(int).tolist() == steps["n_filled"].tolist()


@pytest.mark.parametrize("key", list(WINDOWS))
def test_fills_against_raw_bars_costs_and_part_cap(pub, raw, key):
    """EVERY fill: open of the first raw bar at/after the decision (<= 5 min), mark = close of the last raw bar
    before it, whole shares, hour volume and cost from src.mft.data / src.mft.costs."""
    from src.mft import costs as mft_costs, data as mft_data
    o = pub[key]["orders"]
    assert (o["shares"] == o["shares"].round()).all() and (o["shares"] != 0).all()
    for s in STOCKS:
        t, op, cl = raw[s]
        f = o[o["stock"] == s]
        i = np.searchsorted(t, f["t_ns"].to_numpy(), side="left")
        assert ((t[i] - f["t_ns"].to_numpy()) <= 5 * 60_000_000_000).all()
        assert np.array_equal(op[i], f["fill_ref"].to_numpy()), s
        assert np.array_equal(cl[i - 1], f["mark"].to_numpy()), s
    assert np.allclose(o["notional"], o["shares"].abs() * o["fill_ref"], rtol=1e-12)
    traded = {}                                            # dollars of the earlier orders of that day, stock and direction
    for _, r in o.iterrows():
        ts = pd.Timestamp(r["ts"])
        vol = mft_data.hour_usd_volume_5d(r["stock"], ts)
        assert r["hour_volume_usd"] == pytest.approx(vol, rel=1e-12)
        parent = (ts.date(), r["stock"], r["shares"] > 0)
        bps = mft_costs.cost_bps(r["stock"], ts, r["notional"], mft_data.day_usd_volume_5d(r["stock"], ts), traded.get(parent, 0.0))
        traded[parent] = traded.get(parent, 0.0) + r["notional"]
        assert r["fee_bps"] + r["half_spread_bps"] + r["impact_bps"] == pytest.approx(bps, rel=1e-12)
        assert r["cost_usd"] == pytest.approx(r["notional"] * bps / 1e4, rel=1e-12)
        assert abs(r["planned_usd"]) <= DEFAULTS["part_cap"] * vol * (1 + 1e-12)          # participation cap
        if not r["flatten"]:
            assert r["shares"] == int(r["planned_usd"] / r["mark"])                       # whole shares toward 0


@pytest.mark.parametrize("key", list(WINDOWS))
def test_every_step_limits_kill_and_allocate_match_the_contract(pub, key):
    """Each step: limit = tier*hour_usd_volume_5d*unwind; kill flag = C5; a killed stock has net 0 and target 0;
    target = own allocate(net, before, limit); planned order = clip(target - before, +/- part_cap*vol); the
    rule counters (room short, tie-break, neutrality, limit cut, capped) recomputed equal the CSV and the json."""
    from src.mft import data as mft_data, kill_switch
    steps, o, js = pub[key]["steps"], pub[key]["orders"], pub[key]["json"]
    p = DEFAULTS
    planned = {(r.t_ns, r.stock): r.planned_usd for r in o.itertuples()}
    n_room = n_tie = n_neutral = n_limit = n_capped = 0
    for r in steps.itertuples():
        ts = pd.Timestamp(r.ts)
        net = {s: getattr(r, f"{s}_net") for s in STOCKS}
        cur = {s: getattr(r, f"{s}_before") for s in STOCKS}
        vol = {s: mft_data.hour_usd_volume_5d(s, ts) for s in STOCKS}
        lim = {s: p["tier"] * vol[s] * p["unwind_hours"] for s in STOCKS}
        for s in STOCKS:
            assert getattr(r, f"{s}_limit") == pytest.approx(lim[s], rel=1e-12), (r.ts, s)
            killed = kill_switch.active(s, ts)
            assert bool(getattr(r, f"{s}_kill")) == killed, (r.ts, s)
            if killed:
                assert net[s] == 0 and getattr(r, f"{s}_target") == 0, (r.ts, s)
        tgt, info = own_allocate(net, cur, lim, p)
        for s in STOCKS:
            assert getattr(r, f"{s}_target") == pytest.approx(tgt[s], rel=1e-9, abs=1e-6), (r.ts, s)
            assert abs(tgt[s]) <= lim[s] * (1 + 1e-12)
            want = max(-p["part_cap"] * vol[s], min(p["part_cap"] * vol[s], tgt[s] - cur[s]))
            if (r.t_ns, s) in planned:
                assert planned[(r.t_ns, s)] == pytest.approx(want, rel=1e-9, abs=1e-6), (r.ts, s)
            assert bool(getattr(r, f"{s}_limit_cut")) == (info["clipped"][s] != net[s])
        assert bool(r.room_short) == info["room_short"], r.ts
        assert bool(r.tie) == info["tie"], r.ts
        assert (r.neutral if isinstance(r.neutral, str) else "") == info["neutral"], r.ts
        n_room += info["room_short"]
        n_tie += info["tie"]
        n_neutral += info["neutral"] != ""
        n_limit += any(info["clipped"][s] != net[s] for s in STOCKS)
        n_capped += any(getattr(r, f"{s}_capped") for s in STOCKS)
    b = js["summary"]["bind"]
    assert (b["steps_room_short"], b["steps_tiebreak_decided"], b["steps_neutrality_scaled"],
            b["steps_with_limit_cut"], b["steps_part_cap_cut"]) == (n_room, n_tie, n_neutral, n_limit, n_capped)
    assert b["steps_kill_active"] == int(steps[[f"{s}_kill" for s in STOCKS]].any(axis=1).sum())


def _session_clock():
    """Own trading-session clock: (session day numbers, close minute per session) from the official calendar."""
    from src.lib import calendar as cal
    days = pd.DatetimeIndex(cal.trading_days("2010-01-01", "2030-12-31"))
    dn = ((days - pd.Timestamp("1970-01-01")).days).to_numpy()
    close = np.full(len(dn), 960.0)
    for d, hhmm in cal.EARLY_CLOSES.items():
        h, m = hhmm.split(":")
        close[dn == (pd.Timestamp(d) - pd.Timestamp("1970-01-01")).days] = int(h) * 60 + int(m)
    return dn, close


def _position(ns: np.ndarray, dn, close) -> np.ndarray:
    """Sessions before the New York date + elapsed fraction of that session (0 on a non-session day)."""
    et = pd.DatetimeIndex(pd.to_datetime(ns, utc=True)).tz_convert(NY)
    day = ((et.tz_localize(None).normalize() - pd.Timestamp("1970-01-01")).days).to_numpy()
    minute = et.hour.to_numpy() * 60.0 + et.minute.to_numpy() + et.second.to_numpy() / 60.0
    k = np.searchsorted(dn, day, side="left")
    is_sess = (k < len(dn)) & (dn[np.minimum(k, len(dn) - 1)] == day)
    frac = np.clip((minute - 570.0) / (close[np.minimum(k, len(dn) - 1)] - 570.0), 0.0, 1.0)
    return k + np.where(is_sess, frac, 0.0)


@pytest.mark.parametrize("key", list(WINDOWS))
def test_every_step_net_target_is_the_decayed_c3_signal_known_before_the_step(pub, key):
    """Own decay sum over the C3 parquet (hedged, sources A/B_live/C20/weekly, info_ts strictly before the step):
    net[stock] = base_usd * sum_sources sum_events strength*direction*0.5**(age/tau), 0 if killed."""
    if not EVENTS.exists():
        pytest.skip("C3 events not built")
    ev = pd.read_parquet(EVENTS)
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(SOURCES)]
    dn, close = _session_clock()
    e_ns = _ns(ev["info_ts"])
    e_pos = _position(e_ns, dn, close)
    e_val = ev["strength"].to_numpy(float) * ev["direction"].to_numpy(float)
    e_tau = ev["source"].map(DEFAULTS["tau_sessions"]).to_numpy(float)
    e_stock = ev["stock"].to_numpy()
    steps = pub[key]["steps"]
    s_pos = _position(steps["t_ns"].to_numpy(), dn, close)
    for i, r in enumerate(steps.itertuples()):
        known = e_ns < r.t_ns
        w = e_val * 0.5 ** ((s_pos[i] - e_pos) / e_tau)
        for s in STOCKS:
            want = 0.0 if getattr(r, f"{s}_kill") else DEFAULTS["base_usd"] * w[known & (e_stock == s)].sum()
            assert getattr(r, f"{s}_net") == pytest.approx(want, rel=1e-9, abs=1e-6), (r.ts, s)


@pytest.mark.parametrize("key", list(WINDOWS))
def test_ledger_rebuilt_from_fills_gives_the_daily_pnl_and_summary(pub, raw, key):
    """Shares from the fills, cash = -(shares*fill + cost), borrow 0.5%/yr on overnight shorts at the previous close,
    dividends at the ex-date (data/corporate_actions.csv), equity at the last raw bar before the close."""
    from src.mft import data as mft_data
    o, daily, steps, js = pub[key]["orders"], pub[key]["daily"], pub[key]["steps"], pub[key]["json"]
    sess = mft_data.sessions().set_index(mft_data.sessions()["date"].dt.strftime("%Y-%m-%d"))["close_min"]
    div = pd.read_csv(ROOT / "data" / "corporate_actions.csv", parse_dates=["date"])
    div = div[div["ticker"].isin(STOCKS) & (div["dividend"] > 0)]
    o = o.assign(day=pd.to_datetime(o["ts"], utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d"))
    shares, cash, borrow, divs = dict.fromkeys(STOCKS, 0), 0.0, 0.0, 0.0
    prev_day, prev_close = None, {}
    traded_cost = 0.0
    by_day = {d: g for d, g in o.groupby("day")}
    for _, row in daily.iterrows():
        d = row["date"]
        if prev_day is not None:
            gap = (pd.Timestamp(d) - pd.Timestamp(prev_day)).days
            for s in STOCKS:
                if shares[s] < 0:
                    b = -shares[s] * prev_close[s] * 0.005 * gap / 365.0
                    cash -= b
                    borrow += b
            for _, x in div[(div["date"] > pd.Timestamp(prev_day)) & (div["date"] <= pd.Timestamp(d))].iterrows():
                cash += shares[x["ticker"]] * x["dividend"]
                divs += shares[x["ticker"]] * x["dividend"]
        # check positions before / after each step on this day against the shares held
        for st_row in steps[steps["date"] == d].itertuples():
            g = by_day.get(d)
            fills = g[g["t_ns"] == st_row.t_ns] if g is not None else g
            for s in STOCKS:
                mark = None
                if fills is not None and (fills["stock"] == s).any():
                    mark = fills.loc[fills["stock"] == s, "mark"].iloc[0]
                if mark is not None:
                    assert getattr(st_row, f"{s}_before") == pytest.approx(shares[s] * mark, abs=1e-6)
            if fills is not None:
                for f in fills.itertuples():
                    shares[f.stock] += int(f.shares)
                    cash -= f.shares * f.fill_ref + f.cost_usd
                    traded_cost += f.cost_usd
                    if f.flatten:
                        assert shares[f.stock] == 0
        close_ns = int((pd.Timestamp(d).tz_localize(NY) + pd.Timedelta(minutes=int(sess[d]))).tz_convert("UTC").value)
        for s in STOCKS:
            t, _op, cl = raw[s]
            prev_close[s] = float(cl[np.searchsorted(t, close_ns, side="left") - 1])
            assert row[f"{s}_shares"] == shares[s], (d, s)
        equity = cash + sum(shares[s] * prev_close[s] for s in STOCKS if shares[s])
        assert row["net_pnl"] == pytest.approx(equity, abs=0.01), d
        prev_day = d
    sm = js["summary"]
    assert sm["net_pnl"] == pytest.approx(equity, abs=0.01)
    assert sm["trade_costs"] == pytest.approx(traded_cost, abs=0.01)
    assert sm["borrow"] == pytest.approx(borrow, abs=0.01) and sm["dividends"] == pytest.approx(divs, abs=0.01)
    assert sm["orders"] == len(o) and sm["steps"] == len(steps) and sm["sessions"] == len(daily)
    assert sm["traded_usd"] == pytest.approx(o["notional"].sum(), rel=1e-12)
    curve = np.concatenate([[0.0], daily["net_pnl"].to_numpy(float)])
    assert sm["max_drawdown_usd"] == pytest.approx((curve - np.maximum.accumulate(curve)).min(), abs=0.01)
    pnl = daily["pnl"].to_numpy(float)
    assert sm["sharpe"] == pytest.approx(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252), rel=1e-9)


@pytest.mark.parametrize("key,net", [("2024", "-$40,878"), ("2025_26", "-$137,196")])   # regenerated 04:00 with point-in-time costs
def test_readme_and_html_quote_the_json(pub, key, net):
    js = pub[key]["json"]["summary"]
    assert f"-${abs(js['net_pnl']):,.0f}" == net
    readme = (OUT / "README.md").read_text(encoding="utf-8")
    html = (pub[key]["folder"] / "replay_report.html").read_text(encoding="utf-8")
    assert net in readme and net.replace("-", "") in html.replace("−", "-").replace("-", "")
    b = js["bind"]
    for k in ("steps_room_short", "steps_tiebreak_decided", "steps_part_cap_cut", "steps_kill_active"):
        assert f"{b[k]:,}" in readme, k
    assert "redesign" in readme and "v1 review" in readme


def test_test_window_variants_are_only_the_four_reported():
    runs = sorted(p.name for p in (OUT / "sensitivity" / "test2025_26").iterdir() if p.is_dir())
    assert runs == ["no_kill", "unhedged", "unhedged_no_kill"]


# ------------------------------------------------------------------------------------------------ look-ahead (real data)
def test_real_data_future_events_and_bars_do_not_change_earlier_decisions():
    """Replay a real week twice; the second time an event is stamped EXACTLY at Wed 10:00 ET and every bar that
    starts after Wed 10:00 is doubled. Every step and fill up to and including Wed 10:00 must be identical."""
    from src.bot import inventory as inv, strategy as st
    try:
        deps = st.real_inventory_deps()
        ev = pd.read_parquet(EVENTS)
    except Exception as e:                                       # no cache / data in this checkout
        pytest.skip(f"real data not available: {e}")
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(SOURCES)].reset_index(drop=True)
    a = st.replay_inventory("2024-03-04", "2024-03-08", deps=deps, events=inv.prepare_events(ev))
    cut = pd.Timestamp("2024-03-06 10:00", tz=NY)
    cut_ns = int(cut.tz_convert("UTC").value)
    bomb = ev[ev["event_id"] == ev["event_id"].iloc[-1]].copy()
    bomb["info_ts"] = cut.tz_convert("UTC")
    bomb["strength"] = 50.0
    ev2 = pd.concat([ev, bomb], ignore_index=True)
    bars2 = {}
    for s, b in deps.bars.items():
        nb = st.MinuteBars.__new__(st.MinuteBars)
        nb.t, nb.open, nb.close = b.t, b.open.copy(), b.close.copy()
        later = nb.t > cut_ns
        nb.open[later] *= 2.0
        nb.close[later] *= 2.0
        bars2[s] = nb
    deps2 = type(deps)(**{**vars(deps), "bars": bars2})
    b2 = st.replay_inventory("2024-03-04", "2024-03-08", deps=deps2, events=inv.prepare_events(ev2))
    sa, sb = a["steps"], b2["steps"]
    early_a, early_b = sa[sa["ts"] <= cut], sb[sb["ts"] <= cut]
    pd.testing.assert_frame_equal(early_a.reset_index(drop=True), early_b.reset_index(drop=True))
    oa, ob = a["orders"], b2["orders"]
    pd.testing.assert_frame_equal(oa[oa["ts"] <= cut].reset_index(drop=True), ob[ob["ts"] <= cut].reset_index(drop=True))
    assert not sa[sa["ts"] > cut]["MGM_net"].equals(sb[sb["ts"] > cut]["MGM_net"])   # the bomb does land later
