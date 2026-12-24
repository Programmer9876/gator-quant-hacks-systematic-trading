"""
test_live_loop.py -- tests for src/live/broker.py (contract K1) and src/live/loop.py (the intraday live loop).

Everything runs on a FakeBroker with a pretend clock: nothing touches a network, the Webull SDK or the real clock.
The step function, hour volumes, kill switch and executor are small fakes (the real ones are built by other jobs),
except one test that feeds the REAL src/bot/inventory.step with a tiny events table (skipped if it is not importable).
Expected numbers are worked out by hand in the comments.

Run:  python -m pytest tests/test_live_loop.py -q
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.live import loop
from src.live.broker import Broker, BrokerError, FakeBroker, WebullBroker

NY = "America/New_York"
DAY = "2026-10-05"                                     # a Monday, normal 16:00 close


def ny(text):
    return pd.Timestamp(text, tz=NY)


# ---------------------------------------------------------------------------------------------
# helpers: market, deps, clock
# ---------------------------------------------------------------------------------------------
BASE = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}


def book(**changes):
    """Quotes for all four stocks; changes: STOCK=(bid, ask) or STOCK={'bid':..,'ask':..,'ask_size':..}."""
    out = {}
    for s, (b, a) in BASE.items():
        c = changes.get(s)
        if c is None:
            out[s] = {"bid": b, "ask": a}
        elif isinstance(c, dict):
            out[s] = c
        else:
            out[s] = {"bid": c[0], "ask": c[1]}
    return out


def scripted(script):
    """A fake inventory.step: returns the dollar orders listed for the clock time 'HH:MM' (else none)."""
    def step(state, inputs, params=None):
        key = inputs["now_ts"].strftime("%H:%M")
        return state, [dict(o) for o in script.get(key, [])], {"scripted": key}
    return step


def make_deps(step=None, kill=None, vol=None, executor=None):
    return loop.make_deps(step=step or scripted({}), hour_volume=vol or (lambda s, ts: 10_000_000.0),
                          kill_active=kill or (lambda s, ts: False), executor=executor,
                          daily_vol=lambda s, ts: 0.02, load_events=lambda variant, path: pd.DataFrame())


def resting_executor(broker, stock, side, shares, params=None):
    """A fake executor (same signature as src.live.executor.execute) that leaves a limit order far from the market."""
    oid = broker.place_limit(stock, side, shares, 20.0 if side == "BUY" else 500.0, "rest")
    return {"stock": stock, "side": side, "status": "unfilled", "order_id": oid, "error": None}


class Clock:
    """A pretend clock. sleep() moves time forward and moves the market (the FakeBroker's quotes) with it."""

    def __init__(self, start, broker, prices=None, on_tick=None):
        self.t = ny(start)
        self.broker = broker
        self.prices = prices or (lambda t: book())
        self.on_tick = on_tick
        self.tick()

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        self.tick()

    def tick(self):
        self.broker.set_quotes(self.prices(self.t), self.t)
        if self.on_tick:
            self.on_tick(self.t)


def run(tmp_path, broker, deps, start=DAY + " 09:58", prices=None, on_tick=None, **cfg):
    """run_day on the pretend clock. Returns (exit code, records of the day log, printed lines, clock)."""
    config = loop.Config(log_dir=tmp_path, **cfg)
    clock = Clock(start, broker, prices, on_tick)
    out = []
    code = loop.run_day(config, broker, deps, clock.now, clock.sleep, say=out.append)
    return code, loop.DayLog(tmp_path / (DAY + ".jsonl")).read(), out, clock


def one_loop(tmp_path, broker, deps, **cfg):
    """A LiveLoop to call step() on directly."""
    config = loop.Config(log_dir=tmp_path, **cfg)
    log = loop.DayLog(tmp_path / (DAY + ".jsonl"))
    return loop.LiveLoop(broker, config, deps, log), log


def steps_of(records):
    return [r for r in records if r["kind"] == "step"]


def hhmm(record):
    return pd.Timestamp(record["ts"]).strftime("%H:%M")


# ---------------------------------------------------------------------------------------------
# K1: FakeBroker
# ---------------------------------------------------------------------------------------------
def test_fake_broker_buy_fills_at_the_ask_and_moves_cash_and_positions():
    b = FakeBroker(quotes=book(), cash=100_000.0, fee_per_share=0.01, now="2026-10-05 14:00")
    oid = b.place_limit("MGM", "BUY", 100, 40.05, "t1")
    # fills at the ask 40.02 (not at the limit): cash = 100000 - 100*40.02 - 100*0.01 = 95_997.00
    assert b.positions() == {"MGM": 100}
    assert b.cash() == pytest.approx(95_997.0)
    assert b.open_orders() == []
    fills = b.fills_since(None)
    assert len(fills) == 1 and fills[0]["order_id"] == oid
    assert (fills[0]["stock"], fills[0]["side"], fills[0]["shares"], fills[0]["price"]) == ("MGM", "BUY", 100, 40.02)
    assert fills[0]["fee"] == pytest.approx(1.0)


def test_fake_broker_sell_can_go_short_and_a_flat_stock_disappears():
    b = FakeBroker(quotes=book(), cash=0.0)
    b.place_limit("WYNN", "SELL", 10, 99.0, "s")           # sells at the bid 100.00 -> short 10, cash +1000
    assert b.positions() == {"WYNN": -10} and b.cash() == pytest.approx(1000.0)
    b.place_limit("WYNN", "BUY", 10, 101.0, "c")           # buys back at the ask 100.05 -> flat, cash 1000 - 1000.5
    assert b.positions() == {} and b.cash() == pytest.approx(-0.5)


def test_fake_broker_limit_that_is_not_marketable_rests_and_fills_when_the_market_moves():
    b = FakeBroker(quotes=book(), now="2026-10-05 14:00")
    oid = b.place_limit("MGM", "BUY", 50, 39.50, "rest")  # ask is 40.02 > 39.50 -> rests
    assert b.positions() == {} and [o["order_id"] for o in b.open_orders()] == [oid]
    b.set_quotes(book(MGM=(39.40, 39.45)), "2026-10-05 14:05")   # ask 39.45 <= 39.50 -> fills at 39.45
    assert b.positions() == {"MGM": 50} and b.open_orders() == []
    assert b.fills_since(None)[0]["price"] == 39.45


def test_fake_broker_displayed_size_limits_a_fill_and_the_rest_waits():
    b = FakeBroker(quotes=book(MGM={"bid": 40.0, "ask": 40.02, "ask_size": 300}))
    b.place_limit("MGM", "BUY", 1000, 40.02, "big")
    assert b.positions() == {"MGM": 300}
    assert b.open_orders()[0]["shares"] == 700             # 1000 - 300 still open
    b.place_limit("MGM", "BUY", 100, 40.02, "second")      # the displayed 300 is used up in this quote moment
    assert b.positions() == {"MGM": 300}
    b.set_quotes(book(MGM={"bid": 40.0, "ask": 40.02, "ask_size": 300}))   # new quote moment: 300 shares to take
    assert b.positions() == {"MGM": 600}                   # the older order (700 left) takes them first


def test_fake_broker_cancel_and_fills_since():
    b = FakeBroker(quotes=book(), now="2026-10-05 14:00")
    oid = b.place_limit("MGM", "BUY", 10, 30.0, "x")
    assert b.cancel(oid) is True and b.cancel(oid) is False and b.cancel("nope") is False
    b.place_limit("MGM", "BUY", 10, 41.0, "a")             # fills at 14:00
    b.set_quotes(book(), "2026-10-05 14:30")
    b.place_limit("MGM", "BUY", 5, 41.0, "b")              # fills at 14:30
    assert [f["shares"] for f in b.fills_since(None)] == [10, 5]
    assert [f["shares"] for f in b.fills_since("2026-10-05 14:00")] == [5]    # strictly after
    assert b.fills_since("2026-10-05 15:00") == []


def test_fake_broker_rejects_bad_orders_and_can_fail_on_demand():
    b = FakeBroker(quotes=book())
    for args in [("MGM", "HOLD", 1, 40.0), ("MGM", "BUY", 0, 40.0), ("MGM", "BUY", 1.5, 40.0),
                 ("MGM", "BUY", 1, 0.0), ("MGM", "BUY", 1, float("nan")), ("MGM", "BUY", True, 40.0)]:
        with pytest.raises(BrokerError):
            b.place_limit(*args, "t")
    with pytest.raises(BrokerError):
        b.place_limit("ZZZ", "BUY", 1, 40.0, "t")          # no quote for that stock
    b.fail_next("quotes", 2)
    for _ in range(2):
        with pytest.raises(BrokerError):
            b.quotes(["MGM"])
    assert "MGM" in b.quotes(["MGM", "ZZZ"]) and "ZZZ" not in b.quotes(["MGM", "ZZZ"])


def test_fake_broker_is_deterministic():
    def day():
        b = FakeBroker(quotes=book(MGM={"bid": 40.0, "ask": 40.02, "ask_size": 200}), now="2026-10-05 14:00")
        b.place_limit("MGM", "BUY", 500, 40.02, "a")
        b.set_quotes(book(MGM={"bid": 40.1, "ask": 40.12, "ask_size": 200}), "2026-10-05 14:01")
        return b.positions(), b.cash(), b.fills_since(None), b.open_orders()
    assert day() == day()


def test_the_interface_class_has_all_k1_methods_and_nothing_imports_the_webull_sdk():
    for name in ["quotes", "positions", "cash", "place_limit", "cancel", "open_orders", "fills_since"]:
        with pytest.raises(NotImplementedError):
            getattr(Broker(), name)(*([None] * {"place_limit": 5, "cancel": 1, "fills_since": 1, "quotes": 1}.get(name, 0)))
    assert "webull" not in sys.modules                      # importing the module must not need the SDK


# ---------------------------------------------------------------------------------------------
# WebullBroker with fake SDK clients (no network, no SDK)
# ---------------------------------------------------------------------------------------------
class Resp:
    """Looks like the requests.Response the SDK returns."""

    def __init__(self, data, status=200):
        self._data, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self._data


def fake_webull(positions=None, open_rows=None, boom=None):
    placed, cancelled = [], []

    def position(acct):
        if boom:
            raise RuntimeError(boom)
        return Resp(positions or [])

    trade = SimpleNamespace(
        account_v2=SimpleNamespace(get_account_position=position,
                                   get_account_balance=lambda acct: Resp({"total_cash_balance": "12345.5"})),
        order_v3=SimpleNamespace(place_order=lambda acct, orders: (placed.append((acct, orders)), Resp({"ok": 1}))[1],
                                 cancel_order=lambda acct, cid: (cancelled.append(cid), Resp({"ok": 1}))[1],
                                 get_order_open=lambda acct: Resp({"orders": open_rows or []})))
    data = SimpleNamespace(market_data=SimpleNamespace(get_snapshot=lambda syms, cat: Resp(
        [{"symbol": "MGM", "bid": "40.00", "ask": "40.02", "bid_size": "300", "ask_size": "500", "price": "40.01"},
         {"symbol": "WYNN", "bid": "100", "ask": "100.05", "bid_size": "1", "ask_size": "2", "price": "100.02"}])))
    return trade, data, placed, cancelled


def test_webull_broker_maps_the_sdk_replies_to_k1(tmp_path):
    rows = [{"symbol": "MGM", "quantity": "100", "market_value": "4000"},
            {"symbol": "WYNN", "quantity": "-20", "market_value": "-2000"},
            {"symbol": "RRR", "quantity": "5", "market_value": "-300"}]       # positive quantity, negative value = short
    trade, data, placed, cancelled = fake_webull(positions=rows, open_rows=[
        {"client_order_id": "abc", "symbol": "MGM", "side": "buy", "quantity": "10", "limit_price": "39.5"}])
    b = WebullBroker(clients=(trade, data, "ACC1"), paper=True, pause_s=0)
    q = b.quotes(["MGM", "WYNN", "ZZZ"])
    assert set(q) == {"MGM", "WYNN"}                                           # an unknown symbol is simply absent
    assert (q["MGM"]["bid"], q["MGM"]["ask"], q["MGM"]["bid_size"], q["MGM"]["last"]) == (40.0, 40.02, 300.0, 40.01)
    assert isinstance(q["MGM"]["ts"], pd.Timestamp)
    assert b.positions() == {"MGM": 100.0, "WYNN": -20.0, "RRR": -5.0}
    assert b.cash() == 12345.5
    oid = b.place_limit("MGM", "BUY", 7, 40.02, "tagx")
    acct, orders = placed[0]
    o = orders[0]
    assert acct == "ACC1" and o["client_order_id"] == oid
    assert (o["symbol"], o["side"], o["order_type"], o["time_in_force"], o["quantity"], o["limit_price"]) == \
        ("MGM", "BUY", "LIMIT", "DAY", "7", "40.02")
    assert b.cancel("abc") is True and cancelled == ["abc"]
    oo = b.open_orders()
    assert (oo[0]["order_id"], oo[0]["stock"], oo[0]["side"], oo[0]["shares"], oo[0]["limit"]) == ("abc", "MGM", "BUY", 10.0, 39.5)
    with pytest.raises(NotImplementedError):
        b.fills_since(None)                                                    # unfinished on purpose, says so


def test_webull_broker_scrubs_keys_from_errors(tmp_path):
    env = tmp_path / ".env"
    env.write_text("WEBULL_APP_KEY=abcd1234key\nWEBULL_APP_SECRET=zyxw9876secret\nWEBULL_ACCOUNT_TYPE=paper\n", encoding="utf-8")
    trade, data, _, _ = fake_webull(boom="rejected key abcd1234key and zyxw9876secret")
    b = WebullBroker(env_path=env, clients=(trade, data, "ACC1"), pause_s=0)
    assert b.is_paper is True
    with pytest.raises(BrokerError) as err:
        b.positions()
    assert "abcd1234key" not in str(err.value) and "zyxw9876secret" not in str(err.value) and "***" in str(err.value)


def test_webull_broker_is_paper_only_and_reports_a_missing_sdk(tmp_path):
    real = tmp_path / "real.env"
    real.write_text("WEBULL_APP_KEY=k1234\nWEBULL_APP_SECRET=s1234\n", encoding="utf-8")
    b = WebullBroker(env_path=real, pause_s=0)
    assert b.is_paper is False
    with pytest.raises(BrokerError, match="REFUSED"):
        b.quotes(["MGM"])
    paper = tmp_path / "paper.env"
    paper.write_text("WEBULL_APP_KEY=k1234\nWEBULL_APP_SECRET=s1234\nWEBULL_ACCOUNT_TYPE=paper\n", encoding="utf-8")
    b2 = WebullBroker(env_path=paper, pause_s=0, sdk_loader=lambda: (None, "No module named webull"))
    assert b2.is_paper is True
    with pytest.raises(BrokerError, match="SDK not available"):
        b2.quotes(["MGM"])
    sandbox = tmp_path / "sb.env"
    sandbox.write_text("WEBULL_ENV=sandbox\n", encoding="utf-8")
    assert WebullBroker(env_path=sandbox).is_paper is True                    # Webull's test environment is not real money
    nokeys = tmp_path / "nokeys.env"
    nokeys.write_text("WEBULL_ACCOUNT_TYPE=paper\n", encoding="utf-8")
    with pytest.raises(BrokerError, match="keys missing"):
        WebullBroker(env_path=nokeys, sdk_loader=lambda: (object(), None)).quotes(["MGM"])


# ---------------------------------------------------------------------------------------------
# the day's calendar
# ---------------------------------------------------------------------------------------------
def test_scheduled_times_normal_day_early_close_weekend_holiday():
    t = loop.scheduled_times(DAY)
    assert [x.strftime("%H:%M") for x in t] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00",
                                                "13:30", "14:00", "14:30", "15:00", "15:30"]
    assert all(x.tzinfo is not None for x in t)
    early = loop.scheduled_times("2026-11-27")                                # day after Thanksgiving, closes 13:00
    assert [x.strftime("%H:%M") for x in early] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30"]
    assert loop.scheduled_times("2026-10-03") == []                           # Saturday
    assert loop.scheduled_times("2026-11-26") == []                           # Thanksgiving
    assert [x.strftime("%H:%M") for x in loop.scheduled_times(DAY, 60)] == ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00"]


def test_inside_window():
    assert loop.inside_window(ny(DAY + " 10:00")) and loop.inside_window(ny(DAY + " 15:30"))
    assert not loop.inside_window(ny(DAY + " 09:59")) and not loop.inside_window(ny(DAY + " 15:31"))
    assert not loop.inside_window(ny("2026-10-03 11:00"))                     # Saturday
    assert not loop.inside_window(ny("2026-11-27 13:30"))                     # after the early close


# ---------------------------------------------------------------------------------------------
# quotes, dollars -> shares
# ---------------------------------------------------------------------------------------------
def test_check_quote():
    now = ny(DAY + " 11:00")
    ok = {"bid": 40.0, "ask": 40.02, "ts": now}
    assert loop.check_quote(ok, now) == ""
    assert loop.check_quote(None, now) == "no quote"
    assert "two-sided" in loop.check_quote({"bid": None, "ask": 40.0, "ts": now}, now)
    assert "crossed" in loop.check_quote({"bid": 40.1, "ask": 40.0, "ts": now}, now)
    assert "wider" in loop.check_quote({"bid": 40.0, "ask": 40.5, "ts": now}, now)              # 125 bp
    assert "old" in loop.check_quote({"bid": 40.0, "ask": 40.02, "ts": now - pd.Timedelta(minutes=5)}, now)
    assert loop.check_quote({"bid": 40.0, "ask": 40.02, "ts": now - pd.Timedelta(minutes=5)}, now, max_age_s=1e9) == ""


def test_usd_orders_to_shares():
    quotes = {s: {"bid": b, "ask": a} for s, (b, a) in BASE.items()}
    marks = {s: (b + a) / 2 for s, (b, a) in BASE.items()}
    rows = loop.usd_orders_to_shares(
        [{"stock": "MGM", "usd": 40_100.0},      # BUY at ask 40.02: 40100 // 40.02 = 1001 (1002 shares would cost 40100.04)
         {"stock": "WYNN", "usd": -50_010.0},    # SELL at bid 100.00: 500.1 -> 500
         {"stock": "RRR", "usd": 50.0},          # 50 // 60.04 = 0 -> skipped
         {"stock": "BYD", "usd": 0.0}],          # zero order is dropped
        held={}, quotes=quotes, marks=marks)
    assert [(r["stock"], r["side"], r["shares"], r["limit"]) for r in rows] == \
        [("MGM", "BUY", 1001, 40.02), ("WYNN", "SELL", 500, 100.0), ("RRR", "BUY", 0, 60.04)]
    assert "under 1 share" in rows[2]["note"]


def test_usd_orders_reducing_closing_flipping_and_blocked():
    quotes = {s: {"bid": b, "ask": a} for s, (b, a) in BASE.items()}
    marks = {s: (b + a) / 2 for s, (b, a) in BASE.items()}
    held = {"MGM": 1000.0, "WYNN": -100.0}
    # MGM held 1000 (= $40,010). SELL $20,000 reduces: 20000 // 40.00 = 500 shares.
    # WYNN short 100 (= -$10,002.5). BUY $15,000 would flip: it only closes -> 100 shares, note says the other side comes later.
    rows = loop.usd_orders_to_shares([{"stock": "MGM", "usd": -20_000.0}, {"stock": "WYNN", "usd": 15_000.0},
                                      {"stock": "RRR", "usd": 9_000.0}, {"stock": "BYD", "usd": -9_000.0}],
                                     held, {k: v for k, v in quotes.items() if k != "BYD"}, marks,
                                     blocked={"RRR": "an old order is still working"})
    by = {r["stock"]: r for r in rows}
    assert (by["MGM"]["side"], by["MGM"]["shares"]) == ("SELL", 500)
    assert (by["WYNN"]["side"], by["WYNN"]["shares"]) == ("BUY", 100) and "closes the position" in by["WYNN"]["note"]
    assert by["RRR"]["shares"] == 0 and "old order" in by["RRR"]["note"]
    assert by["BYD"]["shares"] == 0 and "no usable quote" in by["BYD"]["note"]
    # an order that reduces by more than we hold is capped at the shares held (flat afterwards, never short through zero)
    rows = loop.usd_orders_to_shares([{"stock": "MGM", "usd": -50_000.0}], {"MGM": 1000.0}, quotes, marks)
    assert rows[0]["shares"] == 1000


def test_jsonable_and_day_log(tmp_path):
    x = {("A", "MGM"): np.float64(1.5), "nan": float("nan"), "ts": ny(DAY + " 10:00"), "n": np.int64(3),
         "flag": np.bool_(True), "list": (1, 2), "none": None}
    j = loop.jsonable(x)
    assert j == {"A|MGM": 1.5, "nan": None, "ts": "2026-10-05T10:00:00-04:00", "n": 3, "flag": True, "list": [1, 2], "none": None}
    json.dumps(j)                                                            # really plain JSON
    log = loop.DayLog(tmp_path / "sub" / "d.jsonl")
    log.write(kind="a", v=1)
    with open(log.path, "a", encoding="utf-8") as f:
        f.write('{"kind": "half writ')                                       # a crash in the middle of a line
    assert log.read() == [{"kind": "a", "v": 1}]


# ---------------------------------------------------------------------------------------------
# a scripted day
# ---------------------------------------------------------------------------------------------
SCRIPT = {"10:00": [{"stock": "MGM", "usd": 40_100.0}, {"stock": "WYNN", "usd": -50_010.0}],
          "11:00": [{"stock": "MGM", "usd": -20_010.0}]}


def test_scripted_day_paper_runs_every_30_minutes_and_logs_every_decision(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out, clock = run(tmp_path, broker, make_deps(step=scripted(SCRIPT)), send=True)
    assert code == 0
    kinds = [r["kind"] for r in recs]
    assert kinds[:2] == ["begin", "start"] and kinds[-1] == "end"
    assert (kinds.count("step"), kinds.count("account"), kinds.count("order"), kinds.count("fill")) == (12, 12, 3, 3)
    assert [hhmm(r) for r in steps_of(recs)] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00",
                                                 "13:30", "14:00", "14:30", "15:00", "15:30"]
    assert recs[-1]["reason"] == "day_complete" and recs[-1]["steps"] == 12
    assert recs[1]["equity0"] == 1_000_000.0
    # 10:00: MGM +1001 at 40.02, WYNN -500 at 100.00.  11:00: held 1001 (= $40,050), SELL $20,010 reduces -> 500 shares at the bid 40.00.
    first = steps_of(recs)[0]
    assert [(r["stock"], r["side"], r["shares"], r["limit"]) for r in first["share_orders"]] == \
        [("MGM", "BUY", 1001, 40.02), ("WYNN", "SELL", 500, 100.0)]
    assert len(first["fills"]) == 2 and all(f["shares"] > 0 for f in first["fills"])
    assert "fallback" in first["executor"]                                    # no executor given -> touch orders
    third = steps_of(recs)[2]
    assert [(r["stock"], r["side"], r["shares"]) for r in third["share_orders"]] == [("MGM", "SELL", 500)]
    assert broker.positions() == {"MGM": 501, "WYNN": -500}
    # cash = 1,000,000 - 1001*40.02 + 500*100.00 + 500*40.00 = 1,029,939.98
    assert broker.cash() == pytest.approx(1_029_939.98)
    assert [c for c in broker.calls if c[0] == "place_limit"] == [
        ("place_limit", "MGM", "BUY", 1001, 40.02, "live1000-MGM"), ("place_limit", "WYNN", "SELL", 500, 100.0, "live1000-WYNN"),
        ("place_limit", "MGM", "SELL", 500, 40.0, "live1100-MGM")]
    assert all(r["errors"] == [] for r in steps_of(recs))
    assert steps_of(recs)[-1]["pnl"] == pytest.approx(steps_of(recs)[-1]["equity"] - 1_000_000.0)


def test_the_log_has_the_line_types_and_fields_the_dashboard_reads(tmp_path):
    # src/live/dashboard.py documents its input format; this checks the loop writes it (without importing the dashboard)
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps(step=scripted(SCRIPT))
    code, recs, out, clock = run(tmp_path, broker, deps, send=True, params={"gross_cap_usd": 123_000.0})
    first = steps_of(recs)[0]
    assert first["orders"] == [{"stock": "MGM", "usd": 40_100.0}, {"stock": "WYNN", "usd": -50_010.0}]    # K2 orders
    assert set(first["kill_active"]) == {"MGM", "WYNN", "RRR", "BYD"} and first["stop_hit"] == {}        # no signal, so no stop
    assert first["gross_cap_usd"] == 123_000.0 and first["log"] == {"scripted": "10:00"}
    assert first["quotes"]["MGM"]["bid"] == 40.0 and first["quotes"]["MGM"]["ask"] == 40.02
    acct = [r for r in recs if r["kind"] == "account"][0]
    assert acct["cash"] == 1_000_000.0 and acct["positions"]["MGM"] == 0 and "equity" in acct
    orders = [r for r in recs if r["kind"] == "order"]
    assert [(o["stock"], o["side"], o["shares"], o["limit"]) for o in orders[:2]] == [("MGM", "BUY", 1001, 40.02), ("WYNN", "SELL", 500, 100.0)]
    assert all(o["order_id"].startswith("F") and o["ref_price"] for o in orders)
    fills = [r for r in recs if r["kind"] == "fill"]
    assert {f["order_id"] for f in fills} == {o["order_id"] for o in orders}                 # fills link to the logged orders
    assert all(set(f) >= {"ts", "order_id", "stock", "side", "shares", "price", "fee", "ref_price"} for f in fills)


def test_cancelled_old_orders_are_logged_as_cancel_lines(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps(step=scripted({"10:00": [{"stock": "MGM", "usd": 40_100.0}]}), executor=resting_executor)
    lp, log = one_loop(tmp_path, broker, deps, send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    lp.step(ny(DAY + " 10:00"))
    oid = broker.open_orders()[0]["order_id"]
    broker.set_quotes(book(), ny(DAY + " 10:30"))
    lp.step(ny(DAY + " 10:30"))
    assert [(r["kind"], r["order_id"]) for r in log.read() if r["kind"] == "cancel"] == [("cancel", oid)]


def test_dry_run_plans_and_logs_but_sends_nothing(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out, clock = run(tmp_path, broker, make_deps(step=scripted(SCRIPT)), send=False)
    assert code == 0
    assert broker.calls == [] and broker.positions() == {} and broker.fills_since(None) == []
    first = steps_of(recs)[0]
    assert [r["shares"] for r in first["share_orders"]] == [1001, 500]        # the plan is still logged
    assert "exec" not in first and any("dry run" in n for n in first["notes"])
    assert recs[0]["mode"] == "dry-run"


def test_run_started_late_skips_the_slots_that_are_over(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out, clock = run(tmp_path, broker, make_deps(), start=DAY + " 11:07")
    assert [hhmm(r) for r in steps_of(recs)] == ["11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:30"]


def test_once_runs_one_step_now(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out, clock = run(tmp_path, broker, make_deps(step=scripted({"11:07": [{"stock": "MGM", "usd": 40_100.0}]})),
                                 start=DAY + " 11:07", once=True, send=True)
    assert code == 0 and [hhmm(r) for r in steps_of(recs)] == ["11:07"]
    assert recs[-1]["reason"] == "once_done"
    assert broker.positions() == {"MGM": 1001}


def test_nothing_to_do_on_a_weekend_or_after_the_last_run(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    config = loop.Config(log_dir=tmp_path)
    for when in ["2026-10-03 11:00", DAY + " 15:45"]:                          # Saturday; Monday after 15:30
        out = []
        assert loop.run_day(config, broker, make_deps(), lambda w=when: ny(w), lambda s: None, say=out.append) == 0
        assert "Nothing to do" in out[0]
    assert broker.calls == []


# ---------------------------------------------------------------------------------------------
# the stops
# ---------------------------------------------------------------------------------------------
def test_kill_switch_flattens_that_stock_and_the_loop_goes_on(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"MGM": 1000, "WYNN": -500})
    kill = lambda s, ts: s == "MGM" and ts >= ny(DAY + " 11:00")              # MGM is killed from 11:00
    code, recs, out, clock = run(tmp_path, broker, make_deps(kill=kill), send=True)
    assert code == loop.EXIT_OK and len(steps_of(recs)) == 12 and not [r for r in recs if r["kind"] == "halt"]
    at_11 = steps_of(recs)[2]
    assert hhmm(at_11) == "11:00" and at_11["kill_active"]["MGM"] is True and at_11["flatten_left"] == {}
    assert [(f["stock"], f["side"], f["shares"]) for f in at_11["flatten"]] == [("MGM", "SELL", 1000)]
    assert broker.positions() == {"WYNN": -500}                                # MGM flat, WYNN untouched (not killed)
    assert all("Kill switch is ON for MGM" in r["alerts"][0][1] for r in steps_of(recs)[2:])                # loud in every step


def test_kill_switch_without_flattening_only_stops(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"MGM": 1000})
    code, recs, out, clock = run(tmp_path, broker, make_deps(kill=lambda s, ts: s == "MGM"), send=True, flatten_on_kill=False)
    assert code == loop.EXIT_RISK and broker.positions() == {"MGM": 1000} and broker.calls == []


def test_kill_switch_in_a_dry_run_sends_nothing(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"MGM": 1000})
    code, recs, out, clock = run(tmp_path, broker, make_deps(kill=lambda s, ts: s == "MGM"), send=False)
    first = steps_of(recs)[0]
    assert code == loop.EXIT_RISK and broker.calls == [] and first["flatten_would"][0]["shares"] == 1000
    assert first["flatten_left"] == {"MGM": {"shares": 1000, "why": "dry run"}}


def test_daily_loss_limit_stops_the_loop_and_is_remembered_for_the_day(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"MGM": 10_000})
    # start equity = 1,000,000 + 10,000 * 40.01 = 1,400,100  ->  limit 1% = 14,001.
    # From 11:00 MGM mid is 38.01: loss = 10,000 * 2.00 = 20,000 > limit -> stop. 10:00 and 10:30 lose nothing.
    prices = lambda t: book(MGM=(38.00, 38.02)) if t >= ny(DAY + " 11:00") else book()
    deps = make_deps(step=scripted({"11:00": [{"stock": "WYNN", "usd": 10_000.0}]}))     # an order the stop must prevent
    code, recs, out, clock = run(tmp_path, broker, deps, prices=prices, send=True)
    assert code == loop.EXIT_RISK
    assert [hhmm(r) for r in steps_of(recs)] == ["10:00", "10:30", "11:00"]
    last = steps_of(recs)[-1]
    assert last["halted"] == "daily_loss_limit" and last["pnl"] == pytest.approx(-20_000.0)
    assert last["loss_limit"] == pytest.approx(14_001.0)
    assert [c for c in broker.calls if c[0] == "place_limit"] == []           # the 11:00 order was never sent
    # same day again: refused, nothing is read from the broker
    out2 = []
    again = loop.run_day(loop.Config(log_dir=tmp_path, send=True), broker, deps, lambda: ny(DAY + " 13:00"), lambda s: None, say=out2.append)
    assert again == loop.EXIT_REFUSED and "loss limit" in out2[0]


def test_loss_limit_uses_the_capital_given_not_the_equity(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"MGM": 10_000})
    prices = lambda t: book(MGM=(39.50, 39.52)) if t >= ny(DAY + " 11:00") else book()       # loss 10,000 * 0.5 = 5,000
    code, recs, out, clock = run(tmp_path, broker, make_deps(), prices=prices, capital=400_000.0)   # 1% = 4,000 < 5,000
    assert code == loop.EXIT_RISK and [hhmm(r) for r in steps_of(recs)] == ["10:00", "10:30", "11:00"]


def test_restart_on_the_same_day_keeps_the_starting_equity(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps()
    lp, log = one_loop(tmp_path, broker, deps)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    lp.step(ny(DAY + " 10:00"))
    broker._cash = 990_000.0                                                  # the account lost $10,000 meanwhile
    lp2, _ = one_loop(tmp_path, broker, deps)                                  # a new process, same day, same log
    assert lp2.equity0 == 1_000_000.0
    rec = lp2.step(ny(DAY + " 10:30"))
    assert rec["pnl"] == pytest.approx(-10_000.0)                              # exactly 1% of 1,000,000 -> stops
    assert lp2.halted == "daily_loss_limit"


def test_start_equity_is_not_taken_from_another_account_or_mode_in_the_same_day_log(tmp_path):
    # The day log is one file per date. A fake smoke test ($1,000,000) must not set the baseline of the real paper account.
    smoke = FakeBroker(cash=1_000_000.0)
    smoke.set_quotes(book(), ny(DAY + " 10:00"))
    assert loop.run_day(loop.Config(log_dir=tmp_path, once=True), smoke, make_deps(),
                        lambda: ny(DAY + " 10:00"), lambda s: None, say=lambda *_: None) == 0
    # (a) bigger paper account ($1,100,000) loses $55,000 = 5%: the 1% limit (11,000 of its own capital) must trip
    big = FakeBroker(cash=1_100_000.0)
    lp, log = one_loop(tmp_path, big, make_deps(), send=True)
    assert lp.equity0 is None                                                  # nothing inherited from the smoke test
    big.set_quotes(book(), ny(DAY + " 10:30"))
    lp.step(ny(DAY + " 10:30"))
    assert lp.equity0 == 1_100_000.0
    big._cash -= 55_000.0
    big.set_quotes(book(), ny(DAY + " 11:00"))
    rec = lp.step(ny(DAY + " 11:00"))
    assert rec["pnl"] == pytest.approx(-55_000.0) and rec["loss_limit"] == pytest.approx(11_000.0)
    assert lp.halted == "daily_loss_limit"
    starts = [r for r in log.read() if r["kind"] == "start"]
    assert [(r["equity0"], r["account_key"]) for r in starts] == [(1_000_000.0, "fakebroker:paper|dry-run"),
                                                                   (1_100_000.0, "fakebroker:paper|paper")]
    # (b) the reverse: a SMALLER account of another kind ($500,000, paper mode) must not be halted at once by the $1,100,000
    # baseline or by the halt of the account above (the loss halt is per account too)
    class OtherFake(FakeBroker):
        def account_key(self):
            return "otherfake:paper"

    small = OtherFake(cash=500_000.0)
    lp_small, _ = one_loop(tmp_path, small, make_deps(), send=True)
    small.set_quotes(book(), ny(DAY + " 11:30"))
    rec = lp_small.step(ny(DAY + " 11:30"))
    assert lp_small.halted is None and rec["pnl"] == 0.0 and lp_small.equity0 == 500_000.0


def test_loss_halt_is_remembered_per_account_and_mode(tmp_path):
    base = [{"kind": "halt", "reason": "daily_loss_limit", "account_key": "webull:paper:ab12cd34|paper"},
            {"kind": "start", "equity0": 900.0, "account_key": "webull:paper:ab12cd34|paper"},
            {"kind": "start", "equity0": 777.0, "account_key": "fakebroker:paper|paper"}]
    same = loop.day_state(base, "webull:paper:ab12cd34|paper")
    assert same == {"equity0": 900.0, "loss_halt": True}
    assert loop.day_state(base, "fakebroker:paper|paper") == {"equity0": 777.0, "loss_halt": False}      # fake run: not blocked
    assert loop.day_state(base, "webull:paper:ab12cd34|dry-run") == {"equity0": None, "loss_halt": False}   # other mode
    assert loop.day_state(base, "webull:paper:99999999|paper") == {"equity0": None, "loss_halt": False}     # other Webull account
    assert loop.day_state(base)["loss_halt"] is True and loop.day_state(base)["equity0"] == 900.0           # None = every record
    # through run_day: the halted account is refused, a different account on the same day is not
    log = loop.DayLog(tmp_path / (DAY + ".jsonl"))
    halted_broker = FakeBroker(cash=1_000_000.0)
    log.write(kind="halt", reason="daily_loss_limit", account_key=loop.which_account(halted_broker, loop.Config(send=True)))
    cfg = loop.Config(log_dir=tmp_path, send=True, once=True, ignore_hours=True)
    out = []
    assert loop.run_day(cfg, halted_broker, make_deps(), lambda: ny(DAY + " 11:00"), lambda s: None, say=out.append) == loop.EXIT_REFUSED
    assert "loss limit" in out[0]
    elsewhere = FakeBroker(cash=1_000_000.0, paper=False)                       # another account kind (real-money fake, allowed here)
    cfg2 = loop.Config(log_dir=tmp_path, send=True, once=True, ignore_hours=True, real_money_ok=True)
    assert loop.run_day(cfg2, elsewhere, make_deps(), lambda: ny(DAY + " 11:00"), lambda s: None, say=out.append) == 0


def test_old_untagged_log_records_are_handled_on_the_safe_side():
    old = [{"kind": "start", "equity0": 1_000_000.0}, {"kind": "halt", "reason": "daily_loss_limit"}]
    st = loop.day_state(old, "fakebroker:paper|paper")
    assert st["equity0"] is None                  # an untagged start is never used as a baseline
    assert st["loss_halt"] is True                # an untagged loss halt still blocks (delete the day's log to override)


def test_account_keys_tell_accounts_apart_without_showing_ids(tmp_path):
    a1 = WebullBroker(clients=(None, None, "ACC-ONE-123"), paper=True)
    a2 = WebullBroker(clients=(None, None, "ACC-TWO-456"), paper=True)
    assert a1.account_key() != a2.account_key() and a1.account_key() == WebullBroker(clients=(None, None, "ACC-ONE-123"), paper=True).account_key()
    assert a1.account_key().startswith("webull:paper:") and "ACC-ONE-123" not in a1.account_key()
    env = tmp_path / ".env"
    env.write_text("WEBULL_ACCOUNT_TYPE=paper\nWEBULL_ACCOUNT_ID=ACC-ONE-123\n", encoding="utf-8")
    from_env = WebullBroker(env_path=env)
    assert from_env.account_key() == a1.account_key()                          # same id from .env or from a connection
    assert "ACC-ONE-123" not in from_env.account_key()
    no_env = WebullBroker(env_path=tmp_path / "missing.env")                   # no .env at all: still answers, no crash
    assert no_env.account_key().startswith("webull:") and no_env.account_key().endswith(":default")
    assert FakeBroker().account_key() == "fakebroker:paper" and FakeBroker(paper=False).account_key() == "fakebroker:real"
    assert loop.which_account(FakeBroker(), loop.Config()) == "fakebroker:paper|dry-run"
    assert loop.which_account(FakeBroker(), loop.Config(send=True)) == "fakebroker:paper|paper"
    assert loop.which_account(SimpleNamespace(), loop.Config()) == "simplenamespace|dry-run"       # a duck-typed broker without account_key


def test_broker_error_streak_stops_the_loop(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    broker.fail_next("quotes", 3)                                              # 10:00, 10:30, 11:00 all fail
    code, recs, out, clock = run(tmp_path, broker, make_deps(step=scripted(SCRIPT)), send=True)
    assert code == loop.EXIT_ERROR
    ss = steps_of(recs)
    assert [hhmm(r) for r in ss] == ["10:00", "10:30", "11:00"]
    assert [r["broker_error_streak"] for r in ss] == [1, 2, 3]
    assert ss[-1]["halted"] == "broker_error_streak" and "quotes" in ss[-1]["errors"][0]
    assert broker.calls == []                                                  # no order was sent on bad data


def test_a_success_in_between_resets_the_error_streak(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    lp, log = one_loop(tmp_path, broker, make_deps())
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    for failing in [True, True, False, True, True]:
        if failing:
            broker.fail_next("positions", 1)
        lp.step(ny(DAY + " 10:00"))
    assert lp.halted is None and lp.broker_errors == 2
    broker.fail_next("cash", 1)
    lp.step(ny(DAY + " 10:30"))
    assert lp.halted == "broker_error_streak"


def test_unusable_inputs_stop_after_a_streak_and_send_nothing(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps(step=scripted(SCRIPT), vol=lambda s, ts: float("nan"))
    code, recs, out, clock = run(tmp_path, broker, deps, send=True)
    ss = steps_of(recs)
    assert code == loop.EXIT_ERROR and len(ss) == 3 and ss[-1]["halted"] == "input_error_streak"
    assert "hour volume" in ss[0]["errors"][0] and broker.calls == []


def test_stop_file_present_at_start_refuses(tmp_path):
    (tmp_path / "STOP").write_text("stop", encoding="utf-8")
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out, clock = run(tmp_path, broker, make_deps(), send=True)
    assert code == loop.EXIT_REFUSED and "STOP file" in out[0]
    assert steps_of(recs) == [] and broker.calls == []


def test_stop_file_created_during_the_day_stops_at_once_and_cancels_open_orders(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    # an executor that leaves a resting order (far below the market) so there is something to cancel
    order = [{"stock": "MGM", "usd": 40_100.0}]
    deps = make_deps(step=scripted({"10:00": order, "10:30": order}), executor=resting_executor)   # 10:30 cancels the 10:00 order, adds a new one

    def make_stop(t):
        if t >= ny(DAY + " 10:45"):
            (tmp_path / "STOP").write_text("stop", encoding="utf-8")

    code, recs, out, clock = run(tmp_path, broker, deps, send=True, on_tick=make_stop)
    assert code == 0
    assert [hhmm(r) for r in steps_of(recs)] == ["10:00", "10:30"]
    halt = [r for r in recs if r["kind"] == "halt"][0]
    assert halt["reason"] == "stop_file" and halt["cancelled"] == 1
    assert broker.open_orders() == [] and clock.t < ny(DAY + " 11:00")


# ---------------------------------------------------------------------------------------------
# real money rule
# ---------------------------------------------------------------------------------------------
def test_real_money_account_is_refused_unless_the_flag_is_given(tmp_path, capsys):
    real = FakeBroker(cash=1_000_000.0, paper=False)
    config = loop.Config(log_dir=tmp_path, once=True)                          # even a dry run is refused
    out = []
    assert loop.run_day(config, real, make_deps(), lambda: ny(DAY + " 11:00"), lambda s: None, say=out.append) == loop.EXIT_REFUSED
    assert "REAL-MONEY" in out[0] and real.calls == []
    assert loop.run_day(loop.Config(log_dir=tmp_path / "ok", once=True, real_money_ok=True), real, make_deps(),
                        lambda: ny(DAY + " 11:00"), lambda s: None, say=out.append) == 0
    # the command line goes through the same check
    assert loop.main(["--once", "--log-dir", str(tmp_path / "cli")], broker=FakeBroker(paper=False), deps=make_deps()) == loop.EXIT_REFUSED
    assert "REAL-MONEY" in capsys.readouterr().out


def test_paper_mode_refuses_when_a_needed_module_is_missing(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    for missing in ["step", "kill_active", "hour_volume"]:
        deps = make_deps()
        setattr(deps, missing, None)
        out = []
        code = loop.run_day(loop.Config(log_dir=tmp_path / missing, send=True, once=True), broker, deps,
                            lambda: ny(DAY + " 11:00"), lambda s: None, say=out.append)
        assert code == loop.EXIT_REFUSED and out, missing
    # a dry run without the inventory module still works (empty fake step) and says so
    deps = make_deps()
    deps.step = None
    code, recs, out, clock = run(tmp_path / "dry", broker, deps, once=True, start=DAY + " 11:00")
    assert code == 0 and any("fake step" in n for n in steps_of(recs)[0]["notes"])


def test_paper_once_outside_the_window_is_refused_unless_ignore_hours(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    out = []
    cfg = dict(send=True, once=True)
    code = loop.run_day(loop.Config(log_dir=tmp_path / "a", **cfg), broker, make_deps(), lambda: ny(DAY + " 17:00"), lambda s: None, say=out.append)
    assert code == loop.EXIT_REFUSED and "10:00-15:30" in out[0]
    code = loop.run_day(loop.Config(log_dir=tmp_path / "b", ignore_hours=True, **cfg), broker, make_deps(), lambda: ny(DAY + " 17:00"),
                        lambda s: None, say=out.append)
    assert code == 0


# ---------------------------------------------------------------------------------------------
# orders: cancel old ones, executor, bad quotes
# ---------------------------------------------------------------------------------------------
def test_each_step_cancels_the_orders_the_last_step_left_working(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps(step=scripted({"10:00": [{"stock": "MGM", "usd": 40_100.0}], "10:30": [{"stock": "MGM", "usd": 40_100.0}]}),
                     executor=resting_executor)
    lp, log = one_loop(tmp_path, broker, deps, send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    r1 = lp.step(ny(DAY + " 10:00"))
    assert r1["cancelled"] == 0 and len(broker.open_orders()) == 1
    broker.set_quotes(book(), ny(DAY + " 10:30"))                              # fresh quotes (the old ones would be 30 min old)
    r2 = lp.step(ny(DAY + " 10:30"))
    assert r2["cancelled"] == 1 and len(broker.open_orders()) == 1             # the old one is gone, one new one is working
    assert [c[0] for c in broker.calls] == ["place_limit", "cancel", "place_limit"]


def test_a_stock_whose_old_order_cannot_be_cancelled_gets_no_new_order(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    stuck = broker.place_limit("MGM", "BUY", 10, 20.0, "old")
    broker.cancel = lambda oid: False                                          # the broker refuses to cancel
    deps = make_deps(step=scripted({"10:00": [{"stock": "MGM", "usd": 40_100.0}, {"stock": "WYNN", "usd": -50_010.0}]}))
    lp, log = one_loop(tmp_path, broker, deps, send=True)
    rec = lp.step(ny(DAY + " 10:00"))
    notes = {r["stock"]: r["note"] for r in rec["share_orders"]}
    assert "old order" in notes["MGM"] and notes["WYNN"] == ""
    assert broker.positions() == {"WYNN": -500} and [o["order_id"] for o in broker.open_orders()] == [stuck]


def test_executor_is_called_once_per_order_sells_first_with_the_executor_params(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    seen = []

    def executor(b, stock, side, shares, params=None):
        seen.append((b, stock, side, shares, params))
        return {"stock": stock, "side": side, "status": "filled", "error": None}

    deps = make_deps(step=scripted(SCRIPT), executor=executor)
    lp, log = one_loop(tmp_path, broker, deps, send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    # SCRIPT at 10:00 = BUY MGM 1001, SELL WYNN 500; the SELL goes first; no params given -> the loop's own window on a trading day (15:35, inclusive),
    # its STOP file, its spread rule and the limit price it planned with
    win = {"window_end": "15:35", "window_end_inclusive": True, "stop_fn": lp.stop_requested, "max_spread_bps": loop.MAX_SPREAD_BPS}
    assert seen == [(broker, "WYNN", "SELL", 500, {**win, "decision_price": 100.0}), (broker, "MGM", "BUY", 1001, {**win, "decision_price": 40.02})]
    assert rec["executor"] == "executor" and [r["status"] for r in rec["exec"]] == ["filled", "filled"] and rec["errors"] == []
    assert broker.calls == []                                                  # the fallback did NOT also send
    lp2, _ = one_loop(tmp_path / "p", broker, deps, send=True, executor_params={"mode": "twap"})
    lp2.step(ny(DAY + " 10:00"))
    assert seen[-1][4] == {**win, "stop_fn": lp2.stop_requested, "decision_price": 40.02, "mode": "twap"}


def test_executor_statuses_other_than_filled_become_notes_not_errors(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    executor = lambda b, stock, side, shares, params=None: {"stock": stock, "status": "unfilled", "error": None}
    lp, log = one_loop(tmp_path, broker, make_deps(step=scripted(SCRIPT), executor=executor), send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    assert rec["errors"] == [] and sum("executor status unfilled" in n for n in rec["notes"]) == 2


def test_a_failing_executor_is_an_error_and_the_fallback_is_not_used(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)

    def executor(b, stock, side, shares, params=None):
        if stock == "MGM":
            raise RuntimeError("slice schedule broke")
        return {"stock": stock, "status": "filled", "error": None}

    lp, log = one_loop(tmp_path, broker, make_deps(step=scripted(SCRIPT), executor=executor), send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    assert "1 of 2 order(s) failed" in rec["errors"][0] and "slice schedule broke" in rec["errors"][0]
    assert lp.broker_errors == 1 and broker.calls == []                        # WYNN still went through the executor, no fallback
    assert [r["status"] for r in rec["exec"]] == ["filled", "error"]


def test_the_real_executor_through_the_loop(tmp_path):
    executor = pytest.importorskip("src.live.executor")
    fast = {"enforce_window": False, "sleep_fn": lambda secs: None}            # no real waiting, ignore the wall-clock window
    broker = FakeBroker(cash=1_000_000.0)
    deps = make_deps(step=scripted(SCRIPT), executor=executor.execute)
    lp, log = one_loop(tmp_path, broker, deps, send=True, executor_params=fast)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    assert rec["errors"] == []
    got = [(r["stock"], r["side"], r["status"], r["filled"]) for r in rec["exec"]]
    assert got == [("WYNN", "SELL", "filled", 500), ("MGM", "BUY", "filled", 1001)]
    assert broker.positions() == {"MGM": 1001, "WYNN": -500} and broker.open_orders() == []
    # the loop gives the executor window_end 15:35 (inclusive) on a trading day, so the 15:30 run is NOT dropped
    broker2 = FakeBroker(cash=1_000_000.0)
    late = dict(fast, enforce_window=True, now_fn=lambda: ny(DAY + " 15:30"))
    late_deps = make_deps(step=scripted({"15:30": SCRIPT["10:00"]}), executor=executor.execute)
    lp2, _ = one_loop(tmp_path / "late", broker2, late_deps, send=True, executor_params=late)
    broker2.set_quotes(book(), ny(DAY + " 15:30"))
    rec2 = lp2.step(ny(DAY + " 15:30"))
    assert rec2["errors"] == []
    assert [(r["stock"], r["side"], r["status"], r["filled"]) for r in rec2["exec"]] == [("WYNN", "SELL", "filled", 500), ("MGM", "BUY", "filled", 1001)]
    assert broker2.positions() == {"MGM": 1001, "WYNN": -500} and not any("ORDER DROPPED" in n or "outside_window" in n for n in rec2["notes"])
    # strict-end check: if the owner pins window_end 15:30 (exclusive, the executor's own default), the 15:30 run is dropped, loudly
    broker3 = FakeBroker(cash=1_000_000.0)
    strict = dict(late, window_end="15:30", window_end_inclusive=False)
    lp3, _ = one_loop(tmp_path / "strict", broker3, late_deps, send=True, executor_params=strict)
    broker3.set_quotes(book(), ny(DAY + " 15:30"))
    rec3 = lp3.step(ny(DAY + " 15:30"))
    assert broker3.positions() == {} and sum("outside_window" in n for n in rec3["notes"]) == 2
    assert sum("ORDER DROPPED" in n for n in rec3["notes"]) == 2


def test_a_rejected_order_is_a_broker_error_but_the_other_orders_still_go(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    broker.fail_next("place_limit", 1)                                         # the first order (MGM) is rejected
    lp, log = one_loop(tmp_path, broker, make_deps(step=scripted(SCRIPT)), send=True)
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    assert "1 of 2 order(s) failed" in rec["errors"][0] and lp.broker_errors == 1
    assert broker.positions() == {"WYNN": -500}


def test_a_bad_quote_skips_only_that_stock(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    lp, log = one_loop(tmp_path, broker, make_deps(step=scripted(SCRIPT)), send=True)
    broker.set_quotes(book(WYNN=(100.50, 100.00)), ny(DAY + " 10:00"))          # WYNN is crossed
    rec = lp.step(ny(DAY + " 10:00"))
    assert rec["errors"] == []
    assert rec["quotes"]["WYNN"]["problem"] == "crossed quote" and rec["quotes"]["MGM"]["problem"] == ""
    assert broker.positions() == {"MGM": 1001}
    broker2 = FakeBroker(cash=1_000_000.0)                                      # a stale quote (10 minutes old) is skipped too
    lp2, _ = one_loop(tmp_path / "x", broker2, make_deps(step=scripted(SCRIPT)), send=True)
    broker2.set_quotes({**book(), "WYNN": {"bid": 100.0, "ask": 100.05, "ts": ny(DAY + " 09:50")}}, ny(DAY + " 10:00"))
    rec2 = lp2.step(ny(DAY + " 10:00"))
    assert "old" in rec2["quotes"]["WYNN"]["problem"] and broker2.positions() == {"MGM": 1001}


def test_a_held_stock_with_no_price_at_all_is_an_input_error(tmp_path):
    broker = FakeBroker(cash=1_000_000.0, positions={"RRR": 100})
    q = book()
    del q["RRR"]
    broker.set_quotes(q, ny(DAY + " 10:00"))
    lp, log = one_loop(tmp_path, broker, make_deps(), send=True)
    rec = lp.step(ny(DAY + " 10:00"))
    assert "no price for RRR" in rec["errors"][0] and lp.input_errors == 1


# ---------------------------------------------------------------------------------------------
# the real inventory step (K2) with a tiny events table
# ---------------------------------------------------------------------------------------------
def test_real_inventory_step_through_the_loop(tmp_path):
    inventory = pytest.importorskip("src.bot.inventory")
    # one monthly-sleeve event for MGM, long, strength 1.0, public at Friday's close.
    # Monday 10:00 is 0.0769 sessions later (30 of 390 minutes): signal = 0.5 ** (0.0769 / 6) = 0.9911,
    # desired = base_usd (100,000) * 0.9911 = $99,110; liquidity limit = 0.05 * 10,000,000 * 6.5 = $3.25M (not binding).
    events = pd.DataFrame([{"source": "A", "event_id": "e1", "info_ts": ny("2026-10-02 16:00").tz_convert("UTC"),
                            "stock": "MGM", "direction": 1, "strength": 1.0}])
    deps = loop.make_deps(step=inventory.step, hour_volume=lambda s, ts: 10_000_000.0, kill_active=lambda s, ts: False,
                          daily_vol=lambda s, ts: 0.02, load_events=lambda variant, path: events)
    broker = FakeBroker(cash=1_000_000.0)
    lp, log = one_loop(tmp_path, broker, deps, send=True, params={"neutral_tol": 1.0})
    broker.set_quotes(book(), ny(DAY + " 10:00"))
    rec = lp.step(ny(DAY + " 10:00"))
    assert rec["errors"] == []
    assert rec["log"]["sig"][("A", "MGM")] == pytest.approx(0.5 ** (30 / 390 / 6), rel=1e-6)
    [row] = rec["share_orders"]
    assert (row["stock"], row["side"]) == ("MGM", "BUY") and row["usd"] == pytest.approx(99_110, rel=0.001)
    assert row["shares"] == int(row["usd"] // 40.02)
    assert broker.positions() == {"MGM": row["shares"]}
    on_disk = [r for r in log.read() if r["kind"] == "step"][0]
    assert "A|MGM" in on_disk["log"]["sig"]                              # tuple keys survive in the log


def test_load_events_keeps_one_variant_and_known_sources(tmp_path):
    path = tmp_path / "ev.parquet"
    rows = [("A", "hedged", "MGM"), ("A", "unhedged", "MGM"), ("weekly_lag30", "hedged", "MGM"),
            ("weekly_live", "hedged", "WYNN"), ("A", "hedged", "LVS")]
    pd.DataFrame([{"source": s, "event_id": "e%d" % i, "info_ts": pd.Timestamp("2026-10-01", tz="UTC"), "stock": k,
                   "direction": 1, "strength": 1.0, "variant": v} for i, (s, v, k) in enumerate(rows)]).to_parquet(path)
    got = loop.load_events("hedged", path)
    assert sorted(zip(got["source"], got["stock"])) == [("A", "MGM"), ("weekly", "WYNN")]   # alias mapped; lag30 and LVS dropped
