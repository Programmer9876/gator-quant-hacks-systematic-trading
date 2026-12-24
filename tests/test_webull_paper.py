"""
test_webull_paper.py -- tests for src/bot/webull_paper.py (the script that sends the v2 bot's orders to the owner's
Webull PAPER account).

Nothing here touches the network, the real Webull SDK, the real .env or the real events file:
  * the SDK is a small fake (FakeSdk) that records every call and returns requests.Response-like objects,
  * the inventory (contract C1), hour volume (C4) and kill switch (C5) are fakes with simple, hand-checkable maths,
  * the events table is a tiny parquet written into pytest's tmp folder.
Every number asserted below is worked out by hand in the comment next to it.
A last test runs the REAL src/bot/inventory.py through the script when that module exists (skipped otherwise).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import src.bot.webull_paper as wp

NOW = pd.Timestamp("2026-10-06 11:00", tz="America/New_York")     # a Tuesday, inside the quiet window
KEY, SECRET = "APPKEY-1234567890", "APPSECRET-0987654321"          # fake credentials; must never be printed


# ----------------------------------------------------------------------------------------------- fakes
class Resp:
    """Looks like the requests.Response the SDK returns."""
    def __init__(self, payload, status=200):
        self.status_code, self._payload, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._payload


class State:
    """What the fake Webull account holds; tests edit it before running main()."""
    def __init__(self):
        self.positions = []                                       # Webull position rows
        self.open_orders = []
        self.placed = []                                          # (account_id, [order]) per place_order call
        self.reject = set()                                       # symbols whose order Webull rejects
        self.accounts = [{"account_id": "ACCT0001234", "account_type": "CASH", "account_class": "PAPER"}]
        self.quotes = {                                           # bid / ask / last per stock
            "MGM": (49.98, 50.02, 50.00), "WYNN": (99.98, 100.02, 100.00),
            "RRR": (19.99, 20.01, 20.00), "BYD": (59.98, 60.02, 60.00)}
        self.balance = {"total_net_liquidation_value": "100000", "total_cash_balance": "100000",
                        "total_market_value": "0", "total_unrealized_profit_loss": "0",
                        "account_currency_assets": [{"currency": "USD", "buying_power": "400000"}]}
        self.calls = []


def make_sdk(state):
    class Api:
        def __init__(self, *a, **k): state.calls.append("ApiClient")
        def set_token_dir(self, d): pass
        def set_stream_logger(self, **k): pass
        def add_endpoint(self, *a): pass

    class Account:
        def get_account_list(self): return Resp(state.accounts)
        def get_account_balance(self, a): return Resp(state.balance)
        def get_account_position(self, a): return Resp(state.positions)

    class Order:
        def get_order_open(self, a): return Resp({"orders": state.open_orders})
        def place_order(self, a, orders):
            state.calls.append("place_order")
            state.placed.append((a, orders))
            if orders[0]["symbol"] in state.reject:
                return Resp({"msg": "rejected"}, status=400)
            return Resp({"order_id": "OID-" + orders[0]["symbol"]})

    class Market:
        def get_snapshot(self, symbols, category):
            return Resp([{"symbol": s, "bid": str(state.quotes[s][0]), "ask": str(state.quotes[s][1]),
                          "price": str(state.quotes[s][2])} for s in symbols])

    class Trade:
        def __init__(self, api): self.account_v2, self.order_v3 = Account(), Order()

    class Data:
        def __init__(self, api): self.market_data = Market()

    return SimpleNamespace(ApiClient=Api, TradeClient=Trade, DataClient=Data, ClientException=Exception,
                           ServerException=Exception, version="fake-3.0.2")


class FakeInventory:
    """Contract C1 with trivial maths, recording what it was called with."""
    DEFAULTS = {"tier": 0.05, "unwind_hours": 6.5, "gross_cap_usd": 800000.0, "k_stop": 2.0, "part_cap": 0.05,
                "neutral_tol": 0.05, "tau_sessions": {"A": 6, "B_live": 6, "C20": 20, "weekly": 3},
                "base_usd": 100000.0, "theta": 0.0}

    def __init__(self):
        self.seen = {}

    def decayed_signal(self, events, now_ts, params):
        self.seen["events"], self.seen["now"] = events, now_ts
        out = {}
        for r in events.itertuples():                             # no decay: value = direction * strength
            out[(r.source, r.stock)] = out.get((r.source, r.stock), 0.0) + r.direction * r.strength
        return out

    def desired_from_signal(self, sig, params):
        return {k: params["base_usd"] * v for k, v in sig.items()}

    def risk_overrides(self, desired, stop_hit, kill_active):
        self.seen["stop_hit"], self.seen["kill"] = stop_hit, kill_active
        return {k: (0.0 if stop_hit.get(k) or kill_active.get(k[1]) else v) for k, v in desired.items()}

    def net_by_stock(self, desired):
        out = {}
        for (_, stock), v in desired.items():
            out[stock] = out.get(stock, 0.0) + v
        return out

    def liquidity_limits(self, vol, params):
        return {s: params["tier"] * v * params["unwind_hours"] for s, v in vol.items()}

    def allocate(self, net, current, limits, params):
        self.seen["params"] = params
        return {s: max(-limits[s], min(limits[s], net[s])) for s in net}

    def step(self, state, inputs, params=None):
        """Same shape as src.bot.inventory.step: (new_state, orders, log)."""
        self.seen["inputs"] = inputs
        p = params
        sig = self.decayed_signal(inputs["events"], inputs["now_ts"], p)
        desired = self.risk_overrides(self.desired_from_signal(sig, p), inputs["stop_hit"], inputs["kill_active"])
        net = self.net_by_stock(desired)
        net = {s: net.get(s, 0.0) for s in ("MGM", "WYNN", "RRR", "BYD")}
        limits = self.liquidity_limits(inputs["hour_usd_volume_5d"], p)
        target = self.allocate(net, state["current"], limits, p)
        order_list = self.orders(state["current"], target, inputs["hour_usd_volume_now"], p)
        return state, order_list, {"sig": sig, "desired_after_risk": desired, "net": net, "limits": limits, "targets": target}

    def orders(self, current, target, vol, params):
        out = []
        for s in sorted(target):
            cap = params["part_cap"] * vol[s]
            usd = max(-cap, min(cap, target[s] - current.get(s, 0.0)))
            if usd:
                out.append({"stock": s, "usd": usd})
        return out


def make_deps(kill=None, volume=1_000_000.0, inventory=None, with_kill=True):
    """Hour volume $1M for every stock -> limit 0.05*1e6*6.5 = $325k, per-order cap 0.05*1e6 = $50k."""
    kill = kill or {}
    inv = inventory or FakeInventory()
    return SimpleNamespace(inventory=inv, hour_volume=lambda s, ts: volume,
                           daily_vol=lambda s, ts: 0.02, kill_active=(lambda s, ts: kill.get(s, False)) if with_kill else None)


def write_events(path, ts=None, rows=None):
    """One 'A' event, strength 1.0, long MGM+WYNN / short RRR+BYD, public two days before NOW."""
    ts = ts or (NOW - pd.Timedelta(days=2)).tz_convert("UTC")
    rows = rows or [("MGM", 1), ("WYNN", 1), ("RRR", -1), ("BYD", -1)]
    df = pd.DataFrame([{"source": "A", "event_id": "A:1", "info_ts": ts, "stock": s, "direction": d, "strength": 1.0,
                        "planned_exit": ts + pd.Timedelta(days=5), "period": "test2025", "variant": "hedged"}
                       for s, d in rows])
    df.to_parquet(path)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A complete run environment: .env (paper), events file, fake account state, no sleeping."""
    monkeypatch.setattr(wp, "PAUSE_S", 0)
    monkeypatch.setattr(wp, "AFTER_SEND_WAIT_S", 0)
    env_file = tmp_path / ".env"
    env_file.write_text("WEBULL_APP_KEY=%s\nWEBULL_APP_SECRET=%s\nWEBULL_ACCOUNT_TYPE=paper\n" % (KEY, SECRET))
    state = State()
    return SimpleNamespace(tmp=tmp_path, env=env_file, events=write_events(tmp_path / "events.parquet"), state=state,
                           sdk=make_sdk(state), deps=make_deps())


def run(e, *argv, deps=None, now=NOW, sdk=True):
    return wp.main(list(argv), env_path=e.env, sdk_loader=(lambda: (e.sdk, None)) if sdk else (lambda: (None, "No module named 'webull'")),
                   deps_loader=lambda: (deps or e.deps, []), events_path=e.events, results_dir=e.tmp / "res",
                   out_dir=e.tmp / "out", now=now)


# ----------------------------------------------------------------------------------------------- safety rules
def test_refuses_without_paper_declaration(env, capsys):
    for text in ("WEBULL_APP_KEY=a\n", "WEBULL_ACCOUNT_TYPE=live\n", "WEBULL_ACCOUNT_TYPE=\n"):
        env.env.write_text(text)
        called = []
        code = wp.main(["--send"], env_path=env.env, sdk_loader=lambda: called.append(1) or (env.sdk, None),
                       deps_loader=lambda: (env.deps, []), events_path=env.events, results_dir=env.tmp, out_dir=env.tmp, now=NOW)
        assert code == 2
        assert not called                                         # not even the SDK import was attempted
        assert not env.state.placed
    assert "REFUSED" in capsys.readouterr().out


def test_sdk_missing_prints_venv_install_and_exits_zero(env, capsys):
    assert run(env, sdk=False) == 0
    out = capsys.readouterr().out
    assert "python -m venv .venv" in out
    assert "pip install webull-openapi-python-sdk" in out
    assert not env.state.calls                                    # nothing was connected


def test_keys_missing_exits_zero(env, capsys):
    env.env.write_text("WEBULL_ACCOUNT_TYPE=paper\n")
    assert run(env) == 0
    assert "WEBULL KEYS MISSING" in capsys.readouterr().out
    assert not env.state.calls


def test_send_with_now_is_refused(env):
    assert run(env, "--send", "--now", "2026-10-06 11:00") == 2
    assert not env.state.placed


def test_send_outside_quiet_window_is_refused_unless_overridden(env, capsys):
    for when in ("2026-10-06 09:35", "2026-10-06 15:45", "2026-10-10 11:00"):    # open, close, Saturday
        assert run(env, "--send", now=pd.Timestamp(when, tz="America/New_York")) == 2
    assert not env.state.placed
    assert "quiet window" in capsys.readouterr().out
    assert run(env, "--send", "--ignore-hours", now=pd.Timestamp("2026-10-10 11:00", tz="America/New_York")) == 0
    assert env.state.placed


def test_send_refused_without_kill_switch_but_dry_run_works(env, capsys):
    deps = make_deps(with_kill=False)
    assert run(env, "--send", deps=deps) == 2
    assert not env.state.placed
    assert run(env, deps=deps) == 0                               # a dry run only warns
    assert "NOT AVAILABLE" in capsys.readouterr().out


def test_send_refused_when_orders_are_already_open(env):
    env.state.open_orders = [{"symbol": "MGM", "side": "BUY", "status": "WORKING"}]
    assert run(env, "--send") == 2
    assert not env.state.placed
    env.state.open_orders = [{"symbol": "AAPL", "side": "BUY"}]   # other stocks do not matter
    assert run(env, "--send") == 0


def test_planning_modules_missing_exits_one_without_connecting(env, capsys):
    deps = SimpleNamespace(inventory=None, hour_volume=None, kill_active=None)
    code = wp.main([], env_path=env.env, sdk_loader=lambda: (env.sdk, None), deps_loader=lambda: (deps, ["src.bot.inventory: ModuleNotFoundError"]),
                   events_path=env.events, results_dir=env.tmp, out_dir=env.tmp, now=NOW)
    assert code == 1
    assert "CANNOT PLAN" in capsys.readouterr().out
    assert not env.state.calls


# ----------------------------------------------------------------------------------------------- dry run and send
def test_dry_run_prints_orders_and_never_places(env, capsys):
    assert run(env) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "nothing was sent" in out
    assert env.state.placed == []
    assert "place_order" not in env.state.calls
    # MGM: net +100k, limit 325k, order clipped to part_cap 50k -> 50000 / ask 50.02 = 999.6 -> 999 shares
    assert "| MGM | BUY | 999 | 50.02 |" in out
    # RRR: short 100k, order -50k at the bid 19.99 -> 50000 / 19.99 = 2501.25 -> 2501 shares SELL
    assert "| RRR | SELL | 2501 | 19.99 |" in out
    assert list((env.tmp / "out").glob("webull_paper_*_dry.md"))  # a log was written


def test_no_secret_ever_printed(env, capsys):
    run(env, "--send")
    out = capsys.readouterr().out + "".join(p.read_text() for p in (env.tmp / "out").glob("*.md"))
    assert KEY not in out and SECRET not in out
    assert "ACCT0001234" not in out and "...1234" in out          # only the last 4 characters of the account id


def test_send_places_marketable_limits_with_correct_payload(env):
    assert run(env, "--send") == 0
    sent = {o[0]["symbol"]: o[0] for _, o in env.state.placed}
    assert set(sent) == {"MGM", "WYNN", "RRR", "BYD"}
    assert all(a == "ACCT0001234" for a, _ in env.state.placed)
    mgm, rrr = sent["MGM"], sent["RRR"]
    assert (mgm["side"], mgm["quantity"], mgm["limit_price"]) == ("BUY", "999", "50.02")      # buys at the ask
    assert (rrr["side"], rrr["quantity"], rrr["limit_price"]) == ("SELL", "2501", "19.99")    # sells at the bid
    for o in sent.values():
        assert o["order_type"] == "LIMIT" and o["time_in_force"] == "DAY" and o["entrust_type"] == "QTY"
        assert o["instrument_type"] == "EQUITY" and o["market"] == "US" and o["combo_type"] == "NORMAL"
        assert len(o["client_order_id"]) <= 32
    assert len({o["client_order_id"] for o in sent.values()}) == 4        # unique ids
    assert "v2202610061100MGMB" == mgm["client_order_id"]                 # deterministic: a re-run in the same minute is a duplicate


def test_one_rejected_order_does_not_stop_the_others(env, capsys):
    env.state.reject = {"WYNN"}
    assert run(env, "--send") == 1                                # exit 1 = something was rejected
    assert len(env.state.placed) == 4                             # all four were attempted
    out = capsys.readouterr().out
    assert "REJECTED BUY 499 WYNN" in out                         # 50000 / 100.02 = 499.9 -> 499 shares
    assert out.count("PLACED") == 3 and "PLACED SELL 2501 RRR" in out


def test_after_send_prints_positions_cash_and_pnl(env, capsys):
    env.state.balance["total_unrealized_profit_loss"] = "123.45"
    assert run(env, "--send") == 0
    out = capsys.readouterr().out
    assert "## Before" in out and "## After" in out
    assert out.count("unrealized P&L | 123.45") == 2              # shown before and after
    assert "net liquidation | 100000.00" in out and "buying power | 400000.00" in out


# ----------------------------------------------------------------------------------------------- positions and order building
def test_position_usd_sign_conventions():
    assert wp.position_usd({"quantity": "100", "last_price": "50"}) == (100.0, 5000.0, 50.0)
    assert wp.position_usd({"quantity": "-100", "last_price": "50"}) == (-100.0, -5000.0, 50.0)
    # a positive quantity with a negative market value is read as short
    assert wp.position_usd({"quantity": "100", "last_price": "50", "market_value": "-5000"})[0] == -100.0
    # no last price -> the fallback (mid) is used
    assert wp.position_usd({"quantity": "10"}, fallback_price=20.0) == (10.0, 200.0, 20.0)


def test_current_positions_feed_the_plan_and_other_symbols_are_ignored(env, capsys):
    env.state.positions = [{"symbol": "MGM", "quantity": "1000", "last_price": "50"},      # long $50k
                           {"symbol": "RRR", "quantity": "-2000", "last_price": "20"},     # short $40k
                           {"symbol": "AAPL", "quantity": "5", "last_price": "200"}]
    assert run(env) == 0
    out = capsys.readouterr().out
    assert env.deps.inventory.seen["params"]["gross_cap_usd"] == 800000.0
    # MGM target 100k, current 50k -> order +50k (cap 50k): 999 shares. RRR target -100k, current -40k -> -60k clipped to -50k
    assert "| MGM | 50000 | 100000 |" in out
    assert "| RRR | -40000 | -100000 |" in out
    assert "Other positions in the account (ignored by the bot): AAPL" in out


def touch(**quotes):
    base = {"bid": 49.98, "ask": 50.02, "last": 50.0, "mid": 50.0, "problem": ""}
    return {s: dict(base, **q) for s, q in quotes.items()}


def held(**shares):
    out = {s: {"shares": 0.0, "usd": 0.0, "price": None} for s in wp.STOCKS}
    for s, n in shares.items():
        out[s] = {"shares": float(n), "usd": n * 50.0, "price": 50.0}
    return out


def build(orders, h, t, current=None):
    current = current if current is not None else {s: h[s]["usd"] for s in wp.STOCKS}
    return wp.build_webull_orders(orders, h, t, current, "202610061100")


def test_buy_uses_ask_sell_uses_bid_and_whole_shares():
    rows, wb = build([{"stock": "MGM", "usd": 10_000.0}, {"stock": "WYNN", "usd": -10_000.0}], held(), touch(MGM={}, WYNN={}))
    assert [(o["side"], o["quantity"], o["limit_price"]) for o in wb] == [("BUY", "199", "50.02"), ("SELL", "200", "49.98")]
    # 10000 / 50.02 = 199.9 -> 199 ; 10000 / 49.98 = 200.08 -> 200


def test_order_under_one_share_is_skipped():
    rows, wb = build([{"stock": "MGM", "usd": 40.0}], held(), touch(MGM={}))
    assert wb == [] and "under 1 share" in rows[0]["note"]


def test_bad_quotes_skip_that_stock_only():
    t = touch(MGM={"problem": "no valid two-sided quote"}, WYNN={})
    rows, wb = build([{"stock": "MGM", "usd": 10_000.0}, {"stock": "WYNN", "usd": 10_000.0}], held(), t)
    assert [o["symbol"] for o in wb] == ["WYNN"] and rows[0]["note"].startswith("skipped: no valid")


def test_read_touch_flags_crossed_and_wide_quotes():
    class Data:
        class market_data:
            @staticmethod
            def get_snapshot(symbols, cat):
                q = {"MGM": ("50.00", "50.02"), "WYNN": ("100.10", "100.00"), "RRR": ("20.00", "20.20"), "BYD": (None, "60")}
                return Resp([{"symbol": s, "bid": q[s][0], "ask": q[s][1], "price": "1"} for s in symbols])
    t = wp.read_touch(Data, wp.STOCKS)
    assert t["MGM"]["problem"] == ""                              # 0.02 on 50 = 4 bp spread
    assert "two-sided" in t["WYNN"]["problem"]                    # crossed
    assert "wider than" in t["RRR"]["problem"]                    # 0.20 on 20.10 = 99 bp > 50
    assert "two-sided" in t["BYD"]["problem"]                     # no bid


def test_closing_order_sells_every_share_held():
    # long 1000 shares ($50,000 at 50); plan wants to be flat: order -50,000 -> would be 50000/49.98 = 1000.4 -> 1000
    h = held(MGM=1000)
    rows, wb = build([{"stock": "MGM", "usd": -50_000.0}], h, touch(MGM={}))
    assert wb[0]["side"] == "SELL" and wb[0]["quantity"] == "1000" and "closes the position" in rows[0]["note"]
    # bid below the last price: usd/bid would be 1001 shares; the close is still exactly the 1000 held
    rows, wb = build([{"stock": "MGM", "usd": -50_000.0}], h, touch(MGM={"bid": 49.90}))
    assert wb[0]["quantity"] == "1000"


def test_flip_through_zero_only_closes_this_run():
    # short 400 shares (-$20,000); plan order +45,000 would go long $25,000. Only the 400 shares are bought now.
    h = held(RRR=-400)
    rows, wb = build([{"stock": "RRR", "usd": 45_000.0}], h, touch(RRR={}))
    assert (wb[0]["side"], wb[0]["quantity"]) == ("BUY", "400")
    assert "other side opens on the next run" in rows[0]["note"]


def test_partial_reduce_is_capped_at_shares_held():
    h = held(MGM=1000)                                            # long $50k
    rows, wb = build([{"stock": "MGM", "usd": -20_000.0}], h, touch(MGM={}))
    assert wb[0]["quantity"] == "400"                             # 20000 / 49.98 = 400.2 -> 400
    assert rows[0]["note"] == ""


def test_selling_with_no_shares_opens_a_short():
    rows, wb = build([{"stock": "BYD", "usd": -30_000.0}], held(), touch(BYD={"bid": 59.98, "ask": 60.02}))
    assert (wb[0]["side"], wb[0]["quantity"], wb[0]["limit_price"]) == ("SELL", "500", "59.98")   # 30000 / 59.98 = 500.17


# ----------------------------------------------------------------------------------------------- events and plan wiring
def event_frame(rows):
    return pd.DataFrame(rows, columns=["source", "event_id", "info_ts", "stock", "direction", "strength", "variant"])


def test_load_events_filters_variant_time_sources_and_duplicates(tmp_path):
    t = pd.Timestamp("2026-09-01 22:00", tz="UTC")
    rows = [("A", "e1", t, "MGM", 1, 1.0, "hedged"), ("A", "e1", t, "RRR", -1, 1.0, "hedged"),
            ("A", "e1", t, "MGM", 1, 1.0, "unhedged"),                                   # duplicate of the first row
            ("weekly_live", "w1", t, "WYNN", 1, 0.5, "hedged"),                          # old name -> weekly
            ("weekly_cons30", "w2", t, "WYNN", 1, 0.5, "hedged"),                        # no decay for it -> dropped
            ("C20", "late", NOW.tz_convert("UTC") + pd.Timedelta(hours=1), "MGM", 1, 1.0, "hedged")]   # not public yet
    path = tmp_path / "e.parquet"
    event_frame(rows).to_parquet(path)
    hedged = wp.load_events(path, "hedged", NOW)
    assert sorted(zip(hedged.source, hedged.stock)) == [("A", "MGM"), ("A", "RRR"), ("weekly", "WYNN")]
    assert str(hedged.info_ts.dt.tz) == "UTC"
    unhedged = wp.load_events(path, "unhedged", NOW)
    assert sorted(zip(unhedged.source, unhedged.stock)) == [("A", "MGM"), ("weekly", "WYNN")]   # RRR dropped


def test_load_events_without_variant_column_and_missing_columns(tmp_path):
    t = pd.Timestamp("2026-09-01 22:00", tz="UTC")
    path = tmp_path / "e.parquet"
    event_frame([("A", "e1", t, "MGM", 1, 1.0, "x")]).drop(columns="variant").to_parquet(path)
    assert len(wp.load_events(path, "hedged", NOW)) == 1
    event_frame([("A", "e1", t, "MGM", 1, 1.0, "x")]).drop(columns="strength").to_parquet(path)
    with pytest.raises(ValueError, match="strength"):
        wp.load_events(path, "hedged", NOW)


def test_plan_passes_kill_switch_volume_and_no_stops_to_step(env):
    inv = FakeInventory()
    deps = make_deps(kill={"WYNN": True}, inventory=inv)
    events = wp.load_events(env.events, "hedged", NOW)
    p = wp.plan(events, {s: 0.0 for s in wp.STOCKS}, NOW, deps, dict(inv.DEFAULTS))
    inputs = inv.seen["inputs"]
    assert inputs["now_ts"] == NOW and len(inputs["events"]) == 4
    assert inputs["kill_active"] == {"MGM": False, "WYNN": True, "RRR": False, "BYD": False}
    assert inputs["stop_hit"] == {}                               # stops are off in this script
    assert inputs["hour_usd_volume_5d"] == inputs["hour_usd_volume_now"] == {s: 1_000_000.0 for s in wp.STOCKS}
    assert p["net"]["WYNN"] == 0.0 and p["net"]["MGM"] == 100000.0   # kill switch zeroed WYNN only
    assert p["limits"]["MGM"] == pytest.approx(0.05 * 1e6 * 6.5)  # 325000
    assert {o["stock"] for o in p["orders"]} == {"MGM", "RRR", "BYD"}
    assert all(abs(o["usd"]) <= 50_000.0 for o in p["orders"])    # part_cap 5% of $1M


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -5.0, None])
def test_missing_hour_volume_stops_the_run_instead_of_flattening(env, capsys, bad):
    held_mgm = [{"symbol": "MGM", "quantity": "1000", "last_price": "50"}]
    env.state.positions = held_mgm
    deps = make_deps(volume=bad)
    with pytest.raises(ValueError, match="no usable hour volume for MGM"):
        wp.plan(wp.load_events(env.events, "hedged", NOW), {"MGM": 50_000.0}, NOW, deps, dict(FakeInventory.DEFAULTS))
    assert run(env, "--send", deps=deps) == 1                     # main reports it and sends nothing
    assert not env.state.placed
    assert "PLANNING FAILED" in capsys.readouterr().out


def test_overrides_reach_the_inventory(env):
    assert run(env, "--gross-cap", "123456", "--base-usd", "7000") == 0
    seen = env.deps.inventory.seen["params"]
    assert seen["gross_cap_usd"] == 123456.0 and seen["base_usd"] == 7000.0
    assert env.deps.inventory.DEFAULTS["gross_cap_usd"] == 800000.0   # the module's DEFAULTS were not mutated


def test_session_check():
    ny = "America/New_York"
    assert wp.session_check(pd.Timestamp("2026-10-06 10:00", tz=ny))[0]
    assert not wp.session_check(pd.Timestamp("2026-10-06 09:59", tz=ny))[0]
    assert wp.session_check(pd.Timestamp("2026-10-06 15:29", tz=ny))[0]
    assert not wp.session_check(pd.Timestamp("2026-10-06 15:30", tz=ny))[0]
    assert not wp.session_check(pd.Timestamp("2026-10-03 12:00", tz=ny))[0]      # Saturday


# ----------------------------------------------------------------------------------------------- the real inventory (when it exists)
def test_real_inventory_through_the_script(env):
    """The script's plan() equals the C1 functions chained by hand, and the C1 invariants hold."""
    inventory = pytest.importorskip("src.bot.inventory")
    deps = SimpleNamespace(inventory=inventory, hour_volume=lambda s, ts: 1_000_000.0, kill_active=lambda s, ts: s == "WYNN", daily_vol=lambda s, ts: 0.02)
    assert run(env, deps=deps) == 0
    events = wp.load_events(env.events, "hedged", NOW)
    current = {"MGM": 20_000.0, "WYNN": 30_000.0, "RRR": -10_000.0, "BYD": 0.0}
    params = inventory.with_defaults()
    p = wp.plan(events, current, NOW, deps, params)
    vol = {s: 1_000_000.0 for s in wp.STOCKS}
    desired = inventory.risk_overrides(inventory.desired_from_signal(inventory.decayed_signal(events, NOW, params), params),
                                       {}, {"WYNN": True})
    net = {s: inventory.net_by_stock(desired).get(s, 0.0) for s in wp.STOCKS}
    target = inventory.allocate(net, current, inventory.liquidity_limits(vol, params), params)
    assert p["target"] == target
    assert p["orders"] == inventory.orders(current, target, vol, params)
    assert p["target"]["WYNN"] == 0.0                              # kill switch: flatten
    assert next(o for o in p["orders"] if o["stock"] == "WYNN")["usd"] == -30_000.0
    assert sum(abs(v) for v in p["target"].values()) <= params["gross_cap_usd"] + 1e-6
    assert all(abs(o["usd"]) <= params["part_cap"] * 1_000_000.0 + 1e-6 for o in p["orders"])


# ----------------------------------------------------------------------------------------------- unhedged variant, price rounding, account guards
def test_build_params_unhedged_turns_the_balance_rule_off():
    d = FakeInventory.DEFAULTS
    assert wp.build_params(d)["neutral_tol"] == 0.05                          # hedged keeps the default
    assert wp.build_params(d, variant="hedged", gross_cap=1.0)["neutral_tol"] == 0.05
    u = wp.build_params(d, 5e4, 2e4, "unhedged")
    assert (u["neutral_tol"], u["gross_cap_usd"], u["base_usd"]) == (1.0, 5e4, 2e4)
    assert d["neutral_tol"] == 0.05 and d["gross_cap_usd"] == 800000.0        # the defaults were not mutated


def test_unhedged_variant_reaches_the_inventory_with_the_balance_rule_off(env):
    assert run(env, "--variant", "unhedged") == 0
    assert env.deps.inventory.seen["params"]["neutral_tol"] == 1.0
    assert run(env) == 0
    assert env.deps.inventory.seen["params"]["neutral_tol"] == 0.05


def test_unhedged_variant_with_the_real_inventory_holds_a_long_book_and_does_not_sell_it(env, capsys):
    """The bug the verifier found: with neutral_tol 0.05 a long-only book was scaled to zero and the held MGM sold."""
    inventory = pytest.importorskip("src.bot.inventory")
    t = (NOW - pd.Timedelta(days=1)).tz_convert("UTC")
    rows = [("A", "A:1", t, s, 1, 1.0, "unhedged") for s in ("MGM", "WYNN")]
    rows += [("A", "A:1", t, s, d, 1.0, "hedged") for s, d in (("MGM", 1), ("WYNN", 1), ("RRR", -1), ("BYD", -1))]
    event_frame(rows).to_parquet(env.events)
    env.state.positions = [{"symbol": "MGM", "quantity": "400", "last_price": "50"}]       # $20k long already held
    deps = SimpleNamespace(inventory=inventory, hour_volume=lambda s, ts: 1_000_000.0, kill_active=lambda s, ts: False)
    assert run(env, "--variant", "unhedged", "--no-stops", "--send", deps=deps) == 0   # (nobody knows the start price of the held MGM)
    sent = {o[0]["symbol"]: o[0] for _, o in env.state.placed}
    assert set(sent) == {"MGM", "WYNN"}                                       # no RRR / BYD, nothing sold
    assert all(o["side"] == "BUY" for o in sent.values())
    # MGM: target 100k (signal 1.0 x base 100k, inside the 325k limit), held 20k -> +80k clipped to the 50k order cap
    assert sent["MGM"]["quantity"] == str(int(50_000 // 50.02))


def test_price_str_rounds_a_buy_up_and_a_sell_down():
    assert wp.price_str(50.02, "BUY") == "50.02" and wp.price_str(50.02, "SELL") == "50.02"     # exact cents survive
    assert wp.price_str(50.0201, "BUY") == "50.03" and wp.price_str(50.0299, "SELL") == "50.02"
    assert wp.price_str(0.5, "BUY") == "0.5000" and wp.price_str(0.50004, "BUY") == "0.5001"
    assert wp.price_str(19.99) == "19.99"


def test_sub_penny_touch_keeps_the_limit_marketable():
    t = touch(MGM={"bid": 49.9951, "ask": 50.0049})
    rows, wb = build([{"stock": "MGM", "usd": 5000.0}], held(), t)
    assert wb[0]["limit_price"] == "50.01"                                    # a BUY never rounds below the ask
    rows, wb = build([{"stock": "MGM", "usd": -5000.0}], held(), t)
    assert wb[0]["limit_price"] == "49.99"                                    # a SELL never rounds above the bid


def test_account_says_real():
    assert wp.account_says_real({"account_class": "LIVE"}) and wp.account_says_real({"account_label": "my real account"})
    assert wp.account_says_real({"account_type": "REAL_MARGIN"})
    assert not wp.account_says_real({"account_type": "CASH", "account_class": "PAPER"})
    assert not wp.account_says_real({"account_type": "MARGIN", "account_class": "INDIVIDUAL"})
    assert not wp.account_says_real({})


def test_account_marked_live_is_refused_before_any_order(env, capsys):
    env.state.accounts = [{"account_id": "ACCT0001234", "account_type": "CASH", "account_class": "LIVE"}]
    assert run(env, "--send") == 2
    assert not env.state.placed and "REFUSED" in capsys.readouterr().out


def test_full_account_id_is_scrubbed_even_inside_an_error_text(env, capsys):
    def boom(a):
        raise RuntimeError("bad request for account ACCT0001234 ...")
    env.sdk.TradeClient = lambda api: SimpleNamespace(
        account_v2=SimpleNamespace(get_account_list=lambda: Resp(env.state.accounts),
                                   get_account_balance=boom, get_account_position=lambda a: Resp([])),
        order_v3=None)
    assert run(env) == 1
    out = capsys.readouterr().out
    assert "WEBULL CALL FAILED" in out and "ACCT0001234" not in out
