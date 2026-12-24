"""
Regression tests for the repaired mistakes of the live trading code: src/live/{loop,executor,broker,dashboard}.py,
src/bot/webull_paper.py and src/webull_sanity.py. The ids (LT-01 ...) are those of the live-trading audit, V2-4 and V2-5
those of the v2 audit.

Everything is offline: fake brokers, a pretend clock, made-up quotes and signals. The inventory step and the executor are the
real ones unless a test says otherwise. Every test failed on the code before the repair.

Run:  python -m pytest tests/test_repair_live.py -q
"""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src import webull_sanity as ws
from src.bot import inventory, webull_paper
from src.live import dashboard, executor, loop
from src.live.broker import BrokerError, FakeBroker, WebullBroker
from src.mft import kill_switch

DAY = "2026-10-05"                                                          # a Monday, normal 16:00 close
BASE = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}
MID = {s: (b + a) / 2 for s, (b, a) in BASE.items()}
BOOK = {"MGM": 2477, "WYNN": 990, "RRR": -1651, "BYD": -1415}               # about $99,000 per stock, long = short


# ---------------------------------------------------------------------------------------------
# helpers: market, signals, clock, one day, one step
# ---------------------------------------------------------------------------------------------
def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


def at(hhmm):
    return ny(DAY + " " + hhmm)


def quotes(**changes):
    """Quotes of the four stocks. changes: STOCK=(bid, ask), STOCK={'bid': .., ...} or STOCK=None (no quote at all)."""
    out = {s: {"bid": b, "ask": a} for s, (b, a) in BASE.items()}
    for s, c in changes.items():
        out[s] = c if isinstance(c, dict) or c is None else {"bid": c[0], "ask": c[1]}
    return {s: q for s, q in out.items() if q is not None}


def events(variant="hedged", info="2026-10-02 21:00"):
    """The signal table (contract C3) with one +1 signal: long MGM and WYNN; hedged also short RRR and BYD."""
    legs = [("MGM", 1), ("WYNN", 1)] + ([("RRR", -1), ("BYD", -1)] if variant == "hedged" else [])
    t = pd.Timestamp(info, tz="UTC")
    return pd.DataFrame([{"source": "A", "event_id": "A:1", "info_ts": t, "stock": s, "direction": d, "strength": 1.0,
                          "planned_exit": t + pd.Timedelta(days=10), "period": "test2025", "variant": variant} for s, d in legs])


class Clock:
    """A pretend clock. sleep() moves the time and gives the broker the quotes of market(time)."""

    def __init__(self, start, broker=None, market=None):
        self.t, self.broker, self.market = start, broker, market or (lambda t: quotes())
        self.sleep(0)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        if isinstance(self.broker, FakeBroker):
            self.broker.set_quotes(self.market(self.t), self.t)


def deps(step=None, kill=None, vol=60_000_000.0, exe=executor.execute, ev=None):
    return loop.make_deps(step=step or inventory.step, hour_volume=lambda s, ts: vol, kill_active=kill or (lambda s, ts: False),
                          executor=exe, daily_vol=lambda s, ts: 0.02, load_events=lambda variant, path: events(variant) if ev is None else ev)


def killed(*stocks, start="00:00", end="23:59"):
    return lambda s, ts: s in stocks and at(start) <= ts < at(end)


def config(folder, **cfg):
    """--paper with the executor settings and the quote age of the command line."""
    return loop.Config(log_dir=folder, **{"send": True, "max_quote_age_s": loop.LIVE_QUOTE_AGE_S,
                                          "executor_params": loop.live_executor_params("live"), **cfg})


def play(folder, broker, d, start="09:59:50", market=None, **cfg):
    """A day from `start` on. Returns (exit code, records of the day log, printed lines, clock)."""
    clock, out = Clock(at(start), broker, market), []
    code = loop.run_day(config(folder, **cfg), broker, d, clock.now, clock.sleep, say=out.append)
    return code, log_of(folder), out, clock


def one_step(folder, broker, d, when="10:00", market=None, **cfg):
    """One decision. Returns (its record, the LiveLoop, the clock)."""
    clock = Clock(at(when), broker, market)
    lp = loop.LiveLoop(broker, config(folder, **cfg), d, loop.DayLog(folder / (DAY + ".jsonl")), now_fn=clock.now, sleep_fn=clock.sleep)
    return lp.step(clock.now()), lp, clock


def log_of(folder):
    return [json.loads(line) for line in (folder / (DAY + ".jsonl")).read_text(encoding="utf-8").splitlines()]


def kind(records, name):
    return [r for r in records if r["kind"] == name]


def hhmm(record):
    return pd.Timestamp(record["ts"]).tz_convert("America/New_York").strftime("%H:%M")


def alerts(record, level=None):
    return " | ".join(text for lvl, text in record.get("alerts") or [] if level in (None, lvl))


def sides(positions):
    """(long dollars, short dollars) of {stock: signed shares}."""
    usd = [n * MID[s] for s, n in positions.items() if s in MID]
    return sum(v for v in usd if v > 0), -sum(v for v in usd if v < 0)


def in_balance(positions):
    """Long and short within the 5% rule (plus a few shares of rounding)."""
    long_, short_ = sides(positions)
    return abs(long_ - short_) <= 0.05 * (long_ + short_) + 300


def page(folder, now):
    """The dashboard built from the log. Returns (view, html)."""
    v = dashboard.build(folder, folder / "dashboard.html", None, now=at(now), kill_lookup=None)
    return v, (folder / "dashboard.html").read_text(encoding="utf-8")


# --- a pretend Webull account behind the call names of the SDK
HTML = "<html>maintenance</html>"                                           # HTTP 200, but not JSON


class Reply:
    """Looks like the requests.Response the SDK returns."""

    def __init__(self, data, status=200):
        self.data, self.status_code, self.text = data, status, str(data)

    def json(self):
        if self.data == HTML:
            raise ValueError("no JSON")
        return self.data


class Webull:
    """Orders fill at once at their limit; with fills=False they keep working. A test may replace a reply or lose one."""
    account_id = "ACC1-7K3PAPER9XQ2"

    def __init__(self, positions=None, fills=True):
        self.pos, self.fills = dict(positions or {}), fills
        self.orders, self.cancelled, self.unreadable = {}, [], set()
        self.positions_reply = self.open_reply = None                       # what to answer instead of the truth
        self.lose_reply = self.refuse = False
        self.account_row = {"account_id": self.account_id, "account_type": "MARGIN"}
        self.trade = SimpleNamespace(
            account_v2=SimpleNamespace(get_account_list=lambda: Reply([self.account_row]), get_account_position=self.positions,
                                       get_account_balance=lambda acct: Reply({"total_cash_balance": "1000000"})),
            order_v3=SimpleNamespace(place_order=self.place, cancel_order=self.cancel, get_order_open=self.open,
                                     get_order_detail=self.detail))
        self.data = SimpleNamespace(market_data=SimpleNamespace(get_snapshot=lambda syms, cat: Reply(
            [{"symbol": s, "bid": str(BASE[s][0]), "ask": str(BASE[s][1]), "price": str(MID[s])} for s in syms])))

    def broker(self, folder, clock=None, **kw):
        env = folder / "test.env"                                           # never the owner's .env
        env.write_text("WEBULL_ACCOUNT_TYPE=paper\nWEBULL_APP_KEY=key12345\nWEBULL_APP_SECRET=secret12345\n", encoding="utf-8")
        kw = kw or {"clients": (self.trade, self.data, self.account_id)}
        return WebullBroker(env_path=env, pause_s=0, now_fn=clock.now if clock else (lambda: at("10:00")), **kw)

    def positions(self, acct):
        return Reply([{"symbol": s, "quantity": str(n)} for s, n in self.pos.items() if n] if self.positions_reply is None
                     else self.positions_reply)

    def place(self, acct, orders):
        if self.refuse:
            return Reply("NOT_SHORTABLE", 417)
        o = {**orders[0], "status": "WORKING"}
        self.orders[o["client_order_id"]] = o
        if self.fills:
            o["status"] = "FILLED"
            self.pos[o["symbol"]] = self.pos.get(o["symbol"], 0) + int(o["quantity"]) * (1 if o["side"] == "BUY" else -1)
        if self.lose_reply:
            raise TimeoutError("Read timed out")
        return Reply({"ok": 1})

    def cancel(self, acct, cid):
        self.cancelled.append(cid)
        if self.orders[cid]["status"] == "FILLED":
            return Reply("already filled", 417)
        self.orders[cid]["status"] = "CANCELLED"
        return Reply({"ok": 1})

    def working(self):
        return [o for o in self.orders.values() if o["status"] == "WORKING"]

    def open(self, acct):
        return Reply(self.working() if self.open_reply is None else self.open_reply)

    def detail(self, acct, cid):
        o = self.orders[cid]
        if cid in self.unreadable:
            return Reply("ORDER_NOT_FOUND", 404)
        return Reply({**o, "filled_quantity": o["quantity"] if o["status"] == "FILLED" else "0", "filled_price": o["limit_price"]})


def paper_script(folder, sdk, monkeypatch, kill, *argv):
    """One run of src/bot/webull_paper.py at 11:00 against the pretend account. Returns the exit code."""
    monkeypatch.setattr(ws, "connect", lambda *a: (sdk.trade, sdk.data))
    monkeypatch.setattr(webull_paper, "PAUSE_S", 0)
    monkeypatch.setattr(webull_paper, "AFTER_SEND_WAIT_S", 0)
    (folder / "test.env").write_text("WEBULL_ACCOUNT_TYPE=paper\nWEBULL_APP_KEY=key12345\nWEBULL_APP_SECRET=secret12345\n", encoding="utf-8")
    events().to_parquet(folder / "events.parquet")
    parts = SimpleNamespace(inventory=inventory, hour_volume=lambda s, ts: 60_000_000.0, kill_active=kill, kill_list_date="2026-10-03",
                            daily_vol=lambda s, ts: 0.02)
    return webull_paper.main(list(argv), env_path=folder / "test.env", sdk_loader=lambda: (SimpleNamespace(version="pretend"), None),
                             deps_loader=lambda: (parts, []), events_path=folder / "events.parquet", results_dir=folder,
                             out_dir=folder, now=at("11:00"))


# ---------------------------------------------------------------------------------------------
# LT-01  the long-only variant
# ---------------------------------------------------------------------------------------------
def test_lt01_the_unhedged_loop_buys_and_keeps_what_it_holds(tmp_path):
    # the rule "long = short" scaled the long-only book to $0: it never bought and sold a book it already held
    flat = FakeBroker()
    code, recs, _, _ = play(tmp_path / "flat", flat, deps(), variant="unhedged")
    assert code == 0 and set(flat.positions()) == {"MGM", "WYNN"}
    assert all(85_000 < n * MID[s] < 95_000 for s, n in flat.positions().items())       # $99,115 at 10:00, fading to 15:30
    held = FakeBroker(positions={"MGM": 2000, "WYNN": 800})
    rec, _, _ = one_step(tmp_path / "held", held, deps(), variant="unhedged", use_stops=False)
    assert rec["errors"] == [] and held.positions()["MGM"] > 2000 and held.positions()["WYNN"] > 800


# ---------------------------------------------------------------------------------------------
# LT-02, LT-27  what Webull answers about positions and open orders
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("reply", [HTML, {}, {"message": "try later"}, {"positions": "n/a"}, [None], [{"quantity": "5"}],
                                   [{"symbol": "MGM", "quantity": "n/a"}]], ids=str)
def test_lt02_an_unreadable_positions_reply_is_an_error_not_a_flat_account(reply, tmp_path):
    sdk = Webull()
    sdk.positions_reply = reply
    with pytest.raises(BrokerError, match="position"):
        sdk.broker(tmp_path).positions()
    with pytest.raises(RuntimeError, match="position"):
        webull_paper.read_positions(sdk.trade, sdk.account_id, {})


def test_lt02_empty_replies_are_flat_and_the_holdings_wrapper_is_known(tmp_path):
    sdk = Webull()
    b = sdk.broker(tmp_path)
    for reply, want in [([], {}), ({"positions": []}, {}), ({"holdings": [{"symbol": "MGM", "quantity": "-7"}]}, {"MGM": -7.0})]:
        sdk.positions_reply = reply
        assert b.positions() == want


def test_lt02_one_bad_reply_does_not_buy_the_book_a_second_time(tmp_path):
    sdk = Webull(positions=BOOK)
    clock = Clock(at("10:00"))
    lp = loop.LiveLoop(sdk.broker(tmp_path, clock), config(tmp_path), deps(), loop.DayLog(tmp_path / "log.jsonl"),
                       now_fn=clock.now, sleep_fn=clock.sleep)
    assert lp.step(clock.now())["errors"] == []
    before, sdk.positions_reply = dict(sdk.pos), HTML
    clock.sleep(1800)
    rec = lp.step(clock.now())
    assert sdk.pos == before and "positions reply cannot be read" in rec["errors"][0]


def test_lt02_open_orders_are_read_from_nested_rows_and_never_guessed(tmp_path):
    sdk = Webull()
    b = sdk.broker(tmp_path)
    sdk.open_reply = [{"client_order_id": "abc", "orders": [{"symbol": "MGM", "side": "BUY", "quantity": "5", "limit_price": "39"}]}]
    assert [(o["order_id"], o["stock"], o["shares"]) for o in b.open_orders()] == [("abc", "MGM", 5.0)]      # was stock 'None'
    assert [o["symbol"] for o in webull_paper.read_open_orders(sdk.trade, sdk.account_id)] == ["MGM"]
    for reply in (HTML, {"message": "try later"}, [{"client_order_id": "abc"}]):
        sdk.open_reply = reply
        with pytest.raises(BrokerError, match="open order"):
            b.open_orders()
        with pytest.raises(RuntimeError, match="open order"):
            webull_paper.read_open_orders(sdk.trade, sdk.account_id)


def test_lt27_rows_of_one_stock_add_up_and_option_contracts_are_not_shares(tmp_path):
    sdk = Webull()
    sdk.positions_reply = [{"symbol": "MGM", "quantity": "1500"}, {"symbol": "MGM", "quantity": "977", "instrument_type": "EQUITY"},
                           {"symbol": "MGM", "quantity": "5", "instrument_type": "OPTION"}, {"symbol": "WYNN", "quantity": "-20"}]
    assert sdk.broker(tmp_path).positions() == {"MGM": 2477.0, "WYNN": -20.0}                                # was MGM 5
    held, other = webull_paper.read_positions(sdk.trade, sdk.account_id, {"MGM": {"mid": 40.0}})
    assert held["MGM"]["shares"] == 2477.0 and held["MGM"]["usd"] == pytest.approx(2477 * 40.0) and len(other) == 1
    # a covered call in one row: nobody can tell the shares, so nobody may trade on it
    sdk.positions_reply = [{"symbol": "MGM", "quantity": "1", "instrument_type": "OPTION", "option_strategy": "COVERED_STOCK"}]
    with pytest.raises(BrokerError, match="cannot tell how many shares"):
        sdk.broker(tmp_path).positions()


# ---------------------------------------------------------------------------------------------
# LT-03, LT-33  the account
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label", [{"account_type": "LIVE"}, {"account_class": "INDIVIDUAL_REAL"}, {"account_label": "Live account"}],
                         ids=str)
def test_lt03_an_account_that_calls_itself_live_is_refused(label, tmp_path, monkeypatch):
    sdk = Webull()
    sdk.account_row.update(label)
    monkeypatch.setattr(ws, "connect", lambda *a: (sdk.trade, sdk.data))
    b = sdk.broker(tmp_path, sdk_loader=lambda: (object(), None))                                 # .env says paper
    code, recs, _, _ = play(tmp_path, b, deps())
    assert sdk.orders == {} and code == 1
    assert all("REFUSED" in r["errors"][0] for r in kind(recs, "step"))
    # only the owner's explicit permission opens it
    assert sdk.broker(tmp_path, sdk_loader=lambda: (object(), None), allow_real=True).cash() == 1_000_000.0


@pytest.mark.parametrize("flag", ["--test-order", "--test-short"])
def test_lt03_the_order_test_refuses_an_account_that_calls_itself_live(flag, tmp_path, monkeypatch):
    sdk = Webull(fills=False)
    sdk.account_row["account_class"] = "INDIVIDUAL_LIVE"
    monkeypatch.setattr(ws, "connect", lambda *a: (sdk.trade, sdk.data))
    env = tmp_path / "test.env"
    env.write_text("WEBULL_ACCOUNT_TYPE=paper\nWEBULL_APP_KEY=key12345\nWEBULL_APP_SECRET=secret12345\n", encoding="utf-8")

    def run(*argv):
        return ws.main(list(argv), env_path=env, sdk_loader=lambda: (SimpleNamespace(version="pretend"), None), results_dir=tmp_path)
    assert run(flag) == 2 and sdk.orders == {}                                                    # it sent its order
    assert "REFUSED" in (tmp_path / "webull_test_order.md").read_text(encoding="utf-8")
    # only the owner's explicit permission opens it
    assert run(flag, "--i-understand-real-money") == 0 and len(sdk.orders) == 1 and sdk.working() == []


def test_lt33_the_account_id_never_reaches_an_error_text(tmp_path):
    sdk = Webull()

    def dropped(acct):
        raise ConnectionError("Max retries exceeded with url: /account/positions?account_id=%s" % acct)
    sdk.trade.account_v2.get_account_position = dropped
    with pytest.raises(BrokerError, match="Max retries") as err:
        sdk.broker(tmp_path).positions()
    assert sdk.account_id not in str(err.value) and "***" in str(err.value)


def test_lt33_the_sanity_check_does_not_print_the_account_id_either(monkeypatch):
    # it prints and saves Webull's raw replies and error texts, and both can contain the id
    monkeypatch.setattr(ws, "PAUSE_S", 0)
    sdk = Webull(fills=False)
    sdk.trade.order_v3.get_order_detail = lambda acct, cid: Reply({"status": "CANCELLED", "account_id": acct})

    def dropped(acct):
        raise ConnectionError("Max retries exceeded with url: /account/balance?account_id=%s" % acct)
    sdk.trade.account_v2.get_account_balance = dropped
    for part in (lambda report: ws.run_test_order(sdk.trade, sdk.data, None, report), lambda report: ws.show_accounts(sdk.trade, report)):
        report = ws.Report(["another secret"], quiet=True)
        part(report)
        text = "\n".join(report.lines)
        assert sdk.account_id not in text and "***" in text and ws.mask(sdk.account_id) in text


# ---------------------------------------------------------------------------------------------
# LT-04 = V2-5, LT-05, LT-06, LT-09  kill switch
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stocks", [("MGM",), ("MGM", "WYNN"), ("BYD",)], ids=str)
def test_lt04_a_kill_closes_that_stock_and_the_rest_stays_balanced_and_managed(stocks, tmp_path):
    # the loop used to sell the stock and stop: the other three stayed one-sided for the whole window (up to 82 sessions)
    broker = FakeBroker(positions=BOOK)
    code, recs, out, _ = play(tmp_path, broker, deps(kill=killed(*stocks, start="11:00")))
    assert code == 0 and len(kind(recs, "step")) == 12 and kind(recs, "halt") == []
    assert not set(stocks) & set(broker.positions()) and in_balance(broker.positions())
    if len(stocks) == 1:
        assert len(broker.positions()) == 3                                                       # the others are still traded
    # never silent: every step after 11:00 says it, and it is printed
    for r in kind(recs, "step"):
        assert ("Kill switch is ON for %s" % stocks[0] in alerts(r)) == (hhmm(r) >= "11:00")
    assert any("Kill switch is ON" in line for line in out)


def test_v2_5_the_kill_flags_reach_the_inventory_step(tmp_path):
    seen = []

    def step(state, inputs, params):
        seen.append(inputs["kill_active"])
        return inventory.step(state, inputs, params)
    one_step(tmp_path, FakeBroker(positions=BOOK), deps(step=step, kill=killed("MGM")))
    assert seen == [{"MGM": True, "WYNN": False, "RRR": False, "BYD": False}]


def test_a_kill_window_that_ends_during_the_day_lets_the_stock_be_bought_again(tmp_path):
    broker = FakeBroker(positions=BOOK)
    code, recs, _, _ = play(tmp_path, broker, deps(kill=killed("MGM", start="11:00", end="13:00")), use_stops=False)
    assert code == 0 and broker.positions()["MGM"] > 2000 and in_balance(broker.positions())
    assert kind(recs, "step")[-1]["kill_active"]["MGM"] is False and alerts(kind(recs, "step")[-1]) == ""


@pytest.mark.parametrize("quote", [(39.85, 40.10), (40.05, 40.00), {"bid": 40.00, "ask": None, "last": 40.0}, (40.00, None),
                                   {"bid": 40.00, "ask": 40.02, "ts": at("10:59:20")}],
                         ids=["63 bp wide", "crossed", "no ask", "no other price at all", "40 s old"])
def test_lt05_a_killed_stock_is_sold_at_any_bid(quote, tmp_path):
    broker = FakeBroker(positions={"MGM": 2477})
    rec, _, _ = one_step(tmp_path, broker, deps(kill=killed("MGM")), when="11:00", market=lambda t: quotes(MGM=quote))
    assert "MGM" not in broker.positions() and rec["flatten_left"] == {} and rec["errors"] == []


def test_lt05_a_killed_short_is_bought_back_after_the_price_jumped(tmp_path):
    # a bid for RRR: the ask runs from 60.04 to 75.04 while the order is on its way, so one order at the first touch gets nothing
    broker = FakeBroker(positions={"RRR": -1651})
    clock = Clock(at("11:00"), broker)
    real = broker.place_limit

    def place(*a):
        clock.market = lambda t: quotes(RRR=(75.00, 75.04))
        clock.sleep(0)
        return real(*a)
    broker.place_limit = place
    lp = loop.LiveLoop(broker, config(tmp_path, loss_pct=0.5), deps(kill=killed("RRR")), loop.DayLog(tmp_path / "log.jsonl"),
                       now_fn=clock.now, sleep_fn=clock.sleep)
    lp.step(clock.now())
    assert "RRR" not in broker.positions()


def test_lt05_a_partly_filled_flatten_goes_on_in_every_step(tmp_path):
    # 50 shares per quote: 2,477 shares need several steps
    broker = FakeBroker(positions={"MGM": 2477})
    code, recs, _, _ = play(tmp_path, broker, deps(kill=killed("MGM")), start="10:59:50",
                            market=lambda t: quotes(MGM={"bid": 40.00, "ask": 40.02, "bid_size": 50}))
    assert code == 0 and "MGM" not in broker.positions()                    # it ended after the first order, 2,127 shares were left
    left = [r["flatten_left"].get("MGM", {}).get("shares", 0) for r in kind(recs, "step")]
    assert left[0] > 1500 and left == sorted(left, reverse=True) and left[-1] == 0
    assert "%s shares are still held (partial" % format(left[0], ",.0f") in alerts(kind(recs, "step")[0], "crit")


@pytest.mark.parametrize("stop", [False, True], ids=["to the end of the day", "until a STOP file"])
def test_lt05_shares_that_could_not_be_closed_are_named_with_the_reason_and_exit_code_3(tmp_path, stop):
    def market(t):
        if stop and t >= at("15:10"):
            (tmp_path / "STOP").write_text("stop", encoding="utf-8")
        return quotes(MGM={"bid": None, "ask": 40.02, "last": 40.0})
    code, recs, out, _ = play(tmp_path, FakeBroker(positions={"MGM": 2477}), deps(kill=killed("MGM")), start="14:59:50", market=market)
    assert code == loop.EXIT_RISK and "kill_not_flat" in out[-1] and len(kind(recs, "step")) == (1 if stop else 2)
    for r in kind(recs, "step"):
        assert r["flatten_left"]["MGM"]["shares"] == 2477 and "no_quote" in r["flatten_left"]["MGM"]["why"]
        assert "2,477 shares are still held" in alerts(r, "crit")


def test_lt05_a_killed_stock_is_sold_into_a_falling_bid(tmp_path):
    # every time somebody asks, the bid is 1% lower: the price of the decision must not hold this order back
    broker = FakeBroker(positions={"MGM": 2477})
    bid = [40.00]
    clock = Clock(at("11:00"), broker, lambda t: quotes(MGM=(bid[0], bid[0] + 0.02)))
    real = broker.quotes

    def falling(stocks):
        bid[0] = round(bid[0] * 0.99, 2)
        clock.sleep(0)
        return real(stocks)
    broker.quotes = falling
    lp = loop.LiveLoop(broker, config(tmp_path, loss_pct=0.5), deps(kill=killed("MGM")), loop.DayLog(tmp_path / "log.jsonl"),
                       now_fn=clock.now, sleep_fn=clock.sleep)
    assert lp.step(clock.now())["flatten_left"] == {} and "MGM" not in broker.positions()


class Late(FakeBroker):
    """positions() and cash() show the account as it was some seconds ago. Orders and fills are up to date."""

    def __init__(self, positions_s, cash_s, **kw):
        super().__init__(**kw)
        self.positions_s, self.cash_s = positions_s, cash_s
        self.past = [(ny("2026-01-01"), dict(self._pos), self._cash)]

    def _try_fill(self, order):
        super()._try_fill(order)
        self.past.append((self.now, dict(self._pos), self._cash))

    def seen(self, seconds):
        return [(pos, cash) for t, pos, cash in self.past if t <= self.now - pd.Timedelta(seconds=seconds)][-1]

    def positions(self):
        return {s: n for s, n in self.seen(self.positions_s)[0].items() if n}

    def cash(self):
        return self.seen(self.cash_s)[1]


@pytest.mark.parametrize("stock, positions_s, cash_s, start", [
    ("MGM", 12, 0, "09:59:50"), ("RRR", 45, 0, "10:59:50"), ("MGM", 0, 12, "09:59:50"), ("RRR", 0, 12, "10:59:50"),
    ("RRR", 45, 45, "09:59:50")], ids=str)
def test_lt05_an_account_reply_that_is_late_neither_closes_the_stock_twice_nor_looks_like_a_loss(stock, positions_s, cash_s, start, tmp_path):
    # positions 12 s late: MGM was sold three times at 11:00, bought back three times that at 11:30 ... $25 million at 14:30.
    # cash 12 s late: the value of the sold shares was missing for a moment and the loop halted with 'daily_loss_limit'
    broker = Late(positions_s, cash_s, positions=BOOK)
    code, recs, _, _ = play(tmp_path, broker, deps(kill=killed(stock, start="11:00")), start=start)
    closing = [o for o in kind(recs, "order") if o["stock"] == stock and pd.Timestamp(o["ts"]) >= at("11:00")]
    assert len(closing) == 1 and broker._pos[stock] == 0 and in_balance(broker._pos)
    assert code == 0 and kind(recs, "halt") == [] and all(abs(r["pnl"]) < 1000 for r in kind(recs, "step"))
    at_11 = [r for r in kind(recs, "step") if hhmm(r) == "11:00"][0]
    assert ("but the account does not show it: 0 should be left" in alerts(at_11, "crit")) == (positions_s > 15)


def test_lt05_the_rest_of_a_partly_filled_order_follows_in_the_same_step_although_the_account_is_a_bit_late(tmp_path):
    broker = Late(8, 8, positions={"MGM": 2477})
    size = {"bid": 40.00, "ask": 40.02, "bid_size": 500}                    # a new 500 shares at every look
    rec, _, _ = one_step(tmp_path, broker, deps(kill=killed("MGM")), when="11:00", market=lambda t: quotes(MGM=size))
    assert [r["requested"] for r in rec["flatten"]] == [2477, 977] and broker._pos["MGM"] == 0


def test_lt05_no_second_order_while_the_first_one_may_still_fill(tmp_path):
    # the bid drops while the SELL is on its way and its cancel is refused. A second SELL would fill, and the first one later on top
    broker = FakeBroker(positions={"MGM": 2477})
    clock = Clock(at("11:00"), broker)
    real = broker.place_limit

    def place(*a):
        clock.market = lambda t: quotes(MGM=(39.90, 39.92)) if t < at("11:10") else quotes()
        clock.sleep(0)
        return real(*a)
    broker.place_limit, broker.cancel = place, lambda order_id: False
    lp = loop.LiveLoop(broker, config(tmp_path), deps(kill=killed("MGM")), loop.DayLog(tmp_path / "log.jsonl"),
                       now_fn=clock.now, sleep_fn=clock.sleep)
    rec = lp.step(clock.now())
    assert "not certain what became of the order" in rec["flatten_left"]["MGM"]["why"]
    clock.sleep(1200)                                                       # the bid is back
    assert broker.positions().get("MGM", 0) == 0                            # was -2,477


def test_lt05_fills_that_are_worked_out_from_the_positions_allow_only_one_order_per_step(tmp_path):
    # Webull's order detail without a known 'filled' field: such fills can never contradict a positions reply that is late
    sdk = Webull(positions={"MGM": 2477}, fills=False)
    sdk.trade.order_v3.get_order_detail = lambda acct, cid: Reply({"client_order_id": cid, "status": "CANCELLED"})
    clock = Clock(at("11:00"))
    b = sdk.broker(tmp_path, clock)
    lp = loop.LiveLoop(b, config(tmp_path), deps(kill=killed("MGM")), loop.DayLog(tmp_path / "log.jsonl"), now_fn=clock.now,
                       sleep_fn=clock.sleep)
    rec = lp.step(clock.now())
    assert len([o for o in sdk.orders.values() if o["symbol"] == "MGM"]) == 1 and b.fills_estimated is True
    assert "not certain what became of the order" in rec["flatten_left"]["MGM"]["why"]


def test_lt05_the_executor_says_whether_it_knows_what_became_of_its_order():
    def sell(market=None, **change):
        broker = FakeBroker(positions={"MGM": 500})
        clock = Clock(at("10:00"), broker, market)
        for name, value in change.items():
            setattr(broker, name, value)
        res = executor.execute(broker, "MGM", "SELL", 500, {"now_fn": clock.now, "sleep_fn": clock.sleep})
        return res["status"], res["settled"]

    def slow(t):                                                            # one share per look
        return quotes(MGM={"bid": 40.00, "ask": 40.02, "bid_size": 1})

    def no(order_id):
        return False
    assert sell() == ("filled", True) and sell(cancel=no) == ("filled", True)
    assert sell(slow) == ("partial", True)                                  # the broker accepted the cancel of the rest
    assert sell(lambda t: quotes(MGM=None)) == ("no_quote", True)           # nothing was sent
    assert sell(slow, cancel=no) == ("error", False)                        # still working
    assert sell(slow, cancel=lambda order_id: True) == ("error", False)     # still working, although the cancel was accepted
    assert sell(slow, cancel=no, open_orders=lambda: []) == ("partial", False)      # gone, but neither filled nor cancelled
    assert sell(slow, fills_missing=["F1"]) == ("error", False)
    assert sell(slow, fills_estimated=True) == ("partial", False)


def test_lt05_exit_code_3_also_if_errors_stop_the_loop_while_a_killed_stock_is_held(tmp_path):
    code, _, out, _ = play(tmp_path, FakeBroker(positions=BOOK), deps(kill=killed("MGM")), market=lambda t: quotes(MGM=(None, 40.02), RRR=None))
    assert "input_error_streak" in out[-1] and code == loop.EXIT_RISK       # was 1, "just an error"


@pytest.mark.parametrize("stock, bid, ask, code", [("MGM", "39.85", "40.10", 0), ("MGM", "39.00", None, 0), ("RRR", None, "61.50", 0),
                                                   ("MGM", None, "40.10", 1)], ids=str)
def test_lt05_the_paper_script_closes_a_killed_stock_at_any_price_or_says_that_it_is_still_held(stock, bid, ask, code, tmp_path, monkeypatch, capsys):
    # it skipped the order (quote wider than 50 bp or one-sided), sent the others and ended with exit code 0, as if all was well
    sdk = Webull(positions=BOOK)
    usual = sdk.data.market_data.get_snapshot
    sdk.data.market_data.get_snapshot = lambda syms, cat: Reply([{**row, "bid": bid, "ask": ask} if row["symbol"] == stock else row
                                                                 for row in usual(syms, cat).data])
    assert paper_script(tmp_path, sdk, monkeypatch, lambda s, ts: s == stock, "--send") == code
    assert sdk.pos[stock] == (0 if code == 0 else BOOK[stock])
    assert ("shares are still held: MGM 2477" in capsys.readouterr().out) == (code == 1)


def test_lt06_a_missing_quote_of_another_stock_does_not_block_the_kill_switch(tmp_path):
    broker = FakeBroker(positions=BOOK)
    rec, _, _ = one_step(tmp_path, broker, deps(kill=killed("MGM")), market=lambda t: quotes(RRR=None))
    assert broker.positions() == {s: n for s, n in BOOK.items() if s != "MGM"} and rec["kill_active"]["MGM"] is True
    assert "no price for RRR" in rec["errors"][0]                                                 # the rest of the step still fails
    recs = log_of(tmp_path)                                                                       # but the log knows that MGM is sold
    assert [f["stock"] for f in kind(recs, "fill")] == ["MGM"] and kind(recs, "snapshot")[-1]["positions"]["MGM"] == 0


def test_lt06_an_unreadable_cash_balance_does_not_block_the_kill_switch(tmp_path):
    broker = FakeBroker(positions=BOOK)
    broker.fail_next("cash", 1)
    rec, _, _ = one_step(tmp_path, broker, deps(kill=killed("MGM")))
    assert "MGM" not in broker.positions() and "cash" in rec["errors"][0]                         # the rest of the step still fails


def test_lt09_after_a_kill_flatten_log_and_dashboard_show_the_stock_as_sold(tmp_path):
    broker = FakeBroker(positions=BOOK)
    rec, _, _ = one_step(tmp_path, broker, deps(kill=killed("MGM")), when="11:00")
    recs = log_of(tmp_path)
    assert [(f["side"], f["shares"]) for f in kind(recs, "fill") if f["stock"] == "MGM"] == [("SELL", 2477)]
    assert kind(recs, "snapshot")[-1]["positions"]["MGM"] == 0
    v, _ = page(tmp_path, "11:05")
    assert [r["shares"] for r in v["rows"] if r["stock"] == "MGM"] == [0.0] and len(v["fills"]) == len(broker.fills_since(None))
    assert not any("still h" in text for _, text in v["alerts"])                                  # nothing left to do for the owner


def test_lt15_a_take_over_added_by_hand_reaches_the_running_loop(tmp_path, monkeypatch):
    # the repair itself is in src/mft/kill_switch.py, which used to read its table once per process
    by_hand = tmp_path / "kill_manual.csv"
    monkeypatch.setattr(kill_switch, "KILL_CSV", tmp_path / "kill_events.csv")
    monkeypatch.setattr(kill_switch, "MANUAL_CSV", by_hand, raising=False)
    monkeypatch.setattr(kill_switch, "_cache", {})
    broker = FakeBroker()

    def market(t):
        if t >= at("11:07") and not by_hand.exists():
            by_hand.write_text("stock,announce_ts_et,clear_ts_et,note\nMGM,%s 11:05,,take-over bid\n" % DAY, encoding="utf-8")
        return quotes()
    code, recs, _, _ = play(tmp_path, broker, deps(kill=kill_switch.active), market=market)
    assert [hhmm(r) for r in kind(recs, "step") if r["kill_active"]["MGM"]][:1] == ["11:30"]      # the first decision after the news
    assert code == 0 and set(broker.positions()) == {"WYNN", "RRR", "BYD"} and in_balance(broker.positions())


def test_an_unreadable_kill_table_stops_new_orders_but_not_the_loss_limit(tmp_path):
    def broken(stock, ts):
        raise ValueError("half-written table")
    broker = FakeBroker(positions=BOOK)
    rec, lp, clock = one_step(tmp_path, broker, deps(kill=broken))
    assert "kill switch could not be read" in rec["errors"][0] and broker.calls == [] and "kill_active" not in rec
    broker._cash -= 50_000.0
    clock.sleep(1800)
    assert lp.step(clock.now())["halted"] == "daily_loss_limit"


# ---------------------------------------------------------------------------------------------
# LT-07 = V2-4  there is no 2-sigma stop in the live loop
# ---------------------------------------------------------------------------------------------
def test_lt07_nobody_reads_none_hit_for_a_stop_that_is_switched_off(tmp_path):
    rec, _, _ = one_step(tmp_path, FakeBroker(), deps(), use_stops=False)
    assert rec["stop_hit"] is None
    _, html = page(tmp_path, "10:05")
    assert "not reported" in html and "none hit" not in html


# ---------------------------------------------------------------------------------------------
# LT-08, LT-10  the book that is really held
# ---------------------------------------------------------------------------------------------
class Refuses(FakeBroker):
    """Refuses the given orders, e.g. {("SELL", "RRR")}: a short without shares to lend."""

    def __init__(self, refused, **kw):
        super().__init__(**kw)
        self.refused = set(refused)

    def place_limit(self, stock, side, shares, limit, tag):
        if (side, stock) in self.refused:
            raise BrokerError("HTTP 417 REFUSED %s %s" % (side, stock))
        return super().place_limit(stock, side, shares, limit, tag)


@pytest.mark.parametrize("refused", [[("SELL", "RRR")], [("SELL", "RRR"), ("SELL", "BYD")], [("BUY", "WYNN")], [("BUY", "MGM"), ("BUY", "WYNN")]],
                         ids=["one short", "both shorts", "one long", "both longs"])
def test_lt08_a_refused_order_does_not_leave_its_hedge_alone_in_the_book(refused, tmp_path):
    broker = Refuses(refused)
    code, recs, _, _ = play(tmp_path, broker, deps())
    assert in_balance(broker.positions()), sides(broker.positions())        # was: long $194,809, short $0 with both shorts refused
    assert code == 1 and len(kind(recs, "step")) == 3                       # still an error, and three in a row still stop the loop
    for r in kind(recs, "step"):
        assert "REFUSED" in r["errors"][0] and in_balance(r["positions_after"]), sides(r["positions_after"])
    if len(refused) == 2 and refused[0][0] == "SELL":                       # no long is bought only to be sold again
        assert kind(recs, "fill") == []
    if refused == [("BUY", "WYNN")]:                                        # the shorts were already in the book: reduced again, aloud
        assert "the larger side was reduced" in alerts(kind(recs, "step")[0], "warn") and broker.positions()["RRR"] < 0


def test_lt08_a_stock_skipped_for_its_wide_spread_does_not_unbalance_the_book(tmp_path):
    broker = FakeBroker()
    code, recs, _, _ = play(tmp_path, broker, deps(), market=lambda t: quotes(RRR=(59.82, 60.18)))
    assert code == 0 and "RRR" not in broker.positions() and in_balance(broker.positions()), sides(broker.positions())
    assert sides(broker.positions())[0] > 80_000                                                  # the rest is still traded
    assert not any("trim_orders" in r for r in kind(recs, "step"))                                # cut before it is bought, not sold again


def test_lt08_a_position_that_changes_sides_does_not_unbalance_the_book(tmp_path):
    # MGM is on the wrong side of the signal: this step only closes it, the next one opens the other side. So its hedge waits too
    broker = FakeBroker(positions={"MGM": -700})
    _, recs, _, _ = play(tmp_path, broker, deps(), start="14:59:50", use_stops=False)
    first, second = [r["positions_after"] for r in kind(recs, "step")]
    assert first["MGM"] == 0 and first["WYNN"] > 800 and in_balance(first), sides(first)          # was long $90,000, short $180,000
    assert second["MGM"] > 2000 and in_balance(second)


def test_lt08_a_book_that_grows_unevenly_by_plan_is_said_aloud_but_not_reduced(tmp_path):
    # the hour's volume allows $50,000 of RRR and BYD per step, the signal wants $99,115
    broker, d = FakeBroker(), deps()
    d.hour_volume = lambda s, ts: 1_000_000.0 if s in ("RRR", "BYD") else 60_000_000.0
    rec, _, _ = one_step(tmp_path, broker, d)
    assert "one-sided for now, as planned" in alerts(rec, "warn") and rec["errors"] == [] and "trim_orders" not in rec
    assert broker.positions()["MGM"] == 2476 and broker.positions()["RRR"] == -833


def test_lt08_positions_that_are_unknown_after_the_orders_are_said_aloud(tmp_path):
    broker, calls = FakeBroker(), []
    real = broker.positions

    def positions():
        calls.append(None)
        if len(calls) == 2:                                                 # the look after the orders
            raise BrokerError("connection lost")
        return real()
    broker.positions = positions
    rec, _, _ = one_step(tmp_path, broker, deps())
    assert len(real()) == 4 and "could not be read after the orders" in alerts(rec, "warn")


def test_lt08_nothing_is_reduced_while_positions_and_fills_disagree(tmp_path):
    # the short fills, but the account does not show it yet: selling the longs now would be a trade on wrong numbers
    broker = Refuses([])
    late = broker.positions
    broker.positions = lambda: {s: n for s, n in late().items() if n > 0}
    rec, _, _ = one_step(tmp_path, broker, deps())
    assert late()["MGM"] > 2000 and "trim_orders" not in rec
    assert "one-sided" in alerts(rec, "crit") and "positions do not match the fills" in alerts(rec, "crit")


def test_lt08_a_one_sided_book_is_said_aloud_also_if_the_account_shows_it_late(tmp_path):
    # MGM fills only in part. The account still shows the flat book from before the orders, but our own fills know better
    broker = Late(60, 0)
    rec, _, _ = one_step(tmp_path, broker, deps(), market=lambda t: quotes(MGM={"bid": 40.00, "ask": 40.02, "ask_size": 50}))
    assert not any(rec["positions_after"].values()) and not in_balance(broker._pos) and "trim_orders" not in rec
    assert "one-sided" in alerts(rec, "crit") and "positions do not match the fills" in alerts(rec, "crit")


def test_lt08_nothing_is_reduced_if_the_fills_are_only_an_estimate_from_the_positions(tmp_path):
    broker = Refuses([("BUY", "WYNN")])
    broker.fills_estimated = True                                           # then "positions = fills" proves nothing
    rec, _, _ = one_step(tmp_path, broker, deps())
    assert "trim_orders" not in rec and "one-sided" in alerts(rec, "crit") and "only estimated" in alerts(rec, "crit")


def test_lt10_a_gross_exposure_the_loop_cannot_have_built_stops_it(tmp_path):
    broker = FakeBroker()
    real = broker.positions
    broker.positions = lambda: {s: n * 3 for s, n in real().items()}                              # a wrong read: $1.2M gross, cap $0.8M
    code, recs, out, _ = play(tmp_path, broker, deps(), loss_pct=5.0)
    assert code == loop.EXIT_RISK and "gross_over_cap" in out[-1] and kind(recs, "halt")[0]["reason"] == "gross_over_cap"
    assert len(kind(recs, "step")) == 2
    # a book that was above the cap before the loop started is the owner's: no halt, no forced sale (inventory.allocate)
    big = FakeBroker(positions={s: n * 3 for s, n in BOOK.items()})
    assert one_step(tmp_path / "big", big, deps(vol=1_000_000.0))[0]["halted"] is None


# ---------------------------------------------------------------------------------------------
# LT-11, LT-12, LT-30  time: STOP file, long steps, interval
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["touch", "twap"])
def test_lt11_a_stop_file_stops_the_step_that_is_running(mode, tmp_path):
    broker = FakeBroker()

    def market(t):                                                          # STOP appears while the first order is working
        if t >= at("10:00:10"):
            (tmp_path / "STOP").write_text("stop", encoding="utf-8")
        return quotes(RRR={"bid": 60.00, "ask": 60.04, "bid_size": 100})
    params = {**loop.live_executor_params("live"), "mode": mode}
    code, recs, out, clock = play(tmp_path, broker, deps(), market=market, executor_params=params)
    late = [r for r in kind(recs, "order") + kind(recs, "fill") if pd.Timestamp(r["ts"]) > at("10:00:10")]
    assert code == 0 and "stop_file" in out[-1] and late == [] and broker.open_orders() == []
    assert clock.now() <= at("10:00:30")


def test_lt11_the_loop_itself_looks_at_the_stop_file_between_two_orders(tmp_path):
    sent = []

    def deaf(b, stock, side, shares, params):                               # an executor that never asks stop_fn
        sent.append(stock)
        (tmp_path / "STOP").write_text("stop", encoding="utf-8")
        return {"stock": stock, "side": side, "status": "filled", "filled": shares, "error": None}
    rec, _, _ = one_step(tmp_path, FakeBroker(), deps(exe=deaf))
    assert len(sent) == 1 and any("STOP file" in n for n in rec["notes"])


def test_a_stop_whose_cancel_fails_is_not_a_clean_end(tmp_path):
    broker = FakeBroker()

    def leaves_it_working(b, stock, side, shares, params=None):
        (tmp_path / "STOP").write_text("stop", encoding="utf-8")
        b.place_limit(stock, side, shares, 1.0 if side == "BUY" else 999.0, "rest")
        return {"stock": stock, "side": side, "status": "unfilled", "filled": 0, "error": None}
    broker.cancel = lambda order_id: False
    code, _, out, _ = play(tmp_path, broker, deps(exe=leaves_it_working))
    assert code == loop.EXIT_ERROR and any("orders may still be working" in line for line in out)


def test_lt12_twap_orders_fit_into_the_step_so_no_decision_is_lost(tmp_path):
    # four orders of 10 minutes one after another took 36 to 40 minutes: 6 of 12 decisions were never made, without a word
    params = {**loop.live_executor_params("live"), "mode": "twap"}
    _, recs, _, _ = play(tmp_path, FakeBroker(), deps(), executor_params=params)
    assert [hhmm(r) for r in kind(recs, "step")] == [t.strftime("%H:%M") for t in loop.scheduled_times(DAY)]


def test_lt12_a_missed_run_time_is_logged_printed_and_shown(tmp_path):
    def slow(b, stock, side, shares, params):                               # one order takes 20 minutes
        params["sleep_fn"](1200)
        return {"stock": stock, "side": side, "status": "unfilled", "filled": 0, "error": None}
    _, recs, out, _ = play(tmp_path, FakeBroker(), deps(exe=slow), start="14:29:50")
    missed = [pd.Timestamp(r["slot"]).strftime("%H:%M") for r in kind(recs, "skipped")]
    done = [hhmm(r) for r in kind(recs, "step")]
    assert missed and sorted(set(missed) | set(done)) == ["14:30", "15:00", "15:30"]
    assert sum("decision was skipped" in line for line in out) == len(missed)
    assert any("skipped" in text for _, text in page(tmp_path, "15:59")[0]["alerts"])


def test_lt30_an_interval_that_is_too_short_is_refused(tmp_path):
    def cli(minutes):
        return loop.main(["--broker", "fake", "--paper", "--interval-min", minutes, "--log-dir", str(tmp_path)], deps=deps(),
                         now_fn=lambda: at("16:30"), sleep_fn=lambda s: None)
    assert cli("4") == loop.EXIT_REFUSED                                    # first, because 0 never came back before
    assert cli("0") == loop.EXIT_REFUSED
    with pytest.raises(ValueError):
        loop.scheduled_times(DAY, 0)


# ---------------------------------------------------------------------------------------------
# LT-13, LT-21, LT-28  loss limit, small account, old lists
# ---------------------------------------------------------------------------------------------
def test_lt13_money_that_comes_in_cannot_hide_a_loss(tmp_path):
    # MGM and WYNN fall 20% (a loss of $39,600, limit $10,000) and the owner sells $50,000 of another stock
    broker = FakeBroker(positions=BOOK)

    def market(t):
        if t < at("10:15"):
            return quotes()
        broker._cash = 1_050_000.0
        return quotes(MGM=(32.00, 32.02), WYNN=(80.00, 80.04))
    rec, lp, clock = one_step(tmp_path, broker, deps(step=lambda state, inputs, params: (state, [], {})), market=market)
    clock.sleep(1800)
    # a restart in between goes on with the same P&L
    again = loop.LiveLoop(broker, lp.cfg, lp.deps, lp.log, now_fn=clock.now, sleep_fn=clock.sleep)
    rec = again.step(clock.now())
    assert rec["pnl"] > 0 and rec["halted"] == "daily_loss_limit"
    assert rec["book_pnl"] == pytest.approx(-2477 * 8.00 - 990 * 20.005)


def test_lt21_a_book_far_too_big_for_the_account_is_refused(tmp_path):
    small = FakeBroker(cash=50_000.0)                                       # the default sizes want about $390,000
    code, _, out, _ = play(tmp_path / "a", small, deps())
    assert code == loop.EXIT_REFUSED and small.calls == [] and any("--gross-cap" in line for line in out)
    # a thin hour ($150,000 per stock limits this step's targets to $195,000) must not let the first part of that book through
    thin = FakeBroker(cash=50_000.0)
    assert play(tmp_path / "b", thin, deps(vol=150_000.0))[0] == loop.EXIT_REFUSED and thin.calls == []
    # twice the equity: traded, with a warning; a cap that fits: no word
    middle = FakeBroker(cash=200_000.0)
    rec, _, _ = one_step(tmp_path / "c", middle, deps())
    assert len(middle.positions()) == 4 and "larger than the account's buying power / equity ($200000)" in alerts(rec, "warn")
    rec, _, _ = one_step(tmp_path / "d", FakeBroker(cash=50_000.0), deps(), params={"gross_cap_usd": 40_000.0})
    assert rec["halted"] is None and alerts(rec) == ""


def test_lt28_old_signals_and_an_old_take_over_list_are_said_aloud(tmp_path):
    d = deps(ev=events(info="2026-08-03 21:00"))                            # about 44 sessions before the day
    d.kill_list_date = lambda: "2026-09-01"
    rec, _, _ = one_step(tmp_path / "old", FakeBroker(), d)
    assert "newest signal is from 2026-08-03" in alerts(rec) and "take-over list" in alerts(rec) and rec["errors"] == []
    shown = " ".join(text for _, text in page(tmp_path / "old", "10:05")[0]["alerts"])
    assert "newest signal" in shown and "take-over list" in shown
    # an empty table (a wrong file, a renamed variant) sells the whole book: not without a word
    assert "has no signal up to now" in alerts(one_step(tmp_path / "none", FakeBroker(positions=BOOK), deps(ev=events().iloc[:0]))[0])
    fresh = deps()
    fresh.kill_list_date = lambda: "2026-10-03"
    assert alerts(one_step(tmp_path / "new", FakeBroker(), fresh)[0]) == ""


def test_lt28_the_paper_script_says_how_old_the_take_over_list_is(tmp_path, monkeypatch, capsys):
    assert paper_script(tmp_path, Webull(), monkeypatch, lambda s, ts: False) == 0
    assert "last reviewed on 2026-10-03. A newer bid must be added by hand" in capsys.readouterr().out
    assert webull_paper.load_deps()[0].kill_list_date == kill_switch.ACCESSED


# ---------------------------------------------------------------------------------------------
# LT-14, LT-16, LT-24, LT-25, LT-26  whose orders, lost orders, slow cancels, two loops
# ---------------------------------------------------------------------------------------------
def test_lt14_the_owners_orders_in_other_stocks_are_left_alone(tmp_path):
    broker = FakeBroker(quotes={**quotes(), "AAPL": {"bid": 250.0, "ask": 250.1}}, now=at("09:50"))
    owner = [broker.place_limit("AAPL", "SELL", 500, 275.0, "owner"), broker.place_limit("AAPL", "BUY", 100, 230.0, "owner")]
    ours = broker.place_limit("MGM", "BUY", 10, 30.0, "left by a crash")
    code, _, _, _ = play(tmp_path, broker, deps())
    assert code == 0 and [o["order_id"] for o in broker.open_orders()] == owner and ("cancel", ours) in broker.calls
    # also when the loop stops at once
    broker._cash -= 100_000.0
    code, _, _, _ = play(tmp_path / "halt", broker, deps(), capital=1.0)
    assert [o["order_id"] for o in broker.open_orders()] == owner


def test_lt16_an_order_whose_reply_got_lost_is_cancelled_and_in_the_log(tmp_path):
    sdk = Webull(fills=False)
    sdk.lose_reply = True
    clock = Clock(at("15:29:50"))
    b = sdk.broker(tmp_path, clock)
    out = []
    code = loop.run_day(config(tmp_path), b, deps(), clock.now, clock.sleep, say=out.append)      # the last run of the day
    recs = log_of(tmp_path)
    assert len(sdk.orders) >= 2 and sdk.working() == []
    assert {r["order_id"] for r in kind(recs, "order")} == set(sdk.orders)
    assert code == loop.EXIT_ERROR and "last_step_failed" in out[-1]


def test_lt16_the_executor_itself_cancels_the_order_whose_reply_got_lost(tmp_path):
    sdk, clock = Webull(fills=False), Clock(at("10:00"))
    sdk.lose_reply = True
    res = executor.execute(sdk.broker(tmp_path, clock), "MGM", "BUY", 10, {"now_fn": clock.now, "sleep_fn": clock.sleep})
    assert res["status"] == "error" and "Read timed out" in res["error"] and len(sdk.orders) == 1 and sdk.working() == []


def test_lt16_the_error_names_the_order_only_if_it_may_exist(tmp_path):
    sdk = Webull(fills=False)
    b = sdk.broker(tmp_path)
    sdk.lose_reply = True
    with pytest.raises(BrokerError) as lost:
        b.place_limit("MGM", "BUY", 1, 40.02, "x")
    assert [getattr(lost.value, "order_id", None)] == list(sdk.orders)
    sdk.refuse = True
    with pytest.raises(BrokerError, match="417") as no:
        b.place_limit("MGM", "BUY", 1, 40.02, "x")
    assert no.value.order_id is None


def test_lt16_an_order_left_by_the_last_step_is_swept(tmp_path):
    def leaves_it_working(b, stock, side, shares, params=None):
        b.place_limit(stock, side, shares, 1.0 if side == "BUY" else 999.0, "rest")
        return {"stock": stock, "side": side, "status": "unfilled", "filled": 0, "error": None}
    broker = FakeBroker()
    code, recs, _, _ = play(tmp_path, broker, deps(exe=leaves_it_working), start="15:29:50")
    assert code == 0 and broker.open_orders() == [] and kind(recs, "sweep")[0]["cancelled"] == len(kind(recs, "order"))


class SlowCancel(FakeBroker):
    """A cancel is only a request: the order stays in the market for `delay` more seconds and can still fill."""

    def __init__(self, delay, **kw):
        self.delay, self.ends = pd.Timedelta(seconds=delay), {}
        super().__init__(**kw)

    def cancel(self, order_id):
        self.calls.append(("cancel", order_id))
        if order_id not in self._orders:
            return False
        self.ends.setdefault(order_id, self.now + self.delay)
        return True

    def set_quotes(self, q, ts=None):
        for oid in [oid for oid, t in self.ends.items() if ts is not None and ts >= t]:
            self._orders.pop(oid, None)
            del self.ends[oid]
        super().set_quotes(q, ts)


def test_lt24_a_cancel_that_takes_three_seconds_is_not_an_error(tmp_path):
    # the MGM order never fills (its limit is too low), so each step has one order to cancel
    broker = SlowCancel(3)
    real = broker.place_limit

    def place(stock, side, shares, limit, tag):
        return real(stock, side, shares, 39.00 if stock == "MGM" else limit, tag)
    broker.place_limit = place
    code, recs, _, _ = play(tmp_path, broker, deps())
    assert code == 0 and len(kind(recs, "step")) == 12 and all(r["errors"] == [] for r in kind(recs, "step"))
    assert broker.open_orders() == []


def test_lt25_an_old_order_that_fills_after_its_cancel_is_not_bought_twice(tmp_path):
    # left by a crash: BUY 2,498 MGM. It fills 2 s after our cancel was accepted, i.e. after the loop used to read the positions
    broker = SlowCancel(8, quotes=quotes(MGM=(40.08, 40.10)), now=at("09:59"))
    broker.place_limit("MGM", "BUY", 2498, 40.02, "before the crash")
    want = deps(step=lambda state, inputs, params: (state, [{"stock": "MGM", "usd": 100_000.0 - state["current"]["MGM"]}], {}))
    one_step(tmp_path, broker, want, market=lambda t: quotes() if t >= at("10:00:02") else quotes(MGM=(40.08, 40.10)))
    assert 2490 <= broker.positions()["MGM"] <= 2500                        # $100,000 as planned, not $200,000


def test_lt26_a_second_loop_on_the_same_account_is_refused(tmp_path):
    broker, second = FakeBroker(), []

    def market(t):                                                          # at 10:05 the owner starts the program again
        if t >= at("10:05") and not second:
            out = []
            second.append(out)
            out.append(loop.run_day(config(tmp_path, once=True), broker, deps(), lambda: t, lambda s: None, say=out.append))
        return quotes()
    code, _, _, _ = play(tmp_path, broker, deps(), market=market)
    assert code == 0 and second[0][-1] == loop.EXIT_REFUSED and "another live loop" in second[0][0]
    assert play(tmp_path, broker, deps(), start="15:29:50")[0] == 0         # the first one has ended: free again


# ---------------------------------------------------------------------------------------------
# LT-17, LT-22, LT-23  the log and the fills
# ---------------------------------------------------------------------------------------------
def test_lt17_a_day_log_that_cannot_be_written_leaves_no_order_behind(tmp_path):
    broker, d = FakeBroker(), deps()
    clock = Clock(at("10:00"), broker, lambda t: quotes(RRR={"bid": 60.00, "ask": 60.04, "bid_size": 100}))
    log = loop.DayLog(tmp_path / (DAY + ".jsonl"))
    lp = loop.LiveLoop(broker, config(tmp_path), d, log, now_fn=clock.now, sleep_fn=clock.sleep)
    log.path.mkdir()                                                        # from now on nobody can open it as a file
    rec = lp.step(clock.now())
    assert rec["errors"] == [] and broker.open_orders() == []
    kinds = [json.loads(line)["kind"] for line in (tmp_path / (DAY + ".fallback.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert kinds.count("order") == len([c for c in broker.calls if c[0] == "place_limit"]) and kinds[-1] == "step"


def test_lt17_without_any_log_nothing_new_is_sent(tmp_path):
    broker = FakeBroker()
    clock = Clock(at("10:00"), broker)
    log = loop.DayLog(tmp_path / (DAY + ".jsonl"))
    lp = loop.LiveLoop(broker, config(tmp_path), deps(), log, now_fn=clock.now, sleep_fn=clock.sleep)
    log.path.mkdir()
    (tmp_path / (DAY + ".fallback.jsonl")).mkdir()
    rec = lp.step(clock.now())
    assert "day log cannot be written" in rec["errors"][0] and broker.calls == []


def test_lt17_a_line_cut_off_by_a_crash_does_not_swallow_the_next_one(tmp_path):
    log = loop.DayLog(tmp_path / "log.jsonl")
    log.path.write_text('{"kind": "step", "ts": "2026-', encoding="utf-8")
    log.write(kind="begin", ts=at("10:00"))
    log.write(kind="start", ts=at("10:00"))
    assert [r["kind"] for r in log.read()] == ["begin", "start"]


def test_lt22_fills_of_a_step_with_a_failed_order_are_logged_at_once_with_the_right_price(tmp_path):
    broker = Refuses([("SELL", "RRR")])
    up = {s: (round(b * 1.01, 2), round(a * 1.01, 2)) for s, (b, a) in BASE.items()}
    code, recs, _, _ = play(tmp_path, broker, deps(), start="14:59:50", market=lambda t: quotes() if t < at("15:20") else quotes(**up))
    first = [f for f in kind(recs, "fill") if pd.Timestamp(f["ts"]) < at("15:20")]
    assert len(first) >= 2 and all(f["ref_price"] == pytest.approx(MID[f["stock"]]) for f in first)       # was the 15:30 price
    assert recs.index(first[-1]) < recs.index(kind(recs, "step")[0])                                    # and only written at 15:30
    # the last run failed too: its fills and positions are in the log and the exit code says so
    truth = {s: float(broker.positions().get(s, 0)) for s in BASE}
    assert kind(recs, "snapshot")[-1]["positions"] == truth and len(kind(recs, "fill")) == len(broker.fills_since(None))
    assert code == loop.EXIT_ERROR


def test_lt22_a_fill_that_comes_later_is_compared_with_the_price_at_its_order(tmp_path):
    # without the executor an order keeps working: placed at 15:00, filled little by little, read at 15:30 after the prices rose 1%
    broker = FakeBroker()
    up = {s: (round(b * 1.01, 2), round(a * 1.01, 2)) for s, (b, a) in BASE.items() if s != "RRR"}
    slow = {"bid": 60.00, "ask": 60.04, "bid_size": 1}
    _, recs, _, _ = play(tmp_path, broker, deps(exe=None), start="14:59:50",
                         market=lambda t: quotes(RRR=slow) if t < at("15:20") else quotes(RRR=(60.60, 60.64), **up))
    rrr = [f for f in kind(recs, "fill") if f["stock"] == "RRR" and pd.Timestamp(f["ts"]) < at("15:20")]
    assert len(rrr) > 100 and {f["ref_price"] for f in rrr} == {MID["RRR"]}


@pytest.mark.parametrize("nth", [0, 2], ids=["the first order", "the third order"])
def test_lt23_one_unreadable_order_detail_does_not_fail_the_other_orders(nth, tmp_path):
    sdk, clock = Webull(), Clock(at("09:59:50"))
    b = sdk.broker(tmp_path, clock)
    place = sdk.trade.order_v3.place_order

    def one_is_unreadable(acct, orders):
        if len(sdk.orders) == nth:
            sdk.unreadable.add(orders[0]["client_order_id"])
        return place(acct, orders)
    sdk.trade.order_v3.place_order = one_is_unreadable
    code = loop.run_day(config(tmp_path), b, deps(), clock.now, clock.sleep, say=lambda line: None)
    recs = log_of(tmp_path)
    bad = [r["errors"] for r in kind(recs, "step") if r["errors"]]
    assert code == 0 and len(kind(recs, "step")) == 12 and len(bad) == 1 and "1 of 4 order(s) failed" in bad[0][0]
    assert len({f["order_id"] for f in kind(recs, "fill")}) == len(sdk.orders) - 1 and in_balance(sdk.pos)


def test_lt23_a_quote_error_after_a_complete_fill_is_not_an_error_of_the_order():
    broker = FakeBroker()
    clock = Clock(at("10:00"), broker)
    real = broker.place_limit

    def place(*a):
        broker.fail_next("quotes", 5)                                       # the next quotes are only for the report
        return real(*a)
    broker.place_limit = place
    res = executor.execute(broker, "MGM", "BUY", 100, {"now_fn": clock.now, "sleep_fn": clock.sleep})
    assert (res["status"], res["filled"], res["error"]) == ("filled", 100, None)


# ---------------------------------------------------------------------------------------------
# LT-18, LT-19  the price of an order
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("later, status", [((40.00, 42.00), "no_quote"), ((41.98, 42.00), "cancelled_drift")],
                         ids=["only the ask jumps", "bid and ask jump"])
def test_lt18_the_executor_does_not_pay_a_price_that_ran_away_since_the_decision(later, status, tmp_path):
    broker = FakeBroker()

    def market(t):                                                          # the jump comes while the first order (RRR) is waiting
        return quotes(RRR={"bid": 60.00, "ask": 60.04, "bid_size": 100}, MGM=(40.00, 40.02) if t < at("10:00:20") else later)
    plan = [{"stock": "RRR", "usd": -100_000.0}, {"stock": "MGM", "usd": 97_000.0}]
    rec, _, _ = one_step(tmp_path, broker, deps(step=lambda state, inputs, params: (state, plan, {})), market=market)
    assert "MGM" not in broker.positions()                                  # it bought 2,423 at 42.00, 495 bp above its own limit
    assert [r["status"] for r in rec["exec"] if r["stock"] == "MGM"] == [status] and any("MGM" in n for n in rec["notes"])


def test_lt19_a_half_cent_touch_gives_a_limit_that_can_trade(tmp_path):
    sdk = Webull(fills=False)
    b = sdk.broker(tmp_path)
    b.place_limit("MGM", "BUY", 1, 40.025, "x")
    b.place_limit("WYNN", "SELL", 1, 100.015, "x")
    b.place_limit("RRR", "BUY", 1, 60.04, "x")                              # whole cents stay as they are
    assert [o["limit_price"] for o in sdk.orders.values()] == ["40.03", "100.01", "60.04"]


# ---------------------------------------------------------------------------------------------
# LT-29  the dashboard's only "is the loop alive" sign
# ---------------------------------------------------------------------------------------------
def test_lt29_a_healthy_loop_does_not_raise_the_is_it_running_alarm(tmp_path):
    one_step(tmp_path, FakeBroker(), deps())                                # the decision of 10:00; the next one is due at 10:30
    for when, alarm in [("10:15", False), ("10:29", False), ("10:41", True)]:
        assert any("is the loop running" in text for _, text in page(tmp_path, when)[0]["alerts"]) is alarm, when


# ---------------------------------------------------------------------------------------------
# LT-32  the one-share order test
# ---------------------------------------------------------------------------------------------
def test_lt32_the_order_test_cancels_an_order_whose_reply_got_lost(monkeypatch):
    monkeypatch.setattr(ws, "CANCEL_RETRY_S", 0)
    sdk, lines = Webull(fills=False), []
    sdk.lose_reply = True
    assert ws.run_test_order(sdk.trade, sdk.data, None, SimpleNamespace(add=lines.append)) == 1
    assert len(sdk.orders) == 1 and sdk.working() == [] and sdk.cancelled == list(sdk.orders)
    assert any("MAY be open" in line for line in lines) and not any("no order is open" in line for line in lines)
    # a clear refusal: there is nothing to cancel
    sdk, lines = Webull(), []
    sdk.refuse = True
    assert ws.run_test_order(sdk.trade, sdk.data, None, SimpleNamespace(add=lines.append)) == 1
    assert sdk.cancelled == [] and "no order is open" in lines[-1]
