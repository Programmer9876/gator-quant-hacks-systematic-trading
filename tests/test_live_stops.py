"""
The stop at 2 daily sigmas in the two programs that trade (src/live/stops.py): the live loop and the paper program must close what the
backtest closes, a restart must not forget it, and what is not known must never look like "no stop is hit".

The backtest runs with this stop since version 2, but both programs traded without it (findings ST-01, LT-07, V2-4 of the audit).
Everything here is invented data: no network, no account, no private file.
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bot import inventory, webull_paper
from src.lib import calendar as nyse
from src.live import dashboard, loop, stops
from src.live.broker import FakeBroker, utc
from src.mft import backtest
from tests.test_repair_live import BOOK, DAY, MID, Clock, alerts, at, config, deps, events, in_balance, kind, log_of, ny, one_step, play, quotes

STOCKS = list(loop.STOCKS)
DAYS = [str(d.date()) for d in nyse.trading_days(pd.Timestamp("2026-10-05"), pd.Timestamp("2026-10-16"))]
TIMES = ["%02d:%02d" % (h, m) for h in range(10, 16) for m in (0, 30)]
UP = {"MGM": 1, "WYNN": 1, "RRR": -1, "BYD": -1}


def quote_at(marks):
    """Two cents wide around these prices, so the middle is the price itself."""
    return {s: {"bid": round(p - 0.01, 2), "ask": round(p + 0.01, 2)} for s, p in marks.items()}


def moved(**pct):
    """The usual prices, some of them moved by so many percent."""
    return quote_at({s: round(MID[s] * (1 + pct.get(s, 0) / 100), 2) for s in STOCKS})


def with_vol(d, vol=0.02, table=None):
    d.daily_vol = vol if callable(vol) else lambda s, ts: vol
    d.dividends = (lambda: table) if table is not None else None
    return d


def saved(folder):
    (path,) = folder.glob("*.stops.json")
    return path


def hits(rec):
    return sorted(k for k, on in rec["stop_hit"].items() if on)


# ---------------------------------------------------------------------------------------------
# the same trades as the backtest
# ---------------------------------------------------------------------------------------------
def invented_market(seed):
    """Ten sessions of random prices with signals of three sources and one dividend: (backtest market, signals, dividend table, {time: prices})."""
    rng = np.random.default_rng(seed)
    n = len(DAYS) * len(TIMES)
    price = np.array([MID[s] for s in STOCKS]) * np.exp(np.cumsum(rng.normal(0, 0.005, (n, 4)), axis=0))
    ex_day = 6
    price[ex_day * len(TIMES):, 0] -= 1.50                                  # MGM goes ex: the price falls by the dividend
    price = np.round(price, 2)
    ts = [ny("%s %s" % (d, t)) for d in DAYS for t in TIMES]
    rows = []
    for source, days in {"A": [-1, 4], "weekly": [-1, 2, 7], "B_live": [1]}.items():
        for d in days:
            sign = rng.choice([-1, 1])
            when = ny((DAYS[d] if d >= 0 else "2026-10-02") + " 17:00").tz_convert("UTC")
            rows += [{"source": source, "event_id": "%s:%d" % (source, d), "info_ts": when, "stock": s, "direction": int(sign * UP[s]),
                      "strength": 1.0, "variant": "hedged"} for s in STOCKS]
    paid = np.zeros((len(DAYS), 4))
    paid[ex_day:, 0] = 1.50
    big = np.full((n, 4), 6e7)
    market = SimpleNamespace(
        n_steps=n, step_sess=np.repeat(np.arange(len(DAYS)), len(TIMES)), step_ts_list=ts, step_ns=np.array([utc(t).value for t in ts]),
        mark_before=price, vol_now=big, vol_avg=big, vol_day=big * 7, half_bps=np.ones((n, 4)), sigma_cost=np.full((n, 4), 0.012),
        sigma_stop=np.full((n, 4), 0.012), kill=np.zeros((n, 4), dtype=bool), fill_idx=np.arange(n * 4).reshape(n, 4), fill_px=price, paid=paid,
        stock_index={s: j for j, s in enumerate(STOCKS)})
    table = pd.DataFrame({"date": [pd.Timestamp(DAYS[ex_day])], "ticker": ["MGM"], "dividend": [1.50]})
    return market, pd.DataFrame(rows), table, {t: dict(zip(STOCKS, p)) for t, p in zip(ts, price)}


@pytest.mark.parametrize("restart", ["every day", "after every decision"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_loop_stops_and_trades_like_the_backtest(seed, restart, tmp_path, monkeypatch):
    market, ev, table, prices = invented_market(seed)
    want, real = [], backtest._stop_flags
    monkeypatch.setattr(backtest, "_stop_flags", lambda *a, **k: want.append(dict(real(*a, **k))) or want[-1])
    res = backtest.run(market, inventory.prepare_events(ev))
    monkeypatch.setattr(backtest, "_stop_flags", real)
    held = np.zeros((market.n_steps, 4))
    for _i, j, n, _px, _cost, k in res["fills"]:
        held[k:, j] += n
    assert len(want) == market.n_steps and any(any(w.values()) for w in want)           # stops are hit in this market

    broker, d = FakeBroker(cash=5_000_000.0), with_vol(deps(ev=ev), 0.012, table)
    lp, compared = None, 0
    for k, ts in enumerate(market.step_ts_list):
        clock = Clock(ts, broker, lambda t: quote_at(prices[ts]))
        if lp is None or restart == "after every decision" or k % len(TIMES) == 0:
            lp = loop.LiveLoop(broker, config(tmp_path, loss_pct=5.0), d, loop.DayLog(tmp_path / (ts.strftime("%Y-%m-%d") + ".jsonl")))
        lp.now_fn, lp.sleep_fn = clock.now, clock.sleep
        before = [broker.positions().get(s, 0) for s in STOCKS]
        rec = lp.step(ts)
        assert rec["errors"] == [] and rec["stop_hit"] == want[k], ts
        if not any(a * b < 0 for a, b in zip(before, held[k])):               # a flip: the loop closes first, the other side follows next time
            compared += 1
            assert [broker.positions().get(s, 0) for s in STOCKS] == pytest.approx(held[k], abs=3), ts  # whole shares, bought at the ask
    assert compared > 0.9 * market.n_steps


def test_a_slide_of_three_days_closes_the_stock_and_shrinks_the_other_side(tmp_path):
    # the auditors' example: MGM loses 2.5% a day against the signal while its daily volatility is 2%
    broker, d = FakeBroker(), with_vol(deps())
    held = []
    for day, pct in zip(("2026-10-05", "2026-10-06", "2026-10-07"), (0.0, -2.5, -5.0)):
        clock = Clock(ny(day + " 10:00"), broker, lambda t: moved(MGM=pct))
        lp = loop.LiveLoop(broker, config(tmp_path), d, loop.DayLog(tmp_path / (day + ".jsonl")), now_fn=clock.now, sleep_fn=clock.sleep)
        rec = lp.step(clock.now())
        held.append(broker.positions())
    assert held[1]["MGM"] > 1500 and "MGM" not in held[2]                     # was: still long after three days
    assert hits(rec) == [("A", "MGM")] and "Stop hit: MGM moved too far against the signal A" in alerts(rec, "warn")
    assert held[2]["WYNN"] > 700 and in_balance(held[2])
    assert abs(held[2]["RRR"]) < 0.7 * abs(held[1]["RRR"])


def test_the_rule_is_the_function_of_the_backtest(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "_stop_flags", lambda *a, **k: 1 / 0)
    broker = FakeBroker()
    rec, _, _ = one_step(tmp_path, broker, deps())
    assert "the 2-sigma stop cannot be checked: ZeroDivisionError" in rec["errors"][0] and broker.positions() == {}


def test_a_dividend_is_not_a_loss(tmp_path):
    table = pd.DataFrame({"date": [pd.Timestamp("2026-10-06")], "ticker": ["MGM"], "dividend": [2.00]})    # 5% of the price
    for name, div, want in (("with", table, []), ("without", table[:0], [("A", "MGM")])):
        broker, d = FakeBroker(), with_vol(deps(), table=div)
        for day, pct in (("2026-10-05", 0.0), ("2026-10-06", -5.0)):
            clock = Clock(ny(day + " 10:00"), broker, lambda t: moved(MGM=pct))
            rec = loop.LiveLoop(broker, config(tmp_path / name), d, loop.DayLog(tmp_path / name / (day + ".jsonl")), now_fn=clock.now,
                                sleep_fn=clock.sleep).step(clock.now())
        assert hits(rec) == want, name


# ---------------------------------------------------------------------------------------------
# the state on disk
# ---------------------------------------------------------------------------------------------
def slide(folder, d=None, **cfg):
    """10:00 to 11:00: the book is bought, then MGM falls 5% and is stopped. Returns (broker, deps)."""
    broker, d = FakeBroker(), d or with_vol(deps())
    market = lambda t: moved(MGM=0.0 if t < at("10:29") else -5.0)          # noqa: E731
    for when in ("10:00", "10:30", "11:00"):
        rec, _, _ = one_step(folder, broker, d, when, market, **cfg)
    assert rec["errors"] == [] and hits(rec) == [("A", "MGM")] and "MGM" not in broker.positions()
    return broker, d


def test_a_restart_remembers_the_stop_even_when_the_price_is_back(tmp_path):
    broker, d = slide(tmp_path)
    rec, _, _ = one_step(tmp_path, broker, d, "12:00")                        # another program run, MGM at its old price
    assert hits(rec) == [("A", "MGM")] and "MGM" not in broker.positions()
    new = pd.concat([events(), events(info="2026-10-05 16:05").assign(event_id="A:2")])
    rec, _, _ = one_step(tmp_path, broker, with_vol(deps(ev=new)), "12:30")   # a newer signal ends it
    assert hits(rec) == [] and broker.positions()["MGM"] > 2000


@pytest.mark.parametrize("damage", ["deleted", "half a file", "another account", "from the future", "no price"])
def test_a_lost_file_is_rebuilt_from_the_day_logs(damage, tmp_path):
    broker, d = slide(tmp_path)
    path = saved(tmp_path)
    doc, whole = json.loads(path.read_text()), path.read_text()
    path.unlink()
    if damage != "deleted":
        doc["account"] = "somebody else" if damage == "another account" else doc["account"]
        doc["ts"] = "2027-01-04T15:00:00+00:00" if damage == "from the future" else doc["ts"]
        doc["stops"]["A|MGM"]["ref"] = "n/a" if damage == "no price" else doc["stops"]["A|MGM"]["ref"]
        path.write_text(whole[:len(whole) // 2] if damage == "half a file" else json.dumps(doc))
    rec, _, _ = one_step(tmp_path, broker, d, "12:00")
    assert "The saved state of the 2-sigma stop is lost" in alerts(rec, "crit") and "Nothing is added" not in alerts(rec)
    assert hits(rec) == [("A", "MGM")] and "MGM" not in broker.positions()
    assert json.loads(path.read_text())["stops"] == json.loads(whole)["stops"]


def test_without_file_and_logs_the_loop_only_reduces(tmp_path):
    broker = FakeBroker(positions={"MGM": 1000, "WYNN": 1500, "RRR": -1000, "BYD": -1200})      # WYNN is too big, the others too small
    before = broker.positions()
    rec, _, _ = one_step(tmp_path, broker, with_vol(deps()))
    text = alerts(rec, "crit")
    assert "is lost: there is no file" in text and all("Nothing is added to %s: the start price" % s in text for s in STOCKS)
    assert 0 < broker.positions()["WYNN"] < 1500 and all(abs(broker.positions()[s]) <= abs(before[s]) for s in STOCKS)
    assert rec["stop_hit"] == {("A", s): None for s in STOCKS}                # not "no": nobody knows
    new = pd.concat([events(), events(info="2026-10-05 14:05").assign(event_id="A:2")])
    rec, _, _ = one_step(tmp_path, broker, with_vol(deps(ev=new)), "10:30")   # the next signal gives a new start price
    assert "Nothing is added" not in alerts(rec) and broker.positions()["MGM"] > 2000


def test_a_day_log_that_cannot_be_read_tells_nothing(tmp_path):
    (tmp_path / "2026-10-02.jsonl").mkdir()
    flat, book = FakeBroker(), FakeBroker(positions=BOOK)
    rec, _, _ = one_step(tmp_path, flat, with_vol(deps()))                    # flat: like the first day of a backtest
    assert rec["errors"] == [] and flat.positions()["MGM"] > 2000
    saved(tmp_path).unlink()
    (tmp_path / (DAY + ".jsonl")).unlink()
    rec, _, _ = one_step(tmp_path, book, with_vol(deps()))
    assert "Nothing is added to MGM" in alerts(rec, "crit")


def test_a_look_at_night_gives_no_start_price(tmp_path):
    broker = FakeBroker()
    one_step(tmp_path, broker, with_vol(deps()), "20:00", lambda t: moved(MGM=9.0))
    assert not list(tmp_path.glob("*.stops.json"))
    one_step(tmp_path, broker, with_vol(deps()), "10:00")
    assert json.loads(saved(tmp_path).read_text())["stops"]["A|MGM"]["ref"] == MID["MGM"]


def test_a_state_that_cannot_be_saved_stops_all_buying(tmp_path, monkeypatch):
    broker = FakeBroker()
    monkeypatch.setattr(stops.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError("opened in another program")))
    rec, _, _ = one_step(tmp_path, broker, with_vol(deps()))
    assert broker.positions() == {} and "the state of its stop cannot be saved" in alerts(rec, "crit")


# ---------------------------------------------------------------------------------------------
# missing numbers, the switch, the dashboard
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("vol", [math.nan, None, 0.0, -0.02])
def test_without_a_volatility_nothing_is_added_and_a_hit_stays(vol, tmp_path):
    broker, d = slide(tmp_path)
    gone = with_vol(deps(), lambda s, ts: vol if s in ("MGM", "RRR") else 0.02)
    before = broker.positions()
    rec, _, _ = one_step(tmp_path, broker, gone, "12:00")
    assert rec["stop_hit"][("A", "MGM")] is True and rec["stop_hit"][("A", "RRR")] is None and rec["stop_hit"][("A", "WYNN")] is False
    assert "Nothing is added to RRR: its daily volatility is missing" in alerts(rec, "crit") and "to MGM" not in alerts(rec, "crit")
    assert "MGM" not in broker.positions() and abs(broker.positions()["RRR"]) <= abs(before["RRR"])


def test_the_switch_turns_it_off_and_says_so(tmp_path, capsys):
    for name, cfg in (("on", {}), ("off", {"use_stops": False})):
        broker = FakeBroker()
        code, recs, out, _ = play(tmp_path / name, broker, with_vol(deps()), start="14:59:50", market=lambda t: moved(MGM=0.0 if t < at("15:20") else -5.0), **cfg)
        assert code == 0 and ("stop at 2 sigma ON" if name == "on" else "stop at 2 sigma OFF (--no-stops)") in out[0]
        assert kind(recs, "begin")[0]["use_stops"] is (name == "on")
        assert ("MGM" in broker.positions()) is (name == "off")
        dashboard.build(tmp_path / name, tmp_path / name / "d.html", None, now=at("15:35"), kill_lookup=None)
        html = (tmp_path / name / "d.html").read_text(encoding="utf-8")
        assert ("HIT: A/MGM" in html) is (name == "on") and ("not reported" in html) is (name == "off")
    capsys.readouterr()
    for argv, text in ([], "stop at 2 sigma ON"), (["--no-stops"], "stop at 2 sigma OFF (--no-stops)"):
        loop.main(["--once", "--broker", "fake", "--log-dir", str(tmp_path / "cli"), *argv], broker=FakeBroker(), deps=deps(),
                  now_fn=lambda: at("11:00"), sleep_fn=lambda s: None)
        assert text in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# the paper program: one decision per run
# ---------------------------------------------------------------------------------------------
class Account:
    """A pretend Webull paper account; every order fills at its limit."""

    def __init__(self, folder):
        self.folder, self.held, self.quotes, self.sent = folder, {}, moved(), []
        folder.mkdir(exist_ok=True)
        (folder / "t.env").write_text("WEBULL_ACCOUNT_TYPE=paper\nWEBULL_APP_KEY=key12345\nWEBULL_APP_SECRET=secret12345\n", encoding="utf-8")
        events().to_parquet(folder / "events.parquet")

    def place(self, _account, orders):
        o = orders[0]
        self.sent.append((o["side"], o["symbol"]))
        self.held[o["symbol"]] = self.held.get(o["symbol"], 0) + int(o["quantity"]) * (1 if o["side"] == "BUY" else -1)
        return self.reply({"order_id": "1"})

    @staticmethod
    def reply(data):
        return SimpleNamespace(status_code=200, text="", json=lambda: data)

    def run(self, monkeypatch, *argv, when="11:00", vol=0.02):
        r = self.reply
        account = SimpleNamespace(get_account_list=lambda: r([{"account_id": "ACC1-7K3PAPER9XQ2", "account_type": "MARGIN"}]),
                                  get_account_balance=lambda a: r({"total_cash_balance": "1000000", "total_net_liquidation_value": "1000000"}),
                                  get_account_position=lambda a: r([{"symbol": s, "quantity": str(n)} for s, n in self.held.items() if n]))
        orders = SimpleNamespace(get_order_open=lambda a: r({"orders": []}), place_order=self.place)
        shot = SimpleNamespace(get_snapshot=lambda syms, cat: r([{"symbol": s, "bid": str(self.quotes[s]["bid"]), "ask": str(self.quotes[s]["ask"]),
                                                                  "price": str(MID[s])} for s in syms]))
        monkeypatch.setattr(webull_paper.ws, "connect", lambda *a, **k: (SimpleNamespace(account_v2=account, order_v3=orders),
                                                                         SimpleNamespace(market_data=shot)))
        monkeypatch.setattr(webull_paper, "PAUSE_S", 0)
        monkeypatch.setattr(webull_paper, "AFTER_SEND_WAIT_S", 0)
        parts = SimpleNamespace(inventory=inventory, hour_volume=lambda s, ts: 6e7, kill_active=lambda s, ts: False, daily_vol=lambda s, ts: vol)
        self.sent = []
        code = webull_paper.main(list(argv), env_path=self.folder / "t.env", sdk_loader=lambda: (SimpleNamespace(version="pretend"), None),
                                 deps_loader=lambda: (parts, []), events_path=self.folder / "events.parquet", results_dir=self.folder,
                                 out_dir=self.folder, now=at(when))
        return code


def test_the_paper_program_closes_a_stopped_stock_and_remembers_it(tmp_path, monkeypatch, capsys):
    acc = Account(tmp_path / "a")
    assert acc.run(monkeypatch, "--send", when="10:00") == 0 and acc.held["MGM"] > 2000
    acc.quotes = moved(MGM=-5.0)
    assert acc.run(monkeypatch, "--send", when="10:30") == 0
    assert acc.held["MGM"] == 0 and ("SELL", "MGM") in acc.sent                 # was: kept
    assert "STOP HIT: MGM moved too far against the signal A" in capsys.readouterr().out
    acc.quotes = moved()
    assert acc.run(monkeypatch, "--send", when="11:00") == 0 and acc.held["MGM"] == 0
    assert acc.run(monkeypatch, "--send", "--no-stops", when="11:30") == 0 and acc.held["MGM"] > 2000


def test_a_dry_run_of_the_paper_program_reads_the_stops_and_writes_nothing(tmp_path, monkeypatch, capsys):
    acc = Account(tmp_path / "a")
    assert acc.run(monkeypatch, when="10:00") == 0 and not list(acc.folder.glob("*.stops.json"))
    assert acc.run(monkeypatch, "--send", when="10:30") == 0
    before = saved(acc.folder).read_bytes()
    assert b"ACC1" not in before and "ACC1" not in saved(acc.folder).name       # the account number stays out of files
    acc.quotes = moved(MGM=-5.0)
    capsys.readouterr()
    assert acc.run(monkeypatch, when="11:00") == 0
    assert "STOP HIT: MGM" in capsys.readouterr().out and saved(acc.folder).read_bytes() == before and acc.sent == []


@pytest.mark.parametrize("trouble", ["file lost", "no volatility"])
def test_the_paper_program_adds_nothing_while_a_stop_is_unknown(trouble, tmp_path, monkeypatch, capsys):
    acc = Account(tmp_path / "a")
    assert acc.run(monkeypatch, "--send", when="10:00") == 0
    acc.held.update(WYNN=acc.held["WYNN"] + 700, MGM=acc.held["MGM"] - 700)     # one too big, one too small
    if trouble == "file lost":
        saved(acc.folder).unlink()
    assert acc.run(monkeypatch, "--send", when="10:30", vol=0.02 if trouble == "file lost" else math.nan) == 0
    assert set(acc.sent) == {("SELL", "WYNN"), ("BUY", "RRR"), ("BUY", "BYD")}      # the fading signal shrinks the shorts a little; no MGM
    out = capsys.readouterr().out
    assert "skipped: a stop cannot be checked" in out and ("are lost: there is no file" in out) is (trouble == "file lost")


def test_a_kill_file_that_cannot_be_read_is_not_no_stop(tmp_path, monkeypatch, capsys):
    # task 7: an unreadable kill list stops the paper program before any order, with the stop code in place
    acc = Account(tmp_path / "a")

    def broken(*a):
        raise ValueError("kill list, line 3: unknown stock 'MMG'")
    monkeypatch.setattr(webull_paper, "plan", lambda *a, **k: broken())
    assert acc.run(monkeypatch, "--send", when="10:00") == 1 and acc.sent == []
    assert "PLANNING FAILED: ValueError: kill list" in capsys.readouterr().out
