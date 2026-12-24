"""
Regression tests for the repairs of the strategy audit in src/bot (strategy, paper_broker, run_bot, replay_report, demo,
inventory) and in the C++ twin cpp/ml_trainer/src/cmd_inventory.cpp. Synthetic prices only, nothing is sent anywhere.
Every test fails on the code before the repair, unless its name (or the comment at a parameter) calls it a guard.

  V2-1       gross cap and balance rule: constant wishes reach a fixed book (Python and C++), no endless swapping
  V2-2       the v2 replay charges the market impact like the backtest: volume of a day, one parent order per day
  V2-6       the v2 stop does not mistake an ex-dividend drop for a price move
  LT-31      session clock: 13:00 closes after the hand-written table (2026) come from the exchange calendar
  01         a new trade waits as a whole when the closing price of one leg is late; one that is already open is not sold
  02         a paper run dated before the last one is refused and changes nothing
  03, 13     a run that dies between the two ledger files, an evening with an empty closing price, and days without a trade
             are picked up exactly
  04         a trade refused by the risk limits stays out for good, exits go out on time
  07         a hole in the daily bars of an open trade: the replay skips the trade like the engine
  08         a loss on the first day counts in the drawdown (paper ledger, restart, replay report)
  09         the report does not say that netting always saves costs
  10         a 2025-26 replay also holds the trades that are still open on its last day
  11         stale data: a flip closes the old side and does not open the new one
  12         the demo prints the engine's drawdown in the dollars it traded
  14         the report explains a forced exit that fills at another opening price than the engine's
  check-cpp  --check-cpp ends with an error code when the C++ check did not run or found a difference
  launcher   the C++ program is found under both names; one that does not start here is reported, not raised
"""
from __future__ import annotations

import contextlib
import io
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bot import demo, inventory as inv, paper_broker, replay_report, run_bot, strategy
from src.bot.paper_broker import PaperBroker
from src.lib import calendar as cal
from src.lib import sleeves
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.ledger import RiskLimits
from src.lib.prices import PriceStore

ROOT = Path(__file__).resolve().parents[1]
NY = "America/New_York"
SYMS = ["MGM", "WYNN", "RRR", "BYD"]
LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
COSTS = CostModel(half_spread_bps={"MGM": 1.26, "WYNN": 1.59})      # impact and borrow switched on (the defaults)
NO_ACTIONS = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])
DAYS = cal.trading_days("2024-01-02", "2024-06-28")


# =================================================================================================
# helpers: six months of random prices for four stocks, trades written by hand
# =================================================================================================
@pytest.fixture(scope="module")
def daily():
    rng = np.random.default_rng(3)
    frames = []
    for sym, start in zip(SYMS, (40.0, 95.0, 50.0, 60.0)):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.015, len(DAYS))))
        open_ = close * np.exp(rng.normal(0, 0.005, len(DAYS)))
        frames.append(pd.DataFrame({"date": DAYS, "ticker": sym, "open": open_, "high": np.maximum(open_, close),
                                    "low": np.minimum(open_, close), "close": close, "adj_close": close,
                                    "volume": 2e6, "dollar_volume": 2e6 * close}))
    return pd.concat(frames, ignore_index=True)


def store(frame, minute=None):
    return PriceStore(daily=frame, minute=minute or {})


def upto(frame, day):
    """What the price file holds on the evening of `day`."""
    return frame[frame["date"] <= pd.Timestamp(day)]


def hole(frame, sym, day):
    return frame[~((frame["ticker"] == sym) & (frame["date"] == pd.Timestamp(day)))]


def session(day, shift=0):
    """The session `shift` trading days after (before) `day`, as text."""
    return DAYS[DAYS.get_loc(pd.Timestamp(day)) + shift].strftime("%Y-%m-%d")


def signal(entry, exit_, weight, sleeve="A", month="m1", rule="close_on"):
    """A trade as the sleeve builders make it: public at 17:00 the session before, entered at the open of `entry`,
    left at the close (open_on: the open) of `exit_`."""
    info = pd.Timestamp(f"{session(entry, -1)} 17:00", tz=NY)
    return Trade(sleeve, month, info, (rule, pd.Timestamp(exit_)), weight,
                 {"entry_session": pd.Timestamp(entry), "exit_session": pd.Timestamp(exit_)})


@pytest.fixture(scope="module", autouse=True)
def _fast_calendar():
    """The demo's cache of the exchange calendar: the same answers, a third of the time."""
    with demo._remembered_calendar():
        yield


def paper(trades):
    """paper(trades)(day, prices, folder, ...) = one real run_paper on that evening; the text it prints is in r["text"]."""
    def run(day, frame, folder, clock="17:00", actions=NO_ACTIONS, **kw):
        out = io.StringIO()
        with pytest.MonkeyPatch.context() as m, contextlib.redirect_stdout(out):
            m.setattr(strategy, "build_trades", lambda md, sleeve_params=None: list(trades))
            report = run_bot.run_paper(now=f"{day} {clock}", model_data=pd.DataFrame(), prices=store(frame), costs=COSTS,
                                       legs=LEGS, out_dir=folder, corporate_actions=actions, **kw)
        return {**report, "text": out.getvalue()}
    return run


@pytest.fixture
def replay(monkeypatch):
    """replay(trades, start, end, prices, folder, ...) = one real run_replay of hand-written trades."""
    def run(trades, start, end, prices, folder, costs=COSTS, **kw):
        monkeypatch.setattr(run_bot, "build_reference_trades", lambda md, sleeve_params=None: list(trades))
        return run_bot.run_replay(start, end, pd.DataFrame(), prices, costs, legs=LEGS, corporate_actions=NO_ACTIONS,
                                  out_dir=folder, **kw)
    return run


def held(folder):
    """{symbol: shares} from the fills file."""
    path = Path(folder) / "paper_ledger_fills.csv"
    if not path.exists():
        return {}
    shares = pd.read_csv(path).groupby("symbol")["shares"].sum()
    return {s: int(n) for s, n in shares.items() if n != 0}


def account(folder):
    return pd.read_csv(Path(folder) / "paper_ledger_account.csv")


def balance(shares, frame, day):
    """(gross, net) dollars of a book at the closes of `day`."""
    px = frame[frame["date"] == pd.Timestamp(day)].set_index("ticker")["close"]
    return sum(abs(n) * px[s] for s, n in shares.items()), sum(n * px[s] for s, n in shares.items())


# =================================================================================================
# V2-1 -- the gross cap and the balance rule must not fight each other
# =================================================================================================
WIDE = 1e15                       # volume so large that the participation cap never binds


def _walk(net, current, limits, params, volume=WIDE, steps=60):
    """`steps` decisions with the SAME wishes. Returns the book after every step (the first entry is the start)."""
    books = [dict(current)]
    for _ in range(steps):
        target = inv.allocate(net, books[-1], limits, params)
        orders = {o["stock"]: o["usd"] for o in inv.orders(books[-1], target, dict.fromkeys(net, volume), params)}
        books.append({s: books[-1][s] + orders.get(s, 0.0) for s in net})
    return books


def _sides(book):
    return sum(v for v in book.values() if v > 0), sum(-v for v in book.values() if v < 0)


def _random_case(rng):
    """Wishes of 0.5 to 2.5 times the cap (it binds in most cases), any start, now and then a flipped or a dropped stock."""
    cap, way = 800_000.0, rng.choice([1, -1])
    net = {s: way * (1 if s in ("MGM", "WYNN") else -1) * rng.uniform(0.1, 1.0) for s in SYMS}
    size = rng.uniform(0.5, 2.5) * cap / sum(abs(v) for v in net.values())
    net = {s: v * size for s, v in net.items()}
    if rng.random() < 0.2:
        net[rng.choice(SYMS)] *= rng.choice([0.0, -1.0])
    limits = {s: rng.uniform(0.2, 1.0) * cap for s in SYMS}
    start = {s: rng.choice([0.0, 0.0, 1.0, 1.0, -1.0]) * v * rng.uniform(0.0, 0.6) for s, v in net.items()}
    return net, start, limits, {"gross_cap_usd": cap, "part_cap": 0.05, "neutral_tol": 0.05}


def test_v2_1_the_case_of_the_audit_trades_once_and_then_stops():
    """Four equal wishes of 300,000 dollars under a cap of 800,000. Before the repair MGM and WYNN swapped 60,000 dollars at
    every single step, for ever."""
    net = {"MGM": 3e5, "WYNN": 3e5, "RRR": -3e5, "BYD": -3e5}
    p = {"gross_cap_usd": 8e5, "part_cap": 0.05, "neutral_tol": 0.05}
    for wish in (net, {s: -v for s, v in net.items()}):                         # both signs
        books = _walk(wish, dict.fromkeys(SYMS, 0.0), dict.fromkeys(SYMS, 1e6), p, steps=20)
        assert books[2] == books[3] == books[20]
        long_, short_ = _sides(books[-1])
        assert abs(long_ - short_) <= 0.05 * (long_ + short_) and 4e5 < long_ + short_ <= 8e5


@pytest.mark.parametrize("volume", [WIDE, 2e6])                                 # 2e6: at most 100,000 dollars per step and stock
def test_v2_1_constant_wishes_reach_a_fixed_book(volume):
    """400 random cases: from some step on not a dollar is traded any more. (Before the repair about half never stopped.)"""
    rng = random.Random(11)
    for case in range(400):
        net, start, limits, p = _random_case(rng)
        books = _walk(net, start, limits, p, volume, steps=60)
        moved = max(abs(a[s] - b[s]) for a, b in zip(books[40:], books[41:]) for s in SYMS)
        assert moved <= 1e-6, (case, net, start, limits, books[-2:])


def test_v2_1_guard_the_other_rules_still_hold_at_every_step():
    """The cap, the balance, the liquidity limit, the sign and the exits, on the way to the fixed book."""
    rng = random.Random(12)
    for case in range(400):
        net, start, limits, p = _random_case(rng)
        books = _walk(net, start, limits, p, steps=6)
        for before, after in zip(books, books[1:]):                             # without a participation cap: book = target
            long_, short_ = _sides(after)
            wish = {s: max(-limits[s], min(limits[s], v)) for s, v in net.items()}
            kept = sum(min(abs(before[s]), abs(wish[s])) for s in SYMS if before[s] * wish[s] > 0)
            assert long_ + short_ <= max(p["gross_cap_usd"], kept) + 1e-6, case
            assert abs(long_ - short_) <= p["neutral_tol"] * (long_ + short_) + 1e-6, case
            for s in SYMS:
                assert after[s] * wish[s] >= 0 and abs(after[s]) <= abs(wish[s]) + 1e-6, case
                if wish[s] == 0:
                    assert after[s] == 0.0                                      # an exit is never held up


def test_v2_1_guard_the_old_rule_is_unchanged_while_the_cap_does_not_bind():
    """Every increase fits: the whole larger side is multiplied by smaller / larger, as before."""
    rng = random.Random(13)
    for _ in range(300):
        net, start, limits, p = _random_case(rng)
        p["gross_cap_usd"] = 1e15
        wish = {s: max(-limits[s], min(limits[s], v)) for s, v in net.items()}
        long_, short_ = _sides(wish)
        if abs(long_ - short_) > p["neutral_tol"] * (long_ + short_):
            up, down = min(1.0, short_ / long_) if long_ else 1.0, min(1.0, long_ / short_) if short_ else 1.0
            wish = {s: v * (up if v > 0 else down) for s, v in wish.items()}
        assert inv.allocate(net, start, limits, p) == pytest.approx(wish, abs=1e-6)


INVENTORY_MAIN = """#include <iostream>
#include "cli_utils.hpp"
#include "cmd_inventory.hpp"
int main(int argc, char** argv) {
    try { return cmd_inventory(parse_flags(argc, argv, 2)); }
    catch (const std::exception& e) { std::cerr << e.what(); return 1; }
}
"""


@pytest.mark.skipif(not shutil.which("g++"), reason="no C++ compiler")
def test_v2_1_the_cpp_twin_gives_the_same_books_to_the_last_bit(tmp_path):
    """The C++ step, compiled here from this checkout: the same 1,600 random steps as Python, every number equal, and for the
    steps of a finished walk no order at all."""
    src = ROOT / "cpp" / "ml_trainer" / "src"
    (tmp_path / "main.cpp").write_text(INVENTORY_MAIN, encoding="utf-8")
    exe = tmp_path / "inventory_step.exe"
    build = subprocess.run(["g++", "-O0", "-std=c++17", "-ffp-contract=off", "-I", str(src), "-o", str(exe),
                            str(tmp_path / "main.cpp"), str(src / "cmd_inventory.cpp"), str(src / "cli_utils.cpp")],
                           capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr[-1500:]
    rng, rows, finished = random.Random(14), [], set()
    for case in range(200):
        net, start, limits, p = _random_case(rng)
        books = _walk(net, start, limits, p, steps=40)
        for k in (0, 1, 2, 3, 4, 5, 6, 39):
            target = inv.allocate(net, books[k], limits, p)
            orders = {o["stock"]: o["usd"] for o in inv.orders(books[k], target, dict.fromkeys(SYMS, 1e7), p)}
            rows += [(f"{case}.{k}", s, net[s], books[k][s], limits[s], 1e7, target[s], orders.get(s, 0.0)) for s in SYMS]
            finished |= {f"{case}.{k}"} if k == 39 else set()
    with open(tmp_path / "steps.csv", "w", newline="\n") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        f.writelines(",".join([r[0], r[1]] + [format(v, ".17g") for v in r[2:6]]) + "\n" for r in rows)
    (tmp_path / "params.csv").write_text("key,value\n" + "".join(f"{k},{v!r}\n" for k, v in p.items()), encoding="utf-8")
    run = subprocess.run([str(exe), "inventory", "--steps", str(tmp_path / "steps.csv"), "--params", str(tmp_path / "params.csv"),
                          "--out", str(tmp_path / "out.csv")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-500:]
    out = pd.read_csv(tmp_path / "out.csv", dtype={"step_id": str}, float_precision="round_trip")
    assert len(out) == len(rows) == 6400
    for r, got in zip(rows, out.itertuples()):
        assert (got.step_id, got.stock) == r[:2] and got.target_usd == r[6] and got.order_usd == r[7], (r, got)
        assert r[0] not in finished or abs(got.order_usd) <= 1e-6


# =================================================================================================
# 01 -- a trade is entered with all its legs or not at all
# =================================================================================================
@pytest.mark.parametrize("weight", [1.5, -1.5])
@pytest.mark.parametrize("late", SYMS)
def test_01_a_new_trade_waits_as_a_whole_while_the_price_of_one_leg_is_late(daily, tmp_path, late, weight):
    """The other three legs used to be filled at once: 1.5 million dollars long or short without the hedge."""
    run = paper([signal("2024-02-06", "2024-02-20", weight)])
    tonight = run("2024-02-06", hole(upto(daily, "2024-02-06"), late, "2024-02-06"), tmp_path)
    assert held(tmp_path) == {} and len(tonight["orders"]) == 0
    assert [line for line in tonight["deferred"] if f"on file for {late}, so the whole trade waits" in line]
    assert "the whole trade waits" in tonight["text"]
    run("2024-02-07", upto(daily, "2024-02-07"), tmp_path)                       # the bar has arrived
    book = held(tmp_path)
    gross, net = balance(book, daily, "2024-02-07")
    assert set(book) == set(SYMS) and gross > 2.5e6 and abs(net) < 0.1 * gross


def test_01_the_exit_of_an_older_trade_goes_out_whole_although_the_new_trade_waits(daily, tmp_path):
    change = "2024-02-20"
    run = paper([signal("2024-02-06", change, 1.0, "A", "old"), signal(change, "2024-03-05", -1.0, "C", "new")])
    run("2024-02-06", upto(daily, "2024-02-06"), tmp_path)
    old = held(tmp_path)
    assert set(old) == set(SYMS)
    run(change, hole(upto(daily, change), "RRR", change), tmp_path)
    assert held(tmp_path) == {}                                                  # all out, and not three legs of the new one
    run(session(change, 1), upto(daily, session(change, 1)), tmp_path)
    new = held(tmp_path)
    assert set(new) == set(SYMS) and all(new[s] * old[s] < 0 for s in SYMS)      # the opposite trade, all four legs


def test_01_a_waiting_trade_does_not_split_the_order_of_the_older_ones(daily, tmp_path):
    """+1 and -0.5 are open; the -0.5 leaves, so the book grows back to +1. The new trade waits for its RRR price, but this
    order must not leave RRR out."""
    change = "2024-02-20"
    old = [signal("2024-02-06", "2024-03-05", 1.0, "A", "x"), signal("2024-02-08", change, -0.5, "B", "y")]
    new = signal(change, "2024-03-12", 0.5, "C", "z")
    all_bars, late_bar = upto(daily, change), hole(upto(daily, change), "RRR", change)
    for name, trades, frame in (("alone", old, all_bars), ("waits", old + [new], late_bar)):
        for day in ("2024-02-06", "2024-02-08"):
            paper(trades)(day, upto(daily, day), tmp_path / name)
        paper(trades)(change, frame, tmp_path / name)
    assert held(tmp_path / "waits") == held(tmp_path / "alone") and set(held(tmp_path / "alone")) == set(SYMS)


@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_01_a_held_trade_is_not_sold_when_the_price_file_got_shorter(daily, tmp_path, weight):
    """A later file without the RRR rows since the entry looks like a late bar. The trade is in the book already: to leave it out
    would sell all four legs, RRR at a price from before the signal."""
    run = paper([signal("2024-02-06", "2024-02-20", weight)])
    run("2024-02-06", upto(daily, "2024-02-06"), tmp_path)
    before, files = held(tmp_path), {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert set(before) == set(SYMS)
    frame = upto(daily, "2024-02-08")
    with pytest.raises(run_bot.PaperRunRefused, match="RRR.*A m1"):
        run("2024-02-08", frame[~((frame["ticker"] == "RRR") & (frame["date"] >= "2024-02-06"))], tmp_path)
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == files
    tonight = run("2024-02-08", frame, tmp_path)                                 # the file is whole again
    assert held(tmp_path) == before and len(tonight["orders"]) == 0


def test_01_a_trade_can_wait_for_days_while_another_one_trades(daily, tmp_path):
    """The exit of the old trade is a fill after the first price of the new one, but the new one is not in the book."""
    change = "2024-02-20"
    run = paper([signal("2024-02-06", change, 1.0, "A", "old"), signal(change, "2024-03-05", -1.0, "C", "new")])
    run("2024-02-06", upto(daily, "2024-02-06"), tmp_path)
    for day in (change, session(change, 1), session(change, 2)):
        frame = upto(daily, day)
        tonight = run(day, frame[~((frame["ticker"] == "RRR") & (frame["date"] >= change))], tmp_path)
        assert held(tmp_path) == {} and "the whole trade waits" in tonight["text"]
    run(session(change, 3), upto(daily, session(change, 3)), tmp_path)
    assert set(held(tmp_path)) == set(SYMS)


def test_01_a_trade_whose_price_never_comes_is_reported_as_stale(daily, tmp_path):
    run = paper([signal("2024-02-06", "2024-03-05", 1.0)])
    gone = daily[~((daily["ticker"] == "RRR") & (daily["date"] >= pd.Timestamp("2024-02-06")))]
    for k in range(8):
        report = run(session("2024-02-06", k), upto(gone, session("2024-02-06", k)), tmp_path)
        assert held(tmp_path) == {}
    assert report["data_stale"] and "A m1: new entry blocked, data is stale" in report["risk_violations"]


# =================================================================================================
# 02 -- the paper ledger only moves forward
# =================================================================================================
def test_02_a_run_dated_before_the_last_one_is_refused_and_changes_nothing(daily, tmp_path):
    run = paper([signal("2024-02-06", "2024-02-20", 1.5)])
    run("2024-02-06", upto(daily, "2024-02-06"), tmp_path)
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert held(tmp_path)
    for day, clock in (("2024-02-05", "17:00"), ("2024-01-10", "12:00"), ("2024-02-06", "10:00"), ("2024-02-06", "16:59")):
        with pytest.raises(RuntimeError, match="nothing was changed"):
            run(day, upto(daily, "2024-02-06"), tmp_path, clock=clock)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == files, (day, clock)
    # guard: repeating the last run, later the same evening and the next day still work
    before = account(tmp_path).iloc[-1]
    for clock in ("17:00", "18:30"):
        assert len(run("2024-02-06", upto(daily, "2024-02-06"), tmp_path, clock=clock)["orders"]) == 0
    pd.testing.assert_series_equal(account(tmp_path).iloc[-1], before)
    run("2024-02-07", upto(daily, "2024-02-07"), tmp_path)
    assert account(tmp_path)["date"].tolist() == ["2024-02-06", "2024-02-07"]


def test_02_the_command_line_says_refused_and_returns_an_error_code(daily, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(strategy, "build_trades", lambda md, sleeve_params=None: [signal("2024-02-06", "2024-02-20", 1.5)])
    monkeypatch.setattr(run_bot, "PriceStore", lambda: store(daily))
    monkeypatch.setattr(run_bot, "load_model_data", pd.DataFrame)
    monkeypatch.setattr(run_bot, "default_costs", lambda: COSTS)
    monkeypatch.setattr(paper_broker, "load_corporate_actions", lambda *a: NO_ACTIONS)
    line = ["--mode", "paper", "--out-dir", str(tmp_path), "--now"]
    assert run_bot.main(line + ["2024-02-08 17:00"]) == 0
    capsys.readouterr()
    assert run_bot.main(line + ["2024-02-07 17:00"]) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert run_bot.main(line + ["2024-02-08 17:00"]) == 0


# =================================================================================================
# 03, 13 -- what a run finds on disk
# =================================================================================================
TWO_TRADES = [signal("2024-02-06", "2024-02-20", 1.0, "A", "m1"), signal("2024-02-13", "2024-03-05", 0.8, "C", "m2")]
DIVIDENDS = pd.DataFrame({"date": pd.to_datetime(["2024-02-13", "2024-02-20", "2024-02-21"]), "ticker": ["RRR", "MGM", "BYD"],
                          "dividend": [0.75, 0.4, 0.5], "split_ratio": 1.0})     # ex dates on the days that fail, and after


def _two_weeks(frame, folder, fails_on=None, before_day=None):
    """One evening run per session from 02-05 to 02-22; on `fails_on` the account file cannot be written."""
    run = paper(TWO_TRADES)
    for day in DAYS[(DAYS >= "2024-02-05") & (DAYS <= "2024-02-22")].strftime("%Y-%m-%d"):
        if before_day is not None:
            before_day(day)
        if day != fails_on:
            run(day, upto(frame, day), folder, actions=DIVIDENDS)
            continue
        with pytest.MonkeyPatch.context() as m:
            def locked(self):
                raise PermissionError(13, "Permission denied", "paper_ledger_account.csv")
            m.setattr(PaperBroker, "_save_account", locked)
            with pytest.raises(PermissionError):
                run(day, upto(frame, day), folder, actions=DIVIDENDS)


@pytest.fixture(scope="module")
def healthy(daily, tmp_path_factory):
    """The two weeks without any failure."""
    folder = tmp_path_factory.mktemp("healthy")
    _two_weeks(daily, folder)
    book = account(folder)
    assert book["borrow_cost"].iloc[-1] > 100 and abs(book["dividends"].iloc[-1]) > 100 and book["fees_total"].iloc[-1] > 1000
    return folder


MONEY = ["cash", "equity", "net_pnl", "fees_total", "borrow_cost", "dividends", "realized_pnl", "unrealized_pnl",
         "gross_exposure"]


@pytest.mark.parametrize("fails_on", ["2024-02-06", "2024-02-13", "2024-02-20",     # an entry; an entry and an exit on ex dates;
                                      "2024-02-21"])                                 # guard: no order that day, always worked
def test_03_a_run_that_dies_between_the_two_files_is_picked_up_exactly(daily, healthy, tmp_path, fails_on):
    """The fills are saved before the account. If the second file cannot be written (open in Excel, power cut), the shares
    were there on the next day but their cost was not."""
    _two_weeks(daily, tmp_path, fails_on=fails_on)
    want, got = account(healthy).iloc[-1], account(tmp_path).iloc[-1]
    assert got[MONEY].to_dict() == pytest.approx(want[MONEY].to_dict(), abs=1e-6)
    assert held(tmp_path) == held(healthy)


def test_03_the_same_evening_can_be_repeated_after_the_failure(daily, healthy, tmp_path):
    def again(day):
        if day == "2024-02-14":                                                  # late on the evening that failed
            paper(TWO_TRADES)("2024-02-13", upto(daily, "2024-02-13"), tmp_path, clock="21:00", actions=DIVIDENDS)
    _two_weeks(daily, tmp_path, fails_on="2024-02-13", before_day=again)
    want, got = account(healthy), account(tmp_path)
    assert got["date"].tolist() == want["date"].tolist()
    for col in MONEY + ["drawdown"]:
        assert got[col].tolist() == pytest.approx(want[col].tolist(), abs=1e-6), col


def test_03_a_lost_account_file_is_rebuilt_from_the_fills(daily, healthy, tmp_path):
    """Borrow and dividends have no fill row; they are booked again from the position that was held."""
    def lose(day):
        if day == "2024-02-15":
            (tmp_path / "paper_ledger_account.csv").unlink()
    _two_weeks(daily, tmp_path, before_day=lose)
    want, got = account(healthy).iloc[-1], account(tmp_path).iloc[-1]
    assert got[MONEY].to_dict() == pytest.approx(want[MONEY].to_dict(), abs=1e-6)


def test_03_an_empty_closing_price_does_not_spoil_the_later_evenings(daily, healthy, tmp_path):
    """The price file can hold a row without a price (Yahoo keeps one for a dividend). The book has no value that evening and
    the report stops with an error, but its line in the account file must not become the start capital of the later runs."""
    def no_price(day):
        if day == "2024-02-09":                                                  # late on the evening before
            frame = upto(daily, "2024-02-08").copy()
            frame.loc[(frame["ticker"] == "MGM") & (frame["date"] == "2024-02-08"), "close"] = np.nan
            with contextlib.suppress(ValueError):
                paper(TWO_TRADES)("2024-02-08", frame, tmp_path, clock="21:00", actions=DIVIDENDS)
    _two_weeks(daily, tmp_path, before_day=no_price)
    want, got = account(healthy), account(tmp_path)
    assert got["date"].tolist() == want["date"].tolist() and held(tmp_path) == held(healthy)
    later = want["date"] > "2024-02-08"
    for col in MONEY + ["drawdown"]:
        assert got.loc[later, col].tolist() == pytest.approx(want.loc[later, col].tolist(), abs=1e-6), col


def test_13_the_days_before_the_first_trade_stay_in_the_ledger(daily, tmp_path):
    run = paper([signal("2024-02-06", "2024-02-20", 1.0)])
    days = [session("2024-02-01", k) for k in range(5)]                          # three flat days, the entry, one more
    for day in days:
        run(day, upto(daily, day), tmp_path)
    book = account(tmp_path)
    assert book["date"].tolist() == days
    assert (book["net_pnl"].iloc[:3] == 0).all() and book["net_pnl"].iloc[3] < 0


# =================================================================================================
# 04 -- a trade that does not fit into the risk limits is not entered later, and nothing else suffers
# =================================================================================================
def _evenings(trades, frame, folder, days, **kw):
    """{day: (report, book)} of evening runs on `days` of February / March 2024 ("02-06 02-07 ...")."""
    out = {}
    for day in [f"2024-{d}" for d in days.split()]:
        report = paper(trades)(day, upto(frame, day), folder, **kw)
        out[day] = (report, held(folder))
    return out


def test_04_a_trade_refused_by_the_risk_limits_stays_out_for_good(daily, tmp_path):
    """A (3 times the base) runs to 02-20. C (2 times) would make 5 on 02-13, above the limit of 4. It used to be bought
    a week later, on the day A left."""
    trades = [signal("2024-02-06", "2024-02-20", 1.5, "A", "first"), signal("2024-02-13", "2024-03-05", 1.0, "C", "second")]
    days = _evenings(trades, daily, tmp_path / "limit", "02-06 02-12 02-13 02-14 02-16 02-20 02-21 03-04 03-05")
    first = days["2024-02-06"][1]
    assert set(first) == set(SYMS)
    assert {day: book for day, (_report, book) in days.items()} == {day: first if day < "2024-02-20" else {} for day in days}
    for day, (report, _book) in days.items():
        said = [v for v in report["risk_violations"] if v.startswith("C second: trade refused for good")]
        assert bool(said) == ("2024-02-13" <= day < "2024-03-05"), day
        assert ("no (risk limits)" in report["text"]) == bool(said), day
    # guard: with room for both the second trade is entered on its own day
    wide = _evenings(trades, daily, tmp_path / "wide", "02-12 02-13 02-21", limits=RiskLimits(max_gross_exposure_mult=6.0))
    assert wide["2024-02-13"][1] != wide["2024-02-12"][1] and set(wide["2024-02-21"][1]) == set(SYMS)


def test_04_a_trade_that_only_fits_beside_an_opposite_one_does_not_hold_up_an_exit(daily, tmp_path):
    """+2 and -2 offset each other, so a third +2 fits on its first day, but not any more once the -2 leaves. It is refused
    at once; otherwise the exit of the -2 on 02-20 would break the limit and be blocked."""
    trades = [signal("2024-02-06", "2024-03-05", 2.0, "A", "x"), signal("2024-02-08", "2024-02-20", -2.0, "B", "y"),
              signal("2024-02-12", "2024-03-12", 2.0, "C", "z")]
    evenings = "02-06 02-08 02-12 02-13 02-16 02-20 02-21"
    days, without = _evenings(trades, daily, tmp_path / "all", evenings), _evenings(trades[:2], daily, tmp_path / "two", evenings)
    for day in days:
        assert days[day][1] == without[day][1], day
    assert days["2024-02-20"][1] == days["2024-02-06"][1]                        # the -2 is out on time, the +2 is still there
    assert [v for v in days["2024-02-12"][0]["risk_violations"] if v.startswith("C z: trade refused for good")]


# =================================================================================================
# 07 -- a hole in the daily bars while a trade is open
# =================================================================================================
@pytest.mark.parametrize("sym", ["MGM", "RRR"])
def test_07_the_replay_skips_the_trade_that_the_engine_skips_for_missing_bars(daily, replay, tmp_path, sym):
    """The replay stopped with an error (or, with the ledger repaired, bought a trade that the backtest does not have)."""
    trades = [signal("2024-02-06", "2024-02-20", 1.0, "A", "m1"), signal("2024-02-26", "2024-03-08", -1.0, "A", "m2")]
    for day in ("2024-02-13", "2024-02-20"):                                     # in the middle, and on the exit day
        prices = store(hole(daily, sym, day))
        report = replay(trades, "2024-02-01", "2024-03-15", prices, tmp_path / day)
        assert report["ok"] and report["fills_match"] and report["n_replay_fills"] == 8
        assert pd.read_csv(tmp_path / day / "paper_ledger_fills.csv")["ts"].min() >= "2024-02-26"
        assert [strategy.trade_executable(t, LEGS, prices) for t in trades] == [False, True]
    # guard: live, nobody knows on the entry day that a bar will be missing
    assert strategy.trade_executable(trades[0], LEGS, prices, pd.Timestamp("2024-02-06 17:00", tz=NY))


# =================================================================================================
# 08 -- the start capital is a peak
# =================================================================================================
def test_08_the_paper_ledger_counts_a_loss_from_the_first_day_on(daily, tmp_path):
    """Costs on the first evening, a 10% fall on the second (a new process: the peak comes from the file)."""
    fall = daily.copy()
    later = (fall["ticker"] == "MGM") & (fall["date"] >= pd.Timestamp("2024-02-07"))
    fall.loc[later, ["open", "high", "low", "close", "adj_close"]] *= 0.9
    for evening in ("2024-02-06 17:00", "2024-02-06 18:00", "2024-02-07 17:00", "2024-02-07 18:00"):     # each one twice
        broker = PaperBroker(store(fall), COSTS, out_dir=tmp_path, corporate_actions=NO_ACTIONS)
        broker.rebalance(pd.Timestamp(evening, tz=NY), {"MGM": 40_000}, price_mode="quote")
        book = account(tmp_path)
        assert book["drawdown"].tolist() == pytest.approx((book["equity"] / 1e7 - 1).tolist(), abs=1e-12), evening
    assert len(book) == 2 and book["net_pnl"].iloc[0] < 0 and book["net_pnl"].iloc[1] < -100_000


def test_08_the_replay_report_counts_a_loss_from_the_first_day_on():
    equity = 1e7 + np.array([-50_000.0, -80_000.0, -20_000.0, 30_000.0, 10_000.0])
    book = pd.DataFrame({**dict.fromkeys(MONEY, 0.0), "date": DAYS[:5], "equity": equity, "net_pnl": equity - 1e7,
                         "drawdown": np.minimum(equity / 1e7 - 1, 0)})
    assert replay_report.account_kpis(book, None, 1e6, RiskLimits())["max_drawdown_dollars"] == pytest.approx(-80_000.0)
    book["equity"], book["net_pnl"] = book["equity"] + 100_000.0, book["net_pnl"] + 100_000.0          # guard: a gain first
    assert replay_report.account_kpis(book, None, 1e6, RiskLimits())["max_drawdown_dollars"] == pytest.approx(-30_000.0)


# =================================================================================================
# 09 -- netting can cost more
# =================================================================================================
def test_09_the_report_does_not_say_that_netting_always_saves_costs(daily, replay, tmp_path):
    """Two sleeves buy the same names at the same moment: one bigger order, more market impact than the two apart."""
    trades = [signal("2024-02-06", "2024-02-20", 1.0, "A"), signal("2024-02-06", "2024-02-20", 1.0, "B")]
    replay(trades, "2024-02-05", "2024-02-22", store(daily), tmp_path, write_reports=True)
    bot = account(tmp_path)["fees_total"].iloc[-1]
    fills, _positions, _account = run_bot.build_ledger(run_trades(trades, LEGS, store(daily), COSTS), LEGS, store(daily), COSTS,
                                                       corporate_actions=NO_ACTIONS)
    assert bot > 1.1 * fills["fee_total"].sum()
    html = (tmp_path / "replay_report.html").read_text(encoding="utf-8")
    assert "pays less in fees" not in html and "which costs more" in html and "which costs less" in html


# =================================================================================================
# 10 -- a window after 2024 ends with the trades that are open then
# =================================================================================================
def test_10_a_2025_window_holds_the_trades_that_are_still_open_on_its_last_day(daily, monkeypatch, tmp_path):
    """The sleeve builders leave out every trade that ends after their wall. The wall used to stand at the end of the replayed
    window, so the last weeks of every shorter window were emptier than the same weeks of a longer one."""
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    days = cal.trading_days("2025-01-02", "2025-12-31")[:len(DAYS)]
    frame = daily.assign(date=daily["date"].map(dict(zip(DAYS, days))))
    trades = [Trade("A", f"m{k}", pd.Timestamp(f"{days[i]:%Y-%m-%d} 09:30", tz=NY), ("close_on", days[j]), 1.0,
                    {"entry_session": days[i], "exit_session": days[j]}) for k, (i, j) in enumerate([(5, 15), (20, 45)])]
    monkeypatch.setattr(run_bot, "build_reference_trades",
                        lambda md, sleeve_params=None: [t for t in trades if t.meta["exit_session"] <= sleeves.DEV_END_TS])
    books = {}
    for name, last in (("short", days[30]), ("long", days[60])):
        report = run_bot.run_replay(days[0], last, pd.DataFrame(), store(frame), COSTS, legs=LEGS, corporate_actions=NO_ACTIONS,
                                    out_dir=tmp_path / name)
        assert report["ok"]
        books[name] = account(tmp_path / name).iloc[:31]
    assert books["short"]["gross_exposure"].iloc[-1] > 1.5e6
    pd.testing.assert_frame_equal(books["short"], books["long"])
    assert sleeves.DEV_END_TS == pd.Timestamp("2024-12-31")                      # guard: the wall is back in its place


# =================================================================================================
# 11 -- no new position on stale data, not even a smaller one on the other side
# =================================================================================================
@pytest.mark.parametrize("side", [1, -1])
def test_11_on_stale_data_a_flip_only_closes_the_old_side(daily, tmp_path, side):
    broker = PaperBroker(store(daily), COSTS, out_dir=tmp_path, corporate_actions=NO_ACTIONS)

    def trade(evening, stale=False, **shares):
        broker.rebalance(pd.Timestamp(f"{evening} 17:00", tz=NY), {s: n * side for s, n in shares.items()}, data_is_stale=stale,
                         price_mode="quote")
        return {s: n * side for s, n in broker.current_shares().items()}
    assert trade("2024-02-06", MGM=1000, WYNN=500) == {"MGM": 1000, "WYNN": 500}
    assert trade("2024-02-07", stale=True, MGM=-600, WYNN=200, RRR=300) == {"WYNN": 200}
    assert [v for v in broker.last_violations if "MGM is not turned around" in v]
    assert trade("2024-02-08", MGM=-600, WYNN=200) == {"MGM": -600, "WYNN": 200}  # guard: with fresh data it is a normal order


# =================================================================================================
# 12 -- the demo's line about the engine
# =================================================================================================
@pytest.mark.parametrize("first_day, weights, from_the_start", [("2024-01-23", (-2.0, 2.0), True),
                                                                ("2024-01-10", (2.0, 2.0), False)])
def test_12_the_demo_prints_the_drawdown_of_the_engine_in_the_dollars_it_traded(daily, replay, tmp_path, capsys, first_day,
                                                                                weights, from_the_start):
    """The engine trades a fixed notional, it does not compound. The line used to print the compounded percentage times the
    notional, which is too small after a run of losses."""
    trades = [signal(first_day, "2024-02-06", weights[0], "A", "m1"), signal("2024-02-08", "2024-03-06", weights[1], "A", "m2")]
    report = replay(trades, first_day, "2024-03-08", store(daily), tmp_path, write_reports=True)
    engine = run_trades(trades, LEGS, store(daily), COSTS, base_notional=1e6)
    capsys.readouterr()
    demo._print_report({**report, "files": {k: str(v) for k, v in report["files"].items()}}, engine, tmp_path, 1e6)
    line = next(x for x in capsys.readouterr().out.splitlines() if "max drawdown" in x)
    dollars, percent = re.search(r"backtest engine, net -\$([\d,]+) \((-[\d.]+)% of the base notional\)", line).groups()
    pnl = np.concatenate([[0.0], engine.daily["net_pnl"].cumsum()])
    falls = [pnl[i] - pnl[i:].min() for i in range(len(pnl))]
    want = max(falls)
    assert want > 100_000 and (falls[0] == want) == from_the_start               # a real fall ...
    assert float(dollars.replace(",", "")) == pytest.approx(want, abs=0.51)      # ... printed to the dollar
    assert float(percent) == pytest.approx(-want / 1e4, abs=0.051)


# =================================================================================================
# 14 -- a forced exit (D48) has two opening prices
# =================================================================================================
@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_14_the_report_explains_a_forced_exit_at_another_opening_price(daily, replay, tmp_path, weight):
    """The engine sells at the open of the daily file, the ledger and the bot at the first minute bar. Here that bar is 0.5%
    worse for every leg. The difference used to be booked as "dividend bookkeeping" (there is no dividend here)."""
    last = pd.Timestamp("2024-02-20")
    minute = {}
    for s in SYMS:
        px = daily[daily["ticker"] == s].set_index("date")["open"].copy()
        px[last] *= 1 - 0.005 * weight * (1 if s in ("MGM", "WYNN") else -1)
        ts = [pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz=NY) for d in px.index]
        minute[s] = pd.DataFrame({"ts": ts, "open": px.values, "high": px.values, "low": px.values, "close": px.values,
                                  "volume": 100, "rth": True})
    trade = signal("2024-02-06", "2024-02-20", weight, rule="open_on")
    report = replay([trade], "2024-02-05", "2024-02-23", store(daily, minute), tmp_path, write_reports=True)
    fills = pd.read_csv(tmp_path / "paper_ledger_fills.csv")
    out = fills[fills["ts"].str.startswith("2024-02-20")]
    opens = daily[daily["date"] == last].set_index("ticker")["open"]
    want = sum(-r.shares * (r.price - opens[r.symbol]) for r in out.itertuples())           # shares held x (bar - daily open)
    parts = report["reconciliation"]["trades_closed_in_window"]
    assert report["ok"] and len(out) == 4 and want < -5_000
    assert parts["part_dividend_method"] == pytest.approx(0.0, abs=1e-6) and parts["unexplained"] < 1e-6
    assert parts["part_open_price"] == pytest.approx(want, abs=1e-3)
    line = "forced exits at the first minute bar"
    assert line in (tmp_path / "replay_report.html").read_text(encoding="utf-8")
    # guard: the same trade with a normal exit has no such part and no such line
    normal = replay([signal("2024-02-06", "2024-02-20", weight)], "2024-02-05", "2024-02-23", store(daily, minute),
                    tmp_path / "normal", write_reports=True)
    assert normal["reconciliation"]["trades_closed_in_window"]["part_open_price"] == 0.0
    assert line not in (tmp_path / "normal" / "replay_report.html").read_text(encoding="utf-8")


# =================================================================================================
# V2-2, V2-6 -- the v2 replay: market impact and stops
# =================================================================================================
WEEK = pd.to_datetime(["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"])


def _minutes(price=lambda day: 100.0):
    """Five sessions of flat minute bars at price(day)."""
    start = [d.tz_localize(NY) + pd.Timedelta(minutes=570 + m) for d in WEEK for m in range(390)]
    px = [price(d) for d in WEEK for _ in range(390)]
    return pd.DataFrame({"ts": start, "open": px, "close": px})


def _event(z):
    """One hedged signal, public before the first session: long MGM + WYNN, short RRR + BYD for z > 0."""
    way = {"MGM": 1, "WYNN": 1, "RRR": -1, "BYD": -1}
    return pd.DataFrame([{"source": "A", "event_id": "A:0", "info_ts": pd.Timestamp("2024-03-04 13:00", tz="UTC"), "stock": s,
                          "direction": int(np.sign(z)) * way[s], "strength": abs(z), "variant": "hedged"} for s in SYMS])


KEEP = {"tau_sessions": {"A": 1e9, "B_live": 1e9, "C20": 1e9, "weekly": 1e9}}      # a signal that does not fade: constant wishes


def _deps(minutes=None, dividends=None, hour_volume=1e8, cost_parts=lambda s, ts, usd, done: (0.0, 0.0, 0.0)):
    return SimpleNamespace(sessions=pd.DataFrame({"date": WEEK, "early_close": False, "close_min": 960}),
                           bars={s: strategy.MinuteBars((minutes or {}).get(s, _minutes())) for s in SYMS},
                           volume=lambda s, ts: hour_volume, cost_parts=cost_parts, sigma=lambda s, d: 0.01, kill=lambda ts: {},
                           dividends=dividends)


def test_v2_2_the_replay_charges_the_impact_of_one_order_per_day_on_the_volume_of_a_day(monkeypatch, tmp_path):
    """0.7 x daily volatility x sqrt(dollars / volume) needs the volume of a DAY, and ten slices of an order are one order
    (src/mft/costs.py). The replay used to pass the volume of one clock hour and to forget the slices before."""
    from src.mft import costs, data, kill_switch
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "corporate_actions.csv").write_text("date,ticker,dividend,split_ratio\n")
    monkeypatch.setattr("src.config.ROOT", tmp_path)
    monkeypatch.setattr(data, "sessions", lambda: pd.DataFrame({"date": WEEK, "early_close": False, "close_min": 960}))
    monkeypatch.setattr(data, "load_minutes", lambda s: _minutes())
    monkeypatch.setattr(data, "hour_usd_volume_now", lambda s, ts: 6e5)          # at most 30,000 dollars per step and stock
    monkeypatch.setattr(data, "day_usd_volume_5d", lambda s, ts: 4e6)
    monkeypatch.setattr(kill_switch, "kill_flags", lambda ts: {})
    monkeypatch.setattr(costs, "cost_parts", lambda s, ts, usd, day_usd_volume, done_usd=0.0: (
        1.0, 2.0, float(costs.impact_bps(0.02, usd, day_usd_volume, done_usd))))
    fades = {"tau_sessions": {"A": 2.0, "B_live": 2.0, "C20": 2.0, "weekly": 2.0}}     # in on day one, out until day five
    orders = strategy.replay_inventory(WEEK[0], WEEK[-1], params=fades, events=_event(1.0))["orders"]
    slices = orders.groupby([orders["ts"].dt.date, "stock", "side"])
    for _key, day in slices:
        total, paid = day["notional"].sum(), (day["notional"] * day["impact_bps"] / 1e4).sum()
        assert paid == pytest.approx(total * 0.7 * 0.02 * np.sqrt(total / 4e6), rel=1e-9)
    days = slices.size().reset_index().groupby(["stock", "side"])["ts"].nunique()
    assert slices.size().max() >= 3 and set(orders["stock"]) == set(SYMS) and days.max() >= 3


def _shares_with_stops(events, deps):
    """The shares held at the close of every day, stop at 2 daily sigma."""
    res = strategy.replay_inventory(WEEK[0], WEEK[-1], params={**KEEP, "k_stop": 2.0}, events=events, deps=deps, use_stops=True)
    return res["daily"].set_index("date")[[f"{s}_shares" for s in SYMS]]


@pytest.mark.parametrize("z", [1.0, -1.0])
def test_v2_6_the_stop_knows_dividends(z):
    """Daily sigma 1%, stop at 2 sigma. MGM (and RRR) go ex a dividend of 5% on the third day. If the price falls by the
    dividend, nobody lost anything: no stop, long or short. If it does not fall, a short has lost 5%: stop."""
    ex = WEEK[2]
    dividends = pd.DataFrame({"date": [ex, ex], "ticker": ["MGM", "RRR"], "dividend": [5.0, 5.0]})

    def shares(price):
        return _shares_with_stops(_event(z), _deps({"MGM": _minutes(price), "RRR": _minutes(price)}, dividends))
    dropped = shares(lambda day: 100.0 if day < ex else 95.0)
    assert (dropped != 0).all().all()
    short = "RRR_shares" if z > 0 else "MGM_shares"
    stayed = shares(lambda day: 100.0)
    assert (stayed.loc[stayed.index < ex, short] < 0).all() and (stayed.loc[stayed.index >= ex, short] == 0).all()
    assert (stayed.drop(columns=short) != 0).all().all()                         # nobody else is stopped


def test_v2_6_guard_a_real_fall_still_stops():
    mgm = _shares_with_stops(_event(1.0), _deps({"MGM": _minutes(lambda day: 100.0 if day < WEEK[2] else 95.0)}))["MGM_shares"]
    assert (mgm.iloc[:2] > 0).all() and (mgm.iloc[2:] == 0).all()


@pytest.mark.parametrize("z", [1.0, -1.0])
def test_v2_6_guard_a_dividend_before_the_signal_does_not_count(z):
    """MGM and RRR go ex on the third day and the signal comes that evening: its reference price is already the lower one."""
    ex = WEEK[2]
    dividends = pd.DataFrame({"date": [ex, ex], "ticker": ["MGM", "RRR"], "dividend": [5.0, 5.0]})
    fallen = _minutes(lambda day: 100.0 if day < ex else 95.0)
    shares = _shares_with_stops(_event(z).assign(info_ts=pd.Timestamp("2024-03-06 22:00", tz="UTC")),
                                _deps({"MGM": fallen, "RRR": fallen}, dividends))
    assert (shares.loc[:ex] == 0).all().all() and (shares.loc[WEEK[3]:] != 0).all().all()


# =================================================================================================
# LT-31 -- early closes after 2026
# =================================================================================================
def test_lt31_the_session_clock_knows_early_closes_after_the_table():
    """The day after Thanksgiving 2027 closes at 13:00: at that moment the whole session is over, not 54% of it."""
    def clock(ts):
        return inv.session_position(pd.Timestamp(ts, tz=NY)) - inv.session_position(pd.Timestamp(ts[:10], tz=NY))
    for day in ("2026-11-27", "2027-11-26", "2028-07-03", "2029-12-24"):
        assert cal.session_open_close(pd.Timestamp(day))[1].hour == 13, day
        assert clock(f"{day} 13:00") == 1.0 and clock(f"{day} 11:15") == 0.5, day
    for day in ("2026-11-30", "2027-11-29", "2028-07-05"):                       # guard: ordinary days close at 16:00
        assert clock(f"{day} 16:00") == 1.0 and clock(f"{day} 12:45") == 0.5, day


# =================================================================================================
# check-cpp, launcher -- the comparison with the C++ program
# =================================================================================================
REPLAY_INVENTORY = strategy.replay_inventory


def _inventory_command(monkeypatch, tmp_path, answer, *more):
    """run_bot --inventory on two synthetic days; `answer` stands in for the comparison. Returns (exit code, [(rows, params)
    the comparison was called with])."""
    from src.mft import events as mft_events
    seen = []

    def on_synthetic_bars(start, end, **kw):
        ev = _event(1.0)
        ev = ev if kw["variant"] == "hedged" else ev[ev["stock"].isin(["MGM", "WYNN"])].assign(variant="unhedged")
        return REPLAY_INVENTORY(WEEK[0], WEEK[1], events=ev, deps=_deps(), **kw)
    monkeypatch.setattr(strategy, "replay_inventory", on_synthetic_bars)
    monkeypatch.setattr(strategy, "check_inventory_cpp", lambda rows, params=None: seen.append((len(rows), params)) or answer)
    monkeypatch.setattr(mft_events, "load_events", lambda **kw: _event(1.0))
    code = run_bot.main(["--mode", "replay", "--inventory", "--start", "2024-03-04", "--end", "2024-03-05", "--summary-only",
                         "--out-dir", str(tmp_path / "out"), *more])
    return code, seen


SAME = {"ran": True, "steps": 24, "rows": 96, "mismatches": 0, "first_mismatch": None}


@pytest.mark.parametrize("answer, code", [({**SAME, "mismatches": 2}, 1), ({"ran": False, "reason": "not built"}, 1),
                                          (SAME, 0)])                            # guard: all equal is a success
def test_check_cpp_a_failed_comparison_is_an_error_code(monkeypatch, tmp_path, capsys, answer, code):
    """The command said "not run" or "2 differences" somewhere in its text and still ended with 0 (= success)."""
    assert _inventory_command(monkeypatch, tmp_path, answer, "--check-cpp")[0] == code
    assert ("FAILED: --check-cpp" in capsys.readouterr().out) == (code != 0)
    assert _inventory_command(monkeypatch, tmp_path, answer) == (0, [])          # guard: not asked for, not judged


def test_check_cpp_compares_with_the_parameters_of_the_replay(monkeypatch, tmp_path):
    """The unhedged replay switches the balance rule off; the C++ program was run with the rule on."""
    code, seen = _inventory_command(monkeypatch, tmp_path, SAME, "--check-cpp", "--variant", "unhedged", "--set", "tier=0.04")
    rows, params = seen[0]
    params = inv.with_defaults(params)
    assert code == 0 and rows > 0 and params["neutral_tol"] >= 1.0 and params["tier"] == 0.04


def test_launcher_finds_the_program_under_both_names_and_reports_one_that_does_not_start(monkeypatch, tmp_path):
    """A CMake build on Linux or macOS can be called ml_trainer. A program for another system used to raise an error."""
    monkeypatch.setattr("src.config.ROOT", tmp_path)
    build = tmp_path / "cpp" / "ml_trainer" / "build"
    build.mkdir(parents=True)
    rows = [(1, "MGM", 1.0, 0.0, 10.0, 1e6, 1.0, 1.0)]
    assert strategy.check_inventory_cpp(rows)["reason"].endswith("ml_trainer.exe not built (cpp/ml_trainer/build.sh)")

    def program(name, age):
        (build / name).write_bytes(b"MZ not a program")
        (build / name).chmod(0o755)
        os.utime(build / name, (1.7e9 - age, 1.7e9 - age))
    program("ml_trainer", age=100)
    for name in ("ml_trainer", "ml_trainer.exe"):                                # the newer one is taken
        answer = strategy.check_inventory_cpp(rows)
        assert answer["ran"] is False and answer["reason"].startswith(f"{build / name} does not start here"), answer
        program("ml_trainer.exe", age=50)
