"""Independent verifier tests for the "bot_fix" work (round 1).

What is checked (each test says why):
  1. no bot test replays into the PUBLISHED folder results/bot/replay/ (run_replay's default out_dir);
  2. the two published replay folders are internally consistent (fills csv vs summary json vs account csv);
  3. no v1 trade the bot takes fills before its info_ts (look-ahead), in both published windows;
  4. replay_trades.csv per-trade engine P&L equals a fresh run of the real engine, trade for trade (2025-26);
  5. the bot's v1 trade list equals the official one-time holdout build (step8_holdout.holdout_trades);
  6. with daily-open fills the bot's trades reproduce the official primary cell per sleeve (grid_holdout.csv);
  7. the CLI refuses a 2025-26 window without RUN_HOLDOUT=1 and the DEMO.md replay commands parse.
Round 2 adds:
  8. test_ledger_bot_demo.py has an autouse fixture that redirects run_bot.BOT_DIR (default-folder writes go to tmp);
  9. every 1m fill price is the OPEN of a raw Databento RTH bar at exactly the fill time (read from the parquet,
     not through PriceStore), every close fill is the daily close; 1m fills are inside the session;
 10. fee split adds up (commission 1 bp of notional) and notional = shares x price;
 11. cash / equity / positions reconcile with the blotter (cumulative fills = positions history, every session);
 12. per-trade engine P&L in replay_trades.csv equals a fresh engine run for the 2024 window too;
 13. re-running BOTH DEMO.md replay commands (into tmp) exits 0 and reproduces the published files exactly.
Read-only: nothing here writes outside pytest's tmp_path.
"""
import src  # noqa: F401  (project rule: every process imports src first)

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "results" / "bot"
FOLDERS = {"2024": BOT / "replay", "2025_26": BOT / "replay_2025_26"}
TZ = "America/New_York"


# ---------------------------------------------------------------------------------------------- helpers
def _fills(folder):
    f = pd.read_csv(folder / "paper_ledger_fills.csv")
    f["ts"] = pd.to_datetime(f["ts"], utc=True).dt.tz_convert(TZ)
    return f


def _summary(folder):
    return json.loads((folder / "replay_summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built(request):
    """v1 trades for the dev window (default wall) and the 2025-26 window (wall moved, RUN_HOLDOUT=1)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("RUN_HOLDOUT", "1")
    from src.bot import run_bot
    from src.bot.strategy import build_trades, extended_wall
    from src.lib.sleeves import load_model_data
    dev = build_trades(load_model_data())
    md = run_bot.load_model_data_for("2026-09-30")
    with extended_wall("2026-09-30"):
        ext = build_trades(md)
    yield {"2024": dev, "2025_26": ext, "md_ext": md}
    mp.undo()


# ---------------------------------------------------------------------------------------------- 1
def test_no_bot_test_replays_into_the_published_folder():
    """run_replay(out_dir=None) writes the ledger into BOT_DIR/'replay' = results/bot/replay, the published 2024 v1
    deliverable. Any test that calls it without out_dir (and without redirecting BOT_DIR) overwrites that deliverable."""
    from src.bot import run_bot
    import inspect
    src_text = inspect.getsource(run_bot.run_replay)
    assert 'BOT_DIR / "replay"' in src_text            # the default really is the published folder
    offenders = []
    for name in ("test_ledger_bot.py", "test_ledger_bot_review.py", "test_ledger_bot_demo.py"):
        text = (ROOT / "tests" / name).read_text(encoding="utf-8")
        tree = ast.parse(text)
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            redirects = "BOT_DIR" in ast.get_source_segment(text, fn)
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "run_replay":
                    kws = [k.arg for k in node.keywords]
                    if "out_dir" not in kws and None not in kws and not redirects:
                        offenders.append(f"{name}:{node.lineno} ({fn.name})")
    assert not offenders, f"these calls overwrite results/bot/replay/: {offenders}"


# ---------------------------------------------------------------------------------------------- 2
@pytest.mark.parametrize("key", list(FOLDERS))
def test_published_replay_folder_is_internally_consistent(key):
    folder = FOLDERS[key]
    s = _summary(folder)
    fills = _fills(folder)
    acct = pd.read_csv(folder / "paper_ledger_account.csv")
    assert s["label"] == "v1" and s["parity_ok"] is True and s["fills_match"] is True
    assert len(fills) == s["n_replay_fills"] == s["kpis"]["n_net_fills"], (len(fills), s["n_replay_fills"])
    lo, hi = pd.Timestamp(s["window"][0]), pd.Timestamp(s["window"][1])
    d = fills["ts"].dt.tz_localize(None).dt.normalize()
    assert d.min() >= lo and d.max() <= hi
    assert abs(fills["fee_total"].sum() - s["kpis"]["fees_total"]) < 1e-4
    assert abs(float(acct["net_pnl"].iloc[-1]) - s["kpis"]["net_pnl"]) < 1e-4
    # the txt summary agrees with the json
    txt = (folder / "replay_summary.txt").read_text(encoding="utf-8")
    assert f"{s['n_replay_fills']} net fills" in txt


# ---------------------------------------------------------------------------------------------- 3
@pytest.mark.parametrize("key", list(FOLDERS))
def test_no_trade_fills_before_its_info_time(key, built):
    """Every trade the bot takes in the window (not carried in) is entered at/after its info_ts, and every
    non-close fill in the netted blotter sits on a session where some taken trade enters, or is the carry-in
    at the first session, and is later than the info_ts of every trade entering that session."""
    from src.lib import calendar as calendar_lib
    from src.bot.strategy import _earliest_possible_fill
    folder = FOLDERS[key]
    trades = built[key]
    rt = pd.read_csv(folder / "replay_trades.csv")
    by_key = {(t.sleeve, t.signal_month): t for t in trades}
    taken = rt[rt["bot_takes_it"] & ~rt["carried_in"]]
    assert len(taken) > 0
    entering = {}
    for _, r in taken.iterrows():
        t = by_key[(r["sleeve"], r["signal_month"])]
        info = pd.Timestamp(t.info_ts)
        info = info.tz_localize(TZ) if info.tz is None else info.tz_convert(TZ)
        e = pd.Timestamp(r["entry_session"])
        es = pd.Timestamp(t.meta["entry_session"])
        es = es.tz_convert(TZ).tz_localize(None) if es.tz is not None else es
        assert e == es.normalize(), (e, es)                     # replay_trades.csv agrees with the trade object
        assert _earliest_possible_fill(info) >= info
        assert calendar_lib.session_open_close(e)[1] > info, (r["sleeve"], r["signal_month"], info, e)
        entering.setdefault(e, []).append((info, _earliest_possible_fill(info)))
    fills = _fills(folder)
    first = pd.Timestamp(_summary(folder)["window"][0])
    for _, f in fills[fills["liquidity_source"] != "close"].iterrows():
        d = f["ts"].tz_localize(None).normalize()
        if d == first:
            continue                                             # carry-in of positions held before the window
        assert d in entering, f"non-close fill on {d.date()} with no trade entering that day: {f.to_dict()}"
        for info, earliest in entering[d]:
            # >= not >: B_live's info_ts IS its 09:30 decision time (D47) and it fills on the 09:30 bar's open
            # (PriceStore.entry_price: first bar with open time >= info_ts) -- never a fill stamped earlier.
            assert f["ts"] >= info, (f["ts"], info)
            assert f["ts"] >= earliest


# ---------------------------------------------------------------------------------------------- 4 + 5 + 6
@pytest.fixture(scope="module")
def engine_2025_26(built):
    mp = pytest.MonkeyPatch()
    mp.setenv("RUN_HOLDOUT", "1")
    from src.bot import run_bot
    from src.bot.strategy import DEFAULT_LEGS
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    res = run_trades(built["2025_26"], DEFAULT_LEGS, PriceStore(), run_bot.default_costs(),
                     base_notional=1_000_000.0, sample="all")
    yield res
    mp.undo()


def test_replay_trades_engine_pnl_matches_a_fresh_engine_run(engine_2025_26):
    rt = pd.read_csv(FOLDERS["2025_26"] / "replay_trades.csv")
    t = engine_2025_26.trades
    ex = t[(t["skipped_reason"] == "") & t["d0"].notna()].copy()
    ex["pnl"] = ex["net_ret"] * ex["weight"].abs() * 1_000_000.0
    fresh = {(r["sleeve"], r["signal_month"]): r["pnl"] for _, r in ex.iterrows()}
    rows = rt[rt["engine_status"] == "executed"]
    assert len(rows) >= 42
    for _, r in rows.iterrows():
        assert abs(fresh[(r["sleeve"], r["signal_month"])] - r["engine_net_pnl"]) < 1e-6, r.to_dict()
    # every engine-executed trade entered strictly after its info_ts (engine side of the look-ahead check)
    ets = pd.to_datetime(ex["entry_ts"], utc=True)
    its = pd.to_datetime(ex["info_ts"], utc=True)
    assert (ets >= its).all(), ex.loc[~(ets >= its), ["sleeve", "signal_month", "info_ts", "entry_ts"]]
    # the only equal stamps are B_live's 09:30 decision filled on the 09:30 bar open (D47)
    same = ex[ets == its]
    assert set(same["sleeve"]) <= {"B"} and (pd.to_datetime(same["info_ts"]).dt.tz_convert(TZ).dt.strftime("%H:%M") == "09:30").all()


def test_bot_trade_list_equals_the_official_holdout_build(built, monkeypatch):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    from src import step8_holdout as s8
    hold, dev, _ = s8.holdout_trades()
    official = sorted((t.sleeve, t.signal_month, round(t.weight, 12), str(t.info_ts), tuple(map(str, t.exit_rule)))
                      for k in s8.PRIMARY for t in hold[k] + dev[k])
    bot = sorted((t.sleeve, t.signal_month, round(t.weight, 12), str(t.info_ts), tuple(map(str, t.exit_rule)))
                 for t in built["2025_26"])
    assert bot == official
    print("official holdout trades per sleeve:", {k: len(v) for k, v in hold.items()}, "total built", len(bot))


def test_daily_open_engine_reproduces_the_official_primary_cell(built, monkeypatch):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    from src.bot import run_bot
    from src.bot.strategy import DEFAULT_LEGS
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    res = run_trades(built["2025_26"], DEFAULT_LEGS, PriceStore(minute={}), run_bot.default_costs(),
                     base_notional=1_000_000.0, sample="holdout")
    t = res.trades
    ex = t[(t["skipped_reason"] == "") & t["d0"].notna()]
    pnl = (ex["net_ret"] * ex["weight"].abs() * 1e6).groupby(ex["sleeve"]).sum()
    grid = pd.read_csv(ROOT / "results" / "holdout" / "grid_holdout.csv")
    cell = grid[(grid["base_usd"] == 1e6) & (grid["sizing"] == "plain") & (grid["entry"] == "open")]
    official = dict(zip(cell["sleeve"], cell["net_pnl_usd"]))
    print("bot daily-open", pnl.round(2).to_dict(), "official", {k: round(v, 2) for k, v in official.items()})
    assert len(ex) == 42
    names = {"A": "A", "B": "B_live", "C": "C20"}
    for s, v in pnl.items():
        assert abs(v - official[names.get(s, s)]) < 2.0, (s, v, official)


# ---------------------------------------------------------------------------------------------- 7
def test_cli_refuses_2025_26_without_the_unlock(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    from src.bot import run_bot
    rc = run_bot.main(["--mode", "replay", "--start", "2025-01-01", "--end", "2026-09-30", "--label", "v1",
                       "--out-dir", str(tmp_path / "x")])
    assert rc == 2 and "REFUSED" in capsys.readouterr().out


def test_demo_md_replay_commands_parse():
    """Every `python -m src.bot.run_bot ... --mode replay` line in docs/DEMO.md parses with the bot's own argparse."""
    text = (ROOT / "docs" / "DEMO.md").read_text(encoding="utf-8")
    cmds = re.findall(r"python -m src\.bot\.run_bot (--mode replay[^\n`]*)", text)
    assert len(cmds) >= 2
    import shlex
    import argparse
    from src.bot import run_bot
    seen = []
    for c in cmds:
        argv = shlex.split(c.replace("\\", "/"))
        p = argparse.ArgumentParser(allow_abbrev=False)
        for opt in ("--mode", "--start", "--end", "--label", "--out-dir"):
            p.add_argument(opt)
        ns, rest = p.parse_known_args(argv)
        assert not rest, (c, rest)
        seen.append((ns.start, ns.end, ns.out_dir))
    assert ("2024-01-01", "2024-12-31", "results/bot/replay") in seen
    assert ("2025-01-01", "2026-09-30", "results/bot/replay_2025_26") in seen
    assert hasattr(run_bot, "main")


# ============================================================================================== round 2
# ---------------------------------------------------------------------------------------------- 8
def test_demo_file_redirects_bot_dir_for_every_test():
    """The builder's fix: an autouse fixture in test_ledger_bot_demo.py points run_bot.BOT_DIR at tmp, so a
    run_replay call without out_dir can no longer write into results/bot/replay/."""
    text = (ROOT / "tests" / "test_ledger_bot_demo.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    ok = False
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        deco = " ".join(ast.get_source_segment(text, d) for d in fn.decorator_list)
        body = ast.get_source_segment(text, fn)
        if "autouse=True" in deco and 'setattr(run_bot, "BOT_DIR"' in body and "tmp_path" in body:
            ok = True
    assert ok, "no autouse fixture redirecting run_bot.BOT_DIR"
    # run_replay reads the MODULE global at call time, so the monkeypatch takes effect
    from src.bot import run_bot
    import inspect
    assert 'else BOT_DIR / "replay"' in inspect.getsource(run_bot.run_replay)


# ---------------------------------------------------------------------------------------------- 9
_RAW_CACHE = {}


def _raw_rth(sym):
    """RTH 1-minute bars straight from the Databento parquet (not through PriceStore)."""
    if sym not in _RAW_CACHE:
        from src.config import RAW_DB
        m = pd.read_parquet(RAW_DB / "ohlcv-1m" / f"{sym}.parquet", columns=["ts", "open", "high", "low", "rth"])
        m = m[m["rth"]].copy()
        m["ts"] = pd.to_datetime(m["ts"]).dt.tz_convert(TZ)
        _RAW_CACHE[sym] = m.drop_duplicates("ts").set_index("ts")
    return _RAW_CACHE[sym]


@pytest.mark.parametrize("key", list(FOLDERS))
def test_fill_prices_are_raw_bar_opens_or_daily_closes(key):
    from src.lib import calendar as calendar_lib
    from src.lib.prices import PriceStore
    fills = _fills(FOLDERS[key])
    ps = PriceStore()
    counts = fills["liquidity_source"].value_counts().to_dict()
    print(key, "fill sources:", counts)
    assert set(counts) <= {"1m", "close", "daily_open"}
    for _, f in fills.iterrows():
        sym, ts, px = f["symbol"], f["ts"], float(f["price"])
        d = ts.tz_localize(None).normalize()
        o, c = calendar_lib.session_open_close(d)
        if f["liquidity_source"] == "1m":
            raw = _raw_rth(sym)
            assert ts in raw.index, (sym, ts)
            assert px == float(raw.loc[ts, "open"]), (sym, ts, px, raw.loc[ts, "open"])
            assert o <= ts < c, (sym, ts)                          # a regular-session bar, never post-close
        elif f["liquidity_source"] == "close":
            assert ts == c and px == ps.close(sym, d), (sym, ts, px)
        else:                                                       # daily_open fallback, stamped at the open
            assert ts == o


# ---------------------------------------------------------------------------------------------- 10
@pytest.mark.parametrize("key", list(FOLDERS))
def test_fee_split_and_notional(key):
    f = _fills(FOLDERS[key])
    assert (f["shares"] != 0).all()
    assert ((f["shares"] * f["price"] - f["notional"]).abs() <= 1e-6 * f["notional"].abs().clip(lower=1)).all()
    parts = f["fee_commission"] + f["fee_spread"] + f["fee_impact"]
    assert ((parts - f["fee_total"]).abs() < 1e-6).all()
    assert (f[["fee_commission", "fee_spread", "fee_impact"]] >= 0).all().all()
    assert ((f["fee_commission"] - 1e-4 * f["notional"].abs()).abs() < 1e-6).all()   # 1 bp commission
    # side label agrees with the share sign ("COVER+BUY" / "SELL+SHORT" = one netted fill that flips the position)
    assert set(f["side"]) <= {"BUY", "COVER", "COVER+BUY", "SELL", "SHORT", "SELL+SHORT"}
    buy_like = f["side"].isin(["BUY", "COVER", "COVER+BUY"])
    assert ((f["shares"] > 0) == buy_like).all()


# ---------------------------------------------------------------------------------------------- 11
@pytest.mark.parametrize("key", list(FOLDERS))
def test_cash_equity_and_positions_reconcile_with_the_blotter(key):
    folder = FOLDERS[key]
    s = _summary(folder)
    f = _fills(folder)
    acct = pd.read_csv(folder / "paper_ledger_account.csv")
    hist = pd.read_csv(folder / "paper_ledger_positions_history.csv")
    start_cap = float(s.get("start_capital", 10_000_000.0))
    last = acct.iloc[-1]
    # cash = start - sum(signed notional) - fees - borrow + dividends
    cash = start_cap - f["notional"].sum() - f["fee_total"].sum() - last["borrow_cost"] + last["dividends"]
    assert abs(cash - last["cash"]) < 1e-3, (cash, last["cash"])
    # equity = cash + long_mv - short_mv ; net_pnl = equity - start, on EVERY day
    assert ((acct["cash"] + acct["long_mv"] - acct["short_mv"] - acct["equity"]).abs() < 1e-3).all()
    assert ((acct["equity"] - start_cap - acct["net_pnl"]).abs() < 1e-3).all()
    # net P&L = realized + unrealized - fees - borrow + dividends
    assert abs(last["realized_pnl"] + last["unrealized_pnl"] - last["fees_total"] - last["borrow_cost"]
               + last["dividends"] - last["net_pnl"]) < 1e-3
    # cumulative fills per symbol = positions-history shares at each recorded close
    f["date"] = f["ts"].dt.tz_localize(None).dt.normalize()
    cum = f.groupby(["date", "symbol"])["shares"].sum().unstack(fill_value=0).cumsum()
    hist["date"] = pd.to_datetime(hist["date"])
    h = hist.pivot_table(index="date", columns="symbol", values="shares", aggfunc="sum").fillna(0)
    cum = cum.reindex(h.index, method="ffill").fillna(0).reindex(columns=h.columns, fill_value=0)
    bad = (cum - h)[(cum - h).abs().sum(axis=1) > 0]
    assert bad.empty, bad.head()


# ---------------------------------------------------------------------------------------------- 12
def test_replay_trades_engine_pnl_matches_a_fresh_engine_run_2024(built):
    from src.bot import run_bot
    from src.bot.strategy import DEFAULT_LEGS
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    res = run_trades(built["2024"], DEFAULT_LEGS, PriceStore(), run_bot.default_costs(),
                     base_notional=1_000_000.0, sample="dev")
    t = res.trades
    ex = t[(t["skipped_reason"] == "") & t["d0"].notna()].copy()
    fresh = {(r["sleeve"], r["signal_month"]): r["net_ret"] * abs(r["weight"]) * 1e6 for _, r in ex.iterrows()}
    rt = pd.read_csv(FOLDERS["2024"] / "replay_trades.csv")
    rows = rt[rt["engine_status"] == "executed"]
    assert len(rows) > 10
    for _, r in rows.iterrows():
        assert abs(fresh[(r["sleeve"], r["signal_month"])] - r["engine_net_pnl"]) < 1e-6, r.to_dict()
    ets = pd.to_datetime(ex["entry_ts"], utc=True)
    its = pd.to_datetime(ex["info_ts"], utc=True)
    assert (ets >= its).all()


# ---------------------------------------------------------------------------------------------- 13
_CMP = ["paper_ledger_fills.csv", "paper_ledger_account.csv", "paper_ledger_positions_history.csv",
        "paper_ledger_positions.csv", "replay_trades.csv", "reconciliation_by_leg.csv"]


@pytest.mark.parametrize("key,start,end", [("2024", "2024-01-01", "2024-12-31"),
                                           ("2025_26", "2025-01-01", "2026-09-30")])
def test_demo_cli_rerun_reproduces_the_published_replay(key, start, end, tmp_path, monkeypatch, capsys):
    """The DEMO.md command, run fresh into tmp: exit 0 (parity PASS) and the same ledger, byte for byte."""
    if key == "2025_26":
        monkeypatch.setenv("RUN_HOLDOUT", "1")
    else:
        monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    from src.bot import run_bot
    out = tmp_path / key
    rc = run_bot.main(["--mode", "replay", "--start", start, "--end", end, "--label", "v1", "--out-dir", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text[-3000:]
    assert "PARITY WITH THE BACKTEST  ->  PASS" in text
    for name in _CMP:
        assert (out / name).read_bytes() == (FOLDERS[key] / name).read_bytes(), \
            f"{name} differs from the published {FOLDERS[key] / name}"
    new = json.loads((out / "replay_summary.json").read_text(encoding="utf-8"))
    old = _summary(FOLDERS[key])
    assert new["kpis"]["net_pnl"] == old["kpis"]["net_pnl"] and new["n_replay_fills"] == old["n_replay_fills"]
