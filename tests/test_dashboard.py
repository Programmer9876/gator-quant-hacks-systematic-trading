"""
test_dashboard.py -- tests for src/live/dashboard.py (the live / paper dashboard page).

Every expected number is worked out by hand in the comments. Everything runs on a small FAKE jsonl written to a
temporary folder; nothing in results/ is read or written. The kill-switch module is replaced by a tiny fake.

Run:  python -m pytest tests/test_dashboard.py -q
"""
import json

import pandas as pd
import pytest

from src.live import dashboard as dash

NOW = "2026-10-06 15:00:00"          # = 11:00 ET on a Tuesday: the market is open
NO_KILL = lambda ts: None           # noqa: E731  (no kill-switch module in these tests)


def write_jsonl(folder, lines, name="a.jsonl"):
    """Write a list of dicts as one jsonl file; strings are written as they are (to test bad lines)."""
    path = folder / name
    path.write_text("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    return path


def fake_day():
    """
    One small trading morning (all times UTC, 14:00Z = 10:00 ET on 2026-10-06).
      14:00 quotes  MGM mid 40.00, WYNN mid 100.00
      o1 MGM BUY 100 (ref 40.00)  fill 100 @ 40.04 fee 1.00
      o2 WYNN SELL 50 (no ref)    fill  50 @ 99.90 fee 0.50      (ref = the 14:00 mid, 100.00)
      o3 MGM SELL 100 (no ref)    fill  60 @ 40.10 fee 0.60      (ref = the 14:00 mid, 40.00), 40 shares still open
      14:50 quotes  MGM mid 41.50, WYNN mid 99.00
      14:55 account cash 9000, MGM +40, WYNN -50
      14:58 decision (limits, targets, kill switch RRR on, stop A|WYNN hit, gross cap 10000)
    """
    return [
        {"type": "quotes", "ts": "2026-10-06T14:00:00Z",
         "quotes": {"MGM": {"bid": 39.98, "ask": 40.02}, "WYNN": {"bid": 99.98, "ask": 100.02}}},
        {"type": "order", "ts": "2026-10-06T14:01:00Z", "order_id": "o1", "stock": "MGM", "side": "BUY", "shares": 100,
         "limit": 40.05, "tag": "A", "ref_price": 40.00},
        {"type": "fill", "ts": "2026-10-06T14:01:05Z", "order_id": "o1", "stock": "MGM", "side": "BUY", "shares": 100,
         "price": 40.04, "fee": 1.00},
        {"type": "order", "ts": "2026-10-06T14:02:00Z", "order_id": "o2", "stock": "WYNN", "side": "SELL", "shares": 50,
         "limit": 99.90, "tag": "C20"},
        {"type": "fill", "ts": "2026-10-06T14:02:05Z", "order_id": "o2", "stock": "WYNN", "side": "SELL", "shares": 50,
         "price": 99.90, "fee": 0.50},
        {"type": "order", "ts": "2026-10-06T14:30:00Z", "order_id": "o3", "stock": "MGM", "side": "SELL", "shares": 100,
         "limit": 40.10, "tag": "A"},
        {"type": "fill", "ts": "2026-10-06T14:30:05Z", "order_id": "o3", "stock": "MGM", "side": "SELL", "shares": 60,
         "price": 40.10, "fee": 0.60},
        {"type": "quotes", "ts": "2026-10-06T14:50:00Z",
         "quotes": {"MGM": {"bid": 41.49, "ask": 41.51}, "WYNN": {"bid": 98.99, "ask": 99.01}}},
        {"type": "account", "ts": "2026-10-06T14:55:00Z", "cash": 9000.0, "positions": {"MGM": 40, "WYNN": -50}},
        {"type": "decision", "ts": "2026-10-06T14:58:00Z", "orders": [{"stock": "MGM", "usd": 1000.0}],
         "limits": {"MGM": 4000.0, "WYNN": 3000.0, "RRR": 2000.0, "BYD": 2000.0},
         "targets": {"MGM": 1500.0, "WYNN": -2900.0, "RRR": 0.0, "BYD": 0.0},
         "kill_active": {"MGM": False, "WYNN": False, "RRR": True, "BYD": False},
         "stop_hit": {"A|WYNN": True, "A|MGM": False}, "gross_cap_usd": 10000.0},
    ]


@pytest.fixture
def day_view(tmp_path):
    write_jsonl(tmp_path, fake_day())
    records, bad, files = dash.load_records(tmp_path)
    return dash.build_view(records, NOW, kill_lookup=NO_KILL, n_bad=bad, files=files)


def row_of(view, stock):
    return next(r for r in view["rows"] if r["stock"] == stock)


# ---------------------------------------------------------------------------------------------
# Empty folder
# ---------------------------------------------------------------------------------------------
def test_empty_folder_says_no_live_data_yet(tmp_path):
    out = tmp_path / "out" / "dash.html"
    view = dash.build(tmp_path / "live", out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)   # folder does not exist
    page = out.read_text(encoding="utf-8")
    assert view["empty"] is True
    assert "no live data yet" in page
    assert '<meta http-equiv="refresh" content="60">' in page


def test_folder_with_an_empty_file_is_also_empty(tmp_path):
    (tmp_path / "x.jsonl").write_text("", encoding="utf-8")
    out = tmp_path / "dash.html"
    dash.build(tmp_path, out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    assert "no live data yet" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# The numbers
# ---------------------------------------------------------------------------------------------
def test_positions_marks_and_limit_use(day_view):
    # positions come from the 14:55 account line; marks are the 14:50 mids
    mgm, wynn = row_of(day_view, "MGM"), row_of(day_view, "WYNN")
    assert mgm["shares"] == 40 and wynn["shares"] == -50
    assert mgm["mark"] == pytest.approx(41.50)            # (41.49 + 41.51) / 2
    assert wynn["mark"] == pytest.approx(99.00)
    assert mgm["value"] == pytest.approx(1660.0)           # 40 * 41.50
    assert wynn["value"] == pytest.approx(-4950.0)         # -50 * 99.00
    assert mgm["use"] == pytest.approx(0.415)              # 1660 / 4000
    assert wynn["use"] == pytest.approx(1.65)              # 4950 / 3000 -> over the limit
    assert mgm["target"] == 1500.0 and wynn["target"] == -2900.0


def test_exposure_cash_and_equity(day_view):
    v = day_view
    assert v["long"] == pytest.approx(1660.0)
    assert v["short"] == pytest.approx(4950.0)
    assert v["gross"] == pytest.approx(6610.0)             # 1660 + 4950
    assert v["net"] == pytest.approx(-3290.0)              # 1660 - 4950
    assert v["gross_cap"] == 10000.0
    assert v["cash"] == 9000.0
    assert v["equity"] == pytest.approx(5710.0)            # 9000 + 1660 - 4950


def test_pnl_after_fees(day_view):
    # MGM: bought 100 @ 40.04, sold 60 @ 40.10 -> realised 60 * 0.06 = 3.60; 40 left, unrealised 40 * (41.50 - 40.04) = 58.40
    #      fees 1.00 + 0.60 = 1.60 -> 3.60 + 58.40 - 1.60 = 60.40
    # WYNN: short 50 @ 99.90, mark 99.00 -> unrealised 50 * 0.90 = 45.00; fee 0.50 -> 44.50
    mgm, wynn = row_of(day_view, "MGM"), row_of(day_view, "WYNN")
    assert mgm["realised"] == pytest.approx(3.60)
    assert mgm["unrealised"] == pytest.approx(58.40)
    assert mgm["pnl"] == pytest.approx(60.40)
    assert wynn["unrealised"] == pytest.approx(45.00)
    assert wynn["pnl"] == pytest.approx(44.50)
    v = day_view
    assert v["realised_total"] == pytest.approx(3.60)
    assert v["unrealised_total"] == pytest.approx(103.40)
    assert v["fees_total"] == pytest.approx(2.10)
    assert v["pnl_total"] == pytest.approx(104.90)         # 3.60 + 103.40 - 2.10
    assert v["pnl_realised_today"] == pytest.approx(1.50)  # all fills are today: 3.60 - 2.10


def test_orders_today_and_status(day_view):
    states = {o["order_id"]: o["state"] for o in day_view["orders"]}
    assert states == {"o1": "FILLED", "o2": "FILLED", "o3": "PARTIAL"}    # o3: 60 of 100 shares filled
    o3 = next(o for o in day_view["orders"] if o["order_id"] == "o3")
    assert o3["filled"] == 60 and o3["ref"] == pytest.approx(40.0)         # ref = the 14:00 mid


def test_fills_slippage_against_reference(day_view):
    fills = {f["order_id"]: f for f in day_view["fills"]}
    # o1: BUY, ref 40.00 on the order, paid 40.04 -> +0.04 per share = +10 bp, 100 * 0.04 = +4.00
    assert fills["o1"]["slip_bps"] == pytest.approx(10.0)
    assert fills["o1"]["slip_usd"] == pytest.approx(4.0)
    # o2: SELL, ref = last quote before the order = 100.00, got 99.90 -> worse by 0.10 = +10 bp, 50 * 0.10 = +5.00
    assert fills["o2"]["ref"] == pytest.approx(100.0)
    assert fills["o2"]["slip_bps"] == pytest.approx(10.0)
    assert fills["o2"]["slip_usd"] == pytest.approx(5.0)
    # o3: SELL, ref 40.00, got 40.10 -> better by 0.10 = -25 bp, 60 * 0.10 = -6.00
    assert fills["o3"]["slip_bps"] == pytest.approx(-25.0)
    assert fills["o3"]["slip_usd"] == pytest.approx(-6.0)
    # total slippage 4 + 5 - 6 = 3.00 over a reference notional of 100*40 + 50*100 + 60*40 = 11400 -> 3 / 11400 = 2.63 bp
    assert day_view["slip_usd"] == pytest.approx(3.0)
    assert day_view["slip_avg_bps"] == pytest.approx(3.0 / 11400 * 1e4)


def test_states_last_decision_and_alerts(day_view):
    v = day_view
    assert row_of(v, "RRR")["kill"] is True and row_of(v, "MGM")["kill"] is False
    assert v["kill_source"] == "last decision"
    assert v["stops"] == ["A/WYNN"]
    assert row_of(v, "WYNN")["stops"] == ["A/WYNN"] and row_of(v, "MGM")["stops"] == []
    assert v["dec_ts"] == pd.Timestamp("2026-10-06T14:58:00Z")
    assert v["dec_age_min"] == pytest.approx(2.0)
    assert v["dec_n_orders"] == 1
    texts = [t for lvl, t in v["alerts"] if lvl == "crit"]
    assert any("WYNN is over its liquidity limit" in t for t in texts)
    assert not any("Kill switch" in t for t in texts)      # RRR is killed but flat: nothing to warn about


def test_html_has_the_pieces(tmp_path):
    write_jsonl(tmp_path, fake_day())
    out = tmp_path / "dash.html"
    dash.build(tmp_path, out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    assert '<meta http-equiv="refresh" content="60">' in page
    for text in ("MGM", "WYNN", "RRR", "BYD", "OVER LIMIT", "KILL ON", "A/WYNN", "Orders today", "Fills today",
                 "Positions vs liquidity limit", "last decision 2026-10-06 10:58:00 ET"):
        assert text in page
    assert "<script" not in page and "http://" not in page and "https://" not in page    # no JS, nothing from the net
    assert not (tmp_path / "dash.html.tmp").exists()                                     # temp file was renamed away


# ---------------------------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------------------------
def test_stale_decision_warns_only_while_market_is_open(tmp_path):
    lines = [{"type": "decision", "ts": "2026-10-06T14:20:00Z", "limits": {}, "targets": {}, "kill_active": {}}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    open_view = dash.build_view(records, "2026-10-06 15:00:00", kill_lookup=NO_KILL)       # 40 min old, 11:00 ET Tuesday
    assert open_view["dec_age_min"] == pytest.approx(40.0)
    assert any(lvl == "warn" and "No decision for 40 min" in t for lvl, t in open_view["alerts"])
    weekend = dash.build_view(records, "2026-10-10 15:00:00", kill_lookup=NO_KILL)         # Saturday: closed, no warning
    assert not any("No decision" in t for _, t in weekend["alerts"])
    night = dash.build_view(records, "2026-10-06 23:00:00", kill_lookup=NO_KILL)           # 19:00 ET: closed
    assert not any("No decision" in t for _, t in night["alerts"])


def test_kill_on_while_holding_is_a_critical_alert(tmp_path):
    lines = [{"type": "account", "ts": "2026-10-06T14:00:00Z", "cash": 1000.0, "positions": {"BYD": 10}},
             {"type": "quotes", "ts": "2026-10-06T14:00:00Z", "quotes": {"BYD": {"bid": 69.9, "ask": 70.1}}},
             {"type": "decision", "ts": "2026-10-06T14:59:00Z", "kill_active": {"BYD": True}, "limits": {"BYD": 5000}}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert any(lvl == "crit" and "Kill switch is ON for BYD" in t for lvl, t in v["alerts"])
    assert row_of(v, "BYD")["use"] == pytest.approx(700.0 / 5000.0)                        # 10 * 70.00 / 5000


def test_kill_switch_module_is_the_fallback_when_the_decision_has_no_flags(tmp_path):
    lines = [{"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {}}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=lambda ts: {"MGM": True, "WYNN": False, "RRR": False, "BYD": False})
    assert row_of(v, "MGM")["kill"] is True and "module" in v["kill_source"]
    v2 = dash.build_view(records, NOW, kill_lookup=NO_KILL)                                # module missing: unknown, no crash
    assert row_of(v2, "MGM")["kill"] is None
    assert "unknown" in dash.render_html(v2)


def test_gross_over_the_cap_and_position_book_mismatch(tmp_path):
    lines = [{"type": "quotes", "ts": "2026-10-06T14:00:00Z", "quotes": {"MGM": {"bid": 49.9, "ask": 50.1}}},
             {"type": "fill", "ts": "2026-10-06T14:01:00Z", "order_id": "x", "stock": "MGM", "side": "BUY", "shares": 10,
              "price": 50.0, "fee": 0},
             {"type": "account", "ts": "2026-10-06T14:05:00Z", "cash": 0.0, "positions": {"MGM": 30}},     # fills say 10
             {"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {"MGM": 100000}, "gross_cap_usd": 1000.0,
              "kill_active": {}}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert v["gross"] == pytest.approx(1500.0)                                             # 30 * 50.00 > cap 1000
    assert any(lvl == "crit" and "over the cap" in t for lvl, t in v["alerts"])
    assert any(lvl == "warn" and "differ" in t and "MGM" in t for lvl, t in v["alerts"])


# ---------------------------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------------------------
def test_bad_lines_are_skipped_and_counted_and_unknown_types_ignored(tmp_path):
    lines = [{"type": "weather", "ts": "2026-10-06T14:00:00Z", "rain": True},
             "{not json", "[1, 2, 3]", "",
             {"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {"MGM": 1000}}]
    records, bad, files = dash.load_records(write_jsonl(tmp_path, lines).parent)
    assert bad == 2 and files == ["a.jsonl"] and len(records) == 2
    assert [r["_type"] for r in records] == [None, "decision"]


def test_several_files_are_merged_in_time_order_and_epoch_times_work(tmp_path):
    epoch = int(pd.Timestamp("2026-10-06T14:00:00Z").timestamp())
    write_jsonl(tmp_path, [{"type": "decision", "ts": "2026-10-06T14:30:00Z"}], name="b.jsonl")
    write_jsonl(tmp_path, [{"kind": "decision", "ts": epoch}, {"type": "decision", "ts": epoch * 1000}], name="a.jsonl")
    records, bad, files = dash.load_records(tmp_path)
    assert files == ["a.jsonl", "b.jsonl"] and bad == 0
    assert [r["_ts"] for r in records] == [pd.Timestamp("2026-10-06T14:00:00Z")] * 2 + [pd.Timestamp("2026-10-06T14:30:00Z")]


def test_a_fill_logged_twice_counts_once(tmp_path):
    fill = {"type": "fill", "ts": "2026-10-06T14:01:00Z", "order_id": "o1", "stock": "MGM", "side": "BUY", "shares": 10,
            "price": 20.0, "fee": 1.0}
    records, _, _ = dash.load_records(write_jsonl(tmp_path, [fill, dict(fill)]).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert len(v["fills"]) == 1 and v["fees_total"] == 1.0


def test_cancelled_order_status_and_order_without_fills(tmp_path):
    lines = [{"type": "order", "ts": "2026-10-06T14:01:00Z", "order_id": "c1", "stock": "RRR", "side": "BUY", "shares": 10,
              "limit": 60.0},
             {"type": "order", "ts": "2026-10-06T14:02:00Z", "order_id": "c2", "stock": "RRR", "side": "BUY", "shares": 10,
              "limit": 60.0},
             {"type": "cancel", "ts": "2026-10-06T14:03:00Z", "order_id": "c1"}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert {o["order_id"]: o["state"] for o in v["orders"]} == {"c1": "CANCELLED", "c2": "OPEN"}


def test_other_days_are_not_in_todays_tables(tmp_path):
    lines = [{"type": "order", "ts": "2026-10-05T14:01:00Z", "order_id": "old", "stock": "RRR", "side": "BUY", "shares": 10},
             {"type": "fill", "ts": "2026-10-05T14:01:30Z", "order_id": "old", "stock": "RRR", "side": "BUY", "shares": 10,
              "price": 60.0, "fee": 1.0}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert v["orders"] == [] and v["fills"] == []
    assert v["fees_total"] == 1.0 and v["fees_today"] == 0.0                              # but the history still counts
    assert "no orders today" in dash.render_html(v)


def test_positions_and_cash_without_an_account_line_come_from_the_fills(tmp_path):
    lines = [{"type": "start", "start_cash": 1000.0},
             {"type": "quotes", "ts": "2026-10-06T14:00:00Z", "quotes": {"MGM": {"bid": 9.9, "ask": 10.1}}},
             {"type": "fill", "ts": "2026-10-06T14:01:00Z", "order_id": "a", "stock": "MGM", "side": "BUY", "shares": 20,
              "price": 10.0, "fee": 1.0}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert row_of(v, "MGM")["shares"] == 20
    assert v["cash"] == pytest.approx(799.0)                                              # 1000 - 20 * 10.00 - 1.00 fee


def test_no_quote_falls_back_to_cost_and_says_so(tmp_path):
    lines = [{"type": "fill", "ts": "2026-10-06T14:01:00Z", "order_id": "a", "stock": "WYNN", "side": "BUY", "shares": 5,
              "price": 80.0, "fee": 0.0}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    v = dash.build_view(records, NOW, kill_lookup=NO_KILL)
    assert row_of(v, "WYNN")["value"] == pytest.approx(400.0) and row_of(v, "WYNN")["unrealised"] == 0.0
    assert any("No quote for WYNN" in t for _, t in v["alerts"])


# ---------------------------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------------------------
def test_average_cost_fill_accounting():
    book = {}
    assert dash.apply_fill(book, "X", 100, 10.0) == 0                                      # open long 100 @ 10
    assert dash.apply_fill(book, "X", 100, 12.0) == 0                                      # add: avg (1000 + 1200) / 200 = 11
    assert book["X"]["avg"] == pytest.approx(11.0)
    assert dash.apply_fill(book, "X", -150, 13.0) == pytest.approx(300.0)                  # 150 * (13 - 11)
    assert dash.apply_fill(book, "X", -100, 12.0) == pytest.approx(50.0)                   # closes 50 * (12 - 11), flips short 50 @ 12
    assert book["X"]["shares"] == -50 and book["X"]["avg"] == pytest.approx(12.0)
    assert dash.apply_fill(book, "X", 50, 10.0) == pytest.approx(100.0)                    # cover: 50 * (12 - 10)
    assert book["X"]["shares"] == 0 and book["X"]["realised"] == pytest.approx(450.0)      # 300 + 50 + 100


def test_stops_hit_formats():
    assert dash.stops_hit(None) is None
    assert dash.stops_hit({"A|MGM": True, "A|WYNN": False}) == ["A/MGM"]
    assert dash.stops_hit({"A": {"MGM": True, "WYNN": False}, "C20": {"RRR": True}}) == ["A/MGM", "C20/RRR"]
    assert dash.stops_hit(["A|MGM", "B_live,WYNN"]) == ["A/MGM", "B_live/WYNN"]
    assert dash.stops_hit([{"source": "A", "stock": "BYD", "hit": True}, {"source": "A", "stock": "RRR", "hit": False}]) == ["A/BYD"]
    assert dash.stops_hit({"('A', 'MGM')": True}) == ["A/MGM"]
    assert dash.stops_hit({}) == []


def test_mark_prefers_mid_then_last():
    assert dash.mark_from_quote({"bid": 9.0, "ask": 11.0, "last": 10.5}) == 10.0
    assert dash.mark_from_quote({"bid": 0, "ask": 11.0, "last": 10.5}) == 10.5
    assert dash.mark_from_quote({"bid": 12.0, "ask": 11.0}) is None                        # crossed, no last: unusable
    assert dash.mark_from_quote({"bid": None, "ask": None, "last": float("nan")}) is None


def test_html_text_from_the_log_is_escaped(tmp_path):
    lines = [{"type": "order", "ts": "2026-10-06T14:01:00Z", "order_id": "<b>x</b>", "stock": "MGM", "side": "BUY",
              "shares": 1, "tag": "<script>alert(1)</script>"}]
    records, _, _ = dash.load_records(write_jsonl(tmp_path, lines).parent)
    page = dash.render_html(dash.build_view(records, NOW, kill_lookup=NO_KILL))
    assert "<script" not in page and "&lt;script&gt;" in page and "<b>x</b>" not in page


# ---------------------------------------------------------------------------------------------
# Bot ledger, demo, command line
# ---------------------------------------------------------------------------------------------
def test_ledger_with_rows_is_shown_and_header_only_ledger_is_not(tmp_path):
    ledger = tmp_path / "bot"
    ledger.mkdir()
    (ledger / "paper_ledger_account.csv").write_text("date,cash,equity,gross_exposure,net_exposure,net_pnl,fees_total\n",
                                                     encoding="utf-8")
    (ledger / "paper_ledger_positions.csv").write_text("", encoding="utf-8")                # zero bytes
    assert dash.read_ledger(ledger) is None
    (ledger / "paper_ledger_account.csv").write_text(
        "date,cash,equity,gross_exposure,net_exposure,net_pnl,fees_total\n2026-10-05,500,1234,800,100,34,5.5\n",
        encoding="utf-8")
    (ledger / "paper_ledger_positions.csv").write_text(
        "date,symbol,sleeve,shares,avg_cost,close_px,market_value,unrealized_pnl,realized_pnl_cum\n"
        "2026-10-05,MGM,A,10,40,41,410,10,0\n2026-10-05,WYNN,A,0,0,0,0,0,0\n", encoding="utf-8")
    led = dash.read_ledger(ledger)
    assert led["account"]["equity"] == 1234 and [p["symbol"] for p in led["positions"]] == ["MGM"]   # flat rows dropped
    out = tmp_path / "dash.html"
    dash.build(tmp_path / "nolive", out, ledger_dir=ledger, now=NOW, kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    assert "no live data yet" in page and "Bot ledger" in page and "$1,234" in page


def test_demo_page_builds(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    dash.write_demo(live, "2026-10-06 15:00:00")
    out = tmp_path / "demo.html"
    view = dash.build(live, out, ledger_dir=None, now="2026-10-06 15:00:00", kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    assert view["n_records"] == len(dash.demo_lines("2026-10-06 15:00:00"))
    assert "OVER LIMIT" in page and "KILL ON" in page and view["gross"] > 0


def test_command_line_writes_the_page(tmp_path, capsys):
    live = tmp_path / "live"
    live.mkdir()
    write_jsonl(live, fake_day())
    out = tmp_path / "x" / "dash.html"
    code = dash.main(["--live-dir", str(live), "--out", str(out), "--ledger-dir", str(tmp_path / "none"), "--now", NOW])
    assert code == 0 and out.exists()
    assert "wrote" in capsys.readouterr().out
