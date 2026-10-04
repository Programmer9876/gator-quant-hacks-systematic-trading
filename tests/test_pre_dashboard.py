"""
test_pre_dashboard.py -- independent verifier tests for src/live/dashboard.py.

Focus: the page renders with empty and with fake data, the numbers on it equal the inputs (worked out by hand below),
no secret ever reaches the page, and the slippage reference never uses a quote from after the order (no look-ahead).

Two tests are marked xfail(strict=True): they document known gaps found while verifying, so the suite stays green
today and turns red (XPASS) the moment someone fixes the gap -> then just delete the xfail mark.

Everything runs in pytest's tmp_path; nothing in results/ is read or written.
Run:  python -m pytest tests/test_pre_dashboard.py -q
"""
import json

import pandas as pd
import pytest

from src.live import dashboard as dash

NOW = "2026-10-06 15:00:00"          # 11:00 ET, Tuesday (market open)
NO_KILL = lambda ts: None           # noqa: E731
SECRET = "SEKRET-abc123-DO-NOT-SHOW"


def write_jsonl(folder, lines, name="a.jsonl"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    return path


def view_of(folder, now=NOW):
    records, bad, files = dash.load_records(folder)
    return dash.build_view(records, now, kill_lookup=NO_KILL, n_bad=bad, files=files)


def row_of(view, stock):
    return next(r for r in view["rows"] if r["stock"] == stock)


# ---------------------------------------------------------------------------------------------
# Empty data and secrets
# ---------------------------------------------------------------------------------------------
def test_empty_folder_page_has_no_js_no_net_and_no_secret(tmp_path, monkeypatch):
    # secrets in the environment must never be copied onto the page
    for name in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET", "DATABENTO_API_KEY"):
        monkeypatch.setenv(name, SECRET)
    (tmp_path / "live").mkdir()
    out = tmp_path / "dash.html"
    view = dash.build(tmp_path / "live", out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    assert view["empty"] and "no live data yet" in page
    assert SECRET not in page
    assert "<script" not in page.lower() and "http://" not in page and "https://" not in page


def test_secret_fields_in_the_log_are_not_shown(tmp_path):
    # a careless writer puts credentials on the account line: the page shows cash and positions only
    lines = [{"type": "account", "ts": "2026-10-06T14:00:00Z", "cash": 1000.0, "positions": {},
              "app_key": SECRET, "app_secret": SECRET, "account_id": SECRET, "token": SECRET},
             {"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {}, "kill_active": {},
              "params": {"api_key": SECRET}}]
    write_jsonl(tmp_path / "live", lines)
    out = tmp_path / "dash.html"
    dash.build(tmp_path / "live", out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    assert SECRET not in page
    assert "$1,000" in page                                                  # but the cash is there


def test_a_half_written_last_line_does_not_break_the_page(tmp_path):
    lines = [{"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {"MGM": 1000}, "kill_active": {}},
             '{"type": "fill", "ts": "2026-10-06T14:59:30Z", "stock": "MG']          # crash mid-write
    write_jsonl(tmp_path / "live", lines)
    out = tmp_path / "dash.html"
    view = dash.build(tmp_path / "live", out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    assert view["n_bad"] == 1 and view["n_records"] == 1
    assert "Live / paper dashboard" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Numbers equal the inputs (a short over two days, no account line, so everything comes from fills)
# ---------------------------------------------------------------------------------------------
def two_day_short():
    """
    start cash 10,000
    2026-10-05  SELL 100 RRR @ 60.00 fee 1.00     (yesterday)
    2026-10-06  BUY   40 RRR @ 58.00 fee 0.40     (today) -> realised 40 * (60 - 58) = 80.00
    latest quote RRR 58.98 / 59.02 -> mid 59.00
    cash   = 10000 + 6000 - 1 - 2320 - 0.40 = 13678.60
    shares = -60, value = -60 * 59 = -3540, gross 3540, net -3540
    equity = 13678.60 - 3540 = 10138.60
    unrealised = -60 * (59 - 60) = +60.00
    P&L after fees = 80 + 60 - 1.40 = 138.60  (= equity - start cash, the cross-check)
    realised today after today's fees = 80 - 0.40 = 79.60
    """
    return [{"type": "start", "start_cash": 10000.0},
            {"type": "fill", "ts": "2026-10-05T15:00:00Z", "order_id": "s1", "stock": "RRR", "side": "SELL",
             "shares": 100, "price": 60.0, "fee": 1.0},
            {"type": "fill", "ts": "2026-10-06T14:10:00Z", "order_id": "b1", "stock": "RRR", "side": "BUY",
             "shares": 40, "price": 58.0, "fee": 0.4},
            {"type": "quotes", "ts": "2026-10-06T14:50:00Z", "quotes": {"RRR": {"bid": 58.98, "ask": 59.02}}},
            {"type": "decision", "ts": "2026-10-06T14:58:00Z", "limits": {"RRR": 5000.0}, "kill_active": {},
             "gross_cap_usd": 20000.0}]


def test_two_day_short_numbers_by_hand(tmp_path):
    write_jsonl(tmp_path, two_day_short())
    v = view_of(tmp_path)
    r = row_of(v, "RRR")
    assert r["shares"] == -60
    assert r["value"] == pytest.approx(-3540.0)
    assert r["use"] == pytest.approx(3540.0 / 5000.0)
    assert r["realised"] == pytest.approx(80.0) and r["unrealised"] == pytest.approx(60.0)
    assert v["cash"] == pytest.approx(13678.60)
    assert v["gross"] == pytest.approx(3540.0) and v["net"] == pytest.approx(-3540.0)
    assert v["long"] == 0 and v["short"] == pytest.approx(3540.0)
    assert v["equity"] == pytest.approx(10138.60)
    assert v["pnl_total"] == pytest.approx(138.60)
    assert v["pnl_total"] == pytest.approx(v["equity"] - 10000.0)              # accounting identity
    assert v["realised_today"] == pytest.approx(80.0) and v["fees_today"] == pytest.approx(0.4)
    assert v["pnl_realised_today"] == pytest.approx(79.60)
    assert [f["order_id"] for f in v["fills"]] == ["b1"]                         # yesterday's fill is not in today's table


def test_two_day_short_numbers_on_the_page(tmp_path):
    write_jsonl(tmp_path / "live", two_day_short())
    out = tmp_path / "dash.html"
    dash.build(tmp_path / "live", out, ledger_dir=None, now=NOW, kill_lookup=NO_KILL)
    page = out.read_text(encoding="utf-8")
    for text in ("$13,679",            # cash (rounded to dollars)
                 "$10,139",            # equity
                 "-$3,540",            # net exposure and the RRR value
                 "+$138.60",           # P&L after fees
                 "+$79.60",            # realised today
                 "71% of $5,000",      # RRR bar: 3540 / 5000
                 "18% of the $20,000 cap",  # gross 3540 / 20000 = 17.7%
                 "SHORT"):
        assert text in page, text


# ---------------------------------------------------------------------------------------------
# No look-ahead in the slippage reference
# ---------------------------------------------------------------------------------------------
def test_reference_price_never_uses_a_quote_after_the_order(tmp_path):
    lines = [{"type": "quotes", "ts": "2026-10-06T14:00:00Z", "quotes": {"MGM": {"bid": 39.99, "ask": 40.01}}},
             {"type": "order", "ts": "2026-10-06T14:01:00Z", "order_id": "o1", "stock": "MGM", "side": "BUY",
              "shares": 10, "limit": 41.0},
             {"type": "quotes", "ts": "2026-10-06T14:02:00Z", "quotes": {"MGM": {"bid": 44.99, "ask": 45.01}}},
             {"type": "fill", "ts": "2026-10-06T14:03:00Z", "order_id": "o1", "stock": "MGM", "side": "BUY",
              "shares": 10, "price": 40.04, "fee": 0.0}]
    write_jsonl(tmp_path, lines)
    v = view_of(tmp_path)
    f = v["fills"][0]
    assert f["ref"] == pytest.approx(40.0)                                     # the 14:00 mid, not the 14:02 one
    assert f["slip_bps"] == pytest.approx(10.0)                                # (40.04 - 40) / 40 * 1e4
    assert v["orders"][0]["ref"] == pytest.approx(40.0)
    assert row_of(v, "MGM")["mark"] == pytest.approx(45.0)                     # but the mark is the latest quote


def test_order_with_no_earlier_quote_has_no_reference(tmp_path):
    lines = [{"type": "order", "ts": "2026-10-06T14:01:00Z", "order_id": "o1", "stock": "MGM", "side": "SELL",
              "shares": 10},
             {"type": "quotes", "ts": "2026-10-06T14:02:00Z", "quotes": {"MGM": {"bid": 44.99, "ask": 45.01}}},
             {"type": "fill", "ts": "2026-10-06T14:03:00Z", "order_id": "o1", "stock": "MGM", "side": "SELL",
              "shares": 10, "price": 45.0, "fee": 0.0}]
    write_jsonl(tmp_path, lines)
    v = view_of(tmp_path)
    assert v["fills"][0]["ref"] is None and v["fills"][0]["slip_bps"] is None and v["slip_avg_bps"] is None


# ---------------------------------------------------------------------------------------------
# The real kill-switch module plugs in (K3) -- read-only, skipped if it cannot load its data
# ---------------------------------------------------------------------------------------------
def test_default_kill_lookup_returns_flags_for_the_four_stocks():
    flags = dash.default_kill_lookup(pd.Timestamp(NOW, tz="UTC"))
    if flags is None:
        pytest.skip("src.mft.kill_switch not usable here")
    assert set(dash.STOCKS) <= set(flags) and all(isinstance(x, bool) for x in flags.values())


# ---------------------------------------------------------------------------------------------
# Known gaps (xfail strict): delete the mark when fixed
# ---------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="GAP: a held position with no quote and no fills is valued as nothing "
                                       "(left out of gross/equity/cap check) without a no-price alert")
def test_held_position_without_any_price_raises_an_alert(tmp_path):
    lines = [{"type": "account", "ts": "2026-10-06T14:00:00Z", "cash": 1000.0, "positions": {"MGM": 40}},
             {"type": "decision", "ts": "2026-10-06T14:59:00Z", "limits": {"MGM": 100.0}, "kill_active": {},
              "gross_cap_usd": 500.0}]
    write_jsonl(tmp_path, lines)
    v = view_of(tmp_path)
    assert row_of(v, "MGM")["shares"] == 40
    # today: gross 0, equity = cash 1000, limit use n/a; the only alert is the indirect "positions differ from
    # fills" one, which does not say that the position has no price and is left out of gross and equity
    assert any("MGM" in t and ("quote" in t.lower() or "price" in t.lower()) for _, t in v["alerts"])


@pytest.mark.xfail(strict=True, reason="INTEGRATION GAP: src/live/loop.py writes kind='step' lines with positions/cash/"
                                       "kill/inventory/fills nested in the step and kind='halt' lines; the dashboard "
                                       "shows such a log as FLAT, cash n/a, limits n/a, no halt")
def test_reads_the_step_and_halt_lines_that_loop_py_writes(tmp_path):
    # the shape of one record as src/live/loop.py LiveLoop.step / _halt write it (trimmed to the fields that matter)
    lines = [{"kind": "step", "ts": "2026-10-06T10:30:00-04:00", "n": 1, "mode": "paper", "notes": [], "errors": [],
              "positions": {"MGM": 1000.0, "WYNN": 0.0, "RRR": 0.0, "BYD": 0.0}, "cash": 960000.0,
              "quotes": {"MGM": {"bid": 40.0, "ask": 40.02, "ts": "2026-10-06T14:30:00+00:00", "problem": ""}},
              "equity": 1000010.0, "kill": {"MGM": True, "WYNN": False, "RRR": False, "BYD": False},
              "inventory": {"limits": {"MGM": 50000.0}, "targets": {"MGM": 0.0}},
              "fills": [{"order_id": "x1", "stock": "MGM", "side": "BUY", "shares": 1000, "price": 40.0, "fee": 1.0,
                         "ts": "2026-10-06T14:29:00+00:00"}]},
             {"kind": "halt", "ts": "2026-10-06T10:30:01-04:00", "reason": "kill_switch", "detail": "active for MGM",
              "mode": "paper"}]
    write_jsonl(tmp_path, lines)
    v = view_of(tmp_path)
    mgm = row_of(v, "MGM")
    assert mgm["shares"] == 1000 and v["cash"] == 960000.0
    assert mgm["limit"] == 50000.0 and mgm["kill"] is True
    assert any("halt" in t.lower() or "kill" in t.lower() for _, t in v["alerts"])
