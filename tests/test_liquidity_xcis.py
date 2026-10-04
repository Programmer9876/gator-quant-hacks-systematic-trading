"""
Tests for the NYSE National (XCIS.TRADESBBO) top-up of the multi-venue liquidity pull (D14, FINAL-THESIS-WAVE TODO 3).

Two kinds of tests:
  * OFFLINE unit tests with a fake Databento client (no network, no money): XCIS is a 2023-03-28+ venue, its trades are
    priced (get_cost) before they are pulled, they are saved like every other venue's trades.
  * Checks on the files the real pull already wrote (read-only): every sampled day from 2023-03-28 on has an XCIS trades
    file, nothing exists before that date, the top-up was cheap, and the job stayed under its $40 cap.

Makes ZERO paid Databento requests.   Run:  python -m pytest tests/test_liquidity_xcis.py -q
"""
import pandas as pd
import pytest

import src.step3a_liquidity_pull as m
from src.config import DATA, RAW_DB
from tests.test_liquidity_pull import FakeClient, sandbox   # noqa: F401  (sandbox is a pytest fixture)

PLAN_CSV = DATA / "liquidity" / "sample_plan.csv"
SPEND_CSV = RAW_DB / "spend_log.csv"
COVERAGE = RAW_DB / "book" / "_coverage.csv"
TRADES = RAW_DB / "venue_trades"
BOOK = RAW_DB / "book"
XCIS_FIRST_DAY = "2023-03-28"


def _trade_rows(day, n=5, price=10.0):
    """Synthetic Databento trades records for one symbol (action 'T')."""
    ts = pd.Timestamp(f"{day} 09:31:00", tz="America/New_York")
    return pd.DataFrame({
        "ts_event": [ts + pd.Timedelta(seconds=10 * i) for i in range(n)], "symbol": ["MGM"] * n,
        "price": [price + 0.01 * i for i in range(n)], "size": [100 + i for i in range(n)], "action": ["T"] * n,
        "side": ["B"] * n, "flags": [0] * n})


# =================================================================== offline unit tests
def test_xcis_is_registered_as_a_2023_trades_plus_bbo_venue():
    assert m.VENUES["XCIS"] == ("XCIS.TRADESBBO", "mbp-1", XCIS_FIRST_DAY)       # trades + top of book only: no mbp-10
    assert "XCIS" in [v for tier in m.VENUE_TIERS for v in tier]
    assert "XCIS" not in m.DROP_BOOK_VENUES_IF_TIGHT            # its top-of-book costs almost nothing, never cut it
    assert "XCIS" not in m.IMBALANCE_VENUES                     # it is not a listing venue: no auctions


def test_xcis_tasks_start_on_the_first_day_databento_has_the_feed():
    plan = pd.DataFrame({"date": ["2023-03-27", "2023-03-28", "2024-06-03"]})
    trades = list(m.iter_trades_tasks(plan))
    assert ("trades", "2023-03-28", "XCIS") in trades and ("trades", "2024-06-03", "XCIS") in trades
    assert ("trades", "2023-03-27", "XCIS") not in trades
    book = list(m.iter_book_tasks(plan))
    assert ("book", "2023-03-28", "XCIS", "am", *m.AM_WINDOW) in book
    assert not any(t[2] == "XCIS" and t[1] < XCIS_FIRST_DAY for t in book)


def test_xcis_trades_are_priced_first_and_saved_like_any_venue(sandbox):
    c = FakeClient(_trade_rows("2024-06-03"), cost=0.0002)
    r = m.process_trades_task(c, "2024-06-03", "XCIS")
    assert r["status"] == "ok" and r["venue"] == "XCIS" and r["n_records"] == 5
    assert [k for k, _ in c.calls] == ["get_cost", "get_range"]            # get_cost before the paid request
    req = c.calls[1][1]
    assert req["dataset"] == "XCIS.TRADESBBO" and req["schema"] == "trades"
    assert set(req["symbols"]) == set(m.SYMBOLS)
    bars = pd.read_parquet(m.TRADES_DIR / "2024-06-03" / "XCIS_1m.parquet")
    assert bars["volume"].sum() == sum(100 + i for i in range(5))
    log = pd.read_csv(m.SPEND_LOG)
    assert list(log["request"]) == ["trades XCIS 2024-06-03"] and log["cost"].iloc[0] == pytest.approx(0.0002)


def test_xcis_trades_respect_the_job_cap(sandbox, monkeypatch):
    monkeypatch.setattr(m, "_job_spent", 39.9999)
    c = FakeClient(_trade_rows("2024-06-03"), cost=0.01)
    r = m.process_trades_task(c, "2024-06-03", "XCIS")
    assert r["status"].startswith("BUDGET_STOP")
    assert [k for k, _ in c.calls] == ["get_cost"]                           # nothing was paid


# =================================================================== the real pull (read-only)
def _plan_dates():
    return sorted(set(pd.read_csv(PLAN_CSV, dtype=str)["date"]))


def test_every_sampled_day_from_2023_03_28_has_an_xcis_trades_file_and_none_before():
    dates = _plan_dates()
    have = {p.parent.name for p in TRADES.glob("*/XCIS_1m.parquet")}
    should = {d for d in dates if d >= XCIS_FIRST_DAY}
    assert should, "no sampled day on or after 2023-03-28?"
    missing = sorted(should - have)
    assert not missing, f"XCIS trades missing for {len(missing)} sampled days: {missing[:5]}"
    assert not {d for d in have if d < XCIS_FIRST_DAY}, "XCIS file exists for a day before the feed starts"


def test_xcis_files_are_readable_and_tiny_next_to_the_big_venues():
    day = "2024-08-29"
    if not (TRADES / day / "XCIS_1m.parquet").exists():
        pytest.skip("2024-08-29 not in the sample")
    x = pd.read_parquet(TRADES / day / "XCIS_1m.parquet")
    n = pd.read_parquet(TRADES / day / "XNAS_1m.parquet")
    assert set(x.columns) >= {"symbol", "minute", "volume", "n_trades"}
    assert (x["volume"] >= 0).all() and x["volume"].sum() < n["volume"].sum()      # NYSE National is far smaller than Nasdaq


def test_xcis_ledger_rows_and_cost():
    cov = pd.read_csv(COVERAGE, dtype=str).fillna("")
    x = cov[(cov["venue"] == "XCIS") & (cov["kind"] == "trades")]
    should = [d for d in _plan_dates() if d >= XCIS_FIRST_DAY]
    assert set(x["date"]) >= set(should)
    bad = x[~x["status"].isin(["ok", "empty"]) & ~x["status"].str.contains("degraded")]
    assert bad.empty, bad.to_string()
    sp = pd.read_csv(SPEND_CSV)
    cost = sp[sp["request"].str.contains(" XCIS ")]["cost"].sum()
    assert 0 < cost < 0.5, f"XCIS top-up cost ${cost:.4f}: expected a few cents"


def test_job_total_stays_under_forty_dollars_and_project_under_125():
    sp = pd.read_csv(SPEND_CSV)
    job = sp[sp["request"].str.match(r"^(book|trades|imbalance) ")]["cost"].sum()
    assert job <= 40.0, f"job spend ${job:.2f}"
    assert sp["cost"].sum() <= 125.0
