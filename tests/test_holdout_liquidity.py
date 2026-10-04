"""
Tests for src/step3c_holdout_book_pull.py and src/step3d_holdout_liquidity.py.
No network and no money: Databento is replaced by a fake client, and every file goes to pytest's tmp_path.

Run:  python -m pytest tests/test_holdout_liquidity.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import numpy as np
import pandas as pd
import pytest

import src.step3c_holdout_book_pull as pull
import src.step3d_holdout_liquidity as liq


# ------------------------------------------------------------------ windows and UTC conversion
def _utc(w):
    return [t.strftime("%Y-%m-%d %H:%M") for t in w]


def test_windows_winter_and_summer():
    w = pull.day_windows("2025-01-02")                    # EST = UTC-5
    assert _utc(w["am"]) == ["2025-01-02 14:30", "2025-01-02 15:30"]
    assert _utc(w["pm"]) == ["2025-01-02 20:00", "2025-01-02 21:00"]
    w = pull.day_windows("2025-07-01")                    # EDT = UTC-4
    assert _utc(w["am"]) == ["2025-07-01 13:30", "2025-07-01 14:30"]
    assert _utc(w["pm"]) == ["2025-07-01 19:00", "2025-07-01 20:00"]


def test_windows_around_daylight_saving_changes():
    # US clocks: forward on 2025-03-09 and 2026-03-08, back on 2025-11-02
    assert _utc(pull.day_windows("2025-03-07")["am"])[0] == "2025-03-07 14:30"
    assert _utc(pull.day_windows("2025-03-10")["am"])[0] == "2025-03-10 13:30"
    assert _utc(pull.day_windows("2025-10-31")["am"])[0] == "2025-10-31 13:30"
    assert _utc(pull.day_windows("2025-11-03")["am"])[0] == "2025-11-03 14:30"
    assert _utc(pull.day_windows("2026-03-06")["pm"])[1] == "2026-03-06 21:00"
    assert _utc(pull.day_windows("2026-03-09")["pm"])[1] == "2026-03-09 20:00"


def test_early_close_uses_last_hour_before_1pm():
    w = pull.day_windows("2025-11-28", close_ny="13:00")   # day after Thanksgiving, EST
    assert _utc(w["pm"]) == ["2025-11-28 17:00", "2025-11-28 18:00"]
    w = pull.day_windows("2025-07-03", close_ny="13:00")   # EDT
    assert _utc(w["pm"]) == ["2025-07-03 16:00", "2025-07-03 17:00"]


def test_session_table_days_and_early_closes():
    s = pull.session_table()
    assert s["date"].iloc[0] == "2025-01-02" and s["date"].iloc[-1] == "2026-09-30"
    assert len(s) == 437
    assert set(s.loc[s.close_ny != "16:00", "date"]) == {"2025-07-03", "2025-11-28", "2025-12-24"}
    assert "2025-01-09" not in set(s["date"])              # national day of mourning, market closed
    assert "2025-07-04" not in set(s["date"]) and "2026-07-03" not in set(s["date"])


def test_tasks_cover_every_day_venue_window_once():
    s = pull.session_table().iloc[:10]
    tasks = pull.build_tasks(s)
    assert len(tasks) == 10 * 2 * 2
    assert len({(t["date"], t["venue"], t["window"]) for t in tasks}) == len(tasks)
    # spread order: the first days handled are 0, 4, 8, ... (every 4th), not 0, 1, 2
    assert tasks[0]["date"] == s["date"].iloc[0] and tasks[4]["date"] == s["date"].iloc[4]


# ------------------------------------------------------------------ walk-the-book maths on a toy book
ASK_PX, ASK_SZ = [10.10, 10.00], [100, 100]               # deliberately unsorted
BID_PX, BID_SZ = [9.90, 10.00], [100, 100]                # mid will be 10.00 with best 10.00 / 10.00 -> use mid 10


def test_walk_buy_toy():
    # $1000 buys the whole first level at 10.00
    assert liq.walk_avg_price(ASK_PX, ASK_SZ, 1000, "buy") == pytest.approx(10.0)
    # $1500 = $1000 at 10.00 (100 sh) + $500 at 10.10 (49.505 sh)
    avg = liq.walk_avg_price(ASK_PX, ASK_SZ, 1500, "buy")
    assert avg == pytest.approx(1500 / (100 + 500 / 10.10))
    assert liq.walk_cost_bps(ASK_PX, ASK_SZ, 10.0, 1500, "buy") == pytest.approx((avg / 10.0 - 1) * 1e4)
    # the book holds $1000 + $1010 = $2010: more than that cannot be filled
    assert liq.walk_avg_price(ASK_PX, ASK_SZ, 2010.01, "buy") is None
    assert liq.walk_avg_price(ASK_PX, ASK_SZ, 2010.0, "buy") == pytest.approx(2010 / 200)


def test_walk_sell_toy():
    # sells hit the highest bid first: 10.00 then 9.90
    avg = liq.walk_avg_price(BID_PX, BID_SZ, 1500, "sell")
    assert avg == pytest.approx(1500 / (100 + 500 / 9.90))
    assert liq.walk_cost_bps(BID_PX, BID_SZ, 10.0, 1500, "sell") == pytest.approx((1 - avg / 10.0) * 1e4)
    assert liq.walk_avg_price(BID_PX, BID_SZ, 5000, "sell") is None


def test_walk_ignores_empty_levels():
    assert liq.walk_avg_price([10.0, np.nan], [0, 50], 100, "buy") is None


def test_max_notional_within_cap():
    # mid 10, cap 25 bps -> accept average price up to 10.025.  Level 1: 100 sh at 10.00 ($1000). Then y extra shares at 10.10:
    # (1000 + 10.10 y) / (100 + y) = 10.025  ->  y = 2.5 / 0.075 = 33.33 shares
    got = liq.max_notional_within(ASK_PX, ASK_SZ, 10.0, 25, "buy")
    assert got == pytest.approx(1000 + 10.10 * (2.5 / 0.075))
    # and a walk of exactly that size costs exactly the cap
    assert liq.walk_cost_bps(ASK_PX, ASK_SZ, 10.0, got, "buy") == pytest.approx(25.0)
    # a cap wide enough for the whole book returns the whole book
    assert liq.max_notional_within(ASK_PX, ASK_SZ, 10.0, 500, "buy") == pytest.approx(2010.0)
    # sell side mirrors it
    gs = liq.max_notional_within(BID_PX, BID_SZ, 10.0, 25, "sell")
    assert liq.walk_cost_bps(BID_PX, BID_SZ, 10.0, gs, "sell") == pytest.approx(25.0)
    # first level already too expensive -> zero
    assert liq.max_notional_within([10.5], [100], 10.0, 25, "buy") == 0.0


def test_analyse_sample_two_venues_add_up():
    pad = lambda v: np.array(v + [np.nan] * (10 - len(v)))
    padz = lambda v: np.array(v + [0] * (10 - len(v)), dtype=float)
    # venue 0: bid 9.995 x100, ask 10.005 x100 ; venue 1: bid 9.995 x300, ask 10.02 x50   (mid = 10.00)
    bpx = np.concatenate([pad([9.995]), pad([9.995])]); bsz = np.concatenate([padz([100]), padz([300])])
    apx = np.concatenate([pad([10.005]), pad([10.02])]); asz = np.concatenate([padz([100]), padz([50])])
    res, why = liq.analyse_sample(bpx, bsz, apx, asz, np.repeat([0, 1], 10))
    assert why == "ok"
    assert res["hs_bps"] == pytest.approx(5.0)                            # half spread 0.005 on a mid of 10.00
    assert res["bid_d10"] == pytest.approx(9.995 * 400)                   # same price on both venues is added
    assert res["ask_d10"] == pytest.approx(10.005 * 100)                  # 10.02 is 20 bps away: outside 10 bps
    assert res["ask_d25"] == pytest.approx(10.005 * 100 + 10.02 * 50)
    assert res["d25_XNAS"] == pytest.approx(9.995 * 100 + 10.005 * 100)
    assert res["d25_XNYS"] == pytest.approx(9.995 * 300 + 10.02 * 50)
    assert res["fill_100k"] == 0.0                                        # the book is far thinner than $100k
    # crossed books are rejected
    bad, why = liq.analyse_sample(apx, asz, bpx, bsz, np.repeat([0, 1], 10))
    assert bad is None and why == "crossed"


# ------------------------------------------------------------------ money rules
def _fake_mbp_frame(n=3):
    """A tiny mbp-10 frame like store.to_df() returns it (after reset_index)."""
    ts = pd.to_datetime(["2025-01-02 09:30:00.100", "2025-01-02 09:30:00.900", "2025-01-02 09:30:01.500"][:n])
    df = pd.DataFrame({"ts_event": ts.tz_localize("America/New_York"), "symbol": ["MGM"] * n})
    for i in range(10):
        df[f"bid_px_{i:02d}"] = 30.0 - i * 0.01 + np.arange(n)
        df[f"ask_px_{i:02d}"] = 30.1 + i * 0.01 + np.arange(n)
        df[f"bid_sz_{i:02d}"] = 100 + np.arange(n)
        df[f"ask_sz_{i:02d}"] = 100 + np.arange(n)
    return df


class _FakeStore:
    def to_df(self, price_type="float", tz=None):
        return _fake_mbp_frame()


class _FakeClient:
    """Counts calls; every request costs `price`."""

    def __init__(self, price):
        self.price, self.get_cost_calls, self.get_range_calls = price, 0, 0
        outer = self

        class _Meta:
            def get_cost(self, **kw):
                outer.get_cost_calls += 1
                return outer.price

        class _TS:
            def get_range(self, **kw):
                outer.get_range_calls += 1
                return _FakeStore()

        self.metadata, self.timeseries = _Meta(), _TS()


def test_snapshot_keeps_last_event_per_second():
    snap = pull.to_snapshots(_fake_mbp_frame())
    assert len(snap) == 2                                    # events 1 and 2 share the 09:30:00 second
    first = snap.iloc[0]
    assert first["bid_px_00"] == pytest.approx(31.0, abs=1e-4) and first["bid_sz_00"] == 101   # the 2nd event
    assert str(snap["bid_px_00"].dtype) == "float32" and str(snap["bid_sz_00"].dtype) == "int32"


def test_budget_blocks_request_that_would_exceed(tmp_path):
    log = tmp_path / "spend_log.csv"
    b = pull.Budget(spend_log=log, job_cap=5.0, project_cap=100.0)
    b.charge("holdout_book a", 2.0)
    b.charge("holdout_book b", 2.0)
    with pytest.raises(pull.BudgetError):
        b.charge("holdout_book c", 2.0)                      # 4 + 2 > 5
    led = pd.read_csv(log)
    assert list(led.columns) == ["timestamp", "request", "cost"] and len(led) == 2   # blocked request is not logged
    assert b.job_spent == pytest.approx(4.0)
    b.charge("holdout_book d", 1.0)                          # exactly at the cap is allowed
    # a new Budget object (a rerun) starts from what the ledger already holds
    b2 = pull.Budget(spend_log=log, job_cap=5.0, project_cap=100.0)
    assert b2.job_spent == pytest.approx(5.0)
    with pytest.raises(pull.BudgetError):
        b2.charge("holdout_book e", 0.01)


def test_project_cap_also_blocks(tmp_path):
    log = tmp_path / "spend_log.csv"
    pd.DataFrame([{"timestamp": "t", "request": "book other job", "cost": 99.5}]).to_csv(log, index=False)
    b = pull.Budget(spend_log=log, job_cap=15.0, project_cap=100.0)
    assert b.job_spent == 0.0 and b.project_spent == pytest.approx(99.5)
    with pytest.raises(pull.BudgetError):
        b.charge("holdout_book x", 1.0)


def test_run_pull_stops_before_overspending_and_resumes(tmp_path):
    out, log = tmp_path / "book", tmp_path / "spend_log.csv"
    tasks = pull.build_tasks(pull.session_table().iloc[:3])             # 12 requests
    client = _FakeClient(price=1.0)
    budget = pull.Budget(spend_log=log, job_cap=4.0, project_cap=100.0)
    counts = pull.run_pull(client, tasks, budget, out_dir=out, workers=1)
    assert client.get_range_calls == 4 and budget.job_spent == pytest.approx(4.0)   # never past $4
    assert counts["ok"] == 4 and counts["skipped_after_stop"] == 8
    assert client.get_cost_calls == 5                                    # the 5th was priced (free) and refused
    assert len(pd.read_csv(log)) == 4
    assert all(r.startswith("holdout_book ") for r in pd.read_csv(log)["request"])
    assert len(list(out.glob("*.parquet"))) == 4
    # rerun with more room: the 4 finished files are skipped (no price check, no spend), the other 8 get pulled
    client2 = _FakeClient(price=1.0)
    budget2 = pull.Budget(spend_log=log, job_cap=12.0, project_cap=100.0)
    counts2 = pull.run_pull(client2, tasks, budget2, out_dir=out, workers=1)
    assert counts2["cached"] == 4 and counts2["ok"] == 8
    assert client2.get_cost_calls == 8 and client2.get_range_calls == 8
    assert budget2.job_spent == pytest.approx(12.0)


def test_pull_never_downloads_when_priced_over_budget(tmp_path):
    client = _FakeClient(price=20.0)
    budget = pull.Budget(spend_log=tmp_path / "s.csv", job_cap=15.0, project_cap=125.0)
    task = pull.build_tasks(pull.session_table().iloc[:1])[0]
    with pytest.raises(pull.BudgetError):
        pull.pull_one(client, budget, task, out_dir=tmp_path)
    assert client.get_range_calls == 0
