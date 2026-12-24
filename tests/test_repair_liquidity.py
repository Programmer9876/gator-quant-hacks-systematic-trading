"""
Repairs of the spread study and of the half-spreads version 2 is charged (findings LSM-1 to LSM-7 of the audit).
Everything here is invented data: no network, no private file. The databento library is not needed.
"""
import importlib
import multiprocessing
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

from src import step3b_liquidity_analysis as step3b, step3c_holdout_book_pull as step3c, step3e_fullday_liquidity as step3e
from src.mft import costs, data

DAYS = pd.to_datetime(["2018-06-01", "2018-09-03", "2019-02-01", "2020-03-16"])
NEW = {"fh": [20.0, 30.0, 25.0, 90.0], "qhs_1000_bps": [10.0, 14.0, 12.0, 40.0], "qhs_1025_bps": [8.0, 9.0, 10.0, 30.0],
       "qhs_1530_bps": [4.0, 5.0, 6.0, 9.0]}


@pytest.fixture
def pull(monkeypatch):
    """step3a_liquidity_pull with an empty stand-in for the databento library."""
    if "databento" not in sys.modules:
        monkeypatch.setitem(sys.modules, "databento", types.ModuleType("databento"))
    module = importlib.import_module("src.step3a_liquidity_pull")
    yield module
    if not hasattr(sys.modules["databento"], "Historical"):              # the next test file must not find the stand-in
        sys.modules.pop("src.step3a_liquidity_pull", None)


def samples(values, stocks=data.STOCKS):
    ords = (DAYS - data.EPOCH).days.to_numpy("int64")
    return {s: pd.DataFrame({"ord": ords, **values}) for s in stocks}


def detail(**extra):
    """liquidity_daily_detail.csv as step3b writes it."""
    rows = {"date": DAYS.strftime("%Y-%m-%d"), "period": "dev", "qhs_fh_bps": NEW["fh"], "qhs_close_bps": [3.0, 3.0, 4.0, 6.0], **extra}
    return pd.concat([pd.DataFrame({"symbol": s, **rows}) for s in data.STOCKS])


# ---------------------------------------------------------------------------------------------
# LSM-1, LSM-2  the half-spread an order pays
# ---------------------------------------------------------------------------------------------
def test_the_curve_is_the_mean_at_the_fill_times_of_the_days_before():
    p = costs._build_pit(samples(NEW))["MGM"]
    for k in range(4):                                                      # was: medians of the whole first hour and of 15:59
        curve = p["curves"][k]
        assert curve[[0, 1, 2, 12]] == pytest.approx([np.mean(v[:k + 1]) for v in NEW.values()])
        assert np.diff(np.log(curve[2:])) == pytest.approx(np.full(10, np.log(curve[12] / curve[2]) / 10))      # even steps in between


def test_a_later_sample_day_changes_no_earlier_curve():
    changed = {k: v[:2] + [v[2] * 7, v[3] / 5] for k, v in NEW.items()}
    a, b = (costs._build_pit(samples(v))["BYD"]["curves"] for v in (NEW, changed))
    assert np.array_equal(a[:2], b[:2]) and not np.isclose(a[2:], b[2:]).any()


def test_the_columns_are_used_when_they_exist_and_named_when_not(tmp_path, monkeypatch):
    monkeypatch.setattr(costs, "TABLES", tmp_path)
    f = tmp_path / "liquidity_daily_detail.csv"
    detail(**{k: v for k, v in NEW.items() if k != "fh"}).to_csv(f, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = costs._build_pit(costs._dev_samples())["RRR"]
    assert got["curves"][-1][1] == pytest.approx(np.mean(NEW["qhs_1000_bps"]))
    detail().to_csv(f, index=False)                                         # the owner's table of today
    with pytest.warns(RuntimeWarning, match="step3b_liquidity_analysis"):
        old = costs._build_pit(costs._dev_samples())["RRR"]
    assert old["curves"][-1][[0, 12]] == pytest.approx([27.5, 3.5])         # medians, as before
    assert old["curves"][-1][6] == pytest.approx(27.5 * (3.5 / 27.5) ** (5.5 / 11.5))


def test_the_profile_of_2025_charges_the_mean_and_not_the_median(tmp_path, monkeypatch):
    monkeypatch.setattr(costs, "TABLES", tmp_path)
    prof = pd.DataFrame([{"symbol": s, "bucket": b, "hs_bps_median": 5.0, "hs_bps_fill_mean": 6.0 + b} for s in data.STOCKS for b in range(13)])
    prof.to_csv(tmp_path / "liquidity_fullday_profile.csv", index=False)
    assert costs._profile_fullday()["WYNN"].tolist() == [6.0 + b for b in range(13)]
    prof.drop(columns="hs_bps_fill_mean").to_csv(tmp_path / "liquidity_fullday_profile.csv", index=False)
    with pytest.warns(RuntimeWarning, match="step3e_fullday_liquidity"):
        assert costs._profile_fullday()["WYNN"].tolist() == [5.0] * 13


def test_the_measuring_programs_look_at_the_minutes_after_the_fill():
    start = {"am": 9 * 3600 + 1800, "pm": 15 * 3600 + 1800}
    want = {"1000": (36000, 36300), "1025": (37500, 37800), "1530": (55800, 56100)}
    for window, marks in step3b.FILL_MARKS.items():
        for name, sl in marks.items():
            t = start[window] + step3b.PROFILE_IDX[window][sl]
            assert len(t) == 5 and want[name][0] <= t.min() and t.max() < want[name][1], name


def test_the_profile_table_holds_the_mean_over_days():
    days = pd.DataFrame({"date": ["d1", "d2", "d3"], "close_ny": ["16:00", "16:00", "13:00"]})
    base = {"symbol": "MGM", "bucket": 1, "n_minutes": 30, "valid_share": 1.0, "d10": 1.0, "d25": 1.0, "vol_usd_30min": 1.0}
    prof = pd.DataFrame([{**base, "date": d, "hs_bps": h, "hs_fill": f} for d, h, f in (("d1", 2.0, 3.0), ("d2", 4.0, 9.0), ("d3", 50.0, 99.0))])
    (row,) = step3e.summarise_profile(prof, days).to_dict("records")
    assert row["hs_bps_fill_mean"] == 6.0 and row["hs_bps_median"] == 3.0   # the early-close day is left out of both


# ---------------------------------------------------------------------------------------------
# LSM-3  a crossed book is marked whatever its row says already
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("status,changes", [("ok", True), ("ERROR: missing symbols ['RRR', 'WYNN']", True), ("ERROR: 504 timeout", False)])
def test_a_crossed_book_is_marked_after_the_missing_symbols_were(status, changes, tmp_path, pull):
    (tmp_path / "2018-06-01").mkdir()
    book = pd.DataFrame({"symbol": ["MGM", "BYD"] * 10, "bid_px_00": [10.0] * 16 + [11.0] * 4, "ask_px_00": 10.5})
    book.to_parquet(tmp_path / "2018-06-01" / "XNYS_am_1s.parquet")
    cov = tmp_path / "_coverage.csv"
    pd.DataFrame([{"date": "2018-06-01", "venue": "XNYS", "window": "am", "kind": "book", "n_records": 20, "status": status}]).to_csv(cov, index=False)
    assert pull.flag_crossed_books_in_coverage(tmp_path, cov) == int(changes)
    now = pd.read_csv(cov)["status"][0]
    assert now.startswith("ERROR: crossed top-of-book 20.0%") and now.endswith("missing symbols ['RRR', 'WYNN']") if changes else now == status
    assert pull.flag_crossed_books_in_coverage(tmp_path, cov) == 0          # a second run changes nothing


# ---------------------------------------------------------------------------------------------
# LSM-4  one spending cap for programs that run at the same time
# ---------------------------------------------------------------------------------------------
def test_two_programs_cannot_spend_the_same_dollars(tmp_path):
    log = tmp_path / "spend_log.csv"
    a, b = (step3c.Budget(log, job_cap=15.0, project_cap=20.0, prefix=p) for p in ("one", "two"))
    a.charge("one 1", 12.0)
    with pytest.raises(step3c.BudgetError, match="project"):
        b.charge("two 1", 9.0)                                              # was: $21 spent under a cap of $20
    b.charge("two 2", 8.0)
    assert pd.read_csv(log)["cost"].tolist() == [12.0, 8.0]


def test_the_older_pull_program_reads_the_ledger_again_too(tmp_path, monkeypatch, pull):
    log = tmp_path / "spend_log.csv"
    for name, value in {"SPEND_LOG": log, "JOB_BUDGET_USD": 40.0, "DB_BUDGET_USD": 20.0, "_job_spent": 0.0, "_project_spent": 0.0}.items():
        monkeypatch.setattr(pull, name, value)
    client = types.SimpleNamespace(metadata=types.SimpleNamespace(get_cost=lambda **k: 9.0))
    step3c.Budget(log, job_cap=15.0, project_cap=20.0, prefix="other").charge("other 1", 12.0)
    with pytest.raises(pull.BudgetError, match="PROJECT"):
        pull.spend(client, "a request", {})
    assert len(pd.read_csv(log)) == 1


def _spender(log, i):
    budget = step3c.Budget(log, job_cap=1e9, project_cap=30.0, prefix="x")
    for k in range(25):
        try:
            budget.charge(f"x {i} {k}", 1.0)
        except step3c.BudgetError:
            break


def test_many_programs_at_once_stop_at_the_cap(tmp_path):
    log = tmp_path / "spend_log.csv"
    jobs = [multiprocessing.get_context("spawn").Process(target=_spender, args=(log, i)) for i in range(3)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(120)
    led = pd.read_csv(log)
    assert led["cost"].sum() == 30.0 and list(led.columns) == ["timestamp", "request", "cost"]


# ---------------------------------------------------------------------------------------------
# LSM-6, LSM-7  the crosses in the hourly volumes, prints at the middle
# ---------------------------------------------------------------------------------------------
def test_both_crosses_are_taken_out_before_volume_is_scaled_up():
    # lit: 100 opening cross + 100 in the rest of the first hour + 700 + 100 closing cross; one more share off-exchange for two lit ones
    day = {"vol_complete": True, "yf_volume": 1400.0, "lit_rth_shares": 1000.0, "lit_fh_shares": 200.0, "lit_lh_shares": 300.0, "close_cross_shares": 100.0,
           "fh_price": 1.0, "lh_price": 1.0, "close_cross_price": 1.0, "open_cross_price": 1.0, "first_bar_listing_shares": 150.0,
           "close_imb_paired_shares": 100.0, **{f"vol_{v}": 0.0 for v in step3b.VENUE_ORDER}}
    d = step3b.add_volume_shares(pd.DataFrame([{**day, "open_cross_shares": 100.0}, {**day, "open_cross_shares": np.nan}]))
    assert d["fh_cons_shares_est"].tolist() == pytest.approx([100 / 800 * 1200 + 100, 200 / 900 * 1300])     # was: 288.9 on both days
    assert d["lh_cons_shares_est"].tolist() == pytest.approx([200 / 800 * 1200 + 100, 200 / 900 * 1300 + 100])
    assert d["open_cross_known"].tolist() == [True, False]


def test_a_print_at_the_middle_counts_as_zero(monkeypatch):
    t0 = pd.Timestamp("2024-01-10 15:59:40", tz="America/New_York")
    ns = np.array([t0.tz_convert("UTC").as_unit("ns").value - 10 ** 9])
    quotes = {"MGM": {"XNYS": (ns, np.array([40.00]), np.array([40.02]))}}
    prints = pd.DataFrame({"ts_event": [t0, t0], "symbol": "MGM", "price": [40.01, 40.02], "size": [300, 100], "side": ["N", "B"]})
    got = step3b.effective_spread_stats("2024-01-10", quotes, {"XNYS": prints})["MGM"]
    half = 0.01 / 40.01 * 1e4
    assert got["n_prints"] == 2 and got["eff_bps_sizew"] == pytest.approx(half / 4)                          # was: the middle print left out
