"""
Tests for the 2026-10-03 CRASH REPAIR of src/step3a_liquidity_pull.py (job "liquidity_repair").

Background (docs/incidents/2026-10-03_memory_crash.md, results/crash_audit/REPORT.md D2-D4): the laptop ran out
of memory at 06:56 while the multi-venue liquidity pull was running. Only the pull's MAIN thread writes the
coverage ledger (data/raw/databento/book/_coverage.csv); when it died the worker threads kept finishing queued
tasks, so 16 trades files were written (and paid for) with no ledger row, and a resumed run would have skipped
them as "cached" without ever logging them.  What was fixed, and is tested here:
  1. a resumed run LOGS cached files that have no ledger row (rows rebuilt from the files);
  2. backfill_coverage_from_files() / --backfill-coverage-only does the same for the whole disk, no network;
  3. the pool is 3 workers (was 6) and a dying main loop cancels the queued tasks instead of letting them run on;
  4. ledger rewrites are atomic and an unterminated last line cannot swallow the next row;
  5. dedupe_coverage_rows() keeps the last row of each task (a failed task that was pulled again).

OFFLINE: a fake Databento client (no network, no money) and the `sandbox` fixture, which redirects every output
path and counter into pytest's tmp_path.  The few "real data" tests only READ the project's files.

Run:  python -m pytest tests/test_liquidity_pull_repair.py -q
"""
import sys
import threading
import time

import pandas as pd
import pyarrow.parquet as pq
import pytest

import src.step3a_liquidity_pull as m
from src.config import RAW_DB, TZ
# the fake client, its store, the synthetic mbp-10 row and the sandbox fixture are shared with the main test file
from tests.test_liquidity_pull import FakeClient, _Store, _book_row, sandbox  # noqa: F401  (sandbox = pytest fixture)

DAY = "2024-01-10"
PLAN = pd.DataFrame({"date": [DAY]})
# trades files written 06:56:20-06:56:49 on 2026-10-03 by workers that outlived the dead main thread
CRASH_ORPHANS = [("2023-03-29", "EDGA"),
                 ("2023-04-03", "BATS"), ("2023-04-03", "BATY"), ("2023-04-03", "EDGA"), ("2023-04-03", "EDGX"),
                 ("2023-04-26", "BATS"), ("2023-04-26", "BATY"), ("2023-04-26", "EDGA"), ("2023-04-26", "EDGX"),
                 ("2023-04-28", "BATS"), ("2023-04-28", "BATY"), ("2023-04-28", "EDGA"), ("2023-04-28", "EDGX"),
                 ("2023-05-01", "BATS"), ("2023-05-01", "EDGA"), ("2023-05-01", "EDGX")]


def _trades_df():
    """7 raw records: 6 trades ('T') and one order-book add ('A') that the pull must not count."""
    ts = ["09:30:00.1", "09:30:30", "09:31:10", "15:59:40", "16:00:00.0", "16:03:00", "10:00:00"]
    return pd.DataFrame({
        "ts_event": [pd.Timestamp(f"{DAY} {t}", tz=TZ) for t in ts], "symbol": "BYD",
        "price": [60.0, 61.0, 59.5, 62.0, 62.5, 63.0, 60.0], "size": [100, 200, 50, 10, 5000, 1, 10],
        "action": ["T"] * 6 + ["A"], "side": "N", "flags": 0})


def _imbalance_df():
    return pd.DataFrame({"ts_event": [pd.Timestamp(f"{DAY} 15:50:0{i}", tz=TZ) for i in range(3)],
                         "symbol": "MGM", "ref_price": [42.1, 42.2, 42.3], "paired_qty": [10, 20, 30]})


def _crash_orphan(venue="XNYS"):
    """What the crash left behind: a paid, fully written trades pair and NO ledger row."""
    r = m.process_trades_task(FakeClient(_trades_df()), DAY, venue)
    assert r["status"] == "ok" and r["n_records"] == 6
    assert not m.COVERAGE_CSV.exists()        # the main thread never logged it
    return r


# =================================================================== 1. resume logs cached files with no ledger row
def test_resume_logs_a_cached_trades_pair_that_has_no_ledger_row(sandbox):
    _crash_orphan("XNYS")
    c = FakeClient(pd.DataFrame())
    m.run_pull(c, PLAN)                                   # the resumed run (51 tasks for one day since NYSE National was added)
    cov = pd.read_csv(m.COVERAGE_CSV)
    row = cov[(cov["kind"] == "trades") & (cov["venue"] == "XNYS")]
    assert len(row) == 1
    assert row["n_records"].iloc[0] == 6 and row["status"].iloc[0] == "ok" and row["window"].iloc[0] == "rth"
    assert len(cov) == 51                                  # every task has exactly one row
    # ...and it was recovered from the files, NOT pulled (and paid for) again
    pulled = [kw for k, kw in c.calls if k == "get_range" and kw["schema"] == "trades"]
    assert all(kw["dataset"] != "XNYS.PILLAR" for kw in pulled)


def test_resume_does_not_log_a_cached_task_twice(sandbox):
    c = FakeClient(pd.DataFrame())
    m.run_pull(c, PLAN)
    n_first = len(pd.read_csv(m.COVERAGE_CSV))
    c2 = FakeClient(pd.DataFrame())
    m.run_pull(c2, PLAN)                                   # everything cached and already logged
    assert len(pd.read_csv(m.COVERAGE_CSV)) == n_first == 51
    assert c2.calls == []                                  # nothing priced, nothing pulled


def test_resume_does_not_log_a_half_written_pair_it_repulls_it(sandbox):
    _crash_orphan("XNYS")
    (m.TRADES_DIR / DAY / "XNYS_auction.parquet").write_bytes(b"PAR1 truncated")     # killed mid-write
    c = FakeClient(_trades_df())
    m.run_pull(c, PLAN)
    assert any(k == "get_range" and kw["dataset"] == "XNYS.PILLAR" and kw["schema"] == "trades" for k, kw in c.calls)
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert len(cov[(cov["kind"] == "trades") & (cov["venue"] == "XNYS")]) == 1


# =================================================================== 2. backfill from the files (no network)
def test_backfill_rebuilds_trades_rows_with_exact_n_records(sandbox):
    _crash_orphan("XNYS")
    m.process_trades_task(FakeClient(pd.DataFrame()), DAY, "XNAS")                     # an EMPTY pull: both files, 0 rows
    rows = m.backfill_coverage_from_files()
    got = {r["venue"]: r for r in rows}
    assert set(got) == {"XNYS", "XNAS"}
    assert got["XNYS"]["n_records"] == 6 and got["XNYS"]["status"] == "ok"             # 'A' record not counted
    assert got["XNAS"]["n_records"] == 0 and got["XNAS"]["status"] == "empty"
    assert all(r["kind"] == "trades" and r["window"] == "rth" and r["date"] == DAY for r in rows)
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert list(cov.columns) == ["date", "venue", "window", "kind", "n_records", "status"]    # same 6 columns, same order
    assert len(cov) == 2


def test_backfill_is_idempotent_and_leaves_logged_rows_alone(sandbox):
    _crash_orphan("XNYS")
    m._log_coverage({"date": DAY, "venue": "XNAS", "window": "rth", "kind": "trades", "n_records": 999, "status": "ok"})
    m.process_trades_task(FakeClient(_trades_df()), DAY, "XNAS")                       # has a (different) ledger row already
    assert len(m.backfill_coverage_from_files()) == 1                                  # only XNYS was missing
    assert m.backfill_coverage_from_files() == []                                      # second call: nothing to do
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert len(cov) == 2 and cov.loc[cov["venue"] == "XNAS", "n_records"].iloc[0] == 999   # existing row untouched


def test_backfill_skips_incomplete_pairs(sandbox):
    _crash_orphan("XNYS")
    (m.TRADES_DIR / DAY / "XNYS_auction.parquet").unlink()                              # only the bars file survived
    assert m.backfill_coverage_from_files() == []
    assert not m.COVERAGE_CSV.exists()


def test_backfill_covers_imbalance_and_book_too(sandbox):
    m.process_imbalance_task(FakeClient(_imbalance_df()), DAY, "XNYS", "pm", *m.IMB_PM_WINDOW)
    m.process_book_task(FakeClient(pd.DataFrame([_book_row(f"{DAY} 09:30:00.5", "MGM")])), DAY, "XNAS", "am", *m.AM_WINDOW)
    m.process_book_task(FakeClient(pd.DataFrame()), DAY, "XNAS", "pm", *m.PM_WINDOW)   # empty book pull
    got = {(r["kind"], r["venue"], r["window"]): r for r in m.backfill_coverage_from_files()}
    assert got[("imbalance", "XNYS", "pm")]["n_records"] == 3 and got[("imbalance", "XNYS", "pm")]["status"] == "ok"
    # only 1-second snapshots are kept for book, so the raw record count cannot be recovered: -1 = unknown
    assert got[("book", "XNAS", "am")]["n_records"] == -1 and got[("book", "XNAS", "am")]["status"] == "ok"
    assert got[("book", "XNAS", "pm")]["n_records"] == 0 and got[("book", "XNAS", "pm")]["status"] == "empty"
    assert len(got) == 3


def test_cli_backfill_flag_works_without_a_client(sandbox, monkeypatch, capsys):
    _crash_orphan("XNYS")
    monkeypatch.setattr(sys, "argv", ["step3a_liquidity_pull", "--backfill-coverage-only"])
    monkeypatch.setattr(m.db, "Historical", lambda **kw: pytest.fail("--backfill-coverage-only must not open a client"))
    m.main()
    assert "Backfilled 1 coverage row" in capsys.readouterr().out
    assert len(pd.read_csv(m.COVERAGE_CSV)) == 1


# =================================================================== 3. memory: 3 workers, queued tasks cancelled
class _SlowClient(FakeClient):
    """get_range sleeps briefly and records how many calls overlap."""

    def __init__(self, delay=0.1):
        super().__init__(pd.DataFrame())
        self.active = self.peak = 0
        self._lock = threading.Lock()
        outer = self

        class _TS:
            def get_range(self, **kw):
                with outer._lock:
                    outer.active += 1
                    outer.peak = max(outer.peak, outer.active)
                time.sleep(delay)
                with outer._lock:
                    outer.active -= 1
                return _Store(outer.df)

        self.timeseries = _TS()


def test_pool_runs_at_most_three_tasks_at_once(sandbox):
    """MAX_WORKERS 6 -> 3: a busy book task holds ~0.2-0.6 GB and six at once (plus other jobs) is what the 4 GB
    memory guard exists to stop."""
    assert m.MAX_WORKERS == 3
    c = _SlowClient()
    m.run_pull(c, PLAN)
    assert 2 <= c.peak <= 3, c.peak                         # it does run in parallel, but never more than 3 wide


def test_main_loop_dying_cancels_the_queued_tasks(sandbox, monkeypatch):
    """06:56 crash: the main loop died ('OSError: [WinError 1450] Insufficient system resources' in time.sleep) but
    the pool kept running ALL queued tasks - 16 paid pulls nobody logged.  Now only the tasks already running finish."""
    gate = threading.Event()

    class _Blocking(FakeClient):
        def __init__(self):
            super().__init__(pd.DataFrame())
            outer = self

            class _TS:
                def get_range(self, **kw):
                    gate.wait(timeout=3.0)                   # hold the running tasks so the rest stay queued
                    return _Store(outer.df)

            self.timeseries = _TS()

    def dead_sleep(_seconds):
        raise OSError(1450, "Insufficient system resources exist to complete the requested service")

    monkeypatch.setattr(time, "sleep", dead_sleep)
    c = _Blocking()
    with pytest.raises(OSError):
        m.run_pull(c, PLAN)
    started = [k for k, _ in c.calls if k == "get_cost"]
    assert len(started) <= m.MAX_WORKERS, f"{len(started)} tasks ran after the main loop died"


# =================================================================== 4. ledger writes are safe
def test_log_coverage_survives_an_unterminated_last_line(sandbox):
    m.COVERAGE_CSV.write_bytes(b"date,venue,window,kind,n_records,status\r\n2024-01-10,XNAS,am,book,5,ok")   # no final newline
    m._log_coverage({"date": DAY, "venue": "XNYS", "window": "am", "kind": "book", "n_records": 7, "status": "ok"})
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert cov["venue"].tolist() == ["XNAS", "XNYS"] and cov["n_records"].tolist() == [5, 7]


def test_log_coverage_creates_the_header_for_a_missing_or_empty_file(sandbox):
    m._log_coverage({"date": DAY, "venue": "XNYS", "window": "am", "kind": "book", "n_records": 7, "status": "ok"})
    m.COVERAGE_CSV.write_bytes(b"")
    m._log_coverage({"date": DAY, "venue": "XNYS", "window": "pm", "kind": "book", "n_records": 8, "status": "ok"})
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert list(cov.columns) == ["date", "venue", "window", "kind", "n_records", "status"] and len(cov) == 1


def test_flag_functions_rewrite_the_ledger_atomically(sandbox, monkeypatch):
    """reconcile/flag rewrite the whole ledger; they must go through a temp file + os.replace so a kill mid-write cannot
    leave a half-written _coverage.csv.  No temp file may be left behind either."""
    m.process_book_task(FakeClient(pd.DataFrame([_book_row(f"{DAY} 09:30:00.5", "MGM")])), DAY, "XNYS", "am", *m.AM_WINDOW)
    m._log_coverage({"date": DAY, "venue": "XNYS", "window": "am", "kind": "book", "n_records": 1, "status": "ok"})
    before = m.COVERAGE_CSV.read_bytes()
    replaced = []
    real_replace = m.os.replace
    monkeypatch.setattr(m.os, "replace", lambda src, dst: (replaced.append((str(src), str(dst))), real_replace(src, dst))[1])
    assert m.reconcile_coverage_symbol_gaps() == 1           # only MGM present -> 3 symbols missing
    assert m.COVERAGE_CSV.read_bytes() != before
    assert "missing symbols" in pd.read_csv(m.COVERAGE_CSV)["status"].iloc[0]
    assert len(replaced) == 1 and replaced[0][1] == str(m.COVERAGE_CSV) and replaced[0][0].endswith(".tmp")
    assert sorted(p.name for p in m.COVERAGE_CSV.parent.glob("_coverage*")) == ["_coverage.csv"]


def test_a_kill_while_rewriting_the_ledger_leaves_the_old_ledger_intact(sandbox, monkeypatch):
    """Simulates the process dying half-way through writing the new ledger: the OLD ledger must be untouched."""
    _ledger([(DAY, "XNAS", "am", "book", 5, "ERROR: x"), (DAY, "XNAS", "am", "book", 5, "ok"), (DAY, "XNYS", "am", "book", 6, "ok")])
    before = m.COVERAGE_CSV.read_bytes()
    real_to_csv = pd.DataFrame.to_csv

    def dying_to_csv(self, path_or_buf=None, *a, **kw):
        real_to_csv(self.iloc[:1], path_or_buf, *a, **kw)    # one row gets written ...
        raise KeyboardInterrupt                              # ... then the process is killed

    with monkeypatch.context() as mp:                        # (a nested scope: do not undo the sandbox fixture's patches)
        mp.setattr(pd.DataFrame, "to_csv", dying_to_csv)
        with pytest.raises(KeyboardInterrupt):
            m.dedupe_coverage_rows()
    assert m.COVERAGE_CSV.read_bytes() == before
    assert len(pd.read_csv(m.COVERAGE_CSV)) == 3


# =================================================================== 5. dedupe (a failed task that was pulled again)
def _ledger(rows):
    for r in rows:
        m._log_coverage(dict(zip(["date", "venue", "window", "kind", "n_records", "status"], r)))


def test_dedupe_keeps_the_last_row_of_each_task_and_the_order(sandbox):
    _ledger([(DAY, "EDGA", "rth", "trades", 0, "ERROR: BentoServerError: 504 The remote gateway timed out."),
             (DAY, "XNAS", "am", "book", 50, "ok"),
             (DAY, "BATY", "rth", "trades", 0, "ERROR: MemoryError: "),
             (DAY, "XNAS", "am", "book", 50, "ok"),                # exact repeat (the 2020-01-31 case)
             (DAY, "EDGA", "rth", "trades", 321, "ok"),            # the retry that worked
             (DAY, "BATY", "rth", "trades", 0, "BUDGET_STOP: x")])
    assert m.dedupe_coverage_rows() == 3
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert cov["venue"].tolist() == ["XNAS", "EDGA", "BATY"]       # relative order of the surviving (last) rows
    assert cov["status"].tolist() == ["ok", "ok", "BUDGET_STOP: x"] and cov["n_records"].tolist() == [50, 321, 0]
    assert m.dedupe_coverage_rows() == 0                           # idempotent
    assert sorted(p.name for p in m.COVERAGE_CSV.parent.glob("_coverage*")) == ["_coverage.csv"]


def test_cli_dedupe_flag_works_without_a_client(sandbox, monkeypatch, capsys):
    _ledger([(DAY, "XNAS", "am", "book", 5, "ERROR: x"), (DAY, "XNAS", "am", "book", 5, "ok")])
    monkeypatch.setattr(sys, "argv", ["step3a_liquidity_pull", "--dedupe-coverage-only"])
    monkeypatch.setattr(m.db, "Historical", lambda **kw: pytest.fail("--dedupe-coverage-only must not open a client"))
    m.main()
    assert "Removed 1 " in capsys.readouterr().out
    assert pd.read_csv(m.COVERAGE_CSV)["status"].tolist() == ["ok"]


# =================================================================== 6. book task still reports the raw record count
def test_book_task_n_records_is_still_the_raw_record_count(sandbox):
    rows = [_book_row(f"{DAY} 09:30:0{i}.5", "MGM") for i in range(5)]
    r = m.process_book_task(FakeClient(pd.DataFrame(rows)), DAY, "XNAS", "am", *m.AM_WINDOW)
    assert r["status"] == "ok" and r["n_records"] == 5


# =================================================================== 7. main() end to end on fakes
def test_main_full_pull_flow_on_a_fake_client(sandbox, monkeypatch, capsys):
    """The paid pull is resumed by a LATER job, so run every step of main() once here with the network faked (no money):
    repairs, pricing, STEP 2b backfill, STEP 3 pull, STEP 3b dedupe, STEP 4-6 ledger flags.  An earlier run left (a) a failed
    XNYS trades row with no files and (b) a finished but never-logged XNAS trades pair: the first is pulled again and only
    its last row stays, the second is logged from its files and is NOT pulled (or paid for) again."""
    c = FakeClient(pd.DataFrame(), cost=0.0001)
    plan = PLAN.assign(day_type="entry", reason="test", year=2024)
    _ledger([(DAY, "XNYS", "rth", "trades", 0, "ERROR: MemoryError: ")])
    m.process_trades_task(FakeClient(_trades_df()), DAY, "XNAS")
    monkeypatch.setattr(sys, "argv", ["step3a_liquidity_pull", "--time-budget-min", "5"])
    monkeypatch.setattr(m.db, "Historical", lambda **kw: c)
    monkeypatch.setattr(m, "databento_key", lambda: "fake-key")
    monkeypatch.setattr(m, "build_sample_plan", lambda: plan)
    monkeypatch.setattr(m, "price_and_maybe_shrink", lambda client, p: (p, {"grand_total": 0.0}, (), []))
    m.main()
    out = capsys.readouterr().out
    for step in ("STEP 0:", "STEP 0b", "STEP 1", "STEP 2:", "STEP 2b", "STEP 3:", "STEP 3b", "STEP 4", "STEP 5", "STEP 6"):
        assert step in out, step
    assert "Pull finished" in out and "<=3 workers" in out
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert len(cov) == 51 and not cov.duplicated(["kind", "venue", "date", "window"]).any()
    xnys = cov[(cov["kind"] == "trades") & (cov["venue"] == "XNYS")]
    assert xnys["status"].tolist() == ["empty"]                   # the retry replaced the failed attempt
    xnas = cov[(cov["kind"] == "trades") & (cov["venue"] == "XNAS")]
    assert xnas["n_records"].tolist() == [6] and xnas["status"].tolist() == ["ok"]
    assert not any(k == "get_range" and kw["dataset"] == "XNAS.ITCH" and kw["schema"] == "trades" for k, kw in c.calls)


# =================================================================== 8. the real ledger after the repair (read-only)
def _real_ledger():
    return pd.read_csv(m.COVERAGE_CSV)


def test_real_n_records_rebuild_matches_the_ledger_on_logged_rows():
    """The backfill rebuilds trades n_records as sum(n_trades) of the 1-minute bars.  Checked against rows the pull itself
    logged: all 722 matched exactly on 2026-10-03 (here a spread sample of 80 to stay fast)."""
    cov = _real_ledger()
    ok = cov[(cov["kind"] == "trades") & (cov["status"] == "ok")]
    orphans = set(CRASH_ORPHANS)
    ok = ok[[(d, v) not in orphans for d, v in zip(ok["date"], ok["venue"])]]
    sample = ok.iloc[:: max(1, len(ok) // 80)]
    assert len(sample) >= 60
    for r in sample.itertuples():
        rebuilt = m._coverage_row_from_files("trades", r.date, r.venue, "rth")
        assert rebuilt is not None and rebuilt["n_records"] == r.n_records and rebuilt["status"] == "ok", r


def test_real_16_crash_orphans_are_logged_with_their_true_counts():
    cov = _real_ledger()
    t = cov[cov["kind"] == "trades"].set_index(["date", "venue"])
    for d, v in CRASH_ORPHANS:
        rows = t.loc[[(d, v)]]
        assert len(rows) == 1, (d, v, len(rows))
        n_files = int(pd.read_parquet(RAW_DB / "venue_trades" / d / f"{v}_1m.parquet", columns=["n_trades"])["n_trades"].sum())
        status = rows["status"].iloc[0]
        assert rows["n_records"].iloc[0] == n_files, (d, v)
        assert status in ("ok", "empty") or status.startswith("ERROR: databento dataset_condition degraded"), (d, v, status)


def test_real_every_finished_task_on_disk_has_a_ledger_row():
    """After the repair no finished (all files readable) task on disk is missing from _coverage.csv.  This is the invariant
    the crash broke; if a future crash breaks it again, run `python -m src.step3a_liquidity_pull --backfill-coverage-only`."""
    cov = _real_ledger()
    keys = set(zip(cov["kind"], cov["venue"], cov["date"], cov["window"]))
    missing = []

    def settled(path):
        """A pull that is running right now may have written a file a moment before it logs the row: ignore files
        younger than 2 minutes (the crash orphans were hours old)."""
        return time.time() - path.stat().st_mtime > 120

    for p in sorted(RAW_DB.glob("venue_trades/*/*_1m.parquet")):
        venue, d = p.stem.split("_")[0], p.parent.name
        if settled(p) and m._parquet_ok(p) and m._parquet_ok(p.with_name(f"{venue}_auction.parquet")) \
                and ("trades", venue, d, "rth") not in keys:
            missing.append(("trades", d, venue))
    for p in sorted(RAW_DB.glob("book/*/*_1s.parquet")):
        venue, window = p.stem.split("_")[:2]
        if settled(p) and m._parquet_ok(p) and m._parquet_ok(p.with_name(f"{venue}_{window}_keyminute.parquet")) \
                and ("book", venue, p.parent.name, window) not in keys:
            missing.append(("book", p.parent.name, venue, window))
    for p in sorted(RAW_DB.glob("imbalance/*/*.parquet")):
        venue, window = p.stem.split("_")[:2]
        if settled(p) and m._parquet_ok(p) and ("imbalance", venue, p.parent.name, window) not in keys:
            missing.append(("imbalance", p.parent.name, venue, window))
    assert missing == [], f"{len(missing)} finished tasks have no ledger row, e.g. {missing[:5]}"


def test_real_ledger_repeats_are_harmless():
    """Rows that repeat a task are either exact repeats (2020-01-31 was queued twice in run 1) or an earlier failed attempt
    followed by a later row - so dedupe_coverage_rows() (keep last) can never discard a good row for a bad one."""
    cov = _real_ledger()
    for key, g in cov.groupby(["kind", "venue", "date", "window"]):
        if len(g) == 1:
            continue
        exact = len(g.drop_duplicates()) == 1
        earlier_failed = g["status"].iloc[:-1].str.startswith(("ERROR", "BUDGET_STOP")).all()
        assert exact or earlier_failed, (key, g.to_dict("records"))
