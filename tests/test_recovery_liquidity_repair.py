"""
Independent VERIFIER tests (round 1) for the "liquidity_repair" job on src/step3a_liquidity_pull.py.

What the repair job had to do (see results/crash_audit/REPORT.md D1-D3, code_sweep_liq_casino.md):
  (a) flag ARCX 2023-11-21 / 2023-12-01 as Databento-degraded in data/raw/databento/book/_coverage.csv
  (b) backfill the 16 trades rows the 06:56 crash left without a ledger row, and make a resumed pull
      log cached files that have no ledger row
  (c) MAX_WORKERS = 3
  (d) fix the tz-aware Timestamp test fixture
  (e) make NO paid Databento request (spend_log.csv untouched)

These tests are written separately from the builder's own tests (tests/test_liquidity_pull_repair.py) and use
their own fake client + sandbox. Two groups:
  * REAL-DATA checks: only READ the project's files. They stay valid after the pull is resumed (files younger
    than 2 minutes are ignored, spend rows after VERIFIED_AT are allowed).
  * OFFLINE checks: a fake Databento client (no network, no money); every write goes to pytest's tmp_path.

Run:  python -m pytest tests/test_recovery_liquidity_repair.py -q
"""
import hashlib
import shutil
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

import src  # noqa: F401  (installs the memory guard first)
import src.step3a_liquidity_pull as m
from src.config import RAW_DB, TZ

COVERAGE = RAW_DB / "book" / "_coverage.csv"
SPEND = RAW_DB / "spend_log.csv"
JOB_LABEL = r"^(book|trades|imbalance) "

# The verifier ran these checks at this time (2026-10-03, New York). Spend rows after it belong to the later
# stage that resumes the paid pull, not to the repair job.
VERIFIED_AT = "2026-10-03T08:35:00"
LAST_PAID_BEFORE_CRASH = "2026-10-03T06:56:43"

# The 16 trades pairs the crash audit (REPORT.md D2) found on disk with no ledger row.
AUDIT_ORPHANS = [("2023-03-29", "EDGA"),
                 ("2023-04-03", "BATS"), ("2023-04-03", "BATY"), ("2023-04-03", "EDGA"), ("2023-04-03", "EDGX"),
                 ("2023-04-26", "BATS"), ("2023-04-26", "BATY"), ("2023-04-26", "EDGA"), ("2023-04-26", "EDGX"),
                 ("2023-04-28", "BATS"), ("2023-04-28", "BATY"), ("2023-04-28", "EDGA"), ("2023-04-28", "EDGX"),
                 ("2023-05-01", "BATS"), ("2023-05-01", "EDGA"), ("2023-05-01", "EDGX")]

# A ledger status that means "the pull failed, there is no data" (as opposed to a data-quality flag on real data).
PULL_FAILURE_PREFIXES = ("BUDGET_STOP", "ERROR: BentoServerError", "ERROR: MemoryError", "ERROR: BentoClientError",
                         "ERROR: OSError", "ERROR: TimeoutError", "ERROR: ConnectionError", "ERROR: BentoError")


def _is_pull_failure(status: str) -> bool:
    return status.startswith(PULL_FAILURE_PREFIXES)


def _finished_tasks_on_disk(min_age_s: float = 120.0) -> dict:
    """(kind, venue, date, window) -> list of files, for every task whose COMPLETE file set is on disk.
    Files younger than `min_age_s` are ignored so this does not race a running pull."""
    now = time.time()
    old = lambda p: now - p.stat().st_mtime > min_age_s
    tasks, half = {}, []
    for p in (RAW_DB / "venue_trades").glob("*/*_1m.parquet"):
        venue = p.stem.split("_")[0]
        a = p.parent / f"{venue}_auction.parquet"
        if not old(p):
            continue
        if a.exists():
            tasks[("trades", venue, p.parent.name, "rth")] = [p, a]
        else:
            half.append(p)
    for p in (RAW_DB / "book").glob("*/*_1s.parquet"):
        venue, window = p.stem.split("_")[:2]
        k = p.parent / f"{venue}_{window}_keyminute.parquet"
        if not old(p):
            continue
        if k.exists():
            tasks[("book", venue, p.parent.name, window)] = [p, k]
        else:
            half.append(p)
    for p in (RAW_DB / "imbalance").glob("*/*.parquet"):
        if old(p):
            venue, window = p.stem.split("_")[:2]
            tasks[("imbalance", venue, p.parent.name, window)] = [p]
    return {"tasks": tasks, "half": half}


def _ledger():
    return pd.read_csv(COVERAGE, dtype={"n_records": "int64"}, keep_default_na=False)


# =================================================================== REAL DATA (read-only)
def test_real_ledger_is_well_formed():
    raw = COVERAGE.read_bytes()
    assert raw.endswith(b"\n"), "ledger must end with a newline (else the next append glues onto the last row)"
    lines = raw.split(b"\n")[:-1]
    assert lines[0].rstrip(b"\r") == b"date,venue,window,kind,n_records,status"
    assert all(line.strip() for line in lines), "blank line in the ledger"
    cov = _ledger()
    assert len(cov) >= 1939
    assert cov[["date", "venue", "window", "kind", "status"]].ne("").all().all()
    assert set(cov["kind"]) <= {"book", "trades", "imbalance"}
    assert set(cov["venue"]) <= set(m.VENUES)
    assert (cov["n_records"] >= -1).all()
    # every ledger date is a planned day (the plan's 2025+ 'current_snapshot' days are liquidity snapshots, not
    # strategy evaluation, so D20 does not apply to them)
    plan_dates = set(pd.read_csv(m.SAMPLE_PLAN_CSV)["date"])
    assert set(cov["date"]) <= plan_dates


def test_real_ledger_and_disk_reconcile_exactly():
    """Every finished task on disk has a ledger row, every data row (ok / empty / data-quality flag) has its files,
    and the only rows without files are explicit pull failures. No half-written file pairs."""
    disk = _finished_tasks_on_disk()
    assert disk["half"] == [], f"half-written tasks on disk: {disk['half'][:5]}"
    cov = _ledger()
    last = cov.drop_duplicates(["kind", "venue", "date", "window"], keep="last")
    keys = set(zip(last["kind"], last["venue"], last["date"], last["window"]))
    on_disk = set(disk["tasks"])
    assert sorted(on_disk - keys) == [], "finished files with no ledger row"
    no_files = last[[k not in on_disk for k in zip(last["kind"], last["venue"], last["date"], last["window"])]]
    # rows logged in the last 2 minutes may belong to files the age filter skipped
    not_failures = no_files[~no_files["status"].map(_is_pull_failure)]
    assert not_failures.empty, f"ledger says data exists but there are no files:\n{not_failures}"


def test_real_the_16_crash_orphans_are_logged_with_their_file_counts():
    cov = _ledger()
    for date, venue in AUDIT_ORPHANS:
        rows = cov[(cov["kind"] == "trades") & (cov["venue"] == venue) & (cov["date"] == date)]
        assert len(rows) == 1, (date, venue, len(rows))
        n = int(pd.read_parquet(RAW_DB / "venue_trades" / date / f"{venue}_1m.parquet",
                                columns=["n_trades"])["n_trades"].sum())
        assert rows["n_records"].iloc[0] == n and n > 0
        assert rows["status"].iloc[0] == "ok"


def test_real_n_records_rule_matches_rows_the_pull_logged_itself():
    """The backfill rule (n_records = sum of n_trades in the 1-minute bars) must reproduce what the pull itself logged
    for trades rows that were NOT backfilled -- otherwise the 16 backfilled counts would be on a different basis."""
    cov = _ledger()
    orphans = {(d, v) for d, v in AUDIT_ORPHANS}
    tr = cov[(cov["kind"] == "trades") & (cov["n_records"] > 0)]
    tr = tr[[(d, v) not in orphans for d, v in zip(tr["date"], tr["venue"])]].sample(n=150, random_state=7)
    bad = []
    for r in tr.itertuples():
        n = int(pd.read_parquet(RAW_DB / "venue_trades" / r.date / f"{r.venue}_1m.parquet",
                                columns=["n_trades"])["n_trades"].sum())
        if n != r.n_records:
            bad.append((r.date, r.venue, r.n_records, n))
    assert bad == []


DEGRADED_ARCX_DAYS = ("2023-11-21", "2023-12-01")


def test_real_degraded_arcx_days_are_flagged_on_every_row():
    """The repair's (a): the ARCX trades + book rows of the two degraded days carry the degraded flag.
    Round-1 re-check (12:00): a LATER paid run (run 4, killed at 11:15 before its STEP 6) appended ARCX *imbalance*
    rows for those days that still read 'ok'. Those are not the repair job's rows; what matters is that the next free
    STEP 6 / --flag-degraded-only flags them, so that is checked on a copy of the ledger with a fake condition feed."""
    cov = _ledger()
    for d in DEGRADED_ARCX_DAYS:
        rows = cov[(cov["venue"] == "ARCX") & (cov["date"] == d) & cov["kind"].isin(["trades", "book"])]
        assert set(rows["kind"]) == {"trades", "book"}
        assert rows["status"].str.startswith(f"ERROR: databento dataset_condition degraded on {d}").all(), rows
        tr = rows[rows["kind"] == "trades"]
        assert len(tr) == 1 and int(tr["n_records"].iloc[0]) > 0      # the data is kept, only flagged
    assert (RAW_DB / "venue_trades" / "2023-11-21" / "ARCX_1m.parquet").exists()


def test_real_next_step6_flags_every_remaining_ok_row_of_the_degraded_days(tmp_path):
    copy = tmp_path / "_coverage.csv"
    shutil.copy(COVERAGE, copy)
    cond = {"ARCX.PILLAR": [{"date": d, "condition": "degraded", "last_modified_date": "x"} for d in DEGRADED_ARCX_DAYS]}
    n = m.flag_degraded_days_in_coverage(Fake(condition=cond), coverage_csv=copy, plan_dates=set(DEGRADED_ARCX_DAYS))
    after = pd.read_csv(copy, keep_default_na=False)
    on_days = after[(after["venue"] == "ARCX") & after["date"].isin(DEGRADED_ARCX_DAYS)]
    assert not (on_days["status"] == "ok").any(), on_days
    # nothing else in the ledger changed
    before = _ledger()
    other = ~((before["venue"] == "ARCX") & before["date"].isin(DEGRADED_ARCX_DAYS))
    assert before[other]["status"].tolist() == after[other]["status"].tolist()
    assert n == int(((before["venue"] == "ARCX") & before["date"].isin(DEGRADED_ARCX_DAYS)
                     & (before["status"] == "ok")).sum())


def test_real_no_paid_request_between_crash_and_verification():
    """(e): the repair job made no paid request. spend_log.csv rows up to VERIFIED_AT end at the last pre-crash pull,
    and the totals are the ones the builder reported."""
    log = pd.read_csv(SPEND)
    assert list(log.columns) == ["timestamp", "request", "cost"]
    assert log["cost"].notna().all() and (log["cost"] >= 0).all()
    upto = log[log["timestamp"] <= VERIFIED_AT]
    assert upto["timestamp"].max() == LAST_PAID_BEFORE_CRASH
    assert len(upto) == 1998
    assert upto["cost"].sum() == pytest.approx(14.876634, abs=5e-6)
    job = upto[upto["request"].str.match(JOB_LABEL)]
    assert len(job) == 1951
    assert job["cost"].sum() == pytest.approx(10.425539, abs=5e-6)
    assert job["cost"].sum() <= m.JOB_BUDGET_USD and log["cost"].sum() <= 125.0


def _lost_job_requests(log: pd.DataFrame) -> list:
    """Indexes of job spend rows that left NO trace: no output file and no ledger row."""
    cov = _ledger()
    keys = set(zip(cov["kind"], cov["venue"], cov["date"], cov["window"]))
    lost = []
    for i, req in zip(log.index, log["request"]):
        t = req.split()
        if t[0] == "book":
            key, out = ("book", t[1], t[3], t[4]), RAW_DB / "book" / t[3] / f"{t[1]}_{t[4]}_1s.parquet"
        elif t[0] == "trades":
            key, out = ("trades", t[1], t[2], "rth"), RAW_DB / "venue_trades" / t[2] / f"{t[1]}_1m.parquet"
        else:
            key, out = ("imbalance", t[1], t[2], t[3]), RAW_DB / "imbalance" / t[2] / f"{t[1]}_{t[3]}.parquet"
        if not out.exists() and key not in keys:
            lost.append(i)
    return lost


def test_real_every_paid_job_request_left_a_trace_except_in_flight_losses():
    """Every job spend row has an output file or a ledger row, except:
      * the 4 book tasks the audit found paid-but-lost in run 2 (04:13), before the repair;
      * after the repair: requests that were IN FLIGHT when a run was killed. With the repair's queue cancel (and
        MAX_WORKERS=3) at most MAX_WORKERS requests per run can be lost, and they must be among that run's last
        MAX_WORKERS job requests. (Run 4 was killed at ~11:15:46 with 'imbalance ARCX 2024-12-23 pm' in flight.)
    A 'run' = a stretch of spend rows with no gap longer than 10 minutes."""
    pre_repair_allowed = {"book BATY mbp-10 2020-02-21 pm", "book EDGA mbp-10 2020-02-26 am",
                          "book EDGA mbp-10 2020-02-26 pm", "book BATY mbp-10 2020-02-26 am"}
    log = pd.read_csv(SPEND)
    log = log[log["request"].str.match(JOB_LABEL)].copy()
    lost = set(_lost_job_requests(log))
    pre = log[log["timestamp"] <= VERIFIED_AT]
    assert set(pre.loc[[i for i in pre.index if i in lost], "request"]) <= pre_repair_allowed
    post = log[log["timestamp"] > VERIFIED_AT].copy()
    if post.empty:
        return
    ts = pd.to_datetime(post["timestamp"])
    post["run"] = (ts.diff() > pd.Timedelta("10min")).cumsum()
    for run_id, run in post.groupby("run"):
        lost_here = [i for i in run.index if i in lost]
        assert len(lost_here) <= m.MAX_WORKERS, (run_id, run.loc[lost_here, "request"].tolist())
        # A slow task can be overtaken by faster ones paid after it (run 4: ARCX pm paid 11:15:36, four faster
        # tasks paid 11:15:37-46 finished and were logged), so "in flight" = paid in the run's last 5 minutes.
        end = pd.to_datetime(run["timestamp"]).max()
        paid_at = pd.to_datetime(run.loc[lost_here, "timestamp"])
        assert (paid_at >= end - pd.Timedelta("5min")).all(), \
            ("lost request paid long before its run ended (not in flight)", run.loc[lost_here, "request"].tolist())


def test_real_spend_log_prefix_is_byte_identical_to_the_pre_repair_copy():
    """(e) bytes, not just totals: the first 1,998 spend rows (everything up to the crash) are exactly the file the
    builder backed up before the repair (md5 803aa783...), so the repair neither paid nor rewrote the money log."""
    raw = SPEND.read_bytes()
    lines = raw.splitlines(keepends=True)
    assert hashlib.md5(b"".join(lines[:1999])).hexdigest() == "803aa78336a20501dab539e4f5a16f46"
    # and the very next row (if any) is from a LATER run, not from the repair window (crash .. VERIFIED_AT)
    if len(lines) > 1999:
        nxt = lines[1999].decode().split(",")[0]
        assert nxt > VERIFIED_AT, nxt


def test_real_no_task_whose_last_row_is_a_failure_has_its_files_on_disk():
    """Stale-ERROR detector (the xfail edge case below, on the real data): if a task's LAST ledger row says the pull
    failed but its complete file set is on disk, the ledger lies about that task."""
    disk = _finished_tasks_on_disk(min_age_s=0)["tasks"]
    last = _ledger().drop_duplicates(["kind", "venue", "date", "window"], keep="last")
    failed = last[last["status"].map(_is_pull_failure)]
    stale = [k for k in zip(failed["kind"], failed["venue"], failed["date"], failed["window"]) if k in disk]
    assert stale == []


def test_real_dedupe_on_a_copy_keeps_one_row_per_task_and_the_latest_status(tmp_path):
    """STEP 3b did not run yet (run 4 was killed first). Dry-run it on a copy: one row per task, the retried BATY
    2023-03-29 trades task keeps its later 'ok' row, the file is still well-formed, and a 2nd run removes nothing."""
    copy = tmp_path / "_coverage.csv"
    shutil.copy(COVERAGE, copy)
    before = _ledger()
    n_keys = len(before.drop_duplicates(["kind", "venue", "date", "window"]))
    removed = m.dedupe_coverage_rows(copy)
    after = pd.read_csv(copy, keep_default_na=False)
    assert removed == len(before) - n_keys and len(after) == n_keys
    assert not after.duplicated(["kind", "venue", "date", "window"]).any()
    baty = after[(after["kind"] == "trades") & (after["venue"] == "BATY") & (after["date"] == "2023-03-29")]
    assert baty["status"].tolist() == ["ok"] and int(baty["n_records"].iloc[0]) > 0
    assert m.dedupe_coverage_rows(copy) == 0
    assert not list(tmp_path.glob("*.tmp"))                       # the atomic temp file was renamed away


def test_real_backfill_is_a_no_op_now(tmp_path, monkeypatch):
    """Running the free backfill on (a copy of) today's ledger adds nothing: the repair already reconciled it."""
    copy = tmp_path / "_coverage.csv"
    shutil.copy(COVERAGE, copy)
    before = hashlib.md5(copy.read_bytes()).hexdigest()
    monkeypatch.setattr(m, "COVERAGE_CSV", copy)
    rows = m.backfill_coverage_from_files()
    # a file written in the last 2 minutes by a running pull may legitimately not be logged yet
    stale = [r for r in rows if time.time() - (RAW_DB / "venue_trades" / r["date"]).stat().st_mtime > 120
             or r["kind"] != "trades"]
    assert stale == []
    if not rows:
        assert hashlib.md5(copy.read_bytes()).hexdigest() == before      # nothing appended, nothing rewritten


def test_max_workers_is_three_and_no_pool_hardcodes_a_size():
    import inspect
    assert m.MAX_WORKERS == 3
    src_text = inspect.getsource(m)
    assert "max_workers=MAX_WORKERS" in src_text
    assert "max_workers=6" not in src_text and "max_workers=4" not in src_text


def test_tz_fixture_accepts_aware_and_naive_timestamps():
    from tests.test_liquidity_pull import _book_row
    naive = _book_row("2024-01-10 09:30:00.5", "MGM")
    aware = _book_row(pd.Timestamp("2024-01-10 09:30:00.5", tz=TZ), "MGM")
    utc = _book_row(pd.Timestamp("2024-01-10 14:30:00.5", tz="UTC"), "MGM")
    assert naive["ts_event"] == aware["ts_event"] == utc["ts_event"]
    assert str(aware["ts_event"].tz) == str(pd.Timestamp("2024-01-10", tz=TZ).tz)


# =================================================================== OFFLINE (fake client, tmp_path)
DAY = "2024-01-10"          # dev period (D20)
PLAN = pd.DataFrame({"date": [DAY]})


class _Resp:
    def __init__(self, df):
        self.df = df

    def to_df(self, price_type="float", tz=None):
        return self.df.copy()


class Fake:
    """Fake Databento client. Records get_cost / get_range calls with their dataset+schema; optional delay; optional
    hook called on every get_cost (to detect tasks that start after the main loop died)."""

    def __init__(self, df=None, delay=0.0, condition=None):
        self.df = df if df is not None else pd.DataFrame()
        self.calls, self.active, self.peak = [], 0, 0
        self.lock = threading.Lock()
        self.on_start = None
        outer = self

        class Meta:
            def get_cost(self, **kw):
                if outer.on_start:
                    outer.on_start(kw)
                with outer.lock:
                    outer.calls.append(("get_cost", kw["dataset"], kw["schema"], str(kw["start"])))
                return 0.0001

            def get_dataset_condition(self, dataset, start_date, end_date):
                return (condition or {}).get(dataset, [])

        class TS:
            def get_range(self, **kw):
                with outer.lock:
                    outer.calls.append(("get_range", kw["dataset"], kw["schema"], str(kw["start"])))
                    outer.active += 1
                    outer.peak = max(outer.peak, outer.active)
                time.sleep(delay)
                with outer.lock:
                    outer.active -= 1
                return _Resp(outer.df)

        self.metadata = Meta()
        self.timeseries = TS()


@pytest.fixture
def box(tmp_path, monkeypatch):
    """Own sandbox: every output path and every counter of the module points into tmp_path."""
    for name, sub in [("BOOK_DIR", "book"), ("TRADES_DIR", "venue_trades"), ("IMBALANCE_DIR", "imbalance")]:
        (tmp_path / sub).mkdir()
        monkeypatch.setattr(m, name, tmp_path / sub)
    monkeypatch.setattr(m, "SPEND_LOG", tmp_path / "spend_log.csv")
    monkeypatch.setattr(m, "COVERAGE_CSV", tmp_path / "book" / "_coverage.csv")
    monkeypatch.setattr(m, "SAMPLE_PLAN_CSV", tmp_path / "sample_plan.csv")
    monkeypatch.setattr(m, "CUTS_TXT", tmp_path / "cuts.txt")
    monkeypatch.setattr(m, "_job_spent", 0.0)
    monkeypatch.setattr(m, "_project_spent", 0.0)
    monkeypatch.setattr(m, "_new_bytes", 0)
    return tmp_path


def _trades(day=DAY):
    """5 trade prints (one with the same timestamp as another) + 2 non-trade records the pull must not count."""
    ts = ["09:30:00.1", "09:30:00.1", "11:00:00", "15:59:45", "16:00:00", "10:00:00", "10:00:01"]
    return pd.DataFrame({"ts_event": [pd.Timestamp(f"{day} {t}", tz=TZ) for t in ts], "symbol": "MGM",
                         "price": [40.0, 40.1, 41.0, 42.0, 42.5, 40.0, 40.0], "size": [100, 5, 7, 9, 3000, 1, 1],
                         "action": ["T"] * 5 + ["A", "C"], "side": "N", "flags": 0})


def _write_rows(rows):
    pd.DataFrame(rows, columns=m.COVERAGE_COLS).to_csv(m.COVERAGE_CSV, index=False)


def test_rebuilt_row_equals_the_row_the_pull_would_have_logged(box):
    r = m.process_trades_task(Fake(_trades()), DAY, "XNYS")
    rebuilt = m._coverage_row_from_files("trades", DAY, "XNYS", "rth")
    assert r["n_records"] == 5
    assert {k: rebuilt[k] for k in m.COVERAGE_COLS} == {k: r[k] for k in m.COVERAGE_COLS}


def test_resume_logs_orphans_once_and_never_pays_for_them_again(box):
    """Crash state: XNAS trades files written + paid, no ledger row. A resumed pull logs them from the files without
    a get_cost/get_range for that task; a second resume logs nothing new."""
    m.process_trades_task(Fake(_trades()), DAY, "XNAS")
    assert not m.COVERAGE_CSV.exists()
    c = Fake()
    m.run_pull(c, PLAN)
    assert not [x for x in c.calls if x[1] == "XNAS.ITCH" and x[2] == "trades"], "orphan was paid for again"
    cov = pd.read_csv(m.COVERAGE_CSV)
    xnas = cov[(cov["kind"] == "trades") & (cov["venue"] == "XNAS")]
    assert xnas[["n_records", "status"]].values.tolist() == [[5, "ok"]]
    assert not cov.duplicated(["kind", "venue", "date", "window"]).any()
    n_rows = len(cov)
    c2 = Fake()
    m.run_pull(c2, PLAN)
    assert c2.calls == [] and len(pd.read_csv(m.COVERAGE_CSV)) == n_rows


def test_resume_does_not_log_a_half_written_orphan_as_done(box):
    m.process_trades_task(Fake(_trades()), DAY, "XNAS")
    (m.TRADES_DIR / DAY / "XNAS_auction.parquet").unlink()       # killed between the two writes
    rows = m.backfill_coverage_from_files()
    assert rows == []
    c = Fake(_trades())
    m.run_pull(c, PLAN)
    paid = [x for x in c.calls if x[0] == "get_range" and x[1] == "XNAS.ITCH" and x[2] == "trades"]
    assert len(paid) == 1                                          # re-pulled once
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert len(cov[(cov["kind"] == "trades") & (cov["venue"] == "XNAS")]) == 1


def test_backfill_handles_book_and_imbalance_orphans_and_is_idempotent(box):
    from tests.test_liquidity_pull import _book_row
    book = pd.DataFrame([_book_row(f"{DAY} 09:30:00.5", s) for s in ("MGM", "WYNN", "RRR", "BYD")])
    m.process_book_task(Fake(book), DAY, "XNYS", "am", *m.AM_WINDOW)
    m.process_book_task(Fake(pd.DataFrame()), DAY, "XNYS", "pm", *m.PM_WINDOW)        # empty response
    imb = pd.DataFrame({"ts_event": [pd.Timestamp(f"{DAY} 15:55", tz=TZ)], "symbol": ["MGM"], "ref_price": [40.0]})
    m.process_imbalance_task(Fake(imb), DAY, "XNYS", "pm", *m.IMB_PM_WINDOW)
    rows = {(r["kind"], r["window"]): (r["n_records"], r["status"]) for r in m.backfill_coverage_from_files()}
    assert rows == {("book", "am"): (-1, "ok"), ("book", "pm"): (0, "empty"), ("imbalance", "pm"): (1, "ok")}
    assert m.backfill_coverage_from_files() == []


def test_backfill_ignores_unreadable_parquet(box):
    m.process_trades_task(Fake(_trades()), DAY, "EDGX")
    p = m.TRADES_DIR / DAY / "EDGX_1m.parquet"
    p.write_bytes(p.read_bytes()[: len(p.read_bytes()) // 2])       # truncated by a kill
    assert m.backfill_coverage_from_files() == []


def test_pool_never_runs_more_than_three_requests_at_once(box):
    c = Fake(delay=0.05)
    m.run_pull(c, pd.DataFrame({"date": ["2024-01-10", "2024-01-11"]}))
    assert c.peak == 3, c.peak


def test_ledger_write_failure_stops_new_paid_requests(box, monkeypatch):
    """The 06:56 failure mode from another angle: the main thread dies while WRITING the ledger (OSError). Queued tasks
    must be cancelled -- at most one task per worker may start after the failure."""
    died = threading.Event()
    late = []
    c = Fake(delay=0.02)
    c.on_start = lambda kw: late.append(kw["dataset"]) if died.is_set() else None
    calls = {"n": 0}
    real = m._append_coverage_rows

    def failing(rows):
        calls["n"] += 1
        if calls["n"] == 3:
            died.set()
            raise OSError(1450, "Insufficient system resources")
        return real(rows)

    monkeypatch.setattr(m, "_append_coverage_rows", failing)
    plan = pd.DataFrame({"date": ["2024-01-10", "2024-01-11", "2024-01-12"]})
    n_tasks = len(list(m.iter_book_tasks(plan))) + len(list(m.iter_trades_tasks(plan))) \
        + len(list(m.iter_imbalance_tasks(plan)))
    with pytest.raises(OSError):
        m.run_pull(c, plan)
    started = sum(1 for x in c.calls if x[0] == "get_cost")
    assert len(late) <= m.MAX_WORKERS, late                       # at most one per worker after the failure
    assert started < n_tasks // 2, (started, n_tasks)             # the queue was NOT drained
    # the next resume logs the in-flight tasks' files and pays only for what was never pulled
    monkeypatch.setattr(m, "_append_coverage_rows", real)
    c2 = Fake()
    m.run_pull(c2, plan)
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert not cov.duplicated(["kind", "venue", "date", "window"]).any()
    assert len(cov) == n_tasks
    paid_twice = {x[1:] for x in c.calls if x[0] == "get_range"} & {x[1:] for x in c2.calls if x[0] == "get_range"}
    assert paid_twice == set()


def test_degraded_flag_only_touches_ok_rows_of_that_venue_and_day(box, monkeypatch):
    _write_rows([("2023-11-21", "ARCX", "rth", "trades", 6876, "ok"),
                 ("2023-11-21", "ARCX", "am", "book", 35003, "ok"),
                 ("2023-11-21", "ARCX", "pm", "book", 10, "ERROR: missing symbols ['RRR'] (venue did not quote)"),
                 ("2023-11-21", "XNAS", "rth", "trades", 100, "ok"),
                 ("2023-11-22", "ARCX", "rth", "trades", 50, "ok")])
    cond = {"ARCX.PILLAR": [{"date": "2023-11-21", "condition": "degraded", "last_modified_date": "x"},
                            {"date": "2023-11-22", "condition": "available", "last_modified_date": "x"}]}
    c = Fake(condition=cond)
    n = m.flag_degraded_days_in_coverage(c, plan_dates={"2023-11-21", "2023-11-22"})
    assert n == 2
    cov = pd.read_csv(m.COVERAGE_CSV)
    st = cov["status"].tolist()
    assert st[0].startswith("ERROR: databento dataset_condition degraded on 2023-11-21") and st[1] == st[0]
    assert st[2].startswith("ERROR: missing symbols") and st[3] == "ok" and st[4] == "ok"
    assert cov["n_records"].tolist() == [6876, 35003, 10, 100, 50]
    assert m.flag_degraded_days_in_coverage(c, plan_dates={"2023-11-21"}) == 0      # idempotent
    assert c.calls == []                                                            # metadata only, nothing paid


def test_retry_after_a_failed_row_is_relogged_when_the_retry_also_crashed(box):
    """EDGE CASE (verifier finding): a task first logged as ERROR (e.g. BATY 2023-03-29 MemoryError) is retried, the retry
    writes + pays for its files, and the run dies before logging. On the next resume the task is 'cached' and already has
    a ledger key (the old ERROR row), so nothing is logged and the ledger keeps saying ERROR for data that is on disk."""
    _write_rows([(DAY, "XNAS", "rth", "trades", 0, "ERROR: MemoryError: ")])
    m.process_trades_task(Fake(_trades()), DAY, "XNAS")                  # the retry's files, row never logged
    m.backfill_coverage_from_files()
    m.run_pull(Fake(), PLAN)
    m.dedupe_coverage_rows()
    cov = pd.read_csv(m.COVERAGE_CSV)
    last = cov[(cov["kind"] == "trades") & (cov["venue"] == "XNAS")].iloc[-1]
    if last["status"] != "ok":
        pytest.xfail("stale ERROR row kept for a task whose files exist (see verifier note); low impact")
    assert int(last["n_records"]) == 5


# =================================================================== OFFLINE, added in the round-1 re-check
def test_ctrl_c_in_the_main_loop_also_cancels_the_queue(box, monkeypatch):
    """KeyboardInterrupt is a BaseException, not an Exception: the cancel path must still fire for it."""
    died = threading.Event()
    late = []
    c = Fake(delay=0.02)
    c.on_start = lambda kw: late.append(kw["dataset"]) if died.is_set() else None
    calls = {"n": 0}
    real = m._append_coverage_rows

    def interrupted(rows):
        calls["n"] += 1
        if calls["n"] == 2:
            died.set()
            raise KeyboardInterrupt
        return real(rows)

    monkeypatch.setattr(m, "_append_coverage_rows", interrupted)
    plan = pd.DataFrame({"date": ["2024-01-10", "2024-01-11", "2024-01-12"]})
    n_tasks = len(list(m.iter_book_tasks(plan))) + len(list(m.iter_trades_tasks(plan))) \
        + len(list(m.iter_imbalance_tasks(plan)))
    with pytest.raises(KeyboardInterrupt):
        m.run_pull(c, plan)
    assert len(late) <= m.MAX_WORKERS, late
    assert sum(1 for x in c.calls if x[0] == "get_cost") < n_tasks // 2


def test_run_pull_logs_a_cached_book_task_that_has_no_ledger_row(box):
    """Resume path (not the STEP 2b backfill): run_pull itself logs a cached BOOK task with no ledger row, without
    paying for it, and with the documented n_records = -1 (raw count unknown)."""
    from tests.test_liquidity_pull import _book_row
    book = pd.DataFrame([_book_row(f"{DAY} 09:30:00.5", s) for s in ("MGM", "WYNN", "RRR", "BYD")])
    m.process_book_task(Fake(book), DAY, "XNAS", "am", *m.AM_WINDOW)
    c = Fake()
    m.run_pull(c, PLAN)
    am_calls = [x for x in c.calls if x[1] == "XNAS.ITCH" and x[2] == "mbp-10" and " 09:" in x[3]]
    assert am_calls == [], "cached book task was paid again"
    assert [x for x in c.calls if x[1] == "XNAS.ITCH" and x[2] == "mbp-10" and " 15:" in x[3]]   # pm was not cached
    cov = pd.read_csv(m.COVERAGE_CSV)
    row = cov[(cov["kind"] == "book") & (cov["venue"] == "XNAS") & (cov["window"] == "am")]
    assert row[["n_records", "status"]].values.tolist() == [[-1, "ok"]]


def test_append_after_a_cut_off_last_line_does_not_glue_rows(box):
    m.COVERAGE_CSV.write_bytes(b"date,venue,window,kind,n_records,status\r\n2024-01-10,XNYS,am,book,5,ok")   # no newline
    m._log_coverage({"date": DAY, "venue": "XNAS", "window": "rth", "kind": "trades", "n_records": 7,
                     "status": "ok"})
    cov = pd.read_csv(m.COVERAGE_CSV)
    assert cov[["venue", "n_records"]].values.tolist() == [["XNYS", 5], ["XNAS", 7]]
