"""
step3a_liquidity_pull.py  --  job "pull" (multi-venue order-book liquidity sample)

Reads:
  - data/release_calendar.csv (built elsewhere: data_month, opsnet_public, ngcb_public, ...)

Writes (this job owns these paths):
  - data/liquidity/sample_plan.csv                     the day sample (step 1 below)
  - data/raw/databento/book/<date>/<VENUE>_<window>_1s.parquet         1-second top-10 snapshots
  - data/raw/databento/book/<date>/<VENUE>_<window>_keyminute.parquet  exact book state at the
        fill minute (09:30-09:31 ET, "am" window) or the last minute before the close
        (15:59-16:00 ET, "pm" window)
  - data/raw/databento/venue_trades/<date>/<VENUE>_1m.parquet          1-minute trade bars, RTH
  - data/raw/databento/venue_trades/<date>/<VENUE>_auction.parquet     raw prints near the close
        (15:59:30-16:02:00 ET) so a later job can pick out the official closing print from size/flags
  - data/raw/databento/imbalance/<date>/<VENUE>_<window>.parquet       raw NYSE/Nasdaq/Arca
        auction-imbalance messages, open (09:25-09:31) and close (15:50-16:01) windows
  - data/raw/databento/book/_coverage.csv               date, venue, window, n_records, status, kind
  - data/raw/databento/spend_log.csv                    shared ledger (timestamp, request, cost)

WHY ("owner" context -- see docs/DECISIONS.md D13/D14, notes/OWNER_DIRECTIVES.md 02:10):
D13's first order-book sample used only XNAS.ITCH (Nasdaq's own tape), 20 trades. The owner's
02:10 note: "20 is small get like 100 ... also the budget isn't ten its 125 ... make a note if
its only nasdaqs book make sure to include nyse stuff as well ... citation wise will be
important in thesis as need to emphasize amount of liquidity can deploy for this strat."
CORRECTION (found by a parallel documentation job, docs/data/liquidity_sources.md, verified via
SEC's company_tickers_exchange.json / EDGAR): MGM and BYD are NYSE-listed; WYNN and RRR are
Nasdaq-listed (the original brief had WYNN as NYSE-listed -- it is not). That means a Nasdaq-only
book misstates depth for HALF of each leg (the MGM+WYNN basket AND the RRR+BYD hedge), not just
one leg, and cannot support a liquidity/capacity claim on its own. This job pulls mbp-10 (top-10)
depth from every lit US equity venue Databento offers, for a much bigger, pre-registered day
sample, so the thesis can cite, per venue, how much displayed size sits on NYSE vs Nasdaq vs Arca
vs the Cboe/MEMX/MIAX/IEX venues around our actual entry/exit times -- not just one tape.

BUDGET: this job may spend at most $40.00 of the project's $125 Databento cap (already ~$4.45
spent by other jobs; see data/raw/databento/spend_log.csv). metadata.get_cost() (FREE) is
called, and the cost logged, before every single metadata.get_cost()-priced pull
(timeseries.get_range()); a pull that would push EITHER this job's $40 cap OR the project's
$125 cap over the line is skipped (not sent) and recorded as a BUDGET_STOP in the coverage csv.
Other pull programs may be running and write the same ledger: it is read again before every paid
request, under a file lock (step3c_holdout_book_pull.ledger_lock).

PRICING METHOD -- why this is calibration + extrapolation, not one get_cost() call per planned
pull: get_cost() is free in dollars but not in time -- on this machine a single call measured
~2-4s round trip (see the "measured" numbers printed by --calibrate-only). The full granular
request list below is the days sample (~140 days) x ~14 venues x 2 book windows, plus trades
and imbalance -- about 5,600 individual requests. Pricing literally every one of them before
pulling anything would take well over an hour of pure metadata round trips for no benefit,
since the unit price of "mbp-10, 4 symbols, this window, this venue" barely depends on which
day it is (same four tickers, same ~90 minutes of a regular trading session) -- the owner's own
D13/D14 notes were themselves produced exactly this way ("Priced with get_cost: ... one 2023
day"). So this job prices a small, representative calibration set (one pre-2023-03-28 day, one
post-2023-03-28 day -- the venue line-up changes on that date -- both drawn from the actual
plan), with REAL get_cost() calls for every (venue, window/session) combination, and
extrapolates the full-plan total from those per-venue unit costs times the number of eligible
plan-days of each era. The calibration calls themselves are FREE (get_cost, not get_range) and
their results are also printed and saved so the estimate is auditable. The $40 cap is then
enforced for real, per request, during the actual pull (see `spend()`), so a calibration error
can only make the printed ESTIMATE wrong, never the actual spend.

SHRINK ORDER if the priced total would exceed the $40 job cap (owner's instruction, verbatim):
  1. drop book pulls for IEXG/EPRL/XASE/XBOS/XPSX (keep their trades)
  2. reduce the random_dev control sample from 20 to 10
  3. reduce the stratified entry/exit sample from 100 to 80
Each cut actually taken is printed and written to data/liquidity/sample_plan_cuts.txt.

DISK: never store raw full-depth event streams. Every response is processed in memory and only
three small things are kept per (date, venue, window): a 1-second top-10 snapshot, the exact
book at the fill/last-close minute, and (for trades) 1-minute bars + a short raw slice around
the close. A running byte counter stops new pulls once ~2.8 GB of new files have been written
(owner's <3 GB rule), independently of the dollar budget.

ORDER OF WORK (resumable; a thread pool of <=3 workers (was 6 until the 2026-10-03 memory crash,
see CRASH REPAIR below); a finished (venue, date, window) file
is never re-pulled): book pulls are done in VENUE_TIERS order -- XNAS/XNYS/ARCX (the
Nasdaq-vs-NYSE-vs-Arca comparison the owner specifically asked for) before the Cboe venues,
before the smaller venues, before the 2023+-only venues -- so that if this run is stopped early
(budget, disk, or wall-clock) every sampled day already has Nasdaq+NYSE+Arca depth rather than
100% depth for only the first few days and nothing for the rest.
TESTER ROUND 2 REORDER: trades (all venues) and imbalance (XNYS/XNAS/ARCX) are now pulled right
after book TIER 1 ONLY (XNAS/XNYS/ARCX, the one comparison the owner asked for by name), BEFORE
every other book tier (Cboe included) -- not after all book tiers as before. The old order meant
a budget/time/disk/wall-clock stop always cut trades+imbalance first, the reverse of the owner's
own shrink order (which drops small-venue BOOK first and keeps trades). Trades give venue volume
shares and imbalance gives the closing-auction size -- both load-bearing for the "how much
liquidity can we deploy" citation, and a round-2 run found them BOTH fully un-pulled while book
was already ~50% done -- so they now run ahead of every book tier except the one the owner
specifically asked for.

TESTER ROUND 2 FIXES (also applied here, each free / no re-pull of already-paid data):
  - process_book_task's per-second "last row" sort now uses kind="stable": mbp-10 often emits
    several records with the identical ts_event (one order sweeping several levels); the default
    quicksort is not stable and can reorder those ties, corrupting the per-second snapshot.
    repair_1s_order_feed_from_keyminute() fixes every already-written second that overlaps a
    keyminute file (the only place the true feed order survives on disk); seconds outside that
    one-minute slice cannot be verified without re-pulling raw data and are not altered.
  - flag_crossed_books_in_coverage() / flag_degraded_days_in_coverage(): a handful of 2018-2019
    XNYS files are genuinely crossed most of the window (a stale order never removed) and a few
    (dataset, day) pairs are marked "degraded" by Databento's own free condition endpoint -- both
    are real data, not bugs, so this job does not alter them, but it no longer lets _coverage.csv
    call them a plain "ok" either (see reconcile_coverage_symbol_gaps for the same pattern, round 1).

CRASH REPAIR (2026-10-03 06:56: the laptop ran out of memory and killed this pull mid-run -- see
docs/incidents/2026-10-03_memory_crash.md and results/crash_audit/REPORT.md D1-D4):
  - ONLY the main thread writes _coverage.csv. When it died, the worker threads kept finishing the queued
    tasks: 16 trades files were written (and paid for) with no ledger row, and a resumed run would have
    skipped them as "cached" without ever logging them. Fixed three ways: (1) run_pull now LOGS a cached
    task whose files exist but whose ledger row is missing (row rebuilt from the files, see
    _coverage_row_from_files); (2) backfill_coverage_from_files() does the same for everything on disk
    (`--backfill-coverage-only`, free, no network; also runs at the start of every pull); (3) if the main
    loop dies, queued tasks are cancelled (only the <=3 already running finish) so they cannot make more
    paid requests that nobody logs.
  - MAX_WORKERS 6 -> 3. Measured on 2026-10-03 with a fake client and a synthetic 249k-row mbp-10 window (the
    busiest ever pulled), pandas stage only: one book task adds ~0.22 GB at its peak (inside _downcast_book);
    3 overlapping tasks add ~0.57 GB and 6 add ~0.97 GB (0.62 and 1.24 GB before the raw frame was freed early,
    see `del df, store` in process_book_task), on top of ~0.55 GB for the interpreter, pandas and pyarrow. The
    download/decode of each Databento response is NOT in those numbers (it cannot be measured without a paid
    pull; the crash audit estimated up to ~0.6 GB per busy task). Six at once next to other jobs is what the
    4 GB memory guard (src/_memguard.py) exists to stop; 3 leaves a wide margin. Trade-off: about half the
    throughput (run 3 did ~29 trades tasks/min with 6 workers).
  - Every rewrite of _coverage.csv goes through a temp file + os.replace (a kill can no longer leave a
    half-written ledger), and a ledger whose last line has no newline cannot swallow the next row.
  - dedupe_coverage_rows() (`--dedupe-coverage-only`, and automatically after a pull): a task that failed
    (ERROR / BUDGET_STOP) and was pulled again on a later run has two rows; only the LAST one counts.

CITATION for this job's own data: Databento, Inc., "Historical Market Data API"
(https://databento.com), schemas mbp-10 / mbp-1 / trades / imbalance, datasets XNAS.ITCH,
XNYS.PILLAR, ARCX.PILLAR, BATS.PITCH, EDGX.PITCH, EDGA.PITCH, BATY.PITCH, XPSX.ITCH, XBOS.ITCH,
XASE.PILLAR, MEMX.MEMOIR, XCHI.PILLAR, EPRL.DOM, IEXG.TOPS, XCIS.TRADESBBO -- accessed 2026-10-03 under the
project's paid Databento subscription (terms: https://databento.com/legal/terms-of-use).

Run from the project root:
    python -m src.step3a_liquidity_pull                         # price + pull, no time cap
    python -m src.step3a_liquidity_pull --calibrate-only         # just print the priced total
    python -m src.step3a_liquidity_pull --time-budget-min 25     # stop issuing new pulls after
                                                                  # ~25 wall-clock minutes (the
                                                                  # run is always resumable --
                                                                  # rerun with no flag to continue)
    python -m src.step3a_liquidity_pull --repair-1s-only         # free: fix stale prices (round 1)
    python -m src.step3a_liquidity_pull --reconcile-coverage-only  # free: flag missing-symbol files
    python -m src.step3a_liquidity_pull --repair-order-only      # free: fix unstable-sort snapshots
    python -m src.step3a_liquidity_pull --flag-crossed-only      # free: flag crossed-book files
    python -m src.step3a_liquidity_pull --flag-degraded-only     # free: flag Databento-degraded days
    python -m src.step3a_liquidity_pull --backfill-coverage-only # free, no network: add the ledger rows
                                                                  # that finished files on disk are missing
    python -m src.step3a_liquidity_pull --dedupe-coverage-only   # free, no network: keep the last row per task
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pyarrow.parquet as pq
import databento as db

from src.config import databento_key, DATA, RAW_DB, DEV_END, TZ, DB_BUDGET_USD
from src.lib.calendar import next_trading_day
from src.step3c_holdout_book_pull import ledger_lock

# ---------------------------------------------------------------- constants
JOB_BUDGET_USD = 40.0             # this job's own cap (part of the project's $125 cap)
MAX_NEW_BYTES = int(2.8e9)        # stop new pulls once ~2.8 GB of new files is written
MAX_WORKERS = 3                   # concurrent requests (owner's hard cap was 6). Lowered to 3 after the 2026-10-03
                                  # memory crash: one busy book task holds ~0.2-0.6 GB, see CRASH REPAIR above

SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]   # MGM/BYD = NYSE-listed, WYNN/RRR = Nasdaq-listed
                                           # (corrected -- see docs/data/liquidity_sources.md; the
                                           # original brief had WYNN as NYSE-listed, SEC says no)

LIQ_DIR = DATA / "liquidity"
SAMPLE_PLAN_CSV = LIQ_DIR / "sample_plan.csv"
CUTS_TXT = LIQ_DIR / "sample_plan_cuts.txt"
CALIBRATION_JSON = LIQ_DIR / "calibration_costs.json"   # audit trail for the priced $ estimate
BOOK_DIR = RAW_DB / "book"
TRADES_DIR = RAW_DB / "venue_trades"
IMBALANCE_DIR = RAW_DB / "imbalance"
COVERAGE_CSV = BOOK_DIR / "_coverage.csv"
SPEND_LOG = RAW_DB / "spend_log.csv"

for _p in (LIQ_DIR, BOOK_DIR, TRADES_DIR, IMBALANCE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# venue code -> (Databento dataset, book schema, first day the dataset covers)
VENUES = {
    "XNAS": ("XNAS.ITCH",   "mbp-10", "2018-05-01"),   # Nasdaq TotalView-ITCH
    "XNYS": ("XNYS.PILLAR", "mbp-10", "2018-05-01"),   # NYSE Integrated
    "ARCX": ("ARCX.PILLAR", "mbp-10", "2018-05-01"),   # NYSE Arca Integrated
    "BATS": ("BATS.PITCH",  "mbp-10", "2018-05-01"),   # Cboe BZX Depth
    "EDGX": ("EDGX.PITCH",  "mbp-10", "2018-05-01"),   # Cboe EDGX Depth
    "EDGA": ("EDGA.PITCH",  "mbp-10", "2018-05-01"),   # Cboe EDGA Depth
    "BATY": ("BATY.PITCH",  "mbp-10", "2018-05-01"),   # Cboe BYX Depth
    "XPSX": ("XPSX.ITCH",   "mbp-10", "2018-05-01"),   # Nasdaq PSX TotalView-ITCH
    "XBOS": ("XBOS.ITCH",   "mbp-10", "2018-05-01"),   # Nasdaq Texas (BX) TotalView-ITCH
    "XASE": ("XASE.PILLAR", "mbp-10", "2018-05-01"),   # NYSE American Integrated
    "MEMX": ("MEMX.MEMOIR", "mbp-10", "2023-03-28"),   # MEMX MEMOIR Depth
    "XCHI": ("XCHI.PILLAR", "mbp-10", "2023-03-28"),   # NYSE Chicago (Texas) Integrated
    "EPRL": ("EPRL.DOM",    "mbp-10", "2023-03-28"),   # MIAX Pearl Depth
    "IEXG": ("IEXG.TOPS",   "mbp-1",  "2023-03-28"),   # IEX TOPS (top-of-book only)
    # NYSE National: Databento offers only trades + BBO (no depth) from 2023-03-28. It was missing from the first
    # runs (FINAL-THESIS-WAVE TODO 3, D14), so lit volume was slightly understated and the off-exchange share
    # overstated on 2023+ days. Its trades fill that gap; its BBO (mbp-1, ~$0.0001 per request) completes the NBBO.
    "XCIS": ("XCIS.TRADESBBO", "mbp-1", "2023-03-28"),
}
# tiers: pulled in this order, EACH TIER ACROSS ALL DAYS before the next tier starts
VENUE_TIERS = [
    ["XNAS", "XNYS", "ARCX"],            # the core Nasdaq vs NYSE vs Arca comparison
    ["BATS", "EDGX", "EDGA", "BATY"],    # Cboe
    ["XPSX", "XBOS", "XASE"],            # smaller lit venues
    ["MEMX", "XCHI", "EPRL", "IEXG", "XCIS"],    # 2023-03-28+ venues
]
DROP_BOOK_VENUES_IF_TIGHT = ["IEXG", "EPRL", "XASE", "XBOS", "XPSX"]   # shrink step 1, in order

IMBALANCE_VENUES = {"XNYS": "XNYS.PILLAR", "XNAS": "XNAS.ITCH", "ARCX": "ARCX.PILLAR"}

AM_WINDOW = ("09:30:00", "10:30:00")          # book window 1: around the fill minute
PM_WINDOW = ("15:30:00", "16:05:00")          # book window 2: into the close (16:00 cross)
RTH_SESSION = ("09:30:00", "16:05:00")        # trades: full session + a few minutes for late prints
IMB_AM_WINDOW = ("09:25:00", "09:31:00")      # opening imbalance
IMB_PM_WINDOW = ("15:50:00", "16:01:00")      # closing imbalance

BOOK_COLS = ["symbol"] + [
    f"{side}_{field}_{lvl:02d}"
    for lvl in range(10)
    for side in ("bid", "ask")
    for field in ("px", "sz", "ct")
]


class BudgetError(RuntimeError):
    pass


# ---------------------------------------------------------------- spend ledger (shared, project-wide)
_spend_lock = threading.Lock()
_bytes_lock = threading.Lock()


JOB_LABEL_RE = r"^(book|trades|imbalance) "   # this job's own spend_log.csv labels (see spend())


def _project_spent_so_far() -> float:
    """Every job's spend, ever (the $125 PROJECT cap) -- the whole ledger."""
    if SPEND_LOG.exists():
        prior = pd.read_csv(SPEND_LOG)
        if len(prior):
            return float(prior["cost"].sum())
    return 0.0


def _job_spent_so_far() -> float:
    """This job's own spend across every earlier run (the $40 JOB cap). This job is explicitly
    designed to be resumed ('rerun the same command'), so _job_spent MUST start from what this
    job already spent, not from 0 -- otherwise every resume gets a brand-new $40 (Tester round 1:
    a fresh import reported only its own run's spend although the ledger already held more)."""
    if SPEND_LOG.exists():
        prior = pd.read_csv(SPEND_LOG)
        if len(prior):
            mine = prior[prior["request"].str.match(JOB_LABEL_RE)]
            return float(mine["cost"].sum())
    return 0.0


def _new_bytes_so_far() -> int:
    """Bytes this job has already written to its own output dirs across earlier runs (the ~2.8GB
    DISK cap) -- same resume bug as the dollar cap: a fresh process must not start the disk
    counter back at 0 either."""
    total = 0
    for d in (BOOK_DIR, TRADES_DIR, IMBALANCE_DIR):
        if d.exists():
            total += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    return total


_project_spent = _project_spent_so_far()   # every job's spend, ever (the $125 cap)
_job_spent = _job_spent_so_far()           # this job's spend across all its runs (the $40 cap)
_new_bytes = _new_bytes_so_far()           # bytes this job has written across all its runs


def _log_spend(request: str, cost: float) -> None:
    """Append one row to the shared ledger; spend() holds the ledger lock."""
    row = pd.DataFrame([{
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "request": request,
        "cost": cost,
    }])
    row.to_csv(SPEND_LOG, mode="a", header=not SPEND_LOG.exists(), index=False)


def spend(client: "db.Historical", label: str, request_kwargs: dict) -> float:
    """FREE metadata.get_cost(), then a hard stop (no get_range sent) if this job's $40 cap or
    the project's $125 cap would be exceeded. Every priced request is logged either way isn't
    needed -- only requests we actually pull are logged, matching the other jobs' spend_log.csv."""
    global _project_spent, _job_spent
    cost = client.metadata.get_cost(**request_kwargs)
    with _spend_lock, ledger_lock(SPEND_LOG):
        # another program may have spent money since our last request
        _job_spent = max(_job_spent, _job_spent_so_far())
        _project_spent = max(_project_spent, _project_spent_so_far())
        if _job_spent + cost > JOB_BUDGET_USD:
            raise BudgetError(
                f"'{label}' would cost ${cost:.5f}, taking this job's spend from "
                f"${_job_spent:.4f} to ${_job_spent + cost:.4f}, over the ${JOB_BUDGET_USD:.2f} job cap"
            )
        if _project_spent + cost > DB_BUDGET_USD:
            raise BudgetError(
                f"'{label}' would cost ${cost:.5f}, taking the PROJECT's spend from "
                f"${_project_spent:.4f} to ${_project_spent + cost:.4f}, over the ${DB_BUDGET_USD:.2f} project cap"
            )
        _job_spent += cost
        _project_spent += cost
        _log_spend(label, cost)
    return cost


def _parquet_ok(path: Path) -> bool:
    """True if `path` exists AND is a readable parquet file. A run that gets killed mid-write
    (budget stop, time-budget stop, or this job simply being stopped between turns) can leave a
    truncated file that `.exists()` alone would wrongly treat as 'already pulled' forever on
    resume -- so every cache check reads the file's footer (cheap, no row data) instead of just
    checking existence."""
    if not path.exists():
        return False
    try:
        import pyarrow.parquet as pq
        pq.ParquetFile(path)
        return True
    except Exception:
        return False


def _note_bytes(path: Path) -> int:
    global _new_bytes
    try:
        n = path.stat().st_size
    except OSError:
        n = 0
    with _bytes_lock:
        _new_bytes += n
    return n


def _disk_full() -> bool:
    with _bytes_lock:
        return _new_bytes > MAX_NEW_BYTES


# ---------------------------------------------------------------- coverage ledger
_coverage_lock = threading.Lock()
COVERAGE_COLS = ["date", "venue", "window", "kind", "n_records", "status"]


def _append_coverage_rows(rows: list) -> None:
    """Append rows (dicts with the COVERAGE_COLS keys) to the ledger in ONE write. If the file's last line was cut
    off (no final newline -- e.g. the process was killed mid-write) a newline is added first, so the new row cannot
    get glued onto the broken one. The header is written if the file is missing or empty."""
    if not rows:
        return
    out = pd.DataFrame([{k: r.get(k, "") for k in COVERAGE_COLS} for r in rows])
    with _coverage_lock:
        has_content = COVERAGE_CSV.exists() and COVERAGE_CSV.stat().st_size > 0
        if has_content:
            with open(COVERAGE_CSV, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                last_byte = fh.read(1)
            if last_byte != b"\n":
                with open(COVERAGE_CSV, "ab") as fh:
                    fh.write(os.linesep.encode())
        out.to_csv(COVERAGE_CSV, mode="a", header=not has_content, index=False)


def _log_coverage(row: dict) -> None:
    _append_coverage_rows([row])


def _write_coverage_atomic(cov: pd.DataFrame, coverage_csv: Path) -> None:
    """Rewrite the whole ledger without ever leaving a half-written file: write a temp file next to it, then
    os.replace it over the ledger (atomic on Windows and POSIX). A kill at any moment leaves the old ledger or the
    new one, never a cut-off one. (Same practice as the ADS-B visits rebuild in results/crash_audit/memory_risk.md 3A.)"""
    tmp = coverage_csv.with_name(coverage_csv.name + ".tmp")
    cov.to_csv(tmp, index=False)
    for attempt in range(5):               # Windows refuses the replace for a moment if a reader has the file open
        try:
            os.replace(tmp, coverage_csv)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def _ledger_keys(coverage_csv: Path = None) -> set:
    """The (kind, venue, date, window) of every row already in the coverage ledger."""
    coverage_csv = coverage_csv if coverage_csv is not None else COVERAGE_CSV
    if not coverage_csv.exists() or coverage_csv.stat().st_size == 0:
        return set()
    cov = pd.read_csv(coverage_csv, usecols=["date", "venue", "window", "kind"], dtype=str)
    return set(zip(cov["kind"], cov["venue"], cov["date"], cov["window"]))


def _coverage_row_from_files(kind: str, date_str: str, venue: str, window: str):
    """Rebuild the ledger row of a task from the files it left on disk. This is for a task whose worker finished
    (files written, request paid) but whose row was never logged because the run died first -- only the main
    thread logs rows (crash audit D2). Returns None unless EVERY file of the task is present and readable: a
    half-written task must be pulled again, never logged as done.
      trades     n_records = sum of n_trades in the 1-minute bars = the trade prints the pull counted
                 (checked: all 722 rows the pull logged itself match this exactly)
      imbalance  n_records = rows in the file
      book       n_records = -1 (unknown): the raw record count is not kept, only 1-second snapshots are;
                 0 if the snapshot file is empty
    status is "ok", or "empty" when the pull returned nothing (the same rule as the process_*_task functions)."""
    try:
        if kind == "trades":
            window = "rth"
            bars = TRADES_DIR / date_str / f"{venue}_1m.parquet"
            auction = TRADES_DIR / date_str / f"{venue}_auction.parquet"
            if not (_parquet_ok(bars) and _parquet_ok(auction)):
                return None
            n_records = int(pd.read_parquet(bars, columns=["n_trades"])["n_trades"].sum())
        elif kind == "imbalance":
            path = IMBALANCE_DIR / date_str / f"{venue}_{window}.parquet"
            if not _parquet_ok(path):
                return None
            n_records = pq.ParquetFile(path).metadata.num_rows
        elif kind == "book":
            snap = BOOK_DIR / date_str / f"{venue}_{window}_1s.parquet"
            keymin = BOOK_DIR / date_str / f"{venue}_{window}_keyminute.parquet"
            if not (_parquet_ok(snap) and _parquet_ok(keymin)):
                return None
            n_records = 0 if pq.ParquetFile(snap).metadata.num_rows == 0 else -1
        else:
            return None
    except Exception as e:   # footer parses but the data pages do not: say so and log nothing
        print(f"  WARNING: cannot rebuild the coverage row of {kind} {venue} {date_str} {window}: "
              f"{type(e).__name__}: {e}")
        return None
    return {"date": date_str, "venue": venue, "window": window, "kind": kind,
            "n_records": n_records, "status": "ok" if n_records else "empty"}


def backfill_coverage_from_files() -> list:
    """Free, no network. Scan the three output folders and append one ledger row for every FINISHED task (all of its
    files present and readable) that has no row yet. That is the state a crash leaves behind, because only the main
    thread logs rows. Idempotent. Returns the rows appended."""
    have = _ledger_keys()
    found = []     # (kind, date, venue, window) of every task that has files on disk
    for p in TRADES_DIR.glob("*/*_1m.parquet"):
        found.append(("trades", p.parent.name, p.stem.split("_")[0], "rth"))
    for p in BOOK_DIR.glob("*/*_1s.parquet"):
        venue, window = p.stem.split("_")[:2]
        found.append(("book", p.parent.name, venue, window))
    for p in IMBALANCE_DIR.glob("*/*.parquet"):
        venue, window = p.stem.split("_")[:2]
        found.append(("imbalance", p.parent.name, venue, window))
    rows = []
    for kind, date_str, venue, window in sorted(found):
        if (kind, venue, date_str, window) in have:
            continue
        row = _coverage_row_from_files(kind, date_str, venue, window)
        if row is not None:
            rows.append(row)
    _append_coverage_rows(rows)
    return rows


def dedupe_coverage_rows(coverage_csv: Path = None) -> int:
    """Keep only the LAST row of each task, i.e. of each (kind, venue, date, window). A task that failed (ERROR /
    BUDGET_STOP) and was pulled again on a later run leaves two rows and the later one is the truth; the 2020-01-31
    tasks that run 1 queued twice are exact repeats. Free and atomic. Returns the number of rows removed."""
    coverage_csv = coverage_csv if coverage_csv is not None else COVERAGE_CSV
    if not coverage_csv.exists():
        return 0
    cov = pd.read_csv(coverage_csv)
    keep = ~cov.duplicated(subset=["kind", "venue", "date", "window"], keep="last")
    n_removed = int((~keep).sum())
    if n_removed:
        _write_coverage_atomic(cov[keep], coverage_csv)
    return n_removed


def reconcile_coverage_symbol_gaps(book_dir: Path = None, coverage_csv: Path = None) -> int:
    """Tester round 1 ("Notes"): XNYS has no WYNN/RRR quotes before ~2019-11-01 (both are
    Nasdaq-listed) and a couple of ARCX days are missing one symbol -- real market structure, most
    likely, but _coverage.csv said "ok" for every one of those files, so a reader would count
    those days as complete 4-symbol depth on that venue. Re-reads every *_1s.parquet this job has
    actually written, and for any file that does not contain all 4 SYMBOLS, rewrites its
    coverage row's status from "ok" to "ERROR: missing symbols [...]" -- visible, matches the
    BUDGET_STOP/ERROR status convention the coverage ledger already uses, and re-pulls nothing
    (the file itself, which is fine, is untouched; see _parquet_ok). Idempotent: safe to run
    after every pull. Returns the number of rows corrected."""
    book_dir = book_dir if book_dir is not None else BOOK_DIR
    coverage_csv = coverage_csv if coverage_csv is not None else COVERAGE_CSV
    if not coverage_csv.exists():
        return 0
    cov = pd.read_csv(coverage_csv)
    n_fixed = 0
    for f in sorted(book_dir.glob("*/*_1s.parquet")):
        syms = set(pd.read_parquet(f, columns=["symbol"])["symbol"])
        missing = sorted(set(SYMBOLS) - syms)
        if not missing:
            continue
        date_str = f.parent.name
        venue, window = f.stem.split("_")[:2]
        mask = ((cov["date"] == date_str) & (cov["venue"] == venue) & (cov["window"] == window)
                 & (cov["kind"] == "book") & (cov["status"] == "ok"))
        if mask.any():
            cov.loc[mask, "status"] = f"ERROR: missing symbols {missing} (venue did not quote them this window)"
            n_fixed += int(mask.sum())
    if n_fixed:
        _write_coverage_atomic(cov, coverage_csv)
    return n_fixed


# =================================================================
# STEP 1 -- sample plan (seeded, uses NO returns -- see docs/DECISIONS.md D14)
# =================================================================
def _year(ts) -> int:
    return int(pd.Timestamp(ts).year)


def _build_entry_exit_candidates(calendar_csv: Path = DATA / "release_calendar.csv"):
    """
    From data/release_calendar.csv, dev months 2018-05..2024-12, non-COVID (excludes
    2020-03..2022-06), build:
      - ENTRY candidates: next NYSE session after opsnet_public (17:00 rule), and the first
        NYSE session of month t+1 (Sleeve B "live" entry).
      - EXIT candidates: next NYSE session after ngcb_public (Sleeves A/B exit). This is the
        exact same date formula as "Sleeve C entry" (also "next session after ngcb_public,
        17:00 rule"), so Sleeve C's entry day is represented by the exit pool, tagged as such
        in its `reason`, instead of being drawn twice under two labels.
    Returns (entry_df, exit_df), each with columns date (pd.Timestamp), reason (str).
    """
    rc = pd.read_csv(calendar_csv)
    dev = rc[(rc["data_month"] >= "2018-05") & (rc["data_month"] <= "2024-12")].copy()
    non_covid = dev[~((dev["data_month"] >= "2020-03") & (dev["data_month"] <= "2022-06"))].copy()

    opsnet_entry = non_covid["opsnet_public"].apply(lambda d: next_trading_day(d, include_self=False))

    def _first_session_next_month(data_month: str) -> pd.Timestamp:
        nxt = pd.Period(data_month, "M") + 1
        return next_trading_day(nxt.start_time, include_self=True)

    sleeve_b_entry = non_covid["data_month"].apply(_first_session_next_month)
    ngcb_plus1 = non_covid["ngcb_public"].apply(lambda d: next_trading_day(d, include_self=False))

    def _dedupe_with_reasons(dates: pd.Series, reason: str) -> pd.DataFrame:
        df = pd.DataFrame({"date": dates.values, "reason": reason})
        return df.groupby("date")["reason"].apply(lambda s: ";".join(sorted(set(s)))).reset_index()

    e1 = _dedupe_with_reasons(opsnet_entry, "opsnet_public+1 (Sleeve A/B entry, 17:00 rule)")
    e2 = _dedupe_with_reasons(sleeve_b_entry, "first_session_of_t+1 (Sleeve B live entry)")
    entry_df = pd.concat([e1, e2]).groupby("date")["reason"].apply(lambda s: ";".join(sorted(set(s)))).reset_index()

    exit_df = _dedupe_with_reasons(
        ngcb_plus1, "ngcb_public+1 (Sleeve A/B exit; also Sleeve C entry, 17:00 rule)"
    )
    return entry_df, exit_df


def _stratified_sample(pool_df: pd.DataFrame, target: int, rng: np.random.Generator,
                        exclude_dates: frozenset = frozenset()) -> pd.DataFrame:
    """Draw up to `target` rows from pool_df (needs a 'date' column), spread as evenly as
    possible across the calendar years present, using `rng`. Dates in `exclude_dates` are
    dropped first (so the entry and exit draws don't both land on the exact same calendar day --
    see the exit/Sleeve-C overlap note above)."""
    pool = pool_df[~pool_df["date"].isin(exclude_dates)].copy()
    if target <= 0 or len(pool) == 0:
        return pool.iloc[0:0]
    pool["year"] = pool["date"].apply(_year)
    years = sorted(pool["year"].unique())
    n_years = len(years)
    target = min(target, len(pool))
    base, remainder = divmod(target, n_years)
    bonus_years = set(rng.choice(years, size=remainder, replace=False)) if remainder else set()
    quota = {y: base + (1 if y in bonus_years else 0) for y in years}

    chosen = []
    for y in years:
        grp = pool[pool["year"] == y]
        take = min(quota[y], len(grp))
        if take:
            idx = rng.choice(grp.index.values, size=take, replace=False)
            chosen.append(grp.loc[idx])
    picked = pd.concat(chosen) if chosen else pool.iloc[0:0]
    shortfall = target - len(picked)
    if shortfall > 0:
        spare = pool.drop(index=picked.index)
        if len(spare):
            take = min(shortfall, len(spare))
            idx = rng.choice(spare.index.values, size=take, replace=False)
            picked = pd.concat([picked, spare.loc[idx]])
    return picked.sort_values("date").reset_index(drop=True)


def build_sample_plan(n_main: int = 100, n_control: int = 20, n_snapshot: int = 20,
                       seed_main: int = 42, seed_control: int = 43, seed_snapshot: int = 44
                       ) -> pd.DataFrame:
    """Writes data/liquidity/sample_plan.csv: date, day_type (entry|exit|random_dev|
    current_snapshot), reason, year. See docs/DECISIONS.md D14 for the design."""
    entry_df, exit_df = _build_entry_exit_candidates()
    rng_main = np.random.default_rng(seed_main)

    exit_target = n_main // 2
    exit_sample = _stratified_sample(exit_df, exit_target, rng_main)
    entry_target = n_main - len(exit_sample)
    entry_sample = _stratified_sample(entry_df, entry_target, rng_main,
                                       exclude_dates=frozenset(exit_sample["date"]))

    rows = []
    for _, r in entry_sample.iterrows():
        rows.append({"date": r["date"], "day_type": "entry", "reason": r["reason"]})
    for _, r in exit_sample.iterrows():
        rows.append({"date": r["date"], "day_type": "exit", "reason": r["reason"]})

    nyse = mcal.get_calendar("NYSE")

    dev_sched = nyse.schedule(start_date="2018-05-01", end_date=DEV_END)
    dev_days = np.array(dev_sched.index.normalize())
    rng_c = np.random.default_rng(seed_control)
    idx = rng_c.choice(len(dev_days), size=min(n_control, len(dev_days)), replace=False)
    for d in sorted(pd.Timestamp(x) for x in dev_days[idx]):
        rows.append({"date": d, "day_type": "random_dev",
                     "reason": "random NYSE session, 2018-05..2024-12, liquidity control (seed 43)"})

    snap_sched = nyse.schedule(start_date="2026-06-01", end_date="2026-09-30")
    snap_days = np.array(snap_sched.index.normalize())
    rng_s = np.random.default_rng(seed_snapshot)
    idx = rng_s.choice(len(snap_days), size=min(n_snapshot, len(snap_days)), replace=False)
    for d in sorted(pd.Timestamp(x) for x in snap_days[idx]):
        rows.append({"date": d, "day_type": "current_snapshot",
                     "reason": "random NYSE session, 2026-06..2026-09, liquidity-only, "
                               "no strategy returns computed (seed 44)"})

    plan = pd.DataFrame(rows)
    plan["year"] = plan["date"].apply(_year)
    plan["date"] = plan["date"].apply(lambda d: pd.Timestamp(d).date().isoformat())
    plan = plan.sort_values(["date", "day_type"]).reset_index(drop=True)
    plan = plan[["date", "day_type", "reason", "year"]]
    plan.to_csv(SAMPLE_PLAN_CSV, index=False)
    return plan


def apply_shrink(plan: pd.DataFrame, cuts: list) -> pd.DataFrame:
    """Shrink step 2/3 from the owner's order: fewer control days, then a smaller main sample.
    (Shrink step 1 -- dropping book venues -- doesn't change the plan csv; it's applied later,
    only to the book task list, in `iter_book_tasks`.)"""
    out = plan
    if "reduce random_dev to 10" in cuts:
        rd = out[out["day_type"] == "random_dev"].sort_values("date")
        keep_rd = rd.iloc[: min(10, len(rd))]
        out = pd.concat([out[out["day_type"] != "random_dev"], keep_rd])
    if "reduce stratified sample to 80" in cuts:
        main = out[out["day_type"].isin(["entry", "exit"])]
        rest = out[~out["day_type"].isin(["entry", "exit"])]
        rng = np.random.default_rng(42)
        keep_n = min(80, len(main))
        keep_idx = rng.choice(main.index.values, size=keep_n, replace=False)
        out = pd.concat([main.loc[sorted(keep_idx)], rest])
    return out.sort_values(["date", "day_type"]).reset_index(drop=True)


# =================================================================
# STEP 2 -- price the full plan with get_cost (calibration + extrapolation; see module docstring)
# =================================================================
def _eligible_venues(date_str: str) -> list:
    return [v for v, (_, _, first) in VENUES.items() if date_str >= first]


def calibrate_unit_costs(client: "db.Historical", plan: pd.DataFrame) -> dict:
    """Real (free) get_cost() calls for ONE pre-2023-03-28 day and ONE post-2023-03-28 day
    drawn from the actual plan, for every venue x window x schema combination. Returns
    {era: {"book_am": {venue: cost}, "book_pm": {...}, "trades": {...}, "imb_am": {...}, "imb_pm": {...}}}."""
    dates = sorted(plan["date"].unique())
    pre = [d for d in dates if d < "2023-03-28"]
    post = [d for d in dates if d >= "2023-03-28"]
    calib_days = {}
    if pre:
        calib_days["pre2023"] = pre[len(pre) // 2]
    if post:
        calib_days["post2023"] = post[len(post) // 2]

    def _price(dataset: str, schema: str, day: str, start_t: str, end_t: str) -> float:
        start = pd.Timestamp(f"{day} {start_t}", tz=TZ)
        end = pd.Timestamp(f"{day} {end_t}", tz=TZ)
        return client.metadata.get_cost(dataset=dataset, symbols=SYMBOLS, schema=schema,
                                         start=start, end=end, stype_in="raw_symbol")

    out = {}
    for era, day in calib_days.items():
        unit = {"book_am": {}, "book_pm": {}, "trades": {}, "imb_am": {}, "imb_pm": {}}
        venues_today = _eligible_venues(day)

        # each job is tagged (bucket, key) up front so results need no guessing afterwards
        jobs = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for v in venues_today:
                ds, schema, _ = VENUES[v]
                jobs[ex.submit(_price, ds, schema, day, *AM_WINDOW)] = ("book_am", v)
                jobs[ex.submit(_price, ds, schema, day, *PM_WINDOW)] = ("book_pm", v)
                jobs[ex.submit(_price, ds, "trades", day, *RTH_SESSION)] = ("trades", v)
            for v, ds in IMBALANCE_VENUES.items():
                jobs[ex.submit(_price, ds, "imbalance", day, *IMB_AM_WINDOW)] = ("imb_am", v)
                jobs[ex.submit(_price, ds, "imbalance", day, *IMB_PM_WINDOW)] = ("imb_pm", v)
            for f in as_completed(jobs):
                bucket, key = jobs[f]
                unit[bucket][key] = f.result()
        out[era] = {"day": day, **unit}

    # the module docstring says calibration results are "printed and saved" -- they were only
    # printed (Tester round 1 note); save them so the $ estimate is actually auditable later.
    import json
    CALIBRATION_JSON.write_text(json.dumps(out, indent=2, default=str))
    return out


def extrapolate_total(plan: pd.DataFrame, calib: dict, drop_book_venues: tuple = ()) -> dict:
    """Multiply each plan day's per-venue unit cost (from the matching era's calibration day)
    out across the full plan. Returns per-component totals and the grand total."""
    totals = {"book": 0.0, "trades": 0.0, "imbalance": 0.0}
    per_day = []
    for date_str in sorted(plan["date"].unique()):
        era = "post2023" if date_str >= "2023-03-28" else "pre2023"
        if era not in calib:
            era = next(iter(calib))   # only one era calibrated (tiny plan) -- use it for both
        unit = calib[era]
        venues_today = [v for v in _eligible_venues(date_str) if v not in drop_book_venues]
        book = sum(unit["book_am"].get(v, 0.0) + unit["book_pm"].get(v, 0.0) for v in venues_today)
        # dropped-from-book venues keep their trades pull (shrink step 1 keeps trades)
        trades_venues = _eligible_venues(date_str)
        trades = sum(unit["trades"].get(v, 0.0) for v in trades_venues)
        imbalance = sum(unit["imb_am"].get(v, 0.0) + unit["imb_pm"].get(v, 0.0) for v in IMBALANCE_VENUES)
        totals["book"] += book
        totals["trades"] += trades
        totals["imbalance"] += imbalance
        per_day.append({"date": date_str, "book": book, "trades": trades, "imbalance": imbalance})
    totals["grand_total"] = totals["book"] + totals["trades"] + totals["imbalance"]
    totals["per_day"] = per_day
    return totals


def price_and_maybe_shrink(client: "db.Historical", plan: pd.DataFrame):
    """PRICE FIRST, then apply the owner's shrink order if the estimate is over the $40 job cap.
    Returns (final_plan, final_estimate, drop_book_venues, cuts_applied)."""
    calib = calibrate_unit_costs(client, plan)
    print("Calibration days used:", {era: v["day"] for era, v in calib.items()})

    est = extrapolate_total(plan, calib)
    cuts = []
    drop_venues = ()
    print(f"Priced plan ({len(plan)} days): book=${est['book']:.2f} trades=${est['trades']:.2f} "
          f"imbalance=${est['imbalance']:.2f} TOTAL=${est['grand_total']:.2f} (job cap ${JOB_BUDGET_USD:.2f})")

    if est["grand_total"] > JOB_BUDGET_USD:
        cuts.append("drop book pulls for IEXG/EPRL/XASE/XBOS/XPSX (keep their trades)")
        drop_venues = tuple(DROP_BOOK_VENUES_IF_TIGHT)
        est = extrapolate_total(plan, calib, drop_book_venues=drop_venues)
        print(f"  after cut 1: TOTAL=${est['grand_total']:.2f}")

    if est["grand_total"] > JOB_BUDGET_USD:
        cuts.append("reduce random_dev to 10")
        plan = apply_shrink(plan, cuts)
        est = extrapolate_total(plan, calib, drop_book_venues=drop_venues)
        print(f"  after cut 2: TOTAL=${est['grand_total']:.2f} ({len(plan)} days)")

    if est["grand_total"] > JOB_BUDGET_USD:
        cuts.append("reduce stratified sample to 80")
        plan = apply_shrink(plan, cuts)
        est = extrapolate_total(plan, calib, drop_book_venues=drop_venues)
        print(f"  after cut 3: TOTAL=${est['grand_total']:.2f} ({len(plan)} days)")

    if cuts:
        plan.to_csv(SAMPLE_PLAN_CSV, index=False)   # shrink actually changes the saved plan
        CUTS_TXT.write_text(
            "Priced total exceeded the $40 job cap; cuts applied in the owner's order:\n"
            + "\n".join(f"  - {c}" for c in cuts) + "\n"
            + f"Final estimate: ${est['grand_total']:.2f} over {len(plan)} days.\n"
        )
        print("CUTS APPLIED (see data/liquidity/sample_plan_cuts.txt):")
        for c in cuts:
            print("  -", c)
    else:
        if CUTS_TXT.exists():
            CUTS_TXT.unlink()
    return plan, est, drop_venues, cuts


# =================================================================
# STEP 3 -- pull, process in memory, persist small outputs only
# =================================================================
def _downcast_book(df: pd.DataFrame) -> pd.DataFrame:
    """Top-10 price/size/count columns only, smaller dtypes (keeps files well under the 3GB
    disk rule): price float32, size/count int32 with NaN (no quote at that level) -> 0."""
    cols = [c for c in BOOK_COLS if c in df.columns]
    out = df[["ts_event"] + cols].copy()
    # mbp-1 feeds (IEX TOPS, NYSE National trades+BBO) only have level 0: add levels 1-9 as "no quote"
    # (price NaN, size/count 0) so the saved files have the same columns as the 10-level venues.
    for c in BOOK_COLS:
        if c not in out.columns:
            out[c] = np.nan if "_px_" in c else 0
    cols = [c for c in BOOK_COLS if c in out.columns]
    for c in cols:
        if c == "symbol":
            continue
        if "_px_" in c:
            out[c] = out[c].astype("float32")
        else:
            out[c] = out[c].fillna(0).astype("int32")
    return out


def repair_1s_stale_prices(book_dir: Path = None) -> int:
    """One-time, no-cost repair for *_1s.parquet files written by the pre-fix groupby(...).last()
    code (Tester round 1 bug -- see the comment in process_book_task). Wherever a level's size is
    0 there is no quote at that level, so any non-null price sitting next to that 0 is necessarily
    a stale leftover the old buggy groupby mixed in from an earlier row in the same second -- it
    is never a real (price, 0 size) observation -- so this can be repaired EXACTLY from the file
    alone, with no raw data and no new Databento spend: null out the price. Returns the number of
    files changed."""
    book_dir = book_dir if book_dir is not None else BOOK_DIR
    px_cols = [c for c in BOOK_COLS if "_px_" in c]
    n_changed = 0
    for f in sorted(book_dir.glob("*/*_1s.parquet")):
        df = pd.read_parquet(f)
        changed = False
        for px_c in px_cols:
            sz_c = px_c.replace("_px_", "_sz_")
            if px_c not in df.columns or sz_c not in df.columns:
                continue
            mask = (df[sz_c] == 0) & df[px_c].notna()
            if mask.any():
                df.loc[mask, px_c] = np.nan
                changed = True
        if changed:
            df.to_parquet(f, index=False)
            n_changed += 1
    return n_changed


def repair_1s_order_feed_from_keyminute(book_dir: Path = None) -> tuple:
    """One-time, no-cost repair for *_1s.parquet files written BEFORE the stable-sort fix above
    (Tester round 2 bug). The *_keyminute.parquet file for the SAME (date, venue, window) is built
    straight from the raw response (never sorted -- see process_book_task), so it still holds the
    exact feed order for its one-minute slice (09:30-09:31 "am", 15:59-16:00 "pm"). Every 1-second
    row that falls inside that minute can therefore be recomputed EXACTLY from the keyminute file
    and compared to what is on disk, with no new Databento spend. Seconds OUTSIDE the keyminute
    slice cannot be checked or repaired this way (the raw event stream outside that one minute was
    never kept, per the <3GB disk rule) -- see the module docstring for the residual estimate on
    those seconds (Tester round 2: 0.37% of snapshots, almost all on seconds with a tied ts_event).
    Returns (n_rows_fixed, n_files_touched)."""
    book_dir = book_dir if book_dir is not None else BOOK_DIR
    cols = [c for c in BOOK_COLS if c != "symbol"]
    n_rows_fixed = 0
    n_files_touched = 0
    for kf in sorted(book_dir.glob("*/*_keyminute.parquet")):
        sf = kf.with_name(kf.name.replace("_keyminute", "_1s"))
        if not sf.exists():
            continue
        k = pd.read_parquet(kf)
        s = pd.read_parquet(sf)
        if k.empty or s.empty:
            continue
        k = k.copy()
        k["ts_1s"] = k["ts_event"].dt.floor("1s")
        avail = [c for c in cols if c in k.columns and c in s.columns]
        if not avail:
            continue
        # k is still in feed order (it was never sorted), so .tail(1) per (symbol, ts_1s) is the
        # true last-in-feed-order row for every second this keyminute file covers.
        truth = (k.groupby(["symbol", "ts_1s"], as_index=False).tail(1)
                   [["symbol", "ts_1s"] + avail])
        s_idx = s.set_index(["symbol", "ts_1s"])
        t_idx = truth.set_index(["symbol", "ts_1s"])
        common = s_idx.index.intersection(t_idx.index)
        if len(common) == 0:
            continue
        old = s_idx.loc[common, avail].to_numpy(dtype=float)
        new = t_idx.loc[common, avail].to_numpy(dtype=float)
        same = (old == new) | (np.isnan(old) & np.isnan(new))
        n_diff = int((~same).any(axis=1).sum())
        if n_diff:
            fixed = s_idx.copy()
            fixed.loc[common, avail] = t_idx.loc[common, avail].astype(
                {c: s_idx[c].dtype for c in avail})
            fixed = fixed.reset_index()[s.columns]
            fixed.to_parquet(sf, index=False)
            n_rows_fixed += n_diff
            n_files_touched += 1
    return n_rows_fixed, n_files_touched


def flag_crossed_books_in_coverage(book_dir: Path = None, coverage_csv: Path = None,
                                    threshold: float = 0.05) -> int:
    """Tester round 2 ("KNOWN-BAD BOOK FILES ARE MARKED 'ok'"): a 1-second snapshot file whose
    top-of-book is crossed (bid_px_00 > ask_px_00) in more than `threshold` of its rows is a real
    exchange data-quality artifact (observed on a handful of 2018-2019 XNYS files -- a stale order
    that was never removed) -- this job is right NOT to alter real exchange data to "fix" it, but
    an unqualified "ok" in the coverage ledger hides it from anyone building a depth/capacity
    number off that ledger. Rewrites the matching row's status from "ok" to an "ERROR: ..." string
    (kept inside the existing ERROR/BUDGET_STOP status convention so the ledger's own status
    check -- every non-ok/empty row must read as a flag, never a silent "ok" -- still holds).
    A row that already reads "ERROR: missing symbols" is rewritten too, with the missing symbols named
    at the end: XNYS files before ~2019-11 lack WYNN and RRR, and only a status that starts with
    "ERROR: crossed" keeps a file out of the liquidity study (step3b).
    Idempotent and free (reads already-written files only). Returns the number of rows changed."""
    book_dir = book_dir if book_dir is not None else BOOK_DIR
    coverage_csv = coverage_csv if coverage_csv is not None else COVERAGE_CSV
    if not coverage_csv.exists():
        return 0
    cov = pd.read_csv(coverage_csv)
    n_fixed = 0
    for f in sorted(book_dir.glob("*/*_1s.parquet")):
        d = pd.read_parquet(f, columns=["symbol", "bid_px_00", "ask_px_00"])
        if d.empty:
            continue
        frac = float((d["bid_px_00"] > d["ask_px_00"]).mean())
        if frac <= threshold:
            continue
        date_str = f.parent.name
        venue, window = f.stem.split("_")[:2]
        mask = ((cov["date"] == date_str) & (cov["venue"] == venue) & (cov["window"] == window)
                 & (cov["kind"] == "book")
                 & ((cov["status"] == "ok") | cov["status"].str.startswith("ERROR: missing symbols", na=False)))
        if mask.any():
            missing = sorted(set(SYMBOLS) - set(d["symbol"]))
            cov.loc[mask, "status"] = (
                f"ERROR: crossed top-of-book {frac * 100:.1f}% of 1s snapshots "
                f"(real exchange data, not altered -- see notes/ANALYSIS_PLAN.md SLIPPAGE)"
                + (f"; missing symbols {missing}" if missing else ""))
            n_fixed += int(mask.sum())
    if n_fixed:
        _write_coverage_atomic(cov, coverage_csv)
    return n_fixed


def flag_degraded_days_in_coverage(client: "db.Historical", coverage_csv: Path = None,
                                    plan_dates: set = None) -> int:
    """Tester round 2: Databento's FREE metadata.get_dataset_condition endpoint marks some
    (dataset, day) pairs "degraded"; a pull against one of those days only emitted a BentoWarning
    to stderr and the coverage row still read a plain "ok". Looks up the condition for every
    VENUES dataset across the full pull window and rewrites any "ok" row for a flagged
    (venue, date) pair -- any kind (book/trades/imbalance), any window -- to an explicit ERROR
    status. Free (one metadata call per dataset; no get_range). If the condition endpoint is
    unreachable (no network / key here), prints a warning and returns 0 -- the rest of the job
    still runs. Returns the number of coverage rows changed."""
    coverage_csv = coverage_csv if coverage_csv is not None else COVERAGE_CSV
    if not coverage_csv.exists():
        return 0
    if plan_dates is None:
        plan_dates = set(pd.read_csv(SAMPLE_PLAN_CSV)["date"]) if SAMPLE_PLAN_CSV.exists() else set()
    flagged = []
    for v, (ds, _, _) in VENUES.items():
        try:
            cond = pd.DataFrame(client.metadata.get_dataset_condition(
                dataset=ds, start_date="2018-05-01", end_date="2026-09-30"))
        except Exception as e:
            print(f"  (dataset_condition unavailable for {ds}: {e} -- skipping)")
            continue
        if cond.empty or "date" not in cond.columns or "condition" not in cond.columns:
            continue
        bad = cond[cond["date"].astype(str).isin(plan_dates) & (cond["condition"] != "available")]
        flagged += [(v, str(d)) for d in bad["date"]]

    if not flagged:
        return 0
    cov = pd.read_csv(coverage_csv)
    n_fixed = 0
    for v, d in flagged:
        mask = (cov["venue"] == v) & (cov["date"] == d) & (cov["status"] == "ok")
        if mask.any():
            cov.loc[mask, "status"] = f"ERROR: databento dataset_condition degraded on {d} (not a pull failure)"
            n_fixed += int(mask.sum())
    if n_fixed:
        _write_coverage_atomic(cov, coverage_csv)
    return n_fixed


def process_book_task(client: "db.Historical", date_str: str, venue: str, window: str,
                       start_t: str, end_t: str) -> dict:
    out_dir = BOOK_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / f"{venue}_{window}_1s.parquet"
    key_path = out_dir / f"{venue}_{window}_keyminute.parquet"
    if _parquet_ok(snap_path) and _parquet_ok(key_path):
        return {"date": date_str, "venue": venue, "window": window, "kind": "book",
                "n_records": -1, "status": "skipped_cached"}

    ds, schema, _ = VENUES[venue]
    start = pd.Timestamp(f"{date_str} {start_t}", tz=TZ)
    end = pd.Timestamp(f"{date_str} {end_t}", tz=TZ)
    req = dict(dataset=ds, symbols=SYMBOLS, schema=schema, start=start, end=end, stype_in="raw_symbol")
    label = f"book {venue} {schema} {date_str} {window}"
    try:
        spend(client, label, req)
    except BudgetError as e:
        return {"date": date_str, "venue": venue, "window": window, "kind": "book",
                "n_records": 0, "status": f"BUDGET_STOP: {e}"}

    try:
        store = client.timeseries.get_range(**req)
        df = store.to_df(price_type="float", tz=TZ)
    except Exception as e:
        return {"date": date_str, "venue": venue, "window": window, "kind": "book",
                "n_records": 0, "status": f"ERROR: {type(e).__name__}: {e}"}

    if len(df) == 0:
        pd.DataFrame(columns=["ts_1s"] + BOOK_COLS).to_parquet(snap_path, index=False)
        pd.DataFrame(columns=["ts_event"] + BOOK_COLS).to_parquet(key_path, index=False)
        _note_bytes(snap_path); _note_bytes(key_path)
        return {"date": date_str, "venue": venue, "window": window, "kind": "book",
                "n_records": 0, "status": "empty"}

    df = df.reset_index(drop=True)
    n_raw = len(df)                  # raw records in the response; goes into the coverage row
    small = _downcast_book(df)
    del df, store                    # memory: the raw frame (~95 MB for the busiest window) and the response are not
                                     # needed again; freeing them before the sort/groupby below make more copies lowers
                                     # the total when tasks overlap (6 overlapping 249k-row tasks: +0.97 GB, was +1.24 GB)

    # (a) 1-second snapshots: the LAST whole row observed per symbol per 1-second bucket.
    # NOTE (Tester round 1 bug): groupby(...).last() takes the last NON-NULL value of each
    # column SEPARATELY, so if the newest row in a bucket has an empty level (price NaN, size 0,
    # already set) it silently keeps an OLDER row's stale price for that one column while taking
    # size 0 from the newest row -- a (price, 0 size) combination that never actually existed.
    # groupby(...).tail(1) instead keeps each group's last row intact as a single unit, so every
    # snapshot row is exactly one real observed book state, never a mix of two timestamps.
    # Tester round 2 bug: mbp-10 often emits several records with the SAME ts_event (one
    # aggressive order sweeping multiple levels in one event). pandas' default sort_values uses
    # quicksort, which is NOT stable, so it can reorder those tied rows even though the feed
    # itself already arrives in order -- then .tail(1) sometimes keeps an INTERMEDIATE book state
    # instead of the true last-in-feed-order one. kind="stable" (mergesort) guarantees tied rows keep
    # their original (feed) order, so "last row after a stable sort by ts_event" is always the
    # true last book state of that second.
    small["ts_1s"] = small["ts_event"].dt.floor("1s")
    snap_cols = ["symbol", "ts_1s"] + [c for c in BOOK_COLS if c != "symbol"]
    snap = (small.sort_values("ts_event", kind="stable")
                 .groupby(["symbol", "ts_1s"], as_index=False)
                 .tail(1)[snap_cols]
                 .sort_values(["symbol", "ts_1s"])
                 .reset_index(drop=True))
    snap.to_parquet(snap_path, index=False)

    # (b) exact book state at the key minute: fill minute (am) or last minute before close (pm)
    if window == "am":
        ks, ke = f"{date_str} 09:30:00", f"{date_str} 09:31:00"
    else:
        ks, ke = f"{date_str} 15:59:00", f"{date_str} 16:00:00"
    ks_ts, ke_ts = pd.Timestamp(ks, tz=TZ), pd.Timestamp(ke, tz=TZ)
    key_df = small[(small["ts_event"] >= ks_ts) & (small["ts_event"] < ke_ts)].drop(columns=["ts_1s"])
    key_df.to_parquet(key_path, index=False)

    _note_bytes(snap_path); _note_bytes(key_path)
    return {"date": date_str, "venue": venue, "window": window, "kind": "book",
            "n_records": n_raw, "status": "ok"}


def process_trades_task(client: "db.Historical", date_str: str, venue: str) -> dict:
    out_dir = TRADES_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    bars_path = out_dir / f"{venue}_1m.parquet"
    auction_path = out_dir / f"{venue}_auction.parquet"
    if _parquet_ok(bars_path) and _parquet_ok(auction_path):
        return {"date": date_str, "venue": venue, "window": "rth", "kind": "trades",
                "n_records": -1, "status": "skipped_cached"}

    ds, _, _ = VENUES[venue]
    start = pd.Timestamp(f"{date_str} {RTH_SESSION[0]}", tz=TZ)
    end = pd.Timestamp(f"{date_str} {RTH_SESSION[1]}", tz=TZ)
    req = dict(dataset=ds, symbols=SYMBOLS, schema="trades", start=start, end=end, stype_in="raw_symbol")
    label = f"trades {venue} {date_str}"
    try:
        spend(client, label, req)
    except BudgetError as e:
        return {"date": date_str, "venue": venue, "window": "rth", "kind": "trades",
                "n_records": 0, "status": f"BUDGET_STOP: {e}"}

    try:
        store = client.timeseries.get_range(**req)
        df = store.to_df(price_type="float", tz=TZ)
    except Exception as e:
        return {"date": date_str, "venue": venue, "window": "rth", "kind": "trades",
                "n_records": 0, "status": f"ERROR: {type(e).__name__}: {e}"}

    if len(df) == 0:
        pd.DataFrame(columns=["symbol", "minute", "open", "high", "low", "close", "volume", "n_trades"]).to_parquet(bars_path, index=False)
        pd.DataFrame(columns=["ts_event", "symbol", "price", "size", "side", "flags"]).to_parquet(auction_path, index=False)
        _note_bytes(bars_path); _note_bytes(auction_path)
        return {"date": date_str, "venue": venue, "window": "rth", "kind": "trades",
                "n_records": 0, "status": "empty"}

    df = df.reset_index(drop=True)
    df = df[df["action"] == "T"].copy()   # trades schema should already be trade-only; guard anyway
    df["minute"] = df["ts_event"].dt.floor("1min")

    # 1-minute bars per symbol: OHLC + volume + trade count (venue volume share input)
    bars = (df.sort_values("ts_event")
              .groupby(["symbol", "minute"])
              .agg(open=("price", "first"), high=("price", "max"), low=("price", "min"),
                   close=("price", "last"), volume=("size", "sum"), n_trades=("price", "count"))
              .reset_index())
    bars.to_parquet(bars_path, index=False)

    # raw prints near the close (15:59:30-16:02:00 ET): kept at full tick detail (incl. flags) so
    # a later job can pick out the official closing-cross print from size/flags -- see docstring.
    close_start = pd.Timestamp(f"{date_str} 15:59:30", tz=TZ)
    close_end = pd.Timestamp(f"{date_str} 16:02:00", tz=TZ)
    auction = df[(df["ts_event"] >= close_start) & (df["ts_event"] <= close_end)][
        ["ts_event", "symbol", "price", "size", "side", "flags"]
    ]
    auction.to_parquet(auction_path, index=False)

    _note_bytes(bars_path); _note_bytes(auction_path)
    return {"date": date_str, "venue": venue, "window": "rth", "kind": "trades",
            "n_records": len(df), "status": "ok"}


def process_imbalance_task(client: "db.Historical", date_str: str, venue: str, window: str,
                            start_t: str, end_t: str) -> dict:
    out_dir = IMBALANCE_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{venue}_{window}.parquet"
    if _parquet_ok(path):
        return {"date": date_str, "venue": venue, "window": window, "kind": "imbalance",
                "n_records": -1, "status": "skipped_cached"}

    ds = IMBALANCE_VENUES[venue]
    start = pd.Timestamp(f"{date_str} {start_t}", tz=TZ)
    end = pd.Timestamp(f"{date_str} {end_t}", tz=TZ)
    req = dict(dataset=ds, symbols=SYMBOLS, schema="imbalance", start=start, end=end, stype_in="raw_symbol")
    label = f"imbalance {venue} {date_str} {window}"
    try:
        spend(client, label, req)
    except BudgetError as e:
        return {"date": date_str, "venue": venue, "window": window, "kind": "imbalance",
                "n_records": 0, "status": f"BUDGET_STOP: {e}"}

    try:
        store = client.timeseries.get_range(**req)
        df = store.to_df(price_type="float", tz=TZ)
    except Exception as e:
        return {"date": date_str, "venue": venue, "window": window, "kind": "imbalance",
                "n_records": 0, "status": f"ERROR: {type(e).__name__}: {e}"}

    df.reset_index(drop=True).to_parquet(path, index=False)
    _note_bytes(path)
    return {"date": date_str, "venue": venue, "window": window, "kind": "imbalance",
            "n_records": len(df), "status": "ok" if len(df) else "empty"}


# ---------------------------------------------------------------- task list (tiered, resumable)
# Within each tier, days are interleaved (outer loop = day, inner loop = venue) rather than doing
# one venue's full 140 days before starting the next. That way a run that gets cut off (budget,
# disk, or wall-clock) still leaves EVERY sampled day with all of that tier's venues pulled,
# instead of 100% of a few days and 0% of the rest -- see the module docstring.
def iter_book_tasks(plan: pd.DataFrame, drop_venues: tuple = (), tiers: list = None):
    # sample_plan.csv can legitimately list the same date twice under two different day_types
    # (e.g. an exit day that was also drawn as a random_dev control day) -- dedupe here so that
    # date is only queued once (the output files are keyed on date+venue+window anyway, but an
    # un-deduped list can submit the same not-yet-cached task twice before either finishes).
    tiers = tiers if tiers is not None else VENUE_TIERS
    dates = sorted(plan["date"].unique().tolist())
    for tier in tiers:
        venues = [v for v in tier if v not in drop_venues]
        for date_str in dates:
            for venue in venues:
                _, _, first_day = VENUES[venue]
                if date_str < first_day:
                    continue
                yield ("book", date_str, venue, "am", *AM_WINDOW)
                yield ("book", date_str, venue, "pm", *PM_WINDOW)


def iter_trades_tasks(plan: pd.DataFrame):
    dates = sorted(plan["date"].unique().tolist())   # dedupe -- see iter_book_tasks comment
    for tier in VENUE_TIERS:
        for date_str in dates:
            for venue in tier:
                _, _, first_day = VENUES[venue]
                if date_str < first_day:
                    continue
                yield ("trades", date_str, venue)


def iter_imbalance_tasks(plan: pd.DataFrame):
    dates = sorted(plan["date"].unique().tolist())   # dedupe -- see iter_book_tasks comment
    for date_str in dates:
        for venue in IMBALANCE_VENUES:
            yield ("imbalance", date_str, venue, "am", *IMB_AM_WINDOW)
            yield ("imbalance", date_str, venue, "pm", *IMB_PM_WINDOW)


def run_pull(client: "db.Historical", plan: pd.DataFrame, drop_venues: tuple = (),
             time_budget_min: float | None = None) -> list:
    """Runs every task (book tiers, then trades, then imbalance) through a MAX_WORKERS-thread
    pool (3). Resumable: a task whose output file(s) already exist is skipped before it can cost
    anything -- and if such a cached task has no row in the coverage ledger (the run that wrote the files
    died before it could log them) its row is rebuilt from the files and logged now. Stops SUBMITTING new
    tasks once the job's $40 cap, the ~2.8GB disk cap, or (if given) the wall-clock time budget is hit;
    tasks already in flight are allowed to finish. If this main loop itself dies, the tasks that are queued
    but have not started are cancelled (only the <=3 already running finish)."""
    # Tester round 2 note: the old order (ALL book tiers, then trades, then imbalance) means a
    # budget/time/disk stop always cuts trades+imbalance FIRST -- the opposite of the owner's own
    # shrink order, which drops the small venues' BOOK first and keeps trades. Trades give venue
    # volume shares and imbalance gives the closing-auction size -- both load-bearing for the "how
    # much liquidity can we deploy" citation, and BOTH were reported fully un-pulled while book was
    # ~50% done -- so they now come right after the one tier the owner explicitly asked for by name
    # (tier 1: XNAS/XNYS/ARCX, the Nasdaq-vs-NYSE-vs-Arca comparison), ahead of EVERY other book
    # tier (Cboe included), not just tiers 3-4.
    tasks = (list(iter_book_tasks(plan, drop_venues, tiers=VENUE_TIERS[:1]))
             + list(iter_trades_tasks(plan))
             + list(iter_imbalance_tasks(plan))
             + list(iter_book_tasks(plan, drop_venues, tiers=VENUE_TIERS[1:])))
    print(f"Total tasks queued (book tier 1, trades, imbalance, book tiers 2-4): {len(tasks)}")

    t0 = time.time()
    results = []
    stop_reason = None
    logged_keys = _ledger_keys()     # tasks that already have a ledger row (see the skipped_cached branch below)
    n_recovered = 0                  # cached tasks whose missing ledger row was rebuilt from their files
    n_done = 0

    def _dispatch(task):
        kind = task[0]
        if kind == "book":
            _, date_str, venue, window, start_t, end_t = task
            return process_book_task(client, date_str, venue, window, start_t, end_t)
        if kind == "trades":
            _, date_str, venue = task
            return process_trades_task(client, date_str, venue)
        _, date_str, venue, window, start_t, end_t = task
        return process_imbalance_task(client, date_str, venue, window, start_t, end_t)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {}
        task_iter = iter(tasks)
        in_flight_cap = MAX_WORKERS * 4   # keep a modest queue of submitted-but-not-done futures

        def _refill():
            nonlocal stop_reason
            while len(futures) < in_flight_cap:
                if stop_reason:
                    return
                if time_budget_min is not None and (time.time() - t0) / 60.0 > time_budget_min:
                    stop_reason = f"TIME_BUDGET_STOP after {time_budget_min} min"
                    return
                if _disk_full():
                    stop_reason = f"DISK_STOP: new files reached ~{_new_bytes/1e6:.0f} MB (cap ~{MAX_NEW_BYTES/1e6:.0f} MB)"
                    return
                if _job_spent >= JOB_BUDGET_USD:
                    stop_reason = f"BUDGET_STOP: job spend reached ${_job_spent:.2f} (cap ${JOB_BUDGET_USD:.2f})"
                    return
                try:
                    t = next(task_iter)
                except StopIteration:
                    return
                futures[ex.submit(_dispatch, t)] = t

        try:
            _refill()
            while futures:
                done_now = [f for f in list(futures) if f.done()]
                if not done_now:
                    time.sleep(0.05)
                    continue
                for f in done_now:
                    task = futures.pop(f)
                    try:
                        r = f.result()
                    except Exception as e:
                        r = {"date": task[1], "venue": task[2], "window": task[3] if len(task) > 3 and task[0] != "trades" else "rth",
                             "kind": task[0], "n_records": 0, "status": f"ERROR: {type(e).__name__}: {e}"}
                    results.append(r)
                    key = (r["kind"], r["venue"], r["date"], r["window"])
                    if r["status"] != "skipped_cached":
                        _log_coverage(r)
                        logged_keys.add(key)
                    elif key not in logged_keys:
                        # RESUME REPAIR (crash audit D2): the files are already on disk but the run that wrote them
                        # died before it could log them (only this main thread writes the ledger). Rebuild the row.
                        row = _coverage_row_from_files(r["kind"], r["date"], r["venue"], r["window"])
                        if row is not None:
                            _log_coverage(row)
                            logged_keys.add(key)
                            n_recovered += 1
                    n_done += 1
                    if n_done % 50 == 0:
                        print(f"  ...{n_done}/{len(tasks)} tasks done, job spend ${_job_spent:.4f}, "
                              f"new bytes {_new_bytes/1e6:.1f} MB, elapsed {(time.time()-t0)/60:.1f} min")
                _refill()
        except BaseException:
            # The main loop died (Ctrl-C, or Windows out of resources as at 06:56 on 2026-10-03). Cancel the tasks
            # that are queued but have not started, so they cannot make more PAID requests nobody logs; the <=3
            # already running finish when the `with` block exits, and the next run logs their files (see above).
            ex.shutdown(wait=False, cancel_futures=True)
            raise

    elapsed_min = (time.time() - t0) / 60.0
    print(f"Pull finished (or stopped): {n_done} tasks processed in {elapsed_min:.1f} min.")
    if n_recovered:
        print(f"Logged {n_recovered} coverage row(s) for cached files that had no ledger row (rebuilt from the files).")
    if stop_reason:
        print(f"STOPPED EARLY: {stop_reason} -- rerun the same command to resume (finished "
              f"(venue, date, window) outputs are skipped automatically).")
    return results


# =================================================================
# main
# =================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibrate-only", action="store_true",
                    help="Build the plan and print the priced total; pull nothing.")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="Stop submitting new pulls after this many wall-clock minutes "
                         "(the run is always resumable; rerun with no flag to continue).")
    ap.add_argument("--repair-1s-only", action="store_true",
                    help="Tester round 1 fix: repair already-written *_1s.parquet files in place "
                         "(stale price on a 0-size level from the old groupby(...).last() bug) "
                         "and exit. No network calls, no spend, no new pulls.")
    ap.add_argument("--reconcile-coverage-only", action="store_true",
                    help="Tester round 1 fix: rewrite _coverage.csv rows from 'ok' to 'ERROR: "
                         "missing symbols [...]' wherever a *_1s.parquet file is missing one of "
                         "the 4 SYMBOLS, and exit. No network calls, no spend.")
    ap.add_argument("--repair-order-only", action="store_true",
                    help="Tester round 2 fix: repair already-written *_1s.parquet files in place "
                         "using the matching *_keyminute.parquet file's feed order (unstable-sort "
                         "bug) and exit. No network calls, no spend.")
    ap.add_argument("--flag-crossed-only", action="store_true",
                    help="Tester round 2 fix: flag _coverage.csv rows whose 1s file is crossed "
                         ">5%% of the time and exit. No network calls, no spend.")
    ap.add_argument("--flag-degraded-only", action="store_true",
                    help="Tester round 2 fix: flag _coverage.csv rows for days Databento's FREE "
                         "dataset_condition endpoint marks degraded, and exit. One metadata call "
                         "per venue, no spend.")
    ap.add_argument("--backfill-coverage-only", action="store_true",
                    help="Crash repair: append the _coverage.csv rows that finished files on disk are "
                         "missing (a crash can kill the run between writing a file and logging its row), "
                         "and exit. No network calls, no spend.")
    ap.add_argument("--dedupe-coverage-only", action="store_true",
                    help="Crash repair: keep only the LAST _coverage.csv row of each task (a failed task "
                         "that was pulled again leaves two), and exit. No network calls, no spend.")
    args = ap.parse_args()

    if args.repair_1s_only:
        n = repair_1s_stale_prices()
        print(f"Repaired {n} *_1s.parquet file(s) (stale price on a 0-size level set to NaN).")
        return
    if args.reconcile_coverage_only:
        n = reconcile_coverage_symbol_gaps()
        print(f"Reconciled {n} coverage row(s) from 'ok' to an explicit missing-symbols status.")
        return
    if args.repair_order_only:
        n_rows, n_files = repair_1s_order_feed_from_keyminute()
        print(f"Repaired {n_rows} snapshot row(s) across {n_files} *_1s.parquet file(s) "
              f"(unstable-sort bug, feed order restored from the matching keyminute file).")
        return
    if args.flag_crossed_only:
        n = flag_crossed_books_in_coverage()
        print(f"Flagged {n} coverage row(s) as crossed top-of-book (not altered, see status text).")
        return
    if args.flag_degraded_only:
        client = db.Historical(key=databento_key())
        n = flag_degraded_days_in_coverage(client)
        print(f"Flagged {n} coverage row(s) as Databento dataset_condition degraded.")
        return
    if args.backfill_coverage_only:
        rows = backfill_coverage_from_files()
        print(f"Backfilled {len(rows)} coverage row(s) from finished files that had none.")
        for r in rows:
            print(f"  + {r['kind']} {r['venue']} {r['date']} {r['window']}: n_records={r['n_records']} status={r['status']}")
        return
    if args.dedupe_coverage_only:
        n = dedupe_coverage_rows()
        print(f"Removed {n} superseded/repeated coverage row(s) (kept the last row of each task).")
        return

    print("=" * 70)
    print("STEP 0: repairing already-written 1-second snapshots (Tester round 1 bug fix, free)")
    n_repaired = repair_1s_stale_prices()
    print(f"Repaired {n_repaired} *_1s.parquet file(s) in place (no spend, no re-pull).")

    print("=" * 70)
    print("STEP 0b: repairing 1s snapshot feed-order from keyminute files (Tester round 2, free)")
    n_rows, n_files = repair_1s_order_feed_from_keyminute()
    print(f"Repaired {n_rows} snapshot row(s) across {n_files} file(s) (unstable-sort bug).")

    print("=" * 70)
    print("STEP 1: building the sample plan")
    plan = build_sample_plan()
    print(plan["day_type"].value_counts())
    print(f"Wrote {SAMPLE_PLAN_CSV} ({len(plan)} rows)")

    client = db.Historical(key=databento_key())

    print("=" * 70)
    print("STEP 2: pricing the full plan (get_cost, calibration + extrapolation)")
    print(f"This job's spend so far (all earlier runs): ${_job_spent:.4f} of ${JOB_BUDGET_USD:.2f} job cap")
    plan, est, drop_venues, cuts = price_and_maybe_shrink(client, plan)

    if args.calibrate_only:
        print("--calibrate-only: stopping before any get_range call.")
        return

    print("=" * 70)
    print("STEP 2b: backfilling coverage rows for finished files that have none (crash repair, free)")
    rows = backfill_coverage_from_files()
    print(f"Backfilled {len(rows)} coverage row(s).")

    print("=" * 70)
    print(f"STEP 3: pulling (budget- and disk-guarded, resumable, <={MAX_WORKERS} workers)")
    print(f"Spend so far on the project ledger before this job's pulls: ${_project_spent:.4f}")
    results = run_pull(client, plan, drop_venues=drop_venues, time_budget_min=args.time_budget_min)

    print("=" * 70)
    df = pd.DataFrame(results)
    if len(df):
        print(df.groupby(["kind", "status"]).size())
    print(f"This job's spend: ${_job_spent:.4f} (cap ${JOB_BUDGET_USD:.2f})")
    print(f"Project spend now: ${_project_spent:.4f} (cap ${DB_BUDGET_USD:.2f})")
    print(f"New bytes written: {_new_bytes/1e6:.1f} MB (cap ~{MAX_NEW_BYTES/1e6:.0f} MB)")
    print(f"Coverage ledger: {COVERAGE_CSV}")

    print("=" * 70)
    print("STEP 3b: one ledger row per task - a task that failed and was pulled again keeps only its last row (free)")
    n_deduped = dedupe_coverage_rows()
    print(f"Removed {n_deduped} superseded/repeated coverage row(s).")

    print("=" * 70)
    print("STEP 4: reconciling coverage ledger for per-file symbol gaps (Tester round 1, free)")
    n_reconciled = reconcile_coverage_symbol_gaps()
    print(f"Reconciled {n_reconciled} coverage row(s) (status 'ok' -> explicit missing-symbols).")

    print("=" * 70)
    print("STEP 5: flagging crossed-book files in the coverage ledger (Tester round 2, free)")
    n_crossed = flag_crossed_books_in_coverage()
    print(f"Flagged {n_crossed} coverage row(s) as crossed top-of-book.")

    print("=" * 70)
    print("STEP 6: flagging Databento-degraded days in the coverage ledger (Tester round 2, free)")
    n_degraded = flag_degraded_days_in_coverage(client)
    print(f"Flagged {n_degraded} coverage row(s) as dataset_condition degraded.")


if __name__ == "__main__":
    main()
