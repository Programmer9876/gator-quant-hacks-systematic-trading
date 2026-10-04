"""
step3c_holdout_book_pull.py  --  pull order-book (mbp-10) snapshots for 2025-01 .. 2026-09

PURPOSE: LIQUIDITY DESCRIPTION ONLY (decision D40). We want to know how much displayed depth MGM, WYNN,
RRR and BYD really had in the untouched 2025-26 period. Nothing here (or in step3d) computes signals,
trades or P&L for 2025+, and nothing it writes feeds the development backtest.

What it pulls
  * datasets XNAS.ITCH (Nasdaq) and XNYS.PILLAR (NYSE), schema mbp-10 (top 10 price levels per side)
  * symbols MGM, WYNN, RRR, BYD
  * every NYSE trading day 2025-01-02 .. 2026-09-30, two one-hour windows per day:
        am = 09:30-10:30 New York time,  pm = 15:00-16:00 New York time
    On early-close days (1 pm close) the pm window is the last hour before the close (12:00-13:00).
    New York times are converted to UTC with the proper daylight-saving rule (pandas does this).

What it saves (data/raw/databento/book_holdout/<date>_<VENUE>_<window>.parquet)
  The LAST book state of every 1-second bucket per symbol (top 10 levels, prices float32, sizes int32).
  We do not keep every raw event: a full hour of mbp-10 for four names is ~100-250 MB per file and the
  whole job would not fit on disk. step3d samples the book once a minute, so 1-second states are plenty.

Money rules
  * metadata.get_cost() (free) is called before EVERY request and the cost is appended to
    data/raw/databento/spend_log.csv  (timestamp, request, cost). Our rows start with "holdout_book ".
  * HARD BUDGET for this job: $15. A request that would take this job over $15 (or the whole project over
    DB_BUDGET_USD) is NOT sent, and the run stops. Files already on disk are skipped on a rerun.

Run (from the project folder):
    python -m src.step3c_holdout_book_pull --estimate-only      # price a few days for free, print the total
    python -m src.step3c_holdout_book_pull                      # pull everything (resumable)
"""
import src  # noqa: F401  (installs the memory guard - project rule)

import argparse
import datetime as dt
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import databento_key, RAW_DB, TZ, DB_BUDGET_USD

# ---------------------------------------------------------------- settings
SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]
DATASETS = {"XNAS": "XNAS.ITCH", "XNYS": "XNYS.PILLAR"}     # short venue name -> Databento dataset
FIRST_DAY, LAST_DAY = "2025-01-02", "2026-09-30"
JOB_BUDGET_USD = 15.0              # hard cap for this job (owner priced it at about $10)
MAX_WORKERS = 3                    # parallel requests (kept low for memory, same as step3a)
LABEL_PREFIX = "holdout_book "     # every spend_log row of this job starts with this

OUT_DIR = RAW_DB / "book_holdout"
SPEND_LOG = RAW_DB / "spend_log.csv"

# the columns we keep: symbol, 1-second bucket, and price/size of the 10 levels on each side
LEVELS = range(10)
PX_COLS = [f"{s}_px_{i:02d}" for i in LEVELS for s in ("bid", "ask")]
SZ_COLS = [f"{s}_sz_{i:02d}" for i in LEVELS for s in ("bid", "ask")]


class BudgetError(RuntimeError):
    """Raised instead of sending a request that would break the budget."""


# ---------------------------------------------------------------- calendar and windows
def session_table(first: str = FIRST_DAY, last: str = LAST_DAY) -> pd.DataFrame:
    """One row per NYSE trading day: date (text) and the close time in New York time ("16:00" or "13:00")."""
    import pandas_market_calendars as mcal
    sched = mcal.get_calendar("NYSE").schedule(start_date=first, end_date=last)
    close_ny = sched["market_close"].dt.tz_convert(TZ)
    return pd.DataFrame({"date": sched.index.strftime("%Y-%m-%d"),
                         "close_ny": close_ny.dt.strftime("%H:%M").to_numpy()})


def day_windows(date_str: str, close_ny: str = "16:00") -> dict:
    """The two one-hour windows of a day as UTC timestamps: {"am": (start, end), "pm": (start, end)}.
    am = 09:30-10:30 New York; pm = the last hour before the close (15:00-16:00, or 12:00-13:00 on early closes)."""
    def ny(hhmm):
        return pd.Timestamp(f"{date_str} {hhmm}", tz=TZ)    # New York wall-clock time (DST-aware)
    close = ny(close_ny)
    am = (ny("09:30"), ny("10:30"))
    pm = (close - pd.Timedelta(hours=1), close)
    return {"am": tuple(t.tz_convert("UTC") for t in am), "pm": tuple(t.tz_convert("UTC") for t in pm)}


def out_path(date_str: str, venue: str, window: str, out_dir: Path = None) -> Path:
    return (out_dir or OUT_DIR) / f"{date_str}_{venue}_{window}.parquet"


def build_tasks(sessions: pd.DataFrame) -> list:
    """Every (date, venue, window). Days are ordered 'every 4th day first' so that if the budget ever stops the run
    early, the days already done are spread over the whole period rather than only the first months."""
    rows = list(sessions.itertuples(index=False))
    order = sorted(range(len(rows)), key=lambda i: (i % 4, i))
    tasks = []
    for i in order:
        r = rows[i]
        for window in ("am", "pm"):
            for venue in DATASETS:
                tasks.append({"date": r.date, "close_ny": r.close_ny, "venue": venue, "window": window})
    return tasks


# ---------------------------------------------------------------- money: ledger + budget
class Budget:
    """Tracks this job's spend and the project's spend, and refuses a request that would break a cap."""

    def __init__(self, spend_log: Path = None, job_cap: float = JOB_BUDGET_USD, project_cap: float = DB_BUDGET_USD):
        self.spend_log = spend_log or SPEND_LOG
        self.job_cap, self.project_cap = job_cap, project_cap
        self.lock = threading.Lock()
        self.job_spent, self.project_spent = 0.0, 0.0
        if self.spend_log.exists():
            led = pd.read_csv(self.spend_log)
            self.project_spent = float(led["cost"].sum())
            mine = led[led["request"].astype(str).str.startswith(LABEL_PREFIX)]
            self.job_spent = float(mine["cost"].sum())       # earlier runs of this job count too

    def charge(self, label: str, cost: float) -> None:
        """Log the cost and add it to the totals, or raise BudgetError (and log nothing) if it does not fit."""
        with self.lock:
            if self.job_spent + cost > self.job_cap:
                raise BudgetError(f"{label}: ${cost:.5f} would take the job from ${self.job_spent:.4f} "
                                  f"over its ${self.job_cap:.2f} cap")
            if self.project_spent + cost > self.project_cap:
                raise BudgetError(f"{label}: ${cost:.5f} would take the project from ${self.project_spent:.4f} "
                                  f"over its ${self.project_cap:.2f} cap")
            self.job_spent += cost
            self.project_spent += cost
            row = pd.DataFrame([{"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                                 "request": label, "cost": cost}])
            row.to_csv(self.spend_log, mode="a", header=not self.spend_log.exists(), index=False)


# ---------------------------------------------------------------- one request
def parquet_ok(path: Path) -> bool:
    """True if the file exists and is a readable parquet file (a half-written file is not 'done')."""
    if not path.exists():
        return False
    try:
        import pyarrow.parquet as pq
        pq.ParquetFile(path)
        return True
    except Exception:
        return False


def to_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """Raw mbp-10 events -> the last book state per symbol per 1-second bucket (small dtypes)."""
    keep = ["ts_event", "symbol"] + PX_COLS + SZ_COLS
    df = df[keep].copy()
    df["ts_1s"] = df["ts_event"].dt.floor("1s")
    # stable sort keeps events that share a timestamp in feed order, so tail(1) is the true last state
    snap = (df.sort_values("ts_event", kind="stable").groupby(["symbol", "ts_1s"], as_index=False).tail(1)
              .drop(columns=["ts_event"]).sort_values(["symbol", "ts_1s"]).reset_index(drop=True))
    for c in PX_COLS:
        snap[c] = snap[c].astype("float32")
    for c in SZ_COLS:
        snap[c] = snap[c].fillna(0).astype("int32")
    return snap[["symbol", "ts_1s"] + PX_COLS + SZ_COLS]


def pull_one(client, budget: Budget, task: dict, out_dir: Path = None) -> str:
    """Price (free), log, then download one (date, venue, window). Returns a short status text."""
    path = out_path(task["date"], task["venue"], task["window"], out_dir)
    if parquet_ok(path):
        return "cached"
    start, end = day_windows(task["date"], task["close_ny"])[task["window"]]
    req = dict(dataset=DATASETS[task["venue"]], symbols=SYMBOLS, schema="mbp-10",
               start=start, end=end, stype_in="raw_symbol")
    cost = client.metadata.get_cost(**req)                                       # free
    label = f"{LABEL_PREFIX}{req['dataset']} mbp-10 {task['date']} {task['window']}"
    budget.charge(label, cost)                                                   # raises BudgetError if too dear
    store = client.timeseries.get_range(**req)
    df = store.to_df(price_type="float", tz=TZ).reset_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(df) == 0:
        snap = pd.DataFrame(columns=["symbol", "ts_1s"] + PX_COLS + SZ_COLS)
    else:
        snap = to_snapshots(df)
    snap.to_parquet(path, index=False)
    return "ok" if len(df) else "empty"


def run_pull(client, tasks: list, budget: Budget, out_dir: Path = None, workers: int = MAX_WORKERS) -> dict:
    """Run all tasks with a few worker threads. The first BudgetError stops everything (no more requests)."""
    stop = threading.Event()
    counts = {"ok": 0, "empty": 0, "cached": 0, "error": 0, "skipped_after_stop": 0}
    lock = threading.Lock()

    def work(task):
        if stop.is_set():
            status = "skipped_after_stop"
        else:
            try:
                status = pull_one(client, budget, task, out_dir)
            except BudgetError as e:
                stop.set()
                print(f"BUDGET STOP: {e}", flush=True)
                status = "skipped_after_stop"
            except Exception as e:                           # network trouble etc: leave the file missing, rerun resumes
                print(f"ERROR {task['date']} {task['venue']} {task['window']}: {type(e).__name__}: {e}", flush=True)
                status = "error"
        with lock:
            counts[status] += 1
            n = sum(counts.values())
            if n % 25 == 0:
                print(f"{dt.datetime.now():%H:%M:%S} {n}/{len(tasks)} tasks {counts} "
                      f"job spend ${budget.job_spent:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, tasks))
    return counts


def estimate_total(client, sessions: pd.DataFrame, n_days: int = 6) -> float:
    """Free: price every (venue, window) on a few spread-out days and scale up to all days."""
    pick = sessions.iloc[np.linspace(0, len(sessions) - 1, n_days).astype(int)]
    total = 0.0
    for r in pick.itertuples(index=False):
        for window, (start, end) in day_windows(r.date, r.close_ny).items():
            for ds in DATASETS.values():
                c = client.metadata.get_cost(dataset=ds, symbols=SYMBOLS, schema="mbp-10",
                                             start=start, end=end, stype_in="raw_symbol")
                total += c
        print(f"  priced {r.date}: running sum ${total:.4f}", flush=True)
    return total / n_days * len(sessions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true", help="price a few days (free) and stop")
    args = ap.parse_args()

    import databento as db
    client = db.Historical(databento_key())             # the key is never printed
    sessions = session_table()
    tasks = build_tasks(sessions)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(sessions)} trading days, {len(tasks)} requests, early closes: "
          f"{list(sessions.loc[sessions.close_ny != '16:00', 'date'])}", flush=True)

    if args.estimate_only:
        est = estimate_total(client, sessions)
        print(f"ESTIMATED total for all days: ${est:.2f} (job cap ${JOB_BUDGET_USD:.2f})")
        return

    budget = Budget()
    print(f"job spend so far ${budget.job_spent:.4f}, project ${budget.project_spent:.4f}", flush=True)
    counts = run_pull(client, tasks, budget)
    print(f"DONE {counts}; job spend ${budget.job_spent:.4f}; project ${budget.project_spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
