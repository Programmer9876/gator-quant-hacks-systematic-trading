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
  * Other pull programs may be running and write the same spend_log.csv: the log is read again before every request
    and stays locked (ledger_lock) until our own row is in it.

EXTENSION (full-day liquidity test, owner request): the same pull, other windows.  --window picks the job:
    ampm   (default)  the two one-hour windows above, spend label prefix "holdout_book "  (job cap $15)
    midday            10:30 -> one hour before the close (10:30-15:00; 10:30-12:00 on the 3 early closes), mbp-10,
                      so that am + midday + pm = the COMPLETE regular session 09:30-16:00 (09:30-13:00 early closes).
                      Besides the book, each 1-second bucket also carries the TRADES seen in that second
                      (tr_n = number of trade records, tr_sh = shares, tr_usd = dollars; mbp-10 'T' records).
                      Spend label prefix "holdout_book_midday ", job cap $20.
    trades            the TRADE records only (schema "trades", ~10-15% of the mbp-10 price) for the am and pm windows,
                      because the files from the first job kept no trades.  Files <date>_<VENUE>_am_trades.parquet /
                      _pm_trades.parquet with columns symbol, ts_1s, tr_n, tr_sh, tr_usd.  Same job as midday: its
                      spend label starts with "holdout_book_midday trades " and counts against the SAME $20 cap.
    (In the mbp-10 stream a trade is always action 'T'; there is no separate 'F' record, and the trade records equal
    the "trades" schema record for record - checked on a probe window before the pull.)

Run (from the project folder):
    python -m src.step3c_holdout_book_pull --estimate-only      # price a few days for free, print the total
    python -m src.step3c_holdout_book_pull                      # pull everything (resumable)
    python -m src.step3c_holdout_book_pull --window midday      # the 10:30-15:00 pull (resumable)
    python -m src.step3c_holdout_book_pull --window trades      # trades for the am and pm windows
"""
import src  # noqa: F401  (installs the memory guard - project rule)

import argparse
import contextlib
import datetime as dt
import gc
import threading
import time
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
MIDDAY_PREFIX = "holdout_book_midday "      # spend_log prefix of the midday + trades job (does NOT start with LABEL_PREFIX)
MIDDAY_JOB_BUDGET_USD = 20.0       # hard cap for the midday + trades job (owner priced midday at about $14)
CHUNK_ROWS = 100_000               # midday files are read from disk in pieces of this many records (memory guard)

# the pull windows: file suffix -> (which span of the day, Databento schema, label prefix, keep trades in the file)
WINDOW_SPEC = {
    "am":         dict(span="am",     schema="mbp-10", prefix=LABEL_PREFIX,  trades=False),
    "pm":         dict(span="pm",     schema="mbp-10", prefix=LABEL_PREFIX,  trades=False),
    "midday":     dict(span="midday", schema="mbp-10", prefix=MIDDAY_PREFIX, trades=True),
    "am_trades":  dict(span="am",     schema="trades", prefix=MIDDAY_PREFIX + "trades ", trades=True),
    "pm_trades":  dict(span="pm",     schema="trades", prefix=MIDDAY_PREFIX + "trades ", trades=True),
}
JOBS = {"ampm": ("am", "pm"), "midday": ("midday",), "trades": ("am_trades", "pm_trades")}
TRADE_COLS = ["tr_n", "tr_sh", "tr_usd"]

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
    """The windows of a day as UTC timestamps: {"am": (start, end), "pm": ..., "midday": ..., "full": ...}.
    am = 09:30-10:30 New York; pm = the last hour before the close (15:00-16:00, or 12:00-13:00 on early closes);
    midday = the gap between them (10:30-15:00, or 10:30-12:00 on early closes), so am + midday + pm = the whole
    session; full = 09:30 to the close."""
    def ny(hhmm):
        return pd.Timestamp(f"{date_str} {hhmm}", tz=TZ)    # New York wall-clock time (DST-aware)
    close = ny(close_ny)
    spans = {"am": (ny("09:30"), ny("10:30")),
             "pm": (close - pd.Timedelta(hours=1), close),
             "midday": (ny("10:30"), close - pd.Timedelta(hours=1)),
             "full": (ny("09:30"), close)}
    return {k: tuple(t.tz_convert("UTC") for t in v) for k, v in spans.items()}


def out_path(date_str: str, venue: str, window: str, out_dir: Path = None) -> Path:
    return (out_dir or OUT_DIR) / f"{date_str}_{venue}_{window}.parquet"


def build_tasks(sessions: pd.DataFrame, windows: tuple = ("am", "pm")) -> list:
    """Every (date, venue, window). Days are ordered 'every 4th day first' so that if the budget ever stops the run
    early, the days already done are spread over the whole period rather than only the first months."""
    rows = list(sessions.itertuples(index=False))
    order = sorted(range(len(rows)), key=lambda i: (i % 4, i))
    tasks = []
    for i in order:
        r = rows[i]
        for window in windows:
            for venue in DATASETS:
                tasks.append({"date": r.date, "close_ny": r.close_ny, "venue": venue, "window": window})
    return tasks


# ---------------------------------------------------------------- money: ledger + budget
@contextlib.contextmanager
def ledger_lock(spend_log: Path):
    """Hold this from reading the shared spend log until your own row is in it; otherwise two pull programs that run at the
    same time can both spend the last dollars of a cap. The system drops the lock when a program ends, however it ends.
    If the lock cannot be had, the error goes up and the request is not sent."""
    with open(spend_log.with_name(spend_log.name + ".lock"), "ab") as fh:
        try:
            import fcntl
        except ImportError:                                   # Windows
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)    # tries for 10 seconds, then OSError
            try:
                yield
            finally:
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh, fcntl.LOCK_EX)
            yield                                             # closing the file drops the lock


class Budget:
    """Tracks this job's spend and the project's spend, and refuses a request that would break a cap."""

    def __init__(self, spend_log: Path = None, job_cap: float = JOB_BUDGET_USD, project_cap: float = DB_BUDGET_USD,
                 prefix: str = LABEL_PREFIX):
        self.spend_log = spend_log or SPEND_LOG
        self.job_cap, self.project_cap = job_cap, project_cap
        self.prefix = prefix
        self.lock = threading.Lock()
        self.job_spent, self.project_spent = 0.0, 0.0
        self._read_ledger()

    def _read_ledger(self) -> None:
        """Raise both totals to what the ledger holds now (they never go down while this run lasts)."""
        if self.spend_log.exists():
            led = pd.read_csv(self.spend_log)
            self.project_spent = max(self.project_spent, float(led["cost"].sum()))
            mine = led[led["request"].astype(str).str.startswith(self.prefix)]
            self.job_spent = max(self.job_spent, float(mine["cost"].sum()))       # earlier runs of this job count too

    def charge(self, label: str, cost: float) -> None:
        """Log the cost and add it to the totals, or raise BudgetError (and log nothing) if it does not fit."""
        with self.lock, ledger_lock(self.spend_log):
            self._read_ledger()                              # another program may have spent money since our last request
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


def trade_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """The TRADE records of a raw frame (action 'T', size > 0) summed per symbol and 1-second bucket:
    tr_n = number of trade records, tr_sh = shares, tr_usd = price x shares in dollars."""
    cols = ["symbol", "ts_1s"] + TRADE_COLS
    t = df.loc[(df["action"] == "T") & (df["size"] > 0), ["ts_event", "symbol", "price", "size"]]
    if t.empty:
        return pd.DataFrame({"symbol": pd.Series(dtype="str"),
                             "ts_1s": pd.Series(dtype=f"datetime64[ns, {TZ}]"),
                             "tr_n": pd.Series(dtype="int32"), "tr_sh": pd.Series(dtype="int64"),
                             "tr_usd": pd.Series(dtype="float64")})[cols]
    t = t.assign(ts_1s=t["ts_event"].dt.floor("1s"), usd=t["price"].astype("float64") * t["size"].astype("float64"))
    g = t.groupby(["symbol", "ts_1s"], as_index=False).agg(tr_n=("size", "size"), tr_sh=("size", "sum"), tr_usd=("usd", "sum"))
    g["tr_n"], g["tr_sh"], g["tr_usd"] = g["tr_n"].astype("int32"), g["tr_sh"].astype("int64"), g["tr_usd"].astype("float64")
    return g[cols]


def to_snapshots(df: pd.DataFrame, with_trades: bool = False) -> pd.DataFrame:
    """Raw mbp-10 events -> the last book state per symbol per 1-second bucket (small dtypes).
    with_trades=True adds tr_n / tr_sh / tr_usd: the trades seen in that second (see trade_seconds)."""
    keep = ["ts_event", "symbol"] + PX_COLS + SZ_COLS
    trd = trade_seconds(df) if with_trades else None             # before the book columns are thinned out
    df = df[keep].copy()
    df["ts_1s"] = df["ts_event"].dt.floor("1s")
    # stable sort keeps events that share a timestamp in feed order, so tail(1) is the true last state
    snap = (df.sort_values("ts_event", kind="stable").groupby(["symbol", "ts_1s"], as_index=False).tail(1)
              .drop(columns=["ts_event"]).sort_values(["symbol", "ts_1s"]).reset_index(drop=True))
    for c in PX_COLS:
        snap[c] = snap[c].astype("float32")
    for c in SZ_COLS:
        snap[c] = snap[c].fillna(0).astype("int32")
    snap = snap[["symbol", "ts_1s"] + PX_COLS + SZ_COLS]
    if with_trades:                                              # every trade second is also a book second: left join is complete
        snap = snap.merge(trd, on=["symbol", "ts_1s"], how="left")
        snap["tr_n"], snap["tr_sh"] = snap["tr_n"].fillna(0).astype("int32"), snap["tr_sh"].fillna(0).astype("int64")
        snap["tr_usd"] = snap["tr_usd"].fillna(0.0).astype("float64")
    return snap


def combine_parts(parts: list) -> pd.DataFrame:
    """Join the per-chunk results of one request. A second that straddles two chunks appears twice: keep the LAST book
    state and ADD the trades."""
    allp = pd.concat(parts, ignore_index=True).sort_values(["symbol", "ts_1s"], kind="stable").reset_index(drop=True)
    key = ["symbol", "ts_1s"]
    if not allp.duplicated(key).any():
        return allp
    tr = [c for c in TRADE_COLS if c in allp.columns]
    out = allp.drop_duplicates(key, keep="last").drop(columns=tr).reset_index(drop=True)
    if tr:
        out = out.merge(allp.groupby(key, as_index=False)[tr].sum(), on=key, how="left")
        for c, dtp in (("tr_n", "int32"), ("tr_sh", "int64"), ("tr_usd", "float64")):
            if c in out.columns:
                out[c] = out[c].astype(dtp)
    return out


def empty_snapshot(spec: dict) -> pd.DataFrame:
    """Zero-row table with the columns a window of this kind would have (an empty window still gets a valid file)."""
    book = [] if spec["schema"] == "trades" else PX_COLS + SZ_COLS
    return pd.DataFrame(columns=["symbol", "ts_1s"] + book + (TRADE_COLS if spec["trades"] else []))


def read_dbn_file(store, spec: dict):
    """Read a DBN file (a Databento store backed by a file) in pieces of CHUNK_ROWS records and turn each piece into
    1-second rows. Returns (snapshots, number_of_records)."""
    parts, n = [], 0
    for chunk in store.to_df(price_type="float", tz=TZ, count=CHUNK_ROWS):
        chunk = chunk.reset_index()
        n += len(chunk)
        parts.append(trade_seconds(chunk) if spec["schema"] == "trades" else to_snapshots(chunk, with_trades=spec["trades"]))
    return (combine_parts(parts) if parts else empty_snapshot(spec)), n


def fetch_streaming(client, req: dict, final_path: Path, spec: dict):
    """Long windows (midday = 4.5 hours): the download goes straight to a temporary file on disk and is read back in
    pieces, so memory stays small. The temporary file is deleted afterwards (Windows keeps a file locked while Python
    still holds it, so we drop every reference and retry; a leftover file is harmless and is overwritten next time)."""
    tmp = final_path.with_name(f"{final_path.stem}.part{threading.get_ident()}.dbn.zst")    # one name per worker thread
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    store = None
    for attempt in range(4):                 # transient server errors (e.g. 503): retry the DOWNLOAD only; it was priced and logged once
        try:
            store = client.timeseries.get_range(**req, path=tmp)
            break
        except Exception as e:
            if attempt == 3 or "503" not in str(e) and "502" not in str(e) and "timed out" not in str(e).lower():
                raise
            time.sleep(3 * (attempt + 1))
    try:
        return read_dbn_file(store, spec)
    finally:
        del store
        gc.collect()
        for _ in range(5):
            try:
                tmp.unlink(missing_ok=True)
                break
            except OSError:
                time.sleep(0.5)


def pull_one(client, budget: Budget, task: dict, out_dir: Path = None) -> str:
    """Price (free), log, then download one (date, venue, window). Returns a short status text."""
    path = out_path(task["date"], task["venue"], task["window"], out_dir)
    if parquet_ok(path):
        return "cached"
    spec = WINDOW_SPEC[task["window"]]
    start, end = day_windows(task["date"], task["close_ny"])[spec["span"]]
    req = dict(dataset=DATASETS[task["venue"]], symbols=SYMBOLS, schema=spec["schema"],
               start=start, end=end, stype_in="raw_symbol")
    cost = client.metadata.get_cost(**req)                                       # free
    label = f"{spec['prefix']}{req['dataset']} {req['schema']} {task['date']} {task['window']}"
    budget.charge(label, cost)                                                   # raises BudgetError if too dear
    path.parent.mkdir(parents=True, exist_ok=True)
    if task["window"] in ("am", "pm"):             # the original one-hour windows: small enough to hold in memory
        store = client.timeseries.get_range(**req)
        df = store.to_df(price_type="float", tz=TZ).reset_index()
        n = len(df)
        snap = to_snapshots(df) if n else empty_snapshot(spec)
    else:
        snap, n = fetch_streaming(client, req, path, spec)
    snap.to_parquet(path, index=False)
    return "ok" if n else "empty"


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


def estimate_total(client, sessions: pd.DataFrame, windows: tuple = ("am", "pm"), n_days: int = 6) -> float:
    """Free: price every (venue, window) on a few spread-out days and scale up to all days."""
    pick = sessions.iloc[np.linspace(0, len(sessions) - 1, n_days).astype(int)]
    total = 0.0
    for r in pick.itertuples(index=False):
        for w in windows:
            spec = WINDOW_SPEC[w]
            start, end = day_windows(r.date, r.close_ny)[spec["span"]]
            for ds in DATASETS.values():
                c = client.metadata.get_cost(dataset=ds, symbols=SYMBOLS, schema=spec["schema"],
                                             start=start, end=end, stype_in="raw_symbol")
                total += c
        print(f"  priced {r.date}: running sum ${total:.4f}", flush=True)
    return total / n_days * len(sessions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true", help="price a few days (free) and stop")
    ap.add_argument("--window", choices=sorted(JOBS), default="ampm",
                    help="ampm = 09:30-10:30 + last hour (default); midday = 10:30 to one hour before the close, with trades; "
                         "trades = trade records only for the am and pm windows")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help="parallel requests (default %d)" % MAX_WORKERS)
    args = ap.parse_args()
    windows = JOBS[args.window]
    prefix, cap = (LABEL_PREFIX, JOB_BUDGET_USD) if args.window == "ampm" else (MIDDAY_PREFIX, MIDDAY_JOB_BUDGET_USD)

    import databento as db
    client = db.Historical(databento_key())             # the key is never printed
    sessions = session_table()
    tasks = build_tasks(sessions, windows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(sessions)} trading days, {len(tasks)} requests ({args.window}), early closes: "
          f"{list(sessions.loc[sessions.close_ny != '16:00', 'date'])}", flush=True)

    if args.estimate_only:
        est = estimate_total(client, sessions, windows)
        print(f"ESTIMATED total for all days ({args.window}): ${est:.2f} (job cap ${cap:.2f})")
        return

    budget = Budget(job_cap=cap, prefix=prefix)
    print(f"job spend so far ${budget.job_spent:.4f}, project ${budget.project_spent:.4f}", flush=True)
    counts = run_pull(client, tasks, budget, workers=args.workers)
    print(f"DONE {counts}; job spend ${budget.job_spent:.4f}; project ${budget.project_spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
