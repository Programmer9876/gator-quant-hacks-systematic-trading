"""
pull_ohlcv1s.py -- POST-HOLDOUT EXPLORATORY (exec_redo / seconds).
Download Databento ohlcv-1s (1-second bars) for MGM, WYNN and (added later by the owner) the hedge names RRR and BYD from the
two venues XNAS.ITCH (Nasdaq) and XNYS.PILLAR (NYSE), 2018-05-01 .. 2026-09-30, REGULAR SESSION ONLY.

What is pulled
  * one request per (trading day, venue), all symbols that are still missing together (the price depends only on the bytes returned);
  * window = 09:30:00 New York time up to and INCLUDING the 1-second bar that starts at the close
    (16:00:00, or 13:00:00 on the early-close days).  That last bar holds the closing auction print, so
    "exit at the close" can be priced; make_seconds_bars.py drops it by default so the bars match the
    project's 1-minute bars (whose last RTH bar starts at 15:59).  New York -> UTC uses the real DST rule.
  * ohlcv-1s only has a bar for a second in which at least one trade happened on that venue.

What is saved
  data/raw/databento/ohlcv-1s/<SYMBOL>_<XNAS|XNYS>_<YYYY-MM>.parquet     (one file per symbol-month per venue)
  columns: ts_event (UTC, second start, datetime64[ns, UTC]), open, high, low, close (float64 dollars), volume (int64)

Money rules (project rules + owner)
  * client.metadata.get_cost() (free) is called before EVERY request and the cost is appended to
    data/raw/databento/spend_log.csv with the label prefix 'ohlcv1s ' (timestamp, request, cost).
  * HARD cap for this job: $32, JOB_CAP_USD (everything already in the log under the prefix counts), plus the project cap
    DB_BUDGET_USD.  A request that would break either cap is NOT sent and the run stops.
  * A symbol whose file for a month and venue is already on disk is not requested (= not paid) again, so a rerun resumes and a
    symbol added later costs only its own bytes.
    (A month that dies half way writes nothing and is redone from its first day on the next run.)
The API key is read by src.config.databento_key() and is never printed.

Run:  python sandbox/exec_redo/seconds/pull_ohlcv1s.py --estimate-only     (free; prices 12 spread-out days)
      python sandbox/exec_redo/seconds/pull_ohlcv1s.py                     (pull everything, resumable)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3])); import src  # noqa: E401,F401  (memory guard)

import argparse
import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import databento_key, RAW_DB, TZ, DB_BUDGET_USD

SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]   # owner 01:15: hedge names added
DATASETS = {"XNAS": "XNAS.ITCH", "XNYS": "XNYS.PILLAR"}      # short venue name -> Databento dataset
FIRST_DAY, LAST_DAY = "2018-05-01", "2026-09-30"
PREFIX = "ohlcv1s "                                          # every spend_log row of this job starts with this
JOB_CAP_USD = 32.0                                           # HARD cap for this job
WORKERS = 16                                                 # parallel months (one request takes ~8 s, so many run at once)
OUT = RAW_DB / "ohlcv-1s"
SPEND_LOG = RAW_DB / "spend_log.csv"
COLS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------- calendar
def session_table() -> pd.DataFrame:
    """One row per NYSE trading day: date and close time in New York time ("16:00", or "13:00" on early closes)."""
    import pandas_market_calendars as mcal
    sched = mcal.get_calendar("NYSE").schedule(start_date=FIRST_DAY, end_date=LAST_DAY)
    close_ny = sched["market_close"].dt.tz_convert(TZ)
    return pd.DataFrame({"date": sched.index.strftime("%Y-%m-%d"), "close_ny": close_ny.dt.strftime("%H:%M").to_numpy()})


def day_window(date_str: str, close_ny: str):
    """(start, end) in UTC: 09:30:00 New York up to 1 second after the close (end is exclusive, so the bar that
    starts exactly at the close - the closing auction - is included)."""
    start = pd.Timestamp(f"{date_str} 09:30", tz=TZ)
    end = pd.Timestamp(f"{date_str} {close_ny}", tz=TZ) + pd.Timedelta(seconds=1)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def out_path(sym: str, venue: str, month: str) -> Path:
    return OUT / f"{sym}_{venue}_{month}.parquet"


def parquet_ok(path: Path) -> bool:
    """True if the file exists and can be opened (a half-written file does not count as done)."""
    if not path.exists():
        return False
    try:
        import pyarrow.parquet as pq
        pq.ParquetFile(path)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- money
class BudgetError(RuntimeError):
    """Raised instead of sending a request that would break a cap."""


class Budget:
    """Appends every cost to the shared spend log and refuses a request that would break the job or project cap.
    The log is shared with other agents, so the project total is re-read from the file on every charge."""

    def __init__(self, job_cap: float = JOB_CAP_USD, project_cap: float = DB_BUDGET_USD):
        self.job_cap, self.project_cap = job_cap, project_cap
        self.lock = threading.Lock()
        self.job_spent = 0.0
        self._read_log()

    def _read_log(self) -> float:
        """Return the project total from the log; also refresh this job's total (rows with our prefix)."""
        for attempt in range(5):                                  # another agent may be appending right now: retry a torn read
            try:
                led = pd.read_csv(SPEND_LOG)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(0.5)
        self.job_spent = float(led.loc[led["request"].astype(str).str.startswith(PREFIX), "cost"].sum())
        return float(led["cost"].sum())

    def charge(self, label: str, cost: float) -> None:
        with self.lock:
            project_spent = self._read_log()
            if self.job_spent + cost > self.job_cap:
                raise BudgetError(f"{label}: ${cost:.5f} would take the job from ${self.job_spent:.4f} over its ${self.job_cap:.2f} cap")
            if project_spent + cost > self.project_cap:
                raise BudgetError(f"{label}: ${cost:.5f} would take the project from ${project_spent:.4f} over its ${self.project_cap:.2f} cap")
            line = f"{dt.datetime.now().isoformat(timespec='seconds')},{label},{cost!r}\n"
            with open(SPEND_LOG, "a", newline="") as f:          # one short write = one whole row
                f.write(line)
            self.job_spent += cost


# ---------------------------------------------------------------- one day, one month
def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({"symbol": pd.Series(dtype="str"),
                         **{c: pd.Series(dtype="float64") for c in COLS[:4]}, "volume": pd.Series(dtype="int64")},
                        index=pd.DatetimeIndex([], tz="UTC", name="ts_event"))


def pull_day(client, budget: Budget, dataset: str, date_str: str, close_ny: str, symbols: list) -> pd.DataFrame:
    """Price (free), log the cost, then download one day of one venue for `symbols`."""
    start, end = day_window(date_str, close_ny)
    req = dict(dataset=dataset, symbols=symbols, schema="ohlcv-1s", start=start, end=end, stype_in="raw_symbol")
    cost = client.metadata.get_cost(**req)                                      # free
    budget.charge(f"{PREFIX}{dataset} {date_str} {'+'.join(symbols)}", cost)    # raises BudgetError if too dear
    for attempt in range(4):                                                    # network hiccups: retry, do not re-log the cost
        try:
            df = client.timeseries.get_range(**req).to_df(price_type="float")   # index = ts_event (UTC), has a 'symbol' column
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if df.empty:
        return empty_frame()
    df = df[["symbol"] + COLS].copy()
    df["volume"] = df["volume"].astype("int64")
    return df


def pull_month(client, budget: Budget, stop: threading.Event, venue: str, month: str, days: pd.DataFrame) -> str:
    """All days of one (venue, month) -> one parquet file per symbol. Symbols whose file is on disk already are not bought again."""
    paths = {s: out_path(s, venue, month) for s in SYMBOLS if not parquet_ok(out_path(s, venue, month))}
    if not paths:
        return "cached"
    pieces = []
    for r in days.itertuples(index=False):
        if stop.is_set():
            return "stopped"
        pieces.append(pull_day(client, budget, DATASETS[venue], r.date, r.close_ny, list(paths)))
    allp = pd.concat(pieces) if pieces else empty_frame()
    OUT.mkdir(parents=True, exist_ok=True)
    for s, p in paths.items():
        part = allp[allp["symbol"] == s].drop(columns=["symbol"]).sort_index(kind="stable")
        part.to_parquet(p)
    return f"ok {len(allp)} rows"


# ---------------------------------------------------------------- estimate and main
def estimate(client, sessions: pd.DataFrame, n_days: int = 12) -> float:
    """Free: price n spread-out days on both venues and scale to all days."""
    pick = sessions.iloc[np.linspace(0, len(sessions) - 1, n_days).astype(int)]
    total = 0.0
    for r in pick.itertuples(index=False):
        start, end = day_window(r.date, r.close_ny)
        day = sum(client.metadata.get_cost(dataset=ds, symbols=SYMBOLS, schema="ohlcv-1s", start=start, end=end, stype_in="raw_symbol")
                  for ds in DATASETS.values())
        total += day
        print(f"  priced {r.date}: ${day:.5f}", flush=True)
    return total / n_days * len(sessions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true", help="price 12 spread-out days (free) and stop")
    ap.add_argument("--workers", type=int, default=WORKERS, help="parallel months")
    args = ap.parse_args()
    import databento as db
    client = db.Historical(databento_key())                    # the key is never printed
    sessions = session_table()
    sessions["month"] = sessions["date"].str[:7]
    print(f"{len(sessions)} trading days; early closes: {list(sessions.loc[sessions.close_ny != '16:00', 'date'])}", flush=True)
    if args.estimate_only:
        est = estimate(client, sessions)
        print(f"ESTIMATED total for all days, both venues: ${est:.2f} (job cap ${JOB_CAP_USD:.0f})")
        return

    budget = Budget()
    print(f"job spend so far ${budget.job_spent:.4f}", flush=True)
    stop, lock, counts = threading.Event(), threading.Lock(), {}
    tasks = [(v, m, g) for m, g in sessions.groupby("month") for v in DATASETS]       # (venue, month, that month's days)

    def work(task):
        venue, month, g = task
        try:
            status = pull_month(client, budget, stop, venue, month, g)
        except BudgetError as e:
            stop.set()
            print(f"BUDGET STOP: {e}", flush=True)
            status = "stopped"
        except Exception as e:                                  # leave the files missing; a rerun resumes this month
            print(f"ERROR {venue} {month}: {type(e).__name__}: {e}", flush=True)
            status = "error"
        with lock:
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
        print(f"{dt.datetime.now():%H:%M:%S} {venue} {month}: {status}  (job spend ${budget.job_spent:.3f})", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, tasks))
    print(f"DONE {counts}; job spend ${budget.job_spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
