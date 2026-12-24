"""
step0g_databento.py  --  job "databento"

Reads:
  - data/ohlcv_daily.csv (OPTIONAL; another job builds this. Used only for one coverage
    column -- the Nasdaq-vs-consolidated volume share. If it isn't there yet we skip
    that column and say so.)

Writes (this job owns these paths -- nothing else should touch them):
  - data/raw/databento/ohlcv-1h/<SYM>.parquet        final hourly bars, one file per symbol
  - data/raw/databento/ohlcv-1m/<SYM>.parquet        final minute bars, one file per symbol
  - data/raw/databento/ohlcv-1h/_chunks/<year>.parquet   per-year cache (resumable)
  - data/raw/databento/ohlcv-1m/_chunks/<year>.parquet   per-year cache (resumable)
  - data/raw/databento/ohlcv-1h/_czr_pre_merger_eri.parquet  ERI (pre-merger CZR) cache
  - data/raw/databento/ohlcv-1m/_czr_pre_merger_eri.parquet  ERI (pre-merger CZR) cache
  - data/raw/databento/tbbo/<date>.parquet           per-day trade+quote cache (half-spread calc)
  - data/raw/databento/spend_log.csv                 running ledger: timestamp, request, cost
  - data/databento_coverage.csv
  - data/half_spread.csv

What it does (see HANDOFF.md Step 0 and the job brief):
  1. Downloads ohlcv-1h and ohlcv-1m bars for the whole casino universe from Databento
     (XNAS.ITCH = Nasdaq-only prints), 2018-05-01 .. 2026-09-30, in yearly chunks so a
     crash only wastes the chunk in progress. Timestamps are converted to
     America/New_York. A 'rth' column flags bars whose OPEN time falls in [09:30, 16:00)
     ET -- see the big comment above add_rth_flag() for an important caveat on ohlcv-1h.
     CZR/ERI merger fix: Databento's raw_symbol 'CZR' before 2020-07-21 is the OLD,
     now-defunct Caesars Entertainment Corp (~$8-13), a completely different company
     from today's CZR (former Eldorado Resorts, raw_symbol 'ERI', ~$40-50), which took
     the CZR ticker when the merger closed. yfinance (and the rest of this project)
     treats CZR history before 2020-07-21 as ERI's history. We separately pull
     raw_symbol 'ERI' for 2018-05-01..2020-07-21, relabel it symbol='CZR', and splice
     it in ahead of the native CZR rows -- see pull_czr_pre_merger_eri().
  2. Builds a coverage table: how much of the regular session Nasdaq's own tape
     captures, per symbol per year.
  3. Pulls `tbbo` (trades with the top-of-book quote attached) for MGM and WYNN on
     20 random NYSE trading days (seed 42, development period only, i.e. before
     2025-01-01) and measures the effective and quoted half-spread in bps.
  4. Runs sanity checks (duplicate timestamps, bar counts/day, DST-correctness,
     Databento-vs-yfinance close comparison) and prints a validation report.

BUDGET: the owner's hard cap across ALL jobs is $10 total Databento spend. This job may
spend at most $8.00. Every timeseries.get_range() call is preceded by a FREE
metadata.get_cost() call; the cost is logged to spend_log.csv and checked against the
running total BEFORE any money is spent. A request that would push the running total
over $8.00 is skipped (not sent) and reported.

Run from the project root:   python -m src.step0g_databento
"""
import datetime as dt
import os
import tempfile

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import databento as db

from src.config import (
    databento_key, DB_DATASET, DB_START, DB_END, DB_SYMBOLS, DATA, RAW_DB, DEV_END, TZ,
)

JOB_BUDGET_USD = 8.00   # this job's own cap (tighter than the owner's $10 total cap)
SPEND_LOG = RAW_DB / "spend_log.csv"
SCHEMAS = ["ohlcv-1h", "ohlcv-1m"]

# CZR/ERI merger: Eldorado Resorts (raw_symbol 'ERI') completed its acquisition of the
# OLD Caesars Entertainment Corp on 2020-07-20; the combined company began trading as
# 'CZR' on 2020-07-21 (same legal entity as ERI, ticker renamed). Native Databento
# raw_symbol 'CZR' before that date resolves to the OLD, now-defunct Caesars -- a
# different stock. See pull_czr_pre_merger_eri().
CZR_MERGER_CUTOVER = "2020-07-21"   # first day the combined company traded as CZR
CZR_PRE_MERGER_RAW_SYMBOL = "ERI"   # Eldorado Resorts -- same company, old ticker


def _atomic_write_csv(df: pd.DataFrame, path) -> None:
    """Write df to path atomically: write to a temp file in the same folder, then
    os.replace() it into place. Other jobs (e.g. src/step3_costs.py,
    src/step4_metrics.py) read data/half_spread.csv while this job may be re-running,
    so a plain to_csv() could hand them a half-written file; os.replace() is atomic
    on both POSIX and Windows."""
    path = str(path)
    folder = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            df.to_csv(f, index=False)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# ---------------------------------------------------------------- spend ledger
def _load_spent_so_far() -> float:
    """Sum of every cost already logged in spend_log.csv (so reruns don't 'forget'
    money already spent in an earlier, interrupted run)."""
    if SPEND_LOG.exists():
        prior = pd.read_csv(SPEND_LOG)
        if len(prior):
            return float(prior["cost"].sum())
    return 0.0


_spent = _load_spent_so_far()   # module-level running total, updated by spend()


def _log_spend(request: str, cost: float) -> None:
    row = pd.DataFrame([{
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "request": request,
        "cost": cost,
    }])
    row.to_csv(SPEND_LOG, mode="a", header=not SPEND_LOG.exists(), index=False)


def spend(client: "db.Historical", label: str, request_kwargs: dict) -> float:
    """
    Calls metadata.get_cost() (FREE) for a planned timeseries.get_range() request,
    checks it against the remaining job budget, and logs it. Returns the cost.
    Raises RuntimeError WITHOUT calling get_range() if the job cap would be exceeded.
    """
    global _spent
    cost = client.metadata.get_cost(**request_kwargs)
    if _spent + cost > JOB_BUDGET_USD:
        raise RuntimeError(
            f"'{label}' would cost ${cost:.4f}, taking cumulative spend from "
            f"${_spent:.4f} to ${_spent + cost:.4f}, over the ${JOB_BUDGET_USD:.2f} job cap. "
            f"Request NOT sent."
        )
    _spent += cost
    _log_spend(label, cost)
    return cost


# ---------------------------------------------------------------- helpers
def year_chunks(start_str: str, end_str: str):
    """Yield (year, chunk_start, chunk_end) with chunk_end exclusive, clipped to
    [start_str, end_str]. Used to download (and cache) one calendar year at a time."""
    start, end = pd.Timestamp(start_str), pd.Timestamp(end_str)
    for yr in range(start.year, end.year + 1):
        c_start = max(start, pd.Timestamp(f"{yr}-01-01"))
        c_end = min(end, pd.Timestamp(f"{yr + 1}-01-01"))
        if c_start < c_end:
            yield yr, c_start, c_end


def add_rth_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags bars whose OPEN time (column 'ts', already America/New_York) falls in
    [09:30, 16:00) ET.

    CAVEAT (ohlcv-1h only): Databento's hourly bars are aligned to the top of the
    clock hour (checked against real data: 09:00-10:00, 10:00-11:00, ... ET), NOT to
    the 09:30 market open. So the 09:00-10:00 ET bucket -- which actually contains the
    opening print -- has an open time of 09:00 and is flagged rth=False under this
    literal rule, while 10:00-15:00 are flagged True (6 bars/day). This is the
    literal, simple reading of "bars within 09:30-16:00 ET"; it is NOT the same as
    "bars that overlap the session". ohlcv-1m bars are minute-aligned, so 09:30 does
    appear as its own bar there and this caveat does not apply. See validate().
    """
    t = df["ts"].dt.time
    df = df.copy()
    df["rth"] = (t >= dt.time(9, 30)) & (t < dt.time(16, 0))
    return df


# ---------------------------------------------------------------- 0) CZR/ERI merger splice
def pull_czr_pre_merger_eri(client: "db.Historical") -> dict:
    """Downloads ohlcv-1h/1m for raw_symbol 'ERI' over [DB_START, CZR_MERGER_CUTOVER),
    relabels the symbol column to 'CZR', and caches each schema separately from the
    main ALL_SYMBOLS year chunks (so it isn't double-counted when those are stitched).
    Returns {schema: DataFrame}; a schema is simply missing from the dict if the budget
    cap was hit before its request (caller falls back to dropping, not replacing, the
    old pre-merger CZR rows for that schema -- see _stitch_symbol_files)."""
    out = {}
    cutover_ts = pd.Timestamp(CZR_MERGER_CUTOVER, tz=TZ)
    for schema in SCHEMAS:
        schema_dir = RAW_DB / schema
        schema_dir.mkdir(parents=True, exist_ok=True)
        cache_path = schema_dir / "_czr_pre_merger_eri.parquet"
        if cache_path.exists():
            print(f"    [skip] {schema} CZR/ERI pre-merger splice already cached")
            out[schema] = pd.read_parquet(cache_path)
            continue
        # Label does NOT start with 'ohlcv-1h'/'ohlcv-1m' so it stays distinct from the
        # 9 yearly ALL_SYMBOLS requests in the spend ledger's per-schema request count.
        label = f"CZR_PRE_MERGER_ERI {schema} {DB_START}..{CZR_MERGER_CUTOVER}"
        req = dict(dataset=DB_DATASET, symbols=[CZR_PRE_MERGER_RAW_SYMBOL], schema=schema,
                   start=DB_START, end=cutover_ts, stype_in="raw_symbol")
        try:
            cost = spend(client, label, req)
        except RuntimeError as e:
            print(f"    SKIPPED {label} (budget): {e}")
            continue
        print(f"    [pull] {label}  cost=${cost:.4f}  (running total ${_spent:.4f})")
        store = client.timeseries.get_range(**req)
        df = store.to_df(price_type="float", tz=TZ)
        if len(df) == 0:
            df = pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "symbol"])
        else:
            df = df.reset_index().rename(columns={"ts_event": "ts"})
            df = df[["ts", "open", "high", "low", "close", "volume", "symbol"]]
        df["symbol"] = "CZR"   # relabel: same company as today's CZR, just the old ticker
        df = add_rth_flag(df)
        df.to_parquet(cache_path, index=False)
        out[schema] = df
    return out


# ---------------------------------------------------------------- 1) ohlcv-1h / ohlcv-1m
def _stitch_symbol_files(schema_dir, chunk_dir, czr_splice: pd.DataFrame = None):
    """Concatenate every cached year-chunk for a schema into one final parquet per
    symbol. CZR is special-cased: native Databento 'CZR' rows before the merger
    cutover are the OLD, wrong company and are dropped, then (if available) replaced
    with the ERI-sourced splice from pull_czr_pre_merger_eri()."""
    chunks = sorted(chunk_dir.glob("*.parquet"))
    if not chunks:
        return
    combined = pd.concat([pd.read_parquet(p) for p in chunks], ignore_index=True)
    cutover_ts = pd.Timestamp(CZR_MERGER_CUTOVER, tz=TZ)
    for sym in DB_SYMBOLS:
        sym_df = combined[combined["symbol"] == sym].sort_values("ts")
        if sym == "CZR":
            n_old = int((sym_df["ts"] < cutover_ts).sum())
            sym_df = sym_df[sym_df["ts"] >= cutover_ts]   # drop OLD-Caesars rows
            if czr_splice is not None and len(czr_splice):
                splice_rows = czr_splice[czr_splice["ts"] < cutover_ts]
                sym_df = pd.concat([splice_rows, sym_df], ignore_index=True)
                print(f"    CZR: dropped {n_old} old-Caesars rows before "
                      f"{CZR_MERGER_CUTOVER}, replaced with {len(splice_rows)} ERI rows")
            else:
                print(f"    CZR: dropped {n_old} old-Caesars rows before "
                      f"{CZR_MERGER_CUTOVER} (no ERI splice available -- not replaced)")
            sym_df = sym_df.sort_values("ts")
        sym_df = sym_df.drop_duplicates(subset="ts", keep="first")
        out_path = schema_dir / f"{sym}.parquet"
        sym_df.to_parquet(out_path, index=False)
        print(f"    wrote {out_path.relative_to(RAW_DB.parent.parent)} ({len(sym_df)} rows)")


def pull_ohlcv(client: "db.Historical") -> None:
    """Downloads ohlcv-1h and ohlcv-1m for all DB_SYMBOLS, one year at a time. All 7
    symbols are requested together per chunk (one get_cost/get_range call covers the
    whole universe for that year) -- cheaper and simpler than one call per symbol, and
    still resumable at year granularity. When DB_END is moved later, a cached year gets
    only the days it does not have yet, so nothing is paid for twice. CZR's pre-merger
    rows get spliced from ERI (see pull_czr_pre_merger_eri) when the symbol files are
    stitched."""
    print("  -- CZR/ERI pre-merger splice --")
    czr_splice = pull_czr_pre_merger_eri(client)
    sessions = mcal.get_calendar("NYSE").valid_days(DB_START, DB_END).tz_localize(None)

    for schema in SCHEMAS:
        schema_dir = RAW_DB / schema
        chunk_dir = schema_dir / "_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        print(f"  -- schema {schema} --")
        try:
            for yr, c_start, c_end in year_chunks(DB_START, DB_END):
                chunk_path = chunk_dir / f"{yr}.parquet"
                label = f"{schema} ALL_SYMBOLS {yr}"
                cached = pd.read_parquet(chunk_path) if chunk_path.exists() else pd.DataFrame()
                # the file notes up to which day it was bought; an older file does not: take the day after its last bar
                bought_to = cached.attrs.get("bought_to")
                if bought_to is None and len(cached):
                    bought_to = cached["ts"].max().tz_localize(None).normalize() + pd.Timedelta(days=1)
                if bought_to is not None:
                    c_start = pd.Timestamp(bought_to)
                    if not ((sessions >= c_start) & (sessions < c_end)).any():
                        print(f"    [skip] {yr} already cached")
                        continue
                    label += f" from {c_start.date()}"
                req = dict(dataset=DB_DATASET, symbols=DB_SYMBOLS, schema=schema,
                           start=c_start, end=c_end, stype_in="raw_symbol")
                cost = spend(client, label, req)
                print(f"    [pull] {label}  cost=${cost:.4f}  (running total ${_spent:.4f})")
                store = client.timeseries.get_range(**req)
                out = store.to_df(price_type="float", tz=TZ)
                if len(out) == 0:
                    out = pd.DataFrame(columns=["ts", "open", "high", "low", "close",
                                                 "volume", "symbol", "rth"])
                else:
                    out = out.reset_index().rename(columns={"ts_event": "ts"})
                    out = out[["ts", "open", "high", "low", "close", "volume", "symbol"]]
                    out = add_rth_flag(out)
                out = pd.concat([f for f in (cached, out) if len(f)] or [out], ignore_index=True)
                out.attrs["bought_to"] = str(c_end.date())
                tmp_path = chunk_path.with_suffix(".tmp")
                out.to_parquet(tmp_path, index=False)
                os.replace(tmp_path, chunk_path)   # bars already paid for are never lost halfway
        finally:
            # stitch whatever chunks exist even if the loop above aborted on budget
            _stitch_symbol_files(schema_dir, chunk_dir, czr_splice.get(schema))


# ---------------------------------------------------------------- 2) coverage report
def _load_yfinance_volume():
    """Best-effort load of data/ohlcv_daily.csv for the Nasdaq-vs-consolidated volume
    column. Returns a (date, symbol) -> volume Series, or None if the file doesn't
    exist yet or isn't in a shape we recognize (we only own this one column; we never
    rebuild that CSV ourselves)."""
    path = DATA / "ohlcv_daily.csv"
    if not path.exists():
        print(f"  {path} not found yet -> skipping the yfinance volume-share column.")
        return None
    try:
        raw = pd.read_csv(path)
        date_col = "date" if "date" in raw.columns else raw.columns[0]
        raw[date_col] = pd.to_datetime(raw[date_col]).dt.date
        sym_col = "symbol" if "symbol" in raw.columns else ("ticker" if "ticker" in raw.columns else None)
        if sym_col and "volume" in raw.columns:
            long = raw[[date_col, sym_col, "volume"]].rename(
                columns={date_col: "date", sym_col: "symbol"})
        else:
            # wide format: one volume column per symbol, named after the ticker
            value_cols = [c for c in DB_SYMBOLS if c in raw.columns]
            if not value_cols:
                raise ValueError("no recognizable symbol/volume columns")
            long = raw.melt(id_vars=[date_col], value_vars=value_cols,
                             var_name="symbol", value_name="volume").rename(
                columns={date_col: "date"})
        long = long.set_index(["date", "symbol"])["volume"]
        return long
    except Exception as e:
        print(f"  Could not parse {path} ({e}) -> skipping the yfinance volume-share column.")
        return None


def coverage_report() -> pd.DataFrame:
    """Per symbol per year (from the 1-minute bars only, as specified): number of RTH
    1m bars, fraction of RTH minutes that actually have a bar (vs a full 390 min/day
    session -- half-days are not special-cased, kept simple per the owner's style),
    and (if available) the median daily share of consolidated volume Nasdaq's tape
    captured."""
    nyse = mcal.get_calendar("NYSE")
    yf_vol = _load_yfinance_volume()

    rows = []
    for sym in DB_SYMBOLS:
        path = RAW_DB / "ohlcv-1m" / f"{sym}.parquet"
        if not path.exists() or path.stat().st_size == 0:
            continue
        df = pd.read_parquet(path)
        if len(df) == 0:
            continue
        rth = df[df["rth"]].copy()
        rth["date"] = rth["ts"].dt.date
        rth["year"] = rth["ts"].dt.year

        for yr, c_start, c_end in year_chunks(DB_START, DB_END):
            yr_bars = rth[rth["year"] == yr]
            n_rth_bars = len(yr_bars)
            trading_days = nyse.schedule(
                start_date=c_start.date(), end_date=min(pd.Timestamp(DB_END), c_end - pd.Timedelta(days=1)).date()
            ).index
            n_days = len(trading_days)
            full_minutes = n_days * 390
            frac = n_rth_bars / full_minutes if full_minutes else float("nan")

            row = {
                "symbol": sym, "year": yr,
                "n_trading_days": n_days,
                "n_rth_1m_bars": n_rth_bars,
                "full_rth_minutes": full_minutes,
                "frac_rth_minutes_with_bar": round(frac, 4) if full_minutes else float("nan"),
            }
            if yf_vol is not None:
                daily_db_vol = yr_bars.groupby("date")["volume"].sum()
                shares = []
                for d, v in daily_db_vol.items():
                    try:
                        yf_v = yf_vol.loc[(d, sym)]
                        if yf_v and yf_v > 0:
                            shares.append(v / yf_v)
                    except KeyError:
                        continue
                row["median_rth_volume_share_vs_yf"] = (
                    round(float(np.median(shares)), 4) if shares else float("nan")
                )
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(DATA / "databento_coverage.csv", index=False)
    print(out.to_string(index=False))
    return out


# ---------------------------------------------------------------- 3) half-spread
def pick_half_spread_days() -> list:
    """20 random NYSE trading days from 2018-05-01..2024-12-31 (development period
    only), seed 42 -- exactly as the spec requires."""
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start_date="2018-05-01", end_date=DEV_END)
    days = np.array(sched.index.normalize())
    rng = np.random.default_rng(42)
    idx = rng.choice(len(days), size=20, replace=False)
    return sorted(pd.Timestamp(d) for d in days[idx])


def half_spread(client: "db.Historical") -> pd.DataFrame:
    """Pulls tbbo (trades + prevailing top-of-book) for MGM and WYNN on 20 random RTH
    sessions and computes, per symbol: the median effective half-spread
    (|trade price - mid| / mid) and median quoted half-spread ((ask-bid)/2 / mid), both
    in bps. If nothing could be pulled, an existing half_spread.csv stays; without one it
    falls back to a 3 bps default (and says so)."""
    symbols = ["MGM", "WYNN"]
    chosen_days = pick_half_spread_days()
    day_dir = RAW_DB / "tbbo"
    day_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    budget_hit = False
    for d in chosen_days:
        day_str = d.date().isoformat()
        cache_path = day_dir / f"{day_str}.parquet"
        if cache_path.exists():
            frames.append(pd.read_parquet(cache_path))
            continue
        start = pd.Timestamp(f"{day_str} 09:30:00", tz=TZ)
        end = pd.Timestamp(f"{day_str} 16:00:00", tz=TZ)
        label = f"tbbo MGM+WYNN {day_str}"
        req = dict(dataset=DB_DATASET, symbols=symbols, schema="tbbo",
                   start=start, end=end, stype_in="raw_symbol")
        try:
            cost = spend(client, label, req)
        except RuntimeError as e:
            print(f"  BUDGET ABORT on {label}: {e}")
            budget_hit = True
            break
        print(f"  [pull] {label}  cost=${cost:.5f}  (running total ${_spent:.4f})")
        store = client.timeseries.get_range(**req)
        tdf = store.to_df(price_type="float", tz=TZ)
        tdf = tdf[tdf["action"] == "T"]  # tbbo should already be trades-only; keep this as a guard
        tdf = tdf[["symbol", "price", "bid_px_00", "ask_px_00"]].reset_index(drop=True)
        tdf["day"] = day_str
        tdf.to_parquet(cache_path, index=False)
        frames.append(tdf)

    days_used_str = ";".join(d.date().isoformat() for d in chosen_days)

    if not frames and (DATA / "half_spread.csv").exists():
        print("  No tbbo data pulled (budget or API issue) -> the existing half_spread.csv is kept.")
        return pd.read_csv(DATA / "half_spread.csv")
    if not frames:
        print("  No tbbo data pulled (budget or API issue) -> writing 3 bps default fallback.")
        out = pd.DataFrame([
            {"symbol": s, "half_spread_bps": 3.0, "n_days": 0, "n_trades": 0,
             "median_eff_half_spread_bps": 3.0, "median_quoted_half_spread_bps": 3.0,
             "days_used": "DEFAULT_3BPS_FALLBACK -- no tbbo data available"} for s in symbols
        ])
        _atomic_write_csv(out, DATA / "half_spread.csv")
        return out

    all_tbbo = pd.concat(frames, ignore_index=True)
    all_tbbo["mid"] = (all_tbbo["bid_px_00"] + all_tbbo["ask_px_00"]) / 2
    all_tbbo["eff_half_spread_bps"] = (
        (all_tbbo["price"] - all_tbbo["mid"]).abs() / all_tbbo["mid"] * 1e4
    )
    all_tbbo["quoted_half_spread_bps"] = (
        (all_tbbo["ask_px_00"] - all_tbbo["bid_px_00"]) / 2 / all_tbbo["mid"] * 1e4
    )

    rows = []
    for sym in symbols:
        sdf = all_tbbo[all_tbbo["symbol"] == sym]
        if len(sdf) == 0:
            rows.append({"symbol": sym, "half_spread_bps": 3.0, "n_days": 0, "n_trades": 0,
                         "median_eff_half_spread_bps": 3.0,
                         "median_quoted_half_spread_bps": 3.0,
                         "days_used": "DEFAULT_3BPS_FALLBACK -- no trades for this symbol"})
            continue
        median_eff = round(float(sdf["eff_half_spread_bps"].median()), 4)
        rows.append({
            "symbol": sym,
            # Primary consumer (src/lib/costs.load_half_spreads()) reads this column by
            # name; it must equal median_eff_half_spread_bps (the HANDOFF-spec effective
            # half-spread), not fall through to a positional column like n_days.
            "half_spread_bps": median_eff,
            "n_days": sdf["day"].nunique(),
            "n_trades": len(sdf),
            "median_eff_half_spread_bps": median_eff,
            "median_quoted_half_spread_bps": round(float(sdf["quoted_half_spread_bps"].median()), 4),
            "days_used": days_used_str,
        })
    out = pd.DataFrame(rows)
    _atomic_write_csv(out, DATA / "half_spread.csv")
    print(out.to_string(index=False))
    if budget_hit:
        print(f"  NOTE: stopped early on budget; only {all_tbbo['day'].nunique()}/20 days used.")
    return out


# ---------------------------------------------------------------- 4) validation
def validate() -> dict:
    """Sanity checks: duplicate timestamps, RTH bar counts/day, DST correctness, and
    Databento 1h close (15:00-16:00 ET bar) vs yfinance unadjusted close. Prints a
    report and returns the numbers (used in the job's final summary)."""
    report = {}

    # -- duplicate timestamps + bar-count-per-day sanity, every symbol/schema on disk
    dup_issues, count_issues = [], []
    max_per_day = {"ohlcv-1h": 6, "ohlcv-1m": 390}  # see add_rth_flag() caveat for 1h
    for schema in SCHEMAS:
        for sym in DB_SYMBOLS:
            path = RAW_DB / schema / f"{sym}.parquet"
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            if len(df) == 0:
                continue
            dups = int(df["ts"].duplicated().sum())
            if dups:
                dup_issues.append((schema, sym, dups))
            rth = df[df["rth"]]
            per_day = rth.groupby(rth["ts"].dt.date).size()
            bad = per_day[per_day > max_per_day[schema]]
            if len(bad):
                count_issues.append((schema, sym, len(bad), int(bad.max())))
    report["duplicate_ts_issues"] = dup_issues
    report["bar_count_issues"] = count_issues

    # -- DST / timezone check on 1-minute bars (09:30 ET should be an actual bar)
    dst_checks = []
    for sym in ["MGM", "WYNN"]:
        path = RAW_DB / "ohlcv-1m" / f"{sym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if len(df) == 0:
            continue
        for day in ["2024-01-02", "2024-03-11", "2024-07-05", "2024-11-04"]:
            day_df = df[(df["ts"].dt.date.astype(str) == day) & df["rth"]]
            if len(day_df):
                first_ts = day_df["ts"].min()
                dst_checks.append({
                    "symbol": sym, "day": day, "first_rth_bar_ts": str(first_ts),
                    "is_0930": first_ts.time() == dt.time(9, 30),
                    "utc_offset": str(first_ts.utcoffset()),
                })
    report["dst_checks"] = dst_checks

    # -- Databento 1h 15:00 ET close vs yfinance unadjusted close, 10 random days
    close_diffs = []
    try:
        import yfinance as yf
        nyse = mcal.get_calendar("NYSE")
        sched = nyse.schedule(start_date=DB_START, end_date=DEV_END)
        days = np.array(sched.index.normalize())
        rng = np.random.default_rng(7)  # separate seed, just for this sanity check
        idx = rng.choice(len(days), size=10, replace=False)
        check_days = sorted(pd.Timestamp(d).date() for d in days[idx])

        for sym in ["MGM", "WYNN"]:
            path = RAW_DB / "ohlcv-1h" / f"{sym}.parquet"
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            if len(df) == 0:
                continue
            df15 = df[(df["ts"].dt.hour == 15) & df["rth"]]
            yfh = yf.download(sym, start=DB_START, end=DEV_END, auto_adjust=False, progress=False)
            if isinstance(yfh.columns, pd.MultiIndex):
                yfh.columns = yfh.columns.get_level_values(0)
            for d in check_days:
                row = df15[df15["ts"].dt.date == d]
                ts_lookup = pd.Timestamp(d)
                if row.empty or ts_lookup not in yfh.index:
                    continue
                db_close = float(row["close"].iloc[0])
                yf_close = float(yfh.loc[ts_lookup, "Close"])
                diff_bps = abs(db_close - yf_close) / yf_close * 1e4
                close_diffs.append({"symbol": sym, "day": str(d), "db_1h_1500_close": db_close,
                                     "yfinance_close": yf_close, "diff_bps": round(diff_bps, 2)})
    except Exception as e:
        print(f"  Could not run the yfinance close comparison: {e}")
    report["close_diffs"] = close_diffs

    # -- print it all
    print("Duplicate timestamps (schema, symbol, n_dups):", report["duplicate_ts_issues"] or "NONE found")
    print(f"Bars/day over expected max (max 6/day for 1h, 390/day for 1m -- "
          f"see add_rth_flag() docstring for why 1h's cap is 6, not 7):",
          report["bar_count_issues"] or "NONE found")
    print("DST / timezone spot checks (1-minute bars):")
    for row in report["dst_checks"]:
        print("   ", row)
    print("Databento 1h close (15:00-16:00 ET bar) vs yfinance unadjusted close:")
    for row in report["close_diffs"]:
        print("   ", row)
    if report["close_diffs"]:
        diffs = [r["diff_bps"] for r in report["close_diffs"]]
        report["close_diff_median_bps"] = round(float(np.median(diffs)), 2)
        report["close_diff_max_bps"] = round(float(np.max(diffs)), 2)
        print(f"  -> median diff = {report['close_diff_median_bps']} bps, "
              f"max diff = {report['close_diff_max_bps']} bps, n={len(diffs)}")
    return report


# ---------------------------------------------------------------- main
def main():
    client = db.Historical(databento_key())
    print(f"Databento client ready. Job cap ${JOB_BUDGET_USD:.2f} "
          f"(already spent from ledger: ${_spent:.4f})")

    print("\n=== 1) ohlcv-1h / ohlcv-1m ===")
    try:
        pull_ohlcv(client)
    except RuntimeError as e:
        print(f"STOPPED OHLCV DOWNLOAD EARLY (budget): {e}")

    print("\n=== 2) coverage report ===")
    coverage_report()

    print("\n=== 3) half-spread (tbbo) ===")
    half_spread(client)

    print("\n=== 4) validation ===")
    validate()

    print(f"\n=== TOTAL DATABENTO SPEND THIS LEDGER: ${_spent:.4f} "
          f"(job cap ${JOB_BUDGET_USD:.2f}, owner's total cap $10.00) ===")


if __name__ == "__main__":
    main()
