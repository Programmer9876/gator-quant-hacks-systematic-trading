"""
free_prices.py -- FREE daily prices for the one-command reproduction (src/reproduce.py).

Why this file exists
--------------------
The headline numbers must be reproducible by anybody WITHOUT a paid data licence. The project's minute bars
come from Databento (licensed exchange data: never committed, docs/DECISIONS.md D45), so the headline fills
use FREE daily prices from Yahoo Finance (through the `yfinance` package) instead: every order is filled at
the OPEN of the first session that starts at/after the moment the information is public ("next-session
open"). Nothing in this file touches Databento, an API key, or any licensed file.

What it does, in order
----------------------
1. download_history()   one ticker's daily history from Yahoo (auto_adjust=False, plus dividends and splits).
2. clean_history()      tidy the table, then UNDO Yahoo's split adjustment so open/high/low/close/volume/
                        dividend are the real as-traded numbers ("unadjusted").        -> SPLITS handled explicitly
3. adjusted_close_from_actions()
                        rebuild the total-return adjusted close OURSELVES from the as-traded closes, the as-paid
                        dividends and the splits. The engine uses this rebuild (so the numbers depend only on
                        real market facts, not on Yahoo's own, slightly noisy, adjusted series) and
                        adj_close_check() compares it with Yahoo's "Adj Close" as a built-in correctness check.
                                                                                        -> DIVIDENDS handled explicitly
4. fetch_prices()       cache every ticker as data/public_prices/<TICKER>.csv (+ manifest.json). Later runs read
                        the cache, so results are repeatable and work offline; refresh=True downloads again.
                        The cache is gitignored (Yahoo price files are never committed).
5. price_store_frame() / make_price_store()
                        the long table src.lib.prices.PriceStore wants. Passing minute={} tells the PriceStore
                        "there are NO minute bars", so entry_price() takes the daily-open fallback: the open of the
                        first session at/after the information time (never an already-elapsed open).

How the engine uses the columns (src/lib/engine.py, src/lib/prices.py)
----------------------------------------------------------------------
  open       as-traded open: the FILL price of an entry.
  close      as-traded close: marks the entry day (close / fill - 1) and prices the exit.
  adj_close  split- AND dividend-adjusted close: every later day is marked with adj_close(d) / adj_close(d-1) - 1,
             so a long position collects dividends and a short pays them (total return), and a split never
             shows up as a fake gain or loss.
  volume, dollar_volume = close * volume   feed the 60-day volatility / ADV in the cost model (strictly before entry).

Everything here is plain pandas/numpy; the downloader is injectable so the tests never need the network.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA, SAMPLE_START, TZ

CACHE_DIR = DATA / "public_prices"          # gitignored: downloaded at run time, never committed
MANIFEST_NAME = "manifest.json"

# columns of one cached per-ticker CSV (open/high/low/close/volume/dividend AS TRADED, i.e. splits undone;
# adj_close_yahoo is Yahoo's own adjusted close, kept only to CHECK our own rebuild of it)
CACHE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close_yahoo", "volume", "dividend", "split_ratio"]
# columns of the long table PriceStore expects (src/lib/prices.py)
STORE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dollar_volume"]
# columns that describe the real market facts (used for the data fingerprint; adj_close is derived from them)
FACT_COLUMNS = ["open", "high", "low", "close", "volume", "dividend", "split_ratio"]

SOURCE_TEXT = ("Yahoo Finance daily prices via the yfinance Python package (Ticker.history, auto_adjust=False, "
               "actions=True); Yahoo Finance terms of use apply; downloaded at run time, not redistributed")


def today_et() -> str:
    """Today's date in New York as 'YYYY-MM-DD'. Used as the (exclusive) end of the download, so a run during
    market hours never stores today's unfinished bar."""
    return pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d")


# =================================================================================================
# 1. download one ticker
# =================================================================================================
def download_history(ticker: str, start: str, end: str, tries: int = 3, pause: float = 2.0) -> pd.DataFrame:
    """One ticker's daily history straight from Yahoo (columns Open, High, Low, Close, Adj Close, Volume,
    Dividends, Stock Splits). Retries a few times (Yahoo sometimes rate-limits); raises if it never works.
    `end` is exclusive (Yahoo's rule)."""
    import yfinance as yf                      # imported here so the rest of this file works without the package

    last_error = None
    for attempt in range(1, tries + 1):
        try:
            hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=True)
            if hist is None or hist.empty:
                raise ValueError("Yahoo returned an empty table")
            return hist
        except Exception as exc:               # network hiccup / rate limit: wait a little and try again
            last_error = exc
            if attempt < tries:
                time.sleep(pause * attempt)
    raise RuntimeError(f"could not download {ticker} from Yahoo Finance after {tries} tries: {last_error}")


# =================================================================================================
# 2. tidy + undo Yahoo's split adjustment
# =================================================================================================
def unsplit(df: pd.DataFrame) -> pd.DataFrame:
    """Undo Yahoo's split adjustment so prices are the numbers that really traded.

    Yahoo quirk: even with auto_adjust=False, Open/High/Low/Close/Dividends are divided by the ratio of every
    LATER split (so the history looks continuous across a split) and Volume is multiplied by it. We multiply the
    prices (and dividends) back up and divide the volume, using for each row the product of the split ratios
    of all rows STRICTLY AFTER it (a split's own ex-date already trades in post-split terms). A 3-for-1 split
    has split_ratio 3.0. A ticker without splits is returned unchanged. `df` needs columns date, open, high,
    low, close, dividend, volume, split_ratio (0 = no split that day). Yahoo's own adjusted close is left alone.
    """
    df = df.sort_values("date").reset_index(drop=True).copy()
    ratio = df["split_ratio"].to_numpy(dtype=float)
    if not np.isfinite(ratio).all() or (ratio < 0).any():
        raise ValueError("split_ratio must be finite and >= 0 (0 means 'no split that day')")
    row_mult = np.where(ratio != 0, ratio, 1.0)
    # after[i] = product of row_mult[i+1:]  (the splits that happen after row i)
    after = np.append(np.cumprod(row_mult[::-1])[::-1][1:], 1.0)
    for col in ("open", "high", "low", "close", "dividend"):
        df[col] = df[col].to_numpy(dtype=float) * after
    df["volume"] = df["volume"].to_numpy(dtype=float) / after
    return df


def clean_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Yahoo's raw table -> one tidy as-traded table with exactly CACHE_COLUMNS.

    Steps: dates become plain calendar dates, columns get lower-case names, rows without a usable price are
    dropped, duplicate dates keep the last row, then the split adjustment is undone (unsplit)."""
    h = raw.copy()
    dates = pd.to_datetime(h.index)
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)        # keep the local calendar date, drop the time zone
    h.index = dates.normalize()
    h.index.name = "date"
    h = h.reset_index()
    h.columns = [str(c).strip().lower().replace(" ", "_") for c in h.columns]
    h = h.rename(columns={"stock_splits": "split_ratio", "dividends": "dividend", "adj_close": "adj_close_yahoo"})
    for col in ("dividend", "split_ratio"):
        if col not in h.columns:
            h[col] = 0.0
    missing = [c for c in CACHE_COLUMNS if c not in h.columns]
    if missing:
        raise ValueError(f"Yahoo table is missing columns {missing}; got {list(h.columns)}")
    h = h[CACHE_COLUMNS]
    h = h.dropna(subset=["open", "high", "low", "close", "adj_close_yahoo"])
    h = h.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)
    h["dividend"] = h["dividend"].fillna(0.0)
    h["split_ratio"] = h["split_ratio"].fillna(0.0)
    h["volume"] = h["volume"].fillna(0.0)
    return unsplit(h)


# =================================================================================================
# 3. explicit total-return adjustment (check on Yahoo's Adj Close)
# =================================================================================================
def adjusted_close_from_actions(df: pd.DataFrame) -> pd.Series:
    """Split- and dividend-adjusted close rebuilt from the AS-TRADED close, as-paid dividends and splits.

    Same convention as Yahoo (and most data vendors): on a dividend's ex-date i every EARLIER price is
    multiplied by (1 - dividend_i / close_{i-1}), and every earlier price is divided by a split's ratio.
    The last row is never adjusted. If a split and a dividend share an ex-date, last night's close is first
    expressed in post-split shares so both are in the same units. `df` needs date-sorted rows with columns
    close, dividend, split_ratio (as-traded units, i.e. after unsplit())."""
    close = df["close"].to_numpy(dtype=float)
    div = df["dividend"].to_numpy(dtype=float)
    ratio = df["split_ratio"].to_numpy(dtype=float)
    split = np.where(ratio != 0, ratio, 1.0)
    prev_close = np.append(np.nan, close[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        div_factor = np.where(div > 0, 1.0 - div / (prev_close / split), 1.0)
    div_factor = np.where(np.isnan(div_factor), 1.0, div_factor)      # a dividend on the very first row: no prior close
    step = div_factor / split                                          # what row i does to every earlier row
    after = np.append(np.cumprod(step[::-1])[::-1][1:], 1.0)           # product of step over the rows after each row
    return pd.Series(close * after, index=df.index, name="adj_close_rebuilt")


def adj_close_check(df: pd.DataFrame) -> dict:
    """Compare Yahoo's adjusted close with adjusted_close_from_actions() for ONE ticker's table.
    Returns {"max_rel_diff": float, "date_of_max": 'YYYY-MM-DD', "n_dividends": int, "n_splits": int}.

    Both series are first divided by their own value on the LAST row, because only ratios of adjusted closes
    matter (a dividend paid after the window rescales every earlier value of Yahoo's series by the same factor).
    A healthy ticker differs by well under 1e-5 (Yahoo rounds its factors); a dividend or split that Yahoo's
    adjusted close knows about but its Dividends / Stock Splits columns do not (or the reverse) shows up here."""
    rebuilt = adjusted_close_from_actions(df).to_numpy(dtype=float)
    yahoo = df["adj_close_yahoo"].to_numpy(dtype=float)
    if len(df) == 0:
        return {"max_rel_diff": float("nan"), "date_of_max": "", "n_dividends": 0, "n_splits": 0}
    rel = np.abs((rebuilt / rebuilt[-1]) / (yahoo / yahoo[-1]) - 1.0)
    where = int(np.nanargmax(rel)) if np.isfinite(rel).any() else 0
    return {
        "max_rel_diff": float(rel[where]) if np.isfinite(rel).any() else float("nan"),
        "date_of_max": str(pd.Timestamp(df["date"].iloc[where]).date()),
        "n_dividends": int((df["dividend"] > 0).sum()),
        "n_splits": int((df["split_ratio"] != 0).sum()),
    }


# =================================================================================================
# 4. cache
# =================================================================================================
def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker)
    return Path(cache_dir) / f"{safe}.csv"


def _read_manifest(cache_dir: Path) -> dict:
    path = Path(cache_dir) / MANIFEST_NAME
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass                                # a damaged manifest is only bookkeeping: start a new one
    return {"tickers": {}}


def _write_manifest(cache_dir: Path, manifest: dict) -> None:
    try:
        import yfinance
        version = getattr(yfinance, "__version__", "unknown")
    except Exception:
        version = "not installed"
    manifest["source"] = SOURCE_TEXT
    manifest["yfinance_version"] = version
    (Path(cache_dir) / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def fetch_prices(tickers, start: str = SAMPLE_START, end: str | None = None, cache_dir=CACHE_DIR,
                 refresh: bool = False, downloader=None, log=print, need_through: str | None = None) -> pd.DataFrame:
    """Daily as-traded prices for `tickers` from the cache, downloading (and caching) what is missing.

    Returns one long table: CACHE_COLUMNS plus a `ticker` column, sorted by ticker and date.
    refresh=True ignores the cache and downloads again. `downloader(ticker, start, end)` can be injected
    (tests do); the default is download_history(). `end` is exclusive and defaults to today in New York.
    need_through='YYYY-MM-DD': a cached file that stops more than a week before that date is stale and is
    downloaded again (so an old cache can never silently shorten the sample)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloader = downloader if downloader is not None else download_history
    end = end if end is not None else today_et()
    manifest = _read_manifest(cache_dir)
    frames = []
    for ticker in tickers:
        path = _cache_path(cache_dir, ticker)
        frame = None
        if path.exists() and not refresh:
            # float_precision="round_trip": read every number back as exactly the double that was written, so a run
            # on freshly downloaded prices and a later run from the cache see identical numbers (the default fast
            # parser can be one unit in the last place away, which would move results at the 1e-16 level).
            frame = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
            if list(frame.columns) != CACHE_COLUMNS:       # a file written by an older layout: do not guess
                log(f"  {ticker}: {path.name} has an old column layout -> downloading again")
                frame = None
            elif need_through is not None and frame["date"].max() < pd.Timestamp(need_through) - pd.Timedelta(days=7):
                log(f"  {ticker}: the cached {path.name} stops on {frame['date'].max().date()}, before {need_through} "
                    f"-> downloading again")
                frame = None
            else:
                log(f"  {ticker}: read {path.name} from the cache ({len(frame):,} rows)")
        if frame is None:
            log(f"  {ticker}: downloading daily prices from Yahoo Finance ...")
            try:
                raw = downloader(ticker, start, end)
            except Exception as exc:
                raise RuntimeError(
                    f"{exc}\n  No usable cache for {ticker} and Yahoo Finance could not be reached. Offline? Copy a "
                    f"previously downloaded {path.name} (columns: {', '.join(CACHE_COLUMNS)}) into {cache_dir} and run again."
                ) from exc
            frame = clean_history(raw)
            frame.to_csv(path, index=False, lineterminator="\n")
            manifest["tickers"][ticker] = {
                "rows": int(len(frame)),
                "first_date": str(frame["date"].min().date()),
                "last_date": str(frame["date"].max().date()),
                "requested_start": start,
                "requested_end_exclusive": end,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            log(f"  {ticker}: {len(frame):,} rows {manifest['tickers'][ticker]['first_date']}.."
                f"{manifest['tickers'][ticker]['last_date']} -> {path.name}")
        frames.append(frame[CACHE_COLUMNS].assign(ticker=ticker))
    _write_manifest(cache_dir, manifest)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize().astype("datetime64[ns]")     # one unit, whatever Yahoo / the CSV gave
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


# =================================================================================================
# 5. hand the prices to the engine
# =================================================================================================
def price_store_frame(frame: pd.DataFrame, last_date=None) -> pd.DataFrame:
    """The long table src.lib.prices.PriceStore(daily=...) wants (STORE_COLUMNS), optionally cut off at
    `last_date` (inclusive). The in-sample reproduction cuts at config.DEV_END, so no later price can reach
    an in-sample number even by accident."""
    f = frame
    if last_date is not None:
        f = f[f["date"] <= pd.Timestamp(last_date)]
    pieces = []
    for _ticker, g in f.groupby("ticker", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        # OUR total-return adjusted close (splits + as-paid dividends), not Yahoo's: see the module docstring.
        # Only RATIOS of adj_close are ever used, so cutting the history at last_date changes nothing.
        pieces.append(g.assign(adj_close=adjusted_close_from_actions(g).to_numpy()))
    if not pieces:
        return pd.DataFrame(columns=STORE_COLUMNS)
    out = pd.concat(pieces, ignore_index=True)
    out["dollar_volume"] = out["close"] * out["volume"]
    return out[STORE_COLUMNS].sort_values(["ticker", "date"]).reset_index(drop=True)


def make_price_store(frame: pd.DataFrame, last_date=None):
    """A PriceStore on these daily prices and NO minute bars (minute={} -- NOT None, which would load the
    licensed Databento files from disk). Fills are therefore daily opens."""
    from src.lib.prices import PriceStore
    return PriceStore(daily=price_store_frame(frame, last_date), minute={})


# =================================================================================================
# 6. quality checks and a data fingerprint
# =================================================================================================
def validate_prices(frame: pd.DataFrame) -> dict:
    """Look for the data problems that would silently change a backtest. Returns
    {"issues": [text, ...], "per_ticker": {ticker: {...counts...}}}. Nothing is repaired here: a problem is
    REPORTED (the engine already skips a trade it cannot price, and says so in its skip counts)."""
    from src.lib.calendar import trading_days

    issues, per_ticker = [], {}
    for ticker, g in frame.groupby("ticker", sort=True):
        g = g.sort_values("date")
        n_dup = int(g["date"].duplicated().sum())
        px = g[["open", "high", "low", "close", "adj_close_yahoo"]]
        n_bad_px = int((~np.isfinite(px.to_numpy(dtype=float)) | (px.to_numpy(dtype=float) <= 0)).any(axis=1).sum())
        tol = 0.005 + 1e-6 * g["close"].abs()                      # Yahoo rounds to the cent: allow half a cent
        n_ohlc = int(((g["high"] + tol < g["low"]) | (g["close"] > g["high"] + tol) | (g["close"] < g["low"] - tol)
                      | (g["open"] > g["high"] + tol) | (g["open"] < g["low"] - tol)).sum())
        expected = trading_days(g["date"].min(), g["date"].max())
        have = pd.DatetimeIndex(g["date"])
        missing = expected.difference(have)
        extra = have.difference(expected)
        per_ticker[ticker] = {
            "rows": int(len(g)), "first_date": str(g["date"].min().date()), "last_date": str(g["date"].max().date()),
            "duplicate_dates": n_dup, "bad_prices": n_bad_px, "inconsistent_ohlc_rows": n_ohlc,
            "missing_nyse_sessions": int(len(missing)), "non_session_dates": int(len(extra)),
            "missing_examples": [str(d.date()) for d in missing[:5]],
        }
        if n_dup:
            issues.append(f"{ticker}: {n_dup} duplicate dates")
        if n_bad_px:
            issues.append(f"{ticker}: {n_bad_px} rows with a missing / non-positive price")
        if n_ohlc:
            issues.append(f"{ticker}: {n_ohlc} rows where open/close lie outside the high-low range")
        if len(missing):
            issues.append(f"{ticker}: {len(missing)} NYSE sessions have no bar (first: "
                          f"{', '.join(str(d.date()) for d in missing[:3])}) -- a trade needing one is skipped, not guessed")
        if len(extra):
            issues.append(f"{ticker}: {len(extra)} dates that were not NYSE sessions")
    return {"issues": issues, "per_ticker": per_ticker}


def data_fingerprint(frame: pd.DataFrame, last_date=None) -> str:
    """sha256 of the REAL market facts (as-traded open/high/low/close/volume, dividends, splits) up to
    `last_date`. Yahoo's adjusted close is left out on purpose: Yahoo rescales it every time a new dividend is
    paid, but our adjusted close is rebuilt from the facts above. Same fingerprint = same prices, whatever the
    machine or the day."""
    f = frame
    if last_date is not None:
        f = f[f["date"] <= pd.Timestamp(last_date)]
    f = f.sort_values(["ticker", "date"])[["ticker", "date"] + FACT_COLUMNS]
    text = f.to_csv(index=False, float_format="%.6f", date_format="%Y-%m-%d", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
