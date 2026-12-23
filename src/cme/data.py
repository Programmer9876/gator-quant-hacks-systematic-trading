"""
data.py -- real CME futures history: read, clean, stitch, check, and pack for the C++ engine.

    python -m src.cme.data fetch                # get the two public data sets (git, about 1 GB) into data/cme/
    python -m src.cme.data build                # clean daily panel up to DEV_END  -> data/cme/panel_dev.{bin,txt}
    python -m src.cme.data audit                # data checks as text tables       -> results/cme/data_audit.txt

Sources (we never store their data in this repository):
  main    the futures prices shipped with pysystemtrade (github.com/robcarver17/pysystemtrade, data/futures), 1980 to
          2024-03-28: for every market one file with the price of the contract being held (PRICE), the next one (FORWARD)
          and a neighbour used to measure carry (CARRY), each with its contract month;
  newer   the same layout for fewer markets up to 2025-09-23 (github.com/bug-or-feature/pst-csv-data; some files are the
          micro or mini version of the contract, which has the same price). Used only for the forward test.

THREE THINGS THAT WOULD HAVE MADE EVERY BACKTEST WRONG (all measured by `audit`)
1. The rows stamped 23:00 are meant to be the daily close, but from about 2008 to 2021 many of them hold the PREVIOUS
   day's close (silver, heating oil, soybean meal: 60-80% of days), and a few hold a price from the NEXT day (S&P 500,
   2018-02-05). Taking "the last price of each date", as one normally would, mixes days at random. We take the day's last
   intraday row whenever the 23:00 rows have recently looked stale (see daily_rows; the test uses past days only).
   Checked year by year against an independent source.
2. PRICE, CARRY and FORWARD must come from the SAME row. Mixing rows gives a 67-point S&P "carry" on 2018-02-05.
3. On a roll day the profit is (new contract today) - (new contract yesterday), never new minus old. The spread between
   the two contracts is taken from yesterday's quotes; if that quote is far from the last few days' spreads (a stale
   quote in a thin deferred month) the median spread is used instead.

Everything is known at the close of its own date: no row uses anything later. The holdout is locked: a panel that ends
after DEV_END can only be built with the environment variable CME_HOLDOUT=1.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme.universe import UNIVERSE, Contract
from src.config import DATA, RESULTS

CME_DATA = DATA / "cme"
OUT = RESULTS / "cme"
PST_URL = "https://github.com/robcarver17/pysystemtrade"
NEW_URL = "https://github.com/bug-or-feature/pst-csv-data"

DEV_END = "2018-12-31"          # everything is designed, trained and selected on data up to here
HOLDOUT_END = "2024-03-28"      # last date of the main data set: 2019-01-01 .. here is run once, at the end
FORWARD_END = "2025-09-23"      # last date of the newer data set: the first forward test
START = "1980-01-01"

MIN_INTRADAY = 9                # rows per day that make a full hourly record (hourly years have 14 or more)
LAST_HOUR = 17                  # and its last row must not be earlier than this
STALE_WINDOW = 60               # days over which we judge whether the 23:00 rows can be trusted
STALE_LIMIT = 0.35              # share of those days on which 23:00 looked like yesterday's close
ROLL_LOOKBACK_DAYS = 14         # how far back a quote for the new contract may be
CARRY_MAX_AGE = 10              # sessions a carry quote may be carried forward

FIELDS = ["price", "chg", "carry", "ok", "roll"]
COLS = ["price", "chg", "carry", "roll", "contract", "src"]


# ---------------------------------------------------------------------------------------------------- reading
def pst_dir() -> Path:
    """Folder that holds multiple_prices_csv/: $CME_PST_DIR, else data/cme/pysystemtrade, else a clone next to the repo."""
    cands = [os.environ.get("CME_PST_DIR"), CME_DATA / "pysystemtrade", "/workspace/robcarver17/pysystemtrade"]
    for c in cands:
        if c and (Path(c) / "data" / "futures" / "multiple_prices_csv").is_dir():
            return Path(c) / "data" / "futures"
    raise FileNotFoundError("futures data set not found: run  python -m src.cme.data fetch  (or set CME_PST_DIR)")


def newer_dir() -> Path | None:
    """Folder of the newer data set ($CME_NEW_DIR, data/cme/pst-csv-data, or a clone next to the repo); None if absent."""
    for c in (os.environ.get("CME_NEW_DIR"), CME_DATA / "pst-csv-data", "/workspace/bug-or-feature/pst-csv-data"):
        if c and (Path(c) / "data" / "multiple_prices_csv").is_dir():
            return Path(c) / "data"
    return None


def newer_file(c: Contract) -> Path | None:
    """The newer file of a market; the micro or mini contract is accepted because it has the same price."""
    d = newer_dir()
    for tail in ("", "_micro", "-micro", "_mini", "-mini"):
        if d and (d / "multiple_prices_csv" / f"{c.pst}{tail}.csv").is_file():
            return d / "multiple_prices_csv" / f"{c.pst}{tail}.csv"
    return None


def fetch() -> list[Path]:
    """Shallow clones of the two public data sets (read only). Does nothing for one that is already there."""
    out = []
    for url, name in ((PST_URL, "pysystemtrade"), (NEW_URL, "pst-csv-data")):
        dst = CME_DATA / name
        if not (dst / "data").is_dir():
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", url, str(dst)], check=True)
        out.append(dst)
    return out


def read_raw(c: Contract, path: Path | None = None) -> pd.DataFrame:
    """All rows with a price, oldest first, one per timestamp."""
    path = path or pst_dir() / "multiple_prices_csv" / f"{c.pst}.csv"
    m = pd.read_csv(path, parse_dates=["DATETIME"]).set_index("DATETIME")
    m = m[m["PRICE"].notna()].sort_index()
    m = m[~m.index.duplicated(keep="last")]
    m["PRICE_CONTRACT"] = m["PRICE_CONTRACT"].astype(int)
    return m


def half_spread(c: Contract) -> float:
    """Half the usual bid-ask spread in price units: the data set's measured value, never below half a tick."""
    t = pd.read_csv(pst_dir() / "csvconfig" / "spreadcosts.csv").set_index("Instrument")["SpreadCost"]
    return max(float(t.get(c.pst, 0.0)), 0.5 * c.tick)


# ---------------------------------------------------------------------------------------------------- cleaning
def daily_rows(m: pd.DataFrame) -> pd.DataFrame:
    """One row per weekday. Two candidates: L = the day's last intraday row (22:59 or earlier), D = its 23:00 row.

    D is meant to be the close, but in some years it is yesterday's. So we keep score, using past days only: on how many
    of the last STALE_WINDOW days was D closer to the PREVIOUS day's L than to the same day's L? A trustworthy D scores
    about 0.1-0.25, a stale one 0.6-0.8. L is used when the score is above STALE_LIMIT or when the day has a full hourly
    record; D is used otherwise. When D is known to be stale and there is no intraday row, the day has no quote.
    `src` records the choice (L or D)."""
    t = m.index
    is23 = (t.hour == 23) & (t.minute == 0) & (t.second == 0)
    intra = m[~is23 & (t.hour <= 22)]
    day = intra.index.normalize()
    L = intra.groupby(day).tail(1)
    full = (intra.groupby(day).size().to_numpy() >= MIN_INTRADAY) & (L.index.hour.to_numpy() >= LAST_HOUR)
    L = L.set_axis(L.index.normalize())
    full = pd.Series(full, index=L.index)
    D = m[is23]
    D = D.set_axis(D.index.normalize())
    L, D = L[L.index.dayofweek < 5], D[D.index.dayofweek < 5]

    j = L[["PRICE", "PRICE_CONTRACT"]].join(D[["PRICE", "PRICE_CONTRACT"]], how="inner", rsuffix="_d")
    prev, prev_c = j["PRICE"].shift(1), j["PRICE_CONTRACT"].shift(1)
    same = (j["PRICE_CONTRACT"] == j["PRICE_CONTRACT_d"]) & (prev_c == j["PRICE_CONTRACT"]) & (j["PRICE"] != prev)
    closer_to_yesterday = ((j["PRICE_d"] - prev).abs() < (j["PRICE_d"] - j["PRICE"]).abs()).astype(float)
    score = closer_to_yesterday[same].rolling(STALE_WINDOW, min_periods=10).mean()

    idx = L.index.union(D.index)
    score = score.reindex(idx).ffill(limit=2 * STALE_WINDOW).fillna(0.0)
    full = full.reindex(idx, fill_value=False)
    has_l, has_d = idx.isin(L.index), idx.isin(D.index)
    stale = (score > STALE_LIMIT).to_numpy()
    use_l = has_l & (full.to_numpy() | stale | ~has_d)
    use_d = has_d & ~use_l & ~stale
    x = pd.concat([L[L.index.isin(idx[use_l])].assign(src="L"), D[D.index.isin(idx[use_d])].assign(src="D")])
    return x.sort_index()


def _spread_history(m: pd.DataFrame, before: pd.Timestamp, new: int) -> pd.Series:
    """(new contract - held contract) on each of the last days before `before`, from rows that quote both."""
    w = m[(m.index < before) & (m.index >= before - pd.Timedelta(days=ROLL_LOOKBACK_DAYS))]
    s = (w["FORWARD"] - w["PRICE"]).where(w["FORWARD_CONTRACT"] == new)
    s = s.fillna((w["CARRY"] - w["PRICE"]).where(w["CARRY_CONTRACT"] == new)).dropna()
    return s.groupby(s.index.normalize()).last()


def stitch(m: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Add `chg` (price change of the contract held overnight, in points) and `roll` (1 = we changed contract at the
    previous close, so the roll was paid for then; the flag sits on the day of the last close in the OLD contract)."""
    price = x["PRICE"].to_numpy(float)
    con = x["PRICE_CONTRACT"].to_numpy(int)
    chg = np.zeros(len(x))
    chg[1:] = price[1:] - price[:-1]
    roll = np.zeros(len(x))
    typical = pd.Series(np.abs(np.where(np.r_[False, con[1:] == con[:-1]], chg, np.nan))).rolling(120, min_periods=20).median().ffill().to_numpy()
    for i in np.flatnonzero(con[1:] != con[:-1]) + 1:
        h = _spread_history(m[m["PRICE_CONTRACT"] == con[i - 1]], x.index[i], con[i])
        roll[i - 1] = 1.0
        if len(h) == 0:                      # no quote of the new contract in two weeks: book no profit for that night
            chg[i] = 0.0
            continue
        s, med = h.iloc[-1], h.tail(5).median()
        tol = 1.5 * typical[i - 1] if np.isfinite(typical[i - 1]) else np.inf
        if abs(s - med) > tol:
            s = med
        chg[i] = price[i] - price[i - 1] - s
    return x.assign(chg=chg, roll=roll)


def _months(c: pd.Series) -> np.ndarray:
    v = c.to_numpy(float)
    return np.floor(v / 10000) * 12 + np.floor(np.mod(v, 10000) / 100)


def add_carry(x: pd.DataFrame) -> pd.DataFrame:
    """Annualised roll yield in price points: (held - neighbour) / years between them. Positive = a long position earns
    it as the contract ages. Held and neighbour are quotes of the same row."""
    yrs = (_months(x["CARRY_CONTRACT"]) - _months(x["PRICE_CONTRACT"])) / 12.0
    yrs = np.where(np.abs(yrs) > 1e-9, yrs, np.nan)
    return x.assign(carry=((x["PRICE"] - x["CARRY"]) / yrs))


def _chain(m: pd.DataFrame, end: str) -> pd.DataFrame:
    """Cleaning steps for one raw file. Rows after `end` are dropped FIRST, so nothing after it can influence anything."""
    m = m[m.index < pd.Timestamp(end) + pd.Timedelta(days=1)]
    if m.empty:
        return pd.DataFrame({k: pd.Series(dtype=float) for k in COLS}, index=pd.DatetimeIndex([]))
    return add_carry(stitch(m, daily_rows(m))).rename(columns={"PRICE": "price", "PRICE_CONTRACT": "contract"})[COLS]


def clean_market(c: Contract, end: str) -> pd.DataFrame:
    """The clean daily history of one market up to and including `end`. After HOLDOUT_END the rows come from the newer
    file; its first day is compared with ITS OWN previous close, and if it held another contract at that moment the
    change of contract is marked as a roll (and paid for)."""
    old = _chain(read_raw(c), min(end, HOLDOUT_END))
    path = newer_file(c) if end > HOLDOUT_END else None
    if path is None or old.empty:
        return old
    new = _chain(read_raw(c, path), end)
    before, after = new[new.index <= old.index[-1]], new[new.index > old.index[-1]]
    if before.empty or after.empty:
        return old
    if before["contract"].iloc[-1] != old["contract"].iloc[-1]:
        old.iloc[-1, old.columns.get_loc("roll")] = 1.0
    return pd.concat([old, after])


# ---------------------------------------------------------------------------------------------------- panel
def _guard(end: str) -> None:
    if pd.Timestamp(end) > pd.Timestamp(DEV_END) and os.environ.get("CME_HOLDOUT") != "1":
        raise PermissionError(f"the holdout is locked: a panel ending {end} (after {DEV_END}) needs CME_HOLDOUT=1")


def build_panel(end: str = DEV_END, start: str = START, workers: int = 3, contracts: list[Contract] = UNIVERSE) -> dict:
    """The panel as a dictionary: 'dates', one T x N table per name in FIELDS, and the contract terms (sym, cls, mult,
    tick, fee, hs). A date is kept when at least 40% of the markets that already started have a price that day (drops
    exchange holidays)."""
    _guard(end)
    with ProcessPoolExecutor(workers) as ex:
        per = list(ex.map(clean_market, contracts, [end] * len(contracts)))
    p = assemble(per, start)
    p["sym"], p["cls"] = [c.sym for c in contracts], [c.cls for c in contracts]
    p["mult"], p["tick"], p["fee"] = (np.array([float(getattr(c, k)) for c in contracts]) for k in ("mult", "tick", "fee"))
    p["hs"] = np.array([half_spread(c) for c in contracts])
    return p


def assemble(per: list, start: str) -> dict:
    """Join per-market tables on one calendar. On a day without a quote: ok = 0, the price stays, the change is 0 and
    the whole move is booked on the next day with a quote."""
    idx = pd.DatetimeIndex(sorted(set().union(*[p.index for p in per])))
    have = np.column_stack([idx.isin(p.index) for p in per])
    begun = np.maximum.accumulate(have, axis=0)
    keep = (have.sum(1) >= 0.4 * np.maximum(begun.sum(1), 1)) & (idx >= pd.Timestamp(start))
    dates = idx[keep]
    T, N = len(dates), len(per)
    out = {k: np.full((T, N), np.nan) for k in FIELDS}
    for k in ("chg", "ok", "roll"):
        out[k][:] = 0.0
    for j, p in enumerate(per):
        # A quote on a dropped date is not lost: its change is added to the next kept date.
        pos = np.searchsorted(dates, p.index)           # first kept date >= quote date
        inside = (pos < T) & (p.index >= dates[0])
        q, pos = p[inside], pos[inside]
        if len(q) == 0:
            continue
        last = pd.Series(np.arange(len(q)), index=pos).groupby(level=0).last()      # the latest quote of each kept date
        price, carry = (pd.Series(q[k].to_numpy(float)[last], index=last.index).reindex(range(T)) for k in ("price", "carry"))
        np.add.at(out["chg"][:, j], pos, q["chg"].to_numpy(float))
        np.maximum.at(out["roll"][:, j], pos, q["roll"].to_numpy(float))
        out["chg"][pos[0], j] = 0.0                      # nothing was held before the first quote
        out["ok"][pos[dates[pos] == q.index], j] = 1.0
        out["price"][:, j], out["carry"][:, j] = price.ffill(), carry.ffill(limit=CARRY_MAX_AGE)
    out["dates"] = dates
    return out


def pick(p: dict, syms: list[str]) -> dict:
    """The same panel with only some markets."""
    j = [p["sym"].index(s) for s in syms]
    out = {"dates": p["dates"], "sym": list(syms), "cls": [p["cls"][k] for k in j]}
    out |= {k: p[k][:, j] for k in FIELDS}
    return out | {k: p[k][j] for k in ("mult", "tick", "fee", "hs")}


def save_panel(p: dict, stem: Path) -> None:
    """<stem>.txt: header (T N, dates, one line per market); <stem>.bin: the FIELDS as T x N little-endian doubles."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    T, N = p["price"].shape
    lines = ["CMEPANEL 1", f"{T} {N} {len(FIELDS)}", " ".join(FIELDS), " ".join(d.strftime("%Y%m%d") for d in p["dates"])]
    for j in range(N):
        lines.append(" ".join([p["sym"][j], p["cls"][j]] + [repr(float(p[k][j])) for k in ("mult", "tick", "fee", "hs")]))
    Path(f"{stem}.txt").write_text("\n".join(lines) + "\n")
    with open(f"{stem}.bin", "wb") as f:
        for k in FIELDS:
            f.write(np.ascontiguousarray(p[k], dtype="<f8").tobytes())


def load_panel(stem: Path) -> dict:
    """Read back what save_panel wrote."""
    L = Path(f"{stem}.txt").read_text().splitlines()
    T, N, F = map(int, L[1].split())
    a = np.fromfile(f"{stem}.bin", dtype="<f8").reshape(F, T, N)
    out = {k: a[i].copy() for i, k in enumerate(L[2].split())}
    out["dates"] = pd.to_datetime(L[3].split(), format="%Y%m%d")
    meta = [ln.split() for ln in L[4:4 + N]]
    out["sym"], out["cls"] = [r[0] for r in meta], [r[1] for r in meta]
    out["mult"], out["tick"], out["fee"], out["hs"] = (np.array([float(r[k]) for r in meta]) for k in (2, 3, 4, 5))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["fetch", "build", "audit"])
    ap.add_argument("--end", default=DEV_END)
    ap.add_argument("--stem", default=None, help="output file without suffix (default data/cme/panel_dev)")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(*fetch(), sep="\n")
    elif a.cmd == "build":
        stem = Path(a.stem) if a.stem else CME_DATA / ("panel_dev" if a.end == DEV_END else f"panel_{a.end}")
        p = build_panel(a.end)
        save_panel(p, stem)
        T, N = p["price"].shape
        print(f"{stem}: {T} days x {N} markets, {p['dates'][0].date()} .. {p['dates'][-1].date()}, {int(p['ok'].sum())} closes")
    else:
        from src.cme.data_audit import run
        run(a.end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
