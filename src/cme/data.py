"""
data.py -- real CME futures history: read, clean, stitch, check, and pack for the C++ engine.

    python -m src.cme.data fetch                # get the two public data sets (git, about 1 GB) into data/cme/
    python -m src.cme.data build                # clean daily panel up to DEV_END  -> data/cme/panel_dev.{bin,txt}
    python -m src.cme.data audit                # data checks as text tables       -> results/cme/data_audit.txt

Sources (we never store their data in this repository):
  main    the futures prices shipped with pysystemtrade (github.com/robcarver17/pysystemtrade, data/futures), 1980 to
          2024-03-28: for every market one file with the price of the contract being held (PRICE), the next one (FORWARD)
          and a neighbour used to measure carry (CARRY), each with its contract month;
  newer   the same layout for fewer markets up to 2025-09-22, its last complete day (github.com/bug-or-feature/pst-csv-data;
          some files are the micro or mini version of the contract, which has the same price). Used for the forward test,
          and for SOFR from 2017 on and the VIX future from November 2018 on (see SWITCH).

THREE THINGS THAT WOULD HAVE MADE EVERY BACKTEST WRONG (all measured by `audit`)
1. The rows stamped 23:00 are meant to be the daily close, but from about 2008 to 2021 many of them hold the PREVIOUS
   day's close (silver, heating oil, soybean meal: 60-80% of days), and a few hold a price from the NEXT day (S&P 500,
   2018-02-05). Taking "the last price of each date", as one normally would, mixes days at random. We take the day's last
   intraday row whenever the 23:00 rows have recently looked stale (see daily_rows; the test uses past days only), but
   only if the held contract itself traded that afternoon: rows written for another contract repeat its old price.
   Checked year by year against independent sources.
2. PRICE, CARRY and FORWARD must come from the SAME row. Mixing rows gives a 67-point S&P "carry" on 2018-02-05.
3. On a roll day the profit is (new contract today) - (new contract yesterday), never new minus old. Yesterday's price of
   the new contract is read from the very row that gave yesterday's close; where that row has no live quote of it (9% of
   the rolls), the data set's back-adjusted series tells the change. Quotes of other rows or days are from another moment.

Everything is known at the close of its own date: no row uses anything later. The holdout is locked: a panel that ends
after DEV_END can only be built with the environment variable CME_HOLDOUT=1.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme.universe import CORE, Contract
from src.config import DATA, RESULTS

CME_DATA = DATA / "cme"
OUT = RESULTS / "cme"
SOURCES = {                     # name: address, and the state of the data that all our results come from
    "pysystemtrade": ("https://github.com/robcarver17/pysystemtrade", "bbf5cf823e16be1cca27493a94099eb8cf33f6e7"),
    "pst-csv-data": ("https://github.com/bug-or-feature/pst-csv-data", "ef27b05c5d3305834afc4579cef6d8945b6801eb"),
}

DESIGN_END = "2012-12-31"       # the settings of the AI traders were chosen on data up to here
DEV_END = "2018-12-31"          # everything is designed, trained and selected on data up to here
HOLDOUT_END = "2024-03-28"      # last date of the main data set: 2019-01-01 .. here is run once, at the end
FORWARD_END = "2025-09-22"      # last complete day of the newer data set: the first forward test
START = "1980-01-01"
# Markets that leave the main file earlier. SR3: from 2017-10 to 2019 it is a day late there. VX: from 2018-10-31 on it holds the price of the
# month we want only in its 23:00 rows, which daily_rows() rightly distrusts (43 days without a price); the newer file has every hour.
SWITCH = {"SR3": "2016-12-30", "VX": "2018-10-30"}

MIN_INTRADAY = 9                # rows per day that make a full hourly record (hourly years have 14 or more)
LAST_HOUR = 17                  # and its last row must not be earlier than this
FRESH_HOUR = 15                 # an intraday close needs a NEW price of the held contract at this hour or later
STALE_WINDOW = 60               # days over which we judge whether the 23:00 rows can be trusted
STALE_LIMIT = 0.35              # share of those days on which 23:00 looked like yesterday's close
STILL, JUMP = 5, 10.0           # a price unchanged for 5 closes is no quote; a jump out of it by 10 typical moves no profit
CARRY_MAX_AGE = 10              # sessions a carry quote may be carried forward

# Smallest price step before it was cut, where that was larger than today's: half of it is the least a trade can cost.
OLD_TICK = {"ZT": 1 / 128, "6A": 1e-4, "6N": 1e-4, "6E": 1e-4, "6J": 1e-6, "6C": 1e-4, "6M": 2.5e-5, "6L": 1e-4}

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
    """Folder of the newer data set (data/cme/pst-csv-data, or a clone next to the repo); None if absent. $CME_NEW_DIR alone counts if it is set: naming a
    folder that does not exist switches the newer data off."""
    named = os.environ.get("CME_NEW_DIR")
    for c in ([named] if named else [CME_DATA / "pst-csv-data", "/workspace/bug-or-feature/pst-csv-data"]):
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
    """The two public data sets, in the state named in SOURCES. Does nothing for one that is already there."""
    for name, (url, commit) in SOURCES.items():
        dst = CME_DATA / name
        if not (dst / "data").is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            for args in (["init", "-q"], ["fetch", "--depth", "1", url, commit], ["checkout", "-q", "FETCH_HEAD"]):
                subprocess.run(["git", "-C", str(dst), *args], check=True)
    return [CME_DATA / name for name in SOURCES]


def read_raw(c: Contract, path: Path | None = None) -> pd.DataFrame:
    """All rows with a price, oldest first, one per timestamp. ADJ = the data set's own back-adjusted price of that moment
    (its roll spreads were made from the full contract prices, which these files do not contain)."""
    path = path or pst_dir() / "multiple_prices_csv" / f"{c.pst}.csv"
    m = pd.read_csv(path, parse_dates=["DATETIME"]).set_index("DATETIME")
    m = m[m["PRICE"].notna()].sort_index(kind="stable")        # the usual sort may turn rows of one time stamp around: then "last" is any of them
    m = m[~m.index.duplicated(keep="last")].loc[c.since or None:]
    m["PRICE_CONTRACT"] = m["PRICE_CONTRACT"].astype(int)
    f = path.parent.parent / "adjusted_prices_csv" / path.name
    adj = pd.read_csv(f, parse_dates=["DATETIME"]).set_index("DATETIME").iloc[:, 0] if f.is_file() else pd.Series(dtype=float)
    return m.assign(ADJ=adj[~adj.index.duplicated(keep="last")].reindex(m.index))


def half_spread(c: Contract) -> float:
    """Half the usual bid-ask spread in price units: the data set's measured value, never below half a tick (the larger old one, where OLD_TICK
    has it: one number serves all years, so it has to be the careful one). Not in it: the 5-year note, which moved in 1/64 until 2010, and the
    markets of world.py. They are charged too little in those years; the published results were made that way, so it stays."""
    t = pd.read_csv(pst_dir() / "csvconfig" / "spreadcosts.csv").set_index("Instrument")["SpreadCost"]
    return max(float(t.get(c.pst, 0.0)), 0.5 * OLD_TICK.get(c.sym, c.tick))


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
    # Rows are also written when ANOTHER contract trades; they repeat the held contract's old price. Such a day has no
    # intraday close, unless there is no 23:00 row either.
    new = ((m["PRICE"] != m["PRICE"].shift()) | (m["PRICE_CONTRACT"] != m["PRICE_CONTRACT"].shift())) & (t.hour >= FRESH_HOUR)
    fresh = new[intra.index].groupby(day).any().to_numpy() | ~L.index.isin(D.index)
    L, full = L[fresh], full[fresh]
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


def _still(price: pd.Series, contract: pd.Series) -> np.ndarray:
    """For how many closes in a row, this one included, the contract has stood at exactly this price."""
    new = (price != price.shift()) | (contract != contract.shift())
    return new.groupby(new.cumsum()).cumcount().to_numpy() + 1


def stitch(x: pd.DataFrame) -> pd.DataFrame:
    """Add `chg` (price change of the contract held overnight, in points) and `roll` (1 = we changed contract at the
    previous close, so the roll was paid for then; the flag sits on the day of the last close in the OLD contract).

    The night of a roll: today's close minus the price of the SAME contract in the row that gave yesterday's close, where it
    stands as FORWARD or CARRY (a quote of any other row is from another moment). If that row has no live quote of it, we
    take the change of the data set's back-adjusted series between the two closes, else 0."""
    price, con, y = x["PRICE"].to_numpy(float), x["PRICE_CONTRACT"].to_numpy(int), x.iloc[:-1]
    change = con[1:] != con[:-1]
    was = np.where(change, np.nan, price[:-1])                      # yesterday's price of the contract we hold today
    for k in ("FORWARD", "CARRY"):
        live = (y[k + "_CONTRACT"].to_numpy(float) == con[1:]) & (_still(x[k], x[k + "_CONTRACT"])[:-1] < STILL)
        was = np.where(np.isnan(was) & live, y[k].to_numpy(float), was)
    move = np.where(np.isnan(was), np.diff(x["ADJ"].to_numpy(float)), price[1:] - was)
    chg = np.r_[0.0, np.nan_to_num(move)]
    # Some contracts show a constant placeholder until they are really quoted. Nobody was filled there: the jump is no profit.
    typical = pd.Series(np.abs(chg)).where(chg != 0).rolling(250, min_periods=20).median().shift().to_numpy()
    chg[np.r_[False, _still(x["PRICE"], x["PRICE_CONTRACT"])[:-1] >= STILL] & (np.abs(chg) > JUMP * typical)] = 0.0
    return x.assign(chg=chg, roll=np.r_[change.astype(float), 0.0])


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
    return add_carry(stitch(daily_rows(m))).rename(columns={"PRICE": "price", "PRICE_CONTRACT": "contract"})[COLS]


def clean_market(c: Contract, end: str) -> pd.DataFrame:
    """The clean daily history of one market up to and including `end`. After HOLDOUT_END (or its day in SWITCH) the rows
    come from the newer file, and without one the market ends there. The first new day is compared with the newer file's OWN
    previous close; if that file held another contract at that moment, the change is marked as a roll (and paid for).
    If the newer file has no row on the last days of the main one, its first change holds their moves, too: they are taken off,
    for the main file has booked them. (No market of CORE or WORLD needs it: both files have the day of the change.)"""
    path, switch = newer_file(c), SWITCH.get(c.sym, HOLDOUT_END)
    old = _chain(read_raw(c), min(end, switch))
    if path is None or end <= switch or old.empty:
        return old
    new = _chain(read_raw(c, path), end)
    before, after = new[new.index <= old.index[-1]], new[new.index > old.index[-1]]
    if before.empty or after.empty:
        return old
    if before["contract"].iloc[-1] != old["contract"].iloc[-1] or before["roll"].iloc[-1] == 1.0:
        old.iloc[-1, old.columns.get_loc("roll")] = 1.0
    if (twice := old["chg"][old.index > before.index[-1]].sum()) != 0:
        after = after.copy()
        after.iloc[0, after.columns.get_loc("chg")] -= twice
    return pd.concat([old, after])


# ---------------------------------------------------------------------------------------------------- panel
def _guard(end: str) -> None:
    if pd.isna(pd.Timestamp(end)):                          # None or "" is no last day: it would read everything there is
        raise ValueError(f"{end!r} is not a last day")
    if pd.Timestamp(end) > pd.Timestamp(DEV_END) and os.environ.get("CME_HOLDOUT") != "1":
        raise PermissionError(f"the holdout is locked: a panel ending {end} (after {DEV_END}) needs CME_HOLDOUT=1")


def build_panel(end: str = DEV_END, start: str = START, workers: int = 3, contracts: list[Contract] = CORE) -> dict:
    """The panel as a dictionary: 'dates', one T x N table per name in FIELDS, and the contract terms (sym, cls, mult,
    tick, fee, hs). A date is kept when at least 40% of the markets that already started have a price that day. That drops
    the exchange holidays until 2013. From November 2013 on the files have hourly rows, and with them the short electronic sessions of most American
    holidays (28 such days up to 2018): their last price counts as a close and an order is filled at it. Two Good Fridays (2007, 2012) are in as well."""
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
    return on_calendar(idx[keep], per) | {"dates": idx[keep]}


def on_calendar(dates: pd.DatetimeIndex, per: list) -> dict:
    """The five tables of these markets on given days."""
    T, N = len(dates), len(per)
    out = {k: np.full((T, N), np.nan) for k in FIELDS}
    for k in ("chg", "ok", "roll"):
        out[k][:] = 0.0
    for j, p in enumerate(per):
        # A quote on a dropped date is not lost: its change is added to this market's next quote on a kept date.
        own = np.flatnonzero(dates.isin(p.index))
        n = np.searchsorted(dates[own], p.index)
        inside = (n < len(own)) & (p.index >= dates[0])
        q, pos = p[inside], own[n[inside]]
        if len(q) == 0:
            continue
        last = pd.Series(np.arange(len(q)), index=pos).groupby(level=0).last()      # the latest quote of each kept date
        price, carry = (pd.Series(q[k].to_numpy(float)[last], index=last.index).reindex(range(T)) for k in ("price", "carry"))
        np.add.at(out["chg"][:, j], pos, q["chg"].to_numpy(float))
        np.maximum.at(out["roll"][:, j], pos, q["roll"].to_numpy(float))
        out["chg"][pos[0], j] = 0.0                      # nothing was held before the first quote
        out["ok"][pos[dates[pos] == q.index], j] = 1.0
        out["price"][:, j], out["carry"][:, j] = price.ffill(), carry.ffill(limit=CARRY_MAX_AGE)
    return out


def ended(p: dict, end: str) -> str:
    """The markets without a close in the last month before `end`, with their last day, as a line to print; "" if there are none. `end` is the day that was
    asked for: when most markets stop, the calendar stops with them (see assemble), and the panel's own last day would hide it."""
    last = {s: p["dates"][np.flatnonzero(ok)[-1]] for s, ok in zip(p["sym"], p["ok"].T) if ok.any()}
    gone = [f"{s} ({d.date()})" for s, d in last.items() if d < pd.Timestamp(end) - pd.Timedelta(days=31)]
    return f"without prices up to the end: {', '.join(gone)}" + ("" if newer_dir() else "; the newer data set is missing (python -m src.cme.data fetch)") if gone else ""


def pick(p: dict, syms: list[str]) -> dict:
    """The same panel with only some markets."""
    j = [p["sym"].index(s) for s in syms]
    out = {"dates": p["dates"], "sym": list(syms), "cls": [p["cls"][k] for k in j]}
    out |= {k: p[k][:, j] for k in FIELDS}
    return out | {k: p[k][j] for k in ("mult", "tick", "fee", "hs")}


def save_panel(p: dict, stem: Path) -> None:
    """<stem>.txt: header (T N, checksum of the .bin, dates, one line per market); <stem>.bin: the FIELDS as T x N little-endian doubles."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    T, N = p["price"].shape
    tables = b"".join(np.ascontiguousarray(p[k], dtype="<f8").tobytes() for k in FIELDS)
    lines = ["CMEPANEL 1", f"{T} {N} {len(FIELDS)} {zlib.crc32(tables):08x}", " ".join(FIELDS), " ".join(d.strftime("%Y%m%d") for d in p["dates"])]
    for j in range(N):
        lines.append(" ".join([p["sym"][j], p["cls"][j]] + [repr(float(p[k][j])) for k in ("mult", "tick", "fee", "hs")]))
    Path(f"{stem}.txt").write_text("\n".join(lines) + "\n")
    Path(f"{stem}.bin").write_bytes(tables)


def load_panel(stem: Path) -> dict:
    """Read back what save_panel wrote. A .txt and a .bin of two different builds are refused (panels made before December 2026 have no checksum)."""
    L = Path(f"{stem}.txt").read_text().splitlines()
    tables, size = Path(f"{stem}.bin").read_bytes(), L[1].split()
    if size[3:] and size[3:] != [f"{zlib.crc32(tables):08x}"]:
        raise ValueError(f"{stem}.txt and .bin are not of the same build: make the panel again")
    T, N, F = map(int, size[:3])
    a = np.frombuffer(tables, dtype="<f8").reshape(F, T, N)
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
        print(ended(p, a.end) or "every market has prices up to the end")
    else:
        from src.cme.data_audit import run
        run(a.end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
