"""
yahoo.py -- a bridge from the end of the contract-level data to the most recent closes.

    python -m src.cme.yahoo import FOLDER ...        # cached downloads (*_ES_F.csv) -> data/cme/yahoo/ES.csv, ...
    python -m src.cme.yahoo update [SYM ...]         # download the days that are missing
    python -m src.cme.yahoo check [FIRST LAST]       # bridge against contract-level data, market by market (no strategy)
    python -m src.cme.yahoo extend PANEL NEW [LAST]  # continue a saved panel (names without suffix) with these closes

Yahoo's "continuous" futures are the closes of the front month, one contract after the other, joined without adjustment.

WHAT IS WRONG WITH THEM AND WHAT WE DO (all measured against contract-level prices)
1. THE CHANGE OF CONTRACT. Yahoo shows a contract up to its last trading day and the next one from the following day on.
   That day's change contains the price gap between the two contracts, which nobody earns: it moves the Sharpe ratio of a
   constant position by -0.5 a year in 5-year and 10-year notes (2012-18) and by +1.2 in natural gas (2024-25). The day is
   known in advance from the exchange's rules (LAST_SHOWN, still right in 2026): its change is set to 0 and the roll is paid
   at the close before.
   Stock indices keep the day's change and lose only the gap: it is interest minus dividends, so three months of the last
   known roll yield tell it well. Four real days a year are not lost, the 5-day correlation is .99 instead of .97.
2. METALS. A contract in its delivery month trades like the metal itself, so there is no gap on the switch day. The premium
   of later contracts (3-5% a year in gold) leaks into every day's change instead: gold 2003-08 gained 3.7% a year too much,
   and still 3.3% with the switch days dropped. We take off the last known roll yield, 1/252 of it per day: 0.2% is left.
   This does not need the exact switch day, and that is good, because Yahoo changed it for gold without notice: every
   month up to 2018, only Feb, Apr, Jun, Aug and Dec since 2022 at the latest, probably one day earlier since 2025-10.
3. BAD ROWS: an unfinished last day (seven of eight old caches end with one, up to 1% off), electronic sessions on exchange
   holidays, crude oil at -37.63 on 2020-04-20. See `import_caches`, `parse_chart` and `load`.

HOW GOOD IS IT? Correlation of 5-day changes with the contract the panel holds, 2012-18 / 2024-04 to 2025-09 (`check`):
  good            ES .99 .99   NQ .99 .99   ZF .98 .98   ZN .98 .99   ZB .97 .99   GC .99 .97   HG .98 .99   ZW .95 .97
                  SI .97 (no contract-level silver after 2024-03 to compare with)
  another month   CL .93 .96   ZS .81 .93        front month here, December or November in the panel: usable with care
  too different   NG .93 .89   ZC .83 .82        the same with two months ahead and December: no test of what the panel holds
The front month also moves more: natural gas and corn by 14 to 24%, crude oil by 4 to 16%.

Nothing here uses a later day: expiry rules are calendar rules and the roll yield is the one known when the bridge starts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

from src.cme.data import CME_DATA, DEV_END, FIELDS, _guard, clean_market, load_panel, save_panel
from src.cme.universe import BY_SYM

HOST = "query1.finance.yahoo.com"
CHART = "https://" + HOST + "/v8/finance/chart/{}?period1={}&period2={}&interval=1d&events=history"
INDICES, METALS = ("ES", "NQ"), ("GC", "SI", "HG")


# ---------------------------------------------------------------------------------------------- which contract, until when
class _Holidays(AbstractHolidayCalendar):
    """Days without a settlement at CME. New Year's Day on a Saturday is not moved to the Friday before it."""
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


@lru_cache(maxsize=1)
def business_days() -> pd.DatetimeIndex:
    return pd.bdate_range("1999-01-01", "2049-12-31").difference(_Holidays().holidays("1999-01-01", "2049-12-31"))


def _day(d: int):
    return lambda month: month + pd.Timedelta(days=d - 1)


def _month_end(month: pd.Timestamp) -> pd.Timestamp:
    return month + pd.offsets.MonthBegin(1)


def _third_friday(month: pd.Timestamp) -> pd.Timestamp:
    return month + pd.Timedelta(days=(4 - month.dayofweek) % 7 + 15)            # the day after it


_QUARTER, _EVERY = (3, 6, 9, 12), tuple(range(1, 13))

# The last day on which Yahoo shows a contract = the n-th business day BEFORE a reference day of the given months.
# Except for gold this is the exchange's last trading day. Checked against contract months for each market listed here; the
# other tickers in universe.py have no checked rule and are not bridged. Silver and copper pay 12 rolls a year this way; who
# skips the thin months pays 5, a difference of less than 0.1% a year.
LAST_SHOWN = {
    "ES": (_QUARTER, _third_friday, 1), "NQ": (_QUARTER, _third_friday, 1),     # third Friday
    "ZF": (_QUARTER, _month_end, 1),                                            # last business day of the month
    "ZN": (_QUARTER, _month_end, 8), "ZB": (_QUARTER, _month_end, 8),           # seven business days before the last one
    "SI": (_EVERY, _month_end, 3), "HG": (_EVERY, _month_end, 3),               # third last business day, thin months too
    "GC": ((1, 3, 5, 7, 11), _month_end, 1),                                    # until Feb, Apr, Jun, Aug, Dec begin
    "CL": (_EVERY, _day(26), 4),                                                # three business days before the 25th
    "NG": (_EVERY, _month_end, 3),                                              # third last business day of the month
    "ZC": ((3, 5, 7, 9, 12), _day(15), 1), "ZW": ((3, 5, 7, 9, 12), _day(15), 1),       # last business day before the 15th
    "ZS": ((1, 3, 5, 7, 8, 9, 11), _day(15), 1),
}


def last_days(sym: str, first: int, last: int) -> pd.DatetimeIndex:
    """The last day of every contract that ends in the years first..last. A calendar rule: it needs no prices."""
    months, reference, n = LAST_SHOWN[sym]
    bd, all_months = business_days(), pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS")
    return pd.DatetimeIndex([bd[bd.searchsorted(reference(m)) - n] for m in all_months if m.month in months])


# ---------------------------------------------------------------------------------------------- files
def folder() -> Path:
    """Where <sym>.csv (columns date,close) are kept: $CME_YAHOO_DIR, else data/cme/yahoo."""
    return Path(os.environ.get("CME_YAHOO_DIR") or CME_DATA / "yahoo")


def _read(path: Path) -> pd.Series:
    """Date (first column) and close (second) of a csv file, whatever they are called. Of equal dates the last one counts."""
    d = pd.read_csv(path)
    day = pd.DatetimeIndex(pd.to_datetime(d.iloc[:, 0]), name="date")
    y = pd.Series(d.iloc[:, 1].to_numpy(float), index=day, name="close").dropna()
    return y[~y.index.duplicated(keep="last")].sort_index()


def store(sym: str, new: pd.Series) -> int:
    """Merge closes into the file of a market: new values win, other dates stay. Returns the number of days added.
    One corrected close is normal. If most common days differ, it is not the same series (dates shifted by a day, prices
    adjusted, another ticker) and nothing is written."""
    path = folder() / f"{sym}.csv"
    old = _read(path) if path.is_file() else new.iloc[:0]
    both = old.index.intersection(new.index)
    if len(both) and ((new[both] - old[both]).abs() > 0.001 * old[both].abs()).mean() > 0.5:
        raise ValueError(f"{sym}: the new closes do not match the stored ones on {len(both)} common days, see {path}")
    y = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.{os.getpid()}.new")            # a full disk or a power cut must not cost the only copy its end
    with open(new, "w", encoding="utf-8", newline="") as f:
        y.rename_axis("date").rename("close").to_csv(f, lineterminator="\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(new, path)
    return len(y) - len(old)


def import_caches(*folders: str | Path) -> dict[str, int]:
    """Take over files named like cache_ES_F.csv or yf_ES_F.csv (first column date, second close; ES_F = ticker ES=F).
    The last row of each file is left out: it may be an unfinished day and the file does not tell. When several files
    belong to one market, the one that reaches further decides. Days that are already stored stay: first delete files that
    were converted in another way and still have their unfinished day. Returns the number of days added per market."""
    ticker, found = {c.yahoo: s for s, c in BY_SYM.items() if c.yahoo}, {}
    for f in sorted(f for d in folders for f in Path(d).glob("*_F.csv")):
        hit = re.search(r"_([A-Z0-9]+)_F\.csv$", f.name)
        if hit and f"{hit.group(1)}=F" in ticker:
            found.setdefault(ticker[f"{hit.group(1)}=F"], []).append(_read(f).iloc[:-1])
    if not found:
        raise FileNotFoundError(f"no files like cache_ES_F.csv in {', '.join(map(str, folders))}")
    return {s: sum(store(s, y) for y in sorted(ys, key=lambda y: y.index[-1])) for s, ys in found.items()}


def load(sym: str) -> pd.Series:
    """Closes of the front month without the rows that are no settlement anybody could trade at:
      * weekends and exchange holidays: the electronic session of e.g. 2023-11-23 or 2025-07-04 belongs to the next day;
      * prices of zero or less: crude oil on 2020-04-20, the day before that contract ended.
    The move over such a day is not lost, it is part of the next day's change."""
    path = folder() / f"{sym}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run  python -m src.cme.yahoo update {sym}  (or import cached files)")
    y = _read(path)
    return y[(y > 0) & y.index.isin(business_days())]


# ---------------------------------------------------------------------------------------------- download
def parse_chart(text: str | bytes, now: pd.Timestamp | None = None) -> pd.Series:
    """Daily closes from an answer of the chart endpoint, without the day that is still trading.
    Finished days are stamped with midnight of the exchange, a running one with the time of its last trade. After 18:00
    New York time that is already tomorrow's session, so nothing dated today (or later) is taken."""
    chart = json.loads(text)["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError((chart.get("error") or {}).get("description") or "empty answer")
    r = chart["result"][0]
    tz = r["meta"]["exchangeTimezoneName"]
    t = pd.to_datetime(r.get("timestamp") or [], unit="s", utc=True).tz_convert(tz)
    y = pd.Series(r["indicators"]["quote"][0].get("close") or [], index=t, dtype=float)
    if len(y) and t[-1] != t[-1].normalize():
        y = y.iloc[:-1]
    y.index = pd.DatetimeIndex(y.index.tz_localize(None).normalize(), name="date")
    today = (now if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert(tz).tz_localize(None).normalize()
    y = y[y.index < today].dropna().rename("close")
    return y[~y.index.duplicated(keep="last")]


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as answer:
            return answer.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:                       # an unknown ticker is explained in the answer itself
            return e.read()
        raise ConnectionError(f"{HOST} refused the request: {e.code} {e.reason} (429 = too many requests, wait)") from e
    except OSError as e:                        # no route, name not found, or a proxy that does not let this host through
        raise ConnectionError(f"cannot reach {HOST}: {getattr(e, 'reason', e)}. If this machine may only reach listed "
                              "hosts, add this one. Cached files work too:  python -m src.cme.yahoo import FOLDER") from e


def update(syms: list[str] | None = None, pause: float = 1.5) -> dict[str, int | str]:
    """Download the daily closes that are missing. The last ten days are asked for again, because the newest close of an
    earlier download may have been corrected since. Nothing is stored before all markets have answered: a connection that
    breaks half-way must not leave some markets a day behind the others.
    Returns the number of days added, or the reason why there are none."""
    answers, out = {}, {}
    for s in syms or LAST_SHOWN:
        path = folder() / f"{s}.csv"
        first = int((_read(path).index[-1] - pd.Timedelta(days=10)).timestamp()) if path.is_file() else 0
        time.sleep(pause if answers else 0)
        answers[s] = _get(CHART.format(quote(BY_SYM[s].yahoo), first, int(time.time())))
    for s, text in answers.items():
        try:
            out[s] = store(s, parse_chart(text))
        except ValueError as e:                 # one bad ticker must not stop the others
            out[s] = f"skipped: {e}"
    return out


# ---------------------------------------------------------------------------------------------- the bridge
def roll_yield(carry: np.ndarray, price: np.ndarray) -> float:
    """Yearly roll yield as a share of the price, negative when later contracts cost more: median of the last 60 days (one
    thin quote must not decide), missing if there is none."""
    y = np.asarray(carry, float)[-60:] / np.asarray(price, float)[-60:]
    return float(np.median(y[np.isfinite(y)])) if np.isfinite(y).any() else np.nan


def bridge(sym: str, since: str | pd.Timestamp, end: str | pd.Timestamp | None, known_yield: float) -> pd.DataFrame:
    """price, chg and roll of one market on the days after `since`, the last day known from contract-level data; known_yield
    is the roll_yield up to that day.

    chg is the change of the close, corrected for the contract changes as described on top: 0 on the first day of a new
    contract; stock indices keep that day minus three months of the known yield; metals pay the yield day by day.
    roll = 1 on the last close of a contract, so that every change of contract is paid for."""
    y = load(sym)
    y = y[(y.index >= pd.Timestamp(since)) & (y.index <= pd.Timestamp(end or "2100-01-01"))]
    chg, roll = y.diff().fillna(0.0).to_numpy(copy=True), np.zeros(len(y))
    if len(y):
        e = last_days(sym, y.index[0].year, y.index[-1].year)
        old = np.unique(y.index.searchsorted(e[(e >= y.index[0]) & (e <= y.index[-1])], side="right") - 1)
        roll[old] = 1.0
        old, close = old[old + 1 < len(y)], y.to_numpy()
        if sym in METALS and np.isfinite(known_yield):
            chg[1:] += known_yield / 252 * close[:-1]
        elif sym in INDICES and np.isfinite(known_yield):
            chg[old + 1] += known_yield / 4 * close[old]
        else:
            chg[old + 1] = 0.0
    b = pd.DataFrame({"price": y, "chg": chg, "roll": roll})
    return b[b.index > pd.Timestamp(since)]


def _have(syms: list[str]) -> list[str]:
    """Those of the markets that have a checked rule and a file."""
    found = [s for s in syms if s in LAST_SHOWN and (folder() / f"{s}.csv").is_file()]
    if not found:
        raise FileNotFoundError(f"no closes in {folder()}: run  python -m src.cme.yahoo update  or  import FOLDER")
    return found


def extend(p: dict, end: str | None = None, syms: list[str] | None = None) -> dict:
    """The panel continued with Yahoo closes up to `end` (default: as far as the files reach).

    Every market with a file (or only `syms`, and then each of them needs one) goes on from ITS OWN last contract-level close, also where that is earlier than
    the end of the panel (silver ends in 2024-03). One roll is booked at that close, because the front month is usually
    another contract than the one held before. New dates are those on which at least 40% of these markets have a close.
    carry is missing on them; markets without Yahoo data have no quotes any more (ok = 0)."""
    if lost := [s for s in syms or [] if not (folder() / f"{s}.csv").is_file()]:
        raise FileNotFoundError(f"no closes of {', '.join(lost)} in {folder()}: run  python -m src.cme.yahoo update {' '.join(lost)}")
    syms = _have(syms or p["sym"])
    n = pd.DataFrame({s: load(s) for s in syms}).loc[:end].notna().sum(axis=1)        # markets with a close, per day
    _guard(str(max([p["dates"][-1], *n.index[-1:]]).date()))
    dates = p["dates"].append(n.index[(n >= 0.4 * len(syms)) & (n.index > p["dates"][-1])])
    T0, T, N = len(p["dates"]), len(dates), len(p["sym"])
    empty = {"price": np.nan, "chg": 0.0, "carry": np.nan, "ok": 0.0, "roll": 0.0}
    out = p | {"dates": dates} | {k: np.vstack([p[k], np.full((T - T0, N), empty[k])]) for k in FIELDS}
    for s in syms:
        j = p["sym"].index(s)
        if not p["ok"][:, j].any():
            continue
        t0 = int(np.flatnonzero(p["ok"][:, j])[-1])
        b = bridge(s, p["dates"][t0], end, roll_yield(p["carry"][:t0 + 1, j], p["price"][:t0 + 1, j]))
        pos = dates.searchsorted(b.index)                       # a close on a dropped date counts on the next kept one
        b, pos = b[pos < T], pos[pos < T]
        if len(b) == 0:
            continue
        final = np.r_[pos[1:] != pos[:-1], True]                # the latest close of each kept date
        out["price"][pos[final], j] = b["price"].to_numpy()[final]
        out["ok"][pos[dates[pos] == b.index], j] = 1.0
        np.add.at(out["chg"][:, j], pos, b["chg"].to_numpy())
        np.maximum.at(out["roll"][:, j], pos, b["roll"].to_numpy())
        out["roll"][t0, j] = 1.0
    out["price"] = pd.DataFrame(out["price"]).ffill().to_numpy()
    return out


# ---------------------------------------------------------------------------------------------- how good is it?
def compare(sym: str, first: str, last: str) -> dict:
    """Bridged against contract-level daily changes between two dates, in units of the daily volatility of the latter (its
    60 days before). No strategy is involved.
    corr, week = correlation of daily and of 5-day changes; drift = yearly mean difference, i.e. what the bridge adds to the
    Sharpe ratio of a constant long position; miss = size of a day's difference; raw = Yahoo's changes as they are."""
    _guard(last)
    c = clean_market(BY_SYM[sym], last)
    seam = c[c.index <= pd.Timestamp(first)]
    b, raw = bridge(sym, first, last, roll_yield(seam["carry"], seam["price"])), load(sym).diff()
    days = c.index.intersection(b.index)
    true, fixed, raw = (x[x.index > pd.Timestamp(first)].cumsum().reindex(days).diff().iloc[1:]
                        for x in (c["chg"], b["chg"], raw))
    vol = c["chg"].rolling(60, min_periods=20).std().shift(1).reindex(true.index)
    week = np.arange(len(true)) // 5
    out = {"sym": sym, "days": len(true), "rolls": int(b["roll"].sum()), "vol_ratio": fixed.std() / true.std()}
    for name, x in (("raw", raw), ("", fixed)):
        d = (x - true) / vol
        out |= {f"{name}corr": x.corr(true), f"{name}week": x.groupby(week).sum().corr(true.groupby(week).sum()),
                f"{name}drift": d.mean() * np.sqrt(252), f"{name}miss": d.std()}
    return out | {"worst": " ".join(f"{t.date()}:{v:+.1f}" for t, v in d[d.abs().nlargest(3).index].items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["import", "update", "check", "extend"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd in ("import", "update"):
        n = import_caches(*a.args) if a.cmd == "import" else update(a.args or None)
        print(*(f"{s}: {k} new days" if isinstance(k, int) else f"{s}: {k}" for s, k in n.items()), sep="\n")
    elif a.cmd == "check":
        first, last = a.args or ("2012-01-01", DEV_END)
        table = pd.DataFrame([compare(s, first, last) for s in _have(list(LAST_SHOWN))])
        print(table.set_index("sym").round(3).to_string())
    else:
        p = extend(load_panel(Path(a.args[0])), *a.args[2:3])
        save_panel(p, Path(a.args[1]))
        print(f"{a.args[1]}: {len(p['dates'])} days, {p['dates'][0].date()} .. {p['dates'][-1].date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
