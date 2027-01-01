"""
hourly_bars.py -- hourly futures prices on one New York clock, and a simulator for positions that change within the day.

    python -m src.cme.hourly_bars audit       # clocks, holes, cost of a round trip in days of volatility

TWO SOURCES
  files   the hourly rows of pysystemtrade from 2014 on. Measured for 2014 to 2018 with three clocks that need no other price file (the monthly job
          report at 8:30, the daily break of the exchange, the last bar of the grain session): in most files a stamp is UTC (NOT New York plus five
          hours: the two differ from March to November), some files, or some months of a file, are New York plus five. The daily break tells which, see
          `zone`. The stamp is the START of the bar and the price its LAST one: the job report is in the row stamped 12:00 (UTC, summer). So a price
          belongs to stamp + 1 hour. Rows of 23:00 are daily closes, often old ones, and rows that are not on the full hour are snapshots: both are left out,
          and so are the bars after 23:00 that only repeat such a close (`echoes`).
  yahoo   hourly bars, two years back. The request itself ends at the last allowed day, so that nothing later is ever on the disk.

THE GRID. A row per moment: day = trading day (from 18:00 the evening before), slot = hour in New York at which the price was made, one of SLOTS.
A price that is missing stays missing: nobody trades there, and the move is booked at the next price.

ROLLS. A day on which the contract changes earns nothing (dropped), and whoever holds a position over it pays two sides.

SIMULATOR. A table of wishes (days x slots x markets, in units of risk, known at that moment) is filled at the next moment of the grid at which the
market has a price. missing = keep what you have. One unit = 10% volatility a year by what was known the day before.
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import CME_DATA, DEV_END, half_spread, pst_dir
from src.cme.universe import BY_SYM
from src.cme.yahoo import LAST_SHOWN, _EVERY, _QUARTER, _get, _month_end, _third_friday, business_days

SLOTS = [22, 23, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
START, YAHOO_END = "2014-01-01", "2025-10-31"
YEAR = 252
# Markets whose files are hourly in 2014 to 2018 (or a good part of it). Copper is left out: its prices are rounded to one cent there.
FILES = ["YM", "RTY", "EMD", "TN", "UB", "6C", "6S", "6E", "6J", "6B", "SI", "CL", "RB", "HO", "ZC", "ZW", "KE", "ZS", "ZM", "ZL", "HE", "LE"]
# Euro, yen and pound have no hourly file of their own then: Swiss franc x the cross rate of the same bar (costs are those of the real contract).
CROSS = {"6E": ("EURCHF", 1), "6B": ("GBPEUR", 2), "6J": ("YENEUR", 2)}
# Watched, not traded: a round trip costs more than 6% of a day's volatility. Lean hogs jump between two contracts in Yahoo's bars of September 2025.
DEAR = {"files": ["ZL", "ZC"], "yahoo": ["6M", "ZC", "HE"]}
YAHOO = ["ES", "NQ", "YM", "RTY", "ZF", "ZN", "TN", "ZB", "UB", "6A", "6B", "6C", "6E", "6J", "6S", "6N", "6M", "GC", "SI", "HG", "PL", "CL", "NG", "RB", "HO",
         "ZC", "ZW", "KE", "ZS", "ZM", "ZL", "HE", "LE"]
# Files with the hours of ICE or Eurex, for which the rule of the CME's daily break is wrong (the Russell future was at ICE until July 2017).
ALWAYS_UTC = ("DAX", "FTSE100", "BRENT_W", "EURCHF", "GBPEUR", "YENEUR", "RUSSELL")
EARLY_START, EARLY_END = "2009-01-01", "2013-12-31"                      # thinner, used once to confirm: see hourly.py
SINCE = {"CL": "2016-10-14", "ZC": "2017-10-17", "ZS": "2016-09-14"}    # before that only odd days
SIGNALS = {"DAX": "DAX", "BRENT": "BRENT_W", "FTSE": "FTSE100"}           # only watched, never traded; in the Yahoo part cash indices take their place


def _third_wednesday(month):
    return month + pd.Timedelta(days=(2 - month.dayofweek) % 7 + 14)


LAST = LAST_SHOWN | {"YM": LAST_SHOWN["ES"], "RTY": LAST_SHOWN["ES"], "TN": LAST_SHOWN["ZN"], "UB": LAST_SHOWN["ZN"], "KE": LAST_SHOWN["ZW"],
                     "RB": (_EVERY, _month_end, 1), "HO": (_EVERY, _month_end, 1), "PL": ((1, 4, 7, 10), _month_end, 3),
                     "ZM": ((1, 3, 5, 7, 8, 9, 10, 12), LAST_SHOWN["ZS"][1], 1), "ZL": ((1, 3, 5, 7, 8, 9, 10, 12), LAST_SHOWN["ZS"][1], 1),
                     "LE": ((2, 4, 6, 8, 10, 12), _month_end, 1), "HE": ((2, 4, 5, 6, 7, 8, 10, 12), lambda m: m + pd.Timedelta(days=16), 1),
                     **{s: (_QUARTER, _third_wednesday, 2) for s in ("6A", "6B", "6C", "6E", "6J", "6S", "6N", "6M")}}
LAST["ES"] = (_QUARTER, _third_friday, 1)


# ------------------------------------------------------------------------------------------------ the files of pysystemtrade
def zone(stamps: pd.DatetimeIndex) -> np.ndarray:
    """True = this row is stamped New York + 5 hours, False = UTC. Only from March to November is there a difference. The hour of the daily break decides,
    month by month: markets that trade 23 hours have no bar at 17:00 New York time, grains and meats have their last one at 13:00 or 14:00.
    Fridays have no 18:00 at all, so they are not asked; a piece of a month with fewer than five other days (the first days of November) keeps the clock of the month before."""
    ny = stamps.tz_localize("UTC").tz_convert("America/New_York")
    summer = (stamps - ny.tz_localize(None)) == pd.Timedelta(hours=4)
    out, month = np.zeros(len(stamps), bool), stamps.year * 12 + stamps.month
    before = None                                                               # (month, verdict) of the last month that could be judged
    for m in np.unique(month[summer]):
        k = np.flatnonzero((month == m) & summer)
        n = np.bincount(stamps.hour[k], minlength=24)
        usual = max(n[15], n[16], 1)
        if n[20] > 0.4 * usual:                       # nearly round the clock: 18:00 New York is 22:00 UTC, 16:00 New York + 5 is 21:00
            q = k[stamps.weekday[k] < 4]
            n = np.bincount(stamps.hour[q], minlength=24)
            usual = max(n[15], n[16], 1)
            verdict = n[22] <= 0.1 * usual and n[21] > 0.4 * usual             # a thin market skips 18:00 now and then; the pause at 17:00 has no bar ever
            if len(np.unique(stamps.normalize()[q])) >= 5:
                before = (m, verdict)
            elif before and m - before[0] == 1:
                verdict = before[1]
            out[k] = verdict
        else:                                         # last bar begins at 14:00 New York: 18:00 UTC or 19:00
            out[k] = n[19] > 0.4 * usual
    return out


def echoes(m: pd.DataFrame) -> np.ndarray:
    """Rows that only repeat the row of 23:00 before them. That row is often yesterday's close, and the first bars of the night (or of the morning) go on
    showing it until somebody trades: gasoline 2014-06-12, 22:00 3.044, 23:00 2.978, next day 01:00 2.978, 02:00 3.049. A jump down and up that never was."""
    t = m.index
    close = (t.hour == 23) & (t.minute == 0) & (t.second == 0)
    since = np.cumsum(close)
    same = pd.Series((m["PRICE"] == m["PRICE"].where(close).ffill()).to_numpy())
    return same.groupby(since).cummin().to_numpy(bool) & ~close & (since > 0)


def read_file(name: str, end: str, start: str = START) -> pd.DataFrame:
    """price and contract by the moment (UTC) at which the price was made."""
    lab.guard(end)
    m = pd.read_csv(pst_dir() / "multiple_prices_csv" / f"{name}.csv", usecols=["DATETIME", "PRICE", "PRICE_CONTRACT"], parse_dates=["DATETIME"]).dropna()
    m = m[(m["DATETIME"] >= start) & (m["DATETIME"] < pd.Timestamp(end) + pd.Timedelta(days=1))].set_index("DATETIME").sort_index()
    m = m[~echoes(m)]
    t = m.index
    m = m[(t.minute == 0) & (t.second == 0) & (t.hour != 23)]
    m = m[~m.index.duplicated(keep="last")].sort_index()
    t = m.index
    late = zone(t) if name not in ALWAYS_UTC else np.zeros(len(t), bool)
    if name in ("LEANHOG", "LIVECOW"):
        late &= np.asarray(t >= "2016-03-01")                                   # until then meats traded into the evening, and the last bar says nothing
    true = t - pd.to_timedelta(late.astype(int), unit="h")
    m.index = true + pd.Timedelta(hours=1)
    m = m[m.index >= next((SINCE[k] for k in SINCE if BY_SYM[k].pst == name), start)]
    return m[~m.index.duplicated(keep="last")].rename(columns={"PRICE": "price", "PRICE_CONTRACT": "contract"})


def grid(prices: dict[str, pd.DataFrame]) -> dict:
    """{market: price, contract by moment (UTC)} -> arrays days x slots x markets."""
    parts = {}
    for s, d in prices.items():
        ny = d.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
        day = (ny + pd.Timedelta(hours=6)).normalize()
        k = np.isin(ny.hour, SLOTS) & (ny.minute == 0) & (day.weekday < 5)
        parts[s] = pd.DataFrame({"price": d["price"].to_numpy()[k], "contract": d["contract"].to_numpy(float)[k]}, index=pd.MultiIndex.from_arrays([day[k], ny.hour[k]]))
    days = pd.DatetimeIndex(sorted(set().union(*(p.index.get_level_values(0) for p in parts.values()))))
    full = pd.MultiIndex.from_product([days, SLOTS])
    shape = (len(days), len(SLOTS))
    P, C = (np.stack([p[~p.index.duplicated(keep="last")][c].reindex(full).to_numpy().reshape(shape) for p in parts.values()], axis=2) for c in ("price", "contract"))
    P = np.where(P > 0, P, np.nan)
    many = np.isfinite(P[:, SLOTS.index(10):SLOTS.index(15)]).any(1).mean(1) >= 0.4        # holidays: hardly a market has a day session
    P, C, days = P[many], C[many], days[many]
    if lab._junk_after is not None:
        flat = pd.DataFrame(P.reshape(-1, P.shape[2]), index=np.repeat(days, len(SLOTS)))
        P = lab._spoil(flat, 0.05).to_numpy().reshape(P.shape)
    return {"days": days, "sym": list(parts), "P": P, "C": C}


def _finish(g: dict, traded: list[str]) -> dict:
    """Adds r (log move since the last price, 0 over a roll), roll, unit (weight of one unit of risk) and cost (one side, share of the notional)."""
    T, S, N = g["P"].shape
    p, c = (pd.DataFrame(g[k].reshape(-1, N)) for k in ("P", "C"))
    ok = p.notna()
    before, held = p.ffill().shift(), c.where(ok).ffill().shift()
    roll = ok & held.notna() & (c != held)
    day = np.arange(len(p)) // S
    near = roll.groupby(day).transform("max").astype(bool)                  # in some files the new name comes some bars before the new price
    r = np.log(p / before).where(ok & ~near).fillna(0.0)
    typical = r.groupby(day).sum().where(ok.cummax().iloc[S - 1::S].reset_index(drop=True))          # missing before the first price
    var = np.maximum((typical**2).ewm(span=63, min_periods=40).mean(), 0.25 * (typical**2).expanding(40).mean())
    vol = np.sqrt(var).shift().to_numpy()                                   # known the day before
    side = np.array([BY_SYM[s].fee / BY_SYM[s].mult + half_spread(BY_SYM[s]) if s in BY_SYM else np.nan for s in g["sym"]])
    last = p.ffill().to_numpy().reshape(T, S, N)
    return g | {"r": r.to_numpy().reshape(T, S, N), "roll": roll.to_numpy().reshape(T, S, N), "ok": ok.to_numpy().reshape(T, S, N), "last": last,
                "vol": vol, "unit": 0.10 / YEAR**0.5 / vol, "cost": side / last, "trade": np.array([s in traded for s in g["sym"]])}


@lru_cache(maxsize=4)
def _raw_files(end: str, start: str = START) -> dict:
    out = {s: read_file(BY_SYM[s].pst, end, start) for s in FILES if s not in CROSS}
    franc = out["6S"]
    euro = None
    for s, (name, kind) in CROSS.items():
        x = read_file(name, end, start)
        base = franc if kind == 1 else euro                                 # euro in francs x franc; euro / (euro in pounds or in yen)
        both = base.index.intersection(x.index)
        d = pd.DataFrame({"price": base["price"].reindex(both) * x["price"].reindex(both) ** (1 if kind == 1 else -1), "contract": base["contract"].reindex(both) * 1e3 + x["contract"].reindex(both) % 997})
        d = d[d.index.normalize() != "2015-01-15"]                          # the franc moved 20% within the hour: the legs do not fit together
        out[s] = d
        euro = d if s == "6E" else euro
    out = {s: out[s] for s in FILES}
    return out | {k: read_file(f, end, start) for k, f in SIGNALS.items()}


def files(end: str = DEV_END, start: str = START) -> dict:
    lab.guard(end)
    return _finish(grid(_raw_files(end, start)), [s for s in FILES if s not in DEAR["files"]])


# ------------------------------------------------------------------------------------------------ Yahoo
def yahoo_guard(end: str) -> None:
    if pd.Timestamp(end) > pd.Timestamp(YAHOO_END) and os.environ.get("CME_HOLDOUT") != "1":
        raise PermissionError(f"hourly bars after {YAHOO_END} are locked")


def _yahoo_file(ticker: str, end: str) -> Path:
    return CME_DATA / "hourly" / end / f"{ticker.replace('^', '_')}.json"


def download(end: str = YAHOO_END, pause: float = 1.5) -> None:
    yahoo_guard(end)
    if pd.Timestamp.now(tz="America/New_York").tz_localize(None) < pd.Timestamp(end) + pd.Timedelta(hours=18):
        raise ValueError(f"{end} is not over: its last bar is still running, and the file would be kept like that for good")
    stop, first = int(pd.Timestamp(end).timestamp()) + 86400, int(time.time()) - 729 * 86400
    for t in [BY_SYM[s].yahoo for s in YAHOO] + ["^GDAXI", "^FTSE"]:
        f = _yahoo_file(t, end)
        if not f.is_file():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(_get(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(t)}?period1={first}&period2={stop}&interval=60m"))
            time.sleep(pause)


def read_yahoo(ticker: str, end: str, sym: str | None = None) -> pd.DataFrame:
    """price = close of the bar, at the moment the bar ends (UTC). contract = number of last days (LAST) gone by: the next one begins the evening after."""
    yahoo_guard(end)
    x = json.loads(_yahoo_file(ticker, end).read_bytes())["chart"]["result"][0]
    t = pd.to_datetime(x["timestamp"], unit="s")
    d = pd.DataFrame({"price": np.array(x["indicators"]["quote"][0]["close"], float)}, index=t)
    d = d[(t < pd.Timestamp(end) + pd.Timedelta(days=1)) & (t.minute == 0)].dropna()       # an index answers with today's price as well: cut
    d.index += pd.Timedelta(hours=1)
    ny = d.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    d["contract"] = 0.0
    if sym:
        months, reference, n = LAST[sym]
        bd = business_days()
        e = [bd[bd.searchsorted(reference(m)) - n] for m in pd.date_range("2024-06-01", pd.Timestamp(end) + pd.Timedelta(days=62), freq="MS") if m.month in months]
        day = (ny + pd.Timedelta(hours=6)).normalize()
        d["contract"] = np.searchsorted(pd.DatetimeIndex(sorted(e)), day, side="left").astype(float)
    return d[~d.index.duplicated(keep="last")]


def yahoo(end: str = YAHOO_END) -> dict:
    d = {s: read_yahoo(BY_SYM[s].yahoo, end, s) for s in YAHOO}
    d["DAX"], d["FTSE"] = read_yahoo("^GDAXI", end), read_yahoo("^FTSE", end)
    d["BRENT"] = d["CL"]
    return _finish(grid(d), [s for s in YAHOO if s not in DEAR["yahoo"]])


# ------------------------------------------------------------------------------------------------ the simulator
def simulate(wish: np.ndarray, g: dict, bars: int = 1) -> pd.DataFrame:
    """Daily net, gross and cost of one table of wishes (days x slots x markets, units of risk), averaged over the markets that have a volatility, then brought to
    10% a year by what was known two days before. `bars` = moments of the grid between the decision and the trade."""
    cost, bars = lab._stress["cost"], bars + lab._stress["delay"]
    T, S, N = wish.shape
    lab._note(pd.DataFrame(wish.reshape(T, S * N), index=g["days"]))         # for the peek test: a look at the next day would earn only after the date
    w = pd.DataFrame(wish.reshape(T * S, N)).shift(bars)
    ok, unit = g["ok"].reshape(T * S, N), np.repeat(g["unit"], S, axis=0)
    trade = g["trade"] & True
    w = w.ffill().where(ok).ffill().fillna(0.0).to_numpy() * trade          # a wish is filled at the next moment that has a price
    w = np.where(np.isfinite(unit), w, 0.0)                                 # no position before the market's risk is known; then the wish counts as new
    size = w * np.nan_to_num(unit)
    # within a holding the size stays; it is set anew when the wish changes
    frame = pd.DataFrame(w)
    new = (frame != frame.shift()).to_numpy()
    size = pd.DataFrame(np.where(new, size, np.nan)).ffill().fillna(0.0).to_numpy()
    held = np.vstack([np.zeros(N), size[:-1]])
    r, roll = g["r"].reshape(T * S, N), g["roll"].reshape(T * S, N)
    c = np.nan_to_num(g["cost"].reshape(T * S, N))
    gross = held * np.expm1(r)
    paid = cost * c * (np.abs(size - held) + 2 * roll * np.abs(held))
    alive = np.isfinite(g["unit"][:, trade]).sum(1).clip(min=1)
    per = lambda a: a.reshape(T, S, N).sum((1, 2)) / alive
    d = pd.DataFrame({"gross": per(gross), "cost": per(paid)}, index=g["days"])
    d["net"] = d["gross"] - d["cost"]
    begun = d["gross"].ne(0).cumsum() > 0                                    # idle days before the first trade say nothing about the risk
    q = (d["net"] ** 2).where(begun)
    size = np.sqrt(np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(40).mean())).shift(2)
    return d.div(size, axis=0).mul(0.10 / YEAR**0.5).replace([np.inf, -np.inf], np.nan).fillna(0.0)[["net", "gross", "cost"]]


def audit(g: dict) -> pd.DataFrame:
    ok = g["ok"]
    day = pd.DataFrame(g["vol"], index=g["days"], columns=g["sym"])
    middle = np.nanmedian(g["cost"], axis=1)
    return pd.DataFrame({"first": [g["days"][np.flatnonzero(ok[:, :, j].any(1))[0]].date() if ok[:, :, j].any() else None for j in range(len(g["sym"]))],
                         "slots_a_day": ok.sum((0, 1)) / np.maximum(ok.any(1).sum(0), 1), "rolls": g["roll"].sum((0, 1)), "day_vol_%": day.median().to_numpy() * 100,
                         "round_trip_%_of_day_vol": np.nanmedian(200 * middle / g["vol"], axis=0), "largest_move_in_vol": np.nanmax(np.abs(g["r"]) / g["vol"][:, None, :], axis=(0, 1))}, index=g["sym"])


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        for name, g in (("files", files()), ("yahoo", yahoo())):
            print(name, len(g["days"]), "days", g["days"][0].date(), "..", g["days"][-1].date())
            print(audit(g).round(2).to_string())
