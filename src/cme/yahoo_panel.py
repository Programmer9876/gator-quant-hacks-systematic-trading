"""
yahoo_panel.py -- a smaller panel made from Yahoo closes alone, for computers without the contract-level data.

    python -m src.cme.yahoo_panel build [END]            # -> data/cme/yahoo_dev.{txt,bin}, up to DEV_END

32 futures from 2000 on, and six gauges. It is a SUBSTITUTE for cross_dev (43 futures from 1980, VIX futures, true roll yields): results
on it are not results on the real panel, and the two must never be mixed in one table.

Yahoo shows the front month, one contract after the other (see yahoo.py). RULES continues LAST_SHOWN there with the exchanges' last
trading days of more markets. How it was checked, without any strategy: on 2000-2018 the average size of a day's move, by distance from the
rule's day, must be largest on the first day of the new contract. It is, clearly, except for the pound, the euro and the peso, whose gap is small.
  * The change on that day is set to 0; stock indices keep it, corrected by the interest; metals pay the interest day by day.
  * A close more than 12 usual moves away is not believed (no quote that day) unless the next one confirms it.
  * Five grains and the 2-year note begin in April 2002, five currencies in April 2001: until then Yahoo shows them one session late, always or often (see FIRST). Live cattle changes its contract up to a month early from 2003
    to 2005, and stands still for days: false moves of 5 to 14 usual ones are left there, and in feeder cattle (2003-2005), hogs (2001) and rice (2000-2004).
  * Platinum, palladium and oats are left out: weeks of standing quotes and false jumps of 37, 135 and 80 usual moves (seen in the prices, no strategy run).
The roll yield is an ESTIMATE from what was known that day: bill rate for metals, bill rate less a fixed dividend for stocks, Treasury yield less
bill rate for bonds, for all others minus the sum of the gaps of the last twelve months. A gap contains one day's move, so this is noisy.
Costs: the project's fees; half-spread = one full tick (the measured table is part of the missing data), at least half an old, larger tick.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import yahoo as y
from src.cme.data import CME_DATA, DEV_END, OLD_TICK, _guard, on_calendar, save_panel
from src.cme.option_data import daily
from src.cme.universe import BY_SYM

_Q, _E, _SOY = (3, 6, 9, 12), tuple(range(1, 13)), (1, 3, 5, 7, 8, 9, 10, 12)
_WHEAT = (3, 5, 7, 9, 12)


def _third_wednesday(month: pd.Timestamp) -> pd.Timestamp:
    return month + pd.Timedelta(days=(2 - month.weekday()) % 7 + 14)


def _tenth_business_day(month: pd.Timestamp) -> pd.Timestamp:
    bd = y.business_days()
    return bd[bd.searchsorted(month) + 9]


def _feeder(month: pd.Timestamp) -> pd.Timestamp:
    """The exchange's rule for feeder cattle: the last Thursday; in November the Thursday before Thanksgiving; a week earlier when that Thursday or one of
    the four weekdays before it is a holiday (every May with Memorial Day close to the end, some Marches and Aprils with Good Friday)."""
    last = month + pd.offsets.MonthEnd(0)
    day = last - pd.Timedelta(days=(last.weekday() - 3) % 7) if month.month != 11 else month + pd.Timedelta(days=(3 - month.weekday()) % 7 + 14)
    while not pd.bdate_range(end=day, periods=5).isin(y.business_days()).all():
        day -= pd.Timedelta(days=7)
    return day


RULES = y.LAST_SHOWN | {
    "YM": (_Q, y._third_friday, 1), "ZT": (_Q, y._month_end, 1), "6C": (_Q, _third_wednesday, 1),
    **{s: (_Q, _third_wednesday, 2) for s in ("6A", "6B", "6E", "6J", "6S", "6N", "6M")},
    "HO": (_E, y._month_end, 1), "RB": (_E, y._month_end, 1),
    "ZM": (_SOY, y._day(15), 1), "ZL": (_SOY, y._day(15), 1), "KE": (_WHEAT, y._day(15), 1),
    "ZR": ((1, 3, 5, 7, 9, 11), y._day(15), 1), "LE": ((2, 4, 6, 8, 10, 12), y._month_end, 1),
    "HE": ((2, 4, 5, 6, 7, 8, 10, 12), _tenth_business_day, 0), "GF": ((1, 3, 4, 5, 8, 9, 10, 11), _feeder, 0)}
DIVIDEND = {"ES": 0.018, "NQ": 0.007, "YM": 0.023}
YIELD = {"ZT": "^FVX", "ZF": "^FVX", "ZN": "^TNX", "ZB": "^TNX"}
METALS = ("GC", "SI", "HG")
GAUGES = {"_VIX": "^VIX", "_IRX": "^IRX", "_FVX": "^FVX", "_TNX": "^TNX", "_DX": "DX-Y.NYB", "_SPX": "^GSPC"}
START = "2000-06-01"
# Yahoo's older rows of these markets stand under the date of the NEXT session (corn, wheat, soybeans, meal, oil; there is even a close for 2001-09-11, when nobody
# traded) or often so: 2-year notes until August 2000 and again from September 2001 to March 2002; the pound, the Australian dollar and the euro until March
# 2001, when the yen and the franc lack half of their closes as well. Seen against the contract files, Kansas wheat, the 5-year yield and the dollar
# index, whose dates are right. They are not used. Left in: a few late days in the other notes, bonds and the Canadian dollar (until 2002 and 2001).
FIRST = dict.fromkeys(("ZC", "ZW", "ZS", "ZM", "ZL"), "2002-04-16") | {"ZT": "2002-04-01"} | dict.fromkeys(("6A", "6B", "6E", "6J", "6S"), "2001-04-02")


def believed(c: pd.Series, limit: float = 12.0) -> pd.Series:
    """Without closes that jump by more than `limit` usual moves; the next close, if it is nearer to the jump than to the old price, is taken again."""
    x = c.to_numpy()
    move = c.diff().abs().rolling(60, min_periods=20).median().shift(1).to_numpy()
    keep, last, odd = np.ones(len(x), bool), x[0] if len(x) else 0.0, None
    for i in range(1, len(x)):
        if np.isfinite(move[i]) and abs(x[i] - last) > limit * max(move[i], 1e-3 * abs(last)) and not (odd is not None and abs(x[i] - odd) < abs(x[i] - last)):
            keep[i], odd = False, x[i]
        else:
            last, odd = x[i], None
    return c[keep]


def market(sym: str, end: str) -> pd.DataFrame:
    """price, chg, carry, roll of one market on its own days."""
    c = daily(BY_SYM[sym].yahoo).loc[FIRST.get(sym, START):end, "close"]
    c = believed(c[(c > 0) & c.index.isin(y.business_days())])
    if c.empty:
        return pd.DataFrame(columns=["price", "chg", "carry", "ok", "roll"], index=c.index, dtype=float)
    months, reference, n = RULES[sym]
    bd = y.business_days()
    switch = pd.DatetimeIndex([bd[bd.searchsorted(reference(m)) - n] for m in pd.date_range(c.index[0].replace(day=1), pd.Timestamp(end) + pd.offsets.MonthBegin(1), freq="MS")
                               if m.month in months])
    old = np.unique(c.index.searchsorted(switch[(switch >= c.index[0]) & (switch <= c.index[-1])], side="right") - 1)
    price, raw, roll = c.to_numpy(), c.diff().fillna(0.0).to_numpy(copy=True), np.zeros(len(c))
    roll[old] = 1.0
    new = old[old + 1 < len(c)] + 1                                  # first day of a new contract
    bill = daily("^IRX")["close"].reindex(c.index, method="ffill").to_numpy() / 100
    if sym in DIVIDEND:
        carry = (DIVIDEND[sym] - bill) * price
        raw[new] += carry[new - 1] / 4
    elif sym in METALS:
        carry = -bill * price
        raw[1:] += carry[:-1] / 252
    else:
        gap = pd.Series(0.0, index=c.index)
        gap.iloc[new] = raw[new]
        raw[new] = 0.0
        if sym in YIELD:
            carry = (daily(YIELD[sym])["close"].reindex(c.index, method="ffill").to_numpy() / 100 - bill) * price
        else:
            carry = -gap.rolling("365D").sum().to_numpy()
            carry[c.index < c.index[0] + pd.Timedelta(days=365)] = np.nan
    return pd.DataFrame({"price": price, "chg": raw, "carry": carry, "ok": 1.0, "roll": roll}, index=c.index)


def build(end: str = DEV_END) -> dict:
    _guard(end)
    if pd.Timestamp(end) > pd.Timestamp(DEV_END):       # only new strategies use this file
        from src.cme.holdout import new_guard
        new_guard(end)
    syms = [s for s in BY_SYM if s in RULES]
    per = {s: m for s in syms if len(m := market(s, end))}            # a market that begins after `end` has no column
    syms = list(per)
    for g, t in GAUGES.items():
        c = daily(t).loc[START:end, "close"]
        per[g] = pd.DataFrame({"price": c, "chg": c.diff().fillna(0.0), "carry": np.nan, "ok": 1.0, "roll": 0.0})
    n = pd.DataFrame({s: per[s]["ok"] for s in syms}).sum(axis=1)
    begun = pd.DataFrame({s: (n.index >= per[s].index[0]).astype(float) for s in syms}, index=n.index).sum(axis=1)
    dates = n.index[n >= 0.4 * begun]
    names, out = list(per), on_calendar(dates, list(per.values()))
    k = [BY_SYM[s] for s in syms]
    g = len(GAUGES)
    return out | {"dates": dates, "sym": names, "cls": [c.cls for c in k] + ["GAUGE"] * g, "mult": np.array([c.mult for c in k] + [1.0] * g, float),
                  "tick": np.array([c.tick for c in k] + [0.01] * g), "fee": np.array([c.fee for c in k] + [0.0] * g),
                  "hs": np.array([max(c.tick, 0.5 * OLD_TICK.get(c.sym, c.tick)) for c in k] + [1e12] * g)}


def stem(end: str = DEV_END) -> Path:
    return CME_DATA / ("yahoo_dev" if end == DEV_END else f"yahoo_{end}")


def main(argv: list[str]) -> int:
    if argv[:1] != ["build"] or len(argv) > 2:
        print(__doc__)
        return 2
    end = argv[1] if len(argv) == 2 else DEV_END
    p = build(end)
    save_panel(p, stem(end))
    print(f"{stem(end)}: {len(p['dates'])} days, {p['dates'][0].date()} .. {p['dates'][-1].date()}, {len(p['sym'])} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
