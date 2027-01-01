"""
flows_gemini.py -- three published ideas that no other topic holds yet: cash that companies need at the end of the month, less stocks after wild
months, and the fear of the oil market as a sign for stocks.

    python -m src.cme.alpha.flows_gemini             # the list below on the development years -> results/cme/alpha/flows_gemini.csv

Data: the futures of lab.prices(), nothing else.

FIRST LIST (rules, settings and signs written before any result on real prices). The first name of each idea is its MAIN
line: only that one may become a candidate. The others are neighbours and parts; they show whether it hangs on a setting, and they all count.
 A. Cash at the end of the month (Etula, Rinne, Suominen, Vaittinen 2020). Pensions, wages and dividends are paid at the end of the month. Who needs the
    cash that day sells stocks before it, early enough to be settled (three days in the years of the paper), and part of it comes back afterwards.
    T = last session of the month.
  cash_cycle      stock indexes short from T-8 to T-4, long from T-3 to T+3, short from T+4 to T+8, otherwise out.
  cash_early, cash_late     every window one session earlier, later
  cash_before, cash_turn, cash_after     each of the three windows alone. (cash_turn is close to the old rule turn_of_month: known, here for comparison.)
  cash_friday     cash_cycle only around months whose last session is a Friday, where the paper finds the strongest effect
 B. Stocks held against the square of their volatility (Moreira, Muir 2017). After a wild month the risk is higher, the reward hardly.
  variance_1      S&P future worth min(1, c / v), v = variance of the last 22 sessions, set once a month. c = the median of all v so far, where the paper uses
                  a number from the whole sample, which nobody knew.
  variance_15     at most 1.5 instead of 1        variance_half, variance_double     v from 11 or 44 sessions       variance_root     min(1, (c / v)^0.5)
 C. Fear in oil (Fernandez-Perez and others 2023, there with the oil volatility index, which starts in 2007). Here the volatility that oil has really
    shown stands in for it, so that the rule has all years. That swap is ours, not the paper's.
  oil_fear        once a month: long stock indexes if they rose over 21 sessions and the 21-day volatility of oil fell over the same time, short if they fell
                  and it rose, otherwise out.
  oil_fear_half, oil_fear_double     with 10 and 42 sessions       oil_fear_daily     looked at every day       oil_fear_only     without the condition on stocks

RESULT (development years 1990 to 2018, after costs, run once; all 17 count as tried). Nothing passes, CANDIDATES stays empty. Sharpe ratio, t beyond the known sources:
  cash_cycle      0.24 (halves 0.29 and 0.20), t 1.7; -0.07 at double cost, 0.04 a day later. The neighbours have t between 0.7 and 1.8. Only the turn of the
                  month itself earns (cash_turn 0.49, t 1.4), and that was known; selling before and after it earns nothing (0.04, -0.17).
                  Before costs cash_cycle has 0.55 (0.80 and 0.32), t 3.2: what is there is smaller than what trading six times the position a month costs. That hangs on the years before 2005, where the
                  simulator takes three and two times today's costs; with today's costs in all years a second version, written from the text alone, has t 2.5.
  variance_1      0.47 (0.40 and 0.54), t -0.1; 0.45 and 0.47. It is the stock market and nothing more: 0.48 for holding stocks. The neighbours have t from
                  -2.0 (variance_half) to 0.0. The simulator brings every rule to 10% volatility, slowly, which takes back a part of it. That is not
                  the reason: a holding really worth min(1, c / v) of the capital, without that scaling, has 0.47, t 0.2.
  oil_fear        -0.11 (-0.32 and 0.06), t -1.6; -0.17 and -0.10. No neighbour is above zero; looked at daily t is -2.6, so the published sign does not hold here.
                  The swap of the volatility index for the realised one is ours, so this says little about the paper itself.
Look-ahead test, with the last day known on 1999-06-30, 2008-10-01, 2008-10-20, 2011-08-01, 2015-08-20 and 2018-02-01: nothing found; shorter data change nothing. On the last
two dates the junk does not reach the cash rules: they read the calendar and which markets have quotes, no prices.

IN TIME. A decision at the close of day t is traded at the next close and first earns on the session after that. For the calendar the exchange's own holidays
are used: their rules are known for years ahead. Days on which it closed without warning count as sessions.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from dateutil.relativedelta import MO
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay, DateOffset

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

CANDIDATES: dict[str, str] = {}
MAIN = {
    "cash_cycle": "stock indexes short from the eighth to the fourth session before the last one of a month, long from the third before to the third after it, short from the fourth to the eighth after",
    "variance_1": "S&P future worth min(1, c / variance of its last 22 sessions) of the capital, set at the start of every month; c = the median variance so far",
    "oil_fear": "stock indexes with their own last 21 sessions if the 21-day volatility of oil moved the other way in that time, set at the start of every month",
}
STOCKS = ["ES", "NQ", "YM", "RTY", "EMD"]


# ------------------------------------------------------------------------------------------------ the calendar
class Exchange(AbstractHolidayCalendar):
    """Holidays of the New York exchange. A New Year's Day on a Saturday is not made up for."""
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), Holiday("King", month=1, day=1, offset=DateOffset(weekday=MO(3)), start_date="1998-01-01"),
             USPresidentsDay, GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
             Holiday("Independence", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay, Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def month_place(days: pd.DatetimeIndex) -> pd.DataFrame:
    """For a decision on each of these days: the session that earns first, its place in its month (`number` = 1 for the first, `left` = 0 for the last), and
    whether the month's end that it belongs to (its own until the second half has come, the one before otherwise) is a Friday."""
    s = pd.date_range(days[0] - pd.Timedelta(days=60), days[-1] + pd.Timedelta(days=60), freq=CustomBusinessDay(calendar=Exchange()))
    month = pd.Series(s.to_period("M"), s)
    number = month.groupby(month).cumcount() + 1
    left = month.groupby(month).transform("size") - number
    last = pd.Series(s, s).groupby(month).transform("max")
    friday = pd.Series(np.where(left <= 9, last.dt.dayofweek == 4, last.shift(1).where(number == 1).ffill().dt.dayofweek == 4), s)
    at = s.searchsorted(days, side="right") - 1 + 2                       # traded at the next close, earning from the one after
    return pd.DataFrame({"earns": s[at], "number": number.to_numpy()[at], "left": left.to_numpy()[at], "friday": friday.to_numpy()[at]}, days)


def monthly(x: pd.DataFrame | pd.Series):
    """What x says on the first day of a month, until the next one begins."""
    m = x.index.month
    first = np.r_[False, m[1:] != m[:-1]]
    row = np.maximum.accumulate(np.where(first, np.arange(len(x)), 0))
    return x.iloc[row].set_axis(x.index).where(pd.Series(np.cumsum(first) > 0, x.index), axis=0)


# ------------------------------------------------------------------------------------------------ the rules: tables of positions, 10 = one unit of risk, missing = out
def share(p: dict[str, pd.DataFrame], side: pd.Series) -> pd.DataFrame:
    """The same side in all stock indexes that are quoted by then, one unit of risk together."""
    here = p["ok"][STOCKS].cumsum() > 0
    return here.div(here.sum(axis=1).replace(0, np.nan), axis=0).where(here).mul(10 * side, axis=0)


def cash(p: dict[str, pd.DataFrame], parts=("before", "turn", "after"), move: int = 0, friday: bool = False) -> pd.DataFrame:
    """move: all windows so many sessions later. The place of a session is counted from T: -9 .. 0 in the month that ends, 1 .. 9 in the next one
    (the shortest months have 19 sessions)."""
    c = month_place(p["price"].index)
    k = pd.Series(np.where(c["left"] <= 9, -c["left"], c["number"]), c.index) - move
    side = pd.Series(np.nan, c.index)
    for part, a, b, y in (("before", -8, -4, -1.0), ("turn", -3, 3, 1.0), ("after", 4, 8, -1.0)):
        if part in parts:
            side[(k >= a) & (k <= b)] = y
    return share(p, side.where(c["friday"]) if friday else side)


def daily_return(p: dict[str, pd.DataFrame], sym: str) -> pd.Series:
    return (p["chg"][sym] / p["price"][sym].shift().abs()).where(p["ok"][sym] > 0)


def variance(p: dict[str, pd.DataFrame], days: int = 22, most: float = 1.0, power: float = 1.0) -> pd.DataFrame:
    """The engine gives every unit the same risk, so a holding of a fixed worth is written as its own volatility against the usual one."""
    r = daily_return(p, "ES")
    v = (r**2).rolling(days, min_periods=int(0.8 * days)).mean()
    usual = v.expanding(252).median()
    worth = monthly(((usual / v) ** power).clip(upper=most))
    sig = 0.7 * (r**2).ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * (r**2).ewm(span=2520, min_periods=40).mean() ** 0.5       # as in derived.cpp
    return (10 * worth * sig / monthly(usual**0.5)).to_frame("ES")


def oil_fear(p: dict[str, pd.DataFrame], n: int = 21, daily: bool = False, only: bool = False) -> pd.DataFrame:
    few = int(0.8 * n)
    stocks = daily_return(p, "ES").rolling(n, min_periods=few).sum()
    v = daily_return(p, "CL").rolling(n, min_periods=few).std()
    fear = np.sign(v - v.shift(n))
    side = -fear.replace(0, np.nan) if only else np.sign(stocks).where(np.sign(stocks) * fear < 0)
    return share(p, side if daily else monthly(side))


def tables(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        "cash_cycle": cash(p), "cash_early": cash(p, move=-1), "cash_late": cash(p, move=1),
        "cash_before": cash(p, ("before",)), "cash_turn": cash(p, ("turn",)), "cash_after": cash(p, ("after",)), "cash_friday": cash(p, friday=True),
        "variance_1": variance(p), "variance_15": variance(p, most=1.5), "variance_half": variance(p, 11), "variance_double": variance(p, 44), "variance_root": variance(p, power=0.5),
        "oil_fear": oil_fear(p), "oil_fear_half": oil_fear(p, 10), "oil_fear_double": oil_fear(p, 42), "oil_fear_daily": oil_fear(p, daily=True), "oil_fear_only": oil_fear(p, only=True),
    }


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return pd.DataFrame({k: lab.futures(x, end)["net"] for k, x in tables(lab.prices(end)).items()})


if __name__ == "__main__":
    lab.finish("flows_gemini", run(), CANDIDATES)
    sys.exit(0)
