"""
vix.py -- volatility futures: the curve of the VIX and of its European brother, funds of VIX futures, options, and VIX futures as insurance.

    python -m src.cme.alpha.vix            # all variants up to 2018 -> results/cme/alpha/vix.csv, and the verdict
    python -m src.cme.alpha.vix attack     # double cost, one more day of delay, both halves, without the best year, crash days
    python -m src.cme.alpha.vix insurance  # what the rules do for a holder of stocks, of sold puts and of the classic mix

THE IDEA. Whoever buys a VIX future buys insurance against a fall of stocks and pays for it: most of the time the later month is dearer than
the nearer one and slides down to it. The seller earns that slide and loses in a crash. The premium is not always there: when the curve is
upside down the buyer is paid (Simon, Campasano 2014), and when fear rises the premium falls instead of rising (Cheng 2019). So the future can be
too dear or too cheap against the volatility that will come: sell it when dear, buy it when cheap, and take the stock market out with the S&P future.

TWO GROUPS worked on this topic without knowing of each other; both are here, A (rules that trade one signal each, a simulator of their own) and B (ten
questions that vote, the engine's simulator). Both came to the same rule: future minus the VIX that is expected at its settlement (A: prem_prop, B: fair).

MAIN LINE AND NEIGHBOURS. All four candidates are this one idea, no four independent ones.
 fair_rich      THE MAIN LINE. Reason, apart from any result: it trades the premium where it is paid, in the future itself, in the one month whose closes are part
                of the lab's panel (checked there against other sources), and by the engine's simulator that all other topics use.
 p_near_limit   neighbour: the month before, the forecast from the VIX alone, a simulator of its own, and a limit on what one crash may take
 rich_funds     neighbour: the opinion of fair_rich in two funds that hold such futures; other prices, but only from 2011
 straddle_SPY   neighbour: the question fair (the forecast from the VIX alone) in real options on SPY; it also earns or pays what stocks really move

DATA. Three neighbouring contract months a day from the same row of the raw file: near (30 to 60 days to expiry), mid (60 to 90 days, the column VX of the
panel) and far (90 to 120). The very first month is not in the files. VIX from 2007, V2X from 2013, hourly from late 2012. From 2018-10-31 the main file has
only 23:00 rows, a third of the days is missing, and the near month is false on many others (the February future stands at 24.25 from 26 to 28 December 2018, its
true closes were 22.75 to 23.10). From that day on mid and near month are those of the panel, which has them from the newer file; the far month ends there.
Opinions read price and contract from one and the same row; what a position in the mid month earns is the panel's column VX.
TIME. Day t = the last row of the afternoon; the indexes are known at 16:15 New York. A rule decides with them and trades one full session later, so the
quarter of an hour between the close of stocks and that of the VIX, and the earlier end of trading in Europe, cannot be used.
COST. A: half a spread and the fee per contract and side, every monthly roll one half-spread and two fees per leg, twice as much before 2011. B: the
costs of the engine; the funds pay 3 to 5% a year for borrowed shares (twice that under double cost).

A. FIRST LIST (written before any result was seen; expected sign: every rule as it stands earns money, except those marked "control")
 roll_*     Simon, Campasano 2014: short the mid future while it loses more than 0.10 a day by waiting, long while it gains more than 0.10, out at 0.05;
            hedged with the S&P future. half / double = thresholds; slow = five-day average; size = in proportion to the slope; units = slope per risk
 prem_*     Cheng 2019: future minus the VIX that an autoregression expects at expiry. prop = in proportion, short = only short, out when negative
 real       VIX minus the volatility of the last month; roll_prem = roll and premium must agree
 roll_vvix, roll_skew    Park 2015: insurance is dear when VVIX (SKEW) is high: larger short positions then
 roll_9d    no short position while the nine-day VIX is above the VIX; vix3m = switch on VIX against its three-month brother
 cal_*      near against mid, mid against far, equal exposure to the level: short the steep end in contango, the other way when inverted; always = control
 fly        near - 2 mid + far has strayed from its 60-day average: it comes back
 spike      after a rise of more than two deviations in a day: short, hedged, for five days
 late       the funds must buy after a rise and sell after a fall in the last hour: fade the move of the last three hours, next morning to next close
 v2x_*      the same switch, size and calendar in Europe, hedged with Euro Stoxx 50; us = by the American curve; both = the two markets together
 us_eu_*    V2X against VIX: rich = the price ratio has strayed from its yearly average; carry = short the one with the steeper curve
 fund_*     VIXY short against SPY, VIXY against VIXM, SVXY against SPY, all while VIX < VIX3M; decay = short UVXY and SVXY at once
 ins_*      long the mid future: always (control), only while waiting is cheap, only while the curve is inverted, only while the VIX is low

A. SECOND LIST (written after the results of the first; the premium of Cheng was its best rule with trades in all years, t 2.4. Is that real or luck?)
 p_*        prem_prop with one thing changed: ten = the autoregression sees ten years instead of all; level = of the VIX itself, not its logarithm;
            h_half, h_double = expiry half or twice as far; slow = five-day average; cap1, cap4 = largest position 1 or 4 instead of 2 usual ones;
            sign = only the side; pct = premium in per cent of the future; near, far = traded in the other months; bare = without the stock hedge
 p_har      the forecast comes from the VIX and the volatility of the last day, week and month (Corsi 2009; Bekaert, Hoerova 2014) instead of the VIX alone
 p_eu       the American signal traded in Europe;  p_vixy, p_vixm = in the funds, hedged with SPY: other prices, other source
 p_roll     mean of prem_prop and roll_size
 pct_*      the switch with thresholds that fit neighbouring months: in at a slope of 5% a month, out at 2.5%; half and double
 rel        the slope against its own average so far instead of against zero
 ins_prem   insurance that is only bought when it is cheap: long, unhedged, while the premium is negative; ins_prem_big = while it is below its usual size

A. AFTER THE AUDIT: p_near_limit = p_near, but never more than what loses 10% of the capital on a day on which the VIX future doubles and stocks fall by 5%. Without
the limit the rule was short up to two thirds of the capital in calm years, and the files hold no price for the evening of 5 February 2018, when the
future did double. It is the only variant that may go into the book: a rebuild with separate code confirmed the 30 to 60-day contract, not the later one.

B. FIRST LIST, written before any of these was tested. + means: we expect it to earn money.
 the ten questions, each alone on the mid future, hedged with the S&P (positive signal = buy volatility):
  carry      + slope between near and mid, against the volatility of the future: a long position earns or pays it by waiting
  basis      + distance to the index itself, per day to settlement (Simon, Campasano 2014)
  premium    + index minus a forecast of the volatility that will come (Corsi 2009): dear insurance is sold (Bollerslev et al. 2009)
  fair       + future minus the expected index on settlement day, from its slow return to the mean since 1990 (Cheng 2019)
  ratio      + index against its three-month brother, the practitioners' switch
  forward    + future against the forward volatility between one and three months, against its usual gap (Van Tassel 2020)
  vvix       + price of options on the VIX, dearer than the VIX itself explains: insurance is overpaid (Park 2015)
  skew       + the Cboe SKEW index high for the year: crash insurance is overpaid. The weakest reason of the ten
  trend      + the future goes on rising or falling for some weeks: the premium is slow (Cheng 2019)
  nine       + nine-day against thirty-day index: fear of the next days (data from 2011)
 the vote and how to trade it:
  vote           + equal weights of the ten, mid future, hedged with the S&P
  vote_open      + the same without a hedge. Expected to be worse: it contains the stock market
  vote_near      + the same in the near future, which slides faster
  vote_slow      - the vote as an average of ten days: too late for crashes
 one month against another:
  months_always  + near sold, mid bought, the same risk after their past co-movement: the near month slides faster
  months_vote    + the same spread, sized by the vote
  months_carry   + the same spread, sized by the difference of the two slides
  months_far     + mid sold, far bought, sized by the vote
  months_fly     + the middle month against both neighbours, back to its usual place within the year
 a second market, futures on the VSTOXX (data from 2013), hedged with the S&P:
  europe_carry   + the slope rule on European data only: a check of the first question on a market that did not suggest it
  europe_vote    + the American vote, traded in Europe
  europe_against + sell the volatility whose curve is steeper, buy the other one
  europe_value   + the ratio of the two futures returns to its 60-day average
 funds that hold these futures, prices at 16:00 (from 2011), hedged with the S&P fund:
  fund_vote      + the vote with VIXY: the same premium, checked with other prices
  fund_months    + VIXY against VIXM (the fourth to seventh month), sized by the vote
  fund_decay_lever  + sell the doubled and the inverse fund together: both must buy high and sell low every day (fund_decay, with the lever of each read from its past)
 forced and hurried trading:
  last_hour      + funds with a lever must buy volatility before the close when it has risen: go with a big day from 15:00 to 17:00 New York
  overnight      - sell at the close, buy back in the morning: the premium is earned at night (Muravyev, Ni 2020), two trades a day eat it
  overreaction   + the future rose more in a week than the fall of stocks explains: it comes back
  fast_switch    + the slope rule on hourly quotes, traded an hour later instead of a day later (from 2012, no hedge)
 insurance for other books (long volatility only when the vote says so):
  stocks_vote    + S&P future plus the vote at the same risk (Campasano 2021)
  stocks_insured + S&P future plus a long VIX future while the vote is positive
  puts_insured   + the Cboe put-selling index plus the same insurance
  mix_vote       + the classic trend and carry mixes plus a quarter of risk in the vote
 events:
  fed_day        + short volatility, hedged, over the day of a scheduled Federal Reserve decision: doubt is resolved
  after_spike    + short volatility for a month once a spike of the VIX has turned
  other_fears    + VIX against the volatility indexes of bonds, oil and gold: the dearest fear is sold

B. SECOND LIST, written after the results of the first. What they said: the slope (carry, basis, ratio) earned well until 2012 and nothing since, in
America and in Europe; the distance to the expected index (fair) told the next days in both halves; every trade between two months costs more than
it earns; the hourly switch beats the daily one on two crash days only; on 5 February 2018 the future rose by some fifteen usual days,
because a calm year is a bad measure of its risk.
  kinds          + the ten questions are four kinds of information (slope, value, options on options, trend): equal weights per kind, not per question
  agree          + a position only when slope and value point the same way, as far as the weaker of the two
  vote_floor     + the vote, but the risk of the future is never taken for less than its usual share of the price so far
  fair_floor     + the same for the question fair
  fair_near      + the question fair for the near month, traded there
  fair_rich      + the expected index from the index, its monthly average and the forecast volatility, not from the index alone
  excess         + the slope that is left after the return to the mean: when the index is low, a steep curve is no premium. Futures prices only
  fast_excess    + the same on hourly quotes, traded an hour later (from 2012, no hedge)
  europe_excess  + the same in Europe, with the American speed of return
  exact          + forward, but over exactly the thirty days after the settlement, from VIX, VIX3M and VIX6M
  plain          + fair without a futures price in the question: expected index against the forward volatility between one and three months
  split          + the vote: sell the mid month, buy the near one, which jumps most
  learned        - weights of the ten questions learned from their own past: too few years for that
  fair_fund      + fair with the fund VIXM (fourth to seventh month) and the S&P fund, prices at 16:00 (from 2011)
  plain_fund     + plain with the same two funds: nothing comes from the futures files
  straddle_SPY, straddle_QQQ, straddle_IWM  + fair in real options of three funds: three-month straddles hedged with the fund every day, bought while
                   fair is above 0.5, sold while it is below -0.5
  stocks_fair    + S&P future plus a long VIX future while fair is positive: insurance bought when it is cheap, not when it already pays
  puts_fair      + the put-selling index plus the same insurance
  short_puts     + the short side of the vote, its crash risk taken out by bought S&P puts instead of sold S&P futures

B. THIRD LIST, written after the second. No new ideas, only checks of its best rule (fair_rich) and one book. None of them may replace it.
  rich_step25, rich_step100       the index expected in 25 or 100 weekdays instead of 50
  rich_month11, rich_month44      the average of 11 or 44 days instead of 22
  rich_ahead10, rich_ahead42      the volatility forecast for 10 or 42 days instead of 21
  rich_no_month, rich_no_coming   without the average, without the volatility forecast
  rich_ten_years                  fitted on the last ten years instead of everything since 1990
  rich_cap1, rich_cap4            the largest position half or double
  rich_hedge30, rich_hedge120     the memory of the hedge half or double
  rich_open                       no hedge
  rich_near                       the near month: the index expected in 29 weekdays, the usual time to its settlement
  rich_VIXM, rich_VIXY            the same position in a fund and the S&P fund, prices at 16:00
  rich_funds                      half of it in each of the two funds, added after both were seen, so that nobody has to pick the better one
  rich_SPY, rich_QQQ, rich_IWM    three-month straddles hedged with the fund, as above
  rich_book                       half of the risk in the mid future, half in the three straddles: one idea, two places where insurance is traded

RESULTS to 2018-12-31, January 2027, after the audit: net Sharpe ratio, first and second half of the life, t-value of what the known does not
explain, chance of luck with all 269 tried, Sharpe ratio with double cost and with one more day of delay. Before = the same numbers of a week earlier.
                 before                     now                                 luck    cost x2  a day later
 fair_rich       1.45  2.05  0.90  t 4.69   1.46  2.05  0.93  t 4.72            0.005   1.24     1.41
 p_near_limit    0.75  1.20  0.62  t 2.88   0.70  1.23  0.56  t 2.73            0.335   0.50     0.65
 rich_funds      1.14  1.49  0.77  t 2.93   1.16  1.49  0.80  t 2.97            0.159   0.65     1.07
 straddle_SPY    1.09  1.69  0.66  t 3.71   1.18  1.66  0.72  t 4.00            0.036   0.68     0.97
Without its best year every one keeps a t-value above 2.5, without its best two years fair_rich (3.1) and straddle_SPY (3.0) do, p_near_limit (2.4) and rich_funds
(1.9) do not. p_near_limit earns 22% of the capital on 2018-02-05, when it was long, a third of all it ever made: without that day its second half has a Sharpe
ratio of 0.38, without its ten best days its whole life 0.38 (t 1.4). The second half is weaker everywhere.
REBUILT by the auditor from the text alone with separate code, to October 2018: fair_rich 1.34 (correlation of the days 0.85), p_near_limit 0.61 (0.92), rich_funds 1.49
(0.91); straddle_SPY to the end of 2018 1.11 (0.93), with an opinion of its own 1.03 (0.91).
WHAT A CRASH WOULD COST. fair_rich has no limit: in calm or nervous but quiet times it was short up to 110% of the capital in VIX futures (2016-06-13, a day that
cost 9.4%). If the mid month rises by half while stocks fall by 4%, the worst day of the past to be caught on costs 41% of the capital and one day in twenty 28% or
more; if it doubles and stocks fall by 5%, 93% and 61%. rich_funds: 75% and 48% if VIXY doubles and VIXM rises by 60%. On 2018-02-05 the rule was long
by chance of the week, not by design. Only p_near_limit has a limit (10%).
WHO COULD TRADE IT. fair_rich in whole contracts: Sharpe ratio 1.30 with 100,000 dollars (one or two contracts, often without a fitting hedge), 1.41 with 250,000, 1.46
with 5 million (69 contracts on average). rich_funds needs borrowed shares of VIXM for up to 85% of the capital; with 8% a year for them instead of 4% its Sharpe ratio
is 0.78, with 10% 0.59.
WHAT CHANGED THEM
 - Settlement: group A counted to the third Wednesday of the month. The VIX future ends on the Wednesday 30 days before the third Friday of the next month: a week
   later in 11 of the 144 months, a week earlier in 3 (February 2018 was one). Both groups count with the true day now: p_near_limit 0.753 -> 0.724,
   p_near 1.060 -> 1.026, the other rules of group A by less.
 - VX in November and December 2018: the opinions first read the lone 23:00 rows of the main file as closes of their own day. The audit took them out again: for the near
   month they were wrong by up to 1.5 points, and 15 of 43 days were missing. All rules of the VIX future now read the same closes as the panel. Sums of these two months
   with the false and the true rows: fair_rich 0.5 and 2.2% of the capital, p_near_limit 1.2 and -1.2%, rich_funds 1.6 and 3.4%, straddle_SPY -4.8 and -1.2%.
   Before November 2018 not one day changed.
 - Size of a profit series: lab.target_volatility never takes the risk for smaller than that of the whole life so far. That is stricter than group B's own function
   (half of it), which it replaces: straddle_SPY + 0.04, rich_SPY and rich_QQQ + 0.09, rich_book + 0.24, puts_insured + 0.12,
   puts_fair and fast_excess + 0.09, fast_switch - 0.06.
 - Option chains without the frozen strikes of QQQ in early 2014: straddle_QQQ + 0.20, rich_QQQ + 0.13. SPY and IWM do not change by the chains.
 - Near and far month of group B now come from the same rows as in group A (gaps filled from the file of the small future, one test for bad quotes): months_far -0.57 -> -1.07,
   months_fly -1.70 -> -2.05, months_carry -0.93 -> -0.83. All of them lose as before.
 - The dials of stressed() did not reach the futures and the trades within the day of group B, so its double cost was the normal one. They do now.
 - Double cost left the price of borrowed shares as it was; now it doubles, too: rich_funds 1.00 -> 0.65.
LOOKING AHEAD. lab.peek with junk after 2007-10-17, 2008-10-03, 2011-08-04, 2012-02-10, 2015-08-20, 2016-06-10, 2018-02-02, 2018-11-15 and 2018-12-19: no column and no
position up to these days changes. The positions of both simulators are compared, too; before, peek saw none of them. lab.shorter: no column changes when the data end
in 2016. Not reached by the junk: the yardstick inside puts_insured, puts_fair and mix_vote, contract months and days of rolls, the list of Federal Reserve days; and
the hourly rules and those of the far month in late 2018, because their rows end on 2018-10-30. The audit repeated five of these days and lab.shorter after its repairs: nothing changes.
"""
from __future__ import annotations

import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.cross_data import VX as VIX, _on
from src.cme.data import DEV_END, HOLDOUT_END, SWITCH, add_carry, clean_market, daily_rows, half_spread, load_panel, newer_file, read_raw, save_panel
from src.cme.universe import Contract

SMALL = Contract("VXM", "VIX_mini", "CFE", "VOL", 100, 0.05, 0.25, "small VIX future", since="2007-01-01")    # same prices
V2X = Contract("FVS", "V2X", "EUREX", "VOL", 100, 0.05, 2.0, "VSTOXX future", since="2013-01-01")               # euros are counted as dollars
SX5E = Contract("FESX", "EUROSTX", "EUREX", "EQUITY", 10, 1.0, 2.0, "Euro Stoxx 50 future", since="2012-01-01")
HALF = {"VX": 0.025, "FVS": 0.026, "FESX": 0.5}                    # half a spread in points
MONTHS = {"near": "CARRY", "mid": "PRICE", "far": "FORWARD"}       # columns of the raw file
LEGS, YEAR = tuple(MONTHS), lab.YEAR
CANDIDATES: dict[str, str] = {
    "fair_rich": "main line: VIX future with 50 to 90 days to settlement, bought when it stands below the VIX expected for that day, sold when above: position = the gap per day "
                 "to settlement in units of a year's risk, at most 2; expected VIX = fitted since 1990 on the VIX, its 22-day average and the forecast volatility of the S&P; "
                 "the S&P future takes the common moves out",
    "p_near_limit": "VIX future 30 to 60 days from expiry against the VIX that an autoregression (all days since 1990) expects at its expiry: short in proportion when it is dearer, "
                    "long when it is cheaper, at most twice the usual size, hedged with the S&P future, and never more than what loses 10% of the capital on a day like 5 February 2018",
    "rich_funds": "the position of fair_rich with half of the risk in VIXY and half in VIXM, the common moves taken out with SPY",
    "straddle_SPY": "three-month at-the-money straddles on SPY, hedged with the fund every day: bought when the same gap, with the VIX alone in the fit, is above 0.5 and "
                    "held while it is positive; sold when it is below -0.5 and held while it is negative",
}
TRIED = 269             # every rule whose result was ever seen. A: its 59 columns. B: 210 = its 80 columns and 130 checks beside them (parts and random halves of
                        # the vote, other settings of the straddles, trades on one weekday only, averaged opinions ...)

KINDS = {"slope": ["carry", "basis", "ratio", "nine"], "value": ["premium", "fair", "forward"], "options": ["vvix", "skew"], "trend": ["trend"]}
NEIGHBOURS = {"rich_step25": {"step": 25}, "rich_step100": {"step": 100}, "rich_month11": {"month": 11}, "rich_month44": {"month": 44},
              "rich_ahead10": {"ahead": 10}, "rich_ahead42": {"ahead": 42}, "rich_no_month": {"drop": ("month",)}, "rich_no_coming": {"drop": ("coming",)},
              "rich_ten_years": {"window": 2520}, "rich_cap1": {"cap": 1.0}, "rich_cap4": {"cap": 4.0}}
QUESTIONS = ["carry", "basis", "premium", "fair", "ratio", "forward", "vvix", "skew", "trend", "nine"]
CAP = 2.0                                                                            # no opinion counts more than two usual positions

# Days on which the Federal Reserve announces the result of a scheduled meeting, as published before each year began. The meeting of
# 2020-03-18 is left out: it was cancelled three days before.
FED = """20070131 20070321 20070509 20070628 20070807 20070918 20071031 20071211 20080130 20080318 20080430 20080625 20080805 20080916 20081029 20081216
20090128 20090318 20090429 20090624 20090812 20090923 20091104 20091216 20100127 20100316 20100428 20100623 20100810 20100921 20101103 20101214
20110126 20110315 20110427 20110622 20110809 20110921 20111102 20111213 20120125 20120313 20120425 20120620 20120801 20120913 20121024 20121212
20130130 20130320 20130501 20130619 20130731 20130918 20131030 20131218 20140129 20140319 20140430 20140618 20140730 20140917 20141029 20141217
20150128 20150318 20150429 20150617 20150729 20150917 20151028 20151216 20160127 20160316 20160427 20160615 20160727 20160921 20161102 20161214
20170201 20170315 20170503 20170614 20170726 20170920 20171101 20171213 20180131 20180321 20180502 20180613 20180801 20180926 20181108 20181219
20190130 20190320 20190501 20190619 20190731 20190918 20191030 20191211 20200129 20200429 20200610 20200729 20200916 20201105 20201216
20210127 20210317 20210428 20210616 20210728 20210922 20211103 20211215 20220126 20220316 20220504 20220615 20220727 20220921 20221102 20221214
20230201 20230322 20230503 20230614 20230726 20230920 20231101 20231213 20240131 20240320 20240501 20240612 20240731 20240918 20241107 20241218
20250129 20250319 20250507 20250618 20250730 20250917 20251029 20251210 20260128 20260318 20260429 20260617 20260729 20260916 20261028 20261209"""


# ------------------------------------------------------------------------------------------------ data
def era(days: pd.DatetimeIndex) -> np.ndarray:
    """Costs count twice before 2011, when volatility futures were often quoted two ticks wide (the simulator of the main panel charges once)."""
    return np.where(days.year < 2011, 2.0, 1.0)


@lru_cache(maxsize=8)
def rows(c: Contract, end: str) -> pd.DataFrame:
    """One row a day with all three months. Neighbours that the file of the large VIX future lacks come from the same moment in the file of the small one. A
    neighbour that leaps alone (three times as far as the mid contract and two points more) is a bad quote, as on 2014-07-04. After SWITCH the VIX
    future comes from the panel, after HOLDOUT_END the European one from the newer file. (Kept in memory: do not change the table.)"""
    def daily(m, last):
        m = m[m.index < pd.Timestamp(last) + pd.Timedelta(days=1)]
        # daily_rows drops the 23:00 row while such rows have lately looked like yesterday's. From 2018-10-31 the files have nothing else: a day without any
        # row before 23:00 takes it. Good enough for Europe, which no candidate trades; for the VIX see from_panel().
        x, day = daily_rows(m), m.index.normalize()
        alone = m[(m.index.hour == 23) & ~day.isin(day[m.index.hour < 23]) & (day.dayofweek < 5)]
        alone = alone.set_axis(alone.index.normalize())
        return pd.concat([x, alone[~alone.index.isin(x.index)]]).sort_index()

    def read(k):
        x = daily(read_raw(k), min(end, HOLDOUT_END))
        if end > HOLDOUT_END and (path := newer_file(k)) is not None:
            new = daily(read_raw(k, path), end)
            x = pd.concat([x, new[new.index > x.index[-1]]])
        return x
    x = read(c)
    if c is VIX:
        x = x[x.index <= SWITCH["VX"]]
        y = read(SMALL).reindex(x.index)
        same = (y["PRICE_CONTRACT"] == x["PRICE_CONTRACT"]) & (y["PRICE"] == x["PRICE"])
        for k in ("CARRY", "FORWARD"):
            gap = x[k].isna() & same
            x[k], x[k + "_CONTRACT"] = x[k].where(~gap, y[k]), x[k + "_CONTRACT"].where(~gap, y[k + "_CONTRACT"])
    for k in ("CARRY", "FORWARD"):
        steady = (x[k + "_CONTRACT"] == x[k + "_CONTRACT"].shift()) & (x["PRICE_CONTRACT"] == x["PRICE_CONTRACT"].shift())
        x[k] = x[k].where(~(steady & (x[k].diff().abs() > 3 * x["PRICE"].diff().abs() + 2)))
    return pd.concat([x, from_panel(end, x.index[-1], x["PRICE_CONTRACT"].iloc[-1])]) if c is VIX and end > SWITCH["VX"] else x


def later(contract: float) -> float:
    """The contract of the month after it: 20181200 -> 20190100."""
    y, m = divmod(int(contract) // 100, 100)
    return float((y + m // 12) * 10000 + (m % 12 + 1) * 100)


def from_panel(end: str, after: pd.Timestamp, contract: float) -> pd.DataFrame:
    """Mid and near month of the VIX future after the day from which the panel takes them from the newer file: the position earns these prices, so the opinion
    must read them, too. Near = price + carry / 12 (carry is the difference of the two in points a year); every roll of the panel, made at the end of its day, is one
    month more. Both give back the main file on all days before. The far month is not in the panel: its rules are out of the market from then on."""
    p = load_panel(lab._stem(end))
    j, out = p["sym"].index("VX"), []
    for t in range(p["dates"].searchsorted(after), len(p["dates"])):
        if p["dates"][t] > after and p["ok"][t, j] == 1:
            before = contract - (8900 if contract // 100 % 100 == 1 else 100)
            out.append((p["dates"][t], p["price"][t, j] + p["carry"][t, j] / 12, before, p["price"][t, j], contract))
        contract = later(contract) if p["roll"][t, j] == 1 else contract
    x = pd.DataFrame(out, columns=["day", "CARRY", "CARRY_CONTRACT", "PRICE", "PRICE_CONTRACT"]).set_index("day")
    return x.assign(FORWARD=np.nan, FORWARD_CONTRACT=np.nan, src="panel").rename_axis(None)


def curve(x: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """price, chg, roll and contract of the three legs on the given days. chg = today's minus yesterday's price of the SAME contract, whichever column
    shows it today; without a quote of it the move is booked on the day of its next quote."""
    x = x[x.index.isin(days)]
    px = lab._spoil(pd.DataFrame({k: x[v] for k, v in MONTHS.items()}))
    con = pd.DataFrame({k: x[v + "_CONTRACT"] for k, v in MONTHS.items()}).where(px.notna())
    out = {k: pd.DataFrame(np.nan if k in ("price", "contract") else 0.0, index=days, columns=LEGS) for k in ("price", "chg", "roll", "contract")}
    held, last = dict.fromkeys(LEGS, np.nan), dict.fromkeys(LEGS, np.nan)
    for d, p, c in zip(x.index, px.to_numpy(float), con.to_numpy(float)):
        quote = {a: b for a, b in zip(c, p) if a == a}
        for leg, a, b in zip(LEGS, c, p):
            if held[leg] in quote:
                out["chg"].at[d, leg] = quote[held[leg]] - last[leg]
                last[leg] = quote[held[leg]]
            if a == a:
                if a != held[leg]:
                    out["roll"].at[d, leg] = float(held[leg] == held[leg])
                    held[leg], last[leg] = a, b
                out["price"].at[d, leg], out["contract"].at[d, leg] = b, a
    return out


def load(end: str) -> dict:
    """Everything the rules look at, on the days of the main panel: tables of the legs (price, chg, roll, side = cost of one side) and gauges."""
    lab.guard(end)
    q = lab.prices(end)
    p = load_panel(lab._stem(end))
    days = q["chg"].loc["2007-01-01":].index
    legs: dict[str, pd.DataFrame] = {}

    def leg(name, price, chg, roll, ok, side, fee):
        legs[name] = pd.DataFrame({"price": price, "chg": chg, "roll": roll, "ok": ok, "side": side, "fee": fee})
    for c, tag in ((VIX, "vx"), (V2X, "eu")):
        t = curve(rows(c, end), days)
        for k in LEGS:
            leg(f"{tag}_{k}", t["price"][k].ffill(limit=5), t["chg"][k], t["roll"][k], t["price"][k].notna(), HALF[c.sym], c.fee / c.mult)
            legs[f"{tag}_{k}"]["contract"] = t["contract"][k].ffill(limit=5)
    j = p["sym"].index("ES")
    leg("es", *(q[k]["ES"].loc[days] for k in ("price", "chg", "roll", "ok")), p["hs"][j], p["fee"][j] / p["mult"][j])
    x = clean_market(SX5E, end)
    x = lab._spoil(x[["price", "chg"]]).join(x["roll"])
    x = x[x.index.isin(days)].reindex(days)
    leg("sx", x["price"].ffill(), x["chg"].fillna(0.0), x["roll"].fillna(0.0), x["price"].notna(), HALF["FESX"], SX5E.fee / SX5E.mult)
    g = {k: lab.yahoo(t, end)["close"] for k, t in (("vix", "^VIX"), ("vix3m", "^VIX3M"), ("vix9d", "^VIX9D"), ("vvix", "^VVIX"), ("skew", "^SKEW"))}
    return {"end": end, "days": days, "legs": legs, "vix_all": g["vix"], "spx_all": lab.yahoo("^GSPC", end)["close"], **{k: v.reindex(days).ffill(limit=5) for k, v in g.items()}}


# ------------------------------------------------------------------------------------------------ the curve of the futures
def settlement(contract: int) -> pd.Timestamp:
    """The Wednesday 30 days before the third Friday of the next month (contract 20180300 = March 2018). A holiday can move it by a day: ignored."""
    y, m = divmod(int(contract) // 100, 100)
    first = pd.Timestamp(y + (m == 12), m % 12 + 1, 1)
    return first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14 - 30)


def to_expiry(c: pd.Series) -> pd.Series:
    """Weekdays from each day to the settlement of its contract (yyyymm00): a rule of the calendar, never below 0."""
    last = {k: settlement(k) for k in c.dropna().unique()}
    return pd.Series([max(np.busday_count(d.date(), last[k].date()), 0) if k == k else np.nan for d, k in c.items()], index=c.index, dtype=float)


def one_month(x: pd.DataFrame, k: str) -> pd.DataFrame:
    """Price, daily change and roll flag of one of the three months. The contract changes when the file changes it; the change of that night is the
    one of the new contract if yesterday's row knew it, else the one of the old contract, which is then rolled a day later."""
    x = x[x[k].notna()]
    price, con = x[k].to_numpy(float), x[k + "_CONTRACT"].to_numpy(float)

    def find(t: int, c: float) -> float:
        return next((x[q].iloc[t] for q in MONTHS.values() if x[q + "_CONTRACT"].iloc[t] == c and x[q].iloc[t] == x[q].iloc[t]), np.nan)
    chg, roll = np.r_[0.0, np.diff(price)], np.zeros(len(x))
    for t in np.flatnonzero(con[1:] != con[:-1]) + 1:
        new, old = price[t] - find(t - 1, con[t]), find(t, con[t - 1]) - price[t - 1]
        chg[t] = new if new == new else old if old == old else 0.0
        roll[t - 1 if new == new or old != old else t] = 1.0
    return pd.DataFrame({"price": price, "chg": chg, "carry": np.nan, "roll": roll}, index=x.index)


def more_months(vx: pd.DataFrame, v2: pd.DataFrame) -> dict[str, tuple[Contract, pd.DataFrame]]:
    """The five markets that the lab's panel does not have: near and far VIX future, three months of the VSTOXX future."""
    return {"VXN": (VIX, one_month(vx, "CARRY")), "VXF": (VIX, one_month(vx, "FORWARD")),
            "V2N": (V2X, one_month(v2, "CARRY")), "V2X": (V2X, one_month(v2, "PRICE")), "V2F": (V2X, one_month(v2, "FORWARD"))}


def panel(end: str, stem: Path) -> Path:
    """The lab's panel with these five as well, for the simulator."""
    p, more = load_panel(lab._stem(end)), more_months(rows(VIX, end), rows(V2X, end))
    x = _on(p["dates"], [q for _, q in more.values()])
    for k in ("price", "chg", "carry", "ok", "roll"):
        p[k] = np.column_stack([p[k], x[k]])
    p["sym"] += list(more)
    p["cls"] += ["VOL"] * len(more)
    for k in ("mult", "tick", "fee"):
        p[k] = np.r_[p[k], [float(getattr(c, k)) for c, _ in more.values()]]
    p["hs"] = np.r_[p["hs"], [half_spread(c) for c, _ in more.values()]]
    save_panel(p, stem)
    return stem


def tables(end: str) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The same markets for the signals (junk after the date in a peek test): price, chg, ok, carry; and the raw rows of VX and V2X."""
    p, raw = lab.prices(end), {}
    for name, c in (("VX", VIX), ("V2X", V2X)):
        raw[name] = rows(c, end).copy()
        raw[name][list(MONTHS.values())] = lab._spoil(raw[name][list(MONTHS.values())])
    more = more_months(raw["VX"], raw["V2X"])
    mid = one_month(raw["VX"], "PRICE").assign(carry=add_carry(raw["VX"])["carry"])
    x = _on(p["chg"].index, [mid, *(q for _, q in more.values())])
    out = {k: pd.concat([p[k], pd.DataFrame(x[k][:, 1:], index=p[k].index, columns=list(more))], axis=1) for k in ("price", "chg", "ok", "carry")}
    for k in ("price", "carry"):                       # an opinion on the mid month needs the price of the contract whose settlement is counted
        out[k]["VX"] = x[k][:, 0]
    return out, raw


# ------------------------------------------------------------------------------------------------ the back-test
def crash(x: np.ndarray, px: np.ndarray, jump: float = 1.0, fall: float = 0.05) -> np.ndarray:
    """What a day like 5 February 2018, or a worse one, would take from the positions x (first column: volatility future, second: stock future) as a share
    of the capital: the volatility future doubles and stocks fall by 5%."""
    v = x * px
    return -v[:, 0] * jump + np.maximum(0.0, v[:, 1] * fall if x.shape[1] > 1 else 0.0)


def trade(want: dict[str, pd.Series], w: dict, zone: float = 0.10, limit: float | None = None) -> pd.Series:
    """Daily net return at 10% volatility. want = contracts (times their multiplier) of every leg, decided at the close of the day, any common scale.
    Traded `1 + delay` closes later if there is a quote. The scale is known at the decision: the larger of the last quarter's volatility and
    that of the whole life. A change smaller than `zone` of the usual position is not traded. limit = the largest loss allowed on a day as in crash()."""
    lag, dear = 1 + lab._stress["delay"], lab._stress["cost"]
    days, names = w["days"], list(want)
    get = lambda k: np.column_stack([w["legs"][n][k].to_numpy(float) for n in names])      # noqa: E731
    chg, roll, ok, side, fee = (get(k) for k in ("chg", "roll", "ok", "side", "fee"))
    x = np.column_stack([want[n].reindex(days).fillna(0.0).to_numpy(float) for n in names])
    raw = pd.Series((pd.DataFrame(x).shift(lag + 1).fillna(0.0).to_numpy() * chg).sum(1), index=days)
    began = np.flatnonzero(raw.to_numpy() != 0)
    if not len(began):
        return raw
    lab._note(pd.DataFrame(x, index=days, columns=names))
    q = raw.iloc[began[0]:] ** 2
    var = np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(min_periods=40).mean())
    scale = (0.10 / YEAR**0.5 / var**0.5).reindex(days).fillna(0.0).to_numpy()
    x = x * scale[:, None]
    if limit is not None:
        bad = crash(x, np.nan_to_num(get("price")))
        x = x * np.where(bad > limit, limit / np.where(bad > 0, bad, 1.0), 1.0)[:, None]
    usual = pd.DataFrame(np.abs(x)).replace(0.0, np.nan).ewm(span=126, ignore_na=True).mean().ffill().fillna(0.0).to_numpy()
    rate = era(days) * dear
    held, out = np.zeros(len(names)), np.zeros(len(days))
    for t in range(len(days)):
        paid = (np.abs(held) * roll[t] * (side[t] + 2 * fee[t])).sum()
        gain = (held * chg[t]).sum()
        if t >= lag:
            to = x[t - lag]
            go = (ok[t] == 1) & ((np.abs(to - held) > zone * usual[t - lag]) | ((to == 0) & (held != 0)))
            paid += (np.abs(to - held) * go * (side[t] + fee[t])).sum()
            held = np.where(go, to, held)
        out[t] = gain - paid * rate[t]
    return pd.Series(out, index=days)


def risk(leg: pd.DataFrame) -> pd.Series:
    """Points a day the leg usually moves: volatility in per cent of the last quarter (at least half of its lifelong one) times today's price."""
    r = (leg["chg"] / leg["price"].shift()) ** 2
    r = r.where(leg["ok"].astype(bool))
    v = np.maximum(r.ewm(span=63, min_periods=20).mean(), 0.25 * r.expanding(min_periods=20).mean())
    return v**0.5 * leg["price"]


def beta(a: pd.DataFrame, b: pd.DataFrame, halflife: int = 60) -> pd.Series:
    """Points leg a moves for one point of leg b (no constant), from past days."""
    kw = dict(halflife=halflife, min_periods=40)
    return (a["chg"] * b["chg"]).ewm(**kw).mean() / (b["chg"] ** 2).ewm(**kw).mean()


def outright(s: pd.Series, w: dict, leg: str = "vx_mid", hedge: str | None = "es") -> dict[str, pd.Series]:
    """s units of risk in one future, and the stock future that takes out its usual co-movement."""
    n = s / risk(w["legs"][leg])
    return {leg: n} | ({hedge: -n * beta(w["legs"][leg], w["legs"][hedge])} if hedge else {})


def calendar(s: pd.Series, w: dict, a: str, b: str) -> dict[str, pd.Series]:
    """s units of leg a against as much of leg b as moves alike."""
    n = s / risk(w["legs"][a])
    return {a: n, b: -n * beta(w["legs"][a], w["legs"][b])}


# ------------------------------------------------------------------------------------------------ signals, known at the close of their day
def waiting(w: dict, tag: str = "vx", a: str = "near", b: str = "mid") -> pd.Series:
    """What a long position in leg b gains per day if the curve stays as it is, in points."""
    return (w["legs"][f"{tag}_{a}"]["price"] - w["legs"][f"{tag}_{b}"]["price"]) / 21


def slope(w: dict, tag: str = "vx", a: str = "near", b: str = "mid") -> pd.Series:
    return w["legs"][f"{tag}_{a}"]["price"] / w["legs"][f"{tag}_{b}"]["price"] - 1


def switch(r: pd.Series, enter: float = 0.10, leave: float = 0.05) -> pd.Series:
    y, pos = np.full(len(r), np.nan), 0.0
    for t, v in enumerate(r.to_numpy()):
        if v != v:
            pos = 0.0
            continue
        if pos * v < leave:
            pos = 0.0
        if abs(v) > enter:
            pos = float(np.sign(v))
        y[t] = pos
    return pd.Series(y, index=r.index)


def by_size(x: pd.Series, cap: float = 2.0) -> pd.Series:
    """A signal in units of its own usual size so far."""
    return (x / x.abs().expanding(min_periods=60).mean()).clip(-cap, cap)


def rank(x: pd.Series, n: int = 250) -> pd.Series:
    return x.rolling(n, min_periods=120).rank(pct=True)


def zscore(x: pd.Series, n: int = 250) -> pd.Series:
    return (x - x.rolling(n, min_periods=n // 2).mean()) / x.rolling(n, min_periods=n // 2).std()


def expected_vix(w: dict, leg: str = "vx_mid", years: int | None = None, logs: bool = True, stretch: float = 1.0) -> pd.Series:
    """The VIX that an autoregression (of its logarithm, on all days since 1990 up to today) expects at the expiry of the contract."""
    x = np.log(w["vix_all"]) if logs else w["vix_all"]
    y, z = x, x.shift()
    past = lambda q: (q.rolling(years * YEAR, min_periods=750) if years else q.expanding(min_periods=750)).mean()      # noqa: E731
    mz, my = past(z), past(y.where(z.notna()))
    phi = (past(y * z) - my * mz) / (past(z**2) - mz**2)
    phi, mean = phi.clip(0.5, 0.9999), (my - phi * mz) / (1 - phi)
    noise = past((y - my - phi * (z - mz)) ** 2)
    h = to_expiry(w["legs"][leg]["contract"]) * stretch
    phi, mean, x, noise = (k.reindex(h.index).ffill(limit=5) for k in (phi, mean, x, noise))
    f = phi**h
    e = mean + f * (x - mean)
    return np.exp(e + noise * (1 - f**2) / (1 - phi**2) / 2) if logs else e


def expected_har(w: dict, ahead: int = 50) -> pd.Series:
    """The same from the VIX and the realised volatility of the last day, week and month: a regression of the logarithm of the VIX `ahead` sessions later
    on what was known, fitted once a month on all pairs that are complete by then (stocks: the index since 1990)."""
    v = np.log(w["vix_all"])
    r2 = w["spx_all"].pct_change().reindex(v.index) ** 2
    X = pd.DataFrame({"c": 1.0, "v": v, **{f"r{n}": np.log(100 * (r2.rolling(n).mean() * YEAR) ** 0.5 + 1) for n in (1, 5, 21)}})
    y = v.shift(-ahead).to_numpy()
    good, A = X.notna().all(axis=1).to_numpy(), X.to_numpy(float)
    out, fit = np.full(len(v), np.nan), None
    month = v.index.month
    for t in range(1000, len(v)):
        if fit is None or month[t] != month[t - 1]:
            k = np.flatnonzero(good[:t - ahead + 1])                  # pairs whose later value is known at the close of day t
            b = np.linalg.lstsq(A[k], y[k], rcond=None)[0]
            fit = b, (y[k] - A[k] @ b).var()
        out[t] = np.exp(A[t] @ fit[0] + fit[1] / 2)
    return pd.Series(out, index=v.index).reindex(w["days"]).ffill(limit=5)


def hold(x: pd.Series, n: int) -> pd.Series:
    """1 on the days of the signal and the n - 1 after it."""
    return x.astype(float).rolling(n, min_periods=1).max()


# ------------------------------------------------------------------------------------------------ rules that need more than daily closes
def late(w: dict) -> pd.Series:
    """Fade the move of the last three hours (in units of a day's risk): in at the first row from 14:00 London time of the next day, out at its last row."""
    m = read_raw(VIX)
    m = m[(m.index < pd.Timestamp(w["end"]) + pd.Timedelta(days=1)) & (m.index.hour <= 22) & (m.index >= "2012-10-01")]
    day = m.index.normalize()
    m = m.assign(PRICE=lab._spoil(m[["PRICE"]], 0.1)["PRICE"])
    pick = lambda q, how: getattr(q.groupby(q.index.normalize()), how)()[["PRICE", "PRICE_CONTRACT"]]      # noqa: E731
    before, last = pick(m[m.index.hour <= 18], "last"), pick(m[m.index.hour >= 20], "last")
    enter = pick(m[(m.index.hour >= 14) & (m.index.hour <= 16)], "first")
    same = lambda a, b: (a["PRICE"] - b["PRICE"].reindex(a.index)).where(a["PRICE_CONTRACT"] == b["PRICE_CONTRACT"].reindex(a.index))      # noqa: E731
    s = risk(w["legs"]["vx_mid"])
    n = (-(same(last, before).reindex(w["days"]) / s).clip(-2, 2) / s).shift(1 + lab._stress["delay"])
    move = same(last, enter).reindex(w["days"])
    lab._note(n.to_frame("late"))
    n = n.where(move.notna())
    net = n * move - 2 * n.abs() * (HALF["VX"] + VIX.fee / VIX.mult) * lab._stress["cost"]
    return lab.target_volatility(net.fillna(0.0).loc["2012-11-01":])


def sized(r: pd.Series) -> pd.Series:
    """A profit series at about 10% volatility a year, from its first profit or loss on."""
    return lab.target_volatility(r[r.fillna(0.0).ne(0).cumsum() > 0])


def rent(a_year: float) -> float:
    """What borrowed shares cost a year. lab.funds() doubles the trades only, not this, when everything is to cost twice as much."""
    return a_year * lab._stress["cost"]


def fund(weights: dict[str, pd.Series], w: dict, borrow: float = 0.03) -> pd.Series:
    """Weights in funds, renewed on the first day of a month and whenever the signal changes; shares of volatility funds cost 3% a year to borrow."""
    x = pd.DataFrame(weights).dropna()
    new = (np.sign(x) != np.sign(x.shift())).any(axis=1) | (x.index.month != pd.Series(x.index.month, index=x.index).shift())
    r = lab.funds(x[new], w["end"], borrow=rent(borrow))["net"]
    return sized(r)


def fund_rules(w: dict) -> dict[str, pd.Series]:
    f = {t: lab.yahoo(t, w["end"]) for t in ("VIXY", "VIXM", "SVXY", "SPY")}
    r = pd.DataFrame({t: d["close"].pct_change() for t, d in f.items()}).loc["2011-01-04":]

    def b(a, c):
        kw = dict(halflife=60, min_periods=40)
        return (r[a] * r[c]).ewm(**kw).mean() / (r[c] ** 2).ewm(**kw).mean()
    calm = (w["vix"] < w["vix3m"]).astype(float).reindex(r.index)
    k = 0.2
    one = pd.Series(1.0, index=r.index[r["SVXY"].notna()])
    return {"fund_vixy_spy": fund({"VIXY": -k * calm, "SPY": k * calm * b("VIXY", "SPY")}, w),
            "fund_vixy_vixm": fund({"VIXY": -k * calm, "VIXM": k * calm * b("VIXY", "VIXM")}, w),
            "fund_svxy_spy": fund({"SVXY": k * calm, "SPY": -k * calm * b("SVXY", "SPY")}, w),
            "fund_decay": fund({"UVXY": -k / 2 * one, "SVXY": -k * one}, w, borrow=0.05)}


# ------------------------------------------------------------------------------------------------ all variants
def positions(w: dict) -> dict[str, dict[str, pd.Series]]:
    L = w["legs"]
    r, sl, eu, sle = waiting(w), slope(w), waiting(w, "eu"), slope(w, "eu")
    sw, swe, one = switch(r), switch(eu), pd.Series(1.0, index=w["days"])
    es = (L["es"]["chg"] / L["es"]["price"].shift()) ** 2
    realised = 100 * (es.rolling(21).mean() * YEAR) ** 0.5
    prem = L["vx_mid"]["price"] - expected_vix(w)
    fly = L["vx_near"]["price"] - 2 * L["vx_mid"]["price"] + L["vx_far"]["price"]
    more = lambda s, g: s.where(s > 0, s * (0.5 + rank(g)))      # noqa: E731
    up = L["vx_mid"]["chg"] / risk(L["vx_mid"]).shift() > 2
    pair = lambda s: {"eu_mid": s / risk(L["eu_mid"]), "vx_mid": -s / risk(L["vx_mid"])}      # noqa: E731
    v = {
        "roll": outright(sw, w), "roll_half": outright(switch(r, 0.05, 0.025), w), "roll_double": outright(switch(r, 0.20, 0.10), w),
        "roll_slow": outright(switch(r.rolling(5, min_periods=3).mean()), w), "roll_size": outright(by_size(sl), w),
        "roll_units": outright(by_size(r / risk(L["vx_mid"])), w),
        "prem_prop": outright(-by_size(prem), w), "prem_short": outright(-(prem > 0).astype(float).where(prem.notna()), w),
        "real": outright(-by_size(w["vix"] - realised).clip(lower=0), w), "roll_prem": outright(sw.where(np.sign(sw) == -np.sign(prem), 0.0), w),
        "roll_vvix": outright(more(sw, w["vvix"]), w), "roll_skew": outright(more(sw, w["skew"]), w),
        "roll_9d": outright(sw.where(~((sw < 0) & (w["vix9d"] > w["vix"])), 0.0).where(w["vix9d"].notna()), w),
        "vix3m": outright(np.sign(w["vix"] - w["vix3m"]), w),
        "cal_near_mid": calendar(switch(r), w, "vx_near", "vx_mid"), "cal_mid_far": calendar(switch(waiting(w, "vx", "mid", "far")), w, "vx_mid", "vx_far"),
        "cal_always": calendar(-one, w, "vx_near", "vx_mid"),
        "fly": (lambda n: {"vx_near": n, "vx_mid": -2 * n, "vx_far": n})(-zscore(fly, 60).clip(-2, 2) / risk(L["vx_mid"])),
        "spike": outright(-hold(up, 5), w),
        "v2x_roll": outright(swe, w, "eu_mid", "sx"), "v2x_size": outright(by_size(sle), w, "eu_mid", "sx"),
        "v2x_cal": calendar(swe, w, "eu_near", "eu_mid"), "v2x_us": outright(sw.where(sle.notna()), w, "eu_mid", "sx"),
        "us_eu_rich": pair(-zscore(np.log(L["eu_mid"]["price"] / L["vx_mid"]["price"]), 250).clip(-2, 2)),
        "us_eu_carry": pair(by_size(sle - sl)),
        "ins_always": outright(one, w, hedge=None), "ins_cheap": outright((r > -0.05).astype(float), w, hedge=None),
        "ins_inverted": outright((r > 0).astype(float), w, hedge=None), "ins_low": outright((rank(w["vix"]) < 0.2).astype(float), w, hedge=None),
    }
    v["both"] = {**{k: x.where(sle.notna(), 0.0) for k, x in v["v2x_roll"].items()}, **v["roll"]}
    return v


def second(w: dict) -> dict[str, dict[str, pd.Series]]:
    L, sl, one = w["legs"], slope(w), pd.Series(1.0, index=w["days"])
    rich = lambda leg="vx_mid", **k: L[leg]["price"] - expected_vix(w, leg, **k)      # noqa: E731
    prem = rich()
    eu = L["eu_mid"]["price"].notna()
    return {
        "p_ten": outright(-by_size(rich(years=10)), w), "p_level": outright(-by_size(rich(logs=False)), w),
        "p_h_half": outright(-by_size(rich(stretch=0.5)), w), "p_h_double": outright(-by_size(rich(stretch=2.0)), w),
        "p_slow": outright(-by_size(prem.rolling(5, min_periods=3).mean()), w), "p_cap1": outright(-by_size(prem, 1.0), w), "p_cap4": outright(-by_size(prem, 4.0), w),
        "p_sign": outright(-np.sign(prem), w), "p_pct": outright(-by_size(prem / L["vx_mid"]["price"]), w),
        "p_near": outright(-by_size(rich("vx_near")), w, "vx_near"), "p_far": outright(-by_size(rich("vx_far")), w, "vx_far"),
        "p_bare": outright(-by_size(prem), w, hedge=None), "p_har": outright(-by_size(L["vx_mid"]["price"] - expected_har(w)), w),
        "p_eu": outright(-by_size(prem).where(eu), w, "eu_mid", "sx"), "p_roll": outright((by_size(sl) - by_size(prem)) / 2, w),
        "pct_switch": outright(switch(sl, 0.05, 0.025), w), "pct_half": outright(switch(sl, 0.025, 0.0125), w), "pct_double": outright(switch(sl, 0.10, 0.05), w),
        "rel": outright(by_size(sl - sl.expanding(min_periods=60).mean()), w),
        "ins_prem": outright(one.where(prem < 0, 0.0), w, hedge=None),
        "ins_prem_big": outright(one.where(prem < -prem.abs().expanding(min_periods=60).mean(), 0.0), w, hedge=None),
    }


def premium_funds(w: dict) -> dict[str, pd.Series]:
    s = -by_size(w["legs"]["vx_mid"]["price"] - expected_vix(w))
    out = {}
    for t in ("VIXY", "VIXM"):
        a, b = (lab.yahoo(k, w["end"])["close"].pct_change() for k in (t, "SPY"))
        a, b = a, b.reindex(a.index)
        kw = dict(halflife=60, min_periods=40)
        n = 0.1 * s.reindex(a.index)
        x = pd.DataFrame({t: n, "SPY": -n * (a * b).ewm(**kw).mean() / (b**2).ewm(**kw).mean()}).dropna()
        x = x[x.index.dayofweek == 2]                                  # once a week, on Wednesday
        r = lab.funds(x, w["end"], borrow=rent(0.03))["net"]
        out[f"p_{t.lower()}"] = sized(r)
    return out


# ------------------------------------------------------------------------------------------------ building blocks: row t uses rows <= t only
def clip(x, cap: float = CAP):
    return x.clip(-cap, cap)


def volatility(chg: pd.Series) -> pd.Series:
    """Size of a usual day in points: 0.7 of the last month and 0.3 of the last ten years, as in the engine."""
    v = chg**2
    return 0.7 * v.ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * v.ewm(span=2520, min_periods=40).mean() ** 0.5


def together(a: pd.Series, b: pd.Series, halflife: float = 60) -> pd.Series:
    """Correlation of two series of scaled moves over the past, on the days on which both have one."""
    x = pd.concat([a, b], axis=1).dropna().clip(-4, 4)
    m = lambda s: s.ewm(halflife=halflife, min_periods=60).mean()                      # noqa: E731
    r = m(x.iloc[:, 0] * x.iloc[:, 1]) / (m(x.iloc[:, 0] ** 2) * m(x.iloc[:, 1] ** 2)) ** 0.5
    return r.reindex(a.index).ffill(limit=5)


def expanding_fit(y: pd.Series, X: pd.DataFrame, ahead: int, ridge: float = 0.0, window: int = 0) -> pd.DataFrame:
    """Least squares of y, which is known only `ahead` rows later, on X, with all pairs whose y is known on the day (or the last `window` of them).
    -> coefficients per day. ridge: as many days that said "nothing" are added."""
    A = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    ok = np.isfinite(A).all(1) & np.isfinite(y.to_numpy(float))
    A, b = np.where(ok[:, None], A, 0.0), np.where(ok, y.to_numpy(float), 0.0)
    xx, xy = np.cumsum(A[:, :, None] * A[:, None, :], 0), np.cumsum(A * b[:, None], 0)
    if window:
        xx[window:], xy[window:] = xx[window:] - xx[:-window], xy[window:] - xy[:-window]
    out = np.full(A.shape, np.nan)
    known = np.arange(len(A)) - ahead
    use = (known >= 0) & (np.cumsum(ok)[np.maximum(known, 0)] >= 500)
    if use.any():
        out[use] = np.linalg.solve(xx[known[use]] + ridge * np.eye(A.shape[1]), xy[known[use]][:, :, None])[:, :, 0]
    return pd.DataFrame(out, index=X.index, columns=["one", *X.columns])


def coming_volatility(ret: pd.Series, ahead: int = 21) -> pd.Series:
    """Forecast of the volatility of the next month, in per cent a year, from the last day, week and month (Corsi 2009)."""
    rv = lambda n: 100 * (YEAR * (ret**2).rolling(n).mean()) ** 0.5                     # noqa: E731
    X = pd.DataFrame({"day": 100 * YEAR**0.5 * ret.abs(), "week": rv(5), "month": rv(22)})
    b = expanding_fit(rv(ahead).shift(-ahead), X, ahead)                                 # the target of day t is known at t + ahead: expanding_fit waits for it
    return b["one"] + sum(b[k] * X[k] for k in X)


def rich_index(vix: pd.Series, ret: pd.Series, step: int = 50, month: int = 22, ahead: int = 21, drop: tuple = (), window: int = 0) -> pd.Series:
    """The VIX expected `step` weekdays from now: fitted on the index, its average of a month and the forecast volatility of stocks."""
    X = pd.DataFrame({"now": vix, "month": vix.rolling(month).mean(), "coming": coming_volatility(ret, ahead).reindex(vix.index, method="ffill")})
    X = X.drop(columns=list(drop))
    b = expanding_fit(vix.shift(-step), X, step, window=window)
    return b["one"] + sum(b[k] * X[k] for k in X)


def way_back(v: pd.Series, days: pd.DatetimeIndex, ahead: int = 21) -> pd.DataFrame:
    """speed: the share of its distance to the mean that the VIX has kept after a month, and that mean, both since the start of the data."""
    b = expanding_fit(v.shift(-ahead), v.to_frame("v"), ahead)
    speed = b["v"].clip(0.01, 0.999)
    return pd.DataFrame({"speed": speed, "mean": b["one"] / (1 - speed)}).reindex(days, method="ffill")


def expected(now: pd.Series, back: pd.DataFrame, h, ahead: int = 21) -> pd.Series:
    """Where a value of today will stand h weekdays from now if it goes back to its mean at this speed."""
    return back["mean"] + back["speed"] ** (h / ahead) * (now - back["mean"])


# ------------------------------------------------------------------------------------------------ the ten questions
def questions(end: str) -> dict:
    """What the rules need, on the calendar of the panel: the ten opinions and their vote (positive = buy volatility, 1 = a usual position), and
    under other names prices, risks and correlations."""
    p, raw = tables(end)
    days = p["chg"].index
    on = lambda s: s.reindex(days.union(s.index)).ffill(limit=5).reindex(days)          # noqa: E731
    index = lambda t: on(lab.yahoo(t, end)["close"].dropna())                            # noqa: E731
    chg, sig, z = {}, {}, {}
    for k in ("VX", "ES", "VXN", "VXF", "V2N", "V2X", "V2F"):
        c = p["chg"][k][p["ok"][k] == 1].iloc[1:]
        s1 = volatility(c)
        chg[k], sig[k], z[k] = c, on(s1), (c / s1.shift()).reindex(days)
    price = {k: on(p["price"][k][p["ok"][k] == 1]) for k in chg}
    left = {(n, m): on(to_expiry(x[k + "_CONTRACT"])).clip(lower=5) for n, x in raw.items() for m, k in MONTHS.items()}
    year, mid, h = sig["VX"] * YEAR**0.5, price["VX"], left["VX", "mid"]                 # year: a year's risk of one mid future, in points
    v, v3, v6, v9, vv, skew = (index(t) for t in ("^VIX", "^VIX3M", "^VIX6M", "^VIX9D", "^VVIX", "^SKEW"))
    vix = lab.yahoo("^VIX", end)["close"].dropna()
    back = way_back(vix, days)
    ret = (chg["ES"] / p["price"]["ES"].shift().reindex(chg["ES"].index)).clip(-0.25, 0.25)
    s = {}
    s["carry"] = clip(on(p["carry"]["VX"].dropna().ewm(span=5).mean()) / year)
    s["basis"] = clip((v - mid) / h * YEAR / year)
    har = coming_volatility(ret)
    s["premium"] = clip((on(har) - v) / 4)
    s["fair"] = clip((expected(v, back, h) - mid) / h * YEAR / year)
    s["ratio"] = clip((v / v3 - 1) / 0.08)
    fwd = ((93 * v3**2 - 30 * v**2) / 63).clip(lower=1) ** 0.5                          # volatility that options promise for the time between one and three months
    s["forward"] = clip(-zscore(mid / fwd))
    lv, lvv = np.log(v), np.log(vv)
    b = lvv.rolling(500, min_periods=250).cov(lv) / lv.rolling(500, min_periods=250).var()
    s["vvix"] = clip(-zscore(lvv - b * lv, 500))
    s["skew"] = clip(-zscore(skew))
    path = z["VX"].dropna().cumsum()
    s["trend"] = clip(on(0.375 * 2**0.5 * (path.ewm(span=8).mean() - path.ewm(span=32, min_periods=32).mean())))
    s["nine"] = clip((v9 / v - 1) / 0.08)
    ask = pd.DataFrame({k: q.where(mid.notna() & year.notna()) for k, q in s.items()})
    s = {k: ask[k] for k in ask}
    s["vote"] = ask.mean(axis=1).where(ask.notna().sum(axis=1) >= 5)
    # second list
    kind = {k: ask[c].mean(axis=1) for k, c in KINDS.items()}
    a, b = kind["slope"], kind["value"]
    more = {"kinds": pd.DataFrame(kind).mean(axis=1), "agree": np.sign(a) * np.minimum(a.abs(), b.abs()).where(a * b > 0, 0.0)}
    near, hn = price["VXN"], left["VX", "near"]
    more["fair_near"] = clip((expected(v, back, hn) - near) / hn * YEAR**0.5 / sig["VXN"])
    rich = lambda price, h, year, cap=CAP, **k: clip((on(rich_index(vix, ret, **k)) - price) / h * YEAR / year, cap)       # noqa: E731
    more["fair_rich"] = rich(mid, h, year)                                               # 50 weekdays: the usual time to the settlement of the mid month
    gap = (h - hn).clip(lower=15)
    more["excess"] = clip(((expected(near, back, gap) - mid) / gap).ewm(span=5).mean() * YEAR / year)
    total = lambda d: np.where(d <= 93, 30 * v**2 + (d - 30) / 63 * (93 * v3**2 - 30 * v**2), 93 * v3**2 + (d - 93) / 90 * (183 * v6**2 - 93 * v3**2))      # noqa: E731
    d = h * 7 / 5
    more["exact"] = clip(-zscore(mid / pd.Series((total(d + 30) - total(d)) / 30, index=days).clip(lower=1) ** 0.5))
    own = on(volatility(fwd.dropna().diff().iloc[1:])) * YEAR**0.5
    more["plain"] = clip((expected(v, back, 33) - fwd) / 33 * YEAR / own)                # 33 weekdays: the middle of the time between one and three months
    # third list
    for name, k in NEIGHBOURS.items():
        more[name] = rich(mid, h, year, **k)
    more["rich_near"] = rich(near, hn, sig["VXN"] * YEAR**0.5, step=29)
    s |= {k: x.where(s["vote"].notna()) for k, x in more.items()}
    return s | {"price": price, "sig": sig, "z": z, "left": left, "v": v, "v3": v3, "days": days, "back": back, "ask": ask}


# ------------------------------------------------------------------------------------------------ positions in futures, in units of risk
def hedged(x: pd.Series, q: dict, m: str = "VX", halflife: float = 60) -> dict[str, pd.Series]:
    """x units of one volatility future, and the S&P future that takes out their past co-movement."""
    return {m: x, "ES": -x * together(q["z"][m], q["z"]["ES"], halflife)}


def against(y: pd.Series, a: str, b: str, q: dict) -> dict[str, pd.Series]:
    """y units of the risk of a spread: a bought, b sold in the proportion that took out their common moves in the past."""
    r = together(q["z"][a], q["z"][b]).clip(-0.98, 0.98)
    k = y / (1 - r**2) ** 0.5
    return {a: k, b: -k * r}


def earning_day(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first day on which a decision of day t earns money: it is traded on the next weekday and holds from there."""
    return pd.DatetimeIndex(np.busday_offset(days.values.astype("datetime64[D]"), 2))


def learned(q: dict, ahead: int = 5, ridge: float = 500) -> pd.Series:
    """The hedged move of the next week, fitted to the ten opinions with what was known on the day, in units of its usual size."""
    z = q["z"]
    move = (z["VX"] - together(z["VX"], z["ES"]).shift(2) * z["ES"]).where(q["vote"].notna())
    X = q["ask"].fillna(0.0).where(q["vote"].notna()).dropna()
    y = move.reindex(X.index).fillna(0.0).rolling(ahead).sum().shift(-ahead - 1)          # a decision of today earns from the day after tomorrow on
    b = expanding_fit(y, X, ahead + 1, ridge)
    fit = b["one"] + sum(b[k] * X[k] for k in X)
    return clip(fit / fit.abs().expanding(20).mean()).reindex(q["days"])


def after_spike(v: pd.Series, hold: int = 21) -> pd.Series:
    """1 for a month after the VIX stood at 1.5 times its 60-day average and has come down by a tenth from its peak."""
    mean, out, peak, left = v.rolling(60).mean().to_numpy(), np.zeros(len(v)), 0.0, 0
    for t, x in enumerate(v.to_numpy()):
        if x > 1.5 * mean[t]:
            peak = max(peak, x)
        if peak > 0 and x < 0.9 * peak:
            peak, left = 0.0, hold
        out[t] = float(left > 0)
        left = max(left - 1, 0)
    return pd.Series(out, index=v.index)


def futures_books(q: dict, end: str) -> dict[str, dict[str, pd.Series]]:
    """name -> {market: units}. All rules that need daily closes of futures only."""
    vote, z, sig, price, left, days = (q[k] for k in ("vote", "z", "sig", "price", "left", "days"))
    year = {k: s * YEAR**0.5 for k, s in sig.items()}
    b = {k: hedged(q[k], q) for k in QUESTIONS}
    b["vote"], b["vote_open"], b["vote_near"] = hedged(vote, q), {"VX": vote}, hedged(vote, q, "VXN")
    b["vote_slow"] = hedged(vote.ewm(span=10).mean().where(vote.notna()), q)
    # one month against another
    b["months_always"] = against(pd.Series(-1.0, index=days).where(vote.notna()), "VXN", "VX", q)
    b["months_vote"], b["months_far"] = against(vote, "VXN", "VX", q), against(vote, "VX", "VXF", q)
    r = together(z["VXN"], z["VX"]).clip(-0.98, 0.98)
    slide = {"VXN": (q["v"] - price["VXN"]) / left["VX", "near"], "VX": (price["VXN"] - price["VX"]) / (left["VX", "mid"] - left["VX", "near"]).clip(lower=15)}
    b["months_carry"] = against(clip((slide["VXN"] / sig["VXN"] - r * slide["VX"] / sig["VX"]) / (1 - r**2) ** 0.5 * YEAR**0.5 / 2), "VXN", "VX", q)
    bend = clip(zscore((price["VXN"] + price["VXF"] - 2 * price["VX"]) / price["VX"]))
    b["months_fly"] = {"VX": 2 * bend, "VXN": -bend * sig["VXN"] / sig["VX"], "VXF": -bend * sig["VXF"] / sig["VX"]}
    # Europe
    slope = {"V2X": 12 * (price["V2N"] - price["V2X"]).ewm(span=5).mean() / year["V2X"], "VX": 12 * (price["VXN"] - price["VX"]).ewm(span=5).mean() / year["VX"]}
    b["europe_carry"], b["europe_vote"] = hedged(clip(slope["V2X"]), q, "V2X"), hedged(vote.where(price["V2X"].notna()), q, "V2X")
    b["europe_against"] = against(clip(slope["V2X"] - slope["VX"]), "V2X", "VX", q)
    b["europe_value"] = against(clip(-zscore(np.log(price["V2X"] / price["VX"]), 60)), "V2X", "VX", q)
    # hurried trading and events
    rho = together(z["VX"], z["ES"])
    week = lambda s: s.fillna(0).rolling(5).sum()                                       # noqa: E731
    b["overreaction"] = hedged(-clip((week(z["VX"]) - rho * week(z["ES"])) / (5 * (1 - rho**2)) ** 0.5).where(vote.notna()), q)
    fed = pd.Series(earning_day(days).isin(pd.to_datetime(FED.split())), index=days)
    b["fed_day"] = hedged(pd.Series(-1.0, index=days).where(fed), q)
    b["after_spike"] = hedged((-after_spike(q["v"].dropna())).reindex(days).replace(0.0, np.nan), q)
    others = [np.log(lab.yahoo(t, end)["close"].dropna()) for t in ("^MOVE", "^OVX", "^GVZ")]
    lv = np.log(lab.yahoo("^VIX", end)["close"].dropna())
    dear = pd.concat([zscore((lv - o).dropna()) for o in others], axis=1, sort=True).mean(axis=1).reindex(days).ffill(limit=5)
    b["other_fears"] = hedged(clip(-dear).where(vote.notna()), q)
    # insurance for stocks
    one = pd.Series(1.0, index=days).where(vote.notna())
    b["stocks_vote"] = {"ES": one - 1.5 * vote * rho, "VX": 1.5 * vote}
    b["stocks_insured"] = {"ES": one, "VX": vote.clip(lower=0)}
    b["insurance"] = {"VX": vote.clip(lower=0).where(vote > 0)}                           # a building block of the books below, not a rule of its own
    # second list
    for k in ("kinds", "agree", "fair_rich", "excess", "exact", "plain"):
        b[k] = hedged(q[k], q)
    b["fair_near"], b["learned"] = hedged(q["fair_near"], q, "VXN"), hedged(learned(q), q)
    down, up = vote.clip(upper=0), vote.clip(lower=0)
    b["split"] = {"VX": down, "VXN": up, "ES": -down * rho - up * together(z["VXN"], z["ES"])}
    mean = q["back"]["mean"] * (price["V2N"] / price["VXN"]).expanding(60).mean()          # the index of Europe is not in our data: its mean = ours x the usual ratio
    gap = (left["V2X", "mid"] - left["V2X", "near"]).clip(lower=15)
    b["europe_excess"] = hedged(clip(((expected(price["V2N"], q["back"].assign(mean=mean), gap) - price["V2X"]) / gap).ewm(span=5).mean() * YEAR / year["V2X"]), q, "V2X")
    cheap = q["fair"].clip(lower=0)
    b["stocks_fair"], b["insurance_fair"], b["shorts"] = {"ES": one, "VX": cheap}, {"VX": cheap.where(cheap > 0)}, {"VX": down.where(vote < 0)}
    # third list
    x = q["fair_rich"]
    b |= {k: hedged(q[k], q) for k in NEIGHBOURS} | {"rich_hedge30": hedged(x, q, halflife=30), "rich_hedge120": hedged(x, q, halflife=120), "rich_open": {"VX": x}}
    b["rich_near"] = hedged(q["rich_near"], q, "VXN")
    return b


def floor(q: dict) -> pd.Series:
    """Below 1 when the risk of the VIX future seems smaller than its usual share of the price: a calm year says little about the next jump."""
    share = q["sig"]["VX"] / q["price"]["VX"]
    return (share / share.expanding(250).median()).clip(upper=1.0)


def simulate(books: dict[str, dict[str, pd.Series]], end: str, stem: Path, **settings) -> pd.DataFrame:
    """Daily net returns of all books by the C++ simulator (tables of units, scaled to 10% volatility a year, costs and rolls as for every future): lab.futures()
    with the five markets more, and with a package that is held whole or not at all."""
    from src.cme import engine
    settings = lab._harder(settings)
    p, out = load_panel(stem), {}
    quoted = pd.DataFrame(p["ok"] == 1.0, index=p["dates"], columns=p["sym"]).rolling(6, min_periods=1).max() == 1.0
    for name, b in books.items():
        x = pd.DataFrame(b).reindex(index=p["dates"], columns=p["sym"]).astype(float)
        x[list(b)] = x[list(b)].where((x[list(b)].notna() & quoted[list(b)]).all(axis=1))      # a leg without a number, or without a quote for a week: the package is out
        lab._note(x[list(b)])
        engine.write_table(stem.with_name("x"), 10 * x.to_numpy())
        engine.run("sim", "direct", panel=stem, forecast=stem.with_name("x"), out=stem.with_name("r"), **{"from": "20070101"}, **settings)
        r = pd.read_csv(stem.with_name("r.csv"), index_col=0)
        out[name] = r["net"].set_axis(pd.to_datetime(r.index.astype(str)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ positions in funds
def fund_returns(tickers: list[str], end: str) -> pd.DataFrame:
    d = {t: lab.yahoo(t, end) for t in tickers}
    return pd.DataFrame({t: (x["close"] + x["dividend"]) / x["close"].shift() - 1 for t, x in d.items()})


def steady(w: pd.DataFrame, zone: float = 0.1) -> pd.DataFrame:
    """Trade only when a leg is a tenth of its usual size away from where it was last put."""
    usual, held, out = w.abs().expanding(20).mean().to_numpy(), np.zeros(w.shape[1]), []
    for x, u in zip(w.fillna(0.0).to_numpy(), usual):
        if not np.isfinite(u).all() or (np.abs(x - held) > zone * u).any():
            held = x
        out.append(held)
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def fund_books(q: dict, end: str) -> dict[str, pd.DataFrame]:
    """name -> weights as shares of the capital, for about 10% volatility a year at one unit."""
    r = fund_returns(["VIXY", "VIXM", "UVXY", "SVXY", "SPY"], end).loc["2011":]
    vol = {t: volatility(r[t].dropna().iloc[1:]).reindex(r.index) * YEAR**0.5 for t in r}
    out = {}
    for name, k, a, b in (("fund_vote", "vote", "VIXY", "SPY"), ("fund_months", "vote", "VIXY", "VIXM"), ("fair_fund", "fair", "VIXM", "SPY"),
                          ("plain_fund", "plain", "VIXM", "SPY"), ("rich_VIXM", "fair_rich", "VIXM", "SPY"), ("rich_VIXY", "fair_rich", "VIXY", "SPY")):
        x = q[k].reindex(r.index.union(q[k].index)).ffill(limit=5).reindex(r.index)
        c = together(r[a] / vol[a], r[b] / vol[b]).clip(-0.98, 0.98)
        w = x * 0.10 / (vol[a] * (1 - c**2) ** 0.5)
        out[name] = steady(pd.DataFrame({a: w, b: -w * c * vol[a] / vol[b]}).dropna())
    # The lever of a fund is read from its own past: both were changed on 2018-02-28 (2 to 1.5, -1 to -0.5).
    m = lambda s: s.ewm(halflife=20, min_periods=60).mean()                             # noqa: E731
    lever = {t: m(r[t] * r["VIXY"]) / m(r["VIXY"].where(r[t].notna()) ** 2) for t in ("UVXY", "SVXY")}
    pair = pd.DataFrame({t: -1 / lever[t].abs() for t in lever})
    risk = volatility((pair.shift() * r[list(lever)]).sum(axis=1, min_count=2).dropna()).reindex(r.index) * YEAR**0.5
    out["fund_decay_lever"] = steady(pair.mul((0.10 / risk).clip(upper=1.0), axis=0).dropna())
    return out


# ------------------------------------------------------------------------------------------------ quotes within the day
def bars(end: str) -> pd.DataFrame:
    """Hourly rows of the VIX future; a row is the last price of the hour that begins at `hour` New York time. (The file counts in UTC: the S&P row
    of 19:00 in summer and of 20:00 in winter is the close of the stock market.)"""
    m = read_raw(VIX)
    if end > HOLDOUT_END and (path := newer_file(VIX)) is not None:
        n = read_raw(VIX, path)
        m = pd.concat([m.loc[:HOLDOUT_END], n[n.index > pd.Timestamp(HOLDOUT_END) + pd.Timedelta(days=1)]])
    m = m[(m.index < pd.Timestamp(end) + pd.Timedelta(days=1)) & (m.index.hour != 23) & (m.index.minute == 0)]
    cols = list(MONTHS.values())
    m[cols] = lab._spoil(m[cols].set_axis(m.index.normalize())).to_numpy()               # junk begins after the day of the peek test, not within it
    t = m.index.tz_localize("UTC").tz_convert("America/New_York")
    m = m.assign(day=t.tz_localize(None).normalize(), hour=t.hour)
    return m[(m["hour"] >= 2) & (m["hour"] <= 16)]


SIDE = HALF["VX"] + VIX.fee / VIX.mult                                                 # cost of one trade in points: half a tick and the fee
DAY_RISK = 0.10 / YEAR**0.5


def day_trades(b: pd.DataFrame, sig: pd.Series, side) -> pd.DataFrame:
    """Two trades a day in the mid future, in points per usual day's risk. last_hour: with a big move from 15:00 to 17:00; overnight: short from
    17:00 to 10:00. A day without one of the prices, or with a change of contract in between, is left out. (overnight has nothing to delay.)"""
    at = lambda h: b[b["hour"] == h].groupby("day")[["PRICE", "PRICE_CONTRACT"]].last()   # noqa: E731
    p10, p14, p15, end = at(9), at(13), at(14), at(16)
    days = b["day"].drop_duplicates().tolist()
    p10, p14, p15, end = (x.reindex(days) for x in (p10, p14, p15, end))
    was, risk = end.shift(), sig.reindex(pd.DatetimeIndex(days), method="ffill").shift()
    same = lambda *x: np.logical_and.reduce([q["PRICE_CONTRACT"].eq(x[0]["PRICE_CONTRACT"]) for q in x])      # noqa: E731
    move = ((p14["PRICE"] - was["PRICE"]) / risk).where(same(p14, was))
    go = np.sign(move).where(move.abs() > side, 0.0)
    go, pay = go.shift(lab._stress["delay"]), 2 * SIDE * lab._stress["cost"]
    lab._note(go.to_frame("go"))
    late = (go * (end["PRICE"] - p15["PRICE"]) - pay * go.abs()).where(same(p15, end))
    night = (-(p10["PRICE"] - was["PRICE"]) - pay).where(same(p10, was))
    return pd.DataFrame({"last_hour": late / risk, "overnight": night / risk}).fillna(0.0) * DAY_RISK


def fast_switch(b: pd.DataFrame, sig: pd.Series, zone: float = 0.25, back: pd.DataFrame | None = None) -> pd.Series:
    """The slope rule on hourly quotes from 9:00 to 17:00: decided at the end of an hour, traded at the end of the next one.
    back: only the slope that the return to the mean (as known the evening before) does not explain."""
    b = b[(b["hour"] >= 9) & b["CARRY"].notna()]
    c = one_month(b, "PRICE")
    risk = sig.shift().reindex(pd.DatetimeIndex(b["day"]), method="ffill").to_numpy()
    near = b["CARRY"].to_numpy()
    if back is not None:
        m = back.shift().reindex(pd.DatetimeIndex(b["day"]), method="ffill")
        near = m["mean"].to_numpy() + m["speed"].to_numpy() * (near - m["mean"].to_numpy())     # the two months are about 21 weekdays apart
    want = np.clip(12 * (near - b["PRICE"].to_numpy()) / (risk * YEAR**0.5), -CAP, CAP)
    lab._note(pd.DataFrame({"want": want}, index=b.index))
    late, dear = 1 + 8 * lab._stress["delay"], lab._stress["cost"]                       # a day has eight of these hours
    held, pay = 0.0, np.zeros(len(b))
    chg, roll = c["chg"].to_numpy(), c["roll"].to_numpy()
    for k in range(len(b)):
        if not np.isfinite(risk[k]):
            continue
        pay[k] = held * chg[k] - abs(held) * roll[k] * (SIDE + VIX.fee / VIX.mult) * dear
        before = want[k - late] if k >= late else np.nan                                  # what the last hour wanted
        if np.isfinite(before) and abs(before - held) > zone:
            pay[k] -= abs(before - held) * SIDE * dear
            held = before
        pay[k] /= risk[k]
    return pd.Series(pay, index=b["day"].to_numpy()).groupby(level=0).sum() * DAY_RISK


# ------------------------------------------------------------------------------------------------ real options
OPTIONS = "puts: legs=+1P:d25 dte=60 exit=30 if=vote<0 while=vote<0"
for _k in ("fair", "rich"):
    OPTIONS += f"; {_k}_long: legs=+1P:atm,+1C:atm dte=90 exit=45 hedge=daily if={_k}>0.5 while={_k}>0"
    OPTIONS += f"; {_k}_short: legs=-1P:atm,-1C:atm dte=90 exit=45 hedge=daily if={_k}<-0.5 while={_k}<0"


# ------------------------------------------------------------------------------------------------ everything
def group_a(end: str) -> pd.DataFrame:
    w = load(end)
    out = {k: trade(x, w) for k, x in (positions(w) | second(w)).items()}
    out["p_near_limit"] = trade(second(w)["p_near"], w, limit=0.10)
    out |= {"late": late(w)} | fund_rules(w) | premium_funds(w)
    return pd.DataFrame(out).reindex(w["days"])


def group_b(end: str) -> pd.DataFrame:
    q = questions(end)
    with tempfile.TemporaryDirectory() as tmp:
        r = simulate(futures_books(q, end), end, panel(end, Path(tmp) / "panel"))
    part = {k: r.pop(k) for k in ("insurance", "insurance_fair", "shorts")}
    for name, w in fund_books(q, end).items():
        r[name] = lab.funds(w, end, borrow=rent(0.04))["net"].reindex(r.index)
    b, sig = bars(end), q["sig"]["VX"]
    d = day_trades(b, sig, 1.0)
    for name, s in (("last_hour", d["last_hour"]), ("overnight", d["overnight"]), ("fast_switch", fast_switch(b, sig)), ("fast_excess", fast_switch(b, sig, back=q["back"]))):
        r[name] = sized(s)
    old = lab.known(end).reindex(r.index).fillna(0.0)                                    # as they are: the dials of stressed() do not reach these
    r["puts_insured"] = sized((old["put_selling"] + 0.5 * part["insurance"]).loc["2008":])
    r["puts_fair"] = sized((old["put_selling"] + 0.5 * part["insurance_fair"]).loc["2008":])
    r["mix_vote"] = sized((0.5 * old["trend"] + 0.5 * old["carry"] + r["vote"] / 3).loc["2008":])
    r["rich_funds"] = (r["rich_VIXM"] + r["rich_VIXY"]) / 2
    small = floor(q).shift(2).reindex(r.index)                                           # known on the day of the decision, as every position
    r["vote_floor"], r["fair_floor"] = r["vote"] * small, r["fair"] * small
    for sym in ("SPY", "QQQ", "IWM"):
        o = lab.options(OPTIONS, sym, end, extra=pd.DataFrame({"fair": q["fair"], "rich": q["fair_rich"], "vote": q["vote"]}))
        r[f"straddle_{sym}"], r[f"rich_{sym}"] = sized(o["fair_long"] + o["fair_short"]), sized(o["rich_long"] + o["rich_short"])
        if sym == "SPY":
            r["short_puts"] = sized(part["shorts"].reindex(o.index).fillna(0.0) + o["puts"])
    three = r[["rich_SPY", "rich_QQQ", "rich_IWM"]]
    r["rich_book"] = sized(r["fair_rich"].loc["2008":] + sized(three.where(three.ne(0).cumsum() > 0).mean(axis=1)).reindex(r.index).fillna(0.0))
    return r


def run(end: str = DEV_END) -> pd.DataFrame:
    """Daily net returns above bills of every variant of both groups."""
    lab.guard(end)
    return pd.concat([group_a(end), group_b(end)], axis=1).fillna(0.0)


def _hard(job: tuple[float, int]) -> pd.DataFrame:
    with lab.stressed(*job):
        return run()


def attack(names: list[str]) -> pd.DataFrame:
    """The variants under harder conditions. alpha_t columns: t-value of alpha as in judge(). best = the year, week and day with the largest profit taken out."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(1.0, 0), (2.0, 0), (1.0, 1), (2.0, 1), (3.0, 0), (1.0, 5)]
    with ProcessPoolExecutor(2) as ex:
        res = dict(zip(jobs, ex.map(_hard, jobs)))
    base, sharpe = lab.known(), lambda r: r.mean() / r.std() * YEAR**0.5

    def t(r):
        X = base.reindex(r.index).fillna(0.0)
        b, se, _ = lab.regression(r.to_numpy(), X.to_numpy())
        return b[0] / se[0]
    out = {}
    for n in names:
        live = lambda r: r.loc[r.ne(0).idxmax():]      # noqa: E731
        r = live(res[jobs[0]][n])
        o = {f"sharpe_cost{c:g}_delay{d}": sharpe(live(res[c, d][n])) for c, d in jobs} | {f"t_cost{c:g}_delay{d}": t(live(res[c, d][n])) for c, d in jobs}
        year = r.groupby(r.index.year).sum()
        o |= {"best_year": year.idxmax(), "t_no_best_year": t(r[r.index.year != year.idxmax()]), "sharpe_no_best_year": sharpe(r[r.index.year != year.idxmax()])}
        for k, m in (("5", 5), ("10", 10)):
            q = r.drop(r.nlargest(m).index)
            o |= {f"sharpe_no_best{k}days": sharpe(q), f"t_no_best{k}days": t(q)}
        feb = (r.index >= "2018-02-02") & (r.index <= "2018-02-09")
        o |= {"t_no_feb2018": t(r[~feb]), "feb2018": r[feb].sum(), "worst_day": r.min(), "worst_date": r.idxmin().date(), "best_day": r.max(), "best_date": r.idxmax().date(), "years_up": (year > 0).mean()}
        out[n] = o | {str(y): v for y, v in year.items()}
    return pd.DataFrame(out)


def insurance(names: list[str], end: str = DEV_END) -> pd.DataFrame:
    """Sharpe ratio, worst drawdown and worst month of a book alone and with 30% of its risk in the rule; both at the same volatility."""
    r, k = run(end), lab.known(end)
    books = {"stocks": k["stocks"], "put_selling": k["put_selling"], "classic mix": k[["bonds", "trend", "carry"]].sum(axis=1), "stocks+mix": k[["stocks", "bonds", "trend", "carry"]].sum(axis=1)}
    out = []
    for b, x in books.items():
        for n in ["nothing", *names]:
            y = x / x.std() if n == "nothing" else (x / x.std() * 0.7 + r[n].reindex(x.index) / r[n].std() * 0.3)
            y = y.loc["2007-06-01":]
            y = y / y.std() * 0.10 / YEAR**0.5
            eq = y.cumsum()
            out.append({"book": b, "with": n, "sharpe": y.mean() / y.std() * YEAR**0.5, "drawdown": (eq.cummax().clip(lower=0) - eq).max(), "worst_month": y.groupby(y.index.to_period("M")).sum().min(),
                        "2008-09..11": y.loc["2008-09":"2008-11"].sum(), "2018-02": y.loc["2018-02"].sum()})
    return pd.DataFrame(out).set_index(["book", "with"])


FAMILY = [*CANDIDATES, "fair", "rich_near", "prem_prop", "p_near", "p_har"]


def main(argv: list[str]) -> int:
    if argv[:1] == ["attack"]:
        print(attack(argv[1:] or FAMILY).map(lambda x: round(x, 3) if isinstance(x, float) else x).to_string())
        return 0
    if argv[:1] == ["insurance"]:
        print(insurance(argv[1:] or ["ins_always", "ins_cheap", "ins_inverted", "ins_prem", "prem_prop", "p_near"]).round(3).to_string())
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("vix", run(), CANDIDATES, TRIED)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
