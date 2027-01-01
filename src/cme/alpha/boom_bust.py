"""
boom_bust.py -- booms, busts and crash protection: ride a boom and get off in time, buy when the panic is over, hedge without bleeding.

    python -m src.cme.alpha.boom_bust             # every variant on the development years -> results/cme/alpha/boom_bust.csv, and the verdict
    python -m src.cme.alpha.boom_bust council     # the drawdown overlays on the council of the futures contest (needs its arena files)

TWO GROUPS worked on this topic without knowing of each other; this module holds the lists, rules and texts of both, no rule and no setting changed.
Where both have a rule for the same idea the two differ (another forecast of the VIX, another absorption ratio, another turbulence), so both stay.
Only one name was used twice: narrow_boom of group two is now narrow_boom_industry. What was changed in the code when they were joined stands under REPAIRS.
All futures books are sized by the simulator, fund and option books by target_volatility.

======== GROUP ONE: protection that should pay for itself, drawdown control, booms, busts, regimes ========
THE FIRST LIST (settings and signs written before any result was seen; the sign is always the one of the text)
 Protection
  paid_hedge        every future that moves against stocks is held long, every one that moves with them short, but only while the roll yield PAYS
                    for that side (correlation of 5-day moves, two years). Who needs protection overpays for the famous ones, not for these.
  paid_hedge_1y     the same with one year of correlation (neighbour).
  paid_hedge_trend  the same, and the last half year must agree.
  vix_low           long the VIX future only while it costs less than a forecast of the VIX (Cheng 2019: the premium FALLS when danger rises).
  vix_low_stocks    stocks all the time plus one unit of risk of vix_low.
  put_cheap         25-delta puts of 60 days while options cost less than the fund moved lately.            (real quotes, SPY)
  put_spread_storm  buy a 40-delta, sell a 15-delta put of 45 days while the near term is dearer than three months.
  backspread        sell one 45-delta put, buy two of 20 delta, 60 days, in calm times only: the tail for (almost) nothing.
 Drawdown control of a plain mix of trend and carry (the mix itself is shown as `mix`, it is not new)
  dd_half           half size while the mix is more than 8% below its top, until it is less than 4% below.
  dd_slope          size falls in a straight line from 1 at the top to 0.25 at 15% below it.
  crowd_cut         half size while the average absolute correlation of all markets (60 days) is in the highest fifth of five years.
  panic_cut         half size for 42 days after a panic has ended (see panic_end): that is when trends turn.
 Booms
  fund_calm         sector and country funds 30% ahead of SPY over two years, with volatility NOT up on the year before: long against SPY.
  fund_wild         the same run-up with volatility up, volume up and speeding up, once the price is below its 50-day average: short against SPY
                    (Greenwood, Shleifer, You 2019: a run-up alone says nothing, these marks say "crash").
  fund_wild_only    fund_wild without waiting for the break.
  boom_quiet        futures: a year's move of more than one normal year on volatility that did not rise: with it. Same for falls.
  boom_loud         a rise of that size on volatility up by a quarter, then a close below the 50-day average: short for up to 63 days.
  pair_ride         a market a normal year ahead of its class (relative line): with it until the relative line crosses its 100-day average.
  pair_burst        that boom broken: against it for up to half a year, or until the line is back above the average.
 Busts
  panic_end         the VIX was above 30 and is now a third below its peak of the last 63 days: long stocks for 63 days.
  crisis_unwind     at the same moment: AGAINST the last quarter's moves of all markets for 42 days (Daniel, Moskowitz 2016: momentum crashes).
  fund_rebound      funds 40% below their three-year high, volatility a third below its peak, above the 50-day average: long against SPY, 126 days.
  cycle_turn        commodities in the lowest third of five years whose curve moved towards scarcity over half a year: long; the mirror: short.
 Regimes
  fragile           few forces explain more of all markets than usual (absorption ratio, Kritzman et al. 2011): notes instead of stocks.
  strange_days      unusual moves of the whole cross-section (turbulence, Kritzman and Li 2010) persist: notes instead of stocks.

THE SECOND LIST (made after the first results, before its own; learned: fading and drawdown control lose, cheap VIX futures and the absorption
ratio were the only ones with something left beyond the known sources, both far from proof. So: their neighbours, and protection chosen by its price)
  vix_low_20, vix_low_60    vix_low with a forecast 20 or 60 days ahead instead of 30 (neighbours).
  vix_low_5         vix_low only when the future is at least 5% below the forecast (neighbour).
  vix_low_hedged    vix_low plus as many stocks as cancel its fall when stocks rise (beta of a year): is it the insurance that is cheap?
  vix_after_storm   short the VIX future for 63 days after a panic has ended: insurance is dearest when the house has just burned.
  cheapest_shield   stocks, plus one unit of notes, yen, francs, gold or the short side of copper or the Australian dollar: always the one with the best
                    sum of roll yield and protection (minus the correlation with stocks), chosen every 21 days.
  crisis_trend      only those trends (half a year) that protect: long what moves against stocks, short what moves with them.
  fragile_pure      only the days of `fragile`: short stocks, long notes; otherwise nothing.
  fragile_fast      fragile with an absorption ratio of 120 days (neighbour).
  fragile_half      fragile from half a standard deviation on (neighbour).
  narrow_boom       stocks within 3% of their high of a year while fewer than half of the sector funds are above their 200-day average: notes instead.

======== GROUP TWO ========
WHAT IS PUBLISHED. A run-up of 100% in two years makes a crash more likely (20% -> 50%), but the average return stays positive: the peak
comes five months after the alarm (Greenwood, Shleifer, You 2019; Guenster, Kole, Jacobsen 2009). So a boom is ridden with a trailing exit,
not sold. Late signs: rising volatility, acceleration. Puts are dear even when they look cheap (Israelov, Nielsen 2015); trend pays in long
falls (Harvey et al. 2019); the VIX future underreacts when risk rises (Cheng 2019); investors underestimate how far the central bank
will cut in a bust (Cieslak 2018); storage theory: a dear commodity with an inverted curve is scarce, with a normal curve it is a crowd.
Weak after a second look: industries that lead the market (Tse 2015), utilities as an alarm, bubble clocks after Sornette.

ITS MARKETS ARE CHOSEN BY RULE, not by memory of what broke: every Fidelity Select industry fund that still exists (33, prices from 1985; daily
net asset values with all distributions), every iShares single-country fund older than 2005 (22), all futures of a group. Bias that stays:
funds that were closed are missing. Mutual funds cannot be sold short and want 30 days of patience, so rules on them decide once a week or
month, pay 0.1% (at least 5 cents) a side, and their hedge is the S&P index fund in place of the future. Yahoo divides old prices by splits that came
after `end`, so 5 cents count too much until such a split is in the data: with another `end` the past of the fund rules changes. This is a
matter of cost only (at cost 0 nothing changes), and vix_premium does not depend on it.

A year's normal move = daily volatility x sqrt(252); "run" = a move measured in it. `path` = what is left of a fund after its past beta to the
benchmark, or the scaled moves of a future, added up. Decisions at the close of day t, trades at the next close.

FIRST LIST, written before the first test. Every rule is expected to make money as written; what I expect is in brackets.
 industries
  boom_industry        run of a year above 1.0 and path above its 100-day average: hold against the S&P until it closes below the average [0.4]
  boom_industry_late   run of two years above 1.0: hold while healthy; frothy = two of three signs (volatility 1.2 x that of a year ago, last half
                       year faster than the one before, a normal half year above the 200-day average): sold short once it breaks its 50-day average [0.4]
  acceleration         last half year minus the half year before: best third against worst third (Ardila, Forro, Sornette 2021) [0.3]
  momentum_yardstick   run of a year, best third against worst third: the known effect that the others must beat [0.4]
  bust_industry        1.5 normal years below the three-year high, back above the 200-day average, volatility a quarter off its peak: hold a year [0.3]
  panic_rebound        S&P 15% down and its volatility a quarter below the peak: 63 days long the losers, short the winners (Daniel, Moskowitz 2016) [0.3]
  narrow_boom_industry S&P above its 200-day average and at least half of the industries too: stocks, otherwise five-year notes [0.6]
  money_canary         brokers and banks against the S&P, each above its 200-day average = half in stocks, the rest in five-year notes [0.6]
  exuberance_industry  explosive root (backward sup ADF, Phillips, Shi, Yu 2015; weekly, windows of 1 to 4 years): with the move while it lasts [0.3]
  channel_industry     long at a 20-day high, out at a trailing 40-day low, equal risk per industry (Zarattini, Antonacci 2024) [0.8, mostly stocks]
 countries, against the average of all of them
  boom_country, bust_country   the same rules [0.3, 0.3]
  fallen_and_rising    five-year losers that have been rising for a year against five-year winners that have been falling [0.3]
 futures
  scarce_boom          commodity up over a year, curve inverted, volatility above its three-year average: long (half without the last sign);
                       down with a normal curve: short, the same way [0.6, part trend and carry]
  curve_breaks_boom    after a rise of 1.5 normal years within two years the curve turns from inverted to normal: stocks are refilled, short for
                       half a year; the mirror image after a bust: long [0.3]
  turning_points       average result after bull, correction, bear and rebound months (12 months against 1), learned per group from the past [0.6]
  trend_free_bets      trend, larger when its positions are independent bets and smaller when they are all the same one [0.8, alpha small]
  easing_ride          bill yield 0.25 below its level three months ago: hold two- and five-year notes and Eurodollars until it stops falling [0.5]
  easing_steepener     the same alarm: five-year notes against bonds, free of their common move [0.4]
  fx_panic             VIX of a month 1.2 x that of a year: long yen and franc, short the dollars of Australia, New Zealand, Canada, and the peso [0.2]
  haven_trend          trend, but only positions that gain when stocks fall (past correlation) [0.3, falls when stocks rise]
  absorption_switch    share of the variance that a fifth of the factors explain, against its last year (Kritzman et al. 2011): up = notes, down = stocks [0.6]
  turbulence_switch    unusual moves of all futures together in the last month, top fifth of three years = notes, otherwise stocks [0.6]
  rising_fear          stocks up over half a year while their volatility rises by a fifth: late in the boom, notes; otherwise stocks [0.6]
  exuberance_futures   explosive root, all futures [0.4]
  shares_know          half-year run of the producers' shares minus that of their commodity: the commodity follows the shares [0.3]
  credit_switch        high-yield funds against five-year notes above their 200-day average: stocks, otherwise notes (from 1990, not 2007) [0.7]
  credit_panic_over    after a fall of the same line by a normal year it is back above its 50-day average: stocks for up to a year [0.4]
 insurance (short lives: from 2008)
  vix_premium          VIX future minus a forecast of the VIX learned from the past: sold when dear, bought when cheap, hedged with the S&P [0.7]
  cheap_vix_hedge      S&P, and VIX futures as insurance only while they cost less than the forecast [0.6]
  calls_in_boom        above the 200-day average and options not dear: calls instead of stocks, the loss is limited [0.4]
  put_spread_broken    below the 200-day average but the VIX curve still calm: put spreads before the panic [0.1]
  stocks_put_broken    the S&P fund with that insurance [0.5]
 books
  drawdown_control     stocks, bonds, trend and carry in equal parts, risk cut in proportion to the fall from the peak (none at 15%) [alpha 0]
  boom_model           next quarter of every future, learned from 14 signs of boom and bust by ridge regression, refitted every January [0.5]
  first_book           all of the above in equal parts, nothing chosen [0.8]

SECOND LIST, written after the results of the first (which said: booms of industries and countries against their peers stopped paying after
2004, bargains after a bust never paid, switches between stocks and notes are stocks, bonds and trend in disguise; left were the price of
VIX futures and the curve in cutting cycles). Settings were again fixed before the test. For the credit rules I had also seen that the monthly
returns of such funds have a memory.
  policy_curve         two pairs of notes free of their common move (two against ten years, five against thirty): steeper while the bill yield is
                       0.25 below its level of three months ago, flatter while it is 0.25 above: policy moves in long runs, forecasts lag [0.5]
  credit_ride          the oldest high-yield fund while its return above bills stands above its 200-day average, bills otherwise; one decision a
                       month, 3 cents a share a side (half a per cent here) because such funds punish quick sales: credit cycles are slow and
                       prices of bonds stale [0.8]
  credit_ride_many     the same for five kinds of illiquid credit (high yield, emerging markets, convertibles, bank loans, high-yield municipals) [0.9]
  panic_prices         stock futures against their move of the last five days, in proportion to the VIX above 10: liquidity is dear in a panic (Nagel 2012) [0.4]
  panic_prices_funds   sector and country funds against their average, the same way, once a week [0.2]
  panic_unwind         the VIX was 1.5 x its yearly average and has lost a quarter of its peak: for 63 days against what every future did in the two
                       months before the peak: forced sellers are done [0.3]
  cyclicals_by_credit  industries with a high beta against those with a low one, free of the market, while credit is above its average; the other way
                       round below it [0.2]
  quiet_birth          a break out of a three-month range that is among the narrowest quarter of three years, with a trailing 40-day exit: booms
                       start when nobody looks [0.4, part trend]
  fear_sized_stocks    stock futures, larger when the last month was calmer than the last year (Moreira, Muir 2017) [0.5, mostly stocks]
  canary_vote          ten alarms with one vote each: stocks when three quarters are quiet, notes when three quarters ring [0.7]
  cheap_puts           puts with a daily hedge while the VIX is less than a point above a forecast of the volatility to come [0.2]
  policy_map           what every future did in months of cuts, of rises and of rest, learned from the past [0.3]
  channel_country, channel_sector      the channel rule on 22 countries and on 9 sector funds [0.6, mostly stocks]
  calm_industries      volatility against its own three years: the calmest third against the third that woke up (a late sign of a boom) [0.3]
  second_book          the second list in equal parts [0.8]
  chosen_by_past       both lists: every January the rules whose own past, after stocks, bonds, trend and carry, has a t-value above 1 [0.6]

NEIGHBOURS, the third part of the table: half and double settings, the parts and the yardsticks (always held, always short) of the three rules
that looked best. They are there to attack those rules, not to pick a better setting. Its 130 tries also count the checks that are not in the
table: single credit funds and the five without each of them, the signal of the VIX future on its European sister, the curve in the 1980s,
other no-trade zones and mixtures with stocks.

======== REPAIRS (no rule changed) ========
Group one, after its first run: an option book shows returns of the size of rounding before its first trade; sized by them it was twenty times too big
at the start (put_cheap had a skew of -19). `started` begins at the first day that moves by more than 0.01%. Still needed: the simulator still gives 1e-17
on idle days, and the target_volatility of the lab would take them for its usual risk.
When the lists were joined:
  Size of funds and options in group two: its own `scaled` (halflife half a year, up to four times) is gone, `started` with the lab's target_volatility
    does it, as in group one. The lab's rule takes the larger of the last quarter and the whole life, so a book does not grow in calm years. Effect on the
    Sharpe ratio: the ten credit rules on mutual funds +0.10 to +0.20, credit_ride_etf +0.18, calls_in_boom +0.12, chosen_by_past +0.11, cheap_puts +0.10,
    drawdown_control +0.06, acceleration and fallen_and_rising -0.07, panic_rebound -0.11, the others less than 0.05. No rule on futures alone changes.
  Cost and delay of group two come from lab.stressed() alone; drawdown_control now obeys these two dials as well, before it did not.
  ride() and hold_for() were the same as hold() and hold(fresh()); same numbers. drawdown_control is the overlay dd_slope with other limits:
    the same size, its cost falls one day earlier.

======== RESULT ========
Development years, after costs, on the repaired data and engine; 173 variants tried by both groups together, 124 in the table.
run() needs a file for each of its funds and, after October 2018, the newer file of the VIX future; missing(end) names what is not there.

What the repairs changed, apart from the sizes above: the VIX future now has quotes to the end of 2018, not to 30 October. Before that day every return of
the VIX rules is the same to the last digit. The two months explain everything: vix_premium 0.97 -> 0.98 (2018: -13.6% -> -8.6%), 42 days ahead 0.91 -> 0.99, 63 days
0.96 -> 1.14, without a forecast 0.86 -> 0.80, bought only 0.79 -> 0.72, sold only 0.68 -> 0.71.

One candidate: vix_premium, Sharpe ratio 0.98 (halves 1.63 and 0.38), t 3.0 beyond the known, luck explains it with 10%. Double cost 0.71, one more day of delay 1.15.
  It meets the rules of the book, with limits that belong to it: 2008 and 2015 bring 72 of 108 points; without 2008 it has 0.69 (t 2.2), without 2015 0.77 (t 2.2), without both
  0.41 (t 1.3). 2017 and 2018 lose 7% and 9%. With the engine's old rule vx_roll_hedged among the known, t is 2.4. So it is partly a better timed old idea.
  All its neighbours earn (0.78 to 1.19 for half and double settings); the side without size (vix_premium_sign) has 0.44 and loses in the second half.
  The audit adds: 2016 to 2018 lose 14 points together (Sharpe ratio -0.45); the deepest fall so far is 32% at 10% volatility. Without the ten best days 0.74 (t 2.3). The best day of all,
  26 December 2018 (+7.1%), was earned by the S&P leg, long beside a long VIX future that fell: a hedge by past correlation is a bet of its own when the two part; without this day
  the second half has 0.27. With the chance of luck counted over 400 tries 20%, over 1500 tries 56%. The same signal with the fund VIXM against SPY, other prices altogether, has 1.05
  from June 2011 on (the rule itself on these days 0.66). Whole contracts: 1.11 with 100,000 dollars, 0.98 with 5 million (up to about 250 VIX futures).
  A crash on a day on which it is short (not in these data; estimated with a second program for the same rule): VIX future +12 and S&P -8% cost 12% of the capital in the median and 44%
  at worst (June 2014: small moves before, so a large position); +30 and -20%, like October 1987, 31% and more than everything.
No candidate, though better in the table:
  Credit funds (credit_ride_many 1.34, t 4.3; credit_ride_others 1.47, t 4.8): mutual funds follow the market days late. With the market of the last 20 days in the regression t is
  1.9 and 2.6, on monthly returns 1.8 and 2.2; on an exchange, where prices are not stale, credit_ride_etf has t 1.0. Holding them without any timing gives 1.13.
  The curve in cutting cycles (easing_2_30 0.80, easing_2_10 0.67): the second half loses. easing_steepener as written: 0.51, t 1.9.
  Cheap VIX futures of group one: vix_low_5 has 0.43 and t 2.3, but all of it is 2008: without that year -0.16, the second half loses, one more day of delay leaves 0.14, luck 37%.
What failed:
  Riding a boom: 0.65 before and 0.36 after costs in futures (boom_quiet), explained by trend. Leaders of a class: 0.47 before, 0.10 after costs. Industries 0.30, countries -0.09.
  Selling a broken boom (boom_loud -0.74, pair_burst -0.75), buying a bust (cycle_turn -0.43, fund_rebound -0.57, bust_country -0.53), going against the trends
  after a panic (-0.57): all lose, already before costs, except bust_industry (0.39 before, 0.02 after).
  The marks of Greenwood, Shleifer and You do not earn money in funds (-0.05, -0.03), a run-up in calm does not either (0.00).
  Switches between stocks and notes: 0.33 to 0.80, which is stocks and bonds; the best t is 1.8 (credit_switch).
  Bought puts lose (-0.47 to -1.08). All of a list in equal parts: first_book 0.82 (t -0.5), second_book 0.47 (t -1.9); chosen_by_past 0.95 (t 1.6).
  Drawdown control: none of the four on the mix has a better Sharpe ratio than the mix (0.73; they have 0.65 to 0.73). Of the 7 overlays on the council none had
  a smaller drawdown than the council held at the same average size all the time, and two timed it significantly badly (t -2). Less risk is had by holding less,
  not by selling after losses. (The council part is from the first run; its arena files are not here, it was not repeated.)
Look-ahead tests on the repaired junk: junk after a date reaches every variant, the three option books too, and nothing before it changes, neither returns nor decisions.
  Group one on 1999-06-30, 2003-03-31, 2008-09-30, 2009-01-15, 2011-07-29, 2011-11-30, 2015-08-20, 2015-10-09, 2018-02-02; group two on 1999-06-30, 2008-09-30, 2011-07-29,
  2015-08-20, 2018-02-02; its rules that act rarely also on 1998-10-30, 2001-10-15, 2008-01-31, 2009-01-30, 2009-06-15, 2012-01-31, 2016-02-29; the VIX rules on twelve dates,
  the candidate on eight more on which its position was not at its limit (at the limit a look ahead changes nothing and the test is blind); a planted look one day ahead was found on all eight.
  Data that end in 2016 give the same days as all data. Not covered by any of this: the overlays on the council.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab, option_data
from src.cme.alpha_lab import YEAR
from src.cme.cross_data import VX
from src.cme.data import DEV_END, SWITCH, newer_file
from src.cme.universe import CORE

# Why the credit funds are not here, and what speaks against vix_premium: see RESULT. judge() does not know the engine's own rule vx_roll_hedged.
CANDIDATES: dict[str, str] = {
    "vix_premium": "VIX future minus a forecast of the VIX 31 sessions ahead (regression on the index, its month and its year, refitted every month on past data): "
                   "one unit of risk short for every 1.5 points too dear, long when too cheap, two units at most, hedged with the S&P future by their past correlation"}
TRIED = 173                          # both groups together: 43 of the first (36 rules, 7 overlays on the council), 130 of the second

# markets of group one
CLASSES = {"EQUITY": "ES NQ YM RTY EMD", "RATES": "ZT ZF ZN TN ZB UB", "FX": "6A 6B 6C 6E 6J 6S 6N 6M 6L", "METALS": "GC SI HG PL PA",
           "ENERGY": "CL NG RB HO", "GRAINS": "ZC ZW KE ZS ZM ZL ZO ZR", "MEATS": "HE LE GF"}         # without the money-market contracts: no risk to speak of
CLASS = {s: c for c, t in CLASSES.items() for s in t.split()}
COMMODITY = [s for s, c in CLASS.items() if c in ("METALS", "ENERGY", "GRAINS", "MEATS")]
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY SMH IBB XBI ITB KRE XME XOP OIH GDX IYR IYT IYZ TAN URA PBW IGV".split()
COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWT EWU EWW EWY EWZ EZA FXI TUR EPI THD EIDO ECH EPU".split()
FUNDS = SECTORS + COUNTRIES          # those that Yahoo still has: dead ones (coal, Russia) are missing
SIZE_COST = 0.0010                   # cost of taking a whole mix of futures from nothing to full size, share of capital
# markets of group two
INDUSTRIES = ("FSAVX FSRBX FBIOX FSLBX FSCHX FDCPX FSHOX FSCPX FDFAX FSVLX FSDAX FSENX FSLEX FIDSX FSAGX FSPHX FSHCX FSPCX FBSOX FDLSX FSDPX FSMEX FBMPX FNARX FPHAX FSRPX "
              "FSELX FSCSX FSPTX FSTCX FSRFX FSUTX FWRLX").split()
OLD_COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW EWY EWT EWZ EZA FXI".split()
ALL_CLASS = {c.sym: c.cls for c in CORE}
ALL_COMMODITIES = [s for s, g in ALL_CLASS.items() if g in ("ENERGY", "GRAINS", "METALS", "MEATS")]
OLD_SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
CREDIT = {"VWEHX": "high yield", "FNMIX": "emerging markets", "FCVSX": "convertibles", "FFRHX": "bank loans", "PRFHX": "high-yield municipals"}
CREDIT_OTHERS = "FAGIX SPHIX PRHYX FHYTX FAHYX PREMX GMCDX CNSAX VWAHX".split()         # younger funds of the same kinds: does the rule need its own five?
CREDIT_ETF = "HYG EMB CWB BKLN HYD".split()                                             # the same kinds on an exchange, where prices are not stale
START = "1990-01-01"


# ------------------------------------------------------------------------------------------------ small tools of both groups (all known at the close of their day)
def hold(start: pd.DataFrame, stop: pd.DataFrame, days: int = 10**9) -> pd.DataFrame:
    """1 from a day with `start` until `stop` or for `days` days; a new start sets the clock back. stop wins."""
    s, e = start.to_numpy(bool), stop.to_numpy(bool)
    out, left = np.zeros(s.shape), np.zeros(s.shape[1], np.int64)
    for t in range(len(s)):
        left = np.where(e[t], 0, np.where(s[t], days, np.maximum(left - 1, 0)))
        out[t] = left > 0
    return pd.DataFrame(out, start.index, start.columns)


def fresh(x):
    """The first day of every stretch of true days."""
    return x & ~x.shift(fill_value=False)


def first_of(days: pd.DatetimeIndex, period: str) -> pd.Series:
    """True on the first session of a week ("W") or month ("M"): known on the day itself, and later data never change it."""
    p = pd.Series(days.to_period(period), index=days)
    return p != p.shift()


def held(x: pd.DataFrame, when: pd.Series) -> pd.DataFrame:
    """Values of the decision days only, kept until the next one."""
    return x.fillna(0.0)[when.reindex(x.index, fill_value=False)].reindex(x.index).ffill().fillna(0.0)


def sma(x, n: int):
    return x.rolling(n, min_periods=n).mean()


def run_of(path: pd.DataFrame, n: int) -> pd.DataFrame:
    """Move over n sessions in normal moves of that time (the path is in daily standard deviations)."""
    return (path - path.shift(n)) / n**0.5


def thirds(x: pd.DataFrame, least: int = 6) -> pd.DataFrame:
    """+1 for the best third of a row, -1 for the worst."""
    q = x.rank(axis=1, pct=True)
    return ((q > 2 / 3).astype(float) - (q <= 1 / 3).astype(float)).where(x.notna().sum(axis=1) >= least, 0.0)


def sup_adf(y: pd.DataFrame, windows=(52, 78, 104, 130, 156, 208)) -> pd.DataFrame:
    """Explosive root: the largest t-value of b in dy = a + b y(-1) + c dy(-1) over windows that end today. On random walks it is above 0.5
    on 5% of the days; a large value means that the path runs away from where it was, faster and faster."""
    y = y - y.bfill().iloc[0]
    d, x1, x2 = y.diff(), y.shift(), y.diff().shift()
    ok = d.notna() & x1.notna() & x2.notna()
    d, x1, x2 = d.where(ok), x1.where(ok), x2.where(ok)
    best = None
    for n in windows:
        m = lambda q: q.rolling(n, min_periods=n).mean()                                 # noqa: E731, B023
        a, b, c = m(x1), m(x2), m(d)
        s11, s22, s12 = m(x1 * x1) - a * a, m(x2 * x2) - b * b, m(x1 * x2) - a * b
        s1, s2, sd = m(x1 * d) - a * c, m(x2 * d) - b * c, m(d * d) - c * c
        det = s11 * s22 - s12**2
        g, h = (s22 * s1 - s12 * s2) / det, (s11 * s2 - s12 * s1) / det
        t = g / ((sd - g * s1 - h * s2).clip(lower=1e-18) / (n - 3) * s22 / det) ** 0.5
        best = t if best is None else best.where(best > t, t).where(best.notna(), t)
    return best


def total_return(ticker: str, end: str) -> pd.Series:
    d = lab.yahoo(ticker, end)
    return ((d["close"] + d["dividend"]) / d["close"].shift() - 1).iloc[1:]


def started(net: pd.Series) -> pd.Series:
    """Sized from the first trade on (rounding before it is no risk), by the lab's rule; the first 40 days with a profit or loss have no size yet."""
    net = net[(net.abs() > 1e-4).cumsum() > 0]
    return lab.target_volatility(net).clip(-0.2, 0.2)


# ------------------------------------------------------------------------------------------------ GROUP ONE: building blocks
def base(end: str) -> dict[str, pd.DataFrame]:
    """price, chg, carry, ok of the panel; sd = daily risk in points, z = move in units of the risk known before, line = sum of z, roll = yearly yield / yearly risk."""
    p = lab.prices(end)
    ok = p["ok"].eq(1)
    chg = p["chg"].where(ok)
    sd = (chg**2).ewm(span=63, min_periods=40, ignore_na=True).mean() ** 0.5
    sd = sd.ffill(limit=10).where(lambda x: x > 0)
    z = (chg / sd.shift()).clip(-8, 8)
    return {**p, "chg": chg, "sd": sd, "z": z, "line": z.fillna(0).cumsum().where(sd.notna()),
            "roll": (p["carry"] / (sd * YEAR**0.5)).rolling(20, min_periods=5).mean()}


def balanced(x: pd.DataFrame) -> pd.DataFrame:
    """Every class the same say, whatever its number of markets. 10 = one unit of risk."""
    n = pd.Series({c: sum(CLASS.get(s) == c for s in x) for c in CLASSES})
    return x.mul([10.0 / n[CLASS[s]] ** 0.5 for s in x], axis=1)


def corr_with(z: pd.DataFrame, to: str, days: int) -> pd.DataFrame:
    five = z.fillna(0).rolling(5).sum()
    return five.rolling(days, min_periods=days // 2).corr(five[to]).where(z.notna().rolling(days).sum() > days // 2)


def panic_over(vix: pd.Series, level: float = 30.0, fall: float = 1 / 3, window: int = 63) -> pd.Series:
    """The day on which the VIX is first a third below a peak above 30."""
    peak = vix.rolling(window, min_periods=20).max()
    calm = (peak > level) & (vix < peak * (1 - fall))
    return fresh(calm)


# ------------------------------------------------------------------------------------------------ futures books
def paid_hedge(b: dict, days: int = 504, trend: bool = False) -> pd.DataFrame:
    s = list(CLASS)
    c = corr_with(b["z"], "ES", days)[s]
    side = -np.sign(c).where(c.abs() > 0.1, 0.0)
    want = side * (c.abs().clip(upper=0.5) / 0.5) * (side * b["roll"][s] > 0)
    if trend:
        want = want * (side * b["line"][s].diff(126) > 0)
    return balanced(want).drop(columns=CLASSES["EQUITY"].split())


def vix_forecast(vix: pd.Series, ahead: int = 30, first: int = 1000) -> pd.Series:
    """The VIX `ahead` trading days on: log VIX on its level and its average of a year, coefficients from the past only, new every 63 days."""
    y = np.log(vix.ffill())
    X = pd.DataFrame({"one": 1.0, "now": y, "mean": y.rolling(YEAR).mean()})
    goal, out = y.shift(-ahead), pd.Series(np.nan, vix.index)
    for t in range(first, len(y), 63):
        a = X.iloc[: t - ahead].assign(goal=goal.iloc[: t - ahead]).dropna()          # goals known at the close of day t - 1
        if len(a) < 500:
            continue
        coef = np.linalg.lstsq(a[["one", "now", "mean"]].to_numpy(), a["goal"].to_numpy(), rcond=None)[0]
        out.iloc[t : t + 63] = X.iloc[t : t + 63].to_numpy() @ coef
    return np.exp(out)


def vix_low(b: dict, margin: float = 0.0, ahead: int = 30) -> pd.Series:
    v, f = b["price"]["VX"].where(b["ok"]["VX"].eq(1)).ffill(limit=5), vix_forecast(b["price"]["_VIX"], ahead)
    return ((v / f - 1) < -margin).astype(float).where(v.notna() & f.notna())


def boom(b: dict) -> dict[str, pd.DataFrame]:
    s = list(CLASS)
    line, sd = b["line"][s], b["sd"][s]
    adj = b["chg"][s].fillna(0).cumsum()
    year = line.diff(252) / 252**0.5
    louder = sd / sd.shift(252)
    fast = adj.rolling(50).mean()
    quiet = np.sign(year) * ((year.abs() > 1) & (louder <= 1.0))
    loud = (year > 1) & (louder > 1.25)
    armed = loud.rolling(63, min_periods=1).max().eq(1)
    broken = (adj < fast) & (adj.shift() >= fast.shift())
    return {"boom_quiet": balanced(quiet.astype(float)), "boom_loud": balanced(-hold(armed & broken, adj > fast, 63))}


def pairs(b: dict) -> dict[str, pd.DataFrame]:
    """The line of a market against the average line of its class; the trade is the market against equal parts of the others."""
    ride, burst = {}, {}
    for c, t in CLASSES.items():
        s = t.split()
        z = b["z"][s]
        n = z.notna().sum(axis=1)
        rel = z.sub(z.mean(axis=1), axis=0).where(n >= 3)
        rel = rel / rel.rolling(252, min_periods=126).std().shift()                # in units of its own risk
        line = rel.fillna(0).cumsum()
        far, m = line.diff(252) / 252**0.5, line.rolling(100).mean()
        up, down = far > 1, far < -1
        r = hold(up & (line > m), line < m) - hold(down & (line < m), line > m)
        was_up, was_down = up.rolling(126, min_periods=1).max().eq(1), down.rolling(126, min_periods=1).max().eq(1)
        cross_down, cross_up = (line < m) & (line.shift() >= m.shift()), (line > m) & (line.shift() <= m.shift())
        x = hold(was_down & cross_up, line < m, 126) - hold(was_up & cross_down, line > m, 126)
        for out, p in ((ride, r), (burst, x)):
            p = p.where(z.notna(), 0.0)
            net = p.sub(p.mean(axis=1), axis=0).where(z.notna(), 0.0)              # as much risk long as short inside the class
            out.update({k: net[k] for k in s})
    return {"pair_ride": balanced(pd.DataFrame(ride)), "pair_burst": balanced(pd.DataFrame(burst))}


def panics(b: dict) -> dict[str, pd.DataFrame]:
    s = list(CLASS)
    over = panic_over(b["price"]["_VIX"])
    es = hold(over.to_frame("ES"), (~over & False).to_frame("ES"), 63) * 10
    against = -np.sign(b["line"][s].diff(63)) * np.minimum(b["line"][s].diff(63).abs() / 63**0.5, 1.5)
    frozen = against.where(over, axis=0).ffill(limit=41).fillna(0.0)               # the moves up to that day, kept for 42 days
    return {"panic_end": es, "crisis_unwind": balanced(frozen)}


def cycle_turn(b: dict) -> pd.DataFrame:
    adj = b["chg"][COMMODITY].fillna(0).cumsum()
    lo, hi = adj.rolling(1260, min_periods=756).min(), adj.rolling(1260, min_periods=756).max()
    place = ((adj - lo) / (hi - lo)).where(b["sd"][COMMODITY].notna())
    turn = b["roll"][COMMODITY].diff(126)                                          # half a year ago to today
    turn = turn - turn.rolling(YEAR, min_periods=126).mean()
    return balanced(((place < 1 / 3) & (turn > 0)).astype(float) - ((place > 2 / 3) & (turn < 0)).astype(float))


def absorption(z: pd.DataFrame, days: int = 250, parts: float = 0.2) -> pd.Series:
    """Share of the variance of all markets that the first fifth of their common forces explain, every fifth day."""
    out = pd.Series(np.nan, z.index)
    v = z.fillna(0).to_numpy()
    here = z.notna().rolling(days).mean().to_numpy() > 0.8
    for t in range(days, len(z), 5):
        k = here[t]
        if k.sum() >= 10:
            e = np.linalg.eigvalsh(np.corrcoef(v[t - days + 1 : t + 1, k].T))[::-1]
            out.iloc[t] = e[: max(1, round(parts * k.sum()))].sum() / k.sum()
    return out.ffill()


def turbulence(z: pd.DataFrame, days: int = 750) -> pd.Series:
    """Distance of the day's moves from the usual ones, by the covariances of the three years before (new every 21 days)."""
    out, v = pd.Series(np.nan, z.index), z.fillna(0).to_numpy()
    here = z.notna().rolling(days).mean().to_numpy() > 0.8
    for t in range(days, len(z), 21):
        k = here[t - 1]
        if k.sum() >= 10:
            c = np.cov(v[t - days : t, k].T)
            inv = np.linalg.inv(0.8 * c + 0.2 * np.diag(np.diag(c)))
            q = v[t : t + 21][:, k]
            out.iloc[t : t + 21] = np.einsum("ij,jk,ik->i", q, inv, q) / k.sum()
    return out


def notes_when(bad: pd.Series, known: pd.Series) -> pd.DataFrame:
    bad = bad.astype(float).where(known)
    return pd.DataFrame({"ES": 10 * (1 - bad), "ZF": 10 * bad})


def fragile(b: dict, days: int = 250, level: float = 1.0) -> tuple[pd.Series, pd.Series]:
    a = absorption(b["z"][list(CLASS)], days)
    jump = (a.rolling(15).mean() - a.rolling(YEAR).mean()) / a.rolling(YEAR).std()
    return jump > level, jump.notna()


SHIELDS = {"ZN": 1, "6J": 1, "6S": 1, "GC": 1, "HG": -1, "6A": -1}


def cheapest_shield(b: dict) -> pd.DataFrame:
    side = pd.Series(SHIELDS)
    score = (b["roll"][list(SHIELDS)] - corr_with(b["z"], "ES", YEAR)[list(SHIELDS)]) * side
    best = score.eq(score.max(axis=1), axis=0).astype(float) * side * 10
    best = best.where(score.notna().any(axis=1), axis=0)[np.arange(len(score)) % 21 == 0].reindex(score.index).ffill()
    return best.assign(ES=best["ZN"] * 0 + 10)


def crisis_trend(b: dict) -> pd.DataFrame:
    s = [k for k in CLASS if CLASS[k] != "EQUITY"] + ["ES"]
    c = corr_with(b["z"], "ES", 504)[s]
    side = -np.sign(c).where(c.abs() > 0.1, 0.0)
    return balanced(side * (side * b["line"][s].diff(126) > 0))


def second(b: dict, end: str) -> dict[str, pd.DataFrame]:
    low = vix_low(b)
    z = b["z"]
    five = z[["VX", "ES"]].fillna(0).rolling(5).sum()
    beta = (five["VX"].rolling(YEAR, min_periods=126).cov(five["ES"]) / five["ES"].rolling(YEAR, min_periods=126).var()).clip(-1.5, 0)
    over = panic_over(b["price"]["_VIX"]).to_frame("VX")
    storm = -10 * hold(over, over & False, 63).where(b["ok"]["VX"].eq(1).cumsum() > 0)
    bad, known = fragile(b)
    line = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in SECTORS}).reindex(b["z"].index).ffill(limit=5)
    mean = line.rolling(200).mean()
    broad = (line > mean).sum(axis=1) / mean.notna().sum(axis=1).where(lambda n: n >= 9)
    es = b["chg"]["ES"].fillna(0).cumsum()
    near = (es.rolling(YEAR).max() - es) < 0.03 * b["price"]["ES"]
    return {"vix_low_20": pd.DataFrame({"VX": 10 * vix_low(b, ahead=20)}), "vix_low_60": pd.DataFrame({"VX": 10 * vix_low(b, ahead=60)}),
            "vix_low_5": pd.DataFrame({"VX": 10 * vix_low(b, 0.05)}), "vix_low_hedged": pd.DataFrame({"VX": 10 * low, "ES": -10 * low * beta}),
            "vix_after_storm": storm, "cheapest_shield": cheapest_shield(b), "crisis_trend": crisis_trend(b),
            "fragile_pure": pd.DataFrame({"ES": -10.0 * bad, "ZF": 10.0 * bad}).where(known, axis=0),
            "fragile_fast": notes_when(*fragile(b, 120)), "fragile_half": notes_when(*fragile(b, level=0.5)),
            "narrow_boom": notes_when(near & (broad < 0.5), broad.notna())}


def regimes(b: dict) -> dict[str, pd.DataFrame]:
    z = b["z"][list(CLASS)]
    t = turbulence(z).ewm(span=10).mean()
    rank = t.rolling(756, min_periods=YEAR).rank(pct=True)
    return {"fragile": notes_when(*fragile(b)), "strange_days": notes_when(rank > 0.8, rank.notna())}


# ------------------------------------------------------------------------------------------------ drawdown control
def mix(b: dict, end: str) -> pd.Series:
    """A plain trend and carry book with equal weights: average sign of four trends, and the roll yield."""
    s = list(CLASS)
    trend = sum(np.sign(b["line"][s].diff(n)) for n in (32, 64, 126, 252)) / 4 * 10
    carry = (b["roll"][s] * 10).clip(-20, 20)
    r = [lab.futures(x, end, direct=False)["net"] for x in (trend, carry)]
    return lab.target_volatility((r[0] + r[1]) / 2)


def depth(r: pd.Series) -> pd.Series:
    eq = r.fillna(0).cumsum()
    return eq.cummax().clip(lower=0) - eq


def dd_half(r: pd.Series, out: float = 0.08, back: float = 0.04) -> pd.Series:
    d, size, now = depth(r).to_numpy(), np.ones(len(r)), 1.0
    for t in range(len(d)):
        now = 0.5 if d[t] > out else 1.0 if d[t] < back else now
        size[t] = now
    return pd.Series(size, r.index)


def dd_slope(r: pd.Series, floor: float = 0.25, deep: float = 0.15) -> pd.Series:
    return (1 - (1 - floor) * depth(r) / deep).clip(lower=floor)


def crowd_cut(b: dict) -> pd.Series:
    z = b["z"][list(CLASS)]
    v, n = z.to_numpy(), pd.Series(np.nan, z.index)
    for t in range(60, len(z), 5):
        w = v[t - 59 : t + 1]
        w = w[:, np.isfinite(w).mean(0) > 0.8]
        if w.shape[1] >= 10:
            n.iloc[t] = np.abs(np.corrcoef(np.nan_to_num(w).T)[np.triu_indices(w.shape[1], 1)]).mean()
    n = n.ffill()
    return 1 - 0.5 * (n.rolling(1260, min_periods=504).rank(pct=True) > 0.8)


def panic_cut(b: dict) -> pd.Series:
    over = panic_over(b["price"]["_VIX"]).to_frame("x")
    return 1 - 0.5 * hold(over, over & False, 42)["x"]


def overlay(r: pd.Series, size: pd.Series) -> pd.Series:
    """The size decided at the close of day t is traded at the next close and earns from the day after."""
    s = size.reindex(r.index).ffill().fillna(1.0).shift(1 + lab._stress["delay"]).fillna(1.0)
    return s.shift().fillna(1.0) * r - s.diff().abs().fillna(0) * SIZE_COST * lab._stress["cost"]


# ------------------------------------------------------------------------------------------------ funds
def volume(ticker: str, end: str) -> pd.Series:
    """Shares traded a day, from the same answer of Yahoo that yahoo() has stored (splits are in it already)."""
    from src.cme.option_data import raw_folder
    q = json.loads((raw_folder() / (ticker.replace("^", "_").replace("=", "_") + ".json")).read_bytes())["chart"]["result"][0]
    day = pd.DatetimeIndex(pd.to_datetime(q["timestamp"], unit="s", utc=True).tz_convert(q["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    v = pd.Series(np.array(q["indicators"]["quote"][0]["volume"], float), day)
    v = v[~v.index.duplicated(keep="last")].sort_index().loc[:end]
    return lab._spoil(v.to_frame("v"), 0.3)["v"]


def fund_table(end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Total-return lines and dollars traded, on the days of SPY."""
    spy = lab.yahoo("SPY", end)
    line, dollars = {}, {}
    for t in ["SPY", *FUNDS]:
        d = lab.yahoo(t, end)
        line[t] = total_return(t, end).reindex(d.index).fillna(0.0).add(1).cumprod().reindex(spy.index)
        dollars[t] = (d["close"] * volume(t, end).reindex(d.index)).reindex(spy.index)
    return pd.DataFrame(line), pd.DataFrame(dollars)


def against_spy(side: pd.DataFrame, line: pd.DataFrame, end: str) -> pd.Series:
    """Equal risk per fund (1% of daily risk shared by at least five), SPY against it by the beta of a year; weekly changes, so that costs stay low."""
    r = line.pct_change(fill_method=None)
    risk = r.rolling(63).std()
    beta = (r[list(side)].rolling(YEAR, min_periods=126).cov(r["SPY"])).div(r["SPY"].rolling(YEAR, min_periods=126).var(), axis=0)
    w = side.div(np.maximum(side.abs().sum(axis=1), 5), axis=0) * (0.01 / risk[list(side)])
    w = w.clip(-0.5, 0.5).fillna(0.0)
    w["SPY"] = -(w * beta).sum(axis=1)
    week = np.arange(len(w)) % 5 == 0
    net = lab.funds(w[week & (np.arange(len(w)) > YEAR)], end)["net"]
    return started(net)


def fund_books(end: str) -> dict[str, pd.Series]:
    line, dollars = fund_table(end)
    r = np.log(line).diff()
    lead = (np.log(line).diff(504)).sub(np.log(line["SPY"]).diff(504), axis=0)[FUNDS]
    half = np.log(line).diff(126).sub(np.log(line["SPY"]).diff(126), axis=0)[FUNDS]
    vol = r.rolling(126).std()[FUNDS]
    louder = vol / vol.shift(252)
    busy = (dollars.rolling(63).mean() / dollars.rolling(504).mean()).pipe(lambda x: x.div(x["SPY"], axis=0))[FUNDS]
    run_up = lead > np.log(1.3)
    wild = run_up & (louder > 1) & (busy > 1) & (half > lead / 4)                  # the last half year brought more than its quarter
    fast = line[FUNDS] < line[FUNDS].rolling(50).mean()
    short_vol = r.rolling(21).std()[FUNDS]
    bust = (line[FUNDS] < 0.6 * line[FUNDS].rolling(756, min_periods=YEAR).max()) & (short_vol < 2 / 3 * short_vol.rolling(126).max()) & ~fast
    sides = {"fund_calm": (run_up & (louder <= 1)).astype(float),
             "fund_wild": -hold(wild.rolling(63, min_periods=1).max().eq(1) & fast, ~fast & ~wild, 63) * fast,
             "fund_wild_only": -wild.astype(float),
             "fund_rebound": hold(fresh(bust), bust & False, 126)}
    return {k: against_spy(v.astype(float), line, end) for k, v in sides.items()}


PUTS = """put_cheap: legs=+1P:d25 dte=60 exit=21 if=vrp<0 ; put_spread_storm: legs=+1P:d40,-1P:d15 dte=45 exit=14 while=ts>100 ;
backspread: legs=-1P:d45,+2P:d20 dte=60 exit=21 if=ts<95""".replace("\n", " ")


def group_one(end: str) -> pd.DataFrame:
    b = base(end)
    low = vix_low(b)
    tables = {"paid_hedge": paid_hedge(b), "paid_hedge_1y": paid_hedge(b, 252), "paid_hedge_trend": paid_hedge(b, trend=True),
              "vix_low": pd.DataFrame({"VX": 10 * low}), "vix_low_stocks": pd.DataFrame({"VX": 10 * low, "ES": low * 0 + 10}),
              **boom(b), **pairs(b), **panics(b), "cycle_turn": cycle_turn(b), **regimes(b), **second(b, end)}
    out = {k: lab.futures(t, end)["net"] for k, t in tables.items()}
    m = mix(b, end)
    out["mix"] = m
    out |= {k: overlay(m, s) for k, s in (("dd_half", dd_half(m)), ("dd_slope", dd_slope(m)), ("crowd_cut", crowd_cut(b)), ("panic_cut", panic_cut(b)))}
    out |= fund_books(end)
    puts = lab.options(PUTS, "SPY", end)
    out |= {k: started(puts[k]) for k in puts}
    return pd.DataFrame(out).sort_index().loc[:end]


def council(name: str = "council_equal") -> pd.DataFrame:
    """The overlays on the finished council (python -m src.cme league, arena) against the council held at the same average size all the time."""
    from src.cme import engine
    from src.cme.data import OUT
    r = engine.read_series(OUT / "league_arena_net.csv").loc[:DEV_END, name]
    r, b = r[r.ne(0).cumsum() > 0], base(DEV_END)
    sizes = {"plain": r * 0 + 1, "dd_half 4/2": dd_half(r, 0.04, 0.02), "dd_half 6/3": dd_half(r, 0.06, 0.03), "dd_half 8/4": dd_half(r), "dd_slope 7": dd_slope(r, deep=0.07),
             "dd_slope 15": dd_slope(r), "crowd_cut": crowd_cut(b), "panic_cut": panic_cut(b)}
    rows = {}
    for k, s in sizes.items():
        o, m = overlay(r, s), s.reindex(r.index).ffill().fillna(1.0).mean()
        d, half = o - m * r, len(o) // 2
        ratio = lambda x: x.mean() / x.std() * YEAR**0.5      # noqa: E731
        rows[k] = {"size": m, "sharpe": ratio(o), "half1": ratio(o.iloc[:half]), "half2": ratio(o.iloc[half:]), "drawdown": depth(o).max(), "drawdown_same_size": depth(r * m).max(),
                   "t_of_timing": d.mean() / d.std() * len(d) ** 0.5 if d.std() > 1e-9 else 0.0}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------ GROUP TWO: data of one run
class Funds:
    """A set of funds against a benchmark (a ticker, or None = the average of the set)."""

    def __init__(self, names: list[str], bench: str | None, end: str, cost: float = 1.0):
        self.bench, self.end, self.cost = bench, end, cost
        self.r = pd.DataFrame({t: total_return(t, end) for t in names})
        self.m = self.r.mean(axis=1) if bench is None else total_return(bench, end)
        self.r = self.r.reindex(self.m.index)
        beta = self.r.ewm(span=252, min_periods=126).cov(self.m).div(self.m.ewm(span=252, min_periods=126).var(), axis=0)
        self.beta = beta.clip(0.2, 2.5)
        rest = self.r - self.beta.shift().mul(self.m, axis=0)
        self.vol = (rest**2).ewm(span=63, min_periods=60).mean() ** 0.5
        self.z = (rest / self.vol.shift()).clip(-8, 8)
        self.path = self.z.fillna(0.0).cumsum().where(self.z.notna().cummax())
        self.own = (self.r**2).ewm(span=63, min_periods=60).mean() ** 0.5                 # total volatility
        self.level = self.r.fillna(0.0).add(1).cumprod().where(self.r.notna().cummax())
        self.week, self.month = first_of(self.r.index, "W"), first_of(self.r.index, "M")

    def trade(self, units: pd.DataFrame, when: pd.Series, hedged: bool = True, risk: pd.DataFrame | None = None) -> pd.Series:
        """Net return of `units` of risk per fund. The size falls when more than four bets are open, so that the sum stays about one unit."""
        w = units * 0.10 / YEAR**0.5 / (self.vol if risk is None else risk)
        w = w.div(units.abs().sum(axis=1).clip(lower=4.0) ** 0.5, axis=0).fillna(0.0)
        if hedged:
            b = (w * self.beta).sum(axis=1)
            if self.bench:
                w[self.bench] = -b
            else:
                live = self.path.notna()
                w = w - live.div(live.sum(axis=1).clip(lower=1), axis=0).mul(b, axis=0)
        w = held(w, when).loc[START:]
        w = w[w.ne(w.shift()).any(axis=1)]                                             # a row only where something changes
        return started(lab.funds(w, self.end, cost=self.cost)["net"])


class Data:
    """Everything the rules read, once per run."""

    def __init__(self, end: str):
        self.end = end
        p = lab.prices(end)
        self.price, self.days, self.quoted = p["price"], p["price"].index, p["ok"] == 1
        self.syms = [s for s in ALL_CLASS if s in p["price"]]
        self.live = (self.quoted.cumsum() > YEAR) & (self.quoted.rolling(6, min_periods=1).max() > 0)      # as in derive() of the engine, without its test of the costs
        z, sig, carry = {}, {}, {}
        for s in [*self.syms, "VX"]:
            on = p["ok"][s] == 1
            c = p["chg"][s][on]
            v = 0.7 * (c**2).ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * (c**2).ewm(span=2520, min_periods=40).mean() ** 0.5
            z[s], sig[s] = (c / v.shift()).clip(-8, 8), v
            carry[s] = (p["carry"][s][on].ffill(limit=130) / (v * YEAR**0.5)).ewm(span=20).mean()
        on_days = lambda q: pd.DataFrame(q).reindex(self.days)                           # noqa: E731
        self.z, self.sig, self.carry = on_days(z), on_days(sig).ffill(limit=5), on_days(carry).ffill(limit=5)
        self.path = self.z.fillna(0.0).cumsum().where(self.z.notna().cummax())
        self.points = p["chg"][self.syms].cumsum()
        self.week, self.month = first_of(self.days, "W"), first_of(self.days, "M")
        self.industry = Funds(INDUSTRIES, "VFINX", end, 5.0)
        self.country, self.sector = (Funds(names, None, end) for names in (OLD_COUNTRIES, OLD_SECTORS))

    def gauge(self, name: str) -> pd.Series:
        return self.price[name].ffill()

    def on(self, x: pd.Series) -> pd.Series:
        """A series of another calendar on the days of the futures: the last value that was known."""
        return x.reindex(x.index.union(self.days)).ffill().reindex(self.days)

    def forecasts(self, f: pd.DataFrame) -> pd.Series:
        return lab.futures(f, self.end, direct=False)["net"]

    def units(self, x: dict[str, pd.Series | float] | pd.DataFrame) -> pd.Series:
        """Net return of positions in units of risk; a market that does not exist yet is left out."""
        return lab.futures(10 * pd.DataFrame(x, index=self.days), self.end)["net"]

    def spread(self, *legs: tuple[pd.Series, str, str]) -> pd.Series:
        """Net return of pairs (units, long, short), each free of the common move of its legs. The simulator trades a market only after a year of
        quotes, and would hold the other leg alone until then; so a pair waits for both, and a market that no pair wants is missing, not zero
        (at zero a small rest may stay)."""
        x = pd.DataFrame(np.nan, self.days, sorted({m for leg in legs for m in leg[1:]}))
        for units, a, b in legs:
            both = units.where(self.live[a] & self.live[b])
            x[a] = x[a].add(both, fill_value=0.0)
            x[b] = x[b].sub(both * past_correlation(self, a, b), fill_value=0.0)
        return self.units(x)

    def switch(self, stocks: pd.Series) -> pd.Series:
        """The share `stocks` (0 .. 1, missing = out) in the S&P future, the rest in five-year notes."""
        return self.units({"ES": stocks, "ZF": 1 - stocks})


# ------------------------------------------------------------------------------------------------ industries and countries
def ride_boom(g: Funds, k: float = 1.0, high: float = 1.0) -> pd.DataFrame:
    m = sma(g.path, int(100 * k))
    return hold((run_of(g.path, int(252 * k)) > high) & (g.path > m), g.path < m)


def boom_industry(d: Data) -> pd.Series:
    return d.industry.trade(ride_boom(d.industry), d.industry.week)


def boom_country(d: Data) -> pd.Series:
    return d.country.trade(ride_boom(d.country), d.country.week)


def boom_industry_late(d: Data) -> pd.Series:
    g = d.industry
    half, m = run_of(g.path, 126), sma(g.path, 200)
    signs = (g.own > 1.2 * g.own.shift(252)).astype(int) + (half > half.shift(126)).astype(int) + (g.path - m > 126**0.5).astype(int)
    up = run_of(g.path, 504) > 1.0
    good = hold(up & (signs < 2) & (g.path > sma(g.path, 100)), (g.path < sma(g.path, 100)) | (signs >= 2))
    froth = (up & (signs >= 2)).rolling(63, min_periods=1).max() > 0
    broken = g.path < sma(g.path, 50)
    return g.trade(good - hold(fresh(froth & broken), ~broken, 126), g.week)


def acceleration(d: Data) -> pd.Series:
    half = run_of(d.industry.path, 126)
    return d.industry.trade(thirds(half - half.shift(126)), d.industry.month)


def momentum_yardstick(d: Data) -> pd.Series:
    return d.industry.trade(thirds(run_of(d.industry.path, 252)), d.industry.month)


def bust(g: Funds) -> pd.DataFrame:
    top, m = g.path.rolling(756, min_periods=252).max(), sma(g.path, 200)
    return hold(fresh((g.path < top - 1.5 * YEAR**0.5) & (g.path > m) & (g.own < 0.75 * g.own.rolling(252, min_periods=126).max())), g.path < m, 252)


def bust_industry(d: Data) -> pd.Series:
    return d.industry.trade(bust(d.industry), d.industry.week)


def bust_country(d: Data) -> pd.Series:
    return d.country.trade(bust(d.country), d.country.week)


def stocks_recover(m: pd.Series) -> pd.Series:
    """True for 63 days after the benchmark was 15% below its high and its volatility has come down by a quarter."""
    level, v = m.add(1).cumprod(), m.rolling(21).std()
    low = (level / level.rolling(252, min_periods=60).max() - 1).rolling(63, min_periods=1).min() <= -0.15
    calm = v <= 0.75 * v.rolling(126, min_periods=60).max()
    x = (low & calm).to_frame()
    return hold(fresh(x), ~x & False, 63).iloc[:, 0]


def panic_rebound(d: Data) -> pd.Series:
    g = d.industry
    year = g.level / g.level.shift(252) - 1
    return g.trade(-thirds(year).mul(stocks_recover(g.m), axis=0), g.week, hedged=False, risk=g.own)


def narrow_boom_industry(d: Data) -> pd.Series:
    g = d.industry
    above = (g.level > sma(g.level, 200)).astype(float).where(sma(g.level, 200).notna())
    s = g.m.add(1).cumprod()
    return d.switch(d.on(((above.mean(axis=1) >= 0.5) & (s > sma(s, 200))).astype(float)))


def money_canary(d: Data) -> pd.Series:
    x = d.industry.path[["FSLBX", "FSRBX"]]
    return d.switch(d.on((x > sma(x, 200)).mean(axis=1)))


def exuberance(path: pd.DataFrame, week: pd.Series, weeks: int = 52, high: float = 0.5) -> pd.DataFrame:
    x = path[week]
    return (np.sign(x - x.shift(weeks)) * (sup_adf(x) > high)).reindex(path.index).ffill(limit=5).fillna(0.0)


def exuberance_industry(d: Data) -> pd.Series:
    return d.industry.trade(exuberance(d.industry.path, d.industry.week), d.industry.week)


def channel(level: pd.DataFrame, r: pd.DataFrame, fast: int = 20, slow: int = 40) -> pd.DataFrame:
    """In at the lower one of two upper bands (highest close, average + 2 average ranges), out below a stop that only rises."""
    ranges = lambda n: 2 * 1.4 * level.diff().abs().rolling(n).mean()                    # noqa: E731
    up = np.minimum(level.rolling(fast).max(), level.ewm(span=fast).mean() + ranges(fast)).shift().to_numpy()
    low = np.maximum(level.rolling(slow).min(), level.ewm(span=slow).mean() - ranges(slow)).shift().to_numpy()
    p, out = level.to_numpy(), np.zeros(level.shape)
    for j in range(p.shape[1]):
        stop = np.nan
        for t in range(1, len(p)):
            if np.isnan(stop):
                if p[t, j] >= up[t, j]:
                    stop = low[t, j]
            else:
                stop = np.fmax(stop, low[t, j])
                if p[t, j] <= stop:
                    stop = np.nan
            out[t, j] = not np.isnan(stop)
    return pd.DataFrame(out, level.index, level.columns)


def channel_industry(d: Data) -> pd.Series:
    return channel_funds(d.industry)


def fallen_and_rising(d: Data) -> pd.Series:
    g = d.country
    slow, quick = run_of(g.path, 1260).rank(axis=1, pct=True), run_of(g.path.shift(21), 231).rank(axis=1, pct=True)
    return g.trade(thirds((quick - slow).where(slow.notna())), g.month)


# ------------------------------------------------------------------------------------------------ futures
def scarce_boom(d: Data) -> pd.Series:
    c = ALL_COMMODITIES
    up, q = run_of(d.path[c], 252), d.carry[c]
    v = d.sig[c] / d.price[c].abs()
    wild = 0.5 + 0.5 * (v > sma(v, 756))
    f = 10 * wild * (((up > 0) & (q > 0)).astype(float) - ((up < 0) & (q < 0)).astype(float))
    return d.forecasts(f.where(up.notna() & q.notna()))


def curve_breaks_boom(d: Data) -> pd.Series:
    c = ALL_COMMODITIES
    x, q = d.path[c], d.carry[c]
    out = 0.0
    for s in (1, -1):
        rise = s * x - (s * x).rolling(504, min_periods=252).min()
        boomed = ((s * x >= (s * x).rolling(252, min_periods=126).max()) & (rise > 1.5 * YEAR**0.5)).rolling(126, min_periods=1).max() > 0
        was = (s * q.rolling(126, min_periods=20).max() > 0) if s > 0 else (q.rolling(126, min_periods=20).min() < 0)
        out = out - s * hold(fresh(boomed & was & (s * q < 0)), s * q > 0, 126)
    return d.forecasts(10 * out)


def turning_points(d: Data, weight: float = 200.0) -> pd.Series:
    """The average scaled move of the next 21 days after each of four states, per group of markets, from months that are over; `weight`
    months of the textbook (with the trend after bull and bear months, nothing at a turn) are believed at first."""
    slow, fast = d.path - d.path.shift(252), d.path - d.path.shift(21)
    state = ((slow > 0) * 2 + (fast > 0)).where(slow.notna() & fast.notna())             # 0 bear, 1 rebound, 2 correction, 3 bull
    ahead = (d.path.shift(-22) - d.path.shift(-1)) / 21**0.5
    rows = np.flatnonzero(d.month)
    text, f = np.array([-0.1, 0.0, 0.0, 0.1]), pd.DataFrame(np.nan, d.days, d.syms)
    for g in sorted(set(ALL_CLASS.values())):
        c = [s for s in d.syms if ALL_CLASS[s] == g]
        s, y = state[c].to_numpy(), ahead[c].to_numpy()
        total, n, done = np.zeros(4), np.zeros(4), 0
        for r in rows:
            while done < len(rows) and rows[done] + 22 <= r:                                # this month's outcome is known by now
                for k in range(4):
                    v = y[rows[done]][s[rows[done]] == k]
                    v = v[np.isfinite(v)]
                    total[k] += v.sum(); n[k] += len(v)
                done += 1
            belief = (total + weight * text) / (n + weight)
            f.loc[d.days[r], c] = [100 * belief[int(k)] if np.isfinite(k) else np.nan for k in s[r]]
    return d.forecasts(f.ffill(limit=30).clip(-20, 20))


def trend(d: Data) -> pd.DataFrame:
    """Four exponential crossovers of the scaled path, an average size of about 10."""
    f = [(k * (d.path.ewm(span=n).mean() - d.path.ewm(span=4 * n).mean())).clip(-20, 20) for n, k in ((8, 5.3), (16, 3.75), (32, 2.65), (64, 1.87))]
    return (1.2 * sum(f) / 4).clip(-20, 20).where(d.path.shift(252).notna())[d.syms]


def correlations(z: pd.DataFrame, rows: np.ndarray, halflife: float = 125.0, window: int = 750):
    """Yields (row, columns with a full window, their weighted correlation matrix) for the given rows, from past days only."""
    x = z.clip(-4, 4).to_numpy()
    w = 0.5 ** (np.arange(window)[::-1] / halflife)
    for r in rows:
        if r + 1 < window:
            continue
        a = x[r + 1 - window:r + 1]
        who = np.flatnonzero(np.isfinite(a).mean(axis=0) > 0.8)
        a = np.nan_to_num(a[:, who]) * w[:, None] ** 0.5
        s = np.sqrt((a**2).sum(axis=0))
        who, a = who[s > 0], a[:, s > 0] / s[s > 0]
        yield r, who, a.T @ a


def trend_free_bets(d: Data) -> pd.Series:
    f = trend(d)
    x, bets = f.to_numpy(), pd.Series(np.nan, d.days)
    for r, who, c in correlations(d.z[d.syms], np.flatnonzero(d.week)):
        w = np.nan_to_num(x[r, who])
        if (w != 0).sum() >= 5:
            bets.iloc[r] = np.abs(w).sum() / np.sqrt(w @ c @ w)
    usual = bets.dropna().rolling(156, min_periods=52).mean()
    return d.forecasts(f.mul((bets.dropna() / usual).clip(0.5, 1.5).reindex(d.days).ffill().fillna(1.0), axis=0))


def easing(d: Data, k: float = 1.0, step: float = 0.25) -> pd.Series:
    """1 while the central bank cuts: the 13-week bill yields `step` less than three months ago, until it is no longer below that level."""
    y = d.gauge("_IRX")
    fall = (y - y.shift(int(63 * k))).to_frame()
    return hold(fall <= -step, fall >= 0).iloc[:, 0]


def easing_ride(d: Data) -> pd.Series:
    x = easing(d)
    return d.units({s: x / 3 for s in ("ZT", "ZF", "SR3")})


def past_correlation(d: Data, a: str, b: str, halflife: float = 60.0) -> pd.Series:
    x, y = d.z[a].fillna(0.0), d.z[b].fillna(0.0)
    e = lambda q: q.ewm(halflife=halflife, min_periods=60).mean()                        # noqa: E731
    return e(x * y) / (e(x * x) * e(y * y)) ** 0.5


def easing_steepener(d: Data, near: str = "ZF", far: str = "ZB", **settings) -> pd.Series:
    return d.spread((easing(d, **settings), near, far))


def fx_panic(d: Data) -> pd.Series:
    v = d.gauge("_VIX")
    q = (sma(v, 21) / sma(v, 252)).to_frame()
    x = hold(q > 1.2, q < 1.0).iloc[:, 0]
    return d.units({"6J": x / 2, "6S": x / 2, **{s: -x / 4 for s in ("6A", "6N", "6C", "6M")}})


def haven_trend(d: Data) -> pd.Series:
    f = trend(d)
    c = pd.DataFrame({s: past_correlation(d, s, "ES", 125.0) for s in d.syms})
    return d.forecasts(f.where(f * c < 0, 0.0).where((c.abs() > 0.1) | f.isna(), 0.0))


def absorption_switch(d: Data) -> pd.Series:
    g = d.industry
    share = pd.Series(np.nan, g.r.index)
    x = g.r.to_numpy()
    w = 0.5 ** (np.arange(500)[::-1] / 250.0)
    for r in np.flatnonzero(g.week):
        if r < 500:
            continue
        a = x[r - 499:r + 1]
        a = a[:, np.isfinite(a).all(axis=0)] * w[:, None] ** 0.5
        if a.shape[1] < 10:
            continue
        e = np.linalg.eigvalsh(a.T @ a)
        share.iloc[r] = e[-max(1, round(len(e) / 5)):].sum() / e.sum()
    s = share.dropna()
    shift = (sma(s, 3) - sma(s, 52)) / s.rolling(52).std()
    return d.switch(d.on((0.5 - 0.5 * (shift > 1).astype(float) + 0.5 * (shift < -1).astype(float)).where(shift.notna())))


def turbulence_of_month(d: Data) -> pd.Series:
    """Average over a month of how unusual the moves of all futures were together, given their past correlations (Kritzman, Li 2010)."""
    z, x, out = d.z[d.syms], d.z[d.syms].clip(-6, 6).to_numpy(), pd.Series(np.nan, d.days)
    rows = np.flatnonzero(d.month)
    for (r, who, c), last in zip(correlations(z, rows), [*rows[1:], len(z)][-len(rows):][int((rows + 1 < 750).sum()):]):
        inverse = np.linalg.inv(0.8 * c + 0.2 * np.eye(len(c)))
        a = np.nan_to_num(x[r + 1:last + 1, who])                                          # the matrix of the first day of a month serves until the next one
        out.iloc[r + 1:last + 1] = np.einsum("ij,jk,ik->i", a, inverse, a) / len(who)
    return out.rolling(21, min_periods=15).mean()


def turbulence_switch(d: Data) -> pd.Series:
    q = turbulence_of_month(d)
    place = q.rolling(756, min_periods=378).rank(pct=True)
    return d.switch((place <= 0.8).astype(float).where(place.notna()))


def rising_fear(d: Data) -> pd.Series:
    out = {}
    stocks = [s for s in d.syms if ALL_CLASS[s] == "EQUITY"]
    for s in stocks:
        v = d.z[s].mul(d.sig[s].shift() / d.price[s].shift()).rolling(63, min_periods=50).std()
        late = (run_of(d.path[[s]], 126)[s] > 0) & (v > 1.2 * v.shift(126))
        out[s] = (1.0 - late).where(v.shift(126).notna())
    x = pd.DataFrame(out)
    n = x.notna().sum(axis=1).clip(lower=1)
    return d.units({**{s: x[s] / n for s in stocks}, "ZF": (1 - x).sum(axis=1) / n})


def exuberance_futures(d: Data) -> pd.Series:
    return d.forecasts(10 * exuberance(d.path[d.syms], d.week).where(d.path[d.syms].shift(504).notna()))


SHARES = {"GC": "FSAGX", "SI": "FSAGX", "PL": "FSAGX", "HG": "FSDPX", "CL": "FSENX", "HO": "FSENX", "RB": "FSENX", "NG": "FSENX"}


def shares_know(d: Data) -> pd.Series:
    x = run_of(d.industry.path, 126)
    return d.forecasts(pd.DataFrame({s: 10 * ((d.on(x[f]) - run_of(d.path[[s]], 126)[s]) / 2**0.5).clip(-2, 2) for s, f in SHARES.items()}))


def credit(d: Data) -> pd.Series:
    """High-yield bonds (the oldest index-like fund, from 1980) minus five-year notes, whose daily return is worked out from the yield."""
    y = d.gauge("_FVX") / 100
    note = y.shift() / YEAR - 4.3 * y.diff()
    fund = d.on(total_return("VWEHX", d.end).add(1).cumprod())
    return (fund.pct_change(fill_method=None) - note).fillna(0.0).cumsum()


def credit_switch(d: Data) -> pd.Series:
    c = credit(d)
    return d.switch((c > sma(c, 200)).astype(float))


def credit_panic_over(d: Data) -> pd.Series:
    c = credit(d)
    fall = (c.rolling(252).max() - c) / (c.diff().rolling(252).std() * YEAR**0.5)
    back = c > sma(c, 50)
    return d.units({"ES": hold(fresh(((fall.rolling(63).max() > 1.0) & back).to_frame()), (~back).to_frame(), 252).iloc[:, 0]})


# ------------------------------------------------------------------------------------------------ insurance
def vix_level_forecast(d: Data, ahead: int = 31) -> pd.Series:
    """The VIX about six weeks ahead (the second future is that far from its end): regression on today, the average of a month and of a year,
    fitted again every month on pairs that are complete."""
    v = d.gauge("_VIX")
    x = pd.DataFrame({"one": 1.0, "now": v, "month": sma(v, 21), "year": sma(v, 252)})
    a, y, out = x.to_numpy(), v.shift(-ahead).to_numpy(), pd.Series(np.nan, d.days)
    ok = np.isfinite(a).all(axis=1)
    rows = np.flatnonzero(d.month)
    for r, last in zip(rows, [*rows[1:], len(v)]):
        use = np.flatnonzero(ok[:max(0, r - ahead + 1)])
        if len(use) >= 750:
            b = np.linalg.lstsq(a[use], y[use], rcond=None)[0]
            out.iloc[r:last] = a[r:last] @ b
    return out


def premium(d: Data, ahead: int = 31) -> pd.Series:
    """Future minus forecast; missing without a quote (the panel repeats an old price, and the hedge must not live on alone)."""
    return d.price["VX"].where(d.quoted["VX"]).ffill(limit=5) - (vix_level_forecast(d, ahead) if ahead else d.gauge("_VIX"))


def vix_units(d: Data, width: float = 1.5, ahead: int = 31) -> pd.Series:
    """Units of risk in the VIX future: one short for every `width` points that it is too dear, two at most; long when it is too cheap."""
    return -(premium(d, ahead) / width).clip(-2, 2)


def vix_premium(d: Data, **settings) -> pd.Series:
    return d.spread((vix_units(d, **settings), "VX", "ES"))


def cheap_vix_hedge(d: Data) -> pd.Series:
    q = premium(d).where(d.live["VX"])
    return d.units({"ES": 1.0 * q.notna().cummax().where(q.notna().cummax()), "VX": 0.5 * (q < 0)})


def option_rules(d: Data) -> pd.DataFrame:
    r = lab.options("calls_in_boom: legs=+1C:d60 dte=90 exit=30 if=trend>0&ivrank<50 while=trend>0; "
                    "put_spread_broken: legs=+1P:d40,-1P:-8 dte=45 exit=15 if=trend<0&ts<95 while=trend<0; "
                    "stocks_put_broken: stock=1 legs=+1P:d40,-1P:-8 dte=45 exit=15 if=trend<0&ts<95 while=trend<0", "SPY", d.end)
    return r.apply(started)


# ------------------------------------------------------------------------------------------------ books
def drawdown_control(d: Data) -> pd.Series:
    """The risk of the plain mix, cut in proportion to its fall from the peak: nothing left at 15%, never below a quarter (it must be able to come back)."""
    m = started(sources(d).mean(axis=1))
    return overlay(m, dd_slope(m, deep=0.75 * 0.15))


def signs(d: Data) -> dict[str, pd.DataFrame]:
    """Fourteen signs of boom and bust of every future."""
    x = d.path[d.syms]
    runs = {n: run_of(x, n) for n in (21, 126, 252, 504, 756)}
    v = d.sig[d.syms] / d.price[d.syms].abs()
    wild = np.log(v / sma(v, 756)).clip(-1.5, 1.5)
    dz, dv = d.z[d.syms].rolling(21).sum(), np.log(v / v.shift(21))
    fear = dz.rolling(504, min_periods=252).corr(dv)
    rising = (runs[126] > 0).astype(float).where(runs[126].notna())
    group = pd.DataFrame({s: rising[[t for t in d.syms if ALL_CLASS[t] == ALL_CLASS[s]]].mean(axis=1) for s in d.syms}) - 0.5
    q = d.carry[d.syms].clip(-3, 3)
    top, low = (x.rolling(756, min_periods=504).max() - x) / YEAR**0.5, (x - x.rolling(756, min_periods=504).min()) / YEAR**0.5
    out = {f"run{n}": r for n, r in runs.items()}
    out |= {"faster": runs[126] - runs[126].shift(126), "wild": wild, "fear": fear, "group": group, "carry": q, "below_top": top, "above_low": low,
            "run_wild": runs[252] * wild, "run_carry": runs[252] * q}
    return out


def boom_model(d: Data, penalty: float = 1000.0) -> pd.Series:
    names = signs(d)
    x = np.stack([v.to_numpy(float) for v in names.values()], axis=2)                        # days x markets x signs
    y = ((d.path.shift(-64) - d.path.shift(-1)) / 63**0.5)[d.syms].to_numpy()
    rows, years = np.flatnonzero(d.month), d.days.year
    f = np.full(y.shape, np.nan)
    for year in range(1988, years[-1] + 1):
        now = np.flatnonzero(years == year)
        use = rows[rows + 64 <= now[0]]
        a, b = x[use].reshape(-1, x.shape[2]), y[use].ravel()
        ok = np.isfinite(a).all(axis=1) & np.isfinite(b)
        if ok.sum() < 1000:
            continue
        a, b = a[ok], b[ok]
        m, s = a.mean(axis=0), a.std(axis=0)
        a = (a - m) / s
        w = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ (b - b.mean()))
        size = np.abs(a @ w).mean()
        f[now] = 10 * ((x[now] - m) / s) @ w / size
    return d.forecasts(pd.DataFrame(f, d.days, d.syms).clip(-20, 20)[d.month].reindex(d.days).ffill(limit=30))


FIRST = [boom_industry, boom_industry_late, acceleration, momentum_yardstick, bust_industry, panic_rebound, narrow_boom_industry, money_canary, exuberance_industry, channel_industry,
         boom_country, bust_country, fallen_and_rising, scarce_boom, curve_breaks_boom, turning_points, trend_free_bets, easing_ride, easing_steepener, fx_panic, haven_trend,
         absorption_switch, turbulence_switch, rising_fear, exuberance_futures, shares_know, credit_switch, credit_panic_over, vix_premium, cheap_vix_hedge, option_rules,
         drawdown_control, boom_model]


# ------------------------------------------------------------------------------------------------ second list
def hiking(d: Data, k: float = 1.0, step: float = 0.25) -> pd.Series:
    y = d.gauge("_IRX")
    rise = (y - y.shift(int(63 * k))).to_frame()
    return hold(rise >= step, rise <= 0).iloc[:, 0]


def policy_curve(d: Data) -> pd.Series:
    x = (easing(d) - hiking(d)) / 2
    return d.spread((x, "ZT", "ZN"), (x, "ZF", "ZB"))


def above_bills(d: Data, fund: str) -> pd.Series:
    """Return of a fund above the bill rate, per session of the fund."""
    r = total_return(fund, d.end)
    bill = lab.yahoo("^IRX", d.end)["close"].reindex(r.index, method="ffill") / 100 / YEAR
    return r - bill.shift()


def credit_fund(d: Data, funds: list[str], days: int = 200, most: float | None = None, ride: bool = True, cost: float = 3.0) -> pd.Series:
    """`most`: at most this multiple of the capital; ride=False: always held, the yardstick for the timing."""
    x = pd.DataFrame({t: above_bills(d, t) for t in funds})
    path, vol = x.cumsum(), (x**2).ewm(span=63, min_periods=60).mean() ** 0.5
    good = path > sma(path, days) if ride else sma(path, days).notna()
    w = (good * (0.10 / YEAR**0.5 / vol)).div(x.notna().sum(axis=1).clip(lower=1), axis=0)
    if most:
        w = w.div(w.sum(axis=1).clip(lower=most) / most, axis=0)
    w = held(w, first_of(x.index, "M")).loc[START:]
    return started(lab.funds(w[w.ne(w.shift()).any(axis=1)], d.end, cost=cost)["net"])


def credit_ride(d: Data) -> pd.Series:
    return credit_fund(d, ["VWEHX"])


def credit_ride_many(d: Data) -> pd.Series:
    return credit_fund(d, list(CREDIT))


def fear(d: Data) -> pd.Series:
    return (d.gauge("_VIX") / 20 - 0.5).clip(0, 2)


def panic_prices(d: Data) -> pd.Series:
    stocks = [s for s in d.syms if ALL_CLASS[s] == "EQUITY"]
    x = -run_of(d.path[stocks], 5).clip(-2, 2).mul(fear(d), axis=0)
    n = x.notna().sum(axis=1).clip(lower=1)
    return d.units({s: x[s] / n for s in stocks})


def panic_prices_funds(d: Data) -> pd.Series:
    v = (lab.yahoo("^VIX", d.end)["close"] / 20 - 0.5).clip(0, 2)
    out = [g.trade(-run_of(g.path, 5).clip(-2, 2).mul(v.reindex(g.path.index).ffill(), axis=0), g.week) for g in (d.sector, d.country)]
    return together(pd.concat(out, axis=1, sort=True))


def panic_unwind(d: Data) -> pd.Series:
    v, x = d.gauge("_VIX").to_numpy(), run_of(d.path[d.syms], 42).clip(-2, 2).to_numpy()
    usual = sma(d.gauge("_VIX"), 252).to_numpy()
    out, peak, left = np.zeros(x.shape), -1, 0                                             # peak = row of the highest VIX of this panic
    for t in range(252, len(v)):
        if v[t] > 1.5 * usual[t] and (peak < 0 or v[t] > v[peak]):
            peak, left = t, 0
        if peak >= 0 and left == 0 and v[t] <= 0.75 * v[peak]:
            left, moves = 63, np.nan_to_num(x[peak])
            peak = -1
        if left > 0:
            out[t], left = -moves, left - 1
    return d.forecasts(pd.DataFrame(10 * out, d.days, d.syms))


def cyclicals_by_credit(d: Data) -> pd.Series:
    g, c = d.industry, credit(d)
    good = pd.Series(np.where(c > sma(c, 200), 1.0, -1.0), c.index).reindex(g.path.index).ffill()
    return g.trade(thirds(g.beta).mul(good, axis=0), g.week)


def quiet_birth(d: Data) -> pd.Series:
    x = d.points
    high, low = x.rolling(63).max(), x.rolling(63).min()
    width = high - low
    calm = (width <= width.rolling(756, min_periods=378).quantile(0.25)).shift(fill_value=False)
    up = hold((x > high.shift()) & calm, x < x.rolling(40).min().shift())
    down = hold((x < low.shift()) & calm, x > x.rolling(40).max().shift())
    return d.forecasts(10 * (up - down).where(width.shift(378).notna()))


def fear_sized_stocks(d: Data) -> pd.Series:
    stocks = [s for s in d.syms if ALL_CLASS[s] == "EQUITY"]
    r = d.points[stocks].diff() / d.price[stocks].shift()
    size = (r.rolling(252).std() / r.rolling(21).std()).clip(0, 2)
    n = size.notna().sum(axis=1).clip(lower=1)
    return d.units({s: size[s] / n for s in stocks})


def canary_vote(d: Data) -> pd.Series:
    g, c, v = d.industry, credit(d), d.gauge("_VIX")
    own = (g.level > sma(g.level, 200)).astype(float).where(sma(g.level, 200).notna()).mean(axis=1)
    money = g.path[["FSLBX", "FSRBX"]]
    metal = run_of(d.path[["HG"]], 126)["HG"] - run_of(d.path[["GC"]], 126)["GC"]
    q = turbulence_of_month(d)
    quiet = pd.DataFrame({
        "stocks": yes(d.path["ES"], sma(d.path["ES"], 200)), "credit": yes(c, sma(c, 200)), "brokers": d.on(yes(money["FSLBX"], sma(money["FSLBX"], 200))),
        "banks": d.on(yes(money["FSRBX"], sma(money["FSRBX"], 200))), "breadth": d.on(yes(own, 0.5 + 0 * own)), "vix": yes(1.2 * sma(v, 252), v),
        "turbulence": yes(0.8 + 0 * q, q.rolling(756, min_periods=378).rank(pct=True)), "metals": yes(metal, 0 * metal), "bank": 1 - easing(d),
        "curve": yes(d.gauge("_TNX"), d.gauge("_IRX"))})
    return d.switch(((quiet.mean(axis=1) - 0.25) / 0.5).clip(0, 1))


def yes(a: pd.Series, b: pd.Series) -> pd.Series:
    """1 where a > b, 0 where not, missing where one of them is."""
    return (a > b).astype(float).where(a.notna() & b.notna())


def volatility_forecast(end: str) -> pd.Series:
    """Volatility of the S&P over the next 21 sessions in points of the VIX, from that of the last 5, 21 and 63 (Corsi 2009), refitted every month."""
    c = lab.yahoo("^GSPC", end)["close"].loc["1985":]
    sq = np.log(c / c.shift()) ** 2 * YEAR
    vol = lambda n: 100 * sq.rolling(n).mean() ** 0.5                                      # noqa: E731
    x = pd.DataFrame({"one": 1.0, "week": vol(5), "month": vol(21), "quarter": vol(63)})
    a, y, out = x.to_numpy(), vol(21).shift(-21).to_numpy(), pd.Series(np.nan, c.index)
    rows = np.flatnonzero(first_of(c.index, "M"))
    for r, last in zip(rows, [*rows[1:], len(c)]):
        use = np.arange(63, max(63, r - 20))
        if len(use) >= 750:
            out.iloc[r:last] = a[r:last] @ np.linalg.lstsq(a[use], y[use], rcond=None)[0]
    return out


def cheap_puts(d: Data) -> pd.Series:
    gap = lab.yahoo("^VIX", d.end)["close"] - volatility_forecast(d.end)
    return started(lab.options("cheap_puts: legs=+1P:d40 dte=45 exit=15 hedge=daily if=gap<1 while=gap<3", "SPY", d.end, gap.rename("gap").to_frame())["cheap_puts"])


def policy_map(d: Data, weight: float = 60.0) -> pd.Series:
    """Average scaled move of the 21 days after a month's start in the three states of the central bank, per market, shrunk to nothing."""
    state = (easing(d) + 2 * hiking(d)).to_numpy().astype(int)                               # 0 rest, 1 cuts, 2 rises
    ahead = ((d.path.shift(-22) - d.path.shift(-1)) / 21**0.5)[d.syms].to_numpy()
    rows, f = np.flatnonzero(d.month), pd.DataFrame(np.nan, d.days, d.syms)
    total, n, done = np.zeros((3, len(d.syms))), np.zeros((3, len(d.syms))), 0
    alive = d.path[d.syms].shift(252).notna().to_numpy()
    for r in rows:
        while done < len(rows) and rows[done] + 22 <= r:
            y = ahead[rows[done]]
            total[state[rows[done]]] += np.nan_to_num(y); n[state[rows[done]]] += np.isfinite(y)
            done += 1
        f.iloc[r] = np.where(alive[r], 100 * total[state[r]] / (n[state[r]] + weight), np.nan)
    return d.forecasts(f.ffill(limit=30).clip(-20, 20))


def channel_funds(g: Funds) -> pd.Series:
    w = channel(g.level, g.r) * 0.015 / g.own
    w = w.div(g.r.notna().sum(axis=1).clip(lower=1), axis=0).fillna(0.0)
    w = w.div(w.sum(axis=1).clip(lower=2.0) / 2.0, axis=0).loc[START:]                    # at most twice the capital
    change = (w - w.shift()).abs().max(axis=1) > 0.002                                    # new positions, not the daily breath of volatility
    return started(lab.funds(w[change | (w.index == w.index[0])], g.end, cost=g.cost)["net"])


def channel_country(d: Data) -> pd.Series:
    return channel_funds(d.country)


def channel_sector(d: Data) -> pd.Series:
    return channel_funds(d.sector)


def calm_industries(d: Data) -> pd.Series:
    g = d.industry
    woke = g.own / ((g.r**2).rolling(756, min_periods=504).mean() ** 0.5)
    return g.trade(-thirds(woke), g.month)


SECOND = [policy_curve, credit_ride, credit_ride_many, panic_prices, panic_prices_funds, panic_unwind, cyclicals_by_credit, quiet_birth, fear_sized_stocks, canary_vote,
          cheap_puts, policy_map, channel_country, channel_sector, calm_industries]


def sources(d: Data) -> pd.DataFrame:
    """Long stocks, long bonds, trend and carry, each at 10%: what a rule must beat."""
    c = (18 * d.carry[d.syms]).clip(-20, 20)
    return pd.DataFrame({"stocks": d.units({"ES": 1.0}), "bonds": d.units({"ZN": 1.0}), "trend": d.forecasts(trend(d)), "carry": d.forecasts(c)})


def chosen_by_past(x: pd.DataFrame, base: pd.DataFrame, least: float = 1.0) -> pd.Series:
    """Every January: the rules with at least three years whose past alpha has a t-value above `least`, in equal parts for the year. Nobody's
    knowledge of what worked in the end goes into it."""
    base = base.reindex(x.index).fillna(0.0)
    out = pd.Series(0.0, x.index)
    for year in range(x.index[0].year + 5, x.index[-1].year + 1):
        past, now = x.index.year < year, x.index.year == year
        good = []
        for c in x:
            y = x.loc[past, c]
            y = y[y.ne(0).cumsum() > 0]
            if len(y) > 3 * YEAR and y.std() > 0:
                b, e, _ = lab.regression(y.to_numpy(), base.loc[y.index].to_numpy())
                if b[0] / e[0] > least:
                    good.append(c)
        if good:
            out[now] = x.loc[now, good].mean(axis=1) * len(good) ** 0.5
    return started(out)


# ------------------------------------------------------------------------------------------------ neighbours: half, double, parts and yardsticks of the rules that looked best
NEIGHBOURS = {
    "vix_premium_width_half": lambda d: vix_premium(d, width=0.75), "vix_premium_width_double": lambda d: vix_premium(d, width=3.0),
    "vix_premium_15_days": lambda d: vix_premium(d, ahead=15), "vix_premium_21_days": lambda d: vix_premium(d, ahead=21),
    "vix_premium_42_days": lambda d: vix_premium(d, ahead=42), "vix_premium_63_days": lambda d: vix_premium(d, ahead=63),
    "vix_premium_no_forecast": lambda d: vix_premium(d, ahead=0),                             # the future against the index itself
    "vix_premium_sold": lambda d: d.spread((vix_units(d).clip(upper=0), "VX", "ES")), "vix_premium_bought": lambda d: d.spread((vix_units(d).clip(lower=0), "VX", "ES")),
    "vix_premium_sign": lambda d: d.spread((np.sign(vix_units(d)), "VX", "ES")), "vix_premium_unhedged": lambda d: d.units({"VX": vix_units(d).where(d.live["VX"])}),
    "vix_always_short": lambda d: d.spread((0 * vix_units(d) - 1, "VX", "ES")),
    "credit_ride_100_days": lambda d: credit_fund(d, list(CREDIT), 100), "credit_ride_400_days": lambda d: credit_fund(d, list(CREDIT), 400),
    "credit_ride_unlevered": lambda d: credit_fund(d, list(CREDIT), most=1.0), "credit_ride_twice": lambda d: credit_fund(d, list(CREDIT), most=2.0),
    "credit_held": lambda d: credit_fund(d, list(CREDIT), ride=False), "credit_held_unlevered": lambda d: credit_fund(d, list(CREDIT), most=1.0, ride=False),
    "credit_ride_others": lambda d: credit_fund(d, CREDIT_OTHERS), "credit_held_others": lambda d: credit_fund(d, CREDIT_OTHERS, ride=False),
    "credit_ride_etf": lambda d: credit_fund(d, CREDIT_ETF, cost=1.0), "credit_held_etf": lambda d: credit_fund(d, CREDIT_ETF, ride=False, cost=1.0),
    "easing_steepener_quick": lambda d: easing_steepener(d, k=0.5), "easing_steepener_slow": lambda d: easing_steepener(d, k=2.0),
    "easing_steepener_step_half": lambda d: easing_steepener(d, step=0.125), "easing_steepener_step_double": lambda d: easing_steepener(d, step=0.5),
    "easing_2_10": lambda d: easing_steepener(d, "ZT", "ZN"), "easing_2_30": lambda d: easing_steepener(d, "ZT", "ZB"),
    "easing_5_10": lambda d: easing_steepener(d, "ZF", "ZN"), "easing_2_5": lambda d: easing_steepener(d, "ZT", "ZF"),
    "easing_bill_10": lambda d: easing_steepener(d, "SR3", "ZN"), "easing_bill_30": lambda d: easing_steepener(d, "SR3", "ZB"),
    "steepener_always": lambda d: d.spread((0 * easing(d) + 1, "ZF", "ZB")), "steepener_no_easing": lambda d: d.spread((1 - easing(d), "ZF", "ZB")),
}


def together(x: pd.DataFrame) -> pd.Series:
    """Equal parts of whatever is alive, brought to 10% volatility."""
    return started(x.where(x.fillna(0.0).ne(0).cummax()).mean(axis=1))


def group_two(end: str) -> pd.DataFrame:
    d = Data(end)
    table = lambda rules: pd.concat([f(d) if f is option_rules else f(d).rename(f.__name__) for f in rules], axis=1, sort=True).loc[START:]      # noqa: E731
    parts = {"first": table(FIRST), "second": table(SECOND)}
    x = pd.concat(parts.values(), axis=1, sort=True).fillna(0.0)
    for k, part in parts.items():
        x[f"{k}_book"] = together(part).reindex(x.index).fillna(0.0)
    x["chosen_by_past"] = chosen_by_past(x.drop(columns=["first_book", "second_book"]), sources(d))
    more = pd.DataFrame({name: f(d) for name, f in NEIGHBOURS.items()}).loc[START:]
    return pd.concat([x, more], axis=1, sort=True).fillna(0.0)


def t_with_late_market(y: pd.Series, base: pd.DataFrame) -> float:
    """t-value of the alpha when the last 20 days of stocks, bonds, trend, carry and put selling are in the regression too. Prices of mutual funds
    follow the market days late; judge() looks at the same day only, misses most of their risk and takes the pay for it as something new."""
    y = y[y.ne(0).cumsum() > 0]
    late = [base.shift(a).rolling(n).sum().add_suffix(f"_{a}") for a, n in ((1, 5), (6, 15))]
    x = pd.concat([base, *late], axis=1).reindex(y.index).fillna(0.0)
    b, error, _ = lab.regression(y.to_numpy(), x.loc[:, x.std() > 0].to_numpy())
    return b[0] / error[0]


def missing(end: str) -> list[str]:
    """Files without which a run up to `end` stops or is silently empty; alpha_book asks before its only test. The public file of the VIX future that the years
    up to 2018 use is followed by a newer one from its day in SWITCH on: without that the VIX rules hold nothing afterwards, and a test would show zeros."""
    names = {"SPY", "VFINX", "^GSPC", "^IRX", "^VIX", *FUNDS, *INDUSTRIES, *OLD_COUNTRIES, *OLD_SECTORS, *CREDIT, *CREDIT_OTHERS, *CREDIT_ETF}
    lost = sorted(t for t in names if not (option_data.raw_folder() / f"{t.replace('^', '_')}.json").is_file())
    return lost + (["VX (newer futures prices)"] if end > SWITCH["VX"] and newer_file(VX) is None else [])


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return pd.concat([group_one(end), group_two(end)], axis=1).sort_index().loc[:end]


def main(argv: list[str]) -> int:
    if argv[:1] == ["council"]:
        print(council().round(2).to_string())
        return 0
    r = run()
    d, base = lab.finish("boom_bust", r, CANDIDATES, TRIED), lab.yardstick()
    print("t with the market of the last 20 days: " + ", ".join(f"{c} {t_with_late_market(r[c], base):.2f}" for c in d.index[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
