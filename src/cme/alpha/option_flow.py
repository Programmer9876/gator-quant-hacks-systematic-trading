"""
option_flow.py -- what do the buyers of options want, and what must their dealers do about it?

    python -m src.cme.alpha.option_flow         # all variants -> results/cme/alpha/option_flow.csv, and the verdict
    python -m src.cme.alpha.option_flow attack  # double cost, one more day of delay, half and double windows, without the best year, peek

Two groups wrote their lists without knowing of each other: the first group FIRST_LIST to FOURTH_LIST, the second one OTHER_LIST and OTHER_SECOND_LIST.
Every variant of both is here, under rules and settings that nobody changed when the two modules became one.

DATA. The chains of SPY, QQQ and IWM. Volume is that of the day. Open interest is the number of contracts BEFORE the session of that day (its change
until tomorrow fits today's volume in 95 of 100 contracts, its change since yesterday only in 50), so it is known in time, but a day old. On eight
or nine days of each file all counts are exactly halved: such a day keeps the gauges of the day before. Quotes are from the close or a few minutes
later. Nothing is therefore traded at the close it was measured at: funds and futures a day later, options at the next day's quotes, sessions at
the next open.
The second group did not know which morning the open interest belongs to and took the worse case: at the close of day t only the counts printed on row t-1
(columns late_... of `gauges`). That is a day older than need be; it stays, because it is part of their rules. (Halved counts
reach these gauges the day after; crash_oi and new_delta are the only ones that notice.)

ASSUMPTION ABOUT DEALERS (nobody publishes who holds what): customers own the puts and have sold the calls, dealers hold the other side and hedge
with the fund. Gamma: the dealers' stock trades per 1% move; positive = they buy dips and sell rallies. Charm: what they must buy because a day
passes. Vanna: what they must buy when volatility falls. The second version, the learned book, does not assume who bought: a rise of the open
interest is a purchase by customers when the contract's own volatility rose that day, a sale when it fell.

COSTS. The hedges of all option rules pay one cent a share or 0.02% of the price, whichever is more, and 1% a year for shares sold short (rule 4 of the lab
for funds); the simulator's own half cent is not used here. Everything obeys lab.stressed(): cost (the fee for short shares too), and days of delay for
the parts of a day as well; only the daily hedge never waits. A multiple of the size is taken outside the simulator, so borrowed money beyond the capital
pays the bill rate, not a broker's 1.5 points more: that would take 0.01 off the Sharpe ratio of calm_sized.
Options in the money at their end are exercised, and the shares go to or come from the hedge. Until the audit the simulator let us trade these shares and the
whole hedge on top of that, two trades that nobody makes: 0.20 of Sharpe ratio for calm_sized.

RESULT, up to 2018 after costs, on the repaired simulator, chains and VIX futures. 113 variants, and 39 other settings that were looked at: 152 tried.
                     Sharpe   halves       t    luck   cost x 2   a day later
  calm_sized           1.15   1.70 0.65   3.04    8%     0.43        0.94
  book_sized           1.25   1.48 1.01   3.64    2%     0.69        0.26
  third_friday         0.43   0.35 0.50   2.19   77%     0.12       -0.34
  climax               0.74   0.45 1.02   1.40  100%     0.71        0.68
Both candidates pass the rules, with limits. They come from the fourth list, which was written after much had been seen. Most of the profit is old: the second
half of calm_sized alone has an alpha with a t-value of 1.2, and a loss at double cost. Without its best year (2012) its t-value is 2.3, without its ten best
days 2.5; for book_sized without 2014 3.2, without the ten best days 2.3. Sold without the gauge the same straddles earn little (control_always 0.17, t -0.2).
One day later the third Friday is missed altogether, so book_sized lives on the other two parts in that test.
A CRASH is not in these numbers. calm_sized has sold up to 7.9 times the capital (1.8 on average). If the funds had opened 10% lower, hedged as of the evening
before, without any rise of volatility, the worst evening (2016-07-20) would have cost 104% of the capital, and 20% lower 225%: an account at this size can be
ruined in one night. book_sized holds 57% of that.
calm_sized_usd (t 2.55) and book (2.63) pass the lines now as well; they are relatives of the two and no candidates.
Nothing else passes. Direction: the best of the second group's calendar is spike_day (0.42, t 2.2), the same move as third_friday; expiry weeks give 0.1,
VIX settlement days 0.25 (t 0.4); tail_index, vvix_index and release_vix lose. Of its rules that need a chain or the futures, on real data for the first time, put_volume
is the best (0.46, t 1.4); the four option rules give 0.33, -0.90, -1.32 and -0.23.
What changed the numbers by more than 0.05, one cause at a time (found before the audit):
  hedges at 0.02%     option rules by up to 0.31 lower, between_week by 0.66 (calm_sized 0.29, control_always 0.29)
  size of the lab     target_volatility now uses the larger of the last quarter and the whole life: rules on direction up or down by up to 0.18 (pc_interest 0.11 to
                      -0.04, vanna_buy 0.02 to 0.14), mixes and option rules without a fixed multiple by up to 0.45
  repaired chains     at most 0.10 (hurry_calendar, rel_straddle); calm_sized 0.02 lower
  prices of the VIX   vx_gamma 0.05 lower, nothing else
  simulator           at most 0.07 (straddle_cycle, mix_volatility)
  yardstick           only the t-values: climax 1.8 to 1.4, third_friday 2.3 to 2.2

IN TIME. peek() on the ten evenings of CUTS: no variant changes its past or its positions, and shorter() with the files that end in 2016 finds no difference.
vx_cycle follows the calendar alone, no junk can reach it. The test found one thing: the foreign funds and third_quarter left out an expiry when the prices of
that same day were impossible; now the order is given and not filled, which changes no result.
After the audit's repairs peek() was repeated on 2014-01-23 and 2018-02-01: clean. A second calm_sized, written from the text above alone, without this
module or the simulator, gives 1.19 (t 3.1) and a correlation of 0.98 day by day.

WHAT THE MERGER CHANGED. The second group's own Greeks, yardstick without futures and back-test for parts of a day are gone; its gauges now
come from the first group's surface (volatility between two expiries and strikes instead of the nearest ones: skew_up moves with a correlation of 0.84 to the
old one, all others of 0.97 and more), nights pay the bill rate (spike_night 0.18 to 0.15), option hedges cost what the lab asks for, and the four option
rules no longer begin with a day of 1e11 (see `level`). Trading days to an expiry are counted from the calendar, no longer from the list of days in the file,
which knew before the storm of October 2012 that it would close the exchange.
"""
from __future__ import annotations

import sys
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.cme import alpha_lab as lab
from src.cme.alpha_lab import DEV_END, YEAR
from src.cme.yahoo import _Holidays

FUNDS = ("SPY", "QQQ", "IWM")
SIDE = 1 << 21                  # strikes (in 1/1000 dollar) are smaller than this
_kept: dict | None = None       # attack() runs the lists six times: the gauges do not depend on cost, delay and windows

# THE FIRST LIST, written before any result was seen. One line per variant: the rule, then why somebody should pay for it. z = how unusual against its
# own last 252 days (mean and deviation, at most +-2; 126 days are enough to begin). Long and short; SPY, QQQ and IWM each by its own
# chain, the same risk in every fund.
FIRST_LIST: dict[str, str] = {
    # ---- what dealers must do
    "gamma_calm": "+z of the dealers' gamma: long while they buy dips, short while they must sell into falls",
    "gamma_echo": "5-day return x z of gamma: long gamma holds a move back, so it goes on; short gamma pushes it too far, so it comes back",
    "gamma_echo_1": "the same with the return of one day",
    "book_echo": "gamma_echo with the learned book instead of the assumption about who owns what",
    "charm_buy": "+z of the stock that dealers must buy back because time passes",
    "vanna_buy": "+z of (vanna x volatility above its 63-day median): volatility comes back to normal and dealers must buy",
    "put_unwind": "+z of the put delta that expires within seven days: the short hedges against it are bought back",
    "walls": "fade within the range between the put wall (buy) and the call wall (sell): dealers trade against the move there",
    "pin": "towards the strike with the most contracts of the coming week, more so the larger its share: hedging pulls the price there",
    "max_pain": "towards the strike at which the options of the month are worth the least, in the last ten sessions before the monthly expiry",
    "after_expiry": "short for five days after the monthly expiry, the more gamma has expired the larger: the cushion is gone",
    # ---- what buyers want
    "pc_volume": "+z of puts to calls traded (out of the money, 5 days): fear is paid for",
    "pc_interest": "+z of puts to calls held: those who are insured need not sell",
    "moneyness": "+z of the average strike traded against the price (5 days): buyers of high strikes know something (Bernile, Gao, Hu)",
    "skew_dear": "-z of (25-delta put less call volatility) / volatility: dear insurance comes from the informed (Atilgan, Bali, Demirtas 2015)",
    "skew_rise": "-z of the 5-day change of that skew which the return does not explain",
    "iv_surprise": "-z of the 5-day change of volatility which the return does not explain (after An, Ang, Bali, Cakici 2014)",
    "crash_puts": "-z of the 21-day growth of far puts among all puts held: cheap insurance is bought when risk is underpaid (Chen, Joslin, Ni 2019)",
    "lottery": "-z of far calls in the volume (21 days): gamblers overpay at tops",
    "hurry": "-z of the share of options with seven days or fewer in the volume (21 days): hurry is speculation",
    "climax": "long (1.5 units) for ten days after a volume of options more than one deviation above its 63-day mean while the last five days' move is below minus half "
              "a usual one: the last hedger has bought",
    "opened": "+z of new calls less new puts held (21 days, in delta dollars): positions are opened with information (Fodor, Krieger, Doran 2011)",
    "put_buying": "+z of the 5-day purchases of puts by the sign of the learned book: sellers of insurance want a premium (Chordia and others 2021)",
    # ---- one fund against the others, no market risk: the signal less the average of the three funds
    "rel_pc": "pc_volume between funds", "rel_moneyness": "moneyness between funds", "rel_skew": "skew_dear between funds",
    "rel_echo": "gamma_echo between funds", "rel_charm": "charm_buy between funds", "rel_put_buying": "put_buying between funds",
    # ---- volatility: VIX futures, and options whose direction is hedged daily (all three funds)
    "vx_gamma": "VIX future: -z of the gamma in SPY. Long gamma keeps the market calm and the future rolls down",
    "vx_demand": "VIX future: -z of puts to calls traded in SPY: hedgers push it too high",
    "vx_cycle": "VIX future: long in the eight sessions up to the monthly expiry, short in the eight after (volatility cycle of Gao, He, Hu)",
    "straddle_gamma": "straddle of 30 days: sold while gamma is above its norm (5-day mean of z), bought while it is below",
    "straddle_demand": "straddle of 30 days: sold while puts are in demand (traded and opened, z above 0), bought while they are not",
    "straddle_cycle": "straddle of 45 days: bought in the eight sessions up to the monthly expiry, sold in the eight after",
    "skew_trade": "25-delta put against 25-delta call: put sold while skew and demand for puts are high (z above 0.5), bought while low (below -0.5)",
    "hurry_calendar": "one-week straddle sold against a 45-day straddle while short options are in demand (z above 0)",
    "rel_straddle": "straddle sold in the funds where puts are more in demand than in the others, bought in the rest",
    "pin_fly": "iron butterfly of 3% sold for the coming expiry while the largest strike is within 0.5% and gamma is above its norm",
    # ---- parts of the day
    "third_friday": "index options of the month settle at the opening of the third Friday: long from Thursday's close to the opening, short from there to "
                    "the close (Baltussen, Terstegge, Whelan)",
    "third_friday_night": "only the night of it",
    "echo_open": "gamma_echo_1 from the next opening to its close, only when the signal is larger than 1",
    # ---- fixed equal weights, chosen before anything was tested
    "mix_dealers": "all rules of the first group", "mix_buyers": "all of the second", "mix_between": "all of the third", "mix_volatility": "all of the fourth",
    "mix_all": "the four mixes and the three rules for parts of the day",
}

# THE SECOND LIST, written after the first results had been seen, before its own. What the first list taught:
# 1. No gauge says where a fund goes: the rules on direction earn nothing even without costs. What vanishes within one day cannot be traded with our delay.
# 2. The gamma of the dealers says how FAR it goes: over the next five days the funds moved much less than the options said after high gamma, and just as
#    much after low gamma, in all three funds. straddle_gamma lost this again because (a) bought straddles never pay, (b) after high gamma volatility
#    itself climbs back, which hurts options of a month, (c) costs. So: only sell, and options of one week, which live on the moves alone.
# 3. The third Friday moves as published, but four trades cost a good part of it. The move is larger when the quarter's futures settle too.
SECOND_LIST: dict[str, str] = {
    # ---- volatility: hedged daily, size x 20 / VIX, all three funds
    "calm_week": "straddle of one week sold while gamma is above its norm (5-day mean of z above 0), held to its end: dealers who are long gamma keep the fund quieter than the options say",
    "calm_month": "the sold half of straddle_gamma: 30 days, closed at 10 days or when gamma falls below its norm (seen already)",
    "calm_hold": "the same, begun above 0.5 and kept until -0.5: fewer trades",
    "calm_fly": "calm_week with bought wings 3% away: a crash costs less",
    "storm_week": "straddle of one week bought while gamma is more than one deviation below its norm: hedging feeds the moves",
    "between_week": "one-week straddles sold in the funds with more gamma than the average of the three, bought in the others: no premium for volatility as such",
    "calm_learned": "one-week straddle sold while a regression on all gauges, fitted anew every January on the past, expects smaller moves than usual",
    "climax_vix": "VIX future sold for the ten days after climax: fear is dearest when the last hedger buys",
    "control_always": "one-week straddle always sold: is there more to calm_week than selling volatility?",
    "control_contango": "the same, sold while VIX / VIX3M is below its norm: the usual filter",
    "control_quiet": "the same, sold while the implied volatility is below its norm",
    # ---- the opening at which options are settled
    "third_quarter": "third_friday in March, June, September and December only, with DIA as a fourth fund: futures and all index options settle at the same opening",
    "third_abroad": "third_friday where index options are settled at the opening too: Canada, Switzerland (third Friday), Australia (third Thursday), Japan (second Friday)",
    "third_abroad_control": "the same in Germany, Britain, France, Korea, where they are settled later in the day: should earn nothing",
    "third_world": "third_friday and third_abroad",
    # ---- funds and futures
    "night_paid": "long from the close to the opening while gamma is more than 0.5 below its norm: dealers short of gamma cannot hedge at night (sign seen)",
    "funding": "-z of the financing rate in the options (forward price for 125 against 35 days, dividends put back, less bills; median of 5 days): who pays "
               "up for leverage is late (Hazelkorn, Moskowitz, Vasudevan 2023)",
    "rel_funding": "funding between funds",
    "fear_havens": "futures on ten-year notes, gold and yen: -z of puts to calls traded in SPY: havens are bought too dear together with the puts",
    "learner": "next five days' return of a fund by ridge regression on all signals of the first two groups, all funds together, fitted anew every January on the past",
    "learner_between": "the same for one fund against the others",
    # ---- one book of three reasons that have nothing to do with each other, equal weights
    "book": "calm_week, third_friday and climax",
}

# THE THIRD LIST, written after the results of the second and before its own: the hedging happens within the day, so look there. Decided at the close, for
# orders in the next session at half an expected day's move (implied volatility / root of 252) above and below its opening, closed at its close.
THIRD_LIST: dict[str, str] = {
    "fade_range": "while gamma is above its norm: sell where the fund is half a day's move above its opening, buy where it is as far below: dealers trade the same way",
    "ride_range": "while gamma is below its norm: buy when it has risen that far, sell when it has fallen that far: dealers must run after it (Baltussen, Da, Lammers, Martens 2021)",
    "control_fade": "fade_range on all days",
}

# THE FOURTH LIST, written after calm_week had been attacked with other thresholds (gauge above -1 ... 1.5) and before its own results: the profit of the sold
# straddle rises with gamma at every step, in all three funds, which it does not with quiet markets or the contango. A rule whose size follows the gauge
# has no threshold to choose. All of them: one-week straddles, a quarter of the size each while the gauge is above 0, 0.5, 1 and 1.5.
FOURTH_LIST: dict[str, str] = {
    "calm_sized": "sold by the gauge of calm_week: the more stock dealers must trade against every move, the quieter the fund against what its options cost",
    "calm_sized_wings": "the same with bought wings 5% away: only a crash out of a calm market reaches them",
    "calm_sized_usd": "by the dealers' gamma in dollars against all gamma of the last 63 days, not as a share",
    "calm_sized_learned": "by the gamma of the learned book, which does not assume who owns what",
    "control_sized_quiet": "by low implied volatility", "control_sized_contango": "by the contango of the VIX",
    "control_sized_rally": "by the return of the last 21 days: calls are near the price after a rise",
    "book_sized": "calm_sized, third_friday and climax, equal weights",
}

# THE LISTS OF THE SECOND GROUP. A score is a gauge less its average of the last 252 days over their standard deviation, cut at 2 and halved: -1 .. +1.
# Position = score x size, size = 10% a year / volatility of the fund (last quarter or whole life, whichever is larger), at most 2, changed only when it is
# off by 0.1 of a unit; a third in SPY, QQQ (from 2011) and IWM each, by the gauges of its own chain. The first list was written before any result was seen.
# Three of its rules had the name of another rule of the first group and have a new one here: crash_oi was crash_puts, lottery_turn was lottery,
# pin_fly_week was pin_fly.
OTHER_LIST: dict[str, str] = {
    # ---- from the chains, close to close
    "gamma_turn": "yesterday's move x minus the score of net gamma: dealers long gamma dampen moves (go against), short gamma stretch them (go with)",
    "gamma_low": "long when net gamma is low, short when it is high: who holds the fund in wild times is paid for it",
    "vanna_calm": "net vanna x score of the 30-day volatility: high volatility comes down, and then dealers with positive vanna buy",
    "charm": "score of the stock that dealers must buy per day because options with at most 10 days left lose their delta",
    "put_volume": "long when put volume is high against call volume: protection is dear when all want it",
    "put_open": "the same with open interest, average of 21 days",
    "crash_oi": "short after 21 days of growing open interest in puts more than 15% below the price (Chen, Joslin, Ni 2019: demand foretells low returns)",
    "skew_up": "short after five days in which 25-delta puts became dearer against calls (Xing, Zhang, Zhao 2010, there for single stocks)",
    "new_delta": "with the direction of contracts opened in five days (Fodor, Krieger, Doran 2011, there for single stocks)",
    "wall": "within four days of an expiry toward the strike with the largest open interest (Golez, Jackwerth 2012), if its share is above usual",
    "lottery_turn": "against the last five days' move when options of a week or less have an unusual share of the volume",
    "flow_mix": "average of all of the above",
    # ---- the same, only from open to close
    "gamma_turn_day": "gamma_turn from the next opening to its close", "charm_day": "charm from the next opening to its close",
    # ---- volatility, by options on SPY at real quotes
    "vol_long_gamma": "sell a hedged 30-day straddle while the score of net gamma is above 0",
    "vol_short_gamma": "buy one while the score is below -0.5",
    "vol_release": "buy one when an unusual share of all gamma has just expired (score above 0.5): the brake is off",
    "pin_fly_week": "sell a one-week iron butterfly at the money when the strike with the largest open interest is within 1%",
    # ---- futures, by the gauges of the SPY chain
    "es_flow": "flow_mix of SPY in the E-mini S&P future", "vix_gamma": "VIX future: long when net gamma is low, short when it is high",
    "vix_fear": "VIX future: short when put volume is high against call volume",
    # ---- from the calendar and the volatility indexes only (the monthly expiry is the third Friday, known for ever)
    "expiry_week": "long in the week that ends with the monthly expiry, short a third in the others (Stivers, Sun 2013)",
    "week_after": "short in the week after the monthly expiry, long a third in the others (same paper)",
    "quarter_expiry": "expiry_week only in March, June, September and December, when index futures expire as well",
    "spike_night": "long from Thursday's close to the opening of the monthly expiry Friday: index options settle at the opening",
    "spike_day": "short from that opening to the close",
    "vanna_week": "in expiry week long x score of the VIX: with a high VIX there is more volatility to come out",
    "tail_index": "short after a five-day rise of the SKEW index (score)",
    "vvix_index": "short when VVIX is high against VIX (score): somebody buys protection against a jump that has not come",
    "release_vix": "hold VIXY (short VIX futures) for five sessions after the monthly expiry: the brake is off. From 2011",
}
# The second list was made after the calendar part of the one above had been seen: spike_day was its best with a t-value of 2.2, the rest nothing; before any
# result from a chain. If the settlement of options at an opening price pushes that price, it should do so more when more is settled, and for the VIX, too.
OTHER_SECOND_LIST: dict[str, str] = {
    "spike_quarter": "spike_day only in the four months in which index futures settle at the same opening",
    "settle_vix": "short VIXY from the opening to the close of the day on which VIX options and futures settle (Griffin, Shams 2018: the opening prices of the "
                  "options in the index are pushed). From 2011",
    "settle_funds": "long the three funds in the same session",
}

# Rules that trade on few days get a fixed multiple of their own size, which makes about 10% volatility a year. The volatility of their own past would hide
# the autumn of 2008 (no past yet) and make them too large after every quiet time.
TIMES = {"max_pain": 1, "after_expiry": 1, "climax": 1, "echo_open": 1.5, "night_paid": 3, "fade_range": 4, "ride_range": 2.5, "control_fade": 2, "pin_fly": 5,
         "calm_week": 2.5, "calm_month": 4, "calm_hold": 4, "calm_fly": 3, "storm_week": 4, "between_week": 3.5, "calm_learned": 2.5,
         "control_always": 2, "control_contango": 2.5, "control_quiet": 2.5,
         "calm_sized": 5, "calm_sized_wings": 5, "calm_sized_usd": 5, "calm_sized_learned": 4.5,
         "control_sized_quiet": 3.5, "control_sized_contango": 4.5, "control_sized_rally": 4.5, "book": 1.7, "book_sized": 1.7}

CANDIDATES: dict[str, str] = {
    "calm_sized": "one-week straddles at the money on SPY, QQQ and IWM, sold at the bid, hedged at every close, held to their end; per fund 5/3 x 20/VIX (at "
                  "most 2) of the capital, 5/2 until QQQ joins in 2011; a quarter of it each while the 5-day mean of z(gamma of calls less puts, as a share of "
                  "all) is above 0, 0.5, 1 and 1.5. Up to eight times the capital is sold: it needs portfolio margin, a Reg T account could not hold it",
    "book_sized": "1.7/3 each of calm_sized, third_friday and climax",
}


# ------------------------------------------------------------------------------------------------ the calendar, without prices
@lru_cache(maxsize=None)
def holidays(first: int, last: int) -> np.ndarray:
    return _Holidays().holidays(f"{first}-01-01", f"{last}-12-31").to_numpy().astype("datetime64[D]")


def before(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Each day, or the last session before it when it is a holiday or lies on a weekend."""
    off = holidays(days.min().year - 1, days.max().year)
    return pd.DatetimeIndex(np.busday_offset(days.to_numpy().astype("datetime64[D]"), 0, roll="backward", holidays=off))


def third_fridays(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Monthly expiry days over the years of `days` and one more, a holiday moved to the day before."""
    months = pd.date_range(f"{days[0].year}-01-01", f"{days[-1].year + 1}-12-01", freq="MS")
    return before(pd.DatetimeIndex([m + pd.Timedelta(days=(4 - m.weekday()) % 7 + 14) for m in months]))


def vix_settlements(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Days on which VIX futures settle at the opening: 30 days before the monthly expiry of the month after; a holiday moved to the day before."""
    return before(third_fridays(days) - pd.Timedelta(days=30))


def week_of(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The Monday of each day's week."""
    return days - pd.to_timedelta(days.weekday, unit="D")


def next_session(days: pd.DatetimeIndex, n: int | np.ndarray = 1) -> pd.DatetimeIndex:
    """The next working day after each day, or the n-th."""
    return pd.DatetimeIndex(np.busday_offset(days.to_numpy().astype("datetime64[D]"), n, roll="backward", holidays=holidays(days[0].year, days[-1].year + 2)))


# ------------------------------------------------------------------------------------------------ from quotes to one line per day
def implied_sd(price: np.ndarray, F: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Volatility x sqrt(years) of an out-of-the-money option (price at expiry, not discounted). Newton from the turning point of the price curve."""
    x, w = np.log(F / K), np.where(K < F, -1.0, 1.0)
    s = np.clip(np.maximum(np.sqrt(2 * np.abs(x)), 2.5 * price / np.sqrt(F * K)), 1e-4, 5)
    miss = lambda s: w * (F * ndtr(w * (x / s + s / 2)) - K * ndtr(w * (x / s - s / 2))) - price                # noqa: E731
    for _ in range(14):
        step = miss(s) / np.maximum(F * np.exp(-(x / s + s / 2) ** 2 / 2) / np.sqrt(2 * np.pi), 1e-12)
        s = np.clip(s - np.clip(step, -s / 2, s / 2), 1e-4, 5)
    return np.where(np.abs(miss(s)) < 1e-4 + 0.002 * price, s, np.nan)


def strikes(c: dict, a: int, b: int) -> pd.DataFrame:
    """The chain on the days a .. b-1: one row per day, expiry and strike, call and put side by side, with volatility and Greeks. t = day, block = one
    expiry on one day, left = calendar days to the last trading day (0 = expires today), sess = the same in sessions, oc, op, vc, vp = open interest
    and volume (o1c, o1p, o2c, o2p: open interest one and two chains earlier, when c has it; pc, pp: the option has a
    price of its own), n1 = the call's delta, gam, chm, van = dollars of stock to trade per contract: per 1% move, per day, per volatility point."""
    s, days = slice(c["first"][a], c["first"][b]), c["days"]
    expiry, put, t = c["expiry"][s], c["put"][s] == 1, np.repeat(np.arange(a, b), np.diff(c["first"][a:b + 1]))
    new = np.r_[True, (np.diff(t) != 0) | (np.diff(expiry) != 0)]
    bt, bx, today = t[new], expiry[new], days.index.to_numpy().astype("datetime64[D]").astype(np.int64)
    # Saturdays and holidays: the session before. From the calendar, not from the days of the file: nobody knew that a storm would close the exchange.
    dates, which = np.unique(bx, return_inverse=True)
    last = before(pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).astype(str)))).to_numpy().astype("datetime64[D]").astype(np.int64)[which]
    left = np.maximum(last - today[bt], 0)
    sess = np.busday_count(today[bt].astype("datetime64[D]"), last.astype("datetime64[D]"), holidays=holidays(days.index[a].year, days.index[b - 1].year + 2))
    S, D = days["close"].to_numpy()[bt], np.exp(-days["rate"].to_numpy()[bt] * left / 365)
    key = (np.cumsum(new) - 1).astype(np.int64) * SIDE + c["strike"][s]
    ku = np.unique(key)
    kb, K = ku // SIDE, (ku % SIDE) / 1000.0
    row = {side: np.searchsorted(ku, key[put == side]) for side in (False, True)}

    def by_strike(x: np.ndarray, side: bool) -> np.ndarray:
        y = np.zeros(len(ku))
        y[row[side]] = x[put == side]
        return y
    mid = np.where(c["bid"][s] > 0, (c["bid"][s].astype(float) + c["ask"][s]) / 20000, 0.0)
    C, P = by_strike(mid, False), by_strike(mid, True)
    # Forward price: call - put + strike, the middle one of the five strikes where both cost most nearly the same.
    q = np.flatnonzero((C > 0) & (P > 0))
    q = q[np.lexsort((np.abs(C[q] - P[q]), kb[q]))]
    q = q[np.arange(len(q)) - np.searchsorted(kb[q], kb[q]) < 5]
    f = pd.Series(K[q] + (C[q] - P[q]) / D[kb[q]]).groupby(kb[q]).median().reindex(range(len(bt))).to_numpy()
    F = np.where(np.abs(f * D / S - 1) <= 0.03, f, S / D)[kb]
    low, Dk = K <= F, D[kb]
    price = np.where(low, np.where(P > 0, P, np.where(C > 0, C - Dk * (F - K), 0)), np.where(C > 0, C, np.where(P > 0, P - Dk * (K - F), 0))) / Dk
    ok, sd = (price > 0) & (left[kb] > 0), np.full(len(ku), np.nan)
    sd[ok] = implied_sd(price[ok], F[ok], K[ok])
    own, near = np.isfinite(sd), pd.Series(sd).groupby(kb)
    sd = near.ffill().fillna(near.bfill()).to_numpy()                               # a strike without a price has the volatility of its neighbour
    S, Y = S[kb], np.maximum(left[kb], 1) / 365
    d1 = np.log(F / K) / sd + sd / 2
    pdf, d2 = np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi), d1 - sd
    x = {"t": bt[kb], "block": kb, "expiry": bx[kb], "left": left[kb], "sess": sess[kb], "K": K, "S": S, "F": F, "vol": sd / np.sqrt(Y), "n1": ndtr(d1),
         "gam": pdf / sd * S, "chm": pdf * d2 / (2 * Y * 365) * 100 * S, "van": -pdf * d2 / (sd / np.sqrt(Y)) * S}
    for name, column in (("o", "oi"), ("v", "volume"), *((k, k) for k in ("o1", "o2") if k in c)):
        x |= {name + "c": by_strike(c[column][s], False), name + "p": by_strike(c[column][s], True)}
    if "o1" in c:
        x |= {"pc": own & (low | (C > 0)), "pp": own & (~low | (P > 0))}
    return pd.DataFrame(x)


def lowered(c: dict) -> np.ndarray:
    """By how much (1/1000 dollar) all strikes have been lowered up to each day."""
    d = c["days"]
    return np.cumsum(np.rint(1000 * d["strike_cut"].to_numpy()).astype(np.int64)) if "strike_cut" in d else np.zeros(len(d), np.int64)


def earlier(c: dict, back: int) -> np.ndarray:
    """For every quote the open interest that was printed on the row `back` chains before; nan for a contract that had no quote then (it may have been open all the
    same), 0 on the first day. Strikes that were lowered (QQQ in February 2014) are the same contracts."""
    day, expiry = np.repeat(np.arange(len(c["days"]), dtype=np.int64), np.diff(c["first"])), np.unique(c["expiry"], return_inverse=True)[1].astype(np.int64)
    contract = ((expiry << 1 | c["put"].astype(np.int64)) << 26) | c["strike"].astype(np.int64)                                   # expiry < 2^13, strike < 2^26
    key, has = (day << 42) | contract, np.flatnonzero(np.diff(c["first"]) > 0)
    if (np.diff(key) <= 0).any():
        raise ValueError("quotes are not sorted by day, expiry, put, strike")
    order = np.searchsorted(has, day)
    row = has[np.maximum(order - back, 0)]
    want = (row << 42) | contract + lowered(c)[day] - lowered(c)[row]
    i = np.minimum(np.searchsorted(key, want), len(key) - 1)
    return np.where(order > 0, np.where(key[i] == want, c["oi"][i], np.nan), 0.0)


def smile(x: pd.DataFrame, call_delta: float, days: int, a: int, b: int) -> np.ndarray:
    """Yearly volatility where the call has this delta (0.75 = the put with 0.25), `days` before expiry: between the two nearest expiries."""
    n, block, vol = x["n1"].to_numpy(), x["block"].to_numpy(), x["vol"].to_numpy()
    i = np.flatnonzero((block[1:] == block[:-1]) & (n[:-1] >= call_delta) & (n[1:] < call_delta)) + 1
    i = i[np.r_[True, block[i[1:]] != block[i[:-1]]]] if len(i) else i
    w = (n[i - 1] - call_delta) / (n[i - 1] - n[i])
    z = pd.DataFrame({"t": x["t"].to_numpy()[i], "left": x["left"].to_numpy()[i], "v": vol[i - 1] + w * (vol[i] - vol[i - 1])})
    z = z[z["left"] >= 5].dropna()
    z["var"] = z["v"] ** 2 * z["left"]                                                # total variance grows evenly between expiries
    j = z[z["left"] <= days].groupby("t").last().join(z[z["left"] > days].groupby("t").first(), how="outer", lsuffix="0", rsuffix="1")
    v = np.sqrt((j["var0"] + (days - j["left0"]) / (j["left1"] - j["left0"]) * (j["var1"] - j["var0"])).clip(lower=0) / days)
    return v.fillna(j["v0"]).fillna(j["v1"]).reindex(range(a, b)).to_numpy() * 100


def financing(x: pd.DataFrame, days: pd.DataFrame, paid: pd.Series, a: int, b: int) -> np.ndarray:
    """What it costs a year to be long through options, in per cent above bills: growth of the forward price from the expiry nearest to 35 days to the one
    nearest to 125 days. Dividends in between: those of the same weeks a year ago and 5% more."""
    y = x.groupby("block").first()[["t", "left", "F"]]
    y = y[(y["left"] >= 20) & (y["left"] <= 200)]
    near, far = (y.assign(gap=(y["left"] - n).abs()).sort_values(["t", "gap"], kind="stable").groupby("t").first() for n in (35, 125))
    z = near.join(far, rsuffix="2")
    z = z[z["left2"] - z["left"] >= 40]
    day = lambda d: d.to_numpy().astype("datetime64[D]").astype(np.int64)                                                        # noqa: E731
    total, ex, today = np.r_[0, np.cumsum(paid)], day(paid.index), day(days.index)[z.index]
    dividend = 1.05 * (total[np.searchsorted(ex, today + z["left2"] - 364, "right")] - total[np.searchsorted(ex, today + z["left"] - 364, "right")])
    rate = np.log((z["F2"] + dividend) / z["F"]) / (z["left2"] - z["left"]) * 365 - days["rate"].to_numpy()[z.index]
    return 100 * rate.reindex(range(a, b)).to_numpy()


def top(t: np.ndarray, value: np.ndarray, score: np.ndarray, a: int, b: int) -> np.ndarray:
    """For every day the value whose score is highest."""
    o = np.lexsort((-score, t))
    first = o[np.r_[True, np.diff(t[o]) != 0]] if len(o) else o
    return pd.Series(value[first], index=t[first]).reindex(range(a, b)).to_numpy()


def largest(t: np.ndarray, K: np.ndarray, count: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """For every day the strike with the most contracts, and its share of all of them."""
    u, i = np.unique(t * SIDE + np.rint(K * 1000).astype(np.int64), return_inverse=True)
    n, ut, uk = np.bincount(i, count) if len(u) else np.zeros(0), u // SIDE, (u % SIDE) / 1000.0
    most, all_ = np.nan_to_num(top(ut, n, n, a, b)), np.bincount(ut - a, n, b - a)
    return top(ut, uk, n, a, b), np.where(all_ > 0, most / np.where(all_ > 0, all_, 1), np.nan)


def monthly(expiry: np.ndarray) -> np.ndarray:
    """Is it the standard expiry: the third Friday, the Saturday after it (until 2015), or the Thursday before when that Friday is a holiday?"""
    if not len(expiry):
        return np.zeros(0, bool)
    day, date = expiry % 100, pd.DatetimeIndex(pd.to_datetime(pd.Series(expiry).astype(str)))
    wd = date.dayofweek
    return ((wd == 4) & (day >= 15) & (day <= 21)) | ((wd == 5) & (day >= 16) & (day <= 22)) | date.isin(third_fridays(pd.DatetimeIndex([date.min(), date.max()])))


def day_sums(x: pd.DataFrame, a: int, b: int) -> dict[str, np.ndarray]:
    """The gauges that need one day only (their meaning is explained in `gauges`)."""
    v = {k: x[k].to_numpy() for k in x}
    t, left, K, S, F, n1, oc, op, vc, vp = (v[k] for k in ("t", "left", "K", "S", "F", "n1", "oc", "op", "vc", "vp"))
    live = (left > 0) & np.isfinite(n1)
    add = lambda w, use=live: np.bincount(t - a, np.where(use, np.nan_to_num(w), 0.0), b - a)                                        # noqa: E731
    share = lambda x, y: np.where(y > 0, x / np.where(y > 0, y, 1), np.nan)                                                      # noqa: E731
    log = lambda x, y: np.log(np.maximum(x, 1) / np.maximum(y, 1))                                                               # noqa: E731
    dc, dp, both = n1 * 100 * S, (1 - n1) * 100 * S, oc + op
    size, gamma = add(dc * oc + dp * op), add(v["gam"] * both)
    g = {"gross": gamma, "gamma": share(add(v["gam"] * (oc - op)), gamma), "charm": share(add(v["chm"] * (op - oc)), size),
         "vanna": share(add(v["van"] * (oc - op)), size),
         "week_puts": share(add(dp * op * (left <= 7)), size), "week_gamma": share(add(v["gam"] * both * (left <= 7)), gamma),
         "interest": log(add(op), add(oc)), "crash": share(add(op * (n1 > 0.95) * (left <= 95)), add(op))}
    out_c, out_p, all_ = np.where(K > F, vc, 0.0), np.where(K <= F, vp, 0.0), np.ones(len(t), bool)
    volume = add(out_c + out_p, all_)                                   # options in the money are left out: before ex-days they trade for the dividend only
    g |= {"volume": log(volume, 1), "ratio": log(add(out_p, all_), add(out_c, all_)), "moneyness": share(add((out_c + out_p) * (K / F - 1), all_), volume),
          "short": share(add((out_c + out_p) * (left <= 7), all_), volume), "lottery": share(add(out_c * (n1 < 0.10)), volume)}
    # Walls: the strikes above and below the price where calls and puts have the most gamma; +1 = the price stands at the put wall, -1 = at the call wall.
    u, i = np.unique(t[live & (left <= 35)] * SIDE + np.rint(K[live & (left <= 35)] * 1000).astype(np.int64), return_inverse=True)
    near = live & (left <= 35)
    gc, gp, ut, uk = np.bincount(i, (v["gam"] * oc)[near]), np.bincount(i, (v["gam"] * op)[near]), u // SIDE, (u % SIDE) / 1000.0
    price = pd.Series(S, index=t).groupby(level=0).first().reindex(range(a, b)).to_numpy()
    up, dn = uk > price[ut - a], uk < price[ut - a]
    wall_c, wall_p = top(ut[up], uk[up], gc[up], a, b), top(ut[dn], uk[dn], gp[dn], a, b)
    g["walls"] = (wall_c + wall_p - 2 * price) / (wall_c - wall_p)
    # Pin: the strike with the most contracts of the coming week's expiries within 3% of the price: how far away, and its share of all of them. An
    # expiry of tomorrow is too late for us.
    near = live & (left <= 7) & (v["sess"] >= 2) & (np.abs(K / S - 1) <= 0.03)
    pin, g["pin_share"] = largest(t[near], K[near], both[near], a, b)
    g["pin"] = pin / price - 1
    # Max pain: where the holders of all options of the next monthly expiry would get the least.
    m = live & (v["sess"] >= 2) & (v["sess"] <= 10)
    m[m] = monthly(v["expiry"][m])
    k, block, at = K[m], v["block"][m], t[m]
    if len(k):
        start = np.r_[0, np.flatnonzero(np.diff(block)) + 1]
        size_ = np.diff(np.r_[start, len(block)])
        run = lambda w: (lambda s: s - np.repeat(s[start] - w[start], size_))(np.cumsum(w))                                         # noqa: E731
        rest = lambda w: np.repeat(np.add.reduceat(w, start), size_) - run(w)                                                    # noqa: E731
        pain = k * run(oc[m]) - run(oc[m] * k) + rest(op[m] * k) - k * rest(op[m])
        g["pain"] = top(at, k, -pain, a, b) / price - 1
        g["pain_left"] = top(at, v["sess"][m].astype(float), -pain, a, b)
    else:
        g["pain"], g["pain_left"] = np.full(b - a, np.nan), np.full(b - a, np.nan)
    if "o1c" not in v:
        return g
    # The second group's gauges, from the open interest one chain earlier. Dealers own the calls and are short the puts; options that expire today do not count,
    # and where a Greek is needed those without a price of their own do not either.
    oc, op, oc2, op2, near = v["o1c"] * v["pc"], v["o1p"] * v["pp"], v["o2c"] * v["pc"], v["o2p"] * v["pp"], left <= 10
    new = dc * np.nan_to_num(oc - oc2) - dp * np.nan_to_num(op - op2)        # without a quote on one of the two days nobody knows what was opened
    oc, op, open1 = np.nan_to_num(oc), np.nan_to_num(op), np.nan_to_num(v["o1c"]) + np.nan_to_num(v["o1p"])
    both, size = oc + op, add(dc * oc + dp * op)
    gamma = add(v["gam"] * both)
    late = {"gamma": share(add(v["gam"] * (oc - op)), gamma), "vanna": share(add(v["van"] * (oc - op)), add(np.abs(v["van"]) * both)), "charm": share(add(v["chm"] * (op - oc) * near), size),
            "put_volume": share(add(vp, all_), add(vc, all_)), "put_open": share(add(v["o1p"]), add(v["o1c"])), "crash_oi": add(v["o1p"] * (K / S < 0.85)),
            "new_delta": share(add(new), size), "short_share": share(add((vc + vp) * (left <= 7), all_), add(vc + vp, all_)),
            "expired": share(add(v["gam"] * both * (left <= 1)), gamma)}
    near = live & (left <= 4) & (np.abs(K / S - 1) <= 0.05)                 # the strike with the most contracts of the next days, within 5% of the price
    wall, late["wall_share"] = largest(t[near], K[near], open1[near], a, b)
    late["wall"] = np.where(np.isfinite(late["wall_share"]), wall / price - 1, np.nan)
    return g | {f"late_{k}": x for k, x in late.items()}


class Book:
    """Goes through the days one after the other: new positions, who opened them (see the top), and days with halved counts."""

    def __init__(self) -> None:
        self.old: dict | None = None
        self.bad = 0

    def day(self, x: dict[str, np.ndarray]) -> dict[str, float]:
        """x: the live rows of one day (id = contract, oc, op, vol, n1, gam, usd = 100 x price)."""
        n = len(x["id"])
        x |= {"nc": np.zeros(n), "np": np.zeros(n), "dv": np.zeros(n)}
        out = {}
        if self.old is not None and n:
            y = self.old
            i = np.minimum(np.searchsorted(y["id"], x["id"]), len(y["id"]) - 1)
            hit = y["id"][i] == x["id"]
            i = i[hit]
            many = (y["oc"] + y["op"])[i] > 100
            if many.sum() > 50 and np.median(((x["oc"] + x["op"])[hit] / np.maximum((y["oc"] + y["op"])[i], 1))[many]) < 0.6 and self.bad < 5:
                self.bad += 1
                return {"halved": 1.0}
            who = np.sign(y["dv"][i])                                    # yesterday's change of the contract's volatility goes with yesterday's trades
            usd, total = x["usd"], np.sum((x["oc"] * x["n1"] + x["op"] * (1 - x["n1"])) * x["usd"]) or np.nan                  # nan: nothing is open
            for k, delta in (("c", x["n1"]), ("p", 1 - x["n1"])):
                new = x["o" + k][hit] - y["o" + k][i]
                x["n" + k][hit] = np.clip(y["n" + k][i] + who * new, -x["o" + k][hit], x["o" + k][hit])
                out |= {"open_" + k: np.sum(new * (delta * usd)[hit]) / total, "buy_" + k: np.sum(who * new * (delta * usd)[hit]) / total}
            x["dv"][hit] = np.nan_to_num(x["vol"][hit] - y["vol"][i])
            out["book"] = -np.sum((x["nc"] + x["np"]) * x["gam"]) / (np.sum((x["oc"] + x["op"]) * x["gam"]) or np.nan)
        self.bad, self.old = 0, x if n else self.old
        return out


OPEN_INTEREST = ["gross", "gamma", "charm", "vanna", "week_puts", "week_gamma", "interest", "crash", "walls", "pin", "pin_share", "pain", "pain_left"]


def gauges(sym: str, end: str = DEV_END) -> pd.DataFrame:
    """One line per day of the chain: close, ret (total return); shares of all delta dollars: charm, vanna, week_puts (puts that expire within seven
    days), open_c, open_p (new positions), buy_c, buy_p (the same, with the sign of the buyer's side); gross (all gamma, in dollars) and shares of it: gamma (calls less puts),
    book (the learned dealers' book), week_gamma; interest, ratio (log of puts to calls, open and traded); volume (log), its moneyness, short (seven
    days or fewer), lottery (calls with a delta below 0.10); crash (puts with a delta below 0.05, of all puts); walls, pin, pin_share, pain, pain_left; volatility
    in per cent for 30 days: iv, put25, call25; funding (see `financing`); contango (log of VIX3M to VIX). late_...: the second group's (see `day_sums`)."""
    keep = _kept is not None and lab._junk_after is None
    if keep and (sym, end) in _kept:
        return _kept[sym, end]
    c = lab.chain(sym, end)
    c = c | {"o1": earlier(c, 1), "o2": earlier(c, 2)}
    days, parts, book, flows = c["days"], [], Book(), []
    paid = lab.yahoo(sym, end)["dividend"].loc[lambda d: d > 0]
    cuts = np.unique(np.r_[0, np.flatnonzero(np.diff(days.index.year)) + 1, len(days)])                       # year by year, to save memory
    for a, b in zip(cuts[:-1], cuts[1:]):
        x = strikes(c, a, b)
        g = day_sums(x, a, b) | {"iv": smile(x, 0.5, 30, a, b), "put25": smile(x, 0.75, 30, a, b), "call25": smile(x, 0.25, 30, a, b), "funding": financing(x, days, paid, a, b)}
        x = x[(x["left"] > 0) & np.isfinite(x["n1"])]
        v = {k: x[k].to_numpy() for k in ("oc", "op", "vol", "n1", "gam")} | {"id": x["expiry"].to_numpy(np.int64) * SIDE + np.rint(x["K"].to_numpy() * 1000).astype(np.int64) + lowered(c)[x["t"].to_numpy()],
                                                                               "usd": 100 * x["S"].to_numpy()}
        at = np.searchsorted(x["t"].to_numpy(), np.arange(a, b + 1))
        flows += [book.day({k: w[i:j] for k, w in v.items()}) for i, j in zip(at[:-1], at[1:])]
        parts.append(pd.DataFrame(g, index=days.index[a:b]))
    g = pd.concat(parts).join(pd.DataFrame(flows, index=days.index))
    if "halved" in g:
        g.loc[g.pop("halved") == 1, OPEN_INTEREST] = np.nan
    g.loc[np.diff(c["first"]) == 0] = np.nan                                       # a day without a chain
    g["volume"] = g["volume"].where(g["volume"] - g["volume"].rolling(63, min_periods=20).max().shift() < np.log(5))       # one day has fifty times the usual
    late = [k for k in g if k.startswith("late_")]                                    # a day without a chain is a day without an opinion in these rules
    g = g.ffill(limit=5).assign(**g[late]).assign(contango=np.log(days["vix3m"] / days["vix"]), close=days["close"], ret=(days["close"] + days["dividend"]) / days["close"].shift() - 1)
    if keep:
        _kept[sym, end] = g
    return g


# ------------------------------------------------------------------------------------------------ from gauges to signals
def unusual(x: pd.Series, n: int = 252) -> pd.Series:
    x = x.replace([np.inf, -np.inf], np.nan)
    m = x.rolling(n, min_periods=n // 2)
    return ((x - m.mean()) / m.std().where(lambda s: s > 1e-12)).clip(-2, 2)


def unexplained(y: pd.Series, x: pd.Series, n: int = 252) -> pd.Series:
    """What is left of y after its usual answer to x (regression over the last n days)."""
    m = lambda v: v.rolling(n, min_periods=n // 2).mean()                                                                          # noqa: E731
    slope = (m(x * y) - m(x) * m(y)) / (m(x * x) - m(x) ** 2)
    return y - m(y) - slope * (x - m(x))


def expiries(days: pd.DatetimeIndex, week: int = 3, weekday: int = 4) -> np.ndarray:
    """Row of the last session on or before every third Friday (or another weekday of another week of the month; Monday = 0)."""
    months = pd.date_range(days[0] - pd.offsets.MonthBegin(1), days[-1], freq="MS")
    friday = [d + pd.Timedelta(days=(weekday - d.dayofweek) % 7 + 7 * week - 7) for d in months]
    return np.array([days.searchsorted(f, "right") - 1 for f in friday if days[0] < f <= days[-1]])


def earning(days: pd.DatetimeIndex, first: int, last: int, value: np.ndarray | float = 1.0) -> pd.Series:
    """Rows on which to decide so that the position earns the returns of the sessions first .. last counted from the monthly expiry (0 = the expiry day)."""
    longer = days.append(next_session(days[-1:], np.arange(1, 32)))                                     # the expiry after the last day is known already
    y, value = np.zeros(len(longer) + 2), np.broadcast_to(value, len(days))
    for e in expiries(longer):
        for k in range(first, last + 1):
            if 0 <= e + k < len(y):
                y[e + k] = value[min(max(e - 2, 0), len(value) - 1)]
    return pd.Series(y[2:len(days) + 2], index=days)


def signals(g: pd.DataFrame, speed: float = 1.0) -> pd.DataFrame:
    """The signals of one fund by name, in units of about one; the last ones are for the option engine. speed 0.5, 2: half, double all windows."""
    w = lambda n: max(int(round(n * speed)), 1)                                                                                    # noqa: E731
    z = lambda x: unusual(x, w(252))                                                                                               # noqa: E731
    mean, total = (lambda x, n: x.rolling(w(n)).mean()), (lambda x, n: x.rolling(w(n)).sum())
    sd = g["ret"].ewm(span=63, min_periods=40).std()
    move = lambda n: (np.log1p(g["ret"]).rolling(w(n)).sum() / (sd * w(n) ** 0.5)).clip(-2, 2)                                     # noqa: E731
    gamma, demand, skew = z(g["gamma"]), z(mean(g["ratio"], 5)), (g["put25"] - g["call25"]) / g["iv"]
    late = lambda y: total(unexplained(y.diff(), g["ret"], w(252)), 5)                                                             # noqa: E731
    v = g["volume"].rolling(w(63), min_periods=20)
    s = {"gamma_calm": gamma, "gamma_echo": (move(5) * gamma).clip(-2, 2), "gamma_echo_1": (move(1) * gamma).clip(-2, 2), "book_echo": (move(5) * z(g["book"])).clip(-2, 2),
         "charm_buy": z(g["charm"]), "vanna_buy": z(g["vanna"] * (g["iv"] - g["iv"].rolling(w(63)).median())), "put_unwind": z(g["week_puts"]), "walls": 2 * g["walls"],
         "pin": (g["pin"] / (sd * 2**0.5)).clip(-2, 2) * (4 * g["pin_share"]).clip(upper=2), "max_pain": (g["pain"] / (sd * g["pain_left"] ** 0.5)).clip(-2, 2).where(g["pain_left"] >= 2),
         "after_expiry": earning(g.index, 1, 5, -(g["week_gamma"] / g["week_gamma"].rolling(w(252), min_periods=126).mean()).clip(0, 3).fillna(0).to_numpy()),
         "pc_volume": demand, "pc_interest": z(g["interest"]), "moneyness": z(mean(g["moneyness"], 5)), "skew_dear": -z(skew),
         "skew_rise": -z(late(skew)), "iv_surprise": -z(late(np.log(g["iv"]))),
         "crash_puts": -z(g["crash"].diff(w(21))), "lottery": -z(mean(g["lottery"], 21)), "hurry": -z(mean(g["short"], 21)),
         "climax": 1.5 * (((g["volume"] - v.mean()) / v.std() > 1) & (move(5) < -0.5)).rolling(w(10), min_periods=1).max(),
         "opened": z(total(g["open_c"] - g["open_p"], 21)), "put_buying": z(total(g["buy_p"], 5)),
         # for the option engine
         "gz": gamma.rolling(5).mean(), "dz": (demand + z(total(g["open_p"], 5))) / 2, "sk": (z(skew) + demand) / 2, "hz": z(mean(g["short"], 5)),
         "cyc": earning(g.index, -7, 0) - earning(g.index, 1, 8), "near": 100 * g["pin"].abs(),
         # second and fourth list
         "bz": z(g["book"]).rolling(5).mean(), "uz": z(g["gamma"] * g["gross"] / g["gross"].rolling(w(63), min_periods=20).mean()).rolling(5).mean(), "mz": z(move(21)).rolling(5).mean(),
         "funding": -z(g["funding"].rolling(w(5)).median()), "ct": z(g["contango"]).rolling(5).mean(), "qz": -z(np.log(g["iv"])).rolling(5).mean()}
    rv = lambda n: (g["ret"] ** 2).rolling(w(n)).mean() ** 0.5                                                                     # noqa: E731
    more = {"x_iv": z(np.log(g["iv"])), "x_rv5": z(np.log(g["iv"] / rv(5))), "x_rv21": z(np.log(g["iv"] / rv(21))), "x_ret5": move(5), "x_ret21": move(21), "x_contango": z(g["contango"])}
    return pd.DataFrame(s | more | late_signals(g, speed))


def late_signals(g: pd.DataFrame, speed: float = 1.0) -> dict[str, pd.Series]:
    """The signals of the second group, -1 .. +1, by name; the last three are for the option engine. speed: length of the memory of 252 days."""
    memory = int(round(252 * speed))
    s, mean = (lambda x: unusual(x, memory) / 2), (lambda x, n, least: x.rolling(n, min_periods=least).mean())                     # noqa: E731
    late = {k[5:]: g[k] for k in g if k.startswith("late_")}
    r = np.log(g["close"]).diff()
    sd = np.sqrt((r ** 2).ewm(span=63, min_periods=40).mean())
    usual, crash = late["wall_share"].rolling(memory, min_periods=30).median(), late["crash_oi"]
    p = {"gamma_turn": -(r / sd).clip(-2, 2) / 2 * s(late["gamma"]), "gamma_low": -s(late["gamma"]), "vanna_calm": late["vanna"] * s(g["iv"]), "charm": s(late["charm"]),
         "put_volume": s(mean(late["put_volume"], 5, 3)), "put_open": s(mean(late["put_open"], 21, 10)),
         "crash_oi": -s(np.log(mean(crash.where(crash > 0), 5, 3)).diff(21)), "skew_up": -s(((g["put25"] - g["call25"]) / g["iv"]).diff(5)),
         "new_delta": s(late["new_delta"].rolling(5, min_periods=3).sum()), "wall": (late["wall"] / (2 * sd)).clip(-1, 1).where(late["wall_share"] > usual, 0.0),
         "lottery_turn": -(r.rolling(5).sum() / (sd * 5 ** 0.5)).clip(-2, 2) / 2 * s(late["short_share"]).clip(lower=0)}
    p["flow_mix"] = pd.DataFrame(p).fillna(0.0).mean(axis=1) * 2                             # the average is smaller than its parts
    return p | {"zgamma": s(late["gamma"]), "zexpired": s(late["expired"].shift(1)), "wallfar": 100 * late["wall"].abs()}


def unit(q: pd.DataFrame, vol: float = 0.10) -> pd.Series:
    """The second group's size: the weight that gives a fund `vol` a year, by what is known at the close; moves in steps of a tenth, at most 2."""
    v = q["close"].pct_change() ** 2
    risk = np.sqrt(np.maximum(v.ewm(span=63, min_periods=40).mean(), v.expanding(40).mean()) * YEAR)
    return ((vol / risk).clip(upper=2.0) * 10).round() / 10


def learned(x: dict[str, pd.DataFrame], y: dict[str, pd.Series], until: int = 7) -> dict[str, pd.Series]:
    """How far y should be from its average: ridge regression on x, all funds together, fitted anew every January on the days whose y was known by then
    (y needs the `until` days after its own). The penalty halves what plain least squares would say about a signal of its own."""
    out = {f: pd.Series(np.nan, index=x[f].index) for f in x}
    for year in sorted({d for f in x for d in x[f].index.year}):
        past = pd.concat([x[f].assign(y=y[f]).loc[:f"{year - 1}"].iloc[:-until] for f in x]).dropna()
        if len(past) < 500:
            continue
        a = past.drop(columns="y")
        m, n = a.mean(), len(a)
        a = (a - m).to_numpy()
        b = np.linalg.solve(a.T @ a / n + np.eye(a.shape[1]), a.T @ (past["y"] - past["y"].mean()).to_numpy() / n)
        for f in x:
            now = x[f].index.year == year
            out[f][now] = ((x[f][now] - m) @ b).to_numpy()
    return out


# ------------------------------------------------------------------------------------------------ from signals to money
def lazy(x: pd.DataFrame, band: float = 0.25) -> pd.DataFrame:
    """A position follows its signal only when it is off by more than `band` (or when the signal goes to zero)."""
    y = x.fillna(0.0).to_numpy().copy()
    for t in range(1, len(y)):
        y[t] = np.where((np.abs(y[t] - y[t - 1]) > band) | (y[t] == 0), y[t], y[t - 1])
    return pd.DataFrame(y, index=x.index, columns=x.columns)


def level(r: pd.Series, times: float | None = None) -> pd.Series:
    """10% volatility a year with what was known two days before, or a fixed multiple of the size the rule has already. The simulator gives an account that waits
    rounding rests of 1e-16 a day; taken as results they would make the first size a trillion times too large."""
    x = r.where(r.abs() > 1e-12, 0.0).fillna(0.0)
    if times is None:
        x = lab.target_volatility(x[x.ne(0).cumsum() > 0]).replace([np.inf, -np.inf], np.nan).reindex(r.index).fillna(0.0)
    return x * (times or 1.0)


def blend(parts: list[pd.Series], times: float | None = None) -> pd.Series:
    """Equal weights of all parts that have begun."""
    x = pd.concat(parts, axis=1, sort=True)
    return level(x.where(x.fillna(0).abs().cumsum() > 0).mean(axis=1).fillna(0.0), times)


def dials(*tables: pd.DataFrame) -> tuple:
    """What lab.stressed() asks for: how many times the cost, and the tables so many days later."""
    return lab._stress["cost"], *(x.shift(lab._stress["delay"]).fillna(0.0) for x in tables)


def sessions(night: pd.DataFrame, day: pd.DataFrame, end: str, borrow: float = 0.01, least: float = 0.0002, careful: bool = False) -> pd.Series:
    """Daily net return of positions held for parts of a day. Row t: `night` = share of the capital held from the close before to the opening of t, `day` =
    from the opening to the close. A side costs one cent or 0.02% (`least`), whichever is more; nights cost bill interest, and `borrow` for sold shares. Obeys stressed().
    careful: early years of some foreign funds have no true opening price, or a wrong one; an order on such a day is not filled."""
    lab._note(night.shift(-2))                                      # for peek(): a night is decided at the close before the one at which it is bought,
    lab._note(day.shift(-1))                                        # a session at the close before it
    (cost, night, day), out = dials(night, day), 0.0
    bill = lab.yahoo("^IRX", end)["close"] / 100
    for f in night:
        d = lab.yahoo(f, end)
        n, y, side = night[f].reindex(d.index).fillna(0.0), day[f].reindex(d.index).fillna(0.0), lambda p: np.maximum(0.01 / (p * d["quoted"]), least) * cost      # noqa: B023
        if careful:
            good = ((d["open"] / d["close"].shift() - 1).abs() < 0.25) & ((d["open"] - d["close"]).abs() < 0.25 * d["close"]) & ~((d["high"] == d["low"]) & (d["open"] == d["close"]))
            n, y = n.where(good, 0.0), y.where(good, 0.0)
        nights = np.r_[0, np.diff(d.index).astype("timedelta64[D]").astype(int)]
        interest = (n * bill.reindex(d.index).ffill() + n.clip(upper=0).abs() * borrow) * nights / 360
        gross = n * ((d["open"] + d["dividend"]) / d["close"].shift() - 1) - interest + y * (d["close"] / d["open"] - 1)
        out = out + (gross - (n - y.shift().fillna(0)).abs() * side(d["close"]).shift().fillna(0) - (y - n).abs() * side(d["open"])).reindex(night.index).fillna(0.0)
    return out


def touching(size: pd.DataFrame, reach: pd.DataFrame, end: str) -> pd.Series:
    """Daily net return of two orders a session, `reach` (share of the price) above and below the opening, each closed at the close. size > 0: limit orders
    against the move, size < 0: stop orders with it; share of the capital per order. Row t of both tables is for the session of t. Obeys stressed()."""
    for x in (size, reach):
        lab._note(x.shift(-1))                                      # for peek()
    (cost, size, reach), out = dials(size, reach), 0.0
    for f in size:
        d = lab.yahoo(f, end)
        n, up = size[f].reindex(d.index).fillna(0.0), d["open"] * (1 + reach[f].reindex(d.index))
        down, cent = 2 * d["open"] - up, 0.01 / d["quoted"]
        # A limit order is filled when the price went through it by a cent, a stop order when it was reached.
        sold, bought = d["high"] >= up + cent * (n > 0), d["low"] <= down - cent * (n > 0)
        gross = (n * (sold * (up - d["close"]) + bought * (d["close"] - down)) / d["open"]).fillna(0.0)
        out = out + (gross - n.abs() * (sold | bought) * 2 * cost * np.maximum(cent / d["close"], 0.0002)).reindex(size.index).fillna(0.0)
    return out


def settling(ticker: str, end: str, week: int = 3, weekday: int = 4, months: int = 12) -> pd.DataFrame:
    """Share of the capital in a fund during the session at whose opening the options are settled, 0 on other days: the volatility of a year shared out
    among 12 expiries (or 4, those of the quarters). Column night: held from the close before to the opening."""
    d = lab.yahoo(ticker, end)
    on = np.isin(np.arange(len(d)), expiries(d.index, week, weekday)) & ((months == 12) | (d.index.month % 3 == 0))
    size = 0.10 / months**0.5 / d["close"].pct_change(fill_method=None).ewm(span=63, min_periods=40).std().shift(2)
    return pd.DataFrame({ticker: size.where(on, 0.0).clip(upper=10).fillna(0.0)})


# Where index options are settled at the opening of an expiry day (fund, week of the month, weekday), and where later in the day.
OPENING = (("XIU.TO", 3, 4), ("CSSMI.SW", 3, 4), ("STW.AX", 3, 3), ("1321.T", 2, 4))
LATER = (("EXS1.DE", 3, 4), ("ISF.L", 3, 4), ("CAC.PA", 3, 4), ("069500.KS", 2, 3))


def abroad(places: tuple, end: str) -> list[pd.DataFrame]:
    """`settling` for foreign funds. Their prices are fetched when they are not on the disk yet; without the network the fund is left out."""
    out = []
    for f, week, weekday in places:
        try:
            out.append(settling(f, end, week, weekday))
        except (OSError, ValueError) as e:
            warnings.warn(f"{f} is left out: {e}", stacklevel=2)
    return out


class Desk:
    """The data up to `end` and the ways to trade on them. speed (length of all windows) is for the attacks on what looks good; cost and delay are asked for
    by lab.stressed()."""

    def __init__(self, end: str, speed: float = 1.0) -> None:
        self.end, self.speed = end, speed
        self.g = {f: gauges(f, end) for f in FUNDS}
        self.s = {f: signals(self.g[f], speed) for f in FUNDS}
        self.days = self.g["SPY"].index
        self.size = pd.DataFrame({f: 0.10 / YEAR**0.5 / self.sd(f) for f in FUNDS}).reindex(self.days)                     # 10% volatility a year in each fund
        self.panel = lab.prices(end)["price"].index

    def sd(self, f: str) -> pd.Series:
        return self.g[f]["ret"].ewm(span=63, min_periods=40).std()

    def each(self, k: str) -> pd.DataFrame:
        return pd.DataFrame({f: self.s[f][k].reindex(self.days) for f in FUNDS})

    def trade(self, x: pd.DataFrame, times: float | None = None) -> pd.Series:
        """Positions in the funds, x = 1: 10% volatility a year. The size follows the volatility of the fund once a week, the signal every day."""
        weekly = self.size.where(pd.Series(np.arange(len(self.days)) % 5 == 0, index=self.days)).ffill()
        w = (lazy(x) * weekly).div(x.notna().sum(axis=1).clip(lower=1), axis=0).fillna(0.0).clip(-2, 2)
        return level(lab.funds(w, self.end)["net"], times)

    def thirds(self, k: str) -> pd.DataFrame:
        """The second group's weights: a third of the capital's risk in each fund, also before QQQ has a chain."""
        x = pd.DataFrame({f: unit(lab.yahoo(f, self.end)).reindex(self.days) for f in FUNDS})
        return (lazy(self.each(k), 0.1) * x).fillna(0.0) / len(FUNDS)

    def futures(self, x: pd.Series, *markets: str) -> pd.Series:
        """x = 1: a usual position in each of the markets, missing: none. A few days are holidays for the chain only."""
        x = 10 * x.reindex(self.panel.union(self.days)).ffill(limit=5).reindex(self.panel)
        return lab.futures(pd.DataFrame({k: x for k in markets}), self.end, start=str(self.days[0].date()))["net"]

    def hedged(self, text: str, f: str) -> pd.DataFrame:
        """One fund. The engine's hedge costs a fixed number of dollars a share, the lab asks for one cent or 0.02% of the price, whichever is more: what a
        cent takes away tells how many shares were traded, and these pay the right price. Shares sold short for the hedge cost BORROW a year."""
        free, cent = (lab.options(text, f, self.end, self.s[f][ENGINE], stock_half=x, borrow=BORROW) for x in (0.0, 0.01))
        side = np.maximum(0.01, HEDGE_SIDE * self.g[f]["close"].reindex(free.index))                                # stressed(cost=2) doubles the cent, and so this
        return free - (free - cent).mul(side / 0.01, axis=0)

    def options(self, rules: dict[str, str]) -> dict[str, pd.Series]:
        """Rules in the language of the option engine, several parts of a rule divided by '; ', in all three funds."""
        text = "; ".join(f"{k}.{i}: {part}" for k, rule in rules.items() for i, part in enumerate(rule.split("; ")))
        r = {f: self.hedged(text, f) for f in FUNDS}
        rule = lambda x, k: level(x[[c for c in x if c.startswith(k + ".")]].sum(axis=1), 1.0 if k in TIMES else None)              # noqa: E731
        return {k: blend([rule(x, k) for x in r.values()], TIMES.get(k)) for k in rules}


ENGINE = ["gz", "dz", "cyc", "sk", "hz", "rz", "near", "rg", "lz", "ct", "qz", "bz", "uz", "mz", "zgamma", "zexpired", "wallfar"]       # signals for the option engine
SOLD, BOUGHT = "legs=-1P:atm,-1C:atm", "legs=+1P:atm,+1C:atm"
HEDGE_SIDE = 0.0002             # share of the price a side, at least a cent: rule 4 of the lab. A big fund's true spread is smaller
BORROW = 0.01                   # a year for shares sold short, as in lab.funds; twice as much at double cost
MONTH, WEEK = "dte=30 exit=10 hedge=daily", "dte=7 hedge=daily calm=20"


def steps(gauge: str, legs: str = SOLD) -> str:
    """A quarter of the size for every step of the gauge."""
    return "; ".join(f"{legs} {WEEK} size=0.25 if={gauge}>{x}" for x in (0, 0.5, 1, 1.5))


OPTION_RULES = {
    "straddle_gamma": f"{SOLD} {MONTH} while=gz>0; {BOUGHT} {MONTH} while=gz<0",
    "straddle_demand": f"{SOLD} {MONTH} while=dz>0; {BOUGHT} {MONTH} while=dz<0",
    "straddle_cycle": f"{SOLD} dte=45 exit=10 hedge=daily while=cyc<0; {BOUGHT} dte=45 exit=10 hedge=daily while=cyc>0",
    "skew_trade": f"legs=-1P:d25,+1C:d25 {MONTH} while=sk>0.5; legs=+1P:d25,-1C:d25 {MONTH} while=sk<-0.5",
    "hurry_calendar": "legs=-1P:atm@7,-1C:atm@7,+1P:atm@45,+1C:atm@45 dte=7 hedge=daily while=hz>0",
    "rel_straddle": f"{SOLD} {MONTH} while=rz>0; {BOUGHT} {MONTH} while=rz<0",
    "pin_fly": "legs=-1P:atm,+1P:-3,-1C:atm,+1C:+3 dte=3 if=near<0.5&gz>0",
    # second list
    "calm_week": f"{SOLD} {WEEK} if=gz>0", "calm_month": f"{SOLD} {MONTH} calm=20 while=gz>0", "calm_hold": f"{SOLD} {MONTH} calm=20 if=gz>0.5 while=gz>-0.5",
    "calm_fly": f"legs=-1P:atm,+1P:-3,-1C:atm,+1C:+3 {WEEK} if=gz>0", "storm_week": f"{BOUGHT} {WEEK} if=gz<-1", "between_week": f"{SOLD} {WEEK} if=rg>0; {BOUGHT} {WEEK} if=rg<0",
    "calm_learned": f"{SOLD} {WEEK} if=lz<0", "control_always": f"{SOLD} {WEEK}", "control_contango": f"{SOLD} {WEEK} if=ct>0", "control_quiet": f"{SOLD} {WEEK} if=qz>0",
    # fourth list
    "calm_sized": steps("gz"), "calm_sized_wings": steps("gz", "legs=-1P:atm,+1P:-5,-1C:atm,+1C:+5"), "calm_sized_usd": steps("uz"), "calm_sized_learned": steps("bz"),
    "control_sized_quiet": steps("qz"), "control_sized_contango": steps("ct"), "control_sized_rally": steps("mz"),
}
OTHER_RULES = {
    "vol_long_gamma": f"{SOLD} dte=30 hedge=daily while=zgamma>0", "vol_short_gamma": f"{BOUGHT} dte=30 hedge=daily while=zgamma<-0.5",
    "vol_release": f"{BOUGHT} dte=30 hedge=daily exit=21 if=zexpired>0.5", "pin_fly_week": "legs=-1P:atm,+1P:-3,-1C:atm,+1C:+3 dte=7 if=wallfar<1",
}
NAMES = [*FIRST_LIST, *SECOND_LIST, *THIRD_LIST, *FOURTH_LIST, *OTHER_LIST, *OTHER_SECOND_LIST]
TRIED = len(NAMES) + 39         # other thresholds, lengths, steps and hedges of calm_week, climax, the controls and calm_sized were looked at too: luck had more chances
DEALERS, BUYERS = NAMES[:NAMES.index("pc_volume")], NAMES[NAMES.index("pc_volume"):NAMES.index("rel_pc")]
LATE = NAMES[NAMES.index("gamma_turn"):NAMES.index("gamma_turn_day")]
BETWEEN = {"rel_pc": "pc_volume", "rel_moneyness": "moneyness", "rel_skew": "skew_dear", "rel_echo": "gamma_echo", "rel_charm": "charm_buy",
           "rel_put_buying": "put_buying", "rel_funding": "funding"}


def apart(x: pd.DataFrame) -> pd.DataFrame:
    """One fund against the others."""
    return x.sub(x.mean(axis=1), axis=0).where(x.notna().sum(axis=1) >= 2)


def regressions(d: Desk) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """What a regression on all signals of the first two groups and the state of the market expects of the five sessions after the next close: the size of
    the moves against the implied volatility, and their sum in units of the usual."""
    columns = [*DEALERS, *BUYERS, *(c for c in d.s["SPY"] if c.startswith("x_"))]
    x = {f: d.s[f][columns].fillna(0.0).where(d.s[f][["gz", "x_iv", "x_rv21", "x_contango"]].notna().all(axis=1)) for f in FUNDS}
    ahead = lambda r: sum(r.shift(-k) for k in range(2, 7))                                                                       # noqa: E731
    moves = {f: np.log((ahead(d.g[f]["ret"] ** 2) / 5 * YEAR).clip(lower=1e-6) ** 0.5 / d.g[f]["iv"] * 100) for f in FUNDS}
    path = {f: ahead(d.g[f]["ret"]) / d.sd(f) / 5**0.5 for f in FUNDS}
    return learned(x, moves), pd.DataFrame(learned(x, path)).reindex(d.days)


def sized(parts: list[pd.Series], power: float) -> pd.Series:
    """The sum of rules that have their size already, by the number (or its root) of those that have begun."""
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    x = pd.concat(parts, axis=1, sort=True).fillna(0.0)
    return x.sum(axis=1) / x.ne(0).cummax().sum(axis=1).clip(lower=1) ** power


def variants(d: Desk) -> pd.DataFrame:
    """All rules of the first group."""
    end = d.end
    expected_moves, expected_path = regressions(d)
    dz, rg = apart(d.each("dz")), apart(d.each("gz"))
    for f in FUNDS:
        d.s[f] = d.s[f].assign(rz=dz[f], rg=rg[f], lz=expected_moves[f])
    out = {k: d.trade(d.each(k), TIMES.get(k)) for k in (*DEALERS, *BUYERS, "funding")}
    out |= {k: d.trade(apart(d.each(of))) for k, of in BETWEEN.items()}
    unit = lambda x: x.div((x**2).mean(axis=1).expanding(20).mean() ** 0.5, axis=0).clip(-2, 2)                                      # noqa: E731
    out |= {"learner": d.trade(unit(expected_path)), "learner_between": d.trade(unit(apart(expected_path)))}

    spy = d.s["SPY"]
    out |= {"vx_gamma": d.futures(-spy["gz"], "VX"), "vx_demand": d.futures(-spy["pc_volume"], "VX"), "vx_cycle": d.futures(spy["cyc"], "VX"),
            "climax_vix": d.futures(-1.0 * (spy["climax"] > 0), "VX"), "fear_havens": d.futures(-spy["pc_volume"], "ZN", "GC", "6J")}
    out |= d.options(OPTION_RULES)

    # Parts of a day. The third Friday needs no chain, so it begins with the funds; every expiry gets the volatility of a year by the root of twelve.
    close = pd.DataFrame({f: lab.yahoo(f, end)["close"] for f in FUNDS})
    night = 0.10 / 12**0.5 / close.pct_change(fill_method=None).ewm(span=63, min_periods=40).std().shift(2)
    night = night.where(pd.Series(np.isin(np.arange(len(close)), expiries(close.index)), index=close.index), 0.0)
    night = night.div(night.gt(0).sum(axis=1).clip(lower=1), axis=0).fillna(0.0)
    part = lambda n, y, **k: sessions(n, y, end, **k)                                                                      # noqa: E731
    out |= {"third_friday": part(night, -night), "third_friday_night": part(1.4 * night, 0 * night)}
    out["third_quarter"] = sized([part(w, -w, careful=True) for w in (settling(f, end, months=4) for f in (*FUNDS, "DIA"))], 1)
    out |= {k: sized([part(w, -w, least=0.0005, careful=True) for w in abroad(places, end)], 0.5) for k, places in (("third_abroad", OPENING), ("third_abroad_control", LATER))}
    out["third_world"] = sized([out["third_friday"], out["third_abroad"]], 0.5)
    third = d.size / 3
    echo = (d.each("gamma_echo_1").where(lambda v: v.abs() > 1, 0.0) * third).shift().fillna(0.0).clip(-2, 2)
    low = ((d.each("gz") < -0.5) * third).shift(2).fillna(0.0).clip(0, 2)
    gamma, third = d.each("gamma_calm").shift(), third.shift().clip(0, 2)
    reach = pd.DataFrame({f: d.g[f]["iv"].reindex(d.days) for f in FUNDS}).shift() / 100 / YEAR**0.5 / 2
    touch = lambda n: touching(n, reach, end)                                                                             # noqa: E731
    few = {"echo_open": part(0 * echo, echo), "night_paid": part(low, 0 * low),
           "fade_range": touch(third.where(gamma > 0, 0.0)), "ride_range": touch(-third.where(gamma < 0, 0.0)), "control_fade": touch(third)}
    out |= {k: level(r, TIMES[k]) for k, r in few.items()}

    mixes = {"mix_dealers": DEALERS, "mix_buyers": BUYERS, "mix_between": [k for k in BETWEEN if k in FIRST_LIST],
             "mix_volatility": ["vx_gamma", "vx_demand", "vx_cycle", *(k for k in OPTION_RULES if k in FIRST_LIST)],
             "mix_all": ["mix_dealers", "mix_buyers", "mix_between", "mix_volatility", "third_friday", "third_friday_night", "echo_open"], "book": ["calm_week", "third_friday", "climax"],
             "book_sized": ["calm_sized", "third_friday", "climax"]}
    for k, parts in mixes.items():
        out[k] = blend([out[p].loc[d.days[0]:] for p in parts], TIMES.get(k))
    return pd.DataFrame(out).fillna(0.0)


def others(d: Desk) -> pd.DataFrame:
    """All rules of the second group that need a chain."""
    out = {k: lab.funds(d.thirds(k), d.end)["net"] for k in LATE}
    for k in ("gamma_turn", "charm"):
        w = d.thirds(k).shift().fillna(0.0)
        out[f"{k}_day"] = sessions(0 * w, w, d.end)
    o = d.hedged("; ".join(f"{k}: {rule}" for k, rule in OTHER_RULES.items()), "SPY")
    out |= {k: level(o[k]) for k in o}
    for k, market, x in (("es_flow", "ES", d.s["SPY"]["flow_mix"]), ("vix_gamma", "VX", -d.s["SPY"]["zgamma"]), ("vix_fear", "VX", -d.s["SPY"]["put_volume"])):
        out[k] = d.futures(lazy(x.to_frame(), 0.1).iloc[:, 0].where(x.notna()), market)
    return pd.DataFrame(out)


def calendar(end: str = DEV_END, speed: float = 1.0) -> pd.DataFrame:
    """The rules of the second group that need no option quotes. Row t decides at its close what is held after the close of session t+1, that is during
    session t+2, or from the opening to the close of session t+1."""
    lab.guard(end)
    index = {n: lab.yahoo(t, end)["close"] for n, t in (("vix", "^VIX"), ("skew", "^SKEW"), ("vvix", "^VVIX"))}
    s, tables, night, day, quarterly, settle = (lambda x: unusual(x, int(round(252 * speed))) / 2), {}, {}, {}, {}, {}                 # noqa: E731
    for f in FUNDS:
        d = lab.yahoo(f, end)
        days, size = d.index, unit(d)
        x = {n: v.reindex(days.union(v.index)).ffill().reindex(days) for n, v in index.items()}
        one = next_session(days)
        two, expiry = next_session(one), third_fridays(days)
        mine, after = week_of(two).isin(week_of(expiry)), week_of(two).isin(week_of(expiry) + pd.Timedelta(days=7))
        quarter = week_of(two).isin(week_of(expiry[expiry.month % 3 == 0]))
        on = lambda yes, a, b: pd.Series(np.where(yes, a, b), days)                                                           # noqa: B023, E731
        p = pd.DataFrame({"expiry_week": on(mine, 1.0, -1 / 3), "week_after": on(after, -1.0, 1 / 3), "quarter_expiry": on(quarter, 1.0, 0.0), "vanna_week": on(mine, 1.0, 0.0) * s(x["vix"]),
                          "tail_index": -s(x["skew"].diff(5)), "vvix_index": -s(np.log(x["vvix"] / x["vix"]))})
        tables[f] = lazy(p, 0.1).mul(size, axis=0).fillna(0.0) / len(FUNDS)
        third = size.fillna(0.0) / len(FUNDS)
        night[f], day[f], settle[f] = (on(two.isin(expiry), 1.0, 0.0) * third).shift(2), (on(one.isin(expiry), -1.0, 0.0) * third).shift(), (on(one.isin(vix_settlements(days)), 1.0, 0.0) * third).shift()
        quarterly[f] = day[f] * (days.month % 3 == 0)
    out = {k: lab.funds(pd.DataFrame({f: w[k] for f, w in tables.items()}).fillna(0.0), end)["net"] for k in tables["SPY"]}
    # One night a month is a small bet; it stays at the size of the funds (its volatility over all days would say nothing about that night).
    only = lambda x: (lambda x: (0 * x, x))(pd.DataFrame(x).fillna(0.0))                                                    # noqa: E731
    out |= {"spike_night": sessions(*only(night)[::-1], end), "spike_day": sessions(*only(day), end), "spike_quarter": sessions(*only(quarterly), end), "settle_funds": sessions(*only(settle), end)}
    v = lab.yahoo("VIXY", end)
    size, expiry = unit(v).where(np.arange(len(v)) >= 40, 0.0), third_fridays(v.index)
    two = next_session(next_session(v.index))
    release = [bool(((expiry < t) & (expiry >= t - pd.Timedelta(days=7))).any()) for t in two]
    out["release_vix"] = lab.funds(size.where(release, 0.0).fillna(0.0).to_frame("VIXY"), end)["net"]
    out["settle_vix"] = sessions(*only((-size.where(next_session(v.index).isin(vix_settlements(v.index)), 0.0)).shift().to_frame("VIXY")), end)
    return pd.DataFrame(out)


def run(end: str = DEV_END, speed: float = 1.0) -> pd.DataFrame:
    """speed 0.5, 2: half, double all windows of the first group, and the memory of 252 days of the second one."""
    lab.guard(end)
    d = Desk(end, speed)
    return pd.concat([variants(d), others(d), calendar(end, speed)], axis=1).sort_index()[NAMES]


def attack() -> pd.DataFrame:
    """Per variant: Sharpe and t of alpha as tested, Sharpe with double cost, one more day of delay, half and double windows, without the best year; peeks = the
    dates of a peek test at which it differed."""
    sharpe = lambda x: x.mean() / x.std() * YEAR ** 0.5                                                                      # noqa: E731
    life = lambda d: d.where(d.fillna(0).ne(0).cumsum() > 0)                                                                 # noqa: E731
    global _kept
    _kept = {}
    try:
        r = run()
        v = lab.judge(r, TRIED)
        out = pd.DataFrame({"sharpe": sharpe(life(r)), "t": v["t"], "p_luck": v["p_luck"]})
        with lab.stressed(cost=2):
            out["cost2"] = sharpe(life(run()))
        with lab.stressed(delay=1):
            out["late"] = sharpe(life(run()))
        out["half"], out["double"] = sharpe(life(run(speed=0.5))), sharpe(life(run(speed=2)))
    finally:
        _kept = None
    by = r.fillna(0).groupby(r.index.year).sum()
    out["no_best_year"] = pd.Series({c: sharpe(life(r)[c][r.index.year != by[c].idxmax()]) for c in r})
    bad = lab.peek(run, CUTS)
    print("peek:", bad)
    out["peeks"] = pd.Series({c: ";".join(d for d, names in bad.items() if c in names) for c in r})
    return out.sort_values("t", ascending=False)


# Evenings on which the rules hold something that matters: before the crashes, before third Fridays (also of a quarter), before a day of VIX settlement, before the
# worst days of calm_sized.
CUTS = ("2008-10-03", "2011-08-04", "2014-01-23", "2014-03-20", "2015-08-20", "2016-02-16", "2016-09-08", "2017-05-16", "2018-02-01", "2018-02-08")


def main(argv: list[str]) -> int:
    if "attack" in argv:
        print(attack().round(2).to_string())
    else:
        lab.finish("option_flow", run(), CANDIDATES, TRIED)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
