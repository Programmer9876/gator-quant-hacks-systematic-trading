"""
macro.py -- what one market says about another in the next weeks and months, and what to hold against what.

    python -m src.cme.alpha.macro                # all variants -> results/cme/alpha/macro.csv, and the verdict of alpha_lab
    python -m src.cme.alpha.macro neighbours     # the book macro_book_all_slow with half and double settings

Data: the 43 futures, the VIX future and the gauges of lab.prices(); daily closes of stock indexes and funds from Yahoo; foreign bond futures of
pysystemtrade (to look at, never traded, and read one day late because some of them are quoted in another time zone).
There are no economic statistics here: as they were first published they cannot be reached, and their revised history would be a look into the future.
Growth, inflation, the central bank, the dollar and the appetite for risk are read from prices that somebody paid that day.

Two groups worked on this topic without knowing of each other, and both are kept as they were. PART ONE, the rules (names end with their setting, three
settings each): class World. PART TWO, the ideas (one setting for all of them) and the books made of them: class Drivers. Some names meet: low_beta,
carry_neutral, trend_neutral, carry_minvar and trend_minvar without a number are ideas, with a number they are rules, and measure correlations, momentum and
risk in their own way. rates_to_fx and rate_gap_N, local_stocks_to_fx and stock_gap_N ask the same question as well.

RESULTS on the development years, after costs, on the code and data repaired by the end of 2026 (the whole table: macro_verdict.csv).
 145 variants in the table, 202 tried in all. x2 = Sharpe ratio when everything costs twice as much, late = one more day of delay.
                          Sharpe  halves       t of alpha (halves)   p_luck  x2    late
   macro_book_all_slow     1.13   1.05  1.21   4.40 (2.03  4.75)     0.005   0.99  1.11    candidate. The t-value is 3.44 at double cost
   bonds_stocks_63         0.42   0.30  0.54   2.73 (1.36  2.58)     0.39    0.30  0.40    no candidate any more, see AUDIT. t-value 2.07 at double cost
   macro_book_learned      0.84   0.78  0.91   2.04 (0.20  3.16)     0.93    0.71  0.82    no candidate: the book asks for 2.5. So the signs given by hand, by people who
                                                                                          knew these years, make about half of the alpha of macro_book_all_slow
 Nothing else changed its daily returns but the three stress_vix rules (new VX prices of November and December 2018: -0.10 to -0.12 for 10 days, -0.04 to
 -0.09 for 21) and the six credit rules (funds pay the spread of the price a share really had: at most 0.03). The t-values moved more, because the
 yardstick is stricter now: mostly the new size of put selling, then stocks without any sizing. It was 2.88 for bonds_stocks_63, 4.45 for
 macro_book_all_slow and 2.15 for macro_book_learned; the largest moves were stock_bond_votes 2.99 to 3.68 and credit_leads 1.19 to 1.82.
 Part one, Sharpe ratio (t of alpha) for the three settings in the order of the lists:
   many 0.32 (0.0) 0.24 (-0.3) 0.08 (-0.7)                near 0.21 (-0.5) 0.38 (0.3) 0.55 (1.3)            cluster 0.27 (0.7) 0.33 (0.6) 0.19 (-0.5)
   economy 0.31 (0.6) 0.35 (0.6) 0.49 (1.3)               rate_gap 0.02 (-0.2) -0.01 (-0.5) -0.01 (-0.6)    stock_gap 0.11 (0.9) 0.22 (1.4) 0.12 (0.9)
   foreign_bonds -0.21 (-1.3) -0.01 (0.1) -0.03 (0.3)     fx_curve 0.01 (0.1) -0.11 (-0.4) -0.22 (-0.9)     fair_value -0.65 (-3.2) -0.35 (-1.3) -0.21 (-0.4)
   rest_rev -1.81 (-9.6) -1.41 (-7.1) -0.86 (-3.5)        rest_mom -0.30 (-3.2) -0.03 (-1.7) 0.56 (1.6)     low_beta -0.57 (-2.7) -0.39 (-1.7) -0.34 (-1.4)
   class_mom 0.24 (-1.7) 0.19 (-2.5) 0.56 (0.3)           bonds_stocks 0.42 (2.7) 0.30 (1.8) 0.17 (1.1)     parity_exit 0.66 (0.5) 0.67 (0.5) 0.67 (0.5)
   stress_vix -0.36 (0.1) -0.12 (0.9) -0.09 (0.8)         trend_neutral 0.68 (0.5) 0.52 (0.2) 0.35 (0.0)    carry_neutral 0.69 (0.9) 0.73 (2.1) 0.54 (1.5)
   stocks_by_bonds 0.24 (1.2) 0.19 (0.4) 0.20 (0.3)       bonds_by_stocks 0.27 (2.4) 0.22 (2.2) -0.01 (1.4) easy_money 0.02 (0.0) -0.03 (-0.6) 0.10 (0.0)
   carry_minvar 0.62 (0.8) 0.77 (1.5) 0.81 (1.2)          trend_minvar 0.57 (-0.6) 0.70 (-0.1) 0.76 (0.3)   policy_curve 0.32 (1.4) 0.53 (2.4) 0.63 (2.8)
   credit_follow -0.10 (-1.2) 0.33 (0.0) 0.57 (0.7)       credit_hedged -0.94 (-2.6) -0.51 (-1.3) -0.32 (-0.8)
   bonds_stocks_31 0.43 (2.9)     bonds_stocks_avg 0.34 (2.2)     chooser 0.97 (1.3)
 Part two: the books 1.18 (4.9) macro_book_all, 1.08 (4.3) macro_book, 1.07 (4.3) macro_book_families, 1.04 (3.9) macro_book_slow, 0.99 (3.1) macro_book_by_past,
   0.85 (2.9) macro_book_hedged. Above a t-value of 2.5 without being named, because they were not chosen before their results: stock_bond_votes 0.54 (3.7),
   carry_minvar 0.86 (2.8), carry_neutral 0.70 (2.7), growth_mom 0.63 (2.7), yield_gap 0.13 (2.6). Half and double settings and averages of 5 to 63 days of
   macro_book_all_slow: Sharpe ratio 0.98 to 1.19, t-value 3.28 to 4.89.
 Look ahead: peek() of all 145 variants on 1999-01-04, 2008-09-10, 2008-10-01, 2011-08-01, 2015-08-20 and 2018-02-01 (first days of months and years, a day on
   which the slow learners decide, days before crashes) finds nothing, and shorter() to 2016-12-30 finds nothing. The engine's classic mixes and its list of live
   markets were made from the true file in earlier tests, so trend_neutral_N, carry_neutral_N and the minvar_N had not been tested in full; now they are made from the junk
   as well. Out of reach stay dividends (credit_premium, yield_gap, the funds with their payments), the calendar, and parity_exit_120 and _250 on the last date.

 AUDIT of macro_book_all_slow. A second program written from the text of the lists alone has a correlation of 0.87 with it, but only a Sharpe ratio of 0.86 and a t-value of 2.6:
   part of the result hangs on details that the text leaves open. The rest is no old friend: with a plain trend of the same classes over 3, 6 and 12 months among the known the
   t-value is 4.5, with the neutral and minimum-variance books too 4.0. Without one group of markets 3.0 (interest rates) to 4.7, without the best year 3.9, without the ten best days 3.9.
   1990 to 1994 the Sharpe ratio was 0.28. In whole contracts: 0.87 with 100,000 dollars, 1.02 with 250,000, 1.13 with a million (t-value 3.0, 3.5, 4.3).
   cheapest_hedge is in the book although it is always long the S&P and its havens; without it the t-value is 4.4. Worst day -6.5% (27 October 1997). The moves of 19 October 1987 on all later positions (sizes estimated): a loss of 3% in the middle, 27% on the worst day in a hundred.

================================================================ PART ONE: THE RULES
FIRST LIST OF RULES (written with its signs before any result was seen; three settings each: about half, usual, about double)
 many_H          Twenty-odd gauges, each a poor forecaster. For every market and every gauge one slope, learned from the past only; the forecast is the
                 plain average (Rapach, Strauss, Zhou 2010). H = days ahead. The market's own average gain is not part of it.
 near_Q          The Q% of past months whose state of the world was most like today's (seven gauges, change over a year; Mulliner, Harvey, Xia, Fang, van
                 Hemert 2025): hold what did better than usual in the month after them.
 cluster_K       The same with K groups of months found by k-means, fitted again every year.
 economy_N       Growth, inflation, policy and fear read from prices over N days, and a fixed table who likes what (Brooks 2017).
 rate_gap_N      A currency follows the change over N days of its interest rate against that of the dollar.
 stock_gap_N     A currency follows its country's stock index against the American one (money goes where it was earned).
 foreign_bonds_N American bonds follow the foreign ones that have run ahead of them.
 fx_curve_S      A currency whose yield curve is flatter than the others' rises (Ang, Chen 2010). S = days of smoothing.
 fair_value_N    A currency that has left the value given by stocks, bonds, oil, gold and copper (regression over N days) comes back.
 rest_rev_N      What the five common factors do not explain in the last N days is given back; factor-neutral book.
 rest_mom_N      What they do not explain in the last N days, without the last month, goes on; factor-neutral book.
 low_beta_N      In every group long the markets that move little with it, short those that move much, at the same risk (Frazzini, Pedersen 2014).
 class_mom_N     Relative strength between asset classes, not inside them; long the strong, short the weak.
 bonds_stocks_N  Rising bonds are good for stocks, rising stocks bad for bonds (Pitkaejaervi, Suominen, Vaittinen 2020).
 parity_exit_N   Equal risk in stocks, notes, gold and commodities; bonds are left while they fall together with stocks over N days.
 stress_vix_N    Long the VIX future while the average of the fear gauges has risen over N days, short nothing.
 trend_neutral_K, carry_neutral_K     the classic mixes with the first K common factors of all markets taken out of the book.

SECOND LIST OF RULES (made after the results of the first: bonds -> stocks had looked best, the neutral carry book second; written before its own results)
 bonds_stocks_31, bonds_stocks_avg    a shorter neighbour, and the plain average of the three settings of the first list.
 stocks_by_bonds_N, bonds_by_stocks_N the two halves of the rule on their own.
 easy_money_N    If cheaper money is the reason, rising bonds should help everything that lives on growth: stocks, industrial metals, energy and the
                 currencies of commodity countries.
 carry_minvar_S, trend_minvar_S       the classic mixes as minimum-variance books: inverse of the correlation matrix, shrunk by S% towards no correlation.
 policy_curve_N  Falling bill yields steepen the curve: long five-year notes against bonds at the same risk; rising ones flatten it.
 credit_follow_N Risky bonds trade rarely and follow stocks late (Hong, Lin, Wu 2012): funds of them are held while stocks have risen over N days.
 credit_hedged_N The same with SPY and IEF sold against it by past betas.
 chooser         Every new year: the plain average of those rules of the first list whose profit to date has a t-value above 1.

WHAT THE ATTACKS SAID ABOUT THE TWO CANDIDATES OF THAT TIME. Bonds and stocks: the same rule, before costs, was positive in five other countries (Britain, Canada, Japan,
Germany, Switzerland) apart from one setting in Switzerland. Policy and curve: every pair of Treasury futures works, but not the three-month rate future
against ten-year notes, and not the European curve after Euribor from 2008 to 2018. Neither passes a t-value of 2.5 at double cost.
AFTERWARDS policy_curve_252 failed the pass mark of countries.py (it lost abroad) and is no candidate any more; bonds and stocks passed it.
AUDIT: bonds_stocks_63 left the candidates as well. The list says "about half, usual, about double", so 126 days is the usual setting; 63 was the best of the three, and
no other reason for it is written down. Rule 3 of the lab forbids that choice. The usual setting has a t-value of 1.8, the average of the three 2.2; both miss 2.5. Without 2018
the t-value of the 63 days is 2.02, without its ten best days 1.97, from 2010 on 1.49. countries.py holds the same rule for five countries, America included.

================================================================ PART TWO: THE IDEAS
HOW IT WORKS
* z = a day's move in standard deviations known the day before. mom() = the average move over 3, 6 and 12 months, in standard deviations.
* Markets are bundled into classes of equal risk (CLASSES). A position of 1 = one unit of risk; the simulator brings every variant to 10% volatility.
* Five drivers, each the average of a few price relations:
    growth      cyclical against defensive stocks, high-yield bonds against Treasuries, copper against gold
    inflation   energy, metals and crops; inflation-linked against plain Treasuries
    tightening  short interest rates that the market expects, and five-year yields
    dollar      the dollar index
    appetite    stocks
  A driver never speaks about the class that it is made of.

FIRST LIST OF IDEAS (written before any result was seen; 3/6/12 months and the half-lives are the same everywhere, none was tried out). "+" = expected to earn.
 A. Economic momentum, read from prices (Brooks 2017): news about the economy is digested slowly, and first where it matters most.
   growth_mom              rising: stocks, commodity currencies, industrial metals, energy up; bonds, havens down                                      +
   inflation_mom           rising: gold, commodity currencies up; bonds, stocks down                                                                   +
   policy_mom              rates rising: stocks, metals and all currencies against the dollar down                                                     +
   dollar_mom              rising: stocks, metals, energy down; bonds up                                                                               +
   appetite_mom            stocks rising: commodity currencies, industrial metals, energy up; bonds, havens down                                       +
   macro_mom               average of the drivers for each class                                                                                       +
   macro_mom_hedged        the same with positions in the S&P and the ten-year note that take out its past co-movement with them                       +
 B. Which mix in which weather; when to leave risk parity
   parity                  yardstick: stocks, bonds, precious metals and goods with the same risk, always
   quadrant                growth up: stocks, commodity currencies, metals, energy; down: bonds, havens, gold. Inflation up: goods, gold; down: stocks, bonds   +
   parity_correlation      parity, but the bonds' share goes to gold and goods when stocks and bonds fall together (correlation above 0; gone at 0.4)   +
   parity_trend            parity only while its own value stands above its 200-day average                                                            +
   absorption_switch       stocks and bonds half and half; only bonds when a few common causes suddenly explain more of all moves, only stocks when they
                           explain less (absorption ratio, Kritzman et al. 2011)                                                                       +
 C. Stocks against bonds
   gold_platinum           gold dear against platinum = fear is dear: stocks against bonds (Huang, Kilic 2019)                                         +
   metals_by_state         last month's industrial metals: good for stocks in bad times, bad in good times (Jacobsen, Marshall, Visaltanachoti 2019)   +
   oil_by_cause            three-month move of oil: good for stocks while both move together (demand), bad while they move against each other (supply)  +
   credit_leads            high-yield bonds against Treasuries lead stocks against bonds; their buyers look at defaults, not at stories                +
   defensives_lead         utilities beat the S&P in the last month: bonds against stocks (Bilello, Gayed 2014)                                        +
   bond_cycle              ten-year yield above the slow average of the bill rate (half-life five years) = bonds are cheap (after Cieslak, Povala 2015)  +
   stock_bond_votes        average of these six                                                                                                        +
 D. Currencies and commodities
   dollar_carry            all currencies against the dollar while their average interest is above the American one, else the dollar (Lustig et al. 2014)  +
   fx_carry_timed          high against low interest, in full only when goods have risen for three months and currencies have become calmer
                           (Bakshi, Panayotov 2013)                                                                                                    +
   fx_carry_hedged         high against low interest, with an S&P position that takes out the crash risk they share                                    +
   currencies_lead_goods   Australian, Canadian and New Zealand dollar over three months lead metals, energy and crops (Chen, Rogoff, Rossi 2010)      +
   producers_lead_goods    shares of oil and gold producers, beyond what the S&P and the commodity itself explain, lead the commodity                  +
   backwardation_all       all commodities while the average of their curves is steeper downwards than usual (Levine et al. 2018), short otherwise     +
   local_stocks_to_fx      currencies whose stock market has beaten the S&P against those whose market has lagged                                      +
 E. What to hold against what
   front_end               two-year notes and three-month rates, hedged with the long bond: few can borrow to hold the safe end (Frazzini, Pedersen 2014)  +
   low_beta                the same idea in every group: low against high beta, at the same beta                                                       +
   curve_by_policy         front_end while bill rates have fallen over a year, the reverse while they have risen: central banks move in long series    +
   carry_neutral           classic carry without the five strongest common movements of all markets: risk that nobody pays for                         +
   trend_neutral           classic trend, treated in the same way                                                                                      +
   classics_neutral        both together                                                                                                               +
   class_rotation          strong against weak asset classes, hedged against the S&P and the ten-year note                                             +
   haven_switch            when days have become unusual for a month (turbulence, Kritzman, Li 2010, in its top fifth): havens against risky markets   +
 F. Learned from the past only, no sign given by hand
   macro_beta_mom          momentum of the five drivers times each market's own past reaction to them                                                  +
   principal_portfolios    which class's momentum was followed by which class's return? The three strongest links (Kelly, Malamud, Pedersen 2023)      +
   principal_alpha         only the part of these links in which one class leads another and not the other way round                                   +
   macro_analogs           the fifth of all past months most like today (drivers, curve, volatility, stock-bond correlation): what earned money next?  +
 G. Books with the same risk in every idea, nothing left out for bad results
   macro_book              all ideas of A and C to F that can be long and short, without the averages                                                  +
   macro_book_hedged       the same, hedged against the S&P and the ten-year note                                                                      +
   (Corrected after the first run: two ideas had hit a limit of the scaling and got less risk than the others, and ideas that pause came back too large.)

SECOND LIST OF IDEAS (written after the results of the first list and before its own). What the first list taught: no idea is strong alone, but they have little in
common, so the book is worth more than its parts; most signals are as good a month later, so slow trading saves costs; growth and appetite say more than
inflation and the dollar; foreign stock markets say something about currencies; to take out common movements helps carry; alarms and switches cost money.
 H. More messengers
   world_breadth           share of eleven foreign stock markets and the S&P above their 200-day average: a rising tide, same signs as growth_mom       +
   banks_lead              banks against the S&P (their own beta taken out): lenders see defaults and demand for loans first: stocks against bonds       +
   chips_lead              makers of chips against the S&P: ordered first in every upswing of industry, same signs as growth_mom                       +
   credit_premium          high-yield funds pay out more above the ten-year yield than usual: risk is well paid: stocks against bonds                  +
   yield_gap               the S&P's dividends against the ten-year yield, compared with the last ten years: stocks against bonds                      +
   payroll_drift           what every class did on the first Fridays of the last 6 and 12 months (the day of the labour report) goes on                +
   rate_jumps              jumps of short interest rates go on for 50 days in notes and bonds (Brooks, Katz, Lustig 2018)                               +
   rates_to_fx             currencies whose interest has risen most in 3, 6 and 12 months against those where it has fallen                             +
   curves_lead             commodity curves steeper downwards than a year ago = demand runs ahead of supply: goods, their currencies up; bonds down     +
   dollar_smile            dollar up when most stock markets fall or when America beats the others, down when the others lead                          +
   ridge_macro             the five drivers, the curve, credit, the VIX and the stock-bond correlation, weighed for every class by a shrunken regression
                           on all months before; only deviations from a class's usual return count                                                     +
 I. More mixes
   parity_carry            parity, but bonds only while the curve pays, goods only while their curves are better than usual                            +
   parity_fed              bill rates lower than a year ago: stocks and bonds; higher: goods and gold (Conover et al. 2010)                             +
   alarm_overlay           two or three alarms (credit falls, S&P below its 200-day average, most markets below theirs): short risky, long safe        +
   cheapest_hedge          S&P with those havens (notes, gold, yen, franc) that hedge it and pay the best carry, no beta left                           +
   carry_minvar            classic carry weighed by the inverse of the correlations of all markets, half of them believed                              +
   trend_minvar            the same for classic trend                                                                                                  +
   classics_minvar         both together                                                                                                               +
 J. Books. The one I would trade is macro_book_all_slow, whatever its neighbours show: more ideas, less trading.
   macro_book_slow         macro_book, but the average position of the last month                                                                      +
   macro_book_families     the same risk in each of the families A, C, D, E and F instead of each idea                                                 +
   macro_book_by_past      more of the ideas that have earned money so far, after costs, with much doubt (ten years at 0.3 count as much as the past)   +
   macro_book_all          every idea of both lists that can be long and short; minvar left out, it is a twin of the neutral books                      +
   macro_book_all_slow     the same with the average position of the last month                                                                        +

CHECK (after both lists of ideas). Most ideas come from papers whose authors, like me, knew these years. What is left without that knowledge?
   macro_book_learned      macro_book_all_slow, but only the past of each idea says how much of it to hold and in which direction                      +
"""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from functools import cached_property, partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme import reference as ref
from src.cme.data import DEV_END, load_panel, save_panel
from src.cme.universe import CORE, Contract

CANDIDATES: dict[str, str] = {
    "macro_book_all_slow": "42 ideas in which prices of one market speak about another, each with the same risk and none left out for bad results; the average position of the last month",
}
TRIED = 95 + 107                # part one: its lists and the neighbours looked at in the attacks; part two: its lists, books, corrected versions, half and double settings, parts of the books

CLS = {c.sym: c.cls for c in CORE}
FUTURES = list(CLS)
HOME = {"6A": "^AXJO", "6B": "^FTSE", "6C": "^GSPTSE", "6E": "^GDAXI", "6J": "^N225", "6S": "^SSMI", "6N": "^NZ50", "6M": "^MXX", "6L": "^BVSP"}


class Markets:
    """What both parts look at: the tables of the panel, and which markets can be held. Row t is known at the close of day t."""

    def __init__(self, end: str = DEV_END):
        self.end, self.tables, self.panel = end, lab.prices(end), load_panel(lab._stem(end))
        self.price = self.tables["price"]
        self.days = self.price.index
        self.tables["ok"] = self.tables["ok"].where(self.price.notna(), 0.0)                  # the junk of a peek test quotes markets that have no price yet
        self.panel |= {k: t.to_numpy(float) for k, t in self.tables.items()}                  # from here on nobody sees the file itself: in a peek test it is still true
        self.sig = self.table(ref.volatility(self.panel))
        self.live = self.table(ref.live(self.panel, self.sig.to_numpy()))

    def table(self, x: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(x, index=self.days, columns=self.panel["sym"])


# ================================================================================================ PART ONE: the rules
HOME_INDEX = HOME | {"6A": "^AORD"}                    # the older index
BONDS = {"6E": Contract("FGBL", "BUND", "EUREX", "RATES", 1000, 0.01, 2.5, "Bund"), "6B": Contract("G", "GILT", "ICE", "RATES", 1000, 0.01, 2.5, "Gilt"),
         "6J": Contract("JGB", "JGB", "OSE", "RATES", 1000, 0.01, 2.5, "JGB"), "6C": Contract("CGB", "CAD10", "MX", "RATES", 1000, 0.01, 2.5, "Canada 10 years")}
LOOK = ["^RUT", "^NDX", "^SOX", "^DJT", "^DJU", "XLY", "XLP"]


# ------------------------------------------------------------------------------------------------ tools
def smooth_z(x, days: int = 756, least: int = 252, limit: float = 3.0):
    """Distance from the average of the last years in their standard deviations, at most `limit`."""
    r = x.rolling(days, min_periods=least)
    return ((x - r.mean()) / r.std().replace(0, np.nan)).clip(-limit, limit)


def move(path, n: int):
    """Move over n days of a path of daily standard deviations: about 1 in size."""
    return (path - path.shift(n)) / n**0.5


def deviations(chg: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    """Daily moves in standard deviations known the evening before; missing on days without a quote."""
    c = chg.where(ok > 0)
    sig = 0.7 * (c**2).ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * (c**2).ewm(span=2520, min_periods=40).mean() ** 0.5
    return (c / sig.shift().ffill().replace(0, np.nan)).clip(-8, 8)


class World(Markets):
    """Everything the rules look at, one row per day of the panel."""

    def __init__(self, end: str = DEV_END):
        super().__init__(end)
        self.chg, self.carry, self.ok = (self.tables[k] for k in ("chg", "carry", "ok"))
        self.z = deviations(self.chg, self.ok)
        self.path = self.z.fillna(0).cumsum().where(self.z.ffill().notna())
        self.live = self.live[FUTURES + ["VX"]]
        index = {}
        for t in [*HOME_INDEX.values(), *LOOK]:
            s = np.log(lab.yahoo(t, end)["close"])
            d = s.diff()
            index[t] = (d / d.ewm(span=63, min_periods=40).std().shift()).clip(-8, 8).fillna(0).cumsum().reindex(self.days, method="ffill", limit=10)
        self.index = pd.DataFrame(index)
        self.gauges, self.done = self._gauges(), {}

    @cached_property
    def classic(self) -> dict[str, pd.DataFrame]:
        """The engine's forecasts of the classic mixes, from the same tables as everything else here (junk included, in a peek test)."""
        from src.cme import engine
        out = {}
        with tempfile.TemporaryDirectory() as tmp:
            save_panel(self.panel, Path(tmp) / "panel")
            for what in ("combo_trend", "combo_carry"):
                engine.run("dump", panel=Path(tmp) / "panel", what=what, out=f"{tmp}/{what}")
                out[what] = self.table(engine.read_table(f"{tmp}/{what}"))
        return out

    def bonds(self) -> dict[str, pd.DataFrame]:
        """Foreign bond futures, a day late: path in standard deviations and roll yield in per cent of the price."""
        if not hasattr(self, "_bonds"):
            from src.cme.data import clean_market
            path, roll = {}, {}
            for k, c in BONDS.items():
                q = clean_market(c, self.end)
                x = lab._spoil(q[["price", "chg", "carry"]])
                z = deviations(x[["chg"]], x[["chg"]].notna().astype(float))["chg"]
                path[k] = z.fillna(0).cumsum().reindex(self.days, method="ffill", limit=10).shift()
                roll[k] = (100 * x["carry"] / x["price"]).reindex(self.days, method="ffill", limit=60).shift()
            self._bonds = {"path": pd.DataFrame(path), "roll": pd.DataFrame(roll)}
        return self._bonds

    def _gauges(self) -> pd.DataFrame:
        """The gauges, all about between -3 and 3, none of them fitted."""
        m, x, g = self.path, self.price, {}
        i = self.index
        q = lambda a: move(m[a], 63)                                           # noqa: E731
        for a in ("ES", "ZN", "CL", "GC", "HG", "ZC", "_DX", "_IRX", "_TNX", "_VIX", "6J"):
            g[f"move {a}"] = q(a)
        g["copper gold"] = q("HG") - q("GC")
        g["silver gold"] = q("SI") - q("GC")
        g["platinum gold"] = smooth_z(np.log(x["PL"] / x["GC"]))
        g["aussie yen"] = q("6A") - q("6J")
        g["credit"] = move(m["_HYG"], 63) - move(m["_IEF"], 63)
        g["quality credit"] = move(m["_LQD"], 63) - move(m["_IEF"], 63)
        g["slope"] = smooth_z(x["_TNX"] - x["_IRX"], 2520)
        g["belly"] = smooth_z(2 * x["_FVX"] - x["_TNX"] - x["_IRX"], 2520)
        g["fear"] = smooth_z(np.log(x["_VIX"]))
        g["small big"] = move(i["^RUT"], 63) - q("_SPX")
        g["transport utilities"] = move(i["^DJT"], 63) - move(i["^DJU"], 63)
        g["chips"] = move(i["^SOX"], 63) - move(i["^NDX"], 63)
        g["shops"] = move(i["XLY"], 63) - move(i["XLP"], 63)
        g["world stocks"] = pd.concat([move(i[t], 63) for t in ("^FTSE", "^GDAXI", "^N225", "^GSPTSE", "^AORD")], axis=1).mean(axis=1) - q("_SPX")
        g["stocks with bonds"] = smooth_z(self.z["ES"].fillna(0).ewm(halflife=60).corr(self.z["ZN"].fillna(0)), 2520)
        return pd.DataFrame(g).clip(-3, 3)

    def mean_move(self, names, n: int) -> pd.Series:
        return move(self.path[list(names)], n).mean(axis=1)

    def factors(self, k: int) -> "Factors":
        if not hasattr(self, "_corr"):
            self._corr = correlations(self.z[FUTURES].fillna(0).to_numpy().clip(-4, 4), self.live[FUTURES].to_numpy())
        return Factors(self._corr, k)

    def net(self, rule: str) -> pd.Series:
        """Daily net returns of a rule; the second one who asks gets the same."""
        if rule not in self.done:
            self.done[rule] = RULES[rule](self)
        return self.done[rule]

    def trade(self, table: pd.DataFrame, direct: bool = True) -> pd.Series:
        return lab.futures(table, self.end, direct=direct)["net"]

    def book(self, units: pd.DataFrame) -> pd.Series:
        """Positions in units of risk; 1 = usual."""
        return self.trade(10 * units.where(self.live.reindex(columns=units.columns)))


def correlations(z: np.ndarray, live: np.ndarray, halflife: float = 250, step: int = 5) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Every fifth day: (day, the live markets, eigenvectors of their correlation matrix, the strongest first)."""
    q, S, out = 0.5 ** (1 / halflife), np.zeros((z.shape[1],) * 2), []
    for t in range(len(z)):
        S = q * S + np.outer(z[t], z[t])
        if t % step == 0:
            on = np.flatnonzero(live[t] & (np.diag(S) > 0))
            if len(on) >= 10:
                d = np.diag(S)[on] ** 0.5
                out.append((t, on, np.linalg.eigh(S[np.ix_(on, on)] / np.outer(d, d))[1][:, ::-1]))
    return out


class Factors:
    """The first k common factors of all live markets, as known on each day."""

    def __init__(self, parts, k: int):
        self.parts, self.k = parts, k

    def without(self, x: np.ndarray, late: int = 0) -> np.ndarray:
        """Every row of x (days x markets) less its part along the factors that were known `late` days before; missing where a market was not live."""
        out = np.full(x.shape, np.nan)
        for n, (t, on, V) in enumerate(self.parts):
            a, b = t + late, (self.parts[n + 1][0] if n + 1 < len(self.parts) else len(x)) + late
            y, U = np.nan_to_num(x[a:b][:, on]), V[:, :self.k]
            if len(y):
                out[a:b][:, on] = y - y @ U @ U.T
        return out


# ------------------------------------------------------------------------------------------------ many weak gauges, regimes
def many(w: World, ahead: int) -> pd.Series:
    X = w.gauges.fillna(0).to_numpy()
    z = w.z[FUTURES]
    y = z.fillna(0).rolling(ahead).sum() / ahead**0.5                            # the move of the last `ahead` days ...
    known = z.notna().rolling(ahead).sum() > ahead / 2
    y = (y - y.where(known).expanding(1).mean()).where(known).fillna(0).to_numpy()
    before = np.vstack([np.zeros((ahead + 1, X.shape[1])), X[:-ahead - 1]])       # ... and the gauges of the evening before it could be traded
    # Running sums only: the slope of day t knows what had happened by day t.
    XY = np.cumsum(before[:, :, None] * y[:, None, :], axis=0)
    XX = np.cumsum(before[:, :, None] ** 2 * (known.to_numpy(float))[:, None, :], axis=0)
    slope = np.where(XX > 1250 * 0.2, XY / np.maximum(XX, 1), 0.0)
    f = pd.DataFrame(np.einsum("tg,tgj->tj", X, slope), w.days, FUTURES)
    f = f / f.abs().where(w.live[FUTURES]).stack().groupby(level=0).mean().expanding(250).mean().reindex(w.days).to_numpy()[:, None]
    return w.trade((10 * f).clip(-20, 20), direct=False)


def state(w: World) -> pd.DataFrame:
    """Seven numbers at the end of every month: change over a year against its own ten years."""
    x = w.price
    s = pd.DataFrame({"stocks": np.log(x["_SPX"]), "slope": x["_TNX"] - x["_IRX"], "oil": w.path["HO"], "copper": w.path["HG"].fillna(w.path["SI"]), "bills": x["_IRX"],
                      "fear": np.log(x["_VIX"]), "together": w.z["ES"].fillna(0).ewm(halflife=60).corr(w.z["ZN"].fillna(0))})
    d = s.diff(252)
    return (d / d.rolling(2520, min_periods=504).std()).clip(-3, 3)[month_ends(w.days)]


def month_ends(days: pd.DatetimeIndex) -> np.ndarray:
    """The first day of a new month (then the old one is known to be over)."""
    return np.r_[False, days.month[1:] != days.month[:-1]]


def after(w: World, s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Move of every market from two days after a month's state to the next one, in standard deviations; and whether it was quoted."""
    p = w.path[FUTURES].shift(-1).reindex(s.index)                                # used only for months that are over: see the callers
    y = (p.shift(-1) - p) / 21**0.5
    return y.to_numpy(), y.notna().to_numpy()


def spread_out(w: World, f: np.ndarray, rows: pd.DatetimeIndex) -> pd.Series:
    d = pd.DataFrame(f, rows, FUTURES).reindex(w.days).ffill(limit=30)
    size = d.abs().where(w.live[FUTURES]).mean(axis=1).expanding(250).mean()
    return w.trade((10 * d.div(size, axis=0)).clip(-20, 20), direct=False)


def near(w: World, share: float) -> pd.Series:
    s = state(w)
    X, (Y, seen) = s.to_numpy(), after(w, s)
    f = np.full(Y.shape, np.nan)
    for t in range(len(s)):
        past = [i for i in range(t - 1) if np.isfinite(X[i]).sum() >= 5]          # month t - 1 ends with a price of tomorrow, so it is left out
        if len(past) < 60 or np.isfinite(X[t]).sum() < 5:
            continue
        d = np.sqrt(np.nanmean((X[past] - X[t]) ** 2, axis=1))
        best = np.array(past)[np.argsort(d, kind="stable")[:max(6, round(share * len(past)))]]
        n = seen[best].sum(0)
        f[t] = np.where(n >= 5, np.nansum(Y[best], 0) / np.maximum(n, 1) - np.nansum(Y[past], 0) / np.maximum(seen[past].sum(0), 1), np.nan)
    return spread_out(w, f, s.index)


def cluster(w: World, k: int) -> pd.Series:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    s = state(w)
    X, (Y, seen) = s.fillna(0).to_numpy(), after(w, s)
    good = np.isfinite(s.to_numpy()).sum(1) >= 5
    f, model = np.full(Y.shape, np.nan), None
    with threadpool_limits(1):                      # so few numbers: several threads only wait for each other, and may add up in another order
        for t in range(len(s)):
            past = np.flatnonzero(good[:max(t - 1, 0)])
            if len(past) < 60 or not good[t]:
                continue
            if model is None or s.index[t].month == 1:
                model = KMeans(k, n_init=10, random_state=0).fit(X[past])
            same = past[model.predict(X[past]) == model.predict(X[t:t + 1])[0]]
            n = seen[same].sum(0)
            f[t] = np.where(n >= 5, np.nansum(Y[same], 0) / np.maximum(n, 1) - np.nansum(Y[past], 0) / np.maximum(seen[past].sum(0), 1), np.nan)
    return spread_out(w, f, s.index)


#            growth inflation tighter fear
LIKES = {"EQUITY": (1, -1, -1, -1), "RATES": (-1, -1, -1, 1), "FX": (1, 0, -1, -1), "SAFE_FX": (-1, 0, -1, 1), "METALS": (1, 1, -1, -1), "GOLD": (-1, 1, -1, 1),
         "ENERGY": (1, 1, 0, -1), "GRAINS": (0, 1, 0, 0), "MEATS": (1, 0, 0, 0)}


def economy(w: World, n: int) -> pd.Series:
    m, i = partial(w.mean_move, n=n), w.index
    growth = pd.concat([m(["HG"]) - m(["GC"]), m(["6A"]) - m(["6J"]), move(i["^DJT"], n) - move(i["^DJU"], n), move(i["XLY"], n) - move(i["XLP"], n),
                        m(["_HYG"]) - m(["_IEF"]), move(i["^RUT"], n) - m(["_SPX"])], axis=1).mean(axis=1)
    inflation = pd.concat([m(["CL", "HO"]), m(["ZC", "ZW", "ZS"]), m(["GC"]), m(["_TNX"])], axis=1).mean(axis=1)
    tighter = pd.concat([m(["_IRX"]), m(["_FVX"]) - m(["_TNX"])], axis=1).mean(axis=1)
    fear = pd.concat([m(["_VIX"]), m(["6J"]) - m(["6B"])], axis=1).mean(axis=1)
    G = pd.concat([growth, inflation, tighter, fear], axis=1).ewm(span=5).mean()
    G = G / G.expanding(500).std()
    f = {}
    for s in FUTURES:
        k = "SAFE_FX" if s in ("6J", "6S") else "GOLD" if s == "GC" else CLS[s]
        a = np.array(LIKES[k], float)
        f[s] = (G * a).sum(axis=1, min_count=2) / (a**2).sum() ** 0.5
    return w.trade((10 * pd.DataFrame(f)).clip(-20, 20), direct=False)


# ------------------------------------------------------------------------------------------------ countries
def rate_gap(w: World, n: int) -> pd.Series:
    gap = (100 * w.carry / w.price)[list(HOME_INDEX)].rolling(20, min_periods=5).median()
    d = gap - gap.shift(n)
    return w.book((d / d.rolling(1260, min_periods=252).std().replace(0, np.nan)).clip(-2, 2))


def stock_gap(w: World, n: int) -> pd.Series:
    us = w.mean_move(["_SPX"], n)
    return w.book(pd.DataFrame({k: 0.7 * (move(w.index[t], n) - us) for k, t in HOME_INDEX.items()}).clip(-2, 2))


def foreign_bonds(w: World, n: int) -> pd.Series:
    x = (move(w.bonds()["path"], n).mean(axis=1) - w.mean_move(["ZN"], n)).clip(-2, 2)
    return w.book(pd.DataFrame({s: x / 3 for s in ("ZF", "ZN", "ZB")}))


def fx_curve(w: World, span: int) -> pd.Series:
    r = smooth_z(w.bonds()["roll"].ewm(span=span, min_periods=span // 2).mean(), 2520)
    r = r.where(r.notna().sum(axis=1) >= 2)
    return w.book(-r.sub(r.mean(axis=1), axis=0))


def fair_value(w: World, n: int) -> pd.Series:
    X = w.path[["ES", "ZN", "HO", "GC", "SI"]]
    out = {}
    for s in HOME_INDEX:
        y, b = w.path[s], np.full(len(w.days), np.nan)
        D = np.column_stack([np.ones(len(X)), X.to_numpy()])
        good = np.isfinite(D).all(1) & y.notna().to_numpy()
        D, v = np.where(good[:, None], D, 0.0), np.where(good, y.to_numpy(), 0.0)
        level = D[good][0] if good.any() else 0
        D = np.where(good[:, None], D - np.r_[0, level[1:]], 0.0) if good.any() else D
        A, B, C = np.cumsum(D[:, :, None] * D[:, None, :], 0), np.cumsum(D * v[:, None], 0), np.cumsum(v * v)
        cnt = np.cumsum(good)
        for t in range(n, len(D)):
            if good[t] and cnt[t] - cnt[t - n] > 0.9 * n:
                XX, Xy = A[t] - A[t - n], B[t] - B[t - n]
                beta = np.linalg.lstsq(XX, Xy, rcond=1e-10)[0]
                rss = (C[t] - C[t - n]) - beta @ Xy
                if rss > 0:
                    b[t] = (v[t] - D[t] @ beta) / (rss / n) ** 0.5
        out[s] = -pd.Series(b, w.days).clip(-2, 2)
    return w.book(pd.DataFrame(out))


# ------------------------------------------------------------------------------------------------ neutral books
def rest(w: World, n: int, skip: int, sign: float, k: int = 5) -> pd.Series:
    f = w.factors(k)
    e = f.without(w.z[FUTURES].fillna(0).to_numpy(), late=1)
    x = pd.DataFrame(e, w.days, FUTURES).fillna(0).cumsum()
    x = move(x.shift(skip), n - skip)
    x = (sign * x / x.where(w.live[FUTURES]).std(axis=1).to_numpy()[:, None]).clip(-2, 2)
    if n <= 21:
        x = x.ewm(span=max(2, n // 2)).mean()
    return w.book(pd.DataFrame(f.without(x.to_numpy()), w.days, FUTURES))


def low_beta(w: World, n: int) -> pd.Series:
    r = w.chg[FUTURES] / w.price[FUTURES].shift().abs()
    r = r.where(w.ok[FUTURES] > 0)
    out = pd.DataFrame(np.nan, w.days, FUTURES)
    for g in sorted(set(CLS.values())):
        s = [m for m in FUTURES if CLS[m] == g]
        a = r[s].where(w.live[s])
        common = a.mean(axis=1)
        beta = a.fillna(0).rolling(n).cov(common.fillna(0)).div(common.rolling(n, min_periods=n // 2).var(), axis=0).where(w.live[s])
        rank = beta.rank(axis=1)
        x = -(rank.sub(rank.mean(axis=1), axis=0))
        x = x.div(x.abs().sum(axis=1).replace(0, np.nan), axis=0)
        # Equal risk of the two sides against the group: every leg has the same volatility per unit, so plain ranks do it.
        out[s] = x.ewm(span=20).mean().where(w.live[s])
    return w.book(out)


GROUPS = ["EQUITY", "RATES", "FX", "METALS", "ENERGY", "GRAINS", "MEATS"]


def class_mom(w: World, n: int) -> pd.Series:
    z, live = w.z[FUTURES].fillna(0), w.live[FUTURES]
    base = {}
    for g in GROUPS:
        s = [m for m in FUTURES if CLS[m] == g]
        x = z[s].where(live[s].shift().eq(True)).mean(axis=1).fillna(0)
        base[g] = (x / (x**2).ewm(span=250, min_periods=60).mean().shift() ** 0.5).clip(-8, 8).fillna(0).cumsum()
    m = move(pd.DataFrame(base), n)
    m = m.sub(m.mean(axis=1), axis=0).clip(-2, 2)
    out = {}
    for g in GROUPS:
        s = [q for q in FUTURES if CLS[q] == g]
        for q in s:
            out[q] = m[g] / live[s].sum(axis=1).replace(0, np.nan) ** 0.75
    return w.book(pd.DataFrame(out)[FUTURES])


# ------------------------------------------------------------------------------------------------ stocks, bonds, fear
def bonds_stocks(w: World, n: int) -> pd.Series:
    b, s = w.mean_move(["ZN"], n).clip(-2, 2), w.mean_move(["ES"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ES": b, "ZN": -s}))


def parity_exit(w: World, n: int) -> pd.Series:
    c = w.z["ES"].fillna(0).rolling(n).corr(w.z["ZN"].fillna(0))
    leave = (c > 0) & (w.mean_move(["ZN"], n) < 0) & (w.mean_move(["ES"], n) < 0)
    x = {"ES": 0.25, "ZN": (0.25 * ~leave).ewm(span=5).mean(), "GC": 0.25} | {s: 0.25 / 4 for s in ("HG", "HO", "ZC", "ZS")}
    return w.book(pd.DataFrame(x, w.days))


def stress_vix(w: World, n: int) -> pd.Series:
    m = partial(w.mean_move, n=n)
    x = pd.concat([m(["_VIX"]), m(["_IEF"]) - m(["_HYG"]), m(["6J"]) - m(["6A"]), m(["GC"]) - m(["HG"]), -m(["_SPX"])], axis=1).mean(axis=1)
    return w.book(pd.DataFrame({"VX": x.ewm(span=3).mean().clip(0, 2)}))


def neutral(w: World, rule: str, k: int) -> pd.Series:
    x = w.classic[rule][FUTURES] / 10
    live = w.live[FUTURES] & x.notna()
    n = pd.DataFrame({m: live[[q for q in FUTURES if CLS[q] == CLS[m]]].sum(axis=1) for m in FUTURES})
    x = (x / n**0.5).where(live)                                                  # groups share as in the engine
    return w.book(pd.DataFrame(w.factors(k).without(x.to_numpy()), w.days, FUTURES))


FIRST = {
    **{f"many_{h}": partial(many, ahead=h) for h in (10, 21, 42)},
    **{f"near_{q}": partial(near, share=q / 100) for q in (10, 20, 40)},
    **{f"cluster_{k}": partial(cluster, k=k) for k in (3, 5, 8)},
    **{f"economy_{n}": partial(economy, n=n) for n in (63, 126, 252)},
    **{f"rate_gap_{n}": partial(rate_gap, n=n) for n in (21, 63, 126)},
    **{f"stock_gap_{n}": partial(stock_gap, n=n) for n in (21, 63, 126)},
    **{f"foreign_bonds_{n}": partial(foreign_bonds, n=n) for n in (10, 21, 63)},
    **{f"fx_curve_{n}": partial(fx_curve, span=n) for n in (20, 60, 120)},
    **{f"fair_value_{n}": partial(fair_value, n=n) for n in (126, 252, 504)},
    **{f"rest_rev_{n}": partial(rest, n=n, skip=0, sign=-1.0) for n in (5, 10, 21)},
    **{f"rest_mom_{n}": partial(rest, n=n, skip=21, sign=1.0) for n in (63, 126, 252)},
    **{f"low_beta_{n}": partial(low_beta, n=n) for n in (125, 250, 500)},
    **{f"class_mom_{n}": partial(class_mom, n=n) for n in (63, 126, 252)},
    **{f"bonds_stocks_{n}": partial(bonds_stocks, n=n) for n in (63, 126, 252)},
    **{f"parity_exit_{n}": partial(parity_exit, n=n) for n in (60, 120, 250)},
    **{f"stress_vix_{n}": partial(stress_vix, n=n) for n in (5, 10, 21)},
    **{f"trend_neutral_{k}": partial(neutral, rule="combo_trend", k=k) for k in (1, 3, 5)},
    **{f"carry_neutral_{k}": partial(neutral, rule="combo_carry", k=k) for k in (1, 3, 5)},
}


# ------------------------------------------------------------------------------------------------ the second list
def one_leg(w: World, n: int, stocks: bool) -> pd.Series:
    x = w.mean_move(["ZN" if stocks else "ES"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ES": x} if stocks else {"ZN": -x}))


def bonds_stocks_avg(w: World) -> pd.Series:
    f = lambda s: sum(w.mean_move([s], n).clip(-2, 2) for n in (63, 126, 252)) / 3                     # noqa: E731
    return w.book(pd.DataFrame({"ES": f("ZN"), "ZN": -f("ES")}))


GROWTH = {"EQUITY": ["ES", "NQ", "YM", "RTY", "EMD"], "METALS": ["HG", "PL", "PA", "SI"], "ENERGY": ["CL", "HO", "RB"], "FX": ["6A", "6C", "6N", "6M", "6L"]}


def easy_money(w: World, n: int) -> pd.Series:
    x = w.mean_move(["ZN"], n).clip(-2, 2)
    return w.book(pd.DataFrame({s: 0.25 * x / w.live[g].sum(axis=1).replace(0, np.nan) for g in GROWTH.values() for s in g}))


def minvar(w: World, rule: str, shrink: float) -> pd.Series:
    x = (w.classic[rule][FUTURES] / 10).to_numpy()
    live, z = w.live[FUTURES].to_numpy(), w.z[FUTURES].fillna(0).to_numpy().clip(-4, 4)
    q, S, out = 0.5 ** (1 / 250), np.zeros((len(FUTURES),) * 2), np.full(x.shape, np.nan)
    on, inv = np.array([], int), np.zeros((0, 0))
    for t in range(len(z)):
        S = q * S + np.outer(z[t], z[t])
        if t % 5 == 0:
            on = np.flatnonzero(live[t] & (np.diag(S) > 0))
            d = np.diag(S)[on] ** 0.5
            C = (1 - shrink) * S[np.ix_(on, on)] / np.outer(d, d)
            C[np.diag_indices(len(on))] = 1.0
            inv = np.linalg.inv(C)
        if len(on) >= 10:
            out[t, on] = inv @ np.nan_to_num(x[t, on]) / len(on) ** 0.5
    return w.book(pd.DataFrame(out, w.days, FUTURES))


def policy_curve(w: World, n: int) -> pd.Series:
    x = -w.mean_move(["_IRX"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ZF": x / 2, "ZB": -x / 2}))


SLOW = ["HYG", "JNK", "EMB", "BKLN", "PFF", "CWB"]


def credit(w: World, n: int, hedged: bool) -> pd.Series:
    r = {}
    for t in SLOW + ["SPY", "IEF"]:
        d = lab.yahoo(t, w.end)
        r[t] = ((d["close"] + d["dividend"]) / d["close"].shift() - 1).iloc[1:]
    r = pd.DataFrame(r).loc["2007-01-01":]
    on = (r["SPY"].rolling(n).sum() > 0).astype(float)
    sig = r[SLOW].rolling(126, min_periods=60).std() * lab.YEAR**0.5
    x = (0.10 / sig).clip(upper=2.0)
    x = x.div(x.notna().sum(axis=1).replace(0, np.nan), axis=0).mul(on, axis=0)
    # Sized every 21 days, or when the signal changes: small daily changes of the size are not worth a trade.
    keep = (on != on.shift()) | (pd.Series(np.arange(len(r)) % 21 == 0, r.index))
    W = x.fillna(0.0)
    if hedged:
        X = r[["SPY", "IEF"]]
        V = X.rolling(252, min_periods=60).cov().unstack()
        a, b, c = V[("SPY", "SPY")], V[("IEF", "IEF")], V[("SPY", "IEF")]
        for t in ("SPY", "IEF"):
            W[t] = 0.0
        for s in SLOW:
            u, v = r[s].rolling(252, min_periods=60).cov(r["SPY"]), r[s].rolling(252, min_periods=60).cov(r["IEF"])
            det = a * b - c * c
            W["SPY"] -= (x[s] * (u * b - v * c) / det).fillna(0.0)
            W["IEF"] -= (x[s] * (v * a - u * c) / det).fillna(0.0)
    return lab.target_volatility(lab.funds(W[keep], w.end)["net"].loc["2007-06-01":])


def chooser(w: World) -> pd.Series:
    r = pd.DataFrame({k: w.net(k) for k in FIRST}).loc["1990-01-01":]
    out = pd.Series(0.0, r.index)
    for y in range(1995, r.index[-1].year + 1):
        x = r.loc[:f"{y - 1}-12-31"]
        x = x.loc[:, (x != 0).sum() > 1250]
        t = x.mean() / x.std() * len(x) ** 0.5
        if len(good := t.index[t > 1]):
            out.loc[f"{y}"] = r.loc[f"{y}", good].mean(axis=1)
    return lab.target_volatility(out[out.ne(0).cumsum() > 0])                    # leading zeros would make the first sizes infinite


SECOND = {
    "bonds_stocks_31": partial(bonds_stocks, n=31), "bonds_stocks_avg": bonds_stocks_avg,
    **{f"stocks_by_bonds_{n}": partial(one_leg, n=n, stocks=True) for n in (63, 126, 252)},
    **{f"bonds_by_stocks_{n}": partial(one_leg, n=n, stocks=False) for n in (63, 126, 252)},
    **{f"easy_money_{n}": partial(easy_money, n=n) for n in (63, 126, 252)},
    **{f"carry_minvar_{s}": partial(minvar, rule="combo_carry", shrink=s / 100) for s in (20, 50, 80)},
    **{f"trend_minvar_{s}": partial(minvar, rule="combo_trend", shrink=s / 100) for s in (20, 50, 80)},
    **{f"policy_curve_{n}": partial(policy_curve, n=n) for n in (63, 126, 252)},
    **{f"credit_follow_{n}": partial(credit, n=n, hedged=False) for n in (5, 10, 21)},
    **{f"credit_hedged_{n}": partial(credit, n=n, hedged=True) for n in (5, 10, 21)},
    "chooser": chooser,
}
RULES = {**FIRST, **SECOND}


# ================================================================================================ PART TWO: the ideas
CLASSES = {
    "stocks": ["ES", "NQ", "YM", "RTY", "EMD"],
    "bonds": ["ZF", "ZN", "ZB", "TN", "UB"],
    "front": ["SR3", "ZT"],
    "commodity_fx": ["6A", "6C", "6N", "6M", "6L"],
    "core_fx": ["6E", "6B"],
    "haven_fx": ["6J", "6S"],
    "precious": ["GC", "SI"],
    "industrial": ["HG", "PL", "PA"],
    "energy": ["CL", "HO", "RB"],
    "crops": ["ZC", "ZW", "KE", "ZS", "ZM", "ZL"],
    "meats": ["LE", "GF", "HE"],
}
CLASSES["goods"] = CLASSES["energy"] + CLASSES["industrial"] + CLASSES["crops"]
CURRENCIES = CLASSES["commodity_fx"] + CLASSES["core_fx"] + CLASSES["haven_fx"]
SETTINGS = {"slow": (63, 126, 252),     # momentum over 3, 6 and 12 months, in days
            "beta": 125, "factors": 250,     # half-lives of hedge ratios, and of regressions and common movements
            "history": 2520}            # what is usual: the last ten years
TOTAL_RETURN = ["VWEHX", "VUSTX", "VFITX", "TIP", "IEF"]
SHARES = ["XLY", "XLI", "XLB", "XLP", "XLU", "XLV", "^DJT", "^DJU", "^GSPC", "^XOI", "^XAU", "^BKX", "^SOX", "^KS11", "^HSI"]
PAYERS = {"VWEHX": 12, "VFINX": 4}      # payments a year: what these funds paid out in the last twelve months is the yield of high-yield bonds and of the S&P


def mean(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1)


def slow(x, halflife: float, least: int = 60):
    return x.ewm(halflife=halflife, min_periods=least).mean()


def mom(z, days):
    """Average move over the given numbers of days in standard deviations, from -2 to 2. Funds with stale prices move in small steps that add up:
    their own past months tell how large a usual move is."""
    x = z.fillna(0.0)
    y = sum(x.rolling(n).sum() / n**0.5 for n in days) / len(days)
    month = slow(x.rolling(21).sum()**2, 1260, 252) / 21
    return (y / month**0.5).where(z.notna().cumsum() >= max(days)).clip(-2, 2)


def residual(y: pd.Series, x: pd.DataFrame, halflife: float) -> pd.Series:
    """What x does not explain of y, with yesterday's regression."""
    full = pd.concat([y.rename("y"), x], axis=1).dropna()
    k = x.shape[1]
    X, Y = full.iloc[:, 1:].to_numpy(), full["y"].to_numpy()
    q = pd.DataFrame(np.column_stack([X[:, i] * X[:, j] for i in range(k) for j in range(k)] + [X[:, i] * Y for i in range(k)]))
    q = slow(q, halflife, 120).to_numpy()
    b = np.full((len(q), k), np.nan)
    ok = np.isfinite(q).all(axis=1)
    b[ok] = np.linalg.solve(q[ok, :k * k].reshape(-1, k, k) + 1e-6 * np.eye(k), q[ok, k * k:, None])[..., 0]
    before = np.vstack([np.full(k, np.nan), b[:-1]])
    return pd.Series(Y - (before * X).sum(axis=1), index=full.index).reindex(y.index)


class Drivers(Markets):
    """All that the ideas look at."""

    def __init__(self, end: str = DEV_END, **settings):
        self.slow, self.beta, self.factors, self.history = (SETTINGS | settings).values()
        super().__init__(end)
        q, p, self.sym, self.cls = self.tables, self.panel, FUTURES, CLS
        for g in ("_VIX", "_IRX", "_FVX", "_TNX", "_DX"):
            if (late := (self.days[-1] - self.days[q["ok"][g].to_numpy() == 1][-1]).days) > 10:
                self.too_short(f"the gauge {g} ends {late} days before the futures: build the panel with fresh files")
        p["carry"] = self._fresh_carry(q["price"], q["carry"])
        self.z = self.table(ref.scaled_moves(p, self.sig.to_numpy())[0])
        self.shares = self._outside(end)
        self.baskets = {k: self._basket(v) for k, v in CLASSES.items()}
        self._drivers()
        self._common_movements()
        points = self.table(p["carry"])[CURRENCIES].ffill(limit=130)
        self.interest = (points / self.price[CURRENCIES]).ewm(span=60).mean().where(points.notna() & self.live[CURRENCIES])       # a year's, above the dollar's
        goods = [s for s in self.sym if self.cls[s] in ("ENERGY", "GRAINS", "METALS", "MEATS")]
        self.curves = self.table(ref.carry(p, self.sig.to_numpy(), 20))[goods].where(self.live[goods]).clip(-2, 2).mean(axis=1)

    def too_short(self, text: str) -> None:
        """An error up to 2018. In the one test on later years only a warning: missing() has asked for old files before it, so this price has really ended, and
        an error would use up the test. The ideas that need it are silent from then on."""
        if self.end <= DEV_END:
            raise ValueError(text)
        warnings.warn(text, stacklevel=2)

    def mom(self, z: pd.Series, days=None) -> pd.Series:
        return mom(z, days or self.slow)

    def past(self, x: pd.Series) -> pd.Series:
        return smooth_z(x, self.history, 756, 2.0)

    def residual(self, y: pd.Series, x: pd.DataFrame) -> pd.Series:
        return residual(y, x, self.factors)

    @staticmethod
    def _fresh_carry(price: pd.DataFrame, carry: pd.DataFrame) -> np.ndarray:
        """The roll yield compares the contract with its neighbour. For some currencies the data repeat the neighbour's old quote for two months: the yield
        then only copies the price (its change is a fixed multiple of the price's). Such numbers are left out; the last honest one counts."""
        dp, dc = price.diff(), carry.diff()
        frozen = np.zeros(price.shape, bool)
        for months in range(1, 13):
            frozen |= ((dc - 12 / months * dp).abs() < 1e-7 * price.abs()).to_numpy()            # also when nothing moved: no news either way
        return carry.where(~frozen).to_numpy(float)

    def _outside(self, end: str) -> pd.DataFrame:
        """Logs of prices from outside the panel on its days: funds with their dividends, indexes as they are."""
        x, self.yields = {}, {}
        for t in [*TOTAL_RETURN, *SHARES, *HOME.values(), "VFINX"]:
            d = lab.yahoo(t, end)
            late = (self.days[-1] - d.index[-1]).days
            if late > 10:                   # an old file on this computer: without this the ideas that need it would fall silent, and nobody would be told
                self.too_short(f"{t} ends {late} days before the futures: fetch it again")
            if t in PAYERS:
                paid = d["dividend"][d["dividend"] > 0].rolling(PAYERS[t]).sum().reindex(d.index, method="ffill")
                self.yields[t] = (100 * paid / d["close"]).reindex(self.days, method="ffill", limit=5)
            r = np.log((d["close"] + (d["dividend"] if t in TOTAL_RETURN else 0.0)) / d["close"].shift())
            x[t] = r.fillna(0.0).cumsum().reindex(self.days, method="ffill", limit=5)
        return pd.DataFrame(x)

    def moves(self, path: pd.DataFrame | pd.Series):
        """z of any path of logs."""
        x = path.to_frame() if isinstance(path, pd.Series) else path
        p = {"ok": x.notna().to_numpy(float), "chg": x.ffill().diff().fillna(0.0).to_numpy()}
        z = pd.DataFrame(ref.scaled_moves(p, ref.volatility(p))[0], index=x.index, columns=x.columns)
        return z.iloc[:, 0] if isinstance(path, pd.Series) else z

    def _basket(self, names: list[str]) -> dict:
        """The live markets of a class with the same risk, brought to one unit of risk together: w = position in each, z = daily move."""
        on = self.live[names]
        m = self.z[names].where(on.shift(fill_value=False)).mean(axis=1)
        vol = slow(m**2, 500) ** 0.5
        return {"w": on.div(on.sum(axis=1).where(lambda n: n > 0), axis=0).div(vol, axis=0), "z": m / vol.shift()}

    def _drivers(self) -> None:
        s, z = self.shares, self.z
        cyclical, defensive = s[["XLY", "XLI", "XLB"]].mean(axis=1, skipna=False), s[["XLP", "XLU", "XLV"]].mean(axis=1, skipna=False)
        sectors, old = self.moves(cyclical - defensive), self.moves(s["^DJT"] - s["^DJU"])                  # sector funds start at the end of 1998
        fund = self.moves(s[TOTAL_RETURN])
        treasuries = pd.concat([fund["VUSTX"], fund["VFITX"]], axis=1).mean(axis=1)
        self.credit = self.residual(fund["VWEHX"], treasuries.to_frame())
        self.utilities = self.moves(s["^DJU"] - s["^GSPC"])
        linkers = self.residual(fund["TIP"], fund[["IEF"]])
        unit = lambda parts: (lambda m: m / (slow(m**2, 500) ** 0.5).shift())(mean(parts))                  # noqa: E731
        b = {k: v["z"] for k, v in self.baskets.items()}
        copper_gold = unit([z["HG"] - z["GC"]]).where(z["HG"].notna())
        shares_growth = [sectors.fillna(old), self.credit]
        self.driver = {
            "growth": unit([*shares_growth, copper_gold]), "growth_without_metals": unit(shares_growth), "inflation": unit([b["goods"], linkers]),
            "tightening": unit([-z["SR3"], z["_FVX"]]), "dollar": z["_DX"], "appetite": b["stocks"]}
        self.m = pd.DataFrame({k: self.mom(v) for k, v in self.driver.items()})

    def _common_movements(self) -> None:
        """Every week: the correlations of all live markets, their five strongest common movements, and the share of all moves that the strongest fifth explains."""
        z, on, q = self.z[self.sym].to_numpy(), self.live[self.sym].to_numpy(), 0.5 ** (1 / self.factors)
        n = len(self.sym)
        xy, xx = np.zeros((n, n)), np.zeros((n, n))
        self.week, self.keep, self.inverse, share = [], [], [], np.full(len(z), np.nan)
        for t in range(len(z)):
            has = np.isfinite(z[t])
            a = np.where(has, np.clip(np.nan_to_num(z[t]), -4, 4), 0.0)
            both = np.outer(has, has)
            xy = np.where(both, q * xy + np.outer(a, a), xy)
            xx = np.where(both, q * xx + np.outer(a**2, has), xx)                           # sums of squares over the days on which both were quoted
            if t % 5 or on[t].sum() < 10:
                continue
            j = np.flatnonzero(on[t])
            c = xy[np.ix_(j, j)] / np.sqrt(np.maximum(xx[np.ix_(j, j)] * xx.T[np.ix_(j, j)], 1e-12))
            val, vec = np.linalg.eigh(c)
            share[t] = val[-max(1, round(len(j) / 5)):].sum() / val.sum()
            p = np.eye(n)
            p[np.ix_(j, j)] -= vec[:, -5:] @ vec[:, -5:].T
            i = np.zeros((n, n))
            i[np.ix_(j, j)] = np.linalg.inv(0.5 * c + 0.5 * np.eye(len(j)))
            self.week.append(t)
            self.keep.append(p)
            self.inverse.append(i)
        self.absorption = pd.Series(share, index=self.days).ffill()

    # -------------------------------------------------------------------------------------------- positions
    def hold(self, want: dict) -> pd.DataFrame:
        """Units of risk per class or market -> units per market."""
        t = pd.DataFrame(np.nan, index=self.days, columns=self.sym)
        for k, units in want.items():
            w = self.baskets[k]["w"] if k in CLASSES else self.live[[k]].astype(float)
            x = w.mul(units, axis=0) if isinstance(units, pd.Series) else w * units
            t[x.columns] = t[x.columns].add(x, fill_value=0.0)
        return t

    def spread(self, forecast: pd.DataFrame) -> pd.DataFrame:
        """A signal per market -> positions with the usual risk shares: groups by the root of their number of markets."""
        f = forecast.reindex(columns=self.sym).where(self.live[self.sym])
        return f * ref.risk_shares(f.notna().to_numpy(), [self.cls[s] for s in self.sym])

    def hedge(self, t: pd.DataFrame, against=("ES", "ZN")) -> pd.DataFrame:
        """Adds positions that take out the past co-movement of a book with some markets."""
        w, z, h = t.fillna(0.0), self.z[self.sym].fillna(0.0), list(against)
        cov = {a: slow(z.mul(z[a], axis=0), self.beta).fillna(0.0) for a in h}
        S = np.stack([cov[a][h].to_numpy() for a in h], axis=1) + 1e-9 * np.eye(len(h))
        load = np.column_stack([(w * cov[a]).sum(axis=1) for a in h])
        x = np.linalg.solve(S, load[..., None])[..., 0]
        out = t.copy()
        for i, a in enumerate(h):
            out[a] = (w[a] - x[:, i]).where(self.live[a] & t.notna().any(axis=1))
        return out

    def through(self, t: pd.DataFrame, weekly: list) -> pd.DataFrame:
        """A book times the newest of the weekly matrices: `keep` takes the five strongest common movements of all markets out of it, `inverse` gives
        the mix with the least risk for what the signals promise."""
        x, row = t.fillna(0.0).to_numpy(), np.searchsorted(self.week, np.arange(len(t)), side="right") - 1
        y = np.stack([x[i] @ weekly[k] if k >= 0 else np.zeros(x.shape[1]) for i, k in enumerate(row)])
        return pd.DataFrame(y, index=t.index, columns=t.columns).where(self.live[self.sym])

    def earned(self, t: pd.DataFrame) -> pd.Series:
        """Profit of a book in units of risk, before costs: decided at the close, bought a day later."""
        return (t.fillna(0.0).shift(2) * self.z[self.sym].fillna(0.0)).sum(axis=1)

    def unit(self, t: pd.DataFrame) -> pd.DataFrame:
        """A book scaled to one unit of risk by its own past. Only days with a position count, else an idea would come back from a long pause with
        many times its risk; and a very calm half year is not trusted."""
        r = self.earned(t).where(t.fillna(0.0).ne(0).any(axis=1).shift(2, fill_value=False))**2
        var = np.maximum(r.ewm(halflife=126, min_periods=60, ignore_na=True).mean(), 0.25 * r.expanding(60).mean())
        return t.div(var.ffill()**0.5, axis=0)

    def average(self, units: list[pd.DataFrame], trust: list | None = None) -> pd.DataFrame:
        """The same risk in every idea that has started, or as much as we trust it."""
        share = [x.notna().any(axis=1) * (1.0 if trust is None else trust[i]) for i, x in enumerate(units)]
        n = sum(share)
        return sum(x.fillna(0.0).mul(k, axis=0) for x, k in zip(units, share)).div(n.where(n > 0), axis=0)

    def book(self, tables) -> pd.DataFrame:
        return self.average([self.unit(t) for t in tables])

    def patient(self, t: pd.DataFrame, days: int = 21) -> pd.DataFrame:
        """The average position of the last month: hardly less right, and much less trading."""
        return t.fillna(0.0).rolling(days, min_periods=1).mean().where(self.live[self.sym] & t.notna().any(axis=1).to_numpy()[:, None])


# ------------------------------------------------------------------------------------------------ A. economic momentum
# What a rising driver means for each class.
SIGNS = {
    "stocks": {"growth": 1, "inflation": -1, "tightening": -1, "dollar": -1},
    "bonds": {"growth": -1, "inflation": -1, "dollar": 1, "appetite": -1},
    "commodity_fx": {"growth": 1, "inflation": 1, "tightening": -1, "appetite": 1},
    "core_fx": {"tightening": -1},
    "haven_fx": {"growth": -1, "tightening": -1, "appetite": -1},
    "precious": {"inflation": 1, "tightening": -1, "dollar": -1},
    "industrial": {"growth": 1, "tightening": -1, "dollar": -1, "appetite": 1},
    "energy": {"growth": 1, "dollar": -1, "appetite": 1},
}


def momentum_ideas(w: Drivers) -> dict:
    vote = {c: {d: s * w.m["growth_without_metals" if d == "growth" and c in ("precious", "industrial") else d] for d, s in v.items()} for c, v in SIGNS.items()}
    one = lambda d: w.hold({c: v[d] for c, v in vote.items() if d in v})                                     # noqa: E731
    all_ = w.hold({c: mean(list(v.values())) for c, v in vote.items()})
    return {"growth_mom": one("growth"), "inflation_mom": one("inflation"), "policy_mom": one("tightening"), "dollar_mom": one("dollar"), "appetite_mom": one("appetite"),
            "macro_mom": all_, "macro_mom_hedged": w.hedge(all_)}


# ------------------------------------------------------------------------------------------------ B. which mix in which weather
def weather_ideas(w: Drivers) -> dict:
    up = lambda d: (w.m[d] > 0).astype(float).where(w.m[d].notna())                                          # noqa: E731
    g, i = up("growth"), up("inflation")
    sets = [(g, ["stocks", "commodity_fx", "industrial", "energy"]), (1 - g, ["bonds", "haven_fx", "precious"]),
            (i, ["energy", "industrial", "crops", "precious"]), (1 - i, ["stocks", "bonds"])]
    want: dict = {}
    for on, names in sets:
        for c in names:
            want[c] = want.get(c, 0.0) + 0.5 * on / len(names)
    four = ["stocks", "bonds", "precious", "goods"]
    parity = w.hold({c: 0.25 for c in four})
    together = slow(w.baskets["stocks"]["z"] * w.baskets["bonds"]["z"], 60)
    left = 0.25 * (1 - together / 0.4).clip(0, 1)                                                           # of the bonds
    value = w.earned(w.unit(parity)).cumsum()
    shift = (w.absorption.rolling(15).mean() - w.absorption.rolling(252).mean()) / w.absorption.rolling(252).std()
    stocks = (0.5 - 0.5 * (shift > 1).astype(float) + 0.5 * (shift < -1).astype(float)).where(shift.notna())
    return {"parity": parity, "quadrant": w.hold(want),
            "parity_correlation": w.hold({"stocks": 0.25, "bonds": left, "precious": 0.25 + (0.25 - left) / 2, "goods": 0.25 + (0.25 - left) / 2}),
            "parity_trend": parity.mul((value > value.rolling(200).mean()).astype(float), axis=0),
            "absorption_switch": w.hold({"stocks": stocks, "bonds": 1 - stocks})}


# ------------------------------------------------------------------------------------------------ C. stocks against bonds
def stock_bond_ideas(w: Drivers) -> dict:
    pair = lambda s: w.hold({"ES": 0.5 * s, "ZN": -0.5 * s})                                                 # noqa: E731
    fear = w.past(np.log(w.price["GC"] / w.price["PL"]))
    metals = w.mom(w.baskets["industrial"]["z"], (21,))
    good_times = np.sign(w.mom(w.driver["growth"], (252,)))
    oil = w.z["CL"].fillna(w.z["HO"])                                                                        # crude oil starts in 1990
    cause = slow(oil * w.z["ES"], 120)
    cause = np.sign(cause).where(cause.abs() > 0.1, 0.0).where(cause.notna())
    credit, defensive = w.mom(w.credit), w.mom(w.utilities, (21,))
    cheap = w.past(w.price["_TNX"] - slow(w.price["_IRX"], 1260, 1260))
    votes_stocks = [fear, -good_times * metals, cause * w.mom(oil, (63,)), credit, -defensive]
    return {"gold_platinum": pair(fear), "metals_by_state": w.hold({"ES": votes_stocks[1]}), "oil_by_cause": w.hold({"ES": votes_stocks[2]}), "credit_leads": pair(credit),
            "defensives_lead": pair(-defensive), "bond_cycle": w.hold({"bonds": cheap}),
            "stock_bond_votes": w.hold({"ES": mean(votes_stocks), "ZN": mean([-fear, -credit, defensive, cheap])})}


# ------------------------------------------------------------------------------------------------ D. currencies and commodities
def currency_ideas(w: Drivers) -> dict:
    live = w.live[CURRENCIES]
    rich = [s for s in CURRENCIES if s not in ("6M", "6L")]
    per_risk = w.table(ref.carry(w.panel, w.sig.to_numpy(), 60))[CURRENCIES].where(live)
    n = live.sum(axis=1).where(lambda k: k >= 4)
    carry = per_risk.sub(per_risk.mean(axis=1), axis=0).div(n, axis=0)
    carry = carry.reindex(columns=w.sym)
    calm = (w.sig[CURRENCIES] / w.price[CURRENCIES]).mean(axis=1)
    good = ((w.mom(w.baskets["goods"]["z"], (63,)) > 0).astype(float) + (calm < calm.shift(63)).astype(float)) / 2
    dollar = w.live[rich].mul(np.sign(w.interest[rich].mean(axis=1)), axis=0).div(w.live[rich].sum(axis=1), axis=0).reindex(columns=w.sym)

    ahead = mean([w.mom(w.z[s], (63,)) for s in ("6A", "6C", "6N")])
    producers = w.moves(w.shares[["^XOI", "^XAU", "^GSPC"]])
    own = lambda index, c: w.mom(w.residual(producers[index], pd.concat([producers["^GSPC"], w.baskets[c]["z"]], axis=1)), (63,))         # noqa: E731
    curve = w.curves.rolling(252).mean()                                                                     # a full year: no harvest cycle
    usual = curve.expanding(1260)
    short_supply = ((curve - usual.mean()) / usual.std()).clip(-1, 1)

    local = pd.DataFrame({c: w.mom(w.moves(w.shares[i] - w.shares["^GSPC"])) for c, i in HOME.items()}).where(w.live[list(HOME)])
    local = local.sub(local.mean(axis=1), axis=0).div(local.notna().sum(axis=1).where(lambda k: k >= 4), axis=0).reindex(columns=w.sym)
    return {"dollar_carry": dollar, "fx_carry_timed": carry.mul(good, axis=0), "fx_carry_hedged": w.hedge(carry, ("ES",)),
            "currencies_lead_goods": w.hold({c: ahead for c in ("energy", "industrial", "precious", "crops")}),
            "producers_lead_goods": w.hold({"energy": own("^XOI", "energy"), "precious": own("^XAU", "precious")}),
            "backwardation_all": w.hold({c: short_supply for c in ("energy", "industrial", "precious", "crops", "meats")}), "local_stocks_to_fx": local}


# ------------------------------------------------------------------------------------------------ E. what to hold against what
def low_against_high(w: Drivers) -> pd.DataFrame:
    """In every group: markets with a low against markets with a high beta to the group, each side brought to a beta of 1."""
    groups = {"RATES": ["SR3", "ZT", "ZF", "ZN", "TN", "ZB", "UB"], "EQUITY": CLASSES["stocks"], "FX": CURRENCIES,
              "GOODS": [s for s in w.sym if w.cls[s] in ("ENERGY", "GRAINS", "METALS", "MEATS")]}
    parts = []
    for names in groups.values():
        vol = (w.sig[names] / w.price[names].abs()).clip(upper=0.1).where(w.live[names])                     # as a share of the price
        r = w.z[names].fillna(0.0) * vol.shift()
        m = (r / vol.shift()).mean(axis=1).fillna(0.0)                                                      # the group with the same risk in every market
        beta = slow(r.mul(m, axis=0), w.factors, 120).div(slow(m**2, w.factors, 120), axis=0).where(w.live[names])
        rank = beta.rank(axis=1)
        x = rank.sub(rank.mean(axis=1), axis=0).where(rank.notna().sum(axis=1) >= 2)
        side = lambda s: s.div((s * beta).sum(axis=1).where(lambda b: b > 0), axis=0)                        # noqa: E731
        parts.append(((side((-x).clip(lower=0)) - side(x.clip(lower=0))) * vol).reindex(columns=w.sym))
    return w.book(parts)


def classics(w: Drivers) -> list[pd.DataFrame]:
    """Carry and trend in every market, as the classic mixes have them."""
    sig = w.sig.to_numpy()
    both = ref.carry(w.panel, sig, 60), sum(np.clip(ref.ewmac(w.panel, sig, L) / L**0.5, -2, 2) for L in (16, 32, 64))
    return [w.table(x) for x in both]


def balance_ideas(w: Drivers) -> dict:
    front = w.hedge(w.hold({"front": 1.0}), ("ZB",))
    eased = -(w.price["_IRX"] - w.price["_IRX"].shift(252)).clip(-1, 1)
    carry, trend = (w.spread(t) for t in classics(w))
    neutral = {"carry_neutral": w.through(carry, w.keep), "trend_neutral": w.through(trend, w.keep)}
    classes = [c for c in CLASSES if c not in ("goods", "front")]
    strong = pd.DataFrame({c: w.mom(w.baskets[c]["z"]) for c in classes})
    strong = strong.sub(strong.mean(axis=1), axis=0)
    # How unusual was the day? The moves of all classes, weighed by the inverse of their past covariances.
    x = pd.DataFrame({c: w.baskets[c]["z"] for c in classes}).fillna(0.0).clip(-6, 6)
    k = len(classes)
    cov = slow(pd.DataFrame(np.einsum("ti,tj->tij", x.to_numpy(), x.to_numpy()).reshape(len(x), -1), index=w.days), 500, 252).shift().to_numpy().reshape(-1, k, k)
    known = np.isfinite(cov).all(axis=(1, 2))
    odd = np.full(len(x), np.nan)
    v = x.to_numpy()[known][..., None]
    odd[known] = (v * np.linalg.solve(0.9 * cov[known] + 0.1 * np.eye(k), v)).sum(axis=(1, 2))
    month = pd.Series(odd, index=w.days).rolling(20).mean()
    storm = (month > month.rolling(756, min_periods=504).quantile(0.8)).astype(float)
    havens, risky = ["bonds", "haven_fx", "precious"], ["stocks", "industrial", "commodity_fx", "energy"]
    return {"front_end": front, "low_beta": low_against_high(w), "curve_by_policy": front.mul(eased, axis=0), **neutral, "classics_neutral": w.book(list(neutral.values())),
            "class_rotation": w.hedge(w.hold({c: strong[c] for c in classes})),
            "haven_switch": w.hold({c: storm / 3 for c in havens} | {c: -storm / 4 for c in risky})}


# ------------------------------------------------------------------------------------------------ F. learned from the past
def learned_ideas(w: Drivers) -> dict:
    names = ["growth", "inflation", "tightening", "dollar", "appetite"]
    F = pd.DataFrame({d: w.driver[d] for d in names}).fillna(0.0).clip(-4, 4)
    Z = w.z[w.sym].fillna(0.0).clip(-4, 4)
    k = len(names)
    ff = slow(pd.DataFrame(np.einsum("ti,tj->tij", F.to_numpy(), F.to_numpy()).reshape(len(F), -1)), w.factors, 250).to_numpy().reshape(-1, k, k)
    fz = np.stack([slow(Z.mul(F[d], axis=0), w.factors, 250).to_numpy() for d in names], axis=1)               # days x drivers x markets
    ok = np.isfinite(ff).all(axis=(1, 2)) & np.isfinite(fz).all(axis=(1, 2))
    beta = np.zeros(fz.shape)
    beta[ok] = np.linalg.solve(ff[ok] + 0.1 * np.eye(k), fz[ok])
    implied = pd.DataFrame(np.einsum("tk,tkj->tj", w.m[names].fillna(0.0).to_numpy(), beta), index=w.days, columns=w.sym)
    implied[~ok] = np.nan

    classes = [c for c in CLASSES if c != "goods"]
    S = pd.DataFrame({c: w.mom(w.baskets[c]["z"]) for c in classes}).fillna(0.0).to_numpy()
    R = pd.DataFrame({c: w.baskets[c]["z"] for c in classes}).fillna(0.0).clip(-6, 6)
    after = R.rolling(21).sum().to_numpy() / 21**0.5                                                         # row t: the 21 days up to t
    n, decay = len(classes), 0.5 ** (1 / 2520)
    link, pos, lead = np.zeros((n, n)), np.zeros(S.shape), np.zeros(S.shape)
    best = best_lead = np.zeros((n, n))
    for t in range(len(S)):
        s = t - 22                                                                                          # a signal of day s, traded a day later: its 21 days end today
        if s >= 0 and np.isfinite(after[t]).all():
            link = decay * link + np.outer(S[s], after[t])
        if t % 21 == 0 and t > 1260:
            U, _, V = np.linalg.svd(link)
            best = U[:, :3] @ V[:3]
            U, _, V = np.linalg.svd((link - link.T) / 2)
            best_lead = U[:, :4] @ V[:4]                                                                    # these come in pairs
        pos[t], lead[t] = S[t] @ best, S[t] @ best_lead
    units = lambda x: w.hold({c: pd.Series(x[:, i], index=w.days).where(np.arange(len(x)) > 1260) for i, c in enumerate(classes)})              # noqa: E731

    slope = w.past(w.price["_TNX"] - w.price["_IRX"])
    wild = w.past(np.log(w.sig["ES"] / w.price["ES"]))
    together = w.past(slow(w.baskets["stocks"]["z"] * w.baskets["bonds"]["z"], 60))
    state = pd.DataFrame({d: w.mom(w.driver[d], (252,)) for d in names} | {"slope": slope, "wild": wild, "together": together}).fillna(0.0).to_numpy()
    guess = np.full(S.shape, np.nan)
    now = np.full(n, np.nan)
    months = np.arange(504, len(S), 21)
    for t in months:
        past = months[months <= t - 22]
        if len(past) >= 48:
            near = past[np.argsort(((state[past] - state[t])**2).sum(axis=1), kind="stable")[:max(24, len(past) // 5)]]
            next_ = after[near + 22]
            now = np.clip(next_.mean(axis=0) / np.maximum(next_.std(axis=0, ddof=1), 0.2) * len(near)**0.5, -2, 2)
        guess[t:t + 21] = now
    return {"macro_beta_mom": w.spread(implied), "principal_portfolios": units(pos), "principal_alpha": units(lead),
            "macro_analogs": w.hold({c: pd.Series(guess[:, i], index=w.days) for i, c in enumerate(classes)})}


# ------------------------------------------------------------------------------------------------ second list
def messenger_ideas(w: Drivers) -> dict:
    pair = lambda s: w.hold({"ES": 0.5 * s, "ZN": -0.5 * s})                                                 # noqa: E731
    like_growth = lambda s: w.hold({c: v["growth"] * s for c, v in SIGNS.items() if "growth" in v})          # noqa: E731
    share = breadth(w)
    us = w.moves(w.shares[["^BKX", "^SOX", "^GSPC"]])
    banks, chips = (w.mom(w.residual(us[k], us[["^GSPC"]])) for k in ("^BKX", "^SOX"))
    premium = w.past(w.yields["VWEHX"] - w.price["_TNX"])

    report = (w.days.dayofweek == 4) & (w.days.day <= 7)
    drift = {}
    for c in [c for c in CLASSES if c != "goods"]:
        z = w.baskets[c]["z"]
        drift[c] = mean([z.where(report).rolling(n, min_periods=1).sum() / (n / 21) ** 0.5 for n in (126, 252)]).where(z.notna().cumsum() >= 252).clip(-2, 2)
    short = w.baskets["front"]["z"]
    jumps = (short.where(short.abs() > 2, 0.0).rolling(50).sum() / 3).clip(-2, 2)

    rise = sum((w.interest - w.interest.shift(n)).rank(axis=1) for n in w.slow)
    rise = rise.sub(rise.mean(axis=1), axis=0).div(rise.notna().sum(axis=1).where(lambda k: k >= 4) ** 2, axis=0).reindex(columns=w.sym)
    steeper = w.curves.rolling(21).mean() - w.curves.rolling(21).mean().shift(252)
    steeper = (steeper / steeper.rolling(2520, min_periods=756).std()).clip(-2, 2)

    others = w.shares[[*HOME.values(), "^KS11", "^HSI"]].diff().mean(axis=1).cumsum()
    america = w.mom(w.moves(w.shares["^GSPC"] - others))
    dollar = (2 * ((share < 1 / 3) | (america > 0)).astype(float) - 1).where(share.notna() & america.notna())
    return {"world_breadth": like_growth(2 * share - 1), "banks_lead": pair(banks), "chips_lead": like_growth(chips), "credit_premium": pair(premium),
            "yield_gap": pair(w.past(w.yields["VFINX"] - w.price["_TNX"])), "payroll_drift": w.hold(drift), "rate_jumps": w.hold({"front": jumps, "bonds": jumps}),
            "rates_to_fx": rise, "curves_lead": w.hold({"energy": steeper, "industrial": steeper, "crops": steeper, "commodity_fx": steeper, "bonds": -steeper}),
            "dollar_smile": w.hold({"commodity_fx": -dollar, "core_fx": -dollar}), "ridge_macro": ridge_macro(w, premium)}


def breadth(w: Drivers) -> pd.Series:
    """The share of the world's stock markets that stand above their 200-day average, a month's mean."""
    x = w.shares[[*HOME.values(), "^KS11", "^HSI", "^GSPC"]]
    above = (x > x.rolling(200).mean()).astype(float).where(x.rolling(200).count() >= 200)
    return above.mean(axis=1).where(above.notna().sum(axis=1) >= 4).rolling(21).mean()


def ridge_macro(w: Drivers, premium: pd.Series) -> pd.DataFrame:
    names = ["growth", "inflation", "tightening", "dollar", "appetite"]
    X = w.m[names].assign(premium=premium, slope=w.past(w.price["_TNX"] - w.price["_IRX"]), fear=w.past(np.log(w.price["_VIX"])),
                          together=w.past(slow(w.baskets["stocks"]["z"] * w.baskets["bonds"]["z"], 60))).fillna(0.0).to_numpy()
    classes = [c for c in CLASSES if c != "goods"]
    y = pd.DataFrame({c: w.baskets[c]["z"] for c in classes}).fillna(0.0).clip(-6, 6).rolling(21).sum().to_numpy() / 21**0.5
    k, gap = X.shape[1], 22                                                                                 # a signal is traded a day later and then has a month
    x, y = X[:-gap], np.nan_to_num(y[gap:])
    n = np.arange(1, len(x) + 1)[:, None, None]
    xx, xy = np.cumsum(x[:, :, None] * x[:, None, :], axis=0) / n, np.cumsum(x[:, :, None] * y[:, None, :], axis=0) / n
    xy -= np.cumsum(x, axis=0)[:, :, None] / n * (np.cumsum(y, axis=0)[:, None, :] / n)                       # what a class earns always is no forecast
    b = np.linalg.solve(xx + np.eye(k), xy)
    guess = np.full((len(X), len(classes)), np.nan)
    guess[gap:] = np.einsum("tk,tkj->tj", X[gap:], b)
    guess[:gap + 2520] = np.nan
    guess = pd.DataFrame(guess, index=w.days, columns=classes)
    usual = (guess**2).mean(axis=1).expanding(60).mean() ** 0.5
    return w.hold({c: (guess[c] / usual).clip(-2, 2) for c in classes})


def mix_ideas(w: Drivers) -> dict:
    on = lambda s: s.astype(float)                                                                           # noqa: E731
    per_risk = w.table(ref.carry(w.panel, w.sig.to_numpy(), 60))
    curve = w.curves.rolling(252).mean()
    bill = w.price["_IRX"].rolling(21).mean()
    eased = on(bill < bill.shift(252)).where(bill.shift(252).notna())
    share, stocks = breadth(w), w.baskets["stocks"]["z"].fillna(0.0).cumsum()
    alarms = on(w.mom(w.credit) < 0) + on(stocks < stocks.rolling(200).mean()) + on(share < 0.5)
    alarm = ((alarms - 1) / 2).clip(lower=0).where(share.notna())
    havens = ["ZN", "GC", "6J", "6S"]
    with_stocks = slow(w.z[havens].mul(w.z["ES"], axis=0), w.beta).where(w.live[havens])
    pays = (-with_stocks).clip(lower=0) * (1 + per_risk[havens].ffill(limit=130).clip(-1, 1))
    cover = -(pays * with_stocks).sum(axis=1)                                                                # how much S&P one unit of this mix hedges
    size = (1 / cover.where(cover > 0)).clip(upper=3 / pays.sum(axis=1).where(lambda x: x > 0)).fillna(0.0).where(w.live["ES"])
    carry, trend = (w.through(t.reindex(columns=w.sym).where(w.live[w.sym]), w.inverse) for t in classics(w))
    return {"parity_carry": w.hold({"stocks": 0.25, "bonds": 0.25 * on(per_risk["ZN"] > 0), "precious": 0.25, "goods": 0.25 * on(curve > curve.expanding(252).median())}),
            "parity_fed": w.hold({"stocks": 0.5 * eased, "bonds": 0.5 * eased, "goods": 0.5 * (1 - eased), "precious": 0.5 * (1 - eased)}),
            "alarm_overlay": w.hold({"stocks": -0.5 * alarm, "bonds": 0.5 * alarm, "haven_fx": 0.5 * alarm} | {c: -alarm / 6 for c in ("commodity_fx", "industrial", "energy")}),
            "cheapest_hedge": w.hold({"ES": size * cover} | {h: size * pays[h] for h in havens}),
            "carry_minvar": carry, "trend_minvar": trend, "classics_minvar": w.book([carry, trend])}


# ------------------------------------------------------------------------------------------------ all together
AVERAGES = ["macro_mom", "macro_mom_hedged", "stock_bond_votes", "classics_neutral"]


def tables(w: Drivers) -> tuple[dict, dict, list[list[str]]]:
    """Positions of all single ideas, those of them that go into the widest book, and the families of the first list."""
    first, families = {}, []
    for ideas in (momentum_ideas, stock_bond_ideas, currency_ideas, balance_ideas, learned_ideas):
        found = ideas(w)
        families.append([k for k in found if k not in AVERAGES])
        first |= found
    messengers, mixes = messenger_ideas(w), mix_ideas(w)
    wide = {k: first[k] for v in families for k in v} | messengers | {k: mixes[k] for k in ("alarm_overlay", "cheapest_hedge")}
    return first | weather_ideas(w) | messengers | mixes, wide, families


def learned_signs(w: Drivers, units: dict) -> pd.DataFrame:
    """The same ideas, but only their own past says how much of each to hold and in which direction: what is left when nobody gives the signs?"""
    r = pd.DataFrame({k: w.earned(t) for k, t in units.items()})
    r = r.where(r.ne(0).cumsum() > 0)
    years = r.notna().cumsum() / 252
    say = (years / (years + 10) * r.expanding(60).mean() / r.expanding(60).std()).fillna(0.0)
    return sum(t.fillna(0.0).mul(say[k], axis=0) for k, t in units.items()).where(w.live[w.sym])


def ideas(end: str = DEV_END) -> pd.DataFrame:
    """Daily net returns of all ideas, mixes and books of part two."""
    w, net = Drivers(end), lambda t: lab.futures(10 * t, end)["net"]                                         # noqa: E731
    every, wide, families = tables(w)
    out = {k: net(t) for k, t in every.items()}

    single = [k for v in families for k in v]
    past = pd.DataFrame({k: out[k] for k in single}).where(lambda x: x.ne(0).cumsum() > 0)
    years = past.notna().cumsum() / 252
    trust = ((10 * 0.3 + years * past.expanding(20).mean() / past.expanding(20).std() * 252**0.5) / (10 + years)).clip(lower=0).reindex(w.days).fillna(0.3)
    units = {k: w.unit(t) for k, t in wide.items()}
    some = lambda names: [units[k] for k in names]                                                           # noqa: E731
    narrow, whole = w.average(some(single)), w.average(list(units.values()))
    books = {"macro_book": narrow, "macro_book_hedged": w.hedge(narrow), "macro_book_slow": w.patient(narrow),
             "macro_book_families": w.book(w.average(some(v)) for v in families), "macro_book_by_past": w.average(some(single), [trust[k] for k in single]),
             "macro_book_all": whole, "macro_book_all_slow": w.patient(whole), "macro_book_learned": w.patient(learned_signs(w, units))}
    return pd.DataFrame(out | {k: net(t) for k, t in books.items()})


def missing(end: str) -> list[str]:
    """Tickers without a file, or with one that was fetched before `end` (files cut at the lock are completed by alpha_book itself): it asks before its only test."""
    from src.cme.option_data import raw_folder
    old = []
    for t in dict.fromkeys([*HOME_INDEX.values(), *LOOK, *SLOW, "SPY", *TOTAL_RETURN, *SHARES, *HOME.values(), "VFINX"]):
        f = raw_folder() / (t.replace("^", "_") + ".json")
        chart = json.loads(f.read_bytes())["chart"] if f.is_file() else None
        if chart is None or "locked_after" not in chart and pd.Timestamp(chart["result"][0]["timestamp"][-1], unit="s") < pd.Timestamp(end) - pd.Timedelta(days=10):
            old.append(t)
    return old


def run(end: str = DEV_END, names: list[str] | None = None) -> pd.DataFrame:
    """Both parts. names: only these variants (part two is always made as a whole, its books need all ideas)."""
    lab.guard(end)
    rules, out = [k for k in names or RULES if k in RULES], {}
    if rules:
        w = World(end)
        out = {k: w.net(k) for k in rules}
        del w
    if names is None or len(rules) < len(names):
        out |= dict(ideas(end))
    return pd.DataFrame({k: out[k] for k in names or out}).loc["1990-01-01":]


NEIGHBOURS = {"half_momentum": {"slow": (32, 63, 126)}, "double_momentum": {"slow": (126, 252, 504)}, "half_lives": {"beta": 63, "factors": 125},
              "double_lives": {"beta": 250, "factors": 500}, "half_history": {"history": 1260}, "double_history": {"history": 5040}}


def neighbours(end: str = DEV_END) -> pd.DataFrame:
    """macro_book_all_slow with half and double settings: it must not hang on one of them."""
    lab.guard(end)
    out = {}
    for name, settings in NEIGHBOURS.items():
        w = Drivers(end, **settings)
        out[name] = lab.futures(10 * w.patient(w.book(tables(w)[1].values())), end)["net"]
    w = Drivers(end)
    book = w.book(tables(w)[1].values())
    return pd.DataFrame(out | {f"average_of_{n}_days": lab.futures(10 * w.patient(book, n), end)["net"] for n in (5, 10, 42, 63)})


if __name__ == "__main__":
    if sys.argv[1:] == ["neighbours"]:
        print(lab.judge(neighbours(), TRIED).round(2).to_string())
    else:
        lab.finish("macro", run(), CANDIDATES, TRIED)
