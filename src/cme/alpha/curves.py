"""
curves.py -- the SHAPE of futures curves: one contract month against another month of the same market (calendar spreads), and butterflies of three.

    python -m src.cme.alpha.curves            # all variants on the development years -> results/cme/alpha/curves.csv and the verdict
    python -m src.cme.alpha.curves funds      # only the part that needs nothing but Yahoo's daily prices
    python -m src.cme.alpha.curves audit      # how far the spread quotes of every futures market can be trusted (part 1)

Two groups worked on this topic without seeing each other's results. Both lists are here with their own rules for quotes, sizes and costs: PARTS 1 AND 2
(calendar pairs, butterflies, funds; 55 variants) and PART 3 (six lists, 66 variants, with the only candidate). "Long" always means: near month long, far month short.

RESULTS UP TO 2018, after costs, on the repaired code and data (Sharpe ratio; first half, second half; t-value of what is not known yet)
 world_plan_2     0.94 (0.52, 1.31)  t 4.2, from 1995; with double costs 0.76, a day later 0.82, two days later 0.82. The candidate. Volatility 6.5% a year.
                  0.18 until 2004, 1.29 since 2005, 0.69 since 2012. Its best market, copper, brings 17% of the profit (0.84 without it, 0.64 without the
                  best three), its best year, 2007, 20% (0.80 without it). CME's markets alone earn 0.71 in it, the 20 others 0.70.
                  Chance of luck among the 213 variants tried: 0.07. Among the 66 of part 3 alone it is below 0.001. The difference are rules of part 1 that lose so
                  steadily that the draws of lab.luck() are two to three times too wide for them.
                  The audit: 0.94 stands at the upper end of its neighbours. Gains of each spread times 1 +- 10% (8 draws) give 0.76 to 0.96, mean 0.87; other settings of the plan
                  and the model (half and double) 0.61 to 0.85. Without the five best markets 0.38, and nothing since 2012. A second version written from this text alone has
                  0.41 (0.82 since 2005, a loss before), correlation 0.53. In whole contracts it works from 100,000 dollars on (0.93, with double costs 0.68).
                  The same positions booked anew on the raw closes of each contract month: 0.90. Whoever stays in soybeans after the last day before the month of delivery
                  loses 12.9% on 12 September 2008 alone; the rule is out by the calendar, and out ten days earlier it is no worse (1.08).
 learned_plan_2   0.54 (0.12, 0.84)  t 2.7, double costs 0.40, a day later 0.45: the same rule on 28 markets. It moves with the candidate (correlation 0.78) and was not
                  named when the lists were closed, so it stays out.
 Everything else fails: world_plan has t 3.1 but loses in the first half, no other rule has a t above 2.5, and all rules that trade often lose to their costs.
 Parts 1 and 2: the best is vix_trend60, 0.81 (1.59, -0.25), t 2.2. All goods, rates and butterflies lose after costs, all funds but two as well (0.07 and 0.12).

REPAIRS OF JANUARY 2027, when the two modules became one. Before them world_plan_2 had 0.85 (0.41, 1.24), t 3.8, double costs 0.68, a day later 0.74.
 1. Eleven of the 20 other markets take contract terms, exchange rate and first good day from world.py. White sugar before 1994 has wrong prices between contracts,
    milling wheat before 2007 stands still on a third of the days. Pounds, euros and Canadian dollars counted as dollars, which made the fee of a contract too heavy.
 2. Part 1: a contract has no quote before its price has moved under its own name. Gasoline on 3 October 2011 (an old 2.74, then the first real 2.42) had given
    fly_curve 124% in one day. The losing butterflies now lose more, and nothing in part 1 becomes good.
 3. Part 1: the cost of a roll stood on the last evening before it, when nobody knew of it. It is paid a day later now, on the day of the change.
 4. season_curve() knew which of the coming 60 days would be holidays, so the last months of a file changed when later days arrived. It counts weekdays now.
    world_plan_2 went from 0.854 to 0.891 by the first good days alone, 0.849 by the exchange rates alone, 0.847 by the weekdays alone, and 0.942 by all three: the
    plan moves in steps, so small changes do not add up, and a difference of 0.05 says little. learned_plan_2 went from 0.49 to 0.54 by the weekdays.
 5. Part 1 is shown from 1990 on like all others. Days before the first day of lab.known() are added up on that first day by lab.judge().
 6. Both simulators obey lab.stressed() and hand their positions to the peek test; junk is put into the raw files, before any rule about quotes.
 curve_book lost 2.90, now 2.85: lab.target_volatility() was repaired. VX spreads end on 30 October 2018 and SR3 on 30 December 2016 when the newer files
 ($CME_NEW_DIR) are missing, as they were for these numbers. What they would change in the candidate is not known.

PART 1, FUTURES. 30 markets. Every row of the public files names up to three contract months with their prices. spread_market() follows one pair (near
minus far) or one butterfly from quote to quote: the profit of a day is always that of the SAME contracts on both days. The danger is a pair
of prices from two moments. So a day counts as a quote only if the legs agree on whether the market moved: a leg that stands still while the
other one moves by more than two ticks is old, and a contract has no quote before its price has moved under its own name (REPAIR 2). The move of
such a day is booked on the next good quote, and nobody trades on it. A market whose spread has lately bounced back too much from day to day
(the mark of unequal quotes) is not traded: see TRUST.
Cost of one spread, per side: one half-spread (at least half a tick) and two commissions, times 3 before 1995 and 2 before 2005; a change of
contracts is two such orders.

PART 2, FUNDS. The same trades with funds that hold different parts of a curve: VIXY (VIX futures of month 1-2) against VIXM (4-7), USO against
USL (oil, month 1 against the average of 12), UNG against UNL (the same for gas), and butterflies of Treasury funds. Real closes of one
moment. Thin funds pay EXTRA per side on top of the lab's cost.

THE LIST OF PARTS 1 AND 2 (all settings and signs written before any result was seen). Position +1 = long near, short far.
  slope      near dearer than far (a shortage) -> +1. The near month rises towards the spot price; hedgers and indexes pay for it.
  curve      the first gap is steeper than the second -> +1: the roll yield of the spread itself.
  trend      the spread goes on in its direction (basis-momentum: Boons and Prado 2019): shortages take months to heal.
  reversal   the opposite over five days: forced flows are given back.
  value      the slope is far above its usual level for this month of the year -> -1.
  season     the sign of the average profit of the same calendar month in earlier years.
  scarce     the outright price rises over a quarter -> +1: scarcity shows first in the near month.
  roll       -1 in the days before and during the index funds' roll (5th to 9th working day), which sells near and buys far.
  fly        the same ideas for near - 2 middle + far.
  Names: com_ (goods), rates_, vix_ and fly_ are futures, f_ are funds; a number at the end = days (roll: days before the end of the month).
  book       slope, trend, value and season in one netted book that trades little.

PART 3: THE POSITIONS. The raw files name three contract months per market and day (CARRY, PRICE, FORWARD). They give two spreads: <market>1 =
CARRY and PRICE, <market>2 = PRICE and FORWARD. A long spread gains when supplies get short now. Seven markets name the same next contract twice and have one spread only. 28 markets:
energy, grains, meats, metals, interest rates and the VIX future. No shares and currencies: their spread is an interest rate, smaller
than the error of the quotes.

WHAT IS WRONG WITH THE RAW NUMBERS (each point would have made easy money that nobody could earn)
 1. After a roll the new contract gets its name at once, but for days or weeks the column still shows the last price of the OLD contract
    (RB, DC, ZT: 40-70% of the changes). A leg counts only after it has moved under its own name, and not when it stands still.
 2. The two prices of a row may be last trades of different moments (gold, copper, Treasuries after 2012; soybean oil always). The error
    comes back the next day, so buying what fell looks brilliant. We measure it: the correlation of a day's change with the next one. Below
    -0.25 the spread is not traded, and what goes beyond luck is a cost: at least the half-spread that this bounce implies (Roll 1984).
 3. Many 23:00 rows hold yesterday's close (see data.py). With three or more hourly rows in the afternoon we take the median spread of the last four.
 4. Some placeholders copy the other leg (spread exactly 0). Such days are no quotes.
 5. The later Treasury contract is only marked in step with the earlier one until it really trades, then the spread jumps by a point. We use
    Treasury spreads only in the 40 days before the month of the near contract.
 6. The files keep some near contracts into their month of delivery, where squeezes are wild (soybeans, 12 September 2008: +248 cents). Who does not
    want to deliver must be out: spreads of grains, metals, live cattle and Treasuries end with the month before.
 Profit is the change of the SAME two contracts between two good quotes. When the names change, the old pair is closed at its last quote and
 the new one opened when it has been quoted on four days: two costs, and at least two nights without a position. Only where the second pair of a
 market becomes its first one, the position is kept.

COSTS per side of a spread: two commissions and one half-spread of the market (two for legs nine or more months apart), dearer before 2005 as
in the engine. A spread is traded only where a trade costs less than 3% and the yearly rolls less than 20% of a year's risk.

FIRST LIST OF PART 3 (written before any result was seen; x = spread / its yearly risk, z = daily change / its daily risk; + = long when high)
 carry            + x, mean of 5 days. The shape stays, so a pair slides along the curve; steep fronts get steeper. Paid by those who must hold now.
 xs_carry         + x against the mean of its group: the same without the bet on all curves at once.
 carry_season     + spread against its average at this time of the year in the 3 to 10 years before: scarcity that is not the season.
 roll_down        + (C-P)-(P-F) for the later pair of SR3, ZQ and VX: what the pair gains when the curve stays as it is.
 spread_trend_16  + fast (16 less 64 days) and _64 slow (64 less 256): stocks of goods run down and build up slowly.
 curve_mom_21     + change of the last month, and _252 of the last year (curve momentum of the literature).
 basis_mom_xs     + yearly change, ranked across commodities (basis momentum of Boons and Prado).
 outright_trend   + trend of the price itself (32 less 128 days): news moves the near month more, and slowly.
 confirmed_trend  + slow spread trend, only while the price trend agrees.
 residual_mom_60  + 60-day change of the spread that the price does not explain.
 reversal_5, _10  - change of the last 5 or 10 days: rolls and squeezes push spreads for some days.
 fly_reversal_60  - near pair against far pair, cumulated, compared with its last 60 days: a bent curve straightens.
 season_month     + mean change in the same month of earlier years (5 or more): farmers and heating firms hedge by the calendar.
 season_window    + the same for the coming two weeks.
 full_carry_grains long when the market pays 80% or more of storage and interest: it cannot pay much more. Out below 60%. ZC, ZW, KE, ZS.
 contango_floor   long when the discount of the near month is in the worst tenth of five years (energy, grains). Out below 60%.
 index_roll_front short the contract that index funds must sell (S&P GSCI calendar), from ten weekdays before their first day to the last.
 index_roll_after the opposite in the eight weekdays after their roll: the pressure is gone.
 curve_bab        short near, long far for the same price risk, always: long-only funds sit in the near months and pay for it.
 skew_250         - skew of a year's changes: spreads with lottery-like jumps are overpaid.
 jump_follow      + moves of more than three days' risk within the last 10 days: big news is digested slowly.
 group_curve_trend + trend of the other spreads of the group.
 insurance_season short near, long far: gas and heating oil November to February, old crop against new crop June to August. Fear is paid for.
 treasury_roll    short near, long far in the last weeks before the quarterly roll: long holders must sell near and buy far.
 expiry_momentum  + 10-day change when the near month has 45 days or less to go: squeezes happen at the end.
 breakout_120     + place in the range of the last 120 days.
 vix_curve        VX only, hedged with the future itself: short near in contango, long near when the curve is inverted.
 combo            equal parts of carry, spread_trend_64, season_month, reversal_10 and outright_trend.
 ridge_model      one line fitted to all of these numbers for the change of the next ten days; new every January, on earlier years only.
 curve_book       equal weights of the seven groups of ideas (carry, trend, reversal, season, scarcity, flows, risk) and the model.

SECOND LIST OF PART 3 (written after the results of the first, which all lost: before costs year and residual momentum, season, skew and the model earned something,
mostly after 2005, but opening every new pair and daily adjusting cost far more. So the same reasons with far fewer trades.)
"once" = the forecast of a pair's first good day is kept until the pair ends, for 60 sessions at most, and a position is left alone unless it is wrong by
half a usual one.
 once_mom_252     curve_mom_252, once.                       once_residual_60  residual_mom_60, once.
 once_season      season_window for the next 45 days, once.  once_skew         skew_250, once.
 once_short_near  short near, long far, always (goods and VX): curve_bab without its dear hedge.
 once_expiry      expiry_momentum, asked once, when 45 days are left, and held to the end.
 once_follow_front + the last 10 days of the near pair less those of the far pair, for the far pair: news reaches the thin back of the curve later.
 floor_momentum   once_residual_60, but no short near of energy and grains while contango_floor says that storage holds the spread.
 scarce_momentum  once_residual_60, only while the spread stands above its median of five years: spreads trend when stocks are low.
 once_mix         equal parts of the first five.             cheap_mix         the same with the engine's own limits on costs (2% and 10%).
 hedged_residual  once_residual_60 in the spreads without price risk.
 once_ridge       the model for the next 40 days, once.      ridge_after_cost  the same, only where the expected gain is larger than the cost.
 slow_ridge       ridge_model, 20-day average, wide no-trade zone.
 second_book      equal weights of the momentum, season, skew, short-near and model versions of this list.

THIRD LIST OF PART 3 (written after the second: the model earns something after costs, but not with double costs and not without the VIX future; the season works before
costs in both halves, but turns every few days. So the trades are planned: every day a dynamic program looks for the best positions of the next 60 sessions,
given the expected gain of each day, a price for risk, and what each trade costs.)
 season_plan      expected gain = average of the SAME two contract months in 5 or more earlier years, 11 sessions wide, pulled towards zero as if 250 more
                  days had shown nothing (we believe in drifts of about 0.06 daily risks).
 model_plan       expected gain = the model of once_ridge, spread evenly over its 40 days.
 full_plan        both together; the model is fitted without its two numbers on the season.

FOURTH LIST OF PART 3 (written after the third: the plans earn something since 2005, nothing before, and double costs take most of it. A spread costs 3 to 20 times as
much per unit of risk as the future itself. So the shape of the curve is the signal, and the future itself is traded, in the C++ engine with its costs.
Commodities and the VIX future; the first pair of each market; + = buy the future.)
 out_basis_mom    + yearly change of near less far (basis momentum of Boons and Prado): stocks run down, and hedgers pay more for taking their risk.
 out_basis_rank   + the same, ranked across commodities as in the paper.
 out_residual_60  + the 60-day change of the spread that the price does not explain: those who handle the goods act in the near month first.
 out_bend         + slope of the near pair less slope of the far pair, per month: a shortage of today and not of the whole curve.
 out_scarcity     + spread against its usual shape at this time of the year: carry without the harvest cycle.
 out_confirmed    + trend of the price (32 less 128 days), only while the spread has the same trend: a rise that stocks explain goes on.
 out_divergence   + trend of the spread less trend of the price: a rise that the near month does not share is hot money and falls back.
 out_shock        + jumps of the spread of more than three days' risk in the last 10 days.
 out_model        one line on the numbers of the curve (none on the price) for the next 20 days of the price; new every January, on earlier years only.
 out_book         equal parts of basis_mom, residual_60, bend, scarcity, divergence and shock.

FIFTH LIST OF PART 3 (written after the fourth, and after asking why the plans earn nothing before 2005. Without costs the model and the season earned in every part of
1980-2018, on about 25 spreads with good quotes; but before 2005 only 2 to 10 of them were cheap enough to trade, and the model learned from these few. On 20
markets of other exchanges that no rule had seen, the plans earn about the same as here since 2005 and nothing before. So: learn from all spreads with good
quotes, also from those that are too dear to trade, and let the past say how much the season is worth.)
 learned_plan     full_plan with weights learned that way; the season's expected gain is one more number of the model instead of a belief.
 learned_plan_2   the same, but the plan reckons with double costs: only strong and lasting gains are worth a trade.

SIXTH LIST OF PART 3 (written after the fifth: its plans earn too little before 2005, when CME had too few cheap spreads. But with the weights learned at CME they earn as
much on the 20 other markets, where nothing was fitted. So the same rules, unchanged, on all markets together: many small and different bets are the whole point.)
 world_plan       learned_plan on the 28 markets above and the 20 of OTHERS (softs, European energy and grains, dairy, coal, steel, V2X).
 world_plan_2     learned_plan_2 on the same 48 markets.
What to keep in mind: before 2005, when a trade cost two to three times as much, world_plan_2 holds less than one spread on most days. Its record really begins in 2005.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.cross_data import VX
from src.cme.data import DEV_END, FRESH_HOUR, HOLDOUT_END, STILL, SWITCH, _still, daily_rows, half_spread, newer_file, read_raw, stitch
from src.cme.universe import CORE, Contract
from src.cme.world import MONEY, WORLD

CANDIDATES = {
    "world_plan_2": "calendar spreads of 48 futures of CME and other exchanges: every day a plan for the next 60 sessions from the gain expected of each of them (one regression on 17 "
                    "numbers about the curve, among them the season of the same two months in earlier years; new weights every January from all earlier years and all spreads with good "
                    "quotes), which trades only where the gain pays for twice the cost of getting in and out"}
# Every run whose result was seen. Part 3: 143, namely its 66 columns of run(), 20 neighbours of the last two lists (half and double settings), a one-day
# reversal, and rules of the first five lists once more: 26 on the 20 OTHERS alone, 30 before costs on all spreads with good quotes. Parts 1 and 2: 55.
# And world_plan_2 once more: with each of three repairs alone (REPAIR 4), and 12 versions of the audit (6 settings, 2 parts of the model, 4 earlier exits).
TRIED = 143 + 55 + 3 + 12


# ------------------------------------------------------------------------------------------------ reading, for all parts
@lru_cache(maxsize=None)
def _file(c: Contract, path) -> pd.DataFrame:
    return read_raw(c, path)


def _raw(c: Contract, path, end: str) -> pd.DataFrame:
    """The rows up to `end`; nothing later can influence anything. In a peek test the prices after its date are junk already here, before any rule about quotes."""
    m = _file(c, path)
    m = m[m.index < pd.Timestamp(end) + pd.Timedelta(days=1)]
    names = ["CARRY", "PRICE", "FORWARD", "ADJ"]
    return m if lab._junk_after is None else m.assign(**lab._spoil(m[names], name=f"{c.pst} {path or ''}"))


def _files(c: Contract, end: str):
    """The old file and, after its last year, the new one: number, first day that counts, all rows, one row per day."""
    switch = SWITCH.get(c.sym, HOLDOUT_END)
    for k, (since, to) in enumerate([("1900", min(end, switch)), (switch, end)][:1 + (end > switch)]):
        path = newer_file(c) if k else None
        m = _raw(c, path, to) if path or not k else pd.DataFrame()
        x = daily_rows(m) if len(m) else m
        if len(x):
            yield k, since, m, x


def missing(end: str) -> list[str]:
    """Markets that leave the main file before `end` (SWITCH) and have no newer file: run() would end them without a word. alpha_book asks before its only test."""
    return sorted(c.sym for c in MARKETS if c.sym in SWITCH and end > SWITCH[c.sym] and newer_file(c) is None)


def month(contract):
    """Months since year 0 of a contract name like 20100300, January = 0."""
    return np.floor(contract / 10000) * 12 + np.floor(contract % 10000 / 100) - 1


def era(days: pd.DatetimeIndex) -> np.ndarray:
    """How many times today's cost a trade was."""
    return np.where(days < "1995-01-01", 3.0, np.where(days < "2005-01-01", 2.0, 1.0))


def calendar(days: pd.DatetimeIndex) -> SimpleNamespace:
    """no = number of the weekday in its month, left = weekdays of the month still to come. Holidays are not known here."""
    d = days.to_numpy("datetime64[D]")
    m = d.astype("datetime64[M]")
    next_day, next_month = d + np.timedelta64(1, "D"), (m + np.timedelta64(1, "M")).astype("datetime64[D]")
    return SimpleNamespace(year=days.year.to_numpy(), month=days.month.to_numpy(), no=np.busday_count(m.astype("datetime64[D]"), next_day), left=np.busday_count(next_day, next_month))


START = "1990-01-01"     # first day of all results: what is known already (lab.known) begins here
# ------------------------------------------------------------------------------------------------ parts 1 and 2: settings
YEAR = 252
COMMODITIES = {"METALS", "ENERGY", "GRAINS", "MEATS"}
LEGS = ("PRICE", "CARRY", "FORWARD")
MOVED = 2.0             # ticks: an unchanged leg is old if the other one moved by more
TRUST = -0.30           # first autocorrelation of the last two years; below it the quotes are of unequal moments
SLACK = 0.25            # units of risk a position may be off before it is traded


# ------------------------------------------------------------------------------------------------ part 1: from rows to spreads
def spread_market(x: pd.DataFrame, tick: float, legs: int = 2) -> pd.DataFrame:
    """x: one row a day with PRICE, CARRY, FORWARD and their _CONTRACT. -> a row per good quote: level (near - far, or the butterfly), chg = profit
    since the last good quote, slope and slope2 (points a year, positive = near is dearer), near = price of the near leg, roll = 1 if the
    contracts are changed at this close (chg is still the profit of the old ones), lost = 1 if the old contracts have no good quote any more (their last profit is left out)."""
    con = x[[f"{k}_CONTRACT" for k in LEGS]].to_numpy(float)
    px = x[list(LEGS)].to_numpy(float)
    still = np.column_stack([_still(x[k], x[f"{k}_CONTRACT"]) for k in LEGS])
    out, held, last, first, alive = [], None, {}, {}, set()
    for t, day in enumerate(x.index):
        row: dict[float, tuple[float, int]] = {}
        for k in range(3):
            if np.isfinite(px[t, k]) and np.isfinite(con[t, k]) and con[t, k] not in row:
                row[con[t, k]] = (px[t, k], still[t, k])
        before = last
        last = {c: p for c, (p, _) in row.items()}
        alive |= {c for c, p in last.items() if p != first.setdefault(c, p)}

        def good(cs) -> bool:
            if any(c not in row or c not in alive or row[c][1] >= STILL for c in cs):
                return False
            moves = [abs(row[c][0] - before[c]) for c in cs if c in before]
            return not (moves and min(moves) == 0 and max(moves) > MOVED * tick * (1 + 1e-9))
        # The pair is the held contract and its neighbour (the first of CARRY, FORWARD that is there); a butterfly takes all three.
        base = [c for c in con[t] if c in row]
        mine = tuple(sorted(dict.fromkeys(base), key=month)[:3] if legs == 3 else sorted(list(dict.fromkeys(base))[:2], key=month))
        if len(mine) < legs or con[t, 0] not in mine or len({month(c) for c in mine}) < legs or not good(mine):
            continue
        m = [month(c) / 12 for c in mine]
        g = (m[1] - m[0]) / (m[2] - m[1]) if legs == 3 else 0.0
        w = (1.0, -(1.0 + g), g) if legs == 3 else (1.0, -1.0)
        p = [row[c][0] for c in mine]
        rec = {"date": day, "level": float(np.dot(w, p)), "chg": 0.0, "slope": (p[0] - p[1]) / (m[1] - m[0]), "near": p[0], "roll": 0.0, "lost": 0.0,
               "slope2": (p[1] - p[2]) / (m[2] - m[1]) if legs == 3 else np.nan}
        if held is not None:
            old, oldw, oldp = held
            if good(old):
                rec["chg"] = float(np.dot(oldw, [row[c][0] - q for c, q in zip(old, oldp)]))
            else:
                rec["lost"] = 1.0
            rec["roll"] = float(old != mine)
        held = (mine, w, p)
        out.append(rec)
    cols = ["date", "level", "chg", "slope", "slope2", "near", "roll", "lost"]
    return pd.DataFrame(out, columns=cols).set_index("date")


def _pairs(c: Contract, end: str, legs: int) -> pd.DataFrame:
    """The spreads of one market. Where a newer file takes over (SWITCH), that is a change of contracts like any other, and paid for."""
    out = []
    for _, since, _, x in _files(c, end):
        s = spread_market(x, c.tick, legs)
        s = s[s.index > since]
        if out and len(s):
            s.iloc[0, s.columns.get_loc("roll")] = 1.0
        out.append(s)
    return pd.concat(out) if out else spread_market(pd.DataFrame(columns=[*LEGS, *(f"{k}_CONTRACT" for k in LEGS)], index=pd.DatetimeIndex([]), dtype=float), c.tick, legs)


def markets() -> list[Contract]:
    """Commodities, interest rates and the VIX future. In shares and currencies a calendar spread is only the interest rate."""
    return [c for c in CORE if c.cls in COMMODITIES | {"RATES"}] + [VX]


def panel(end: str = DEV_END, legs: int = 2) -> dict:
    """All spreads (or butterflies) on one calendar: tables days x markets, and the terms of every market."""
    lab.guard(end)
    got = [(d, c) for c in markets() if len(d := _pairs(c, end, legs)) > YEAR]
    return assemble([d for d, _ in got], [c for _, c in got], [half_spread(c) for _, c in got])


def assemble(per: list[pd.DataFrame], cs: list[Contract], hs: list[float]) -> dict:
    days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in per))))
    sym = [c.sym for c in cs]
    p = {k: pd.DataFrame({s: d[k] for s, d in zip(sym, per)}).reindex(days) for k in ("level", "chg", "slope", "slope2", "near", "roll", "lost")}
    p["ok"] = p["level"].notna()
    p["cls"] = pd.Series([c.cls for c in cs], sym)
    p["mult"] = pd.Series([c.mult for c in cs], sym)
    p["side"] = pd.Series([h * c.mult + 2 * c.fee for h, c in zip(hs, cs)], sym)      # dollars per spread and side
    return p


# ------------------------------------------------------------------------------------------------ part 1: signals, known at the close of their row
def by_quote(d: pd.DataFrame, f) -> pd.DataFrame:
    """f on every market's own quotes, without the days it has none; kept for at most ten rows after a quote."""
    return pd.DataFrame({s: f(d[s].dropna()).reindex(d.index) for s in d}).ffill(limit=10)


def quote_risk(chg: pd.DataFrame) -> pd.DataFrame:
    """Of a day's profit, in points: the larger of the last quarter's and half the whole life's."""
    def one(x):
        q = x**2
        return np.sqrt(np.maximum(q.ewm(span=63, min_periods=60).mean(), 0.25 * q.expanding(60).mean())).replace(0.0, np.nan)
    return by_quote(chg, one)


def trusted(chg: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    def one(x):
        return x.rolling(2 * YEAR, min_periods=YEAR).corr(x.shift())
    return by_quote(chg.where(ok), one) > TRUST


def trend(z: pd.DataFrame, n: int) -> pd.DataFrame:
    return by_quote(z, lambda x: x.rolling(n, min_periods=n).sum() / n**0.5)


def against_season(slope: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """The slope minus its average in the same month of earlier years (at least three), in standard deviations of such differences."""
    def one(x):
        m = x.groupby([x.index.year, x.index.month]).mean().unstack()
        usual = m.shift().rolling(years, min_periods=3).mean().stack()
        key = pd.MultiIndex.from_arrays([x.index.year, x.index.month])
        d = x - usual.reindex(key).to_numpy()
        return d / d.expanding(YEAR).std()
    return by_quote(slope, one)


def same_month(z: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """t-value of the profits of the month that lies ten days ahead, from earlier years only."""
    ahead = z.index + pd.Timedelta(days=10)
    out = {}
    for s in z:
        x = z[s].dropna()
        g = x.groupby([x.index.year, x.index.month])
        total, n = g.sum().unstack(), g.count().unstack()
        full = pd.RangeIndex(z.index[0].year, ahead[-1].year + 1)
        total, n = (q.reindex(index=full, columns=range(1, 13)).fillna(0.0) for q in (total, n))
        before, count, lived = (q.cumsum().shift(fill_value=0.0) for q in (total, n, (n > 0).astype(float)))
        t = (before / np.sqrt(count.where(count > 0))).where(lived >= years)
        out[s] = t.stack().reindex(pd.MultiIndex.from_arrays([ahead.year, ahead.month])).to_numpy()
    return pd.DataFrame(out, index=z.index)


def clip(d: pd.DataFrame) -> pd.DataFrame:
    return d.clip(-2.0, 2.0)


# ------------------------------------------------------------------------------------------------ part 1: its simulator
def simulate_pairs(want: pd.DataFrame, p: dict, lag: int = 1, cost: float = 1.0, slack: float = SLACK, vol: float = 0.10) -> pd.DataFrame:
    """want: units of risk per market after the close of each row (NaN = none), traded `lag` rows later at a good quote. The book is brought to
    10% volatility by what was known at the decision. -> net, gross, cost as shares of capital. The dials of lab.stressed() work."""
    lag, cost = lag + lab._stress["delay"], cost * lab._stress["cost"]
    lab._note(want)
    days, mult = want.index, p["mult"].to_numpy()
    ok, chg = p["ok"].to_numpy(), p["chg"].fillna(0.0).to_numpy() * mult
    rolls = p["roll"].fillna(0.0).to_numpy()
    unit = 1.0 / (quote_risk(p["chg"]).to_numpy() * mult)                   # spreads per dollar of daily risk
    raw = np.nan_to_num(want.to_numpy(float) * unit)
    plain = pd.Series((pd.DataFrame(raw).shift(2).fillna(0.0).to_numpy() * chg).sum(1))        # the unscaled book, for its volatility only
    q = plain[plain.ne(0).cumsum() > 0] ** 2
    size = (vol / YEAR**0.5 / np.sqrt(np.maximum(q.ewm(span=63, min_periods=60).mean(), q.expanding(60).mean()))).reindex(range(len(days))).fillna(0.0).to_numpy()
    dear = era(days) * cost
    side = p["side"].to_numpy()
    held = np.zeros(raw.shape[1])
    gross, paid = np.zeros(len(days)), np.zeros(len(days))
    for t in range(len(days)):
        gross[t] = held @ chg[t]
        paid[t] = (np.abs(held) * rolls[t] * 2 * side).sum() * dear[t]
        s = t - lag
        if s < 0:
            continue
        target = raw[s] * size[s]
        room = slack * np.nan_to_num(unit[s]) * size[s]
        go = ok[t] & ((np.abs(target - held) > room) | ((target == 0) & (held != 0)))
        paid[t] += (np.abs(target - held)[go] * side[go]).sum() * dear[t]
        held = np.where(go, target, held)
    return pd.DataFrame({"net": gross - paid, "gross": gross, "cost": paid}, index=days)


def futures_wants(p: dict, f: dict) -> dict[str, tuple[pd.DataFrame, dict, float]]:
    """The first list on futures: name -> (units, panel, slack)."""
    cls, trust = p["cls"], trusted(p["chg"], p["ok"])
    sig = quote_risk(p["chg"])
    z = (p["chg"] / sig.shift()).clip(-6, 6)
    com, rates, vix = (list(cls.index[cls.isin(g)]) for g in (COMMODITIES, {"RATES"}, {"VOL"}))
    slope = by_quote(p["slope"] / (sig * YEAR**0.5), lambda x: x.ewm(span=20).mean())
    year_scale = by_quote(slope.abs(), lambda x: x.expanding(60).mean())
    slope = slope / year_scale
    value, season = -against_season(p["slope"]), same_month(z)
    # The near leg's own move, from quote to quote and never across a change of contracts.
    near = pd.DataFrame({s: (lambda q: q["near"].diff().where(q["roll"] == 0))(pd.DataFrame({"near": p["near"][s], "roll": p["roll"][s]}).dropna()) for s in p["near"]}).reindex(sig.index)
    nz = near / quote_risk(near).shift()
    out: dict[str, tuple[pd.DataFrame, dict, float]] = {}

    def add(name: str, want: pd.DataFrame, cols: list[str], q: dict = p, ok: pd.DataFrame = trust, slack: float = SLACK) -> None:
        out[name] = (clip(want).where(ok)[cols].reindex(columns=want.columns), q, slack)
    for group, cols in (("com", com), ("rates", rates), ("vix", vix)):
        add(f"{group}_slope", slope, cols)
        for n in (30, 60, 120):
            add(f"{group}_trend{n}", trend(z, n), cols)
        add(f"{group}_reversal5", -trend(z, 5), cols)
        add(f"{group}_value", value, cols)
    add("com_season", season, com)
    for n in (30, 60, 120):
        add(f"com_scarce{n}", trend(nz, n), com)
    k = calendar(p["chg"].index)
    for n in (5, 10):
        inside = (k.no <= 8) | (k.left < n)                                   # decided a day ahead: sold n days before the month ends, back on day 9
        add(f"com_roll{n}", pd.DataFrame(np.where(inside, -1.0, 0.0)[:, None] * np.ones(p["chg"].shape), p["chg"].index, p["chg"].columns), com)
    parts = [clip(q).fillna(0.0) for q in (slope, trend(z, 60), value, season[com].reindex(columns=season.columns))]
    mix = by_quote(sum(parts) / 2, lambda x: x.ewm(span=10).mean())
    add("book", mix, com + rates + vix, slack=0.5)
    # Butterflies: near - 2 middle + far.
    fz = (f["chg"] / quote_risk(f["chg"]).shift()).clip(-6, 6)
    ftrust, every = trusted(f["chg"], f["ok"]), list(f["cls"].index)
    gap = (f["slope"] - f["slope2"]) / (quote_risk(f["chg"]) * YEAR**0.5)
    gap = by_quote(gap, lambda x: x.ewm(span=20).mean())
    add("fly_curve", gap / by_quote(gap.abs(), lambda x: x.expanding(60).mean()), every, f, ftrust)
    add("fly_trend60", trend(fz, 60), every, f, ftrust)
    for n in (10, 20, 40):
        add(f"fly_reversal{n}", -trend(fz, n), every, f, ftrust)
    # The roll yield of the spread itself, where three months are quoted.
    curve = (f["slope"] - f["slope2"]).reindex(index=sig.index, columns=sig.columns) / (sig * YEAR**0.5)
    curve = by_quote(curve, lambda x: x.ewm(span=20).mean())
    add("com_curve", curve / by_quote(curve.abs(), lambda x: x.expanding(60).mean()), com)
    return out


def futures_part(end: str = DEV_END) -> pd.DataFrame:
    p, f = panel(end), panel(end, 3)
    return pd.DataFrame({k: simulate_pairs(w, q, slack=s)["net"] for k, (w, q, s) in futures_wants(p, f).items()}).loc[START:]


def audit(end: str = DEV_END) -> pd.DataFrame:
    """Per market: share of rows that are good quotes, share of nights whose profit was left out, day-to-day bounce of the spread, and how large its
    daily move is against one round trip."""
    p = panel(end)
    c = p["chg"]
    alive = p["ok"].cumsum() > 0
    return pd.DataFrame({"from": p["ok"].idxmax().dt.date, "quotes": p["ok"].sum(), "share": p["ok"].sum() / alive.sum(), "lost": p["lost"].sum(),
                         "bounce": pd.Series({s: c[s].dropna().autocorr() for s in c}), "move/cost": c.std() * p["mult"] / (2 * p["side"])})


# ------------------------------------------------------------------------------------------------ part 2: funds
# More per side than the lab charges, because these funds trade little: shares of the traded value. (The lab's own cent a share is charged on the price of its day:
# later reverse splits are undone in lab.yahoo()["quoted"].)
EXTRA = {"VIXM": 0.0010, "USL": 0.0015, "UNL": 0.0025, "USCI": 0.0015, "GSG": 0.0005, "VIXY": 0.0005, "UNG": 0.0003}
GROSS = 6.0             # never more than this times the capital, long and short together


def closes(tickers, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = {t: lab.yahoo(t, end) for t in tickers}
    c = pd.DataFrame({t: x["close"] for t, x in d.items()}).dropna()
    div = pd.DataFrame({t: x["dividend"] for t, x in d.items()}).reindex(c.index).fillna(0.0)
    return c, ((c + div) / c.shift() - 1).fillna(0.0)


def hedge(y: pd.Series, X: pd.DataFrame, n: int = YEAR) -> pd.DataFrame:
    """Trailing regression weights of y on X (no constant), known at the close of each row."""
    a = {(i, j): (X[i] * X[j]).rolling(n, min_periods=60).mean() for i in X for j in X}
    b = {i: (X[i] * y).rolling(n, min_periods=60).mean() for i in X}
    if len(X.columns) == 1:
        i = X.columns[0]
        return (b[i] / a[i, i]).to_frame(i)
    i, j = X.columns
    det = a[i, i] * a[j, j] - a[i, j] ** 2
    return pd.DataFrame({i: (b[i] * a[j, j] - b[j] * a[i, j]) / det, j: (b[j] * a[i, i] - b[i] * a[i, j]) / det})


def package(r: pd.DataFrame, long: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """One unit of `long` hedged with the other columns -> weights known at each close, the package's profit per day, its volatility."""
    others = [c for c in r if c != long]
    h = hedge(r[long], r[others])
    w = pd.concat([pd.Series(1.0, r.index, name=long), -h], axis=1)[list(r.columns)].where(h.notna().all(axis=1))
    pnl = (w.shift() * r).sum(axis=1, min_count=1).dropna()
    q = pnl**2
    vol = np.sqrt(np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(40).mean())).reindex(r.index)
    return w, pnl.reindex(r.index), vol


def trade(units: pd.Series, w: pd.DataFrame, vol: pd.Series, end: str, borrow: float, weekly: bool = True) -> pd.Series:
    """units (+1 = the package at 10% volatility a year) decided on Wednesdays, or every day when the position is a calendar rule."""
    table = w.mul((units / vol * 0.10 / YEAR**0.5).fillna(0.0), axis=0).fillna(0.0)
    table = table.mul((GROSS / table.abs().sum(axis=1).replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    if weekly:
        table = table[table.index.weekday == 2]
    else:                                                                   # hold the size while the side stays the same
        table = table[units.fillna(0.0).ne(units.fillna(0.0).shift())]
    net = lab.funds(table, end, borrow=borrow)["net"]
    lag = 1 + lab._stress["delay"]
    turn = table.reindex(net.index).ffill().shift(lag).fillna(0.0).diff().abs().fillna(0.0)
    return net - (turn * pd.Series(EXTRA).reindex(turn.columns).fillna(0.0)).sum(axis=1) * lab._stress["cost"]


def _sum(x: pd.Series, n: int) -> pd.Series:
    """Profit of the last n days in standard deviations, at most +-2."""
    s = np.sqrt((x**2).ewm(span=63, min_periods=40).mean())
    return ((x / s.shift()).clip(-6, 6).rolling(n).sum() / n**0.5).clip(-2, 2)


def funds_part(end: str = DEV_END) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    # VIX: short near, long middle is the package's PLUS side here (long = VIXM, hedged with VIXY).
    _, r = closes(["VIXM", "VIXY"], end)
    w, pnl, vol = package(r, "VIXM")
    g = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in ("^VIX", "^VIX3M", "^VIX6M")}).reindex(r.index).ffill(limit=3)
    calm = np.sign(g["^VIX3M"] - g["^VIX"])
    front, back = np.log(g["^VIX3M"] / g["^VIX"]) / 2, np.log(g["^VIX6M"] / g["^VIX3M"]) / 3
    bend = front - back
    vix = {"static": pd.Series(1.0, r.index), "slope": calm, "slope_or_out": calm.clip(lower=0), "bend": ((bend - bend.rolling(YEAR).mean()) / bend.rolling(YEAR).std()).clip(-2, 2),
           "trend30": _sum(pnl, 30), "trend60": _sum(pnl, 60), "trend120": _sum(pnl, 120), "reversal5": -_sum(pnl, 5)}
    for k, u in vix.items():
        out[f"f_vix_{k}"] = trade(u, w, vol, end, 0.03)
    # Oil and gas: the package is long near, short far. Each fund pair is half of the book.
    both: dict[str, list[pd.Series]] = {}
    for near, far in (("USO", "USL"), ("UNG", "UNL")):
        _, r = closes([near, far], end)
        w, pnl, vol = package(r, near)
        k = calendar(r.index)
        u = {"static": pd.Series(-1.0, r.index), "trend30": _sum(pnl, 30), "trend60": _sum(pnl, 60), "trend120": _sum(pnl, 120), "reversal5": -_sum(pnl, 5),
             "scarce60": _sum(r[near], 60)} | {f"roll{n}": pd.Series(np.where((k.no <= 8) | (k.left < n), -1.0, 0.0), r.index) for n in (5, 10)}
        for name, x in u.items():
            both.setdefault(name, []).append(trade(x, w, vol, end, 0.03, weekly=not name.startswith("roll")))
    for k, x in both.items():
        out[f"f_energy_{k}"] = pd.concat(x, axis=1).fillna(0.0).mean(axis=1) * 2**0.5
    # An index that picks its months by scarcity against one that always holds the front.
    _, r = closes(["USCI", "GSG"], end)
    w, pnl, vol = package(r, "USCI")
    out["f_usci_static"] = trade(pd.Series(1.0, r.index), w, vol, end, 0.02)
    # Treasuries: the belly against both wings, and a steepener, hedged by trailing regression.
    _, r = closes(["SHY", "IEF", "TLT"], end)
    y = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in ("^FVX", "^TNX", "^TYX")}).reindex(r.index).ffill(limit=3)
    hump = 2 * y["^TNX"] - y["^FVX"] - y["^TYX"]
    w, pnl, vol = package(r, "IEF")
    fly = {"yield": ((hump - hump.rolling(YEAR).mean()) / hump.rolling(YEAR).std()).clip(-2, 2), "trend60": _sum(pnl, 60)} | {f"reversal{n}": -_sum(pnl, n) for n in (10, 20, 40)}
    for k, u in fly.items():
        out[f"f_fly_{k}"] = trade(u, w, vol, end, 0.01)
    w, pnl, vol = package(r[["IEF", "TLT"]], "IEF")
    for k, u in {"trend60": _sum(pnl, 60), "reversal20": -_sum(pnl, 20)}.items():
        out[f"f_steep_{k}"] = trade(u, w, vol, end, 0.01)
    return pd.DataFrame(out).fillna(0.0)


# ------------------------------------------------------------------------------------------------ part 3: markets and settings
MARKETS = [c for c in CORE if c.cls in ("ENERGY", "GRAINS", "MEATS", "METALS", "RATES") and c.sym not in ("TN", "UB")] + [VX]
_C = 3.0                                                    # dollars of commission per contract and side, as for CME's commodities
_KNOWN = {c.pst: c for c in WORLD}
# Eleven of them have the contract terms, the exchange rate and the first good day of world.py; they count as softs, energy or grains here.
OTHERS = [replace(_KNOWN[pst], sym=sym, cls=cls) for sym, pst, cls in (
    ("BZ", "BRENT_W", "ENERGY"), ("GO", "GASOIL", "ENERGY"), ("CC", "COCOA", "SOFTS"), ("CCL", "COCOA_LDN", "SOFTS"), ("KC", "COFFEE", "SOFTS"), ("RC", "ROBUSTA", "SOFTS"),
    ("CT", "COTTON2", "SOFTS"), ("SB", "SUGAR11", "SOFTS"), ("SW", "SUGAR_WHITE", "SOFTS"), ("RS", "CANOLA", "GRAINS"), ("EBM", "MILLWHEAT", "GRAINS"))]
OTHERS += [Contract(sym, pst, exchange, cls, points * MONEY[money], tick, _C, name) for sym, pst, exchange, cls, points, money, tick, name in (
    ("MTF", "COAL", "ICE", "ENERGY", 1000, "USD", 0.05, "Coal, Rotterdam"), ("EH", "ETHANOL", "CBOT", "ENERGY", 29000, "USD", 0.001, "Ethanol"),
    ("OJ", "OJ", "ICE", "SOFTS", 150, "USD", 0.05, "Orange juice"), ("WI", "WHEAT_ICE", "ICE", "GRAINS", 100, "GBP", 0.05, "Feed wheat"),
    ("CB", "BUTTER", "CME", "MEATS", 200, "USD", 0.025, "Butter"), ("CSC", "CHEESE", "CME", "MEATS", 20000, "USD", 0.001, "Cheese"),
    ("DY", "WHEY", "CME", "MEATS", 440, "USD", 0.025, "Whey"), ("V2X", "V2X", "Eurex", "VOL", 100, "EUR", 0.05, "VSTOXX future"),
    ("HRC", "STEEL", "COMEX", "METALS", 20, "USD", 1.0, "Hot-rolled steel"))]
ONE_PAIR = {"ZT", "ZF", "ZN", "ZB", "GC", "PL", "PA", "OJ", "EH"}      # CARRY and FORWARD are the same contract
COARSE = {"ZQ", "SR3"}                                      # flat curves and prices that stand still are real there
NOTES = {"ZT", "ZF", "ZN", "ZB"}
CAPITAL, DAY = 10e6, 0.10 / 252**0.5
AVERAGE, CAP, MOVE_CAP = 10.0, 20.0, 8.0                     # as in the engine: usual and largest forecast, largest daily move in units of risk
SETTLED = 4                                                 # good quotes a pair needs before its first trade, and after a wild jump
NOISE_IN, NOISE_OUT = -0.25, -0.35                           # correlation of neighbouring changes: enter above, leave below
NOISE_LUCK = 0.12                                           # two standard errors of that number: only what is worse is counted as a cost
TRADE_COST, ROLL_COST, LEAVE = 0.03, 0.20, 1.5               # largest cost of one side and of a year's rolls, in years of risk; given up at 1.5 times


# ------------------------------------------------------------------------------------------------ part 3: quotes of two contracts of the same moment
def legs(m: pd.DataFrame, x: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """One quote a day of columns a and b: near and far price, s = near - far, and the two contract months. m = all rows, x = daily_rows(m)."""
    t = m.index
    q = m[(t.hour >= FRESH_HOUR) & (t.hour <= 22) & (t.dayofweek < 5) & m[a].notna() & m[b].notna()]
    q = pd.DataFrame({"a": q[a], "b": q[b], "ca": q[a + "_CONTRACT"], "cb": q[b + "_CONTRACT"]}).astype(float).set_axis(q.index.normalize())
    last = q.groupby(level=0).tail(1)
    q = q[(q[["ca", "cb"]] == last[["ca", "cb"]].reindex(q.index)).all(axis=1)]
    late = q.groupby(level=0).cumcount(ascending=False) < 4
    L = last.assign(s=(q["a"] - q["b"])[late].groupby(level=0).median())
    D = x[(x["src"] == "D") & x[a].notna() & x[b].notna()]
    D = pd.DataFrame({"a": D[a], "b": D[b], "ca": D[a + "_CONTRACT"], "cb": D[b + "_CONTRACT"], "s": D[a] - D[b]}).astype(float)
    L = L[(q.groupby(level=0).size() >= 3) | ~L.index.isin(D.index)]
    q = pd.concat([L, D[~D.index.isin(L.index)]]).sort_index()
    flip = (q["ca"] > q["cb"]).to_numpy()
    pick = lambda u, v: np.where(flip, q[v], q[u])                                   # noqa: E731
    return pd.DataFrame({"near": pick("a", "b"), "far": pick("b", "a"), "s": np.where(flip, -q["s"], q["s"]), "cn": pick("ca", "cb"), "cf": pick("cb", "ca")}, index=q.index)


def check(q: pd.DataFrame, tick: float, usual: pd.Series, coarse: bool = False) -> pd.DataFrame:
    """Which quotes are good? q: rows of all pairs of a market with the columns of legs(), file and slot; usual = typical daily move of the price.
    Adds pid (number of the pair), good, d (change since the pair's last good quote), calm (good quotes in a row without a wild jump),
    s5 (mean of the last five good quotes), end (change up to a last quote that is not good) and the pair's own past risk (h2, hn)."""
    q = q.rename_axis("day").reset_index().sort_values(["file", "cn", "cf", "day"], kind="stable").reset_index(drop=True)
    q["pid"] = q.groupby(["file", "cn", "cf"], sort=False).ngroup()
    g, live, step = q.groupby("pid"), True, {}
    for k in ("near", "far"):
        step[k] = g[k].diff()
        moved = step[k].ne(0) & step[k].notna()
        block = (moved | step[k].isna()).cumsum()
        still = q.groupby(block).cumcount() + 1                                      # closes in a row at this price
        live = live & (moved.groupby(q["pid"]).cumsum() > 0) & (still < (10 if coarse else 3))
    limit = np.maximum(2 * tick, 0.5 * usual.reindex(q["day"]).to_numpy(float))
    limit = np.where(np.isnan(limit), 2 * tick, limit)
    alone = (step["near"].eq(0) & (step["far"].abs() > limit)) | (step["far"].eq(0) & (step["near"].abs() > limit))      # one leg asleep
    copy = q["near"].eq(q["far"]) & g["near"].shift().eq(g["far"].shift())
    q["good"] = live & ~alone & (coarse | ~copy)
    before = q["s"].where(q["good"]).groupby(q["pid"]).ffill().groupby(q["pid"]).shift()
    q["d"], q["end"] = (q["s"] - before).where(q["good"]), (q["s"] - before).where(~q["good"])
    big = q.sort_values("day", kind="stable").groupby("slot")["d"].transform(lambda d: d.abs().rolling(250, min_periods=20).quantile(0.75).shift().ffill())
    wild = np.maximum(MOVE_CAP * 0.87 * big, 3 * tick).reindex(q.index)              # three quarters of normal changes are below 1.15 daily risks
    jump = q["d"].abs() > wild
    q["calm"] = q["good"].groupby([q["pid"], jump.groupby(q["pid"]).cumsum()]).cumsum()
    tame = q["d"].abs().clip(upper=wild.fillna(np.inf))
    q["h2"] = (tame**2).fillna(0).groupby(q["pid"]).cumsum().groupby(q["pid"]).shift().fillna(0)
    q["hn"] = q["d"].notna().groupby(q["pid"]).cumsum().groupby(q["pid"]).shift().fillna(0)
    q["s5"] = q["s"].where(q["good"]).groupby(q["pid"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    return q


def days_left(day: pd.DatetimeIndex, contract: pd.Series) -> np.ndarray:
    """Days to the first day of the contract's month."""
    first = pd.to_datetime((contract // 100).astype(int).astype(str).to_numpy(), format="%Y%m")
    return (first - day).days.to_numpy()


def price_of(c: Contract, end: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Price, daily change and "quoted today" of a market that is not in the lab's panel, made as in the panel."""
    x = pd.concat([pd.DataFrame(columns=["PRICE", "chg"], dtype=float)] + [stitch(x)[lambda u: u.index > since] for _, since, _, x in _files(c, end)])
    x = x[x.index.isin(days)].reindex(days)
    return pd.DataFrame({"price": x["PRICE"].ffill(), "chg": x["chg"].fillna(0.0), "ok": x["PRICE"].notna().astype(float)})


def market(c: Contract, end: str, days: pd.DatetimeIndex, late: int = 0) -> list[pd.DataFrame]:
    """The checked spreads of one market on the calendar `days`. late=1 is the placebo: the far leg is yesterday's."""
    parts, prices = [], []
    for k, since, m, x in _files(c, end):
        prices.append(x["PRICE"].diff().where(x["PRICE_CONTRACT"].eq(x["PRICE_CONTRACT"].shift())).loc[since:])
        two = [("PRICE", "FORWARD")] if c.sym in ONE_PAIR else [("CARRY", "PRICE"), ("PRICE", "FORWARD")]
        for slot, (a, b) in enumerate(two):
            q = legs(m, x, a, b)
            parts.append(q[(q.index > since) & q.index.isin(days) & (q["cn"] != q["cf"])].assign(file=k, slot=slot))
    if not parts:
        return []
    q = pd.concat(parts)
    one = q[q["slot"] == 0]
    same = q["slot"].eq(1).to_numpy() & pd.MultiIndex.from_arrays([q.index, q["cn"], q["cf"]]).isin(pd.MultiIndex.from_arrays([one.index, one["cn"], one["cf"]]))
    q = q[~same]
    left = days_left(q.index, q["cn"])
    if c.cls in ("GRAINS", "METALS", "SOFTS") or c.sym in NOTES | {"LE"}:
        q = q[(left > 0) & ((left <= 40) | (c.sym not in NOTES))]
    if late:
        q = q.sort_index(kind="stable")
        q["far"] = q.groupby(["file", "cn", "cf"])["far"].shift(late)
        q = q[q["far"].notna()].assign(s=lambda u: u["near"] - u["far"])
    step = pd.concat(prices).abs()
    usual = step.where(step > 0).dropna().rolling(250, min_periods=20).median().shift()
    usual = usual[~usual.index.duplicated(keep="last")].reindex(days, method="ffill")
    q = check(q, c.tick, usual, c.sym in COARSE)
    return [z.set_index("day").reindex(days) for _, z in q.groupby("slot")]


# ------------------------------------------------------------------------------------------------ part 3: the book, all spreads as days x columns tables
def volatility(d: np.ndarray, new: np.ndarray, h2: np.ndarray, hn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily risk as in the engine (0.7 fast + 0.3 slow), and every change in units of the risk known before it. A new pair starts with its own
    past, as far as it was quoted, mixed with ten days of the old pair's risk."""
    sig, z = np.full(len(d), np.nan), np.full(len(d), np.nan)
    fast, slow, s, n = 0.0, 0.0, np.nan, 0
    for t, c in enumerate(d.tolist()):
        if new[t] and n >= 40 and hn[t] > 0:
            k = min(hn[t], 30.0)
            fast = (10 * fast + k * h2[t] / hn[t]) / (10 + k)
            s = 0.7 * fast**0.5 + 0.3 * slow**0.5
        if c == c:
            if s > 0:
                c = min(max(c, -MOVE_CAP * s), MOVE_CAP * s)
                z[t] = c / s
            n += 1
            fast += max(2 / 33, 1 / n) * (c * c - fast)
            slow += max(2 / 2521, 1 / n) * (c * c - slow)
            if n >= 40:
                s = 0.7 * fast**0.5 + 0.3 * slow**0.5
        sig[t] = s
    return sig, z


def _ffill(x: np.ndarray) -> np.ndarray:
    return pd.DataFrame(x).ffill().to_numpy()


def _ewm(x: np.ndarray, span: float, least: int = 20) -> np.ndarray:
    return pd.DataFrame(x).ewm(span=span, min_periods=least, ignore_na=True).mean().to_numpy()


def _tradable(b: SimpleNamespace) -> SimpleNamespace:
    """Adds sig, z, cz (sum of z), noise, side (dollars for one side of one spread) and live."""
    T, N = b.d.shape
    b.sig, b.z = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for j in range(N):
        b.sig[:, j], b.z[:, j] = volatility(b.d[:, j], b.new[:, j], b.h2[:, j], b.hn[:, j])
    b.cz = np.where(np.isfinite(b.sig), np.nancumsum(b.z, axis=0), np.nan)
    tame = np.clip(b.z, -5, 5)
    before = np.vstack([np.full(N, np.nan), _ffill(np.where(b.new[1:] | np.isfinite(tame[:-1]), tame[:-1], np.nan))])
    b.noise = _ffill(_ewm(np.where(b.new, np.nan, tame * before), 250, 60) / _ewm(tame**2, 250, 60))
    dear = era(b.days)[:, None]
    bounce = np.nan_to_num(b.sig * np.sqrt(np.clip(-b.noise - NOISE_LUCK, 0, None)))
    b.side = 2 * b.fee * dear + np.maximum(dear * b.hs * np.where(b.gap >= 9, 2.0, 1.0), bounce) * b.mult + b.extra
    risk = b.sig * np.sqrt(np.clip(1 + 2 * np.nan_to_num(b.noise), 0.25, 1.0)) * b.mult * 252**0.5
    quotes = np.isfinite(b.d)
    count = lambda x, w: pd.DataFrame(x.astype(float)).rolling(w, min_periods=1).sum().to_numpy()      # noqa: E731
    enough = (np.cumsum(quotes, axis=0) >= 252) & (count(quotes, 252) >= 63) & (count(quotes, 6) >= 1)

    def gate(saved: np.ndarray) -> np.ndarray:
        """A change of the pair asks for two trades, less those that a kept position saves."""
        with np.errstate(divide="ignore", invalid="ignore"):
            load = np.maximum(b.side / (TRADE_COST * risk), count(2.0 * b.new - saved, 252) * b.side / (ROLL_COST * risk))
        live, on = np.zeros((T, N), bool), np.zeros(N, bool)
        for t in range(T):
            on = enough[t] & (load[t] <= np.where(on, LEAVE, 1.0)) & (np.nan_to_num(b.noise[t], nan=-1) >= np.where(on, NOISE_OUT, NOISE_IN))
            live[t] = on
        return live

    def saved(both: np.ndarray) -> np.ndarray:
        x = np.zeros((T, N))
        for j in np.flatnonzero(b.partner >= 0):
            k = b.partner[j]
            use = b.kept[1:, j] & both[:-1, j] & both[:-1, k]
            x[1:, j] += use
            x[1:, k] += use
        return x
    b.live = gate(saved(gate(saved(np.ones((T, N), bool)))))                          # a position is kept only where both places are traded
    return b


@lru_cache(maxsize=2)
def _book(end: str, late: int, world: bool, junk) -> SimpleNamespace:
    p = lab.prices(end)
    days = p["price"].index
    if world:
        own = {c.sym: price_of(c, end, days) for c in OTHERS}
        p = {k: pd.concat([p[k], pd.DataFrame({s: x[k] for s, x in own.items()})], axis=1) for k in ("price", "chg", "ok")}
    got = [(c, i + 1, z) for c in MARKETS + (OTHERS if world else []) for i, z in enumerate(market(c, end, days, late)) if z["good"].eq(True).sum() >= 252]
    col = lambda k: np.column_stack([z[k].to_numpy(float) for _, _, z in got])       # noqa: E731
    b = SimpleNamespace(days=days, cols=[f"{c.sym}{i}" for c, i, _ in got], sym=[c.sym for c, _, _ in got], grp=[c.cls for c, _, _ in got], slot=np.array([i for _, i, _ in got]),
                        mult=np.array([float(c.mult) for c, _, _ in got]), fee=np.array([c.fee for c, _, _ in got]), hs=np.array([half_spread(c) for c, _, _ in got]), extra=0.0,
                        **{k: col(k) for k in ("near", "far", "s", "s5", "cn", "cf", "d", "h2", "hn")})
    b.good, b.calm, b.pid = col("good") == 1, np.nan_to_num(col("calm")), _ffill(col("pid"))
    b.new = np.vstack([np.zeros(len(got), bool), (b.pid[1:] != b.pid[:-1]) & np.isfinite(b.pid[:-1])])
    b.ok = b.good & (b.calm >= SETTLED)
    # When the names change, the second pair of a market usually becomes its first: such a position is kept, not closed and opened again.
    b.partner = np.array([b.cols.index(f"{c.sym}2") if i == 1 and f"{c.sym}2" in b.cols else -1 for c, i, _ in got])
    b.kept = np.zeros(b.new.shape, bool)
    b.kept[1:] = b.new[1:] & (b.partner >= 0) & (b.pid[1:] == b.pid[:-1][:, b.partner])
    gone = np.vstack([b.new[1:], np.zeros(len(got), bool)])                          # the pair's last day: its last quote is booked, good or not
    for j in np.flatnonzero(b.partner >= 0):
        gone[:-1, b.partner[j]] &= ~b.kept[1:, j]
    b.chg = np.nan_to_num(np.where(gone & ~b.good, col("end"), b.d))
    b.near_month, b.far_month = _ffill(month(b.cn)), _ffill(month(b.cf))             
    b.gap = b.far_month - b.near_month
    now = (days.year * 12 + days.month - 1).to_numpy()[:, None]
    b.to_expiry = (b.near_month - now) * 30.4 - (days.day.to_numpy()[:, None] - 1)   # days to the first day of the near month, about
    # The price of the market itself (the contract called PRICE) as the engine sees it.
    b.move = p["chg"][b.sym].to_numpy()
    b.price = p["price"][b.sym].to_numpy()
    b.bills = p["price"]["_IRX"].ffill().to_numpy()[:, None] / 100
    quoted = np.where(p["ok"][b.sym].to_numpy() == 1, b.move, np.nan)
    risk = _ewm(quoted**2, 64) ** 0.5
    b.move_sig = _ffill(risk)
    b.pz = np.clip(quoted / np.vstack([np.full(len(got), np.nan), b.move_sig[:-1]]), -MOVE_CAP, MOVE_CAP)
    b.old_price_cost = np.array([c.fee for c, _, _ in got]) + b.hs * b.mult
    return _tradable(b)


def book(end: str = DEV_END, late: int = 0, world: bool = False) -> SimpleNamespace:
    lab.guard(end)
    return _book(end, late, world, lab._junk_after)


def hedged(b: SimpleNamespace, span: float = 250) -> SimpleNamespace:
    """The same spreads without their price risk: for each long spread, sell as many contracts of the market itself as its past moves ask for."""
    h = SimpleNamespace(**vars(b))
    total = np.nancumsum(b.move, axis=0)
    seen = _ffill(np.where(b.good, total, np.nan))
    step = np.where(np.isfinite(b.d), total - np.vstack([np.full(b.d.shape[1], np.nan), seen[:-1]]), np.nan)      # move of the price between the same two quotes
    x = np.clip(step / np.vstack([np.full(b.d.shape[1], np.nan), b.move_sig[:-1]]), -5, 5)
    y = np.clip(b.z, -5, 5)
    both = np.isfinite(x * y)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = _ewm(np.where(both, x * y, np.nan), span, 60) / _ewm(np.where(both, x * x, np.nan), span, 60)
    ratio = _ffill(beta * b.sig / b.move_sig)                                        # contracts of the market per spread
    ratio = np.vstack([np.full(b.d.shape[1], np.nan), ratio[:-1]])                   # known at the last quote
    h.d = b.d - ratio * step
    h.chg = np.nan_to_num(h.d)
    h.extra = np.nan_to_num(np.abs(ratio)) * b.old_price_cost * era(b.days)[:, None]
    h.h2 = np.zeros_like(b.h2)
    h.hn = np.zeros_like(b.hn)
    return _tradable(h)


# ------------------------------------------------------------------------------------------------ part 3: the simulator, the engine's rules, for spreads
def shares(on: np.ndarray, grp: list[str]) -> np.ndarray:
    """Risk of a column with a usual forecast: groups count by the square root of their size, columns of a group equally (as in the engine)."""
    names = np.array(grp)
    n = np.zeros(on.shape)
    total = np.zeros(len(on))
    for g in np.unique(names):
        k = on[:, names == g].sum(1)
        n[:, names == g] = k[:, None]
        total += np.sqrt(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(on, 1 / np.sqrt(n) / total[:, None], 0.0)


def simulate(f: np.ndarray, b: SimpleNamespace, lag: int = 1, cost: float = 1.0, buffer: float = 0.1, start: str = START, detail: bool = False) -> pd.DataFrame:
    """Daily net, gross and cost of a table of forecasts (-20 to 20, 10 = usual; 0 = out; missing = no opinion). Decided at the close of day t, traded at the close of
    day t + lag, and only if the same pair is still quoted then. Same scaling, no-trade zone and shares as in the engine. The dials of lab.stressed() work."""
    lag, cost = lag + lab._stress["delay"], cost * lab._stress["cost"]
    lab._note(pd.DataFrame(f, b.days, b.cols))
    T, N = f.shape
    on = b.live & np.isfinite(f)
    size = shares(on, b.grp) * CAPITAL * DAY / (b.mult * np.where(b.sig > 0, b.sig, np.inf))
    unit = size * np.clip(np.nan_to_num(f), -CAP, CAP) / AVERAGE
    k = 1 + lag
    same = np.zeros((T, N), bool)
    same[k:] = b.pid[k:] == b.pid[:-k]
    u = np.zeros((T, N))
    u[k:] = unit[:-k]
    paper = pd.Series((u * same * b.mult * b.chg).sum(1) / CAPITAL).where((u != 0).any(1))
    scale = np.minimum(8.0, DAY / (paper**2).dropna().ewm(halflife=126, min_periods=60).mean() ** 0.5).reindex(range(T)).ffill().fillna(0.0).to_numpy()
    want, slack = unit * scale[:, None], buffer * size * scale[:, None]
    held, out, pnl = np.zeros(N), np.zeros((T, 2)), np.zeros((T, N)) if detail else None
    side, value = b.side * cost, b.chg * b.mult
    first = max(lag, int(np.searchsorted(b.days, pd.Timestamp(start))))
    for t in range(first, T):
        paid = 0.0
        if b.new[t].any():                                                          # the old pair was closed at its last quote, or has moved to the first place
            old, held = held, np.where(b.new[t], 0.0, held)
            to = np.flatnonzero(b.kept[t])
            held[b.partner[to]] = 0.0
            held[to] = old[b.partner[to]]
            shut = np.where(b.new[t], old, 0.0)
            shut[b.partner[to]] = 0.0
            paid = np.nan_to_num(np.abs(shut) * side[t])
        gain = held * value[t]
        s = t - lag
        may = b.ok[t] & (b.pid[t] == b.pid[s])
        now = np.where(may, np.clip(held, want[s] - slack[s], want[s] + slack[s]), held)
        paid = paid + np.where(may, np.abs(now - held) * side[t], 0.0)
        held = now
        out[t] = gain.sum(), paid.sum()
        if detail:
            pnl[t] = gain - paid
    r = pd.DataFrame({"net": (out[:, 0] - out[:, 1]) / CAPITAL, "gross": out[:, 0] / CAPITAL, "cost": out[:, 1] / CAPITAL}, index=b.days).iloc[first:]
    return (r, pd.DataFrame(pnl / CAPITAL, index=b.days, columns=b.cols).iloc[first:]) if detail else r


def factor(f: np.ndarray, b: SimpleNamespace) -> np.ndarray:
    """What makes the average size of a raw number 10, over all spreads and days so far."""
    use = np.where(b.live & np.isfinite(f), np.abs(f), np.nan)
    n, total = np.cumsum(np.isfinite(use).sum(1)), np.cumsum(np.nansum(use, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((n >= 500) & (total > 0), AVERAGE * n / total, np.nan)


def scaled(f: np.ndarray, b: SimpleNamespace) -> np.ndarray:
    """Raw numbers -> forecasts of average size 10, cut at 20 (as in the engine)."""
    return np.clip(f * factor(f, b)[:, None], -CAP, CAP)


# The contract that the S&P GSCI holds at the start of January ... December. It rolls into the next one from the 5th to the 9th business day.
# Written down from memory of the index manual: an assumption, the same for all years.
LETTERS = "FGHJKMNQUVXZ"
_GRAIN, _CATTLE = "HHKKNNUUZZZH", "GJJMMQQVVZZG"
GSCI = {**dict.fromkeys(["CL", "NG", "RB", "HO"], "GHJKMNQUVXZF"), **dict.fromkeys(["ZC", "ZW", "KE", "SI"], _GRAIN), "ZS": "HHKKNNXXXXFF", "LE": _CATTLE, "HE": "GJJMMNQVVZZG",
        "GF": "HHJKQQQUVXFF", "GC": "GJJMMQQZZZZG"}


def index_contract(sym: str, year: np.ndarray, month: np.ndarray) -> np.ndarray:
    """Months since year 0 of the contract held at the start of that month."""
    m = np.array([LETTERS.index(x) for x in GSCI[sym]])[month - 1]
    return (year + (m < month - 1)) * 12 + m


def _index_roll(b: SimpleNamespace, front: bool) -> np.ndarray:
    k, f = calendar(b.days), np.full(b.d.shape, np.nan)
    for j, sym in enumerate(b.sym):
        if sym not in GSCI:
            continue
        ahead = front & (k.left <= 5)                                                # the last six weekdays of a month belong to the next month's roll
        m = k.month - 1 + ahead
        year, month = k.year + m // 12, m % 12 + 1
        mine = index_contract(sym, year, month)
        rolls = index_contract(sym, year + month // 12, month % 12 + 1) != mine
        when = (ahead | (k.no <= 9)) if front else (k.no >= 10) & (k.no <= 17)
        f[:, j] = np.where(when & rolls & (b.near_month[:, j] == mine), -10.0 if front else 10.0, 0.0)
    return f


# ------------------------------------------------------------------------------------------------ part 3: the ideas
def _lagsum(x: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(np.nan_to_num(x)).rolling(n).sum().to_numpy() / n**0.5


def ewmac(c: np.ndarray, fast: int) -> np.ndarray:
    c = _ffill(c)
    return _ewm(c, fast, 4 * fast) - _ewm(c, 4 * fast, 4 * fast)


def only(f: np.ndarray, b: SimpleNamespace, keep) -> np.ndarray:
    """No opinion outside of the columns named by a function of (market, group, slot)."""
    return np.where([keep(s, g, i) for s, g, i in zip(b.sym, b.grp, b.slot)], f, np.nan)


def goods(s, g, i) -> bool:
    return g in ("ENERGY", "GRAINS", "MEATS", "METALS")


def level(b) -> np.ndarray:
    return _ffill(b.s5) / (b.sig * 252**0.5)


def against_group(x: np.ndarray, b, least: int = 3) -> np.ndarray:
    out, names, x = np.full(x.shape, np.nan), np.array(b.grp), np.where(b.live, x, np.nan)
    for g in np.unique(names):
        q = x[:, names == g]
        n = np.isfinite(q).sum(1, keepdims=True)
        out[:, names == g] = np.where(n >= least, q - np.nansum(q, axis=1, keepdims=True) / np.maximum(n, 1), np.nan)
    return out


def usual_shape(b, years: int = 10, least: int = 3, width: int = 7) -> np.ndarray:
    """Average of spread / price at this time of the year (a week around it) in earlier years, for the same two calendar months."""
    q = np.where(b.good, b.s / np.abs(b.price), np.nan)
    kind = b.near_month % 12 * 12 + b.far_month % 12
    total, n = np.zeros(q.shape), np.zeros(q.shape)
    for k in range(1, years + 1):
        a = np.searchsorted(b.days, b.days - pd.DateOffset(years=k) - pd.Timedelta(days=width))
        z = np.searchsorted(b.days, b.days - pd.DateOffset(years=k) + pd.Timedelta(days=width), side="right")
        part, m = np.zeros(q.shape), np.zeros(q.shape)
        for o in range(int((z - a).max())):
            i = np.minimum(a + o, len(q) - 1)
            use = ((a + o) < z)[:, None] & (kind[i] == kind) & np.isfinite(q[i])
            part += np.where(use, q[i], 0.0)
            m += use
        total += np.where(m > 0, part / np.maximum(m, 1), 0.0)
        n += m > 0
    return np.where(n >= least, total / np.maximum(n, 1), np.nan)


def carry_season(b, **settings) -> np.ndarray:
    return (_ffill(b.s5) - usual_shape(b, **settings) * np.abs(b.price)) / (b.sig * 252**0.5)


def roll_down(b) -> np.ndarray:
    f = np.full(b.d.shape, np.nan)
    for j, (sym, i) in enumerate(zip(b.sym, b.slot)):
        if i == 2 and sym in ("SR3", "ZQ", "VX") and f"{sym}1" in b.cols:
            a = b.cols.index(f"{sym}1")
            fits = (b.far_month[:, a] == b.near_month[:, j]) & (b.gap[:, a] == b.gap[:, j])
            f[:, j] = np.where(fits, (_ffill(b.s5)[:, a] - _ffill(b.s5)[:, j]) / (b.sig[:, j] * 252**0.5), np.nan)
    return f


def rank_goods(x: np.ndarray, b) -> np.ndarray:
    x = pd.DataFrame(np.where(b.live, only(x, b, goods), np.nan))
    n = x.notna().sum(axis=1)
    return ((x.rank(axis=1).sub((n + 1) / 2, axis=0)).div(n, axis=0) * 40).where(n >= 6).to_numpy()


def price_trend(b, fast: int = 32) -> np.ndarray:
    return ewmac(np.nancumsum(b.pz, axis=0), fast)


def _beta(y: np.ndarray, x: np.ndarray, span: float = 250) -> np.ndarray:
    both = np.isfinite(x * y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _ewm(np.where(both, x * y, np.nan), span, 60) / _ewm(np.where(both, x * x, np.nan), span, 60)


def residual_momentum(b, n: int = 60) -> np.ndarray:
    beta = np.vstack([np.full(b.z.shape[1], np.nan), _ffill(_beta(b.z, b.pz))[:-1]])
    return _lagsum(b.z - beta * np.nan_to_num(b.pz), n)


def fly_reversal(b, n: int = 60) -> np.ndarray:
    f = np.full(b.d.shape, np.nan)
    for sym in dict.fromkeys(b.sym):
        if not {f"{sym}1", f"{sym}2"} <= set(b.cols):
            continue
        i, j = b.cols.index(f"{sym}1"), b.cols.index(f"{sym}2")
        beta = _ffill(_beta(b.z[:, [i]], b.z[:, [j]]))[:, 0]
        y = pd.Series(np.cumsum(np.nan_to_num(b.z[:, i]) - np.r_[0, np.nan_to_num(beta[:-1])] * np.nan_to_num(b.z[:, j])))
        score = ((y - y.rolling(n).mean()) / y.rolling(n).std().clip(lower=0.5)).to_numpy()
        both = b.live[:, i] & b.live[:, j]
        f[:, i], f[:, j] = np.where(both, -score, np.nan), np.where(both, beta * score, np.nan)
    return f


def season_month(b, least: int = 5) -> np.ndarray:
    ahead = np.busday_offset(b.days.to_numpy("datetime64[D]"), 2, roll="forward").astype("datetime64[M]").astype(int)      # the month in which the trade will earn
    mine = b.days.to_numpy("datetime64[M]").astype(int)
    table = pd.DataFrame(b.z).groupby(mine)
    m = (table.sum() / np.sqrt(table.count())).where(table.count() >= 5)                                                  # one number a month, about normal
    m = m.reindex(range(mine.min(), ahead.max() + 1))
    total, n = np.zeros(m.shape), np.zeros(m.shape)
    for k in range(12, len(m), 12):
        old = m.shift(k).to_numpy()
        total += np.nan_to_num(old)
        n += np.isfinite(old)
    return np.where(n >= least, total / np.sqrt(np.maximum(n, 1)), np.nan)[ahead - mine.min()]


def season_window(b, days: int = 15, least: int = 5) -> np.ndarray:
    c, k = np.vstack([np.zeros(b.z.shape[1]), np.nancumsum(b.z, axis=0)]), np.vstack([np.zeros(b.z.shape[1]), np.cumsum(np.isfinite(b.z), axis=0)])
    total, n = np.zeros(b.z.shape), np.zeros(b.z.shape)
    for y in range(1, b.days[-1].year - b.days[0].year + 1):
        then = b.days - pd.DateOffset(years=y)
        a, z = np.searchsorted(b.days, then, side="right"), np.searchsorted(b.days, then + pd.Timedelta(days=days), side="right")
        m = k[z] - k[a]
        total += np.where(m >= 5, (c[z] - c[a]) / np.sqrt(np.maximum(m, 1)), 0.0)
        n += m >= 5
    return np.where(n >= least, total / np.sqrt(np.maximum(n, 1)), np.nan)


def hold_between(high: np.ndarray, into: float, out: float) -> np.ndarray:
    """1 from the day a number reaches `into` until it falls below `out`."""
    state = np.where(high >= into, 1.0, np.where(high < out, 0.0, np.nan))
    return np.where(np.isfinite(high), np.nan_to_num(_ffill(state)), 0.0)


def contango(b) -> np.ndarray:
    return -_ffill(b.s5) / b.gap                                                    # what the later month costs more, per month


def full_carry(b, storage: float = 5.0) -> np.ndarray:
    ratio = contango(b) / (storage + (b.bills + 0.02) * b.price / 12)                # cents a bushel and month
    return only(np.where(b.gap <= 4, 10 * hold_between(ratio, 0.8, 0.6), 0.0), b, lambda s, g, i: s in ("ZC", "ZW", "KE", "ZS"))


def contango_floor(b, years: int = 5) -> np.ndarray:
    share = pd.DataFrame(contango(b) / np.abs(b.price)).where(b.good).rolling(252 * years, min_periods=252).rank(pct=True).ffill(limit=5).to_numpy()
    return only(np.where(b.gap <= 4, 10 * hold_between(share, 0.9, 0.6), 0.0), b, lambda s, g, i: g in ("ENERGY", "GRAINS"))


def group_trend(b, fast: int = 32) -> np.ndarray:
    x, names = np.where(b.live, ewmac(b.cz, fast), np.nan), np.array(b.grp)
    out = np.full(x.shape, np.nan)
    for g in np.unique(names):
        q = x[:, names == g]
        n = np.isfinite(q).sum(1, keepdims=True) - np.isfinite(q)
        out[:, names == g] = np.where(n >= 2, (np.nansum(q, axis=1, keepdims=True) - np.nan_to_num(q)) / np.maximum(n, 1), np.nan)
    return out


def insurance_season(b) -> np.ndarray:
    m = b.days.month.to_numpy()[:, None]
    winter, summer = np.isin(m, [11, 12, 1, 2]), np.isin(m, [6, 7, 8])
    cold = np.array([s in ("NG", "HO") for s in b.sym])
    crop = np.array([c in ("ZC2", "ZS2", "ZW2") for c in b.cols])
    return np.where(cold | crop, np.where((cold & winter) | (crop & summer), -10.0, 0.0), np.nan)


def treasury_roll(b) -> np.ndarray:
    k = calendar(b.days)
    when = np.isin(k.month, [2, 5, 8, 11]) & (k.left >= 3) & (k.left <= 12)
    return only(np.where(when[:, None], -10.0, 0.0) * np.ones(b.d.shape), b, lambda s, g, i: s in ("ZT", "ZF", "ZN", "ZB"))


def breakout(b, n: int = 120) -> np.ndarray:
    c = pd.DataFrame(_ffill(b.cz))
    hi, lo = c.rolling(n).max(), c.rolling(n).min()
    return ((c - (hi + lo) / 2) / (hi - lo).clip(lower=1.0)).ewm(span=20).mean().to_numpy()


def _table(features: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([np.nan_to_num(np.clip(f / AVERAGE, -2, 2)) for f in features.values()], axis=2)


def weights(X: np.ndarray, b, ahead: int, least: int = 5, strength: float = 1.0) -> dict[int, np.ndarray]:
    """{year: one set of weights for all spreads}, fitted on the years before: the features against the change of the next days that a trade made then would have earned."""
    y = pd.DataFrame(np.nan_to_num(b.z)).rolling(ahead).sum().shift(-(ahead + 1)).to_numpy() / ahead**0.5      # decided at t, traded at t + 1, so it earns from t + 2 on
    use, year, out = b.live & np.isfinite(y), b.days.year.to_numpy(), {}
    began, last, n, S, r = year[np.argmax(b.live.sum(1) >= 10)], 0, 0, 0.0, 0.0
    for y0 in range(began + least, year[-1] + 1):
        new = slice(last, max(np.argmax(year == y0) - ahead - 1, last))               # the days that this January knows and the last one did not
        A, z = X[new][use[new]], np.clip(y[new][use[new]], -5, 5)
        last, n, S, r = new.stop, n + len(A), S + A.T @ A, r + A.T @ z
        out[y0] = np.linalg.solve(S / n + strength * np.eye(X.shape[2]), r / n)
    return out


def ridge(features: dict[str, np.ndarray], b, ahead: int = 10) -> np.ndarray:
    """Expected change of the next days, in risks of that many days; new weights every January."""
    X, out, year = _table(features), np.full(b.z.shape, np.nan), b.days.year.to_numpy()
    for y0, w in weights(X, b, ahead).items():
        out[year == y0] = X[year == y0] @ w
    return out


FEATURES = ["carry", "xs_carry", "carry_season", "spread_trend_16", "spread_trend_64", "curve_mom_21", "curve_mom_252", "outright_trend", "confirmed_trend", "residual_mom_60",
            "reversal_5", "reversal_10", "season_month", "season_window", "skew_250", "jump_follow", "group_curve_trend", "breakout_120"]
GROUPS = {"carry": ["carry", "xs_carry", "carry_season", "roll_down"],
          "trend": ["spread_trend_16", "spread_trend_64", "curve_mom_21", "curve_mom_252", "basis_mom_xs", "outright_trend", "confirmed_trend", "residual_mom_60", "group_curve_trend",
                    "expiry_momentum", "breakout_120", "jump_follow"],
          "reversal": ["reversal_5", "reversal_10", "fly_reversal_60"],
          "season": ["season_month", "season_window"],
          "scarcity": ["full_carry_grains", "contango_floor"],
          "flows": ["index_roll_front", "index_roll_after", "treasury_roll"],
          "risk": ["curve_bab", "skew_250", "insurance_season", "vix_curve"],
          "model": ["ridge_model"]}
SECOND = {"momentum": ["once_mom_252", "once_residual_60"], "season": ["once_season"], "skew": ["once_skew"], "short": ["once_short_near"], "model": ["once_ridge"]}
WIDE = 0.5                                                  # no-trade zone of the second list, as a share of a usual position


def forecasts(b: SimpleNamespace) -> dict[str, np.ndarray]:
    """The first list: forecasts for the plain spreads."""
    x, slow, price = level(b), ewmac(b.cz, 64), price_trend(b)
    raw = {"carry": x, "xs_carry": against_group(x, b), "carry_season": carry_season(b), "roll_down": roll_down(b), "spread_trend_16": ewmac(b.cz, 16), "spread_trend_64": slow,
           "curve_mom_21": _lagsum(b.z, 21), "curve_mom_252": _lagsum(b.z, 252), "outright_trend": price, "confirmed_trend": np.where(slow * price > 0, slow, 0.0),
           "residual_mom_60": residual_momentum(b), "reversal_5": -_lagsum(b.z, 5), "reversal_10": -_lagsum(b.z, 10), "fly_reversal_60": fly_reversal(b), "season_month": season_month(b),
           "season_window": season_window(b), "skew_250": -pd.DataFrame(b.z).rolling(500, min_periods=100).skew().ffill(limit=5).to_numpy(),
           "jump_follow": _lagsum(np.where(np.abs(b.z) > 3, b.z, 0.0), 10), "group_curve_trend": group_trend(b), "expiry_momentum": np.where(b.to_expiry <= 45, _lagsum(b.z, 10), 0.0),
           "breakout_120": breakout(b)}
    f = {k: scaled(v, b) for k, v in raw.items()}
    f |= {"basis_mom_xs": rank_goods(_lagsum(b.z, 252), b), "full_carry_grains": full_carry(b), "contango_floor": contango_floor(b), "index_roll_front": _index_roll(b, True),
          "index_roll_after": _index_roll(b, False), "insurance_season": insurance_season(b), "treasury_roll": treasury_roll(b)}
    parts = np.stack([f[k] for k in ("carry", "spread_trend_64", "season_month", "reversal_10", "outright_trend")])
    seen = np.isfinite(parts)
    f["combo"] = scaled(np.where(seen.sum(0) >= 3, np.nansum(parts, axis=0) / np.maximum(seen.sum(0), 1), np.nan), b)
    f["ridge_model"] = scaled(ridge({k: f[k] for k in FEATURES}, b), b)
    return f


def once(f: np.ndarray, b: SimpleNamespace, every: int = 60) -> np.ndarray:
    """Asks a forecast only on the first good day of a pair, and again after `every` sessions. A kept pair keeps its forecast."""
    out, value, age = np.full(f.shape, np.nan), np.full(f.shape[1], np.nan), np.zeros(f.shape[1], int)
    ask = b.ok & b.live & np.isfinite(f)
    for t in range(len(f)):
        if b.new[t].any():
            to = np.flatnonzero(b.kept[t])
            moved, moved_age = value[b.partner[to]].copy(), age[b.partner[to]].copy()
            value, age = np.where(b.new[t], np.nan, value), np.where(b.new[t], 0, age)
            value[b.partner[to]] = np.nan
            value[to], age[to] = moved, moved_age
        age = age + 1
        now = ask[t] & (np.isnan(value) | (age > every))
        value, age = np.where(now, f[t], value), np.where(now, 0, age)
        out[t] = value
    return out


def follow_front(b, n: int = 10) -> np.ndarray:
    x, f = _lagsum(b.z, n), np.full(b.z.shape, np.nan)
    for j in np.flatnonzero(b.partner >= 0):
        f[:, b.partner[j]] = np.where(b.live[:, j], x[:, j] - x[:, b.partner[j]], np.nan)
    return f


def limits(b: SimpleNamespace, trade: float, roll: float) -> SimpleNamespace:
    """The same book with other limits on costs."""
    global TRADE_COST, ROLL_COST
    old, TRADE_COST, ROLL_COST = (TRADE_COST, ROLL_COST), trade, roll
    try:
        return _tradable(SimpleNamespace(**vars(b)))
    finally:
        TRADE_COST, ROLL_COST = old


def second_list(b: SimpleNamespace, h: SimpleNamespace, first: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, SimpleNamespace]]:
    """Forecast and book of every rule of the second list; all of them are simulated with a wide no-trade zone."""
    raw = {k: first[k] for k in ("curve_mom_252", "residual_mom_60", "skew_250")} | {"season": scaled(season_window(b, 45), b), "short": only(np.full(b.d.shape, -10.0), b, lambda s, g, i: g != "RATES")}
    parts = np.stack([raw[k] for k in ("curve_mom_252", "residual_mom_60", "season", "skew_250", "short")])
    seen = np.isfinite(parts)
    mixed = scaled(np.where(seen.sum(0) >= 3, np.nansum(parts, axis=0) / np.maximum(seen.sum(0), 1), np.nan), b)
    momentum, floor = first["residual_mom_60"], np.nan_to_num(first["contango_floor"]) > 0
    curve = pd.DataFrame(level(b)).where(b.good)
    scarce = (curve.ffill(limit=5) > curve.rolling(1260, min_periods=252).median().ffill(limit=5)).to_numpy()
    features = {k: first[k] for k in FEATURES}
    model = ridge(features, b, ahead=40)
    gain, cost = np.abs(model) * 40**0.5 * b.sig * b.mult, 2 * b.side
    cheap = limits(b, 0.02, 0.10)
    f = {"once_mom_252": raw["curve_mom_252"], "once_residual_60": momentum, "once_season": raw["season"], "once_skew": raw["skew_250"], "once_short_near": raw["short"],
         "once_expiry": scaled(np.where(b.to_expiry <= 45, _lagsum(b.z, 10), np.nan), b), "once_follow_front": scaled(follow_front(b), b),
         "floor_momentum": np.where(floor & (momentum < 0), 0.0, momentum), "scarce_momentum": np.where(scarce, momentum, 0.0), "once_mix": mixed, "once_ridge": scaled(model, b),
         "ridge_after_cost": np.where(gain > cost, scaled(model, b), 0.0)}
    out = {k: (once(v, b), b) for k, v in f.items()}
    own = scaled(_lagsum(h.z, 60), h)
    return out | {"cheap_mix": (once(mixed, cheap), cheap), "hedged_residual": (once(own, h), h), "slow_ridge": (scaled(_ewm(first["ridge_model"], 20, 5), b), b)}


def season_curve(b: SimpleNamespace, years: int = 20, least: int = 5, width: int = 11, doubt: float = 250.0, ahead: int = 60) -> np.ndarray:
    """What the pair that is in place on day t is expected to gain on the days t + 2, t + 3, ... (in daily risks), from the same two months in earlier years: days x spreads x `ahead`.
    All days are counted on a calendar of weekdays, holidays included: which of the coming ones will be sessions is not known for sure on day t (REPAIR 4)."""
    week = pd.bdate_range(b.days[0], b.days[-1] + pd.offsets.BDay(1))
    here = np.searchsorted(week, b.days)
    later = [np.busday_count(week[0].date(), (b.days + pd.DateOffset(years=k)).to_numpy("datetime64[D]")) for k in range(1, years + 1)]
    out = np.zeros((*b.d.shape, ahead), np.float32)
    for sym in dict.fromkeys(b.sym):
        mine = [j for j, x in enumerate(b.sym) if x == sym]
        near, far = b.near_month[:, mine], b.far_month[:, mine]
        t, i = np.nonzero(np.isfinite(b.z[:, mine]))
        past = pd.DataFrame({"t": t, "near": near[t, i], "far": far[t, i], "z": np.clip(b.z[:, mine][t, i], -5, 5)}).drop_duplicates(["t", "near", "far"])
        past = {k: g for k, g in past.groupby(["near", "far"])}
        for (n, f) in past:
            place = [np.flatnonzero((near[:, i] == n) & (far[:, i] == f)) for i in range(len(mine))]
            lo, hi = min(here[p[0]] for p in place if len(p)), max(here[p[-1]] for p in place if len(p)) + ahead + 2
            total, count, seen = np.zeros((3, hi - lo + 1))
            for k in range(1, years + 1):
                old = past.get((n - 12 * k, f - 12 * k))
                if old is None:
                    continue
                at = later[k - 1][old["t"].to_numpy()] - lo
                fits = (at >= 0) & (at < len(total))
                near_day = lambda x: np.convolve(np.bincount(at[fits], x, len(total)), np.ones(width), "same")      # noqa: E731
                n_days = near_day(np.ones(fits.sum()))
                total, count, seen = total + near_day(old["z"].to_numpy()[fits]), count + n_days, seen + (n_days > 0.5)
            drift = np.where(seen >= least, total / (count + doubt), 0.0)
            for i, p in zip(mine, place):
                out[p, i] = drift[(here[p] - lo + 2)[:, None] + np.arange(ahead)]
    return out


GRID = np.arange(-2.0, 2.01, 0.5)                           # positions a plan can choose from, in units of a usual one


def plan(gain: np.ndarray, b: SimpleNamespace, risk: float = 0.025, costs: float = 1.0) -> np.ndarray:
    """Forecasts (10 = a usual position) that earn most after costs. gain[t, j, h] = expected profit of day t + 2 + h, known at t. Every day the whole plan is made
    again, from the position it has: value = position x gain - risk / 2 x position^2 - cost x change, and what is left at the end must be closed.
    risk = the usual size of a gain: it then asks for a usual position before costs."""
    T, N, H = gain.shape
    side = costs * b.side / (b.sig * b.mult)                                          # one trade, in daily risks
    t, j = np.nonzero(b.live & np.isfinite(side))
    c, grid = side[t, j], GRID[:, None]
    value = -c * np.abs(grid)                                                         # positions x cases: worth of having a position in the evening of the last day
    for h in range(H - 1, -1, -1):
        hold = gain[t, j, h] * grid - risk / 2 * grid**2 + value
        if h:
            value, step = hold.copy(), c * (GRID[1] - GRID[0])                        # the best change costs its distance, so two walks along the grid find it
            for i in range(1, len(GRID)):
                np.maximum(value[i], value[i - 1] - step, out=value[i])
            for i in range(len(GRID) - 2, -1, -1):
                np.maximum(value[i], value[i + 1] - step, out=value[i])
    first = np.zeros((T, N, len(GRID)), np.int8)
    for i, p in enumerate(GRID):
        first[t, j, i] = (hold - c * np.abs(grid - p)).argmax(0)                      # today's best position for someone who has p
    out, at, flat = np.full((T, N), np.nan), np.full(N, len(GRID) // 2), len(GRID) // 2
    for t in range(T):
        if b.new[t].any():
            to = np.flatnonzero(b.kept[t])
            moved = at[b.partner[to]].copy()
            at = np.where(b.new[t], flat, at)
            at[b.partner[to]] = flat
            at[to] = moved
        at = np.where(b.live[t], np.where(b.ok[t], first[t, np.arange(N), at], at), flat)
        out[t] = np.where(b.live[t], AVERAGE * GRID[at], np.nan)
    return out


def third_list(b: SimpleNamespace, first: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    season = season_curve(b)
    model = ridge({k: first[k] for k in FEATURES}, b, ahead=40)
    rest = ridge({k: first[k] for k in FEATURES if k not in ("season_month", "season_window")}, b, ahead=40)

    def spread(m: np.ndarray) -> np.ndarray:
        g = np.zeros_like(season)
        g[:, :, :40] = (np.nan_to_num(m) / 40**0.5)[:, :, None]
        return g
    return {"season_plan": plan(season, b), "model_plan": plan(spread(model), b, risk=0.0126), "full_plan": plan(season + spread(rest), b)}


def learned_gain(b: SimpleNamespace, ahead: int = 40, strength: float = 1.0, given: dict | None = None, **settings) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Expected profit of every spread on each of the coming days, in daily risks, and the weights behind it. All spreads with good quotes teach, cheap or not.
    given = weights that were learned elsewhere."""
    w = limits(b, 9.0, 99.0)
    f, season = forecasts(w), season_curve(b, **settings)
    soon = season[:, :, :ahead].sum(2)
    k = factor(np.where(soon != 0, soon, np.nan), w)
    X = _table({n: f[n] for n in FEATURES if n not in ("season_month", "season_window")} | {"season": soon * k[:, None]})
    fit, gain, year = given or weights(X, w, ahead, strength=strength), np.zeros_like(season), b.days.year.to_numpy()
    for y0, v in fit.items():
        now = year == y0
        gain[now] = season[now] * (ahead**0.5 * v[-1] * np.nan_to_num(k[now]) / AVERAGE)[:, None, None]
        gain[now, :, :ahead] += (X[now][:, :, :-1] @ v[:-1] / ahead**0.5)[:, :, None]
    return gain, fit


def learned_plans(b: SimpleNamespace, name: str) -> dict[str, np.ndarray]:
    """The fifth list, and with all markets in the book the sixth."""
    gain = learned_gain(b)[0]
    return {name: plan(gain, b, risk=0.0126), name + "_2": plan(gain, b, risk=0.0126, costs=2.0)}


def outright_list(b: SimpleNamespace) -> dict[str, pd.DataFrame]:
    """Forecasts for the futures themselves, from the shape of their curves: days x markets, for the simulator of the engine."""
    keep = [j for j, (g, i) in enumerate(zip(b.grp, b.slot)) if i == 1 and g != "RATES"]
    o = SimpleNamespace(**{k: v[:, keep] if isinstance(v, np.ndarray) and v.shape == b.d.shape else [v[j] for j in keep] if isinstance(v, list) else v for k, v in vars(b).items()})
    quotes = pd.DataFrame(np.isfinite(o.d))
    o.live = ((quotes.cumsum() >= 252) & (quotes.rolling(6, min_periods=1).sum() >= 1)).to_numpy()      # what a spread costs does not matter here
    bend = np.full(o.d.shape, np.nan)
    for i, j in enumerate(keep):
        k = b.partner[j]
        if k >= 0:
            fits = (b.far_month[:, j] == b.near_month[:, k]) & (b.gap[:, j] > 0) & (b.gap[:, k] > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                bend[:, i] = np.where(fits, _ffill(b.s5)[:, j] / b.gap[:, j] - _ffill(b.s5)[:, k] / b.gap[:, k], np.nan) / (b.move_sig[:, j] * 252**0.5)
    year, price, curve = _lagsum(o.z, 252), scaled(price_trend(o), o), scaled(ewmac(o.cz, 32), o)
    f = {"out_basis_mom": year, "out_residual_60": residual_momentum(o), "out_bend": bend, "out_scarcity": carry_season(o), "out_confirmed": np.where(price * curve > 0, price, 0.0),
         "out_divergence": curve - price, "out_shock": _lagsum(np.where(np.abs(o.z) > 3, o.z, 0.0), 10)}
    f = {k: scaled(v, o) for k, v in f.items()}
    parts = np.stack([f[k] for k in ("out_basis_mom", "out_residual_60", "out_bend", "out_scarcity", "out_divergence", "out_shock")])
    seen = np.isfinite(parts)
    f["out_book"] = scaled(np.where(seen.sum(0) >= 3, np.nansum(parts, axis=0) / np.maximum(seen.sum(0), 1), np.nan), o)
    f["out_basis_rank"] = rank_goods(year, o)
    own = {"trend": curve, "month": scaled(_lagsum(o.z, 21), o), "week": scaled(_lagsum(o.z, 5), o), "skew": scaled(-pd.DataFrame(o.z).rolling(500, min_periods=100).skew().ffill(limit=5).to_numpy(), o),
           "level": scaled(level(o), o), "season": scaled(season_window(o, 30), o)}
    own |= {k: f[k] for k in ("out_basis_mom", "out_residual_60", "out_bend", "out_scarcity", "out_shock")}
    f["out_model"] = scaled(ridge(own, SimpleNamespace(**(vars(o) | {"z": o.pz})), ahead=20), o)
    return {k: pd.DataFrame(np.where(o.live, v, np.nan), index=o.days, columns=o.sym) for k, v in f.items()}


def hedged_forecasts(h: SimpleNamespace, b: SimpleNamespace) -> dict[str, np.ndarray]:
    """The first list: forecasts for the spreads without price risk."""
    return {"curve_bab": only(np.full(h.d.shape, -10.0), h, goods), "vix_curve": scaled(only(level(b), h, lambda s, g, i: s == "VX"), h)}


def mix(r: pd.DataFrame, groups: dict[str, list[str]]) -> pd.Series:
    """Equal weights: first within each group of ideas, then across the groups (every stream has the same risk while it holds something)."""
    y = pd.DataFrame({g: r[names].fillna(0.0).mean(axis=1) for g, names in groups.items()}).mean(axis=1)
    return lab.target_volatility(y[y.ne(0).cumsum() > 0], span=252).reindex(r.index)


def spreads_part(end: str = DEV_END, **settings) -> pd.DataFrame:
    b = book(end)
    h = hedged(b)
    first = forecasts(b)
    out = {k: simulate(f, b, **settings)["net"] for k, f in first.items()}
    out |= {k: simulate(f, h, **settings)["net"] for k, f in hedged_forecasts(h, b).items()}
    out |= {k: simulate(f, x, **{"buffer": WIDE} | settings)["net"] for k, (f, x) in second_list(b, h, first).items()}
    out |= {k: simulate(f, b, **settings)["net"] for k, f in (third_list(b, first) | learned_plans(b, "learned_plan")).items()}
    out |= {k: lab.futures(f, end, direct=False, **settings)["net"] for k, f in outright_list(b).items()}
    w = book(end, world=True)
    out |= {k: simulate(f, w, **settings)["net"] for k, f in learned_plans(w, "world_plan").items()}
    r = pd.DataFrame(out)
    r["curve_book"], r["second_book"] = mix(r, GROUPS), mix(r, SECOND)
    return r.fillna(0.0)


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return pd.concat([spreads_part(end), futures_part(end), funds_part(end)], axis=1, sort=True).fillna(0.0)


def main(argv: list[str]) -> int:
    if argv == ["audit"]:
        print(audit().round(2).to_string())
        return 0
    if argv == ["funds"]:
        r = funds_part()
        lab.FOLDER.mkdir(parents=True, exist_ok=True)
        r.to_csv(lab.FOLDER / "curves_funds.csv")
        print((r.mean() / r.std() * YEAR**0.5).round(2).sort_values(ascending=False).to_string())
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("curves", run(), CANDIDATES, TRIED)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
