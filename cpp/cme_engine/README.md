# cme_engine: a backtester for futures and options in C++20

Fast, exact and without dependencies. It reads one panel of daily CME futures data (made by `python -m src.cme.data build`),
runs 86 classic strategies (three of them mirror three others: `rev_21`, `xsrev_21` and `pairs_trend_250`), 67 strategies across markets and several competing AI traders under the same trading rules and costs,
and tests the results. A second part trades [options on real bid and ask quotes](#options).

```
cmake -S . -B build && cmake --build build -j        # or: bash build.sh
build/cme_engine                                      # list of commands
build/cme_engine rules --panel ../../data/cme/panel_dev
build/cme_tests                                       # the engine's own checks
```

| command | what it does |
|---|---|
| `info` | what is in the data: markets, start dates, volatility, trading cost |
| `rules` | back-test of the classic strategies; `--rules cross` with the panel `cross_dev`: spreads, hedges, cycles and flows |
| `canary` | look-ahead test: the future is replaced by junk and cut off, no earlier forecast or profit may change by a single bit; `--cuts` common dates, `--own-cuts` more per rule on days when its table changes |
| `league` | trains the AI traders year by year on past data only and trades them |
| `arena` | duels between finished traders, Elo, and two joint decisions ("councils") |
| `stress` | higher costs, later trades, small accounts, missing groups, and the question whether luck explains the result |
| `orders` | what to trade in the next session, for the paper account (prints a table, cannot send anything) |
| `sim`, `dump`, `bench` | back-test of a table made elsewhere (`--direct`: a table of positions); tables for the cross-check; speed |
| `options` | back-test of covered calls, puts, spreads and hedges written in a small language; their signals; look-ahead test |
| `genes` | formulas that the machine writes itself, chosen anew every year from the past (`src/ai_genes.cpp`) |
| `optleague` | AI traders for options: the same menu of structures, the same quotes and costs, who chooses better? |

Same input, same output: every random number comes from `src/rng.hpp`, results do not depend on the number of threads, and
exact ties (prices move in ticks, so they happen) are decided by a tolerance and not by the last digit of a sum.

Dates are written yyyymmdd and must be real days; a year alone, an option without its value and an unknown option are errors.

Speed (`build/cme_engine bench`, on a cloud machine with an Intel Xeon at 2.80 GHz): one back-test of 43 markets over 9,872 days
(1980 to 2018), with every daily trade, cost and roll, takes 11 ms on one thread; four threads run 295 of them per second.

How the engine is checked:

* `src/cme/reference.py` is a second version of these rules in plain numpy, written from this text alone;
  `tests/test_cme_parity.py` compares the two on made-up and real markets.
* `cpp/cme_engine/tests` (`build/cme_tests`, about 80,000 checks): cases worked out by hand, second versions of 43 rules, statistics
  against scipy, hundreds of wild random markets, damaged files, the slopes of the neural networks, and for every rule and every
  AI trader that junk in the future changes nothing in the past. `bash build.sh debug` builds them with memory checks.

## The exact rules (enough to rebuild the engine from this text)

Notation: day `t`, market `j`. "Quote" = a day with `ok = 1`. All formulas for day `t` use data up to and including day `t`.
"First panel day" = first row of the data; "first simulated day" = `--from`, by default the first row on or after 1985-01-01.

**Panel.** `<stem>.txt`: line 1 `CMEPANEL 1`; line 2 `T N F` and the CRC-32 of the .bin in eight hex digits (panels
made before December 2026 have none); line 3 the F field names; line 4 the T dates (yyyymmdd); then N
lines `symbol group mult tick fee half_spread`. `<stem>.bin`: F tables of T x N little-endian doubles, row by row, in the order
of line 3. Fields: `price` (settlement; the last known one on days without a quote), `chg` (points gained since yesterday by one long contract, rolls handled), `carry` (yearly roll
yield in points), `ok` (0/1), `roll` (1 = last close in an old contract).

**Volatility** `sig` (points per day). Per market, over its quotes only. The first quote has no change. For the n-th change c
(n = 1, 2, ...): `fast += max(2/33, 1/n) * (c^2 - fast)`, `slow += max(2/2521, 1/n) * (c^2 - slow)`, both starting at 0. From the
40th change on `sig = 0.7 * sqrt(fast) + 0.3 * sqrt(slow)`; before that it is missing. On days without a quote `sig` keeps its last value.

**Scaled move** `z` = c / (sig after the previous quote), limited to -8 .. +8; exists only on quotes where that earlier sig exists.
`cumz` = running sum of z, missing until the 41st change, kept on days without a quote. While a price has never moved
(sig = 0), z is missing, not 0; `cumz` starts from 0 all the same. Such a market has no signal and is not live.

**Costs.** One trade: `fee + half_spread*mult` dollars per contract. One roll: `2*fee + half_spread*mult` per contract held (the
roll is one calendar-spread order: two commissions, one spread). Both times `era` = 3 for dates before 1995-01-01, 2 before
2005-01-01, else 1.

**Live.** A market may be held on day t when it has had at least 252 changes, its last quote is at most 5 rows old, and it is
cheap. Let `risk = sig * mult * sqrt(252)`, `rolls` = number of roll flags on the 252 quotes before its last one (a flag shows
only when the next quote comes from another contract, so no decision may use the one of its own day), and
`load = max( one trade / (0.02 * risk), rolls * one roll / (0.10 * risk) )`. On days when the first two conditions hold, a market
that is not cheap becomes cheap when `load <= 1`, and a cheap one stops being cheap when `load > 1.5`. At the start it is not cheap.

**Forecast.** A raw signal is kept only for live markets. Then it is multiplied by `10 / average(|signal|)`, where the average is over
all live values of all markets from the first panel day up to and including day t (at least 500 values, otherwise missing), and
limited to -20 .. +20. A table given to `sim` is only limited; with `--rescale` it goes through this paragraph first. A
forecast of 0 is an opinion, a missing one is not.

**Position before scaling, simple sizing** (`--own 0`, the default of `rules` and `sim`). Risk shares over the markets that are
live and have a forecast: a group with n such markets gets a share proportional to sqrt(n), split equally among its markets;
the shares sum to 1. `unit = share * capital * (vol/sqrt(252)) / (mult * sig) * forecast/10`, with `vol` = 0.10. `average` = the
same with forecast = 10.

**Position before scaling, correlation-aware sizing** (`--own w` with 0 < w <= 1; the league uses 0.5).
1. Correlation of markets i and k: with q = 0.5^(1/250) and a, b = their z limited to -4 .. +4, on every day (from the first panel
   day) on which both have a z: `ab = q*ab + a*b`, `aa = q*aa + a*a`, `bb = q*bb + b*b`. `c = ab / sqrt(aa*bb)` once there have
   been 60 such days, 0 before.
2. Over the n markets that are live and have a forecast on day t, solve `M x = forecast/10` with `M` = 1 on the diagonal and
   `(1 - w) * c` elsewhere.
3. `unit = x * capital * (vol/sqrt(252)) / (sqrt(n) * mult * sig)`.
4. `average` = the same with x replaced by `typical`, the exponential average of the market's own |x| over the days on which it
   had one: `u = p*u + |x|`, `v = p*v + 1`, `typical = u/v` (at least 1e-9), p = 0.5^(1/126).
Markets that are not live or have no forecast get 0 for both. The correlations are estimated pair by pair and need not fit together: with a small
`w` the positions in near twins grow without limit (0.5: at most 14 times the capital on the real panels; 0.10: 48; 0.085: 228), and below that `M`
has no solution, which is an error. `rules`, `sim` and `dump` warn when `w` is below 0.5 and a strategy holds more than 25 times the capital.

**Scale** on day t: let `u(s) = sum_j unit(s-1-lag, j) * mult_j * chg(s, j) / capital` for every day s <= t (from the first panel day)
on which at least one of those units is not zero. With q = 0.5^(1/126): `num = q*num + u^2`, `den = q*den + 1` over those days. When
there are at least 60 of them, `scale = min(8, (vol/sqrt(252)) / sqrt(num/den))`; before that, and while num = 0, it is 0.

**Positions** (`sim --direct` and the strategies across markets) take the place of the sizing above: `unit = capital * (vol/sqrt(252)) /
(mult * sig) * table/10`, the table limited to -500 .. +500, for live markets with a number. `average` = the same with table/10 replaced
by `min(1, typical)`, where `typical` is the average described above over the days on which the market's own table was not 0 (0 before the
first of them): the no-trade zone is never wider than `--buffer` of one unit of risk, and it does not grow with costs. The scale begins at
once and not after 60 days: `num = 30 * (vol/sqrt(252))^2` and `den = 30` at the start, as if 30 days had shown exactly the wanted risk.

**Trading.** At the close of day s (only markets with a quote on s) the wanted position is `unit(s-lag) * scale(s-lag)`. There is a
no-trade zone of `zone * average(s-lag) * scale(s-lag)` on both sides: inside it nothing happens, outside it the position moves
to the nearest edge. `zone` = 0.10 (`--buffer`; the league uses 0.20). With `--cost-buffer` (the league) it is multiplied by
`(stress * one trade(s-lag) / (0.0015 * risk(s-lag)))^(1/3)`, limited to 0.5 .. 5: dear markets are traded less often (theory:
Rogers 2004). With whole contracts both edges are rounded to the nearest integer (halves away from zero). Standard lag = 1.
The simulation starts flat and already trades at the close of its first day; forecasts, live markets and the scale use all
panel days before it.

**Profit** of day s = position held after the close of s-1 x mult x chg(s), divided by capital. **Cost** of day s =
(|contracts traded| x one trade + |position held after the trade| x one roll when `roll(s) = 1`) x stress / capital. Both are
booked on days without a quote too. Net = profit - cost. Capital is constant; interest is not counted.

**Sharpe** = mean / standard deviation (n-1) of the daily profit x sqrt(252). **t** = the same mean over its Newey-West error with
floor(4 * (days/100)^(2/9)) lags. **Turnover** = sum over trades of |size| / (average x scale, both of day s-lag), per year of 252 simulated days, per
market that is live and has a forecast (average over the simulated days, also while nothing is held yet). Trades that close a
market that is no longer live are not counted: its average position is 0 by then.

**Three signals used for the cross-check.** Exponential average with span s: `q = 1 - 2/(s+1)`, `num = q*num + x`, `den = q*den + 1`,
value = num/den, over quotes only (missing x is skipped). Signals change on quotes only and are kept until the next quote.
- `ewmac_L`: (average of span L minus average of span 4L of the running sum of price changes, which is 0 at the first quote) /
  sig, from the (4L+1)-th quote on.
- `carry_S`: exponential average of span S of `x = carry / (sig * sqrt(252))`, limited to -5 .. +5. A quote without a carry number
  takes over the last x if that is at most 130 quotes old; after that x is missing and there is no signal.
- `xsmom_L`: `cumz(now) - cumz(L quotes ago)`, kept until the market's next quote, minus the mean of that number over the live
  markets of the same group (itself included, at least 3 markets, otherwise missing). The mean is taken again every day.

All other rules are described by their `text` in `src/rules_*.cpp`; parameters are the textbook ones, none was tuned.

## The AI traders

They sign a contract (`src/ai.hpp`): the forecast of day t may use rows up to t only; a model fitted at the close of day `fit` may
use an example of day s with horizon h only if `s + 1 + h <= fit`, because only then is its outcome known; everything learned
from data counts, also averages, feature selection and stopping times. They are refitted once a year (on data up to the last
session of the old year, used from the first session of the new one on; `lstm` every second year, `experts` at the first close of every
month) and are deterministic.
`league --canary yyyymmdd` replaces everything after that day by junk and compares all earlier forecasts bit by bit.

| trader | method | what it learns from the past |
|---|---|---|
| `human_mix` | seven classic ideas in equal parts: trend, carry, relative strength, group trend, skew, value, season | nothing; holds the title at the start |
| `human_trend`, `human_long` | plain trend following; always long | nothing; they are the yardsticks |
| `ridge` | weighted sum of all signals | every weight, starting from zero |
| `linear` | weighted sum with textbook weights | each market's seasonal pattern and the usual size of every signal |
| `trees` | boosted decision trees | everything, starting from zero (the older version of `forest`) |
| `forest` | the classic mix plus boosted trees | when to be bolder than the mix, never against the textbook sign of a signal |
| `mlp` | the classic mix plus a small neural network | how much more of which idea, trained on the Sharpe ratio of the whole portfolio after costs |
| `lstm` | the classic mix plus a recurrent network ("deep momentum network") | the same, with a memory; every second year |
| `rl` | a policy that knows its own position and its trading costs | nothing |
| `rl_learned` | the same policy | its 17 parameters, by playing the past again and again |
| `network` | the classic mix plus the news from other asset classes | how strongly a market follows its own class |
| `experts` | 86 rules x 7 risk groups as experts who vote | their votes, once a month |
| `allocator` | 31 rules as a portfolio of small funds | risks and trading costs, not who made money |
| `formulas_random` and six others | formulas made of signals and simple operations, written by the machine; not in the contest of the locked years | which formulas to follow, once a year |

The top of every `src/ai_*.cpp` tells what was tried, what was dropped and what did not help. Differences of less than about
0.2 between two of their Sharpe ratios over 20 years mean nothing.

**Forecast file** (`league --out`, `arena --out`): two int32 `T N`, T x N little-endian doubles row by row, a 64-bit fingerprint of
the panel, and the training options as text. `arena` and `stress` refuse forecasts made from another panel, traders that were
trained with different options and numbers beyond -20 .. +20. A table made elsewhere ends after the doubles; only `sim` and `orders` take it.

## The competition

All traders get the same money, risk target, costs and sizing (`league_rules()`), so only their opinions differ. `arena` counts

* **duels**: who earned more in each month, as Elo ratings in which every month counts alike, and the Sharpe difference of every
  pair with its 95% range (block bootstrap on the same days). A star means "beyond luck" for all pairs together: the difference
  is larger than so many standard errors that among equal traders any star at all would appear in at most 5% of contests;
* **title fights**: the first trader of the list holds the title. After the end of every year, from the fifth on, the attacker
  with the clearest lead takes it if its whole record is better than the holder's beyond luck. The limit covers all attackers
  and all years together (at most 5% of contests between equal traders ever see a new champion), so the title changes
  rarely: after 23 years an attacker among a dozen needs a lead of about 3.3 standard errors;
* **councils**: the plain average of the opinions of all members (`--council`, by default everybody), and an average weighted by
  each member's own past results (weights are refreshed monthly from past days only, a fifth is always shared equally).

`stress` then asks what is left with higher costs, later trades, whole contracts in small accounts, without one of the risk
groups, and whether luck explains the result: block bootstrap, deflated Sharpe ratio with the number of all trials, Hansen's
SPA test and the probability of backtest overfitting (CSCV).

## Strategies across markets

A spread is only a spread if its legs keep their proportions, so these 67 rules (`src/rules_cross_*.cpp`) hand over positions and not
forecasts (`SimCfg::direct`, `sim --direct`): 10 = one unit of risk in one market. Risk groups are not used, the whole book is still
scaled to the target volatility by its own past, and costs and delay are those of every other rule. The no-trade zone and the first
size differ, see "Positions" in the exact rules; `--own` and `--cost-buffer` do nothing for them (`sim --direct` refuses both).

* `cross.hpp` turns a basket (three barrels of crude oil against two of gasoline and one of heating oil, a yield-curve butterfly) into a
  market of its own with its own profit, volatility, trend and roll yield, worked out with yesterday's proportions.
* `rules_cross_spread.cpp` spreads; `rules_cross_lead.cpp` hedges, one market that leads another, volatility futures;
  `rules_cross_cycle.cpp` boom and bust, credit, shortages; `rules_cross_flow.cpp` who has to trade when: month ends, option expiries,
  index funds, Treasury auctions.
* The panel `cross_dev` (`python -m src.cme.cross_data build`) adds the VIX future and gauges that can be seen but not traded.
* The list, the signs and the numbers were written down before the first back-test. A rule that loses is a result and is not turned around.

## Options

`python -m src.cme options build` packs the end-of-day chains of a fund (SPY, QQQ, IWM: every quoted strike with bid and ask) into one
file per fund. `options` runs strategies on them that are written like this:

```
covered_call: stock=1 legs=-1C:d30 dte=30 ladder=4
iron_condor:  legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=21 tp=50
calm_puts:    legs=-1P:atm dte=30 if=vrp>0&ts<100 hedge=daily
```

`src/opt_spec.hpp` has the whole language, `src/opt_smile.hpp` the signals, `src/opt_sim.hpp` what happens in which order at the close of
a day, `src/opt_margin.hpp` the two margin rule books (Cboe's strategy rules and a SPAN-like scan). In short:

* We buy at the ask and sell at the bid (`--cost 1`), plus 0.65 dollars per contract. A signal of day t trades at the close of day t + 1.
  With `--lag 2` everything that is decided is done one session later, also what needs no signal: the next deal after an expiry, `exit`,
  `tp` and `sl`. Expiry, exercise, margin calls and the delta hedge do not wait.
* Volatility and delta come from the quotes: forward price by put-call parity, Black's formula, the option that is out of the money.
* Sold calls are exercised early the evening before an ex-day when that pays; dividends, interest and margin calls are booked.
* Shares that change hands at an exercise belong to the delta hedge, if there is one: only the rest is traded. `--borrow 0.01` charges 1% a year for
  shares sold short for a hedge (0 if not given).
* Results are given above the bill rate, with the beta to the fund and the return beyond it: most of what a covered call earns is the fund.
* `--what canary` replaces all quotes after a day by junk: nothing before that day may change by a single bit.
* `python -m src.cme options audit` compares sold puts and covered calls with an index and two funds that really did the same.

## The option contest

`optleague`: every trader rates the same 17 structures (hold the fund, sell or buy puts, calls, spreads, straddles with and without a
hedge) on every fund at every close. One rule for all turns the ratings into sizes, and the structures start at the closing quotes
of the next day, after costs. They learn from finished deals only: `src/opt_league.hpp` has the contract they sign, and
`--canary yyyymmdd` checks it; give it the first trading day of a quarter, because a trader that learned at the close before from deals
that were not over is found only there. `--chains` must be named: the real ones are played once, by `python -m src.cme.option_contest run`. The yardsticks are simple human rules and a memory without any insight. Two councils play as well: the
average of all traders that learn, and an average in which those with the better record so far have more to say.
