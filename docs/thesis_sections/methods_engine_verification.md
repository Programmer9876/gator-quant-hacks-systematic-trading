<!-- THESIS.md target: REPLACES "### 4.2 The backtest engine (`src/lib/`)" and "### 4.3 Costs (`src/lib/costs.py`)"; ADDS a new "### 4.6 Verification and reproducibility" after "### 4.5 Metrics". Section numbers below follow the docs/THESIS.md draft of 2026-10-03. -->
<!-- MERGE NOTES for the final thesis job. (1) Citations are numbered [1]..[n] locally; the comment beside each reference gives its existing id (THESIS.md number, or E-number in docs/thesis_sections/execution_liquidity.md) so the merge can fold duplicates into the thesis list. (2) Section 4.2.2 restates facts that THESIS.md 3.1 and 3.3 also give, and 4.3.2 is the short form of execution_liquidity.md sections 1 and 4: keep one copy and point the other at it. (3) THESIS.md 3.3 says the optimistic timing variant is "same-day 10:00 ET"; notes/ANALYSIS_PLAN.md and src/lib/sleeves.py use 09:30 ET (this file follows the plan and the code). (4) THESIS.md 7.2 and 7.3 quote the 05:13 generation of results/tables/ml_py_vs_cpp.csv (15 cases, largest difference 6.8e-12) and the 05:03 benchmark; section 4.6.5 below quotes the 12:52 generation (17 cases, all differences 0.0, after the det_exp/det_log1p fix of notes/ML_SPEC.md sections 11 and 12). The thesis text in 7.2 and 7.3 is out of date and needs the same refresh. (5) [PENDING: ...] marks results that need the real Steps 2-4, model v1, C2-C4 or bot runs. (6) Every project number is followed, at first use, by the file it comes from; test counts come from a fresh run on 2026-10-03 (12:24-12:36 ET). -->

### 4.2 The backtest engine (`src/lib/`)

*In brief: the engine turns each data release into one hedged trade, prices it only from information that was public at the time, and skips any trade it cannot price consistently. All times below are US Eastern Time (ET), New York.*

#### 4.2.1 Design: one release, one trade

The backtester is a small, transparent, pandas-based [1] **event-trade** engine. A sleeve turns one data release into one `Trade`: the moment the information is assumed public (`info_ts`), an exit rule (the close of a named session, or a number of sessions to hold), and a signed weight. A weight of +1 means long the MGM+WYNN basket and short the hedge at the base notional. For Sleeves A and B the weight is the capped z-score of §4.1; for Sleeve C it is +1 or −1. A `LegSpec` names the basket, the hedge (RRR+BYD, dollar-neutral, in the primary spec; SPY, beta-neutral, as a logged variant) and how the hedge is sized. `run_trades` returns two tables: one row per trade, and one row per trading session. backtrader [2] is used only as an independent cross-check (§4.6.1), not as the engine of record.

The sleeves are not a continuously rebalanced portfolio. Each one reacts to a dated release and holds for days to weeks. In the sleeve builders' planned trade lists, Sleeve A exits 3 to 9 sessions after its entry session (median 6; 66 trades), Sleeve B on its "live" timing 16 to 23 (median 20; 66 trades) and Sleeve C exactly 20 (31 trades) (results/tables/trades_planned_A.csv, trades_planned_B_live.csv and trades_planned_C20.csv; sessions counted with the project's NYSE calendar). Positions drift with prices between entry and exit, and trades that overlap in time simply add. [PENDING: the engine's own counts of executed and skipped trades per sleeve (Step 2); they cannot exceed the planned counts.]

The accounting is fixed by `notes/ENGINE_SPEC.md` and hand-checked in the tests:

| Step | Rule |
|---|---|
| Entry | Each leg fills at its own price from `PriceStore.entry_price` (§4.2.3). The trade's entry session `d0` is the fill session of the first basket name, and every leg must share it. |
| Exit | At the close of session `d1`: a named date rolled forward to a session (`close_on`), or `d0` plus n sessions (`hold_days`, n a whole number). A `close_on` exit that is not after `d0` is skipped (`exit_before_entry`). |
| Size | Each basket name gets \|weight\| × base notional ÷ (number of basket names), long if the weight is positive. The hedge is on the opposite side: the same dollar total in dollar mode, or beta × that total in beta mode (the ordinary-least-squares beta of the equal-weight basket on the hedge over the 252 sessions strictly before `d0`), split equally across the hedge names. The base notional is $1,000,000 (D6 in docs/DECISIONS.md). |
| Daily P&L | First day: notional × (close ÷ fill price − 1). Each later day: the previous day's drifted value × (adjusted-close ratio − 1). No rebalancing; adjusted prices carry dividends and splits. |
| Costs | Entry and exit cost on every leg, and borrow on short legs (§4.3), using volatility and volume from the sessions strictly before `d0`. |
| Output | `trades`: entry time, `d0`, `d1`, gross, cost and net return per unit of \|weight\| × base notional, fill source, skip reason. `daily`: gross, cost and net P&L in dollars, net return on the base notional and exposure, for every session from the first entry to the last exit (zeros when flat). |

The code is split into small modules, in the order a trade passes through them: `calendar.py` (NYSE sessions and closes), `signals.py` (year-on-year change, past-only z-scores, sizing), `prices.py` (`PriceStore`: fills, closes, 60-session volatility and volume, 252-session beta), `rolling.py` (the window arithmetic of §4.2.5), `costs.py`, `engine.py`, `metrics.py` (Sharpe, drawdown, capacity curve, volatility targeting), `runlog.py` (the append-only `results/runs.csv`) and `bt_crosscheck.py`. Prices come from yfinance daily bars [3] and Databento one-minute bars [4].

#### 4.2.2 Information timing: what is public, and when

Every trade starts from a date on which a release became public. The engine does not guess these dates. They come from `data/release_calendar.csv` (one row per data month, 140 rows, 2015-01 to 2026-08), built by `src/step0e_release_dates.py`.

| Series (data month t) | Treated as public | Where the rule comes from | Trade information time |
|---|---|---|---|
| FAA OPSNET [5], Vegas private operations (Sleeve A) | The 20th of month t+1; if that is not an NYSE session, the next session (38 of the 120 development months were moved) | The owner's timing table (HANDOFF.md). The FAA's OPSNET page says the previous month's data are "not publicly accessible until after the 20th of the next month" [5] | 17:00 that day, so entry at the next session's open |
| Nevada Gaming Control Board (NGCB) monthly report [6] (Sleeve C; also fixes the exit of Sleeves A and B) | The date printed on that month's own release, moved to the next NYSE session if it is not one (1 of 140 months). 24 to 40 days after month end, median 29 (development months) | Read from the release itself; no time of day is printed | 17:00 (Sleeve C entry). Sleeves A and B exit at the close of the next session |
| FAA TFMSC [7], long-range jets, "live" timing (Sleeve B) | The first NYSE session of month t+1 | An assumption: a live ADS-B tracking pipeline (§5.2) would reproduce the TFMSC count (HANDOFF.md). Labelled as an assumption wherever it is used | 09:30 that session |
| FAA TFMSC, "conservative" timing (Sleeve B) | Month end plus 31 calendar days, moved to the next session (31 to 34 days after month end) | HANDOFF.md, matching the FAA's TFMSC help page: data are made available "within 31 days after the end of the month" [8] | 17:00 that day |

**NGCB dates are read, not assumed.** `src/step0e_release_dates.py` downloads each month's Abbreviated Revenue Release from the NGCB archive [6] and reads the date on the "Release:" line of the PDF. All 140 months have a date from the PDF itself, and none needed the fallback rule (0 low-confidence rows in data/ngcb_release_dates.csv; results/checkpoint_step0.md).

Two releases were late. October 2024 data came out on 2024-12-04, 34 days after month end. November 2024 data came out on 2025-01-09, 40 days after month end; the project's NYSE calendar has no session on that day, so the first tradable moment is 2025-01-10, 41 days after month end.

A fixed rule "last NYSE session of month t+1" would have declared the information public 5 and 10 calendar days too early in exactly those two of the 120 development months (data/release_calendar.csv). In the other 118 it was the same day (41 months) or later than the real release (77 months, by up to 6 days), which is safe. The two late months matter at the edge of the sample. The late October release stretches Sleeve A's last development trade to 2024-11-21 through 2024-12-05 (results/tables/trades_planned_A.csv). The late November release pushes that month's exit, and Sleeve C's entry, into January 2025, outside the development sample (§4.2.4).

**Intraday time.** None of the 140 releases states a time of day. By decision D3 (docs/DECISIONS.md) an unknown time is treated as 17:00 on the public date, so a trade cannot enter before the next session's 09:30 open. Two timing variants are logged beside the primary spec: optimistic (the public date at 09:30) and conservative (the next session at 10:00) (notes/ANALYSIS_PLAN.md; `_timing_info_ts` in `src/lib/sleeves.py`).

**Sleeve B's two timings.** TFMSC counts are posted by the FAA only after month end [8], so two readings of "when" are run side by side and never blended. The live reading is the primary spec; the conservative reading is a logged variant. With the live timing, the month-t count is treated as known on the first session of month t+1. With the conservative timing it is known 31 days after month end, which is on or after the NGCB release in 118 of the 120 development months. In those months the conservative trade would exit (at the close after the NGCB release) before it could enter, so it is not made. It can trade only in October and November 2024, the two months with late NGCB releases, and the November trade leaves the development sample. Conservative Sleeve B therefore has exactly one development trade (results/tables/trades_planned_B_cons.csv). That is a property of the timing rules, not evidence about the signal.

**What the FAA says, and what is still assumed.** The NGCB dates are observed. For OPSNET, the FAA's page says that daily operations data are available through yesterday but "not publicly accessible until after the 20th of the next month", and that public access is to finalized data only [5]. The project's rule, public on the 20th and traded from the next open, matches that statement to within a day. The page does not say at what time on the 21st access begins: if it begins after 09:30, an entry at the 21st's open is a few hours early. The logged conservative timing variant (10:00 instead of 09:30 on the same session) would cover only the first half hour of that gap. The OPSNET files used were pulled on 2026-10-02, so they hold the FAA's current counts and not necessarily those first published: a small look-ahead risk for the national-control series (results/checkpoint_step0.md).

For TFMSC, the FAA's help page gives the bound used by the conservative timing, "within 31 days after the end of the month", and says the data "are typically not modified or updated after the monthly files are received" [8]. The FAA describes the posting in other ways too. The help page also says "within 30 days", the TFMSC manual says "approximately 10 days after the end of the month" and, elsewhere on the page, "approximately on the 3rd week of the month for the prior month", and the monthly-update notices on the TFMSC page are dated 19 and 21 September 2026 [8]. On these statements the FAA's real posting date lies between the project's live and conservative readings. A third reading at that date is not part of the pre-registered specification and has not been run. The live timing is a different thing: it assumes a tracking pipeline, not the FAA file, and stays labelled an assumption.

#### 4.2.3 How a fill is priced

For every leg, `PriceStore.entry_price(symbol, info_ts)` returns a price, a fill time and a source (notes/ENGINE_SPEC.md; `src/lib/prices.py`). The rule has five parts.

1. **Target time.** If the information time is outside regular hours (before the open, at or after the session's close, or on a non-session day), it is moved up to a 09:30 open: the same session's own open if the time is before the open on a trading day, otherwise the next session's open.
2. **Minute fill.** The fill is the open of the first regular-hours one-minute bar whose open time is at or after the target, provided that bar starts within 30 minutes of the target and before that session's close. The close is 13:00 on early-close days (§4.2.5). The source is `1m`. The bars are Databento `XNAS.ITCH` bars, which exist from 2018-05-01 [4].
3. **Daily-open fallback.** A leg with no minute data (everything before May 2018) or no qualifying bar within 30 minutes fills at the unadjusted daily open from yfinance [3]; the source is `daily_open`. A fill is never stamped before the information. The fallback may use the same session's open only if the information time is at or before that session's 09:30 open. If the information is already past that open (a genuine intraday release with no usable minute bar), the fallback uses the next session's open, never an open that has already happened. After the close, or on a non-session day, it is the next session's open.
4. **Same session, same source, or no trade** (owner rule 1, clarified by rule 7, §4.2.5). All legs of a trade, both basket names and both hedge names, must end on the same session through the same source: all minute fills, or all daily-open fills. Different minutes inside the 30-minute window are normal, because thin names such as BYD often print their first Nasdaq bar a few minutes after 09:30, and each leg books its own fill price. If any leg lands on a different session or a different source, the whole trade is skipped (`leg_fill_mismatch`) and never part-filled. Before May 2018 no name has minute bars, so all legs use the daily-open fallback together, which is a valid same-rule fill.
5. **No price, no trade.** A leg with no daily bar on a session it needs voids the trade (`missing_price_data`, or `exit_beyond_data` when the leg's data ends between entry and exit). Every leg is priced before any of its P&L enters the daily table, so a skipped trade leaves nothing behind. A bar that is present but blank is different: it raises an error, because that is broken data, not a gap.

The exit is the close of session `d1`, not a minute-bar fill. [PENDING: skipped-trade counts by reason for each sleeve on the real data (Step 2): `leg_fill_mismatch`, `missing_price_data`, `straddles_holdout`.]

#### 4.2.4 The development boundary inside the engine

The holdout guard sits in one place, `run_trades(..., sample="dev" | "holdout" | "all")`. The holdout and all-sample options raise `PermissionError` unless the environment variable `RUN_HOLDOUT=1` is set (`allow_holdout()` in `src/config.py`). The rule for "dev" is decision D20 (docs/DECISIONS.md): the whole trade window must be on or before 2024-12-31, meaning the entry fill, every leg's fill and the exit close.

- A trade that starts in dev and ends after 2024-12-31 is recorded as `straddles_holdout`, with no P&L, and belongs to the holdout sample.
- A trade that lies wholly after 2024-12-31 leaves no row at all in a dev result. A skipped row would still show the trade's entry date and fill source, which is holdout-period information.
- If the earliest session a trade could possibly fill on is already after 2024-12-31, the trade is dropped before any price is read, so an ordinary dev run never asks for a 2025 price. The sleeve builders also stop at signal month 2024-12 before computing anything (`src/lib/sleeves.py`).

The data months 2024-11 and 2024-12 show why the whole-window rule is needed. Their release dates are 2025-01-10 (NGCB, November), 2025-01-21 (OPSNET, December) and 2025-01-30 (NGCB, December) (data/release_calendar.csv), so their trades would enter or exit on 2025 prices. A rule that looked only at the entry date had let such trades complete in a "dev" result (§4.6.3).

#### 4.2.5 The owner's seven engine rules

On 2026-10-03 the owner ruled on five edge cases that the testers had found. The words are verbatim in notes/OWNER_DIRECTIVES.md (about 03:00). Two clarifications by the coordinating AI session were added to the same binding section of the spec (notes/ENGINE_SPEC.md, "OWNER DECISIONS", items 6 and 7).

| # | Rule | What the engine does | Main tests |
|---|---|---|---|
| 1 | "default to trade doesn't go thru" | Every leg must fill on the same session through the same source, otherwise the whole trade is skipped (`leg_fill_mismatch`). The same default now covers a leg with no price data. | tests/test_engine_owner_rules.py; tests/test_engine_final_owner_rules.py |
| 2 | "hardcode that for certain days and make a note into that" | `EARLY_CLOSES` in `src/lib/calendar.py` lists the 25 early closes (13:00) from 2015-11-27 to 2026-12-24, with a citation comment. Inside 2015-01-01 to 2026-12-31 the table is authoritative: a listed date closes at 13:00, any other date at 16:00. No fill on a bar at or after the session's close, whatever the minute file's `rth` flag says. | tests/test_engine_calendar.py |
| 3 | "check for months in order" | `yoy` and `expanding_z` check that month labels are well-formed `YYYY-MM` strings, strictly increasing and unique (and, for `yoy`, with no missing month), and raise `ValueError` otherwise. They never sort silently. | tests/test_engine_owner_rules.py; tests/test_lib_data_layer_smoke.py |
| 4 | "use a linked list + dictionary/hashset for sorting and access O(1) for recency stuff" | Batch backtests: running sums per 16-row chunk plus a date-to-row dictionary, so "the last L sessions before date d" costs a fixed handful of additions. Streaming (bot): `RunningWindow` on an `OrderedDict`, a hash map that also keeps insertion order with a doubly linked list, with exact integer sums. | tests/test_lib_rolling.py; tests/test_engine_owner_rules.py |
| 5 | "if its 0 weight why is it a trade" | A weight of 0, NaN or infinity is skipped (`zero_weight`) before any price is read: no fill, P&L or cost. | tests/test_engine_owner_rules.py |
| 6 | (coordinating session) the development boundary | §4.2.4: the whole window must be on or before 2024-12-31. | tests/test_engine_final_lookahead_accounting.py |
| 7 | (coordinating session) a clarification of rule 1 | §4.2.3, part 4: same session and same source, not the same minute. The first reading, exact minutes, voided 30% to 45% of the real primary-spec trades. | tests/test_engine_owner_rules.py |

**Early closes (rule 2).** The NYSE page states a core session of 9:30 a.m. to 4:00 p.m. ET and early closes at 1:00 p.m.; for 2026 it lists exactly two, Friday 27 November (the day after Thanksgiving) and Thursday 24 December, the same two 2026 entries as the table [9]. That page covers only 2026 to 2028, so the 2015 to 2025 entries are checked a different way. One test requires the table to equal the early closes of `pandas_market_calendars` [10] exactly (tests/test_engine_calendar.py). A second test removes a real early close from the table and checks that the engine then allows an afternoon fill, which shows that the table, not the library, decides (tests/test_engine_final_calendar_crosscheck.py). The minute files flag regular hours by the clock (09:30 to 16:00), which is wrong on a 13:00 close, so the engine does not trust that flag.

**Why rule 4 uses integers (batch side).** Rolling volatility, volume and beta are asked for thousands of times, so each query must cost a fixed amount of work. The batch version keeps its sums in 16-row chunks and builds a window only from pieces inside it. It matches a plain recomputation to within 1e-12; the worst errors measured were 3.5e-18 with a 1e8 return at row 5 of a 3,000-row series and 8.9e-16 on 200,000 rows with 1e6 outliers (notes/ENGINE_SPEC.md, note 9).

**Why rule 4 uses integers (streaming side).** The streaming version, used by the bot, is exact. Every float is a dyadic fraction, a whole number times a power of two [11], and no double has a step smaller than 2^-1074, so the value times 2^1074 is a whole number for every finite float (notes/ENGINE_SPEC.md, note 10). Python integers never round, so `RunningWindow` keeps the sum and the sum of squares as exact integers: pushing a value adds its integer, evicting it subtracts the same integer, and nothing drifts. The one rounding happens when a mean or standard deviation is read out, and that step is correctly rounded. The results equal the floats that Python's `statistics.mean`, `variance` and `stdev` return for the same window, because `statistics.stdev` takes the square root of an exact fraction in integer arithmetic [12]. The cost stays fixed: 6.5 microseconds per push, mean and standard deviation on a 2,000-value stream and 6.9 on a 200,000-value stream (note 10). The path to this design is the fifth bug in §4.6.3.

### 4.3 Costs and execution assumptions

*In brief: every side of every leg pays a fee, a measured half-spread and a size-dependent impact charge; short legs also pay borrow. The owner's starter framework does none of this by default, and a participation-capped variant tests how much the answer depends on it.*

#### 4.3.1 The cost model

Costs are charged per side, per leg, as a fraction of the leg's dollar size N (1 bp = 0.01% = 1e-4): fee + half-spread + impact, with borrow added for short legs. The specification is HANDOFF.md Step 3, implemented in `src/lib/costs.py`.

| Term | Value | Source |
|---|---|---|
| Fee | 1 bp per side | HANDOFF.md Step 3 |
| Half-spread | MGM 1.26 bp, WYNN 1.59 bp: the median effective half-spread, \|trade price − mid\| ÷ mid, on 20 random development days (seed 42; 200,442 and 219,320 trades). RRR, BYD and SPY: 3 bp default, because only MGM and WYNN were measured | data/half_spread.csv; Databento `tbbo` quotes [13]; D7 |
| Impact | 0.7 × σ × √(N ÷ ADV$), where σ is the daily return volatility and ADV$ the average daily dollar volume, both over the 60 sessions strictly before `d0` and used for both the entry and the exit side. Volume is yfinance's [3] | HANDOFF.md Step 3; `PriceStore.sigma_adv` |
| Borrow | 0.5% a year on short notional, times calendar days held ÷ 365, charged once at exit | HANDOFF.md Step 3 |
| Sensitivities | 2× the spread; impact coefficient 1.0 instead of 0.7 | HANDOFF.md Step 3 |

On the same 20 days the median quoted half-spreads were 1.30 bp (MGM) and 1.83 bp (WYNN) (data/half_spread.csv); the model uses the effective figures, which are what trades actually paid. The 3 bp default is an assumption for the hedge names, which trade less (table below). A hedge name therefore pays 4 bp in fee and spread per side, against 2.3 bp (MGM) and 2.6 bp (WYNN), and its spread is the only one that was not measured.

The impact term is the one that grows with size. Doubling a leg raises its impact charge per dollar traded by a factor of 1.41; quadrupling it doubles that charge. At the base size of $1,000,000 each name carries a $500,000 leg. The table gives the impact charge per side in units of the stock's own daily volatility σ, using each name's median daily dollar volume for 2022 to 2024.

| Name | Median daily dollar volume | $500,000 leg as share of it | Impact per side, in units of σ |
|---|---|---|---|
| MGM | $168M | 0.3% | 0.038 σ |
| WYNN | $189M | 0.3% | 0.036 σ |
| BYD | $51M | 1.0% | 0.069 σ |
| RRR | $20M | 2.5% | 0.11 σ |

(Volumes and shares: docs/data/liquidity_sources.md §5.1, computed by `src/step3b_finra_otc_volume.py`. The last column is 0.7 × √(share): an evaluation of the formula, not a measured cost.) The same file shows that an order of $20M in one name is 11% to 12% of a median day in MGM or WYNN but about 99% in RRR. The hedge leg, RRR first and then BYD, rather than the basket, is therefore what limits deployable size. [PENDING: the Step 3 cost breakdown, with realised cost per trade by term (fee, spread, impact, borrow) and gross against net results for each sleeve.]

**Where the square-root form comes from.** It says that price impact grows with the square root of the order's size relative to normal volume. Tóth and co-authors derive it from a dynamical theory of market liquidity in which the average supply and demand profile is V-shaped and vanishes around the current price; in their words, "the anomalously small local liquidity induces a breakdown of linear response and a diverging impact of small orders, explaining the 'square-root' impact law" [14]. Bouchaud, Bonart, Donier and Gould cover the impact of market orders and of metaorders in two chapters of their textbook [15].

**What it is not credited to, and how to read it.** The form is not credited to Almgren, Thum, Hauptmann and Li, whose data from the Citigroup US equity trading desks led them to "reject the common square-root model for temporary impact as function of trade rate, in favor of a 3/5 power law across the range of order sizes considered" [16]. The coefficients 0.7 and 1.0 are the owner's specification, not estimates from this project's data. Frazzini, Israel and Moskowitz, using $1.7 trillion of live execution data from a large institutional money manager, "find actual trading costs to be an order of magnitude smaller than previous studies suggest" [17]. This project's own inference, not theirs, is that its modelled cost is better read as a plausible upper bound than as a central estimate at the sizes studied.

#### 4.3.2 Why not backtrader's default execution

The owner's starter framework runs on backtrader [2]. Its example, `_framework/gqh-webull-backtrader-starter/examples/backtest/main.py`, builds a bare `bt.Cerebro()` (line 342), sets one broker option, starting cash of $100,000 (line 367), and a default order size (line 365). That leaves backtrader's default broker, which behaves as follows according to its documentation:

- A market order is "to be executed with the 1st tick of the next bar (namely the open price)" [18].
- The volume filler defaults to `None`: "With the default None orders will be completely executed in a single shot" [18]. The documentation calls this default "Ignore volume" and gives its premise: "Trade in markets liquid enough to fully absorb buy/sell orders in one go" [19].
- Slippage is off: `slip_perc` and `slip_fixed` both default to 0.0 [18][20].
- The only limit is cash: `checksubmit` (default True) will "check margin/cash before accepting an order into the system" [18].

An order the account can pay for therefore fills entirely at one price, however large it is compared with the volume traded in the bar, and an order the cash cannot pay for is rejected, not shrunk. The project met that rejection itself, in the first version of its own cross-check, when backtrader's default starting cash of 10,000 [18] could not fund an order of about $14,000 (notes/ENGINE_SPEC.md, integration notes).

This is a simulator setting, not a property of the data. backtrader provides fillers that cap the executed size at a share of each bar's volume, such as `FixedBarPerc` ("Percentage of the volume bar to use to execute an order", default 100.0) [19], and slippage settings [20]; the starter uses none of them. It does not come from having only one-minute candles, which was the owner's question (notes/OWNER_DIRECTIVES.md, about 05:50). A one-minute bar does carry a volume, so a participation cap can be built from it (§4.3.3). What it cannot show is the state of the order book inside the minute, which is why the multi-venue liquidity study of §4.4 exists. A runnable listing of the starter's behaviour is in the execution and liquidity section (docs/thesis_sections/execution_liquidity.md).

This engine does three things instead. It never treats a leg as free: every side pays a fee, a measured half-spread and a size-dependent impact charge (§4.3.1). It reruns the whole backtest at base notionals from $100,000 to $20,000,000, so the cost of size shows up in the capacity curve (`capacity_curve` in `src/lib/metrics.py`; [PENDING: Step 4 capacity curve]). And it adds a participation-capped execution variant.

#### 4.3.3 The participation-capped execution variant

The base engine, like the starter, fills a whole leg at one price, then charges the impact term on top. A second execution model, pre-registered before the engine had produced any backtest result (notes/ANALYSIS_PLAN.md, "EXECUTION REALISM VARIANT"), bounds how much of the market a leg may take.

- Each leg's order is split over consecutive one-minute bars from the fill time, taking at most 10% of each bar's volume (5% and 20% as sensitivities).
- The bars carry only Nasdaq volume, so each bar's volume is first scaled up to an estimate of consolidated volume with that symbol's own Nasdaq share (13% for MGM to 28% for RRR over 2022 to 2024; docs/data/liquidity_sources.md §5.1; data/databento_coverage.csv).
- The fill price is the volume-weighted average price of the bars used, plus the fee and half-spread.
- If the order is not complete 60 minutes after the fill time, the unfilled fraction is reported and never silently completed. At the top of the capacity curve this matters: an RRR order of $20M is about 99% of a median day's dollar volume (docs/data/liquidity_sources.md §5.1), which is roughly ten days of volume at a 10% cap, so it cannot finish inside 60 minutes.
- Exits are symmetric and end at the 16:00 close, with the final bar's volume taken from the closing-auction share measured in the multi-venue study (§4.4).

[PENDING: net Sharpe against notional under the single-price and the participation-capped models, side by side (Step 3 and Step 4 capacity curve), and the unfilled fractions.]

### 4.6 Verification and reproducibility

*In brief: 1,393 library and engine tests pass, with 15 documented expected failures and none failing. An independent backtrader run agrees with the engine's accounting to 4e-16. Look-ahead canaries scramble the future and require bit-identical results. Five real bugs found by testers are listed with their fixes. The Python and C++ trainers give bit-identical output on all 17 comparison cases. A memory guard now caps every Python process after one crash. The trading bot is described as a design only; its results are pending.*

#### 4.6.1 How the engine was tested

The first version of the engine was written by Sonnet-class AI agents. From the second fix round of the owner-rules workflow the fixes were written by a stronger model, as the owner allowed for bugs that resist two fix rounds (notes/OWNER_DIRECTIVES.md, 01:10; notes/PROGRESS.md, 03:02). Each version was attacked by independent Opus-class agents who had not written it (notes/OWNER_DIRECTIVES.md, 00:30). Each tester took one "lens", a class of failure to hunt for: look-ahead, accounting, calendar, metrics, the backtrader cross-check and, from the third round, the owner's rules. A round is a test pass followed by the fix pass named for it. The project log counts six rounds (docs/STATUS.md); a final three-lens confirmation then passed with notes (notes/RESUME.md).

| Round | What the testers found | Outcome |
|---|---|---|
| 1 | Fills stamped before the information (daily-open fallback); skipped rows that leaked holdout dates; drawdown measured from the wrong starting peak; a constant series giving a Sharpe near 1e16 (notes/PROGRESS.md, 02:40) | 5 of 5 lenses failed |
| 2 | Look-ahead lens passed. A hedge leg marked from the wrong day; early-close days; an unsorted month index; the hedge-ratio window; a false mismatch on weight-0 trades in the cross-check (notes/PROGRESS.md) | 4 lenses with 1 to 2 edge cases each. Led to the owner's five rulings |
| 3 | After the rules were built (575 tests passing): the exact-minute fill rule voided most real trades; the dev boundary was not inside `run_trades`; month gaps were not checked; the O(1) beta covered only one name (notes/PROGRESS.md, 05:12) | 2 passed, 4 failed |
| 4 | The cross-check could report PASS on a trade it never compared (NaN); one NaN poisoned the streaming window for good (notes/ENGINE_SPEC.md, note 8) | Both fixed |
| 5 | The streaming window stayed wrong after one large value passed through (note 9) | Fixed with an anchored design that the next round overturned |
| 6 | Six lenses. The same streaming-window flaw after bursts of outliers and level changes (note 10) | 5 passed with notes, the owner-rules lens failed; fixed by the exact-integer design (§4.2.5) |
| Final | Three lenses: look-ahead and accounting; calendar and cross-check; owner rules (tests/test_engine_final_*.py) | 3 of 3 passed with notes. Remaining items are pinned as expected failures (§4.6.4) |

**Test counts.** The 13 library and engine test files were run one at a time on 2026-10-03 (12:24 to 12:36 ET). Result: 1,393 passed, 1 skipped, 15 expected failures and 0 failed, out of 1,409 collected. The 10 older files give 994 passed, exactly the figure in docs/CHANGELOG.md and docs/STATUS.md, so that figure was evidently counted before the three files written by the final confirmation lenses were added. Those three add 399 passed. The one skipped test is a placeholder that skips by design once the real price file exists.

| File | Lens | Passed | Expected failures |
|---|---|---:|---:|
| tests/test_lib_core_smoke.py, test_lib_data_layer_smoke.py, test_lib_viz_bt_smoke.py | First-build smoke tests with hand-checked fixtures | 57 (+1 skipped) | 0 |
| tests/test_engine_lookahead.py | Look-ahead canaries (§4.6.2) | 98 | 0 |
| tests/test_engine_accounting.py | Hand-computed P&L | 90 | 0 |
| tests/test_engine_calendar.py | Sessions, early closes, daylight saving | 187 | 1 |
| tests/test_engine_metrics.py | Sharpe, drawdown, capacity curve | 175 | 0 |
| tests/test_engine_crosscheck.py | The backtrader cross-check | 81 | 2 |
| tests/test_engine_owner_rules.py | Rules 1 to 5 | 217 | 0 |
| tests/test_lib_rolling.py | O(1) rolling windows | 89 | 0 |
| tests/test_engine_final_lookahead_accounting.py | Final confirmation: look-ahead and accounting | 82 | 2 |
| tests/test_engine_final_calendar_crosscheck.py | Final confirmation: calendar and cross-check | 144 | 3 |
| tests/test_engine_final_owner_rules.py | Final confirmation: owner rules | 173 | 7 |
| **Total** | | **1,393** | **15** |

**The backtrader cross-check.** `src/lib/bt_crosscheck.py` re-runs every leg of every trade as an isolated one-position backtrader run (entry at the entry session's open, exit at the exit session's close, zero commission). It compares each trade's gross return with the engine's, on the same daily bars, the daily-open fill rule and zero costs. On a synthetic three-year, five-symbol, 24-trade Sleeve-A run (96 legs; `examples/synthetic_demo.py`) the largest per-trade difference is 4.0e-16 (4.025e-16 when re-run on 2026-10-03). That is rounding noise: a double keeps a 53-bit significand [11]. The check proves the engine's day-by-day arithmetic; it says nothing about fill realism or costs.

Building the demo exposed two bugs in the cross-check module itself. `PriceStore(minute=None)` silently loaded the real minute files into the engine's side of the comparison, giving per-trade differences up to about 0.63. And backtrader's default cash of 10,000 [18] rejected the entry order, so no fill was ever made (notes/ENGINE_SPEC.md, integration notes).

#### 4.6.2 Look-ahead canaries

A canary test builds a synthetic world, computes a result, then scrambles the data the computation is not allowed to see and asserts that the answer did not change by a single bit (tests/test_engine_lookahead.py; tests/test_engine_final_lookahead_accounting.py, whose test numbers a1 to a15b are used below). The prices are multiplied by random factors, so returns, opens, closes and volumes all change. The main canaries:

- Prices after a trade's exit session are scrambled, in both daily and minute data: the whole trades table and daily table must be bit-identical, for dollar and beta hedges (a1, a2).
- Every price and volume from the entry session `d0` onward is scrambled: the hedge ratio, the cost and the entry and exit dates must not move (a3). Beta, volatility and volume are also compared with a naive pandas recomputation over the sessions strictly before `d0` (a4).
- A sweep of 48 information times (the open, the close, 15:59, the 13:00 early close, weekends, daylight-saving weeks and 40 random times), with full and with 90%-sparse minute bars: no leg ever fills before the information time, every fill is before its session's close, and the trade books nothing before its own entry date (a5). An intraday release at 10:17 with no minute data fills at the next session's open, not the elapsed one (a6).
- The volatility-targeting scale at day t uses returns through t−1 only: perturbing day t and everything after leaves the earlier scales unchanged (a7).
- Holdout: scrambling every 2025 price leaves a dev run bit-identical (a10); removing every 2025 row changes no P&L number (a15b); a signal that arrives after the last dev close triggers no price lookup at all (a11); and the dev and holdout runs together partition the "all" run (a12).

#### 4.6.3 Real bugs the testing found

| Bug | What was wrong | Evidence and fix |
|---|---|---|
| Look-ahead in the daily-open fallback (round 1) | An intraday release with no usable minute bar was filled at the same session's open, which had already passed: a fill stamped before the information was public. | The fallback now rolls to the next session's open when the information is past the open (§4.2.3). Pinned by the 48-time sweep and test a6. |
| Holdout leak (rounds 1, 3, 4 and 6) | Skipped rows kept the entry date and fill source of holdout-period trades. "Dev" was keyed on the entry date, so a trade entered in December 2024 and exited in January 2025 completed on 2025 prices. The short-circuit looked at the information date rather than the earliest possible fill. A hedge leg that could only fill in January escaped the check. | Testers found 2025 prices leaking into five different jobs across the project (D20 in docs/DECISIONS.md). In the engine, fixed by the whole-window rule of §4.2.4; canaries a10 to a13. |
| Drawdown starting peak (round 1) | `drawdown_series` took the first day's equity as the first peak, so a loss on day 1 was not a drawdown. | Two −10% days then +5%: the trough is 0.81 of starting equity, a maximum drawdown of −19%; the buggy code reported −10% (tests/test_engine_metrics.py). The running peak is now at least the starting equity of 1.0. |
| Over-strict leg-fill check (round 3) | "Same moment" was first read as the same exact minute. A thin name's first Nasdaq bar often comes a few minutes after 09:30, so the rule voided 30% to 45% of real primary-spec trades. | On the real files it voided 34 of 51 Sleeve A, 21 of 51 Sleeve B (live) and 12 of 25 Sleeve C (20-day) trades after May 2018 (notes/ENGINE_SPEC.md, note 1), a sample-selection bias tied to one name's opening liquidity. The rule now compares session and source (decision D28). |
| Rolling-window drift (rounds 4 to 6) | The streaming window added every value to one running sum. A NaN (the first daily return always is one) poisoned it permanently. Once a large value had been added, later small values lost their low digits, and subtracting the large one back out could not restore them. | A 1e4 tick left the standard deviation off by 6e-9 for the rest of the stream; a 1e8 tick left it off by 7e-3, which is 35% of a 0.02 volatility (note 9). The anchored patch was wrong after bursts of outliers (up to 0.72 absolute error). The exact-integer design of §4.2.5 replaced it; its results equal Python's `statistics` module at every tick in the tests. |

Other fixes from the same rounds, each with a regression test:

- A year-on-year change on an index with a missing month silently compared against the wrong month. It is now an error.
- A UTC timestamp gave the engine the wrong calendar date after about 20:00 ET.
- A blank price inside a trade produced a NaN trade that vanished from the statistics. It is now an error.
- A constant series reported a Sharpe near 1e16 from floating-point noise. It is now NaN, and the guard is scale-free.
- A duplicate (ticker, date) price row counted twice in every window. It is now an error.
- A trade the store cannot price is skipped instead of aborting the run.

A data-side look-ahead of the same kind was found outside the engine: the University of Michigan sentiment series was assumed public 31 days after the start of the observation month, one day too early for two development months, and the lag was raised to 33 days (D25 in docs/DECISIONS.md).

#### 4.6.4 What is still open

Fifteen tests are marked as expected failures. Each documents a known, non-blocking gap, and because the marking is strict, a gap that is silently fixed or silently changes makes its test fail. In plain words:

| Open item | Effect |
|---|---|
| A signal on 2024-12-31 that cannot fill that day rolls to 2025-01-02. The engine reads that 2025 open to find out, then drops the trade; if a later leg has no data, a row with no dates and no P&L can appear in a dev table (4 tests) | Bookkeeping only. No P&L number changes (a15b) |
| A beta hedge with fewer than two earlier observations trades unhedged (hedge ratio 0), where the owner's rule 1 would argue for a skip (1 test) | Cannot occur in the sleeves' date range: every name has prices from before 2017 (RRR from 2016-04-27), the first information date (data/ohlcv_daily.csv) |
| `hold_days = 0` is skipped as `exit_before_entry` (1 test) | None: no sleeve uses it |
| The daily-open fallback rolls forward over a data gap with no limit, so a trade could fill years late (1 test) | Cannot occur in the same range, for the same reason |
| The batch window's variance of a constant non-zero window is about 1e-11 instead of 0 (1 test); the exact streaming window is not affected | Negligible: a constant return series does not occur |
| A renamed or missing price column is reported as missing price data instead of raising (4 tests) | Wrong error type, not a wrong number |
| The cross-check needs one padding session on each side of a trade; one skip-reason label is wrong; string timestamps with mixed daylight-saving offsets raise an error (3 tests) | Loud failures or labels, no wrong numbers |

The tests exercise accounting, timing and arithmetic on synthetic and hand-built data. They cannot say whether a first-minute fill, a close-of-day exit or the square-root impact term is realistic. That is the job of the cost model's sensitivities (§4.3) and the liquidity study (§4.4).

#### 4.6.5 Reproducibility

**Two trainers, one specification.** Training a model, bootstrapping a Sharpe ratio and computing the probability of backtest overfitting (PBO, §7.4) need thousands of repeated fits. Every model and heavy statistic was therefore written twice from one literal specification (notes/ML_SPEC.md): a NumPy reference (`src/ml/trainer_py.py`) and a C++ program using OpenMP (`cpp/ml_trainer/`). If two independent implementations of one specification disagree, one of them has a bug; this is differential testing [21]. Bit-level comparison is possible because the specification removes the freedom a floating-point program normally has:

- All sums are plain loops in index order. Floating-point addition is not associative: the sum (x+y)+z can differ from x+(y+z) [22]. NumPy's own sum may add in a different, pairwise order [23], so the Python reference does not call it on float arrays. Fused multiply-add is forbidden, and the C++ build passes `-ffp-contract=off`.
- One random-number generator, splitmix64 [24], with a stated way to draw an integer in a range.
- Linear systems are solved by Cholesky factorisation with loops in index order. Parallelism is only across independent fits, so the result does not depend on the number of threads.
- The only maths-library functions the models call are `exp` and `log1p`, in the logistic regression. The platform libraries of the two languages differ in the last bit for some inputs, so both trainers use the specification's own `det_exp` and `det_log1p`, written as the same sequence of additions, subtractions, multiplications and divisions, which every IEEE-754 machine rounds identically.
- Every place where two correct readings exist is pinned down: tie-breaking in tree splits, the parenthesisation of a prediction, the 31-step line search of the logistic fit, and what a non-finite feature means. Five integration passes are recorded in sections 7 to 11 of the specification.

**Result.** The table results/tables/ml_py_vs_cpp.csv, regenerated on 2026-10-03 at 12:52 at the comparison's quick size of 60 rows, has 17 cases (ridge, elastic net and logistic regression with and without inner cross-validation, a separable logistic case, boosted trees, block bootstrap, PBO and the permutation test). All pass, and every maximum absolute difference is 0.0: the two outputs are identical to the last bit. The previous generation of the table (09:23, 156 rows) still showed differences up to 1.2e-11 on the logistic-regression coefficients. Finding the cause took three steps (notes/ML_SPEC.md, section 11):

- The two trainers multiplied the logistic Hessian's products in a different order.
- The platform maths libraries (Microsoft's for Python, MinGW's for C++) return a different last bit for 0.5% of `exp` inputs and 21% of `log1p(exp(−|t|))` inputs, measured on 200,000 inputs each. The logistic fit's line search decides its step by comparing two almost equal numbers, so those last bits flipped steps. Over 107 fuzz cases the C++ answer differed from the reference by more than 1e-9 in 20 cases before the Hessian fix and in 17 after it (worst 1.9e-8).
- The intercept was added to a prediction at a different point in the sum.

After the three fixes all 107 cases agree exactly. The price is speed in Python: the plain-Python logistic walk-forward is about 1.6 times slower (3.1 s to 5.1 s for 156 monthly rows by 10 features). One exception is documented. `pbo` still takes the logarithm in its logit values from each language's own library, and the two differ by one unit in the last place for some inputs once 22 or more strategies are compared; the PBO value itself, a count of values at or below zero, is exact because a logarithm never changes sign (section 12; §7.3).

A related defect is also fixed. Before, all five probes of the C++ commands exited with status 0 after the output pipe hung up, leaving a truncated result file; now all five exit with status 1 and a message that the file is incomplete (section 11).

A third check compares the from-scratch ridge, elastic-net and logistic fits with scikit-learn [25] and statsmodels [26] (tests/test_ml_numerics.py). The eight ML test files hold 1,118 tests (collected on 2026-10-03; not re-run here because the trainer was still being changed). Section 7.2 gives the speed comparison. [PENDING: the independent re-tests of these trainer fixes, and a full-size re-run of the 17-case table.] The table is regenerated by a background job, so a frozen copy of the earlier generation quoted in section 7 is kept in results/thesis_snapshot/.

**A memory guard, after one crash.**

- *What happened.* At 06:56 on 2026-10-03 Windows ran out of committed memory (48.47 of 48.50 GB). Two agent scripts held 16.3 GB (a benchmark of the 100,000-permutation test) and 9.8 GB (an ADS-B visit build) on top of about ten test runs. The desktop manager, Discord, Lenovo Vantage and VS Code died, and all eight running workflows stopped. The machine was not rebooted (docs/incidents/2026-10-03_memory_crash.md).
- *The guard.* `src/_memguard.py` (decision D31), installed by `src/__init__.py`, puts every Python process that imports `src` in a Windows job object [27] with two limits: 4 GB of committed memory per process and 8 GB for the process and all its children together (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `JOB_OBJECT_LIMIT_JOB_MEMORY` [28]). Child processes, including joblib workers and the C++ trainer, inherit the job [27]. A job nested inside another can only be stricter than its parent [29], so a child cannot raise a cap. A script that reaches its cap gets an ordinary `MemoryError`, and the rest of the machine keeps running. The two culprit scripts were rewritten to stream their data.
- *Tests.* The guard has 46 tests; in a run on 2026-10-03, 43 passed and 3 were expected failures, all three about the guard's status report in nested cases and not about enforcement (tests/test_memguard.py).
- *Limits.* A script that never imports `src` is unprotected, and a C++ program that runs out of memory exits with an error code instead of a Python exception.
- *Damage check.* Six independent auditors found that all 3,974 parquet, 156 CSV and 52 JSON files still parse, that `data/model_data.csv` is byte-identical to its backup, and that the loss was one Databento request costing $0.000374 (results/crash_audit/REPORT.md).

**A second incident, found by the owner.** At 12:06 the owner saw the CPU near 95% with nothing else open (docs/incidents/2026-10-03_cpu_orphans.md).

- *Cause.* An orphaned `find /` had been started at 07:05 by an audit agent to look for one file. Its shell died but the search kept crawling the disk for five hours, 4.4 CPU-hours in all. Fifty-five log watchers (`tail -f` piped to `grep`) had also outlived their shells, and a resumed workflow was re-verifying four items that had already passed.
- *Fix.* The orphans were killed and the redundant re-verification stopped. Decision D41 forbids whole-disk searches, requires each agent to stop every background process and watcher it starts, and requires an orphan sweep and a per-process CPU sample before work resumes.

**Release calendars and data lineage.**

- *The timing is data, not code.* `data/ngcb_release_dates.csv` has one row per month with the URL of the source PDF. `data/release_calendar.csv` holds the four public dates per month used by the sleeves. `python -m src.step0e_release_dates` rebuilds both and caches the downloaded PDFs under `data/raw/ngcb/press/`. The archive page's own "Released" column gives only a month and has at least one labelling slip (described in the script's header), which is why the date is read from the PDF.
- *Independent check.* A tester (tests/test_step0_release_dates.py, 21 tests, all passing on 2026-10-03) recomputed the calendar columns with `pandas_market_calendars` [10], re-read every release date from the PDF text with a different extraction method, and re-downloaded five months from the NGCB site (2017-05, 2020-03, 2024-10, 2024-11 and 2026-08). The 2024-10 date was also matched to newspaper coverage dated 2024-12-04. The sleeve builders have 68 tests, all passing on 2026-10-03 (tests/test_sleeves.py, test_sleeves_review.py).
- *Experiment trail.* `results/runs.csv` is append-only (`log_run` never deletes a row, `src/lib/runlog.py`). Every Databento pull is priced with `get_cost` first and logged (`data/raw/databento/spend_log.csv`; $16.05 of the $125 budget spent, docs/STATUS.md). Results quoted in the thesis are frozen with their sha256 in `results/thesis_snapshot/MANIFEST.md`. Keys are read only from the environment, `.env` or `credentials.json`, and never printed.

To rerun the checks (from the project root, one command at a time):

```
python -m src.step0e_release_dates                      # rebuild the release calendar (rewrites two data files)
python -m pytest tests/test_engine_lookahead.py -q      # one test file per command
python -m examples.synthetic_demo                       # engine demo plus backtrader cross-check
python -m pytest tests/test_memguard.py -q              # memory-guard tests
python -m src.check_citations docs/thesis_sections/methods_engine_verification.md --links
```

#### 4.6.6 The trading bot and the 2024 replay demo (design only)

The owner asked that the trading bot have "the usual pnl positions considers fees the model etc" (notes/OWNER_DIRECTIVES.md, 01:05). Its design, in `src/lib/ledger.py` and `src/bot/`, follows from one rule: the bot and the backtest share one source of truth.

- **Ledger.** `src/lib/ledger.py` rebuilds the engine's trades at share level: a fills blotter (shares rounded toward zero, with the residual cash noted, and fees split into commission, spread and impact), positions per session, and a daily account (cash, exposure, realised and unrealised P&L, fees, borrow, dividends, drawdown). Its reconciliation test requires that the change in equity equal cumulative net P&L, and that the share-level result match the engine's daily net P&L apart from the share-rounding residual and a stated difference in how dividends are booked (notes/ENGINE_SPEC.md, "ENGINE v2 ADDENDUM").
- **Signals.** `target_positions(as_of_ts, snapshot, model)` in `src/bot/strategy.py` is a pure function that calls the same sleeve builders as the backtest, so a trade it holds is a trade the backtest would have opened at the same time with the same weight. It applies the engine's rule 1 (a trade the backtest would skip is not taken) and fixes a trade's share count once, from its own information time, so an open trade is never re-sized.
- **Execution.** `PaperBroker` applies the same `CostModel`. In a replay it fills at the backtest's own entry price (the next one-minute bar open, with the daily-open fallback) and exits at the close; in paper mode it fills at the last published close, and never at a price printed before the signal. In paper mode it enforces risk limits: gross exposure at most 4 times base notional, a per-name cap of 2 times, and no new entries on stale data. A replay prints the limits but does not enforce them, because the backtest has none. A daily-loss kill-switch exists only as an unenforced placeholder (`RiskLimits` in `src/lib/ledger.py`).
- **Parity test.** `python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31` replays the 2024 development year day by day as if live, then compares the replay with a ledger built from the official backtest result: fill by fill, end-of-session holding by holding, and net P&L. A look-ahead in the live path would show up as a mismatch. The bot holds one position per stock, so orders from different sleeves at the same moment net into one, and the backtest's per-trade fills are netted the same way before the comparison. Netting also means the bot's fees and borrow differ from the per-trade backtest books by design. A replay window that ends after 2024-12-31 is refused (D20, D37).
- **Locks.** Paper mode is locked after 2024-12-31: no signal is computed, no order placed and no ledger written until the owner is ready for actual paper trading (D37). Live mode refuses to send an order unless the flag `--i-understand-real-money` and broker credentials are both present, and the order-routing function is a stub; this project's automation never sets them.

When docs/STATUS.md was written (11:25) the ledger and the replay had been exercised only on synthetic data and a stand-in engine. A first replay on real 2024 prices has since been produced by the final wave (draft in docs/DEMO.md); its numbers are not quoted here until the bot's review passes. The ledger and bot test files hold 139 tests (collected on 2026-10-03; not re-run here because the bot's files were still being edited). Three review findings were being fixed at the time of writing: a paper fill priced off a close printed before the signal, a model that re-sizes open trades mid-hold, and a live-mode gate that booked paper fills (notes/RESUME.md). [PENDING: the 2024 replay on real prices, with the parity verdict, the reconciliation residual, the size of the netting effect on costs and the demo output (a draft is in docs/DEMO.md; not final until the bot's review passes); the final bot review and its re-test.]

## References

Each entry carries an HTML comment (invisible when rendered) with its existing id in docs/THESIS.md or in docs/thesis_sections/execution_liquidity.md (E-numbers), where it has one, and a short quotation that was checked on the page on 2026-10-03. Project files are cited by path in the text; they are internal records and have no URL by design.

[1] McKinney, W. (2010). "Data Structures for Statistical Computing in Python." *Proceedings of the 9th Python in Science Conference*, 56–61. DOI: 10.25080/Majora-92bf1922-00a, `https://doi.org/10.25080/Majora-92bf1922-00a`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 39 (the DOI/URL is added here; the thesis entry has none). evidence: the DOI resolves to the SciPy Proceedings page titled "Data Structures for Statistical Computing in Python". -->

[2] backtrader (Daniel Rodriguez), open-source Python backtesting library, version 1.9.78.123 as installed in this project (`pip show`, 2026-10-03), `https://github.com/mementum/backtrader`. Accessed 2026-10-03.
<!-- existing id: E4(a) in docs/thesis_sections/execution_liquidity.md; docs/THESIS.md ref 43 (backtrader part). evidence: repository description "Python Backtesting library for trading strategies."; README "Live Trading and backtesting platform written in Python." -->

[3] yfinance 1.7.0 (Ran Aroussi), unofficial Yahoo! Finance client, as installed in this project (`pip show`, 2026-10-03); source of the daily prices and consolidated daily volume in `data/ohlcv_daily.csv`. `https://github.com/ranaroussi/yfinance`. Accessed 2026-10-03.
<!-- existing id: E4(b) in docs/thesis_sections/execution_liquidity.md; docs/THESIS.md ref 43 (yfinance part). evidence (README): "yfinance is not affiliated, endorsed, or vetted by Yahoo, Inc. It's an open-source tool that uses Yahoo's publicly available APIs, and is intended for research and educational purposes." -->

[4] Databento, `XNAS.ITCH` (Nasdaq TotalView-ITCH), `ohlcv-1h`/`ohlcv-1m` schemas, MGM/WYNN/RRR/BYD/CZR/LVS/SPY, 2018-05-01..2026-09-30. `https://databento.com/datasets/XNAS.ITCH`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 13; E18 in execution_liquidity.md. evidence (page source): "Nasdaq TotalView-ITCH is a proprietary data feed that disseminates full order book depth and last sale data from the Nasdaq stock market (XNAS)"; structured data "temporalCoverage":"2018-05-01/.."; schemas include ohlcv-1m and ohlcv-1h. -->

[5] Federal Aviation Administration, Air Traffic Organization. *OPSNET (Operations Network), Airport Operations Standard Report*. `https://aspm.faa.gov/opsnet/sys/` (redirects to the ASPM home page); program page `https://www.aspm.faa.gov/opsnet/sys/main.asp`. Facility-level report ("OPSNET Report.pdf," LAS/HND/VGT/TEB/PBI daily) and national all-facility report ("OPSNET Report all planes.pdf"), owner-downloaded 2026-10-02. U.S. Government public data. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 1 (exact entry; the program-page URL is added). evidence (page "The Operations Network (OPSNET)", HTTP 200 for a client that keeps cookies; a bare HEAD request answers 503): "The Operations Network (OPSNET) is the official source of FAA air traffic operations and delay data. Daily Operations Data is available from FY 1990 through yesterday. Daily Delay Data is available from FY 2000 through yesterday. Although operations and delay data are available through yesterday, they are not publicly accessible until after the 20th of the next month."; "Public Access (finalized data only)". -->

[6] Nevada Gaming Control Board (NGCB), "Abbreviated Revenue Release (ARR)" archive page: one press-release PDF per month, each with a "Release:" date line. `https://www.gaming.nv.gov/about-us/abbreviated-revenue-release-arr/`. Accessed 2026-10-03.
<!-- existing id: docs/SOURCES.md section 1 ("NGCB - Abbreviated Revenue Release schedule"); the separate "Gaming Revenue Information" page is docs/THESIS.md ref 5. evidence (page): "The Abbreviated Revenue Release is a two-page document reflecting total gaming revenues (win) and percentage fee collections generated by nonrestricted licensees for the report month and comparative data for the same month year ago." Cached PDFs (data/raw/ngcb/press/pdfs/): 2024-10.pdf "Release: December 4, 2024 / October 2024"; 2024-11.pdf "Release: January 9, 2025 / November 2024". -->

[7] Federal Aviation Administration, Air Traffic Organization. *TFMSC (Traffic Flow Management System Counts), Airport report*. `https://www.aspm.faa.gov/tfms/sys/Airport.asp`. LAS/HND/VGT daily, 2015-01-01..2026-08-31 (`TFMSC-Report-98189.xls`, owner-downloaded 2026-10-02); control-airport pull pending an authenticated FAA ASPM account login (`docs/data/tfmsc_manual_download.md`). Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 2 (exact entry). evidence (page, HTTP 200 for a client that keeps cookies; a bare HEAD request is redirected in a loop): heading "Traffic Flow Management System Counts > Airport View" with the report form ("Select Airports", "Please use option buttons above to specify your report criteria, and then click Run."). The cited data are the owner's download. -->

[8] Federal Aviation Administration, ASPM Help: "TFMSC" (section "Data Sources and Update Cycle"), `https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html`; "TFMSC Manual", `https://www.aspm.faa.gov/aspmhelp/index/TFMSC_Manual.html`; and the TFMSC main page with its monthly-update notices, `https://www.aspm.faa.gov/tfms/sys/main.asp`. Accessed 2026-10-03.
<!-- evidence (help page): "Data for each month are made available to the TFMSC data access system within 31 days after the end of the month."; also "... within 30 days after the end of the month, i.e., June data are available no later than August 1."; "TFMSC data are typically not modified or updated after the monthly files are received, except in the rare case of the discovery of a significant problem with the data files." Manual: "Data for each month are made available to the TFMSC data access system approximately 10 days after the end of the month."; "Data are updated once a month (approximately on the 3rd week of the month for the prior month)." Main page notices dated 09/21/2026 and 09/19/2026 (three): "ASPM ETMSCounts System Monthly Update - The ASPM ETMSCounts System is Updated with last month`s data." -->

[9] New York Stock Exchange, "Holidays & Trading Hours," `https://www.nyse.com/markets/hours-calendars`. Accessed 2026-10-03.
<!-- existing id: docs/SOURCES.md section 1 ("NYSE - Holidays & Trading Hours"); cited in src/lib/calendar.py. evidence (page, covers 2026-2028 only): "Core Trading Session: 9:30 a.m. to 4:00 p.m. ET"; "Each market will close early at 1:00 p.m. (1:15 p.m. for eligible options) on Friday, November 27, 2026, Friday, November 26, 2027, and Friday, November 24, 2028 (the day after Thanksgiving)"; "... on Thursday, December 24, 2026." -->

[10] pandas_market_calendars 5.4.0 (rsheftel and contributors), exchange calendars for pandas, as installed in this project (`pip show`, 2026-10-03), `https://github.com/rsheftel/pandas_market_calendars`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 43 (pandas_market_calendars part). evidence: repository description "Exchange calendars to use with pandas for trading applications". -->

[11] Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations," chapter 15 of *The Python Tutorial* (Python 3 documentation), `https://docs.python.org/3/tutorial/floatingpoint.html`. Accessed 2026-10-03.
<!-- evidence: "floats are approximated using a binary fraction with the numerator using the first 53 bits starting with the most significant bit and with the denominator as a power of two. In the case of 1/10, the binary fraction is 3602879701896397 / 2 ** 55"; "float.as_integer_ratio() method expresses the value of a float as a fraction"; "Since the ratio is exact, it can be used to losslessly recreate the original value". -->

[12] Python Software Foundation, CPython 3.13 source, `Lib/statistics.py` (functions `stdev` and `_float_sqrt_of_frac`), `https://github.com/python/cpython/blob/3.13/Lib/statistics.py`; background: "Improve accuracy of stdev functions in statistics," GitHub issue #90034 (formerly bpo-45876, closed 2021-11-27), `https://github.com/python/cpython/issues/90034`. Accessed 2026-10-03.
<!-- evidence (source file as served by raw.githubusercontent.com, branch 3.13): `_float_sqrt_of_frac` - "Square root of n/m as a float, correctly rounded."; `_integer_sqrt_of_frac_rto` - "Square root of n/m, rounded to the nearest integer using round-to-odd."; "For 53 bit precision floats, the bit width used in _float_sqrt_of_frac() is 109."; `stdev` ends with "return _float_sqrt_of_frac(mss_numerator, mss_denominator)". -->

[13] Databento, Inc., "What are market data schemas?", Databento Blog (published 2023-07-26), `https://databento.com/blog/market-data-schemas`. Accessed 2026-10-03.
<!-- existing id: E5 in docs/thesis_sections/execution_liquidity.md. evidence: "TBBO provides individual trade events combined with the best bid and offer (BBO) immediately preceding each trade." -->

[14] Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., & Bouchaud, J.-P. (2011). "Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X*, 1, 021006. DOI: 10.1103/PhysRevX.1.021006; preprint and abstract `https://arxiv.org/abs/1105.1694`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 21; E7 in execution_liquidity.md. evidence (arXiv abstract, v3): "We propose a dynamical theory of market liquidity that predicts that the average supply/demand profile is V-shaped and vanishes around the current price." ... "the anomalously small local liquidity induces a breakdown of linear response and a diverging impact of small orders, explaining the "square-root" impact law, for which we provide additional empirical support." -->

[15] Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018). *Trades, Quotes and Prices: Financial Markets Under the Microscope.* Cambridge University Press. DOI: 10.1017/9781316659335, `https://doi.org/10.1017/9781316659335`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 22; E8 in execution_liquidity.md. evidence (Cambridge Core contents list): Part V "Price Impact" - "11 - The Impact of Market Orders" (pp 208-228) and "12 - The Impact of Metaorders" (pp 229-244). -->

[16] Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). "Direct Estimation of Equity Market Impact." *Risk*, 18(7). Working-paper version of 10 May 2005 (original version 20 December 2004), `https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 23 (working-paper URL added, as the final-wave TODO asks; the Risk page range is omitted because it is not independently verified, as in E16); E16 in execution_liquidity.md. evidence (abstract, read with pdftotext): "We analyse a large data set from the Citigroup US equity trading desks" ... "We reject the common square-root model for temporary impact as function of trade rate, in favor of a 3/5 power law across the range of order sizes considered." -->

[17] Frazzini, A., Israel, R., & Moskowitz, T. J. (2018). "Trading Costs." AQR Capital Management working paper, `https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 46; E17 in execution_liquidity.md. evidence (page dated August 23, 2018): "Using $1.7 trillion of live trade execution data from a large institutional money manager across 21 developed equity markets over a 19-year period, ..." and "We find actual trading costs to be an order of magnitude smaller than previous studies suggest". -->

[18] backtrader project documentation (backtrader is by Daniel Rodriguez), "Broker," backtrader.com (n.d.), `https://www.backtrader.com/docu/broker/`. Accessed 2026-10-03.
<!-- existing id: E1 in docs/thesis_sections/execution_liquidity.md. evidence (raw page text): "Market: to be executed with the 1st tick of the next bar (namely the open price)"; "cash (default: 10000): starting cash"; "checksubmit (default: True) check margin/cash before accepting an order into the system"; "With the default None orders will be completely executed in a single shot"; "slip_perc (default: 0.0)"; "slip_fixed (default: 0.0)". -->

[19] backtrader project documentation, "Broker - Volume Filling - Fillers," backtrader.com (n.d.), `https://www.backtrader.com/docu/filler/`. Accessed 2026-10-03.
<!-- existing id: E2 in docs/thesis_sections/execution_liquidity.md. evidence (raw page text): "The backtrader broker simulation has a default strategy when it comes to using volume for order execution: Ignore volume. This is based on 2 premises: Trade in markets liquid enough to fully absorb buy/sell orders in one go ..."; FixedBarPerc: "perc (default: 100.0) ... Percentage of the volume bar to use to execute an order". -->

[20] backtrader project documentation, "Broker - Slippage," backtrader.com (n.d.), `https://www.backtrader.com/docu/slippage/slippage/`. Accessed 2026-10-03.
<!-- existing id: E3 in docs/thesis_sections/execution_liquidity.md. evidence (raw page text): "slip_perc (default: 0.0) Percentage in absolute termns (and positive) that should be used to slip prices up/down for buy/sell orders"; "slip_fixed (default: 0.0)"; example "cerebro.broker = bt.brokers.BackBroker(slip_perc=0.005) # 0.5%". -->

[21] McKeeman, W. M. (1998). "Differential Testing for Software." *Digital Technical Journal*, 10(1), 100–107. Internet Archive copy of the original PDF: `https://web.archive.org/web/20170313215340id_/http://www.hpl.hp.com/hpjournal/dtj/vol10num1/vol10num1art9.pdf` (the original hpl.hp.com address no longer resolves). Accessed 2026-10-03.
<!-- evidence (abstract, read with pdftotext): "Differential testing, a form of random testing, is a component of a mature testing technology for large software systems." ... "Differential testing requires that two or more comparable systems be available to the tester." ... "If (we might say when) the results differ ... the tester has a candidate for a bug-exposing test." -->

[22] Goldberg, D. (1991). "What Every Computer Scientist Should Know About Floating-Point Arithmetic." *ACM Computing Surveys*, 23(1), 5–48. DOI: 10.1145/103162.103163. Edited reprint: `https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html`. Accessed 2026-10-03.
<!-- evidence (reprint): "Due to roundoff errors, the associative laws of algebra do not necessarily hold for floating-point numbers. For example, the expression (x+y)+z has a totally different answer than x+(y+z) when x = 10^30, y = -10^30 and z = 1 (it is 1 in the former case, 0 in the latter)." (the page typesets the powers as superscripts). Bibliographic record (ACM Computing Surveys 23(1), 5-48, March 1991) checked against Crossref, `https://api.crossref.org/works/10.1145/103162.103163`. -->

[23] NumPy developers, `numpy.sum`, NumPy v2.5 Manual, `https://numpy.org/doc/stable/reference/generated/numpy.sum.html`. Accessed 2026-10-03.
<!-- evidence: "For floating point numbers the numerical precision of sum (and np.add.reduce) is in general limited by directly adding each number individually to the result causing rounding errors in every step. However, often numpy will use a numerically better approach (partial pairwise summation) leading to improved precision in many use-cases." -->

[24] Vigna, S. (2015). `splitmix64.c`, public-domain reference implementation of the SplitMix64 generator, `https://prng.di.unimi.it/splitmix64.c`. Accessed 2026-10-03.
<!-- evidence (file comment): "This is a fixed-increment version of Java 8's SplittableRandom generator ... It is a very fast generator passing BigCrush"; the constants 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 and 0x94d049bb133111eb and the shifts 30, 27 and 31 are those of notes/ML_SPEC.md section 0. -->

[25] Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12, 2825–2830. `https://jmlr.org/papers/v12/pedregosa11a.html`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 41 (URL added). evidence: the page is the JMLR record titled "Scikit-learn: Machine Learning in Python". -->

[26] Seabold, S., & Perktold, J. (2010). "statsmodels: Econometric and statistical modeling with python." *Proceedings of the 9th Python in Science Conference*. DOI: 10.25080/Majora-92bf1922-011, `https://doi.org/10.25080/Majora-92bf1922-011`. Accessed 2026-10-03.
<!-- existing id: docs/THESIS.md ref 42 (DOI added). evidence: the DOI resolves to the SciPy Proceedings page titled "Statsmodels: Econometric and Statistical Modeling with Python". -->

[27] Microsoft, "Job Objects," Win32 apps, Microsoft Learn, `https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects`. Accessed 2026-10-03.
<!-- evidence: "A job object allows groups of processes to be managed as a unit." ... "After a process is associated with a job, by default any child processes it creates using CreateProcess are also associated with the job." -->

[28] Microsoft, "JOBOBJECT_EXTENDED_LIMIT_INFORMATION structure (winnt.h)," Win32 apps, Microsoft Learn, `https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information`. Accessed 2026-10-03.
<!-- evidence: ProcessMemoryLimit - "... JOB_OBJECT_LIMIT_PROCESS_MEMORY value, this member specifies the limit for the virtual memory that can be committed by a process."; JobMemoryLimit - "... JOB_OBJECT_LIMIT_JOB_MEMORY value, this member specifies the limit for the virtual memory that can be committed for the job." -->

[29] Microsoft, "Nested Jobs," Win32 apps, Microsoft Learn, `https://learn.microsoft.com/en-us/windows/win32/procthread/nested-jobs`. Accessed 2026-10-03.
<!-- evidence: "The effective limit for child job can be more restrictive than the limit of its parent, but it cannot be less restrictive." and "Effective limits are enforced for priority class, affinity, commit charge, per-process execution time limit, scheduling class limit, and working set minimum and maximum." -->

