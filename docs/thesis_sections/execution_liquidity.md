
# Methodology — Execution, Costs and Liquidity

*Draft section, to be merged into `docs/THESIS.md` as its methodology section on execution, costs and
liquidity (see §4.3 and §4.4 of the current draft). Citation markers in this file are local,
`[E1]`–`[E20]`, numbered independently of the main thesis's `[1]`–`[n]` sequence so that the merge step can
renumber them into the single running list without collisions. Every external, checkable fact below carries
one of these markers, and every marker is defined in the list of local references at the end with its author
or publisher, year, title, URL or DOI, and access date.
This project's own records (`notes/ENGINE_SPEC.md`, `docs/DECISIONS.md`, `notes/ANALYSIS_PLAN.md`,
`notes/OWNER_DIRECTIVES.md`, `docs/data/liquidity_sources.md`, and the scripts and data files named in the
text) are cited by file path where they are used and listed at the end; they are internal records, not
external sources, and have no URL by design. Text of the form `{{RESULT: ...}}` marks a number that does not
exist yet and must be filled from the results files, never estimated.*

## 1. How the owner's backtrader starter fills orders

The owner's starter backtest, `_framework/gqh-webull-backtrader-starter/examples/backtest/main.py`, builds a
bare `bt.Cerebro()` in `run_backtest()` (line 342) and configures the broker with exactly one call,
`cerebro.broker.setcash(100000.0)` (line 367). It installs no volume filler, no slippage model and no
commission scheme. It also registers a position sizer, `cerebro.addsizer(bt.sizers.FixedSize, stake=10)`
(line 365). That sizer only supplies a default order size when a strategy calls `buy()` or `close()` without
one; the file's own comment (lines 361–364) says that strategies passing an explicit size, such as
`order_target_percent`, never consult it. It is unrelated to the volume fillers: backtrader has two different
classes called `FixedSize`, the sizer `bt.sizers.FixedSize` and the filler `bt.broker.fillers.FixedSize`
[E2][E4], and `main.py` uses only the first. The installed backtrader is version 1.9.78.123 [E4].

With no further configuration, Cerebro uses backtrader's default broker, `bt.brokers.BackBroker` [E1][E4].
Its documentation describes a market order as "to be executed with the 1st tick of the next bar (namely the
open price)" [E1], and its `filler` parameter defaults to `None`: "With the default None orders will be
completely executed in a single shot" [E1]. The filler documentation names the default strategy "Ignore
volume" and gives its premise: "Trade in markets liquid enough to fully absorb buy/sell orders in one go" [E2].
Slippage is off by default as well: `slip_perc` and `slip_fixed` both default to 0.0 [E1][E3], and slippage is
switched on by constructing the broker with one of them set or by calling `set_slippage_perc()` or
`set_slippage_fixed()` [E3]. `main.py` does neither.

What the default does limit is cash, not volume. `BackBroker`'s `checksubmit` parameter defaults to True and
is described as "check margin/cash before accepting an order into the system" [E1]. Listing 1 below (eight
1-minute bars with 10 shares of volume each, the same $100,000 of cash as `main.py`, and an otherwise default
broker) shows both halves of the behaviour. A 900-share market buy, worth $90,720 at the last close and ninety
times the volume traded in the bar, is completed in full at the next bar's open. A 1,000-share buy, worth
$100,800 at the last close, and a 100,000-share buy are rejected outright with status Margin. An order that
the account's cash can pay for therefore fills entirely, however large it is relative to the volume traded in
the bar, and an order the cash cannot pay for is rejected rather than shrunk or partly filled. The project met
the same rejection in its own cross-check against backtrader, where a default $10,000 account could not fund
an order of roughly $14,000 (`notes/ENGINE_SPEC.md`, "Integration notes", item 2).

Backtrader provides the tools to relax this, and the starter does not use them. A volume filler is attached
with `cerebro.broker.set_filler(...)` [E2]. `FixedSize` caps the executed size at a maximum number of shares,
with the bar's actual volume as a further limit if smaller; `FixedBarPerc` uses a percentage of the bar's
volume (default 100.0); and `BarPointPerc` spreads the bar's volume uniformly over its high–low range in steps
of `minmov` and uses `perc` percent of the volume allocated to the execution price [E2]. The last line of
Listing 1 shows the effect of a filler: with `FixedBarPerc(perc=10)` against a bar of 10 shares, a 100-share
order is filled one share per bar instead of all at once.

```python
import pandas as pd
import backtrader as bt                                   # 1.9.78.123


def run(size, filler=None):
    idx = pd.date_range("2024-01-02 09:30", periods=8, freq="1min")
    opens = pd.Series([100 + 0.5 * i for i in range(8)], index=idx)
    bars = pd.DataFrame({"open": opens, "high": opens + 1.0, "low": opens - 1.0,
                         "close": opens + 0.8, "volume": 10})   # only 10 shares trade per bar
    log = []

    class Buy(bt.Strategy):
        def __init__(self):
            self.sent = False

        def next(self):
            if not self.sent:
                self.sent = True
                self.buy(size=size)                        # one market order, explicit size

        def notify_order(self, order):
            log.append((bt.Order.Status[order.status], order.executed.size, order.executed.price))

    cerebro = bt.Cerebro()                                 # default BackBroker
    cerebro.adddata(bt.feeds.PandasData(dataname=bars))
    cerebro.addstrategy(Buy)
    cerebro.broker.setcash(100000.0)                       # the only broker setting in main.py
    if filler is not None:
        cerebro.broker.set_filler(filler)
    cerebro.run()
    return log


for n in (900, 1000, 100000):
    print(n, "shares:", run(n)[-1])
partials = [e for e in run(100, bt.broker.fillers.FixedBarPerc(perc=10)) if e[0] == "Partial"]
print("100 shares, FixedBarPerc(perc=10):", partials[:2])

# Output (backtrader 1.9.78.123):
# 900 shares: ('Completed', 900, 100.5)
# 1000 shares: ('Margin', 0, 0.0)
# 100000 shares: ('Margin', 0, 0.0)
# 100 shares, FixedBarPerc(perc=10): [('Partial', 1.0, 100.5), ('Partial', 2.0, 100.75)]
```

*Listing 1. Default `BackBroker` behaviour with `main.py`'s cash setting. The fill price of 100.5 is the open
of the bar after the order was submitted (the submission bar closed at 100.8). In the last line the second
number is the cumulative executed size and the third the average price so far.*

The starter therefore exercises the unlimited-liquidity path that backtrader itself makes optional. That is
a configuration choice in `main.py`, independent of the granularity of the data fed to it. It answers the
owner's question of whether the unlimited-liquidity assumption comes from the simulator or from having only
1-minute candles (`notes/OWNER_DIRECTIVES.md`, entry at about 05:50): it comes from the simulator.

## 2. What 1-minute bars can and cannot represent

A 1-minute OHLCV bar (open, high, low, close and total volume) compresses every trade of the minute into five
numbers. That is enough to build a participation-capped, VWAP-style execution model: split an order across
successive minutes, take at most a fixed fraction of each minute's traded volume, and compute the
volume-weighted average price over the minutes used (§4 describes this project's version). It is also enough,
together with a companion quote feed, to measure realised spreads. Databento's `tbbo` schema provides
"individual trade events combined with the best bid and offer (BBO) immediately preceding each trade" [E5],
and this project uses it for its measured half-spreads (`data/half_spread.csv`, §4).

What a bar cannot represent is the state of the book at any instant inside the minute: how many shares rested
at the best bid and offer, how many price levels deep the book was, and how quickly a large order arriving at
one instant would have used it up. Databento's `trades` schema ("every individual trade event, providing a
comprehensive record of executed trades" [E5]) and its MBP-10 book schema (§3) exist to fill that gap, and an
OHLCV bar discards the information when the minute closes. A bar-based participation cap is therefore a
reasonable model of how an order would be worked over time, but it cannot say whether the book held enough
displayed size to absorb a given clip at a given instant. That question needs order-book data (§3).

## 3. What full order-book data adds, and its own limits

Databento defines its 10-level market-by-price schema, MBP-10, as: "Every order book event across the top ten
price levels, keyed by price, including every trade and change to aggregate market depth, with total size and
order count at each level. Often called L2 data." [E6] At any instant it shows how many shares, and how many
separate orders, rest at each of the ten best prices on each side. That is a large step up from a 1-minute
bar: it answers how much displayed size is there right now, instead of only how much traded over the last
60 seconds. It has two limits of its own, and both matter for sizing.

**First limit: a recorded book is static.** It cannot show how the book would have responded to the
strategy's own order, or how other participants would have reacted to an order that was never sent. Walking a
recorded book to price a hypothetical order (§4) assumes that every resting order stays where it is while the
order consumes the levels one by one. That is a reasonable approximation for a small order and a doubtful one
for a large order, which is the regime the impact literature addresses. Tóth et al. (2011) propose a
dynamical theory of market liquidity that, in their abstract's words, "predicts that the average
supply/demand profile is V-shaped and *vanishes* around the current price" (italics in the original). Their
theory accounts for the fact that "large metaorders have to be fragmented in order to be digested by the
liquidity funnel," and for the "square-root" impact law, through an "anomalously small local liquidity" [E7].
This project's reading, which is not a quotation, is that a snapshot of displayed depth at the touch is a poor
guide to what a large order that is worked over time will cost. Bouchaud, Bonart, Donier and Gould (2018)
cover limit order books (chapters 3 and 4) and the impact of market orders and of metaorders (Part V,
chapters 11 and 12) in textbook form [E8].

Kyle (1985) is the foundational reason to measure order size against market depth rather than in absolute
terms [E9]. In his model an insider, random noise traders and competitive market makers trade in a sequence
of auctions: the traders submit quantities, the market makers see only the combined order flow, and prices and
quantities are linear functions of what each party observes. The model has no displayed order book. Kyle
measures the depth of the market by the reciprocal of a liquidity parameter, λ, the price impact per unit of
order flow, and writes that "Market depth is proportional to the amount of noise trading and inversely
proportional to the amount of private information (in the sense of an error variance) which has not yet been
incorporated into prices" [E9]. Depth in this sense is an equilibrium property of who trades and what they
know, not a count of the shares currently displayed at the best prices.

**Second limit: displayed depth on one exchange is not all the liquidity in the stock.** Three things lie
outside a single exchange's MBP-10 feed.

(i) *Hidden size.* Nasdaq, for example, accepts orders that display only part of their size. Its order-type
guide says that "Reserve orders allow participants to display only a fraction of the entire order," that such
an order has "a round lot display size and corresponding non-display size," and that "Incoming order flow has
access to both the display and non-display portion of a booked reserve order" [E10]. Databento's XNAS.ITCH dataset is
Nasdaq's TotalView-ITCH feed [E18], and Nasdaq's specification of that feed states that "no Add Order Message
is generated when a non-displayed order is initially received," so such orders become visible only when they
execute, in trade messages that "do not affect the book" [E20]. A book built from that feed therefore holds
displayed size only; that last step is this project's inference from the specification, not a statement on
Databento's pages.

(ii) *Other lit venues.* U.S. stocks trade on many exchanges at once. Cboe's market-share table, stamped "Data
as of 23:59 02/10/2026" (the 2 October 2026 session), lists nine exchange groups; the largest, the NYSE group,
accounts for 19.12% of consolidated volume and the Nasdaq group for 13.92% [E14]. Rule 611 of Regulation NMS,
the Order Protection Rule, requires a trading center to "establish, maintain, and enforce written policies and
procedures that are reasonably designed to prevent trade-throughs on that trading center of protected
quotations in NMS stocks" that do not fall within one of the rule's exceptions, which include the execution of
"an order identified as an intermarket sweep order" [E12]. The adopting release summarises the rule as
requiring policies and procedures "reasonably designed to prevent the execution of trades at prices inferior
to protected quotations displayed by other trading centers, subject to an applicable exception" [E11]. The
rule thus forbids trading through a better displayed price elsewhere; it does not require an order to be
filled against any one venue's book. It does rest on the premise that protected quotations are displayed at
several trading centers at once, so one exchange's book shows only part of the displayed liquidity in the
stock. The four stocks traded here are also split across two listing exchanges: MGM and BYD are NYSE-listed,
WYNN and RRR are Nasdaq-listed [E19] (main thesis §2.4). A Nasdaq-only feed therefore omits the listing
exchange's own book for MGM, in the long basket, and for BYD, in the hedge: one of the two names in each leg.

(iii) *Off-exchange volume.* A large part of U.S. equity volume never reaches a lit exchange's book. SEC Chair
Gary Gensler said in October 2024 that "As of 2023, approximately 45 percent of share volume was executed in
the dark markets, up from 25 percent in 2009" (footnote markers omitted) [E13]. On the same Cboe snapshot,
FINRA and trade-reporting-facility (TRF) volume, which this project reads as off-exchange volume, is 50.62% of
total consolidated volume [E14]. For the four names traded here the share is lower but still large: a median
across weeks of 32% (MGM), 39% (WYNN), 35% (RRR) and 34% (BYD) of consolidated volume in 2022–2024. It is
computed as FINRA's weekly ATS and non-ATS symbol totals [E15] divided by consolidated daily volume from
yfinance [E4] (`src/step3b_finra_otc_volume.py`; `docs/data/liquidity_sources.md` §5.1). No single exchange's
order book, however many price levels it carries, will ever show that volume.

**What follows for sizing.** The limits do not all push the same way. Ignoring other venues, hidden size and
off-exchange volume makes a single-venue snapshot understate the liquidity available, so walking only that
book overstates the cost of a large order, which is the conservative direction for a backtest
(`notes/ANALYSIS_PLAN.md`, "SLIPPAGE / ORDER BOOK"). The static book's blindness to reactions cuts both ways,
since quotes may be pulled as a large order arrives or replenished as it is worked. Neither effect can be read
off the snapshot itself, so an impact model, and not book depth alone, is still needed to size trades of any
real size. The square-root form used in this project's cost model (§4) is attributed to Tóth et al. (2011)
[E7] and Bouchaud et al. (2018) [E8]. It is deliberately not attributed to Almgren, Thum, Hauptmann and Li
(2005), whose abstract reports data from the Citigroup US equity trading desks and says "We reject the common
square-root model for temporary impact as function of trade rate, in favor of a 3/5 power law across the
range of order sizes considered" [E16]. That is a careful empirical impact study whose conclusion argues
against the square-root form, so citing it for a square-root model would misstate what it found. Frazzini,
Israel and Moskowitz (2018) measure trading costs using "$1.7 trillion of live trade execution data from a
large institutional money manager across 21 developed equity markets over a 19-year period" and "find actual
trading costs to be an order of magnitude smaller than previous studies suggest" [E17]. Their abstract does
not mention the square-root model; this project's own inference is that its cost model's output is better
read as a plausible upper bound on realistic cost at the strategy's trade sizes than as a point estimate.

## 4. This project's own execution model

This project does not use the starter's unlimited-liquidity default. Its engine (`src/lib/engine.py`,
specified in `notes/ENGINE_SPEC.md`, an internal record) works as follows.

**Entry.** Information is treated as public at a stated moment: 17:00 ET on the public date when a release's
time of day is unknown (`docs/DECISIONS.md` D3), so entry is normally the next session's opening bar. Each
leg is filled at the open of the first regular-hours 1-minute bar whose open time is at or after that moment.
If the moment falls outside regular hours it rolls to a 09:30 open: that session's own if it is before the
open on a trading day, otherwise the next session's. The bar must start within 30 minutes of the target time
and before the session's close. Otherwise the leg falls back to the daily open (yfinance, unadjusted) [E4]:
that same session's open if the information time is at or before 09:30 that day, and the next session's open
if it is later, never the already-elapsed current session's open, so the no-look-ahead invariant
`fill_ts >= information time` always holds. Before 2018-05, when no minute bars exist, all legs use the
daily-open fallback together. All legs of a trade must fill on the same session through the same source (all
through 1-minute bars, or all through the daily-open fallback); otherwise the whole trade is skipped and
recorded as `leg_fill_mismatch`, never partially filled (`docs/DECISIONS.md` D19 and D28).

**Exit.** Positions are closed at the unadjusted close of the exit session, not through a minute-bar fill.

**Costs.** Costs are charged on both sides of every leg, on the entry session for the entry and on the exit
session for the exit (`src/lib/costs.py`): a 1 bp fee; a measured half-spread; and a square-root impact term.
For MGM and WYNN the half-spread is the median effective half-spread computed from Databento `tbbo` quotes
[E5] on 20 randomly drawn development-period trading days (seed 42): 1.26 bp for MGM and 1.59 bp for WYNN
(`data/half_spread.csv`; `docs/DECISIONS.md` D7). RRR, BYD and SPY use a 3 bp default, because only MGM and
WYNN were measured. The impact term is 0.7 × σ_daily × √(notional / ADV$), where the coefficient 0.7 has 1.0
as a sensitivity, σ_daily is the daily return volatility, and ADV$ is average daily dollar volume from
yfinance, a third-party redistribution of consolidated volume [E4] (`docs/data/liquidity_sources.md` §10).
Both are measured over the 60 sessions strictly before the trade's entry session, for the entry and the exit
side alike, so no information from the trade's own period enters its cost. This is the square-root law
credited to Tóth et al. (2011) [E7] and Bouchaud et al. (2018) [E8] in §3, not to Almgren et al. (2005)
[E16]. Short legs also pay a borrow cost of 0.5% per year of notional, prorated by calendar days held.

**What the minute bars are.** The 1-minute bars behind every fill are Databento `XNAS.ITCH` bars. The
dataset is Nasdaq's own feed, "full order book depth and last sale data from the Nasdaq stock market (XNAS)"
[E18], so the bars are single-venue. Over 2022–2024 they carry between 13% (MGM) and 28% (RRR) of each name's
consolidated volume. For each year the project computes the median daily ratio of `XNAS.ITCH` regular-hours
1-minute volume [E18] to yfinance daily volume [E4] (`data/databento_coverage.csv`), and the figures quoted
are the median of the 2022, 2023 and 2024 values (`src/step3b_finra_otc_volume.py`;
`docs/data/liquidity_sources.md` §5.1). A fill at the first qualifying bar is therefore a fill at the first
Nasdaq print, which for thin names such as BYD and RRR can come several minutes after the open
(`notes/ENGINE_SPEC.md`, Implementation notes item 7). This is the reason the participation-capped variant
below rescales bar volume, and the reason the multi-venue study below exists rather than relying on the Nasdaq
book alone for anything beyond fill timing.

**The multi-venue liquidity study (design).** To measure what the Nasdaq bars cannot, `docs/DECISIONS.md` D14
(an internal record) specifies a separate study that pulls Databento 10-level books for MGM, WYNN, RRR and BYD
from fourteen venues, which D14 describes as all the lit exchanges Databento offers: NYSE, Nasdaq, NYSE Arca,
NYSE American, Nasdaq BX (now Nasdaq Texas), Nasdaq PSX, and Cboe BZX, BYX, EDGA and EDGX, plus, from 2023
only, MEMX, NYSE Chicago (now NYSE Texas), MIAX Pearl and IEX, whose feed is top-of-book only [E6]. Checked
against Databento's own dataset list on 2026-10-03, those fourteen are every U.S. stock exchange for which
Databento offers a depth feed, plus IEX's top-of-book feed. The one exchange dataset D14's list leaves out is
NYSE National, whose Databento dataset (`XCIS.TRADESBBO`) carries trades and that venue's best bid and offer
but no depth, with coverage from 2023-03-28 [E6]. The omission is inherited from D14 rather than chosen here.
Nothing is lost on the walk-the-book side, since no depth feed exists for that venue on Databento, but the
venue-share measurement is affected: unless the pull is extended to NYSE National's prints, that venue's volume
is missing from the lit total, and the off-exchange share computed as consolidated minus lit volume is
overstated by it. The day sample is about 100 trade-relevant entry and exit days, stratified by year from the
release calendar, plus about 20 random development-period days and about 20 recent (2026) days used only to
describe liquidity, together with per-venue trade prints (from which each venue's volume share and the
off-exchange share, consolidated volume minus lit volume, are measured) and NYSE and Nasdaq auction-imbalance
data. The job is capped at $40. The owner asked for the sample
to be enlarged from 20 to about 100 days and to cover NYSE as well as Nasdaq (`notes/OWNER_DIRECTIVES.md`, entry
at 02:10). The analysis will, in D13's phrase, "walk the book": it prices hypothetical orders of $100k to $5M
per name by consuming each venue's recorded resting orders level by level, and compares the resulting cost with
the cost model's prediction at the same sizes, to see how well the model's impact coefficient tracks real
depth at this strategy's scale. {{RESULT: walk-the-book cost versus cost-model-predicted cost, by name and
order size, once the multi-venue pull and comparison complete — see §4.4 and §9 of the main thesis}}

**The participation-capped VWAP variant.** The starter and the base model above both fill a whole leg at one
price. To bound that, a second execution model is run alongside the base model and compared with it on the
capacity curve (`notes/ANALYSIS_PLAN.md`, "EXECUTION REALISM VARIANT"). Each leg's order is split over
consecutive 1-minute bars starting at the fill time, taking at most 10% of each bar's volume, with 5% and 20%
as sensitivities. Because the bars carry only Nasdaq volume, each bar's volume is first scaled up to an
estimate of consolidated volume using that symbol's own XNAS share, computed as `XNAS.ITCH` regular-hours
1-minute volume [E18] divided by yfinance consolidated daily volume [E4] (`data/databento_coverage.csv`). The
fill price is the volume-weighted average price of the bars used, plus the fee and half-spread as specified in
the plan. If an order has not filled completely within 60 minutes of the fill time, the unfilled fraction is
reported as unfilled and never silently completed. Exits are symmetric, ending at the 16:00 close, with the
final bar's volume taken from the closing-auction share of daily volume, which the multi-venue study is
designed to measure from its raw prints near the close (D14); published industry figures for that share are
collected in `docs/data/liquidity_sources.md` §7. {{RESULT: net Sharpe versus notional under the single-price
and the participation-capped-VWAP execution models, side by side on the capacity curve — see §4.5, §8.3 and §9
of the main thesis}} This variant is the direct answer to how this project's engine differs from the owner's
starter. The starter fills any size instantly at one bar's open with no participation limit (§1); the variant
bounds how much of a bar's volume one leg may consume and reports, rather than hides, whatever could not be
filled in the stated window.

## 5. The data-cost decision: targeted sample vs. full order-book history

Pricing before buying is a standing rule for every Databento pull: `docs/DECISIONS.md` D9 requires a
`get_cost` check before every pull and a spend ledger. `notes/ANALYSIS_PLAN.md` ("SLIPPAGE / ORDER BOOK", an
internal record) records the `get_cost` prices of a full-history purchase of Nasdaq's XNAS order-book data for
MGM, WYNN, RRR and BYD over 2018-05 to 2024-12: **$144** for MBP-10 (the 10-level book) and **$101** for MBO
(the order-by-order book). Both were far over the $10 cap in force at the time (D9). The MBP-10 price is also
above the $125 total Databento budget that the owner later set (D14; `notes/OWNER_DIRECTIVES.md`, entry at
02:10), and the MBO price alone would have used about four-fifths of it.

`docs/DECISIONS.md` D13 chose a targeted sample instead: MBP-10 only around the actual trade entry and exit
times, for about 20 trades plus 20 random development-period days, estimated at about $1. The plan prices the
4-symbol, 20-day version, covering the first 60 and last 30 minutes of each day, at $0.50. D13 gives its
reasons: the strategy's trades are "~$250–500k per stock vs $50–400M daily volume," so "cost is mostly
half-spread"; "the square-root impact model is standard for larger sizes"; and "a single-venue (Nasdaq) book
overstates slippage anyway." The later name-level measurement in `docs/data/liquidity_sources.md` §5.1
replaces D13's "$50–400M" placeholder with measured median daily dollar volumes, over 2022–2024, from $20M
(RRR) to $189M (WYNN) [E4]. That is a refinement of D13's estimate made afterwards, not an argument D13 itself
made.

The owner then asked for a larger sample that also covered NYSE (`notes/OWNER_DIRECTIVES.md`, entry at 02:10),
and D14 expanded the plan into the multi-venue study of §4, with a job cap of $40 inside the $125 total. D14
records that cap, not a dollar estimate for the larger pull. {{RESULT: realized Databento spend of the
multi-venue pull, from `data/raw/databento/spend_log.csv`, once the pull has completed; the pull is resumable
and had not finished when this draft was written}} None of these dollar figures is a public list price. They
are prices quoted by Databento's cost endpoint and costs recorded in this project's own decision log and
ledger, so no external source can be cited for them.

---

## Local references

*Numbered `[E1]`–`[E20]`, local to this file only. The merge into `docs/THESIS.md` renumbers these into the
thesis's single `[1]`–`[n]` sequence and folds any entry that already exists there (each such entry says which
reference number in docs/THESIS.md it corresponds to) into the existing number instead of duplicating it.
Every entry was accessed on 2026-10-03, and every quotation in the text was checked against the retrieved
source.*

[E1] backtrader project documentation (backtrader is by Daniel Rodriguez), "Broker," backtrader.com (n.d.),
`https://www.backtrader.com/docu/broker/`. Accessed 2026-10-03. Cited for: a market order is "to be executed
with the 1st tick of the next bar (namely the open price)" (the page typesets "st" as a superscript); the
`filler` parameter, "With the default None orders will be completely executed in a single shot"; `slip_perc`
(default 0.0); and `checksubmit` (default True), "check margin/cash before accepting an order into the
system."

[E2] backtrader project documentation, "Broker - Volume Filling - Fillers," backtrader.com (n.d.),
`https://www.backtrader.com/docu/filler/`. Accessed 2026-10-03. Cited for: the default strategy "Ignore volume"
and its premise "Trade in markets liquid enough to fully absorb buy/sell orders in one go"; `FixedSize`
("maximum size to be executed. The actual volume of the bar at execution time is also a limit if smaller than
the size"); `FixedBarPerc` (`perc`, default 100.0, "Percentage of the volume bar to use to execute an order");
`BarPointPerc` ("The volume will be distributed uniformly in the range high - low using minmov to partition.
From the allocated volume for the given price, the perc percentage will be used"); and attachment with
`cerebro.broker.set_filler(...)`.

[E3] backtrader project documentation, "Broker - Slippage," backtrader.com (n.d.),
`https://www.backtrader.com/docu/slippage/slippage/`. Accessed 2026-10-03. Cited for: `slip_perc` and
`slip_fixed` (default 0.0); `BackBroker.set_slippage_perc(perc, slip_open=True, slip_limit=True,
slip_match=True, slip_out=False)` and `set_slippage_fixed(...)`; and the example
`cerebro.broker = bt.brokers.BackBroker(slip_perc=0.005)`.

[E4] Supporting Python packages, versions as installed in this project's environment (`pip show`,
2026-10-03): (a) backtrader 1.9.78.123, Daniel Rodriguez, GPLv3+, `https://github.com/mementum/backtrader`;
(b) yfinance 1.7.0, Ran Aroussi, Apache-2.0, `https://github.com/ranaroussi/yfinance`, an unofficial Yahoo!
Finance client and the source of the daily prices and consolidated daily volume in `data/ohlcv_daily.csv`.
Both repository pages answered HTTP 200 on 2026-10-03, and both versions are published on PyPI
(`https://pypi.org/project/backtrader/`, `https://pypi.org/project/yfinance/`). Corresponds to the bundled
reference 43 in docs/THESIS.md.

[E5] Databento, Inc., "What are market data schemas?", Databento Blog (published 2023-07-26, modified
2024-02-07), `https://databento.com/blog/market-data-schemas`. Accessed 2026-10-03. Cited for the `tbbo`
schema ("TBBO provides individual trade events combined with the best bid and offer (BBO) immediately
preceding each trade") and the `trades` schema ("Trades includes every individual trade event, providing a
comprehensive record of executed trades").

[E6] Databento, Inc., MBP-10 ("L2") schema and venue dataset pages. The MBP-10 definition quoted in §3 ("Every
order book event across the top ten price levels, keyed by price, including every trade and change to
aggregate market depth, with total size and order count at each level. Often called L2 data.") is part of the
structured data embedded in each dataset page (checked in the page source of
`https://databento.com/datasets/XNAS.ITCH` and `https://databento.com/datasets/XNYS.PILLAR`), which links to
the schema documentation page `https://databento.com/docs/schemas-and-data-formats/mbp-10`; that
documentation page is a client-rendered application whose text cannot be read without a browser. The venues
listed in §4 are the individual Databento dataset pages, each a server-rendered page with a venue-specific
title (the generic placeholder page that Databento serves for unknown codes is 17,781 bytes with the title
"Databento"): NYSE `https://databento.com/datasets/XNYS.PILLAR`; Nasdaq `https://databento.com/datasets/XNAS.ITCH`;
NYSE Arca `https://databento.com/datasets/ARCX.PILLAR`; NYSE American `https://databento.com/datasets/XASE.PILLAR`;
NYSE Chicago `https://databento.com/datasets/XCHI.PILLAR` (page title "NYSE Texas Integrated | Real-time L3
data without license fees"); Nasdaq BX `https://databento.com/datasets/XBOS.ITCH` (page title "Nasdaq Texas
TotalView-ITCH | Nasdaq Texas L3 historical API"); Nasdaq PSX `https://databento.com/datasets/XPSX.ITCH`;
Cboe BZX `https://databento.com/datasets/BATS.PITCH`; Cboe BYX `https://databento.com/datasets/BATY.PITCH`;
Cboe EDGA `https://databento.com/datasets/EDGA.PITCH`; Cboe EDGX `https://databento.com/datasets/EDGX.PITCH`;
MEMX `https://databento.com/datasets/MEMX.MEMOIR`; MIAX Pearl Equities `https://databento.com/datasets/EPRL.DOM`;
IEX `https://databento.com/datasets/IEXG.TOPS` (page title "IEX TOPS | Top of book market data API");
and, not in D14's list, NYSE National `https://databento.com/datasets/XCIS.TRADESBBO` (page title "NYSE
National Trades and BBO | Free to license NYSE real-time data"). The completeness of the venue list was
checked against Databento's historical API: its `metadata.list_datasets` endpoint
(`https://hist.databento.com/v0/metadata.list_datasets`; a free call, but it needs an account key, and
Databento's documentation site is client-rendered, so no documentation page is cited for it), queried on
2026-10-03 with this project's key, returned 29 dataset codes: ARCX.PILLAR, BATS.PITCH, BATY.PITCH,
DBEQ.BASIC, EDGA.PITCH, EDGX.PITCH, EPRL.DOM, EQUS.MINI, EQUS.SUMMARY, GLBX.MDP3, IEXG.TOPS, IFEU.IMPACT,
IFLL.IMPACT, IFUS.IMPACT, MEMX.MEMOIR, NDEX.IMPACT, OCEA.MEMOIR, OPRA.PILLAR, XASE.PILLAR, XBOS.ITCH,
XCBF.PITCH, XCHI.PILLAR, XCIS.TRADESBBO, XEEE.EOBI, XEUR.EOBI, XNAS.BASIC, XNAS.ITCH, XNYS.PILLAR and
XPSX.ITCH. The fifteen U.S. stock-exchange feeds among them are D14's fourteen plus `XCIS.TRADESBBO`; by the
dataset names in Databento's open-source DBN library (`publishers.rs` at release v0.71.0, 2026-09-29,
`https://github.com/databento/dbn/blob/v0.71.0/rust/dbn/src/publishers.rs`), the other fourteen are futures
feeds (CME MDP 3.0, the four ICE iMpact feeds, Eurex EOBI, European Energy Exchange EOBI and CFE Depth), OPRA
options, Blue Ocean ATS, Databento's own consolidated US Equities Basic, Mini and Summary products, and Nasdaq
Basic (NLS and QBBO), a last-sale and top-of-book product from the same exchange as `XNAS.ITCH`. For
`XCIS.TRADESBBO`, the API's `metadata.list_schemas` returned mbp-1, tbbo, trades, bbo-1s, bbo-1m, ohlcv-1s,
ohlcv-1m, ohlcv-1h, ohlcv-1d, definition, imbalance, statistics and status (no mbp-10), and
`metadata.get_dataset_range` gave a start of 2023-03-28. Accessed 2026-10-03. Corresponds to reference 15 in
docs/THESIS.md.

[E7] Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., & Bouchaud, J.-P. (2011).
"Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X*, 1(2),
021006. DOI: 10.1103/PhysRevX.1.021006. Preprint and abstract: `https://arxiv.org/abs/1105.1694` (the
abstract's TeX markup `{\it vanishes}` is the italics noted in §3). Bibliographic record checked against
Crossref, `https://api.crossref.org/works/10.1103/PhysRevX.1.021006`. Accessed 2026-10-03. Corresponds to
reference 21 in docs/THESIS.md.

[E8] Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018). *Trades, Quotes and Prices: Financial
Markets Under the Microscope.* Cambridge University Press. DOI: 10.1017/9781316659335
(`https://doi.org/10.1017/9781316659335`); ISBN 978-1-107-15605-0 (print edition). Accessed 2026-10-03: the
Cambridge Core contents list has chapters 3 "Limit Order Books" and 4 "Empirical Properties of Limit Order
Books", and Part V "Price Impact" with chapters 11 "The Impact of Market Orders" and 12 "The Impact of
Metaorders". Corresponds to reference 22 in docs/THESIS.md.

[E9] Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." *Econometrica*, 53(6), 1315–1335. DOI:
10.2307/1913210. Publisher's abstract page:
`https://www.econometricsociety.org/publications/econometrica/1985/11/01/continuous-auctions-and-insider-trading`.
Bibliographic record checked against Crossref, `https://api.crossref.org/works/10.2307/1913210`, and the
quotation in §3 against the full text of the article (a JSTOR-digitized copy). Accessed 2026-10-03.
Corresponds to reference 45 in docs/THESIS.md.

[E10] Nasdaq, *North American Markets Order Types and Modifiers* (PDF, 3 pages; PDF metadata creation date
2022-08-16), `https://www.nasdaqtrader.com/content/productsservices/trading/ordertypesg.pdf`. Accessed
2026-10-03. Cited for the RESERVE order type: "Reserve orders allow participants to display only a fraction of
the entire order," "Have a round lot display size and corresponding non-display size," and "Incoming order
flow has access to both the display and non-display portion of a booked reserve order."

[E11] U.S. Securities and Exchange Commission, *Final Rule: Regulation NMS*, Release No. 34-51808; File No.
S7-10-04 (2005; effective August 29, 2005), `https://www.sec.gov/files/rules/final/34-51808.pdf`. Accessed
2026-10-03 (a 523-page PDF whose metadata title is "Final Rule: Regulation NMS" and author "U.S. Securities
and Exchange Commission"). Cited for the SUMMARY's description of the Order Protection Rule. Corresponds to
the first half of reference 14 in docs/THESIS.md.

[E12] 17 C.F.R. § 242.611, "Order protection rule," current text, Electronic Code of Federal Regulations,
`https://www.ecfr.gov/current/title-17/part-242/section-242.611`. The eCFR website challenges scripted
requests, so the text was retrieved on 2026-10-03 through the eCFR versioner API,
`https://www.ecfr.gov/api/versioner/v1/full/2026-10-01/title-17.xml?part=242&section=242.611`. Cited for
paragraph (a)(1) ("A trading center shall establish, maintain, and enforce written policies and procedures
that are reasonably designed to prevent trade-throughs on that trading center of protected quotations in NMS
stocks that do not fall within an exception set forth in paragraph (b) of this section ...") and for exception
(b)(5), "The transaction that constituted the trade-through was the execution of an order identified as an
intermarket sweep order." Corresponds to the second half of reference 14 in docs/THESIS.md.

[E13] Gensler, G. (Chair, U.S. Securities and Exchange Commission), "Modernizing Equity Markets: Even the
Leader Must Keep Training," remarks at the SIFMA 2024 Annual Meeting, Washington, D.C., Oct. 21, 2024,
`https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124`. Accessed 2026-10-03. The quoted
sentence contains two footnote markers on the page, which the quotation in §3 omits. Corresponds to
reference 16 in docs/THESIS.md.

[E14] Cboe Global Markets, "Cboe U.S. Equities Market Volume Summary" (live market-share dashboard),
`https://www.cboe.com/us/equities/market_share/`. Accessed 2026-10-03; the snapshot is stamped "Data as of
23:59 02/10/2026". Cited for the table's exchange rows (nine exchange groups, of which the NYSE group has
19.12% and the Nasdaq group 13.92% of consolidated volume) and for the "FINRA &TRF Volume" row (as the page
prints it), 50.62% of total consolidated volume. The page asks that users "cite Cboe Global Markets as the
source." Corresponds to reference 17 in docs/THESIS.md.

[E15] FINRA, "OTC Transparency Weekly Summary" (Query API group `otcMarket`, dataset `weeklySummary`:
"Weekly aggregate trade data for OTC (ATS and non-ATS) trading data for each ATS/firm with trade reporting
obligations under FINRA rules"), `https://api.finra.org/data/group/otcMarket/name/weeklySummary`; field
definitions and dataset title `https://api.finra.org/metadata/group/otcMarket/name/weeklySummary` (this
endpoint answers HEAD requests with HTTP 404 and GET requests with 200, so a HEAD-based link checker reports
it as not found); catalog `https://developer.finra.org/catalog`. Public access needs no API key: an
unauthenticated GET of the data URL returned HTTP 200 and JSON rows on 2026-10-03. FINRA's API documentation
(`https://developer.finra.org/docs`) says of Individual Accounts, the account type that can hold a Public
Credential, that they "are intended for developers who want to begin exploring and testing the API Platform
before committing to an integration effort, and for individual investors, researchers, etc. that need access
to public data provided by FINRA via the API Platform. It is not intended for commercial purposes at this
time." (The "It" is the account type.) Accessed 2026-10-03. Read by `src/step3b_finra_otc_volume.py`, this
project's own script.

[E16] Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). "Direct Estimation of Equity Market Impact."
*Risk*, 18(7). The abstract and the sentence on the temporary-impact exponent were checked in the circulated
working-paper version (May 10, 2005; original version December 20, 2004),
`https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf` (26 pages; the PDF's title and authors match). The
Risk page range is cited as 57–62 by some papers and as 58–62 by others and is not independently verified, so
it is omitted here. Accessed 2026-10-03. Corresponds to reference 23 in docs/THESIS.md.

[E17] Frazzini, A., Israel, R., & Moskowitz, T. J. (2018). "Trading Costs." AQR Capital Management working
paper (page dated August 23, 2018), `https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs`.
Accessed 2026-10-03; both quotations were checked against the abstract on that page. Corresponds to
reference 46 in docs/THESIS.md.

[E18] Databento, Inc., `XNAS.ITCH` dataset page, "Nasdaq TotalView-ITCH | Live and historical Nasdaq data
API," `https://databento.com/datasets/XNAS.ITCH`. Accessed 2026-10-03. The page states that "Nasdaq
TotalView-ITCH is a proprietary data feed that disseminates full order book depth and last sale data from the
Nasdaq stock market (XNAS)"; its structured data lists the `mbp-10`, `tbbo`, `trades` and `ohlcv` schemas
(including `ohlcv-1m` and `ohlcv-1h`) and temporal coverage from 2018-05-01. Corresponds to reference 13 in
docs/THESIS.md.

[E19] U.S. Securities and Exchange Commission, `company_tickers_exchange.json` (ticker-to-listing-exchange data
file), `https://www.sec.gov/files/company_tickers_exchange.json`. Retrieved 2026-10-03 (HTTP 200, 523,512
bytes, valid JSON with the fields `cik`, `name`, `ticker` and `exchange`): MGM is listed on NYSE, WYNN on
Nasdaq, RRR on Nasdaq and BYD on NYSE. Not yet a numbered reference in docs/THESIS.md, whose §2.4 gives the
SEC URLs unbracketed; the merge should add one.

[E20] Nasdaq, *Nasdaq TotalView-ITCH 5.0* (data-feed specification; PDF, 36 pages; PDF metadata creation date
2024-02-28),
`https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf`.
Accessed 2026-10-03. Cited for section 1.5.1, "Trade Message (Non-Cross)": "Since no Add Order Message is
generated when a non-displayed order is initially received, Nasdaq cannot use the Order Executed messages for
all matches," and "Since Trade Messages do not affect the book, however, they may be ignored by firms just
looking to build and track the Nasdaq execution system display." Not yet a numbered reference in
docs/THESIS.md.

**Internal records cited above, with no URL by design** (project files, not external sources):
`notes/ENGINE_SPEC.md` (fill-timing and cost-model specification, integration and implementation notes);
`docs/DECISIONS.md` D3, D7, D9, D13, D14, D19 and D28 (information timing, half-spread measurement, the
Databento pricing rule, the two data-cost decisions, the same-session fill rule); `notes/ANALYSIS_PLAN.md`
("SLIPPAGE / ORDER BOOK" and "EXECUTION REALISM VARIANT"); `notes/OWNER_DIRECTIVES.md`;
`docs/data/liquidity_sources.md` (the verified-source dossier, with the name-level volume measurements in §5.1,
the yfinance caveat in §10 and the auction figures in §7); the code in `src/lib/engine.py`, `src/lib/costs.py`,
`src/step3b_finra_otc_volume.py` and the starter's `examples/backtest/main.py`; and the data files
`data/half_spread.csv`, `data/databento_coverage.csv`, `data/ohlcv_daily.csv` and
`data/raw/databento/spend_log.csv`.
