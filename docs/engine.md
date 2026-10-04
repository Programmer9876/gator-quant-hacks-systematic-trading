# The backtester (`src/lib/`)

This is a plain-English tour of the event-trade backtester: a sleeve signal fires on an
information-release date, the engine buys a hedged basket, holds it days-to-weeks, and marks it to
market every session until exit. The full, precise contract (exact function signatures, column
names, accounting formulas) lives in `notes/ENGINE_SPEC.md` — this page explains *why* it works
the way it does and walks through the five owner decisions that shape the edge cases.

## Modules, in the order a trade flows through them

| Module | Job |
|---|---|
| `calendar.py` | NYSE sessions: which days trade, when each one opens/closes (including early closes) |
| `signals.py` | Turn a monthly data series into a trading signal (YoY, expanding z-score, sizing) |
| `prices.py` (`PriceStore`) | Look up a fill price for an information time, and daily/adjusted prices for marking P&L |
| `costs.py` (`CostModel`) | Fees, spread, market impact, and short borrow |
| `engine.py` (`run_trades`) | Turn a list of `Trade`s into fills, daily P&L, and costs — the main accounting loop |
| `metrics.py` | Sharpe, drawdown, hit rate, capacity curve, etc. on the engine's output |
| `bt_crosscheck.py` | Independent re-check of `run_trades`' numbers using `backtrader` |

A `Trade` says *when* the information became public (`info_ts`) and how long to hold. A `LegSpec`
says *what* to buy (an equal-weight basket, e.g. MGM+WYNN) and what hedges it (e.g. RRR+BYD,
dollar-neutral, or SPY, beta-neutral). `run_trades()` combines the two: it asks `PriceStore` for
each leg's fill, sizes the position, and marks it to market every session from entry to exit.

## The five owner decisions (2026-10-03)

The owner reviewed five specific edge cases the adversarial testers had found and gave a one-line
ruling on each (verbatim, see `notes/OWNER_DIRECTIVES.md`): *"1. default to trade doesn't go thru
2. hardcode that for certain days and make a note into that 3. check for months in order 4. use a
linked list + dictionary/hashset for sorting and access O(1) for recency stuff 5. if its 0 weight
why is it a trade."* The full, binding text is in `notes/ENGINE_SPEC.md`'s "OWNER DECISIONS"
section; here is what each one means in practice.

### 1. Same-moment fills, or the trade doesn't happen

Earlier versions of the engine let each leg of a trade fill on its own day: if a hedge leg had no
1-minute data while the basket did, the hedge would roll to the next session's open and its P&L
would start from *that* day instead of the basket's day. That was correct accounting for a
real-world "my hedge leg filled a day late" situation, but it was also complicated and easy to get
subtly wrong (an adversarial tester found three separate bugs hiding in that complexity).

The owner's rule is simpler: **every leg of a trade — every basket name and every hedge name —
must fill on the same session, via the same rule (both a 1-minute bar, or both the daily open).**
If even one leg would land somewhere else, the whole trade is voided: `skipped_reason =
"leg_fill_mismatch"`, no partial position, no P&L, no cost. In the common pre-2018-05 case (no
1-minute data exists for *any* name yet), every leg independently falls back to the daily open and
they naturally agree — that's still a "same moment" fill, just via the daily-open rule instead of a
1-minute bar.

**Round-3 correction:** an earlier pass read "same moment" as the exact same *minute* (`fill_ts`),
not just the same session. On the real Databento files that's too strict: a thin name's Nasdaq-only
bars often start a few minutes after the open (e.g. BYD printing first at 09:33 while MGM/WYNN/RRR
print at 09:30) even though it can still fill intraday, well inside the spec's 30-minute tolerance,
before the session closes. Comparing exact timestamps voided 30-45% of real primary-spec trades on
exactly this shape — a sample-selection bias tied to one name's opening liquidity, not the cross-day
problem the rule exists to stop. The fix compares each leg's *(fill session, source)* to the
anchor's instead of its exact timestamp; each leg still books its own fill price.

One consequence worth calling out: because every leg now shares one fill day by construction, the
hedge-ratio window and the cost (sigma/ADV) window both simply cut off strictly before that one
shared day — there's no longer a separate "which leg filled earliest" question to answer first.

### 2. NYSE early closes are hard-coded, not just trusted to a library

`src/lib/calendar.py` has its own `EARLY_CLOSES` table (session date → close time) covering
2015-01-01 through 2026-12-31, with a citation to NYSE's own holiday/hours schedule
(<https://www.nyse.com/markets/hours-calendars>). `tests/test_engine_calendar.py` cross-checks
every entry against `pandas_market_calendars` so the two can't silently drift apart — but the
engine itself reads from *our* table first, so a library upgrade or bug can't quietly change fill
behavior underneath us.

`PriceStore` uses this to refuse any fill on a bar whose open time is at or after that session's
real close, **even if the underlying minute data's own `rth` flag says otherwise**. The real
Databento files flag bars by the clock (09:30–16:00), which is wrong on a 13:00 early-close day —
without this check, a thin afternoon tape could land a fill on a bar printed after the market had
already closed.

### 3. Monthly series must already be in order — the code won't fix it for you

`signals.yoy()` and `signals.expanding_z()` now validate their input's index before doing anything
else: every label must be a well-formed `"YYYY-MM"` string, there must be no duplicates, and the
labels must already be sorted. Any violation raises `ValueError` immediately. Earlier versions
silently re-sorted an out-of-order index "to be helpful" — but "use only the past" only means "use
only earlier *rows*" if the rows are actually in time order to begin with. An adversarial tester
fed a shuffled series into the old code and got 97.5% wrong z-scores back, with no error at all.
Failing loudly here is cheap insurance against a much more expensive silent bug.

`yoy()` additionally requires the index to have **no missing month** anywhere (a plain "is this
label exactly one month after the last one" check — no date library needed). It finds "12 months
ago" by counting 12 *rows* back (`s.shift(12)`), not by actually computing a date 12 months earlier,
so a single missing month silently shifts every later lookup by one month: with 2019-07 absent,
2020-08 would quietly get compared to 2019-08 (an 11-month change) as if nothing were wrong, with no
error. A caller that wants a deliberate gap reindexes first (inserting a `NaN` row for the missing
month, which keeps the index consecutive and lets `yoy`'s normal `NaN` handling take over).
`expanding_z` doesn't need this — it never counts rows to find "12 months ago," so a gap can't shift
its "strictly before t" history the same way.

### 4. Rolling windows are O(1), not "re-slice and re-sum every time"

Every sigma/ADV/beta lookup asks the same kind of question: "summarize the last *N* sessions
strictly before date *d*." The old code answered that by re-slicing and re-summing a pandas Series
from scratch on every single call. `src/lib/rolling.py` now answers it in O(1):

- **Batch (the backtest itself):** build running ("prefix") sums of the series once, plus a
  plain dict mapping each date straight to its row number. After that one-time setup, "the sum of
  a window" is a fixed handful of additions (since round 5 the sums are kept per 16-row chunk —
  "tail of the window's first chunk + the whole chunks in between + head of its last chunk" — so
  no value from outside the window ever enters the arithmetic; see "Round-5 fixes" below), and
  finding "where is date d" is one dict lookup (O(1) when `d` is itself a trading session, which it
  always is for a real trade's entry date) instead of a fresh search.
- **Streaming (for the live/paper trading bot, built on top of this later):** `RunningWindow` uses
  a `collections.OrderedDict`, which is a hash map (fast lookup by key) that *also* remembers
  insertion order via an internal doubly linked list — so adding a new observation and evicting the
  single oldest one are both O(1), with no need to rescan the window to find what's oldest. (This
  is exactly the "linked list + dictionary/hashset" the owner described.) Since round 6 its running
  sums are *exact* whole numbers (see "Round-6 fixes" below), so its mean/std are the correctly
  rounded exact answer at every tick.

Both structures are checked against a plain, no-cleverness recomputation in
`tests/test_lib_rolling.py`: the batch one to within `1e-12`, the streaming one to exact equality.

**Round-3 fix:** this O(1) treatment originally covered only a single symbol vs. a single benchmark
(`PriceStore.beta`). `engine._basket_hedge_beta` — the beta used by every *multi*-name beta hedge
(e.g. MGM+WYNN vs SPY, the only beta-hedge configuration the primary/robustness spec actually uses)
— still rebuilt the two equal-weight return series and re-summed them with `pandas.concat`/`.cov`/
`.var` on every single call, which is O(n) in the whole price history. `PriceStore` now builds and
caches a `_RollingCov` on each basket's equal-weight return series too (`PriceStore._basket_cov_for`,
keyed by the exact basket/hedge symbol tuples), so this path is O(1) per query like the
single-symbol one.

### 5. A weight-0 signal is not a trade

A sleeve's signal can legitimately come out at exactly zero (an undefined/NaN z-score sizes to 0,
or a threshold rule says "flat"). Earlier versions still recorded that as a `Trade` with
`gross_ret = 0.0` — a real row with real (if zero) P&L and zero costs, as if a $0 position had
actually been bought and sold. `run_trades()` now skips it outright
(`skipped_reason = "zero_weight"`) before even asking `PriceStore` for a price: no fill, no P&L
row, no cost. `bt_crosscheck.py` already ignores every skipped trade, so this also fixes a
false-mismatch bug there for free (comparing the engine's "no position" against backtrader's own
nonzero per-unit return used to look like a bug when it wasn't one).

**Round-3 extension:** the same question applies to a weight that isn't a real number at all (NaN,
or +-infinity) — that's a sizing bug further upstream, not a trade either. `run_trades()` now
rejects any non-finite weight the same way as weight 0, instead of letting a `NaN` flow silently
into `gross_ret`/`cost_ret` and poison the daily table.

## Item 6: the dev/holdout boundary uses the trade's WHOLE window, not just its entry

A later, binding addition to the owner decisions (notes/ENGINE_SPEC.md, "item 6"): a trade is part
of the **dev** sample only if its *entire* window — entry fill `d0` *through* exit close `d1` — is
`<= config.DEV_END`, not just its entry. A trade entered in late December 2024 that exits in
January 2025 used to be allowed to run to completion in a `sample="dev"` result (its exit would read
real 2025 prices, even though no 2025 *signal* was used) — `run_trades(sample="dev")` now drops it
instead, counted with `skipped_reason = "straddles_holdout"` and no P&L, and it is included in the
**holdout** sample instead (a pure-holdout trade, whose *entry* is itself already past `DEV_END`,
still leaves no row at all in a dev result — a skipped row would still leak its `d0`/`entry_ts`).
`sleeves.py` already enforced this boundary on its own before building its trade lists; this closes
the same gap in `run_trades` itself, so every other caller (`bt_crosscheck`, the bot, sweeps) gets it
for free too.

## Round-4 fixes (2026-10-03 ~08:00)

Two independent testers re-checked the round-3 engine. Two findings were blocking; the rest were
notes with cheap fixes, done in the same pass so the next round starts clean. No owner rule changed.

- **The cross-check could say "PASS" on a trade it never compared.** `bt_crosscheck` compares the
  engine's gross return per trade with backtrader's. If the engine's number was `NaN`, the
  difference was `NaN`, and pandas' `.max()` quietly skips `NaN` — so that trade dropped out of the
  "largest difference" and the check looked clean. A `NaN`/`inf` on either side now counts as an
  *infinite* difference (it cannot hide), and the max no longer skips anything.
- **The streaming window could be poisoned by one bad value.** `RunningWindow` (the bot's O(1)
  rolling mean/std) added every value to its running sums. The first value of any daily-return
  series is `NaN` (nothing to compare the first price with), and `sum - NaN` is still `NaN` after
  that value leaves the window — so from tick 1 the bot's mean/std would have been `NaN` forever. A
  `NaN` or `inf` is now kept as a row of the window but never added to the sums or counted; the
  statistics are over the finite values only (`n_valid`), which is what the batch structure already
  did. The batch structures now treat `inf` as missing too.
- **Tiny windows are summed directly.** "Sum of a window = big prefix sum minus big prefix sum"
  loses precision when the window is only 2–10 rows (the classic big-minus-big rounding problem),
  enough to miss the owner's 1e-12 bar for beta. Windows of at most 16 rows are now added up
  straight from the stored values — a fixed, tiny amount of work, so still O(1).
- **A blank price is an error, not a silent `NaN` trade.** A `NaN` close/adj_close inside a trade's
  window used to give that trade a `NaN` return with no skip reason, `NaN` daily rows, and a trade
  that silently disappeared from the summary statistics. The engine now stops with a `ValueError`
  naming the symbol and the day, so the price data gets fixed instead.
- **Month labels (rule 3) are checked more strictly.** `"2019-10\n"` (a trailing newline) and
  non-ASCII digits used to pass as valid months — the first lets a duplicate month through, the
  second an out-of-order one. And `expanding_z` now refuses an `exclude` (COVID flag) series whose
  labels are not real `"YYYY-MM"` months (dates, `"YYYY-MM-DD"` strings, plain row numbers): such a
  series used to be read as "exclude nothing", silently. A flag series that covers only some of the
  signal's months is still fine (the other months count as not excluded). The real callers already
  pass matching labels, so no number changes.
- **Caller mistakes fail up front.** `base_notional` must be a positive number (a $0 notional
  produced "completed" trades with a 0.0 return), and a symbol cannot be listed twice or appear on
  both the basket and the hedge side (the engine books one position per symbol per trade, so the
  second leg silently overwrote the first).
- **Dates are always New York dates.** A timestamp given in UTC used to be reduced to its UTC
  calendar date (the next day for anything after ~20:00 ET) for the universe filter and the dev
  boundary; it is converted to New York time first now. A tz-aware `close_on` date works, and the
  cross-check applies the universe filter on the same date the engine does.
- **A dev run never asks for 2025 prices.** The dev short-circuit now looks at the earliest session
  a trade could possibly fill on (the info day if the news arrives before the close, else the next
  session), not just the info day's date, so a 2024-12-31 17:00 signal is dropped before any price
  lookup.
- **pandas-3 column writes.** `PriceStore` builds its parsed date/timestamp columns with
  `assign()`; writing into the existing column kept a UTC minute index in UTC (so fill times came
  back in UTC) and crashed on string dates or naive timestamps.

Deliberately left as they are (owner call or out of scope): a beta hedge with fewer than 2
pre-entry observations still trades unhedged with `hedge_ratio = 0.0` (two accounting tests pin
that; rule 1's "doesn't go thru" would argue for a skip); `hold_days = 0` is skipped as
`exit_before_entry`; the cross-check needs one session after a trade's exit in `daily_ohlc`.

## Round-5 fixes (2026-10-03 ~09:00)

The owner-rules tester's round-4 report had one blocking finding (rule 4b); the cross-check tester
left two cheap notes. All three are fixed; no owner rule changed.

- **One big value used to poison the streaming window for good — silently.** `RunningWindow` kept
  one running sum and one running sum of squares over the whole stream. A double holds about 16
  digits, and every addition is rounded to the size of the running total: once a 1e4 bad tick had
  been added, the normal 0.02-sized values pushed after it lost their low digits, and subtracting
  the bad tick back out when it left the window could not restore them. Measured: one 1e4 tick left
  `std()` off by 6e-9 for the rest of the stream; 1e8 left it 35% wrong. Three changes, together
  still O(1) per push on average: the sums are measured relative to an anchor near the window's own
  mean (so a stream of price levels like 101.2, 99.8, … keeps small sums and never hits the classic
  "sum of squares minus n × mean²" cancellation — this also closes the round-4 "price-level drift"
  open issue); they are recomputed fresh from the stored window values every `maxlen` pushes (that
  costs `maxlen` additions once per `maxlen` pushes, i.e. one extra addition per push on average);
  and they are recomputed at once when the value just evicted carried more than half of the squared
  sum (an outlier leaving). After the fix the error was 1e-17 at every tick after a *single*
  1e2…1e8 outlier left, and 1e-13 on a ~100-level price stream.
  **Correction (round 6):** that design was still silently wrong in cases this round did not test —
  a *burst* of outliers or a level regime leaving the window (the anchor stayed far from the new
  values: up to 0.72 absolute error on a 0.02 sigma until the next periodic re-sum), the first
  `maxlen` pushes of a price-level stream (the anchor was 0 until the first re-sum, so the
  "price-level drift" issue was *not* closed), and geometric streams (a re-sum on nearly every
  push). It has been replaced by exact arithmetic — see "Round-6 fixes" below.
- **The batch structures had the same weakness.** `_RollingPrefix`/`_RollingCov` took "sum of a
  window" as one big prefix total minus another, so one outlier anywhere earlier in a series
  degraded every later window (a 1e4 return put sigma off by 3e-8; 1e8 by 2.3e-2), and precision
  fell as the history grew (beta off by 1.6e-11 on a 200k-row series). The sums are now kept per
  16-row chunk (prefix, suffix and total of each chunk), and a window's sum is built only from
  pieces that lie inside the window. Still prefix sums + a date dict, per owner decision 4a;
  per-query work depends only on the lookback (at most 15 chunk totals for 252 sessions), never on
  the length of the history. Error with a 1e8 return early in the series: 4e-18; on 200k rows: 9e-16.
- **Two loud errors instead of silent wrong numbers (cross-check tester's notes):** `PriceStore`
  refuses a duplicate (ticker, date) row (it used to count as two rows in every lookback plus a fake
  0% return; the real daily file has none), and `("hold_days", 2.9)` raises instead of quietly
  becoming a 2-session hold.

Still deliberately unchanged (owner call): the unhedged beta hedge with fewer than 2 observations,
the loud `ValueError` when a leg has no price data at all (changed in round 6, below), the
info-date gating of a weight-0 row, and the cross-check's trailing-bar need.

## Round-6 fixes (2026-10-03 ~11:30)

The final six-lens test round failed one lens (owner rule 4b, for the third time) and left notes on
the others. Rule 4b was fixed by *removing* the approximation instead of tuning it again.

- **The streaming window now does exact arithmetic.** Here is the trick in plain words. Every
  number a computer stores as a float is really a whole number times a power of two: 0.75 is
  3 × 2⁻², and 0.1 is actually 3602879701896397 × 2⁻⁵⁵ (which is why 0.1 + 0.2 is not quite 0.3).
  The smallest power of two any float can carry is 2⁻¹⁰⁷⁴. So if you multiply *any* float by 2¹⁰⁷⁴
  you get a whole number, with nothing rounded away — Python's `float.as_integer_ratio()` hands it
  over. Python's whole numbers have no size limit and never round. So `RunningWindow` stores, next
  to each value, its whole-number form `x = value × 2¹⁰⁷⁴` (and `x²`), and keeps two running sums
  as whole numbers: `Σx` and `Σx²`. Push adds a value's whole numbers; evict subtracts the *very
  same* whole numbers. The sums are therefore always *exactly* the sums of the values in the window
  — after a million pushes, after a 1e8 bad tick has come and gone, after a jump from price levels
  to returns. There is no anchor to go stale and no periodic re-sum, because nothing is ever
  approximated. The one and only rounding happens when the mean or std is asked for: a single
  integer division (which Python rounds correctly), and for the std a square root taken while still
  in whole numbers (the same method Python's own `statistics.stdev` uses). Result: `mean`, the
  variance and `std` are exactly the floats `statistics.mean` / `statistics.variance` /
  `statistics.stdev` would return for the same window — not "within 1e-12", *equal*. Verified at
  every tick for bursts of 10 and 40 outliers of 1e4 and 1e8, a 1e6 → 1e-3 level regime, geometric
  streams across the whole float range (variance beyond the float range gives `inf`; below it the
  std is still right, not 0), NaN/inf rows, the first pushes of a 1000-level price stream, and 200k
  pushes with scattered bad ticks. It is still O(1) per tick: a value's whole number has at most
  ~2100 bits (the float range is bounded), so each push is a fixed, tiny amount of work — about
  7 µs per push + mean + std, the same on a 2k and a 200k stream. The public API is unchanged.
- **A trade the store cannot price is skipped, not a crash for the whole run** (owner decision 1's
  default, "trade doesn't go thru"). A symbol whose daily data ends before its fill session (or is
  unknown to the store), a hole in a leg's daily bars inside the holding window, or an exit past the
  end of a leg's data used to raise and kill every other trade in the list. Now that one trade gets
  `skipped_reason = "missing_price_data"` (no fill possible, data ends before entry, or a hole) or
  `"exit_beyond_data"` (the leg has a bar on the entry day but its data ends before the exit), with
  no P&L and no cost, and the run carries on. Every leg's P&L is computed before any of it is added
  to the daily table, so a skip never leaves half a trade behind. `BacktestResult.skip_counts` gives
  `{reason: number of trades}` for every skipped reason. A bar that is *present but blank* (NaN) is
  still a loud error — that is broken data to fix, not a gap to step around.
- **The dev/holdout boundary also looks at every leg's fill.** A trade is dev only if its entry,
  *every* leg's fill session and its exit are all on or before 2024-12-31. A hedge leg that could
  only fill in January (a data gap on the entry day) now makes the trade a `straddles_holdout` row
  even when the basket's own entry-to-exit window sits inside 2024; the row carries only the
  basket's (dev) dates. The round-4 short-circuit already keeps a dev run from asking for 2025
  prices for a trade whose information arrives after the last dev close.
- **Early closes: the table is the rule in both directions.** Inside 2015-01-01..2026-12-31 a date
  in `EARLY_CLOSES` closes at the listed time and a date *not* in it closes at the regular 16:00 —
  by explicit rule, without asking `pandas_market_calendars` (the cross-check test still keeps the
  table complete, so this only matters if the library and the table ever disagree: the table wins).
- **"Is this series constant?" is now a relative test.** The guard that stops a float-noise std
  from producing a 1e16 Sharpe used an absolute 1e-12 floor, so a genuinely varying series of tiny
  returns (`1e-11 × r`) was reported as constant (Sharpe NaN) while `r` itself gave a number.
  Sharpe and t-stats are ratios and do not depend on the unit of the returns; the guard now
  compares the std to the series' own size (`1e-12 × max|r|`).
- **Re-verified, no code change:** `base_notional` must be finite and positive, a symbol cannot be
  listed twice or on both sides, `expanding_z` rejects an `exclude` on a plain row-number index or
  on dates (new strict tests), and the pandas-3 minute-timestamp fix from round 4 holds under
  pandas 3.0.6 (both DST tests pass).

## See also

- `notes/ENGINE_SPEC.md` — the full, binding interface and accounting spec, including the verbatim
  "OWNER DECISIONS" section this page explains (implementation notes 8, 9 and 10 = the round-4,
  round-5 and round-6 fixes above).
- `docs/DECISIONS.md` (D19, D20, D28, D33, D34, D35) — the one-line summaries of these rules (and
  the round-3 to round-6 corrections above) alongside every other project decision.
- `tests/test_engine_*.py` — the adversarial test suite that found the edge cases above, and now
  encodes the owner's rulings on them.
