# cme_engine: a futures backtester in C++20

Fast, exact and without dependencies. It reads one panel of daily CME futures data (made by `python -m src.cme.data build`),
runs 85 classic strategies and several competing AI traders under the same trading rules and costs, and tests the results.

```
cmake -S . -B build && cmake --build build -j        # or: bash build.sh
build/cme_engine                                      # list of commands
build/cme_engine rules --panel ../../data/cme/panel_dev
build/cme_tests                                       # the engine's own checks
```

Same input, same output: every random number comes from `src/rng.hpp` and results do not depend on the number of threads.

## The exact rules (enough to rebuild the engine from this text)

Notation: day `t`, market `j`. "Quote" = a day with `ok = 1`. All formulas for day `t` use data up to and including day `t`.

**Panel.** `<stem>.txt`: line 1 `CMEPANEL 1`; line 2 `T N F`; line 3 the F field names; line 4 the T dates (yyyymmdd); then N
lines `symbol group mult tick fee half_spread`. `<stem>.bin`: F tables of T x N little-endian doubles, row by row, in the order
of line 3. Fields: `price`, `chg` (points gained since yesterday by one long contract, rolls handled), `carry` (yearly roll
yield in points), `ok` (0/1), `roll` (1 = last close in an old contract).

**Volatility** `sig` (points per day). Per market, over its quotes only. The first quote has no change. For the n-th change c
(n = 1, 2, ...): `fast += max(2/33, 1/n) * (c^2 - fast)`, `slow += max(2/2521, 1/n) * (c^2 - slow)`, both starting at 0. From the
40th change on `sig = 0.7 * sqrt(fast) + 0.3 * sqrt(slow)`; before that it is missing. On days without a quote `sig` keeps its last value.

**Scaled move** `z` = c / (sig after the previous quote), limited to -8 .. +8; exists only on quotes where that earlier sig exists.
`cumz` = running sum of z, missing until the 41st change, kept on days without a quote.

**Live.** A market may be held on day t when it has had at least 252 changes, its last quote is at most 5 rows old, and one trade
costs at most 2% of a year's risk: `(fee + half_spread*mult) * era <= 0.02 * sig * mult * sqrt(252)`. `era` = 3 for dates before
1995-01-01, 2 before 2005-01-01, else 1.

**Forecast.** A raw signal is kept only for live markets. Then it is multiplied by `10 / average(|signal|)`, where the average is over
all live values of all markets from the first day up to and including day t (at least 500 values, otherwise missing), and
limited to -20 .. +20.

**Risk shares** on day t, over the markets that are live and have a forecast: a group with n such markets gets a share
proportional to sqrt(n), split equally among its markets; the shares sum to 1.

**Position before scaling:** `unit = share * capital * (0.10/sqrt(252)) / (mult * sig) * forecast/10`. `average position` = the same
with forecast = 10.

**Scale** on day t: let `u(s) = sum_j unit(s-1-lag, j) * mult_j * chg(s, j) / capital` for every day s <= t on which at least one of
those units is not zero. With q = 0.5^(1/126): `num = q*num + u^2`, `den = q*den + 1` over those days. When there are at least 60 of
them, `scale = min(4, (0.10/sqrt(252)) / sqrt(num/den))`; before that 0.

**Trading.** At the close of day s (only markets with a quote on s) the wanted position is `unit(s-lag) * scale(s-lag)`. There is a
no-trade zone of 10% of `average position(s-lag) * scale(s-lag)` on both sides: inside it nothing happens, outside it the position
moves to the nearest edge. With whole contracts both edges are rounded to the nearest integer first (halves away from zero).
Standard lag = 1. The simulation starts flat on its first day.

**Profit** of day s = position held after the close of s-1 x mult x chg(s), divided by capital. **Cost** of day s = contracts traded x
(fee + half_spread*mult) x era x stress, plus, when `roll(s) = 1`, position held after the trade x (2*fee + half_spread*mult) x era x
stress. Net = profit - cost. Capital is constant; interest is not counted.

**Turnover** = sum over trades of |size| / (average position x scale), per year of 252 days, per market held on average.

**Three signals used for the cross-check.** Exponential average with span s: `q = 1 - 2/(s+1)`, `num = q*num + x`, `den = q*den + 1`,
value = num/den, over quotes only (missing x is skipped). Signals change on quotes only and are kept until the next quote.
- `ewmac_L`: (average of span L minus average of span 4L of the running sum of price changes) / sig, from the (4L+1)-th quote on.
- `carry_S`: exponential average of span S of `carry / (sig * sqrt(252))`, each value limited to -5 .. +5.
- `xsmom_L`: `cumz(now) - cumz(L quotes ago)`, minus the mean of that number over the live markets of the same group (at least 3
  markets, otherwise missing).
