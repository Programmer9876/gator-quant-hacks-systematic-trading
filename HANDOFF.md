# HANDOFF: Vegas jets → casino stocks backtest (Gator Quant Hacks)

## Goal
Test whether private-jet traffic into Las Vegas predicts casino stock returns, after realistic costs.
Hackathon scoring is **Sharpe and max drawdown**. Keep the code simple and well commented (owner's Python is basic).
Work in small steps and **stop at every ✅ checkpoint** to summarize results before moving on.

## Files in this folder (already built and validated; do not rebuild)
- `model_data.csv`: monthly master table, 2015-01 → 2026-08. Main input.
- `opsnet_daily.csv`: daily FAA counts for LAS, HND, VGT, TEB, PBI (for event weekends, if needed).
- `opsnet_monthly.csv`, `strip_gaming_monthly.csv`: components of model_data.
- `get_market_data.py`: pulls daily prices (yfinance) and FRED macro data → `prices_daily.csv`, `market_macro_monthly.csv`.

### `model_data.csv` dictionary (gaming $ in thousands; `_yoy` = 12-month % change; hold = fraction)
| Column(s) | Meaning | Source |
|---|---|---|
| vegas_private, vegas_yoy | Air taxi + general aviation ops at LAS+HND+VGT | FAA OPSNET |
| natl_control_yoy, excess_natl | National ex-Vegas private ops YoY; vegas_yoy minus it | FAA OPSNET |
| tebpbi_control_yoy, excess_tebpbi | Old TEB/PBI control (robustness only) | FAA OPSNET |
| bizjet_ops, longrange_ops, lr_share, lr_share_chg | Business-jet and long-range-jet ops at Vegas (G-IV/V/650/700/800, Global, Falcon 7X/8X/6X/900); long-range share of bizjets and its 12-month change | FAA TFMSC |
| longrange_yoy, longrange_excess_natl, bizjet_yoy, bizjet_excess_natl | YoY versions, and minus the national control | FAA TFMSC |
| foreign_* | Foreign-to-US arrivals (too thin, ~29/mo; ignore except robustness) | FAA TFMSC |
| bacc_handle, bacc_win, bacc_hold | Las Vegas Strip baccarat volume, win, hold (2016-03 → 2026-02) | NGCB via UNLV |
| slot_handle, slot_win, nonbacc_table_handle, strip_total_win (+ _yoy) | Strip mass-market volume and total win | NGCB via UNLV |
| exp_bacc_hold, hold_luck, luck_dollars_k | Expected hold (prior 12 months only), actual minus expected, luck in $k | derived |
| cny_month, covid_flag | Chinese New Year month; 2020-03 → 2022-06 (exclude these months from signals) | derived |

Validation already done: all FAA files reconcile to report totals; Strip win/handle/hold reconcile every month and match LVCVA 2024 figures.

### Findings so far (80 non-COVID months, contemporaneous correlations)
- `excess_natl` vs slot_handle_yoy: **+0.46**; vs bacc_handle_yoy: +0.08 (crowd signal).
- `longrange_excess_natl` vs bacc_handle_yoy: **+0.45**; `lr_share_chg`: **+0.46**; vs slots: ~0 (whale signal).
- hold_luck swings ~4.3 pts/month (≈ ±$30M Strip win).

## Ground rules
1. **No look-ahead.** Every signal can only use data public at trade time (timing table below).
2. **Pre-registered primary spec** = the sleeves below, exactly as written. Log every other variant you try to `results/runs.csv` and report them all.
3. **Holdout:** develop on data through 2024-12. Run 2025-01 onward **once**, at the end, after I approve.
4. Skip trades whose signal month has `covid_flag == 1`.
5. Universe: MGM and WYNN (core). CZR only through 2026-02-25 (it has been under a $31 cash takeover since). LVS has had no Vegas properties since Feb 2022, so don't use it for Vegas signals. Flag MGM's People Inc. takeover-bid period (find the dates) and report results with and without it.
6. Ask before spending more than $10 of Databento credits, changing the primary spec, or touching the holdout.

## Information timing (month t data)
| Data | Public when | Use |
|---|---|---|
| FAA OPSNET | 20th of month t+1 (next trading day if weekend) | Sleeve A |
| NGCB gaming report | Late month t+1 (e.g., Jan 2026 data out Feb 27; Jun 2026 out Jul 28) | event dates, Sleeve C |
| TFMSC long-range | FAA posts up to 31 days after month end (too late live) | Sleeve B, see note |

**Sleeve B note:** live, the long-range count would come from daily ADS-B tracking (OpenSky), available on day 1 of month t+1. Run two versions: (i) available on the first trading day of t+1 (assumes live ADS-B tracking matches TFMSC; label this as an assumption), and (ii) a conservative version available 31 days after month end.

## Steps and checkpoints

**Step 0: data**
- Run `get_market_data.py`.
- Databento (API key from env var `DATABENTO_API_KEY`, never hardcode): `XNAS.ITCH`, symbols MGM, WYNN, RRR, BYD, LVS, SPY, schemas `ohlcv-1h` and `ohlcv-1m`, 2018-05-01 → 2026-09-30 (estimated $3.61 total). Convert timestamps to America/New_York. Bars are Nasdaq-venue only: use them for timing, and use yfinance volume for liquidity.
- Build `ngcb_release_dates.csv` (one release date per data month) from NGCB press releases or news. If a date can't be found, use the last business day of t+1, flag it, and test ±3 days.
- ✅ Checkpoint: data coverage table and release-date table.

**Step 1: gate. Does the market react to NGCB reports?**
- Event study: hedged return (MGM/WYNN minus hedge) from the close before release to the close after, regressed on strip_total_win_yoy, bacc_handle_yoy, and hold_luck. Use hourly bars to show when the move happens.
- ✅ Checkpoint: if the release-day reaction is unrelated to the numbers (|t| < 1.5), say so plainly. Sleeves A and B then have limited trading value; continue anyway, but flag it.

**Step 2: sleeves (primary spec)**
Standardize every signal with an expanding-window z-score that uses only past data.
- **Sleeve A (crowd):** signal z(`excess_natl`). Enter at the next hourly bar open after OPSNET release; exit at the close of the trading day after the NGCB release for the same month. Long if z > 0, short if z < 0, size ∝ z capped at ±2.
- **Sleeve B (whales):** signal z(`longrange_excess_natl`); robustness with z(`lr_share_chg`). Entry per the timing note; exit as in Sleeve A.
- **Sleeve C (hold-luck reversal):** after the NGCB release for month t, if z(hold_luck) < −1 go long, if > +1 go short, else flat. Hold 20 trading days (5 days as robustness).
- Trade an equal-weight MGM+WYNN basket. **Primary hedge:** equal-weight RRR+BYD, dollar-neutral. Robustness: SPY hedge, beta-neutral.
- ✅ Checkpoint: per-sleeve gross results.

**Step 3: costs**
Per side: fee 1 bp + half-spread + impact. Half-spread: measure from Databento `tbbo` for MGM and WYNN on 20 random trading days (seed 42; run `get_cost` first, cap $10) as median |price − mid| / mid; default 3 bps if unavailable. Impact = 0.7 × σ_daily × √(notional / ADV$), with σ from 60-day daily returns and ADV from 60-day yfinance dollar volume. Short borrow 0.5%/yr. Fill at the next hourly bar open after information is public (fallback: next daily open).
Sensitivities: 2× spread, impact constant 1.0.
- ✅ Checkpoint: gross vs net per sleeve.

**Step 4: metrics and combination**
- Per sleeve: annualized Sharpe, max drawdown, Calmar, hit rate, number of trades, mean trade return (gross/net), t-stat.
- Capacity curve: net Sharpe vs notional per trade, $100k → $20M.
- Combined: average the sleeve z-scores, vol-target to 10% annualized (60-day lookback). If the repo already has a portfolio (e.g., short-vol + trend), add this as a sleeve and report the blended Sharpe, max drawdown, and correlation to the rest.
- ✅ Checkpoint: results table with the primary spec highlighted and all variants listed.

**Step 5: holdout (only after I approve):** run 2025-01 onward once and report it next to the development results.

## Deliverables
- `src/` with one short, commented script per step, and `results/` with `runs.csv`, tables, and plots (equity curves, drawdowns, event study, capacity curve).
- `README.md`: pre-registered spec, assumptions (especially Sleeve B timing), all variants tried, and limitations (80 months; contemporaneous correlations; Nasdaq-only bars).
