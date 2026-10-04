<!-- THESIS MERGE: ADDS a new top-level section "Risk Management Plan" to docs/THESIS.md (suggested position: after "9. Capacity & Deployable Liquidity", before "10. Holdout"). It replaces nothing. Rubric criterion 3 of the hackathon ("multiple contingencies and a thorough understanding of strategy risks"); decision D46. The short version for the quant note is docs/quant_note/sections/05_risk.md. -->
<!--
MERGE NOTES for the final thesis job (invisible when rendered)
1. Citation markers [K1]-[K21] are local to this file and defined under "Local references". Entries that already exist elsewhere: K12 = reference `ngcb_notice_2020_19` of docs/quant_note/references.json; K14 = `tsa_archive`; K19 = `bailey2014`, K20 = `bailey2017`, K21 = `benjamini1995` (text copied, so the merge can fold them). K1-K11, K13, K15-K18 are new and NOT yet in docs/SOURCES.md or the THESIS.md list.
2. Every number that comes from this project sits between two invisible HTML comments (the opening one reads k, a colon and the key name; the closing one reads /k) that tie it to results/tables/risk_note_keys.csv. `python -m src.risk_diagnostics --refresh-doc` rewrites the value from that table; tests/test_risk_diagnostics.py fails if a tag is stale. Do not retype a tagged number.
3. [PENDING: ...] marks a result that needs the final retrain (Steps 2-4 with the audit fixes, RM1 and RM2, model v1) or the holdout. None is estimated here. The list is at the end of the file.
4. Sections 7 (overlay specification) and 9 (operational contingencies) are written to be implemented as they stand; if the implementation differs, change this text in the same commit.
5. Only development data (dates up to 2024-12-31, decision D20) are used. No strategy profit-and-loss number entered the design of the plan: the price-only tables treat the long and the short spread symmetrically and do not depend on the signals.
-->

# Risk Management Plan

*How to read this file. Citation markers `[K1]` to `[K21]` are local and are defined under "Local references" at the end, each with publisher or author, year, title, URL or DOI, and the access date (2026-10-03). Every project number carries an invisible tag that ties it to a table in `results/tables/risk_*.csv`, written by `src/risk_diagnostics.py`. Text of the form `[PENDING: ...]` marks a result that does not exist yet and is not estimated. Everything below uses the development sample only (decision D20); no 2025 or 2026 price, return or profit-and-loss figure has been computed. Prices are close-to-close adjusted closes (dividends included, so a short leg pays them); "per side" means per dollar of one side's notional; dollar figures are at the base notional of $1,000,000 per side.*

## In brief

- **What the book is.** A dollar-neutral pair: long the equal-weight MGM and WYNN basket and short the equal-weight RRR and BYD hedge (or the reverse), sized by a z-score capped at plus or minus 2, $1,000,000 per side at weight 1, held for days to weeks around two public data releases.
- **Market-neutral on average, yet risky.** The beta of the unit spread to SPY is <!--k:beta_spread-->-0.02<!--/k--> (robust t-statistic <!--k:beta_spread_t-->-0.41<!--/k-->) because the basket (<!--k:beta_basket-->1.50<!--/k-->) and the hedge (<!--k:beta_hedge-->1.53<!--/k-->) load on the market alike. Its annualised volatility is still <!--k:vol_ann_spread-->32.9%<!--/k-->, the hedge removes only <!--k:var_removed_by_hedge-->43.4%<!--/k--> of the basket's variance, and the one-year rolling beta wanders between <!--k:rolling_beta_spread_min-->-0.39<!--/k--> and <!--k:rolling_beta_spread_max-->0.33<!--/k-->. The risks that matter are basis shocks, regime breaks and a thin hedge leg, not market direction.
- **Controls, all fixed before any profit-and-loss existed.** A size cap, dollar neutrality, a 10% volatility target with a 60-day lag, two regime switches (A1 and R3), a 10% participation cap, skip-on-mismatched-fills, bot exposure limits, and two overlays pre-registered in decision D46: RM1 (drawdown circuit breaker) and RM2 (earnings blackout). Section 7 gives both overlays as rules that can be coded directly; `src/risk_diagnostics.py` holds reference code and tests.
- **What the controls cost, measured.** The A1 window takes <!--k:a1_share_sessions_blocked-->27.0%<!--/k--> of all sessions out of the market and the real-time rule R3 takes <!--k:r3_share_sessions_blocked-->15.0%<!--/k-->, yet they remove only <!--k:a1_planned_trades_blocked-->5<!--/k--> and <!--k:r3_planned_trades_blocked-->2<!--/k--> of the <!--k:a1_planned_trades_total-->163<!--/k--> planned trades, because the primary specification already skips the COVID signal months. RM2 would block <!--k:rm2_blocked_share_lead7-->24.5%<!--/k--> of the planned entries.
- **Where the plan is weaker than it looks.** The bot's daily-loss kill switch is a placeholder and is not enforced. The planned book is above the bot's gross-exposure cap on <!--k:planned_share_sessions_above_bot_cap-->5.8%<!--/k--> of sessions, which the backtest never applies. RM2 stops new entries only, and <!--k:earn_in_hold_share_all-->49.7%<!--/k--> of the planned trades are already open when one of the four names reports. Borrow cost is an assumption, not data. The regime rules are fitted to one black swan, and <!--k:a1_planned_trades_total-->163<!--/k--> planned trades give little statistical power.
- **Not yet known.** The strategy-level stress results (CVaR of the net daily returns, drawdown inside the stress windows, worst trades, beta of the book to SPY, the volatility-target scale) exist only after the final retrain. Section 8 fixes the tests now and `python -m src.risk_diagnostics --strategy` produces them.

## 1. The risk map

Each row names a risk, what the development data say about it, the control, and what the system does when the control cannot work. "In backtest" means the engine applies the rule, so it is inside the reported results. "Overlay" means pre-registered in D46 and run as a variant at the final retrain. "Bot" means enforced by the paper-trading bot only. "Operating rule" means written down here for live use and not backtested.

| # | Risk | What the development data show | Control | If the control fails or its input is missing |
|---|---|---|---|---|
| 1 | Market direction | Spread beta to SPY <!--k:beta_spread-->-0.02<!--/k-->; one-year rolling beta from <!--k:rolling_beta_spread_min-->-0.39<!--/k--> to <!--k:rolling_beta_spread_max-->0.33<!--/k-->; beta on SPY-down days <!--k:beta_spread_spy_down_days-->-0.18<!--/k--> against <!--k:beta_spread_spy_up_days-->0.07<!--/k--> on up days | Dollar-neutral basket against hedge (in backtest); SPY beta hedge is a logged variant | Alert when the rolling beta leaves its development 5th to 95th percentile band (section 11) |
| 2 | Hedge basis and single-name shocks | Spread volatility <!--k:vol_ann_spread-->32.9%<!--/k-->; the two books correlate at only <!--k:corr_basket_hedge-->0.73<!--/k-->; worst day of the long spread <!--k:worst_day_long_spread_pct-->-40.3%<!--/k--> on <!--k:worst_day_long_spread_date-->2020-03-19<!--/k--> | Size cap, volatility target, regime switches, RM1 | A trade whose legs cannot all fill together is skipped (in backtest) |
| 3 | Earnings releases | On their own earnings-reaction sessions the four names move <!--k:earn_reaction_ratio_rrr-->2.1x<!--/k--> to <!--k:earn_reaction_ratio_byd-->2.9x<!--/k--> as much as on other days (<!--k:earn_n_events_total-->144<!--/k--> sessions) | RM2 entry blackout (overlay) | RM2 does not cover trades already open: <!--k:earn_in_hold_share_all-->49.7%<!--/k--> of planned trades hold through a release (section 7.3) |
| 4 | Take-over bids and deals | The MGM bid (2026) and the Caesars take-over are flagged in `data/corporate_events.csv`; neither falls in the development sample | Universe rules (LVS never, Caesars only to its last unaffected day); flagged windows are reported with and without | Operating rule: no new entry in a trade with a leg under a public proposal or definitive agreement; flatten at the next close if one is announced during the hold |
| 5 | Regime break (COVID) | Spread volatility <!--k:vol_ann_spread_covid_window-->46.8%<!--/k--> inside the A1 window against <!--k:vol_ann_spread_ex_covid-->26.0%<!--/k--> outside it | A1 (hindsight) and R3 (real time): trade = 0 | R3 does not catch the first leg of the 2020 crash (section 5.3) |
| 6 | Online channel substitution | The jets signal sees in-person demand only | Online-share sizing (O1) and model feature set F5 (D39, D43), as variants | Reported next to the primary specification |
| 7 | Overfitting and small samples | <!--k:a1_planned_trades_total-->163<!--/k--> planned primary trades in the development sample | Pre-registered specification, every variant logged and counted, deflated Sharpe ratio, holdout run once, simple rules preferred to ML | Decommission rule (section 11) |
| 8 | Late, missing or revised releases | NGCB is public <!--k:ngcb_lag_min_days-->24<!--/k--> to <!--k:ngcb_lag_max_days-->34<!--/k--> days after month end; the OPSNET to NGCB gap is <!--k:opsnet_to_ngcb_gap_min_days-->3<!--/k--> to <!--k:opsnet_to_ngcb_gap_max_days-->14<!--/k--> days | No value, no trade; first published value only (section 9) | Operating time stop of <!--k:time_stop_sessions-->35<!--/k--> sessions |
| 9 | Price data or vendor outage | A missing bar skips the trade instead of stopping the run (D35) | Skip in backtest; stale-data block in the bot (<!--k:bot_stale_sessions-->3<!--/k--> sessions) | No new entries; exits and reductions still go through |
| 10 | Execution | Legs fill in the same session by the same source or the trade is skipped (D19, D28); early closes are hard-coded | In backtest | Skipped trades are counted by reason for every sleeve |
| 11 | Liquidity | An RRR position at the z cap is <!--k:rrr_pct_adv_w2-->4.9%<!--/k--> of its median daily dollar volume (<!--k:rrr_pct_adv_p05_w2-->8.8%<!--/k--> on a thin day); BYD <!--k:byd_pct_adv_w2-->2.2%<!--/k-->, MGM <!--k:mgm_pct_adv_w2-->0.5%<!--/k--> | 10% participation cap in the execution-realism variant; per-name cap of <!--k:bot_per_name_cap_mult-->2.0x<!--/k--> base notional (bot) | The unfilled fraction is reported, never silently completed |
| 12 | Short side | Borrow is assumed at a flat rate, not observed; RRR paid <!--k:rrr_n_special_dividends-->3<!--/k--> dividends of 1% of price or more, the largest <!--k:rrr_max_dividend_yield_pct-->5.9%<!--/k--> | Locate before each short; total-return accounting books dividends | Hedge leg unavailable: SPY beta hedge. Strip leg unavailable: skip (section 4) |
| 13 | Stacked exposure and leverage | The planned book reaches <!--k:planned_max_gross_mult-->10.0x<!--/k--> base notional gross and is above the bot cap on <!--k:planned_share_sessions_above_bot_cap-->5.8%<!--/k--> of sessions; the volatility-target scale is capped at <!--k:vol_scale_cap-->5.0x<!--/k--> | Bot gross cap of <!--k:bot_gross_cap_mult-->4.0x<!--/k-->; volatility target (in backtest) | The bot refuses entries that add risk (paper mode) |
| 14 | Operations | Paper and live modes are locked; the daily-loss kill switch (a loss of <!--k:bot_daily_loss_kill_pct-->5.0%<!--/k--> of base notional) is NOT enforced | Mode locks; RM1 is the backtested analogue | Wire the kill switch before any live use (open item) |
| 15 | Alpha decay and crowding | Capacity is small (section 6) | Decommission rule (section 11) | Stop, then re-register as a new experiment |

Table R1: the risk map. Every figure is read from `results/tables/risk_note_keys.csv`.

## 2. Position sizing, caps and leverage

### 2.1 What one trade is

A sleeve turns one public data release into one trade. Its weight is the expanding z-score of the signal, computed only from earlier months and capped at plus or minus 2 for Sleeves A and B, and plus or minus 1 for Sleeve C (decision D6). Weight 1 means $1,000,000 long the basket and $1,000,000 short the hedge, so one trade at the cap holds $2,000,000 per side. Positions drift with prices after entry (no daily rebalancing), trades that overlap in time add, and every trade exits at a fixed event: the close of the session after the NGCB report for Sleeves A and B, 20 sessions later for Sleeve C.

There is no price-based stop-loss inside a trade. That is deliberate. The edge, if any, is a timing edge between two public releases, so a price stop would change the strategy into a different one, introduce path dependence that the pre-registered tests do not cover, and add variants that must be counted as trials. The size of a single trade's loss is limited instead by the weight cap, by the dollar-neutral hedge, by the short fixed holding period (the longest planned hold is <!--k:planned_hold_sessions_max_A-->9<!--/k--> sessions for Sleeve A, <!--k:planned_hold_sessions_max_B_live-->23<!--/k--> for Sleeve B and <!--k:planned_hold_sessions_max_C20-->20<!--/k--> for Sleeve C) and by the overlays of section 7.

### 2.2 How large a single trade's loss can be (price-only)

The table gives the tail of the buy-and-hold unit spread over the horizons the sleeves use, measured on every start date of the common sample (2016-04-28 to 2024-12-31, <!--k:n_obs-->2,184<!--/k--> daily observations). CVaR 95 is the average loss in the worst 5% of windows [K5]. The windows overlap, so the figures are descriptive, not independent estimates. The "outside the COVID window" columns use only windows that lie entirely outside 2020-03-01 to 2022-06-30, which is what the A1 and R3 rules leave tradable.

| Horizon | Side | CVaR 95, all windows | in dollars at weight 1 | CVaR 95, outside the COVID window | in dollars at weight 1 |
|---|---|---|---|---|---|
| 5 sessions (Sleeve A) | long spread | <!--k:cvar95_5d_long_spread_pct-->10.1%<!--/k--> | <!--k:cvar95_5d_long_spread_usd_base-->$101,493<!--/k--> | <!--k:cvar95_5d_long_spread_excovid_pct-->8.0%<!--/k--> | <!--k:cvar95_5d_long_spread_excovid_usd_base-->$80,435<!--/k--> |
| 5 sessions (Sleeve A) | short spread | <!--k:cvar95_5d_short_spread_pct-->9.0%<!--/k--> | <!--k:cvar95_5d_short_spread_usd_base-->$90,165<!--/k--> | <!--k:cvar95_5d_short_spread_excovid_pct-->8.1%<!--/k--> | <!--k:cvar95_5d_short_spread_excovid_usd_base-->$80,661<!--/k--> |
| 20 sessions (Sleeves B and C) | long spread | <!--k:cvar95_20d_long_spread_pct-->18.5%<!--/k--> | <!--k:cvar95_20d_long_spread_usd_base-->$185,073<!--/k--> | <!--k:cvar95_20d_long_spread_excovid_pct-->15.1%<!--/k--> | <!--k:cvar95_20d_long_spread_excovid_usd_base-->$150,830<!--/k--> |
| 20 sessions (Sleeves B and C) | short spread | <!--k:cvar95_20d_short_spread_pct-->15.3%<!--/k--> | <!--k:cvar95_20d_short_spread_usd_base-->$153,089<!--/k--> | <!--k:cvar95_20d_short_spread_excovid_pct-->14.5%<!--/k--> | <!--k:cvar95_20d_short_spread_excovid_usd_base-->$145,238<!--/k--> |

Table R2: tail loss of the unit spread, as a percentage of one side's notional (source: `risk_horizon_tail.csv`). Dollar columns are for weight 1; double them at the z cap.

A full-size trade at the cap can therefore lose roughly twice the dollar column in a bad (1-in-20) window. The one-day figures are in `risk_spread_summary.csv`: the one-day CVaR 95 is <!--k:cvar95_1d_long_spread_pct-->4.7%<!--/k--> for the long spread and <!--k:cvar95_1d_short_spread_pct-->4.3%<!--/k--> for the short spread.

### 2.3 Stacked exposure: backtest, bot and the volatility target

The three sleeves trade on their own calendars, so their trades overlap. From the planned trade lists (signal-built, dates and weights only, no prices) the primary specification has <!--k:planned_n_planned_trades-->163<!--/k--> trades in the development sample. The book is flat on <!--k:planned_share_sessions_flat-->31.5%<!--/k--> of the sessions between the first entry and the last exit (all of 2021, because the COVID signal months are skipped), averages <!--k:planned_mean_gross_mult_when_active-->2.2x<!--/k--> base notional gross while a position is open, and reaches <!--k:planned_max_gross_mult-->10.0x<!--/k--> when all three sleeves sit at their caps in the same direction. "Gross" here is the bot's measure: long plus short dollars after netting trades by stock, divided by the base notional.

The bot refuses any order that would take gross exposure above <!--k:bot_gross_cap_mult-->4.0x<!--/k--> base notional or one name above <!--k:bot_per_name_cap_mult-->2.0x<!--/k-->. The backtest has no such cap, so on <!--k:planned_n_sessions_above_bot_cap-->114<!--/k--> sessions (<!--k:planned_share_sessions_above_bot_cap-->5.8%<!--/k-->) a paper-trading bot would hold less than the backtest does. For 2024 the same calculation gives <!--k:planned_2024_sessions_above_bot_cap-->18<!--/k--> sessions, the number reported by the bot's own 2024 replay (`docs/DEMO.md`, section 7). The difference between the two is a disclosed deviation, not a bug; the replay deliberately does not enforce the limits so that it can reproduce the backtest exactly.

The headline book is the equal average of the sleeves' daily net returns, scaled each day by a factor `target / realised volatility`, where realised volatility is the 60-session standard deviation of the unscaled book up to the previous day, and the factor is capped at <!--k:vol_scale_cap-->5.0x<!--/k--> (decision D29; `src/lib/metrics.py`, `vol_target`). Targeting volatility raises Sharpe ratios in equities and shrinks left tails because losses tend to arrive when volatility, and therefore the scale-down, is already high [K1] [K2] [K3]. The weakness of the method is the mirror image: after a quiet stretch the factor is large. An event-driven book has many zero days, so its trailing volatility can be low just before a shock. The cap is the only defence in the specification, and the plan adds a measurement: how often the scale sits at its cap and how large its 95th percentile is. [PENDING: strategy-level scale statistics from `python -m src.risk_diagnostics --strategy` after the final retrain, keys `strat_vt_scale_p95` and `strat_vt_share_at_cap`.]

## 3. Hedge construction, market risk and basis risk

### 3.1 Construction

The primary hedge is the equal-weight RRR and BYD pair, dollar-neutral at entry (hedge notional equals basket notional). The reason is economic, not statistical: MGM and WYNN earn most of their Las Vegas profit on the Strip, where high-end visitors and baccarat matter, while Red Rock and Boyd are weighted to Las Vegas locals and regional markets. Differencing the two isolates the high-end Strip component from the Las Vegas economy and the gaming sector as a whole. The beta-neutral SPY hedge is a robustness variant. MGM and WYNN also own Macau operations that RRR and BYD do not; that exposure is left in the spread and treated as a control only (D10).

### 3.2 Betas and correlations

Betas are ordinary least squares slopes of daily adjusted-close returns on SPY, with heteroskedasticity-robust (HC1) standard errors, on the <!--k:n_obs-->2,184<!--/k--> days from <!--k:first_date-->2016-04-28<!--/k--> (the first return of RRR) to <!--k:last_date-->2024-12-31<!--/k-->.

| Series | Beta to SPY | Annualised volatility |
|---|---|---|
| MGM | <!--k:beta_mgm-->1.60<!--/k--> | <!--k:vol_ann_mgm-->46%<!--/k--> |
| WYNN | <!--k:beta_wynn-->1.41<!--/k--> | <!--k:vol_ann_wynn-->48%<!--/k--> |
| RRR | <!--k:beta_rrr-->1.55<!--/k--> | <!--k:vol_ann_rrr-->51%<!--/k--> |
| BYD | <!--k:beta_byd-->1.50<!--/k--> | <!--k:vol_ann_byd-->45%<!--/k--> |
| Basket (MGM, WYNN) | <!--k:beta_basket-->1.50<!--/k--> | <!--k:vol_ann_basket-->43.8%<!--/k--> |
| Hedge (RRR, BYD) | <!--k:beta_hedge-->1.53<!--/k--> | n/a |
| Unit spread (basket minus hedge) | <!--k:beta_spread-->-0.02<!--/k--> | <!--k:vol_ann_spread-->32.9%<!--/k--> |

Table R3: betas and volatilities (source: `risk_leg_betas.csv`). The spread beta is the basket beta minus the hedge beta by linearity; it is <!--k:beta_spread_pre_covid-->0.00<!--/k--> before the COVID window, <!--k:beta_spread_covid_window-->-0.06<!--/k--> inside it and <!--k:beta_spread_post_covid-->0.06<!--/k--> after it.

Within each pair the legs are far from interchangeable: MGM and WYNN correlate at <!--k:corr_mgm_wynn-->0.74<!--/k-->, RRR and BYD at <!--k:corr_rrr_byd-->0.79<!--/k-->, and the two books at <!--k:corr_basket_hedge-->0.73<!--/k-->. The unit spread has almost no correlation with SPY (<!--k:corr_spread_spy-->-0.01<!--/k-->).

### 3.3 What the hedge does and does not remove

Beta neutrality on average does not make the spread safe. Its annualised volatility is <!--k:vol_ann_spread-->32.9%<!--/k--> against <!--k:vol_ann_basket-->43.8%<!--/k--> for the unhedged basket, so the dollar-neutral hedge removes <!--k:var_removed_by_hedge-->43.4%<!--/k--> of the basket's variance and leaves the rest. Three further facts from the same table of statistics:

- **The beta moves.** The one-year rolling beta of the spread (lagged one session, so it uses only past data, like the engine's own beta hedge) has a 5th to 95th percentile band of <!--k:rolling_beta_spread_p05-->-0.22<!--/k--> to <!--k:rolling_beta_spread_p95-->0.27<!--/k-->. At weight 1 that is a market exposure of a few hundred thousand dollars of SPY-equivalent, in either direction, hidden inside an average of zero.
- **Tails are fat and COVID-driven.** The excess kurtosis of the daily spread is <!--k:excess_kurtosis_spread-->69.18<!--/k--> and its skewness <!--k:skew_spread-->-3.05<!--/k-->. The worst day for the long spread was <!--k:worst_day_long_spread_date-->2020-03-19<!--/k-->, two days after the Nevada closure order: the hedge basket rose <!--k:worst_long_day_hedge_pct-->48.4%<!--/k--> (RRR <!--k:worst_long_day_rrr_pct-->53.7%<!--/k-->, BYD <!--k:worst_long_day_byd_pct-->43.0%<!--/k-->) while the basket rose only <!--k:worst_long_day_basket_pct-->8.1%<!--/k--> (MGM <!--k:worst_long_day_mgm_pct-->7.8%<!--/k-->, WYNN <!--k:worst_long_day_wynn_pct-->8.3%<!--/k-->), a one-day result of <!--k:worst_day_long_spread_pct-->-40.3%<!--/k--> of one side's notional. The worst day for the short spread was <!--k:worst_day_short_spread_date-->2020-11-09<!--/k--> (<!--k:worst_day_short_spread_pct-->-18.3%<!--/k-->), when the basket rose <!--k:worst_short_day_basket_pct-->21.3%<!--/k--> (WYNN <!--k:worst_short_day_wynn_pct-->27.7%<!--/k-->) against <!--k:worst_short_day_hedge_pct-->2.9%<!--/k--> for the hedge. Outside the COVID window the volatility of the spread is <!--k:vol_ann_spread_ex_covid-->26.0%<!--/k-->, inside it <!--k:vol_ann_spread_covid_window-->46.8%<!--/k-->.
- **The dollar-neutral ratio is not the minimum-variance ratio.** A regression of the basket on the hedge gives a variance-minimising hedge notional of <!--k:min_var_hedge_ratio-->0.70<!--/k--> per dollar of basket, which would lower the spread's volatility to <!--k:vol_ann_spread_minvar-->30.1%<!--/k-->. This is an in-sample number on the whole development sample, not an out-of-sample hedge ratio, and the specification was fixed in advance as dollar-neutral; it is recorded here as an untested alternative, not adopted. A SPY beta hedge, the other logged alternative, has a volatility of <!--k:vol_ann_spread_spyhedge-->35.8%<!--/k-->, which is <!--k:ratio_vol_spyhedge_to_dollar_neutral-->1.09<!--/k--> times that of the dollar-neutral spread, so using it as a fallback (section 4) costs some basis risk and removes the market beta by construction.

### 3.4 Single-name shocks the hedge cannot absorb

The hedge is two names against two names, so a shock to one name moves the spread by half of that name's move and nothing on the other side offsets it. Three episodes inside the development sample show the size (price-only, both signs of the spread):

- **Wynn, January 2018.** The Wall Street Journal reported allegations of sexual misconduct against the company's chief executive, and the stock fell more than 10% that day [K17]. On the first day the long spread (long Strip) returned <!--k:stress_wynn_scandal_first_day_long_pct-->-4.1%<!--/k-->; over the window to the chief executive's resignation (`data/corporate_events.csv`) it returned <!--k:stress_wynn_scandal_window_long_pct-->-8.3%<!--/k-->, with a worst point of <!--k:stress_wynn_scandal_window_worst_path_long_pct-->-9.3%<!--/k-->.
- **MGM, September 2023.** MGM disclosed that it had identified a cybersecurity issue affecting certain of its systems [K18]. From the last close before the disclosure to 2023-09-20 the long spread returned <!--k:stress_mgm_cyberattack_window_long_pct-->-5.5%<!--/k-->.
- **The locals, April 2024.** Boyd reported first-quarter results after the close on 2024-04-25 and said that its Las Vegas Locals segment faced competitive pressure [K15]; the stock fell on the next session and analysts lowered their price targets [K16]. On 2024-04-26 BYD returned <!--k:boyd_day_byd_pct-->-15.4%<!--/k--> and RRR <!--k:boyd_day_rrr_pct-->-8.6%<!--/k--> (RRR's own results were released later, so its fall was not its own earnings news), while SPY rose. The short spread, long the locals, returned <!--k:stress_locals_shock_boyd_q1_2024_day_short_pct-->-10.4%<!--/k--> in a day. This is the case that shows the hedge leg is itself a source of risk: it was a Las Vegas-specific shock to the names that are supposed to hedge Las Vegas.

### 3.5 Scenario table

Each scenario opens a position at the close on the entry date and values it at the close on the exit date, once as a long spread and once as a short spread. "Worst point" is the lowest value of the position's profit-and-loss on any close inside the window, as a percentage of one side's notional. The market windows are found from the SPY price series (high to low inside a fixed search range), not typed in.

| Scenario | From close | To close | Sessions | SPY | Long spread: end | Long spread: worst point | Short spread: end | Short spread: worst point |
|---|---|---|---|---|---|---|---|---|
| COVID crash, SPY high to low | <!--k:stress_covid_crash_spy_peak_to_trough_entry-->2020-02-19<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_exit-->2020-03-23<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_sessions-->23<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_spy_pct-->-33.7%<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_long_pct-->3.6%<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_worst_path_long_pct-->-4.1%<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_short_pct-->-3.6%<!--/k--> | <!--k:stress_covid_crash_spy_peak_to_trough_worst_path_short_pct-->-12.4%<!--/k--> |
| Nevada closure (R1) | <!--k:stress_nv_closure_r1_entry-->2020-03-16<!--/k--> | <!--k:stress_nv_closure_r1_exit-->2020-06-03<!--/k--> | <!--k:stress_nv_closure_r1_sessions-->55<!--/k--> | <!--k:stress_nv_closure_r1_spy_pct-->30.9%<!--/k--> | <!--k:stress_nv_closure_r1_long_pct-->-43.4%<!--/k--> | <!--k:stress_nv_closure_r1_worst_path_long_pct-->-56.1%<!--/k--> | <!--k:stress_nv_closure_r1_short_pct-->43.4%<!--/k--> | <!--k:stress_nv_closure_r1_worst_path_short_pct-->-7.3%<!--/k--> |
| 2022 bear market, SPY high to low | <!--k:stress_bear_2022_spy_peak_to_trough_entry-->2022-01-03<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_exit-->2022-10-12<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_sessions-->195<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_spy_pct-->-24.5%<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_long_pct-->-8.3%<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_worst_path_long_pct-->-9.9%<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_short_pct-->8.3%<!--/k--> | <!--k:stress_bear_2022_spy_peak_to_trough_worst_path_short_pct-->-10.8%<!--/k--> |
| Q4 2018 sell-off, SPY high to low | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_entry-->2018-09-20<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_exit-->2018-12-24<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_sessions-->65<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_spy_pct-->-19.3%<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_long_pct-->10.5%<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_worst_path_long_pct-->-3.8%<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_short_pct-->-10.5%<!--/k--> | <!--k:stress_selloff_q4_2018_spy_peak_to_trough_worst_path_short_pct-->-12.6%<!--/k--> |
| Wynn allegations to resignation | <!--k:stress_wynn_scandal_window_entry-->2018-01-25<!--/k--> | <!--k:stress_wynn_scandal_window_exit-->2018-02-06<!--/k--> | <!--k:stress_wynn_scandal_window_sessions-->8<!--/k--> | <!--k:stress_wynn_scandal_window_spy_pct-->-5.0%<!--/k--> | <!--k:stress_wynn_scandal_window_long_pct-->-8.3%<!--/k--> | <!--k:stress_wynn_scandal_window_worst_path_long_pct-->-9.3%<!--/k--> | <!--k:stress_wynn_scandal_window_short_pct-->8.3%<!--/k--> | <!--k:stress_wynn_scandal_window_worst_path_short_pct-->4.1%<!--/k--> |
| MGM cybersecurity incident | <!--k:stress_mgm_cyberattack_window_entry-->2023-09-08<!--/k--> | <!--k:stress_mgm_cyberattack_window_exit-->2023-09-20<!--/k--> | <!--k:stress_mgm_cyberattack_window_sessions-->8<!--/k--> | <!--k:stress_mgm_cyberattack_window_spy_pct-->-1.2%<!--/k--> | <!--k:stress_mgm_cyberattack_window_long_pct-->-5.5%<!--/k--> | <!--k:stress_mgm_cyberattack_window_worst_path_long_pct-->-5.5%<!--/k--> | <!--k:stress_mgm_cyberattack_window_short_pct-->5.5%<!--/k--> | <!--k:stress_mgm_cyberattack_window_worst_path_short_pct-->1.0%<!--/k--> |
| Boyd results, locals sell-off | <!--k:stress_locals_shock_boyd_q1_2024_day_entry-->2024-04-25<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_exit-->2024-04-26<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_sessions-->1<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_spy_pct-->0.9%<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_long_pct-->10.4%<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_worst_path_long_pct-->10.4%<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_short_pct-->-10.4%<!--/k--> | <!--k:stress_locals_shock_boyd_q1_2024_day_worst_path_short_pct-->-10.4%<!--/k--> |

Table R4: price-only stress scenarios for one unit of the spread (source: `risk_stress_scenarios.csv`; the Route 91 window and the one-day windows of the Wynn and MGM episodes are in the same file).

Three lessons. First, "market-neutral" does not mean "insensitive to market stress": the long spread returned <!--k:stress_covid_crash_spy_peak_to_trough_long_pct-->3.6%<!--/k--> in the COVID crash, <!--k:stress_selloff_q4_2018_spy_peak_to_trough_long_pct-->10.5%<!--/k--> in the Q4 2018 sell-off and <!--k:stress_bear_2022_spy_peak_to_trough_long_pct-->-8.3%<!--/k--> in the 2022 bear market, with no stable sign, because the basis between Strip and locals names, not the market, drives the spread. Second, the path matters more than the end point: in the Nevada closure window the long spread finished <!--k:stress_nv_closure_r1_long_pct-->-43.4%<!--/k--> but was <!--k:stress_nv_closure_r1_worst_path_long_pct-->-56.1%<!--/k--> at its worst, and in the COVID crash the short spread ended <!--k:stress_covid_crash_spy_peak_to_trough_short_pct-->-3.6%<!--/k--> but stood at <!--k:stress_covid_crash_spy_peak_to_trough_worst_path_short_pct-->-12.4%<!--/k--> at its worst. Third, the sample's largest swings are all inside the COVID window, which is exactly what A1 and R3 are for; the single-name episodes outside it are several times smaller, but they recur.

## 4. The short side: borrow, dividends and short-sale rules

### 4.1 Borrow

The cost model charges borrow at <!--k:borrow_drag_A_assumed_bps-->1.12<!--/k--> basis points on average per Sleeve A trade, which is the flat 0.5% per year of the pre-registered cost model (HANDOFF, Step 3) applied to the short notional for the calendar days held. There is no borrow-fee data in the project: the rate is an assumption, and the one academic anchor is that the cost and availability of borrowing a stock are set in an active securities-lending market, stock by stock [K8]. The table therefore stresses the assumption instead of defending it.

| Sleeve | Planned trades | Mean hold (calendar days) | Longest hold | Borrow drag per trade at the assumed rate (bps of one side) | at 5% a year | at 25% a year |
|---|---|---|---|---|---|---|
| A | <!--k:n_trades_A-->66<!--/k--> | <!--k:hold_cal_days_mean_A-->8.21<!--/k--> | <!--k:hold_cal_days_max_A-->14<!--/k--> | <!--k:borrow_drag_A_assumed_bps-->1.12<!--/k--> | <!--k:borrow_drag_A_5pct_bps-->11.25<!--/k--> | <!--k:borrow_drag_A_25pct_bps-->56.25<!--/k--> |
| B (live timing) | <!--k:n_trades_B_live-->66<!--/k--> | <!--k:hold_cal_days_mean_B_live-->28.39<!--/k--> | <!--k:hold_cal_days_max_B_live-->34<!--/k--> | <!--k:borrow_drag_B_live_assumed_bps-->3.89<!--/k--> | <!--k:borrow_drag_B_live_5pct_bps-->38.90<!--/k--> | <!--k:borrow_drag_B_live_25pct_bps-->194.48<!--/k--> |
| C (20-day hold) | <!--k:n_trades_C20-->31<!--/k--> | <!--k:hold_cal_days_mean_C20-->29.32<!--/k--> | <!--k:hold_cal_days_max_C20-->32<!--/k--> | <!--k:borrow_drag_C20_assumed_bps-->4.02<!--/k--> | <!--k:borrow_drag_C20_5pct_bps-->40.17<!--/k--> | <!--k:borrow_drag_C20_25pct_bps-->200.84<!--/k--> |

Table R5: borrow drag from the planned trade lists (source: `risk_borrow_drag.csv`; hold lengths from entry session to exit session). Holds are short, so even an expensive borrow is a drag of tens of basis points for Sleeves B and C and a few for Sleeve A; the borrow assumption can matter only if it is wrong by an order of magnitude.

### 4.2 Dividends: the larger short-side cost

A short pays the dividends of the stock it is short. The engine's total-return accounting already books them, in both directions, in every backtested trade. The risk is the size of the irregular ones. RRR paid <!--k:rrr_n_special_dividends-->3<!--/k--> dividends worth 1% of its price or more, the largest on <!--k:rrr_max_dividend_date-->2021-11-22<!--/k--> at <!--k:rrr_max_dividend_yield_pct-->5.9%<!--/k--> of the previous close (a special payment that fell inside the COVID window and so outside every planned trade); its average yield over the sample was <!--k:rrr_avg_annual_yield_pct-->2.6%<!--/k--> a year. Across the planned trades the short legs paid <!--k:div_paid_total_usd_base-->$107,265<!--/k--> in total (in dollars at each trade's weight and the base notional) and the long legs received more, a net of <!--k:div_net_total_usd_base-->$29,160<!--/k-->. By sleeve:

| Sleeve | Trades that paid a dividend on a short leg | Mean paid per trade (bps of one side) | Largest paid in one trade | Mean received per trade |
|---|---|---|---|---|
| A | <!--k:div_paid_trades_A-->2<!--/k--> of <!--k:n_trades_A-->66<!--/k--> | <!--k:div_paid_mean_bps_A-->0.45<!--/k--> | <!--k:div_paid_max_bps_A-->15.54<!--/k--> | <!--k:div_received_mean_bps_A-->3.06<!--/k--> |
| B (live timing) | <!--k:div_paid_trades_B_live-->30<!--/k--> of <!--k:n_trades_B_live-->66<!--/k--> | <!--k:div_paid_mean_bps_B_live-->11.27<!--/k--> | <!--k:div_paid_max_bps_B_live-->86.24<!--/k--> | <!--k:div_received_mean_bps_B_live-->14.66<!--/k--> |
| C (20-day hold) | <!--k:div_paid_trades_C20-->15<!--/k--> of <!--k:n_trades_C20-->31<!--/k--> | <!--k:div_paid_mean_bps_C20-->14.36<!--/k--> | <!--k:div_paid_max_bps_C20-->47.92<!--/k--> | <!--k:div_received_mean_bps_C20-->12.79<!--/k--> |

Table R6: dividends on the planned trades (source: `risk_dividend_drag.csv`). A holder of record on the evening before the ex-dividend date pays or receives it, so a dividend counts when the ex-date is after the entry session and not after the exit session. The mean dividend paid by the short legs of Sleeves B and C is about three times the modelled borrow cost of Table R5, which is why the plan treats dividends, not the borrow fee, as the first-order short-side cost. Because the long side receives similar dividends the net effect is small, but the pair is not symmetric when the short leg is RRR.

The operating rule is to read the declared ex-dividend dates in the order preview (the bot's corporate-actions file already feeds its ledger), not to skip trades: the cost is known in advance and the backtest prices it.

### 4.3 The rule when a short cannot be borrowed

Before a trade with weight w is sent:

1. The short legs are the hedge names (RRR, BYD) if w is positive and the basket names (MGM, WYNN) if w is negative.
2. A locate is obtained for every short leg and the indicated fee is read. Regulation SHO requires the broker to have borrowed the stock, made a bona fide arrangement to borrow it, or have reasonable grounds to believe it can be borrowed for delivery on the settlement date, before the short sale [K9].
3. If every short leg can be located at a fee no higher than ten times the modelled rate (5% a year), the trade goes as specified.
4. If w is positive and a hedge leg cannot be located, or costs more than that, the whole hedge is replaced by SPY, beta-neutral (hedge notional equal to the basket notional times the basket's beta to SPY over the 252 sessions before entry), which is the pre-registered robustness hedge. The trade is tagged `hedge_fallback_spy` and reported separately; it is not part of the primary results.
5. If w is negative and a Strip leg cannot be located, or costs more than that, the trade is skipped, by the project's default that a trade that cannot go through does not go through (decision D19). No substitute short exists inside the allowed universe (LVS and Caesars are excluded by D10 and the universe rules).
6. Every fallback and every skip is logged with its reason and counted.

The fallback is not free. The SPY-hedged spread has an annualised volatility of <!--k:vol_ann_spread_spyhedge-->35.8%<!--/k--> against <!--k:vol_ann_spread-->32.9%<!--/k--> for the dollar-neutral pair (<!--k:ratio_vol_spyhedge_to_dollar_neutral-->1.09<!--/k--> times as much), but a market beta of about zero by construction. The ten-times threshold is an operating rule chosen to fire only in genuine hard-to-borrow cases; at 5% a year the mean borrow drag in Table R5 is <!--k:borrow_drag_A_5pct_bps-->11.25<!--/k--> basis points per Sleeve A trade and about <!--k:borrow_drag_C20_5pct_bps-->40.17<!--/k--> basis points for Sleeve C. It was not tuned on any result.

### 4.4 The short-sale circuit breaker (Rule 201)

Rule 201 of Regulation SHO restricts short selling in a stock that has fallen at least 10% in one day from the previous close: a price test then applies to short sale orders for the rest of that day and the whole of the following day [K9]. It bites on the entry of the short side, never on covering. In the development sample the four names triggered it on <!--k:ssr_trigger_days_all-->91<!--/k--> name-sessions (proxy: a day whose low was 10% or more below the previous close). Only <!--k:ssr_planned_entries_hit-->1<!--/k--> of the <!--k:ssr_planned_entries_total-->163<!--/k--> planned entries had a short leg under the restriction at the open. If a restricted short leg then cannot fill together with the others, the trade is skipped by the same-session rule of section 9. The effect on the backtest is therefore negligible; it matters for live trading because the restriction arrives exactly when volatility is highest.

## 5. Regime switches: R3 and A1

### 5.1 The rules

Both switches say "trade = 0" for a stretch of time. They differ in what they know.

- **A1, the hindsight rule (D32, D43).** No trade whose holding window touches 2020-03-01 to 2022-06-30, the COVID window. It is a hindsight rule: nobody knew in March 2020 when COVID would end. A sensitivity that ends on 2021-12-31 is logged beside it.
- **R1, the closure (D38).** No trade whose holding window overlaps the Nevada state-ordered casino closure from 2020-03-17 to 2020-06-03. The Nevada Gaming Control Board ordered gaming devices, tables and games shut down by 11:59 pm on 2020-03-17 [K12], and on 2020-05-27 the governor said that visitors were welcome back from 2020-06-04 [K13].
- **R2, air-travel disruption (D38).** From the TSA daily checkpoint count, take the 28-day average and compare it with the average of the prior 365 days. When it falls below 50% of that normal level the state becomes DISRUPTED and the normal level is frozen at its value on the onset day; it ends when the 28-day average is back to 85% of the frozen level and at least 28 days have passed. No trade may be entered while the state is DISRUPTED. TSA publishes the counts Monday to Friday by 9 a.m. [K14]. The regime job treats a day's value as public on the next day; a Friday or Saturday value is in fact posted later, by up to two days. The number of planned entries within <!--k:r2_change_window_days-->3<!--/k--> calendar days of an onset or recovery date is <!--k:r2_entries_near_change-->0<!--/k-->, so the rounding does not change which trades are dropped. Harry Reid total and international passengers are run as robustness detectors. No finance indicator (VIX, spreads) is used, because COVID was a black swan and the rule should rest on what happened to travel and casinos.
- **R3 = R1 or R2**, the real-time regime variant.

### 5.2 What they cost

| Rule | Share of sessions in the state | Planned trades dropped (of <!--k:a1_planned_trades_total-->163<!--/k-->) |
|---|---|---|
| A1 window | <!--k:a1_share_sessions_blocked-->27.0%<!--/k--> | <!--k:a1_planned_trades_blocked-->5<!--/k--> |
| R1 closure only | <!--k:r1_share_sessions_blocked-->2.5%<!--/k--> | n/a |
| R2 TSA disruption only | <!--k:r2_share_sessions_blocked-->14.5%<!--/k--> | n/a |
| R3 (R1 or R2) | <!--k:r3_share_sessions_blocked-->15.0%<!--/k--> | <!--k:r3_planned_trades_blocked-->2<!--/k--> |

Table R7: time and trades removed by the regime rules (source: `risk_regime_cost.csv`, `risk_regime_trades.csv`; shares are of the <!--k:n_obs-->2,184<!--/k--> sessions from 2016-04-28).

The small trade counts have a reason. The primary specification already skips every signal month from 2020-03 to 2022-06 (HANDOFF rule 4), so its book was flat on <!--k:planned_flat_share_2020-->76.7%<!--/k--> of 2020, <!--k:planned_flat_share_2021-->100.0%<!--/k--> of 2021 and <!--k:planned_flat_share_2022-->58.6%<!--/k--> of 2022 sessions before any regime rule is applied. What A1 and R3 add are the boundary trades whose signal month is clean but whose holding window runs into the crash, and, for the model, the training rows and the z-score history of those months. Their value is therefore mostly protection of the model and of the boundary trades, not a large change in the trade list.

### 5.3 What they miss, and a hindsight caveat

R3 starts on the day of the closure order. The first leg of the crash, the last week of February and the first half of March 2020, is not covered. The three planned trades that A1 drops and R3 keeps all exit on <!--k:a1_only_last_exit-->2020-03-02<!--/k-->, after that first leg; A1 avoids them by knowing what followed.

R1 as written also contains a small amount of hindsight. It drops a trade whose window overlaps the closure, whatever the entry date. Of the <!--k:r3_planned_trades_blocked-->2<!--/k--> planned trades that R3 drops, <!--k:r3_realtime_trades_n-->1<!--/k--> was entered after the closure was announced (a real-time decision) and <!--k:r3_hindsight_trades_n-->1<!--/k--> was entered before it (`risk_regime_trades.csv` lists both), so removing that one uses knowledge of the future. The real-time version of that case would be to leave the trade open until the announcement and then exit; that rule is not pre-registered, and the results of R3 are reported as pre-registered with this caveat stated. Because only <!--k:r3_hindsight_trades_n-->1<!--/k--> trade is affected the effect is bounded, and the look-ahead audit of the regime data (`results/lookahead_audit/REPORT.md`) is the place where any change would be decided.

### 5.4 The online channel

Part of what casinos lost in person in 2020 they won back online, and the jets signal sees in-person demand only (owner note, D39, D43). Two variants address it without fitted parameters: sizing each trade by the ratio of the basket's in-person share to the hedge's (`inperson_scaled`, capped to a band), and a model feature set F5 with point-in-time online and travel features. They are variants, counted as trials, and are described in `docs/thesis_sections/regime_channel_substitution.md`. They are risk controls against a structural change in what the signal measures, not against a price shock.

### 5.5 Honesty about the regime rules

There is one black swan in the sample. Any rule that is judged by how it handles it is partly fitted to it, whatever the thresholds were fixed before the P&L. The rules are reported as a safety measure, not as a source of return, and the results are always shown next to the primary specification, A1 and R3 side by side.

## 6. Liquidity caps and capacity

### 6.1 How big the orders are

One name carries half of a side's notional. The table gives the position in each name at weight 2 and at the largest netted book the planned trades build, as a percentage of the name's 60-session average dollar volume (known the day before), using the median day and the 5th-percentile day of the development sample.

| Name | Median 60-session dollar volume | Position at the z cap, share of median | Same, share of a thin (5th percentile) day | Largest planned book, share of median |
|---|---|---|---|---|
| MGM | <!--k:mgm_adv_median_usd-->$204,450,405<!--/k--> | <!--k:mgm_pct_adv_w2-->0.5%<!--/k--> | <!--k:mgm_pct_adv_p05_w2-->0.7%<!--/k--> | <!--k:mgm_pct_adv_book_max-->1.2%<!--/k--> |
| WYNN | <!--k:wynn_adv_median_usd-->$275,551,772<!--/k--> | <!--k:wynn_pct_adv_w2-->0.4%<!--/k--> | <!--k:wynn_pct_adv_p05_w2-->0.6%<!--/k--> | <!--k:wynn_pct_adv_book_max-->0.9%<!--/k--> |
| RRR | <!--k:rrr_adv_median_usd-->$20,483,090<!--/k--> | <!--k:rrr_pct_adv_w2-->4.9%<!--/k--> | <!--k:rrr_pct_adv_p05_w2-->8.8%<!--/k--> | <!--k:rrr_pct_adv_book_max-->12.2%<!--/k--> |
| BYD | <!--k:byd_adv_median_usd-->$45,814,385<!--/k--> | <!--k:byd_pct_adv_w2-->2.2%<!--/k--> | <!--k:byd_pct_adv_p05_w2-->4.5%<!--/k--> | <!--k:byd_pct_adv_book_max-->5.5%<!--/k--> |

Table R8: position size against volume (source: `risk_position_adv.csv`; dollar volume is consolidated volume times the close from Yahoo Finance, not the Nasdaq-only bars used for timing).

The Strip names are liquid enough that the size cap is the only limit that matters. RRR is the binding name: one trade at the cap is <!--k:rrr_pct_adv_w2-->4.9%<!--/k--> of a median day's dollar volume and <!--k:rrr_pct_adv_p05_w2-->8.8%<!--/k--> of a thin day's, and the largest planned book is <!--k:rrr_pct_adv_book_max-->12.2%<!--/k--> of a median day, which could not be unwound in one session even at a 10% participation rate.

### 6.2 The participation cap

The execution-realism variant fills each leg over consecutive one-minute bars from the fill time, taking no more than 10% of each bar's volume (5% and 20% are sensitivities), prices the fill at the volume-weighted price of those bars, adds the fee and half-spread, and reports the unfilled fraction after 60 minutes instead of completing it silently (`notes/ANALYSIS_PLAN.md`, "Execution realism variant"). Capacity is measured two ways, from the net Sharpe against notional curve of Step 4 and from the multi-venue order-book study of decisions D13, D14 and D40. [PENDING: deployable dollars per side from `results/tables/liquidity_deployable_limits.csv` and the capacity curve of Step 4 after the final retrain; the study is in `docs/thesis_sections/execution_liquidity.md`.]

### 6.3 What is not controlled

Crowding and alpha decay are not measured. The signals come from aggregated public government data with few users, which is the reason a gap can exist, but nothing in the project can show that nobody else trades it. The capacity is small and the decommission rule of section 11 is the only defence.

## 7. The pre-registered overlays RM1 and RM2: rules and implementation specification

Both overlays were fixed in decision D46 before any profit-and-loss existed. Both are variants: each is logged to `results/runs.csv`, counts as a trial for the deflated Sharpe ratio [K19], and changes nothing in the primary specification. This section states each rule exactly, says how the final retrain applies it, and points to the reference code that the tests check (`src/risk_diagnostics.py`: `rm1_multiplier`, `rm1_state`, `rm1_fixed_point`, `rm2_blackout_sessions`, `rm2_blocked`, `fetch_earnings_calendar`, `rm2_footprint_table`).

### 7.1 RM1: drawdown circuit breaker

**The rule (D46).** While the combined book's net equity is more than 15% below its running peak, using past data only, new positions are sized at 50%. Thresholds of 10% and 20% are sensitivity variants.

**Exact definitions.**

1. *The book.* The headline combined book: the equal average of the three sleeves' daily net returns, scaled to the 10% volatility target (`daily_vol_targeted` in `results/tables/combined_daily_returns.csv`, from `src/step4_metrics.combined_portfolio`). Every variant (primary, A1, R3, the model sleeve) is its own book with its own equity curve.
2. *Equity.* E(t) is the product of (1 + r) over all sessions up to t, starting at 1.0. The starting value counts as a peak, as in `src/lib/metrics.drawdown_series`. Sessions without a return (the first 60 have no volatility scale) count as zero. Drawdown is E(t) divided by the running peak, minus 1.
3. *The state at the open of session d.* ON if the drawdown at the close of the previous session is below minus 15%. The test is strict: a drawdown of exactly 15% is OFF, and a tolerance of 1e-12 stops floating-point noise (0.85 divided by 1.0 minus 1 is −0.15000000000000002) from counting as "more than". A loss that happens on session d itself is invisible to a trade that enters at the open of d.
4. *The action.* A trade whose entry fill session is in state ON is sized at weight times 0.5 for its whole life. Trades already open keep their size, and a trade entered while OFF is never resized later. RM1 is therefore a sizing rule for new positions, not a stop, and it never forces an exit. Trades entering on the same session share the same state.
5. *No hysteresis.* The state is recomputed every session; as soon as the drawdown is back inside 15% the next entries are full size.

**How the retrain applies it.** The rule is circular on its face: equity depends on trades whose size depends on equity. Each size depends only on returns before that trade's entry, and those depend only on trades that entered earlier, so the circle unwinds in time order. The retrain iterates: run all trades at full size, compute every trade's multiplier from that book, run again with the multipliers, and stop when they no longer change. The loop is guaranteed to stop after at most one pass per distinct entry session; in practice it takes one pass more than the number of separate drawdown episodes (one pass if RM1 never binds). Each pass re-runs the engine, so costs are exact; the square-root impact term is not linear in size and a linear shortcut would misprice a halved trade.

```python
# sketch for the final retrain (basic Python; run_book is the project's own Steps 2-4)
from dataclasses import replace
from src.risk_diagnostics import rm1_fixed_point

entry = {i: t.entry_session for i, t in enumerate(trades)}      # fill session of every trade

def run_book(mult):                                             # book return when trade i is sized at weight * mult[i]
    sized = [replace(t, weight=t.weight * mult[i]) for i, t in enumerate(trades)]
    return combined_daily_returns(sized).fillna(0.0)            # placeholder name: engine -> sleeve returns -> equal average -> volatility target

mult, book_returns, passes = rm1_fixed_point(run_book, entry, threshold=0.15, factor=0.5)
```

**What is logged.** One row per variant in `results/runs.csv`: `RM1_15` (the pre-registered overlay), `RM1_10` and `RM1_20` (sensitivity), each next to its unprotected base; the number of trades sized at 50%, the number of sessions in state ON (`rm1_state`), the maximum drawdown and the Sharpe ratio with and without the overlay. If RM1 never binds in the development sample the report says so plainly: identical numbers and zero trades scaled. That outcome is possible and informative, because it means the data cannot show the overlay's benefit; it remains insurance against a drawdown the sample did not contain.

**Why this form.** Grossman and Zhou show that an investor who must keep wealth above a floor set as a fixed fraction of the running peak should hold risky assets in proportion to the cushion above the floor [K4]. RM1 is the crudest version of that policy, two sizes instead of a continuous one, chosen because it can be audited at a glance. It acts on new positions only because the strategy's positions are short-lived and tied to dated events, so a forced cut of an open position would convert a timing strategy into a stop-loss strategy that no pre-registered test covers.

**Checks in the tests.** Strictness at exactly 15% with float noise; the 10% and 20% thresholds; returns before the entry session only; recovery when equity returns inside the band; the fixed point equals an independent day-by-day simulation; changing a later trade never changes an earlier multiplier; the constants equal the text of D46.

### 7.2 RM2: earnings blackout

**The rule (D46).** No entry from 2 trading days before to 1 trading day after a scheduled earnings release of any basket or hedge name; the date is used only once it was publicly scheduled.

**Exact definitions.**

1. *Names.* The names that the trade holds: MGM, WYNN, RRR and BYD for the primary hedge; MGM and WYNN for the SPY-hedge variant, since SPY has no earnings.
2. *Events.* `results/tables/risk_earnings_calendar.csv`, built by `python -m src.risk_diagnostics --fetch-earnings`. It lists every Form 8-K that carries Item 2.02 ("Results of Operations and Financial Condition") of the four companies, read from the SEC's EDGAR filing lists, with the accession number and link of each filing; <!--k:earn_n_events_total-->144<!--/k--> of their reaction sessions fall inside the common sample. Item 2.02 is the item the SEC prescribes for a public announcement of results for a completed quarter or year, to be furnished within four business days [K10], and each company's filing history is available as a JSON file at data.sec.gov [K11]. The release date is the New York date on which the filing was accepted, and its time of day is classed as before the open, intraday or after the close. A few Item 2.02 filings are not regular quarterly releases (pre-announcements, off-cycle updates); they are kept, because they are scheduled disclosures of results. The command needs the network and an identifying `SEC_USER_AGENT` environment variable, and for the development sample it reads nothing dated after 2024-12-31.
3. *Blackout sessions of one event.* Let E be the release session (a release dated on a non-session day counts on the next session). The blocked entry sessions are the four sessions E−2, E−1, E and E+1. The window covers both release times: a release before the open reacts on E, and a release after the close reacts on E+1, the last day of the window. Boyd's first-quarter 2024 release is the pattern case: results after the close on Thursday 2024-04-25 with the call at 5:00 p.m. Eastern [K15], and the stock fell on Friday 2024-04-26 [K16].
4. *The test.* The entry session is the planned `entry_session` of the trade, the first session at or after the information time, which is the session the engine fills in (its fallback to the daily open stays inside that session); the retrain may read the engine's own entry session instead. The entry is blocked if that session lies in the blackout of an event of one of the trade's names and the event's date was public at the decision, that is, `announce_date` is on or before the information date.
5. *When was the date public?* EDGAR gives the release date, not the day it was announced. Companies announce the date and the call details in a widely disseminated press release ahead of the release (the SEC's own exemption for earnings calls presupposes such an announcement [K10], Item 2.02(b)(4)). The retrain therefore uses the announcement date from the press release where it can be found and otherwise a stated proxy: announce date equals release date minus N calendar days, with N = 7 as the primary setting and N = 0, 3 and 14 as sensitivities. Ignoring events whose announcement date is unknown would block nothing and is not a usable reading. The proxy is labelled a proxy in every table.
6. *The action.* Skip, not delay: the trade is not entered, `skipped_reason = "earnings_blackout"`, and the skips are counted by sleeve and by the blocking name. A delayed entry would trade a stale signal and change the timing assumptions of decision D3; the project's rule is that a trade that cannot go through does not go through (D19).

**Footprint on the planned entries.** Computed from the planned trade lists and the EDGAR calendar, without prices or returns:

| Release date public N days ahead | Planned entries blocked | Share of the <!--k:planned_n_planned_trades-->163<!--/k--> planned entries |
|---|---|---|
| 0 (known only on the day) | <!--k:rm2_blocked_n_lead0-->15<!--/k--> | <!--k:rm2_blocked_share_lead0-->9.2%<!--/k--> |
| 3 | <!--k:rm2_blocked_n_lead3-->32<!--/k--> | <!--k:rm2_blocked_share_lead3-->19.6%<!--/k--> |
| 7 (primary) | <!--k:rm2_blocked_n_lead7-->40<!--/k--> | <!--k:rm2_blocked_share_lead7-->24.5%<!--/k--> |
| 14 | <!--k:rm2_blocked_n_lead14-->40<!--/k--> | <!--k:rm2_blocked_share_lead14-->24.5%<!--/k--> |

Table R9: RM2 footprint (source: `risk_rm2_footprint.csv`). With N = 7 the shares are <!--k:rm2_blocked_share_A_lead7-->25.8%<!--/k--> of Sleeve A, <!--k:rm2_blocked_share_B_live_lead7-->21.2%<!--/k--> of Sleeve B and <!--k:rm2_blocked_share_C20_lead7-->29.0%<!--/k--> of Sleeve C. The result does not change between N = 7 and N = 14, so the conclusion is not sensitive to the proxy once the date is public a week ahead. RM2 is not a small filter: it changes about a quarter of the trade list, and it is concentrated where the sleeves enter close to a report. Sleeve A enters a day or two after the 20th of the month, and Boyd reports around the 25th of April, July and October, so Boyd's release alone is the earliest blocking release for <!--k:rm2_A_lead7_byd_n-->11<!--/k--> of the <!--k:rm2_A_lead7_n-->17<!--/k--> Sleeve A entries that RM2 blocks.

**Why.** Earnings releases are scheduled, firm-specific events that carry unusually large price moves and volume. Beaver found abnormal trading volume and return volatility in the week of the announcement [K6], and a replication on US firms for 1995 to 2012 found the same [K7]. Our own data agree: on the earnings-reaction sessions of the four names the average absolute daily return is <!--k:earn_reaction_ratio_mgm-->2.6x<!--/k--> (MGM), <!--k:earn_reaction_ratio_wynn-->2.2x<!--/k--> (WYNN), <!--k:earn_reaction_ratio_rrr-->2.1x<!--/k--> (RRR) and <!--k:earn_reaction_ratio_byd-->2.9x<!--/k--> (BYD) of its value on other sessions, and the unit spread moves <!--k:earn_reaction_ratio_byd_spread-->2.0x<!--/k--> as much on Boyd's reaction sessions (`risk_earnings_reaction.csv`). A jets signal that is wrong for a Vegas reason should not be entered into a day when a company-specific surprise is about to drown it.

**Checks in the tests.** The four-session window and its edges, a release on a Saturday, a window clipped by the data's first session, an announcement made after the decision date cannot be used, unknown announcement dates are ignored under the strict reading and filled by the proxy otherwise, only the trade's own names count, the footprint equals a brute-force count on random inputs, the parser keeps only Item 2.02 filings inside the date range and refuses a later end date without the holdout switch.

### 7.3 What RM2 does not cover

RM2 stops new entries; it does not touch trades that are already open. A planned trade is open at a release if the reaction session of one of the four names falls after its entry session and on or before its exit session. That is the case for <!--k:earn_in_hold_share_A-->28.8%<!--/k--> of Sleeve A trades, <!--k:earn_in_hold_share_B_live-->63.6%<!--/k--> of Sleeve B trades and <!--k:earn_in_hold_share_C20-->64.5%<!--/k--> of Sleeve C trades, <!--k:earn_in_hold_share_all-->49.7%<!--/k--> of all planned trades (`risk_earnings_in_hold.csv`). The Boyd day above is such a case. An exit-before-the-report or hedge-around-the-report rule is not pre-registered; adding one now would be a new variant that counts as trials, so the reported results contain the earnings gaps of open trades and this section lists them as a known exposure rather than hiding them.

### 7.4 Order of operations and trial accounting

For each base variant (primary, A1, R3, D21, the model sleeve) the retrain proceeds in this order: (1) build the trade list; (2) apply the RM2 filter to the entries; (3) run the engine and the cost model; (4) combine the sleeves and apply the volatility target; (5) apply RM1 by the fixed point. RM1 and RM2 are logged separately and together, so the effect of each can be read. Each logged overlay row is one more trial in the count that deflates the Sharpe ratio, and the note reports that count (`runs.n_variants`).

## 8. Stress tests: design and what is already known

### 8.1 Principles

The tests are fixed here, before any strategy profit-and-loss exists. They report; they do not gate. None of them may change the primary specification or any parameter, the same rule that governs the confidence pack (decision D22), and they are reported whatever they show. There are two kinds. The price-only tests need no strategy output and are already run: they measure the unit spread, long and short, so they say nothing about the signals. The strategy-level tests need the output of Steps 2 to 4 and run after the final retrain.

### 8.2 The test set

| Test | Definition | Price-only result (now) | Strategy-level result (after the final retrain) |
|---|---|---|---|
| S1 COVID crash | SPY high to low in the first half of 2020, close to close | Table R4 | Return and worst drawdown of each variant inside the window, with SPY's return (`risk_strategy_windows_dev.csv`). A1 and R3 are flat there by construction |
| S2 Nevada closure | 2020-03-17 to 2020-06-03 | Table R4 | Same |
| S3 The 2022 drawdown | SPY high to low in 2022: an ordinary bear market with no pandemic | Table R4 | Same, plus the book's own maximum-drawdown episode (peak and trough dates) from `risk_strategy_summary_dev.csv` |
| S4 Q4 2018 sell-off | SPY high to low, autumn 2018 | Table R4 | Same |
| S5 Single-name shocks | Wynn 2018, MGM 2023, Boyd 2024 | Section 3.4 | Which trades were open on those dates, and what they lost |
| S6 Worst trades | The ten worst executed trades by net profit in dollars at the base notional, with sleeve, signal month, dates, weight, gross, cost and net return, and a flag for a window that touches A1 | not applicable | `risk_strategy_worst_trades_dev.csv`; key `strat_worst_trade_usd_base` |
| S7 Tail risk | Value-at-risk and CVaR 95 of the headline book's daily net returns, and CVaR 95 of the net trade returns | Table R2 (unit spread) | Keys `strat_cvar95_daily`, `strat_var95_daily` |
| S8 Market beta | Robust OLS beta and correlation of the headline book's daily return to SPY | Table R3 (unit spread) | Key `strat_beta_spy` |
| S9 Cost stress | Half-spread doubled, impact constant 1.0, borrow at 5% and 25% a year | Table R5 | Step 3 sensitivities already specified; borrow rows added from Table R5 |
| S10 Timing stress | Information one step earlier or later: the optimistic and conservative timing variants | not applicable | Step 2 variants |
| S11 No-edge reference | The placebo airports and assets, timing shuffles and permutation test (C2, C3) | not applicable | Shows what the profit-and-loss distribution looks like when the signal is empty |

Table R10: the stress-test design.

### 8.3 How the strategy-level tests are produced

```
python -m src.risk_diagnostics --strategy
```

reads `results/tables/combined_daily_returns.csv` (column `daily_vol_targeted`, optionally `daily_equal_avg` for the volatility-target scale) and every `results/tables/trades_*.csv` that has the engine columns `net_ret`, `weight` and `skipped_reason`, clips everything at 2024-12-31 and writes `results/tables/risk_strategy_*_dev.csv` and the `strat_*` keys of `risk_note_keys.csv`. Dates after the development end need `RUN_HOLDOUT=1` and an explicit `--end` and `--tag`, so a holdout run can never overwrite a development table. It runs once after the final retrain, and once more after the holdout run with the holdout tag. [PENDING: strategy-level results S1 to S8 from the final retrain.]

### 8.4 What the price-only tests already say

The long and the short spread have fat, COVID-dominated tails with no stable sign in market sell-offs (Table R4); a single full-size trade can lose a sizeable fraction of one side's notional in a bad window (Table R2); the single-name shocks that recur outside COVID cost a few percent per episode at weight 1 (section 3.4). Together they argue for the controls that limit size and time in the market (cap, volatility target, regime switches) over controls that react to price (stops), and they set the scale against which the strategy-level results will be read.

## 9. Operational contingencies

Each row is a rule: what triggers it, what the system does, who enforces it, and what the evidence is.

| # | Trigger | Rule | Enforced by | Evidence or status |
|---|---|---|---|---|
| 1 | The FAA OPSNET value for month t is not available at the information time (the 20th of month t+1, or the next trading day, 17:00 New York time) | No Sleeve A trade for that month yet. Check every session. If the NGCB report for month t appears first, skip the month. Never carry a value forward, estimate it or substitute another series | Sleeve builder (information time is the actual public date); bot plan | In the development calendar OPSNET was public <!--k:opsnet_to_ngcb_gap_min_days-->3<!--/k--> to <!--k:opsnet_to_ngcb_gap_max_days-->14<!--/k--> days before NGCB (median <!--k:opsnet_to_ngcb_gap_median_days-->8<!--/k-->), so the window to act is short |
| 2 | The live ADS-B count for Sleeve B is unavailable on the first trading day of the month | No Sleeve B trade that month. The conservative timing (TFMSC posted up to 31 days after month end) lands after the NGCB exit, so there is no fallback trade | Sleeve builder | The conservative variant has a single trade in the development sample; it is a non-result |
| 3 | The NGCB report is late while a Sleeve A or B trade is open | The trade stays open until its normal exit, the close of the session after the release. Operating time stop: flatten at the close of the <!--k:time_stop_sessions-->35<!--/k-->th session after entry, which is 1.5 times the longest planned hold, rounded up | Operator or bot; not backtested | NGCB came <!--k:ngcb_lag_min_days-->24<!--/k--> to <!--k:ngcb_lag_max_days-->34<!--/k--> days after month end; the longest planned holds are <!--k:planned_hold_sessions_max_A-->9<!--/k-->, <!--k:planned_hold_sessions_max_B_live-->23<!--/k--> and <!--k:planned_hold_sessions_max_C20-->20<!--/k--> sessions for Sleeves A, B and C, so the time stop would not have fired in the development sample and cannot change any backtest number |
| 4 | The NGCB report is late before a Sleeve C entry | No entry until the report is public; the 20-session clock starts at the actual entry | Sleeve builder | Same calendar |
| 5 | A release is revised after it was used | Live, the first published value is the one traded; revisions are logged and not used for the trade | Operator | In the backtest the FAA files are the current vintage (downloaded 2026-10-02), not the first-published values; this is a stated limitation (`docs/thesis_sections/limitations_flight_data.md`) and a look-ahead audit area |
| 6 | The legs of a trade cannot all fill in the same session by the same source (no bar within 30 minutes, a halt, an early close) | The whole trade is skipped (`leg_fill_mismatch`), never partly filled | Engine (D19, D28) | Skipped trades are counted by reason per sleeve |
| 7 | A price is missing, or the data end before the exit | The trade is skipped (`missing_price_data`, `exit_beyond_data`); a present-but-blank price raises an error | Engine (D35) | Tests in `tests/test_engine_*.py` |
| 8 | A data vendor is down or a name has no recent close | The bot blocks every order that would increase a position when any traded name has no close in the last <!--k:bot_stale_sessions-->3<!--/k--> completed sessions; exits and reductions pass | Bot | Paper mode |
| 9 | A short leg cannot be borrowed, or costs more than ten times the modelled rate | Section 4.3: hedge leg unavailable, SPY beta hedge; Strip leg unavailable, skip | Operator; fallback logged | Operating rule |
| 10 | A short leg is under the Rule 201 restriction | The short order must satisfy the price test; if the legs then cannot fill together the trade is skipped (row 6) | Broker; engine rule | <!--k:ssr_planned_entries_hit-->1<!--/k--> of <!--k:ssr_planned_entries_total-->163<!--/k--> planned entries affected at the open |
| 11 | A take-over proposal or definitive agreement is public for a leg | No new entry in a trade with that leg; flatten open trades at the next close; the name stays out until the deal is resolved or withdrawn. Windows are flagged in `data/corporate_events.csv` and reported with and without | Operator; flagged variants | No such event in the development sample |
| 12 | A trading halt or limit-up, limit-down pause in a leg | At entry the leg cannot fill, so row 6 applies. While a trade is open the position is carried at the last price, no risk is added, and the exit happens at the first close after trading resumes | Engine for entries; operator for open trades | Operating rule |
| 13 | A split or a special dividend on a leg | The engine uses adjusted prices; the bot books cash dividends; the order preview shows declared ex-dates (section 4.2) | Engine, ledger | Reconciliation tests in `tests/test_ledger_bot*.py` |
| 14 | Gross exposure above <!--k:bot_gross_cap_mult-->4.0x<!--/k--> base notional, or one name above <!--k:bot_per_name_cap_mult-->2.0x<!--/k--> | The bot refuses orders that add risk; orders that reduce risk always pass | Bot (paper mode); not applied in replay or backtest | Section 2.3 gives the difference |
| 15 | A loss in one day beyond the kill-switch level (<!--k:bot_daily_loss_kill_pct-->5.0%<!--/k--> of base notional) | NOT ENFORCED: the constant exists in `src/lib/ledger.py` and nothing reads it. RM1 is its backtested analogue. Wire a flatten-and-halt before any live use | Nobody yet | Open item |
| 16 | Any attempt to run paper, live or holdout code | Paper and live modes refuse on dates after 2024-12-31 (D37); live also needs an explicit flag and credentials in the environment, and its order routing is a stub; the holdout needs `RUN_HOLDOUT=1` and is run once (D44) | `src/bot/run_bot.py`, `src/config.py` | Never enabled by the AI |
| 17 | The look-ahead audit confirms a leak | The fix enters the final retrain; nothing is changed under a running job; the holdout is run once afterwards | Process | Twelve audit areas; [PENDING: audit report `results/lookahead_audit/REPORT.md`] |

Table R11: operational contingencies.

## 10. Model risk

**Overfitting controls.** The primary specification is the three sleeves of the hand-off, fixed in advance; everything else is a variant, logged to `results/runs.csv` and counted. The deflated Sharpe ratio uses that count [K19], the probability of backtest overfitting is estimated by combinatorial cross-validation [K20], false discoveries in the factor sweeps are controlled by the Benjamini-Hochberg procedure [K21] and picks from the sweep are labelled data-mined. Trained models use walk-forward windows with purge and embargo, scalers and feature selection fitted on training rows only, and hyperparameters fixed in advance or chosen by nested time-series validation. The holdout is run once, after all training (D44). The look-ahead audit covers twelve areas and its confirmed fixes enter the final retrain.

**Simple rules over ML.** The trained models (ridge, elastic net, logistic, shallow trees) are benchmarks against the simple sleeves, never the primary specification, and the project prefers the simpler rule whenever the two cannot be told apart, because the sample is small. The preliminary first run on a proxy target found the same ordering (`results/checkpoint_model_v0.md`). [PENDING: model v1 results, deflated Sharpe ratio and probability of backtest overfitting after the final retrain.]

**Data risk.** The FAA operations series are aggregates with no aircraft identities; per-aircraft detail comes only from small open-source samples. A real implementation would pull a live flight-tracking database and still face limits of coverage, licensing and history before the ADS-B mandate. The backtest uses current-vintage FAA files. All of this is in `docs/thesis_sections/limitations_flight_data.md`.

**Small samples.** <!--k:a1_planned_trades_total-->163<!--/k--> planned primary trades is too few to confirm an edge of modest size; the power analysis of the confidence pack (`results/conf_c5_power.md`) puts the minimum detectable Sharpe ratio near one. The strategy's honest claim is a pre-registered test with a clean out-of-sample run, not a proven edge.

## 11. Monitoring and the decommission rule

### 11.1 Monitoring

These alerts have no effect on any backtest. They tell an operator when the strategy is behaving unlike its development sample; the thresholds come from the development tables.

| Metric | Development reference | Alert when | Action |
|---|---|---|---|
| One-year rolling beta of the spread to SPY | 5th to 95th percentile <!--k:rolling_beta_spread_p05-->-0.22<!--/k--> to <!--k:rolling_beta_spread_p95-->0.27<!--/k--> | Outside the band | Review the hedge; consider the SPY beta hedge |
| Realised 60-day volatility of the headline book | The 10% target | Below half or above twice the target | Check the scale factor and its cap |
| Share of days at the volatility-scale cap | [PENDING: `strat_vt_share_at_cap`] | Above its development value | Review the sizing |
| Release lag | NGCB <!--k:ngcb_lag_min_days-->24<!--/k--> to <!--k:ngcb_lag_max_days-->34<!--/k--> days after month end | Later than the development maximum | Suspend the affected sleeve (section 9, rows 1 to 4) |
| Realised cost against the model | Fee, half-spread and impact of `src/lib/costs.py` | Realised cost above twice the modelled cost on five consecutive trades | Pause new entries in the thin leg; review the participation cap |
| RRR participation | The 10% cap | Exceeded | Cut size |
| Skipped trades | Counts by reason | A cluster of `leg_fill_mismatch` or `missing_price_data` | Check the data feed |
| Bot limit hits | The caps of section 2.3 | Any | Review sizing against the backtest |

Table R12: monitoring metrics.

### 11.2 Decommission rule

Pre-declared now, before the holdout is run. It is evaluated at each month end from the first live or paper signal; before that it is not evaluated, because the holdout is a single test, not a trading period. The strategy is switched off, and stays off until it is re-registered as a new experiment, when any of these holds:

1. *Loss limit.* The headline book's drawdown from its peak exceeds twice its in-sample maximum drawdown. [PENDING: the in-sample maximum drawdown of the combined book, `results/headline/headline.json`; the value is read once, at the first live signal, and then fixed.]
2. *Evidence limit.* After twenty-four monthly signals the cumulative net profit of all executed trades is below zero. With so few trades no live record can prove an edge within two years (the power analysis shows that detecting a modest Sharpe ratio takes decades of monthly signals), so this rule limits the loss from an edge that has gone; it does not try to establish one.
3. *Data limit.* A source series (FAA OPSNET, FAA TFMSC or the NGCB report) is discontinued, re-based or published later than the longest development lag, twice within twelve months: the sleeve that uses it is suspended.
4. *Structure limit.* The R3 state persists for more than ninety days. Trade = 0 applies by rule, and a review decides whether the strategy restarts.

## 12. What this plan does not do

- It has no stop-loss inside a trade and no tail hedge (no options). The size of a trade is limited by the cap, the hedge and the short, fixed holding period.
- Borrow cost and availability are assumptions, not observations; the stress rows show how far they would have to be wrong to matter.
- The daily-loss kill switch of the bot is not wired. RM1 is a backtested sizing rule, not a halt.
- RM2 covers entries only; most longer trades are open when a name reports.
- The regime rules are judged on one black swan, and R1 as written drops one trade with hindsight (section 5.3).
- The dollar-neutral hedge is not the minimum-variance hedge, and the spread's beta moves within a band.
- The backtest has no gross-exposure cap while the bot does, on <!--k:planned_share_sessions_above_bot_cap-->5.8%<!--/k--> of sessions.
- Crowding and alpha decay cannot be measured with the data in the project.
- The earnings announcement dates are proxied by a stated lead time unless press-release dates are collected.

## Appendix A: reproducing the numbers in this file

```
python -m src.risk_diagnostics                    # price-only tables, results/tables/risk_*.csv (development sample)
python -m src.risk_diagnostics --fetch-earnings   # SEC EDGAR earnings releases (needs the network; set SEC_USER_AGENT first)
python -m src.risk_diagnostics --strategy         # strategy-level tables, after the final retrain
python -m src.risk_diagnostics --refresh-doc      # rewrite the tagged numbers in this file from risk_note_keys.csv
python -m pytest tests/test_risk_diagnostics.py -q
```

Tables written: `risk_leg_betas`, `risk_correlations`, `risk_rolling_beta`, `risk_spread_summary`, `risk_horizon_tail`, `risk_stress_scenarios`, `risk_worst_days`, `risk_dividends`, `risk_borrow_drag`, `risk_dividend_drag`, `risk_short_sale_rule`, `risk_position_adv`, `risk_planned_exposure`, `risk_exposure_by_year`, `risk_regime_cost`, `risk_regime_trades`, `risk_release_timing`, `risk_earnings_calendar`, `risk_earnings_reaction`, `risk_earnings_in_hold`, `risk_rm2_footprint`, `risk_controls` and the flat key table `risk_note_keys` (all `.csv` under `results/tables/`).

## Local references

[K1] Barroso, P., & Santa-Clara, P. (2015). "Momentum has its moments." *Journal of Financial Economics*, 116(1), 111–120. DOI: 10.1016/j.jfineco.2014.11.010. Abstract: https://ideas.repec.org/a/eee/jfinec/v116y2015i1p111-120.html. Accessed 2026-10-03.
<!-- evidence (abstract on RePEc): "Managing this risk virtually eliminates crashes and nearly doubles the Sharpe ratio of the momentum strategy." Title, authors, journal, volume, issue, pages and year checked against Crossref. -->

[K2] Moreira, A., & Muir, T. (2017). "Volatility-Managed Portfolios." *The Journal of Finance*, 72(4), 1611–1644. DOI: 10.1111/jofi.12513. Working-paper abstract (NBER Working Paper 22208): https://www.nber.org/papers/w22208. Accessed 2026-10-03.
<!-- evidence (NBER abstract): "Managed portfolios that take less risk when volatility is high produce large alphas, substantially increase factor Sharpe ratios, and produce large utility gains for mean-variance investors." Journal, volume, issue and pages from Crossref (1611-1644). -->

[K3] Harvey, C. R., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M., & Van Hemert, O. (2018). "The Impact of Volatility Targeting." *The Journal of Portfolio Management*, 45(1), 14–33. DOI: 10.3905/jpm.2018.45.1.014. Abstract (Semantic Scholar record): https://www.semanticscholar.org/paper/The-Impact-of-Volatility-Targeting-Harvey-Hoyle/7499b2451e71171900bf7e1ef930764f724f5480. Accessed 2026-10-03.
<!-- evidence (abstract): "...it reduces the likelihood of extreme returns across all asset classes. Particularly relevant for investors, left-tail events tend to be less severe because they typically occur at times of elevated volatility, when a target-volatility portfolio has a relatively small notional exposure." Bibliographic data from Crossref. -->

[K4] Grossman, S. J., & Zhou, Z. (1993). "Optimal Investment Strategies for Controlling Drawdowns." *Mathematical Finance*, 3(3), 241–276. DOI: 10.1111/j.1467-9965.1993.tb00044.x. Abstract: https://ideas.repec.org/a/bla/mathfi/v3y1993i3p241-276.html. Accessed 2026-10-03.
<!-- evidence (abstract on RePEc, paraphrased by the page reader): wealth must stay above a floor set at a percentage of its historical maximum; for constant relative risk aversion the optimal risky investment is in proportion to the "surplus" between wealth and the floor. Bibliographic data checked against Crossref. -->

[K5] Rockafellar, R. T., & Uryasev, S. (2000). "Optimization of conditional value-at-risk." *The Journal of Risk*, 2(3), 21–41. DOI: 10.21314/JOR.2000.038. Author-hosted preprint (5 September 1999): https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf. Accessed 2026-10-03.
<!-- evidence (preprint abstract): "CVaR, also called Mean Excess Loss, Mean Shortfall, or Tail VaR, is anyway considered to be a more consistent measure of risk than VaR." Journal, volume, issue and pages from Crossref. -->

[K6] Beaver, W. H. (1968). "The Information Content of Annual Earnings Announcements." *Journal of Accounting Research*, 6 (Supplement), 67–92. DOI: 10.2307/2490070. https://doi.org/10.2307/2490070. Accessed 2026-10-03.
<!-- evidence: bibliographic data checked against Crossref and OpenAlex (pages 67-92). The article's finding of abnormal trading volume and return volatility in the announcement week is quoted from the replication [K7], because the original is behind a paywall that could not be opened. -->

[K7] Huang, Y., & Li, X. (2014). "Information Content of Annual Earnings Announcements: A Comparative Study." *China Accounting and Finance Review*, 16(2). DOI: 10.7603/s40570-014-0013-3. Open-access PDF: https://link.springer.com/content/pdf/10.7603/s40570-014-0013-3.pdf. Accessed 2026-10-03.
<!-- evidence (abstract): "Similar to Beaver (1968), we find that with the US data, there is abnormally high trading volume and return volatility during the earnings announcement week." Introduction: "Beaver (1968) claims that earnings announcements have information content, reflected by the abnormally high trading volume and abnormally high return volatility in the report week relative to in non-report weeks." DOI record checked against Crossref. -->

[K8] D'Avolio, G. (2002). "The market for borrowing stock." *Journal of Financial Economics*, 66(2–3), 271–306. DOI: 10.1016/S0304-405X(02)00206-4. Summary page: https://www.aqr.com/Insights/Research/Journal-Article/The-Market-for-Borrowing-Stock. Accessed 2026-10-03.
<!-- evidence (AQR page): "This paper describes the cost and ability to short stock in terms of prices and quantities determined by an active securities lending market." The journal's own abstract page is behind a paywall (HTTP 403 for scripted access). Bibliographic data checked against Crossref. -->

[K9] U.S. Securities and Exchange Commission, Division of Trading and Markets. *Responses to Frequently Asked Questions Concerning Regulation SHO*. https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-8. Accessed 2026-10-03.
<!-- evidence: "Rule 201 generally requires trading centers to have policies and procedures in place to restrict short selling when a covered security has triggered a circuit breaker by experiencing a price decline of at least 10 percent in one day." / "Once the circuit breaker in Rule 201 has been triggered, the price test restriction will apply to short sale orders in that security for the remainder of the day and the following day, unless an exception applies." / "Rule 203(b)(1) generally prohibits a broker-dealer from accepting a short sale order in any equity security from another person, or effecting a short sale order in an equity security for the broker-dealer's own account, unless the broker-dealer has: borrowed the security, entered into a bona-fide arrangement to borrow the security, or reasonable grounds to believe that the security can be borrowed so that it can be delivered on the date delivery is due." -->

[K10] U.S. Securities and Exchange Commission. *Form 8-K* (OMB 3235-0060), General Instructions and Item 2.02. https://www.sec.gov/files/form8-k.pdf. Accessed 2026-10-03.
<!-- evidence (text of the PDF): Item 2.02(a): "If a registrant ... makes any public announcement or release ... disclosing material non-public information regarding the registrant's results of operations or financial condition for a completed quarterly or annual fiscal period, the registrant shall disclose the date of the announcement or release, briefly identify the announcement or release and include the text of that announcement or release as an exhibit." General Instruction B.1: "...within four business days after occurrence of the event." Item 2.02(b)(4): "the presentation was announced by a widely disseminated press release, that included instructions as to when and how to access the presentation..." -->

[K11] U.S. Securities and Exchange Commission. *EDGAR Application Programming Interfaces (APIs)*. https://www.sec.gov/search-filings/edgar-application-programming-interfaces. Accessed 2026-10-03.
<!-- evidence: "Each entity's current filing history is available at the following URL: https://data.sec.gov/submissions/CIK##########.json" -->

[K12] Nevada Gaming Control Board (NGCB), *Notice to Licensees #2020-19, "Temporary Suspension of Licensee Operations"*, 2020-03-17. https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf. Accessed 2026-10-03.
<!-- existing id: `ngcb_notice_2020_19` in docs/quant_note/references.json. evidence (text of the notice): "All gaming devices, machines, tables, games, and any equipment related to gaming activity must be shut down by 11:59pm on March 17, 2020." -->

[K13] CDC Gaming Reports (2020). "Governor: Nevada casinos can welcome back visitors on June 4" (2020-05-27). https://cdcgaming.com/governor-nevada-casinos-can-welcome-back-visitors-on-june-4/. Accessed 2026-10-03.
<!-- evidence: "We're welcoming visitors back to Nevada on June 4, but we're going to take every precaution possible." (quoted governor, article dated Wednesday 2020-05-27 11:32 AM). -->

[K14] Transportation Security Administration (2026). *TSA checkpoint travel numbers* (archive pages for 2019 to 2021 and current page). https://www.tsa.gov/travel/passenger-volumes. Accessed 2026-10-03.
<!-- existing id: `tsa_archive` in docs/quant_note/references.json. evidence (current page): "Passenger travel numbers are updated Monday through Friday by 9 a.m. Travel numbers during holiday weeks though may be slightly delayed." -->

[K15] Boyd Gaming Corporation (2024). "Boyd Gaming Reports First-Quarter 2024 Results" (press release of 2024-04-25). https://investors.boydgaming.com/2024-04-25-Boyd-Gaming-Reports-First-Quarter-2024-Results. Accessed 2026-10-03.
<!-- evidence: "During the quarter, our Las Vegas Locals segment faced comparisons to record results in the prior year as well as competitive pressures in the Las Vegas Locals market." and "host a conference call to discuss its first-quarter 2024 results today, April 25, at 5:00 p.m. Eastern." -->

[K16] CDC Gaming Reports (2024). "Boyd stock falls after earnings call; analysts lower price targets" (2024-04-27). https://cdcgaming.com/boyd-stock-falls-after-earnings-call-analysts-lower-price-targets/. Accessed 2026-10-03.
<!-- evidence: Boyd shares "opened at $54 on Friday and closed just over $53" after the call, and "Las Vegas locals EBITDAR missed consensus and declined 12.5% year over year"; several analysts lowered price targets. -->

[K17] CNBC (2018). "Wynn shares tumble 10% after reports of 'decades-long pattern of sexual misconduct' by CEO Steve Wynn" (published 2018-01-26). https://www.cnbc.com/2018/01/26/wynn-stock-drops-7-percent-after-alleged-sexual-misconduct-by-steve-wynn-report.html. Accessed 2026-10-03.
<!-- evidence (article text, retrieved with a browser user agent): "stock plunged more than 10 percent Friday after The Wall Street Journal reported allegations that billionaire CEO Steve Wynn engaged in sexual misconduct over many years." -->

[K18] MGM Resorts International (2023). "MGM Resorts International Statement on Cybersecurity Issue" (Form 8-K, Exhibit 99.1, dated 2023-09-12). https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm. Accessed 2026-10-03.
<!-- evidence: "MGM Resorts recently identified a cybersecurity issue affecting certain of the Company's systems." -->

[K19] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management*, 40(5), 94–107. DOI: 10.3905/jpm.2014.40.5.094. Author-hosted copy (version of 31 July 2014): https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf. Accessed 2026-10-03.
<!-- existing id: `bailey2014` in docs/quant_note/references.json (entry text copied). -->

[K20] Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4), 39–69. (Combinatorially Symmetric Cross-Validation.) DOI: 10.21314/JCF.2016.322. Author-hosted copy (revision of February 2015): https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf. Accessed 2026-10-03.
<!-- existing id: `bailey2017` in docs/quant_note/references.json (entry text copied). -->

[K21] Benjamini, Y., & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300. DOI: 10.1111/j.2517-6161.1995.tb02031.x. Author-hosted copy: https://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_hochberg1995.pdf. Accessed 2026-10-03.
<!-- existing id: `benjamini1995` in docs/quant_note/references.json (entry text copied). -->

<!--
PENDING MARKERS IN THIS FILE (for the final thesis job to fill from real results)
2.3: volatility-target scale statistics (strat_vt_scale_p95, strat_vt_share_at_cap), from `python -m src.risk_diagnostics --strategy` after the final retrain
6.2: deployable dollars per side and the capacity curve (results/tables/liquidity_deployable_limits.csv, Step 4 capacity tables)
8.3: strategy-level stress results S1 to S8 (results/tables/risk_strategy_*_dev.csv, strat_* keys)
9 row 17: look-ahead audit report (results/lookahead_audit/REPORT.md)
10: model v1 deflated Sharpe ratio and probability of backtest overfitting
11.1: share of days at the volatility-scale cap; 11.2: in-sample maximum drawdown of the combined book
After the holdout: the same strategy-level tables with the holdout tag, reported separately (decision D44); nothing in this file is to be changed after the holdout is seen.
-->
