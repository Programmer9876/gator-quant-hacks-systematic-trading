<!-- THESIS.md target: REPLACES section 1 "Introduction & Hypothesis" (keep its Universe paragraph) and ADDS a data-and-innovation subsection after the data section (Part B). The one-page and the 0.6-page note versions are docs/quant_note/sections/01_hypothesis_economics.md and 02_data_innovation.md. Written 2026-10-03 (machine time 14:27 EDT) for the final merge. -->

<!-- MERGE NOTES (invisible when rendered).
1. Citation numbers [1]..[n] are LOCAL to this file; renumber them into the thesis list at the merge (every entry has a URL or DOI and an access date; the comment under an entry quotes the sentence that supports the claim it is cited for).
2. Every project number below is reproduced by the script in Part C (src/econ_facts.py, written as text there because this job could not create files outside its three). Re-run it after the final retrain and compare with the values quoted here. The numbers that depend on a results file (C1, event study, sweep, power) are listed in C.2.
3. MUST LOG before the final retrain starts: the verdict rule of A.2 as a new numbered decision in docs/DECISIONS.md and notes/ANALYSIS_PLAN.md (next free number; D51 was the last when this was written). Until it is logged, the statement that the rule was fixed before the results rests on this file's date alone.
4. Small corrections to other drafts: (a) docs/thesis_sections/literature_review.md reference [11] dates the Nevada Independent article 2025-03-20; that is the syndicated copy at nnbw.com, the original is dated 2025-03-12. (b) docs/THESIS.md section 1 line 43 reads "FAA FAA OPSNET".
5. The UNLV Center for Gaming Research was meant as a second source for the baccarat share. Its report pages (gaming.library.unlv.edu) redirect to pages that answered HTTP 404 on 2026-10-03, so they are not cited; the primary source, the NGCB reports, is.
6. The primary specification changed after the look-ahead audit (D47 B_live control at its public date; D48 policy-based COVID rule). This text describes the corrected specification; docs/THESIS.md sections 3-4 still describe the old one.
-->

# Hypothesis, economic foundation, data and innovation

*Development sample only (signal months and trade windows on or before 2024-12-31, `docs/DECISIONS.md` D20). No 2025-or-later strategy number was computed for this text, and no Step 2-4 output had been read when the verdict rule in A.2 was written. External claims carry a numbered citation (list at the end, accessed 2026-10-03). A project number names its file in backticks and is reproduced by the script in Part C. `[PENDING: ...]` marks a result that the final run will supply. The note versions keep their own short reference lists.*

---

## Part A. Hypothesis and economic foundation

### A.1 The hypothesis, stated before any result

**H1 (primary).** Private-jet traffic into Las Vegas is an early, noisy measure of high-net-worth visitation. Premium play, mainly baccarat, is about one-sixth of Strip gaming win but most of its month-to-month variation (A.4.2). Abnormal private-jet traffic should therefore predict Strip gaming revenue before the Nevada Gaming Control Board (NGCB) publishes it, and with it the earnings outlook of Strip-heavy operators (MGM Resorts and Wynn Resorts) relative to locals-focused operators (Red Rock Resorts and Boyd Gaming). A dollar-neutral position long MGM and Wynn and short Red Rock and Boyd, sized by the standardised excess of Las Vegas private-aircraft growth over the national trend, should earn a positive return net of costs in the window between the FAA's release of a month's counts and the NGCB's release of that month's gaming revenue. **H0:** the net return is indistinguishable from zero.

**H2 (secondary, Sleeve C).** Hold, the share of money wagered that the casino keeps, is luck around a stable mean (month-to-month autocorrelation of baccarat hold 0.13, A.4.2). If the market over-reads a lucky or unlucky NGCB print, the hedged spread should reverse over the following 20 trading days.

**What is traded** (fixed by `HANDOFF.md` and `notes/ANALYSIS_PLAN.md`; the two corrections the owner made after the look-ahead audit are marked D47 and D48).

- *Basket and hedge.* Long an equal-weight MGM and WYNN basket against an equal-weight RRR and BYD hedge, dollar-neutral. Base notional is $1 million per side at weight 1, and the weight is the z-score capped at plus or minus 2. A SPY beta-neutral hedge is a robustness variant.
- *Sleeve A (crowd).* z-score of the excess of Las Vegas air-taxi plus general-aviation growth over national ex-Vegas growth (`excess_natl`). Enter at the next session's open after the FAA's OPSNET release (treated as public at 17:00 ET on the 20th of the next month, rolled to a trading day); exit at the close of the session after the NGCB release for the same month. Long if the z-score is positive, short if negative.
- *Sleeve B (whales).* z-score of the excess of Las Vegas long-range business-jet growth (Gulfstream, Global and Falcon types in the TFMSC file) over the same national control (`longrange_excess_natl`). The live version enters at the first open of the next month and assumes that a live ADS-B count reproduces the TFMSC count, which is labelled as an assumption; the national control enters only at its own public date, so the signal uses the latest published national figure (D47). The conservative version enters after the official TFMSC posting. Exit as in Sleeve A.
- *Sleeve C (hold luck).* After each NGCB release, the z-score of baccarat hold luck (actual hold minus the expectation from the previous 12 months): below minus 1 go long, above plus 1 go short, hold 20 trading days.
- *Standardisation and regime.* Signals are expanding, past-only z-scores with at least 12 earlier months. The primary book stays flat while Nevada's casino closure, or the later of Nevada's distancing limits and the US international air-travel limits, is in force, and months touching that state are left out of the z-score history (D48). The earlier fixed window 2020-03 to 2022-06, a TSA-based detector and an online-share scaling are variants (A.7).
- *Costs.* 1 basis point fee, a measured half-spread, square-root market impact and 0.5% a year borrow on shorts (D6, D7).

**Motivation is not evidence.** `HANDOFF.md` reports five same-month correlations on 80 non-COVID months that led the owner to H1, for example 0.46 between the crowd signal and slot handle and 0.45 between the whale signal and baccarat handle. Our rebuild from the raw FAA and NGCB files reproduces them (0.43 and 0.42; `results/tables/findings_reproduction.csv`), which checks the data pipeline. It is not an out-of-sample test, because the months are the same. The new evidence is the out-of-sample nowcast (C1), the event study, the placebo and permutation checks (C2, C3) and the single holdout run.

### A.2 Predictions and the verdict rule

| | Prediction | Pre-registered test | Reported in |
|---|---|---|---|
| P1 | Abnormal jet traffic in month t forecasts that month's Strip baccarat handle, slot handle and total win out of sample, before the NGCB report | C1: walk-forward nowcast against a no-signal forecast, with shuffled-signal and circular-shift placebos | A.5 |
| P2 | The hedged spread moves with the NGCB numbers when they are released | Step 1 event study; gate: all primary-window t-statistics below 1.5 in absolute value means "no detectable reaction" | A.5 |
| P3 | Sleeves A and B earn a positive return after costs, in sample (2016-2024) and once out of sample (2025-01 to 2026-09) | Steps 2-4 and the single holdout run (D44) | Results |
| P4 | The edge is specific to Las Vegas jets | Placebo airports, placebo assets and shifted timing (C2); permutation p-values (C3); consistency grid (C4) | Results |

**Verdict rule** (written 2026-10-03, machine time 14:27 EDT, before the final retrain and before the holdout run; to be logged as a numbered decision). H1 is judged on one object, the headline combined book net of costs, so that the verdict involves a single test. The rule reuses the reading rules already fixed for the note's computed sentences (`docs/quant_note/spec.json`: significance t of 2, weak t of 1, out-of-sample share of 0.5) and adds one placebo condition.

- *Supported:* the in-sample t-statistic of the Sharpe ratio (Sharpe times the square root of the years) is at least 2; the out-of-sample Sharpe ratio, from the single holdout run, is positive and at least half the in-sample value; and no placebo version of Sleeve A (other airports, a non-Vegas pair, shifted timing; check C2) earns an in-sample net Sharpe ratio at or above the real Sleeve A's.
- *Not supported:* the out-of-sample Sharpe ratio is zero or negative, or the in-sample t-statistic is below 1, or a placebo matches or beats the real signal.
- *Inconclusive:* everything else, for example positive but weak evidence.

H2 is judged the same way on Sleeve C alone. The sleeves' own results, the permutation p-values (C3) and the consistency grid (C4) are reported beside the verdict and do not change it. The power analysis (C5) finds that the development sample detects, with 80% power, only a true annualised Sharpe ratio near 1.0, and the 21-month holdout detects less, so "inconclusive" is the expected outcome for a modest true edge. The rule fixes how the result will be labelled; it does not forecast it.

### A.3 The pre-registration trail

| Time (EDT, 2026-10-03) | What was fixed | Where | Before which result |
|---|---|---|---|
| 00:15 | The hypothesis, universe, signs, three sleeves, timing and cost rules, holdout rule, and the five correlations that motivated them | `HANDOFF.md` | every analysis run logged in `results/runs.csv` (first entry 02:15, a data check; first signal-related entry, Step 1, 02:17) |
| 01:00 to 03:15 | The analysis plan: Steps 1-7, timing conventions, Vegas-only focus, and the development/holdout boundary (D20, 03:15) | `notes/ANALYSIS_PLAN.md`, `docs/DECISIONS.md` D3-D20 | the sweep and the sleeves; Step 1 ran 02:17 to 04:33 and was re-run under D20 |
| 05:40 | The confidence pack C1-C5 | `notes/ANALYSIS_PLAN.md`, D22 | any engine profit and loss; the first C1 run is at 06:10 |
| 12:00 to 12:55 | Regime rules R1-R3, online-share scaling O1, regime approaches A1 and A2 | D38, D39, D43 | Steps 2-4 on real data |
| 13:20 | Holdout run once after all training; risk overlays RM1 and RM2 | D44, D46 | the final retrain |
| 13:50 | Corrections to the primary specification after the look-ahead audit: B_live control at its public date, policy-based COVID rule | D47, D48 | Steps 2-4 on real data |
| 14:27 | The verdict rule of A.2 | this file; to be logged | the final retrain and the holdout |

Times are those written in the plan and decision files and in the `results/runs.csv` timestamps. There is no external time-stamping service, and the analysis has no commit history before submission, so the order is documented but not independently certified. Pre-specifying the analysis before looking at the data is what a pre-analysis plan is for [1], and it reduces but does not remove the data-mining risk.

---

### A.4 The economics, link by link

#### A.4.1 Link 1: private jets mark high-net-worth visitors

What the FAA series count. OPSNET counts operations at Harry Reid International (LAS), Henderson Executive (HND) and North Las Vegas (VGT) by user class. "Air taxi" is aircraft with up to 60 seats or 18,000 pounds of payload carrying passengers or cargo for hire, and "general aviation" is all civil takeoffs and landings except air carriers and air taxis [2]. By these definitions the counts include charter and private jets but also air tours, training flights and locally based aircraft. The national ex-Vegas control (growth elsewhere in the country) and the TFMSC long-range aircraft class (aircraft types as filed in the flight plan [3]) are the two ways the project cuts that noise.

Why jets mark rich visitors. Casinos fly their best customers themselves: Wynn operates two Gulfstream jets that seat 19 passengers each, MGM keeps aircraft at Harry Reid, and Las Vegas Sands maintains a hangar there for its fleet [4]. A travel-industry editor told the same article that bringing "one high roller over on a jumbo jet doesn't make economic sense anymore" and called private jets "a really creative way for the casino companies to still treat their best gamblers like royalty, but to do it at a much more efficient cost" [4]. Big events show up in the counts: 882 private planes flew into Las Vegas over Super Bowl LVIII weekend and nearly 1,000 for the Formula 1 race the previous November, according to the flight tracker WINGX [5], and business-jet departures from Harry Reid on the Sunday after the race were two and a half times the previous Sunday's, according to Argus [6].

What this does not show. Event surges include people who do not gamble, so the proxy is noisy. The excess over the national trend and the long-range cut reduce that noise but do not remove it, and nothing in the FAA files says how many of the passengers gamble.

#### A.4.2 Link 2: they play baccarat, and baccarat is where Strip revenue is volatile

Baccarat is the high-limit game. In the NGCB's December reports for the Las Vegas Strip, baccarat plus mini-baccarat won $1,096.8 million of $6,587.5 million total gaming win in 2019 (16.7%), $1,521.7 million of $8,902.0 million in 2023 (17.1%) and $1,412.8 million of $8,812.5 million in 2024 (16.0%); only 22 to 25 of the Strip's 51 to 62 reporting licensees deal it [7]. Our monthly file gives 16.8% over 2016-2024 (`data/model_data.csv`).

It is also where the volatility is. Over the 78 development months outside the COVID window, baccarat accounts for about 60% of the variance of the year-on-year dollar change in total Strip win (56% before COVID, 69% when the twelve COVID base-effect months are dropped), although it is only about 17% of the level (`data/model_data.csv`; script in Part C). The regulator's senior economic analyst said: "There are a handful of customers that play baccarat to a level that moves the needle in one direction. You often don't know when they're coming and it's only at a small number of properties." The same article says he has provided Nevada's monthly and year-end results to audiences that include Wall Street analysts [8]. A J.P. Morgan casino foot-traffic model for regional gaming leaves out luxury-oriented casinos because "large play tended to be highly volatile (as has been the case in Las Vegas with baccarat)" [9].

Volume versus luck. A month's baccarat win is volume (handle) times hold. In the development sample one standard deviation of year-on-year handle growth (24.0%) is worth $25.4 million of monthly win at the average hold, and one standard deviation of hold luck (3.45 points) is worth $26.7 million. The two are uncorrelated (correlation -0.00, 78 months), and hold has almost no memory (month-to-month autocorrelation 0.13), which is the premise of H2. Jets can at best forecast the first, the volume.

Does the market see the luck? In part. Las Vegas Sands, while it owned Las Vegas resorts, reported "hold-normalized adjusted property EBITDA", presented "to adjust for the impact of certain variances in table games' win percentages": it applied a win percentage of 22.0% for baccarat to the quarter's baccarat drop whenever the actual figure fell outside an expected range of 18.0% to 26.0% at its Las Vegas properties [10]. A reader of such a release can see how much of a quarter's result is luck. That weakens the premise of H2 (that the market over-reads a lucky print) more than it weakens H1, which is about volume.

#### A.4.3 Link 3: Strip revenue drives the Strip operators' earnings

| Share of net revenue, % | FY2019 | FY2023 |
|---|---:|---:|
| MGM: Las Vegas Strip Resorts | 45.2 | 54.4 |
| MGM: MGM China (Macau) | 22.5 | 19.5 |
| Wynn: Las Vegas Operations | 24.7 | 38.0 |
| Wynn: Macau | 69.8 | 47.5 |
| Red Rock: Las Vegas operations | 94.7 | 99.2 |
| Boyd: Las Vegas Locals | 26.5 | 24.8 |
| Boyd: Downtown Las Vegas | 7.7 | 5.9 |
| Boyd: Midwest and South | 65.8 | 54.6 |
| Boyd: Online | not a segment | 11.3 |

Table A1. Revenue mix from the segment notes of the 10-K filings [11][12][13][14][15][16][17][18]; shares computed in Part C.

The Strip is the largest single part of MGM's revenue and a larger part of Wynn's than in 2019, although Wynn still earns almost half of its revenue in Macau. Gaming is only part of Strip-resort revenue: casino revenue is 24% of MGM's Strip net revenue ($2,127.6 of $8,799.1 million) and 25% of Wynn's Las Vegas revenue ($628.2 of $2,480.6 million) in FY2023, the rest being rooms, food, entertainment and retail [11][13]. The link from baccarat to earnings therefore runs through high-margin gaming plus whatever else a high-end visitor buys.

Hold swings are large relative to earnings. MGM's Strip resorts had a table-games drop of $6,215 million in FY2023, so one point of table-games hold is $62 million of win; the rise in table-games win percentage from 24.0% in FY2022 to 26.3% in FY2023 was worth about $143 million of table-games win at FY2023 volume, to be compared with Strip Resorts Adjusted Property EBITDAR of $3,190 million; win is before gaming taxes and before the incentives that reduce casino revenue, so the effect on EBITDAR is smaller [11]. This is why a signal about volume has some earnings content and why a signal about luck (Sleeve C) is a separate bet.

#### A.4.4 Link 4: why a long-short against locals operators

Red Rock is the pure Las Vegas locals leg: 99.2% of FY2023 net revenue came from its Las Vegas operations, and its 10-K says "our primary operating strategy emphasizes attracting and retaining customers, primarily Las Vegas residents and, to a lesser extent, out-of-town visitors" and "as our customers are primarily Las Vegas residents, our hold percentages are generally consistent from period to period" [15]. Boyd is a mix: Las Vegas Locals 24.8% and Downtown 5.9% of revenue, regional casinos in the Midwest and South 54.6% and online 11.3% [17]. The short leg therefore cancels three things the long leg shares: the US equity market and discretionary-consumer beta, the Las Vegas local economy (through Red Rock) and US regional-gaming conditions (through Boyd).

It does not isolate Strip premium tourism cleanly. Macau is in the long leg only (47.5% of Wynn's and 19.5% of MGM's FY2023 revenue), Boyd's online segment is an exposure the Strip signal cannot see, and the spread keeps whatever is idiosyncratic to four mid-cap stocks. The correct reading is a net tilt toward the Strip premium segment, not a pure exposure to it.

Exclusions. Las Vegas Sands is excluded because it completed the sale of The Venetian, the Palazzo and the Venetian Expo on 2022-02-23 [19] and has had no Las Vegas resort since. Macau is not a signal source because its visitors do not arrive through Las Vegas airports; Macau gaming revenue enters only as a draw-away and exposure control, and hedging the Macau exposure of MGM and Wynn is a robustness variant (D10). Caesars is a robustness basket member only until 2026-02-25 because of the buyout reports and agreement that followed (sources in `data/corporate_events.csv`).

#### A.4.5 Link 5: the signal is public before the revenue news

The FAA says that, without a login, finalised OPSNET data for each month are available on the 20th of the next month, and that a user with a login can see preliminary data from the previous day's activity [20]. The project uses the public date (the 20th, rolled to a trading day) at 17:00 ET, which is conservative; whether the preliminary data differ from the final data cannot be tested, because no vintage archive exists. For TFMSC the FAA's pages disagree: monthly data are available "within 31 days after the end of the month", with preliminary data not included [21], but also "approximately 10 days after the end of the month" and "approximately on the 3rd week of the month for the prior month" [3]. The conservative calendar uses 31 days; the "live" calendar uses the first session of the next month, which assumes a live ADS-B count reproduces TFMSC. Each NGCB monthly report prints its own release date; all 140 were read from the reports, and two of them came 34 and 40 days after month end (data for 2024-10 on 2024-12-04, for 2024-11 on 2025-01-09), which a "last business day" rule would have missed.

| Earlier release | Later release | Median days between | Quartiles | Months or pairs |
|---|---|---:|---|---|
| FAA OPSNET, month t | NGCB report, month t | 8 | 7 to 9 | earlier in 140 of 140 months; range 3 to 21 |
| FAA TFMSC at the slowest schedule (31 days) | NGCB report | -3 | -5 to -1 | NGCB first in 122 months, same day in 16, TFMSC first in 2 (2024-10, 2024-11) |
| FAA TFMSC if a live ADS-B count stands in | NGCB report | 28 | 25 to 29 | earlier in 140 of 140 months |
| FAA OPSNET, first month of a quarter | Operator's earnings release | 73 | 68 to 78 | 140 operator-quarters (35 quarters from 2016Q1 to 2024Q3, four operators) |
| FAA OPSNET, second month | Operator's earnings release | 44 | 37 to 49 | 140 |
| FAA OPSNET, third month | Operator's earnings release | 14 | 7 to 18 | 140 |
| NGCB report, third month | Operator's earnings release | 6 | 0 to 9 | NGCB first in 67% of operator-quarters |

Table A2. Release-timing lead in calendar days (`data/release_calendar.csv`; earnings-release dates are the filing dates of each operator's Item 2.02 Form 8-K [22]; scripts in Part C).

What the table says. For the crowd signal the lead is short: a median of 8 calendar days, about 6 trading sessions, which is also the median holding period of the planned Sleeve A trades (66 trades, `results/tables/trades_planned_A.csv`). For the whale signal it is up to four weeks but only under the live-ADS-B assumption; at the FAA's slowest stated schedule the official count arrives after the NGCB report in 138 of 140 months, and a natural middle case, TFMSC posted by the third week as the manual says, has not been run. By the time an operator reports, the NGCB data already cover the quarter's three months, so the jets signal is not an early look at the quarter's total; it is an earlier read on each month, and on its premium-versus-mass mix. The edge, if there is one, is a timing edge.

---

### A.5 What the development sample says so far

| Link | Prediction tested | Result in the development sample | Reading |
|---|---|---|---|
| 1-2, same month | Whale signal with baccarat handle, crowd signal with slot handle | r = 0.42 and 0.43 over 80 months; cross terms 0.05 (`results/tables/findings_reproduction.csv`) | Consistent; the motivating observation, not a test |
| 1-2, before the NGCB print | C1 walk-forward nowcast against a no-signal forecast | With live timing the R-squared gain is +0.12 to +0.18 for baccarat handle and total Strip win, and 4 of 4 specifications beat both placebo families; with the official (slowest) timing it is -0.09 to -0.01 and 0 of 4 do. For slot handle the crowd signal's gain is +0.14 to +0.17 with the COVID base-effect months and -0.10 to -0.02 without them (`results/conf_c1_nowcast.md`) | Supported for the whale signal only under the live-ADS-B assumption; not supported for the crowd signal |
| 3 | Reaction to the NGCB numbers: event study, 76 releases | Largest absolute t-statistic 1.39 on the primary window against the 1.5 gate, 1.91 on the release-day window; 2 of 16 regressions reach 1.5, and placebo windows reach 2.01; dropping the three most extreme releases lifts the primary-window maximum to 2.05 (`results/checkpoint_step1.md`) | No detectable reaction; a close call and fragile |
| 1 to 3, direct | Crowd signal against the Sleeve A window return | r = +0.199 over 75 months, permutation p = 0.086, false-discovery q = 0.41 (`results/tables/corr_sweep.csv`) | Right sign, not significant |
| 3 | Net-of-cost returns of A, B and C | [PENDING: final retrain and the single holdout run; see the note's Results section] | |

Economic magnitude. At the average hold, one standard deviation of year-on-year baccarat handle growth is worth $25.4 million of monthly Strip win, about as much as one standard deviation of hold luck ($26.7 million). The whale signal's same-month correlation with handle growth is 0.42, so a one-standard-deviation signal moves expected baccarat win by about 0.42 times $25.4 million, which is $10.6 million, or 1.7% of the average monthly Strip win of $609.5 million (same month, in sample). That is the size of the information the strategy trades on, against a noise floor set by luck. The power analysis says the same thing from the other side: 66 Sleeve A trades over 7.7 years detect, with 80% power, only a true annualised Sharpe ratio near 1.0 (1.02 on the calendar clock the engine uses, 1.2 with the skipped months taken off the clock), and a true Sharpe ratio of 0.5 would be flagged as significant only 29% of the time (`results/conf_c5_power.md`).

Net assessment, written before the final numbers: the economic reasoning is coherent and each early link has some support, but the evidence for the second link, the market's reaction, is weak, and the evidence for the first link depends on an assumption about live data. This is why the verdict rule of A.2 asks for out-of-sample and placebo evidence and expects "inconclusive" as a likely answer.

### A.6 Why an edge could survive, and why it might not

For.

- *Information is costly.* If it were free and fully reflected in prices, nobody would pay to gather it [23]. This series is an aggregated, lagged government table with a one-week lead, and we found no published use of it for casino equities (web searches of 2026-10-03, here and in `docs/thesis_sections/literature_review.md`).
- *The premium segment is where standard alternative data fail.* The sell-side casino foot-traffic model we found leaves luxury properties out because large play is volatile [9]; private-aircraft counts are aimed at exactly that segment.
- *Physical-activity nowcasts of fundamentals have paid elsewhere.* Real-time retail-sales proxies built from about 50 million mobile devices explained sales and earnings surprises and generated average excess announcement returns of 3.4% [24].
- *Limits to arbitrage.* Professional arbitrage uses other people's capital and shuns small, risky mispricings [25]. A one-week timing edge in four mid-cap stocks, with luck as large as the signal, is small and risky for a large arbitrageur; capacity is small by construction (see Liquidity and capacity).
- *Aircraft data are known to carry information.* Corporate-jet flights revealed CEO leisure trips ahead of news [26], investor roadshows [27] and merger visits [28].

Against.

- *The lead is short and the sample is small.* About a week, 66 planned trades per jets sleeve, and power only for Sharpe ratios near 1.0 (A.5).
- *Someone is on the other side who watches.* The regulator's analyst briefs Wall Street on the monthly numbers [8], flight trackers publish private-jet counts for big events [5][6], and analysts already use foot-traffic data for regional casinos [9]. Nothing here shows that the premium-jet link is unpriced.
- *The second link is not detected* (A.5), so even a good forecast of the NGCB number may not move the stocks.
- *Most of baccarat's swings are luck,* and luck is unpredictable (A.4.2).
- *Operators have published hold-normalized earnings* [10], so the premise of H2 is the weakest in the project on economic grounds.

### A.7 Known threats

**Online gambling.** Nevada permits online poker but not online slots or table games [29], so nothing the Strip lost in 2020 could have been won back online on the Strip itself. Elsewhere the offset was partial: in New Jersey, where online casino is legal, internet gaming win rose $487.6 million in 2020 while land-based casino win fell $1,174.0 million, which is 41.5% of the fall and less once the growth already under way is removed (about 15% under one adjustment in `docs/thesis_sections/regime_channel_substitution.md`) [30]. The operators' own online units were small and lost money: Caesars Digital was 3.5% of FY2021 net revenue with Adjusted EBITDA of minus $476 million [31], and Wynn Interactive was 1.6% of FY2021 operating revenue ($59.4 of $3,763.7 million) [32]; MGM holds 50% of BetMGM as an unconsolidated venture and owns the online operator LeoVegas [11], while Red Rock reports no online segment and describes internet gaming as competition [15]. A jets signal sees in-person demand only. The responses are a parameter-free scaling of trade size by the ratio of in-person revenue shares of basket and hedge from SEC filings (variant `inperson_scaled`, D39) and a model variant with online-gambling and other casino-traffic features trained on all months (A2). Neither is the primary specification, and online adoption changes fast enough that a filing-dated share is always stale.

**COVID.** Nevada ordered every gaming device and table shut down by 11:59 pm on 2020-03-17 [33] and allowed casinos to reopen on 2020-06-04 [34]; the Strip's gaming win fell 43.3% in 2020 and rose 89.6% in 2021 [7]. Distancing and capacity limits and the US international air-travel limits outlasted the closure (dates and sources in `data/regime/nv_closure.csv` and D48). The primary specification therefore keeps the book flat from the closure order until the later of Nevada lifting its distancing and capacity limits and the US lifting its international air-travel limits (D48; expected 2020-03-17 to 2021-06-01 and 2021-11-08), exits positions that are open at the announcement at the next open, and leaves those months out of the z-score history. The variants are reopening only, the fixed window 2020-03 to 2022-06 (hindsight, A1), a real-time TSA detector with a frozen baseline (R3), a real-time base-effect guard, and the A2 model. These are safety rules, not edges: there is one black swan in the sample, so any rule is partly shaped by it.

**Macau.** Macau is 47.5% of Wynn's and 19.5% of MGM's FY2023 revenue and is not hedged in the primary specification (A.4.4).

**Hold noise and signal composition.** Luck is as large as volume (A.4.2). The OPSNET counts include tours, training and based aircraft, and the long-range aircraft list was frozen in 2026 with the full sample in view, though not tuned on returns (`results/lookahead_audit/faa_flight.md`, LA-faa_flight-6).

**Data vintage and flight-data limits.** The FAA files are one 2026 download, not first releases; against the airport's own contemporaneous monthly report, the OPSNET counts at Harry Reid differ in 2 of 48 comparable development months (which may reflect later OPSNET revisions), and one of them would change a Sleeve A weight by 44% (`results/lookahead_audit/faa_flight.md`, LA-faa_flight-3). A real strategy would pull a live flight-tracking feed such as the OpenSky Network, which has licence, coverage and privacy-programme limits of its own (`docs/thesis_sections/limitations_flight_data.md`).

**Events and corporate actions.** The Caesars take-private, the People Inc. bid for MGM (2026-06-01 to 2026-09-23, inside the holdout), the Venetian sale and the 2023 MGM cyberattack are flagged in `data/corporate_events.csv`; results are reported with and without the bid window.

**Small sample.** The conclusions rest on about 80 monthly observations and 66 planned trades per jets sleeve (A.5).

---

## Part B. Data and innovation

### B.1 Data inventory

| Input | Content and size | Public-date rule | Used for |
|---|---|---|---|
| FAA OPSNET [35] | Daily air-taxi and general-aviation operations at LAS, HND, VGT (also TEB and PBI) and a national all-facility series, 2015-01 to 2026-08; one download of 2026-10-02 | 20th of the next month, rolled to a trading day [20] | Sleeve A signal; national control |
| FAA TFMSC [36] | Daily arrivals and departures at LAS, HND, VGT by flight type, weight class and aircraft type, 2015-01-01 to 2026-08-31 | Up to 31 days (FAA pages: about 10 to 31) [21]; live variant is the next month's first session | Sleeve B signal; casino-plane model |
| NGCB reports [37] | 140 monthly Gaming Revenue Reports (Strip baccarat, mini-baccarat, slots, tables, sports) and the release date printed on each Abbreviated Revenue Release | The printed release date, 17:00 ET (time of day unknown) | Targets; Sleeve C; exit dates |
| Prices | Yahoo Finance daily adjusted prices 2015-2026 [38]; Databento one-minute bars 2018-05 to 2026-09 and ten-level books from 15 venue feeds on a 140-day sample plan [39] | Same day | Fills, costs, capacity |
| Regime and online data | TSA checkpoint counts [40], Harry Reid and LVCVA traffic, New Jersey DGE and AGA online-gaming data, 64 SEC filings, the Nevada closure timeline | Each source's own date; SEC filings by filing date | Regime rules; online share |
| Aircraft-level samples | OpenSky: five eight-day windows, 35,791 visits [41]; adsb.lol: six windows, 58,874 visits at the three airports [42]; FAA aircraft registry snapshot [43] | Not used as a signal | Casino-plane model (training and checks) |
| Factor library | 209 factors (rows of `data/factor_catalog.csv` at the time of writing; 195 before the online-gambling series were merged), each stored with its own public date and read only through an as-of function (`src/lib/factors.py`) | Per factor | Correlation sweep; model features |

### B.2 What is new, and what is not

| What | Closest prior work | What is new here | Status and honest value |
|---|---|---|---|
| FAA aircraft counts as a nowcast of high-end gaming demand | Aircraft in finance follow one firm's own jets: CEO leisure trips [26], investor roadshows [27], merger visits seen in OpenSky data [28]. A sell-side model uses casino foot traffic but leaves luxury properties out [9] | All air-taxi and general-aviation operations at an airport complex, netted against the national trend, as a leading indicator of an industry statistic that a regulator publishes later; aimed at the premium segment that foot traffic misses | The primary signal. Same-month link reproduces; out-of-sample nowcast depends on the live-ADS-B assumption; no reaction detected at the NGCB release (A.5) |
| Point-in-time calendar | None needed | A public date for every series: NGCB release dates read from each report, the FAA's stated schedules, every library factor with its own date | Infrastructure that protects every result from look-ahead |
| Casino-plane classifier and dwell-time deconvolution | Weak supervision [44] and label models [45]; the queueing identity L = λW behind the dwell model [46] | Fourteen labelling rules vote on whether each of 80,698 observed visits looks like a casino trip; a label model combines the votes; a calibrated classifier re-weights FAA arrival counts back to 2015; a second model recovers length of stay from aggregate daily arrivals and departures | A variant, not the primary signal. Leave-one-window-out Brier skill 0.851 and AUC 0.944, but scored against its own labels, so partly circular (the aircraft-class average alone reaches 0.801 and 0.909). The index correlates 0.99 with the raw private-arrival count, and 0.39 against the long-range signal's 0.42 with baccarat handle growth. The dwell model under-recovers long stays (`results/tables/casino_plane_*.csv`) |
| Regime rule from public policy events and travel data | Price-based regime filters such as the VIX are the usual choice; they were not used because COVID was a black swan | Policy events (Nevada's closure and distancing limits, US international air-travel limits; D48) and, as a variant, TSA throughput against a frozen prior-year baseline [40] | A safety rule, not an edge; it reacts after the event (the TSA detector turned on 2020-04-01, 15 days after the closure order) |
| Multi-venue order-book capacity study | Single-venue book depth; the fragmentation that Regulation NMS created | Books and trades from 15 US equity-venue feeds on a 140-day sample plan, off-exchange share and auction data, to size the strategy | Results in Liquidity and capacity; a sample of days, not a full history |
| Pre-registration and look-ahead audit | Pre-analysis plans [1]; the Deflated Sharpe Ratio, which charges for the number of trials [47] | A dated plan and decision log, a development/holdout boundary enforced in code, every variant logged and counted, a 12-area look-ahead audit with a lead report (`results/lookahead_audit/REPORT.md`), one holdout run | Process. The audit found a timing leak in Sleeve B and a hindsight COVID window, which the owner corrected in the primary specification (D47, D48) |
| Dual Python and C++ trainer | None needed | Every model and heavy statistic (ridge, elastic net, logistic regression, boosted trees, block bootstrap, probability of backtest overfitting, permutation test) written twice from one specification | All 17 parity cases pass with a maximum absolute difference of 0.0; the C++ version runs roughly 20 to 100 times faster (`results/tables/ml_py_vs_cpp.csv`, 12:52 run) |

What is not new. The sleeves are standard event-timed long-short trades, the z-scores, costs and metrics are textbook, the correlation sweep is a screening tool whose survivors are all labelled data-mined and none was promoted to the primary specification, and the casino-plane model is a variant whose measured gain over the raw long-range signal is small. The claim of distinctness rests on the data (physical aviation counts aimed at the premium segment), the point-in-time discipline and the pre-registered test, not on model complexity.

---

## Part C. Numbers, files and how to reproduce them

### C.1 Where each project number comes from

| Quantity (value at the time of writing) | File and derivation |
|---|---|
| OPSNET lead over the NGCB report: median 8, quartiles 7 and 9, range 3 to 21, 140 of 140 positive | `data/release_calendar.csv`: `ngcb_public` minus `opsnet_public` |
| TFMSC at 31 days: median -3, NGCB first or same day in 138 of 140; live: median 28 | `ngcb_public` minus `tfmsc_conservative_public` and minus `tfmsc_live_public` |
| Baccarat share of Strip win: 16.8% (2016-2024); 16.7%, 17.1% and 16.0% in 2019, 2023 and 2024 | `data/model_data.csv` (`bacc_win`, `strip_total_win`), yearly sums |
| Variance share of baccarat: 59.7% (78 months), 69.2% (66 months without the base-effect months), 55.7% (50 pre-COVID months) | covariance of the year-on-year dollar changes in `bacc_win` and `strip_total_win`, divided by the variance of the latter |
| Hold luck 3.45 points = $26.7 million; handle growth 24.0% = $25.4 million; correlation -0.00; hold autocorrelation 0.13; mean Strip win $609.5 million; mean baccarat win $105.7 million | `data/model_data.csv` (`hold_luck`, `luck_dollars_k`, `bacc_handle_yoy`, `bacc_handle`, `bacc_hold`), development months outside the COVID window |
| Same-month correlations 0.4263 and 0.4168, N = 80 | `results/tables/findings_reproduction.csv` |
| C1 R-squared gains, event-study t-statistics, sweep cell, power | `results/tables/conf_c1_summary.csv`, `results/tables/event_study_ols.csv`, `results/tables/corr_sweep.csv`, `results/tables/conf_c5_power.csv` |
| Planned Sleeve A holding period: median 8 calendar days, 6 sessions, 66 trades | `results/tables/trades_planned_A.csv` |
| Earnings-release lead: 73, 44 and 14 days; earnings 34 days after quarter end (median; range 21 to 66) | SEC EDGAR Item 2.02 filing dates (second script below) |
| Revenue mix, casino share of segment revenue, hold sensitivity, online-unit shares | segment figures typed from the 10-K filings listed in the references (accession numbers in the script comments); shares computed by the first script, group `mix` |
| Casino-plane numbers (skill 0.851, AUC 0.944, correlations 0.39 and 0.42, 0.99 with the raw count) and parity numbers | first script, group `casino_plane`, from `results/tables/casino_plane_lowo_metrics.csv`, `casino_plane_sanity_correlations.csv`, `data/casino_plane/`; parity from `results/tables/ml_py_vs_cpp.csv` (read by eye: 17 of 17 cases pass, maximum difference 0.0) |

### C.2 Refresh list after the final retrain

Re-run the scripts below and compare with the numbers quoted in this file. Change nothing else without re-reading the source: A.5 (C1, event study, sweep and power rows, if those scripts are re-run); A.4.5 (only if `data/release_calendar.csv` changes, for example if the audit moves a release date); A.4.2 (only if `data/model_data.csv` is rebuilt); B.2 (casino-plane and parity numbers if the classifier or trainer is re-run); A.3 (add the verdict-rule decision number); A.1 (the description of the primary specification, if the final retrain changes it again). Replace the `[PENDING: ...]` row of A.5 with the final results.

### C.3 The scripts

The first script writes `results/tables/econ_facts.json` (groups `lead`, `bacc`, `repro`, `planned_A`, `casino_plane`, `mix`), from which the note looks up `{{econ.<group>.<name>}}` once `docs/quant_note/numbers_map.json` has the source line `"econ": {"type": "json", "file": "results/tables/econ_facts.json"}`. Save it as `src/econ_facts.py` and run `python -m src.econ_facts` from the project root.

```python
"""
econ_facts.py  --  the numbers behind the hypothesis / economic-foundation text of the quant note.

Reads only files that already exist in the project (release calendar, the NGCB-derived monthly table, the
reproduction table, the planned trade list, the casino-plane tables) plus the segment figures typed below from
the companies' 10-K filings, and writes ONE small JSON file, results/tables/econ_facts.json.
The quant note looks the numbers up as {{econ.<group>.<name>}} (see docs/quant_note/numbers_map.json),
so none of them is typed by hand in the note.

Run from the project root:   python -m src.econ_facts          (development sample only: decision D20)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:                                              # inside the project: use the shared settings
    from src.config import DEV_END, COVID_START, COVID_END, ROOT
except ImportError:                               # stand-alone copy: same values
    DEV_END, COVID_START, COVID_END, ROOT = "2024-12-31", "2020-03", "2022-06", Path(".").resolve()

OUT = ROOT / "results" / "tables" / "econ_facts.json"
if len(sys.argv) > 1:                             # optional: write the JSON file somewhere else
    OUT = Path(sys.argv[1])


def r(x, nd=4):
    """Plain python float rounded for the JSON file."""
    return round(float(x), nd)


facts = {"dev_end": DEV_END}

# ---- 1. how many days before the NGCB report is each FAA series public? (data/release_calendar.csv) ----
cal = pd.read_csv(ROOT / "data" / "release_calendar.csv",
                  parse_dates=["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"])
ops = (cal.ngcb_public - cal.opsnet_public).dt.days             # OPSNET: public on the 20th of the next month
live = (cal.ngcb_public - cal.tfmsc_live_public).dt.days        # TFMSC if a live ADS-B count stands in (assumption)
slow = (cal.ngcb_public - cal.tfmsc_conservative_public).dt.days  # TFMSC at the FAA's slowest stated schedule
facts["lead"] = {
    "n_months": int(len(cal)),
    "ops_median": r(ops.median(), 1), "ops_q1": r(ops.quantile(.25), 1), "ops_q3": r(ops.quantile(.75), 1),
    "ops_min": int(ops.min()), "ops_max": int(ops.max()), "ops_n_positive": int((ops > 0).sum()),
    "live_median": r(live.median(), 1),
    "tfmsc_slow_median": r(slow.median(), 1),
    "tfmsc_slow_not_before_ngcb": int((slow <= 0).sum()),       # months in which the slow TFMSC file is NOT public before the NGCB report
}

# ---- 2. baccarat in Strip gaming win (data/model_data.csv, built from the NGCB reports) ----
m = pd.read_csv(ROOT / "data" / "model_data.csv", parse_dates=["ngcb_public"])
m["period"] = pd.PeriodIndex(m["month"], freq="M")
m = m.set_index("period")
covid = (m.index >= pd.Period(COVID_START)) & (m.index <= pd.Period(COVID_END))        # the HANDOFF COVID window
base = (m.index > pd.Period(COVID_END)) & (m.index <= pd.Period(COVID_END) + 12)       # the 12 months whose year-ago month was COVID
dev = m.ngcb_public <= DEV_END

yearly = m[(m.index.year >= 2016) & (m.index.year <= 2024)].groupby(lambda p: p.year)[["bacc_win", "strip_total_win"]].sum()
share = yearly.bacc_win / yearly.strip_total_win              # baccarat + mini-baccarat win / total Strip gaming win

chg = pd.DataFrame({"bacc": m.bacc_win - m.bacc_win.shift(12), "tot": m.strip_total_win - m.strip_total_win.shift(12)})
chg["ok"] = dev & ~covid
chg["base"] = base
chg["pre"] = m.index <= pd.Period("2020-02")
chg = chg.dropna(subset=["bacc", "tot"])


def var_share(d):
    """Share of the variance of the year-on-year dollar change in total Strip win that comes from baccarat."""
    return np.cov(d.bacc, d.tot)[0, 1] / d.tot.var()


main = chg[chg.ok]
d = m[dev & ~covid].dropna(subset=["bacc_handle_yoy", "hold_luck"])        # months with a hold-luck value
avg_hold, avg_handle = d.bacc_hold.mean(), d.bacc_handle.mean()
hold = m[dev & ~covid].bacc_hold.dropna()
pairs = [(hold.iloc[i], hold.iloc[i + 1]) for i in range(len(hold) - 1) if (hold.index[i + 1] - hold.index[i]).n == 1]
facts["bacc"] = {
    "share": r(yearly.bacc_win.sum() / yearly.strip_total_win.sum()),            # pooled 2016-2024
    "share_2019": r(share[2019]), "share_2023": r(share[2023]), "share_2024": r(share[2024]),
    "var_share": r(var_share(main)), "n_var_months": int(len(main)),
    "var_share_no_base_months": r(var_share(main[~main.base])), "n_no_base_months": int((~main.base).sum()),
    "var_share_pre_covid": r(var_share(main[main.pre])), "n_pre_covid_months": int(main.pre.sum()),
    "luck_sd_pp": r(d.hold_luck.std() * 100, 2), "luck_sd_usd_m": r(d.luck_dollars_k.std() / 1e3, 1),
    "handle_growth_sd_pct": r(d.bacc_handle_yoy.std(), 1),
    "handle_growth_sd_usd_m": r(d.bacc_handle_yoy.std() / 100 * avg_handle * avg_hold / 1e3, 1),   # one sd of handle growth, in $M of monthly win at the average hold
    "corr_handle_growth_luck": r(np.corrcoef(d.bacc_handle_yoy, d.hold_luck)[0, 1], 3),
    "hold_ar1": r(np.corrcoef(*zip(*pairs))[0, 1], 3),
    "mean_strip_win_usd_m": r(d.strip_total_win.mean() / 1e3, 1), "mean_bacc_win_usd_m": r(d.bacc_win.mean() / 1e3, 1),
    "n_months_luck": int(len(d)),
}

# ---- 3. the owner's same-month correlations, rebuilt from the raw files (results/tables/findings_reproduction.csv) ----
fr = pd.read_csv(ROOT / "results" / "tables" / "findings_reproduction.csv")
fr = fr[fr.window == "full_available_through_dev_end"]
pick = lambda s, t: float(fr[(fr.signal == s) & (fr.target == t)].our_value.iloc[0])
facts["repro"] = {"r_crowd_slot": r(pick("excess_natl", "slot_handle_yoy")),
                  "r_whale_baccarat": r(pick("longrange_excess_natl", "bacc_handle_yoy")),
                  "n_months": int(fr.n.iloc[0])}

# ---- 4. holding period of the planned Sleeve A trades (results/tables/trades_planned_A.csv) ----
try:
    from src.lib import calendar as nyse
    t = pd.read_csv(ROOT / "results" / "tables" / "trades_planned_A.csv", parse_dates=["entry_session", "exit_session"])
    sessions = [len(nyse.trading_days(a, b)) - 1 for a, b in zip(t.entry_session, t.exit_session)]
    facts["planned_A"] = {"n_trades": int(len(t)), "median_hold_calendar_days": r((t.exit_session - t.entry_session).dt.days.median(), 1),
                          "median_hold_sessions": r(np.median(sessions), 1)}
except Exception as exc:                          # the note then shows a visible pending marker, never a guess
    print("planned_A skipped:", exc)

# ---- 5. the casino-plane variant (results/tables/casino_plane_*.csv, data/casino_plane/) ----
try:
    sc = pd.read_csv(ROOT / "results" / "tables" / "casino_plane_sanity_correlations.csv")
    sc = sc[(sc["sample"] == "primary") & (sc.target == "bacc_handle_yoy") & (sc.lead_months == 0)]
    rr = lambda signal: float(sc[sc.signal == signal].pearson_r.iloc[0])
    lo = pd.read_csv(ROOT / "results" / "tables" / "casino_plane_lowo_metrics.csv")
    lo = lo[lo.window_id == "POOLED"].set_index("model")
    idx = pd.read_csv(ROOT / "data" / "casino_plane" / "casino_jet_index_monthly.csv")
    raw = pd.read_csv(ROOT / "data" / "casino_plane" / "casino_jet_index_detail_monthly.csv")
    both = idx.merge(raw, on="month")
    both = both[both.month <= DEV_END[:7]]
    facts["casino_plane"] = {
        "r_index_bacc": r(rr("casino_jet_index_excess_natl")),                 # learned weights, excess over the national trend
        "r_index_apriori_bacc": r(rr("casino_jet_index_apriori_excess_natl")),  # expert weights, no sample used
        "r_longrange_bacc": r(rr("longrange_excess_natl")),                    # the plain long-range jet signal
        "n_months": int(sc[sc.signal == "longrange_excess_natl"].n.iloc[0]),
        "r_index_raw_count_level": r(np.corrcoef(both.casino_jet_index, both.raw_private_arrivals)[0, 1], 3),
        "brier_skill": r(lo.loc["ens", "brier_skill_vs_const"], 3), "auc": r(lo.loc["ens", "auc_hard"], 3),
        "class_mean_brier_skill": r(lo.loc["class_mean", "brier_skill_vs_const"], 3), "class_mean_auc": r(lo.loc["class_mean", "auc_hard"], 3),
    }
except Exception as exc:
    print("casino_plane skipped:", exc)

# ---- 6. revenue mix from the 10-K segment notes (US dollars in thousands, typed from the filings) ----
# MGM Resorts 10-K FY2019 (accession 0001564590-20-007393) and FY2023 (0000789570-24-000005);
# Wynn Resorts 10-K FY2019 (0001174922-20-000024), FY2021 (0001174922-22-000031) and FY2023 (0001174922-24-000046);
# Red Rock Resorts 10-K FY2019 (0001653653-20-000005) and FY2023 (0001653653-24-000004);
# Boyd Gaming 10-K FY2019 (0001437749-20-003765) and FY2023 (0001437749-24-005525).
seg = {   # name: (segment net revenue, total net revenue)
    "mgm_strip_2019": (5831051, 12899672), "mgm_china_2019": (2905422, 12899672),
    "mgm_strip_2023": (8799146, 16164249), "mgm_china_2023": (3153609, 16164249),
    "wynn_lv_2019": (1633457, 6611099), "wynn_macau_2019": (4613723, 6611099),
    "wynn_lv_2023": (2480606, 6531897), "wynn_macau_2023": (3100378, 6531897),
    "rrr_lv_2019": (1758760, 1856534), "rrr_lv_2023": (1709951, 1724086),
    "byd_locals_2019": (880935, 3326119), "byd_downtown_2019": (257667, 3326119), "byd_regional_2019": (2187517, 3326119),
    "byd_locals_2023": (928118, 3738492), "byd_downtown_2023": (222407, 3738492), "byd_regional_2023": (2041945, 3738492),
    "byd_online_2023": (422211, 3738492),
    "mgm_strip_casino_2023": (2127612, 8799146),      # casino revenue as a share of the Strip segment
    "wynn_lv_casino_2023": (628185, 2480606),
    "wynn_interactive_2021": (59438, 3763664),         # online units in FY2021
    "czr_digital_2021": (337, 9570),
}
mix = {k: r(a / b) for k, (a, b) in seg.items()}
drop23, win_pct22, win_pct23, ebitdar_strip = 6215, 0.240, 0.263, 3190.486        # MGM Strip table games, US$ million, FY2023
mix["mgm_hold_point_usd_m"] = r(0.01 * drop23, 1)                               # one point of table hold = this much win
mix["mgm_hold_swing_usd_m"] = r((win_pct23 - win_pct22) * drop23, 1)            # FY2022 -> FY2023 rise in table-games win %, at FY2023 volume
mix["mgm_hold_swing_share_of_strip_ebitdar"] = r((win_pct23 - win_pct22) * drop23 / ebitdar_strip)
facts["mix"] = mix

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(facts, indent=1), encoding="utf-8")
print("wrote", OUT)
print(json.dumps(facts, indent=1))
```

The second script computes the earnings-release lead (needs internet; the SEC asks every script to name its owner in the User-Agent, so replace the contact text):

```python
# How far ahead of each operator's earnings release are the FAA counts public?
# Needs internet (SEC EDGAR). Run from the project root: python repro_earnings_lead.py
import time
import requests
import pandas as pd

# The SEC asks every script to say who it is. Replace the text below with your own project name and contact.
HEADERS = {"User-Agent": "casino-jets-backtest research contact@example.org"}
CIK = {"MGM": "0000789570", "WYNN": "0001174922", "RRR": "0001653653", "BYD": "0000906553"}

def get_json(url):
    for _ in range(4):                                   # a few retries; the SEC answers 429 if you go too fast
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.ok:
            return r.json()
        time.sleep(3)
    raise RuntimeError("could not fetch " + url)

# 1. every 8-K that carries Item 2.02 ("Results of Operations") = the earnings release
earn = {}
for name, cik in CIK.items():
    top = get_json("https://data.sec.gov/submissions/CIK%s.json" % cik)
    parts = [top["filings"]["recent"]] + [get_json("https://data.sec.gov/submissions/" + f["name"]) for f in top["filings"].get("files", [])]
    dates = []
    for p in parts:
        for form, items, day in zip(p["form"], p["items"], p["filingDate"]):
            if form == "8-K" and "2.02" in items:
                dates.append(pd.Timestamp(day))
    earn[name] = sorted(dates)
    time.sleep(0.5)

# 2. for each quarter 2016Q1..2024Q3: earnings date = first 2.02 filing 10-100 days after the quarter ends
cal = pd.read_csv("data/release_calendar.csv", parse_dates=["opsnet_public", "ngcb_public"]).set_index("data_month")
rows = []
for name, dates in earn.items():
    for year in range(2016, 2025):
        for qtr in range(1, 5):
            q = pd.Period("%dQ%d" % (year, qtr))
            qend = q.end_time.normalize()
            hit = [d for d in dates if qend + pd.Timedelta(days=10) < d <= qend + pd.Timedelta(days=100)]
            if not hit or hit[0] > pd.Timestamp("2024-12-31"):     # development sample only (D20)
                continue
            for k in range(3):                                      # the quarter's first, second, third month
                month = str(q.asfreq("M", "s") + k)
                rows.append(dict(op=name, quarter=str(q), month_in_quarter=k + 1,
                                 days_after_quarter_end=(hit[0] - qend).days,
                                 faa_lead=(hit[0] - cal.loc[month, "opsnet_public"]).days,
                                 ngcb_lead=(hit[0] - cal.loc[month, "ngcb_public"]).days))
r = pd.DataFrame(rows)
print("operator-quarters:", r[["op", "quarter"]].drop_duplicates().shape[0])
print("earnings release, days after quarter end: median", r.days_after_quarter_end.median(),
      "min/max", r.days_after_quarter_end.min(), r.days_after_quarter_end.max())
print(r.groupby("month_in_quarter").faa_lead.describe()[["count", "25%", "50%", "75%", "min", "max"]])
third = r[r.month_in_quarter == 3]
print("NGCB report for the quarter's third month came before the earnings release in",
      round(100 * (third.ngcb_lead > 0).mean()), "% of operator-quarters; median lead", third.ngcb_lead.median())
```


---

## References

[1] Olken, B. A. (2015). "Promises and Perils of Pre-analysis Plans." *Journal of Economic Perspectives*, 29(3), 61-80. DOI: 10.1257/jep.29.3.61. https://www.aeaweb.org/articles?id=10.1257/jep.29.3.61. Accessed 2026-10-03.
<!-- evidence: "A pre-analysis plan pre-specifies in a precise way the analysis to be run before examining the data." -->

[2] Federal Aviation Administration, ASPMHelp. "OPSNET Reports: Definitions of Variables." n.d. https://www.aspm.faa.gov/aspmhelp/index/OPSNET_Reports__Definitions_of_Variables.html. Accessed 2026-10-03.
<!-- central entry faa_opsnet_defs of docs/quant_note/references.json (text copied from there) -->

[3] Federal Aviation Administration, ASPMHelp. "TFMSC Manual." n.d. https://www.aspm.faa.gov/aspmhelp/index/TFMSC_Manual.html. Accessed 2026-10-03.
<!-- central entry faa_tfmsc_manual of docs/quant_note/references.json (text copied from there) -->

[4] Stutz, H. (2023, January 11; updated January 22). "Private jet companies look to expand Las Vegas presence with casino customers." *The Nevada Independent*. https://thenevadaindependent.com/article/private-jet-companies-look-to-expand-las-vegas-presence-with-casino-customers. Accessed 2026-10-03.
<!-- evidence: "Wynn Resorts operates two Gulfstream jets that can seat 19 passengers each."; "MGM Resorts International still has private aircraft in a hangar at Harry Reid International."; "Las Vegas Sands Corp. maintains a massive hangar at Harry Reid airport for the company's fleet of passenger jets"; "The idea of bringing one high roller over on a jumbo jet doesn't make economic sense anymore," (Scott Mayerowitz, The Points Guy) calling the private jet industry "a really creative way for the casino companies to still treat their best gamblers like royalty, but to do it at a much more efficient cost." (dates read from the page metadata: published 2023-01-11, updated 2023-01-22) -->

[5] "Hundreds of private jets landed in Las Vegas for the Super Bowl." *The Boston Globe*, 2024-02-14 (counts from the business flight tracker WINGX). https://www.bostonglobe.com/2024/02/14/science/private-jets-in-las-vegas/. Accessed 2026-10-03.
<!-- evidence: "...was one of 882 private planes that flew into Las Vegas over the weekend, according to the business flight tracker WINGX."; "Nearly 1,000 jets flew into Las Vegas for a Formula 1 race in November, according to WINGX." -->

[6] Epstein, C. (2023, November 21). "Vegas Grand Prix Draws Flocks of Private Aircraft." *Aviation International News* (data from Argus International). https://www.ainonline.com/aviation-news/business-aviation/2023-11-21/vegas-grand-prix-draws-flocks-private-aircraft. Accessed 2026-10-03.
<!-- evidence: "According to Argus International, departure flight activity on that day was two and a half times greater than on the previous Sunday, illustrating the boost the race presented to private aviation." -->

[7] Nevada Gaming Control Board. *Gaming Revenue Report*, "Clark County Las Vegas Strip Area - All Nonrestricted Locations", December 2019, 2020, 2021, 2023 and 2024 editions (twelve-month columns, US$ thousand). https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/gaming-revenue/2023Dec-gri.pdf (same folder: 2019Dec-gri.pdf, 2020Dec-gri.pdf, 2021Dec-gri.pdf, 2024Dec-gri.pdf). Accessed 2026-10-03.
<!-- evidence (twelve-month columns, US$ thousand; read from the reports with pymupdf): 2019: Baccarat 1,033,506, Mini-Baccarat 63,333, Total Gaming 6,587,454 (-0.02%), baccarat at 22 locations, 51 reporting licensees; 2020: Total Gaming 3,733,427 (-43.33%); 2021: Total Gaming 7,076,507 (+89.56%); 2023: Baccarat 1,465,607 (+29.86%), Mini-Baccarat 56,095, Total Gaming 8,902,009 (+7.40%), 25 locations, 62 licensees; 2024: Baccarat 1,363,467, Mini-Baccarat 49,350, Total Gaming 8,812,482 (-0.99%), 25 locations, 61 licensees. -->

[8] Stutz, H. (2025, March 12). "Longtime Nevada gaming regulator hanging up the calculator after 4 decades in industry." *The Nevada Independent*. https://thenevadaindependent.com/article/longtime-nevada-gaming-regulator-hanging-up-the-calculator-after-4-decades-in-industry (syndicated 2025-03-20 at https://www.nnbw.com/news/2025/mar/20/longtime-nevada-gaming-regulator-hanging-up-the-calculator-after-4-decades-in-industry/). Accessed 2026-10-03.
<!-- evidence: "There are a handful of customers that play baccarat to a level that moves the needle in one direction," Lawton said. "You often don't know when they're coming and it's only at a small number of properties."; "Since 2010, he's provided Nevada's monthly and year-end gaming revenue results ... No matter whom he spoke with - Wall Street analysts, journalists, state lawmakers or Nevada's Economic Forum - Lawton said his goal was to provide 'an intelligent analysis'" (publication date 2025-03-12 from the original page metadata). -->

[9] McKee, D. (2025, November 6). "Casino traffic portends October revenue boost, J.P. Morgan analyst says." *CDC Gaming Reports*. https://cdcgaming.com/analyst-casino-traffic-portends-october-revenue-boost/. Accessed 2026-10-03.
<!-- evidence: "Politzer's team crunched five years of foot-traffic data for 17 regional casinos and found that the changes in this sample set to be highly correlated with month-to-month variations in U.S. regional GGR."; "Also out of bounds were luxury-oriented casinos at which high-end spending could skew the results. The reason for this was that large play tended to be highly volatile (as has been the case in Las Vegas with baccarat)." -->

[10] Las Vegas Sands Corp., Exhibit 99.1 to Form 8-K, "Las Vegas Sands Reports First Quarter 2019 Results" (quarter ended 2019-03-31), SEC accession 0001300514-19-000039. https://www.sec.gov/Archives/edgar/data/1300514/000130051419000039/lvs_ex991x03312019.htm. Accessed 2026-10-03.
<!-- evidence: "Hold-normalized adjusted property EBITDA ... is presented to adjust for the impact of certain variances in table games' win percentages, which can vary from period to period."; "... applying a win percentage of 22.0% for Baccarat and 20.0% for non-Baccarat games to the respective table games drops for the quarter if the actual win percentages are outside the expected ranges of 18.0% to 26.0% for Baccarat and 16.0% to 24.0% for non-Baccarat at our Las Vegas properties." -->

[11] MGM Resorts International, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-23, SEC accession 0000789570-24-000005. https://www.sec.gov/Archives/edgar/data/789570/000078957024000005/mgm-20231231.htm. Accessed 2026-10-03.
<!-- evidence: net revenues by segment (US$ thousand): Las Vegas Strip Resorts 8,799,146 (casino 2,127,612), Regional Operations 3,670,309, MGM China 3,153,609, corporate and other 541,185, total 16,164,249; Strip Resorts Adjusted Property EBITDAR 3,190,486; Strip table games drop $6,215 / $5,804 / $3,597 million, win $1,636 / $1,391 / $885 million, win % 26.3 / 24.0 / 24.6 for 2023 / 2022 / 2021; "our unconsolidated 50% owned venture, BetMGM, LLC"; "global online gaming operations through our consolidated subsidiary LV Lion Holding Limited (LeoVegas)". -->

[12] MGM Resorts International, Form 10-K for the fiscal year ended 2019-12-31, filed 2020-02-27, SEC accession 0001564590-20-007393. https://www.sec.gov/Archives/edgar/data/789570/000156459020007393/mgm-10k_20191231.htm. Accessed 2026-10-03.
<!-- evidence: net revenues by segment (US$ thousand): Las Vegas Strip Resorts 5,831,051, Regional Operations 3,549,784, MGM China 2,905,422, corporate and other 613,415, total 12,899,672. -->

[13] Wynn Resorts, Limited, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-23, SEC accession 0001174922-24-000046. https://www.sec.gov/Archives/edgar/data/1174922/000117492224000046/wynn-20231231.htm. Accessed 2026-10-03.
<!-- evidence: operating revenues (US$ thousand): Total Macau Operations 3,100,378, Las Vegas Operations 2,480,606 (casino 628,185), Encore Boston Harbor 865,786, Wynn Interactive 85,127, total 6,531,897. -->

[14] Wynn Resorts, Limited, Form 10-K for the fiscal year ended 2019-12-31, filed 2020-02-28, SEC accession 0001174922-20-000024. https://www.sec.gov/Archives/edgar/data/1174922/000117492220000024/wynn-20191231.htm. Accessed 2026-10-03.
<!-- evidence: operating revenues (US$ thousand): Total Macau Operations 4,613,723, Las Vegas Operations 1,633,457, Encore Boston Harbor 363,919, total 6,611,099. -->

[15] Red Rock Resorts, Inc., Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-21, SEC accession 0001653653-24-000004. https://www.sec.gov/Archives/edgar/data/1653653/000165365324000004/rrr-20231231.htm. Accessed 2026-10-03.
<!-- evidence: "Our primary operating strategy emphasizes attracting and retaining customers, primarily Las Vegas residents and, to a lesser extent, out-of-town visitors."; "As our customers are primarily Las Vegas residents, our hold percentages are generally consistent from period to period."; net revenues (US$ thousand): Las Vegas operations 1,709,951, total 1,724,086; "internet gaming has commenced in Nevada, New Jersey, Delaware, Pennsylvania, Michigan and West Virginia ... could result in additional competition for our Las Vegas operations". -->

[16] Red Rock Resorts, Inc., Form 10-K for the fiscal year ended 2019-12-31, filed 2020-02-21, SEC accession 0001653653-20-000005. https://www.sec.gov/Archives/edgar/data/1653653/000165365320000005/rrr12-31x2019x10xk.htm. Accessed 2026-10-03.
<!-- evidence: net revenues (US$ thousand): Las Vegas operations 1,758,760, Native American management 91,074, corporate and other 6,700, total 1,856,534. -->

[17] Boyd Gaming Corporation, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-26, SEC accession 0001437749-24-005525. https://www.sec.gov/Archives/edgar/data/906553/000143774924005525/bgc20231231_10k.htm. Accessed 2026-10-03.
<!-- evidence: total revenues by segment (US$ thousand): Las Vegas Locals 928,118, Downtown Las Vegas 222,407, Midwest & South 2,041,945, Online 422,211, Managed & Other 123,811, total 3,738,492; "our Las Vegas Locals properties are well-positioned to capitalize on the attractive Las Vegas locals market". -->

[18] Boyd Gaming Corporation, Form 10-K for the fiscal year ended 2019-12-31, filed 2020-02-27, SEC accession 0001437749-20-003765. https://www.sec.gov/Archives/edgar/data/906553/000143774920003765/bgc20190819_10k.htm. Accessed 2026-10-03.
<!-- evidence: total revenues (US$ thousand): Las Vegas Locals 880,935, Downtown Las Vegas 257,667, Midwest & South 2,187,517, total 3,326,119. -->

[19] Las Vegas Sands Corp., Exhibit 99.1 to Form 8-K, "Sands Completes Sale of The Venetian Resort in Las Vegas," 2022-02-23, SEC accession 0001300514-22-000023. https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm. Accessed 2026-10-03.
<!-- evidence: "Las Vegas Sands Corp. (NYSE: LVS) today announced it has completed the approximately $6.25 billion sale of The Venetian Resort (The Venetian, Palazzo and Venetian Expo) to affiliates of Apollo Global Management, Inc. and VICI Properties Inc." -->

[20] Federal Aviation Administration, ASPMHelp. "Operations Network (OPSNET)." n.d. https://www.aspm.faa.gov/aspmhelp/index/Operations_Network_%28OPSNET%29.html. Accessed 2026-10-03.
<!-- evidence: "To access next day OPSNET data, users require a login. Without a login, users can access finalized OPSNET Operations and Delay data for each month on the 20th of the next month; i.e., June data are available on July 20." -->

[21] Federal Aviation Administration, ASPMHelp. "TFMSC." n.d. https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html. Accessed 2026-10-03.
<!-- central entry faa_tfmsc_help of docs/quant_note/references.json (text copied from there) -->

[22] U.S. Securities and Exchange Commission. *EDGAR submissions API*, Form 8-K filings with Item 2.02 of MGM Resorts International (CIK 789570), Wynn Resorts (1174922), Red Rock Resorts (1653653) and Boyd Gaming (906553), quarters 2016Q1 to 2024Q3. Example: https://data.sec.gov/submissions/CIK0000789570.json. Accessed 2026-10-03.
<!-- evidence: the "recent" and older "files" pages of each company's submissions record list form, filing date and items; the earnings release of a quarter is the first 8-K with item 2.02 filed 10 to 100 days after the quarter ends (script in Part C). -->

[23] Grossman, S. J., & Stiglitz, J. E. (1980). "On the Impossibility of Informationally Efficient Markets." *American Economic Review*, 70(3), 393-408. https://ideas.repec.org/a/aea/aecrev/v70y1980i3p393-408.html. Accessed 2026-10-03.
<!-- evidence: bibliographic data checked on the IDEAS record (no abstract there); the abstract was read through the OpenAlex record: if prices fully reflected all available information, those who spend resources to obtain it would earn no private return, so a perfectly informationally efficient market cannot exist in equilibrium. This is a paraphrase, not a quotation. -->

[24] Froot, K., Kang, N., Ozik, G., & Sadka, R. (2017). "What do measures of real-time corporate sales say about earnings surprises and post-announcement returns?" *Journal of Financial Economics*, 125(1), 143-162. DOI: 10.1016/j.jfineco.2017.04.008. https://econpapers.repec.org/article/eeejfinec/v_3a125_3ay_3a2017_3ai_3a1_3ap_3a143-162.htm. Accessed 2026-10-03.
<!-- evidence: "We develop real-time proxies of retail corporate sales from multiple sources, including ~50 million mobile devices. ... Our within-quarter measure is powerful in explaining quarterly sales growth, revenue surprises, and earnings surprises, generating average excess announcement returns of 3.4%." -->

[25] Shleifer, A., & Vishny, R. W. (1997). "The Limits of Arbitrage." *The Journal of Finance*, 52(1), 35-55. DOI: 10.1111/j.1540-6261.1997.tb03807.x. https://ideas.repec.org/a/bla/jfinan/v52y1997i1p35-55.html. Accessed 2026-10-03.
<!-- evidence: "Textbook arbitrage in financial markets requires no capital and entails no risk. In reality, almost all arbitrage requires capital and is typically risky. Moreover, professional arbitrage is conducted by a relatively small number of highly specialized investors using other people's capital." -->

[26] Yermack, D. (2014). "Tailspotting: Identifying and profiting from CEO vacation trips." *Journal of Financial Economics*, 113(2), 252-269. DOI: 10.1016/j.jfineco.2014.04.008. https://econpapers.repec.org/RePEc:eee:jfinec:v:113:y:2014:i:2:p:252-269. Accessed 2026-10-03.
<!-- evidence: "I identify CEO absences by merging records of corporate jet flights and CEOs' property ownership near leisure destinations. CEOs travel to their vacation homes just after companies report favorable news, and CEOs return to headquarters right before subsequent news releases." -->

[27] Bushee, B. J., Gerakos, J., & Lee, L. F. (2018). "Corporate jets and private meetings with investors." *Journal of Accounting and Economics*, 65(2-3), 358-379. DOI: 10.1016/j.jacceco.2018.01.005. https://econpapers.repec.org/RePEc:eee:jaecon:v:65:y:2018:i:2:p:358-379. Accessed 2026-10-03.
<!-- evidence: "We use corporate jet flight patterns to identify private meetings with investors that are ex ante unobservable to non-participants." The study analyses approximately 400,000 flights ("roadshows"). -->

[28] Strohmeier, M., Smith, M., Lenders, V., & Martinovic, I. (2018). "The Real First Class? Inferring Confidential Corporate Mergers and Government Relations from Air Traffic Communication." *2018 IEEE European Symposium on Security and Privacy (EuroS&P)*. DOI: 10.1109/EuroSP.2018.00016. https://lenders.ch/publications/conferences/eurosp18.pdf. Accessed 2026-10-03.
<!-- evidence: "We identify seven M&A cases, in all of which the buyer has used corporate aircraft to visit the target prior to the official announcement, on average 61 days before."; "The OpenSky Network provides the data for our experimental studies". -->

[29] Nevada Gaming Commission and Nevada Gaming Control Board. *Regulation 5A, Operation of Interactive Gaming* (Rev. 02/26), section 5A.140 "Acceptance of Wagers". https://www.gaming.nv.gov/contentassets/d6342a488e944e6aa02337fa9d3c94e5/regulation-5a-as-of-02-26.pdf. Accessed 2026-10-03.
<!-- evidence: "5A.140 Acceptance of Wagers. 1. Operators shall not accept or facilitate a wager: (a) On any game other than the game of poker and its derivatives as approved by the Chair and published on the Board's website". -->

[30] New Jersey Division of Gaming Enforcement. "DGE Announces December 2020 Total Gaming Revenue Results" (press release of 2021-01-13). https://www.nj.gov/oag/ge/docs/Financials/PressRel2020/December2020.pdf. Accessed 2026-10-03.
<!-- evidence (December year-to-date table, US$): Casino Win 1,512,522,083 (2020) against 2,686,540,452 (2019), change (1,174,018,369), (43.7)%; Internet Gaming Win 970,337,571 against 482,695,308, change 487,642,263, +101.0%. -->

[31] Caesars Entertainment, Inc., Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-24, SEC accession 0001590895-22-000061. https://www.sec.gov/Archives/edgar/data/1590895/000159089522000061/czr-20211231.htm. Accessed 2026-10-03.
<!-- evidence: net revenues, 2021 (US$ million): Caesars Digital 337, total 9,570; Adjusted EBITDA: Caesars Digital (476). -->

[32] Wynn Resorts, Limited, Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-28, SEC accession 0001174922-22-000031. https://www.sec.gov/Archives/edgar/data/1174922/000117492222000031/wynn-20211231.htm. Accessed 2026-10-03.
<!-- evidence: operating revenues (US$ thousand), 2021: Wynn Interactive 59,438, total 3,763,664. -->

[33] Nevada Gaming Control Board (NGCB), *Notice to Licensees #2020-19, "Temporary Suspension of Licensee Operations"*, 2020-03-17. https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf. Accessed 2026-10-03.
<!-- central entry ngcb_notice_2020_19 of docs/quant_note/references.json (text copied from there) -->

[34] Stutz, H. (2020, May 27). "Governor: Nevada casinos can welcome back visitors on June 4." *CDC Gaming Reports*. https://cdcgaming.com/governor-nevada-casinos-can-welcome-back-visitors-on-june-4/. Accessed 2026-10-03.
<!-- evidence: Governor Steve Sisolak "gave the nation's largest casino industry the official green light to reopen the Las Vegas Strip and other statewide gaming operations on June 4 after being closed for more than two months". -->

[35] Federal Aviation Administration, Air Traffic Organization (2026). *OPSNET (Operations Network), Airport Operations Standard Report*. https://aspm.faa.gov/opsnet/sys/. Facility-level and national daily reports downloaded 2026-10-02. Accessed 2026-10-03.
<!-- central entry faa_opsnet of docs/quant_note/references.json (text copied from there) -->

[36] Federal Aviation Administration, Air Traffic Organization (2026). *TFMSC (Traffic Flow Management System Counts), Airport report*. https://www.aspm.faa.gov/tfms/sys/Airport.asp. LAS/HND/VGT daily, 2015-01-01 to 2026-08-31, downloaded 2026-10-02. Accessed 2026-10-03.
<!-- central entry faa_tfmsc of docs/quant_note/references.json (text copied from there) -->

[37] Nevada Gaming Control Board (2026). *Gaming Revenue Information (GRI): monthly reports, Clark County Las Vegas Strip area, all nonrestricted locations*. https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/. Accessed 2026-10-03.
<!-- central entry ngcb_gri of docs/quant_note/references.json (text copied from there) -->

[38] Aroussi, R. (2026). *yfinance: download market data from Yahoo! Finance* (Python package, unofficial client). https://github.com/ranaroussi/yfinance. Accessed 2026-10-03.
<!-- central entry yfinance of docs/quant_note/references.json (text copied from there) -->

[39] Databento, Inc. (2026). *XNAS.ITCH dataset: Nasdaq TotalView-ITCH, live and historical Nasdaq data API*. https://databento.com/datasets/XNAS.ITCH. Accessed 2026-10-03.
<!-- central entry databento_xnas of docs/quant_note/references.json (text copied from there) -->

[40] Transportation Security Administration (2026). *TSA checkpoint travel numbers* (archive pages for 2019 to 2021 and current page). https://www.tsa.gov/travel/passenger-volumes. Accessed 2026-10-03.
<!-- central entry tsa_archive of docs/quant_note/references.json (text copied from there) -->

[41] Schäfer, M., Strohmeier, M., Lenders, V., Martinovic, I., & Wilhelm, M. (2014). "Bringing Up OpenSky: A Large-scale ADS-B Sensor Network for Research." *ACM/IEEE IPSN 2014*. OpenSky Network, https://opensky-network.org/. Accessed 2026-10-03.
<!-- central entry opensky2014 of docs/quant_note/references.json (text copied from there) -->

[42] adsb.lol (2026). *globe_history_2023 and globe_history_2024 open archives* (Open Database License v1.0). https://github.com/adsblol/globe_history_2023. Accessed 2026-10-03.
<!-- central entry adsblol of docs/quant_note/references.json (text copied from there) -->

[43] Federal Aviation Administration, Civil Aviation Registry, "Releasable Aircraft Database" (MASTER and ACFTREF files; a current snapshot, not a historical registry). https://registry.faa.gov/database/ReleasableAircraft.zip. Accessed 2026-10-03.
<!-- evidence: reused from docs/THESIS.md reference [51]. -->

[44] Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). "Snorkel: Rapid Training Data Creation with Weak Supervision." *Proceedings of the VLDB Endowment*, 11(3), 269-282. DOI: 10.14778/3157794.3157797. Accessed 2026-10-03.
<!-- evidence: bibliographic data checked in Crossref (title "Snorkel", Proceedings of the VLDB Endowment 11(3), 269-282, 2017). -->

[45] Dawid, A. P., & Skene, A. M. (1979). "Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm." *Journal of the Royal Statistical Society, Series C (Applied Statistics)*, 28(1), 20-28. DOI: 10.2307/2346806. Accessed 2026-10-03.
<!-- evidence: bibliographic data checked in Crossref. -->

[46] Little, J. D. C. (1961). "A Proof for the Queuing Formula: L = λW." *Operations Research*, 9(3), 383-387. DOI: 10.1287/opre.9.3.383. https://doi.org/10.1287/opre.9.3.383. Accessed 2026-10-03.
<!-- evidence: bibliographic data checked in Crossref (title, journal, volume 9, issue 3, pages 383-387, year 1961). -->

[47] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management*, 40(5), 94–107. DOI: 10.3905/jpm.2014.40.5.094. Author-hosted copy (version of 31 July 2014): https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf. Accessed 2026-10-03.
<!-- central entry bailey2014 of docs/quant_note/references.json (text copied from there) -->
