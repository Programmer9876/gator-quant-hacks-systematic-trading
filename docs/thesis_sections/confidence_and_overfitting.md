<!-- THESIS MERGE: REPLACES section 7.4 "Overfitting controls" of docs/THESIS.md (the paragraph that starts "Mandatory for every trained model" and the {{RESULT: trained-model walk-forward ...}} placeholder under it) and ADDS a new section 7.5 "Confidence pack" directly after it. Written 2026-10-03. -->
<!--
MERGE NOTES FOR THE FINAL THESIS JOB (invisible in the rendered page)
1. Heading levels match docs/THESIS.md ("### 7.4", "### 7.5"). Citation markers 1 to 17 are local to this file and are defined under "Local references". Map to existing docs/THESIS.md ids: local 3 = THESIS 32 (Bailey and Lopez de Prado 2014); local 5 = THESIS 33 (PBO); local 7 = THESIS 29 (Benjamini-Hochberg); local 9 = THESIS 31 (Kunsch); local 10 = THESIS 24 (Newey-West). Local 1, 2, 4, 6, 8, 11 to 17 are new and are NOT yet in docs/SOURCES.md or the THESIS.md list (local 11, Lipsitch et al., is also cited in the docstring of src/conf_c2_placebo.py). docs/thesis_sections/literature_review.md independently cites Harvey-Liu-Zhu, Benjamini-Hochberg, Bailey-Lopez de Prado, PBO, Campbell-Thompson, Clark-West and Lo: use one entry each after the merge.
2. THESIS.md section 6 and 8.4 quote the earlier CPU sweep run (31,782 eligible cells, 1,105 survivors, 146 straddles_holdout). This file uses the later GPU run in results/checkpoint_sweep.md (31,758; 1,103; 170). THESIS.md section 7.3 still says the GPU path was only planned for the real sweep; the full 100,000-permutation GPU sweep has since run (results/checkpoint_sweep.md). Reconcile both.
3. THESIS.md section 8.5 says "see 7.4's placeholder": point it at the [PENDING] items in 7.4.2 to 7.4.4 and at the scorecard in 7.5.5.
4. Every [PENDING: ...] marker needs the real Steps 2-4, model v1, C2-C4 or bot results; none is estimated here. The list of markers is at the end of this file.
5. File paths are written as plain text, not links, so they survive the move from docs/thesis_sections/ into docs/THESIS.md.
-->

*Draft sections for `docs/THESIS.md`: 7.4 (rewritten) and 7.5 (new). Citation markers in this file are local (`[1]` to `[17]`) and are defined under "Local references" at the end; the merge renumbers them. A project number carries the file it comes from in parentheses at its first use in each subsection. Text of the form `[PENDING: ...]` marks a result that needs the final Steps 2 to 4, model v1, the remaining confidence checks or the paper-trading bot, which were still running when this was written. No such number is estimated here. A look-ahead audit and a final retrain are also pending (notes/RESUME.md), so any number below that depends on code or data the audit touches may change; the fingerprints at the end of this file record the versions that were read. Everything below uses development data only (all windows end on or before 2024-12-31; docs/DECISIONS.md D20).*

### 7.4 Overfitting controls

With about 80 usable monthly observations (HANDOFF.md, "Findings so far"), a few dozen trades per sleeve (results/conf_c5_power.md) and a long list of things tried, some pattern will look good by luck alone. This project does not rely on one safeguard against that. It stacks eight, each aimed at a different way of fooling ourselves, and each leaves its output in a named file so that a reader can check it. The problem is not special to small projects. Harvey, Liu and Zhu argue that, given how many factors the literature has already tried, a newly proposed factor should clear a t-ratio of 3.0 rather than the conventional 2.0 [1]. The lesson applied here is to raise the bar for any number according to how many other numbers could have been reported instead.

| # | Guard | What it protects against | Where the output lives |
|---|---|---|---|
| 1 | Pre-registration | Choosing the test after seeing the answer | notes/ANALYSIS_PLAN.md; docs/DECISIONS.md (D1 to D43) |
| 2 | Every trial logged, plus the Deflated Sharpe Ratio (DSR) | Reporting the best of many tries | results/runs.csv; src/lib/overfit.py; results/tables/model_v0_overfit.csv |
| 3 | Probability of Backtest Overfitting (PBO) | Choosing the model that looked best in-sample | results/checkpoint_model_v0.md; results/tables/model_v0_overfit.csv |
| 4 | Purged, embargoed walk-forward training, and a look-ahead audit | Training on information that overlaps the test date, or using a number before it was public | notes/ML_SPEC.md section 2; results/checkpoint_model_v0.md; results/lookahead_audit/REPORT.md [PENDING: audit report] |
| 5 | Sweep guards: false-discovery control, permutation test, split-half check, block bootstrap, "data-mined" label | Thousands of correlations, a few of which are flukes | results/checkpoint_sweep.md; results/tables/corr_sweep.csv |
| 6 | Placebos | A pipeline that finds an "edge" in noise | results/conf_c1_nowcast.md; results/checkpoint_step1.md; C2 [PENDING: C2 placebo results] |
| 7 | Power analysis | Reading "not significant" as "no edge", and trusting a lucky "significant" | results/conf_c5_power.md |
| 8 | Untouched holdout | Having tuned everything above to the development months | docs/DECISIONS.md D37; src/config.py; src/lib/engine.py |

Plain-words key. *Out-of-sample* means data the model was not fitted on. The *Sharpe ratio* is average return per unit of volatility, annualized. A *placebo* is a test run on fake inputs for which the true answer is known to be zero. A *trial* is any variant of a strategy or model whose performance was computed.

Status. Run so far: the sweep guards (7.4.5), the Step 1 and C1 placebos (7.4.6, 7.5.2), the power analysis (7.5.3) and the preliminary model v0 (7.4.2, 7.4.3). Waiting on the final Steps 2 to 4, model v1, checks C2 to C4 and the look-ahead audit: the DSR of the sleeves, the PBO of model v1, the placebos for the trading rules, and the holdout.

#### 7.4.1 Pre-registration: fix the question before seeing the answer

The primary specification (the three HANDOFF sleeves A, B_live and C20, an MGM+WYNN basket hedged with RRR+BYD, and the timing, cost and metric rules) and the analysis plan were written into notes/ANALYSIS_PLAN.md on 2026-10-03, before any sleeve or model profit and loss had been computed. The plan is a dated log: each addition carries its own time stamp, and the few later corrections are marked as corrections. Every later judgment call is a numbered entry in docs/DECISIONS.md with its reason and a way to test its sensitivity. Defining the research question and the analysis plan before observing the outcomes is called preregistration, and its purpose is to keep predictions apart from after-the-fact explanations [2].

Three limits are stated here so that pre-registration is not given more credit than it has earned.

1. **The sleeves are not independent of the development data.** The owner had already seen five same-month correlations in these same 80 months when the sleeves were written (HANDOFF.md, "Findings so far", reproduced in section 2.1.3). Pre-registration fixed the backtest, not the hypothesis. This is the main reason for the holdout (7.4.7).
2. **Some additions came after results of some kind had been seen, and are labelled as such.** The COVID base-month variant (D21) followed an audit finding. The COVID-window variant (D32) followed the owner's question about March 2020 in a preliminary proxy-target run: a Sleeve A trade entered on 2020-03-23 earned about 13.5% of notional, and the preliminary Sharpe ratio fell from 0.82 to 0.73 without it (docs/DECISIONS.md D32). The regime rule (D38), the online-gambling offset (D39) and the owner's two regime approaches for the retrain (D43: "trade = 0 until COVID is done", and a model fed online and other casino-traffic features) were written before any real Step 2 to 4 result existed (notes/ANALYSIS_PLAN.md, "REGIME + ONLINE-OFFSET PRE-REGISTRATION" and its 12:55 addendum) but after that preliminary run. None of them changes the primary specification. Each is a variant, shown side by side, and each counts as a trial in 7.4.2.
3. **One decision rule was changed after review.** The pass mark for the nowcast check C1 was replaced because it was miscalibrated (7.5.2). The original numbers are still reported unchanged.

#### 7.4.2 Every trial is logged, and the Deflated Sharpe Ratio

Every variant of every sleeve, check and model is appended as one row to results/runs.csv by src/lib/runlog.py. Rows are never edited or deleted, so the file records everything tried, not only what worked. Bailey and López de Prado argue that the most important piece of information missing from virtually all published backtests is the number of trials attempted [3]; this log exists to supply it. At the time of writing the file holds 827 rows: event-study rows 635 (53 distinct regressions, logged again on each re-run), confidence checks 144 (nowcast 135, power 9), model v0 22, step 0 follow-ups 16, correlation sweep 7, data checks 3 (file last modified 2026-10-03 10:08 EDT). Re-runs add duplicate rows, which is why the counting rule below keeps only the last row of each variant. Only 18 of those rows, all from model v0, carry a strategy Sharpe ratio, because Steps 2 to 4 have not yet been run on real data. [PENDING: the final count N of Sharpe-bearing trials, and the spread of their Sharpe ratios, once Steps 2 to 4, the COVID, regime and online-offset variants, and model v1 (including the F5 regime-feature models of D43) are logged in the final retrain.]

The reason to count is that the best of N tries looks better than it is, and a Sharpe ratio measured on a short history is noisy. The Deflated Sharpe Ratio (DSR) asks whether the selected strategy's Sharpe ratio still beats what the best of N skill-less tries would show by luck, and it also allows for skewed and fat-tailed returns [3]. The bar rises with N and with how widely the tries' Sharpe ratios are spread. The DSR is a probability. This project reads a value well below 0.95 as "do not trust this Sharpe ratio" (results/checkpoint_model_v0.md).

How trials are counted (src/lib/overfit.py):

- A variant counts once, using its last logged Sharpe ratio. A re-run after a bug fix is not a new try.
- A row with no Sharpe ratio (a data check, an event-study regression, a nowcast specification) is not a strategy and is not counted in N. Those are handled by the guards in 7.4.5 and 7.5.
- The logged Sharpe ratios are annualized, so they must be converted back to the observation frequency before the DSR formula is applied, and a pool that mixes daily-frequency sleeves with monthly-frequency models has to be counted per frequency. Model v0 did not handle this cleanly. The repair is part of model v1 (notes/RESUME.md, "FINAL WAVE").
- The formula wants the number of independent trials. Variants of one sleeve are close relatives, so counting every logged variant as a separate try overstates N and makes the DSR conservative, which is the safe direction for the error. The paper describes a way to estimate the effective number of independent trials from the average correlation between trials [3]; this project does not apply it.

A formal data-snooping test such as White's Reality Check [4], which asks whether the best rule found in a specification search beats a benchmark by more than chance, is not run in this project. The DSR and the PBO below, together with the placebo tests, answer related questions on a sample this small, and we say so rather than imply otherwise.

**Preliminary result (model v0, proxy target).** 18 trials were run (two simple rules and 16 trained models). Their DSR values lie between 0.004 and 0.327 (results/tables/model_v0_overfit.csv). The best is the logistic model logit_F1 at 0.327, far from the 0.95 mark. [PENDING: DSR of the three primary sleeves and of model v1 at the final N.]

#### 7.4.3 Probability of Backtest Overfitting (PBO)

The DSR asks how lucky the best try could have been. The PBO asks the selection question directly [5]. Combinatorially Symmetric Cross-Validation (CSCV) cuts the history into 16 time blocks. For each of the 12,870 ways of calling eight blocks "in-sample" and the other eight "out-of-sample", it picks the variant with the best in-sample Sharpe ratio and records where that variant ranks among all variants out-of-sample. The PBO is the share of splits in which the in-sample winner lands at or below the out-of-sample median. If ranks were pure chance, the share would be about one half, and the authors suggest, as a customary rule, rejecting models whose estimated PBO is above 0.05 [5]. The same CSCV code runs in Python and in C++ and the two agree on the PBO value (sections 7.2 and 7.3).

**Preliminary result (model v0, proxy target).** The PBO is 0.697 (results/tables/model_v0_overfit.csv; results/checkpoint_model_v0.md). In about 70% of the splits, the variant that looked best on one half of the history ranked at or below the median on the other half. The table shows what the 18 trials looked like.

| Trial | What it is | Sharpe, 2022-09 on | Sharpe, full window | DSR | 90% block-bootstrap interval of the Sharpe ratio |
|---|---|---:|---:|---:|---|
| logit_F1 | logistic model, 3 features | 0.133 | 0.133 | 0.327 | −0.60 to 0.70 |
| logit_F2 | logistic model, 7 features | 0.059 | 0.059 | 0.261 | −0.71 to 0.55 |
| B1 | simple rule: the Sleeve A signal | 0.038 | 0.823 | 0.249 | −0.59 to 0.53 |
| B2 | simple rule: average of the 3 aviation z-scores | 0.006 | 1.136 | 0.224 | −0.67 to 0.58 |
| 14 other models | ridge, elastic net, boosted trees, other logistic | −0.543 to −0.0002 | same | 0.004 to 0.219 | not shown |

(results/tables/model_v0_trials.csv; results/tables/model_v0_overfit.csv. Gross, proxy target, annualized. The 2022-09 column is computed on the zero-padded 75-row series described under "Known defects of v0" below. The interval uses 6-month blocks and 2,000 resamples.)

The comparison of the two simple rules with the 16 trained models reads differently depending on the window.

- **Full development window.** Both simple rules out-score every trained model: 0.82 for B1 and 1.14 for B2, against 0.13 for the best model. This comparison favours the rules, because a model needs 36 training months plus a 12-month warm-up before it can hold a position, so no model trades before 2022-09.
- **The 27 months in which every trial has a position (2022-09 to 2024-11; results/tables/model_v0_predictions.csv).** The rules fall to 0.04 and 0.01. They are ahead of 14 of the 16 models, which score at or below zero, and behind the two best logistic models. The rules' mean monthly gross proxy return (results/tables/model_v0_trials.csv) is 0.04% (B1) and 0.004% (B2) on this window against 1.17% and 1.26% over the full window, both averaged over the same 75 rows, which hints that most of their preliminary edge came before 2022-09. That is a hint, not a finding.

Neither reading shows a trained model clearly beating the simple rules, none of the 18 has a DSR above 0.33, and even the best trial's Sharpe interval runs from below zero to well above it. The preliminary reading is that about 80 months give no reason to prefer the trained models over the simple rules.

**Known defects of v0** (found by the project's own review, notes/PROGRESS.md, entry of 06:15; being repaired in model v1):

- The target is a gross proxy for the Sleeve A return, not the engine-costed net return.
- Each trial's headline statistics are computed on a 75-row series of which 48 rows are forced zeros, because only 27 months carry a position for every trial (results/tables/model_v0_predictions.csv). The PBO matrix has the same padding, so 0.697 is a rough figure and should not be over-read.
- The windows used for the rank correlation between predictions and outcomes were mixed between rules and models.
- The embargo was zero days, where the plan calls for one month. The purge rule itself held and no leak was found (7.4.4).
- The trial count and annualization frequency of the DSR, and the call into src/lib/overfit.py, needed correction (7.4.2).
- The COVID base-month and COVID-window variants (D21, D32) were not yet run for the model.

[PENDING: model v1 on engine-costed Sleeve A net targets: effective sample size, Sharpe ratio, DSR and PBO of the model family against the simple rules, with the one-month embargo and the COVID variants.]

#### 7.4.4 Purged and embargoed walk-forward training

A model must not be trained on information that overlaps the date it is asked to predict. The rule (notes/ML_SPEC.md section 2) is: at each decision date, fit only on rows whose outcome window closed strictly before that date, and, with an embargo, at least a set number of days before it. This is the simplest forward-walking form of two remedies that López de Prado's chapter on cross-validation in finance calls purging the training set and embargo [6].

Everything learned from data is learned from the training rows only: means, standard deviations, imputation and any feature selection. Settings are either fixed in advance or chosen by an inner time-ordered cross-validation inside the training window, with its own purge. The first prediction needs at least 36 training rows. The models are small on purpose: ridge regression, elastic net, logistic regression on the sign of the return, and a depth-2 boosted-tree model. The feature sets are nested and were fixed in the plan: F0 has one feature, F1 three, F2 seven and F3 thirteen (results/checkpoint_model_v0.md). The signals themselves follow the same principle: each z-score uses only months strictly before the month being scored (section 3.4).

Checks in v0: every trial's training-row count matched an independent recomputation of the purge rule, and no feature was found whose public date was later than its row's decision date (results/checkpoint_model_v0.md). v0 ran with an embargo of zero days, whereas notes/ANALYSIS_PLAN.md calls for one month. [PENDING: model v1 purge and embargo verification output, with the planned one-month embargo.]

A second, wider check is under way: a look-ahead audit of every process by independent reviewers, which only reports. Its confirmed fixes are applied in a final retrain, after which Steps 2 to 4, the confidence checks and model v1 are re-run (notes/RESUME.md, "FINAL RETRAIN"). [PENDING: the audit report (results/lookahead_audit/REPORT.md) and what it changed.]

#### 7.4.5 Guards inside the correlation sweep

The sweep (section 6) tests many (signal, target, lag) combinations, so it is the place where flukes are most likely. Its guards, with the funnel they produce (results/checkpoint_sweep.md):

| Stage | Cells |
|---|---:|
| (signal, target, lag) cells tested: 215 signals, 18 targets, 9 lags | 34,830 |
| with at least 12 usable months and a computable correlation | 31,758 |
| nominally significant at p < 0.05 by the t-test (about 1,588 expected by chance alone) | 4,995 |
| the same by the permutation test | 4,998 |
| Benjamini–Hochberg q < 0.10 (t-test p-values) | 2,333 |
| and also the same sign in both halves (2016–2019, 2022–2024; non-COVID months) | 1,103 |
| of those, 90% block-bootstrap interval excludes zero | 917 |
| of those 1,103, on a target that could actually be traded | 9 |

These counts come from the run of 2026-10-03 (10:01 to 10:08 EDT). An independent reviewer recomputed every correlation, p-value and q-value from that run's inputs and found them correct (results/review_gpu_sweep.md, verdict: pass with notes). One note matters here: twelve casino-jet-index columns were added to the data folder after the run read its inputs, so the sweep will be run once more and every count above will shift. Which of those columns may enter is undecided. Six of them use weights learned from sample weeks that include later months, so they are look-ahead by construction, and the reviewer recommends sweeping only the six a-priori-weight columns inside the false-discovery family. The same flag applies to the casino-jet-index feature set of model v1. [PENDING: the refreshed sweep funnel after the re-run, and the decision on the learned-weight columns.]

- **False-discovery control.** Benjamini–Hochberg q-values are computed once over the whole sweep, not per category or target, so the control reflects how many tests were run [7]. A q of 0.10 means that, if the tests were independent, no more than about one in ten of the cells declared significant at that level would be expected to be a false discovery; the method is proven for independent tests [7]. These tests are not independent: the series are monthly year-over-year changes built from overlapping 12-month windows, so the q-values are too optimistic (results/checkpoint_sweep.md).
- **Permutation test.** For every cell the target's months are shuffled 100,000 times and the correlation recomputed. The p-value is the count of shuffles at least as extreme, plus one, over the number of shuffles plus one, so it is never exactly zero [8]. It agrees almost perfectly with the t-test p-value (rank correlation 0.9997). That is the point: a free shuffle drops the t-test's normality assumption but not its independence assumption, so it confirms the arithmetic and does not repair the autocorrelation. The permutation p-values are corroboration; the t-test q-values stay primary.
- **Split-half stability.** A cell must have the same sign in 2016–2019 and in 2022–2024.
- **Block bootstrap.** A 90% interval from a moving-block bootstrap with 6-month blocks, which keeps serial correlation intact [9], excludes zero for 917 of the 1,103 survivors (83%). The other 186 are the ones to distrust most.
- **Labelling.** Every row is marked `data_mined=True`. By the sweep's own rule, nothing in it becomes a trading signal until it has also survived the split-half check, the DSR and PBO haircut at the model stage, and ideally an a-priori economic reason (results/checkpoint_sweep.md). Only 9 of the 1,103 survivors are on a target that could be traded (section 6).
- **Overlap in the trade statistics.** Where a t-statistic is reported for trades or forecasts it comes with a Newey–West correction for overlapping holding periods [10] (src/lib/metrics.py; results/conf_c1_nowcast.md). The sweep's p-values have no such correction, which is why they are called optimistic.

#### 7.4.6 Placebos and power

A placebo test runs the whole pipeline on inputs that cannot contain the effect. Epidemiologists call the same idea a negative control, a precaution designed to detect both suspected and unsuspected sources of spurious causal inference [11]. Two placebo tests have results so far. The Step 1 event study re-ran its 16 pre-registered regressions on 200 random non-release windows, where no reaction to NGCB numbers can exist. The largest placebo |t| was 2.01 (results/checkpoint_step1.md), a little above the real data's largest (1.91, on the release-day window). That is the yardstick for reading a t of 1.5 to 2 among 16 related regressions. The nowcast check C1 replaces the real jets signals with shuffled or shifted copies (7.5.2). Placebos for the trading rules themselves are check C2 [PENDING: C2 results].

Power analysis (check C5, 7.5.3) asks the reverse question: how large a true effect could this sample detect at all? Together, the placebos say whether the machinery manufactures edges and the power analysis says which real edges it could see.

#### 7.4.7 The untouched holdout

Data from 2025-01 onward (about 21 months, to 2026-09) are the holdout. The rule is to run it once, and only when the owner is ready for actual paper trading (HANDOFF.md ground rule 3; docs/DECISIONS.md D37). Hastie, Tibshirani and Friedman state the principle plainly: the test set should be kept in a "vault" and brought out only at the end of the data analysis, because using it repeatedly to choose a model makes the chosen model's test error underestimate the truth, sometimes substantially [12].

Enforcement is in code and in process.

- src/config.py sets the development end at 2024-12-31. The function `run_trades` in src/lib/engine.py raises `PermissionError` for the holdout and all-sample requests unless the environment variable `RUN_HOLDOUT=1` is set, which happens only after the owner approves. The event study and the correlation sweep do not go through the engine and apply the same cut-off in their own scripts.
- The whole-window rule (D20) goes further. A trade, event window or factor value counts as development only if everything it touches, entry through exit, falls on or before 2024-12-31. Items that straddle the boundary are moved to the holdout and counted. The 10:01 sweep run dropped 170 (140 signal values, 26 descriptive-target cells and 4 tradeable-target rows; results/checkpoint_sweep.md), and the independent reviewer confirmed that no cell used a month after 2024-12 (results/review_gpu_sweep.md).
- The paper-trading bot computes no signals from 2025 or 2026 data. Its demonstration is a replay of 2024 (D37), which also checks that the live code path reproduces the backtest's trades. [PENDING: replay-versus-backtest parity result from the 2024 demonstration (docs/DEMO.md).]

One caution from the literature: the authors of the PBO method note that standard techniques such as hold-out "tend to be unreliable and inaccurate in the context of investment backtests" [5]. That is why the holdout is the last of eight guards, not the only one. It is also short. The C5 power calculation is built on 7.75 years of planned Sleeve A trading (results/conf_c5_power.md); 21 months leaves far fewer trades, so by the same arithmetic the holdout can confirm only a much larger edge than the development sample can. It is there to stop us fooling ourselves with a single look, not to add statistical power. [PENDING: holdout result, reported once and only after the owner's approval.]

#### 7.4.8 What the guards cannot do

- **They reduce the risk of overfitting; they do not remove it.** All of them work on the same roughly 80 months. The DSR and PBO are themselves noisy at this size: in v0 the trained models had only 27 months of positions.
- **Three sleeves are not three experiments.** Sleeves A and B_live trade the same 66 signal months, and all 31 signal months of C20 are among them (results/conf_c5_power.md). Pooling the sleeves does not multiply the evidence.
- **One black swan.** COVID is the only structural break in the sample. The regime rule (D38), the COVID-window variant (D32) and the two retrain approaches (D43) were designed with it in view. D32 and the first D43 approach are hindsight rules, since nobody knew in 2020 when COVID would end, so they are reported next to the real-time rule D38, as safety rules and not as an edge.
- **Not done.** No formal data-snooping test (White's Reality Check [4]) is run. The 22 nowcast specifications of C1 carry no multiple-testing adjustment (7.5.2). The live-ADS-B assumption behind Sleeve B_live cannot be verified by the nowcast check (7.5.2).

### 7.5 Confidence pack: pre-registered checks C1 to C5

#### 7.5.1 Why it exists

The owner raised the idea of adding more data, then chose not to, and asked instead for other ways to raise confidence without cheating (notes/OWNER_DIRECTIVES.md, about 05:40 EDT on 2026-10-03). Five checks were written into notes/ANALYSIS_PLAN.md ("CONFIDENCE PACK") and docs/DECISIONS.md (D22) before any sleeve profit and loss existed. They are reported whatever they show, and none may change the primary specification. The plan fixed the checks, not pass marks for C2 to C4; the code prepared for C2 states a decision rule in advance (7.5.4).

| Check | Question | Design, fixed in advance | Status |
|---|---|---|---|
| C1 Mechanism | Do jet counts forecast the Strip's gaming numbers out of sample, before the official release? | Expanding-window forecasts of baccarat handle, slot handle and total Strip win from the three jets signals, scored against a no-signal model and against fake signals | Done (7.5.2) |
| C2 Falsification | Does the machinery find an edge where none can exist? | Swap the Las Vegas signal for Teterboro and Palm Beach private-jet growth; trade a non-Vegas pair (for example XLY against SPY, or HLT+MAR against SPY); 1,000 random circular shifts of the signal months, each by at least 6 months | [PENDING: C2 results] |
| C3 Permutation | How often would shuffled signals do as well? | For each primary sleeve, permute its signal weights across the development months 10,000 times with returns fixed; p = (1 + number of permutations at least as good) / (10,000 + 1) | [PENDING: C3 results] |
| C4 Consistency | Is the sign stable across periods, legs and hedges? | 2016–19 against 2022–24; MGM-only against WYNN-only legs; RRR+BYD against an SPY hedge; the skip_covid_base variant; count the cells with the same sign | [PENDING: C4 results] |
| C5 Power | What size of edge could this sample even detect? | Minimum detectable Sharpe ratio and correlation from trade counts and pace alone, with no returns read | Done (7.5.3) |

#### 7.5.2 C1: does the first link of the mechanism hold?

C1 tests the first link only: jets signals forecasting the Strip's gaming numbers a few weeks before the Nevada Gaming Control Board (NGCB) publishes them. There is no trading rule, position sizing or cost model in it (results/conf_c1_nowcast.md). For each development month t, at Sleeve A's decision time (after the FAA's OPSNET release for month t, before the NGCB release), an expanding-window regression is fitted on earlier months only and forecasts month t's year-over-year growth in baccarat handle, slot handle and total Strip win. At least 24 earlier non-COVID months are needed, and each training month's own NGCB release must already be public. The evaluated months run from 2018-01 to 2024-10, the last month whose NGCB release is on or before 2024-12-31, so n is at most 54. About 28 of those are after COVID. The three signals are `excess_natl`, `longrange_excess_natl` and `lr_share_chg`.

*How it is scored.* Each forecast is compared with a no-signal model, the plain average of the same training months, which is what the regression collapses to if the signals are useless. The headline number is the out-of-sample R² gain: one minus the ratio of the jets model's squared forecast errors to the no-signal model's, in the spirit of Campbell and Thompson's out-of-sample R² [13]. A gain of +0.14 means squared forecast error 14% lower. Two fake-signal tests calibrate the verdict. In one, the jets values are randomly re-assigned across months 10,000 times. In the other, the whole signal history is rotated against the gaming numbers by at least 6 months (54 to 67 distinct shifts), which keeps month-to-month persistence. A specification beats both placebos when its gain is positive and its rank p-value is below 0.05 in both families. Placebo p-values are (1 + k) / (1 + B), so they are never exactly zero [8]. The Clark–West test for nested models [14] and Newey–West errors with 3 lags [10] are reported as cross-checks.

*Timing matters.* Sleeve B's TFMSC aircraft-type counts are posted up to 31 days after month end, too late to trade. The "live" rows assume that a live ADS-B tracker would reproduce month t's long-range jet count on the first trading day of month t+1 (sections 3.5 and 5). That is an assumption the test cannot check. The "conservative" rows use month t−1's official count instead. The slot-handle row marked OPSNET only uses no TFMSC signal, so it needs no assumption.

**Results** (n is the number of evaluated months, primary rule / with the 12 COVID base-effect months removed, D21):

| Target | Jets signals | Timing | n | Gain, primary | Placebo p, shuffle / shift | Gain, D21 | Beats both placebos, primary / D21 |
|---|---|---|---|---:|---|---:|---|
| baccarat handle | all 3 | live | 54 / 42 | +0.122 | 0.002 / 0.015 | +0.193 | yes / yes |
| baccarat handle | all 3 | conservative | 53 / 41 | −0.090 | 0.704 / 0.687 | −0.098 | no / no |
| baccarat handle | long-range excess | live | 54 / 42 | +0.177 | <0.001 / 0.015 | +0.224 | yes / yes |
| baccarat handle | long-range excess | conservative | 53 / 41 | −0.045 | 0.831 / 0.791 | −0.055 | no / no |
| baccarat handle | long-range share change | live | 54 / 42 | +0.150 | <0.001 / 0.015 | +0.243 | yes / yes |
| baccarat handle | long-range share change | conservative | 53 / 41 | −0.051 | 0.900 / 0.896 | −0.057 | no / no |
| total Strip win | all 3 | live | 54 / 42 | +0.139 | 0.001 / 0.015 | +0.131 | yes / yes |
| total Strip win | all 3 | conservative | 53 / 41 | −0.008 | 0.117 / 0.149 | −0.133 | no / no |
| slot handle | all 3 | live | 54 / 42 | +0.140 | 0.001 / 0.015 | −0.078 | yes / no |
| slot handle | all 3 | conservative | 53 / 41 | +0.146 | 0.001 / 0.015 | −0.101 | yes / no |
| slot handle | national excess (OPSNET only) | none needed | 54 / 42 | +0.167 | <0.001 / 0.029 | −0.023 | yes / no |

(results/conf_c1_nowcast.md, sections 1 and 2; full columns in results/tables/conf_c1_summary.csv. Plots: results/plots/conf_c1_placebo.png and one forecast-versus-actual plot per target.)

What it says, in plain words:

1. **Baccarat handle and total Strip win: yes if the live-ADS-B assumption holds, and no without it.** With the assumption, all 4 specifications have a gain of +0.122 to +0.177 and beat both placebos (placebo p at most 0.0016 for shuffled signals and 0.015 for shifts), and all 4 still do with the base-effect months removed (gain +0.131 to +0.243). With the conservative timing, 0 of 4 beat the placebos, and the three baccarat specifications do worse than a plain average.
2. **Slot handle, the crowd signal behind Sleeve A, is not counted as support.** All three specifications pass the primary rule, but only because of the 12 base-effect months 2022-07 to 2023-06, where the gain is +0.257 to +0.320 against −0.107 to −0.028 before COVID. With those months removed, 0 of 3 pass. Year-over-year numbers in those months are measured against a COVID-depressed year, so a signal and a target can move together for mechanical reasons. The test cannot prove that is what happened, only that the edge is gone without those months.
3. **The NGCB "surprise" shows the same pattern.** Asking whether the model's edge over a trailing 12-month average predicts the part of the NGCB number that the average misses, 6 of 6 live-timing specifications beat the placebos (4 of 6 with the base-effect months removed), against 1 of 5 with the conservative timing. Part of this relationship exists even with no jets signal at all, because the long-run average pulls forecasts toward the mean: the no-signal model reaches an R² of 0.06 to 0.14 for this, against 0.15 to 0.27 for the live-timing jets models.

The gain is concentrated after COVID, which is a reason for caution (R² gain over the no-signal model, same pooled forecasts, months in brackets):

| Target and signals (live timing) | 2018-01 to 2020-02 | 2022-07 to 2023-06 | 2023-07 to 2024-10 | All |
|---|---:|---:|---:|---:|
| baccarat handle, all 3 | +0.081 (26) | −0.168 (12) | +0.316 (16) | +0.122 (54) |
| baccarat handle, long-range excess | +0.090 (26) | −0.097 (12) | +0.454 (16) | +0.177 (54) |
| baccarat handle, long-range share change | +0.155 (26) | −0.411 (12) | +0.359 (16) | +0.150 (54) |
| total Strip win, all 3 | −0.009 (26) | +0.167 (12) | +0.307 (16) | +0.139 (54) |
| slot handle, national excess (OPSNET only) | −0.038 (26) | +0.276 (12) | +0.032 (16) | +0.167 (54) |

(results/conf_c1_nowcast.md, section 3. Small stretches are noisy; read signs and orders of magnitude, not decimals.)

**Why the first pass mark was replaced.** The first version of C1 counted a specification as a pass when its out-of-sample R² beat a trailing 12-month average and the Clark–West p-value against that average was below 0.10. The Clark–West test is built for a larger model that nests a smaller one [14]. A regression with useless signals collapses onto the expanding average of all training months, not onto the trailing 12-month average, so the benchmark was not nested and the test was not calibrated. Two checks showed it. A model with no jets signal at all scored R² = +0.069 with Clark–West p = 0.017 for total Strip win, so it would have passed by itself. And when the real signal values were shuffled across months, 41% to 89% of the shuffled runs still cleared the old bar for the live-timing baccarat and total-win specifications, where a calibrated 10% test would be cleared about 10% of the time. Averaged over all 22 rows of results/tables/conf_c1_summary.csv (simple mean of the `old_bar_noise_rate` column), 53% of shuffled-signal runs passed the old bar: about half of pure noise. The placebo-calibrated verdicts above replace it, because the fake signals go through exactly the same benchmark, windows and fitting. The pre-registered numbers (out-of-sample R² against the trailing average, forecast-versus-actual correlation, the surprise regression) are still reported unchanged in section 7 of results/conf_c1_nowcast.md.

**What C1 does and does not show.**

- It supports the first link for Sleeve B's premise (long-range jets help forecast baccarat and Strip win) only under the live-ADS-B assumption. The conservative reading of Sleeve B has a single planned development trade (results/tables/trades_planned_B_cons.csv), so Sleeve B_live rests on that assumption.
- It does not support the crowd premise behind Sleeve A once the base-effect months are set aside. It says nothing about Sleeve C (hold-luck reversal).
- n is at most 54 months, about 28 of them after COVID, which is thin whatever the p-values say. The 22 specifications are different cuts of the same data, not independent tests, and no multiple-testing adjustment is applied. A "yes" is a screening result, not a discovery.
- The benchmarks are simple averages. A model that also used last month's published gaming figure, or a seasonal pattern, could be a tougher baseline; that comparison was not run.
- C1 does not show that the market trades on the NGCB numbers. The event study's primary-window gate found no detectable reaction (section 8.1).

#### 7.5.3 C5: what could this sample detect?

C5 asks a question that a backtest cannot answer after the fact: given only how many trades each sleeve has and how fast it trades, how large would a true edge have to be for a standard two-sided 5% test to catch it 80% of the time? It was computed before any return was read. Its inputs were trade counts, planned entry and exit dates and COVID flags (results/conf_c5_power.md), so the answer cannot be bent by the result. The framework is Cohen's power analysis [15]. The Sharpe-ratio boundary uses Lo's large-sample standard error of an estimated Sharpe ratio [16].

| Sleeve | Version | Development trades | Trades per year | Smallest detectable edge per trade, in standard deviations of a trade | Smallest detectable true Sharpe ratio, 80% power |
|---|---|---:|---:|---:|---|
| A | primary | 66 | 8.52 | 0.35 | 1.02 (1.22 if skipped months are taken off the clock) |
| A | D21 variant | 54 | 6.97 | 0.39 | 1.02 (1.35) |
| B_live | primary | 66 | 8.52 | 0.35 | 1.02 (1.21) |
| B_live | D21 variant | 54 | 6.97 | 0.39 | 1.02 (1.35) |
| C20 | primary | 31 | 4.13 | 0.52 | 1.04 (1.26) |
| C20 | D21 variant | 24 | 3.20 | 0.60 | 1.05 (1.41) |

(results/conf_c5_power.md; results/tables/conf_c5_power.csv. The headline uses the calendar clock, in which skipped COVID months count as time earning nothing. The bracketed figure takes the skipped months off the clock.)

| Sleeve | Chance of being flagged if the true Sharpe ratio is 0.5 / 1.0 / 1.5 | Trades (calendar years at the sleeve's own pace) needed to detect a true Sharpe ratio of 0.5 / 1.0 / 1.5 |
|---|---|---|
| A and B_live | 29% / 79% / 98% | 269 (31.5) / 68 (8.0) / 31 (3.6) |
| C20 | 28% / 77% / 97% | 131 (31.7) / 34 (8.1) / 16 (3.8) |

In plain words:

- With 66 trades, only a true annualized Sharpe ratio of about 1.0 or more would be caught reliably. Even at a coin-flip 50% power the sample would need a true Sharpe ratio of 0.70 (A and B_live) or 0.72 (C20).
- A true Sharpe ratio of 0.5 would be flagged only 28% to 29% of the time, and detecting it would need decades of data at these trade rates.
- A result that is "not significant" therefore does not show there is no edge. A result that clears the significance line in a study with this little power tends to overstate the true effect, and can even have the wrong sign [17].
- For the monthly nowcast correlation, the smallest correlation detectable at 80% power is |r| ≥ 0.31 with N = 78 development months and 0.34 with N = 66 (D21). C1 is a walk-forward check that needs 24 months to start, so its own sample is smaller and its boundary higher (0.43 at N = 40, 0.39 at N = 50, 0.35 at N = 60; same file).

Caveats stated in the C5 file: the calculation treats trades as independent (A and B_live never overlap, but 5 of C20's 31 holds start before the previous one has ended); it assumes normal returns, and Lo's annualization by the square root of the number of periods is valid only for independent returns [16]; the Sharpe boundary uses large-sample critical values and the exact small-sample t-test is slightly more demanding; and the three sleeves are one experiment, not three.

#### 7.5.4 C2 to C4: falsification, permutation and consistency (designs fixed, results pending)

These three checks need the engine-costed trades from Steps 2 to 4, which were still being produced when this section was written. Their designs are in the table in 7.5.1. What each outcome would mean:

- **C2.** Three placebos, all costed with the Step 3 model: (a) Teterboro and Palm Beach private-jet growth in place of the Las Vegas signal, with the same z-score recipe, trade months, timing and legs; (b) the real Sleeve A trades re-pointed at two pairs unrelated to Las Vegas jets (XLY against SPY, and HLT+MAR against SPY), with a control row that trades the real pair under the same fill rule; (c) 1,000 random circular shifts of each primary sleeve's weights, each by at least 6 months. A placebo airport or pair with a Sharpe ratio like the primary specification's would mean the edge is not specific to Las Vegas jets, so the primary result should be discounted. The code prepared for C2 (src/conf_c2_placebo.py, written on synthetic data before the real run) states its decision rule in advance: a placebo "shows an edge" if its net Sharpe ratio is above zero and its p-value is below 0.05, which is a warning sign and not a proof. It also states two limits of the shift test. With 66 traded months there are only 55 distinct circular shifts, so 1,000 draws repeat shifts; a second p-value that uses each distinct shift once is reported (its floor is 1/56) and the verdict uses the larger of the two. And wrapping the end of the sample onto its start creates a seam, so the shift test is indicative rather than exact. [PENDING: C2 results (expected in results/conf_c2_placebo.md): the net Sharpe ratio of each placebo and the primary sleeves' rank in each shift distribution.]
- **C3.** A permutation p-value near or above 0.05 would mean that weights handed out at random would often have done as well. The test is one-sided and uses the same (1 + k) / (B + 1) form as above [8]. Each trade's engine-costed daily path is cached, so the 10,000 shuffles need no engine call (src/conf_c3_permutation.py, also prepared on synthetic data). For C20, whose weights are +1, −1 or 0, the primary test shuffles the vector across every eligible development month, flat months included. Two limits are stated in advance. A plain shuffle treats months as interchangeable, and where weights and returns are both autocorrelated it can give p-values that are too small, so the circular-shift test in C2 is the cross-check. And no adjustment is made for running three tests, which are not independent. [PENDING: C3 permutation p-values (expected in results/conf_c3_permutation.md) for the net Sharpe ratio of Sleeves A, B_live and C20.]
- **C4.** Mixed signs across sub-periods, legs or hedges would mean the primary result depends on one period or one leg. [PENDING: C4 consistency grid and the count of same-sign cells for each sleeve.]

The regime and online-offset variants (R1 to R3, O1), the COVID-window variant (D32) and the two retrain approaches (D43) run through the same checks, and every such run counts as a trial in the DSR (notes/ANALYSIS_PLAN.md). [PENDING: C2 to C4 for the regime, online-offset and retrain variants.]

#### 7.5.5 Where the confidence pack stands

What is known now: the first link of the mechanism holds up only for baccarat and total Strip win and only under the live-ADS-B assumption; the crowd signal's link to slot play does not survive removing the COVID base-effect months; and the sample could reliably detect only a true Sharpe ratio of about 1.0 or more. What is not yet known is whether the sleeves' net returns stand out from placebos and permutations (C2, C3), whether they are consistent (C4), and what the deflated Sharpe ratio is at the final trial count. The scorecard below is filled in as those results land. It is read as a whole: no single cell decides anything.

| Primary sleeve | Net Sharpe ratio (Step 4) | DSR at the final N | C2: rank among placebos | C3: permutation p | C4: same-sign cells | C5: smallest detectable Sharpe ratio | Holdout |
|---|---|---|---|---|---|---|---|
| A (crowd) | [PENDING: Step 4] | [PENDING: DSR] | [PENDING: C2] | [PENDING: C3] | [PENDING: C4] | 1.02 | locked (D37) |
| B_live (whales) | [PENDING: Step 4] | [PENDING: DSR] | [PENDING: C2] | [PENDING: C3] | [PENDING: C4] | 1.02 | locked (D37) |
| C20 (hold-luck reversal) | [PENDING: Step 4] | [PENDING: DSR] | [PENDING: C2] | [PENDING: C3] | [PENDING: C4] | 1.04 | locked (D37) |

None of these checks changes the primary specification (docs/DECISIONS.md D22).

---

## Local references

*Numbered `[1]` to `[17]`, local to this file. The merge renumbers them into the thesis's single sequence and folds the entries that already exist there (each such entry names its existing number in an HTML comment) into the existing number. Every entry was accessed on 2026-10-03, and each quotation kept in an HTML comment below was checked against the retrieved source.*

[1] Harvey, C. R., Liu, Y., & Zhu, H. (2016). "... and the Cross-Section of Expected Returns." *The Review of Financial Studies*, 29(1), 5–68. DOI: 10.1093/rfs/hhv059. Abstract page (NBER working paper 20592): https://www.nber.org/papers/w20592. Accessed 2026-10-03.
<!-- evidence (NBER abstract page): "it does not make any economic or statistical sense to use the usual significance criteria for a newly discovered factor, e.g., a t-ratio greater than 2.0." and "The estimation of our model suggests that a newly discovered factor needs to clear a much higher hurdle, with a t-ratio greater than 3.0." Journal, volume and pages checked against Crossref (10.1093/rfs/hhv059). -->

[2] Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). "The preregistration revolution." *Proceedings of the National Academy of Sciences*, 115(11), 2600–2606. DOI: 10.1073/pnas.1708274114. https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500/. Accessed 2026-10-03.
<!-- evidence (PMC page, abstract): "An effective solution is to define the research questions and analysis plan before observing the research outcomes—a process called preregistration." Abstract text also cross-read in Europe PMC. -->

[3] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management*, 40(5), 94–107. DOI: 10.3905/jpm.2014.40.5.094. Author-hosted copy (version of 31 July 2014): https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf. Accessed 2026-10-03.
<!-- existing docs/THESIS.md id: 32 (entry text reused verbatim; DOI, URL and access date added). evidence (abstract): "The Deflated Sharpe Ratio (DSR) corrects for two leading sources of performance inflation: Selection bias under multiple testing and non-Normally distributed returns." Introduction: "the most important piece of information missing from virtually all backtests published in academic journals and investment offerings is the number of trials attempted." Section "The Deflated Sharpe Ratio": the benchmark Sharpe ratio "increases as more independent trials are attempted (N), or the trials involve a greater variance". Appendix A.3: "It is critical to understand that the N used to compute E[max{SR}] corresponds to the number of independent trials" and "using M instead of N will overstate" it (the page-14 text has the symbols stripped in extraction). DOI record checked against Crossref. -->

[4] White, H. (2000). "A Reality Check for Data Snooping." *Econometrica*, 68(5), 1097–1126. DOI: 10.1111/1468-0262.00152. https://www.econometricsociety.org/publications/econometrica/2000/09/01/reality-check-data-snooping. Accessed 2026-10-03.
<!-- evidence (abstract): "Our purpose here is to provide such methods by specifying a straightforward procedure for testing the null hypothesis that the best model encountered in a specification search has no predictive superiority over a given benchmark model." -->

[5] Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4), 39–69. (Combinatorially Symmetric Cross-Validation.) DOI: 10.21314/JCF.2016.322. Author-hosted copy (revision of February 2015): https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf. Accessed 2026-10-03.
<!-- existing docs/THESIS.md id: 33 (entry text reused verbatim; DOI, URL and access date added). evidence (abstract of the author-hosted copy): "Standard statistical techniques designed to prevent regression overfitting, such as hold-out, tend to be unreliable and inaccurate in the context of investment backtests. We propose a general framework to assess the probability of backtest overfitting (PBO)." and "...which implementations we call combinatorially symmetric cross-validation (CSCV)." Definition 2.2 (page 10 of the author-hosted copy): "there is a non-null probability that this strategy with optimal performance IS ranks below the median OOS. This is what we define as the probability of backtest overfit (PBO)." Section 3.1 (page 14): "a customary approach would be to reject models for which PBO is estimated to be greater than 0.05." Volume, issue and pages: the journal page at risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting (scheme left off on purpose; opened with a browser-style request on 2026-10-03, HTTP 200) lists "Volume 20, Number 4 (April 2017) Pages: 39-69 DOI: 10.21314/JCF.2016.322 First published: 19 September 2016". It is not given as a link above because src/check_links.py receives HTTP 404 from that host even though the page loads in a browser-style client. -->

[6] López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. ISBN 978-1-119-48208-6. Chapter 7, "Cross-Validation in Finance." Publisher page: https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086. Table of contents: https://toc.library.ethz.ch/objects/pdf03/e01_978-1-119-48208-6_01.pdf. Accessed 2026-10-03.
<!-- evidence (table of contents, chapter 7): "7.3 Why K-Fold CV Fails in Finance, 104"; "7.4 A Solution: Purged K-Fold CV, 105"; "7.4.1 Purging the Training Set, 105"; "7.4.2 Embargo, 107". Only the section titles were read; the body text of the chapter was not available to this project, so no definition is attributed to the book beyond those titles. -->

[7] Benjamini, Y., & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300. DOI: 10.1111/j.2517-6161.1995.tb02031.x. Author-hosted copy: https://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_hochberg1995.pdf. Accessed 2026-10-03.
<!-- existing docs/THESIS.md id: 29 (entry text reused verbatim; DOI, URL and access date added). evidence (summary, page 289 of the author-hosted copy): "It calls for controlling the expected proportion of falsely rejected hypotheses—the false discovery rate." and "A simple sequential Bonferroni-type procedure is proved to control the false discovery rate for independent test statistics". The copy is a scan; the summary was read from a rendered image of the page. -->

[8] Phipson, B., & Smyth, G. K. (2010). "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn." *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39. DOI: 10.2202/1544-6115.1585. Preprint and abstract: https://arxiv.org/abs/1603.05766. Accessed 2026-10-03.
<!-- evidence (abstract): "Yet permutation p-values published in the genomic literature are often computed incorrectly, understated by about 1/m, where m is the number of permutations." and "We argue instead that permutation should be viewed as generating an exact discrete null distribution." -->

[9] Künsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary Observations." *The Annals of Statistics*, 17(3), 1217–1241. (Block-bootstrap method underlying the sweep's confidence intervals and the ML trainer's `bootstrap` command.) DOI: 10.1214/aos/1176347265. https://projecteuclid.org/journals/annals-of-statistics/volume-17/issue-3/The-Jackknife-and-the-Bootstrap-for-General-Stationary-Observations/10.1214/aos/1176347265.full. Accessed 2026-10-03.
<!-- existing docs/THESIS.md id: 31 (entry text reused verbatim; DOI, URL and access date added). evidence (abstract): "Bootstrap replicates are constructed by selecting blocks of length l randomly with replacement among the blocks of observations." -->

[10] Newey, W. K., & West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." *Econometrica*, 55(3), 703–708. DOI: 10.2307/1913610. Working-paper version (NBER Technical Working Paper 55, April 1986): https://www.nber.org/papers/t0055. Accessed 2026-10-03.
<!-- existing docs/THESIS.md id: 24 (entry text reused verbatim; DOI, URL and access date added). evidence (NBER abstract of the working-paper version): "This paper describes a simple method of calculating a heteroskedasticity and autocorrelation consistent covariance matrix that is positive semi-definite by construction." The DOI record (title, journal, volume, issue, first page) was checked against Crossref. -->

[11] Lipsitch, M., Tchetgen Tchetgen, E., & Cohen, T. (2010). "Negative controls: a tool for detecting confounding and bias in observational studies." *Epidemiology*, 21(3), 383–388. DOI: 10.1097/EDE.0b013e3181d61eeb. https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/. Accessed 2026-10-03.
<!-- evidence (PMC page, abstract): "We argue, however, that a routine precaution taken in the design of biological laboratory experiments—the use of "negative controls"—is designed to detect both suspected and unsuspected sources of spurious causal inference." The same study is cited by the docstring of src/conf_c2_placebo.py for the idea of a negative control. -->

[12] Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer. DOI: 10.1007/978-0-387-84858-7. Section 7.2, page 222. Authors' site (the PDF of the book is linked from its download page): https://hastie.su.domains/ElemStatLearn/. Accessed 2026-10-03.
<!-- evidence (section 7.2, p. 222, 12th printing): "Ideally, the test set should be kept in a "vault," and be brought out only at the end of the data analysis. Suppose instead that we use the test-set repeatedly, choosing the model with smallest test-set error. Then the test set error of the final chosen model will underestimate the true test error, sometimes substantially." -->

[13] Campbell, J. Y., & Thompson, S. B. (2008). "Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?" *The Review of Financial Studies*, 21(4), 1509–1531. DOI: 10.1093/rfs/hhm055. Abstract: https://ideas.repec.org/a/oup/rfinst/v21y2008i4p1509-1531.html. Working-paper version with the out-of-sample R² formula (NBER Working Paper 11468, 2005): https://www.nber.org/papers/w11468. Accessed 2026-10-03.
<!-- evidence (abstract of the published article): "we show that many predictive regressions beat the historical average return, once weak restrictions are imposed on the signs of coefficients and return forecasts." Working-paper text, equation (1): R2_OS = 1 - sum (r_t - fitted_t)^2 / sum (r_t - historical average_t)^2, "where [the fitted value] is the fitted value from a predictive regression estimated through period t -1, and [the average] is the historical average return estimated through period t -1." -->

[14] Clark, T. E., & West, K. D. (2007). "Approximately normal tests for equal predictive accuracy in nested models." *Journal of Econometrics*, 138(1), 291–311. DOI: 10.1016/j.jeconom.2006.05.023. Working-paper abstract (NBER Technical Working Paper 326, 2006): https://www.nber.org/papers/t0326. Accessed 2026-10-03.
<!-- evidence (NBER abstract): "Forecast evaluation often compares a parsimonious null model to a larger model that nests the null model." and "We describe how to adjust MSPEs to account for this noise." Journal, volume and pages checked against Crossref and EconPapers. -->

[15] Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Routledge (originally Lawrence Erlbaum Associates). DOI: 10.4324/9780203771587. https://www.routledge.com/Statistical-Power-Analysis-for-the-Behavioral-Sciences/Cohen/p/book/9780805802832. Accessed 2026-10-03.
<!-- evidence (publisher description): "Statistical Power Analysis is a nontechnical guide to power analysis in research planning that provides users of applied statistics with the tools they need for more effective analysis." Edition and year as shown on the Routledge page; DOI record checked against Crossref. The original 1988 second edition (ISBN 978-0-8058-0283-2, the number in the Routledge page address) is listed by Open Library with the publisher "L. Erlbaum Associates" (record at openlibrary.org/isbn/9780805802832, checked 2026-10-03). -->

[16] Lo, A. W. (2002). "The Statistics of Sharpe Ratios." *Financial Analysts Journal*, 58(4), 36–52. DOI: 10.2469/faj.v58.n4.2453. https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios. Accessed 2026-10-03.
<!-- evidence (abstract): "I show that monthly Sharpe ratios cannot be annualized by multiplying by square root of 12 except under very special circumstances" (the page typesets the square root as a symbol). In the body text (a PDF copy of the article, page 40): "In this section, I show that this rule of thumb is correct only under the assumption of IID returns." -->

[17] Gelman, A., & Carlin, J. (2014). "Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors." *Perspectives on Psychological Science*, 9(6), 641–651. DOI: 10.1177/1745691614551642. https://sites.stat.columbia.edu/gelman/research/published/retropower_final.pdf. Accessed 2026-10-03.
<!-- evidence (abstract): "In noisy, small-sample settings, statistically significant results can often be misleading." and "(b) the factor by which the magnitude of an effect might be overestimated (Type M [magnitude] error or exaggeration ratio)". -->

<!--
SOURCE-FILE FINGERPRINTS (numbers in this file were read from these versions on 2026-10-03; columns: path | first 16 hex digits of SHA-256 | bytes | last modified, local time EDT). If a file has changed, re-check the numbers taken from it before the thesis is finalized.
results/conf_c1_nowcast.md | f5eefbd03c6d95a3 | 30829 | 2026-10-03 09:01
results/tables/conf_c1_summary.csv | 12f97ef65a2d748a | 18412 | 2026-10-03 08:56
results/conf_c5_power.md | dd3d2bc61a2c7323 | 15035 | 2026-10-03 08:18
results/tables/conf_c5_power.csv | 12039ecaf3767c98 | 9040 | 2026-10-03 08:18
results/checkpoint_model_v0.md | 27c4fe42aca6b849 | 8775 | 2026-10-03 05:53
results/tables/model_v0_trials.csv | 0587a11b789d090e | 7242 | 2026-10-03 05:53
results/tables/model_v0_overfit.csv | bf0681a25069f608 | 3541 | 2026-10-03 05:53
results/tables/model_v0_predictions.csv | df693802559bbd34 | 128306 | 2026-10-03 05:53
results/checkpoint_sweep.md | 1c45ad244c314a31 | 17109 | 2026-10-03 10:19
results/checkpoint_step1.md | 6dcf711e769f82cc | 19536 | 2026-10-03 04:33
results/tables/trades_planned_B_cons.csv | 83fcb30723f50047 | 273 | 2026-10-03 03:44
results/runs.csv (row counts only; append-only, still growing) | ea3e39d544b1ceec | 400168 | 2026-10-03 10:08 | 827 data rows
Derived figures, so they can be re-computed: "53%" in 7.5.2 = simple mean of column old_bar_noise_rate over the 22 rows of results/tables/conf_c1_summary.csv (0.5297); "27 months" in 7.4.3 = rows with a non-zero weight and a realized P&L per trial in results/tables/model_v0_predictions.csv (27 for every one of the 18 trials, 2022-09 to 2024-11); "1.17%" and "1.26%" = mean_full_window and "0.04%" and "0.004%" = mean in results/tables/model_v0_trials.csv for B1 and B2; "83%" and "186" = 917 of 1,103 and 1,103 minus 917; the runs.csv row counts in 7.4.2 = rows per `step` value (step1_event_study 635 rows with 53 distinct sleeve and variant pairs; confidence 144 rows, of which sleeve C1 135 and sleeves A, B_live and C20 3 each from C5; step7_train 22; step0_followups 16; step5 7; data_qa 3), and 18 rows with a numeric `sharpe`, all in step7_train.
-->

<!--
PENDING MARKERS IN THIS FILE (for the final thesis job to fill from real results)
7.4 table row 4: look-ahead audit report (results/lookahead_audit/REPORT.md)
7.4 table row 6, 7.4.6, 7.5.4: C2 results (results/conf_c2_placebo.md: placebo airports, placebo assets, 1,000 circular shifts)
7.4.2: final count N and spread of Sharpe-bearing trials; DSR of the primary sleeves and of model v1 (including the F5 models of D43)
7.4.3: model v1 effective sample size, Sharpe, DSR, PBO versus the simple rules (one-month embargo, COVID variants)
7.4.4: model v1 purge and embargo verification output; what the look-ahead audit changed
7.4.5: refreshed sweep funnel after the re-run with the casino-jet-index columns, and the decision on the learned-weight columns
7.4.7: replay-versus-backtest parity from the 2024 demo (docs/DEMO.md); holdout result (only after the owner's approval)
7.5.4: C3 permutation p-values (results/conf_c3_permutation.md); C4 consistency grid and same-sign counts; C2 to C4 for the regime, online-offset and retrain variants
7.5.5: scorecard cells (net Sharpe, DSR, C2, C3, C4)
-->
