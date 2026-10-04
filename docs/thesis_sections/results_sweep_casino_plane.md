<!-- REPLACES docs/THESIS.md section 5.3 (Weak-supervision classifier design), section 6 (Factor Library & Correlation Sweep: the sweep design, headline result and caveats; the factor library itself stays described in 2.2), section 8.4 (Correlation sweep) and section 8.6 (Casino-plane model). Written 2026-10-03 for the final thesis merge. Citation numbers [1]-[n] are local to this file and map to the References list at the end; where a source is already in docs/THESIS.md or docs/SOURCES.md, an HTML comment under its entry gives the existing id so the merge step can renumber. -->

# Results Sections: Correlation Sweep and Casino-Plane Model

*Draft text for the final merge into `docs/THESIS.md`. It replaces the four sections named in the first line, which were written before the final GPU correlation sweep and the casino-plane model had finished. Everything here uses the development sample only (signal months and trade windows on or before 2024-12-31, `docs/DECISIONS.md` D20); no 2025+ signal, trade or profit-and-loss figure was computed for this text. Both models are variants: the primary specification stays the HANDOFF sleeves A, B_live and C20 (D11). Every project number comes from a file named in parentheses where it is first used. A dagger (†) marks a number recomputed for this text from the files named beside it, because no results table holds it yet; the recipe is in the comment at the end of the file. `[PENDING: ...]` marks something that needs results from jobs still running (Steps 2-4 on real data, model v1, confidence checks C2-C4, the paper-trading bot) or an independent review that has not finished. Citation numbers are local to this file.*

---

## 5.3 Weak-supervision classifier and the casino-jet index

*(replaces THESIS.md section 5.3)*

**In short.** The FAA's TFMSC counts say how many aircraft of each type landed at Las Vegas on each day, but not why they came [1]. Two small samples of real aircraft visits carry that missing detail: who registered the plane, how long it stayed, where it flew in from. This section turns those samples into a monthly "casino-jet index" (built by `src/step0l_casino_plane_model.py`) in four steps. First, fourteen simple rules vote on whether each visit looks like a casino trip. Second, a label model combines the votes into one probability per visit. Third, a calibrated classifier learns to reproduce that probability from the only facts the FAA counts also contain (airport, aircraft class, arrival weekday, stay-length bin, flight type). Fourth, the classifier's output multiplies the FAA daily arrival counts back to 2015. The result is a variant signal (a "Sleeve D candidate"), never the primary specification (`docs/DECISIONS.md` D11). There is **no ground truth** for "casino trip" anywhere in this project, and the section is written around that fact.

### 5.3.1 The visit samples

Eleven eight-day "week-blocks" of real visits to Harry Reid International (LAS), Henderson Executive (HND) and North Las Vegas (VGT) were built by `src/step0l_casino_plane_model.py` from two sources: the open adsb.lol ADS-B track archive [2] (six windows, W1-W6, October 2023 to November 2024) and the OpenSky Network's historical flight data [3] (five windows, P1-P5, in 2019 and July 2024). A visit is one ground stay of one aircraft at one airport. The windows were scattered across seasons on the owner's request (`docs/DECISIONS.md` D12, D18). All end on or before 2024-11-25, so nothing is learned from 2025 or later.

| Window | Source | Days (8) | What the week is | Vegas visits kept | Training visits | Effective n |
|---|---|---|---|---:|---:|---:|
| P2 | OpenSky | 2019-01-07 to 01-14 | CES 2019 (rated "medium" whale draw) | 6,711 | 640 | 563 |
| P4 | OpenSky | 2019-04-24 to 05-01 | spring baseline | 6,941 | 502 | 474 |
| P3 | OpenSky | 2019-09-11 to 09-18 | September baseline | 7,723 | 633 | 597 |
| P1 | OpenSky | 2019-11-13 to 11-20 | November baseline | 7,189 | 693 | 670 |
| W6 | ADS-B | 2023-10-11 to 10-18 | October baseline | 9,264 | 1,080 | 940 |
| W1 | ADS-B | 2024-01-07 to 01-14 | CES 2024 (medium) | 7,156 | 808 | 692 |
| W2 | ADS-B | 2024-02-07 to 02-14 | Super Bowl LVIII and Chinese New Year (both "high") | 6,624 | 1,080 | 990 |
| W3 | ADS-B | 2024-04-17 to 04-24 | April baseline | 5,595 | 366 | 351 |
| P5 | OpenSky | 2024-07-10 to 07-17 | July baseline (same calendar week as W4) | 7,201 | 528 | 513 |
| W4 | ADS-B | 2024-07-10 to 07-17 | July baseline (same calendar week as P5) | 7,119 | 615 | 600 |
| W5 | ADS-B | 2024-11-18 to 11-25 | F1 Las Vegas Grand Prix ("high") | 9,175 | 1,043 | 935 |
| **All** | | | | **80,698** | **7,988** | |

(`results/tables/casino_plane_window_overview.csv`; the "whale draw" ratings are the `expected_whale_draw` column of the hand-built event calendar `data/vegas_events.csv`. "Effective n" is the number of equally weighted visits that would carry the same information as the weighted training visits of that window.)

Of 94,665 Vegas visits (58,874 ADS-B, 35,791 OpenSky), the script drops 8,404 touch-and-go rows and 5,537 low passes with no ground evidence (both ADS-B only) and 26 OpenSky rows flagged as suspect, leaving the 80,698 above (`data/casino_plane/step0l_run.log`). The classifier is trained on the **7,988** fully observed stays of "private-capable" aircraft: long-range, large, midsize and light jets, and turboprops. Their effective sample size is 6,954. Airliners, regional jets, helicopters, pistons, military and other aircraft get a propensity of exactly zero by rule, so thousands of airline visits cannot distort what the model learns about private flying.

Each visit is enriched with reference data. The FAA aircraft registry gives the registrant type (individual, partnership, corporation, government, LLC and others), the registrant's name and state [4]. It is a single snapshot built on 2026-10-03 (`data/ref/faa_registry.csv`) from a database the FAA refreshes daily [4], so it shows each tail number's owner today, not on the day of the visit. Airport coordinates give the distance a plane flew in from [5]. The event calendar marks major Las Vegas events. Two data limits matter later. ADS-B call signs are almost always blank, so the call-sign rule can fire only for OpenSky visits. And TFMSC counts instrument-flight-rule (IFR) flights; the FAA states that "Most VFR and some non-enroute IFR traffic is excluded" [1]. The ADS-B archive, by contrast, holds "all the data known to ADSB.lol" [2]. The bridge from visits to FAA counts therefore compares two slightly different populations.

**Censoring correction.** A stay can only be measured if the aircraft both arrives and leaves inside the eight-day window, so long stays are under-represented among the complete visits. Each complete visit is therefore weighted by 1/G(d), where G(d) is the share of that window's arrivals that came early enough to have left again inside the window (weights capped at 10): an inverse-probability-of-censoring weight [6]. After weighting, the sum of weights is within 5% below to 1% above the observed arrival count in every window (`step0l_run.log`: minimum 0.95, maximum 1.01). A simulation described in the script's header shows the correction removes most but not all of the bias: it recovers the short and overnight shares to within about 3 percentage points (`notes/recovery_results_2026-10-03.json`, 'fix:casino_classifier'), but stays longer than about a week stay under-counted, so the "5+ nights" bin is only weakly identified. W4 and P5 are the same calendar week seen by two sources (86% of the ADS-B private aircraft also appear in the OpenSky sample, `results/tables/casino_plane_same_week_overlap.csv`), so each of their rows counts half; low-coverage OpenSky rows count half as well.

### 5.3.2 Fourteen labeling functions

A labeling function is a small rule that votes "casino trip", "not a casino trip", or abstains. Writing many such rules, which may be noisy and may conflict, instead of labeling visits by hand is called data programming [7], and it is the basis of the Snorkel system [8]. The rules below were written by looking at how often each one fires in the pooled sample, never at any market or gaming number (header of `src/step0l_casino_plane_model.py`). "Share" is the fraction of the 7,988 training visits on which the rule fires (`results/tables/casino_plane_lf_summary.csv`). "Likelihood ratio" is what the fitted label model (next section) makes of that vote (`data/casino_plane/label_model_dawid_skene.csv`): above 1 supports "casino trip", below 1 argues against it, and 1.00 means the model ignores the rule.

| # | Rule (votes ...) | Fires on | Likelihood ratio |
|---|---|---:|---:|
| 1 | for: long-range or large-cabin jet | 26.3% | 24.0 |
| 2 | for: international arrival (origin abroad, or non-US registration) | 2.9% | 12.8 |
| 3 | for: registered to a trust, an individual, or an "N12345 LLC" shell | 12.2% | 4.55 |
| 4 | for: registered to a casino operator | 2.8% | 3.53 |
| 5 | for: came from 1,000 km or more away | 13.3% | 3.38 |
| 6 | for: arrives up to 3 days before or during a "high" whale-draw event | 19.6% | 1.86 |
| 7 | for: arrives Thursday to Saturday (local time) | 45.5% | 1.25 |
| 8 | for: stays 1 to 4 nights (at least 10 hours) | 51.5% | 1.19 |
| 9 | for: fractional or charter operator (by name or call-sign prefix) | 18.3% | 1.00 (switched off) |
| 10 | against: stays 5 or more nights (based, stored, in maintenance) | 1.5% | 1.00 |
| 11 | against: same calendar day or under 10 hours (day trip) | 47.0% | 0.79 |
| 12 | against: registered in Nevada (based here; silent for casino operators) | 7.8% | 0.32 |
| 13 | against: flight school, government or military registrant | 1.1% | 0.06 |
| 14 | against: air-tour, cargo, airline or air-ambulance operator | 2.5% | 0.02 |

The event rule fires only for the two ADS-B weeks with a "high" event (W2 and W5): the CES weeks are rated "medium", and no OpenSky window contains a "high" event. A rule can only be as good as its inputs: the registry is today's snapshot, and the 16 hand-made visits used to check the rules (`notes/recovery_results_2026-10-03.json`, 'fix:casino_classifier') test their logic, not their accuracy.

### 5.3.3 The label model

Fourteen rules disagree often, and nobody can say in advance which to trust. The model of Dawid and Skene [9] was built for this situation: several observers each report a category for the same item, the true category is never seen, and the model estimates every observer's error pattern and every item's true-category probability together with the EM algorithm. Snorkel's label model works in the same spirit, estimating how much to trust each rule "without access to ground truth" [8]. Here each "observer" has a table of P(response | class); for each visit the model returns a posterior probability of "casino trip", called `q`. Three points of care matter.

**1. Rules that read the same fact are merged into one observer.** The model assumes the observers' responses are "independent, given the true response" [9]. Rules that read the same fact are not: the 1-to-4-night rule and the day-trip rule correlate at -0.91 within a class. The 14 rules are therefore merged into 7 annotator groups (stay length, weekday, cabin size, registry, event, origin, negative operator type). Across groups the strongest within-class correlation is 0.29 (Thursday-to-Saturday arrival against event week), and none of the 80 cross-group pairs exceeds 0.3 (`results/tables/casino_plane_lf_pair_dependence.csv`).

**2. Plain EM found the wrong cluster.** Without ground truth the likelihood has several solutions. Dawid and Skene note that it "remains unchanged for any relabelling" of the classes, that EM "is only guaranteed to converge to a local maximum", that it is "advisable to repeat the algorithm for several different sets of starting values", and they suggest preferring solutions in which observers are more likely to record the true class than a wrong one [9]. Here plain EM latched onto the strongest cluster in the data, Nevada-registered local aircraft, instead of casino trips (last row of the sensitivity table below). The fix is a **monotone constraint**: a response written to vote "casino" may not be less likely under "casino" than under "not casino", and the reverse for "against" votes. In the spirit of Dawid and Skene's own suggestion, it uses the direction each rule was written to point.

With the constraint, EM reaches the same solution from every starting point tried (script header). It converged in 811 iterations (largest change 1.0e-8) to a class prior of 0.461. Across the eleven leave-one-window-out refits the prior ranges from 0.420 (W2 held out) to 0.473 (P3 held out) (`results/tables/casino_plane_lowo_label_model_folds.csv`).

**3. What the model concludes.** The likelihood ratios in the table above show that the labels are driven by aircraft size (24.0), international arrival (12.8), owner type (4.55), casino-operator registration (3.53) and distance (3.38). Stay length (1.19 and 0.79) and weekday (1.25) carry little. The script's header gives the reason: an unsupervised model can only learn a rule's reliability from how it co-varies with the others, and those two rules barely do. The charter and fractional rule is switched off by the constraint (ratio 1.00): such aircraft drop passengers and fly on, so their own stays are short (median 2.6 hours against 15.3 hours for the rest, script header), the opposite of what the stay-length rule assumes. Rank agreement with a plain vote count (positives minus negatives) is 0.747 (`step0l_run.log`).

Two safeguards were tried and rejected. Capping how much evidence any one annotator may contribute stopped EM from maximizing a likelihood and made the class prior swing between 0.09 and 0.41 depending on the cap. Giving each window its own class prior made the latent class collapse onto the event-week rule.

| Label-model variant | Class prior P(casino) | Rank agreement with default | Mean q: long-range jets | midsize jets | 1-4 night stays | same-day stays |
|---|---:|---:|---:|---:|---:|---:|
| **Default: monotone constraint, evidence unbounded** | **0.461** | 1.000 | 0.957 | 0.334 | 0.501 | 0.401 |
| Evidence capped at 10x per annotator | 0.411 | 0.995 | 0.886 | 0.288 | 0.455 | 0.346 |
| Evidence capped at 5x | 0.257 | 0.990 | 0.664 | 0.141 | 0.302 | 0.193 |
| Evidence capped at 3x | 0.091 | 0.875 | 0.257 | 0.044 | 0.120 | 0.054 |
| Monotone constraint off (plain EM) | 0.393 | 0.908 | 0.918 | 0.223 | 0.443 | 0.315 |

(`results/tables/casino_plane_label_model_sensitivity.csv`; rank agreement is the Spearman correlation of `q` with the default's.) The ranking of visits is stable across variants (rank agreement 0.875 or higher), but the **level** is not identified: the fraction of private visits called casino trips ranges from 9% to 46% depending on a safeguard that no data can test. Every absolute propensity in this section is therefore an index weight, not a probability.

![The 14 labeling functions: coverage and what the label model concludes](../../results/plots/casino_plane_labeling_functions.png)

### 5.3.4 Classifiers and calibration

Two small models learn to reproduce `q` from the five facts the FAA counts also contain. One is an L2-regularized logistic regression (C = 1); the other is a shallow gradient-boosted-tree model (depth 2, 60 trees, learning rate 0.1) [10]. Both come from scikit-learn [11]. The inputs are airport, aircraft class, arrival weekday (Pacific time), stay-length bin (same day, 1-4 nights, 5+ nights) and flight type (domestic, or foreign-to-US, one of the TFMSC arrival types [1]): 3 x 5 x 7 x 3 x 2 = 630 cells. Each visit enters training twice, once as "casino" with weight w*q and once as "not casino" with weight w*(1-q), where w is its censoring and coverage weight, so the uncertainty of the labels is kept rather than rounded away. Hyper-parameters were fixed in advance, not tuned.

A classifier's raw scores are not always probabilities. Each model's output is therefore passed through a Platt sigmoid [12], and the calibrator is fitted on out-of-sample predictions only, from an inner leave-one-window-out over the other ten windows, because a calibrator fitted on the classifier's own training data would be biased [13]. In practice both models were already calibrated out of sample (expected calibration error about 0.007), so recalibration changes nothing material. The ensemble's Brier score is 0.01797 with Platt scaling, 0.01801 with isotonic regression [14] and 0.01800 for the raw logistic model (script header). Platt scaling is kept because it has two parameters; isotonic regression can correct any monotone distortion but is "more prone to overfitting" [15]. The propensity used downstream is the average of the two calibrated models.

### 5.3.5 Validation protocol: leave one window out

For each of the 11 windows, the label model, both classifiers and their recalibration are refitted without that window and scored on it against the label model's posterior for that window. One extra fold holds out W4 and P5 together. Scores are:

- the **Brier score**, the mean squared difference between the predicted probability and the outcome [16][17], against the soft label `q`, and the **skill** relative to a constant guess (1 minus the ratio of the two Brier scores);
- cross-entropy (log-loss);
- the area under the ROC curve (**AUC**) against the hard label (`q` of 0.5 or more);
- the **expected calibration error (ECE)**, the visit-weighted average gap between mean prediction and mean label across ten equal-width probability bins [18], plus the reliability table itself.

Three baselines are scored the same way: a constant guess, the class mean (each aircraft class's average label), and the a-priori weights described next. The results are in section 8.6.

### 5.3.6 Propensity tables and the monthly index

Final models fitted on all eleven windows give the propensity table `data/casino_plane/type_propensity.csv`: 1,512 rows, which are the 630 private-capable cells plus 882 gated cells fixed at zero. Every cell has a delete-one-window jackknife standard error (median 0.084, maximum 0.259 over the 630 private-capable cells): leaving one sample week out moves a cell by about that much.

An **a-priori** table on the same grid (`type_propensity_apriori.csv`) uses expert constants that are never fitted to any data: class base (long-range 0.50, large 0.40, midsize 0.30, light 0.15, turboprop 0.08) times weekday (Thursday and Friday 1.2, Saturday 1.1, Sunday, Monday and Wednesday 0.8, Tuesday 0.7) times stay (same day 0.35, 1-4 nights 1.5, 5+ nights 0.25) times foreign arrival 1.3 times airport (LAS 1.0, HND 0.9, VGT 0.7), clipped at 0.95. The script's header says these constants were written down before any classifier output was seen. The project has no commit history that could prove the order, so that is a statement of procedure, not an audited fact (verifier note, 'verify:casino_classifier#1' in `notes/recovery_results_2026-10-03.json`).

The **monthly index** multiplies the 59,937 FAA TFMSC arrival rows for the five private-capable classes at LAS, HND and VGT by the propensity (averaged over the three stay-length bins with the sample's own mix) and sums over each month. It comes in four families: learned (`casino_jet_index`), learned multi-night (`casino_jet_index_multinight`: arrivals times the dwell model's share of 1-4 night stays times the learned propensity of the 1-4 night bin), and the same two with a-priori weights (`_apriori`, fixed 45/45/10 stay mix). Each family has a level, a year-over-year percentage change (`_yoy`), and that change minus the national control `natl_control_yoy` (`_excess_natl`). That gives 12 numeric columns over 140 months, 2015-01 to 2026-08 (`data/casino_plane/casino_jet_index_monthly.csv`; column meanings in `data/casino_plane/data_dictionary.csv`).

Each column carries a `__public` date. It follows the "live" TFMSC convention of Sleeve B(i): the first trading day of the next month, as if live ADS-B counts stood in for TFMSC. The excess columns also wait for the national control, which OPSNET finalizes about 20 days after month end [19]. The FAA posts TFMSC itself only "within 31 days after the end of the month" [1], so the live timing is an assumption (HANDOFF's Sleeve B note), not something the FAA files deliver; the conservative alternative is `tfmsc_conservative_public`. The national control comes from FAA OPSNET [20].

**Look-ahead, stated plainly.** The learned weights come from weeks in 2019 and 2023-24, so every learned index month before 2024-12 is computed with weights that saw its own future. Only the a-priori columns, and months after the last training week, are free of that. The file flags every month, and section 8.6 gives the counts. A learned-weight result on development months is therefore optimistic by construction, and the a-priori family is the no-look-ahead robustness check.

---

## 6. Factor Library & Correlation Sweep

*(replaces THESIS.md section 6; the factor library itself stays described in section 2.2)*

**In short.** The sweep (`results/checkpoint_sweep.md`) screened 34,830 combinations of a signal, a target and a lead, of which 31,758 are testable. 1,103 pass a false-discovery filter and a sign-stability check. But 1,094 of the 1,103 are against Nevada gaming-report numbers that nobody can trade, 85%† involve slow-moving series that break the tests' independence assumption, and only 9 are against tradeable returns. The two jet-traffic survivors among those 9 have the opposite sign to the hypothesis. Every row is labeled data-mined, nothing from the sweep enters the primary specification, and an independent review of the GPU run is still outstanding (independent review: [PENDING]).

### 6.1 What the sweep is for, and what it is not

The sweep (`src/step5_correlation_sweep.py`, engine `src/lib/sweep.py`) asks one broad question: of everything we could measure, what moves with Las Vegas gaming results or with the hedged casino-stock return, and with what lead? It was pre-registered as exploratory (`notes/ANALYSIS_PLAN.md`: "Step 5", the "OWNER DIRECTIVE - VEGAS FOCUS" category tags, and the "GPU SWEEP PASS" that fixed 100,000 permutations per cell), and its own output says so: all 34,830 rows of `results/tables/corr_sweep.csv` carry `data_mined = True`. It is a screening tool. It cannot promote anything to the primary specification, which stays the HANDOFF sleeves A, B_live and C20.

The caution is standard. Harvey, Liu and Zhu argue that, given hundreds of tested factors, "it does not make any economic or statistical sense to use the usual significance criteria for a newly discovered factor, e.g., a t-ratio greater than 2.0", and that a new factor needs "a t-ratio greater than 3.0" [21]. Bailey and López de Prado add: "Not controlling for the number of trials involved in a particular discovery leads to over-optimistic performance expectations" [22]. Both apply here. A sweep survivor that ever became a trading rule would be a variant (`primary = False` in `results/runs.csv`) and would be reported with the size of the search behind it, up to the 31,758 testable cells, in its Deflated Sharpe Ratio trial count.

### 6.2 Design

The grid is 215 signals x 18 targets x 9 lags = **34,830 cells**. A *signal* is a monthly series, a *target* is what it is compared with, and *lag k* pairs the signal in month t-k with the target in month t. So k > 0 means the signal leads, and k < 0 means it was measured after the target month (kept as a placebo check; such cells cannot be traded). The lags run from -2 to +6 months. Each signal has one of five categories, assigned by the owner's Vegas-focus rule (`notes/ANALYSIS_PLAN.md`; the per-signal basis is in `results/tables/corr_sweep_factor_categories.csv`):

| Category | What is in it | Signals | Cells | Testable (N of 12+) |
|---|---|---:|---:|---:|
| `vegas_jets` | the 13 aviation columns of `data/model_data.csv` (FAA OPSNET and TFMSC [20][23]) | 13 | 2,106 | 1,963 |
| `vegas_demand` | LVCVA tourism indicators (24) [24] and Harry Reid airport traffic (38) | 62 | 10,044 | 9,090 |
| `macro_wealth` | FRED macro series [25], luxury, hotel and private-aircraft-maker stocks, TSA volumes, Bitcoin | 58 | 9,396 | 8,683 |
| `market_control` | the core casino tickers, gaming REITs, Asian FX and equity indices, other market tickers | 53 | 8,586 | 8,054 |
| `draw_away` | Macau gaming revenue (2), Macau-exposed and regional casino stocks (14), online gambling (13) | 29 | 4,698 | 3,968 |
| **All** | | **215** | **34,830** | **31,758** |

(Counts from `results/tables/corr_sweep.csv`. The `vegas_gaming` category named in the plan is empty by construction: Nevada's gaming prints are targets here, not signals. The six core tickers MGM, WYNN, RRR, BYD, CZR and LVS are filed under `market_control`, because correlating, say, MGM's own return with a hedged return built partly from MGM is circular at lag 0. Seven library columns that are empty at source - hotel and motel occupancy, Macau visitors and the Macau VIP and mass revenue split, and Nevada's mobile-sports share - were dropped before the sweep.)

The 18 targets are of two kinds:

- **13 descriptive targets**, report numbers that cannot be traded directly: six Strip gaming year-over-year measures (baccarat handle and win, slot handle and win, non-baccarat table handle, total Strip win; Nevada Gaming Control Board data [26]), the baccarat "hold luck" (actual minus expected hold), and six "surprise" versions of the gaming measures (the year-over-year change minus its own trailing 12-month mean, using past months only). A `_yoy` column is a percentage change against the same month a year earlier (`docs/data/model_data.md`).
- **5 tradeable targets**, hedged returns: an equal-weight MGM and WYNN basket minus an equal-weight RRR and BYD hedge, over (a) the Sleeve A window (entry after the OPSNET release, exit after the NGCB release, close-to-close), (b) the same window for MGM alone against the same hedge, (c) for WYNN alone, (d) the window from the close before an NGCB release to the close after it, and (e) the next calendar month.

**No look-ahead.** For tradeable targets a cell is used only if the signal was already public at the target's decision time (day resolution, same-day allowed), so signals measured after the decision are dropped. That turns 9,675 tradeable cells into 6,980 testable ones; no tradeable cell exists at a negative lag. Descriptive targets are never gated and carry the note "descriptive, not tradeable". COVID months (2020-03 to 2022-06) are excluded from every correlation. Testable cells have N between 12 and 78 months (median 64†).

**Development boundary (D20).** The whole window used - a signal's own publication date, a descriptive print's release date, a trade's entry and exit - must be on or before 2024-12-31. The final run dropped **170** items as `straddles_holdout` (`results/checkpoint_sweep.md`): 140 signal values whose publication date falls in 2025 although their month is 2024 or earlier (for example `excess_natl` for 2024-12, public 2025-01-21, because OPSNET comes out about 20 days after month end [19]), 26 descriptive-target cells (the 2024-11 and 2024-12 prints for 13 targets, released 2025-01-10 and 2025-01-30), and 4 tradeable-target rows (entry in 2024, exit in January 2025). An earlier run counted 146; the factor library was rebuilt in between with corrected, later public dates (`docs/results/correlation_sweep.md`).

### 6.3 What is computed for every cell

1. **Correlations.** Pearson r and Spearman rho, with N. Cells with N below 12 are logged, but they are not counted among the 31,758 testable cells, the survivors or the chance-expected count.
2. **Analytic p-value.** A two-sided test that the correlation is zero (SciPy). It tests "the null hypothesis that the distributions underlying the samples are uncorrelated and normally distributed" [27], so it is built for normal data and, like any such test, treats the N pairs of months as independent draws (section 6.4.3).
3. **Permutation p-value.** The target's months are shuffled at random 100,000 times, r is recomputed each time, and p = (1 + the number of shuffles with |r*| at least |r|) / 100,001. That (b + 1) / (m + 1) form is a valid p-value when permutations are randomly drawn, and it is never zero [28]. The smallest possible value is 1.0e-5. It drops the t-test's normality assumption but not its independence: a permutation test makes "no assumptions other than that the observations are independent and identically distributed under the null hypothesis" [28]. To save compute, the random orderings are drawn once per group of cells with the same N (63 groups) and shared by the cells in the group (`src/lib/sweep.py`). On our reading of the code that leaves each cell's p-value valid but makes the Monte Carlo errors of cells in one group correlated.
4. **Block-bootstrap interval.** A 90% confidence interval for r from 2,000 moving-block resamples with 6-month blocks and seed 42 [29]. Blocks keep short-range dependence that a plain bootstrap would destroy.
5. **Split-half sign check.** r is recomputed in 2016-2019 and in 2022-2024 (COVID months excluded, at least 8 months in each half; typically 36 and 27 months†). A cell passes if the two signs agree. This is a sign check, not a significance test, and the second half starts with the 12 COVID base-effect months of D21, whose year-over-year values are distorted by the depressed year before them.
6. **Benjamini-Hochberg q-value.** The step-up procedure of Benjamini and Hochberg [30], computed **once over the whole table**, not per category or per target. Two families are reported on purpose. `q_bh` uses the 31,995 cells with N of 4 or more and a computable Pearson p; `q_bh_perm` uses the 31,758 cells with N of 12 or more. Running the analytic procedure on the 31,758 cells instead gives 2,342 q-passers and 1,107 survivors rather than 2,333 and 1,103 (`docs/results/correlation_sweep.md`, which we reproduced†), so the choice changes no conclusion. A **survivor** is a cell with q below 0.10 and a same-signed split-half.

What does BH guarantee? Its proof covers "independent test statistics" [30]. Benjamini and Yekutieli extended it to statistics with "positive regression dependency", and for "all other forms of dependency" a "simple conservative modification" is needed [31]. The sweep's statistics are dependent in ways nobody has characterized (every target appears in many rows, signals are related, neighboring lags overlap), and the conservative modification was not applied. The q-values here are therefore a ranking and screening device, not a calibrated false-discovery rate. They also help less than they appear to, for the reason in section 6.4.3.

### 6.4 Results

#### 6.4.1 The counts

| | Analytic (t-test) | Permutation |
|---|---:|---:|
| Testable cells | 31,758 | 31,758 |
| Cells with p below 0.05 | 4,995 | 4,998 |
| Expected by chance alone if every true relationship were zero (5%) | 1,588 | 1,588 |
| Cells with q below 0.10 | 2,333 | 2,322 |
| ... and a same-signed split-half (**survivors**) | **1,103** | **1,102** |
| Pass both tests, before / after the split-half filter | 2,263 / 1,074 | |
| Pass one test only, before / after the split-half filter | 70 analytic, 59 permutation / 29, 28 | |
| Survivors whose 90% block-bootstrap interval excludes zero | 917 of 1,103 (83%) | |
| Cells at the permutation floor p = 1.0e-5 | 290 | |

(`results/checkpoint_sweep.md`, `results/tables/corr_sweep.csv`; every figure in this table reproduces from the CSV†.) The expected-by-chance count holds whatever the dependence between tests. Observed hits are about three times chance. The two p-values agree almost perfectly (rank correlation 0.9997): a free shuffle treats months as independent, exactly as the t-test does, so the permutation run confirms the t-test arithmetic but cannot repair a dependence problem [28]. The 290 cells at the floor all share `q_bh_perm` = 0.0011 (1.0e-5 x 31,758 / 290), so the permutation q cannot rank them against each other.

The split-half filter removes 1,230 of the 2,333 q-passers (53%). BH at q = 0.10 tolerates an expected 10% of false discoveries among the rejections, up to about 233 of the 2,333 if its assumptions held. They do not hold, so the true share is probably higher. Rank correlations are in the same table, and only 576† testable cells have a Spearman q below 0.10, against 2,333 for Pearson: the rank-based view is far less generous.

#### 6.4.2 All of the excess sits on report numbers, none on returns

| Target type | Testable cells | p below 0.05 | Expected by chance | Survivors |
|---|---:|---:|---:|---:|
| Descriptive (13 gaming-report targets) | 24,778 | 4,786 (19.3%)† | 1,239 | 1,094 |
| Tradeable (5 hedged returns) | 6,980 | 209 (3.0%)† | 349 | 9 |

On tradeable returns the sweep finds *fewer* nominal hits than chance would give. Everything above chance is on the gaming prints. Of the 1,103 survivors, 313 are at negative lags (signal measured after the target) and 203 at lag 0, leaving 587 in which the signal leads (`docs/results/correlation_sweep.md`).

#### 6.4.3 Why the report-number hits are weak evidence: persistence

Both p-values treat each month as an independent draw, and the permutation test says so openly [28]. Many series in the library are not. Price and index series (stocks, currencies, CPI and other macro indices) are the most persistent. Their levels barely change from one month to the next (median lag-1 autocorrelation 0.95†), and their year-over-year changes are 12-month changes of an accumulating level, so adjacent values share 11 of their 12 monthly changes (0.87†); only their monthly returns are not persistent (-0.10†). The "surprise" targets are built from a trailing 12-month average, so adjacent months again share 11 of 12 averaged values, and the average still contains COVID-era swings. Flow series such as gaming revenue and aircraft counts compare a month with the same month a year earlier, so adjacent year-over-year values share no month, and they are less persistent. Autocorrelation "can complicate statistical inference in correlation analyses", and the usual remedies are to adjust the degrees of freedom of the test or to remove the autocorrelation first [32]. On development months with COVID removed, the lag-1 autocorrelation (the correlation of a month with the one before) behaves as follows†:

| Group | Median lag-1 autocorrelation |
|---|---:|
| Signals, `vegas_jets` (13) | 0.22 |
| Signals, `vegas_demand` (62) | 0.59 |
| Signals, `market_control` (53) | 0.78 |
| Signals, `draw_away` (24 with enough data) | 0.88 |
| Signals, `macro_wealth` (58) | 0.91 |
| Targets, six plain gaming year-over-year measures | 0.14 |
| Targets, six "surprise" gaming measures | 0.69 (range 0.20 to 0.82) |

Of the 210 signals for which it can be computed, 90 (43%) have a lag-1 autocorrelation of 0.8 or more. Survivors cluster where persistence is high. The share of testable cells that survive is 1.9% for signals with autocorrelation below 0.5, 2.6% between 0.5 and 0.8, 5.1% between 0.8 and 0.9, and 5.4% at 0.9 or above†. And 723 of the 1,103 survivors (66%) are against a "surprise" target†. Taken together, 940 of the 1,103 survivors (85%)† involve a signal with lag-1 autocorrelation of 0.8 or more, a "surprise" target, or both (499 involve both).

Two persistent series can show a large correlation because they share a trend or a COVID shock, not because one drives the other, and the sweep cannot tell the two apart. The block bootstrap is a partial check (917 of 1,103 survivors keep an interval that excludes zero), but a 6-month block cannot represent persistence that lasts for years. Fixes exist: a block or circular-shift permutation that keeps each series' memory, or autocorrelation-consistent standard errors [33]. Neither has been run on the full grid. Until one is, the survivor counts overstate the evidence, and 186 of the 1,103 survivors already fail the bootstrap check.

#### 6.4.4 Survivors by category

| Category | Testable | q below 0.10 (analytic) | + split-half | Distinct signals | q below 0.10 (permutation) | + split-half | With bootstrap interval excluding zero† | On tradeable targets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `draw_away` | 3,968 | 276 | 109 | 16 | 285 | 117 | 86 | 0 |
| `macro_wealth` | 8,683 | 871 | 469 | 39 | 871 | 469 | 383 | 3 |
| `market_control` | 8,054 | 470 | 268 | 34 | 479 | 271 | 219 | 4 |
| `vegas_demand` | 9,090 | 588 | 149 | 25 | 562 | 138 | 124 | 0 |
| `vegas_jets` | 1,963 | 128 | 108 | 12 | 125 | 107 | 105 | 2 |
| **All** | **31,758** | **2,333** | **1,103** | **126** | **2,322** | **1,102** | **917** | **9** |

(`results/checkpoint_sweep.md`; the two right-hand columns recomputed†.) `draw_away` and `vegas_demand` survive only against descriptive targets.

#### 6.4.5 The jets: the thesis question

The `vegas_jets` category holds the primary data: Vegas private-aircraft counts from OPSNET and TFMSC, with and without the national control. 108 of its 1,963 testable cells survive, and 106† of them are against gaming prints. 79† of the 108 have a positive sign, the direction the hypothesis predicts. The heatmap below shows the pattern for total Strip win: the business-jet and long-range columns light up at lag 0 and mostly fade at longer leads. That reproduces HANDOFF's finding that jet traffic moves with gaming volume in the same month, now across a wider net. It is a same-month relationship, useful for nowcasting the gaming number but not by itself a trading signal: Step 1 found no reliably detectable stock-price reaction to the numbers in the release on its primary window, a close call and not a clean null (section 8.1).

![Vegas-jets signals against Strip total win growth (descriptive target), Pearson r by lag](../../results/plots/corr_sweep_vegas_jets_strip_total_win_yoy.png)

On tradeable targets the picture changes. Only 2 of the 108 survive: `bizjet_yoy` and `bizjet_excess_natl` against next month's hedged return at lag 1, with a **negative** sign (r = -0.36 and -0.35). More business-jet traffic goes with a *lower* next-month return of MGM and WYNN against RRR and BYD, the opposite of the hypothesis. They are 2 of the 442 testable jets-versus-tradeable cells, and only 15 of those 442 (3.4%) have a permutation p below 0.05, fewer than the 22 that chance alone would give (`docs/results/correlation_sweep.md`).

![Vegas-jets signals against the Sleeve A hedged return (tradeable target), Pearson r by lag](../../results/plots/corr_sweep_vegas_jets_hedged_sleeveA.png)

The relationship closest to the pre-registered Sleeve A is the raw `excess_natl` signal against the Sleeve A window return `hedged_sleeveA` at lag 0 (N = 75): r = +0.199, analytic p = 0.087, `q_bh` = 0.41, 90% bootstrap interval -0.002 to +0.370. The sign is right and the evidence is not significant. All 12 lag-0 cells that pair the three pre-registered signal columns (`excess_natl`, `longrange_excess_natl`, `lr_share_chg`) with the four tradeable targets that exist at lag 0 are positive, between +0.081 and +0.252†. The best, `excess_natl` against `hedged_sleeveA_mgm`, has p = 0.029 and `q_bh` = 0.23†. This sweep correlates raw signals, not the z-scored sleeve rule, so it is context, not a test of the sleeves. [PENDING: sleeve A, B_live and C20 results from Steps 2-4 on real data.]

#### 6.4.6 Online-gambling draw-away factors

The owner asked for online gambling as a "draw-away" factor, a substitute for visiting Las Vegas. Thirteen series are in the sweep, all in `draw_away`: New Jersey's online casino and sports-wagering results [34], which the state compiles from its licensees' "Monthly Internet Gross Revenue Report" and "Monthly Sports Wagering Tax Return" [34], and three American Gaming Association quarterly series for the U.S. [35]. They come from the merged factor library (`data/factors_monthly.csv`, `online_*` columns) and were swept once, not twice (`docs/DECISIONS.md` D35, the correlation-sweep entry). Eleven are testable. A survivor is a cell with q below 0.10 and a same-signed split-half.

| Signal | Testable cells | Median N | Survivors (analytic) | Survivors (permutation) | Smallest p (permutation) |
|---|---:|---:|---:|---:|---:|
| `online_nj_total_gaming_rev` | 151 | 68 | 8 | 10 | 0.00075 |
| `online_nj_igaming_win` | 151 | 68 | 6 | 9 | 0.0028 |
| `online_nj_online_share_of_total_win` | 151 | 68 | 6 | 9 | 0.00094 |
| `online_nj_igaming_win_yoy` | 151 | 62 | 5 | 2 | 0.0048 |
| `online_nj_casino_win` | 151 | 68 | 2 | 2 | 0.0013 |
| `online_nj_online_sports_handle` | 151 | 43 | 0 | 1 | 0.0040 |
| `online_nj_sports_wagering_rev` | 151 | 45 | 0 | 0 | 0.013 |
| `online_nj_online_sports_handle_yoy` | 151 | 31 | 0 | 0 | 0.015 |
| `online_us_igaming_rev_q` | 110 | 12 | 0 | 0 | 0.0018 |
| `online_us_sports_betting_rev_q` | 110 | 12 | 0 | 0 | 0.00017 |
| `online_us_online_share_q` | 110 | 12 | 0 | 0 | 0.00084 |
| **All 11** | | | **27** | **33** | |

(`results/checkpoint_sweep.md`. Two further series, `online_nj_online_sports_revenue` and its year-over-year change, have under 12 usable months and are logged but not tested.) All 27 analytic and 33 permutation survivors are against descriptive Nevada targets, 23 of the 27 against the slot-handle "surprise"†, and 21 of the 27 are negative†. None is against a tradeable return. The online-gambling series trend strongly upward: New Jersey internet gaming win averaged $16.4 million a month in 2016 and $198.9 million in 2024 (`data/factors_monthly.csv`†), and the AGA reports online gaming revenue (iGaming plus online sports betting) up 19.3 percent on the year in Q1 2024 [35]. The slot "surprise" target is distorted by COVID base effects. A shared trend therefore explains the survivors at least as easily as substitution, and the sweep cannot tell the two apart.

The three AGA series are quarterly figures repeated on the quarter's three months (`data/factor_catalog.csv`), so their N of 12 months holds about four independent quarters, and they can never pass the split-half rule. The best online cell on a tradeable target, `online_us_igaming_rev_q` against `hedged_next_month` at lag 4 (r = -0.77, N = 12, `q_bh` = 0.059, `q_bh_perm` = 0.063), therefore cannot be a survivor. The other 82 of the 109 `draw_away` survivors come from 11 Macau and regional-casino series; none is against a tradeable target. [PENDING: the parameter-free online-share offset variant `inperson_scaled` (D39) is part of the Steps 2-4 runs and has no results yet.]

#### 6.4.7 The top ten, and why none is a discovery

The first ten rows of `results/tables/corr_sweep_top.csv`, ranked by |r|:

| Signal | Target (descriptive) | Lag | N | r | `q_bh` | `p_perm` | `q_bh_perm` | 90% bootstrap interval |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `lvcva_strip_gaming_revenue_yoy` | `strip_total_win_yoy` | 0 | 42 | +1.000 | 7.2e-78 | 1.0e-5 | 0.0011 | +1.00 to +1.00 |
| `lvcva_clark_county_gaming_revenue_yoy` | `strip_total_win_yoy` | 0 | 42 | +0.960 | 1.3e-19 | 1.0e-5 | 0.0011 | +0.94 to +0.98 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_handle` | -2 | 63 | -0.853 | 7.5e-15 | 1.0e-5 | 0.0011 | -0.93 to -0.44 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_win` | -2 | 63 | -0.849 | 1.2e-14 | 1.0e-5 | 0.0011 | -0.93 to -0.38 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_handle` | -1 | 65 | -0.820 | 3.9e-13 | 1.0e-5 | 0.0011 | -0.92 to -0.38 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_win` | -1 | 65 | -0.816 | 5.7e-13 | 1.0e-5 | 0.0011 | -0.92 to -0.31 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_handle` | 0 | 66 | -0.815 | 4.2e-13 | 1.0e-5 | 0.0011 | -0.91 to -0.41 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_win` | 0 | 66 | -0.802 | 2.4e-12 | 1.0e-5 | 0.0011 | -0.91 to -0.31 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_handle` | 1 | 65 | -0.778 | 7.7e-11 | 1.0e-5 | 0.0011 | -0.90 to -0.38 |
| `extra_cpi_all_urban_yoy` | `surprise_slot_win` | 1 | 65 | -0.770 | 1.8e-10 | 1.0e-5 | 0.0011 | -0.91 to -0.31 |

The first two rows are data checks. The LVCVA executive summary "reflects tourism data from several agencies including ... the Nevada Gaming Control Board" [24], so its Strip gaming revenue is almost certainly the NGCB figure republished. An r of 1.000 over 42 months says that two separate parses of the same numbers agree (our NGCB PDF parser and the LVCVA table), which is reassuring for the pipeline and says nothing about Las Vegas. The Clark County total contains the Strip. Rows 3 to 10 pair consumer-price inflation (the FRED series CPIAUCSL, "Consumer Price Index for All Urban Consumers: All Items in U.S. City Average" [25]), a very persistent series, with slot "surprise" targets whose trailing average contains COVID-era swings. Four of the eight are at negative lags, with inflation measured after the target month. The top of any |r| ranking is dominated by near-duplicates, trending macro levels and untradeable cells, which is why the ranking is shown and not used.

#### 6.4.8 Survivors on tradeable targets

Only the five hedged returns could be traded, and only 9 of the 1,103 survivors are against them. Each passed the look-ahead gate. Lag 0 pairs a signal and a target from the same calendar month, so a lag-0 hit may be co-movement and not a lead. The first eight also pass the permutation filter; the ninth has `q_bh_perm` = 0.1006.

| Signal | Category | Target | Lag | N | r | `q_bh` | `p_perm` | 90% bootstrap interval |
|---|---|---|---:|---:|---:|---:|---:|---|
| `mkt_DX-Y_NYB_mret` (ticker DX-Y.NYB, monthly return) | market_control | `hedged_next_month` | 4 | 72 | +0.377 | 0.028 | 0.0011 | +0.20 to +0.54 |
| `mkt_VIX_mret` (ticker ^VIX, monthly return) | market_control | `hedged_ngcb_window` | 0 | 76 | -0.373 | 0.024 | 0.0018 | -0.58 to -0.09 |
| `bizjet_yoy` | vegas_jets | `hedged_next_month` | 1 | 75 | -0.361 | 0.034 | 0.0014 | -0.50 to -0.25 |
| `bizjet_excess_natl` | vegas_jets | `hedged_next_month` | 1 | 75 | -0.353 | 0.040 | 0.0018 | -0.48 to -0.25 |
| `mkt_JETS_mret` (ticker JETS, monthly return) | market_control | `hedged_ngcb_window` | 0 | 76 | +0.350 | 0.041 | 0.0023 | +0.17 to +0.53 |
| `mkt_vix_fred` (FRED series VIXCLS, level) | macro_wealth | `hedged_sleeveA_mgm` | 5 | 70 | +0.336 | 0.072 | 0.0044 | +0.18 to +0.50 |
| `extra_GD_yoy` (General Dynamics growth) | macro_wealth | `hedged_sleeveA_mgm` | 5 | 68 | -0.328 | 0.090 | 0.0061 | -0.42 to -0.14 |
| `extra_SGD=X_mret` (Singapore dollar return) | market_control | `hedged_ngcb_window` | 0 | 76 | -0.321 | 0.075 | 0.0046 | -0.45 to -0.14 |
| `extra_HLT_yoy` (Hilton growth) | macro_wealth | `hedged_sleeveA_mgm` | 4 | 70 | -0.319 | 0.099 | 0.0074 | -0.45 to -0.18 |

(`results/checkpoint_sweep.md`; ticker descriptions from `data/factor_catalog.csv`.) Four are market-control series, three macro, and two are the wrong-signed jets cells. None was pre-registered, and each is one of 6,980 tested tradeable cells. They are hypotheses for a future pre-registered test and nothing more. Together with the gate result of section 8.1, the sweep points the same way: jet traffic describes Strip gaming activity, and no jets signal with the hypothesized sign survives against a tradeable return in the development sample.

### 6.5 Compute: GPU against CPU

The exact statistics (r, the analytic p-value, the q-values) are always 64-bit on the CPU. Only the two Monte Carlo steps, the bootstrap interval and the permutation p-value, run on the GPU (an NVIDIA Quadro P1000 with 4 GB, `results/tables/compute_benchmark_sweep.csv`), in 32-bit arithmetic, through CuPy [36]. The 32-bit choice follows the project's compute plan (`notes/ANALYSIS_PLAN.md`, "Compute plan v2", and section 7.3), which records that the laptop's GPU runs 64-bit arithmetic much more slowly than 32-bit. If CuPy or the GPU is missing, the code falls back to a memory-safe CPU path.

| Item | Value | Source |
|---|---|---|
| Cells given Monte Carlo statistics on the GPU | 31,758 of 31,758; 0 on the CPU | `results/tables/sweep_timing.csv` |
| Permutations per cell, bootstrap resamples per cell | 100,000; 2,000 | `sweep_timing.csv`; `results/runs.csv` |
| Whole `sweep()` call, final run | **413.0 s** (an identical earlier run took 389.2 s) | `sweep_timing.csv`; `results/runs.csv` |
| Of which GPU Monte Carlo | about 346 to 372 s; about 40 s of set-up and CPU statistics come first | `notes/recovery_results_2026-10-03.json` ('run:gpu-sweep') |
| Same Monte Carlo work on one CPU process (extrapolated) | 3,765 s (about 63 minutes) | `results/tables/compute_benchmark_sweep.csv` |
| Same on three CPU workers (extrapolated) | 2,495 s | `compute_benchmark_sweep.csv` |
| Implied GPU speed-up | 9.1x† on the whole call; 10 to 11x on the Monte Carlo phase alone, 6.7 to 7.2x against three workers | derived from the rows above |
| Measured speed-ups in the benchmark (GPU against one CPU process) | 11.6x (production-shaped pilot), 15.1x (64 cells x 100,000 permutations), 18.3x (2,000 cells x 8,000 permutations), 19.4x (2,000-cell bootstrap), 25.9x (500 cells x 10,000 permutations) | `compute_benchmark_sweep.csv` |
| Peak memory (project cap 4 GB per process) | 2.02 GB committed for the process; 3.35 GB for the process tree during the analytic phase | `recovery_results_2026-10-03.json` |
| Peak GPU memory (4 GB card) | 452 MiB | `recovery_results_2026-10-03.json` |

Read the CPU numbers with care. No full CPU sweep was run; the 3,765 s and 2,495 s are extrapolations from per-element speeds measured on a machine that was busy with other jobs, which makes both backends look slower than they would on a quiet laptop. The benchmark's own extrapolation for the full GPU sweep was 247 s; the real run took 413 s because the laptop was shared and because about 40 s precede the GPU phase. Without the GPU the final sweep, at 100,000 permutations per cell, would have taken roughly an hour on one process; the GPU made it a seven-minute job. To reproduce it: `python -m src.step5_correlation_sweep` (about 7 to 8 minutes with the GPU, under the 4 GB memory guard; best run when few other jobs are active).

Checks on the GPU path, as reported by its builder (`recovery_results_2026-10-03.json`): two complete runs produced bit-identical values in every numeric column of `corr_sweep.csv`. And 40 real cells (survivors, mid-range, null-looking and online-gambling) were recomputed on the CPU in 64-bit arithmetic with 100,000 permutations. N and r were identical (r to 1e-16), and the permutation p-values differed within Monte Carlo error (mean z = +0.17, largest |z| = 2.25, none above 3). A separate verifier reviewed the memory-safe streaming kernels and the GPU-to-CPU fallback (55 tests pass, verdict "pass with notes", 'verify:sweep_stream#1'); that review covers the code, not these results. The independent review of the sweep results is still outstanding: independent review: [PENDING].

### 6.6 What is open

- **The casino-jet index is not in this sweep.** `data/casino_plane/casino_jet_index_monthly.csv` was written after the sweep had read its inputs. The script picks it up automatically on the next run: 12 more `vegas_jets` signals, 227 signals and 36,774 cells in all. Its learned-weight columns carry look-ahead (section 8.6), so first decide whether the sweep should take only the `_apriori` columns. [PENDING: sweep re-run including the casino-jet index.] Until then, three freshness tests in `tests/test_sweep.py` fail only because the published table is older than the new input (72 of 75 pass; all 75 pass with the new file hidden).
- **Dependence-robust p-values** (block or circular-shift permutation, HAC): not done (section 6.4.3).
- **The Step 6 "other signals" variants** in `notes/ANALYSIS_PLAN.md` (control-airport and per-airport Sleeve A, event-weekend whale signal, Chinese New Year interaction, hold luck in dollars, VIX regime filter, nowcast surprise) are separate from this sweep. [PENDING: Step 6 variant runs; no `src/step6_other_signals.py` exists yet.]
- **Independent review of the GPU sweep results:** independent review: [PENDING].
- **Bookkeeping.** `results/runs.csv` holds two step-5 rows for the two identical final GPU runs; de-duplicate when counting trials.

---

## 8.4 Correlation sweep (Step 5, complete)

*(replaces THESIS.md section 8.4; the full account is section 6)*

| Quantity | Value |
|---|---:|
| Cells tested / testable (N of 12 or more) | 34,830 / 31,758 |
| Cells expected to pass p below 0.05 by chance alone | 1,588 |
| Cells that do, by t-test / by permutation test | 4,995 / 4,998 |
| Survivors (q below 0.10 and a same-signed split-half): analytic / permutation / both | 1,103 / 1,102 / 1,074 |
| ... with a 90% block-bootstrap interval that excludes zero | 917 |
| ... against a tradeable (hedged-return) target | 9 |
| Survivors in the `vegas_jets` category / of those, against a tradeable target | 108 / 2 (both with the wrong sign) |
| Online-gambling draw-away survivors (analytic / permutation) | 27 / 33, none against a tradeable target |
| Items dropped as `straddles_holdout` (D20) | 170 |
| Final GPU run | 413.0 s for 31,758 cells x 100,000 permutations |

(`results/checkpoint_sweep.md`, `results/tables/corr_sweep.csv`, `results/tables/sweep_timing.csv`.)

What this means for the thesis:

1. **Jets and gaming prints move together in the same month.** 108 survivors sit in the jets category, 106† of them against gaming prints. That reproduces HANDOFF's contemporaneous correlations and says nothing yet about trading.
2. **Against a tradeable return the sweep finds nothing in the hypothesized direction.** Nine survivors, none pre-registered; the two jets cells have the wrong sign. The pre-registered Sleeve A relationship is positive and not significant (r = +0.199, `q_bh` = 0.41).
3. **The counts overstate the evidence.** 85%† of the survivors involve a persistent series or a "surprise" target, so the tests' independence assumption fails for them (section 6.4.3).
4. **Nothing is promoted.** All 34,830 rows are labeled data-mined. A survivor tested later would be a variant, counted among the trials of the Deflated Sharpe Ratio [22] and held to the overfitting controls of section 7.4. [PENDING: model v1 results.]
5. **Still open.** Independent review of the GPU sweep: [PENDING]. Sweep re-run including the 12 casino-jet index columns: [PENDING].

---

## 8.6 Casino-plane model (Sleeve D candidate)

*(replaces THESIS.md section 8.6; the method is section 5.3)*

**In short.** On weeks it never saw, the calibrated classifier reproduces the label model's probabilities with a Brier score of 0.0180 (skill 0.851 against a constant guess) and an AUC of 0.944 (`results/tables/casino_plane_lowo_metrics.csv`). Those scores are partly circular. Four of the classifier's five inputs also feed the labeling rules, the cabin-size rule dominates the label model, and the average label of each aircraft class alone already reaches skill 0.801. They show a stable mapping from aggregate facts to the rules' consensus, not that the consensus finds gamblers, and no ground truth exists. The index built from the classifier is nearly the raw private-jet count tilted toward large cabins (correlation 0.99† in levels, 0.96† in year-over-year change). It moves with Strip baccarat handle about as the existing long-range-jet signal does (r = 0.386 against 0.418, `results/tables/casino_plane_sanity_correlations.csv`) and adds no clear gain there. Learned weights carry look-ahead for every month before 2024-12; the a-priori version does not. Net-of-cost results for the index are [PENDING: Steps 2-4 on real data].

### 8.6.1 Does the classifier reproduce the labels on weeks it never saw?

Pooled over the 11 held-out windows (7,988 visits), each scored against the label model's posterior for its own window (`results/tables/casino_plane_lowo_metrics.csv`, rows "POOLED"):

| Predictor | Brier score | Skill against constant guess | Log-loss | AUC | ECE |
|---|---:|---:|---:|---:|---:|
| Constant guess | 0.1207 | 0.000 | 0.691 | n/a | 0.0033 |
| A-priori weights | 0.1132 | 0.062 | 0.727 | 0.806 | 0.189 |
| Aircraft-class mean | 0.0240 | 0.801 | 0.468 | 0.909 | 0.0083 |
| Logistic regression, raw | 0.0180 | 0.851 | 0.453 | 0.944 | 0.0072 |
| Logistic regression + Platt | 0.0180 | 0.851 | 0.453 | 0.944 | 0.0072 |
| Shallow GBM, raw | 0.0181 | 0.850 | 0.453 | 0.943 | 0.0069 |
| Shallow GBM + Platt | 0.0181 | 0.850 | 0.453 | 0.943 | 0.0081 |
| **Ensemble of the two (used)** | **0.0180** | **0.851** | **0.453** | **0.944** | **0.0059** |

The Brier score is the mean squared gap between predicted probability and outcome (lower is better); skill is one minus its ratio to the constant guess's. AUC treats a posterior of 0.5 or more as the positive class (35%† of training visits). The a-priori row is not recalibrated to the label model, so its Brier score and ECE mostly reflect a different level (mean prediction 0.27 against a mean label of 0.45) and are not comparable. A constant guess has an AUC of 0.5 inside every window by construction.

The ensemble on each window (`casino_plane_lowo_metrics.csv`):

| Held-out window | Visits | Brier skill | AUC | ECE | Mean label | Mean prediction |
|---|---:|---:|---:|---:|---:|---:|
| P1, Nov 2019 | 693 | 0.851 | 0.960 | 0.012 | 0.396 | 0.405 |
| P2, CES 2019 | 640 | 0.865 | 0.982 | 0.015 | 0.459 | 0.469 |
| P3, Sep 2019 | 633 | 0.845 | 0.932 | 0.015 | 0.410 | 0.421 |
| P4, Apr 2019 | 502 | 0.838 | 0.917 | 0.020 | 0.403 | 0.420 |
| P5, Jul 2024 (twin W4 in training) | 528 | 0.817 | 0.903 | 0.019 | 0.396 | 0.415 |
| W1, CES 2024 | 808 | 0.868 | 0.954 | 0.037 | 0.430 | 0.464 |
| W2, Super Bowl and CNY 2024 | 1,080 | 0.879 | 0.946 | 0.026 | 0.519 | 0.493 |
| W3, Apr 2024 | 366 | 0.868 | 0.933 | 0.038 | 0.409 | 0.445 |
| W4, Jul 2024 (twin P5 in training) | 615 | 0.875 | 0.965 | 0.055 | 0.385 | 0.439 |
| W5, F1 Grand Prix 2024 | 1,043 | 0.790 | 0.925 | 0.065 | 0.561 | 0.496 |
| W6, Oct 2023 | 1,080 | 0.861 | 0.951 | 0.031 | 0.401 | 0.430 |
| W4 and P5 held out together | 1,143 | 0.844 | 0.951 | 0.040 | 0.390 | 0.430 |

Skill runs from 0.790 (the F1 week) to 0.879, with a median of 0.861; AUC runs from 0.903 to 0.982. Holding W4 and P5 out together gives skill 0.844 and AUC 0.951, so the same-week twin in training does not appear to have inflated the single-window folds, which score 0.817 and 0.875.

![Leave-one-window-out validation: Brier skill and AUC per held-out window](../../results/plots/casino_plane_lowo_validation.png)

### 8.6.2 Why those scores are partly circular

- **The classifier is graded on a consensus built from its own inputs.** Aircraft class, stay-length bin, arrival weekday and flight type feed both the classifier and labeling rules. The cabin-size rule, which reads the aircraft class, has a likelihood ratio of 24.0, the strongest in the label model. The Brier skill of 0.851 and AUC of 0.944 therefore measure mostly how well a model rebuilds a consensus that was computed largely from the same facts. An independent verifier made the same point ('verify:casino_classifier#1' in `notes/recovery_results_2026-10-03.json`).
- **Most of the skill comes from the aircraft class alone.** Predicting each class's average label gives skill 0.801 and AUC 0.909. The two models add 0.050 of skill and 0.035 of AUC.
- **What the scores do show.** The mapping from five aggregate facts to the rules' consensus is stable across weeks, seasons and sources: a model fitted without a window, including its own recalibration, scores that window much like every other (skill 0.79 to 0.88). The verifier scrambled a held-out window's votes and weights and found every held-out prediction unchanged to 1e-12, so no information leaks from the held-out week.
- **What they do not show.** That the consensus identifies gamblers. The registry, event, origin and operator rules carry information the classifier never sees, but only their consensus is tested, and the consensus has no external check.

### 8.6.3 Brier score and calibration

Calibration is good where the data are. The ensemble's pooled ECE is 0.0059, and 99.5%† of the held-out visits sit in probability bins whose mean prediction is within 0.05 of the mean label (`results/tables/casino_plane_calibration_bins.csv`). The predictions fall into two clusters: 5,777 visits (72%)† are predicted below 0.5 and 2,104 (26%)† at 0.8 or above, and only 107 (1.3%)† land in between. In effect the classifier separates big jets from other private aircraft. The sparse middle bins under-predict:

| Predicted probability | Held-out visits | Mean prediction | Mean label |
|---|---:|---:|---:|
| 0.0 to 0.1 | 8 | 0.095 | 0.126 |
| 0.1 to 0.2 | 1,570 | 0.159 | 0.160 |
| 0.2 to 0.3 | 2,584 | 0.244 | 0.245 |
| 0.3 to 0.4 | 1,193 | 0.333 | 0.326 |
| 0.4 to 0.5 | 422 | 0.417 | 0.376 |
| 0.5 to 0.6 | 11 | 0.561 | 0.737 |
| 0.6 to 0.7 | 30 | 0.652 | 0.746 |
| 0.7 to 0.8 | 66 | 0.754 | 0.770 |
| 0.8 to 0.9 | 196 | 0.853 | 0.841 |
| 0.9 to 1.0 | 1,908 | 0.959 | 0.954 |

Windows differ in their average label, from 0.385 in W4 to 0.561 in W5, and the classifier sees none of the window-level context. It over-predicts in the quiet July 2024 week (0.439 predicted against 0.385) and under-predicts in the F1 week (0.496 against 0.561), where the event rule pushes the labels up. That gives W5 the largest ECE (0.065). Raw and recalibrated scores are indistinguishable (section 5.3.4). The Brier score alone can mislead about calibration, since a lower score "does not necessarily mean a better calibrated model" [13], which is why the reliability table and ECE are shown beside it.

![Out-of-sample calibration of the casino-plane classifier, before and after Platt recalibration](../../results/plots/casino_plane_calibration.png)

### 8.6.4 Learned against a-priori propensity

Mean propensity by aircraft class, weighted by the real 2019 FAA arrival mix (`results/tables/casino_plane_propensity_compare.csv`):

| Aircraft class | TFMSC arrivals, 2019 | Learned | A-priori | Learned, relative to midsize | A-priori, relative to midsize |
|---|---:|---:|---:|---:|---:|
| Long-range jets | 5,793 | 0.951 | 0.409 | 2.87 | 1.69 |
| Large jets | 3,401 | 0.947 | 0.331 | 2.85 | 1.36 |
| Midsize jets | 11,864 | 0.332 | 0.242 | 1.00 | 1.00 |
| Light jets | 11,815 | 0.242 | 0.118 | 0.73 | 0.49 |
| Turboprops | 7,100 | 0.173 | 0.059 | 0.52 | 0.25 |

The learned weights favor big jets more steeply than the expert constants do (about 2.9 times a midsize jet, against 1.7 and 1.4). The learned propensity of a long-range or large jet is about 0.95 on every weekday and stay length (`results/plots/casino_plane_propensity_heatmap.png`): the classifier has essentially learned "big jet". Its median jackknife standard error is 0.084 per cell. These are index weights and not probabilities, for the reason in section 5.3.3. On development months the learned weights count a median 42%† of private-capable arrivals as casino-type (range 32% to 47%) and the a-priori weights 21%† (16% to 23%).

One check does not use the label model at all. The four event weeks (CES 2019, CES 2024, Super Bowl with Chinese New Year, and the F1 Grand Prix) have a larger share of long-range and large jets among private arrivals (28% to 36%) than the seven baseline weeks (21% to 26%) (`results/tables/casino_plane_window_casino_volume.csv`).

### 8.6.5 The index against the raw private-jet count

Weighting changes the series less than one might expect. On development months (to 2024-12) with COVID months removed unless noted†:

| Pair | Correlation |
|---|---:|
| Learned index level against the raw private-capable arrival count, all 120 development months / the 92 non-COVID months | 0.990 / 0.982 |
| A-priori index level against the raw count (120 months) | 0.990 |
| Learned against a-priori index level (120 months) | 0.998 |
| Learned year-over-year change against the raw count's (80 months) | 0.964 |
| A-priori year-over-year change against the raw count's | 0.956 |
| Learned against a-priori year-over-year change | 0.991 |
| Learned excess over the national control against the raw count's excess (78 months) | 0.956 |

(Recomputed† from `data/casino_plane/casino_jet_index_monthly.csv`, `data/casino_plane/casino_jet_index_detail_monthly.csv` and `data/model_data.csv`, development months only.) Year over year, the learned index and the raw count differ by a median of 2.0 percentage points†, and by at most 14.3†. The casino-jet index is therefore the TFMSC private-capable arrival count re-weighted by aircraft class, and mildly by airport, weekday and flight type. It is not a new measurement. Its only added information is the class weighting, and that comes from rules dominated by cabin size.

![The casino-jet index against the raw private-jet count, 2015 to 2026, with the year-over-year excess over the national control](../../results/plots/casino_plane_index_timeseries.png)

### 8.6.6 Does the index move with Las Vegas gaming volume?

A descriptive check, not a backtest. Same-month Pearson r on 78 development months (COVID months removed, NGCB print on or before 2024-12-31), against year-over-year growth of Strip baccarat handle, slot handle and total win (`results/tables/casino_plane_sanity_correlations.csv`):

| Signal | Baccarat handle | Slot handle | Total Strip win |
|---|---:|---:|---:|
| Learned index, excess over national | 0.386 | 0.172 | 0.505 |
| Learned index, year-over-year | 0.417 | 0.170 | 0.500 |
| A-priori index, excess over national | 0.386 | 0.184 | 0.506 |
| A-priori index, year-over-year | 0.419 | 0.183 | 0.504 |
| Raw private-capable arrivals, excess† | 0.243 | 0.152 | 0.450 |
| Raw private-capable arrivals, year-over-year† | 0.294 | 0.156 | 0.460 |
| Existing: business-jet operations, excess (`bizjet_excess_natl`) | 0.269 | 0.118 | 0.456 |
| Existing: long-range-jet operations, excess (`longrange_excess_natl`, Sleeve B's signal) | 0.418 | 0.050 | 0.386 |
| Existing: all private operations, excess (`excess_natl`, Sleeve A's signal) | 0.050 | 0.427 | 0.292 |

(The two raw-count rows are recomputed† on the same sample; the same script reproduces the published index rows exactly.) How much better is the index than the best existing jets signal? A paired moving-block bootstrap of the difference in correlation gives (`results/tables/casino_plane_sanity_paired_bootstrap.csv`):

| Index (excess over national) against | Baccarat handle | Slot handle | Total Strip win |
|---|---:|---:|---:|
| Long-range signal, learned weights | -0.032 (-0.122 to +0.078) | +0.122 (+0.003 to +0.241) | +0.118 (+0.030 to +0.227) |
| Long-range signal, a-priori weights | -0.032 (-0.130 to +0.088) | +0.134 (+0.045 to +0.254) | +0.119 (+0.017 to +0.239) |
| Business-jet signal, learned weights | +0.117 (+0.077 to +0.154) | +0.053 (-0.006 to +0.116) | +0.048 (+0.005 to +0.089) |

(95% intervals in parentheses.) For baccarat, the whale-related target, the index does no better than the existing long-range signal: the difference is -0.03 and its interval spans zero. It beats the business-jet signal by +0.12. For total win it is ahead of the long-range signal by +0.12 (interval +0.03 to +0.23). For slot handle the right comparison is Sleeve A's own signal, at 0.427, which is far ahead of every index variant. The index's apparent gain over the long-range signal there only says that long-range jets are a poor indicator of slot play.

With the index leading the gaming number by one month (index in month t, gaming number in t+1), the 24 correlations of the eight index variants run from -0.13 to +0.16 and none is significant at the 5% level (smallest p = 0.175, N = 77)†. Dropping the 12 COVID base-effect months (D21, N = 66) leaves the picture broadly unchanged: learned index excess 0.395 / 0.147 / 0.528, a-priori 0.397 / 0.188 / 0.537, long-range excess 0.460 / 0.108 / 0.433, and Sleeve A's `excess_natl` falling to -0.049 / 0.070 / 0.201 (baccarat / slot / total win). Read all of this with three caveats. The 144 correlations in the table behind it (12 signals, 3 targets, 2 leads, 2 samples) are not corrected for multiple testing. The learned rows carry look-ahead. And the same-month link is not a forecast.

![Same-month correlation of the index variants and the existing aviation signals with gaming growth, with 95% intervals](../../results/plots/casino_plane_sanity_correlations.png)

### 8.6.7 Look-ahead flags

The learned weights come from 11 sample weeks, so most index months are computed with weights that saw their own future. Every month carries a `lookahead_flag` (`data/casino_plane/casino_jet_index_monthly.csv`):

| Flag | Months | Meaning |
|---|---:|---|
| `lookahead_full` | 48 | the month is before every training week (2015-01 to 2018-12) |
| `lookahead_partial` | 60 | between training weeks (2019-01 to 2024-11, outside the weeks themselves) |
| `in_sample_month` | 11 | the month contains a training week |
| `after_training_clean` | 21 | after the last training week (2024-12 onward); weights use data up to 2024 only |

Only the `_apriori` columns, which never use the samples, and the `after_training_clean` months are free of look-ahead. The 2019 `in_sample_month` rows also carry look-ahead from the 2023-24 weeks, which only the `weights_note` column says (verifier's note). The 21 clean months all have a public date after 2024-12-31 and are labeled `period = holdout`; this section does not use them and no evaluation was run on them (D20, D37). The a-priori columns are the no-look-ahead robustness check, but they show nearly the same series as the learned ones (level correlation 0.998†), so in practice the look-ahead matters less than it might. The builder and the verifier both flag one decision for the sweep owner: whether development-sample inference should use only the a-priori family.

### 8.6.8 The dwell model against real visits

Section 5.1's dwell model, fitted on FAA counts alone through the year before each window (so this is an out-of-sample test), is compared with the censoring-corrected shares of real visits that leave the same day, stay 1 to 4 nights, or stay 5 or more nights. An eight-day window can only show stays under 8 days, so the model's shares are re-normalized to stays under 8 days. The z-scores use the model's bootstrap standard errors and ignore the covariance between lags, so they are rough (`data/dwell/adsb_vs_dwell_model_comparison.csv`, copied to `results/tables/casino_plane_dwell_vs_empirical.csv`):

| Aircraft and airport | Complete visits | Same day: real / model (z) | 1-4 nights: real / model (z) | 5+ nights: real / model |
|---|---:|---:|---:|---:|
| Four business-jet classes, all Vegas | 6,767 | 0.391 / 0.481 (-2.6) | 0.566 / 0.517 (+1.0) | 0.042 / 0.001 |
| ... at LAS | 4,870 | 0.374 / 0.468 (-3.1) | 0.590 / 0.532 (+1.2) | 0.036 / 0.000 |
| ... at HND | 1,403 | 0.430 / 0.524 (-1.9) | 0.502 / 0.470 (+0.5) | 0.069 / 0.006 |
| ... at VGT | 494 | 0.448 / 0.494 (-0.8) | 0.521 / 0.505 (+0.2) | 0.030 / 0.001 |
| Turboprops at LAS | 569 | 0.475 / 0.719 (-8.2) | 0.480 / 0.281 (+4.9) | 0.045 / 0.000 |
| Turboprops at VGT | 352 | 0.257 / 0.512 (-6.5) | 0.722 / 0.472 (+4.6) | 0.021 / 0.016 |

For business jets the model puts too many departures on the arrival day (0.48 against 0.39 observed) and almost none on stays of five to seven nights (0.001 against 0.042). Turboprops are far off at LAS and VGT. ADS-B and OpenSky agree in direction: for the four business-jet classes the same-day share is 0.406 (ADS-B) and 0.364 (OpenSky) against modeled 0.501 and 0.446. This is the weakness the simulation test of section 5.1 predicted: the long tail of stays is under-recovered. The script's author notes that the bias scales the multi-night index's level but not its year-over-year change; that is not tested here. The multi-night variants behave almost exactly like the all-stays ones in section 8.6.6 (baccarat 0.383 against 0.386 for the learned excess), so they add no evidence. Section 5.2's earlier median-dwell comparison used one ADS-B window; this comparison uses all eleven.

![Dwell model against real visits: share leaving the same day and share staying 1 to 4 nights](../../results/plots/casino_plane_dwell_vs_empirical.png)

### 8.6.9 Independent checks, and what is open

The build runs 22 self-checks (among them: the latest sample day is 2024-11-25, no 2025+ training rows, the weights restore each window's arrival count, every held-out row is predicted exactly once) and all pass (`step0l_run.log`). An independent verifier re-ran the build with its own memory sampling (0.43 GB peak working set, 1.20 GB committed, one process) and found all 27 output CSVs byte-identical to the builder's. It rebuilt the label model with its own EM (matching to 1e-6), recomputed every training visit's weight (relative 1e-9), recomputed the index for two months by hand from the raw TFMSC data (relative 1e-9), and wrote 18 tests, all of which pass. The verdict was "pass with notes", with no blocking issue. To reproduce the build: `python -m src.step0l_casino_plane_model` (about 50 seconds, one process). The non-blocking notes not already covered above:

- A missing dwell share would silently under-count a monthly multi-night sum instead of raising an error. There is no effect today (0 of 59,937 rows lack a share, `step0l_run.log`).
- The `in_sample_month` flag should be renamed to say that 2019 months also carry look-ahead.
- The claim that the a-priori constants were fixed before any classifier output was seen cannot be verified, because the file has no commit history.

Data limits that still apply: the FAA registry is today's snapshot; ADS-B call signs are almost all blank; TFMSC counts only IFR flights while the ADS-B archive does not; HND and VGT jet cells have few visits (`n_train_visits` in `type_propensity.csv`). The flight-type proxy is weak: 99.4% of N-registered arrivals came from a U.S. airport, but only 48% of foreign-registered arrivals (41 of 85) came from abroad (`results/tables/casino_plane_flight_type_proxy_check.csv`). Only about 3% of visits are flagged foreign, so this matters little.

Open items:

- [PENDING: Sleeve D net-of-cost results; Steps 2-4 have not been run on real data, so the index has been checked only descriptively.]
- [PENDING: model v1 feature set F4; `src/step7_features.py` does not yet copy the `casino_jet_index*` columns into `data/ml/features_monthly.csv`, so F4 currently duplicates F3.]
- [PENDING: correlation-sweep re-run with the 12 index columns (section 6.6).]
- Any use of the learned-weight columns on development months should be flagged as look-ahead; the holdout use of the weights (learned from data up to 2024 only) is clean but is locked until the owner approves the holdout run (D37).

---

## References

*Numbers are local to this file. A comment under an entry says which entry of `docs/THESIS.md` it reuses ("THESIS.md [n]", ids as that file stood at about 13:20 EDT on 2026-10-03) and quotes the sentence of the source that supports the claim it is cited for. Each URL was opened on 2026-10-03 unless its comment says otherwise; where a publisher page refused scripted access, the comment says where the text was read instead.*

[1] Federal Aviation Administration, ASPMHelp. "TFMSC." `https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html`. Accessed 2026-10-03.
<!-- new entry (describes the TFMSC data of THESIS.md [2], listed below). evidence: "It includes data for flights that fly under Instrument Flight Rules (IFR) and are captured by the FAA's enroute computers. Most VFR and some non-enroute IFR traffic is excluded."; "Data for each month are made available to the TFMSC data access system within 31 days after the end of the month."; "TFMSC is designed to provide information on traffic counts by airport or by city pair for various data groupings such as aircraft type or by hour of the day."; and the data are arranged by "flight type (domestic, foreign, US to foreign, foreign to US)". -->

[2] adsb.lol, `globe_history_2023`/`globe_history_2024` open archives,
`https://github.com/adsblol/globe_history_2023`, `https://github.com/adsblol/globe_history_2024`. Open
Database License (ODbL) v1.0; required attribution reproduced in `data/adsb/README_SOURCES.txt`.
Required attribution: "Contains information from adsb.lol aircraft tracking data, which is made available here under the Open Database License (ODbL)." Accessed 2026-10-03.
<!-- THESIS.md [26]; entry text reused; attribution sentence and access date added (attribution text from data/adsb/README_SOURCES.txt). [repository README] evidence: "This database is a collection of all the data known to ADSB.lol, uploaded daily."; "Each release is 1 day of flight data."; "This database is made available under the Open Database License". The project uses adsb.lol only; ADS-B Exchange is not a source of this project. -->

[3] Schäfer, M., Strohmeier, M., Lenders, V., Martinovic, I., & Wilhelm, M. (2014). "Bringing Up OpenSky:
A Large-scale ADS-B Sensor Network for Research." *ACM/IEEE IPSN 2014*, 83–94. DOI: 10.1109/IPSN.2014.6846743.
OpenSky Network, `https://opensky-network.org/`.
Accessed 2026-10-03.
<!-- THESIS.md [25]; entry text reused; access date added (the entry already carries the DOI). [OpenSky home page] evidence: "Open Air Traffic Data for Research. ADS-B, Mode-S, ADS-C, FLARM and VHF data." [abstract of the paper, read from the OpenAlex record of this DOI because the IEEE page answers with a bot challenge] evidence: "To enable researchers to conduct experimental studies based on real data, we developed OpenSky, a sensor network based on low-cost hardware connected over the Internet." -->

[4] Federal Aviation Administration, Civil Aviation Registry, "Releasable Aircraft Database" (MASTER and ACFTREF
files; a current snapshot, not a historical registry), `https://registry.faa.gov/database/ReleasableAircraft.zip`,
accessed 2026-10-03; project extract `data/ref/faa_registry.csv`. U.S. Government public data. Used to cross-reference OpenSky/ADS-B tail numbers against U.S.-registered
owners (e.g. private/LLC/charter vs. airline/government) for the weak-supervision labeling functions in
§5.3.
Download page: `https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download`; file layout: `https://registry.faa.gov/database/ardata.pdf`.
<!-- THESIS.md [51]; entry text reused; download-page and file-layout URLs added (the entry already carries the access date). [download page] evidence: "The data in the download is refreshed daily at 11:30 pm central time." [file layout PDF, master record] evidence: "Type Registrant ... 1 - Individual 2 - Partnership 3 - Corporation 4 - Co-Owned 5 - Government 7 - LLC 8 - Non Citizen Corporation 9 - Non Citizen Co-Owned", plus the fields "Registrant's State" and "Mode S Code Hex". -->

[5] OurAirports, open airport reference database (coordinates, elevation),
`https://davidmegginson.github.io/ourairports-data/airports.csv`. Public domain. Used to join airport
coordinates in the OpenSky/ADS-B visit pipelines (§5.2).
Terms of use: `https://ourairports.com/data/`. Accessed 2026-10-03.
<!-- THESIS.md [49]; entry text reused; terms URL and access date added. [terms page] evidence: "All data is released to the Public Domain, and comes with no guarantee of accuracy or fitness for use." -->

[6] Robins, J. M., & Finkelstein, D. M. (2000). "Correcting for Noncompliance and Dependent Censoring in an AIDS Clinical Trial with Inverse Probability of Censoring Weighted (IPCW) Log-Rank Tests." *Biometrics*, 56(3), 779–788. DOI: 10.1111/j.0006-341X.2000.00779.x. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 4 lists this paper (censoring correction); not yet in the THESIS.md reference list. [abstract, read from the Europe PMC record of this DOI because the publisher page answers 403 to scripts] evidence: "we then analyze the data with the inverse probability of censoring weighted Kaplan-Meier and Cox partial likelihood estimators of Robins (1993, ...) that adjust for dependent censoring by utilizing data collected on time-dependent prognostic factors." -->

[7] Ratner, A., De Sa, C., Wu, S., Selsam, D., & Ré, C. (2016). "Data Programming: Creating Large Training Sets, Quickly." *Advances in Neural Information Processing Systems 29 (NIPS 2016)*. `https://papers.nips.cc/paper_files/paper/2016/hash/6709e8d64a5f47269ed5cea9f625f7ab-Abstract.html`; preprint `https://arxiv.org/abs/1605.07723`. Accessed 2026-10-03.
<!-- new entry. [abstract on the NeurIPS page] evidence: "We therefore propose a paradigm for the programmatic creation of training sets called data programming in which users provide a set of labeling functions, which are programs that heuristically label subsets of the data, but that are noisy and may conflict." -->

[8] Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). "Snorkel: Rapid Training
Data Creation with Weak Supervision." *Proceedings of the VLDB Endowment*, 11(3), 269–282.
DOI: 10.14778/3157794.3157797.
`https://www.vldb.org/pvldb/vol11/p269-ratner.pdf`; preprint `https://arxiv.org/abs/1711.10160`. Accessed 2026-10-03.
<!-- THESIS.md [28]; entry text reused; URLs and access date added (the entry already carries the DOI). [abstract, arXiv] evidence: "Instead, users write labeling functions that express arbitrary heuristics, which can have unknown accuracies and correlations. Snorkel denoises their outputs without access to ground truth by incorporating the first end-to-end implementation of our recently proposed machine learning paradigm, data programming." -->

[9] Dawid, A. P., & Skene, A. M. (1979). "Maximum Likelihood Estimation of Observer Error-Rates Using the
EM Algorithm." *Journal of the Royal Statistical Society, Series C*, 28(1), 20–28. DOI: 10.2307/2346806.
Reading copy: `https://crowdsourcing-class.org/readings/downloads/ml/EM.pdf`. Accessed 2026-10-03.
<!-- THESIS.md [27]; entry text reused; reading-copy URL and access date added (the entry already carries the DOI). [JSTOR-stamped copy, page 1 summary] evidence: "A model is presented which allows individual error-rates to be estimated for polytomous facets even when the patient's "true" response is not available. The EM algorithm is shown to provide a slow but sure way of obtaining maximum likelihood estimates of the parameters of interest." Also: "It is assumed that (i) The responses given by a single patient to successive clinicians or to repeated questioning by a single clinician are independent, given the true response."; "the likelihood (2.7) remains unchanged for any relabelling of the j index"; "The EM algorithm is only guaranteed to converge to a local maximum"; "it is advisable to repeat the algorithm for several different sets of starting values"; and "it should be sufficient to assume that the correct estimates are those where [the probability of recording the true response exceeds that of recording any wrong response, pi_jj(k) > pi_jl(k) with j not equal to l] for most k and j" (inequality transcribed in words from the page image). -->

[10] Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *The Annals of
Statistics*, 29(5), 1189–1232. DOI: 10.1214/aos/1013203451.
`https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full`. Accessed 2026-10-03.
<!-- THESIS.md [36]; entry text reused; URL and access date added (the entry already carries the DOI). [abstract on the Project Euclid page] evidence: "A general gradient descent "boosting" paradigm is developed for additive expansions based on any fitting criterion." -->

[11] Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning
Research*, 12, 2825–2830, `https://jmlr.org/papers/v12/pedregosa11a.html`. (scikit-learn 1.9.1 in this
environment.)
Accessed 2026-10-03.
<!-- THESIS.md [41]; entry text reused; access date added (the entry already carries the URL). [abstract on the JMLR page] evidence: "Scikit-learn is a Python module integrating a wide range of state-of-the-art machine learning algorithms for medium-scale supervised and unsupervised problems." -->

[12] Platt, J. C. (1999). "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized
Likelihood Methods." *Advances in Large Margin Classifiers*, MIT Press, 61–74 (the volume is dated 2000; the
paper circulated in 1999). DOI: 10.7551/mitpress/1113.003.0008 (Crossref lists the chapter as "Probabilities for
SV Machines").
Author-dated copy (26 March 1999): `https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf`. Accessed 2026-10-03.
<!-- THESIS.md [37]; entry text reused; copy URL and access date added (the entry already carries a DOI). [abstract, read from page 1 of the PDF as an image because the copy has no usable text layer] evidence: "Instead, we train an SVM, then train the parameters of an additional sigmoid function to map the SVM outputs into probabilities." -->

[13] scikit-learn developers. "1.16. Probability calibration." scikit-learn user guide (stable). `https://scikit-learn.org/stable/modules/calibration.html`. Accessed 2026-10-03.
<!-- new entry (software documentation; the library itself is THESIS.md [41]). evidence: "The sigmoid regressor, method="sigmoid" is based on Platt's logistic model"; "Ideally, the calibrator is fit on a dataset independent of the training data used to fit the classifier in the first place."; "Using the classifier output of training data to fit the calibrator would thus result in a biased calibrator"; "A lower Brier loss, for instance, does not necessarily mean a better calibrated model". -->

[14] Zadrozny, B., & Elkan, C. (2002). "Transforming Classifier Scores into Accurate Multiclass Probability
Estimates." *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining*, 694–699. DOI: 10.1145/775047.775151.
Accessed 2026-10-03.
<!-- THESIS.md [38]; entry text reused; access date added (the entry already carries the DOI). [abstract, read from the OpenAlex record of this DOI because the ACM page answers 403 to scripts] evidence: "We also propose a new method for obtaining calibrated two-class probability estimates that can be applied to any classifier that produces a ranking of examples." Niculescu-Mizil and Caruana (2005) identify isotonic regression as "the method used by Zadrozny and Elkan (2002; 2001)". -->

[15] Niculescu-Mizil, A., & Caruana, R. (2005). "Predicting Good Probabilities with Supervised Learning." *Proceedings of the 22nd International Conference on Machine Learning (ICML 2005)*, 625–632. DOI: 10.1145/1102351.1102430. Author copy: `https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf`. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 4 lists this paper (calibration comparison); not yet in the THESIS.md reference list. [author copy] evidence: "Platt Scaling is most effective when the distortion in the predicted probabilities is sigmoid-shaped. Isotonic Regression is a more powerful calibration method that can correct any monotonic distortion. Unfortunately, this extra power comes at a price. A learning curve analysis shows that Isotonic Regression is more prone to overfitting". -->

[16] Brier, G. W. (1950). "Verification of Forecasts Expressed in Terms of Probability." *Monthly Weather Review*, 78(1), 1–3. DOI: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`; `https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml`. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 4 lists this paper (Brier score); not yet in the THESIS.md reference list. evidence: the AMS landing page confirms title, journal, volume 78, issue 1, pages 1-3 and the DOI; the 1950 paper text is behind the publisher paywall and was not opened. The definition quoted in the text comes from the scikit-learn page cited next to it: "The Brier score measures the mean squared difference between the predicted probability and the actual outcome." -->

[17] scikit-learn developers. "sklearn.metrics.brier_score_loss." scikit-learn API reference (stable). `https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html`. Accessed 2026-10-03.
<!-- new entry (software documentation). evidence: "The Brier score measures the mean squared difference between the predicted probability and the actual outcome. The Brier score is a strictly proper scoring rule." -->

[18] Pakdaman Naeini, M., Cooper, G. F., & Hauskrecht, M. (2015). "Obtaining Well Calibrated Probabilities Using Bayesian Binning." *Proceedings of the AAAI Conference on Artificial Intelligence*, 29(1). DOI: 10.1609/aaai.v29i1.9602. `https://ojs.aaai.org/index.php/AAAI/article/view/9602`. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 4 lists this paper (expected calibration error); not yet in the THESIS.md reference list; the project script cites it as "Naeini, Cooper & Hauskrecht (2015)". [PDF, Empirical Results] evidence: "ECE = sum over i = 1..K of P(i) x |o_i - e_i|, where o_i is the true fraction of positive instances in bin i, e_i is the mean of the post-calibrated probabilities for the instances in bin i, and P(i) is the empirical probability (fraction) of all instances that fall into bin i." -->

[19] Federal Aviation Administration, ASPMHelp. "OPSNET Manual." `https://www.aspm.faa.gov/aspmhelp/index/OPSNET_Manual.html`. Accessed 2026-10-03.
<!-- new entry. evidence: "Recent data requires a login; finalized data are available without a login 20 days after the end of each month." -->

[20] Federal Aviation Administration, Air Traffic Organization. *OPSNET (Operations Network), Airport
Operations Standard Report*. `https://aspm.faa.gov/opsnet/sys/`. Facility-level report ("OPSNET
Report.pdf," LAS/HND/VGT/TEB/PBI daily) and national all-facility report ("OPSNET Report all planes.pdf"),
owner-downloaded 2026-10-02. U.S. Government public data.
Accessed 2026-10-03.
<!-- THESIS.md [1]; entry text reused; access date added; no URL change. The URL answered 302/503 to scripts on 2026-10-03; an earlier project link check (results/tables/link_check.csv, 04:50) recorded it as ok with final URL https://www.aspm.faa.gov. -->

[21] Harvey, C. R., Liu, Y., & Zhu, H. (2016). "… and the Cross-Section of Expected Returns." *The Review of Financial Studies*, 29(1), 5–68. DOI: 10.1093/rfs/hhv059. Working-paper version (NBER Working Paper 20592, 2014): `https://www.nber.org/papers/w20592`. Accessed 2026-10-03.
<!-- new entry. [NBER abstract] evidence: "Given this extensive data mining, it does not make any economic or statistical sense to use the usual significance criteria for a newly discovered factor, e.g., a t-ratio greater than 2.0." and "a newly discovered factor needs to clear a much higher hurdle, with a t-ratio greater than 3.0." Volume, issue and pages checked against the Crossref record of the DOI. -->

[22] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias,
Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management*, 40(5), 94–107.
DOI: 10.3905/jpm.2014.40.5.094.
Author copy: `https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf`. Accessed 2026-10-03.
<!-- THESIS.md [32]; entry text reused; author-copy URL and access date added (the entry already carries the DOI). [abstract of the author copy] evidence: "Not controlling for the number of trials involved in a particular discovery leads to over-optimistic performance expectations." -->

[23] Federal Aviation Administration, Air Traffic Organization. *TFMSC (Traffic Flow Management System
Counts), Airport report*. `https://www.aspm.faa.gov/tfms/sys/Airport.asp`. LAS/HND/VGT daily,
2015-01-01..2026-08-31 (`TFMSC-Report-98189.xls`, owner-downloaded 2026-10-02); control-airport pull
pending an authenticated FAA ASPM account login (`docs/data/tfmsc_manual_download.md`). Accessed
2026-10-03 (anonymous access check).
<!-- THESIS.md [2]; entry text reused; access date already in the entry. Anonymous requests to the Airport.asp URL are redirected (302) to the ASPM home page, as the entry says; the description of the data comes from the ASPMHelp page above. -->

[24] Las Vegas Convention and Visitors Authority (LVCVA) Research Center, "Executive Summary of Southern
Nevada Tourism Indicators," monthly,
`https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/`
(URL confirmed via `data/factor_catalog.csv`'s per-factor `source_url` column).
Accessed 2026-10-03.
<!-- THESIS.md [7]; entry text reused; access date added. [page text] evidence: "Compiled and distributed by the LVCVA Research Center, the monthly LVCVA Executive Summary reflects tourism data from several agencies including the LVCVA, Harry Reid International Airport, the Nevada Gaming Control Board and the NV Dept. of Transportation (NDOT)." -->

[25] Federal Reserve Bank of St. Louis, FRED (Federal Reserve Economic Data), `https://fred.stlouisfed.org/`
— series used include real disposable personal income (DSPIC96), personal saving rate (PSAVERT),
unemployment rate, Chicago Fed National Financial Conditions Index, continued claims, CPI, PCE, retail
sales, housing starts, Gulf Coast jet fuel spot price, and others per `data/factor_catalog.csv`.
CPI series page: `https://fred.stlouisfed.org/series/CPIAUCSL`. Accessed 2026-10-03.
<!-- THESIS.md [10]; entry text reused; series page and access date added. [series page] evidence: title "Consumer Price Index for All Urban Consumers: All Items in U.S. City Average (CPIAUCSL)"; index 1982-1984=100, seasonally adjusted, monthly; source agency U.S. Bureau of Labor Statistics. -->

[26] Nevada Gaming Control Board (NGCB), "Gaming Revenue Information" (GRI) monthly PDF reports, Las Vegas
Strip ("Clark County Las Vegas Strip Area — All Nonrestricted Locations" summary page): baccarat,
mini-baccarat, table-games, slot, and total-gaming win/handle. Index page:
`https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/`; one PDF per month downloaded directly
from NGCB (not via a third-party archive — an earlier draft of this citation incorrectly attributed the data
to "via the UNLV Center for Gaming Research," which is not how `src/step0d_strip_gaming.py` actually sources
it). Release dates for all 140 project months were individually verified against each PDF's own "Release:"
line (§3.1). Owner-downloaded/parsed 2026-10-02/03.
Accessed 2026-10-03.
<!-- THESIS.md [5]; entry text reused; access date added. [GRI index page] evidence: "The Monthly Revenue Report is a summary of revenue information for nonrestricted gaming activity. Each report reflects 1-month, 3-month, and 12-month data." -->

[27] SciPy developers. "scipy.stats.pearsonr." SciPy reference guide (stable). `https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html`. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 5 lists this documentation URL; the SciPy library itself is THESIS.md [52]. evidence: "This function also performs a test of the null hypothesis that the distributions underlying the samples are uncorrelated and normally distributed." -->

[28] Phipson, B., & Smyth, G. K. (2010). "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn." *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39. DOI: 10.2202/1544-6115.1585. Author copy: `https://arxiv.org/abs/1603.05766`. Accessed 2026-10-03.
<!-- docs/SOURCES.md section 4 lists this paper (row for src/conf_c1_nowcast.py); not yet in the THESIS.md reference list. [arXiv full text, section 5] evidence: "the exact permutation p-value is pu = (b + 1)/(m + 1), where b is the number of tperm greater than tobs". [section 1] evidence: "Permutation tests are highly attractive because they make no assumptions other than that the observations are independent and identically distributed under the null hypothesis." The publisher DOI page answers 202 (bot challenge) to scripts. -->

[29] Künsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary Observations." *The
Annals of Statistics*, 17(3), 1217–1241. DOI: 10.1214/aos/1176347265. (Block-bootstrap method underlying the
sweep's confidence intervals and the ML trainer's `bootstrap` command.)
`https://projecteuclid.org/journals/annals-of-statistics/volume-17/issue-3/The-Jackknife-and-the-Bootstrap-for-General-Stationary-Observations/10.1214/aos/1176347265.full`. Accessed 2026-10-03.
<!-- THESIS.md [31]; entry text reused; URL and access date added (the entry already carries the DOI). [abstract on the Project Euclid page] evidence: "Bootstrap replicates are constructed by selecting blocks of length l randomly with replacement among the blocks of observations." -->

[30] Benjamini, Y., & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful
Approach to Multiple Testing." *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.
DOI: 10.1111/j.2517-6161.1995.tb02031.x.
Accessed 2026-10-03.
<!-- THESIS.md [29]; entry text reused; access date added (the entry already carries the DOI). [abstract, read from the OpenAlex record of this DOI because the publisher page answers 403 to scripts] evidence: "controlling the expected proportion of falsely rejected hypotheses" and "is proved to control the false discovery rate for independent test statistics". -->

[31] Benjamini, Y., & Yekutieli, D. (2001). "The control of the false discovery rate in multiple testing under dependency." *The Annals of Statistics*, 29(4), 1165–1188. DOI: 10.1214/aos/1013699998. `https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-4/The-control-of-the-false-discovery-rate-in-multiple-testing/10.1214/aos/1013699998.full`. Accessed 2026-10-03.
<!-- new entry. [abstract on the Project Euclid page] evidence: "We prove that this same procedure also controls the false discovery rate when the test statistics have positive regression dependency on each of the test statistics corresponding to the true null hypotheses." and "For all other forms of dependency, a simple conservative modification of the procedure controls the false discovery rate." -->

[32] Pyper, B. J., & Peterman, R. M. (1998). "Comparison of Methods to Account for Autocorrelation in Correlation Analyses of Fish Data." *Canadian Journal of Fisheries and Aquatic Sciences*, 55(9), 2127–2140. DOI: 10.1139/f98-104. Accessed 2026-10-03.
<!-- new entry (a field paper used here for its general statement about autocorrelated series). [abstract, read from the OpenAlex record of this DOI because the publisher page answers 403 to scripts] evidence: "Autocorrelation in fish recruitment and environmental data can complicate statistical inference in correlation analyses." and "researchers often either adjust hypothesis testing procedures (e.g., adjust degrees of freedom) to account for autocorrelation or remove the autocorrelation using prewhitening or first-differencing before analysis". Authors, volume, issue and pages checked against the Crossref record. -->

[33] Newey, W. K., & West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and
Autocorrelation Consistent Covariance Matrix." *Econometrica*, 55(3), 703–708. DOI: 10.2307/1913610.
Accessed 2026-10-03.
<!-- THESIS.md [24]; entry text reused; access date added (the entry already carries the DOI). [abstract, read from the OpenAlex record of this DOI; the JSTOR page answers with a bot challenge] evidence: "This paper describes a simple method of calculating a heteroskedasticity and autocorrelation consistent covariance matrix that is positive semi-definite by construction." -->

[34] New Jersey Division of Gaming Enforcement (DGE) / NJ Office of the Attorney General, monthly "DGE
Announces ... Gaming/Total Gaming Revenue Results" press releases,
`https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf` (2021–2026 naming pattern;
`PressRel<year>` for 2016–2020), archive index at
`https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/`
(URL pattern confirmed via `src/step0v_online_gambling.py`'s header; validated directly against the primary
source: the December 2024 release's own stated CY2023/CY2024 Internet Gaming Win figures match this
project's parsed values exactly).
Accessed 2026-10-03.
<!-- THESIS.md [11]; entry text reused; access date added. [archive index page] evidence: "Monthly Press Releases & Statistical Summaries are compiled from data submitted to the Division of Gaming Enforcement, Office Financial Investigations, by each licensee through the Monthly Gross Revenue Report, Monthly Internet Gross Revenue Report, and Monthly Sports Wagering Tax Return." -->

[35] American Gaming Association (AGA), Commercial Gaming Revenue Tracker, quarterly press release/PDF; the Q1 2024 issue is `https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf` (the exact path differs per quarter and is logged per entry in `src/step0v_online_gambling.py`). Accessed 2026-10-03.
<!-- extends THESIS.md [12]: one exact per-quarter URL is supplied, which resolves that entry's [verify] marker for the quarter used here. [Q1 2024 PDF] evidence: "AGA's Commercial Gaming Revenue Tracker provides national and state level insight into the U.S. commercial gaming industry's financial performance based on state regulatory reports." and "online gaming - comprising iGaming and online sports betting - saw a deceleration in annual revenue gains from 39.6 percent in Q4 to 19.3 percent in Q1." -->

[36] Okuta, R., Unno, Y., Nishino, D., Hido, S., & Loomis, C. (2017). "CuPy: A NumPy-Compatible Library for NVIDIA GPU Calculations." *Proceedings of the Workshop on Machine Learning Systems (LearningSys) at the 31st Conference on Neural Information Processing Systems (NIPS 2017)*. `http://learningsys.org/nips17/assets/papers/paper_16.pdf`. Accessed 2026-10-03.
<!-- THESIS.md [53] (same paper; that entry omits "NVIDIA" from the title, which the PDF itself carries). [abstract of the PDF] evidence: "CuPy is an open-source library with NumPy syntax that increases speed by doing matrix operations on NVIDIA GPUs." -->

<!-- RECIPE FOR THE NUMBERS MARKED WITH A DAGGER. All read-only, development months only; nothing from 2025 or later was used.
Sweep numbers: read results/tables/corr_sweep.csv. Testable = n >= 12 and a Pearson r present. Survivor = q_bh < 0.10 and split_half_same_sign true. The counts of cells with p < 0.05 by target type, survivors per category with a block-bootstrap interval that excludes zero (boot_ci_low > 0 or boot_ci_high < 0), survivors by target and by lag sign, the jets rows, the online rows, the Spearman count (q_bh_spearman < 0.10) and the Benjamini-Hochberg q recomputed over the 31,758-cell family (standard step-up on pearson_p) all come from that file.
Persistence: for each swept signal, the correlation between month t and month t-1 (consecutive calendar months only) over months up to 2024-12 with covid_flag == 0, using data/model_data.csv for the 13 jets signals and data/factors_monthly.csv for the other 202. For the gaming targets the same, over months whose NGCB print date is on or before 2024-12-31; a surprise target is yoy minus the trailing 12-month mean of yoy (past only), as in src/step5_correlation_sweep.py. Survivor shares by persistence band use each signal's lag-1 value. The price and index figures (0.95, -0.10, 0.87) are medians over the market-ticker and macro series of data/factors_monthly.csv (prefixes mkt_ and extra_), split by the suffixes _level, _mret and _yoy.
Casino index against the raw count: raw_private_arrivals from data/casino_plane/casino_jet_index_detail_monthly.csv; raw yoy = (x_t / x_{t-12} - 1) * 100; excess = yoy - natl_control_yoy (data/model_data.csv). The sample of section 8.6.6 is covid_flag == 0 and ngcb_public <= 2024-12-31 (the index script's own N = 78 sample); the same code reproduces the published index rows to three decimals.
Other: NJ internet gaming win means come from data/factors_monthly.csv (online_nj_igaming_win, calendar-year mean of the monthly values). Calibration-bin shares come from results/tables/casino_plane_calibration_bins.csv, model "ens". The positive share of training visits (q_casino >= 0.5) comes from data/casino_plane/visit_labels.csv. Lead-one-month correlations come from results/tables/casino_plane_sanity_correlations.csv (lead_months == 1, signals starting with casino_jet_index). -->

<!-- NOTES FOR THE FINAL THESIS JOB (not part of the text). Statements elsewhere in docs/THESIS.md that this file makes stale:
- Section 3.6 says the sweep dropped 146 items as straddles_holdout. The final run dropped 170 (140 signal values, 26 descriptive-target cells, 4 tradeable-target rows).
- Section 7.3 says the sweep ran on the CPU and the GPU pass was pending. The final sweep ran on the GPU (31,758 cells, 413.0 s). The GPU bullet ("planned, not yet run") needs updating, and the CPU-versus-GPU table placeholder can use the table in section 6.5 of this file.
- Sections 2.5 and 5.2 describe the ADS-B sample as one partial window (the F1 week) with a PROVISIONAL dwell comparison. All six ADS-B windows now exist (133,005 visit rows in data/adsb/visits.csv, 58,874 of them Vegas visits used by the classifier), the OpenSky sample has five windows, and the classifier uses all 11. Update 5.2, 2.5 and limitations 4 and 6 in section 11.
- Section 11 item 5 quotes "~1,589 false positives among 31,782 tests ... 1,105" and item 6 says the online-gambling factor is "built but not yet merged". Final numbers are 1,588 / 31,758 / 1,103, and the online_* columns have been in the factor library since 08:11 (D16 closed, D35). Section 2.2 says the same thing and needs the same fix.
- Reference [53] (CuPy) says "not yet applied to the real sweep"; it was. Its title lacks "NVIDIA" (see the entry in this file).
- results/checkpoint_sweep.md and docs/results/correlation_sweep.md describe the YoY series as "built from overlapping 12-month windows". That is accurate for price and index series (a 12-month change of an accumulating level) but not for flow series such as gaming revenue and aircraft counts, whose adjacent YoY values share no month; section 6.4.3 therefore gives measured persistence by group instead. If the checkpoint text in src/step5_correlation_sweep.py is reworded, "persistent price and index series and overlapping trailing averages" would be closer to what the numbers show.
- DOIs without a link are given for four references (Benjamini-Hochberg, Zadrozny-Elkan, Robins-Finkelstein, Pyper-Peterman) because their publisher pages answer 403 to scripts; they resolve in a browser.
- The two recomputed families (persistence; raw-count correlations) are not in any results table. If wanted as tables they belong to the owners of src/step5_correlation_sweep.py and src/step0l_casino_plane_model.py.
- data/casino_plane/casino_jet_index_monthly.csv already carries values for the 21 months whose public date is after 2024-12-31 (period = holdout). This file does not use them and no evaluation was run on them. -->
