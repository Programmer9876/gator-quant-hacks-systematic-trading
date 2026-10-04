# Step 5 — correlation sweep

**Bottom line (full GPU run, 2026-10-03 10:01–10:08 EDT):** 215 signals × 18 targets × 9 lags = **34,830 cells**, of
which **31,758** have at least 12 usable months. Every one of those 31,758 cells now has, next to the old t-test
p-value, a **100,000-shuffle permutation p-value computed on the GPU**, a Benjamini-Hochberg q-value for each of the two,
a 2,000-resample block-bootstrap CI and a split-half check. **1,103 cells survive** `q_bh < 0.10` with a same-signed
split-half; **1,102 survive** the same filter on the permutation q (`q_bh_perm`); **1,074 survive both**. The two p-values
agree almost perfectly (rank correlation 0.9997) because a free shuffle of the months assumes the months are independent,
exactly like the t-test, so the permutation run confirms the t-test arithmetic but does **not** repair the
autocorrelation problem below. Only **9 of the 1,103 survivors are on a target that could be traded**. **Every row is
labelled `data_mined=True`**: nothing here is a trading signal until it also survives a Deflated Sharpe Ratio / PBO
haircut at the model stage. Script: `src/step5_correlation_sweep.py` (`python -m src.step5_correlation_sweep`). The
script's own write-up: [`../../results/checkpoint_sweep.md`](../../results/checkpoint_sweep.md).

## The multiple-testing warning (read before trusting any single cell)

Of the 34,830 total cells, 31,758 have N≥12 and a computable Pearson p-value ("real tests"). At p<0.05, pure chance alone
produces roughly **1,588 "significant" correlations** among those tests even if every true relationship is exactly zero —
that expected count holds regardless of how correlated the tests are with each other. The sweep shows **4,995** such cells
by the t-test and **4,998** by the permutation test, about 3× chance. The real statistical problem runs the other way:
these are overlapping 12-month YoY windows, so they are strongly autocorrelated, which makes the naive i.i.d. p-values
(and the q-values computed from them) **overstate** significance. `q_bh` is computed once over a 31,995-cell family (N≥4,
a larger denominator than the 31,758-cell "real test" family used for the top-list and the false-positive count — both
numbers are reported, deliberately not unified); `q_bh_perm` is its own BH pass over the 31,758 cells that have a
permutation p-value.

**What the permutation p-value is and is not.** For each cell the target's months are shuffled uniformly at random 100,000
times and r is recomputed each time; `p_perm = (1 + #{|r_perm| ≥ |r_obs|}) / 100,001`. That drops the t-test's *normality*
assumption but not its *independence* assumption (a free shuffle treats the months as exchangeable). It therefore does not
fix overlapping-YoY autocorrelation, and its smallest possible value is 1e-5 (290 cells sit at that floor). The less
optimistic check we have is the 6-month moving-block bootstrap: **917 of the 1,103 survivors (83%)** also have a 90%
bootstrap CI that excludes zero; the other 186 are the ones to distrust most.

## What survives, by category

Eligible cells (N≥12), q < 0.10, "+ split-half" = also a same-signed split-half r (2016-19 vs 2022-24, non-COVID):

| Category | Tested | `q_bh`<0.10 | + split-half | `q_bh_perm`<0.10 | + split-half | Signals surviving (`q_bh` + split-half) |
|---|---:|---:|---:|---:|---:|---:|
| draw_away | 3,968 | 276 | 109 | 285 | 117 | 16 |
| macro_wealth | 8,683 | 871 | 469 | 871 | 469 | 39 |
| market_control | 8,054 | 470 | 268 | 479 | 271 | 34 |
| vegas_demand | 9,090 | 588 | 149 | 562 | 138 | 25 |
| vegas_jets | 1,963 | 128 | 108 | 125 | 107 | 12 |
| **all** | **31,758** | **2,333** | **1,103** | **2,322** | **1,102** | 126 |

Analytic vs permutation overlap: before the split-half filter 2,263 cells pass both q's (70 analytic only, 59 permutation
only); after it 1,074 pass both (29 analytic only, 28 permutation only). The two BH families differ in size (31,995 vs
31,758 cells); running the analytic BH on the same 31,758 cells gives 2,342 / 1,107 instead of 2,333 / 1,103.

`market_control` includes the core hedge-universe tickers (MGM/WYNN/RRR/BYD/CZR/LVS) rather than `draw_away` /
`vegas_demand` — correlating e.g. MGM's own return against a hedged-return target built partly from MGM is partly circular
at lag 0, so treat any such hit as a sanity check, not a discovery.

## Online-gambling draw-away factors (owner: "online = online gambling")

13 online-gambling series (NJ Division of Gaming Enforcement iGaming / online sports, AGA quarterly US figures) are in the
sweep as `online_*` signals, all category `draw_away`. They come from the **merged factor library**
(`data/factors_monthly.csv`, columns `online_*`, assembled by `src/step0u_factor_library.py` at 08:11 — this closes
D16). Before this run `step5` also read the standalone `data/factors/online_gambling_monthly.csv` (names `nj_*`, `us_*`);
with both present the same 13 series would have been swept twice under two names, counted twice in the BH family, and the
library copies would have landed in `uncategorized`. The script now categorises `online_*` as `draw_away` and loads the
standalone file only as a fallback when the library has no `online_*` columns (decision D35).

* 11 of the 13 have testable cells (N≥12); `online_nj_online_sports_revenue` and its YoY have only 20 and 8 months, so they
  are logged but not tested. The three AGA quarterly series have exactly 12 months, so they can be tested but can never
  pass the split-half check.
* Survivors: **27 cells (`q_bh` + split-half) and 33 cells (`q_bh_perm` + split-half), all against descriptive NGCB
  targets (mostly `surprise_slot_handle`), none against a tradeable target.** By signal: `online_nj_total_gaming_rev` 8/10,
  `online_nj_igaming_win` 6/9, `online_nj_online_share_of_total_win` 6/9, `online_nj_igaming_win_yoy` 5/2,
  `online_nj_casino_win` 2/2, `online_nj_online_sports_handle` 0/1 (analytic/permutation). The correlations are mostly
  negative with the slot "surprise" (online growth up, slot surprise down). With COVID base effects in the surprise targets
  (see below) and both series trending, this is at least as likely a common-trend artefact as substitution.
* Best online cell on a tradeable target: `online_us_igaming_rev_q` → `hedged_next_month` at lag 4, r = −0.77, but N = 12
  (q_bh 0.059, q_bh_perm 0.063); it cannot pass the split-half check.
* The 16 Macau/other `draw_away` signals contribute 82 of the 109 analytic `draw_away` survivors; none are on a tradeable
  target either.

## Top 10 and the tradeable survivors

Top of the |r| ranking (rows of `corr_sweep_top.csv`). The first ten cells are not discoveries:

| Rank | Signal → target (lag) | N | r | `q_bh` | `p_perm` | `q_bh_perm` | Why it is there |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | `lvcva_strip_gaming_revenue_yoy` → `strip_total_win_yoy` (0) | 42 | +1.000 | 7e-78 | 1e-5 | 0.0011 | the same quantity from two publishers (LVCVA vs NGCB) |
| 2 | `lvcva_clark_county_gaming_revenue_yoy` → `strip_total_win_yoy` (0) | 42 | +0.960 | 1e-19 | 1e-5 | 0.0011 | Clark County total contains the Strip |
| 3–10 | `extra_cpi_all_urban_yoy` → `surprise_slot_handle` / `surprise_slot_win` (−2…+1) | 63–66 | −0.77 to −0.85 | ≤2e-10 | 1e-5 | 0.0011 | CPI inflation vs a "surprise" target whose trailing mean is distorted by COVID base effects; descriptive target, and lags −2/−1 have the signal measured *after* the target |

Survivors on **tradeable** targets (9 of 1,103 for `q_bh`; the first eight also pass `q_bh_perm`, the ninth narrowly
misses at 0.100). Each passed the look-ahead gate (signal public by the decision time):

| Signal → target (lag) | N | r | `q_bh` | `p_perm` | `q_bh_perm` | 90% block-bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| `mkt_DX-Y_NYB_mret` → `hedged_next_month` (4) | 72 | +0.377 | 0.028 | 0.0011 | 0.029 | [+0.20, +0.54] |
| `mkt_VIX_mret` → `hedged_ngcb_window` (0) | 76 | −0.373 | 0.024 | 0.0018 | 0.039 | [−0.58, −0.09] |
| `bizjet_yoy` → `hedged_next_month` (1) | 75 | −0.361 | 0.034 | 0.0014 | 0.033 | [−0.50, −0.25] |
| `bizjet_excess_natl` → `hedged_next_month` (1) | 75 | −0.353 | 0.040 | 0.0018 | 0.040 | [−0.48, −0.25] |
| `mkt_JETS_mret` → `hedged_ngcb_window` (0) | 76 | +0.350 | 0.041 | 0.0023 | 0.046 | [+0.17, +0.53] |
| `mkt_vix_fred` → `hedged_sleeveA_mgm` (5) | 70 | +0.336 | 0.072 | 0.0044 | 0.071 | [+0.18, +0.50] |
| `extra_GD_yoy` → `hedged_sleeveA_mgm` (5) | 68 | −0.328 | 0.090 | 0.0061 | 0.089 | [−0.42, −0.14] |
| `extra_SGD=X_mret` → `hedged_ngcb_window` (0) | 76 | −0.321 | 0.075 | 0.0046 | 0.074 | [−0.45, −0.14] |
| `extra_HLT_yoy` → `hedged_sleeveA_mgm` (4) | 70 | −0.319 | 0.099 | 0.0074 | 0.100 | [−0.45, −0.18] |

Reading it honestly:

* Of the 1,103 analytic survivors, **1,094 are on descriptive NGCB gaming prints**, which cannot be traded; **313 (28%)
  are at negative lags** (signal measured after the target) and 203 at lag 0.
* By category, the 9 tradeable survivors are `market_control` 4, `macro_wealth` 3 and `vegas_jets` 2. `draw_away` (all
  109) and `vegas_demand` (all 149) survive only against descriptive targets.
* The two `vegas_jets` survivors are the business-jet YoY signals against next month's hedged return at lag 1, with a
  **negative** sign (more private-jet traffic, *lower* next-month MGM/WYNN-vs-RRR/BYD return). That is the opposite of the
  "more jets, better casino results" hypothesis, so it is not support for it. They are 2 of the 442 testable
  jets-vs-tradeable cells, and only 15 of those 442 (3.4%) even reach `p_perm` < 0.05, fewer than the ~22 that chance alone
  would give.
* The relationship closest to the pre-registered Sleeve A, raw `excess_natl` vs `hedged_sleeveA` at lag 0 (N = 75), has
  r = +0.20, p = 0.087, `q_bh` = 0.41, bootstrap CI [0.00, +0.37]: right sign, not significant. This sweep correlates raw
  signals, not the z-scored sleeve rule, so it is context rather than a test of the sleeve.

## Speed and memory (this run)

| | Value |
|---|---|
| Cells computed on the GPU | 31,758 of 31,758 (0 CPU fallbacks) |
| Whole `sweep()` call | 413.0 s (final run) and 389.2 s (first run); `results/tables/sweep_timing.csv` holds the last |
| of which GPU Monte Carlo | ≈ 346 s (first run) / ≈ 372 s (final run), the span with the GPU ≥ 5% busy; typical utilisation 45–65% |
| Before the GPU phase starts | ≈ 40 s of process time (Python start-up, data assembly, and the CPU analytic statistics — Pearson, Spearman, t-test p, split-half — on 6 joblib workers) |
| CPU estimate for the same Monte Carlo work | 3,765 s on one process, 2,495 s on 3 workers (extrapolated from measured per-element speeds in `results/tables/compute_benchmark_sweep.csv`) |
| GPU speed-up | ≈ 10–11× vs one CPU process, ≈ 6.7–7.2× vs 3 workers; the benchmark's own GPU extrapolation was 247 s, this run took ≈ 1.4–1.5× that because the laptop was busy with other jobs |
| Process peak commit (memory guard cap 4 GB) | 2.02 GB |
| Whole process tree, peak (cap 8 GB) | 3.35 GB while the 6 workers were alive (analytic phase), ≈ 2.3 GB during the GPU phase |
| Peak GPU memory (4 GB card) | 452 MiB |

* **Reproducibility:** two complete GPU runs (same seed) gave bit-identical values in every numeric column of
  `corr_sweep.csv` (`p_perm`, `boot_ci_low/high`, `q_bh`, `q_bh_perm`, …).
* **GPU check on real cells:** 40 cells (survivors, mid-range, null-looking and online-gambling) were recomputed on the CPU
  in float64 with 100,000 permutations of NumPy's generator: N and r identical (r to 1e-16); the permutation p-values
  differ by at most 0.0043, all within Monte Carlo error (mean z = +0.17, largest |z| = 2.25, none above 3).
* **Operational note:** the idle joblib workers keep ~1.7 GB of memory for 5 minutes after the analytic phase. On a busy
  laptop (other jobs ran at the same time) the machine's spare commit fell below 1 GB during the first attempt, whose
  monitor stopped it at 09:45, before it wrote any result table. The two completed runs stopped those idle workers when
  the GPU phase started. Run it when few other jobs are active.

## Earlier round: dev/holdout boundary fix (decision D20, supersedes D8)

**Bug (tester-flagged, fixed in the 04:42 run):** the sweep's tradeable targets required only a trade's *entry* to be on or
before 2024-12-31 (the old D8 rule); D20 requires the **whole window** (entry AND exit) to be on or before that date. Three
places in `src/step5_correlation_sweep.py` enforce it: tradeable targets (`_make_target()`), descriptive targets
(`build_descriptive_targets()`: the 2024-11 and 2024-12 months, whose NGCB releases are in January 2025, 2 × 13 = 26 cells)
and signal values (`main()`: any value whose own `__public` date is in 2025+). **This run drops 170 `straddles_holdout`
items** (140 signal values + 26 descriptive-target cells + 4 tradeable-target rows); the 04:42 run dropped 146 (116 signal
values) — the signal count rose because the factor library was rebuilt in between with corrected, later public dates.

## Tests

`python -m pytest -q tests/test_sweep.py`: 75 tests. **72 pass; 3 fail only because a new input appeared after the sweep
read its data**: the casino-plane workflow wrote `data/casino_plane/casino_jet_index_monthly.csv` at 10:09, and the freshness
tests (`test_real_grid_complete`, `test_r2_published_csv_is_fresh_and_d20_compliant`,
`test_r3_checkpoint_straddles_holdout_counts_independent`) re-derive the inputs and now see 12 more `casino_jet_index_*`
signals (+1,944 cells) than the published CSV. With that file hidden from `step5`, all 75 pass, including the independent
recomputation of the published statistics. Two test edits this round: the online-gambling signal in two parametrised tests
is now `online_nj_igaming_win_yoy` (was `nj_igaming_win_yoy`), and the category-audit test checks the `online_*` names and
that the standalone names are not swept as well. The memory-safe sweep kernels are covered by
`tests/test_sweep_stream.py`, `tests/test_recovery_sweep_stream.py`, `tests/test_sweep_gpu.py`.

## Other notes

* **Casino jet index not in this run.** `step5` auto-includes `data/casino_plane/casino_jet_index_monthly.csv` when it
  exists; it did not exist when the sweep read its inputs (10:01). It now does (12 value columns, 140 months), so the next
  run will have 227 signals and 36,774 cells. That file's learned-weight columns carry `lookahead_flag = lookahead_full`
  (the weights were fitted on the same sample windows), while the `_apriori` columns "never use the samples" — decide
  whether the sweep should take only the `_apriori` columns before re-running. The casino-plane script was still being
  edited at 10:15.
* 7 columns were dropped before the sweep (entirely empty after numeric coercion): `lvcva_hotel_occupancy`,
  `lvcva_motel_occupancy`, `macau_macau_visitors`, `macau_macau_visitors_yoy`, `macau_mass_ggr_mop_m`,
  `macau_vip_ggr_mop_m`, `online_nv_mobile_sports_share`.
* The look-ahead gate for tradeable cells uses day resolution (`public_date <= decision_time`, same calendar day allowed) —
  documented as a convention, not tightened.
* `surprise_*` targets' trailing-12-month mean still includes COVID-era YoY values for 2022-07..2023-06 — a known,
  non-blocking limitation, unchanged.
* **Stale numbers elsewhere:** `docs/THESIS.md` §6 still quotes the 04:42 sweep ("1,105 of 31,782" survivors, the old
  category table, no permutation columns). The thesis refresh at the end of the project must use the numbers above.

## Files

* `results/tables/corr_sweep.csv` — every cell (34,830 rows; includes `p_perm`, `q_bh_perm`, `boot_ci_low/high`, `boot_backend`)
* `results/tables/corr_sweep_top.csv` — the 1,103 survivors (`q_bh<0.10` + split-half), ranked by |r|
* `results/tables/corr_sweep_factor_categories.csv` — every signal's category and why (222 rows: 215 swept + 7 dropped)
* `results/tables/sweep_timing.csv` — cells, n_perm, backend, seconds for the last run
* `results/tables/compute_benchmark_sweep.csv` — controlled CPU-vs-GPU benchmark and the full-sweep extrapolations
* `results/plots/corr_sweep_<category>_<target>.png` — heatmaps (signal × lag) for `hedged_sleeveA` and
  `strip_total_win_yoy` per category
