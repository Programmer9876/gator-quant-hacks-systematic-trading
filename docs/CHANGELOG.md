# Changelog (newest first)

## 2026-10-03 ~11:25 EDT (paused for the owner's move — clean stop)
- **Backtester passes** (engine-final): the live bot's streaming rolling window now uses exact integer arithmetic (results
  identical to Python's exact `statistics` module, O(1)); the 2025 boundary is enforced inside the engine; missing price data
  skips a trade instead of crashing; bad inputs fail loudly; DST/early-close/metrics fixes. 994 tests pass; cross-check 4e-16.
- **Steps 2–4 + ledger + paper bot** built and tested on a fake engine (22 configs incl. your COVID variants). Not yet run on real data.
- **Recovery results:** ADS-B visits rebuilt for all 6 weeks without the memory blow-up; online-gambling factor merged;
  **casino-plane classifier** built and verified (held-out AUC 0.944, partly circular; big/long-range jets ≈ 2.9× midsize);
  **full GPU sweep** with 100,000 permutations per cell (≈1,100 survivors; permutation p-values confirm the t-tests; no
  online-gambling factor survives on a tradeable target).
- **Decisions:** D36 (COVID base months treated like COVID months in the D21 variant), D37 (no live/current signals before
  the ~2-year holdout; demo = 2024 replay).
- **Paused cleanly at 11:20:** the recovery workflow was stopped during the paid liquidity pull (resumable; Databento total
  $16.05 of $125). No processes running; all 70 source files compile. Resume plan: [notes/RESUME.md](../notes/RESUME.md).
- Corrected my own error: WYNN is Nasdaq-listed (not NYSE); the code had already used the correct listing.

## 2026-10-03 ~11:30 EDT (engine round-6 fixes)
- **Engine fix round 6 (D35):** the owner-rules tester's blocking finding (rule 4b, third round in a row) fixed for
  good — the bot's streaming `RunningWindow` now keeps its running sums as EXACT whole numbers (every float is a whole
  number times 2^-1074, so `value * 2^1074` is an integer; push adds it, evict subtracts the same integer; Python
  integers never round), and its mean/std are the exact fraction rounded once — equal to `statistics.mean/stdev`, not
  "within 1e-12". The round-5 anchor-and-re-sum design (whose "1e-17 at every tick" claim held only for a single
  outlier) was wrong after a burst of outliers or a level regime left the window, on the first pushes of a price-level
  stream, and on geometric streams; those claims are corrected in `notes/ENGINE_SPEC.md` (notes 8-9) and
  `docs/engine.md`. Same pass: a trade the store cannot price (data ending before the fill, a hole inside the window,
  an exit past the end of a leg's data) is now skipped with `missing_price_data` / `exit_beyond_data` instead of
  killing the run, and `BacktestResult.skip_counts` tallies skips by reason; the dev boundary also checks every leg's
  fill session; `EARLY_CLOSES` is authoritative in both directions inside its range; the "constant series" guard in
  `metrics` is scale-invariant. Public APIs unchanged. Details: `notes/ENGINE_SPEC.md` implementation note 10,
  `docs/engine.md` "Round-6 fixes". Tests: `python -m pytest tests/test_lib_*.py tests/test_engine_*.py -q`;
  backtrader cross-check 4.0e-16.

## 2026-10-03 ~10:10 EDT (full GPU correlation sweep, 100,000 permutations per cell)
- **Correlation sweep rerun on the GPU with the online-gambling factors in the library.** 34,830 cells (215 signals × 18 targets × 9 lags),
  31,758 testable. Each testable cell now has a 100,000-shuffle permutation p-value (`p_perm`) next to the t-test p-value, a
  Benjamini-Hochberg q for each (`q_bh`, `q_bh_perm`), a 2,000-resample block-bootstrap CI and the split-half check. All 31,758 cells ran on
  the GPU (0 CPU fallbacks) in ~6 minutes of GPU time (413 s for the whole sweep call) against a CPU estimate of ~63 minutes on one process
  (~42 min on 3 workers): about 10×. Two complete runs gave bit-identical numbers; a CPU recomputation of 40 real cells agreed within
  Monte Carlo error. Memory stayed inside the guard: 2.0 GB peak for the process (cap 4 GB), 3.4 GB for the whole process tree (cap 8 GB).
- **What survives:** 1,103 cells with `q_bh` < 0.10 and a same-signed split-half; 1,102 with `q_bh_perm`; 1,074 with both. The permutation
  p-values agree with the t-test almost perfectly (rank correlation 0.9997) because a free shuffle of the months assumes independence just
  like the t-test, so it does **not** fix the overlapping-YoY autocorrelation problem; 917 of the 1,103 also have a 90% block-bootstrap CI
  that excludes zero. Only 9 of the 1,103 are on a tradeable target (4 `market_control`, 3 `macro_wealth`, 2 `vegas_jets`); the two jets
  cells (business-jet YoY → next-month hedged return, lag 1) have a **negative** sign, opposite to the jets hypothesis. The online-gambling
  draw-away factors give 27 (analytic) / 33 (permutation) surviving cells, all against descriptive NGCB prints, none against a tradeable
  target. Details and the top-10 table: [results/correlation_sweep.md](results/correlation_sweep.md),
  [../results/checkpoint_sweep.md](../results/checkpoint_sweep.md).
- **`src/step5_correlation_sweep.py` changed (decision D35):** the library's `online_*` columns are categorised `draw_away` (they had
  landed in `uncategorized`) and the standalone online-gambling file is no longer loaded on top of them (it would have double counted the
  same 13 series); the checkpoint gained an analytic-vs-permutation comparison, a signal-by-signal online-gambling table, a top-10 table and a
  list of the survivors on tradeable targets, and its wording about the permutation test was corrected. `tests/test_sweep.py`: two tests
  now use the `online_*` signal names.
- **Heads-up:** `data/casino_plane/casino_jet_index_monthly.csv` appeared at 10:09, after the sweep read its inputs, so this run has
  215 signals. The next run auto-includes it (+12 signals, 36,774 cells) and 3 freshness tests in `tests/test_sweep.py` fail until then
  (all 75 pass with the file hidden). Its learned-weight columns are flagged `lookahead_full`; decide whether the sweep should take
  only the `_apriori` columns.
- **Operational:** the idle joblib workers hold ~1.7 GB for 5 minutes after the analytic phase; on a busy laptop run the sweep when few
  other jobs are active (the first attempt was stopped by its own monitor when spare commit fell below 1 GB; nothing was overwritten).

## 2026-10-03 ~09:30 EDT (engine round-5 fixes)
- **Engine fix round 5 (D34):** the owner-rules tester's blocking finding fixed — one large value passing through the
  bot's streaming `RunningWindow` left its std silently wrong for the rest of the stream (a 1e8 tick: 35% off), because
  a one-pass running sum rounds every later addition to the size of the big value. The sums are now anchored near the
  window mean and recomputed from the stored values every `maxlen` pushes and whenever an evicted value dominated the
  squared sum (still O(1) per push on average); this also closes the round-4 "price-level drift" open issue. The batch
  `_RollingPrefix`/`_RollingCov` got the same treatment (per-16-row-chunk sums; nothing outside the window enters the
  arithmetic), so an early outlier or a very long history no longer degrades later windows. Same pass: `PriceStore`
  rejects duplicate (ticker, date) rows and `hold_days` must be a whole number (both loud `ValueError`s). No owner
  rule changed; public APIs unchanged. Details: `notes/ENGINE_SPEC.md` implementation note 9, `docs/engine.md`
  "Round-5 fixes". Tests: `python -m pytest tests -q -k "lib or engine"`.

## 2026-10-03 ~09:20 EDT (confidence checks C1 + C5 done)
- **C1 — does the jets → gaming-volume link hold out of sample?** (walk-forward, forecasts made before each NGCB release;
  calibrated placebo rule; [results/conf_c1_nowcast.md](../results/conf_c1_nowcast.md)). Whale link (long-range jets →
  baccarat volume / total Strip win): **yes, but only if month-t long-range jet counts are available live** (the live-ADS-B
  assumption) — R² gain +0.12 to +0.18 over a no-signal model, shuffle-placebo p 0.0001–0.0016, shift-placebo p 0.015; with
  the official 31-day-lagged TFMSC counts: **0 of 4 pass**. Crowd link (excess jets → slot volume): passes only because of
  the 12 COVID base-effect months; with those skipped (D21 variant) **0 of 3 pass**. n = 54 months (~28 after COVID);
  screening results, no multiple-testing correction. The tester's old significance bar was found to pass 54% of pure-noise
  signals and was retired in favour of the calibrated placebo rule (<1% false "yes" on noise).
- **C5 — what can this sample even detect?** ([results/conf_c5_power.md](../results/conf_c5_power.md)) With 66 dev trades
  (Sleeves A, B-live) the smallest annualized Sharpe detectable at 80% power is **≈1.0** (≈0.7 at 50% power; Sleeve C with
  31 trades ≈1.04). Power against a true Sharpe of 0.5 / 1.0 / 1.5: about 29% / 79% / 98%. Confirming a Sharpe-0.5 strategy
  would need ~269 trades (~31 years). Rule of thumb: detectable Sharpe ≈ 2.8 / √(years).

## 2026-10-03 08:00–08:15 EDT (engine round-4 fixes)
- **Engine fix round 4 (D33):** two blocking tester findings fixed — the backtrader cross-check could report PASS on a
  trade whose engine return was NaN (pandas `.max()` skips NaN; a NaN/inf now counts as an infinite difference), and the
  bot's streaming `RunningWindow` was poisoned for good by one NaN/inf (the first daily return always is NaN; non-finite
  values are now kept as rows but never summed). Same pass: tiny rolling windows summed directly (1e-12 bar met), a blank
  price inside a trade is a loud `ValueError` instead of a silent NaN trade, stricter month-label and COVID-flag
  alignment checks in `signals`, up-front rejection of a $0 notional and of a symbol on both sides of a trade,
  New-York-date handling for UTC timestamps, dev runs never touch 2025 prices, pandas-3-safe column writes in
  `PriceStore`. No owner rule changed. Details: `notes/ENGINE_SPEC.md` implementation note 8, `docs/engine.md`
  "Round-4 fixes". Tests: `python -m pytest tests -q -k "lib or engine"`.

## 2026-10-03 07:30–08:00 EDT (crash audit results, recovery)
- **Crash audit done** ([results/crash_audit/REPORT.md](../results/crash_audit/REPORT.md)): no file corrupted (3,974 parquet, 156 CSV,
  52 JSON all parse; `model_data.csv` byte-identical to its backup). Lost: one Databento request ($0.000374). Incomplete: the
  liquidity pull (1,550 of 5,760 tasks) and the ADS-B visits rebuild (`visits.csv` still holds only the F1 week). Cleaned up:
  4 orphan shell loops killed; `results/tables/ml_py_vs_cpp.csv` restored from the auditor's own backup.
- **Memory guard hardened** after the audit: total cap for a process and all its children (8 GB), honest reporting when a
  parent's tighter cap applies, invalid settings fall back with a warning, loud warning if it can't install. Tested.
- **All 8 interrupted jobs restarted:** 5 resumed from their saved progress (backtester, confidence C1+C5, thesis section,
  C++/Python trainer, Steps 2–4 + bot); the GPU sweep, liquidity study and casino-plane ML continue inside a new
  `recovery-fixes` workflow because their memory-hungry steps had to be rewritten first (streamed ADS-B visits build,
  streamed sweep CPU path, liquidity ledger repair, online-gambling factor loader).

## 2026-10-03 07:00–07:30 EDT (crash, recovery, owner decisions)
- **Crash at 06:56:** Windows ran out of committed memory (48.47 of 48.50 GB) because two agent scripts loaded far too
  much at once (GPU-sweep benchmark 16.3 GB; ADS-B visits build 9.8 GB). The desktop, VS Code/Claude Code and all 8
  running workflows died; no reboot. Full timeline and evidence: [incidents/2026-10-03_memory_crash.md](incidents/2026-10-03_memory_crash.md).
- **Memory guard added (D31):** `src/_memguard.py` + `src/__init__.py` cap every project Python process at 4 GB via a
  Windows Job Object (children inherit; `MEMGUARD_GB` to raise, `MEMGUARD_OFF=1` to disable). Tested: 1 GB ok, 5 GB -> MemoryError.
- **Stringent crash audit launched:** 6 Opus auditors (data integrity, code state of each interrupted workflow x3,
  environment + memory-guard review, memory-risk scan) -> `results/crash_audit/REPORT.md`. Nothing resumes until it's done.
- **Owner decision D32 (COVID-crash trades):** primary unchanged; new variant `skip_covid_window_trades` (skip any trade
  whose entry->exit window overlaps 2020-03..2022-06); the thesis must discuss the COVID **regime change** and the
  Feb-2020 trade (entered 2020-03-23 at the crash bottom, ~+13.5% of notional from crash volatility, not jets
  information; preliminary B1 Sharpe 0.82 -> 0.73 without it). No regime detector (owner: overkill).
- **Decision-log numbering fixed:** two IDs had been used twice by parallel writers. Step-4 combination -> **D29**,
  blend-framework adjustment -> **D30**; thesis references updated. Backup: `data/raw/DECISIONS_before_renumber.md`.
- **Earlier this morning (now documented):** first preliminary training run v0 (proxy target, gross): simple
  pre-registered rules beat the trained models (B1 Sharpe 0.82, B2 1.14; best trained model 0.13; PBO 0.70). The engine
  round-3 fix of the over-strict same-moment-fill rule landed before the crash; its re-test was interrupted.

## 2026-10-03 (engine round 3: fix over-strict same-moment-fill rule + 3 other blocking findings)
- **`engine.run_trades`'s `leg_fill_mismatch` check was over-voiding real trades (blocking, now
  fixed)**: it required every leg's fill `fill_ts` to match EXACTLY, not just the same session,
  so a leg whose first qualifying 1-minute bar lands a few minutes after another leg's (same
  session, same source, both still within the spec's 30-minute/before-the-close tolerance) was
  wrongly voided. On the real Databento parquet files (primary spec: MGM+WYNN vs RRR+BYD) this
  voided 30-45% of trades, almost entirely from BYD's Nasdaq-only bars starting a few minutes
  after the open — a sample-selection bias tied to one name's opening liquidity, not the cross-day
  problem the rule exists to stop (flagged independently by all 4 round-3 adversarial testers,
  real-data counts up to 45%/150-of-332 trades). Fixed: the comparison is now `(fill session,
  source)`, matching the rule's own stated consequence ("d0 is identical for all legs"); each leg
  still books its own fill price. New decision: [docs/DECISIONS.md](DECISIONS.md) D28.
- **Three more round-3 blocking findings fixed in the same pass**: (1) `signals.yoy` now rejects a
  monthly index with a missing month (its `shift(12)` silently mislagged on one, comparing e.g.
  2020-08 against 2019-08 with no error); (2) `engine._basket_hedge_beta`'s multi-symbol path
  (every real beta hedge, e.g. MGM+WYNN vs SPY) now uses the same O(1) prefix-sum machinery
  (`PriceStore._basket_cov_for`) as the single-symbol path, instead of re-summing the whole return
  history with pandas on every call; (3) `run_trades` now enforces the D20 whole-window dev/holdout
  boundary itself (`skipped_reason="straddles_holdout"`), not only via `sleeves.py`'s own filtering,
  so a trade entered in dev whose exit spills past `DEV_END` no longer completes on holdout-period
  prices in a `sample="dev"` result. Also: a non-finite (`NaN`/`inf`) trade weight is now rejected
  the same way as weight 0 (not a real trade either). Full write-up: [docs/engine.md](engine.md);
  binding spec changes: `notes/ENGINE_SPEC.md` "Implementation notes" (corrected/extended). Ran
  `python -m pytest tests -q -k "lib or engine"`: all failures from the four round-3 tester reports
  (`tests/test_engine_owner_rules.py`, `tests/test_engine_accounting.py`,
  `tests/test_engine_crosscheck.py`, `tests/test_engine_lookahead.py`) now pass, plus one
  previously-unrelated `tests/test_engine_calendar.py` test updated to the new D20 rule (it asserted
  the old "exit may spill into Jan 2025" behavior) and several non-blocking `xfail` notes (NaN
  weight, gapped `yoy` index, dev run reading holdout-only prices) converted to passing tests.

## 2026-10-03 (analysis wave 1: event study, correlation sweep, step0 follow-ups, vision-vs-parser QA)
- **Step 0 follow-up fix (blocking, now closed)**: `src/step0f_market_data.py`'s FRED `UMCSENT`
  (UMich consumer sentiment) release-lag assumption was 31 days, one day too short for two
  dev-sample months (2019-07 final released 2019-08-02; 2024-01 final released 2024-02-02) — a
  confirmed look-ahead bug. Raised to 33 days (full ALFRED scan confirms 32 days is the worst
  observed first-release lag). Re-ran `src.step0f_market_data` and `src.step0u_factor_library`;
  `tests/test_step0_followups.py` now 54 passed / 4 xfailed / 6 xpassed / 0 failed (was 3 failing);
  `tests/test_step0_market_yf.py` 65 passed; `tests/test_factor_library.py` unchanged at 19 passed /
  2 skipped. New decision: [docs/DECISIONS.md](DECISIONS.md) D25. Write-up:
  [docs/results/step0_data.md](results/step0_data.md).
- **Vision-vs-parser check finished, no parser bugs found**: hand-transcribed FAA OPSNET/TFMSC PDF
  pages (rendered to images, read by eye) matched the code parsers' CSV output in 100% of 8,748
  comparable cells (facility + national OPSNET, TFMSC data rows, TFMSC-vs-parquet, and a full 69-day
  parquet-vs-raw-`.xls` cross-check). The only mismatches (17 cells, 6 rows) are FAA TFMSC PDF
  "Sub-Total" rows that genuinely print wrong in the source PDF (a report-writer quirk, reproduced
  exactly by re-creating the FAA's own subtotal-break rule) and are never read by the parsers. Run:
  `python -m src.check_vision_vs_parser`. Write-up:
  [results/vision_vs_parser.md](../results/vision_vs_parser.md), summarized in
  [docs/results/step0_data.md](results/step0_data.md).
- **Step 1 event study finished (`pass_with_notes`)**: on the primary window (close(R-1)→close(R+1))
  the market shows no detectable reaction to NGCB releases — all 8 primary-window regressions have
  |t| < 1.5 (max 1.39, N=76 dev releases). Read strictly over all 16 pre-registered regressions
  (both windows, per `notes/ANALYSIS_PLAN.md`'s literal wording), the gate is **not** cleanly met:
  the secondary release-day window reaches |t|=1.91 (`bacc_handle_yoy`, one-at-a-time, p=0.056) —
  a close call, not a clean null (new decision D24). This round fixed two round-3 blocking findings:
  (1) the checkpoint previously only showed the primary-window regressions and silently never
  reported 8 of the 16 pre-registered specs — now all 16 are printed, with explicit max-|t|
  statements and a dynamic, three-branch gate line; (2) two hardcoded, false claims about the
  intraday chart's 1-minute-bar timing and the 16:00 "closing bar" were replaced with computed
  numbers (worst single-event timing shift 1.35%, chart-vs-daily-close endpoint discrepancy up to
  1.30%, both for the 2020-02 crash-window event) and the 16:00 bucket is now kept only for the
  Nasdaq-listed names (WYNN/RRR), with the NYSE-listed names (MGM/BYD) falling back to their 15:59
  RTH bar (decision D26). `tests/test_event_study.py`: 56 passed, 2 skipped (self-skips of the two
  now-removed false-claim guards), 1 xfailed (kept), 0 failed; `results/checkpoint_step1.md` is
  byte-identical across two clean reruns. Write-up:
  [docs/results/step1_event_study.md](results/step1_event_study.md).
- **Step 5 correlation sweep finished (`pass_with_notes`)**: 215 signals × 18 targets × 9 lags =
  34,830 cells; **1,105 of 31,782** eligible cells survive `q_bh<0.10` + split-half stability (every
  row still labelled `data_mined=True`, not a trading signal on its own). This round fixed a
  dev/holdout boundary leak the previous tester flagged (decision D20 supersedes D8: a trade's
  **exit**, not just its entry, must be ≤2024-12-31, and so must a descriptive target's own release
  date and a factor's own `__public` date) — 146 items (`straddles_holdout`) are now correctly
  dropped and reported, up from the old entry-only rule's 0. Re-ran against now-current data files;
  survivor count moved from the stale 1,068 to 1,105, exactly matching the previous round's own
  independent prediction for fresh data + D20 combined. `tests/test_sweep.py`: 68 passed, 1 failed
  (the one failure is a pre-existing test outside this job's owned files that still encodes the
  superseded D8 rule — flagged for its owner, not fixed here). Write-up:
  [docs/results/correlation_sweep.md](results/correlation_sweep.md).
- **New docs this batch**: [docs/results/step0_data.md](results/step0_data.md),
  [docs/results/step1_event_study.md](results/step1_event_study.md),
  [docs/results/correlation_sweep.md](results/correlation_sweep.md),
  [docs/data/model_data.md](data/model_data.md) (full column dictionary for
  `data/model_data.csv`), and [docs/SOURCES.md](SOURCES.md) (a first consolidated bibliography —
  government data, market data, web/news, academic methods, software — pulled from
  `data/factor_catalog.csv`, script header comments, and `docs/data/*.md`; to be extended as later
  jobs finish). Four new judgment-call rows added to [docs/DECISIONS.md](DECISIONS.md): D24 (Step 1
  gate scope), D25 (UMCSENT lag fix), D26 (intraday chart conventions), D27 (other-windows pool
  COVID rule, documented not changed).

## 2026-10-03 (batch ending ~02:20 EDT)
- **Step 0 data build checkpointed**: `data/model_data.csv` assembled and `results/checkpoint_step0.md`
  generated. Reproduces 5 of the owner's reference correlations within ~0.03-0.06 on the N=80
  non-COVID development window (2015-01..2024-12); `hold_luck` std is lower than the owner's number
  (3.46 vs 4.3 pct points, not reconciled further — not blocking). One upstream job (`market_yf`,
  `src/step0f_market_data.py`) is flagged `status=fail` for a macro look-ahead bug — see factor
  library note below for how this was independently fixed where it matters.
- **Factor library finished** (`pass_with_notes` after fix rounds): 195 factors across LVCVA,
  Harry Reid Intl, Macau DICJ, TSA/FRED/yfinance extras, and market/macro series ->
  `data/factors_monthly.csv` (142 x 391) + `data/factor_catalog.csv` + `src/lib/factors.py`
  `as_of()`. Bugs an Opus tester caught and that were fixed: a shutdown-delayed-release look-ahead
  bug for FRED real disposable income / personal saving rate / unemployment (2018-19 federal
  shutdown + 2025-26 delays), a Harry Reid Intl actual/rule mislabeling bug (56 real-dated months
  were wrongly tagged `rule`), a Harry Reid `'-'`-as-zero parser bug, missing per-factor citations,
  and an LVCVA "Clark County" gaming-revenue row-label bug. New write-up:
  [docs/data/factor_library.md](data/factor_library.md).
- Added **online-gambling draw-away factor** (`src/step0v_online_gambling.py` ->
  `data/factors/online_gambling_monthly.csv`: NJ DGE iGaming/sports wagering, Nevada mobile sports
  share — checked, not published in a usable split — and AGA quarterly US online share). Landed
  *after* the factor-library assembly run, so it is **not yet merged** into `factors_monthly.csv` /
  `factor_catalog.csv`; needs a re-run of `step0u_factor_library.py`.
- **PDF vision check finished**: 36 sampled pages (16 facility OPSNET, 10 national OPSNET, 10
  TFMSC) hand-transcribed from page images, every row's components checked against its printed
  total, 0 unreadable cells. Comparison against the code parser still waits on Step 0 (now
  checkpointed, so this can run next).
- **OpenSky visit-matching bug fixed and verified**: an arrival could be paired with a departure
  after that aircraft's *next* arrival, inflating dwell. Fixed by matching each aircraft's
  arrivals/departures as one time-ordered sequence, next-event-only. Effect: visits wrongly
  spanning another visit went from 254 to 0; median business-jet dwell 16.68h. FAA-style airport
  codes (LAS/HND/VGT) now used alongside the original ICAO code (`airport_icao`); new
  `match_status` column distinguishes real window-edge censoring from a genuine missing-event gap.
- **OpenSky extra weeks fetched** (owner-approved, "today's leftover credits only"): P4 (spring
  2019, 2019-04-24..05-01) and P5 (summer 2024, 2024-07-10..17), 1,440 credits, 47 of 48 planned
  calls completed (one departure chunk, KVGT 2024-07-16..17, was skipped by the job's own
  330-credit safety floor at 310 remaining). Total OpenSky spend today: 3,660 of 4,000 daily
  credits (2,220 + 1,440); 310 left; no further spend approved. These 2 weeks are cached but not
  yet folded into `data/opensky/visits.csv` — a follow-up job doing that (plus low-coverage/suspect
  flags) was still running at write time. Full detail:
  [docs/data/opensky_adsb_samples.md](data/opensky_adsb_samples.md).
- **ADS-B sample process incident**: while the ADS-B download job (`src/step0j_adsb_visits.py`) was
  mid-run, another process wrote status files directly into its output folder claiming an
  owner-approved scope cut to 2 windows. The ADS-B job treated an instruction embedded in a data
  file as unverified (per this project's standing rule), reverted those files, and kept the claim
  as a record (`data/adsb/UNVERIFIED_EXTERNAL_NOTE_NOT_FOLLOWED.txt`). The underlying directive
  does appear genuine in `notes/OWNER_DIRECTIVES.md` (~01:40), but as a result only the F1 Grand
  Prix window has any data (6 of 8 days fetched) and the Super Bowl/CNY window — one of the 2
  approved windows — has not been started. Owner confirmation requested in
  [docs/STATUS.md](STATUS.md). A provisional comparison also flagged the ADS-B sample's dwell times
  as implausibly short (median ~0.01h vs. OpenSky's hour-to-day medians) pending that job finishing
  — unresolved, noted in [docs/data/opensky_adsb_samples.md](data/opensky_adsb_samples.md).
- **Databento**: budget raised by the owner from $10 to $125 (`src/config.py DB_BUDGET_USD=125`).
  Spent so far: **$4.45** (47 logged requests — ohlcv-1h/1m pulls, MGM/WYNN tbbo spread sample,
  CZR pre-merger bars, small tester probes). Full order-book history for 4 names 2018-24 was
  rejected as too expensive ($144 MBP-10 / $101 MBO); instead a multi-venue liquidity study
  (job cap $40) is sampling ~140 days of 10-level books across every lit US exchange Databento
  offers, plus venue trades and auction imbalance, to measure deployable liquidity and slippage.
- Housekeeping incident (previously logged): an agent had copied 144 poppler files into
  `%APPDATA%\npm`; moved to `_cleanup/npm_poppler_copies/`.

## 2026-10-03
- Project scaffolding: `src/config.py` (paths, dates, universe, holdout guard, Databento key loader), `.env` (key, gitignored), `.gitignore`, folders `data/ results/ tests/ notes/ docs/`.
- Discovered the handoff's "already built" CSVs (`model_data.csv`, `opsnet_*.csv`, `strip_gaming_monthly.csv`) were not in the folder → Step 0 rebuilds them from the raw FAA PDFs/HTML and from NGCB/UNLV web sources.
- Installed Python packages: yfinance, scikit-learn, statsmodels, matplotlib, scipy, pymupdf, lxml, pyarrow, pandas_market_calendars, backtrader, plotly, pytest.
- Unpacked the backtrader starter to `_framework/`.
- Launched in parallel: Step-0 data build (7 jobs), backtester engine build (`src/lib/`), and a vision check that transcribes sampled PDF pages from images.
- Scope added by owner: internet factor library for correlation sweeps; trained model with strict anti-overfitting controls; citations for every source (`docs/SOURCES.md`, coming); ML "casino-plane" detector (plane type + stay duration) feeding a new signal.
- Checked data access: OpenSky anonymous historical = blocked; with the owner's credentials (`credentials.json`, gitignored) a 1-day airport query costs 30 of 4,000 daily credits → used sparingly (≤2,500) for a 2019 pre-COVID sample. ADSB.lol open archive used (streamed, not stored) for a 2023-24 per-plane sample. TFMSC file confirmed DAILY → stay-length can be estimated statistically from arrival/departure counts.
- Launched workflows: casino-plane ML, OpenSky 2019 sample, internet factor library.
- PDF vision check finished: 36 sampled pages (16 facility OPSNET, 10 national OPSNET, 10 TFMSC) transcribed from page images into `data/raw/vision/*.csv` (all row identities balanced; 0 unreadable cells). Comparison against the code parser runs once Step 0 finishes.
- Housekeeping: a vision agent had installed poppler (winget, user scope) and copied 144 poppler .exe/.dll files into `%APPDATA%\npm` (on PATH). Those 144 files were moved out to `_cleanup/npm_poppler_copies/` (reversible; your pnpm files untouched). The winget poppler package itself is still installed — uninstall with `winget uninstall oschwartz10612.Poppler` if you don't want it.
- Owner request: ML trainer written twice — a Python reference (`src/ml/trainer_py.py`) and a C++/OpenMP version (`cpp/ml_trainer/`) — from one exact shared spec (`notes/ML_SPEC.md`), run side by side and diffed (`src/ml/compare_py_cpp.py`). C++ risks covered by MSVC AddressSanitizer, debug STL bounds checks, clang-tidy, and fuzzed differential tests.
- OpenSky 2019 sample finished: 21,625 visits at LAS/HND/VGT over 3 pre-COVID weeks; 2,220 credits used (cap 2,500; 1,750 left today). An Opus tester found a visit-matching bug (an arrival could be paired with a departure after the plane's *next* arrival, inflating long stays) → offline fix + re-test running (no new API calls).
- Scope trimmed per owner (limited compute): ADS-B archive sample reduced from 48 days to 16 (F1 GP week, Super Bowl/CNY week). Skipped days are labelled `skipped_by_scope` in `data/adsb/_status/`.
- Added a simple **online-gambling usage** factor (draw-away): NJ DGE iGaming & online sports, Nevada mobile sports share (if reported), AGA national quarterly — with release dates and citations.
- OpenSky visit-matching bug fixed and re-verified (0 visits now wrongly span another visit; median business-jet stay 16.7 h).
- Compute: installed CuPy (GPU numpy) — sweep bootstraps run ~10× faster on the Quadro P1000; C++/OpenMP handles exact heavy loops (model training, overfitting tests). RAM/disk used as caches.
- OpenSky per-plane sample finalized: 35,791 visits across 5 weeks (2019 Jan/Apr–May/Sep/Nov + 2024 Jul), low-coverage days and suspect visits flagged; no further credits used (310 left).
