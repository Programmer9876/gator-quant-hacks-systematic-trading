# ANALYSIS PLAN (pre-registered before seeing any backtest results — written 2026-10-03 while data/engine were building)

All analysis is on the DEVELOPMENT sample only (signal months ≤ 2024-12, trades entering ≤ 2024-12-31). Skip signal months with
covid_flag == 1. Every run is logged with `src.lib.runlog.log_run`. Primary spec = HANDOFF sleeves exactly; everything else is a
variant (primary=False). Universe: basket EW(MGM, WYNN); primary hedge EW(RRR, BYD) dollar-neutral; robustness SPY beta-neutral.
LVS is never used for Vegas signals. CZR not used in dev period except as a robustness basket member (through 2026-02-25 only).
MGM People Inc. bid period (data/corporate_events.csv): report every sleeve with and without trades whose holding window overlaps it.

## Timing conventions (see docs/DECISIONS.md D3)
- Unknown intraday release time → info_ts = public date 17:00 ET → fill at next session's first RTH 1m bar open (fallback daily open).
- Sleeve B(i) "live ADS-B": month t is complete at midnight, own processing overnight → info_ts = first trading day of t+1 at 09:30 ET.
- Sleeve B(ii) conservative: tfmsc_conservative_public at 17:00 ET.
- NGCB exit rule ("close of the trading day after the NGCB release"): exit = close of next_trading_day(ngcb_public(t)).
- Timing robustness for A: optimistic info_ts = public date 09:30 ET; conservative = next trading day 10:00 ET.

## Step 1 — event study (src/step1_event_study.py)
Per NGCB release R (data month t, dev, non-COVID): hedged return close(R−1) → close(R+1) [primary] and close(R−1) → close(R).
OLS (HC1 robust SE) of hedged return on strip_total_win_yoy, bacc_handle_yoy, hold_luck: jointly and one at a time; also
"surprise" versions (value minus trailing-12m mean of that yoy). Placebo: same regressions on 200 random non-release windows.
Variance ratio: |hedged ret| on release windows vs all other 2-day windows. Hourly path: mean cumulative hedged return by hour
from R−1 close to R+1 close (Databento 1h, RTH), split into top vs bottom tercile of strip_total_win_yoy surprise.
Gate: if all |t| < 1.5 say plainly "market does not react to NGCB numbers" and flag Sleeves A/B as limited trading value.
Outputs: results/tables/event_study_*.csv, results/plots/event_study_*.png, results/checkpoint_step1.md.

## Step 2 — sleeves gross (src/step2_sleeves.py)
z = expanding_z(signal, min_periods=12, exclude=covid_flag, past_only=True).
- A: z(excess_natl); info_ts = opsnet_public(t) 17:00; exit close of trading day after ngcb_public(t); weight = clip(z,±2). Skip if exit ≤ entry.
- B: z(longrange_excess_natl) [robust: z(lr_share_chg)]; versions (i) live and (ii) conservative; exit as A.
- C: after ngcb_public(t) (17:00 rule): z(hold_luck) < −1 → +1, > +1 → −1, else flat; hold 20 trading days [robust 5].
Variants logged: SPY beta hedge; with/without MGM-bid period; past_only=False; min_periods 24; timing optimistic/conservative.
Outputs: results/tables/sleeves_gross.csv, trade lists results/tables/trades_<sleeve>.csv, plots, results/checkpoint_step2.md.

## Step 3 — costs (src/step3_costs.py)
CostModel: fee 1 bp + measured half-spread (data/half_spread.csv; default 3 bps) + 0.7·σ60·√(notional/ADV60$) per side per leg;
borrow 0.5%/yr on short legs. Base notional $1M/side at |w|=1. Sensitivities: 2× spread; impact_k 1.0. Gross vs net per sleeve.

## Step 4 — metrics & combination (src/step4_metrics.py)
Per sleeve: Sharpe (daily, ×√252), max DD, Calmar, hit rate, n trades, mean trade gross/net, trade t-stat (+ Newey-West).
Capacity curve: net Sharpe vs notional $100k → $20M. Combined: equal-average of sleeve daily net returns (each sleeve already
∝ its z) then vol-target 10% annualized with 60-day trailing vol lagged one day. Blend: the repo has no live portfolio; as a
proxy, use the owner framework's example strategies (dual_ma on SPY, momentum-rotation portfolio from
_framework/.../examples/strategies) re-run on yfinance daily data, and report blended Sharpe/MDD/correlation. Results table with
the primary spec highlighted and all variants listed (from runs.csv).

## Step 5 — correlation sweeps (src/step5_correlation_sweep.py)  [does not need the engine]
X (signals): every aviation column in model_data (vegas_yoy, excess_natl, excess_tebpbi, natl_control_yoy, bizjet_yoy,
bizjet_excess_natl, longrange_yoy, longrange_excess_natl, lr_share, lr_share_chg, longrange_ext variants, foreign_*), per-airport
splits, event-weekend excess ops, macro yoy/changes (lag-respecting), HSI/CNY/VIX, Macau names' returns.
Y (targets): gaming yoy (bacc_handle, bacc_win, slot_handle, slot_win, nonbacc_table_handle, strip_total_win), hold_luck,
gaming "surprises", and tradeable returns: hedged spread over the Sleeve-A window, NGCB release-window return, next-month hedged
return, MGM-only/WYNN-only versions.
Lags k = −2..+6 months (X at t−k). Pearson + Spearman, N, p, Benjamini-Hochberg q over the whole sweep, block-bootstrap 90% CI,
split-half stability (2016–2019 vs 2022–2024 non-COVID). Heatmaps. Big multiple-testing warning in the write-up.

## Step 6 — other signals (src/step6_other_signals.py), all variants (primary=False)
- A-variants: excess_tebpbi control; bizjet_excess_natl; per-airport (LAS-only, HND+VGT only); raw vegas_yoy (no control).
- Event-weekend whale signal: Vegas private ops on major-event days (data/vegas_events.csv, opsnet_daily) vs same event prior
  year minus national control; known at opsnet_public(t).
- CNY seasonality: cny_month interaction with Sleeve B (whale) and C.
- Hold-luck in dollars (luck_dollars_k) version of C; slot-hold luck if computable.
- (DROPPED per owner 01:10 — no non-Vegas signal sleeves. Macau GGR is used only as a draw-away / exposure CONTROL, see below.)
- Regime filter: Sleeve A flat when VIX (prior close) > 30.
- Gaming nowcast surprise: expanding OLS of strip_total_win_yoy (and slot/bacc handle yoy) on jets signals using only past
  months; signal = nowcast − trailing-12m mean yoy; trade with Sleeve A timing.

## Step 7 — trained model (src/step7_model.py)
Decision time = opsnet_public(t) (Sleeve A timing). Target = hedged spread return over the Sleeve-A window (realized by exit).
Features (all public by decision time): aviation z-scores for month t; gaming yoy + hold_luck for month t−1 (NGCB(t−1) is out
late month t); 1m/3m hedged-spread momentum to decision date; VIX prior close; macro with release lags respected; cny_month.
Models: ridge (primary ML), elastic-net, logistic (sign), shallow gradient boosting (max_depth 2, ≤100 trees). Walk-forward
expanding window, min 36 training months, PURGE training rows whose target window ends after the decision time; scaler/imputer
fit on training rows only; hyperparameters fixed a priori or chosen by inner time-series CV within the training window.
Prediction → weight = clip(expanding z of predictions, ±2) → engine (net costs) → metrics; compare to Sleeve A. Feature
importances / coefficients over time. Expect overfitting with ~80 months — report honestly.

## Opus test lenses for analysis
leakage-trace (every feature timestamp vs decision time), independent re-computation of sleeve P&L by a different method,
statistics validity (overlap, NW, multiple testing), spec conformance vs HANDOFF, reproducibility (rerun → identical outputs).

## Stop
After Steps 1–7 + docs: STOP. Ask owner to approve the holdout run (Step 8, `RUN_HOLDOUT=1`, run once).

---
# SCOPE ADDITIONS (owner, 2026-10-03 ~01:00)
Owner: "build the model testing the correlation sweep engine with all the factors (pulled from internet), then the backtesting
where training needs to occur but must avoid overfitting; citations for ALL sources (FAA OPSNET, TFMSC for LAS/HND/VGT...);
ML to detect stochastically what type of plane and how long it stays → likely casino plane → incorporate into main thing."
Owner's TFMSC source: https://www.aspm.faa.gov/tfms/sys/Airport.asp (TFMSC Airport report, LAS/HND/VGT, daily 2015-01-01..2026-08-31).

## Feasibility facts (checked)
- TFMSC file is DAILY by aircraft type with arrivals & departures → dwell-time distribution per type class is estimable from
  aggregate counts by stochastic deconvolution (departures(t) ≈ Σ_k p(k)·arrivals(t−k) + based-aircraft flows).
- OpenSky REST: anonymous → 403 "You cannot access historical flights". Not usable without an owner account.
- ADSB.lol open archive (GitHub adsblol/globe_history_2023/2024/2025, ODbL licence → attribution required): one tar per day,
  ~2-3.2 GB (split .aa/.ab), contains per-aircraft traces (with reg/type/ownOp metadata). Download ≈19 MB/s. Disk free ≈40 GB →
  MUST stream-process (never store tars). Used as a tail-level GROUND-TRUTH SAMPLE (dev period only, ≤2024-12-31).

## Casino-plane model (Sleeve D candidate; variant, not primary)
1. ADS-B sample (pre-registered windows, 8 consecutive days each, dev period): extract every visit to LAS/HND/VGT (+ control
   airports TEB, PBI, VNY, SDL, OPF): icao, reg, type, ownOp, arrival/departure times, dwell hours, origin/destination.
2. Reference data: FAA Releasable Aircraft Registry (registrant type: individual/LLC/corp/govt; mode-S hex), OurAirports.
3. Dwell deconvolution on TFMSC daily counts per type class × airport; expanding re-estimation (past data only); validated vs (1).
4. Weak-supervision labels on ADS-B visits (labeling functions: dwell 1–4 nights, Thu–Sat arrival, large-cabin, private/LLC/
   charter owner, long origin distance / international, event weekends; negatives: tours, flight schools, cargo, airlines,
   medical, government, based aircraft, day trips) → probabilistic label model (Dawid–Skene EM) → calibrated classifier →
   P(casino | type class, airport, dow, dwell bin, origin distance).
5. Bridge to history: casino-weighted daily arrivals from TFMSC (type-level propensities × counts, + dwell-model share of
   multi-night visitors) → monthly casino_jet_index, yoy, excess vs control → signal with Sleeve-B timing.
   LOOK-AHEAD FLAG: propensities learned from 2023-24 ADS-B applied to 2016-22 backtest. Robustness: a-priori (unlearned) weights.
   Holdout use is clean (weights from ≤2024 data only).

## Factor library from the internet (correlation-sweep inputs), each with release-lag metadata
LVCVA monthly executive summary (visitors, convention attendance, occupancy, ADR, RevPAR), Harry Reid Intl passengers/ops,
Macau DICJ monthly GGR, TSA throughput, FRED extras, market series (step0), TFMSC control airports via the owner's TFMSC site
(optional, if the form can be queried). Output data/factors_monthly.csv + data/factor_catalog.csv (source, URL, citation,
release rule).

## Overfitting controls (mandatory for all trained models / selected variants)
Walk-forward expanding window; purge + 1-month embargo; scalers/feature selection fit inside training folds only; hyperparams
fixed a priori or nested time-series CV; small feature sets + regularization; simple baselines (Sleeve A, equal-weight z
composite) reported alongside; Deflated Sharpe Ratio (Bailey & López de Prado 2014) using N trials from runs.csv; Probability
of Backtest Overfitting via CSCV (Bailey, Borwein, López de Prado & Zhu 2017); BH-FDR in sweeps; correlation-sweep picks are
labelled "data-mined" and haircut; holdout untouched until owner approval.

## Citations
docs/SOURCES.md: every data source (publisher, title, URL, query parameters, date accessed, licence/terms), every
method reference, every news source used for release dates / corporate events. Each dataset doc links its citations.

## Compute plan (owner asked about splitting training load, 2026-10-03)
Machine: i7-8750H 6C/12T, 15.5 GB RAM (~4.5 GB free while 6 workflows run), NVIDIA Quadro P1000 4 GB + Intel UHD 630.
- Models are small-data (≈100–120 monthly obs for stock models; ≤ tens of thousands of visits for the casino-plane classifier):
  ridge/logistic/shallow GBM train in seconds. Extra Claude sessions/agents do NOT add compute (all Python runs on this laptop).
- Parallelize inside Python: joblib `n_jobs=6` for walk-forward folds, bootstraps, CSCV/PBO, sweep cells; never run more than
  2 heavy (>2 GB RAM) processes at once; use float32 / chunked reads for TFMSC & ADS-B.
- GPU: not needed (transfer overhead > gain at this size; deep nets would overfit ~100 samples). Optional `xgboost` with
  `device="cuda"` only if a model ever exceeds ~1 min/fit.
- Real bottlenecks: network (ADS-B streaming ~19 MB/s), single-threaded parsing, RAM.


# OWNER DIRECTIVE — VEGAS FOCUS (2026-10-03 ~01:10, binding for all downstream work)
- All SIGNALS come from Las Vegas jets (LAS/HND/VGT). No other destinations' jet data (Macau = mostly land/ferry traffic and
  opaque data; Atlantic City overshadowed by NYC; Monaco = Europe, other drivers). Do not add sleeves for other locations.
- Non-Vegas series are allowed only as FACTORS answering "does this pull customers toward/away from Vegas?" or as CONTROLS:
  * draw-away / competition: Macau GGR & visitation (Asian baccarat whales choosing Macau vs Vegas, e.g. Macau reopening
    Jan 2023), luxury/wealth proxies, US macro, airfare/jet fuel, TSA volumes, regional/sports-betting competition.
  * exposure control: MGM/WYNN own Macau operations (RRR/BYD do not) → Macau moves add non-Vegas noise to the hedged spread.
    Robustness variant only: also hedge Macau exposure with 2282.HK / 1128.HK (or ex-Macau beta), never a primary change.
- Correlation sweep must tag each factor with category ∈ {vegas_jets, vegas_demand, vegas_gaming, draw_away, macro_wealth,
  market_control} and report results by category; the model's feature set is Vegas-centric (vegas_jets/vegas_demand/
  vegas_gaming) + at most a few draw_away/macro controls chosen a priori.
- ESCALATION: if a bug survives 2 fix rounds, escalate the fix to a Fable agent (model: 'fable') with the full failure history.

# FINAL DELIVERABLE — THESIS (owner, 2026-10-03 ~01:12)
"When done, write the thesis and cite everything — and I mean everything — and check the links work."
- docs/THESIS.md (+ rendered HTML/PDF at the end): abstract; hypothesis; data (every source); methodology (pre-registered spec,
  timing/no-look-ahead, costs, casino-plane ML, factor library, sweeps, trained model + overfitting controls); results (primary
  highlighted, ALL variants from runs.csv, deflated Sharpe, PBO); holdout section (pending owner approval); limitations;
  conclusion; references. Written for hackathon judges / quant readers; numbers only from results files.
- Citations: EVERY data source (publisher, title, exact URL incl. query params, date accessed, licence), every method paper
  (Newey–West 1987, Benjamini–Hochberg 1995, Bailey & López de Prado 2014 DSR, Bailey–Borwein–López de Prado–Zhu 2017 PBO,
  Dawid–Skene 1979, Ratner et al. 2017 Snorkel, Little 1961, Almgren et al. 2005 / square-root impact, Hoerl–Kennard 1970,
  Zou–Hastie 2005, Friedman 2001 GBM, Platt 1999, Zadrozny–Elkan 2002, Efron 1979 / Künsch 1989 block bootstrap, Schäfer et
  al. 2014 OpenSky, etc.), every software package (pandas, numpy, scikit-learn, statsmodels, backtrader, databento, yfinance,
  pymupdf, ...), every news article used for release dates / corporate events, the owner's framework zip.
- LINK CHECK: src/check_links.py extracts every URL from docs/, THESIS, SOURCES.md, src/ comments, data/*.csv source columns;
  GETs each (polite, retries, browser UA), records status/final URL/date in results/tables/link_check.csv; broken links are
  fixed, replaced, or given a Wayback Machine snapshot (https://web.archive.org/...) and flagged. Opus citation auditor checks
  each cited claim actually matches its source.

# SLIPPAGE / ORDER BOOK (owner asked ~02:00) — decision D13
Priced with get_cost: full-history XNAS MBP-10 for MGM/WYNN/RRR/BYD 2018-05..2024-12 = $144; MBO = $101 (both far over the $10 cap).
Targeted MBP-10, 4 syms x 20 days x (first 60 min + last 30 min) = $0.50.
Plan (Step 3, after trade lists exist): pull XNAS **mbp-10** (10 levels, enough to walk the book; MBO adds nothing for slippage)
for MGM, WYNN, RRR, BYD around the ACTUAL entry (fill minute ±30 min) and exit (last 30 min) times of a sample of ~20 dev trades
+ the 20 random dev days already used for tbbo. Budget ≤ $1.50 → total Databento ≈ $6 (< $10 cap; get_cost before every pull).
Use: "walk the book" cost for order sizes $100k..$5M per name vs the cost model (fee + half-spread + 0.7σ√(Q/ADV)); report model
error by size; calibrate impact_k at small sizes only. Caveats (write in docs/thesis): XNAS = one venue (~15-25% of consolidated
volume for NYSE-listed MGM/BYD; WYNN and RRR are Nasdaq-listed — corrected 09:30, per SEC company_tickers_exchange.json) → single-venue depth OVERSTATES slippage for size (conservative);
real execution would route across venues / use the opening auction or VWAP; instantaneous depth does not capture metaorder
impact for $5M+ — the square-root law (Almgren et al. 2005; Tóth et al. 2011) stays the model for the capacity curve.
Variant: execution as 30-min VWAP from 1m bars after the info time (no extra data needed).

## Compute plan v2 (owner ~03:10: "use RAM/GPU/disk… remember we're using C++ too")
Benchmarked: CuPy (cupy-cuda12x[ctk], pip --user) on Quadro P1000 works. Sweep-style bootstrap (2,000 cells × 2,000 reps,
N=96, float32): CPU numpy 10.3 s vs GPU 1.04 s (×9.9), max |diff| 6e-7. P1000 FP64 is 1/32 rate → never use GPU for exact work.
Division of labour:
- C++/OpenMP trainer (cpp/ml_trainer, float64, exact parity with src/ml/trainer_py.py): walk-forward model fits, PBO/CSCV,
  Sharpe block bootstrap, permutation tests for FINAL selected signals.
- GPU/CuPy float32 (optional path, auto-fallback to numpy): correlation-sweep bootstrap CIs + permutation nulls over all cells
  (approximate statistics only; p/q-values for reporting come from exact float64 formulas). Must have a parity test vs numpy
  (|Δr| < 1e-5) and work when CuPy is absent (owner's laptop may lack it).
- Python/numpy: everything else + reference implementations.
- RAM/disk: caching only (parquet caches; no re-parsing / re-downloading). Background streamers at BelowNormal priority.
TODO wave 2: GPU pass on src/lib/sweep.py (after analysis-wave-1 finishes editing it) + benchmark table for the thesis
(Python vs C++ 1 thread vs C++ 12 threads vs GPU).

# DEV/HOLDOUT BOUNDARY (binding for every step, 03:15) — decision D20
DEV = the ENTIRE window used (trade entry→exit, event window, target window, any price used) is ≤ 2024-12-31. Signal
months 2024-11/2024-12 whose releases/exits fall in 2025 are holdout. Applies to: event study, sweep tradeable targets, sleeve
trade lists, engine sample filter, ML targets/training rows, factor public dates. Report how many items were dropped as
'straddles_holdout'. (Testers flagged this independently in 5 jobs.)

# VARIANT ADDED (owner 03:55, D21): skip_covid_base
Every sleeve (Step 2/3/4) and the model (Step 7) also report a variant that skips signal months with covid_base_flag==1
(2022-07..2023-06) in addition to covid_flag months. Primary unchanged.

# GPU SWEEP PASS (owner noticed GPU idle, ~04:00) — run after analysis-wave-1 sweep job finishes
Add to src/lib/sweep.py an optional CuPy path (auto-fallback numpy): exact permutation p-values with B=100,000 permutations
per (signal,target,lag) cell (resolution 1e-5, needed for BH-FDR across tens of thousands of tests) + block-bootstrap CIs.
float32 on GPU; parity test vs numpy on a subsample (|Δp| within Monte Carlo error, |Δr| < 1e-5). Report GPU vs CPU timings
in the thesis compute table. Keep the analytic t-test p-values too.

# CONFIDENCE PACK — pre-registered 2026-10-03 ~05:40, BEFORE any backtest P&L exists (owner: "improve confidence without cheating")
Owner declined new data (no history extension, no weekly variant). These checks are fixed now and reported regardless of outcome:
C1 Mechanism / nowcast: walk-forward (expanding, past-only) OLS predicting bacc_handle_yoy, slot_handle_yoy, strip_total_win_yoy
   for month t from jets signals for month t (excess_natl, longrange_excess_natl, lr_share_chg), evaluated at decision time
   (before ngcb_public). Report out-of-sample R², correlation of forecast vs actual, and whether forecast − naive (trailing mean)
   predicts the NGCB surprise. Dev only (D20).
C2 Falsification: (a) placebo airports — replace Vegas jets with TEB/PBI private-ops YoY (tebpbi_control_yoy) as the Sleeve-A
   signal; (b) placebo assets — run Sleeve-A trades on a non-Vegas pair (e.g. XLY vs SPY, or HLT+MAR vs SPY); (c) timing
   shuffle — 1,000 random circular shifts of the signal month vector (min shift 6 months), distribution of Sharpe.
   Expected: no edge. Any 'edge' surviving placebos is reported as a warning sign.
C3 Permutation p-value of each primary sleeve's net Sharpe: permute signal weights across dev months 10,000× (C++ permtest /
   overfit backend), keep returns fixed; p = (1+#perm ≥ obs)/(B+1).
C4 Consistency grid: sign and t of each primary sleeve in 2016–19 vs 2022–24, MGM-only vs WYNN-only legs, RRR+BYD vs SPY hedge,
   skip_covid_base variant. Report as a table; count of same-sign cells.
C5 Power analysis (before results are read): minimum detectable annualized Sharpe / mean trade return at α=0.05, power 0.8,
   given each sleeve's dev trade count (A≈66, B_live≈66, C20≈31) and trade frequency; state plainly what cannot be detected.
These belong to Step 4 (C3–C5), Step 6/7 (C1–C2). None of them may change the primary spec.

# EXECUTION REALISM VARIANT (owner asked about unlimited-liquidity fills, ~05:50)
Framework note (for thesis): the owner's backtrader starter uses the default BackBroker (setcash only; no filler, no slippage,
no commission) → market orders fill in full at the next bar's open = unlimited liquidity, independent of data granularity.
backtrader supports bt.broker.fillers.FixedBarPerc / BarPointPerc and set_slippage_perc; the example sets none.
Our engine charges fee + half-spread + square-root impact but fills the whole order at one price. Add variant (Step 3/4,
capacity curve): PARTICIPATION-CAPPED VWAP fill — split each leg's order over consecutive 1m bars from the fill time, taking
≤ 10% (and 5%, 20% sensitivities) of each bar's volume (scale Databento XNAS bar volume to consolidated using the per-symbol
XNAS share from data/databento_coverage.csv / liquidity study), fill price = volume-weighted price of those bars, plus fee and
half-spread; if not complete within 60 minutes, report the unfilled fraction (no silent completion). Exits symmetric before the
close (ending at 16:00, using the closing auction volume share from the liquidity study for the final bar). Report net Sharpe vs
notional under both execution models.

# THESIS CITATION RULES (owner ~05:55: "cite all of that and put that in the thesis ... anything cited has in text citation")
- Every external factual claim carries a numbered in-text citation; every reference is cited at least once; no invented sources.
- Gate before publishing the thesis: python -m src.check_citations docs/THESIS.md --links must exit 0 (no orphan markers, no
  uncited references, no duplicates) + src/check_links.py --force final run; Opus citation auditor verifies each cited
  sentence is supported by its source (quote evidence).
- Must include: execution & liquidity modeling section (docs/thesis_sections/execution_liquidity.md, being drafted) covering
  backtrader's default unlimited-liquidity fills vs our cost model vs order-book limits (static book, hidden/off-exchange
  liquidity), participation-capped VWAP variant, Databento single-venue caveat, data-cost decision (D13/D14).

# DEMO DELIVERABLE (owner ~06:00: "give me instructions on how to run the backtester so I can see it trade on live tickers after fees ... demo a pnl and positions")
After the bot passes: docs/DEMO.md with copy-paste commands (Windows PowerShell + Git Bash) for:
 (1) REPLAY demo on the DEV period (e.g. 2024-01..2024-12): python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31
     → prints each day's orders, fills (price, shares, fee split), positions, cash, realized/unrealized P&L after all costs,
     exposure; writes an HTML report (src/lib/report_html.py) + CSV ledger.
 (2) PAPER demo on live tickers: python -m src.bot.run_bot --mode paper → today's signal/targets from the latest public data,
     current quotes for MGM, WYNN, RRR, BYD (and SPY) via yfinance (≈15-min delayed, free; label it), orders sized and
     costed with the same CostModel, fresh paper ledger started TODAY (results/bot/paper_ledger.*), mark-to-market on each run.
     Must not compute any historical 2025–26 performance (holdout locked until owner approval).
 (3) How to read the output; how to reset the paper ledger; how to schedule a daily run (Windows Task Scheduler one-liner).
Live (real-money) mode stays a refusing stub (needs --i-understand-real-money + Webull creds; never enabled by the AI).

# OWNER DECISION D32 (07:15): COVID-crash trades - keep spec, add variant, discuss regime change
Primary unchanged (skip signal months with covid_flag==1). New variant `skip_covid_window_trades`: also skip any trade whose
holding window (entry fill -> exit close) overlaps 2020-03-01..2022-06-30. Run for EVERY sleeve (Steps 2-4), the confidence
pack (C2-C4) and the model (Step 7); report counts of trades affected per sleeve. Thesis must include a REGIME CHANGE section:
COVID as a structural break (Nevada casino closure 2020-03-17, reopening 2020-06-04), the Feb-2020 Sleeve-A trade (entered
2020-03-23 at the crash bottom, exited 2020-03-27, ~+13.5% of notional from crash volatility; preliminary B1 Sharpe 0.82->0.73
without it), and that many trades the jets signal called correctly in normal regimes were overwhelmed by regime moves.
No regime-change detector (owner: overkill). Cite sources for the closure/reopening dates and market-crash facts.

# MEMORY SAFETY (after the 06:56 crash, D31) - binding for every future job
All project Python runs under src/_memguard.py (4 GB/process; raise MEMGUARD_GB only with a written reason). Max 3
memory-heavy Python processes at once. Never load all ADS-B points or materialize cells x permutations arrays: chunk.

# FINAL-THESIS-WAVE TODO (from the execution-section citation audit, 09:30) — do these before publishing the thesis
1. src/check_citations.py: false PASS when a reference number is duplicated inside a tight list (no blank lines) — fix + test
   (the publish gate relies on this checker). Cosmetic: summary over-counts range members as distinct markers.
2. docs/data/liquidity_sources.md: FINRA 'Individual Accounts' misattribution (~line 77 and the FINRA Query API row ~160);
   Cboe row says 'of matched volume' but the figures are shares of total consolidated volume.
3. NYSE National (XCIS.TRADESBBO: trades + BBO, no depth, from 2023-03-28) was omitted from the per-venue trades pull →
   lit volume understated / off-exchange share overstated for 2023+ sample days. Amend D14 wording and pull its trades for
   the 2023+ sample days (cheap; get_cost first; same job budget) before the venue-share numbers are final.
4. src/check_links.py allowlist: hist.databento.com metadata endpoint (401 without key, by design); FINRA metadata URL
   (HEAD 404 / GET 200 → retry GET on HEAD 404).
5. docs/THESIS.md: refs 45-47 point to liquidity_sources.md §7 (should be §8); ref 23 (Almgren et al.) add the working-paper
   URL; §4.3 daily-open fallback wording must match ENGINE_SPEC rules 1/7; merge execution_liquidity.md using the E→n map
   in its builder report (E6 replaces ref 15's text); E9 Kyle (1985) note JSTOR as source of end page 1335.
6. Add [E4] to the sizer/filler sentence (§1 lines ~24-26) of the execution section.
7. SEC filings (owner 12:25: "make sure SEC is cited"): every SEC EDGAR filing used anywhere (D39 online exposure in
   data/regime/online_exposure.csv; any operator figure) is cited in the thesis where its numbers appear AND listed in
   docs/SOURCES.md: company, form (10-K/10-Q/8-K), fiscal period, filing date, accession number, EDGAR URL, accessed date.
8. Flight-data limitation (owner 12:25): say plainly that the backtest relies on limited FAA flight data (monthly/aggregate
   OPSNET + TFMSC counts, no aircraft identities, release lags and revisions) plus small per-aircraft samples (OpenSky,
   ADS-B archives); a real trading strategy would pull a live flight-tracking database (e.g. the OpenSky Network) - still
   a limitation (coverage, licensing, privacy-blocked aircraft, history before the 2020 ADS-B mandate). Draft text:
   docs/thesis_sections/limitations_flight_data.md.
9. Merge the parallel-wave section drafts in docs/thesis_sections/ (results_sweep_casino_plane, confidence_and_overfitting,
   regime_channel_substitution, literature_review, methods_engine_verification, limitations_flight_data) into THESIS.md -
   update [PENDING] parts with real results, renumber their references into the global list; do not rewrite them from scratch.
10. OpenSky round 2 (D42): cite results/opensky_round2.md - the FAA-vs-OpenSky coverage table in the flight-data
    limitation (item 8) and the closure/reopening private-jet snapshot in 'Regime change and channel substitution'.

# REGIME + ONLINE-OFFSET PRE-REGISTRATION (owner 2026-10-03 ~12:00, written BEFORE any real Step 2-4 P&L exists)
Owner: COVID was a black swan, so no finance indicators (VIX etc.); want a simple regime rule close to "trade = 0", and a
more complex case where online gambling partly offset lost in-person revenue ("a dock on in-person gambling rev, heavily
depends on user use ... a real hole in the thesis").
R1 CLOSURE (trade = 0): no trade whose holding window overlaps a Nevada state-ordered casino closure
   (2020-03-17 .. 2020-06-03 inclusive; public the day announced; cite the Governor's directive / NGCB).
R2 AIR-TRAVEL DISRUPTION (trade = 0), real-time, domain-based: TSA checkpoint throughput (daily, public next day, 2019+).
   x_t = 28-day average. Normal level N_t = average of x over the prior 365 days (only data public before t).
   Onset when x_t < 0.50 * N_t -> state DISRUPTED and the baseline B = N at onset is FROZEN.
   End when x_t >= 0.85 * B (and at least 28 days after onset). No trade whose entry happens in a DISRUPTED state.
   Before 2019 (no TSA data) the state is NORMAL (documented). Sensitivity: onset 0.40/0.60; recovery 0.80/0.90.
   Robustness detectors with the same frozen-baseline logic: Harry Reid total passengers (monthly, its public dates),
   Harry Reid INTERNATIONAL passengers (monthly) - the owner's point that international customers came back last.
R3 = R1 OR R2 (primary regime variant).  The hindsight variant D32 (skip_covid_window_trades) stays for comparison.
   Honesty: one black swan in the sample -> any regime rule is partly fitted to it; report as a safety rule, not an edge.
O1 ONLINE OFFSET (parameter-free): per operator, online share of gaming revenue s_online(t) from SEC filings, stamped with
   the filing date (MGM: 50% of BetMGM net revenue (equity-method JV) + MGM digital; CZR: Caesars Digital segment;
   WYNN: Wynn Interactive 2020-2023; BYD: online segment (+ note the FanDuel equity stake); RRR: ~0). In-person share
   p(t) = 1 - s_online(t). Variant `inperson_scaled`: trade weight x mean p(basket) / mean p(hedge) (as of decision time,
   capped to [0.5, 1.5]) - no fitted parameters. Also report national context: NJ iGaming share of NJ win; AGA online share.
O2 Thesis section "Regime change and channel substitution": COVID as a structural break; how far online offset the in-person
   collapse (NJ land-based vs online 2020-21; operators' online shares); adoption dependence; limitations.
OWNER ADDENDUM 12:55 (D43) - the two regime approaches for the retrain:
A1 SIMPLE (trade = 0 until COVID is done): = D32 skip_covid_window_trades (window 2020-03-01..2022-06-30) as the headline
   simple regime variant for every sleeve, C2-C4 and the model (model: training rows in the window dropped too);
   sensitivity covid_flat_to_2021 (window ends 2021-12-31, owner 'say 2022'). Hindsight rule -> R3 shown next to it.
A2 DATA-DRIVEN (learn the regime from online + other casino traffic): model-v1 feature set F5 = F4 + point-in-time
   regime features: online gambling (NJ iGaming YoY, AGA online share where available), operators' in-person share
   (D39), TSA 28-day level / frozen baseline (R2 internals), Harry Reid total + international passengers YoY, LVCVA
   visitor volume YoY; trained on ALL dev months incl. COVID (no skip); plus inperson_scaled sizing in Steps 2-4.
   Every feature enters only after its public date. F5 x (ridge/enet/logit/gbm) are added trials (DSR counts them).
FINAL RETRAIN ORDER: all data in (regime/online exposure, OpenSky P6-P10) -> look-ahead audit fixes -> Steps 2-4 ->
   C2-C4 -> model v1 (A1, A2, R3, D21 variants) -> thesis numbers refreshed.
All of R1-R3, O1 run for every primary sleeve (Steps 2-4), the confidence pack C2-C4 and the model (Step 7), side by side
with the primary spec and D21/D32 variants; logged to runs.csv (they count as trials for the deflated Sharpe).

# SUBMISSION PLAN (RUBRIC) - owner 13:20, deadline 2026-10-04 11:00 (see notes/RUBRIC.md, D44-D46)
Judged deliverable: a quant note PDF of <= 5 pages (+ references + appendix), a public GitHub repo (README + dependency
file), one command that reproduces the headline numbers, no keys / licensed raw data, team on Devpost (owner).
METRICS for every headline row (Step 4 and the holdout): Sharpe, max drawdown, TURNOVER (traded notional per year /
capital, formula stated), equity curve, n trades, hit rate, deflated Sharpe with the number of variants tested.
IN-SAMPLE = 2016-2024 development results; OUT-OF-SAMPLE = holdout 2025-01..2026-09 run once after all training (D44).
HEADLINE = primary spec with next-session-open fills from free daily prices (reproducible); Databento minute fills and
order-book costs = execution-realism rows (D45). RISK = D46 overlays + stress tests + operational contingencies.
TIMELINE (EDT): now-evening running waves + look-ahead audit; evening FINAL RETRAIN (audit fixes, A1/A2, RM1/RM2,
turnover, free-data execution mode) -> HOLDOUT once -> overnight OpenSky P6-P10 (descriptive only) -> by ~06:00 note
numbers filled automatically from results files, PDF built + page check, fresh-clone reproduction test, secret/licence
scan -> ~08:00 owner review -> push after owner OK -> owner submits by 11:00.

# PRIMARY SPEC CORRECTIONS (owner 13:50, after the look-ahead audit; before any real Steps 2-4 P&L) - D47, D48
- B_live: national control enters at its own public date; at the live decision use the latest PUBLISHED national YoY
  (usually t-1). Old as-implemented version = disclosed variant only.
- COVID: primary = owner's policy-based reopening rule (RESTRICTED from the NV closure order until the later of NV
  lifting social-distancing/capacity limits and the US lifting international air-travel restrictions; dates verified
  and used only once public); no entries while RESTRICTED; open positions exit at the next open after the closure
  announcement; RESTRICTED months excluded from z history as they occur. Variants replace (not overlay) this mask:
  casino-reopen only, HANDOFF window (A1/D32, hindsight) + covid_flat_to_2021, TSA detector R3, real-time base-effect
  guard, A2 (F5 model on all months).
- The FINAL RETRAIN implements D47/D48 plus every confirmed fix in results/lookahead_audit/REPORT.md, then reruns
  Steps 2-4, C2-C4 and the model; src/reproduce.py must use the corrected primary.
