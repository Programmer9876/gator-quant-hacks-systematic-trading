# Step 1 — event study: does the market react to NGCB releases?

**Bottom line:** On the pre-registered primary window (close before the release to close after), the
market shows **no detectable reaction** to the NGCB gaming numbers — every one of 8 primary-window
regressions has |t| < 1.5 (max 1.39). Read strictly over all 16 pre-registered regressions (both
windows), the gate is **not** cleanly met: the release-day window has two one-at-a-time regressions
above 1.5 (up to t=1.91), though neither clears p<0.05 and a 200-window placebo on non-release days
itself reaches |t|=2.01. This round fixed two round-3 blocking findings (a gate that silently
dropped 8 of the 16 pre-registered regressions, and two false claims about the intraday chart's
timing/endpoints) and reran everything; see full detail in
[`../../results/checkpoint_step1.md`](../../results/checkpoint_step1.md). Script:
`src/step1_event_study.py` (`python -m src.step1_event_study`).

## Sample

Development only (signal month ≤ 2024-12, COVID months 2020-03..2022-06 skipped). Universe:
EW(MGM,WYNN) vs EW(RRR,BYD), dollar-neutral, adjusted closes. RRR IPO'd 2016-04-27, and the 2024-11
and 2024-12 NGCB releases land in 2025 (2025-01-10 and 2025-01-30) and are dropped as holdout — so
the usable sample is **N=76 releases, 2016-03 to 2024-10** (`results/tables/event_study_events.csv`).
The 2020-02 release is kept (its release date, 2020-03-26, isn't itself a holdout date) even though
it falls in the March-2020 COVID-crash volatility spike and turns out to be the single largest mover
in the sample — see "Outlier sensitivity" below.

## Primary result

OLS (HC1-robust SEs) of hedged return on `strip_total_win_yoy`, `bacc_handle_yoy`, `hold_luck`,
jointly and one regressor at a time, raw and "surprise" (value minus trailing-12-month mean)
versions, on both the primary window (close(R-1)→close(R+1)) and a secondary release-day window
(close(R-1)→close(R)):

| Spec family | Max \|t\| | N |
|---|---:|---:|
| Primary window, raw regressors only (joint + one-at-a-time) | 1.36 | 76 |
| **All 8 primary-window regressions** (raw + surprise, joint + one-at-a-time) | **1.39** | 76 |
| All 16 pre-registered regressions (both windows) | 1.91 (`bacc_handle_yoy`, secondary window, raw, one-at-a-time, p=0.056) | 76 |

Regressions reaching |t| ≥ 1.5: `bacc_handle_yoy` t=1.91 (p=0.056) and `strip_total_win_yoy` t=1.64
(p=0.100), both in the secondary (release-day) window, both one-at-a-time, both raw. Every
primary-window spec is below 1.5.

**Gate verdict: TRIGGERED on the primary window** — all 8 primary-window regressions have |t| < 1.5,
so Sleeves A and B have limited demonstrated trading value from this evidence alone (the project
still builds them, per the HANDOFF instruction, but with this caveat attached).

### Gate scope — a judgment call worth knowing about

The gate is applied to the **primary window only**, which is the window HANDOFF Step 1 defines
("from the close before release to the close after"). `notes/ANALYSIS_PLAN.md` phrases the gate as
"if ALL |t| < 1.5", and read literally over **all 16** pre-registered regressions (both windows),
that condition is **not met** — see the two crossings above. Why the verdict stays "no detectable
reaction" rather than "reaction detected":

1. Both crossings are confined to the secondary window's one-at-a-time specs — the same window's
   joint regression maxes at |t|=1.03, its surprise versions at |t|=1.10, and the primary-window
   versions of the same two regressors are below 1.5.
2. 2 crossings of a 1.5 bar among 16 correlated regressions on N=76 is within what chance alone
   produces: a 200-window placebo on non-release days (below) itself reaches |t|=2.01.
3. Neither crossing clears the conventional p<0.05 bar, let alone a multiple-testing correction.

This is a **close call, not a clean null** — recorded as a new decision,
[docs/DECISIONS.md](../DECISIONS.md) D24.

## Outlier sensitivity

The "no detectable reaction" conclusion on the primary window (max|t|=1.39) is **sensitive** to 3
outlier release windows: dropping just 2020-02 raises max|t| to 1.49; dropping the 3 largest-|return|
releases (2020-02, 2024-03, 2024-08) raises it to **2.05 — above the 1.5 gate**. This does not flip
the conclusion to "the market reacts" (these are post-hoc cuts of an already-small sample, and with
53 regressions run in this script, a crossing like this is itself within what multiple testing
predicts), but the honest summary is **"weak and fragile evidence of no reaction," not "robustly
zero."**

## Robustness checks (primary window, raw, joint)

| Variant | Max relevant \|t\| |
|---|---:|
| SPY beta-neutral hedge | `strip_total_win_yoy` t=1.55, p=0.122 |
| MGM-only leg | `hold_luck` t=1.83, p=0.067 |
| WYNN-only leg | all < 1 |
| With / without MGM People Inc. bid-period windows | identical (0 dev-sample windows overlap the 2026 bid period, which is entirely in the holdout) |

Both the SPY-hedge and MGM-only crossings are flagged for the record, not treated as findings — they
are non-primary variants, and with 53 regressions run in this script a loose 1.5 threshold is within
what chance alone predicts somewhere.

## Placebo test (200 random non-release windows, seed 42)

Same specs run on 200 random dev non-release 2-day windows. The surprise specs have **N=181, not
200** (the trailing-12-month surprise needs 12 eligible prior months, undefined for the earliest
windows). **Largest placebo |t| = 2.01** (`hold_luck_surprise`, primary window, surprise,
one-at-a-time, p=0.044, N=181) — on days where no real reaction can exist by construction. This is
the yardstick for the real-event t-stats above.

## Variance ratio: release windows vs other 2-day windows

Release windows (N=76) have variance 1.79x the 1,216 other 2-day windows (F=1.786, p=0.0001), but
**this is not robust**: distribution-robust alternatives are much weaker (Brown-Forsythe/Levene
p=0.0120, Mann-Whitney on |ret| p=0.0472), and **dropping just the 3 largest-|return| release
windows drops the ratio to 1.01x** — the headline 1.79x is driven by a handful of outliers, not a
broad effect. Not read as independent evidence of a reaction.

## Intraday path (30-minute buckets, 1-minute bars) — round-4 corrections

Two false claims about this descriptive chart were removed and replaced with computed numbers (see
`results/plots/event_study_intraday_path.png`, `results/tables/event_study_intraday_path.csv`,
N=17 top-tercile / N=17 bottom-tercile by `strip_total_win_yoy` surprise):

- **Endpoints are 1-minute prints, not daily closes.** The chart's close(R-1)→close(R+1) point
  differs from the daily adjusted-close return by up to 1.30% for one event (2020-02) and by about
  0.003 percentage points on the tercile means (-0.363% chart vs -0.366% daily for the top tercile;
  +0.903% vs +0.900% for the bottom). The regressions and the gate use daily closes; this chart is
  descriptive only.
- **Timing.** A 1-minute bar is only fully known one minute after its open. Recomputing under the
  strict known-by-bucket-time rule moves single-event points by up to ~1.35% (worst case: 2020-02,
  inside the March-2020 crash) and tercile means by at most 0.072%. Neither affects the gate.
- **Missing legs.** The 16:00 bucket is kept only for the Nasdaq-listed names (WYNN: 2097/2115
  trading days have a 16:00 bar, median 154,720 shares; RRR: 2097/2115, median 56,368 shares); for
  the NYSE-listed names (MGM: 532/2115 days, median 60 shares; BYD: 200/2115, median 30 shares) the
  16:00 XNAS print is a thin after-hours leftover, so their anchor and "16:00" points use the 15:59
  RTH bar instead. If any of the four names has no bar at or before a bucket time, that event's point
  is left blank for that bucket rather than silently dropped to a smaller basket: 56 of 1,428
  event-bucket points are blank (all at the 09:30 buckets; BYD missing 55, MGM missing 4), so the
  thinnest chart points average only N=6–7 of the 17 events per tercile.

The chart's top-surprise group ends negative (-0.36%) and the bottom-surprise group ends positive
(+0.90%) — the opposite of the naive expectation — but confidence bands overlap in 28 of 28 buckets,
consistent with "no detectable reaction," not a confirmation of a reaction in either direction.

## Tests

`tests/test_event_study.py`: **56 passed, 2 skipped, 1 xfailed, 0 failed** (two consecutive clean
reruns of `python -m src.step1_event_study` produce byte-identical `results/checkpoint_step1.md` and
`event_study_intraday_path.csv`). The 2 skips are self-skips of tests that guarded the two false
claims this round removed; the 1 xfail is a pre-existing, intentionally-kept documentation xfail for
the 1-minute label-shift timing point above.

## Files

- `results/checkpoint_step1.md` — full write-up with every regression
- `results/tables/event_study_events.csv`, `event_study_ols.csv`, `event_study_other_windows.csv`,
  `event_study_variance_ratio.csv`, `event_study_gate_sensitivity.csv`,
  `event_study_intraday_path.csv`, `event_study_intraday_detail.csv`, `event_study_placebo_ols.csv`
- `results/plots/event_study_coefficients.png`, `event_study_intraday_path.png`,
  `event_study_variance_ratio.png`
- Every regression is also appended to `results/runs.csv` (step=`step1_event_study`)
