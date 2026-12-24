"""
step7_train.py -- Step 7: trained model, VERSION 1 (notes/ANALYSIS_PLAN.md "Step 7 -- trained
model" and "Overfitting controls"; notes/ML_SPEC.md; notes/OWNER_DIRECTIVES.md "OWNER DIRECTIVE --
VEGAS FOCUS").

STATUS OF THIS CODE (read first)
--------------------------------
Model v1 was run for real on 2026-10-03 (evening): target = the Step-3 engine trade table of each variant's own
Step 2 config, built in-process (--net-from-step3), features = data/ml/features_monthly.csv rebuilt with the audit
fixes (D48 z history, FX-D1 public_date_for stamps, strict D3 reads, FX-D7, F5 regime columns, casino-index lag-1
twins). Results: results/checkpoint_model_v1*.md, results/tables/model_v1_*.csv, results/frozen_model_v1.json (the
final selections for the one-time holdout, D44). The real command is

    python -m src.step7_train --target engine_net --tag v1 --variant all --net-from-step3 --freeze

Those results are older than the repairs of December 2026 (no position without a feature, impact at the model's own size,
IC without the training mean, capped DSR variance, paired test in the verdict, age limit of the control series): a new
run gives other numbers. The holdout's frozen spec holds the hash of frozen_model_v1.json, so --freeze no longer replaces
that file once results/frozen_spec.json exists: add --out-root DIR to write the new files somewhere else.

Model-v1 changes after the audit (docs/DECISIONS.md D47/D48, fix list FX-*): a sample VARIANT is a regime mask
(src.lib.sleeves.RegimeMask) with its own Step 2 config, not a row filter: primary = D48 policy RESTRICTED mask, A1 =
HANDOFF window (hindsight), A2 = no mask + F5 regime features on ALL months, R3 = closure-or-TSA detector read at the
entry date (FX-E3), D21 = old covid-base mask (hindsight). New feature sets: F4a (clean F4, a-priori index only), F5
(A2), conservative twins F1c-F4c and baseline B2c (FX-M3, count as DSR trials). F1-F4 and B2 are labelled "live ADS-B
assumption"; F4/F4c carry the "cji_learned_propensities" look-ahead flag (FX-M1). The DSR trial universe keeps only
development rows (FX-M2): the future holdout run must log its trials with sample="holdout..." so they never enter N.
The C++ logit Hessian-order fix was abandoned; parity is checked for the final selections only and reported as is.

PLAIN-ENGLISH OVERVIEW
----------------------
1. Build the TARGET. For every data month t, the target is what a unit-sized Sleeve-A trade on
   month t returned: the long-MGM/WYNN, short-hedge spread return over the Sleeve-A window (entry
   at the open after the OPSNET release, exit at the close after the NGCB release), NET of the
   engine's round-trip costs (also GROSS). It is read from the engine trade tables Steps 2 and 3
   write (see "TARGET" below). A month with no executed Sleeve-A trade has NO target (missing, not
   zero).
2. Load data/ml/features_monthly.csv, keep the development sample (D20: decision AND exit both on
   or before 2024-12-31), drop COVID months, and apply one of four sample VARIANTS (the primary
   sample, D21 skip_covid_base, D32 skip_covid_window_trades, R3 skip_regime_rt).
3. Train the PRE-REGISTERED zoo only: ridge / elastic-net / logistic / shallow gradient boosting
   x feature sets F0..F4 (= 20 trials) with an expanding walk-forward (min 36 training months,
   purge of overlapping targets, plus a ONE-MONTH EMBARGO = 30 days), through the C++ trainer
   (cpp/ml_trainer) or the Python reference (src/ml/trainer_py.py).
4. Turn each model's out-of-sample prediction into a position (expanding past-only z-score of the
   predictions, capped at +-2; 0 in a month whose linear model kept no feature) and a monthly P&L.
   Compare with two untrained rules: B1 = the Sleeve-A rule, B2 = the equal-weight average of the
   three aviation z-scores.
5. Evaluate EVERY trial and baseline on ONE COMMON WINDOW and only on ACTIVE months (see below),
   then apply the overfitting controls: Deflated Sharpe Ratio, Probability of Backtest Overfitting
   (CSCV), block-bootstrap Sharpe interval, permutation p-value of the IC, and a paired test of
   Sharpe(best model) - Sharpe(best rule).
6. Re-run the final selections through the other backend (Python vs C++) and check they agree.
7. Write the tables, plots and a plain-English checkpoint whose FIRST LINE says whether the ML
   beats the simple rules.

THIS STEP IS NOT THE PRIMARY SPEC. Sleeve A (HANDOFF.md) is the primary; the model is a variant
whose job is to be reported honestly. With roughly 15-30 active months only a Sharpe far above 2 is
detectable (the checkpoint prints the exact figure for the run), so "not shown" is the expected
outcome and says nothing about whether an edge exists.

TARGET (what `y` is, exactly)
-----------------------------
An engine trade row (src/lib/engine.py, TRADE_COLUMNS) has a signed `weight` (+ = long the basket,
short the hedge), `gross_ret`, `cost_ret` (<= 0) and `net_ret = gross_ret + cost_ret`, all per $1 of
|weight| x base notional. So `gross_ret` carries the DIRECTION of the Sleeve-A bet, not just the
spread. The unit-weight pieces of month t are therefore
    y_gross = sign(weight) * gross_ret        long-spread return per $1 (direction removed)
    cost    = -cost_ret                       round-trip cost drag per $1, always >= 0
    y_net   = y_gross - cost                  net return of a +1 long-spread position
y_net is the training target for `--target engine_net`, y_gross for `--target engine_gross`.
The P&L of ANY position m (a model's, a baseline's) in a month is
    pnl = m * y_gross - |m| * cost
and NOT m * y_net: a short position pays the cost too, so costs must never turn into a gain when
m < 0. For Sleeve A's own weight the formula returns exactly |w| * net_ret (the engine's own number;
the run checks this on B1 and prints the largest difference). The table's cost is the cost per $1 of
the Sleeve-A trade at ITS size w_A. Fee, half-spread and borrow are the same per $1 at any size, but
market impact is most of the cost and grows with the square root of the size, so m pays per $1
    cost(m) = cost + impact * (sqrt(|m| / |w_A|) - 1)          (cost_at_size)
The impact part comes from a second Step-3 run without impact (--net-from-step3). A net table read
from a file does not show it: then every position pays Sleeve A's cost per $1 and the checkpoint says so.
The training target y_net stays at Sleeve A's size.

ACTIVE MONTHS, THE COMMON WINDOW, EFFECTIVE n  (fixes the v0 review items)
-------------------------------------------------------------------------
v0 counted every month with a realised target, including the zero-position warm-up months, in n,
Sharpe, t-stat, DSR and PBO, and mixed windows for the IC. Now:
  * a trial is ACTIVE in a month when its position z-score exists (a model needs 36 training months
    plus 12 earlier predictions for its z; B1/B2 need 12 months of aviation history);
  * the COMMON WINDOW starts at the LATEST first-active month over all trials (baselines included),
    and contains only months with a realised target;
  * n, mean, Sharpe, t, hit rate, drawdown, IC, the IC permutation p, the bootstrap interval, DSR
    and PBO are ALL computed on exactly those months, for every trial and baseline -- no zero padding
    anywhere (the PBO matrix has one row per window month and one column per trial);
  * each trial's own-window numbers (from its own first active month) are kept as secondary
    `*_own` columns, so B1's long history (= Sleeve A itself) is not lost.

DEFLATED SHARPE RATIO (fixes the v0 trial-count / units items)
-------------------------------------------------------------
N = the number of DISTINCT MONTHLY trials: the (trial, target, variant) combinations logged by this
step in results/runs.csv (including the v0 rows) plus this run's own. Daily-return sleeves from Steps
2-4 are a different frequency and are NOT counted (their number is reported). Every Sharpe here is
annualised with sqrt(12); src.lib.overfit.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trial_srs,
periods_per_year=12) de-annualises the trial's Sharpe and all trial Sharpes with that one divisor
and uses n_obs = the number of active window months. The variance of the trial Sharpes is capped at
1/(n_obs - 1), the variance of a skill-less Sharpe (cap_trial_variance): the zoo mixes good and bad
models, and counting that spread as luck would raise the bar for the good ones.

VARIANT HOOKS (all leave the primary sample untouched)
------------------------------------------------------
  skip_covid_base (D21, meaning fixed by D36)   the 12 months 2022-07..2023-06 whose year-over-year
        base month is COVID-depressed are dropped like COVID months AND left out of the expanding
        mean/std of the z-score features (rebuilt from data/model_data.csv).
  skip_covid_window_trades (D32)   also drop any month whose holding window overlaps 2020-03-01..
        2022-06-30; z-scores unchanged.
  skip_regime_rt (R3, D38)   drop the months flagged in data/regime/regime_monthly.csv (written by
        another job). If that file or its flag column is missing the variant is reported as
        UNAVAILABLE (VariantUnavailable), never silently run unfiltered.
The regime state is used only as this sample filter, not as a model feature: the pre-registered zoo
is F0..F4 and a regime feature would be a new, unregistered feature set.

LEAKAGE CONTROLS
----------------
  * every training row's target is realised before the test row's decision: the trainer's rule is
    day(target_end_j) + embargo_days < day(decision_ts_i) with embargo_days = 30 (the plan's
    one-month embargo); n_train of every trial is re-derived independently here (verify_purge);
  * a row's target_end is max(features target_end, the engine trade's actual exit day d1), so a
    trade that exited later than the features file assumed can never look "realised" too early;
  * the engine's entry day must not precede the features' decision day (engine_alignment);
  * a trade table with any executed trade ending after 2024-12-31 is refused (D20);
  * every feature's `__public` date must be on or before the row's decision_ts;
  * 2025+ feature rows are discarded right after the file is read.
Inner cross-validation (lambda selection inside a training window) purges overlapping targets but
has no embargo, exactly as notes/ML_SPEC.md section 3 specifies.

F4 AND ITS LOOK-AHEAD FLAG
--------------------------
F4 = F3 + the two casino-jet-index z-scores (src/step7_features.py CASINO_INDEX_FEATURES). One uses
LEARNED type propensities fitted on 2019-2024 sample weeks, so for earlier months it carries a
look-ahead flag (`meta_cji_lookahead`); the other uses unlearned a-priori propensities. F4 results
are optimistic upper bounds and are labelled so in the checkpoint.

SCOPE / OWNERSHIP
-----------------
This job owns src/step7_train.py, src/step7_features.py and tests/test_step7*.py. It READS (never
edits) src/ml/*, cpp/ml_trainer, src/lib/*, src/step2_sleeves.py, src/step3_costs.py and
data/regime/*. The model_v1 job (a later run) owns data/ml/*, results/checkpoint_model_v1.md and
results/tables/model_v1_*; this file writes to them only when that job runs it.

CLI
---
  python -m src.step7_train --check                          what inputs exist (writes nothing)
  python -m src.step7_train --target engine_net --tag v1     the real run (after Steps 2-4)
  python -m src.step7_train --target engine_net --tag v1 --variant all
  python -m src.step7_train --target target_proxy --tag v0   old proxy target (PRELIMINARY)
  add --out-root DIR to send tables/plots/checkpoint to DIR instead of results/ (dry runs).
Outputs (this run's --tag): results/tables/model_<tag>_trials.csv, _predictions.csv, _overfit.csv,
results/plots/model_<tag>_equity.png, _sharpe_bars.png, results/checkpoint_model_<tag>.md, one
results/runs.csv row per trial (unless --no-log).

REFERENCES (DOIs resolved through Crossref / publisher pages on 2026-10-03)
---------------------------------------------------------------------------
  Bailey, D. H. & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection
    Bias, Backtest Overfitting, and Non-Normality. Journal of Portfolio Management 40(5), 94-107.
    https://doi.org/10.3905/jpm.2014.40.5.094
  Bailey, D. H., Borwein, J., Lopez de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest
    Overfitting. Journal of Computational Finance 20(4). https://doi.org/10.21314/JCF.2016.322
  Lopez de Prado, M. (2018). Advances in Financial Machine Learning, chapter 7 "Cross-Validation in
    Finance" (7.4.1 Purging the Training Set, 7.4.2 Embargo). Wiley. ISBN 978-1-119-48208-6.
    https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086
  Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4), 36-52.
    https://doi.org/10.2469/faj.v58.n4.2453   (standard error / power rule of thumb in the checkpoint)
  Kunsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. Annals
    of Statistics 17(3) (moving-block bootstrap; already in docs/SOURCES.md).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

from src.config import COVID_END, COVID_START, DATA, DEV_END, PLOTS, RESULTS, TABLES
from src.lib.metrics import drawdown_series          # pure function, read-only reuse
from src.lib.plots import CATEGORICAL, _save, _style_axes, equity_and_drawdown  # shared chart look
from src.lib import runlog
from src.lib.signals import expanding_z, size_from_z
from src import step7_features as _feat               # F4 columns + D21 z-score rebuild helpers
from src.ml import trainer_py as _trainer_ref          # read-only: date math + CLI args, never edited
from src.ml.compare_py_cpp import (
    DEFAULT_CONFIG,
    LINEAR_ATOL,
    LINEAR_MODELS,
    LINEAR_RTOL,
    EXACT_ATOL,
    EXACT_RTOL,
    diff_csv,
    find_cpp_binary,
    run_cpp_trainer,
    run_python_trainer,
    walkforward_args,
    write_config,
)
from src.ml.make_synthetic import write_dataset_csv

# ======================================================================================
# 0. Constants and paths
# ======================================================================================
# Directories are created lazily, where something is written -- importing this file touches no disk.
DATA_ML_DIR = DATA / "ml"
TMP_DIR = DATA_ML_DIR / "tmp"
DEFAULT_FEATURES_CSV = DATA_ML_DIR / "features_monthly.csv"
DEFAULT_FEATURE_CATALOG_CSV = DATA_ML_DIR / "feature_catalog.csv"
DEFAULT_MODEL_DATA_CSV = DATA / "model_data.csv"
DEFAULT_REGIME_MONTHLY_CSV = DATA / "regime" / "regime_monthly.csv"
DEFAULT_CASINO_INDEX_CSV = _feat.CASINO_INDEX_CSV

EMBARGO_DAYS = 30            # the plan's "purge + 1-month embargo" (calendar days; ML_SPEC strict '<')
MIN_TRAIN = 36               # pre-registered minimum training months
Z_MIN_PERIODS = 12           # prediction z-score history (same convention as the sleeves)
WEIGHT_CAP = 2.0             # weight = clip(z, +-2), HANDOFF Sleeve A sizing
PERIODS_PER_YEAR = 12        # monthly P&L series: every Sharpe here is mean/sd * sqrt(12)
MIN_ACTIVE_MONTHS = 12       # fewer active months than this => the row is flagged NON-RESULT
PAIRED_BLOCK = 3             # months per block of the paired bootstrap (best model against best rule)
HEAVY_BACKEND = "auto"       # bootstrap / PBO / permutation: C++ if built, else the Python reference

STEP_NAME = "step7_train"    # `step` value of every runs.csv row this file logs
VERDICT_CODES = ("NO", "NOT_SHOWN", "YES", "NO_RESULT")


class TargetUnavailable(RuntimeError):
    """The requested engine target cannot be built (no trade table, or no net costs in it)."""


class VariantUnavailable(RuntimeError):
    """A sample variant cannot be built from the inputs that exist right now (e.g. the regime file)."""


# ======================================================================================
# 1. Column-name resolution for features_monthly.csv
# ======================================================================================
META_COLUMN_ALIASES = {
    "month": ["month", "data_month"],
    "decision_ts": ["decision_ts"],
    "target_end": ["target_end"],
    "covid_flag": ["covid_flag"],
    # optional: cross-checked, never authoritative. "dev_sample" is the REAL
    # data/ml/features_monthly.csv's own name (docs/DECISIONS.md D20 -- the date rule in
    # prepare_working_frame() is what is actually authoritative either way).
    "dev_flag": ["dev_flag", "dev", "is_dev", "dev_sample"],
}
PUBLIC_SUFFIX = "__public"   # project-wide convention (data/factors_monthly.csv etc.)
STRADDLES_HOLDOUT_COL = "straddles_holdout"
META_PREFIX = "meta_"
MONTH_RE = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")


def resolve_meta_columns(columns) -> dict:
    """Maps each logical meta column to whichever alias is actually present (None for the optional
    "dev_flag"). Raises KeyError up front, with the full alias list, if a REQUIRED column is
    missing -- failing loudly here is much cheaper than silently training on the wrong column."""
    cols = set(columns)
    resolved = {k: next((a for a in aliases if a in cols), None) for k, aliases in META_COLUMN_ALIASES.items()}
    missing = [k for k in ("month", "decision_ts", "target_end", "covid_flag") if resolved[k] is None]
    if missing:
        raise KeyError(
            f"features_monthly.csv is missing required column(s) {missing} "
            f"(tried aliases {[META_COLUMN_ALIASES[k] for k in missing]}); found columns: {sorted(cols)}"
        )
    return resolved


# ======================================================================================
# 2. The pre-registered feature zoo (F0..F4)
# ======================================================================================
F0_CORE = ["excess_natl"]
F1_EXTRA = ["longrange_excess_natl", "lr_share_chg"]
# "gaming yoy + hold_luck for month t-1 (NGCB(t-1) is out late month t)" -- see add_t1_lags().
GAMING_T1_SOURCE = ["strip_total_win_yoy", "bacc_handle_yoy", "slot_handle_yoy", "hold_luck"]
# F4's extra columns: fixed a priori (see src/step7_features.py CASINO_INDEX_FEATURES).
CASINO_JET_INDEX_FEATURES = tuple(_feat.CASINO_INDEX_FEATURES)
CASINO_JET_INDEX_LEARNED = tuple(_feat.CASINO_INDEX_LEARNED)
CASINO_LOOKAHEAD_COL = _feat.CASINO_INDEX_LOOKAHEAD_COL

# The real features_monthly.csv names its columns avi_<x>_z (aviation, ALREADY expanding past-only
# z-scores) and gaming_<x>_lag (gaming, ALREADY lagged one month upstream). canonicalize_real_column_
# names() aliases them onto the simple pre-registered names above, never renaming or dropping the
# original, so the rest of this file works unchanged for either naming (the synthetic fixtures use
# the simple names; aliasing is a no-op there).
AVIATION_REAL_NAMES = {
    "excess_natl": "avi_excess_natl_z",
    "longrange_excess_natl": "avi_longrange_excess_natl_z",
    "lr_share_chg": "avi_lr_share_chg_z",
}
GAMING_REAL_LAGGED_NAMES = {
    "strip_total_win_yoy": "gaming_strip_total_win_yoy_lag",
    "bacc_handle_yoy": "gaming_bacc_handle_yoy_lag",
    "slot_handle_yoy": "gaming_slot_handle_yoy_lag",
    "hold_luck": "gaming_hold_luck_lag",
}
FEATURE_SET_ORDER = ["F0", "F1", "F2", "F3", "F4", "F4a", "F5", "F1c", "F2c", "F3c", "F4c"]
# FX-M1 / FX-M3 / A2 additions (pre-registered before any real Step 2-4 P&L; every one is a DSR trial):
#   F4a  = F3 + the A-PRIORI casino-jet-index z only (the clean F4: no learned propensities, no look-ahead)
#   F5   = F4a + the point-in-time regime features (A2: online gambling, in-person share, TSA vs baseline,
#          Harry Reid total/international, LVCVA visitors); built on the a-priori index, NOT the learned weights
#   F1c..F4c = conservative twins of F1..F4: month t-1's TFMSC z-scores (assumption-free, Sleeve B(ii)) and last
#          month's casino-index z instead of the "live ADS-B" same-month values
CJI_APRIORI = "cji_apriori_excess_natl_z"
F5_REGIME_FEATURES = tuple(_feat.F5_FEATURES)
CONS_AVIATION = {"longrange_excess_natl": "avi_longrange_excess_natl_z_tfmsc_cons",
                 "lr_share_chg": "avi_lr_share_chg_z_tfmsc_cons"}
CJI_LAG1 = tuple(_feat.CASINO_INDEX_LAG1)
# which feature sets each sample variant runs (keeps the DSR trial count honest: twins only on the primary sample,
# F5 only where the COVID months are in the sample, i.e. A2)
VARIANT_FEATURE_SETS = {
    "primary": ["F0", "F1", "F2", "F3", "F4", "F4a", "F1c", "F2c", "F3c", "F4c"],
    "skip_covid_window_trades": ["F0", "F1", "F2", "F3", "F4", "F4a"],
    "skip_regime_rt": ["F0", "F1", "F2", "F3", "F4", "F4a"],
    "skip_covid_base": ["F0", "F1", "F2", "F3", "F4", "F4a"],
    "a2_all_months": ["F4a", "F5"],
}
# trial labels (FX-M3): which timing assumption a set rests on, and which look-ahead flag it carries
LIVE_ADSB_SETS = ("F1", "F2", "F3", "F4", "F4a", "F5")          # month-t TFMSC under the labelled live-ADS-B assumption
LOOKAHEAD_SETS = {"F4": "cji_learned_propensities", "F4c": "cji_learned_propensities"}


def canonicalize_real_column_names(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], set[str]]:
    """Aliases features_monthly.csv's REAL column names (AVIATION_REAL_NAMES / GAMING_REAL_LAGGED_NAMES)
    onto this script's simple pre-registered names. Must run on the FULL (not yet dev/COVID-filtered)
    frame in calendar order, BEFORE add_t1_lags() -- see prepare_working_frame().

    Returns (df with the extra alias columns, plain-English notes for the checkpoint, and
    aviation_already_z = the subset of {"excess_natl", "longrange_excess_natl", "lr_share_chg"} that
    were aliased from the real file's OWN avi_<x>_z columns). Those are already
    expanding_z(..., past_only=True, min_periods=12), so baseline_weight_and_signal() must use them
    AS-IS instead of z-scoring a z-score a second time (v0 review fix)."""
    df = df.copy()
    notes = []
    aviation_already_z = set()
    for logical, real in AVIATION_REAL_NAMES.items():
        if logical not in df.columns and real in df.columns:
            df[logical] = df[real]
            aviation_already_z.add(logical)
            notes.append(f"{logical!r} aliased from real column {real!r} (data/ml/feature_catalog.csv naming; "
                          f"already an expanding past-only z-score -- not re-z-scored, see baseline_weight_and_signal())")
            real_pub, logical_pub = f"{real}{PUBLIC_SUFFIX}", f"{logical}{PUBLIC_SUFFIX}"
            if real_pub in df.columns and logical_pub not in df.columns:
                df[logical_pub] = df[real_pub]
    for logical, real in GAMING_REAL_LAGGED_NAMES.items():
        t1_name = f"{logical}_t1"
        if t1_name not in df.columns and logical not in df.columns and real in df.columns:
            df[t1_name] = df[real]   # already t-1 upstream -- copy as-is, never shift again
            notes.append(f"{t1_name!r} aliased from already-lagged real column {real!r} (not re-shifted)")
            real_pub, t1_pub = f"{real}{PUBLIC_SUFFIX}", f"{t1_name}{PUBLIC_SUFFIX}"
            if real_pub in df.columns and t1_pub not in df.columns:
                df[t1_pub] = df[real_pub]
    return df, notes, aviation_already_z


def add_t1_lags(df: pd.DataFrame, source_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """notes/ANALYSIS_PLAN.md Step 7: "gaming yoy + hold_luck for month t-1 (NGCB(t-1) is out late
    month t)". NGCB's report for month t is not public until late month t+1 (HANDOFF timing table), so
    only the PRIOR month's gaming numbers are legal features at this row's decision time. A file that
    stores these columns at their OWN month gets them shifted down one row here; `df` must already be
    sorted by decision_ts with one row per calendar month, so .shift(1) is exactly "last month's value".

    A column is NOT re-shifted if "<col>_t1" already exists (the real file pre-lags them upstream).
    Returns (df with the new "<col>_t1" columns, the list of "<col>_t1" names that exist)."""
    df = df.copy()
    made = []
    for col in source_cols:
        lagged = f"{col}_t1"
        if lagged in df.columns:
            made.append(lagged)
        elif col in df.columns:
            df[lagged] = df[col].shift(1)
            made.append(lagged)
    return df, made


def select_feature_sets(df: pd.DataFrame, feature_catalog: Optional[pd.DataFrame]) -> tuple[dict, dict]:
    """Builds the 5 PRE-REGISTERED feature sets F0..F4 from whatever columns `df` really has. Never
    silently expands the zoo: a set that cannot be fully built falls back to the previous (smaller)
    one and says so in the returned notes dict, which the checkpoint prints verbatim.

      F0 excess_natl                      F1 + longrange_excess_natl, lr_share_chg
      F2 + gaming t-1 (4 columns)         F3 + the a-priori draw_away / macro controls of the catalog
      F4 + the casino-jet-index z-scores (CASINO_JET_INDEX_FEATURES, look-ahead flagged)
    """
    available = set(df.columns)
    notes = {}

    f0 = [c for c in F0_CORE if c in available]
    if not f0:
        # Fail loudly instead of quietly building F1..F4 on top of an empty F0.
        raise KeyError(
            f"select_feature_sets: F0 (the pre-registered core feature set {F0_CORE}) is "
            f"completely missing -- tried the simple names and the real-file aliases in "
            f"AVIATION_REAL_NAMES; available columns: {sorted(available)}"
        )
    notes["F0"] = "ok" if len(f0) == len(F0_CORE) else f"MISSING required column(s): {[c for c in F0_CORE if c not in available]}"

    f1 = f0 + [c for c in F1_EXTRA if c in available]
    missing1 = [c for c in F1_EXTRA if c not in available]
    notes["F1"] = "ok" if not missing1 else f"missing {missing1} -- F1 narrower than pre-registered"

    t1_cols = [f"{c}_t1" for c in GAMING_T1_SOURCE if f"{c}_t1" in available]
    f2 = f1 + [c for c in t1_cols if c not in f1]
    notes["F2"] = "ok" if len(t1_cols) == len(GAMING_T1_SOURCE) else (
        f"only {t1_cols} available (wanted t-1 of {GAMING_T1_SOURCE})" if t1_cols else
        "none of the t-1 gaming columns were available -- F2 == F1"
    )

    controls: list[str] = []
    if feature_catalog is not None and not feature_catalog.empty:
        name_col = next((c for c in ("feature", "name", "column") if c in feature_catalog.columns), None)
        cat_col = "category" if "category" in feature_catalog.columns else None
        if name_col and cat_col:
            cats = feature_catalog[cat_col].astype(str).str.lower()
            is_control = cats.str.contains("draw_away", na=False) | cats.str.startswith("macro", na=False)
            controls = [c for c in feature_catalog.loc[is_control, name_col] if c in available and c not in f2]
            notes["F3"] = (f"{len(controls)} a-priori control(s) from feature_catalog.csv: {controls}" if controls
                            else "feature_catalog.csv has no draw_away/macro rows matching available columns -- F3 == F2")
        else:
            notes["F3"] = f"feature_catalog.csv is missing a name/category column (has {list(feature_catalog.columns)}) -- F3 == F2"
    else:
        notes["F3"] = "feature_catalog.csv not found yet (being built in parallel) -- F3 == F2"
    f3 = f2 + controls

    jet_cols = [c for c in CASINO_JET_INDEX_FEATURES if c in available and c not in f3]
    f4 = f3 + jet_cols
    if jet_cols:
        learned = [c for c in jet_cols if c in CASINO_JET_INDEX_LEARNED]
        notes["F4"] = (f"{len(jet_cols)} casino_jet_index feature(s): {jet_cols}; LOOK-AHEAD CAVEAT: "
                       f"{learned} use learned propensities fitted on 2019-2024 sample weeks (see "
                       f"{CASINO_LOOKAHEAD_COL}) -- F4 results are optimistic upper bounds")
    else:
        notes["F4"] = ("casino_jet_index features not present (neither in features_monthly.csv nor merged "
                       "from the casino-jet-index file) -- F4 == F3 (skipped, logged per spec)")

    out = {"F0": f0, "F1": f1, "F2": f2, "F3": f3, "F4": f4}

    # ---- F4a: F3 + the a-priori index only (clean)
    if CJI_APRIORI in available:
        out["F4a"] = f3 + [CJI_APRIORI]
        notes["F4a"] = "F3 + the A-PRIORI casino-jet-index z (no learned propensities; no look-ahead)"
    else:
        notes["F4a"] = "a-priori casino-index column not present -- F4a not built"
    # ---- F5: F4a + point-in-time regime features
    reg = [c for c in F5_REGIME_FEATURES if c in available]
    if CJI_APRIORI in available and reg:
        out["F5"] = out["F4a"] + reg
        notes["F5"] = f"F4a + {len(reg)} point-in-time regime feature(s): {reg} (A2; mean-imputed by the trainer where a series has not started)"
    else:
        notes["F5"] = "regime features not present -- F5 not built"
    # ---- conservative twins F1c..F4c
    cons = {k: v for k, v in CONS_AVIATION.items() if v in available}
    if len(cons) == len(CONS_AVIATION):
        f1c = f0 + [cons[c] for c in F1_EXTRA]
        f2c = f1c + [c for c in t1_cols]
        f3c = f2c + controls
        lag = [c for c in CJI_LAG1 if c in available]
        out.update({"F1c": f1c, "F2c": f2c, "F3c": f3c})
        if lag:
            out["F4c"] = f3c + lag
        for k in ("F1c", "F2c", "F3c", "F4c"):
            notes[k] = (f"conservative twin of {k[:-1]}: month t-1 TFMSC z-scores"
                        + (" and last month's casino-index z" if k == "F4c" else "") + " (no live-ADS-B assumption)")
    return out, notes


# ======================================================================================
# 3. The engine TARGET: Sleeve-A unit-weight returns from the Step 2 / Step 3 trade tables
# ======================================================================================
ENGINE_NET = "engine_net"          # --target value: NET (costs from Step 3) unit-weight Sleeve-A return
ENGINE_GROSS = "engine_gross"      # --target value: GROSS (Step 2) unit-weight Sleeve-A return
ENGINE_TARGETS = (ENGINE_NET, ENGINE_GROSS)
DEFAULT_ENGINE_CONFIG = "A"        # src.step2_sleeves.CONFIGS name of the primary Sleeve A
# src.lib.engine.TRADE_COLUMNS minus the ones this file never needs:
TRADE_REQUIRED_COLUMNS = ["signal_month", "weight", "d0", "d1", "gross_ret", "cost_ret", "net_ret", "skipped_reason"]
# Step 2 writes results/tables/trades_<config>.csv (GROSS: CostModel.zero()). Step 3 (as written when
# this was prepared) writes only summaries, so a per-trade NET table is looked for under these names
# (the file name is not fixed by anything yet) -- or pass --net-csv, or use --net-from-step3.
GROSS_TABLE_PATTERN = "trades_{config}.csv"
NET_TABLE_PATTERNS = ("trades_{config}_net.csv", "trades_net_{config}.csv", "net_trades_{config}.csv",
                      "trades_{config}_costed.csv")
# Step 2 variant config names are "<base>_<suffix>" (src/step2_sleeves.py _variant()).
VARIANT_ENGINE_CONFIG = {
    "primary": "A",                                          # D48 policy-based RESTRICTED mask
    "skip_covid_base": "A_skip_covid_base",                  # D21 (hindsight)
    "skip_covid_window_trades": "A_skip_covid_window_trades",  # A1 = D32 HANDOFF window (hindsight)
    "skip_regime_rt": "A_regime_r3",                         # R3 = closure OR TSA detector, read at the entry date (FX-E3)
    "a2_all_months": "A_regime_none",                        # A2: no mask at all (built in-process, see compute_net_trades_via_step3)
}
# The src.lib.sleeves REGIME whose skipped months are left out of every expanding z history (features AND the
# prediction z) -- the SAME mask the variant's Step 2 config uses, so B1 here == the engine's Sleeve A.
VARIANT_Z_REGIME = {
    "primary": "policy",
    "skip_covid_base": "d21_covid_base",
    "skip_covid_window_trades": "a1_handoff_window",
    "skip_regime_rt": "r3",
    "a2_all_months": "none",
}
VARIANT_LABEL = {"primary": "D48 primary", "skip_covid_base": "D21", "skip_covid_window_trades": "A1 (D32 window)",
                 "skip_regime_rt": "R3", "a2_all_months": "A2 (all months, F5)"}


@dataclass
class EngineTargets:
    config: str                       # the trade-table config actually used (e.g. "A")
    table: pd.DataFrame               # index signal_month; weight, d0, d1, y_gross, cost_unit, impact_unit, y_net, ...
    skipped: dict                     # {signal_month: reason} for engine rows that did NOT execute
    has_net: bool                     # True if the table carries non-zero costs
    sources: dict                     # {"gross": path/None, "net": path/None}
    notes: list = field(default_factory=list)


def read_trade_table(source, label: str = "trade table") -> pd.DataFrame:
    """Reads and VALIDATES one engine trade table (a path to trades_<config>.csv, or a DataFrame in
    src.lib.engine.TRADE_COLUMNS shape). Refuses a table that could silently give a wrong target:
    missing columns, an executed trade with zero/NaN weight, return or date, net != gross + cost, a
    positive cost, a duplicate signal month, or any executed trade ending after DEV_END (D20)."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = [c for c in TRADE_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing column(s) {missing} (src.lib.engine.TRADE_COLUMNS shape expected); "
                         f"found {list(df.columns)}")
    df = df.reset_index(drop=True)
    df["skipped_reason"] = df["skipped_reason"].fillna("").astype(str).str.strip()
    df["signal_month"] = df["signal_month"].astype(str).str.slice(0, 7)
    for c in ("d0", "d1"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ("weight", "gross_ret", "cost_ret", "net_ret"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    ex = df["skipped_reason"] == ""
    good = (np.isfinite(df["weight"]) & (df["weight"] != 0) & np.isfinite(df["gross_ret"])
            & np.isfinite(df["cost_ret"]) & np.isfinite(df["net_ret"]) & df["d0"].notna() & df["d1"].notna())
    bad = ex & ~good
    if bad.any():
        raise ValueError(f"{label}: {int(bad.sum())} executed trade(s) with a zero/missing weight, return or date "
                         f"(signal months {df.loc[bad, 'signal_month'].tolist()[:5]})")
    same_day = df["d1"] == df["d0"]
    if "exit_at" in df.columns:      # the engine closes a trade on its entry day if a leg stops trading that day
        same_day &= df["exit_at"] != "last_bar"
    if (ex & (same_day | (df["d1"] < df["d0"]))).any():
        raise ValueError(f"{label}: an executed trade exits on or before its entry day")
    resid = (df.loc[ex, "net_ret"] - df.loc[ex, "gross_ret"] - df.loc[ex, "cost_ret"]).abs()
    if (resid > 1e-9).any():
        raise ValueError(f"{label}: net_ret != gross_ret + cost_ret (largest gap {resid.max():.3g})")
    if (df.loc[ex, "cost_ret"] > 1e-12).any():
        raise ValueError(f"{label}: cost_ret must be <= 0 (a drag); a positive cost means a different sign convention")
    dup = df.loc[ex, "signal_month"].duplicated()
    if dup.any():
        raise ValueError(f"{label}: duplicate executed trade(s) for signal month(s) {df.loc[ex, 'signal_month'][dup].tolist()[:5]}")
    if (df.loc[ex, "d1"] > pd.Timestamp(DEV_END)).any():
        raise ValueError(f"{label}: an executed trade ends after {DEV_END} -- holdout data (docs/DECISIONS.md D20); "
                         "the model may only use the development sample")
    if "sleeve" in df.columns:
        sleeves = set(df.loc[ex, "sleeve"].astype(str))
        if len(sleeves) > 1:
            raise ValueError(f"{label}: mixes several sleeves {sorted(sleeves)}; pass one sleeve's table")
    return df


def unit_weight_table(trades: pd.DataFrame) -> pd.DataFrame:
    """Executed trades -> one row per signal month with the UNIT-WEIGHT pieces (see the module
    docstring, "TARGET"): y_gross = sign(weight) * gross_ret, cost_unit = -cost_ret (>= 0),
    y_net = y_gross - cost_unit; impact_unit = the market-impact part of cost_unit (0 when the table has no
    impact_ret column). Also keeps the engine's own weight (cost_at_size needs it), d0, d1, gross_ret and
    net_ret (used only for audits)."""
    ex = trades[trades["skipped_reason"] == ""]
    sign = np.sign(ex["weight"].to_numpy(float))
    y_gross = ex["gross_ret"].to_numpy(float) * sign
    cost_unit = -ex["cost_ret"].to_numpy(float)
    out = pd.DataFrame({
        "weight": ex["weight"].to_numpy(float),
        "d0": ex["d0"].to_numpy(), "d1": ex["d1"].to_numpy(),
        "y_gross": y_gross, "cost_unit": cost_unit, "y_net": y_gross - cost_unit,
        "impact_unit": -ex["impact_ret"].to_numpy(float) if "impact_ret" in ex.columns else 0.0,
        "gross_ret_engine": ex["gross_ret"].to_numpy(float), "net_ret_engine": ex["net_ret"].to_numpy(float),
    }, index=pd.Index(ex["signal_month"].to_numpy(), name="signal_month"))
    return out


def find_trade_tables(config: str, tables_dir) -> dict:
    """{"gross": path or None, "net": path or None}: where Step 2's gross table and a per-trade NET
    table for `config` live under `tables_dir` (see GROSS_TABLE_PATTERN / NET_TABLE_PATTERNS)."""
    tables_dir = Path(tables_dir)
    gross = tables_dir / GROSS_TABLE_PATTERN.format(config=config)
    net = next((tables_dir / p.format(config=config) for p in NET_TABLE_PATTERNS
                if (tables_dir / p.format(config=config)).exists()), None)
    return {"gross": gross if gross.exists() else None, "net": net}


def _carries_costs(trades: pd.DataFrame) -> bool:
    ex = trades[trades["skipped_reason"] == ""]
    return bool(len(ex) and (ex["cost_ret"].abs() > 0).any())


def cross_check_gross_net(gross: pd.DataFrame, net: pd.DataFrame) -> None:
    """The gross and net tables must come from the SAME trade list (costs never change fills): same
    executed signal months, weights, entry/exit days and gross returns. Raises ValueError otherwise --
    a net table made from a different trade list would silently give a wrong target."""
    g = gross[gross["skipped_reason"] == ""].set_index("signal_month").sort_index()
    n = net[net["skipped_reason"] == ""].set_index("signal_month").sort_index()
    if list(g.index) != list(n.index):
        only_g = sorted(set(g.index) - set(n.index))[:5]
        only_n = sorted(set(n.index) - set(g.index))[:5]
        raise ValueError(f"gross and net trade tables execute different months (gross only: {only_g}, net only: {only_n})")
    for col, tol in (("weight", 1e-12), ("gross_ret", 1e-9)):
        gap = (g[col] - n[col]).abs().max()
        if gap > tol:
            raise ValueError(f"gross and net trade tables disagree on {col} (largest gap {gap:.3g})")
    for col in ("d0", "d1"):
        if not (g[col] == n[col]).all():
            raise ValueError(f"gross and net trade tables disagree on {col}")


def load_engine_targets(config: str = DEFAULT_ENGINE_CONFIG, *, tables_dir=None, gross_csv=None, net_csv=None,
                        gross_df=None, net_df=None, fallback_config: Optional[str] = DEFAULT_ENGINE_CONFIG) -> EngineTargets:
    """The Sleeve-A unit-weight target (NET and GROSS) for `config` from the engine trade tables.

    Source order: an explicit DataFrame (gross_df/net_df) or path (gross_csv/net_csv), else the files
    found under `tables_dir` (default results/tables): trades_<config>.csv (Step 2, gross) and a
    per-trade net table (NET_TABLE_PATTERNS). A "gross" file that already carries non-zero costs is
    used for NET as well. If `config` has no table at all and `fallback_config` does, the fallback is
    used and the note says so (a variant's y_gross depends only on its trade window, not its weight).
    Raises TargetUnavailable when no table exists. The returned `has_net` says whether NET is possible.
    """
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES
    notes: list = []
    used = config
    found = find_trade_tables(config, tables_dir)
    gross_src = gross_df if gross_df is not None else (gross_csv if gross_csv is not None else found["gross"])
    net_src = net_df if net_df is not None else (net_csv if net_csv is not None else found["net"])
    if gross_src is None and net_src is None and fallback_config and fallback_config != config:
        fb = find_trade_tables(fallback_config, tables_dir)
        if fb["gross"] is not None or fb["net"] is not None:
            used = fallback_config
            gross_src, net_src = fb["gross"], fb["net"]
            notes.append(f"no trade table for config {config!r} in {tables_dir}; used the {fallback_config!r} table "
                         f"instead (unit-weight returns depend on the trade window, not on the weight)")
    if gross_src is None and net_src is None:
        raise TargetUnavailable(
            f"no engine trade table for config {config!r} under {tables_dir} (looked for "
            f"{GROSS_TABLE_PATTERN.format(config=config)} and {[p.format(config=config) for p in NET_TABLE_PATTERNS]}). "
            "Run `python -m src.step2_sleeves` (and Step 3) first, or pass --gross-csv / --net-csv.")

    gross_tbl = read_trade_table(gross_src, f"gross trade table ({gross_src if not isinstance(gross_src, pd.DataFrame) else 'DataFrame'})") \
        if gross_src is not None else None
    net_tbl = read_trade_table(net_src, f"net trade table ({net_src if not isinstance(net_src, pd.DataFrame) else 'DataFrame'})") \
        if net_src is not None else None
    if net_tbl is None and gross_tbl is not None and _carries_costs(gross_tbl):
        net_tbl = gross_tbl
        notes.append("the trade table already carries non-zero costs -> used for NET as well")
    if net_tbl is not None and not _carries_costs(net_tbl):
        notes.append("the 'net' table has zero cost on every executed trade -> treated as a GROSS table")
        gross_tbl = gross_tbl if gross_tbl is not None else net_tbl
        net_tbl = None
    if gross_tbl is not None and net_tbl is not None and gross_tbl is not net_tbl:
        cross_check_gross_net(gross_tbl, net_tbl)

    base = net_tbl if net_tbl is not None else gross_tbl
    table = unit_weight_table(base)
    skipped = {m: r for m, r in zip(base["signal_month"], base["skipped_reason"]) if r != ""}
    if net_tbl is None:
        notes.append("NET target unavailable: only a zero-cost (gross) table was found")
    elif "impact_ret" not in net_tbl.columns:
        notes.append("the net table does not say how much of the cost is market impact, so every position pays Sleeve A's cost "
                     "per $1: too little for a larger position, too much for a smaller one (--net-from-step3 splits the cost)")
    sources = {"gross": str(gross_src) if gross_src is not None and not isinstance(gross_src, pd.DataFrame) else
               ("DataFrame" if gross_src is not None else None),
               "net": str(net_src) if net_src is not None and not isinstance(net_src, pd.DataFrame) else
               ("DataFrame" if net_src is not None else None)}
    return EngineTargets(config=used, table=table, skipped=skipped, has_net=net_tbl is not None,
                         sources=sources, notes=notes)


def compute_net_trades_via_step3(config: str = DEFAULT_ENGINE_CONFIG, *, md=None, prices=None,
                                 run_trades_fn=None, cost_model=None, base_notional=None) -> pd.DataFrame:
    """In-process NET trade table for one Step 2 config, built with Step 3's own pieces (so it is the
    same trade list and the same cost model Step 3 uses): step2_sleeves.build_trades + build_legs, then
    step3_costs.run_cost_variant with step3_costs.default_cost_model(). For use when Step 3 left no
    per-trade net table on disk (--net-from-step3). Every dependency is injectable for tests; on the
    real data this re-runs the engine for ONE config (about 66 trades, dev sample only)."""
    from src import step2_sleeves, step3_costs      # lazy: heavy imports only when asked for
    cfg = next((c for c in step2_sleeves.CONFIGS if c["name"] == config), None)
    if cfg is None and config == "A_regime_none":
        # A2's target: Sleeve A with NO regime mask (every dev month incl. COVID has a trade). Not a Step 2 config.
        cfg = step2_sleeves._variant("A", "regime_none", "A2 reference: no regime mask at all (every dev month traded).",
                                     regime="none")
    if cfg is None:
        raise TargetUnavailable(f"step2_sleeves.CONFIGS has no config named {config!r}")
    md = md if md is not None else step2_sleeves.load_model_data()
    trades = step2_sleeves.build_trades(cfg, md)
    legs = step2_sleeves.build_legs(cfg)
    prices = prices if prices is not None else step3_costs.PriceStore()
    cm = cost_model if cost_model is not None else step3_costs.default_cost_model()
    result = step3_costs.run_cost_variant(trades, legs, prices, cm,
                                          base_notional=base_notional or step3_costs.BASE_NOTIONAL,
                                          sample="dev", run_trades_fn=run_trades_fn)
    return result.trades


def resolve_engine_targets(variant: str, *, engine_config: Optional[str] = None, tables_dir=None,
                           gross_csv=None, net_csv=None, net_from_step3: bool = False,
                           step3_kwargs: Optional[dict] = None) -> EngineTargets:
    """The EngineTargets for a run: the variant's own Step 2 config table when it exists (e.g.
    A_skip_covid_base), else the primary A table. `engine_config` overrides the config name (no
    fallback then). `net_from_step3=True` builds the NET table in-process via Step 3."""
    explicit = engine_config is not None
    config = engine_config or VARIANT_ENGINE_CONFIG.get(variant, DEFAULT_ENGINE_CONFIG)
    fallback = None if explicit else DEFAULT_ENGINE_CONFIG
    net_df = None
    if net_from_step3 and net_csv is None:
        from src import step3_costs                  # lazy: heavy imports only when asked for
        kw = dict(step3_kwargs or {})
        prices = kw.get("prices")
        kw["prices"] = prices if prices is not None else step3_costs.PriceStore()      # one store for both runs
        cm = kw["cost_model"] = kw.get("cost_model") or step3_costs.default_cost_model()
        net_df = compute_net_trades_via_step3(config, **kw)
        if hasattr(cm, "impact_k"):                  # the same trades again without impact: the difference is the impact
            fixed = compute_net_trades_via_step3(config, **{**kw, "cost_model": replace(cm, impact_k=0.0)})
            net_df = net_df.assign(impact_ret=net_df["cost_ret"] - fixed["cost_ret"])
    if net_df is not None:
        # The Step-3 engine run fills at the 1-minute open when minute bars exist (fill_source "1m"), while Step 2's
        # zero-cost table uses the daily open. The model's gross and net targets must differ by costs ONLY, so both come
        # from this ONE table (net_ret = gross_ret + cost_ret) instead of mixing the two fill sources.
        t = load_engine_targets(config, tables_dir=tables_dir, gross_df=net_df, net_df=net_df, fallback_config=None)
        t.notes.append("gross and net targets both come from the in-process Step-3 engine table (same fills, costs the only "
                       "difference); Step 2's zero-cost daily-open table is not mixed in")
        return t
    return load_engine_targets(config, tables_dir=tables_dir, gross_csv=gross_csv, net_csv=net_csv,
                               net_df=net_df, fallback_config=fallback)


# ======================================================================================
# 4. Working frame: read, target attached, development sample, COVID rows removed
# ======================================================================================
def _month_label(series: pd.Series) -> pd.Series:
    """'YYYY-MM' (first 7 characters) of a month column that may be 'YYYY-MM' or 'YYYY-MM-01'."""
    return series.astype(str).str.slice(0, 7)


def attach_targets(df: pd.DataFrame, month_col: str, target_col: str, targets: Optional[EngineTargets]) -> pd.DataFrame:
    """Adds the helper columns every later step reads (all start with '_', so none is ever a feature):
      _y            the TRAINING target (y_net / y_gross for an engine target, else the named column)
      _y_gross      the long-spread return the P&L is computed from (== _y for a plain column)
      _cost_unit    cost drag per unit |weight| applied to P&L (0 unless the target is engine_net)
      _impact_unit  the market-impact part of _cost_unit (see cost_at_size)
      _engine_*     the engine's own weight / net_ret / d0 / d1 for audits (NaN/NaT for a plain column)
    A month with no executed Sleeve-A trade gets NaN everywhere (missing, not zero)."""
    df = df.copy()
    n = len(df)
    df["_engine_weight"] = np.nan
    df["_engine_net_ret"] = np.nan
    df["_engine_gross_ret"] = np.nan
    df["_engine_d0"] = pd.NaT
    df["_engine_d1"] = pd.NaT
    df["_impact_unit"] = 0.0
    if targets is None:
        if target_col not in df.columns:
            raise KeyError(f"target column {target_col!r} not found; available columns: {sorted(df.columns)}")
        df["_y"] = pd.to_numeric(df[target_col], errors="coerce")
        df["_y_gross"] = df["_y"]
        df["_cost_unit"] = 0.0
        return df
    if target_col not in ENGINE_TARGETS:
        raise ValueError(f"target {target_col!r} is not an engine target {ENGINE_TARGETS}")
    if target_col == ENGINE_NET and not targets.has_net:
        raise TargetUnavailable(
            "--target engine_net needs a per-trade NET trade table (Step 3 costs) but only a zero-cost table "
            f"was found ({targets.sources}); pass --net-csv, save Step 3's per-trade table as "
            f"trades_<config>_net.csv, or use --net-from-step3. Use --target engine_gross for GROSS.")
    months = _month_label(df[month_col])
    tbl = targets.table
    df["_y_gross"] = months.map(tbl["y_gross"]).to_numpy(float)
    cost = months.map(tbl["cost_unit"]).to_numpy(float)
    if target_col == ENGINE_NET:
        df["_y"] = months.map(tbl["y_net"]).to_numpy(float)
        df["_cost_unit"] = cost
        df["_impact_unit"] = months.map(tbl["impact_unit"]).to_numpy(float)
    else:
        df["_y"] = df["_y_gross"].to_numpy(float)
        df["_cost_unit"] = np.where(np.isfinite(df["_y_gross"].to_numpy(float)), 0.0, np.nan)
    df["_engine_weight"] = months.map(tbl["weight"]).to_numpy(float)
    df["_engine_net_ret"] = months.map(tbl["net_ret_engine"]).to_numpy(float)
    df["_engine_gross_ret"] = months.map(tbl["gross_ret_engine"]).to_numpy(float)
    df["_engine_d0"] = pd.to_datetime(months.map(tbl["d0"]))
    df["_engine_d1"] = pd.to_datetime(months.map(tbl["d1"]))
    return df


def engine_alignment_report(df: pd.DataFrame, decision_col: str = "_decision_dt") -> dict:
    """Audit of the engine trades against the features' own timing (over rows that have a trade):
      n_trades        rows with an executed engine trade
      n_entry_before_decision   engine entry day earlier than the features' decision day (must be 0 --
                      otherwise the trade acted before the information was public)
      n_exit_later    engine exit day LATER than the features' target_end (the purge then uses the
                      engine's day, see prepare_working_frame)
      max_exit_later_days   the largest such gap
    """
    has = df["_engine_d0"].notna() & df["_engine_d1"].notna()
    out = {"n_trades": int(has.sum()), "n_entry_before_decision": 0, "n_exit_later": 0, "max_exit_later_days": 0}
    if has.any():
        dec = df.loc[has, decision_col].dt.normalize()
        d0 = pd.to_datetime(df.loc[has, "_engine_d0"]).dt.normalize()
        out["n_entry_before_decision"] = int((d0 < dec).sum())
        gap = (pd.to_datetime(df.loc[has, "_engine_d1"]).dt.normalize() - df.loc[has, "_target_end_dt_features"].dt.normalize()).dt.days
        out["n_exit_later"] = int((gap > 0).sum())
        out["max_exit_later_days"] = int(gap.max()) if len(gap) else 0
    return out


def prepare_working_frame(features_csv, target_col: str, *, targets: Optional[EngineTargets] = None,
                          casino_index_csv=None, covid_filter: str = "covid_flag") -> tuple[pd.DataFrame, dict]:
    """Reads features_monthly.csv once, attaches the target, resolves column names, sorts the FULL
    calendar by decision_ts, aliases real names, adds the t-1 gaming lags and (optionally) the F4
    columns -- all BEFORE filtering -- then keeps the development sample with COVID months removed.

    ORDER MATTERS: add_t1_lags()'s .shift(1) means "the previous CALENDAR month" only on the full,
    gap-free, chronologically sorted frame; shifting after dropping COVID/dev rows would jump several
    months across a removed block (tests/test_step7_train_review.py plants exactly this case).

    D20 (docs/DECISIONS.md): "dev" means the WHOLE window -- decision_ts THROUGH the target's exit --
    is on or before config.DEV_END. A row's exit day is max(the features file's target_end, the engine
    trade's actual exit day d1): a trade that really exited later than the features assumed can then
    never look realised too early, and one that crosses DEV_END is holdout. Rows whose decision_ts is
    already after DEV_END are discarded right after the file is read -- nothing is computed for them.
    """
    raw = pd.read_csv(features_csv, low_memory=False)
    resolved = resolve_meta_columns(raw.columns)
    df = attach_targets(raw, resolved["month"], target_col, targets)
    df["_decision_dt"] = pd.to_datetime(df[resolved["decision_ts"]])
    df["_target_end_dt_features"] = pd.to_datetime(df[resolved["target_end"]])
    dev_end = pd.Timestamp(DEV_END)
    n_after_dev = int((df["_decision_dt"] > dev_end).sum())
    df = df.loc[df["_decision_dt"] <= dev_end].copy()           # holdout rows: dropped unseen
    # Sort the FULL (dev-bounded) calendar first -- every later step (aliasing, lagging, filtering)
    # works in this chronological order, not raw file order.
    df = df.sort_values("_decision_dt", kind="mergesort").reset_index(drop=True)
    resolved["n_rows_after_dev_end_dropped"] = n_after_dev

    # The row's exit day = the later of the two, so the purge can only get MORE conservative.
    df["_target_end_dt"] = df["_target_end_dt_features"]
    has_d1 = df["_engine_d1"].notna()
    df.loc[has_d1, "_target_end_dt"] = np.maximum(df.loc[has_d1, "_target_end_dt_features"].to_numpy("datetime64[ns]"),
                                                  pd.to_datetime(df.loc[has_d1, "_engine_d1"]).to_numpy("datetime64[ns]"))
    resolved["engine_alignment"] = engine_alignment_report(df)
    n_early = resolved["engine_alignment"]["n_entry_before_decision"]
    if n_early:
        # The target window would start before the information was public: the label is then not a
        # return the model could have earned from its decision time. Wrong config / timing variant
        # (e.g. A_timing_opt enters on the public date itself) or a calendar mismatch -- never train on it.
        raise ValueError(f"{n_early} engine trade(s) entered before the features' decision day (the next session "
                         "after the OPSNET release): the target is not a return the model could have earned from "
                         "its decision time. Check which Step 2 config's trade table was loaded (the model needs "
                         "the base timing, not the optimistic one).")
    df[resolved["target_end"]] = df["_target_end_dt"].dt.strftime("%Y-%m-%d")

    df, alias_notes, aviation_already_z = canonicalize_real_column_names(df)
    resolved["alias_notes"] = alias_notes
    resolved["aviation_already_z"] = aviation_already_z
    df, t1_cols = add_t1_lags(df, GAMING_T1_SOURCE)
    resolved["t1_cols"] = t1_cols

    # F4: merge the casino-jet-index z-scores when the file has none (explicit opt-in).
    resolved["casino_merge_note"] = ""
    if casino_index_csv not in (None, False) and not any(c in df.columns for c in CASINO_JET_INDEX_FEATURES):
        df, resolved["casino_merge_note"] = merge_casino_index(df, resolved, casino_index_csv)

    # D20: the whole window (decision_ts AND the exit day) must be <= DEV_END.
    dev_mask = (df["_decision_dt"] <= dev_end) & (df["_target_end_dt"] <= dev_end)
    dev_col = resolved["dev_flag"]
    if dev_col is not None:
        flag = df[dev_col]
        flag_mask = flag.astype(bool) if flag.dtype != object else flag.astype(str).str.lower().isin(["1", "true", "yes"])
        n_mismatch = int((flag_mask != dev_mask).sum())
        if n_mismatch:
            print(f"[step7_train] WARNING: {n_mismatch} row(s) where {dev_col!r} disagrees with "
                  f"(decision_ts AND target_end) <= {DEV_END} (docs/DECISIONS.md D20); trusting "
                  f"the date rule.", file=sys.stderr)
    if STRADDLES_HOLDOUT_COL in df.columns:
        straddles = df[STRADDLES_HOLDOUT_COL].astype(str).str.lower().isin(["1", "true", "yes"])
        n_wrong = int((straddles & dev_mask).sum())
        if n_wrong:
            print(f"[step7_train] WARNING: {n_wrong} row(s) flagged {STRADDLES_HOLDOUT_COL!r}=True "
                  f"but kept as dev by the D20 date rule -- investigate.", file=sys.stderr)

    # covid_filter "covid_flag" = the legacy hindsight D4 row filter; "none" (model v1, D48) keeps every dev row: the
    # variant's regime mask already decides which months have an engine trade (no trade => NaN target).
    if covid_filter == "none":
        covid_mask = pd.Series(True, index=df.index)
    else:
        covid_mask = df[resolved["covid_flag"]].fillna(0).astype(float) != 1.0
    resolved["covid_filter"] = covid_filter
    resolved["n_dev_rows_before_covid"] = int(dev_mask.sum())
    df = df.loc[dev_mask & covid_mask].reset_index(drop=True)   # already sorted by decision_ts above
    return df, resolved


def merge_casino_index(df: pd.DataFrame, resolved: dict, casino_index_csv) -> tuple[pd.DataFrame, str]:
    """Adds the F4 columns (z-scores + __public stamps + the look-ahead text) to the frame from the
    casino-jet-index file, using the same recipe as src/step7_features.py (so a later rebuild of
    features_monthly.csv gives identical columns). Months are the frame's own; the COVID flags come
    from the frame; the index history before the first row is the file's own. Nothing after DEV_END is read."""
    try:
        ci = _feat.load_casino_jet_index(Path(casino_index_csv))
    except FileNotFoundError:
        return df, f"casino-jet-index file {casino_index_csv} not found -- F4 will equal F3"
    dev_month = pd.Timestamp(DEV_END).strftime("%Y-%m")
    ci = ci.loc[ci.index <= dev_month]
    months = _month_label(df[resolved["month"]])
    covid = pd.Series(df[resolved["covid_flag"]].to_numpy(float), index=months.to_numpy())
    covid = covid[~covid.index.duplicated()]
    cols = _feat.casino_index_columns(ci, covid, list(months))
    df = df.copy()
    for c in cols.columns:
        df[c] = cols[c].to_numpy()
    return df, f"merged {len(CASINO_JET_INDEX_FEATURES)} casino-jet-index column(s) from {casino_index_csv}"


def _is_feature_column(col: str, resolved: dict, target_col: str) -> bool:
    if col.startswith("_"):                         # helper columns of this file (targets, dates, audits)
        return False
    if col in (resolved["month"], resolved["decision_ts"], resolved["target_end"],
               resolved["covid_flag"], resolved["dev_flag"], STRADDLES_HOLDOUT_COL, target_col):
        return False
    # Any target-like column (the features file also carries target_proxy, a hedged return over the
    # very window being predicted) can never be a feature, whichever target this run trains on.
    if col.startswith(META_PREFIX) or col.startswith("target_"):
        return False
    return not col.endswith(PUBLIC_SUFFIX)


def _build_ml_spec_frame(df: pd.DataFrame, resolved: dict, target_col: str, feature_cols: list[str]) -> pd.DataFrame:
    """Assembles the exact notes/ML_SPEC.md section-1 layout: row_id, decision_ts, target_end, y,
    <feature columns...>, sorted by decision_ts (df already is). row_id is the month string when
    that is unique (traceable in the output files), else a plain running integer. `y` is the
    TRAINING target (helper column _y)."""
    month_col = resolved.get("month")
    row_id = _month_label(df[month_col]) if month_col else pd.Series(df.index.astype(str))
    if row_id.duplicated().any():
        row_id = pd.Series(df.index.astype(str))
    out = pd.DataFrame({
        "row_id": row_id.values,
        "decision_ts": df[resolved["decision_ts"]].astype(str).values,
        "target_end": df[resolved["target_end"]].astype(str).values,
        "y": pd.to_numeric(df["_y"], errors="coerce").values,
        "y_gross": pd.to_numeric(df["_y_gross"], errors="coerce").values,
        "cost_unit": pd.to_numeric(df["_cost_unit"], errors="coerce").values,
        "impact_unit": pd.to_numeric(df["_impact_unit"], errors="coerce").values,
        "engine_weight": pd.to_numeric(df["_engine_weight"], errors="coerce").values,
        "engine_net_ret": pd.to_numeric(df["_engine_net_ret"], errors="coerce").values,
        "engine_gross_ret": pd.to_numeric(df["_engine_gross_ret"], errors="coerce").values,
    })
    out["engine_d0"] = pd.to_datetime(df["_engine_d0"]).values
    for c in feature_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").values
    return out


def check_public_time_leakage(df: pd.DataFrame, resolved: dict, feature_cols: list[str]) -> dict:
    """Look-ahead check: for every feature with a "<feature>__public" column, compares its public date
    to the row's own decision day. A release without a time of day counts from 17:00 (D3), the decision is at
    09:30: so a value dated on the decision day itself is not known yet (step7_features.KNOWN_IN_ADVANCE apart).
    Returns {feature: number of rows where it was not public in time}; empty dict = clean.

    DELIBERATE CHOICE -- report, don't blank: a flagged feature is NOT silently dropped. Blanking
    would hide two different real problems behind one "fixed" number: a genuinely leaky feature, or a
    WRONG "__public" date on an otherwise fine one. A human reading the checkpoint needs to SEE the
    suspicious result (e.g. a near-perfect IC) to tell which."""
    dec = pd.to_datetime(df[resolved["decision_ts"]]).dt.normalize()
    bad_counts = {}
    for c in feature_cols:
        pub_col = f"{c}{PUBLIC_SUFFIX}"
        if pub_col not in df.columns:
            continue
        pub = pd.to_datetime(df[pub_col], errors="coerce")
        n_bad = int((pub > dec if c in _feat.KNOWN_IN_ADVANCE else pub >= dec).sum())
        if n_bad:
            bad_counts[c] = n_bad
    return bad_counts


def load_dataset(features_csv, target_col: str, *, targets: Optional[EngineTargets] = None,
                 casino_index_csv=None, covid_filter: str = "covid_flag") -> pd.DataFrame:
    """Loads features_monthly.csv, attaches the target, keeps rows sorted by decision_ts, dev-only
    (whole window <= DEV_END), non-COVID, and writes the ML_SPEC.md dataset CSV (row_id, decision_ts,
    target_end, y, <every feature column>) to TMP_DIR. Returns that DataFrame (plus decision_dt /
    target_end_dt helper columns, and the audit columns y_gross, cost_unit, impact_unit, engine_*) so
    the caller does not re-read the file.

    `target_col` is a column of the features file (e.g. target_proxy) or, with `targets`, one of
    ENGINE_TARGETS. out.attrs carries "resolved", "all_feature_cols", "raw_df", "dataset_csv",
    "leak_report" (see check_public_time_leakage -- reported, not blanked) and "targets"."""
    df, resolved = prepare_working_frame(features_csv, target_col, targets=targets, casino_index_csv=casino_index_csv,
                                         covid_filter=covid_filter)
    return _finish_dataset(df, resolved, features_csv, target_col, targets)


def _finish_dataset(df: pd.DataFrame, resolved: dict, features_csv, target_col: str,
                    targets: Optional[EngineTargets]) -> pd.DataFrame:
    """Second half of load_dataset (also re-run by apply_variant after it changes the frame)."""
    all_feature_cols = [c for c in df.columns if _is_feature_column(c, resolved, target_col)]
    out = _build_ml_spec_frame(df, resolved, target_col, all_feature_cols)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    path = TMP_DIR / f"dataset_{Path(features_csv).stem}_all_features.csv"
    write_dataset_csv(out[["row_id", "decision_ts", "target_end", "y"] + all_feature_cols], path)
    out["decision_dt"] = pd.to_datetime(out["decision_ts"]).values
    out["target_end_dt"] = pd.to_datetime(out["target_end"]).values
    leak_report = check_public_time_leakage(df, resolved, all_feature_cols)
    for feat, n_bad in leak_report.items():
        print(f"[step7_train] WARNING: feature {feat!r} was not public before the decision day on "
              f"{n_bad} row(s) -- LOOK-AHEAD (see check_public_time_leakage()).", file=sys.stderr)
    if CASINO_LOOKAHEAD_COL in df.columns:
        out[CASINO_LOOKAHEAD_COL] = df[CASINO_LOOKAHEAD_COL].astype(str).values
    out.attrs["resolved"] = resolved
    out.attrs["all_feature_cols"] = all_feature_cols
    out.attrs["raw_df"] = df
    out.attrs["dataset_csv"] = path
    out.attrs["leak_report"] = leak_report
    out.attrs["targets"] = targets
    out.attrs["target_col"] = target_col
    return out


def write_feature_set_dataset(full: pd.DataFrame, resolved: dict, target_col: str,
                              feature_cols: list[str], out_dir: Path, name: str) -> pd.DataFrame:
    """Slices `full` (load_dataset()'s return value) down to one feature set and writes its own
    ML_SPEC dataset CSV under out_dir. Reuses full's already-filtered/sorted/coerced columns --
    this never re-reads features_monthly.csv."""
    out = full[["row_id", "decision_ts", "target_end", "y"] + feature_cols].copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"dataset_{name}.csv"
    write_dataset_csv(out, path)
    out["decision_dt"] = full["decision_dt"].values
    out.attrs["dataset_csv"] = path
    return out


# ======================================================================================
# 5. Sample VARIANTS: D21 (per D36), D32, R3
# ======================================================================================
VARIANTS = ("primary", "skip_covid_window_trades", "a2_all_months", "skip_regime_rt", "skip_covid_base")
COVID_WINDOW_START = pd.Period(COVID_START, freq="M").start_time.normalize()   # 2020-03-01 (D32 wording)
COVID_WINDOW_END = pd.Period(COVID_END, freq="M").end_time.normalize()         # 2022-06-30
# The regime file (written by another job) is read tolerantly: which column holds the month, which
# holds the R3 "skip" flag, and which (if any) says when the flag became knowable.
REGIME_MONTH_COLUMNS = ("month", "data_month", "signal_month")
REGIME_FLAG_COLUMNS = ("skip_regime_rt", "regime_rt_skip", "skip_r3", "r3_skip", "regime_r3", "r3")
REGIME_PUBLIC_COLUMNS = ("{flag}__public", "{flag}_public", "known_at", "known_ts", "public_ts",
                         "public_date", "knowable_at")


def covid_base_months(md: pd.DataFrame) -> list[str]:
    """Months whose year-over-year base month (t-12) lies inside the COVID window (docs/DECISIONS.md D21):
    data/model_data.csv's own covid_base_flag when present, else derived from the month labels."""
    if "covid_base_flag" in md.columns:
        return [str(m) for m in md.index[md["covid_base_flag"].fillna(0).astype(float) == 1.0]]
    idx = pd.PeriodIndex(list(md.index), freq="M")
    base = idx - 12
    hit = (base >= pd.Period(COVID_START, freq="M")) & (base <= pd.Period(COVID_END, freq="M"))
    return [str(m) for m, h in zip(md.index, hit) if h]


def load_model_data_dev(path=None) -> pd.DataFrame:
    """data/model_data.csv indexed by month, sorted, cut at the development end (no 2025+ row is kept)."""
    path = Path(path) if path not in (None, False) else DEFAULT_MODEL_DATA_CSV
    if not path.exists():
        raise VariantUnavailable(f"model data file not found: {path} (needed to rebuild the z-scores)")
    md = pd.read_csv(path)
    md["month"] = _month_label(md["month"])
    md = md.sort_values("month").reset_index(drop=True)
    md = md.loc[md["month"] <= pd.Timestamp(DEV_END).strftime("%Y-%m")]
    return md.set_index("month")


def load_regime_flags(path=None, decision_by_month: Optional[pd.Series] = None) -> tuple[pd.Series, dict]:
    """Reads data/regime/regime_monthly.csv (written by another job) and returns (flags, info): flags =
    bool Series indexed by 'YYYY-MM' (True = R3 says do not trade that month). Raises VariantUnavailable
    if the file or a recognisable flag column is missing. If the file also says when each flag became
    knowable, that date must be on or before the month's decision day (`decision_by_month`) or ValueError
    is raised: a regime filter that used information from after the decision would be look-ahead."""
    path = Path(path) if path not in (None, False) else DEFAULT_REGIME_MONTHLY_CSV
    if not path.exists():
        raise VariantUnavailable(f"regime file not found: {path} (written by the regime job; the R3 variant "
                                 "cannot run until it exists)")
    reg = pd.read_csv(path)
    month_col = next((c for c in REGIME_MONTH_COLUMNS if c in reg.columns), None)
    flag_col = next((c for c in REGIME_FLAG_COLUMNS if c in reg.columns), None)
    if month_col is None or flag_col is None:
        raise VariantUnavailable(f"{path} has no recognisable month column {REGIME_MONTH_COLUMNS} / R3 flag "
                                 f"column {REGIME_FLAG_COLUMNS}; found columns {list(reg.columns)}")
    reg["_month"] = _month_label(reg[month_col])
    flag = pd.to_numeric(reg[flag_col], errors="coerce").fillna(0).astype(float) != 0.0
    flags = pd.Series(flag.to_numpy(), index=reg["_month"].to_numpy())
    flags = flags[~flags.index.duplicated(keep="last")]
    info = {"path": str(path), "month_column": month_col, "flag_column": flag_col, "public_column": None,
            "n_months": int(len(flags)), "n_flagged": int(flags.sum())}
    pub_col = next((p.format(flag=flag_col) for p in REGIME_PUBLIC_COLUMNS if p.format(flag=flag_col) in reg.columns), None)
    if pub_col is not None and decision_by_month is not None:
        info["public_column"] = pub_col
        pub = pd.Series(pd.to_datetime(reg[pub_col], errors="coerce").to_numpy(), index=reg["_month"].to_numpy())
        pub = pub[~pub.index.duplicated(keep="last")]
        dec = decision_by_month.reindex(pub.index)
        bad = pub.notna() & dec.notna() & flags.reindex(pub.index).fillna(False) & (pub > dec)
        if bad.any():
            raise ValueError(f"{path}: the R3 flag for month(s) {list(pub.index[bad])[:5]} became knowable "
                             f"({pub_col}) AFTER that month's decision day -- look-ahead; refusing to use it")
    return flags, info


def variant_status(variant: str, *, model_data_csv=None, regime_csv=None, casino_index_csv=None) -> tuple[bool, str]:
    """(available, reason) for a sample variant given the files that exist right now. Writes nothing.
    Every non-primary variant rebuilds its z-scores from data/model_data.csv with its regime mask, and the
    policy-based masks read data/regime/regime_daily.csv (src.lib.sleeves.RegimeMask)."""
    if variant not in VARIANTS:
        return False, f"unknown variant {variant!r}; choose from {VARIANTS}"
    if variant == "primary":
        return True, ""
    path = Path(model_data_csv) if model_data_csv not in (None, False) else DEFAULT_MODEL_DATA_CSV
    if not path.exists():
        return False, f"model data file not found: {path}"
    if variant == "skip_regime_rt":
        daily = Path(regime_csv) if regime_csv not in (None, False) else (DATA / "regime" / "regime_daily.csv")
        if not daily.exists():
            return False, f"regime file not found: {daily} (R3 is read from regime_daily.csv at the entry date, FX-E3)"
    return True, ""


def variant_z_exclude_months(variant: str, md: pd.DataFrame) -> list:
    """Months the variant's regime mask (src.lib.sleeves.RegimeMask, the SAME mask its Step 2 config uses) leaves out of
    every expanding z history: signal months touching the RESTRICTED state (D48 primary), the HANDOFF window (A1), the
    R3 detector, the old D21 mask, or none (A2). `md` = data/model_data.csv indexed by month."""
    return _feat.regime_exclude_months(md, VARIANT_Z_REGIME[variant])


def rebuild_z_columns(raw: pd.DataFrame, resolved: dict, md: pd.DataFrame, exclude_months: list,
                      casino_index_csv=None) -> list:
    """Overwrites (in place) every z-score column of the working frame with the version whose expanding history leaves
    `exclude_months` out (and ignores the hindsight covid_flag): the avi_<c>_z columns, their logical aliases, the
    conservative twins avi_<c>_z_tfmsc_cons (previous month's z, availability pattern kept) and the casino-index z
    columns with their lag-1 twins. Returns the names of the rewritten columns."""
    months = _month_label(raw[resolved["month"]]).reset_index(drop=True)
    prev = months.map(lambda m: _feat.shift_month(m, -1))
    z_tables = _feat.aviation_z_tables(md, extra_exclude=exclude_months, use_covid_flag=False)
    done = []
    for c in _feat.AVIATION_COLS:
        col = f"avi_{c}_z"
        if col in raw.columns:
            raw[col] = months.map(z_tables[c]).to_numpy(float)
            done.append(col)
            if c in resolved.get("aviation_already_z", set()) and c in raw.columns:
                raw[c] = raw[col]
                done.append(c)
        cons = f"avi_{c}_z_tfmsc_cons"
        if cons in raw.columns:
            new = prev.map(z_tables[c]).to_numpy(float)
            raw[cons] = np.where(raw[cons].notna().to_numpy(), new, np.nan)
            done.append(cons)
    has_cji = [c for c in CASINO_JET_INDEX_FEATURES if c in raw.columns]
    if has_cji:
        if casino_index_csv in (None, False):
            raise VariantUnavailable("the variant must rebuild the casino-index z-scores but no casino-jet-index file was "
                                     "given (pass casino_index_csv / --casino-index)")
        ci = _feat.load_casino_jet_index(Path(casino_index_csv))
        ci = ci.loc[ci.index <= pd.Timestamp(DEV_END).strftime("%Y-%m")]
        ci_z = _feat.casino_index_z_tables(ci, pd.Series(0.0, index=ci.index), extra_exclude=exclude_months)
        for c in has_cji:
            if c in ci_z:
                raw[c] = months.map(ci_z[c]).to_numpy(float)
                done.append(c)
                lag = f"{c}_lag1"
                if lag in raw.columns:
                    raw[lag] = np.where(raw[lag].notna().to_numpy(), prev.map(ci_z[c]).to_numpy(float), np.nan)
                    done.append(lag)
    return done


def apply_variant(full: pd.DataFrame, variant: str, *, model_data_csv=None, regime_csv=None,
                  casino_index_csv=None) -> tuple[pd.DataFrame, dict]:
    """Applies one sample VARIANT to the working frame (`full` = load_dataset()'s return value, whose targets were
    already attached from the variant's own Step 2/3 trade table, so a month without a trade has NaN y and is neither
    trained on nor scored) and returns (frame, info). Model v1 (D48): a variant is a REGIME MASK, not a row filter --

      primary                    D48 policy RESTRICTED state (the features file is built with it)
      skip_covid_window_trades   A1: HANDOFF window 2020-03-01..2022-06-30 (hindsight); its training rows are dropped
      skip_regime_rt             R3: closure OR TSA detector, read at the ENTRY date from regime_daily.csv (FX-E3)
      skip_covid_base            D21: covid_flag OR covid-base months (hindsight)
      a2_all_months              A2: no mask; every dev month incl. COVID is trained on (F5 regime features)

    For every non-primary variant the z-score columns are rebuilt with that mask's months left out of the expanding
    history (rebuild_z_columns), exactly as the engine does for its config. The frame also carries
    attrs["z_exclude_months"]: the months left out of the prediction-z history (the same mask).
    Raises VariantUnavailable (never a silent no-op) when an input the variant needs is missing. Only a proxy-target run
    of the primary sample with no model-data path given goes on without the mask, with a warning in log and checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    attrs = dict(full.attrs)
    info = {"variant": variant, "label": VARIANT_LABEL[variant], "n_before": int(len(full)), "dropped_months": [],
            "recomputed_columns": [], "notes": [], "z_regime": VARIANT_Z_REGIME[variant]}
    md_path = Path(model_data_csv) if model_data_csv not in (None, False) else DEFAULT_MODEL_DATA_CSV
    md = None
    if md_path.exists():
        md = load_model_data_dev(md_path)
    elif variant == "primary" and (model_data_csv not in (None, False) or attrs.get("targets") is not None):
        raise VariantUnavailable(f"model data file not found: {md_path} (the primary sample needs it for its D48 mask)")
    if variant != "primary":
        ok, why = variant_status(variant, model_data_csv=model_data_csv, regime_csv=regime_csv)
        if not ok:
            raise VariantUnavailable(why)
    if variant == "primary":
        excl = variant_z_exclude_months(variant, md) if md is not None else []
        info["z_exclude_months"] = excl
        if md is None:
            info["notes"].append(f"WARNING: the D48 policy mask was NOT applied (model data file not found: {md_path}), so the "
                                 "RESTRICTED months are part of the z history of the predictions")
            print(f"[step7_train] {info['notes'][-1]}", file=sys.stderr)
        else:
            info["notes"].append(f"D48 policy mask: {len(excl)} signal months touch the RESTRICTED state and are left out of every z history")
        info["n_after"] = info["n_before"]
        full.attrs["z_exclude_months"] = excl
        return full, info
    if md is None:
        raise VariantUnavailable(f"model data file not found: {md_path} (needed to rebuild the z-scores)")
    resolved = attrs["resolved"]
    new_raw = attrs["raw_df"].copy()
    excl = variant_z_exclude_months(variant, md)
    cols = rebuild_z_columns(new_raw, resolved, md, excl, casino_index_csv=casino_index_csv)
    info["recomputed_columns"] = sorted(set(cols))
    info["z_exclude_months"] = excl
    n_no_target = int((~np.isfinite(pd.to_numeric(new_raw["_y"], errors="coerce"))).sum())
    info["notes"].append(f"{VARIANT_LABEL[variant]}: regime `{VARIANT_Z_REGIME[variant]}` leaves {len(excl)} signal month(s) out of "
                         f"every z history; {n_no_target} row(s) have no engine trade (NaN target: not trained on, not scored)")
    out = _finish_dataset(new_raw, resolved, "variant_" + variant, attrs.get("target_col", "y"), attrs.get("targets"))
    out.attrs["variant_info"] = info
    out.attrs["z_exclude_months"] = excl
    info["n_after"] = int(len(out))
    return out, info


# ======================================================================================
# 6. Independent purge / embargo verification (notes/ML_SPEC.md section 2)
# ======================================================================================
def expected_n_train_array(decision_dt, target_end_dt, y, embargo_days: int = EMBARGO_DAYS) -> np.ndarray:
    """Independently recomputes, for every test row i, how many training rows notes/ML_SPEC.md section
    2's purge rule makes eligible: count of j where y_j is realised AND
    day(target_end_j) + embargo_days < day(decision_ts_i). Re-derived here from scratch (not by calling
    the trainer's own walk-forward loop), using only the trainer's pure day-number helper so both use
    the same calendar arithmetic. verify_purge() compares this with every trial's own n_train."""
    day_decision = np.array([_trainer_ref.days_from_civil(d.year, d.month, d.day) for d in pd.DatetimeIndex(decision_dt)])
    day_target = np.array([_trainer_ref.days_from_civil(d.year, d.month, d.day) for d in pd.DatetimeIndex(target_end_dt)])
    not_nan_y = ~pd.isna(pd.Series(y)).to_numpy()
    n = len(day_decision)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = int(np.count_nonzero(not_nan_y & ((day_target + embargo_days) < day_decision[i])))
    return out


def featureless_forecast(decision_dt, target_end_dt, y, embargo_days: int = EMBARGO_DAYS, logit: bool = False) -> np.ndarray:
    """What a model WITHOUT any feature predicts in every row: the mean target of the row's own training rows (the purge
    rule above); for logit the share of them with y > 0, minus 0.5. NaN where a row has no training row."""
    dec, te = pd.DatetimeIndex(decision_dt).normalize(), pd.DatetimeIndex(target_end_dt).normalize()
    y = _arr(y)
    v = (y > 0).astype(float) if logit else y
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        train = np.isfinite(y) & ((te + pd.Timedelta(days=embargo_days)) < dec[i])
        if train.any():
            out[i] = v[train].mean()
    return out - 0.5 if logit else out


def verify_purge(preds_df: pd.DataFrame, expected_n_train: np.ndarray) -> tuple[bool, int]:
    got = pd.to_numeric(preds_df["n_train"], errors="coerce").to_numpy()
    n_mismatch = int(np.count_nonzero(got != expected_n_train))
    return n_mismatch == 0, n_mismatch


def leakage_audit(decision_dt, target_end_dt, y, n_train, min_train: int = MIN_TRAIN) -> dict:
    """How close the training targets came to the decisions, read from what the trainer really did (`n_train`: its own
    count of training rows in every row) and not from the purge rule: among any n realised targets the latest one ends
    on or after the n-th earliest exit day. min_slack_days = min over predictions of (decision day - that day); below 1
    means a target was used that had not ended before the decision (n_violations). n_predictions = rows with at least
    `min_train` training rows."""
    dec = pd.DatetimeIndex(decision_dt).normalize()
    ends = np.sort(pd.DatetimeIndex(target_end_dt).normalize()[pd.notna(pd.Series(y)).to_numpy()])
    min_slack, n_viol, n_pred = None, 0, 0
    for day, n in zip(dec, np.nan_to_num(_arr(n_train)).astype(int)):
        if n < max(min_train, 1):
            continue
        n_pred += 1
        if n > len(ends):                                      # more rows than there are targets
            n_viol += 1
            continue
        slack = int((day - pd.Timestamp(ends[n - 1])).days)
        min_slack = slack if min_slack is None else min(min_slack, slack)
        n_viol += int(slack < 1)
    return {"n_predictions": n_pred, "min_slack_days": min_slack, "n_violations": n_viol}


# ======================================================================================
# 7. Predictions -> position -> P&L, the common window, and per-trial metrics
# ======================================================================================
def month_index(decision_dt) -> pd.Index:
    """'YYYY-MM' strings (zero-padded) of a sequence of dates, in the SAME row order -- the exact index
    shape src.lib.signals.expanding_z requires (it fails loudly on anything else)."""
    return pd.DatetimeIndex(decision_dt).strftime("%Y-%m")


def signal_month_index(full: pd.DataFrame) -> pd.Index:
    """The per-row 'YYYY-MM' labels used for expanding z-scores and for reporting: the DATA (signal)
    month when every row_id is a valid, unique, increasing month label, else the decision month."""
    labels = full["row_id"].astype(str).str.slice(0, 7)
    if labels.str.fullmatch(MONTH_RE.pattern).all() and labels.is_unique and labels.is_monotonic_increasing:
        return pd.Index(labels.to_numpy())
    return month_index(full["decision_dt"])


def predictions_to_weight(pred: pd.Series, months: pd.Index, min_periods: int = Z_MIN_PERIODS,
                          cap: float = WEIGHT_CAP, exclude_months=None) -> tuple[pd.Series, pd.Series]:
    """weight = clip(expanding past-only z of the predictions (needs `min_periods` earlier non-missing
    predictions), +-cap). `pred` and `months` are in decision order. Returns (weight, z), both on a plain
    0..n-1 index; z is NaN until the history exists (and weight is 0 there); z is also the signal used
    for activity and for the IC.

    exclude_months (model v1, D48): signal months the variant's regime mask switches off. Like the engine's z of the
    aviation signal, their predictions are left out of the expanding mean/std (a RESTRICTED month leaves the history
    as it occurs, not in hindsight)."""
    indexed = pd.Series(pd.Series(pred).to_numpy(), index=months)
    if exclude_months:
        excl = pd.Series([1.0 if str(m) in set(map(str, exclude_months)) else 0.0 for m in months], index=months)
        z = expanding_z(indexed, min_periods=min_periods, exclude=excl, past_only=True).reset_index(drop=True)
    else:
        z = expanding_z(indexed, min_periods=min_periods, past_only=True).reset_index(drop=True)
    return size_from_z(z, cap=cap), z


def model_weight(pred: pd.Series, coefs_df: Optional[pd.DataFrame], months: pd.Index, **kw) -> tuple[pd.Series, pd.Series]:
    """predictions_to_weight() for a trained model: the position is 0 in every row whose linear model kept no feature
    (all coefficients 0, common for the elastic net). Its prediction is only the mean of the training targets, so the z
    would trade the drift of that mean and pay costs without any signal. `coefs_df` = the trainer's coefficient table
    (columns row_id, b0, features...); None (gbm) changes nothing."""
    weight, z = predictions_to_weight(pred, months, **kw)
    if coefs_df is not None:
        slopes = coefs_df.drop(columns=["row_id", "b0"]).to_numpy(float)
        weight = weight.where(~(slopes == 0.0).all(axis=1), 0.0)       # a row that was not fitted has NaN here, not 0
    return weight, z


def _arr(x) -> np.ndarray:
    return np.asarray(pd.Series(x).to_numpy(dtype=float), dtype=float)


def cost_at_size(weight, full: pd.DataFrame) -> np.ndarray:
    """Cost per $1 of a position of size |weight| in every row of the frame. Fee, spread and borrow are the same per $1 at
    any size; impact grows with the square root of the size, and the table holds it for Sleeve A's own weight."""
    cost, impact = full["cost_unit"].to_numpy(float), full["impact_unit"].to_numpy(float)
    own = np.where(impact > 0, np.abs(full["engine_weight"].to_numpy(float)), 1.0)       # only read where there is an impact part
    return np.where(impact > 0, cost + impact * (np.sqrt(np.abs(_arr(weight)) / own) - 1.0), cost)


def monthly_pnl(weight, y_gross, cost_unit=None) -> np.ndarray:
    """P&L of position `weight` in a month, per $1 of base notional: weight * y_gross - |weight| * cost.
    Costs are always a drag (a short position pays them too), see the module docstring, "TARGET"."""
    w, g = _arr(weight), _arr(y_gross)
    c = np.zeros_like(g) if cost_unit is None else _arr(cost_unit)
    return w * g - np.abs(w) * c


def first_active_index(z) -> Optional[int]:
    """Row index of the first finite position z-score (the trial's first active month), or None."""
    idx = np.flatnonzero(np.isfinite(_arr(z)))
    return int(idx[0]) if idx.size else None


def common_window_start(first_active: dict) -> Optional[int]:
    """The LATEST first-active row over all trials (None if there are no trials)."""
    vals = [v for v in first_active.values() if v is not None]
    return max(vals) if vals else None


def window_mask(n_rows: int, start_idx: Optional[int], realised) -> np.ndarray:
    """True for rows at/after `start_idx` whose target is realised (missing targets are NOT zeros)."""
    mask = np.zeros(n_rows, dtype=bool)
    if start_idx is not None:
        mask[start_idx:] = True
    return mask & np.asarray(realised, dtype=bool)


def compute_trial_metrics(y, pred, weight, y_gross=None, cost_unit=None, mask=None) -> dict:
    """Mean, annualised Sharpe (monthly x sqrt(12)), hit rate, t-stat, IC, drawdown, skew/kurtosis of
    one trial over the months selected by `mask` (default: every month with a realised target). With
    the common-window mask every number is an ACTIVE-month number -- nothing outside it is counted.

      y        training target (the IC is Spearman(pred, y); run_step7 passes TrialResult.signal as pred)
      y_gross, cost_unit   what the P&L is computed from (default: y itself, no cost)
      n_obs    months in the mask with a finite P&L;  n_flat  of those with weight == 0
      hit_rate only over months with a position (weight != 0)
    The returned dict also carries `pnl` (Series, NaN outside the mask) and mean_gross / mean_net."""
    y, pred, weight = _arr(y), _arr(pred), _arr(weight)
    g = y if y_gross is None else _arr(y_gross)
    realised = np.isfinite(y) & np.isfinite(g)
    use = realised if mask is None else (np.asarray(mask, dtype=bool) & realised)
    pnl_all = monthly_pnl(weight, g, cost_unit)
    ok = use & np.isfinite(pnl_all)
    n = int(ok.sum())
    pnl = pd.Series(np.where(ok, pnl_all, np.nan))
    out = {"n_obs": n, "n_flat": int((weight[ok] == 0).sum()) if n else 0, "pnl": pnl}
    nan = float("nan")
    if n < 2:
        out.update(mean=nan, sd=nan, sharpe=nan, hit_rate=nan, t_stat=nan, ic=nan, n_ic=0, max_drawdown=nan,
                   skew=nan, kurtosis=nan, mean_gross=nan, mean_net=nan, ann_return=nan)
        return out
    p = pnl_all[ok]
    mean = float(p.mean())
    sd = float(p.std(ddof=1))
    flat_sd = sd <= 1e-12 * max(1e-300, float(np.max(np.abs(p))))
    sharpe = nan if flat_sd else mean / sd * math.sqrt(PERIODS_PER_YEAR)
    t_stat = nan if flat_sd else mean / (sd / math.sqrt(n))
    traded = weight[ok] != 0
    hit_rate = float((p[traded] > 0).mean()) if traded.any() else nan
    ic_ok = use & np.isfinite(pred) & np.isfinite(y)
    ic = float(spearmanr(pred[ic_ok], y[ic_ok]).correlation) if ic_ok.sum() >= 3 else nan
    max_dd = float(drawdown_series(pd.Series(p)).min())
    ps = pd.Series(p)
    # skew/kurtosis of the trial's own monthly P&L feed the Deflated Sharpe Ratio formula (Bailey &
    # Lopez de Prado 2014). pandas' kurt() is EXCESS kurtosis (normal = 0); +3 gives the plain kurtosis.
    skew = float(ps.skew()) if n > 2 else 0.0
    kurt = float(ps.kurt()) + 3.0 if n > 3 else 3.0
    gross_mean = float((weight[ok] * g[ok]).mean())
    out.update(mean=mean, sd=sd, sharpe=sharpe, hit_rate=hit_rate, t_stat=t_stat, ic=ic, n_ic=int(ic_ok.sum()),
               max_drawdown=max_dd, skew=skew, kurtosis=kurt, mean_gross=gross_mean, mean_net=mean,
               ann_return=mean * PERIODS_PER_YEAR)
    return out


def min_detectable_sharpe(n_months: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Rule of thumb: the smallest TRUE annualised Sharpe a two-sided test would catch with `power` from
    `n_months` monthly observations, = (z_(1-alpha/2) + z_power) / sqrt(years), the large-sample form of
    Lo (2002) used by results/conf_c5_power.md ("2.8 / sqrt(years)"). Approximate (iid, normal)."""
    if n_months is None or n_months < 2:
        return float("nan")
    return float((norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power)) / math.sqrt(n_months / PERIODS_PER_YEAR))


def sharpe_standard_error(sharpe_ann: float, n_months: int) -> float:
    """Approximate standard error of an annualised Sharpe from n monthly observations under iid returns
    (Lo 2002): sqrt((1 + SR_m^2 / 2) / n) * sqrt(12), SR_m = the monthly Sharpe."""
    if n_months is None or n_months < 2 or not np.isfinite(sharpe_ann):
        return float("nan")
    sr_m = sharpe_ann / math.sqrt(PERIODS_PER_YEAR)
    return float(math.sqrt((1.0 + 0.5 * sr_m * sr_m) / n_months) * math.sqrt(PERIODS_PER_YEAR))


# ======================================================================================
# 8. Overfitting controls: DSR (monthly trials), PBO (active rows), bootstrap, permutation
# ======================================================================================
try:
    from src.lib import overfit as _overfit_lib  # type: ignore
    USED_OVERFIT_LIB = True
except Exception as _overfit_import_exc:  # pragma: no cover -- exercised only if overfit.py regresses
    _overfit_lib = None
    USED_OVERFIT_LIB = False
    print(f"[step7_train] WARNING: src.lib.overfit import failed ({_overfit_import_exc}); "
          "using a minimal local DSR/PSR fallback for this run.", file=sys.stderr)

_EULER_GAMMA = 0.5772156649015329


def _local_expected_max_sharpe(n_trials: int, variance_sr: float) -> float:
    """Local fallback for src.lib.overfit.expected_max_sharpe (Bailey & Lopez de Prado 2014)."""
    if n_trials < 2 or not np.isfinite(variance_sr) or variance_sr <= 0:
        return 0.0
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(variance_sr) * ((1 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2))


def _local_probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n: int, skew: float, kurt: float) -> float:
    """Local fallback for src.lib.overfit.probabilistic_sharpe_ratio (Bailey & Lopez de Prado 2012)."""
    if n is None or n < 2 or not np.isfinite(sr):
        return float("nan")
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    return float(norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe_detail(sr: float, n_obs: int, skew: float, kurt: float, trial_srs,
                           periods_per_year: float = PERIODS_PER_YEAR) -> dict:
    """The Deflated Sharpe Ratio of one trial plus the pieces it was built from.

    UNITS: `sr` and every value in `trial_srs` are ANNUALISED Sharpes (here: monthly x sqrt(12)).
    src.lib.overfit.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trial_srs, *, periods_per_year)
    de-annualises ALL of them by the one divisor sqrt(periods_per_year) before the formula runs; n_obs
    must count observations of that same period (= active MONTHS). The cross-trial variance is capped at
    1/(n_obs - 1), what luck alone gives (cap_trial_variance, see the library's docstring). Returns
      dsr, sr0_annual (the Sharpe the best of N skill-less trials would show, annualised), n_trials,
      variance_sr_period (the capped cross-trial variance of the per-period Sharpes)."""
    trial_srs = np.asarray(list(trial_srs), dtype=float)
    if not np.isfinite(sr) or n_obs is None or n_obs < 2:
        return {"dsr": float("nan"), "sr0_annual": float("nan"), "n_trials": int(np.isfinite(trial_srs).sum()),
                "variance_sr_period": float("nan")}
    if USED_OVERFIT_LIB:
        res = _overfit_lib.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trial_srs, periods_per_year=periods_per_year,  # type: ignore[union-attr]
                                                 cap_trial_variance=True)
        return {"dsr": float(res.dsr), "sr0_annual": float(res.sr0) * math.sqrt(periods_per_year),
                "n_trials": int(res.n_trials), "variance_sr_period": float(res.variance_sr)}
    arr = trial_srs[~np.isnan(trial_srs)] / math.sqrt(periods_per_year)
    var = min(float(np.var(arr, ddof=1)), 1.0 / (n_obs - 1)) if arr.size > 1 else 0.0
    sr0 = _local_expected_max_sharpe(int(arr.size), var)
    return {"dsr": _local_probabilistic_sharpe_ratio(sr / math.sqrt(periods_per_year), sr0, n_obs, skew, kurt),
            "sr0_annual": sr0 * math.sqrt(periods_per_year), "n_trials": int(arr.size), "variance_sr_period": var}


def deflated_sharpe_ratio(sr: float, n_obs: int, skew: float, kurt: float, trial_srs, periods_per_year: float) -> float:
    """Just the DSR number (see deflated_sharpe_detail for the units and the pieces)."""
    return deflated_sharpe_detail(sr, n_obs, skew, kurt, trial_srs, periods_per_year)["dsr"]


@dataclass
class MonthlyTrialStats:
    n_trials: int                  # distinct monthly trials (runs.csv + this run)
    sharpes: np.ndarray            # their annualised (x sqrt(12)) Sharpes
    n_from_runs_csv: int           # of which already in runs.csv under a different or the same key
    n_this_run: int                # trials supplied by the current run
    n_excluded_other_freq: int     # distinct scored trials in runs.csv of another frequency (not counted)
    keys: list = field(default_factory=list)


def _params_of(row) -> dict:
    try:
        p = json.loads(row.get("params_json", "") or "{}")
        return p if isinstance(p, dict) else {}
    except (TypeError, ValueError):
        return {}


def trial_key(step: str, sleeve: str, variant: str, params: dict) -> tuple:
    """Identity of one monthly trial: (step, sleeve, trial id, target, sample variant). The target and
    the sample variant are part of the identity (v1's ridge_F0 on the NET target is a different trial
    from v0's ridge_F0 on the proxy target, and from its own skip_covid_base run); the run tag is NOT
    (re-running the same spec after a bug fix is not a new try). Works for the new
    'trial|target|variant' variant strings and for the legacy plain v0 names."""
    parts = str(variant).split("|")
    trial = parts[0]
    target = params.get("target_key") or params.get("target") or (parts[1] if len(parts) > 1 else "")
    sample_variant = params.get("variant") or (parts[2] if len(parts) > 2 else "primary")
    return (str(step), str(sleeve), trial, str(target), str(sample_variant))


def monthly_trial_stats(runs_csv=None, current_rows: Optional[list] = None) -> MonthlyTrialStats:
    """The trial universe for the Deflated Sharpe Ratio: DISTINCT MONTHLY trials.

    A runs.csv row counts when its Sharpe is numeric and its frequency is monthly: params_json says
    "freq": "monthly", or (legacy v0 rows) its step is this file's STEP_NAME. Everything else with a
    Sharpe (the daily-return sleeves of Steps 2-4 and the like) is a different frequency -- the cross-
    trial Sharpe variance and the per-period conversion would be meaningless mixed -- and is only
    counted in n_excluded_other_freq. Duplicates of the same trial_key keep the LAST logged Sharpe.
    `current_rows` (dicts with step, sleeve, variant, params, sharpe) are this run's own trials; they
    replace any logged row with the same key, so the result does not depend on whether they were
    logged yet."""
    runs_csv = Path(runs_csv) if runs_csv is not None else Path(runlog.RUNS_CSV)
    monthly: dict = {}
    other: set = set()
    n_from_csv_keys: set = set()
    if runs_csv.exists():
        try:
            runs = pd.read_csv(runs_csv)
        except Exception as exc:
            print(f"[step7_train] WARNING: could not read {runs_csv} for the DSR trial count: {exc}", file=sys.stderr)
            runs = pd.DataFrame()
        if len(runs) and {"step", "sleeve", "variant", "sharpe"} <= set(runs.columns):
            sharpe = pd.to_numeric(runs["sharpe"], errors="coerce")
            if "sample" in runs.columns:      # a row labelled with a sample that is not "dev..." (e.g. "holdout") is not a development trial
                lab = runs["sample"].fillna("").astype(str)
                is_dev = (lab.eq("") | lab.str.startswith("dev")).to_numpy()
            else:
                is_dev = np.ones(len(runs), bool)
            for i in np.flatnonzero(sharpe.notna().to_numpy() & is_dev):      # FX-M2: development rows only (holdout runs log sample="holdout...")
                row = runs.iloc[i].to_dict()
                params = _params_of(row)
                freq = params.get("freq") or ("monthly" if str(row["step"]) == STEP_NAME else "other")
                key = trial_key(row["step"], row["sleeve"], row["variant"], params)
                if freq == "monthly":
                    monthly[key] = float(sharpe.iloc[i])      # later rows overwrite earlier ones
                    n_from_csv_keys.add(key)
                else:
                    other.add(key)
    n_this = 0
    for row in current_rows or []:
        sh = row.get("sharpe")
        if sh is None or not np.isfinite(sh):
            continue
        monthly[trial_key(row["step"], row["sleeve"], row["variant"], row.get("params", {}))] = float(sh)
        n_this += 1
    keys = list(monthly)
    return MonthlyTrialStats(n_trials=len(keys), sharpes=np.array([monthly[k] for k in keys], dtype=float),
                             n_from_runs_csv=len(n_from_csv_keys), n_this_run=n_this,
                             n_excluded_other_freq=len(other), keys=keys)


def n_trials_for_dsr(runs_csv: Optional[Path] = None, current_rows: Optional[list] = None):
    """(n_trials, annualised monthly trial Sharpes) -- see monthly_trial_stats()."""
    stats = monthly_trial_stats(runs_csv, current_rows)
    return stats.n_trials, stats.sharpes


def choose_pbo_s(n_rows: int, preferred: int = 16) -> int:
    """S=16, or the largest even S <= preferred with >= 4 rows per CSCV block (notes/ML_SPEC.md
    section 5); 2 if even S=4 does not fit (the caller then reports PBO as not computable)."""
    for s in range(preferred, 1, -2):
        if n_rows // s >= 4:
            return s
    return 2


MONTHLY_OVER_DAILY_SHARPE = math.sqrt(12.0 / 252.0)
"""notes/ML_SPEC.md's `bootstrap` command hard-codes its Sharpe column as mean/sd(ddof=1) * sqrt(252)
(written for DAILY returns). Our P&L is MONTHLY, so every bootstrap-rep Sharpe is rescaled by
sqrt(12/252) afterwards: mean/sd itself does not change, only that one annualisation factor."""


def bootstrap_sharpe_ci90(pnl: np.ndarray, block: int = 6, reps: int = 2000, seed: int = 42) -> tuple[float, float]:
    """90% moving-block-bootstrap interval of a trial's (monthly-annualised) Sharpe via
    src.lib.overfit.block_bootstrap (Kunsch 1989 blocks). See MONTHLY_OVER_DAILY_SHARPE. Only shown, no
    verdict uses it: with 25-60 months it is too narrow and holds the true Sharpe in about 75-85% of cases."""
    if not USED_OVERFIT_LIB:
        raise RuntimeError("bootstrap_sharpe_ci90 requires src.lib.overfit, which failed to import -- see stderr")
    pnl = np.asarray(pnl, dtype=np.float64)
    if np.any(np.isnan(pnl)):
        raise ValueError("bootstrap_sharpe_ci90: pnl must be a complete series (no NaN) -- caller must dropna() first")
    result = _overfit_lib.block_bootstrap(pnl, block=block, reps=reps, seed=seed, backend=HEAVY_BACKEND)  # type: ignore[union-attr]
    return (result.sharpe_quantiles[0.05] * MONTHLY_OVER_DAILY_SHARPE,
            result.sharpe_quantiles[0.95] * MONTHLY_OVER_DAILY_SHARPE)


def permtest_ic(pred: np.ndarray, y: np.ndarray, reps: int = 10000, seed: int = 42) -> tuple[float, float]:
    """Permutation p-value (ONE-SIDED, +1 corrected) of IC = Spearman(pred, y): the share of shuffles whose
    IC is at least as high as the observed one. A wrong-way (negative) IC is no evidence for a model, so it
    must not get a small p. src.lib.overfit.permtest only computes a PEARSON correlation: feeding it the
    RANKS of pred and y gives Spearman. Ranking is done on the already-paired, finite subset. Returns
    (r_obs, p_value), both NaN for a constant input; r_obs equals scipy's spearmanr on the same arrays (a
    free cross-check)."""
    if not USED_OVERFIT_LIB:
        raise RuntimeError("permtest_ic requires src.lib.overfit, which failed to import -- see stderr")
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan"), float("nan")
    result = _overfit_lib.permtest(rankdata(pred[mask]), rankdata(y[mask]), reps=reps, seed=seed, backend=HEAVY_BACKEND)  # type: ignore[union-attr]
    if not np.isfinite(result.r_obs):
        return float("nan"), float("nan")
    n_high = int(np.sum(np.asarray(result.r_perms) >= result.r_obs - 1e-12))   # 1e-12: exact ties differ in the last bit
    return result.r_obs, (1 + n_high) / (reps + 1)


def paired_sharpe_gap(model_pnls: list, rule_pnl, block: int = PAIRED_BLOCK, reps: int = 2000,
                      seed: int = 42) -> tuple[float, float, float]:
    """Is the best model's Sharpe really above the rule's? Returns (gap, low95, p):
      gap    Sharpe(best model) - Sharpe(rule), annualised, over the months given (the same for every series)
      low95  lower end of the one-sided 95% interval of the gap
      p      one-sided p-value of "no model is better than the rule" (+1 corrected)
    Blocks of `block` months are drawn with replacement, the same months for all series, because a model and
    the rule mostly win and lose together. The best of many models also has the luckiest gap: so what counts as
    luck is the LARGEST deviation over all models in a resample (White 2000), not the best model's own.
    NaN when a series is incomplete or shorter than two blocks."""
    if not model_pnls:
        return float("nan"), float("nan"), float("nan")
    x = np.column_stack([_arr(rule_pnl)] + [_arr(p) for p in model_pnls])       # months x (rule, models...)
    n = len(x)
    if n < 2 * block or not np.isfinite(x).all():
        return float("nan"), float("nan"), float("nan")

    def gaps(a):                                      # Sharpe of every model minus the rule's (never traded = Sharpe 0)
        mean, sd = a.mean(axis=-2), a.std(axis=-2, ddof=1)
        sharpe = np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-12 * np.abs(a).max(axis=-2))
        return (sharpe[..., 1:] - sharpe[..., :1]) * math.sqrt(PERIODS_PER_YEAR)

    observed = gaps(x)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(reps, -(-n // block)))
    rows = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    luck = (gaps(x[rows]) - observed).max(axis=1)
    gap = float(observed.max())
    return gap, gap - float(np.quantile(luck, 0.95)), float((1 + np.sum(luck >= gap)) / (reps + 1))


def run_pbo(matrix_df: pd.DataFrame, s: int) -> float:
    """PBO via CSCV (Bailey, Borwein, Lopez de Prado & Zhu 2017), through src.lib.overfit.pbo, on a
    complete T x N matrix: one row per ACTIVE window month, one column per trial."""
    if not USED_OVERFIT_LIB:
        raise RuntimeError("run_pbo requires src.lib.overfit, which failed to import -- see stderr")
    result = _overfit_lib.pbo(matrix_df.to_numpy(dtype=float), S=s, backend=HEAVY_BACKEND)  # type: ignore[union-attr]
    return float(result.pbo)


# ======================================================================================
# 9. The pre-registered model zoo + baselines
# ======================================================================================
MODEL_CONFIGS = {
    "ridge": dict(model="ridge", inner_cv=1),                               # lambda_grid 0.01..100 is DEFAULT_CONFIG's own default
    "enet": dict(model="enet", alpha=0.5, inner_cv=1),
    "logit": dict(model="logit", inner_cv=1),
    "gbm": dict(model="gbm", gbm_max_depth=2, gbm_n_trees=100, gbm_lr=0.05, gbm_min_leaf=5, inner_cv=0),
}
# embargo_days: the plan's one-month embargo (EMBARGO_DAYS); n_threads 0 = every core for the C++
# trainer (owner: all threads for training), 1 for the Python reference (a 1-2 run parity check).
COMMON_CPP_CONFIG = dict(min_train=MIN_TRAIN, embargo_days=EMBARGO_DAYS, n_threads=0)
COMMON_PY_CONFIG = dict(min_train=MIN_TRAIN, embargo_days=EMBARGO_DAYS, n_threads=1)


def resolve_backend(backend: str) -> str:
    """'auto' -> 'cpp' if the C++ binary is built, else 'python'; 'cpp' / 'python' as asked."""
    if backend not in ("auto", "cpp", "python"):
        raise ValueError(f"backend must be 'auto', 'cpp' or 'python'; got {backend!r}")
    if backend == "auto":
        return "cpp" if find_cpp_binary() is not None else "python"
    return backend


def run_walkforward(dataset_csv: Path, cfg_overrides: dict, out_dir: Path, name: str, backend: str, timeout: int = 180):
    """Writes the key=value config file and runs `walkforward` through either backend (notes/ML_SPEC.md
    section 6 -- "CLI mirrors C++"), reusing src.ml.compare_py_cpp's own subprocess / arg-building
    helpers so the invocation is byte-identical to the harness that validated both trainers. Returns
    (preds_df, coefs_df, run_meta)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = COMMON_CPP_CONFIG if backend == "cpp" else COMMON_PY_CONFIG
    cfg = {**DEFAULT_CONFIG, **base, **cfg_overrides}
    cfg_path = out_dir / f"{name}_{backend}_config.txt"
    write_config(cfg_path, **cfg)
    out_preds = out_dir / f"{name}_{backend}_preds.csv"
    out_coefs = out_dir / f"{name}_{backend}_coefs.csv"
    args = walkforward_args(dataset_csv, cfg_path, out_preds, out_coefs)
    run = run_cpp_trainer(args, timeout) if backend == "cpp" else run_python_trainer(args, timeout)
    if not run["ready"]:
        raise RuntimeError(f"{backend} trainer not ready: {run['note']}")
    if not run["ok"]:
        raise RuntimeError(f"{backend} trainer failed ({run['note']}): {(run['stderr'] or '')[-2000:]}")
    preds_df = pd.read_csv(out_preds, float_precision="round_trip")
    coefs_df = pd.read_csv(out_coefs, float_precision="round_trip") if cfg["model"] in LINEAR_MODELS else None
    return preds_df, coefs_df, {"out_preds": out_preds, "out_coefs": out_coefs, "cfg_path": cfg_path,
                                "wall_s": run["wall_s"], "backend": backend}


def baseline_weight_and_signal(aviation_cols: dict, df_vals: pd.DataFrame, which: str, months: pd.Index,
                               already_z: Optional[set] = None) -> tuple[pd.Series, pd.Series]:
    """B1: the Sleeve-A rule -- weight = clip(z(excess_natl), +-2) (HANDOFF Step 2), not trained.
    B2: the equal-weight average of the three pre-registered aviation z's -- z(excess_natl),
    z(longrange_excess_natl), z(lr_share_chg) -- averaged THEN clipped the same way (HANDOFF defines B2's
    composite loosely; averaging first is this file's own choice, stated in the checkpoint).
    Returns (weight, signal z) on a plain 0..n-1 index; `months` is the per-row 'YYYY-MM' label
    (signal_month_index) src.lib.signals.expanding_z requires.

    `already_z` names the logical aviation_cols keys whose column is ALREADY an expanding past-only
    z-score (the real file's avi_<x>_z, aliased by canonicalize_real_column_names): those are used
    AS-IS -- z-scoring a z-score a second time silently shifted B1's weights by up to 2 units in v0.
    Columns not in `already_z` (raw own-month values, e.g. the synthetic fixtures) are z-scored here with
    expanding_z(min_periods=12, past_only=True). If `already_z` is None it is read from
    df_vals.attrs["resolved"]["aviation_already_z"]."""
    if already_z is None:
        already_z = df_vals.attrs.get("resolved", {}).get("aviation_already_z", set())

    def _z(logical: str):
        raw = pd.Series(df_vals[aviation_cols[logical]].to_numpy(), index=months)
        if logical in already_z:
            return raw.reset_index(drop=True).astype(float)
        return expanding_z(raw, min_periods=12, past_only=True).reset_index(drop=True)

    z_excess = _z("excess_natl")
    if which == "B1":
        return size_from_z(z_excess, cap=WEIGHT_CAP), z_excess
    if which == "B2c":
        # FX-M3 conservative twin of B2: month t-1's TFMSC z-scores (no live-ADS-B assumption), OPSNET z of month t as is
        zc = [df_vals[CONS_AVIATION[c]].reset_index(drop=True).astype(float) for c in ("longrange_excess_natl", "lr_share_chg")]
        comp = pd.concat([z_excess] + zc, axis=1).mean(axis=1, skipna=True)
        return size_from_z(comp, cap=WEIGHT_CAP), comp
    z_lr_excess = _z("longrange_excess_natl")
    z_lr_share = _z("lr_share_chg")
    composite = pd.concat([z_excess, z_lr_excess, z_lr_share], axis=1).mean(axis=1, skipna=True)
    return size_from_z(composite, cap=WEIGHT_CAP), composite


# ======================================================================================
# 10. Orchestration
# ======================================================================================
@dataclass
class TrialResult:
    trial_id: str
    kind: str                         # "model" | "baseline"
    model: str
    feature_set: str
    feature_cols: list = field(default_factory=list)
    status: str = "ok"                # ok | FAIL | skipped_duplicate | never_active
    error: str = ""
    pred: Optional[pd.Series] = None     # raw prediction (models) / signal z (baselines), one per row
    signal: Optional[pd.Series] = None   # what the IC is measured on: signal z (baselines) / pred minus the row's featureless_forecast (models)
    z: Optional[pd.Series] = None        # position z-score (finite from the first active month)
    weight: Optional[pd.Series] = None   # organic position, 0 before the trial's first active month
    first_active: Optional[int] = None   # row index of the first finite z
    metrics: dict = field(default_factory=dict)       # HEADLINE: common window, active months only
    metrics_own: dict = field(default_factory=dict)   # secondary: the trial's own active window
    pnl: Optional[pd.Series] = None       # P&L in the common window (NaN elsewhere -- never zero-padded)
    pnl_own: Optional[pd.Series] = None   # P&L in the trial's own window (NaN elsewhere)
    run_meta: dict = field(default_factory=dict)
    assumption: str = ""                 # FX-M3: "live_adsb_assumption" | "conservative" | "" (no aviation timing issue)
    lookahead: str = ""                  # FX-M1: "cji_learned_propensities" when the set holds the learned casino index


def trial_labels(trial_id: str, feature_set: str, kind: str) -> tuple[str, str]:
    """(assumption, lookahead) labels of a trial (FX-M1 / FX-M3). B2 and F1-F4/F4a/F5 use month-t TFMSC counts under the
    labelled live-ADS-B assumption; the twins F1c-F4c / B2c use month t-1 (conservative). F4 and F4c hold the learned
    casino-index column, whose propensities were fitted on later sample weeks (look-ahead for earlier months)."""
    if kind == "baseline":
        return ("conservative" if trial_id == "B2c" else "live_adsb_assumption" if trial_id == "B2" else ""), ""
    if feature_set in LIVE_ADSB_SETS:
        a = "live_adsb_assumption" if feature_set != "F0" else ""
    elif feature_set.endswith("c"):
        a = "conservative"
    else:
        a = ""
    return a, LOOKAHEAD_SETS.get(feature_set, "")


def target_key(target_col: str) -> str:
    """Short name of the target for trial identities / log lines."""
    return {ENGINE_NET: "net", ENGINE_GROSS: "gross"}.get(target_col, target_col)


def trial_variant_label(trial_id: str, target_col: str, variant: str) -> str:
    """The `variant` string logged to runs.csv: '<trial>|<target>|<sample variant>'."""
    return f"{trial_id}|{target_key(target_col)}|{variant}"


def _json_safe(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _trial_log_params(t: TrialResult, *, target_col: str, tag: str, variant: str, engine_config: str,
                      n_active: int, window_start: str, embargo_days: int) -> dict:
    return dict(model=t.model, feature_set=t.feature_set, feature_cols=t.feature_cols, target=target_col,
                target_key=target_key(target_col), variant=variant, engine_config=engine_config, tag=tag,
                freq="monthly", periods_per_year=PERIODS_PER_YEAR, n_active=n_active, window_start=window_start,
                embargo_days=embargo_days, min_train=MIN_TRAIN, assumption=t.assumption, lookahead=t.lookahead)


def _run_dir(tag: str) -> Path:
    return TMP_DIR / f"step7_{tag}"


def _parity_select(trials: list, scope: str) -> list:
    """Which trials get the Python-vs-C++ parity re-run. 'selected' = the final selections: the best
    model by Sharpe, by DSR and by IC; 'best' = only the best by Sharpe (cheaper); 'all' = every trained
    model; 'none' = nothing."""
    trained = [t for t in trials if t.kind == "model" and t.status == "ok"]
    if scope == "none" or not trained:
        return []
    if scope == "all":
        return trained

    def best(key):
        scored = [t for t in trained if pd.notna(t.metrics.get(key))]
        return max(scored, key=lambda t: t.metrics[key]) if scored else None

    picked = {}
    for key in (("sharpe",) if scope == "best" else ("sharpe", "dsr", "ic")):
        b = best(key)
        if b is not None:
            picked[b.trial_id] = b
    if not picked:                                  # nothing scored (e.g. no active months): check the first model
        picked[trained[0].trial_id] = trained[0]
    return list(picked.values())


def run_parity(selected: list, full: pd.DataFrame, resolved: dict, target_col: str, run_dir: Path,
               months: pd.Index, win_mask: np.ndarray, *, z_min_periods: int, embargo_days: int,
               strict: bool, models: dict, walkforward_fn: Callable, cpp_available: bool, z_exclude_months=None) -> list:
    """Re-runs each selected trial through the PYTHON reference trainer and compares with the C++ run:
    the raw predictions (notes/ML_SPEC.md section 6 tolerances: 1e-9 for ridge/enet/logit, exact for gbm),
    then the DECISIONS that follow from them -- the position weights and the window Sharpe. Returns one
    dict per trial (trial_id, status, max_abs_diff, weight_max_abs_diff, sharpe_cpp, sharpe_py, note).
    strict=True raises RuntimeError on any mismatch or if a backend is missing."""
    rows = []
    if not selected:
        return rows
    if not cpp_available:
        msg = "C++ trainer not built: nothing to compare the Python reference against"
        if strict:
            raise RuntimeError(f"strict parity requested but {msg}")
        return [{"trial_id": t.trial_id, "status": "SKIP", "max_abs_diff": float("nan"),
                 "weight_max_abs_diff": float("nan"), "sharpe_cpp": t.metrics.get("sharpe"),
                 "sharpe_py": float("nan"), "note": msg} for t in selected]
    y = full["y"].to_numpy(float)
    yg = full["y_gross"].to_numpy(float)
    for t in selected:
        try:
            ds = write_feature_set_dataset(full, resolved, target_col, t.feature_cols, run_dir, f"{t.trial_id}_parity")
            overrides = {**models[t.model], "embargo_days": embargo_days}
            _p, coefs_py, meta_py = walkforward_fn(ds.attrs["dataset_csv"], overrides, run_dir, f"{t.trial_id}_parity", "python")
            atol, rtol = (EXACT_ATOL, EXACT_RTOL) if t.model == "gbm" else (LINEAR_ATOL, LINEAR_RTOL)
            diff = diff_csv(t.run_meta["out_preds"], meta_py["out_preds"], atol=atol, rtol=rtol)
            preds_py = pd.read_csv(meta_py["out_preds"], float_precision="round_trip")["pred"]
            w_py, _z = model_weight(preds_py, coefs_py, months, min_periods=z_min_periods, exclude_months=z_exclude_months)
            w_cpp = t.weight.to_numpy(float)
            w_diff = float(np.nanmax(np.abs(w_py.to_numpy(float) - w_cpp))) if len(w_cpp) else 0.0
            m_py = compute_trial_metrics(y, preds_py, w_py, yg, cost_at_size(w_py, full), mask=win_mask)
            sh_cpp, sh_py = t.metrics.get("sharpe"), m_py.get("sharpe")
            sh_diff = abs(sh_cpp - sh_py) if pd.notna(sh_cpp) and pd.notna(sh_py) else 0.0
            ok = diff.get("status") == "PASS" and w_diff <= 1e-6 and sh_diff <= 1e-6
            rows.append({"trial_id": t.trial_id, "status": "PASS" if ok else "FAIL",
                         "max_abs_diff": diff.get("max_abs_diff"), "weight_max_abs_diff": w_diff,
                         "sharpe_cpp": sh_cpp, "sharpe_py": sh_py, "note": diff.get("note", "")})
            if not ok and strict:
                raise RuntimeError(f"[step7_train] PARITY FAIL for {t.trial_id} (cpp vs python): {diff}; "
                                   f"weight diff {w_diff:.3g}, Sharpe diff {sh_diff:.3g}")
            if not ok:
                print(f"[step7_train] PARITY FAIL for {t.trial_id}: {diff}", file=sys.stderr)
        except Exception as exc:
            if strict:
                raise
            rows.append({"trial_id": t.trial_id, "status": "FAIL", "max_abs_diff": float("nan"),
                         "weight_max_abs_diff": float("nan"), "sharpe_cpp": t.metrics.get("sharpe"),
                         "sharpe_py": float("nan"), "note": str(exc)})
    return rows


def b1_engine_canary(full: pd.DataFrame, b1: Optional[TrialResult], target_col: str) -> dict:
    """B1 is the Sleeve-A rule, so on every month Sleeve A actually traded B1's weight must equal the
    engine trade's weight and B1's P&L must equal |weight| * the engine's own net_ret (or gross_ret for
    the gross target). Returns the largest gaps: weight_max_abs_diff, pnl_max_abs_diff, n_compared,
    n_weight_mismatch (> 1e-9). Empty when there is nothing to compare (plain-column targets)."""
    if b1 is None or b1.status != "ok" or "engine_weight" not in full.columns:
        return {}
    w_eng = full["engine_weight"].to_numpy(float)
    have = np.isfinite(w_eng)
    if not have.any():
        return {}
    w_b1 = b1.weight.to_numpy(float)
    gap_w = np.abs(w_b1[have] - w_eng[have])
    out = {"n_compared": int(have.sum()), "weight_max_abs_diff": float(gap_w.max()),
           "n_weight_mismatch": int((gap_w > 1e-9).sum()), "pnl_max_abs_diff": float("nan")}
    ret_col = "engine_net_ret" if target_col == ENGINE_NET else "engine_gross_ret"
    if target_col in ENGINE_TARGETS and ret_col in full.columns:
        pnl_b1 = monthly_pnl(w_b1, full["y_gross"].to_numpy(float), full["cost_unit"].to_numpy(float))
        pnl_eng = np.abs(w_eng) * full[ret_col].to_numpy(float)
        both = have & np.isfinite(pnl_b1) & np.isfinite(pnl_eng) & (np.abs(w_b1 - w_eng) <= 1e-9)
        if both.any():
            out["pnl_max_abs_diff"] = float(np.abs(pnl_b1[both] - pnl_eng[both]).max())
    return out


def ml_vs_rules_verdict(trials: list, n_active: int, pbo_models: float, is_proxy: bool, *,
                        boot_reps: int = 2000, seed: int = 42) -> dict:
    """The plain-English answer to "does the ML beat the simple rules?" on the common window.
      NO         the best model's Sharpe is not above the best rule's (B1/B2)
      NOT_SHOWN  higher, but not significant / not robust: the paired test cannot tell the difference from
                 luck (lower 95% bound <= 0, paired_sharpe_gap), or DSR < 0.95, or fewer than
                 MIN_ACTIVE_MONTHS active months, or PBO > 0.5, or IC <= 0, or IC permutation p > 0.05.
                 A screen that could not be computed counts as NOT passed (PBO needs 16 active months)
      YES        higher AND clears all of those screens
      NO_RESULT  fewer than 3 active months or no scored trial
    The DSR and IC screens only compare the model with zero; the paired test compares it with the rule.
    Returns {"code", "text", ...}. The proxy-target case prefixes 'PRELIMINARY -- proxy target.'"""
    prefix = "PRELIMINARY -- proxy target, not the engine-costed Sleeve-A return. " if is_proxy else ""
    models = [t for t in trials if t.kind == "model" and t.status == "ok" and pd.notna(t.metrics.get("sharpe"))]
    rules = [t for t in trials if t.kind == "baseline" and t.status == "ok" and pd.notna(t.metrics.get("sharpe"))]
    if n_active < 3 or not models or not rules:
        if not models:
            why = ("no model trial became active -- each needs 36 training months plus 12 earlier predictions for its "
                   f"position z-score (the baselines alone have {n_active} active months)")
        elif not rules:
            why = "no baseline could be scored"
        else:
            why = f"only {n_active} active month(s) on the common window"
        return {"code": "NO_RESULT", "best_model": None, "best_rule": None,
                "text": f"{prefix}VERDICT: NO RESULT -- {why}; nothing can be said about ML versus the simple rules."}
    bm = max(models, key=lambda t: t.metrics["sharpe"])
    br = max(rules, key=lambda t: t.metrics["sharpe"])
    sm, sr_ = bm.metrics["sharpe"], br.metrics["sharpe"]
    dsr, ic, p_ic = bm.metrics.get("dsr"), bm.metrics.get("ic"), bm.metrics.get("ic_perm_p")
    head = f"best model {bm.trial_id} Sharpe {sm:.2f} vs best rule {br.trial_id} Sharpe {sr_:.2f}, {n_active} active months"
    if bm.lookahead:
        head += (f" (the best model uses {bm.feature_set}, whose learned casino-index column is look-ahead flagged: "
                 "an upper bound)")
    gap, low95, p_gap = float("nan"), float("nan"), float("nan")
    if br.pnl is not None and all(t.pnl is not None for t in models):
        win = np.isfinite(_arr(br.pnl))              # the P&L is NaN outside the common window
        gap, low95, p_gap = paired_sharpe_gap([_arr(t.pnl)[win] for t in models], _arr(br.pnl)[win], reps=boot_reps, seed=seed)
    out = {"best_model": bm.trial_id, "best_rule": br.trial_id, "n_models": len(models),
           "sharpe_gap": gap, "sharpe_gap_low95": low95, "sharpe_gap_p": p_gap}
    if sm <= sr_:
        return {"code": "NO", **out,
                "text": f"{prefix}VERDICT: NO -- the ML does NOT beat the simple rules on the common window ({head})."}
    reasons = []
    if n_active < MIN_ACTIVE_MONTHS:
        reasons.append(f"only {n_active} active months (< {MIN_ACTIVE_MONTHS})")
    if not low95 > 0:
        reasons.append(f"the paired test cannot tell the difference from luck (Sharpe difference {sm - sr_:+.2f}, lower 95% "
                       f"bound {_f(low95, 2)})")
    if pd.isna(dsr) or dsr < 0.95:
        reasons.append(f"DSR {('%.2f' % dsr) if pd.notna(dsr) else 'n/a'} < 0.95")
    if pd.isna(pbo_models) or pbo_models > 0.5:
        reasons.append(f"PBO {pbo_models:.2f} > 0.5" if pd.notna(pbo_models) else "PBO n/a (not computable)")
    if pd.isna(ic) or ic <= 0:
        reasons.append(f"IC {_f(ic, 2)} is not above 0")
    if pd.isna(p_ic) or p_ic > 0.05:
        reasons.append(f"IC permutation p {('%.3f' % p_ic) if pd.notna(p_ic) else 'n/a'} > 0.05")
    if reasons:
        return {"code": "NOT_SHOWN", **out,
                "text": f"{prefix}VERDICT: NOT SHOWN -- the ML is not shown to beat the simple rules: {head}, but "
                        + "; ".join(reasons) + " (a higher Sharpe in a sample this small is not evidence)."}
    return {"code": "YES", **out,
            "text": f"{prefix}VERDICT: YES -- the ML beats the simple rules on the common window ({head}): the paired test "
                    f"holds (Sharpe difference {sm - sr_:+.2f}, lower 95% bound {low95:+.2f}) and it clears the overfitting "
                    "screens (DSR >= 0.95, PBO <= 0.5, IC > 0 with permutation p <= 0.05)."}


def run_step7(features_csv: Path, feature_catalog_csv: Path, target_col: str, tag: str, *,
              boot_reps: int = 2000, boot_block: int = 6, perm_reps: int = 10000,
              pbo_s_preferred: int = 16, seed: int = 42, strict_parity: bool = False,
              out_tables: Path = TABLES, out_plots: Path = PLOTS, out_results: Path = RESULTS,
              variant: str = "primary", engine_config: Optional[str] = None, tables_dir=None,
              gross_csv=None, net_csv=None, net_from_step3: bool = False, targets: Optional[EngineTargets] = None,
              model_data_csv=None, regime_csv=None, casino_index_csv=None,
              embargo_days: int = EMBARGO_DAYS, backend: str = "auto", parity: str = "selected",
              models: Optional[list] = None, log_runs: bool = True, walkforward_fn: Optional[Callable] = None,
              z_min_periods: int = Z_MIN_PERIODS, runs_csv=None, extra_trial_rows: Optional[list] = None,
              make_plots: bool = True) -> dict:
    """The whole Step 7 pipeline (module docstring). Returns a dict of the key in-memory results
    (trials, trials_df, overfit_df, pbo, parity rows, window, verdict, ...) so tests can assert on
    them directly instead of re-parsing the CSVs it also writes.

    target_col   a column of the features file (e.g. 'target_proxy' -> PRELIMINARY) or ENGINE_NET /
                 ENGINE_GROSS (Sleeve-A unit-weight engine target; needs the Step 2/3 trade tables)
    variant      one of VARIANTS (sample filters; raises VariantUnavailable if an input is missing)
    models       subset of the pre-registered model names (default all four) -- for quick tests only
    walkforward_fn  replaces run_walkforward (same signature) -- tests inject a fast fake trainer
    make_plots   False skips the two PNGs (tests); the tables and the checkpoint are always written
    extra_trial_rows  trial rows (the `trial_rows` of earlier runs) to count in the DSR trial universe
                 although they are not in runs.csv -- used by `--variant all` so that the DSR of every
                 variant sees the same N whatever the order the variants ran in
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    if parity not in ("selected", "best", "all", "none"):
        raise ValueError("parity must be 'selected', 'best', 'all' or 'none'")
    walkforward_fn = walkforward_fn or run_walkforward
    is_engine = target_col in ENGINE_TARGETS
    is_proxy = not is_engine and "proxy" in target_col.lower()
    zoo = {k: v for k, v in MODEL_CONFIGS.items() if models is None or k in models}
    if not zoo:
        raise ValueError(f"models={models!r} selects nothing from {list(MODEL_CONFIGS)}")
    backend_used = resolve_backend(backend)
    run_dir = _run_dir(tag)
    run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ target + sample
    if is_engine and targets is None:
        targets = resolve_engine_targets(variant, engine_config=engine_config, tables_dir=tables_dir,
                                         gross_csv=gross_csv, net_csv=net_csv, net_from_step3=net_from_step3)
    if not is_engine:
        targets = None
    # D48: an engine target keeps every dev row (the variant's regime mask already decided which months have a trade);
    # the legacy hindsight covid_flag row filter only applies to plain-column (proxy) targets.
    full = load_dataset(features_csv, target_col, targets=targets, casino_index_csv=casino_index_csv,
                        covid_filter="none" if is_engine else "covid_flag")
    n_rows_dev = len(full)
    full, vinfo = apply_variant(full, variant, model_data_csv=model_data_csv, regime_csv=regime_csv,
                                casino_index_csv=casino_index_csv)
    resolved = full.attrs["resolved"]
    n_rows = len(full)
    print(f"[step7_train] loaded {n_rows} rows ({n_rows_dev} before the '{variant}' filter) from {features_csv} "
          f"(target={target_col!r}, backend={backend_used}, embargo={embargo_days} days)", file=sys.stderr)

    try:
        catalog = pd.read_csv(feature_catalog_csv) if Path(feature_catalog_csv).exists() else None
    except Exception as exc:  # malformed catalog should never crash the whole trainer
        print(f"[step7_train] WARNING: could not read {feature_catalog_csv}: {exc}; F3 will fall back.", file=sys.stderr)
        catalog = None
    feature_sets, fs_notes = select_feature_sets(full, catalog)
    for name, note in fs_notes.items():
        print(f"[step7_train] feature set {name}: {note}", file=sys.stderr)

    months = signal_month_index(full)
    y = full["y"].to_numpy(float)
    y_gross = full["y_gross"].to_numpy(float)
    cost_unit = full["cost_unit"].to_numpy(float)
    realised = np.isfinite(y) & np.isfinite(y_gross) & np.isfinite(cost_unit)
    expected_n_train = expected_n_train_array(full["decision_dt"], full["target_end_dt"], full["y"], embargo_days=embargo_days)
    most_train = np.zeros(len(full))                 # per row, the largest number of training rows any trial used
    no_feature = {lg: featureless_forecast(full["decision_dt"], full["target_end_dt"], full["y"], embargo_days, logit=lg)
                  for lg in (False, True)}           # subtracted from the predictions before the IC
    purge_failures: list = []
    required_aviation = {"excess_natl": "excess_natl", "longrange_excess_natl": "longrange_excess_natl", "lr_share_chg": "lr_share_chg"}
    have_aviation = all(c in full.columns for c in required_aviation.values())

    trials: list[TrialResult] = []

    # ------------------------------------------------ baselines (not trained)
    z_excl_months = list(full.attrs.get("z_exclude_months") or [])
    if have_aviation:
        which_baselines = ["B1", "B2"] + (["B2c"] if all(c in full.columns for c in CONS_AVIATION.values())
                                          and variant == "primary" else [])
        for which in which_baselines:
            try:
                weight, signal = baseline_weight_and_signal(required_aviation, full, which, months,
                                                              already_z=resolved.get("aviation_already_z"))
                a_lab, l_lab = trial_labels(which, "n/a", "baseline")
                trials.append(TrialResult(trial_id=which, kind="baseline", model="rule", feature_set="n/a",
                                          feature_cols=(list(required_aviation.values()) if which != "B2c" else
                                                        [required_aviation["excess_natl"]] + list(CONS_AVIATION.values())),
                                          pred=signal, signal=signal, z=signal, weight=weight, assumption=a_lab, lookahead=l_lab))
            except Exception as exc:
                trials.append(TrialResult(trial_id=which, kind="baseline", model="rule", feature_set="n/a",
                                          status="FAIL", error=f"{exc}\n{traceback.format_exc()[-1500:]}"))
    else:
        print("[step7_train] WARNING: one of excess_natl/longrange_excess_natl/lr_share_chg is "
              "missing -- B1/B2 baselines skipped.", file=sys.stderr)

    # ------------------------------------------------ models x feature sets
    # A feature set whose column list is IDENTICAL to an earlier one (e.g. F4 == F3 with no casino index)
    # is a pre-registered FALLBACK, not a 5th independent spec: re-running it would add byte-identical
    # duplicate trials that inflate the DSR trial count and enter the PBO matrix twice. A duplicate still
    # gets one TrialResult per model (status "skipped_duplicate") so "up to 20 trials" stays visible.
    seen_feature_cols: dict = {}
    wanted_sets = VARIANT_FEATURE_SETS.get(variant, FEATURE_SET_ORDER)
    for fs_name in FEATURE_SET_ORDER:
        if fs_name not in feature_sets or fs_name not in wanted_sets:
            continue                      # not built for this data, or not run on this sample variant (keeps N honest)
        cols = feature_sets[fs_name]
        if not cols:
            print(f"[step7_train] skipping feature set {fs_name}: no columns available at all.", file=sys.stderr)
            continue
        key = tuple(cols)
        if key in seen_feature_cols:
            dup_of = seen_feature_cols[key]
            note = (f"feature set {fs_name} is IDENTICAL to {dup_of} ({len(cols)} column(s)) -- "
                    f"SKIPPED, no duplicate trials run")
            print(f"[step7_train] {note}", file=sys.stderr)
            fs_notes[fs_name] = f"{fs_notes.get(fs_name, '')} [{note}]"
            for model_name in zoo:
                trials.append(TrialResult(trial_id=f"{model_name}_{fs_name}", kind="model", model=model_name,
                                          feature_set=fs_name, feature_cols=cols, status="skipped_duplicate",
                                          error=f"duplicate of feature set {dup_of} -- not re-run"))
            continue
        seen_feature_cols[key] = fs_name
        ds = write_feature_set_dataset(full, resolved, target_col, cols, run_dir, fs_name)
        for model_name, cfg_overrides in zoo.items():
            trial_id = f"{model_name}_{fs_name}"
            try:
                preds_df, coefs_df, meta = walkforward_fn(ds.attrs["dataset_csv"], {**cfg_overrides, "embargo_days": embargo_days},
                                                          run_dir, trial_id, backend_used)
                purge_ok, purge_mismatch = verify_purge(preds_df, expected_n_train)
                most_train = np.fmax(most_train, pd.to_numeric(preds_df["n_train"], errors="coerce").to_numpy(float))
                if not purge_ok:
                    purge_failures.append((trial_id, purge_mismatch))
                    print(f"[step7_train] WARNING: {trial_id}: {purge_mismatch} row(s) where n_train "
                          f"disagrees with the independently-recomputed purge rule.", file=sys.stderr)
                pred = preds_df["pred"].reset_index(drop=True)
                weight, z = model_weight(pred, coefs_df, months, min_periods=z_min_periods, exclude_months=z_excl_months)
                a_lab, l_lab = trial_labels(trial_id, fs_name, "model")
                signal = (pred - no_feature[model_name == "logit"]).round(12)       # an empty model gives 0, not a last-bit difference
                trials.append(TrialResult(trial_id=trial_id, kind="model", model=model_name, feature_set=fs_name,
                                          feature_cols=cols, pred=pred, signal=signal, z=z, weight=weight, run_meta=meta,
                                          assumption=a_lab, lookahead=l_lab))
            except Exception as exc:
                trials.append(TrialResult(trial_id=trial_id, kind="model", model=model_name, feature_set=fs_name,
                                          feature_cols=cols, status="FAIL",
                                          error=f"{exc}\n{traceback.format_exc()[-1500:]}"))
                print(f"[step7_train] FAIL {trial_id}: {exc}", file=sys.stderr)

    trained = [t for t in trials if t.kind == "model" and t.status == "ok"]
    if not trained:
        raise RuntimeError("step7_train: every model trial failed -- see stderr above / trials table for errors")
    audit = leakage_audit(full["decision_dt"], full["target_end_dt"], full["y"], most_train)

    # ------------------------------------------------ activity, common window, effective n
    for t in trials:
        if t.status == "ok":
            t.first_active = first_active_index(t.z)
            if t.first_active is None:
                t.status = "never_active"
                t.error = "no position z-score was ever available (no predictions / too little history)"
    live = [t for t in trials if t.status == "ok"]
    trained = [t for t in live if t.kind == "model"]          # models that really have active months
    first_active = {t.trial_id: t.first_active for t in live}
    common_start = common_window_start(first_active)
    win = window_mask(n_rows, common_start, realised)
    n_active = int(win.sum())
    month_labels = list(months)
    common_start_month = month_labels[common_start] if common_start is not None and common_start < n_rows else None
    win_idx = np.flatnonzero(win)
    window_first = month_labels[win_idx[0]] if win_idx.size else None
    window_last = month_labels[win_idx[-1]] if win_idx.size else None
    n_missing_target_in_window = (int(((np.arange(n_rows) >= common_start) & ~realised).sum())
                                  if common_start is not None else 0)

    for t in live:
        cost = cost_at_size(t.weight, full)
        m = compute_trial_metrics(y, t.signal, t.weight, y_gross, cost, mask=win)
        own_mask = window_mask(n_rows, t.first_active, realised)
        mo = compute_trial_metrics(y, t.signal, t.weight, y_gross, cost, mask=own_mask)
        t.pnl = m.pop("pnl")
        t.pnl_own = mo.pop("pnl")
        t.metrics, t.metrics_own = m, mo
        t.metrics["flag"] = f"NON-RESULT (n_active={m['n_obs']})" if m["n_obs"] < MIN_ACTIVE_MONTHS else ""

    # ------------------------------------------------ DSR: distinct MONTHLY trials, one annualisation
    current_rows = []
    for t in live:
        if pd.notna(t.metrics.get("sharpe")):
            current_rows.append(dict(step=STEP_NAME, sleeve="model" if t.kind == "model" else "baseline",
                                     variant=trial_variant_label(t.trial_id, target_col, variant),
                                     params=dict(target=target_col, target_key=target_key(target_col), variant=variant),
                                     sharpe=t.metrics["sharpe"]))
    trial_stats = monthly_trial_stats(runs_csv, list(extra_trial_rows or []) + current_rows)
    for t in live:
        t.metrics.update(dsr=float("nan"), dsr_sr0_annual=float("nan"))
        if pd.notna(t.metrics.get("sharpe")) and t.metrics["n_obs"] >= 2:
            d = deflated_sharpe_detail(t.metrics["sharpe"], t.metrics["n_obs"], t.metrics.get("skew", 0.0),
                                       t.metrics.get("kurtosis", 3.0), trial_stats.sharpes, PERIODS_PER_YEAR)
            t.metrics["dsr"], t.metrics["dsr_sr0_annual"] = d["dsr"], d["sr0_annual"]

    # ------------------------------------------------ PBO (CSCV) on ACTIVE window rows only
    def _pbo(cols: list) -> tuple[float, int, int, str]:
        if not cols or n_active == 0:
            return float("nan"), 0, n_active, "no trials / no active months"
        matrix = pd.DataFrame({t.trial_id: t.pnl.to_numpy(float)[win] for t in cols})
        if matrix.isna().any().any():
            return float("nan"), 0, len(matrix), "a trial has a missing P&L inside the window"
        s = choose_pbo_s(len(matrix), preferred=pbo_s_preferred)
        if s < 4:
            return float("nan"), s, len(matrix), f"only {len(matrix)} active months (CSCV needs >= 16 for S=4)"
        try:
            return run_pbo(matrix, s), s, len(matrix), ""
        except Exception as exc:
            return float("nan"), s, len(matrix), f"PBO failed: {exc}"

    pbo_models, pbo_s, pbo_rows, pbo_note = _pbo(trained)
    rules_live = [t for t in live if t.kind == "baseline"]
    pbo_all, pbo_all_s, _rows_all, _note_all = _pbo([t for t in live if t.kind == "model"] + rules_live)
    if pbo_note:
        print(f"[step7_train] WARNING: PBO: {pbo_note}", file=sys.stderr)

    # ------------------------------------------------ bootstrap interval + IC permutation, SAME window
    for t in trials:
        if t.status != "ok":
            t.metrics.update(sharpe_ci_low90=float("nan"), sharpe_ci_high90=float("nan"),
                             ic_perm_r=float("nan"), ic_perm_p=float("nan"))
            continue
        pnl_w = t.pnl.to_numpy(float)[win]
        try:
            lo, hi = bootstrap_sharpe_ci90(pnl_w, block=boot_block, reps=boot_reps, seed=seed) \
                if len(pnl_w) > boot_block else (float("nan"), float("nan"))
        except Exception as exc:
            print(f"[step7_train] WARNING: bootstrap CI failed for {t.trial_id}: {exc}", file=sys.stderr)
            lo, hi = float("nan"), float("nan")
        t.metrics["sharpe_ci_low90"], t.metrics["sharpe_ci_high90"] = lo, hi
        try:
            r_obs, p_val = permtest_ic(t.signal.to_numpy(float)[win], y[win], reps=perm_reps, seed=seed)
        except Exception as exc:
            print(f"[step7_train] WARNING: permtest failed for {t.trial_id}: {exc}", file=sys.stderr)
            r_obs, p_val = float("nan"), float("nan")
        t.metrics["ic_perm_r"], t.metrics["ic_perm_p"] = r_obs, p_val

    # ------------------------------------------------ parity (Python reference vs C++)
    selected = _parity_select(trials, parity)
    parity_rows = run_parity(selected, full, resolved, target_col, run_dir, months, win, z_min_periods=z_min_periods,
                             embargo_days=embargo_days, strict=strict_parity, models=MODEL_CONFIGS,
                             walkforward_fn=walkforward_fn, cpp_available=(backend_used == "cpp"),
                             z_exclude_months=z_excl_months)

    # ------------------------------------------------ canaries and the verdict
    b1 = next((t for t in trials if t.trial_id == "B1"), None)
    canary = b1_engine_canary(full, b1, target_col)
    verdict = ml_vs_rules_verdict(trials, n_active, pbo_models, is_proxy, boot_reps=boot_reps, seed=seed)
    leak_report = full.attrs.get("leak_report", {})
    if CASINO_LOOKAHEAD_COL in full.columns:
        flags = full[CASINO_LOOKAHEAD_COL].astype(str).value_counts().to_dict()
    else:
        flags = {}

    # ------------------------------------------------ log every trial to runs.csv
    window_start_label = window_first or ""
    if log_runs:
        for t in trials:
            if t.status != "ok":
                continue
            m = t.metrics
            ann = m.get("ann_return")
            metrics_for_log = dict(
                n_trades=m.get("n_obs"), sharpe=m.get("sharpe"), max_drawdown=m.get("max_drawdown"),
                calmar=(ann / abs(m["max_drawdown"]) if pd.notna(ann) and pd.notna(m.get("max_drawdown")) and m["max_drawdown"] != 0 else np.nan),
                hit_rate=m.get("hit_rate"), mean_trade_gross=m.get("mean_gross"), mean_trade_net=m.get("mean_net"),
                trade_t_stat=m.get("t_stat"), ann_return=ann,
                ann_vol=(m["sd"] * math.sqrt(PERIODS_PER_YEAR) if pd.notna(m.get("sd")) else np.nan))
            params = _trial_log_params(t, target_col=target_col, tag=tag, variant=variant,
                                       engine_config=(targets.config if targets else ""), n_active=int(m.get("n_obs") or 0),
                                       window_start=window_start_label, embargo_days=embargo_days)
            try:
                runlog.log_run(step=STEP_NAME, sleeve="model" if t.kind == "model" else "baseline",
                               variant=trial_variant_label(t.trial_id, target_col, variant), params=params,
                               sample=f"dev_{variant}", metrics=metrics_for_log,
                               notes=(f"IC(spearman)={m.get('ic'):.4f}" if pd.notna(m.get("ic")) else "")
                                     + (f" {m['flag']}" if m.get("flag") else ""), primary=False)
            except Exception as exc:
                print(f"[step7_train] WARNING: could not log_run({t.trial_id}): {exc}", file=sys.stderr)

    # ------------------------------------------------ tables
    out_tables.mkdir(parents=True, exist_ok=True)
    trials_df, overfit_df, predictions_df = build_output_tables(
        trials, full, win, months, n_active, trial_stats, pbo_models, pbo_s, pbo_rows, pbo_all, perm_reps,
        boot_reps, boot_block, target_col, variant, common_start_month, window_first, window_last)
    trials_path = out_tables / f"model_{tag}_trials.csv"
    predictions_path = out_tables / f"model_{tag}_predictions.csv"
    overfit_path = out_tables / f"model_{tag}_overfit.csv"
    trials_df.to_csv(trials_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    overfit_df.to_csv(overfit_path, index=False)

    # ------------------------------------------------ plots
    equity_path = out_plots / f"model_{tag}_equity.png"
    bars_path = out_plots / f"model_{tag}_sharpe_bars.png"
    by_sharpe = sorted([t for t in trained if pd.notna(t.metrics.get("sharpe"))], key=lambda t: t.metrics["sharpe"], reverse=True)
    by_dsr = sorted([t for t in trained if pd.notna(t.metrics.get("dsr"))], key=lambda t: t.metrics["dsr"], reverse=True)
    if make_plots:
        out_plots.mkdir(parents=True, exist_ok=True)
        try:
            idx = pd.DatetimeIndex(full["decision_dt"])
            curves = {}
            if by_sharpe:
                curves[f"best: {by_sharpe[0].trial_id}"] = pd.Series(by_sharpe[0].pnl.to_numpy(float)[win], index=idx[win])
            for t in trials:
                if t.kind == "baseline" and t.status == "ok":
                    curves[t.trial_id] = pd.Series(t.pnl.to_numpy(float)[win], index=idx[win])
            curves = {k: v for k, v in curves.items() if len(v) >= 2}
            if curves:
                equity_and_drawdown(curves, f"Step 7 model vs baselines ({tag}, common window, active months)", equity_path)
        except Exception as exc:
            print(f"[step7_train] WARNING: equity plot failed: {exc}", file=sys.stderr)
        try:
            _plot_sharpe_bars(trials, bars_path, tag)
        except Exception as exc:
            print(f"[step7_train] WARNING: sharpe-bar plot failed: {exc}", file=sys.stderr)

    # ------------------------------------------------ checkpoint
    checkpoint_path = out_results / f"checkpoint_model_{tag}.md"
    ctx = dict(tag=tag, target_col=target_col, is_proxy=is_proxy, is_engine=is_engine, variant=variant, vinfo=vinfo,
               targets=targets, n_rows=n_rows, n_rows_dev=n_rows_dev, fs_notes=fs_notes, feature_sets=feature_sets,
               trials=trials, purge_failures=purge_failures, leakage=audit, embargo_days=embargo_days,
               trial_stats=trial_stats, pbo_models=pbo_models, pbo_all=pbo_all, pbo_s=pbo_s, pbo_rows=pbo_rows,
               pbo_note=pbo_note, parity_rows=parity_rows, by_sharpe=by_sharpe, by_dsr=by_dsr, leak_report=leak_report,
               common_start_month=common_start_month, window_first=window_first, window_last=window_last,
               n_active=n_active, n_missing_target_in_window=n_missing_target_in_window, resolved=resolved,
               canary=canary, verdict=verdict, cji_flags=flags, backend=backend_used, z_min_periods=z_min_periods,
               boot_reps=boot_reps, boot_block=boot_block, perm_reps=perm_reps, paths=dict(
                   trials=trials_path, predictions=predictions_path, overfit=overfit_path, equity=equity_path, bars=bars_path))
    write_checkpoint(checkpoint_path, ctx)

    return dict(trials=trials, trials_df=trials_df, overfit_df=overfit_df, predictions_df=predictions_df,
                pbo_value=pbo_models, pbo_all=pbo_all, pbo_s=pbo_s, pbo_rows=pbo_rows, n_trials_dsr=trial_stats.n_trials,
                trial_stats=trial_stats, parity_rows=parity_rows, purge_failures=purge_failures,
                feature_sets=feature_sets, fs_notes=fs_notes, checkpoint_path=checkpoint_path,
                trials_path=trials_path, predictions_path=predictions_path, overfit_path=overfit_path,
                leak_report=leak_report, leakage_audit=audit, common_start_idx=common_start,
                common_start_month=common_start_month, window_first=window_first, window_last=window_last,
                n_active=n_active, window_mask=win, variant=variant, variant_info=vinfo, verdict=verdict,
                canary=canary, targets=targets, full=full, months=months, equity_path=equity_path, bars_path=bars_path,
                trial_rows=current_rows)


def build_output_tables(trials, full, win, months, n_active, trial_stats, pbo_models, pbo_s, pbo_rows, pbo_all,
                        perm_reps, boot_reps, boot_block, target_col, variant, common_start_month, window_first,
                        window_last):
    """(trials_df, overfit_df, predictions_df): the three CSVs of a run. The headline columns are the
    COMMON-WINDOW, active-month numbers; `*_own` columns are the trial's own window."""
    trials_rows, overfit_rows, pred_rows = [], [], []
    for t in trials:
        m, mo = t.metrics, t.metrics_own
        trials_rows.append({
            "trial_id": t.trial_id, "kind": t.kind, "model": t.model, "feature_set": t.feature_set,
            "n_features": len(t.feature_cols), "feature_cols": ";".join(t.feature_cols), "status": t.status,
            "n_obs": m.get("n_obs"), "n_flat": m.get("n_flat"), "mean": m.get("mean"), "sharpe": m.get("sharpe"),
            "hit_rate": m.get("hit_rate"), "t_stat": m.get("t_stat"), "ic": m.get("ic"), "n_ic": m.get("n_ic"),
            "max_drawdown": m.get("max_drawdown"), "mean_gross": m.get("mean_gross"), "mean_net": m.get("mean_net"),
            "flag": m.get("flag", ""), "error": t.error,
            "common_start_month": common_start_month, "window_first_month": window_first,
            "window_last_month": window_last, "variant": variant, "target": target_col,
            "n_obs_own": mo.get("n_obs"), "mean_own": mo.get("mean"), "sharpe_own": mo.get("sharpe"),
            "t_stat_own": mo.get("t_stat"), "ic_own": mo.get("ic"),
            "first_active_month": (str(months[t.first_active]) if t.first_active is not None else ""),
            "assumption": t.assumption, "lookahead": t.lookahead,
        })
        overfit_rows.append({
            "trial_id": t.trial_id, "dsr": m.get("dsr"), "dsr_sr0_annual": m.get("dsr_sr0_annual"),
            "sharpe_ci_low90": m.get("sharpe_ci_low90"), "sharpe_ci_high90": m.get("sharpe_ci_high90"),
            "ic_perm_r": m.get("ic_perm_r"), "ic_perm_p": m.get("ic_perm_p"), "perm_reps": perm_reps,
            "boot_reps": boot_reps, "boot_block": boot_block, "n_active": n_active,
            "dsr_n_trials": trial_stats.n_trials, "dsr_n_from_runs_csv": trial_stats.n_from_runs_csv,
            "dsr_n_excluded_other_freq": trial_stats.n_excluded_other_freq,
            "dsr_sharpe_std": float(np.std(trial_stats.sharpes, ddof=1)) if trial_stats.sharpes.size > 1 else 0.0,
            "pbo": pbo_models, "pbo_with_baselines": pbo_all, "pbo_s": pbo_s, "pbo_n_rows": pbo_rows,
            "used_overfit_lib": USED_OVERFIT_LIB,
        })
        if t.status == "ok" and t.pred is not None:
            cost = cost_at_size(t.weight, full)          # pnl = weight * y_gross - |weight| * cost_unit holds in every row
            pnl = t.pnl.to_numpy(float) if t.pnl is not None else np.full(len(full), np.nan)
            pnl_own = t.pnl_own.to_numpy(float) if t.pnl_own is not None else np.full(len(full), np.nan)
            for i in range(len(full)):
                pred_rows.append({
                    "trial_id": t.trial_id, "month": full["decision_dt"].iloc[i].strftime("%Y-%m-%d"),
                    "data_month": str(months[i]), "decision_ts": full["decision_ts"].iloc[i],
                    "target_end": full["target_end"].iloc[i], "y": full["y"].iloc[i], "y_gross": full["y_gross"].iloc[i],
                    "cost_unit": cost[i], "pred": t.pred.iloc[i] if i < len(t.pred) else np.nan,
                    "ic_signal": t.signal.iloc[i] if i < len(t.signal) else np.nan,
                    "z": t.z.iloc[i] if t.z is not None and i < len(t.z) else np.nan,
                    "weight": t.weight.iloc[i] if i < len(t.weight) else np.nan,
                    "in_window": bool(win[i]), "pnl": pnl[i], "pnl_own": pnl_own[i],
                })
    return pd.DataFrame(trials_rows), pd.DataFrame(overfit_rows), pd.DataFrame(pred_rows)


def _plot_sharpe_bars(trials: list, path: Path, tag: str) -> None:
    import matplotlib.pyplot as plt
    rows = [t for t in trials if t.status == "ok"]
    if not rows:
        return
    labels = [t.trial_id for t in rows]
    sharpes = [t.metrics.get("sharpe", np.nan) for t in rows]
    lo = [t.metrics.get("sharpe_ci_low90", np.nan) for t in rows]
    hi = [t.metrics.get("sharpe_ci_high90", np.nan) for t in rows]
    err_lo = [max(0.0, s - l) if pd.notna(s) and pd.notna(l) else 0.0 for s, l in zip(sharpes, lo)]
    err_hi = [max(0.0, h - s) if pd.notna(s) and pd.notna(h) else 0.0 for s, h in zip(sharpes, hi)]
    colors = [CATEGORICAL[1] if t.kind == "baseline" else CATEGORICAL[0] for t in rows]

    fig, ax = plt.subplots(figsize=(max(7, 0.5 * len(rows)), 5))
    x = np.arange(len(rows))
    ax.bar(x, [0 if not pd.notna(s) else s for s in sharpes], color=colors, zorder=3)
    ax.errorbar(x, [0 if not pd.notna(s) else s for s in sharpes], yerr=[err_lo, err_hi], fmt="none",
                ecolor="#52514e", elinewidth=1, capsize=3, zorder=4)
    ax.axhline(0.0, color="#c3c2b7", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Annualized Sharpe (monthly series x sqrt(12), active months)")
    ax.set_title(f"Step 7 trials: Sharpe +- 90% block-bootstrap CI, common window ({tag})")
    _style_axes(ax)
    fig.tight_layout()
    _save(fig, path)


# ======================================================================================
# 11. Checkpoint (plain English)
# ======================================================================================
def _f(x, nd: int = 3, na: str = "n/a") -> str:
    return na if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x) else f"{float(x):.{nd}f}"


def write_checkpoint(path: Path, ctx: dict) -> None:
    """results/checkpoint_model_<tag>.md. First line = the verdict on ML vs the simple rules."""
    trials = ctx["trials"]
    verdict = ctx["verdict"]
    n_active = ctx["n_active"]
    ts = ctx["trial_stats"]
    paths = ctx["paths"]
    lines = [verdict["text"] + "\n"]
    lines.append(f"\n# Step 7 trained model -- checkpoint (tag={ctx['tag']}, sample variant: {ctx['variant']})\n")
    lines.append("\n_Model v1 on the REAL engine targets (Sleeve-A unit-weight return per signal month, from the Step 2/3 engine "
                 "run), development sample only (D20: window ends <= 2024-12-31). Primary sample = the D48 policy-based "
                 "RESTRICTED mask; A1, A2, R3 and D21 are side-by-side variants. The 2025+ holdout is NOT touched here (D44)._\n")
    tkey = ctx["target_col"]
    if ctx["is_engine"]:
        t_desc = ("NET unit-weight Sleeve-A return (long MGM/WYNN, short hedge, per $1, after the engine's round-trip "
                  "costs)" if tkey == ENGINE_NET else "GROSS unit-weight Sleeve-A return (no costs)")
        tg = ctx["targets"]
        lines.append(f"\nTarget `{tkey}`: {t_desc}, from the engine trade table of config `{tg.config}` "
                     f"(sources: {tg.sources}). Months without an executed Sleeve-A trade have no target (missing, "
                     f"not zero). P&L of a position m = m x y_gross - |m| x cost per unit (costs never turn into gains "
                     f"for shorts; the market-impact part of the cost per unit grows with the square root of |m|, measured "
                     f"against Sleeve A's own weight that month).\n")
        for n in tg.notes:
            lines.append(f"- target note: {n}\n")
    else:
        lines.append(f"\nTarget column `{tkey}` of the features file (a PROXY: no costs, close-to-close, not the "
                     "engine's Sleeve-A trade).\n")
    lines.append(f"Rows: **{ctx['n_rows']}** in the sample after the `{ctx['variant']}` filter "
                 f"({ctx['n_rows_dev']} development rows before it; months without an engine trade have no target). Backend: {ctx['backend']}. "
                 f"Walk-forward: min {MIN_TRAIN} training months, purge + {ctx['embargo_days']}-day embargo, "
                 f"position = clip(expanding z of predictions, +-{WEIGHT_CAP:g}, needs {ctx['z_min_periods']} earlier predictions), "
                 "and 0 in a month whose linear model kept no feature.\n")
    vinfo = ctx["vinfo"]
    if vinfo.get("variant") != "primary":
        lines.append(f"\n**Variant `{vinfo['variant']}`**: {vinfo['n_before'] - vinfo['n_after']} row(s) dropped "
                     f"({', '.join(vinfo['dropped_months'][:12]) or 'none'}{' ...' if len(vinfo['dropped_months']) > 12 else ''}); "
                     + "; ".join(vinfo["notes"]) + ".\n")
        if vinfo.get("recomputed_columns"):
            lines.append(f"Rebuilt z-score columns: {vinfo['recomputed_columns']}.\n")
    else:
        lines.append("\nSample: " + "; ".join(vinfo["notes"]) + ".\n")

    # ---- what this can and cannot show
    lines.append("\n## What this run can and cannot show\n")
    mds = min_detectable_sharpe(n_active)
    lines.append(f"- **Active months in the common window: {n_active}** ({ctx['window_first']} .. {ctx['window_last']}; "
                 f"window starts at signal month {ctx['common_start_month']}, the latest first-active month of any "
                 f"trial, baselines included; {ctx['n_missing_target_in_window']} window month(s) had no target and are "
                 f"missing, not zero).\n")
    lines.append(f"- With {n_active} monthly observations a two-sided 5% test catches a true annualised Sharpe with 80% "
                 f"power only if it is about **{_f(mds, 1)}** or more (rule of thumb (z_0.975 + z_0.8)/sqrt(years), "
                 "Lo 2002; results/conf_c5_power.md (C5) gives about 1.0 for Sleeve A's 66 trades; a model sample this short is far weaker). A "
                 "Sharpe below that cannot be told apart from noise, and one above it in a zoo of this size is partly "
                 "selection luck -- hence the deflated Sharpe ratio and PBO below. C5 power limit: any Sharpe under that figure is "
                 "statistically indistinguishable from zero here, so 'not shown' does not mean 'no edge'.\n")
    if n_active < MIN_ACTIVE_MONTHS:
        lines.append(f"- **NON-RESULT**: fewer than {MIN_ACTIVE_MONTHS} active months. Every Sharpe, DSR, PBO and p-value "
                     "below is printed for completeness only.\n")

    # ---- leakage / integrity checks
    lines.append("\n## Integrity checks\n")
    if ctx["purge_failures"]:
        lines.append(f"- **PURGE CHECK FAILED** for {len(ctx['purge_failures'])} trial(s): {ctx['purge_failures']} -- a "
                     "trial's n_train disagreed with the independently recomputed rule; do not trust its numbers.\n")
    else:
        lines.append(f"- Purge + embargo: every trial's `n_train` equals an independent recount of training rows "
                     f"with day(target_end) + {ctx['embargo_days']} < day(decision_ts) (verify_purge).\n")
    lines.append(f"- Nearest training target to a decision, from the trainers' own row counts: it ended "
                 f"{ctx['leakage']['min_slack_days']} day(s) before ({ctx['leakage']['n_predictions']} rows with a prediction; "
                 f"{ctx['leakage']['n_violations']} where a target had not ended before the decision).\n")
    if ctx["leak_report"]:
        for feat, n_bad in ctx["leak_report"].items():
            lines.append(f"- **WARNING: LOOK-AHEAD** -- feature `{feat}` was not public before the decision day on {n_bad} row(s). "
                         "Reported, not blanked, so a suspicious IC stays visible.\n")
    else:
        lines.append("- Public-time check: every feature's `__public` date is before its row's decision day.\n")
    res = ctx["resolved"]
    al = res.get("engine_alignment") or {}
    if al.get("n_trades"):
        lines.append(f"- Engine alignment: {al['n_trades']} Sleeve-A trades matched to rows; "
                     f"{al['n_entry_before_decision']} entered BEFORE the features' decision day (must be 0); "
                     f"{al['n_exit_later']} exited later than the features' target_end (max {al['max_exit_later_days']} "
                     "day(s); the purge uses the later day).\n")
    cn = ctx["canary"]
    if cn:
        lines.append(f"- B1 vs Sleeve A (engine): {cn['n_compared']} traded months compared; largest weight gap "
                     f"{_f(cn['weight_max_abs_diff'], 12)} ({cn['n_weight_mismatch']} mismatching); largest P&L gap vs "
                     f"|weight| x the engine's own return {_f(cn['pnl_max_abs_diff'], 12)}.\n")
    lines.append(f"- Development boundary (D20): rows after {DEV_END} dropped unseen: {res.get('n_rows_after_dev_end_dropped', 0)}.\n")
    if res.get("casino_merge_note"):
        lines.append(f"- F4 source: {res['casino_merge_note']}.\n")

    # ---- features
    lines.append("\n## Feature sets actually used\n")
    for name in FEATURE_SET_ORDER:
        cols = ctx["feature_sets"].get(name, [])
        lines.append(f"- **{name}** ({len(cols)} features): {', '.join(cols) if cols else '(none)'} -- {ctx['fs_notes'].get(name, '')}\n")
    if ctx["cji_flags"]:
        lines.append(f"- Casino-index look-ahead flags over the sample rows: {ctx['cji_flags']} "
                     "(lookahead_* = the learned propensities were fitted on later sample weeks).\n")

    # ---- v1 labels and disclosures
    lines.append("\n## Labels and disclosures (model v1)\n")
    lines.append("- **Live-ADS-B assumption (FX-M3).** F1, F2, F3, F4, F4a, F5 and the baseline B2 use month t's FAA TFMSC counts "
                 "(long-range share, long-range excess), which FAA publishes about a month late; they assume live ADS-B tracking "
                 "reproduces the eventual count (Sleeve B version (i)). Their conservative twins **F1c-F4c and B2c** use month t-1's "
                 "TFMSC z-scores (and last month's casino-index z) and need no such assumption. The twins are separate trials and "
                 "count toward the Deflated Sharpe Ratio. Only the primary sample runs the twins.\n")
    lines.append("- **Look-ahead flag (FX-M1).** F4 and F4c contain the LEARNED casino-jet-index column, whose type propensities "
                 "were fitted on 2019-2024 ADS-B sample weeks and so look ahead for earlier months (column `lookahead` in the trials "
                 "table; the category `vegas_jets_lookahead` in the feature catalog). Treat F4 as an optimistic upper bound. "
                 "**F4a** = F3 + the a-priori index only is the clean version; **F5** (A2) is built on the a-priori index, never the "
                 "learned weights.\n")
    lines.append("- **Feature selection was not blind (LA-ml_training-2/-7).** F0/F1 were taken from HANDOFF's full-sample "
                 "'findings so far' correlations and the F5 regime features after the correlation sweep had screened the same development months, so their in-sample Sharpe is "
                 "optimistic; the walk-forward protects the model fit, not that choice. Disclosed, not corrected.\n")
    lines.append("- **Timing.** Features are read at the decision day with the strict D3 rule (a release dated D is usable from "
                 "17:00 ET on D); each aviation column carries the LATEST public date over its source legs (FX-D1, "
                 "`src.lib.factors.public_date_for`); the B control of Sleeve B enters at its own public date (D47). R3 is read at the "
                 "ENTRY date from regime_daily.csv by the engine config `A_regime_r3` (FX-E3), not keyed by signal month.\n")
    lines.append("- **Gross vs net fills.** The gross and net targets both come from the Step-3 engine table (1-minute fills where "
                 "minute bars exist), so they differ by costs only; Step 2's zero-cost table uses daily-open fills and is not mixed in.\n")
    lines.append("- **Samples.** A1 drops the HANDOFF window 2020-03-01..2022-06-30 (hindsight end date; its training rows are dropped); "
                 "D21 also drops the COVID-base months (hindsight); R3 uses the closure-or-TSA detector in real time; **A2 trains F5 on "
                 "ALL development months including COVID** (no mask; the z histories include them, the trainer mean-imputes a regime "
                 "series before it starts). A month without an engine trade has no target: it is neither trained on nor scored.\n")
    lines.append("- **C++ trainer.** The C++ logit Hessian fix (matching the Python reference's product order exactly) was ABANDONED; "
                 "Python/C++ parity is checked for the final selections only, at the ML_SPEC tolerances, and any logit mismatch is "
                 "printed below instead of being hidden.\n")

    # ---- parity
    lines.append("\n## Python / C++ parity (final selections)\n")
    if ctx["parity_rows"]:
        for row in ctx["parity_rows"]:
            lines.append(f"- `{row['trial_id']}`: **{row['status']}** (max |pred diff| {_f(row['max_abs_diff'], 3)}, "
                         f"max |weight diff| {_f(row['weight_max_abs_diff'], 3)}, window Sharpe C++ {_f(row['sharpe_cpp'])} "
                         f"vs Python {_f(row['sharpe_py'])}) {row['note']}\n")
    else:
        lines.append("No parity re-run (none requested or no trained trial).\n")

    # ---- results table
    lines.append("\n## Results (ranked by annualised Sharpe; common window, active months only)\n")
    ok = [t for t in trials if t.status == "ok"]
    ranked = sorted(ok, key=lambda t: (t.metrics.get("sharpe") if pd.notna(t.metrics.get("sharpe")) else -np.inf), reverse=True)
    lines.append("| trial | kind | n | mean | ann. Sharpe | 90% CI | hit rate | t-stat | IC | IC perm p | DSR | max DD | note |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for t in ranked:
        m = t.metrics
        note = m.get("flag", "")
        if t.lookahead:
            note = (note + " LOOK-AHEAD (learned casino-index propensities)").strip()
        if t.assumption == "live_adsb_assumption":
            note = (note + " live-ADS-B assumption").strip()
        elif t.assumption == "conservative":
            note = (note + " conservative twin").strip()
        lines.append(f"| {t.trial_id} | {t.kind} | {m.get('n_obs')} | {_f(m.get('mean'), 4)} | {_f(m.get('sharpe'))} | "
                     f"[{_f(m.get('sharpe_ci_low90'), 2)}, {_f(m.get('sharpe_ci_high90'), 2)}] | {_f(m.get('hit_rate'), 2)} | "
                     f"{_f(m.get('t_stat'), 2)} | {_f(m.get('ic'))} | {_f(m.get('ic_perm_p'), 4)} | {_f(m.get('dsr'))} | "
                     f"{_f(m.get('max_drawdown'))} | {note} |\n")
    own = [t for t in ok if t.kind == "baseline"]
    if own:
        lines.append("\nSecondary: each baseline over its OWN active window (B1 = Sleeve A's rule on all the months it trades):\n\n")
        lines.append("| trial | own n | own mean | own ann. Sharpe | own t-stat | own IC |\n|---|---|---|---|---|---|\n")
        for t in own:
            mo = t.metrics_own
            lines.append(f"| {t.trial_id} | {mo.get('n_obs')} | {_f(mo.get('mean'), 4)} | {_f(mo.get('sharpe'))} | "
                         f"{_f(mo.get('t_stat'), 2)} | {_f(mo.get('ic'))} |\n")
    failed = [t for t in trials if t.status not in ("ok", "skipped_duplicate")]
    if failed:
        lines.append(f"\n{len(failed)} trial(s) failed or never became active: {[(t.trial_id, t.status) for t in failed]} "
                     f"(see the `error` column of {paths['trials'].name}).\n")
    skipped = [t for t in trials if t.status == "skipped_duplicate"]
    if skipped:
        lines.append(f"\n{len(skipped)} pre-registered trial(s) were SKIPPED because their feature set duplicates an "
                     f"earlier one (e.g. F4 == F3 without a casino index): {[t.trial_id for t in skipped]} -- not run, "
                     "not counted toward DSR/PBO.\n")

    # ---- overfitting controls
    lines.append("\n## Overfitting controls\n")
    lines.append(f"- **Deflated Sharpe Ratio**: N = {ts.n_trials} distinct MONTHLY trials (all logged in "
                 f"results/runs.csv: the v0 proxy-target trials plus every v1 trial of every sample variant, development rows "
                 f"only; identity = trial x target x sample variant). {ts.n_excluded_other_freq} scored trial(s) of another frequency (the daily-return "
                 f"sleeves of Steps 2-4 etc.) are NOT counted. Std of the trials' annualised Sharpes = "
                 f"{_f(float(np.std(ts.sharpes, ddof=1)) if ts.sharpes.size > 1 else 0.0, 4)}. Every Sharpe is monthly x "
                 f"sqrt(12); `src.lib.overfit.deflated_sharpe_ratio(..., periods_per_year=12)` de-annualises the trial and all "
                 f"N Sharpes with that one divisor and uses n_obs = the active window months. The variance of the N Sharpes is "
                 "capped at 1/(n_obs - 1), what luck alone gives: the zoo mixes good and bad models, and their real differences "
                 "must not raise the bar. DSR is the probability that "
                 "the trial's true Sharpe exceeds what the best of N skill-less trials would show by luck; well under 0.95 "
                 "means do not trust the Sharpe.\n")
    pbo_txt = (f"**{_f(ctx['pbo_models'])}** (S={ctx['pbo_s']}, {ctx['pbo_rows']} active window months x "
               f"{sum(1 for t in trials if t.kind == 'model' and t.status == 'ok')} trained trials)"
               if pd.notna(ctx["pbo_models"]) else f"not computable ({ctx['pbo_note'] or 'see log'})")
    lines.append(f"- **PBO (CSCV)**: {pbo_txt}; with the two baselines added as candidate strategies: {_f(ctx['pbo_all'])}. "
                 "PBO is the fraction of in-sample/out-of-sample splits in which the best in-sample trial ranks BELOW MEDIAN "
                 "out-of-sample. With so few months the number of splits is tiny and PBO is coarse. A PBO that cannot be computed "
                 "counts as not passed.\n")
    if pd.notna(verdict.get("sharpe_gap")):
        lines.append(f"- **Paired test, best model against best rule**: Sharpe({verdict['best_model']}) - Sharpe({verdict['best_rule']}) = "
                     f"{verdict['sharpe_gap']:+.2f}, lower 95% bound {verdict['sharpe_gap_low95']:+.2f}, one-sided p "
                     f"{_f(verdict['sharpe_gap_p'], 3)} (both on the same months, blocks of {PAIRED_BLOCK} months, {ctx['boot_reps']} reps, "
                     f"corrected for picking the best of {verdict['n_models']} models). DSR and the IC test only compare a model "
                     "with zero; this one compares it with the simple rule, and a YES needs a bound above 0.\n")
    lines.append(f"- **Block-bootstrap 90% Sharpe interval** (block {ctx['boot_block']} months, {ctx['boot_reps']} reps) and a "
                 f"**{ctx['perm_reps']}-rep permutation p-value of the IC** (one-sided, +1 corrected) are computed on the SAME "
                 f"common-window months as everything else (table above / {paths['overfit'].name}). A model's IC uses its prediction "
                 "MINUS the mean of that row's training targets (column `ic_signal`): every prediction contains this mean, it drifts "
                 "against the months still to come, and it would give even a model without skill a negative IC. The interval is too "
                 "narrow for so few months: in simulations with 25 to 60 months it held the true Sharpe in about 75-85% of cases, "
                 "not 90%. The verdict does not use it.\n")
    lines.append(f"- Honest caveat (notes/ANALYSIS_PLAN.md Step 7): {n_active} active months is a SMALL sample for about {sum(1 for t in trials if t.kind == 'model' and t.status == 'ok')} models. "
                 "Sleeve A (HANDOFF.md) remains the pre-registered primary spec, not this model.\n")

    # ---- assumptions
    lines.append("\n## Assumptions made\n")
    alias_notes = res.get("alias_notes") or []
    lines.append("- \"z(...)\" in the feature-set spec is the walk-forward trainer's own per-fold, past-only standardisation "
                 "(notes/ML_SPEC.md section 2), not a separate step here. Inner-CV lambda selection purges overlapping "
                 "targets but has no embargo (ML_SPEC section 3).\n")
    if any("already-lagged real column" in n for n in alias_notes):
        lines.append("- Gaming features come from the real file's `gaming_<x>_lag` columns (already lagged one month upstream); "
                     "add_t1_lags() does not shift them again.\n")
    if res.get("aviation_already_z"):
        lines.append("- B1/B2's aviation z-scores are the real file's own `avi_<x>_z` columns, used AS-IS (not re-z-scored).\n")
    lines.append("- B2's three aviation z-scores are averaged then clipped to +-2 (this file's own choice).\n")
    lines.append("- The regime state is a sample mask in every variant; it enters as model FEATURES only in F5 (variant A2).\n")
    lines.append(f"\n## Files\n- `{paths['trials']}`\n- `{paths['predictions']}`\n- `{paths['overfit']}`\n- `{paths['equity']}`\n- `{paths['bars']}`\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


# ======================================================================================
# 13. Variants side by side + the FROZEN selections for the one-time holdout (D44)
# ======================================================================================
FROZEN_JSON = RESULTS / "frozen_model_v1.json"


def _pick(trials: list, key: str):
    scored = [t for t in trials if t.kind == "model" and t.status == "ok" and pd.notna(t.metrics.get(key))]
    return max(scored, key=lambda t: t.metrics[key]) if scored else None


def _trial_record(t: "TrialResult", role: str, variant: str, months: pd.Index) -> dict:
    m = t.metrics
    rec = dict(role=role, variant=variant, trial_id=t.trial_id, kind=t.kind, model=t.model, feature_set=t.feature_set,
               feature_cols=list(t.feature_cols), assumption=t.assumption, lookahead=t.lookahead,
               first_active_month=(str(months[t.first_active]) if t.first_active is not None else ""),
               window_n_obs=m.get("n_obs"), window_sharpe=_json_safe(m.get("sharpe")), window_dsr=_json_safe(m.get("dsr")),
               window_ic=_json_safe(m.get("ic")), ic_perm_p=_json_safe(m.get("ic_perm_p")))
    if t.kind == "model":
        rec["model_config"] = {**MODEL_CONFIGS[t.model], "min_train": MIN_TRAIN, "embargo_days": EMBARGO_DAYS}
        rec["position_rule"] = (f"weight = clip(expanding past-only z of the prediction, +-{WEIGHT_CAP:g}), needs {Z_MIN_PERIODS} earlier "
                                "predictions; 0 when every coefficient of a linear model is 0")
    else:
        rec["position_rule"] = "B1 = clip(z(excess_natl)); B2 = clip(mean of the 3 aviation z); B2c = B2 with month t-1 TFMSC z-scores"
    return rec


def build_frozen_selection(results: dict, summary: dict, *, features_csv, tag: str = "v1") -> dict:
    """The final selections frozen BEFORE the holdout (D44): per sample variant the best model by Sharpe, DSR and IC on the
    common development window (the same three picks the parity check uses), the untrained rules, and the exact recipe to
    retrain through DEV_END and score 2025+ once. Pure bookkeeping -- no number here is chosen by looking at 2025+."""
    import hashlib
    feat_path = Path(features_csv)
    sha = hashlib.sha256(feat_path.read_bytes()).hexdigest() if feat_path.exists() else ""
    selections = []
    for v, res in results.items():
        months = res["months"]
        seen = set()
        for role, key in (("best_sharpe", "sharpe"), ("best_dsr", "dsr"), ("best_ic", "ic")):
            t = _pick(res["trials"], key)
            if t is not None and (v, t.trial_id) not in seen:
                seen.add((v, t.trial_id))
                selections.append(_trial_record(t, role, v, months))
        for t in res["trials"]:
            if t.kind == "baseline" and t.status == "ok":
                selections.append(_trial_record(t, "rule", v, months))
    prim = results.get("primary")
    code = prim["verdict"]["code"] if prim else "NO_RESULT"
    return dict(
        schema="frozen_model_v1", tag=tag, dev_end=str(DEV_END), target="engine_net", engine_config_by_variant=VARIANT_ENGINE_CONFIG,
        z_regime_by_variant=VARIANT_Z_REGIME, headline_variant="primary",
        ml_beats_rules_primary=code, verdict_text=(prim["verdict"]["text"] if prim else ""),
        deployed_strategy=("Sleeve A (rule B1) stays the pre-registered primary spec; a model is deployed only if its verdict is YES"
                           if code != "YES" else "the primary best model passes the screens; Sleeve A remains the pre-registered primary"),
        features_csv=str(feat_path), features_csv_sha256=sha,
        walk_forward=dict(min_train=MIN_TRAIN, embargo_days=EMBARGO_DAYS, purge="training target_end + embargo < decision day",
                          z_min_periods=Z_MIN_PERIODS, weight_cap=WEIGHT_CAP, periods_per_year=PERIODS_PER_YEAR,
                          backend="C++ trainer where built, Python reference otherwise (final selections checked in both)"),
        dsr=dict(n_trials=(prim["n_trials_dsr"] if prim else None), pbo_models=(_json_safe(prim["pbo_value"]) if prim else None)),
        holdout_protocol=("Run ONCE after all training (D44): retrain each selected model on every development row (target_end <= "
                          f"{DEV_END}) with the recipe above, predict the 2025+ rows walk-forward (purge + embargo apply), apply the "
                          "position rule with the development prediction history as the z warm-up, report in-sample (2016-2024) and "
                          "out-of-sample side by side net of costs, change nothing afterwards."),
        variant_summary={v: {k: _json_safe(x) if not isinstance(x, (dict, list)) else x for k, x in row.items()}
                         for v, row in summary.items()},
        selections=selections,
        cpp_note="The C++ logit Hessian-order fix was abandoned; parity is checked for the final selections only (see the checkpoint).",
    )


def write_frozen_selection(results: dict, summary: dict, features_csv, path=None, tag: str = "v1") -> Path:
    path = Path(path) if path is not None else FROZEN_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build_frozen_selection(results, summary, features_csv=features_csv, tag=tag), indent=2, default=_json_safe)
    path.write_text(text.replace(": NaN", ": null"), encoding="utf-8")        # strict JSON: a missing number is null
    return path


def append_variants_section(checkpoint_path: Path, summary: dict, results: dict) -> None:
    """Adds the side-by-side variants table to the primary checkpoint (first line untouched)."""
    lines = ["\n\n## Sample variants side by side (all on their own common window, active months only)\n\n",
             "| variant | what it is | status | rows | active months | window | best model (Sharpe, DSR) | best rule (Sharpe) | PBO | verdict |\n",
             "|---|---|---|---|---|---|---|---|---|---|\n"]
    for v, row in summary.items():
        if row.get("status") != "ok":
            lines.append(f"| {v} | {VARIANT_LABEL.get(v, v)} | {row.get('status')} | | | | | | | {row.get('note', '')} |\n")
            continue
        lines.append(f"| {v} | {VARIANT_LABEL[v]} | ok | {row['n_rows']} | {row['n_active']} | from {row['window_first']} | "
                     f"{row['best_model']} ({_f(row['best_model_sharpe'], 2)}, {_f(row['best_model_dsr'], 2)}) | "
                     f"{row['best_rule']} ({_f(row['best_rule_sharpe'], 2)}) | {_f(row['pbo'], 2)} | {row['verdict']} |\n")
    lines.append("\nEach variant has its own checkpoint (`checkpoint_model_v1_<variant>.md`) and tables (`model_v1_<variant>_*.csv`). "
                 "The Sharpe ratios of different variants are on different windows and different months, so they are not "
                 "comparable with each other; compare a variant's best model with ITS OWN best rule. All variants count toward "
                 "the same Deflated Sharpe Ratio trial universe.\n")
    text = checkpoint_path.read_text(encoding="utf-8")
    marker = "\n\n## Sample variants side by side"
    if marker in text:
        text = text[:text.index(marker)]
    checkpoint_path.write_text(text.rstrip("\n") + "".join(lines), encoding="utf-8")


# ======================================================================================
# 12. Readiness check and CLI
# ======================================================================================
def readiness_report(*, features_csv=None, feature_catalog=None, tables_dir=None, engine_config=None,
                     model_data_csv=None, regime_csv=None, casino_index_csv=None, gross_csv=None, net_csv=None) -> dict:
    """What a real run needs and whether it exists RIGHT NOW. Reads nothing but file existence and the
    trade-table headers; writes nothing."""
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES
    cfg = engine_config or DEFAULT_ENGINE_CONFIG
    found = find_trade_tables(cfg, tables_dir)
    rep = {
        "features_csv": Path(features_csv or DEFAULT_FEATURES_CSV).exists(),
        "feature_catalog": Path(feature_catalog or DEFAULT_FEATURE_CATALOG_CSV).exists(),
        "gross_trade_table": (Path(gross_csv).exists() if gross_csv else found["gross"] is not None),
        "net_trade_table": (Path(net_csv).exists() if net_csv else found["net"] is not None),
        "casino_index_csv": Path(casino_index_csv or DEFAULT_CASINO_INDEX_CSV).exists(),
        "model_data_csv": Path(model_data_csv or DEFAULT_MODEL_DATA_CSV).exists(),
        "cpp_trainer": find_cpp_binary() is not None,
        "runs_csv": Path(runlog.RUNS_CSV).exists(),
    }
    ok, why = variant_status("skip_regime_rt", model_data_csv=model_data_csv, regime_csv=regime_csv)
    rep["regime_monthly_csv"] = ok
    rep["regime_note"] = why
    rep["net_possible_from_files"] = bool(rep["net_trade_table"])
    if rep["gross_trade_table"] and not rep["net_trade_table"]:
        try:
            rep["net_possible_from_files"] = _carries_costs(read_trade_table(found["gross"]))
        except Exception:
            rep["net_possible_from_files"] = False
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.step7_train",
                                description="Step 7 trained model v1 (see the module docstring for the full story).")
    p.add_argument("--target", default=ENGINE_NET,
                   help="engine_net (default) | engine_gross | a column of the features file, e.g. target_proxy (PRELIMINARY)")
    p.add_argument("--tag", default="v1", help="output tag -> results/tables/model_<tag>_*.csv etc.")
    p.add_argument("--variant", default="primary",
                   help="primary | skip_covid_base | skip_covid_window_trades | skip_regime_rt | all")
    p.add_argument("--features-csv", default=str(DEFAULT_FEATURES_CSV))
    p.add_argument("--feature-catalog", default=str(DEFAULT_FEATURE_CATALOG_CSV))
    p.add_argument("--engine-config", default=None, help="Step 2 config name of the trade table (default: A, or A_<variant>)")
    p.add_argument("--tables-dir", default=None, help="where trades_<config>.csv live (default results/tables)")
    p.add_argument("--gross-csv", default=None)
    p.add_argument("--net-csv", default=None)
    p.add_argument("--net-from-step3", action="store_true",
                   help="build the NET trade table in-process with Step 3's cost model (re-runs the engine for one config)")
    p.add_argument("--model-data", default=None)
    p.add_argument("--regime-csv", default=None)
    p.add_argument("--casino-index", default=None, help="casino-jet-index file for F4 (default: the real file when the default features file is used)")
    p.add_argument("--no-casino-index", action="store_true")
    p.add_argument("--boot-reps", type=int, default=2000)
    p.add_argument("--boot-block", type=int, default=6)
    p.add_argument("--perm-reps", type=int, default=10000)
    p.add_argument("--pbo-s", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS)
    p.add_argument("--backend", default="auto", choices=["auto", "cpp", "python"])
    p.add_argument("--threads", type=int, default=None, help="C++ trainer threads (default 0 = all cores)")
    p.add_argument("--parity", default="selected", choices=["selected", "best", "all", "none"],
                   help="which trials to re-run through the other backend: selected = best by Sharpe, DSR and IC")
    p.add_argument("--strict-parity", action="store_true", help="raise instead of warn on a cpp/python parity mismatch or a missing backend")
    p.add_argument("--models", default=None, help="comma list subset of ridge,enet,logit,gbm (quick tests only)")
    p.add_argument("--runs-csv", default=None, help="override src.lib.runlog.RUNS_CSV (dry runs must not touch the shared file)")
    p.add_argument("--no-log", action="store_true", help="do not append rows to runs.csv")
    p.add_argument("--no-plots", action="store_true", help="skip the two PNG plots")
    p.add_argument("--out-root", default=None, help="write tables/plots/checkpoint under DIR/{tables,plots,results} instead of results/")
    p.add_argument("--freeze", action="store_true",
                   help="after the run(s), write results/frozen_model_v1.json (the final selections for the holdout) and add the "
                        "variants table to the primary checkpoint; refused once results/frozen_spec.json holds that file's hash")
    p.add_argument("--check", action="store_true", help="print which inputs exist and exit (writes nothing)")
    return p


def _summary_row(variant: str, status: str, result: Optional[dict] = None, note: str = "") -> dict:
    row = {"variant": variant, "status": status, "note": note}
    if result:
        trials = result["trials"]
        models = [t for t in trials if t.kind == "model" and t.status == "ok" and pd.notna(t.metrics.get("sharpe"))]
        rules = [t for t in trials if t.kind == "baseline" and t.status == "ok" and pd.notna(t.metrics.get("sharpe"))]
        bm = max(models, key=lambda t: t.metrics["sharpe"]) if models else None
        br = max(rules, key=lambda t: t.metrics["sharpe"]) if rules else None
        row.update(n_rows=len(result["full"]), n_active=result["n_active"], window_first=result["window_first"],
                   best_model=bm.trial_id if bm else "", best_model_sharpe=bm.metrics["sharpe"] if bm else np.nan,
                   best_model_dsr=bm.metrics.get("dsr") if bm else np.nan,
                   best_rule=br.trial_id if br else "", best_rule_sharpe=br.metrics["sharpe"] if br else np.nan,
                   pbo=result["pbo_value"], verdict=result["verdict"]["code"])
    return row


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.runs_csv:
        runlog.RUNS_CSV = Path(args.runs_csv)       # also read back by monthly_trial_stats()
    features_csv = Path(args.features_csv)
    default_features = features_csv.resolve() == DEFAULT_FEATURES_CSV.resolve()
    casino = None
    if not args.no_casino_index:
        casino = args.casino_index or (str(DEFAULT_CASINO_INDEX_CSV) if default_features else None)
    if args.check:
        rep = readiness_report(features_csv=features_csv, feature_catalog=args.feature_catalog, tables_dir=args.tables_dir,
                               engine_config=args.engine_config, model_data_csv=args.model_data, regime_csv=args.regime_csv,
                               casino_index_csv=casino, gross_csv=args.gross_csv, net_csv=args.net_csv)
        for k, v in rep.items():
            print(f"{k:24s} {v}")
        return 0
    if not features_csv.exists():
        raise SystemExit(f"step7_train: features file not found: {features_csv}\n"
                         "(data/ml/features_monthly.csv is built by src/step7_features.py; pass --features-csv for another file)")
    if args.freeze and (RESULTS / "frozen_spec.json").exists() and Path(args.out_root or RESULTS).resolve() == RESULTS.resolve():
        raise SystemExit("step7_train: results/frozen_spec.json (the frozen holdout spec) holds the hash of results/frozen_model_v1.json, "
                         "so --freeze must not replace that file any more; write the new selections elsewhere with --out-root DIR")
    if args.threads is not None:
        COMMON_CPP_CONFIG["n_threads"] = args.threads
    if args.out_root:
        root = Path(args.out_root)
        out = dict(out_tables=root / "tables", out_plots=root / "plots", out_results=root)
    else:
        out = dict(out_tables=TABLES, out_plots=PLOTS, out_results=RESULTS)
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]

    def _run(v: str, extra_rows, log: bool) -> dict:
        tag = args.tag if v == "primary" else f"{args.tag}_{v}"
        return run_step7(features_csv, Path(args.feature_catalog), args.target, tag,
                         boot_reps=args.boot_reps, boot_block=args.boot_block, perm_reps=args.perm_reps,
                         pbo_s_preferred=args.pbo_s, seed=args.seed, strict_parity=args.strict_parity,
                         variant=v, engine_config=args.engine_config, tables_dir=args.tables_dir,
                         gross_csv=args.gross_csv, net_csv=args.net_csv, net_from_step3=args.net_from_step3,
                         model_data_csv=args.model_data, regime_csv=args.regime_csv, casino_index_csv=casino,
                         embargo_days=args.embargo_days, backend=args.backend, parity=args.parity, models=models,
                         log_runs=log, extra_trial_rows=extra_rows, make_plots=not args.no_plots, **out)

    summary: dict = {}
    results: dict = {}
    exit_code = 0
    for v in variants:                                   # pass 1: run (and log) every variant
        try:
            results[v] = _run(v, None, not args.no_log)
            summary[v] = _summary_row(v, "ok", results[v])
        except (VariantUnavailable, TargetUnavailable) as exc:
            print(f"[step7_train] {v}: SKIPPED -- {exc}", file=sys.stderr)
            summary[v] = _summary_row(v, "unavailable", note=str(exc))
            exit_code = exit_code or 3
    if len(results) > 1:
        # pass 2: the DSR trial universe depends on how many trials are logged so far, i.e. on the order
        # the variants ran in. Re-run each variant (nothing logged twice) with ALL variants' trials counted,
        # so every variant's DSR sees the same N.
        all_rows = [row for res in results.values() for row in res["trial_rows"]]
        for v in list(results):
            results[v] = _run(v, all_rows, False)
            summary[v] = _summary_row(v, "ok", results[v])
    for v, res in results.items():
        print(f"[step7_train] {v}: {res['verdict']['text']}", file=sys.stderr)
        print(f"[step7_train] {v}: checkpoint -> {res['checkpoint_path']}", file=sys.stderr)
    if len(variants) > 1 and summary:
        path = out["out_tables"] / f"model_{args.tag}_variants.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(list(summary.values())).to_csv(path, index=False)
        print(f"[step7_train] variant summary -> {path}", file=sys.stderr)
    if args.freeze and results:
        if "primary" in results:
            append_variants_section(results["primary"]["checkpoint_path"], summary, results)
        fpath = out["out_results"] / "frozen_model_v1.json" if args.out_root else FROZEN_JSON
        write_frozen_selection(results, summary, features_csv, path=fpath, tag=args.tag)
        print(f"[step7_train] FROZEN selections -> {fpath}", file=sys.stderr)
    if exit_code and (len(variants) == 1 or "primary" not in results):       # without the headline sample the run did not succeed
        return exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())
