"""
src/step0l_casino_plane_model.py  --  casino-plane classifier and casino_jet_index (Sleeve-D candidate, a VARIANT, never the primary spec)

PLAIN-LANGUAGE SUMMARY
  We have two small samples of REAL private-plane visits to Las Vegas (11 sample weeks, about 95,000 visits at LAS / HND / VGT,
  of which about 8,000 are fully observed stays of jets and turboprops), and a long history of FAA counts that only say
  "N arrivals of aircraft type X at airport A on day D". This script
    (1) labels the real visits as "probably a casino trip" or not with 14 simple rules (labeling functions) whose votes are
        combined by a Dawid-Skene EM label model (weak supervision, no hand labels exist),
    (2) teaches a calibrated logistic model and a shallow gradient-boosting model to reproduce those labels from ONLY the
        facts that also exist in the FAA counts (airport, aircraft class, arrival weekday, stay-length bin, flight type),
        and validates them leave-one-window-out across all 11 week-blocks,
    (3) turns the result into a propensity table (learned, plus an unlearned a-priori version),
    (4) multiplies the FAA daily arrivals by the propensity to get a monthly casino_jet_index (2015-2026) with year-over-year
        and "excess over the national control" versions, flagged for look-ahead,
    (5) checks, descriptively, how the index moves with Las Vegas baccarat / slot handle growth,
    (6) re-runs the dwell-model vs real-visits comparison now that all 6 ADS-B windows exist.

WHAT THIS FILE OWNS (writes only here)
  src/step0l_casino_plane_model.py                     this script
  data/casino_plane/                                   propensity tables, index, label-model tables, visit labels, run log, data_dictionary.csv
  results/tables/casino_plane_*.csv                    validation, diagnostics, sanity-correlation tables
  results/plots/casino_plane_*.png                     7 figures (each has its CSV twin in results/tables)
  data/dwell/adsb_vs_dwell_model_comparison.csv        dwell-model vs real-visit comparison (+ _by_window.csv, adsb_crosscheck_rerun.log)
  It READS (never writes) data/adsb/visits.csv, data/opensky/visits.csv, data/ref/*, data/dwell/dwell_params.csv and
  dwell_features_monthly.csv, data/tfmsc_daily_by_class.parquet, data/vegas_events.csv, data/model_data.csv. It never opens
  data/adsb/points/ (122 million rows): everything here works on the ~130,000-row visit files.

THE TABLES (results/tables/casino_plane_*.csv; each plot has its table here)
  window_overview            visits per window: exclusions, censoring, training rows, effective sample size
  training_cells             training visits by source x airport x class x stay bin
  flight_type_proxy_check    foreign-registration proxy vs OpenSky origin    same_week_overlap   W4 vs P5 aircraft overlap
  lf_summary                 per labeling function: coverage (by source), mean posterior when it fires, lift, conflict rate
  lf_pair_dependence         within-class correlation of LF firing (conditional-independence check)
  label_summary              mean label-model posterior by class / airport / weekday / stay bin / flight type / source / window
  label_model_sensitivity    the label model with other evidence bounds, without the monotone constraint, from random EM starts
  lowo_metrics               leave-one-window-out scores per window and model, pooled, and W4+P5 together
  lowo_label_model_folds     per fold: the label model's class prior and how far its labels are from the all-weeks labels
  calibration_bins           reliability table
  propensity_compare         learned vs a-priori mean propensity by class (also relative to midsize jets)
  window_casino_volume       private-capable arrivals per day and classifier-counted casino-type arrivals per day, per window
  sanity_correlations / sanity_paired_bootstrap    the descriptive correlations and the paired bootstrap against long-range jets
  dwell_vs_empirical         copy of data/dwell/adsb_vs_dwell_model_comparison.csv

HOW TO RUN (from the project root, about 1 minute, peak 0.4 GB RAM / 1.2 GB committed, see the end of the log)
  python -m src.step0l_casino_plane_model            (add --no-plots to skip the PNG files)

THE DATA, IN ORDER
  Visits. Both files describe one row per "visit" = a ground stay of one aircraft at one airport, inside 8-day windows:
    ADS-B (adsb.lol, 2023-24): W1 CES 2024-01, W2 Super Bowl + Chinese New Year 2024-02, W3 baseline 2024-04, W4 baseline 2024-07,
        W5 F1 Grand Prix 2024-11, W6 baseline 2023-10.
    OpenSky (2019 + 2024-07): P2 CES 2019-01, P4 baseline 2019-04, P3 baseline 2019-09, P1 baseline 2019-11, P5 baseline 2024-07.
    All 11 windows end on or before 2024-11-25, so nothing here is learned from 2025+ (rule D20). W4 and P5 are the SAME calendar
    week seen by two sources (86% of the private aircraft appear in both), so each of their rows counts half, and one extra
    validation fold holds both out together.
  Not real visits, dropped everywhere: touch-and-go (fully observed and < 10 minutes; OpenSky has no flag, the same rule is
    applied), low passes with no ground evidence (ADS-B), OpenSky rows with a suspect_flag. OpenSky rows on a low-coverage
    airport-day count half.
  Censoring. A stay is only measurable if the plane arrives AND leaves inside the 8-day window, so long stays are missing from
    the "complete" visits. Every complete visit is therefore weighted by 1 / G(d), where G(d) is the share of that window's
    arrivals that arrived early enough to have left again inside the window (inverse-probability-of-censoring weights,
    capped at 10). This restores the arrival count (sum of weights / observed arrivals is 0.95-1.01 in every window). A
    simulation (stays of 14-400 h inside an 8-day window) shows it removes most, not all, of the bias: stays longer than about
    a week stay under-counted, so the 5+ night bin is only weakly identified.
  Dwell bins = the dwell model's own definition: calendar-day lag between local (Pacific) arrival date and departure date;
    same_day (k=0), 1_4_nights (k=1..4, the dwell model's est_share_1to4_nights), 5plus_nights (k>=5).
  Aircraft class. data/ref/type_class_map.csv (built from the FAA TFMSC aircraft codes) plus 9 business-jet designators
    (CL64, CL65, CL61, F2EX, F5EX, F9EX, H900, H750, G100) that the visit files use but the TFMSC file does not. Visits whose
    aircraft type is unknown (about 3%) are not used.
  "Private-capable" classes = long-range jets, large jets, midsize jets, light jets, turboprops. Airliners, regionals,
    helicopters, pistons, military and "other" get propensity 0 BY RULE (gated): the learned model only has to separate casino
    trips from other private flying, and the thousands of airline visits cannot distort its coefficients.
  Flight type (Domestic / Foreign to US, the two arrival types in the TFMSC file): from the origin airport when it is known
    (ADS-B: see the next entry); otherwise a PROXY, "registration does not start with N". Checked on OpenSky:
    99.4% of N-registered arrivals came from a US airport, but only 48% of foreign-registered arrivals came from abroad
    (casino_plane_flight_type_proxy_check.csv). Only about 3% of visits are flagged foreign, so this matters little.
  Origin of an ADS-B visit: a KNOWN LIMIT. src/step0j_adsb_visits.py only watches 8 airports, and its origin_airport is the last
    of them where the aircraft was seen earlier in the window, HOWEVER LONG AGO. An aircraft seen at TEB on Monday that lands at
    LAS on Friday from a field nobody watched counts as coming from TEB. So some "came from >= 1,000 km" votes are false, and
    a foreign-registered aircraft with such an old stop is called Domestic. An age limit (about 12 hours) would change the
    training labels, and the classifier is not refitted (D42), so the limit is documented and left as it is; add one only
    together with a deliberate rebuild.
  Same facts as the FAA counts: TFMSC counts IFR flights by LOCAL day (ADS-B arrivals match local days better than UTC days:
    day-level correlation 0.60 vs 0.41 for airliners at LAS). The ADS-B file also contains VFR traffic that TFMSC does not.

THE 14 LABELING FUNCTIONS (1 = casino trip, 0 = not, abstain otherwise)
  for  : stay 1-4 nights (>= 10 h) | arrives Thu-Sat | long-range or large-cabin jet | fractional / charter operator (NetJets,
         Flexjet, Wheels Up, ... by name from data/ref/operator_categories.csv, or ICAO call sign EJA / LXJ / WUP / VJT / XOJ) |
         trust, individual or "N12345 LLC" registrant | registered to a casino operator | arrives up to 3 days before or during
         a 'high' whale-draw event in data/vegas_events.csv | came from >= 1,000 km | international arrival
  against: same calendar day or < 10 h (day trip) | registered in Nevada (based here; silent for casino operators, who are
         Nevada-registered by definition) | stays 5+ nights (based, stored) | air-tour, cargo, airline or air-ambulance operator |
         flight school, government or military
  (Written looking at the coverage of each rule in the pooled sample, never at any market or gaming number.)

THE LABEL MODEL (Dawid-Skene EM; functions lf_group_codes and dawid_skene below)
  Latent class y (1 = casino trip). LFs that read the same fact are merged into ONE annotator with several possible responses
  (dwell, weekend, cabin, registry, event, origin, operator_neg) because Dawid-Skene assumes annotators are independent given
  y. Each annotator has a full table P(response | y); EM alternates Bayes' rule (E-step) and q-weighted counting (M-step).
  Two additions, both needed:
    * MONOTONE CONSTRAINT: a response written to vote "casino" may not be less likely under casino than under not-casino (and
      the reverse). Plain EM found the strongest cluster in the data instead, Nevada-registered local aircraft (casino_plane_
      label_model_sensitivity.csv, row "monotone constraint OFF").
    * Tried and rejected: bounding each annotator's evidence (EM then no longer maximises a likelihood; the class prior swung
      between 0.09 and 0.41, and the class ratios with it) and one class prior per window (the latent class collapsed onto the
      event-week LF).
  EM only finds a LOCAL solution. It starts once, from the rules as they were written (more casino votes = higher start). From
  another start, or without one week, it can end in a solution that means something else (for example "the owner type is known"
  instead of "casino trip"), and a higher likelihood does not say which one is meant. Safeguards: the sensitivity table lists
  random starts as a WARNING (none of them is used); a run whose label model fails a self-check, or in which the labels of a
  validation fold are more than 0.15 away from the all-weeks labels on average, STOPS before the validation tables, the
  propensity tables and the index are replaced (that fold's scores and the error bars would refer to another meaning).
  What it concludes (current run): P(casino) prior 0.46. The evidence comes mostly from cabin size (long-range / large jets,
  LR 24), international arrival (13), owner-trust / individual registrants (4.6), casino-operator aircraft (3.5) and a far
  origin (3.4); Nevada registration (0.32) and commercial / government operators (0.02-0.06) point the other way. Stay length
  (1-4 nights 1.19, day trip 0.79) and Thu-Sat arrival (1.25) carry little: they barely co-vary with the other signals, and
  an unsupervised model can only learn what co-varies. The charter / fractional LF is switched OFF by the constraint: those
  aircraft drop passengers and fly on, so their stays are SHORT, the opposite of the "stay" LF. There is NO ground truth;
  the labels are the consensus of heuristics, and "calibrated" below means calibrated to this consensus.

THE CLASSIFIERS AND THEIR VALIDATION
  Features: airport, aircraft class, arrival weekday, stay-length bin, flight type (630 cells). Models: L2 logistic
  regression (C=1) and a shallow GBM (depth 2, 60 trees, learning rate 0.1; Friedman 2001), each trained on the SOFT labels
  (every visit enters twice, as class 1 with weight w*q and as class 0 with weight w*(1-q)). Hyper-parameters are fixed
  a priori. Recalibration: Platt sigmoid, fitted on out-of-sample predictions. Final propensity = average of the two.
  Leave-one-window-out: for each of the 11 windows the label model, both classifiers and their recalibration (itself an inner
  leave-one-window-out over the other 10) are fitted WITHOUT that window and scored on it against the label model's
  posterior for that window. Scores: Brier (vs soft and hard label), cross-entropy, AUC, expected calibration error,
  reliability table; baselines: a constant guess, the class mean, and the a-priori weights. Both models were already
  calibrated out of sample (ECE about 0.007), so recalibration changes nothing material: ensemble Brier 0.01797 with Platt,
  0.01801 with isotonic regression, 0.01800 for the raw logistic model. Platt is used (two parameters, smooth surface).
  A twelfth fold holds W4 and P5 out together.
  Propensity uncertainty: delete-one-window jackknife standard error per cell (p_casino_jackknife_se).

THE A-PRIORI (UNLEARNED) VERSION
  p = class base (long-range 0.50, large 0.40, midsize 0.30, light 0.15, turboprop 0.08) x weekday (Thu/Fri 1.2, Sat 1.1, Sun/
  Mon/Wed 0.8, Tue 0.7) x stay (same day 0.35, 1-4 nights 1.5, 5+ 0.25) x foreign 1.3 x airport (LAS 1.0, HND 0.9, VGT 0.7),
  clipped at 0.95. These constants were written down before any classifier output was seen and are never fitted. They give
  the no-look-ahead robustness index.

THE MONTHLY INDEX (data/casino_plane/casino_jet_index_monthly.csv)
  Daily TFMSC arrivals (LAS + HND + VGT, five private-capable classes) x propensity, summed over the month. Four families:
    casino_jet_index                     learned propensity averaged over the stay bins with the sample's own bin mix
                                         ("type-level propensity x counts"; available 2015-2026)
    casino_jet_index_multinight          arrivals x dwell-model share of 1-4 night stays (from the FAA counts alone, fitted
                                         through the previous year) x learned propensity of the 1-4 night bin
                                         ("expected multi-night casino arrivals"; 2015 months reuse the 2016 shares)
    casino_jet_index_apriori / _apriori_multinight    the same with the unlearned weights (fixed 45/45/10 bin mix)
  Each has a level, _yoy (percent change vs the same month a year earlier) and _excess_natl (yoy minus natl_control_yoy of
  model_data.csv, percentage points), 12 numeric columns in all, each with <col>__public (earliest date it could be known:
  TFMSC "live" timing like the other TFMSC series in src/step5; the excess columns also wait for the OPSNET national control).
  The dwell model is fitted again every year, so its shares, and with them the multi-night LEVELS, step each January even when
  stay lengths never change. The multi-night _yoy therefore weights both months with the shares of the LATER month's year:
  it is not level(t) / level(t-12).
  Text caveat columns (not numeric, so never a signal; step 5 reads lookahead_flag = "after_training_clean"): period (dev | holdout, by public date vs 2024-12-31),
  lookahead_flag (lookahead_full for months before every training week, lookahead_partial, in_sample_month,
  after_training_clean), weights_note, dwell_share_note, apriori_note. LOOK-AHEAD: the learned weights come from weeks in
  2019 and 2023-24, so every month before 2024-12 uses information from its own future; only the a-priori columns and months
  after 2024-11 are clean. Months in 2025+ use weights learned from <= 2024 data only. src/step5_correlation_sweep.py
  reads this file automatically (category vegas_jets); a column named casino_jet_index* is also what src/step7_train.py
  looks for in its feature table (src/step7_features.py does not copy it over yet).

SANITY CORRELATIONS (descriptive, results/tables/casino_plane_sanity_*.csv)
  Pearson / Spearman of the index (yoy and excess) with bacc_handle_yoy, slot_handle_yoy, strip_total_win_yoy; same month and
  one month ahead; development months only (the month's NGCB print on or before 2024-12-31, N = 78), COVID months
  2020-03..2022-06 removed (and a second sample without the COVID base-effect months). A paired moving-block bootstrap
  compares each index with the existing long-range-jet signal. This is exploratory and carries look-ahead (learned rows);
  it is not a backtest.
  THE p-VALUES AND INTERVALS ARE TOO OPTIMISTIC. The p-values and the figure's whiskers assume independent months, the paired
  bootstrap assumes independent blocks of 6 months. But yearly changes persist from month to month, and months 12 apart share
  a base month. In simulations with unrelated series, about 10-37% of the single tests gave p < 0.05 and about 12-23% of the
  paired 95% intervals excluded zero. Nothing is corrected for the number of tests either: 144 correlations (12 signals x
  3 targets x 2 leads x 2 samples, each with a Pearson and a Spearman p) and 24 pairs. Read them as descriptions, not as tests.

DWELL MODEL vs REAL VISITS (data/dwell/adsb_vs_dwell_model_comparison.csv)
  Per window x airport x class: the censoring-corrected share of visits that leave the same day / stay 1-4 nights / stay
  5+ nights, against the dwell model's shares for the same year (fitted on FAA counts through the year BEFORE the window, so
  this is out of sample). Because an 8-day window only shows stays under 8 days, the model shares are renormalised to
  k <= 7 (the unconditional ones are in the model_uncond_* columns); z-scores use the model's bootstrap SEs and ignore the
  covariance between lags. adsb_crosscheck_rerun.log is the dwell job's own old cross-check, re-run unchanged on the
  6-window file (its "single calendar day" sentence is outdated; its censored-share lower bound is superseded by the file above).

MAIN CAVEATS
  * No ground truth: the labels are a consensus of weak rules; validation measures how well aggregate-observable facts
    reproduce that consensus, not how often a visit really is a gambler.
  * The learned weights are driven by aircraft size and ownership signals; they differ from the a-priori weights mostly in
    how steeply they favour big jets, and the learned and a-priori indices are almost the same series.
  * Eleven 8-day windows are a small sample of 2019 and 2023-24; the learned propensity moves by the jackknife SE when a week
    is left out; HND / VGT jets have few visits (n_train_visits shows the support).
  * The FAA registry is today's snapshot, not historical ownership. ADS-B call signs are almost always blank, so the call-sign
    LF only fires for OpenSky. TFMSC counts only IFR flights.
  * The dwell model's stay-length shares are biased relative to the visits (see the comparison) and change with every yearly
    fit; both move the multi-night index LEVEL. Its year-over-year change uses one fit for both months, so there the bias
    largely cancels.

MEMORY SAFETY (rules from docs/incidents/2026-10-03_memory_crash.md)
  Importing src installs the 4 GB per-process cap (src/_memguard.py). The largest object is the TFMSC daily table (575,000
  rows x 5 columns, about 60,000 rows after the class filter); data/adsb/points is never opened; check_array_budget()
  refuses any array over 1 GB.

SOURCES (data)
  FAA TFMSC "Airport" report, https://www.aspm.faa.gov/tfms/sys/Airport.asp (owner download, via data/tfmsc_daily_by_class.parquet).
  adsb.lol open ADS-B archive, https://github.com/adsblol/globe_history_2024 (ODbL 1.0; "Contains information from adsb.lol
    aircraft tracking data, which is made available here under the Open Database License (ODbL)").
  OpenSky Network, Schaefer et al. 2014, https://doi.org/10.1109/IPSN.2014.6846743 (via data/opensky/visits.csv).
  FAA Releasable Aircraft Database, https://registry.faa.gov/database/ReleasableAircraft.zip (via data/ref/faa_registry.csv).
  OurAirports airport coordinates, https://davidmegginson.github.io/ourairports-data/airports.csv (public domain).
  ICAO Doc 8643 aircraft type designators. Las Vegas events: data/vegas_events.csv (its own source column).

REFERENCES (methods)
  Dawid & Skene (1979), Maximum likelihood estimation of observer error-rates using the EM algorithm, Applied Statistics 28(1),
    https://doi.org/10.2307/2346806
  Ratner et al. (2017), Snorkel: rapid training data creation with weak supervision, PVLDB 11(3), https://doi.org/10.14778/3157794.3157797
  Platt (1999), Probabilistic outputs for support vector machines, in Advances in Large Margin Classifiers, MIT Press
  Zadrozny & Elkan (2002), Transforming classifier scores into accurate multiclass probability estimates, KDD,
    https://doi.org/10.1145/775047.775151
  Niculescu-Mizil & Caruana (2005), Predicting good probabilities with supervised learning, ICML, https://doi.org/10.1145/1102351.1102430
  Friedman (2001), Greedy function approximation: a gradient boosting machine, Annals of Statistics 29(5),
    https://doi.org/10.1214/aos/1013203451
  Brier (1950), Verification of forecasts expressed in terms of probability, Monthly Weather Review 78(1)
  Naeini, Cooper & Hauskrecht (2015), Obtaining well calibrated probabilities using Bayesian binning, AAAI (expected calibration error)
  Horvitz & Thompson (1952), A generalization of sampling without replacement from a finite universe, JASA 47(260),
    https://doi.org/10.1080/01621459.1952.10483446
  Robins & Finkelstein (2000), Correcting for noncompliance and dependent censoring with inverse probability of censoring
    weighted (IPCW) log-rank tests, Biometrics 56(3), https://doi.org/10.1111/j.0006-341X.2000.00779.x
  Kish (1965), Survey Sampling, Wiley (effective sample size)
  Kuensch (1989), The jackknife and the bootstrap for general stationary observations, Annals of Statistics 17(3),
    https://doi.org/10.1214/aos/1176347265 (moving-block bootstrap)
  Fisher (1921), On the probable error of a coefficient of correlation deduced from a small sample, Metron 1 (interval for r)
  Pedregosa et al. (2011), Scikit-learn: machine learning in Python, JMLR 12 (logistic regression, histogram GBM, isotonic regression)
"""
from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
import textwrap
import time
import warnings
from io import StringIO

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import matplotlib

matplotlib.use("Agg")          # draw to files only, never open a window
import matplotlib.pyplot as plt

# Importing anything from `src` installs the memory guard (4 GB per process, see src/_memguard.py).
from src.config import DATA, DEV_END, PLOTS, TABLES, COVID_START, COVID_END
from src.step0n_opensky_visits import load_visits as load_opensky_visits   # correct dtypes for the OpenSky file

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
warnings.filterwarnings("ignore", category=FutureWarning)

# ====================================================================================================
# 0. SETTINGS (every number that shapes the result lives here, fixed BEFORE looking at any output)
# ====================================================================================================
CP_DIR = DATA / "casino_plane"               # everything this script writes (plus results/tables + plots)
DWELL_DIR = DATA / "dwell"                   # only the dwell-model COMPARISON files are written here
REF_DIR = DATA / "ref"
ADSB_VISITS_CSV = DATA / "adsb" / "visits.csv"
TFMSC_DAILY_PARQUET = DATA / "tfmsc_daily_by_class.parquet"
MODEL_DATA_CSV = DATA / "model_data.csv"
EVENTS_CSV = DATA / "vegas_events.csv"
DWELL_PARAMS_CSV = DWELL_DIR / "dwell_params.csv"
DWELL_FEATURES_CSV = DWELL_DIR / "dwell_features_monthly.csv"
LOG_PATH = CP_DIR / "step0l_run.log"

LOCAL_TZ = "America/Los_Angeles"             # Las Vegas local time (same convention as the ADS-B file)
DEV_END_TS = pd.Timestamp(DEV_END)           # 2024-12-31: no model parameter may be learned from later data (D20)

AIRPORTS = ["LAS", "HND", "VGT"]
# Aircraft classes that can plausibly carry a casino guest (the dwell model's five "focus" classes).
PRIVATE_CLASSES = ["longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet", "turboprop"]
# Everything else (airliners, regionals, helicopters, pistons, military, other) gets propensity 0 by RULE.
GATED_CLASSES = ["airline_narrowbody", "airline_widebody", "regional", "helicopter", "piston", "military", "other"]
DOWS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FLIGHT_TYPES = ["Domestic", "Foreign to US"]            # the two arrival flight types in the FAA TFMSC file
# Dwell bins = calendar-day lag between local arrival date and local departure date, exactly the lag k of the
# dwell model (src/step0k_dwell_model.py): k=0 same day, k=1..4 "1-4 nights" (its est_share_1to4_nights), k>=5 rest.
DWELL_BINS = ["same_day", "1_4_nights", "5plus_nights"]

WINDOW_DAYS = 8                              # every sample window is 8 consecutive UTC days
IPCW_CAP = 10.0                              # largest inverse-probability weight (stays almost as long as the window)
WEEK_SHARE = {"W4": 0.5, "P5_jul2024_baseline": 0.5}   # same calendar week (2024-07-10..17) seen by BOTH sources
COVERAGE_LOW_WEIGHT = 0.5                    # OpenSky rows on a low-coverage airport-day count half
SHRINK_M = 30.0                              # pseudo-visits that pull thin dwell-bin shares toward the class average

# --- labeling-function thresholds
STAY_MIN_HOURS = 10.0                        # a "stay" must be at least this long (a 3-hour stay over midnight is not a night)
DAY_TRIP_MAX_HOURS = 10.0                    # shorter than this = turnaround / day trip
LONG_PARKED_NIGHTS = 5                       # k >= 5 nights = based / stored / maintenance, not a gambling trip
FAR_ORIGIN_KM = 1000.0                       # "long way" = at least ~ Denver-to-Las Vegas
EVENT_LEAD_DAYS = 3                          # arrivals up to 3 days before a 'high' event count as event arrivals
FRACTIONAL_CALLSIGNS = {"EJA", "LXJ", "WUP", "VJT", "XOJ"}   # NetJets, Flexjet, Wheels Up, VistaJet, XOJET (ICAO designators)

# --- label model + classifiers (hyper-parameters fixed a priori, never tuned on the evaluation windows)
DS_ALPHA = 1.0                               # Laplace smoothing of the confusion tables
DS_MAX_ITER = 3000
DS_TOL = 1e-8
DS_MAX_LOG_LR = None                         # no bound on one annotator's evidence (bounding made the EM unstable, see the sensitivity table)
N_RANDOM_STARTS = 8                          # other EM starts listed in the sensitivity table (a warning, never used to pick a solution)
MAX_LABEL_CHANGE = 0.15                      # two label models whose labels differ by more than this on average mean different things
LOGIT_C = 1.0                                # inverse L2 strength of the logistic model
CALIBRATOR = "platt"                         # 'platt' (2-parameter sigmoid) or 'isotonic'; equal out of sample, see the docstring
GBM_PARAMS = dict(max_depth=2, max_iter=60, learning_rate=0.1, min_samples_leaf=40, l2_regularization=1.0,
                  categorical_features=[0, 1, 2, 3, 4], early_stopping=False, random_state=0)
N_RELIABILITY_BINS = 10
RNG_SEED = 20261003

# --- a-priori (UNLEARNED) propensity: expert guesses written down before any classifier output was seen.
# p = class_base x dow x dwell x foreign x airport, clipped to 0.95. Used only as the "no look-ahead" robustness index.
APRIORI_CLASS = {"longrange_bizjet": 0.50, "large_bizjet": 0.40, "midsize_bizjet": 0.30, "light_jet": 0.15, "turboprop": 0.08}
APRIORI_DOW = {"Monday": 0.8, "Tuesday": 0.7, "Wednesday": 0.8, "Thursday": 1.2, "Friday": 1.2, "Saturday": 1.1, "Sunday": 0.8}
APRIORI_BIN = {"same_day": 0.35, "1_4_nights": 1.5, "5plus_nights": 0.25}
APRIORI_FOREIGN = 1.3
APRIORI_AIRPORT = {"LAS": 1.0, "HND": 0.9, "VGT": 0.7}
APRIORI_BIN_SHARES = {"same_day": 0.45, "1_4_nights": 0.45, "5plus_nights": 0.10}   # fixed dwell mix for the a-priori total index

# --- ICAO designators that appear in the visit files but not in the TFMSC-based type_class_map.csv.
# Mapped to the class of their TFMSC equivalent (ICAO Doc 8643 type designators). Only business jets are listed:
# the ~340 other unmapped visits are homebuilts / helicopters / light singles and stay "unknown" (excluded).
TYPE_CODE_EXTENSION = {
    "CL64": "large_bizjet", "CL65": "large_bizjet", "CL61": "large_bizjet",    # Challenger 604/650/601 = TFMSC "CL60"
    "F2EX": "large_bizjet",                                                     # Falcon 2000EX = "F2TH"
    "F5EX": "large_bizjet",                                                     # Falcon 50EX = "FA50"
    "F9EX": "longrange_bizjet",                                                 # Falcon 900EX = "F900"
    "H900": "midsize_bizjet", "H750": "midsize_bizjet",                         # Hawker 900XP / 750 = "H25B"
    "G100": "midsize_bizjet",                                                   # Gulfstream G100 (IAI Astra SPX) = "ASTR"
}

# lat/lon of the 8 airports of the ADS-B file (same values as src/step0j_adsb_visits.AIRPORTS, OurAirports, accessed
# 2026-10-03). The ADS-B file's origin_distance_km is only the distance of the last fix from the airport centre
# (< 4 km), NOT the trip length, so the trip length is recomputed here from these coordinates.
ADSB_AIRPORT_COORDS = {
    "LAS": (36.083361, -115.151817), "HND": (35.9728012085, -115.134002686), "VGT": (36.209074, -115.193982),
    "TEB": (40.850101, -74.060799), "PBI": (26.683201, -80.095596), "VNY": (34.209801, -118.489998),
    "SDL": (33.622898101807, -111.91100311279), "OPF": (25.907, -80.278397),
}

# ====================================================================================================
# 1. SMALL HELPERS
# ====================================================================================================
_LOG = None


def say(*parts):
    """print() that also writes to data/casino_plane/step0l_run.log (flushes at once, so the log can be polled)."""
    text = " ".join(str(p) for p in parts)
    print(text, flush=True)
    if _LOG is not None:
        _LOG.write(text + "\n")
        _LOG.flush()


def check_array_budget(rows, cols, what, itemsize=8, limit_gb=1.0):
    """Memory rule: before any un-chunked array is built, compute rows x cols x 8 bytes and refuse above 1 GB."""
    gb = rows * cols * itemsize / 1024 ** 3
    if gb > limit_gb:
        raise MemoryError(f"{what}: {rows:,} x {cols:,} x {itemsize} bytes = {gb:.2f} GB is over the {limit_gb} GB "
                          f"budget; process it in chunks instead")


def peak_memory_gb():
    """Peak memory of this process so far as (GB in RAM, GB committed), or None. Windows psapi call
    GetProcessMemoryInfo (same approach as src/step0j_adsb_visits._peak_memory_gb). 'Committed' is what the
    4 GB memory guard limits."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return c.PeakWorkingSetSize / 1024 ** 3, c.PeakPagefileUsage / 1024 ** 3
    except Exception:
        return None


def haversine_km_vec(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between arrays of coordinates (NaN in -> NaN out)."""
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def kish_n_eff(w):
    """Effective sample size of weighted data, (sum w)^2 / sum w^2 (Kish 1965)."""
    w = np.asarray(w, dtype=float)
    s2 = (w ** 2).sum()
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


# ====================================================================================================
# 2. REFERENCE DATA
# ====================================================================================================
def load_refs():
    """Operator-category regexes (data/ref/operator_categories.csv), Las Vegas events, ICAO type -> type_class."""
    ops = pd.read_csv(REF_DIR / "operator_categories.csv", dtype=str, keep_default_na=False)
    events = pd.read_csv(EVENTS_CSV)
    events["start_date"] = pd.to_datetime(events["start_date"])
    events["end_date"] = pd.to_datetime(events["end_date"])
    tm = pd.read_csv(REF_DIR / "type_class_map.csv", usecols=["ac_code", "type_class"], dtype=str,
                     keep_default_na=False)
    tmap = dict(zip(tm["ac_code"], tm["type_class"]))
    for code, cls in TYPE_CODE_EXTENSION.items():
        tmap.setdefault(code, cls)
    return ops, events, tmap


def load_faa(icao24_set):
    """FAA registry rows (registrant type / name / state) for the aircraft we actually saw. The registry is a
    snapshot of TODAY's owners, not a historical record (see src/step0m_reference_data.py LIMITATION)."""
    fr = pd.read_csv(REF_DIR / "faa_registry.csv", usecols=["mode_s_code_hex", "type_registrant", "registrant_name", "state"],
                     dtype=str, keep_default_na=False, na_values=[""])
    fr["icao24"] = fr["mode_s_code_hex"].str.lower().str.strip()
    fr = fr[fr["icao24"].isin(icao24_set)].drop_duplicates("icao24")
    return fr.rename(columns={"type_registrant": "faa_type_registrant", "registrant_name": "faa_registrant_name",
                              "state": "faa_state"})[["icao24", "faa_type_registrant", "faa_registrant_name", "faa_state"]]


# ====================================================================================================
# 3. ONE TABLE OF ALL VEGAS VISITS FROM BOTH SOURCES
# ====================================================================================================
_US_ICAO = re.compile(r"^(K[A-Z]{3}|P[A-Z]{3}|TJ[A-Z]{2}|TI[A-Z]{2})$")   # CONUS, Alaska/Hawaii/Pacific, Puerto Rico, USVI


def origin_is_foreign(ident):
    """1.0 foreign, 0.0 domestic, NaN unknown. A 4-letter all-letter ICAO code outside the US prefixes is foreign;
    identifiers with digits (e.g. '71KY', 'XS89') are US private strips (FAA local identifiers)."""
    if not isinstance(ident, str) or ident in ("", "unknown"):
        return np.nan
    if re.fullmatch(r"[A-Z]{4}", ident):
        return 0.0 if _US_ICAO.match(ident) else 1.0
    return 0.0


def _adsb_frame():
    """data/adsb/visits.csv (6 windows, 2023-24) -> common columns. Vegas airports only."""
    a = pd.read_csv(ADSB_VISITS_CSV)
    a = a[a["airport"].isin(AIRPORTS)].reset_index(drop=True)
    lat = {k: v[0] for k, v in ADSB_AIRPORT_COORDS.items()}
    lon = {k: v[1] for k, v in ADSB_AIRPORT_COORDS.items()}
    # origin_airport can be a stop from days earlier (no age limit, see "Origin of an ADS-B visit" in the module docstring)
    origin_km = haversine_km_vec(a["origin_airport"].map(lat).to_numpy(float), a["origin_airport"].map(lon).to_numpy(float),
                                 a["airport"].map(lat).to_numpy(float), a["airport"].map(lon).to_numpy(float))
    out = pd.DataFrame({
        "source": "adsb", "window_id": a["window_id"], "airport": a["airport"],
        "icao24": a["icao24"], "registration": a["registration"],
        "type_code": a["type_code"], "ownOp": a["ownOp"],
        "callsign": a["flight_callsign"],
        "arr_utc": pd.to_datetime(a["arr_time_utc"], utc=True),
        "dep_utc": pd.to_datetime(a["dep_time_utc"], utc=True),
        "arrival_observed": ~a["censored_left"],
        "complete": ~a["censored_left"] & ~a["censored_right"],
        "origin_airport": a["origin_airport"], "origin_km": origin_km,
        "tng_flag": a["is_touch_and_go"],            # < 10 min and fully observed (step0j definition)
        "ground_ok": a["has_ground_evidence"],       # False = low pass / overflight, not a real visit
        "suspect": False, "w_cov": 1.0,
    })
    return out


def _opensky_frame():
    """data/opensky/visits.csv (5 windows, 2019 + 2024-07) via load_visits() -> common columns."""
    o = load_opensky_visits().reset_index(drop=True)
    status = o["match_status"]
    out = pd.DataFrame({
        "source": "opensky", "window_id": o["window_id"], "airport": o["airport"],
        "icao24": o["icao24"], "registration": o["registration"],
        "type_code": o["type_code"], "ownOp": o["ownOp"],
        "callsign": o["flight_callsign"],
        "arr_utc": pd.to_datetime(o["arr_time_utc"], utc=True),
        "dep_utc": pd.to_datetime(o["dep_time_utc"], utc=True),
        # arrival seen: matched, or arrival without departure (window end / data gap); 'missing_arrival' and
        # 'window_start' rows have no arrival time at all.
        "arrival_observed": status.isin(["matched", "window_end", "missing_departure"]),
        "complete": status == "matched",
        "origin_airport": o["origin_airport"], "origin_km": o["origin_distance_km"].astype(float),
        "tng_flag": False,                                         # OpenSky pairs real arrival/departure events only
        "ground_ok": True,
        "suspect": o["suspect_flag"].fillna("") != "",             # drop: the file's own advice (validation_report.md)
        "w_cov": np.where(o["coverage_flag"].fillna("") == "low", COVERAGE_LOW_WEIGHT, 1.0),
    })
    # FX-D8: only the pre-registered training windows (see TRAINING_WINDOWS below)
    return out[out["window_id"].isin(TRAINING_WINDOWS)].reset_index(drop=True)


# FX-D8 (look-ahead audit LA-casino_plane_samples-6, D42 "NO refit"): the ONLY windows the classifier
# may train on. OpenSky round-2 windows (P6-P10, COVID slices, ...) may be added to
# data/opensky/visits.csv later; this list keeps them out, so the classifier, the first-window date
# and the look-ahead flags cannot change by accident.
TRAINING_WINDOWS = ("W1", "W2", "W3", "W4", "W5", "W6", "P1_nov2019_baseline", "P2_ces2019",
                    "P3_sep2019_baseline", "P4_apr2019_baseline", "P5_jul2024_baseline")


def build_visit_table(tmap):
    """All Vegas visits of both sources in one DataFrame with the derived fields the model needs."""
    vt = pd.concat([_adsb_frame(), _opensky_frame()], ignore_index=True)
    not_allowed = ~vt["window_id"].isin(TRAINING_WINDOWS)
    if not_allowed.any():
        print(f"  [FX-D8] ignoring {int(not_allowed.sum())} visit rows from windows outside TRAINING_WINDOWS: "
              f"{sorted(vt.loc[not_allowed, 'window_id'].unique())}")
        vt = vt[~not_allowed].reset_index(drop=True)
    vt["arr_utc"] = pd.to_datetime(vt["arr_utc"], utc=True)
    vt["dep_utc"] = pd.to_datetime(vt["dep_utc"], utc=True)
    vt["tng_flag"] = vt["tng_flag"].fillna(False).astype(bool)
    vt["ground_ok"] = vt["ground_ok"].fillna(True).astype(bool)
    vt["suspect"] = vt["suspect"].astype(bool)
    vt["arrival_observed"] = vt["arrival_observed"].astype(bool)
    vt["complete"] = vt["complete"].astype(bool)

    # FAA registrant info (same join for both sources; the OpenSky file already had it, results agree 100%)
    faa = load_faa(set(vt["icao24"].str.lower()))
    vt = vt.merge(faa, on="icao24", how="left")

    # aircraft class
    vt["type_class"] = vt["type_code"].map(tmap).fillna("unknown")

    # dwell: hours between UTC arrival and departure (complete visits only), then the local calendar-day lag k
    dwell = (vt["dep_utc"] - vt["arr_utc"]).dt.total_seconds() / 3600.0
    vt["dwell_hours"] = dwell.where(vt["complete"])
    arr_loc = vt["arr_utc"].dt.tz_convert(LOCAL_TZ)
    dep_loc = vt["dep_utc"].dt.tz_convert(LOCAL_TZ)
    vt["arr_date"] = arr_loc.dt.tz_localize(None).dt.normalize()
    vt["arr_dow"] = arr_loc.dt.day_name()
    dep_date = dep_loc.dt.tz_localize(None).dt.normalize()
    vt["k_nights"] = (dep_date - vt["arr_date"]).dt.days.where(vt["complete"])
    vt["dwell_bin"] = np.select([vt["k_nights"] == 0, vt["k_nights"].between(1, 4), vt["k_nights"] >= 5],
                                DWELL_BINS, default="")
    vt.loc[~vt["complete"], "dwell_bin"] = ""

    # OpenSky has no touch-and-go flag: apply the ADS-B definition (fully observed and shorter than 10 minutes)
    short = vt["complete"] & (vt["dwell_hours"] * 60.0 < 10.0)
    vt["tng"] = vt["tng_flag"] | short

    # flight type (TFMSC arrival flight types): origin airport when it is known (for ADS-B it can be days old), else the
    # registration country
    fo = vt["origin_airport"].map(origin_is_foreign).to_numpy(float)
    reg = vt["registration"].fillna("").astype(str).str.upper().str.strip()
    foreign_reg = ((reg != "") & ~reg.str.startswith("N")).to_numpy()
    foreign = np.where(np.isnan(fo), foreign_reg, fo == 1.0)
    vt["flight_type_origin_known"] = ~np.isnan(fo)
    vt["foreign_origin_flag"] = fo
    vt["foreign_reg_flag"] = foreign_reg
    vt["flight_type"] = np.where(foreign, "Foreign to US", "Domestic")

    # rows that are NOT real visits and are excluded everywhere (touch-and-go, low pass, suspect OpenSky pairs)
    vt["excl_reason"] = np.select([vt["tng"], ~vt["ground_ok"], vt["suspect"]], ["touch_and_go", "no_ground_evidence",
                                                                                "suspect_flag"], default="")
    vt["keep"] = vt["excl_reason"] == ""

    # window bounds from the data: UTC midnight of the first day, + 8 days
    first = pd.concat([vt["arr_utc"], vt["dep_utc"]], axis=1).min(axis=1)
    vt["win_start"] = first.groupby(vt["window_id"]).transform("min").dt.floor("D")
    vt["win_end"] = vt["win_start"] + pd.Timedelta(days=WINDOW_DAYS)
    return vt


# ====================================================================================================
# 4. CENSORING CORRECTION (inverse-probability-of-censoring weights)
# ====================================================================================================
def add_ipcw_weights(vt):
    """A stay is only measurable if the plane both arrives AND departs inside the 8-day window, so long stays are
    under-represented among complete visits. Correction (Horvitz-Thompson 1952; Robins & Finkelstein 2000): a complete
    visit with dwell d is weighted by 1 / G(d), where G(d) = share of the window's arrivals that happened early enough
    (arrival <= window end - d) to have left again inside the window. G uses ALL observed arrivals of the window, so it
    follows the real arrival pattern (weekend peaks). Weights are capped at IPCW_CAP. Assumes dwell is independent of
    the arrival time within the window (a mild simplification, stated in the module docstring)."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    vt["w_ipcw"] = 0.0
    arr_sec = (vt["arr_utc"] - epoch).dt.total_seconds().to_numpy()
    end_sec = (vt["win_end"] - epoch).dt.total_seconds().to_numpy()
    for wid, idx in vt[vt["keep"]].groupby("window_id").groups.items():
        idx = np.asarray(idx)
        arrived = vt["arrival_observed"].to_numpy()[idx]
        arr_sorted = np.sort(arr_sec[idx][arrived])
        n_arr = len(arr_sorted)
        comp = vt["complete"].to_numpy()[idx]
        d_sec = vt["dwell_hours"].to_numpy()[idx][comp] * 3600.0
        e = end_sec[idx][comp]
        g = np.searchsorted(arr_sorted, e - d_sec, side="right") / max(n_arr, 1)
        w = 1.0 / np.maximum(g, 1.0 / IPCW_CAP)
        vt.loc[idx[comp], "w_ipcw"] = w
    vt["w_week"] = vt["window_id"].map(WEEK_SHARE).fillna(1.0)
    vt["w"] = vt["w_ipcw"] * vt["w_cov"] * vt["w_week"]
    return vt


# ====================================================================================================
# 5. LABELING FUNCTIONS (weak supervision) -- one vote per visit: 1 = casino trip, 0 = not a casino trip, -1 = abstain
# ====================================================================================================
ABSTAIN = -1

# (name, side, one-line meaning). 'pos' LFs only ever vote 1 or abstain, 'neg' LFs only 0 or abstain.
LF_TABLE = [
    ("lf_stay_1to4_nights",         "pos", "stays 1-4 nights (>= 10 h): the overnight leisure-trip signature"),
    ("lf_thu_sat_arrival",          "pos", "arrives Thursday-Saturday (weekend trip)"),
    ("lf_large_cabin",              "pos", "long-range or large-cabin jet (entourage-sized)"),
    ("lf_charter_fractional",       "pos", "fractional / charter operator (NetJets, Flexjet, Wheels Up, ...) by name or call sign"),
    ("lf_anonymous_owner",          "pos", "owner trust, individual, or 'N12345 LLC' shell registrant"),
    ("lf_casino_operator_aircraft", "pos", "registered to a casino operator (Caesars, Mirage/MGM, Boyd, Sands, ...)"),
    ("lf_event_weekend",            "pos", "arrives up to 3 days before / during a 'high' whale-draw Las Vegas event"),
    ("lf_long_distance_origin",     "pos", "came from >= 1,000 km away"),
    ("lf_international_arrival",    "pos", "international arrival (origin airport abroad, or non-US registration)"),
    ("lf_day_trip",                 "neg", "same calendar day or < 10 h: turnaround / day trip"),
    ("lf_nv_based_registrant",      "neg", "registered in Nevada: likely based here or going home"),
    ("lf_long_parked",              "neg", "stays 5+ nights: based, stored or in maintenance"),
    ("lf_commercial_operator",      "neg", "air tour, cargo feeder, airline or air-ambulance operator"),
    ("lf_training_government",      "neg", "flight school, government / military, or FAA 'Government' registrant"),
]
LF_NAMES = [r[0] for r in LF_TABLE]
LF_COL = {n: i for i, n in enumerate(LF_NAMES)}

# Label-model "annotators": LFs that read the SAME fact are merged into ONE categorical annotator, so the label model
# does not count one fact several times (Dawid-Skene assumes annotators are independent given the true class).
#   code 0 always means "no LF of the group fired".
GROUPS = [
    # (annotator name, LFs merged into it, number of response codes, direction of each response code:
    #  +1 = the response points to 'casino trip', -1 = points to 'not a casino trip', 0 = nothing fired)
    ("dwell",        ["lf_stay_1to4_nights", "lf_day_trip", "lf_long_parked"], 4, [0, +1, -1, -1]),   # 1 stay, 2 day trip, 3 long parked
    ("weekend",      ["lf_thu_sat_arrival"], 2, [0, +1]),
    ("cabin",        ["lf_large_cabin"], 2, [0, +1]),
    # everything read from the FAA registry / operator name: 1 charter, 2 anonymous owner, 3 casino operator, 4 Nevada-registered
    ("registry",     ["lf_charter_fractional", "lf_anonymous_owner", "lf_casino_operator_aircraft", "lf_nv_based_registrant"], 5, [0, +1, +1, +1, -1]),
    ("event",        ["lf_event_weekend"], 2, [0, +1]),
    ("origin",       ["lf_long_distance_origin", "lf_international_arrival"], 4, [0, +1, +1, +1]),   # 1 far only, 2 international only, 3 both
    ("operator_neg", ["lf_commercial_operator", "lf_training_government"], 3, [0, -1, -1]),          # 1 commercial, 2 training/government
]
GROUP_NCODES = [g[2] for g in GROUPS]
GROUP_DIRS = [g[3] for g in GROUPS]


def operator_category_hits(df, ops):
    """For every category in data/ref/operator_categories.csv: boolean array 'this visit matches a pattern of the category'.
    ownOp / registrant_name fall back to each other (for N-registered aircraft the ADS-B 'ownOp' IS the registrant)."""
    own_op = df["ownOp"].fillna(df["faa_registrant_name"]).fillna("")
    reg_name = df["faa_registrant_name"].fillna(df["ownOp"]).fillna("")
    cs = df["callsign"].fillna("").astype(str).str.upper().str.strip()
    cs_prefix = cs.str[:3].where(cs.str.match(r"^[A-Z]{3}\d"), "")      # airline-style call sign 'SWA1234' -> 'SWA'
    typ_reg = df["faa_type_registrant"].fillna("")
    fields = {"ownOp": own_op, "registrant_name": reg_name, "callsign_prefix": cs_prefix, "type_registrant": typ_reg}
    hits = {c: np.zeros(len(df), dtype=bool) for c in ops["category"].unique()}
    for row in ops.itertuples(index=False):
        s = fields[row.match_field]
        hits[row.category] |= s.str.contains(row.pattern, case=False, regex=True, na=False).to_numpy()
    return hits


def compute_lf_votes(df, ops, events):
    """Apply the 14 labeling functions to the training visits (private-capable class, fully observed stay).
    Returns an (n x 14) int8 array of votes, columns in LF_NAMES order."""
    n = len(df)
    V = np.full((n, len(LF_NAMES)), ABSTAIN, dtype=np.int8)
    k = df["k_nights"].to_numpy(float)
    dwell = df["dwell_hours"].to_numpy(float)
    hits = operator_category_hits(df, ops)

    nv_reg = (df["faa_state"] == "NV").to_numpy()
    V[(k >= 1) & (k <= 4) & (dwell >= STAY_MIN_HOURS), LF_COL["lf_stay_1to4_nights"]] = 1
    V[df["arr_dow"].isin(["Thursday", "Friday", "Saturday"]).to_numpy(), LF_COL["lf_thu_sat_arrival"]] = 1
    V[df["type_class"].isin(["longrange_bizjet", "large_bizjet"]).to_numpy(), LF_COL["lf_large_cabin"]] = 1

    cs = df["callsign"].fillna("").astype(str).str.upper().str.strip()
    fractional_callsign = cs.str[:3].isin(FRACTIONAL_CALLSIGNS).to_numpy() & cs.str.match(r"^[A-Z]{3}\d").to_numpy()
    V[hits["fractional_charter"] | fractional_callsign, LF_COL["lf_charter_fractional"]] = 1
    V[hits["individual/trust"], LF_COL["lf_anonymous_owner"]] = 1
    V[hits["casino_operator"], LF_COL["lf_casino_operator_aircraft"]] = 1

    high = events[events["expected_whale_draw"] == "high"]
    event_hit = np.zeros(n, dtype=bool)
    arr_date = df["arr_date"]
    for s, e in zip(high["start_date"], high["end_date"]):
        event_hit |= ((arr_date >= s - pd.Timedelta(days=EVENT_LEAD_DAYS)) & (arr_date <= e)).to_numpy()
    V[event_hit, LF_COL["lf_event_weekend"]] = 1

    V[(df["origin_km"].to_numpy(float) >= FAR_ORIGIN_KM), LF_COL["lf_long_distance_origin"]] = 1
    V[(df["flight_type"] == "Foreign to US").to_numpy(), LF_COL["lf_international_arrival"]] = 1

    V[(k == 0) | (dwell < DAY_TRIP_MAX_HOURS), LF_COL["lf_day_trip"]] = 0
    # a casino operator's own aircraft is registered in Nevada by definition, so that LF stays silent for it
    V[nv_reg & ~hits["casino_operator"], LF_COL["lf_nv_based_registrant"]] = 0
    V[k >= LONG_PARKED_NIGHTS, LF_COL["lf_long_parked"]] = 0
    V[hits["air_tour"] | hits["cargo_feeder"] | hits["airline"] | hits["medical"], LF_COL["lf_commercial_operator"]] = 0
    V[hits["flight_school"] | hits["government_military"] | (df["faa_type_registrant"] == "Government").to_numpy(),
      LF_COL["lf_training_government"]] = 0
    return V


def lf_group_codes(V):
    """Merge LF votes into one categorical code per annotator group (see GROUPS). Returns int array (n x n_groups)."""
    c = lambda name: V[:, LF_COL[name]]
    n = V.shape[0]
    codes = np.zeros((n, len(GROUPS)), dtype=np.int64)
    codes[:, 0] = np.where(c("lf_stay_1to4_nights") == 1, 1, np.where(c("lf_day_trip") == 0, 2,
                                                                        np.where(c("lf_long_parked") == 0, 3, 0)))
    codes[:, 1] = (c("lf_thu_sat_arrival") == 1).astype(int)
    codes[:, 2] = (c("lf_large_cabin") == 1).astype(int)
    reg = np.zeros(n, dtype=np.int64)                    # priority if several fire: casino > charter > Nevada > anonymous
    reg[c("lf_anonymous_owner") == 1] = 2
    reg[c("lf_nv_based_registrant") == 0] = 4
    reg[c("lf_charter_fractional") == 1] = 1
    reg[c("lf_casino_operator_aircraft") == 1] = 3
    codes[:, 3] = reg
    codes[:, 4] = (c("lf_event_weekend") == 1).astype(int)
    codes[:, 5] = (c("lf_long_distance_origin") == 1).astype(int) + 2 * (c("lf_international_arrival") == 1).astype(int)
    codes[:, 6] = np.where(c("lf_commercial_operator") == 0, 1, np.where(c("lf_training_government") == 0, 2, 0))
    return codes


# ====================================================================================================
# 6. DAWID-SKENE LABEL MODEL (EM)
# ====================================================================================================
def dawid_skene(codes, weights, n_iter=DS_MAX_ITER, tol=DS_TOL, alpha=DS_ALPHA, constrain=True, max_log_lr=None, init_q=None):
    """Dawid & Skene (1979) maximum-likelihood label model, fitted with EM, for a binary latent class
    y (1 = casino trip) and G annotators (the LF groups).

    Model:  P(y=1) = pi;  annotator g gives response r in {0..R_g-1} with P(r | y) = theta_g[y, r]
            (a full confusion table per annotator -- code 0 'nothing fired' is an ordinary response, so a weak LF
            that only ever fires one way still gets a proper likelihood ratio);
            annotators are independent given y.
    E-step: q_i = P(y_i=1 | responses) by Bayes' rule.
    M-step: pi and every theta_g re-estimated from the q-weighted counts (Laplace smoothing alpha).

    MONOTONE CONSTRAINT (our addition; the usual 'labeling functions are better than random' assumption of Snorkel):
    a response that an LF was written to vote 'casino trip' may not be LESS likely under 'casino' than under 'not
    casino', and the reverse for 'not casino' votes (GROUPS directions). If the data pull a response the wrong way,
    both of its probabilities are set equal (likelihood ratio 1 = the LF is ignored). Without this, unconstrained EM
    latched onto the strongest cluster in the data (Nevada-registered local aircraft) instead of 'casino trip'.
    Things that were tried and rejected (see the sensitivity table): bounding each annotator's evidence (the EM then no
    longer maximises a likelihood and its prior swings between 0.09 and 0.41 from fold to fold), and one prior per
    window (the latent class collapses onto the event-week labeling function).
    `weights` = visit weights (censoring correction etc.). Returns dict with pi, theta (list of 2 x R_g), q, n_iter, delta
    (the last change; delta >= tol means EM stopped at n_iter steps without converging).
    constrain=False switches the monotone constraint off, max_log_lr bounds the evidence and init_q sets the start
    (all three only for the sensitivity table / stability checks).
    """
    n, G = codes.shape
    w = np.asarray(weights, dtype=float)
    n_codes = [max(int(codes[:, g].max()) + 1, GROUP_NCODES[g]) for g in range(G)]
    # start: more positive than negative hints -> higher q
    hint = np.zeros(n)
    for g in range(G):
        d = np.asarray(GROUP_DIRS[g])
        hint += d[codes[:, g]]
    q = 1.0 / (1.0 + np.exp(-(0.8 * hint - 0.3))) if init_q is None else np.asarray(init_q, dtype=float).copy()

    delta = np.inf
    for it in range(1, n_iter + 1):
        # ---- M-step
        wq1 = w * q
        wq0 = w * (1.0 - q)
        pi = float(np.clip(wq1.sum() / w.sum(), 1e-3, 1 - 1e-3))
        theta = []
        for g in range(G):
            R = n_codes[g]
            c1 = np.bincount(codes[:, g], weights=wq1, minlength=R)
            c0 = np.bincount(codes[:, g], weights=wq0, minlength=R)
            t1 = (c1 + alpha) / (c1.sum() + alpha * R)
            t0 = (c0 + alpha) / (c0.sum() + alpha * R)
            for r in range(1, R):
                d = GROUP_DIRS[g][r]
                if constrain and ((d > 0 and t1[r] < t0[r]) or (d < 0 and t1[r] > t0[r])):
                    t1[r] = t0[r] = (c1[r] + c0[r] + 2 * alpha) / (c1.sum() + c0.sum() + 2 * alpha * R)
            for t in (t1, t0):                               # the 'nothing fired' response takes the remainder
                spec = t[1:].sum()
                if spec > 0.999:
                    t[1:] *= 0.999 / spec
                    spec = 0.999
                t[0] = 1.0 - spec
            theta.append(np.vstack([t0, t1]))
        # ---- E-step
        q_new = _ds_posterior(pi, theta, codes, max_log_lr)
        delta = float(np.abs(q_new - q).max())
        q = q_new
        if delta < tol:
            break
    flipped = False
    if not constrain and np.corrcoef(q, hint)[0, 1] < 0:        # without constraints EM may land on the mirror image
        q, pi, theta, flipped = 1.0 - q, 1.0 - pi, [t[::-1].copy() for t in theta], True
    return {"pi": pi, "theta": theta, "q": q, "n_iter": it, "delta": delta, "flipped": flipped,
            "n_codes": n_codes, "max_log_lr": max_log_lr}


def _ds_posterior(pi, theta, codes, max_log_lr=None):
    """Bayes' rule over the annotators. If a bound is set (max_log_lr, or DS_MAX_LOG_LR) each annotator's evidence is
    limited to |log LR| <= bound; the default is no bound."""
    cap = DS_MAX_LOG_LR if max_log_lr is None else max_log_lr
    log_odds = math.log(pi / (1.0 - pi)) * np.ones(codes.shape[0])
    for g, th in enumerate(theta):
        lr = np.log(th[1]) - np.log(th[0])
        if cap is not None:
            lr = np.clip(lr, -cap, cap)
        log_odds = log_odds + lr[codes[:, g]]
    return 1.0 / (1.0 + np.exp(-np.clip(log_odds, -30, 30)))


def ds_posterior(ds, codes):
    """Posterior P(casino) of new visits under an already fitted label model (used for held-out windows)."""
    return _ds_posterior(ds["pi"], ds["theta"], codes, ds.get("max_log_lr"))


def ds_parameter_table(ds):
    """Tidy table of the fitted label model: P(response | class) for every annotator."""
    code_names = {
        "dwell": ["none", "stay_1to4_nights", "day_trip", "long_parked"],
        "weekend": ["none", "thu_sat_arrival"], "cabin": ["none", "large_cabin"],
        "registry": ["none", "charter_fractional", "anonymous_owner", "casino_operator", "nv_registered"],
        "event": ["none", "event_weekend"],
        "origin": ["none", "long_distance", "international", "long_distance+international"],
        "operator_neg": ["none", "commercial_operator", "training_government"],
    }
    rows = []
    for g, (gname, _lfs, _nc, _dirs) in enumerate(GROUPS):
        th = ds["theta"][g]
        for r in range(th.shape[1]):
            rows.append({"group": gname, "response_code": r, "response": code_names[gname][r],
                         "p_response_given_casino": th[1, r], "p_response_given_not_casino": th[0, r],
                         "likelihood_ratio": th[1, r] / th[0, r],
                         "likelihood_ratio_used": (th[1, r] / th[0, r]) if DS_MAX_LOG_LR is None else
                         math.exp(float(np.clip(math.log(th[1, r] / th[0, r]), -DS_MAX_LOG_LR, DS_MAX_LOG_LR)))})
    return pd.DataFrame(rows)


def lf_summary_table(V, q, w, df):
    """One row per labeling function: how often it fires, on whom, and how it relates to the final label-model posterior."""
    rows = []
    base = float((w * q).sum() / w.sum())
    for j, (name, side, text) in enumerate(LF_TABLE):
        v = V[:, j]
        fire = v != ABSTAIN
        if fire.sum() == 0:
            rows.append({"lf": name, "side": side, "meaning": text, "n_fires": 0})
            continue
        mean_q_fire = float((w[fire] * q[fire]).sum() / w[fire].sum())
        mean_q_quiet = float((w[~fire] * q[~fire]).sum() / max(w[~fire].sum(), 1e-12)) if (~fire).any() else np.nan
        others = np.delete(V, j, axis=1)
        pos_others = (others == 1).sum(axis=1)
        neg_others = (others == 0).sum(axis=1)
        vote = int(1 if side == "pos" else 0)
        # conflict = this LF's vote points one way while the other LFs that fired point only the other way
        conflict = fire & ((vote == 1) & (neg_others > 0) & (pos_others == 0) | (vote == 0) & (pos_others > 0) & (neg_others == 0))
        rows.append({
            "lf": name, "side": side, "meaning": text, "n_fires": int(fire.sum()),
            "coverage": float(fire.mean()), "coverage_weighted": float(w[fire].sum() / w.sum()),
            "coverage_adsb": float(fire[(df["source"] == "adsb").to_numpy()].mean()),
            "coverage_opensky": float(fire[(df["source"] == "opensky").to_numpy()].mean()),
            "mean_posterior_when_fires": mean_q_fire, "mean_posterior_when_silent": mean_q_quiet,
            "base_rate": base,
            "lift_vs_base": mean_q_fire / base if base > 0 else np.nan,
            "conflict_rate": float(conflict[fire].mean()),
        })
    return pd.DataFrame(rows)


def lf_pair_dependence(V, q, w):
    """Conditional-independence check for the label model: weighted correlation between 'LF fired' indicators WITHIN each
    (soft) class. If the independence assumption held, every within-class correlation would be near 0."""
    F = (V != ABSTAIN).astype(float)
    rows = []
    for a, b in itertools.combinations(range(len(LF_NAMES)), 2):
        row = {"lf_a": LF_NAMES[a], "lf_b": LF_NAMES[b]}
        for label, wt in (("casino", w * q), ("not_casino", w * (1.0 - q))):
            sw = wt.sum()
            ma = (wt * F[:, a]).sum() / sw
            mb = (wt * F[:, b]).sum() / sw
            cov = (wt * (F[:, a] - ma) * (F[:, b] - mb)).sum() / sw
            va = (wt * (F[:, a] - ma) ** 2).sum() / sw
            vb = (wt * (F[:, b] - mb) ** 2).sum() / sw
            row[f"corr_within_{label}"] = cov / math.sqrt(va * vb) if va > 1e-12 and vb > 1e-12 else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out["max_abs_corr"] = out[["corr_within_casino", "corr_within_not_casino"]].abs().max(axis=1)
    group_of = {lf: g[0] for g in GROUPS for lf in g[1]}
    out["same_annotator_group"] = [group_of[a] == group_of[b] for a, b in zip(out["lf_a"], out["lf_b"])]
    return out.sort_values("max_abs_corr", ascending=False).reset_index(drop=True)


def label_model_sensitivity(codes, w, train, q_default):
    """Does the label model's answer depend on its two safeguards, or on where EM starts? Refit with other evidence bounds, with
    the monotone constraint switched off (which collapses onto the Nevada-registered local aircraft cluster, see the docstring)
    and from random starts. A random start with a large mean_label_change_vs_default ended in another solution."""
    variants = [("default: monotone constraint, evidence unbounded", {}),
                ("evidence bounded to x3 per annotator", {"max_log_lr": math.log(3.0)}),
                ("evidence bounded to x5 per annotator", {"max_log_lr": math.log(5.0)}),
                ("evidence bounded to x10 per annotator", {"max_log_lr": math.log(10.0)}),
                ("monotone constraint OFF", {"constrain": False})]
    rng = np.random.default_rng(RNG_SEED)
    for k in range(1, N_RANDOM_STARTS + 1):              # every response gets a random weight instead of its written direction
        z = rng.normal(0, 1) + sum(rng.normal(0, 1.5, GROUP_NCODES[g])[codes[:, g]] for g in range(len(GROUPS)))
        variants.append((f"random start {k}", {"init_q": 1.0 / (1.0 + np.exp(-z))}))
    rows = []
    for name, kw in variants:
        ds = dawid_skene(codes, w, **kw)
        q = ds["q"]
        d = train.assign(q=q)
        g = lambda col, lvl: float(np.average(d.loc[d[col] == lvl, "q"], weights=w[(d[col] == lvl).to_numpy()]))
        rows.append({"variant": name, "pi_casino": ds["pi"], "mean_posterior": float(np.average(q, weights=w)),
                     "spearman_vs_default": float(stats.spearmanr(q, q_default)[0]),
                     "mean_q_longrange": g("type_class", "longrange_bizjet"), "mean_q_midsize": g("type_class", "midsize_bizjet"),
                     "mean_q_turboprop": g("type_class", "turboprop"), "mean_q_1_4_nights": g("dwell_bin", "1_4_nights"),
                     "mean_q_same_day": g("dwell_bin", "same_day"), "orientation_flipped": ds["flipped"],
                     "mean_label_change_vs_default": float(np.average(np.abs(q - q_default), weights=w))})
    return pd.DataFrame(rows)


def label_summary_table(train, q, w):
    """Weighted mean label-model posterior by every dimension (what the label model 'believes')."""
    d = train.assign(q=q, w=w)
    rows = []
    for dim in ("type_class", "airport", "arr_dow", "dwell_bin", "flight_type", "source", "window_id"):
        for lvl, g in d.groupby(dim):
            rows.append({"dimension": dim, "level": lvl, "n_visits": len(g), "weight_sum": float(g["w"].sum()),
                         "mean_q_casino": float(np.average(g["q"], weights=g["w"]))})
    return pd.DataFrame(rows)


# ====================================================================================================
# 7. CLASSIFIERS: calibrated logistic + shallow GBM on the features that ALSO exist in the FAA aggregate counts
# ====================================================================================================
FEATURE_COLS = ["airport", "type_class", "arr_dow", "dwell_bin", "flight_type"]
CATEGORIES = [AIRPORTS, PRIVATE_CLASSES, DOWS, DWELL_BINS, FLIGHT_TYPES]


def make_grid():
    """Every combination of the five features for the private-capable classes (3 x 5 x 7 x 3 x 2 = 630 cells)."""
    return pd.DataFrame(list(itertools.product(*CATEGORIES)), columns=FEATURE_COLS)


_GRID = make_grid()
_ONEHOT = OneHotEncoder(categories=CATEGORIES, sparse_output=False, handle_unknown="ignore").fit(_GRID)
_ORDINAL = OrdinalEncoder(categories=CATEGORIES).fit(_GRID)


def design_logit(df):
    return _ONEHOT.transform(df[FEATURE_COLS])


def design_gbm(df):
    return _ORDINAL.transform(df[FEATURE_COLS])


def fit_soft(kind, X, q, w):
    """Fit a classifier on SOFT labels q in [0,1] with visit weights w. Each row is entered twice, once as class 1 with
    weight w*q and once as class 0 with weight w*(1-q) -- the exact cross-entropy for a probabilistic label
    (Snorkel's 'noise-aware' discriminative training, Ratner et al. 2017)."""
    check_array_budget(2 * X.shape[0], X.shape[1], f"soft-label design matrix ({kind})")
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(len(q)), np.zeros(len(q))]
    w2 = np.r_[w * q, w * (1.0 - q)]
    keep = w2 > 1e-12
    if kind == "logit":
        est = LogisticRegression(C=LOGIT_C, max_iter=3000)
    else:
        est = HistGradientBoostingClassifier(**GBM_PARAMS)
    est.fit(X2[keep], y2[keep], sample_weight=w2[keep])
    return est


def predict_soft(est, X):
    return est.predict_proba(X)[:, 1]


class PlattCalibrator:
    """Sigmoid recalibration  p -> sigmoid(a * logit(p) + b)  (Platt 1999) fitted on soft labels. Two parameters only,
    so it cannot overfit and keeps the propensity surface smooth."""

    def fit(self, p, q, w):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        X2 = np.vstack([z, z])
        y2 = np.r_[np.ones(len(q)), np.zeros(len(q))]
        w2 = np.r_[w * q, w * (1.0 - q)]
        keep = w2 > 1e-12
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(X2[keep], y2[keep], sample_weight=w2[keep])
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))


def fit_calibrator(p_raw, q, w, kind=None):
    """Recalibration map fitted on OUT-OF-SAMPLE predictions: Platt sigmoid (default) or isotonic regression
    (Zadrozny & Elkan 2002)."""
    kind = kind or CALIBRATOR
    if kind == "platt":
        return PlattCalibrator().fit(p_raw, q, w)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_raw, q, sample_weight=w)
    return iso


def apriori_prob(df):
    """The unlearned propensity (see the APRIORI_* constants). df needs the five feature columns."""
    p = (df["type_class"].map(APRIORI_CLASS).fillna(0.0).to_numpy(float)
         * df["arr_dow"].map(APRIORI_DOW).to_numpy(float)
         * df["dwell_bin"].map(APRIORI_BIN).to_numpy(float)
         * np.where(df["flight_type"] == "Foreign to US", APRIORI_FOREIGN, 1.0)
         * df["airport"].map(APRIORI_AIRPORT).to_numpy(float))
    return np.clip(p, 0.0, 0.95)


# ====================================================================================================
# 8. SCORES (soft labels are the 'truth' the classifier is graded against -- no real ground truth exists)
# ====================================================================================================
def reliability_bins(p, q, w, n_bins=N_RELIABILITY_BINS):
    """Weighted reliability table: for equal-width bins of predicted p, the mean prediction vs the mean soft label."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        W = w[m].sum()
        rows.append({"bin": b, "p_lo": edges[b], "p_hi": edges[b + 1], "n": int(m.sum()), "weight": float(W),
                     "mean_pred": float((w[m] * p[m]).sum() / W), "mean_label": float((w[m] * q[m]).sum() / W)})
    return pd.DataFrame(rows)


def score_block(p, q, w):
    """Brier score against the soft label (and against the hard label q >= 0.5), cross-entropy, AUC for hard labels,
    expected calibration error (Naeini et al. 2015) and the mean prediction vs mean label (calibration-in-the-large)."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    q = np.asarray(q, float)
    w = np.asarray(w, float)
    W = w.sum()
    hard = (q >= 0.5).astype(float)
    out = {
        "n_rows": int(len(p)), "n_eff": kish_n_eff(w),
        "mean_label": float((w * q).sum() / W), "mean_pred": float((w * p).sum() / W),
        "brier_soft": float((w * (p - q) ** 2).sum() / W),
        "brier_hard": float((w * (p - hard) ** 2).sum() / W),
        "logloss_soft": float(-(w * (q * np.log(p) + (1 - q) * np.log(1 - p))).sum() / W),
    }
    out["auc_hard"] = float(roc_auc_score(hard, p, sample_weight=w)) if len(np.unique(hard)) == 2 else np.nan
    rb = reliability_bins(p, q, w)
    out["ece"] = float((rb["weight"] / rb["weight"].sum() * (rb["mean_pred"] - rb["mean_label"]).abs()).sum())
    return out


# ====================================================================================================
# 9. LEAVE-ONE-WINDOW-OUT VALIDATION (11 week-blocks)
# ====================================================================================================
PRED_COLS = ["q_fold", "logit_raw", "logit_cal", "gbm_raw", "gbm_cal", "ens", "const", "class_mean", "apriori"]


def fit_fold(tr, te, train, codes, X, w, grid_X):
    """One validation fold. Fit the label model, both classifiers and their recalibration maps on the rows `tr` only
    (the maps use an INNER leave-one-window-out pass over the training windows) and predict the rows `te`.
    Nothing about the held-out rows is used for fitting. Also returns the fold's propensity grid (for jackknife SEs)."""
    wid = train["window_id"].to_numpy()
    ds = dawid_skene(codes[tr], w[tr])
    q_tr = ds["q"]
    q_te = ds_posterior(ds, codes[te])
    out = {"q_fold": q_te, "ds": ds}
    tr_idx = np.flatnonzero(tr)
    inner = wid[tr_idx]
    for kind in ("logit", "gbm"):
        est = fit_soft(kind, X[kind][tr], q_tr, w[tr])
        raw_te = predict_soft(est, X[kind][te])
        p_in = np.zeros(len(tr_idx))
        for u in np.unique(inner):
            m_u = inner == u
            est_u = fit_soft(kind, X[kind][tr_idx[~m_u]], q_tr[~m_u], w[tr_idx[~m_u]])
            p_in[m_u] = predict_soft(est_u, X[kind][tr_idx[m_u]])
        cal = fit_calibrator(p_in, q_tr, w[tr_idx])
        out[f"{kind}_raw"] = raw_te
        out[f"{kind}_cal"] = cal.predict(raw_te)
        out[f"grid_{kind}"] = cal.predict(predict_soft(est, grid_X[kind]))
    out["ens"] = 0.5 * (out["logit_cal"] + out["gbm_cal"])
    out["grid_ens"] = 0.5 * (out["grid_logit"] + out["grid_gbm"])
    # baselines that never see the held-out rows
    q_mean = float((w[tr] * q_tr).sum() / w[tr].sum())
    out["const"] = np.full(te.sum(), q_mean)
    cls = train["type_class"].to_numpy()
    cm = {}
    for c in PRIVATE_CLASSES:
        m = cls[tr] == c
        cm[c] = float((w[tr][m] * q_tr[m]).sum() / w[tr][m].sum()) if m.any() else q_mean
    out["class_mean"] = pd.Series(cls[te]).map(cm).to_numpy()
    out["apriori"] = apriori_prob(train[te])
    return out


def run_lowo(train, codes, X1, X2, w, log_prefix="  "):
    """Leave-one-window-out over the 11 week-blocks, plus one extra fold that holds out W4 and P5 TOGETHER (they are the
    same calendar week seen by two sources, so holding out only one of them is optimistic).
    Returns (out-of-sample predictions DataFrame, per-fold label-model summaries, jackknife grid matrix, extra-fold
    predictions DataFrame)."""
    windows = sorted(train["window_id"].unique())
    wid = train["window_id"].to_numpy()
    X = {"logit": X1, "gbm": X2}
    grid_X = {"logit": design_logit(_GRID), "gbm": design_gbm(_GRID)}
    pred = pd.DataFrame(np.nan, index=train.index, columns=PRED_COLS)
    folds, grids = [], []
    for wi, hold in enumerate(windows, 1):
        te = wid == hold
        o = fit_fold(~te, te, train, codes, X, w, grid_X)
        for c in PRED_COLS:
            pred.loc[te, c] = o[c]
        grids.append(o["grid_ens"])
        folds.append({"held_out": hold, "pi_casino": o["ds"]["pi"], "ds_iterations": o["ds"]["n_iter"]})
        say(f"{log_prefix}fold {wi:2d}/{len(windows)} held out {hold:22s} n={te.sum():5d}  "
            f"brier(ens)={score_block(o['ens'], o['q_fold'], w[te])['brier_soft']:.4f}")
    # extra fold: both July-2024 windows out together
    pair = np.isin(wid, list(WEEK_SHARE))
    o = fit_fold(~pair, pair, train, codes, X, w, grid_X)
    extra = pd.DataFrame({c: o[c] for c in PRED_COLS}, index=train.index[pair])
    say(f"{log_prefix}extra fold: W4 + P5 (same calendar week) held out together  n={pair.sum():5d}  "
        f"brier(ens)={score_block(o['ens'], o['q_fold'], w[pair])['brier_soft']:.4f}")
    return pred, folds, np.vstack(grids), extra


def fold_label_change(train, pred, extra, q_all, w):
    """Weighted mean |label of the fold's own label model - all-weeks label| over the held-out visits, for every fold of
    run_lowo. A large value = without that week EM settled on another meaning of 'casino trip'."""
    wid = train["window_id"].to_numpy()
    mean_change = lambda q, held: float(np.average(np.abs(q.to_numpy() - q_all[held]), weights=w[held]))
    change = {h: mean_change(pred.loc[wid == h, "q_fold"], wid == h) for h in sorted(set(wid))}
    change["W4+P5_together"] = mean_change(extra["q_fold"], np.isin(wid, list(WEEK_SHARE)))
    return change


MODEL_NAMES = ["logit_raw", "logit_cal", "gbm_raw", "gbm_cal", "ens", "const", "class_mean", "apriori"]


def _score_rows(label, pred, w, rows):
    q = pred["q_fold"].to_numpy()
    base = score_block(pred["const"].to_numpy(), q, w)["brier_soft"]
    for name in MODEL_NAMES:
        s = score_block(pred[name].to_numpy(), q, w)
        s.update({"window_id": label, "model": name,
                  "brier_skill_vs_const": 1.0 - s["brier_soft"] / base if base > 0 else np.nan,
                  "twin_window_in_training": label in WEEK_SHARE})
        rows.append(s)


def lowo_tables(train, pred, extra, w):
    """Per-window, pooled and grouped-fold score tables from the out-of-sample predictions."""
    wid = train["window_id"].to_numpy()
    rows = []
    for hold in sorted(train["window_id"].unique()):
        m = wid == hold
        _score_rows(hold, pred[m], w[m], rows)
    _score_rows("POOLED", pred, w, rows)
    w_extra = w[train.index.get_indexer(extra.index)]
    _score_rows("W4+P5_together", extra, w_extra, rows)
    out = pd.DataFrame(rows)
    first = ["window_id", "model", "n_rows", "n_eff", "mean_label", "mean_pred", "brier_soft", "brier_skill_vs_const",
             "brier_hard", "logloss_soft", "auc_hard", "ece", "twin_window_in_training"]
    return out[first]


def calibration_table(pred, w):
    q = pred["q_fold"].to_numpy()
    frames = []
    for name in ["logit_raw", "logit_cal", "gbm_raw", "gbm_cal", "ens"]:
        rb = reliability_bins(pred[name].to_numpy(), q, w)
        rb.insert(0, "model", name)
        frames.append(rb)
    return pd.concat(frames, ignore_index=True)


# ====================================================================================================
# 10. PROPENSITY TABLES (learned + a priori) and their marginals
# ====================================================================================================
def fit_final_models(X1, X2, w, pred, ds):
    """Final classifiers on ALL 11 windows (soft labels = the all-window label model's posterior). Calibration maps come
    from the out-of-sample LOWO predictions, so a map never saw the data of the window it corrects."""
    q = ds["q"]
    est = {"logit": fit_soft("logit", X1, q, w), "gbm": fit_soft("gbm", X2, q, w)}
    cal = {k: fit_calibrator(pred[f"{k}_raw"].to_numpy(), pred["q_fold"].to_numpy(), w) for k in ("logit", "gbm")}
    return est, cal


def predict_grid(grid, est, cal, jack_grids):
    """Learned propensity on a feature grid: calibrated logistic, calibrated GBM and their average (the one we use).
    `jack_grids` = the 11 fold-wise grids of the average; their delete-one-window jackknife standard error says how
    much the propensity moves when a whole sample week is left out."""
    out = grid.copy()
    p_logit = cal["logit"].predict(predict_soft(est["logit"], design_logit(grid)))
    p_gbm = cal["gbm"].predict(predict_soft(est["gbm"], design_gbm(grid)))
    out["p_logit"] = p_logit
    out["p_gbm"] = p_gbm
    out["p_casino"] = 0.5 * (p_logit + p_gbm)
    n = jack_grids.shape[0]
    out["p_casino_jackknife_se"] = np.sqrt((n - 1) / n * ((jack_grids - jack_grids.mean(axis=0)) ** 2).sum(axis=0))
    return out


def sample_bin_shares(train, w):
    """Share of arrivals in each dwell bin by airport x class from the weighted visits, shrunk toward the class average
    with SHRINK_M pseudo-visits (HND/VGT jets have few visits). Used to average the bin-specific propensity into a
    type-level propensity."""
    d = train.assign(w=w)
    cell = d.pivot_table(index=["airport", "type_class"], columns="dwell_bin", values="w", aggfunc="sum", fill_value=0.0)
    cell = cell.reindex(columns=DWELL_BINS, fill_value=0.0)
    cls = d.pivot_table(index="type_class", columns="dwell_bin", values="w", aggfunc="sum", fill_value=0.0).reindex(columns=DWELL_BINS, fill_value=0.0)
    cls_share = cls.div(cls.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(DWELL_BINS))
    rows = []
    for a, c in itertools.product(AIRPORTS, PRIVATE_CLASSES):
        W = cell.loc[(a, c)].to_numpy() if (a, c) in cell.index else np.zeros(len(DWELL_BINS))
        base = cls_share.loc[c].to_numpy() if c in cls_share.index else np.full(len(DWELL_BINS), 1.0 / len(DWELL_BINS))
        share = (W + SHRINK_M * base) / (W.sum() + SHRINK_M)
        row = {"airport": a, "type_class": c, "weight_sum": float(W.sum())}
        row.update({f"share_{b}": float(s) for b, s in zip(DWELL_BINS, share)})
        rows.append(row)
    return pd.DataFrame(rows)


def propensity_tables(train, w, grid_pred):
    """Learned full grid (+ gated classes at 0), a-priori grid, and the bin-averaged ('type-level') marginal."""
    cnt = train.groupby(FEATURE_COLS).agg(n_train_visits=("w", "size"), weight_sum=("w", "sum")).reset_index()
    full = grid_pred.merge(cnt, on=FEATURE_COLS, how="left")
    full["n_train_visits"] = full["n_train_visits"].fillna(0).astype(int)
    full["weight_sum"] = full["weight_sum"].fillna(0.0)
    full["gated_rule"] = False
    # gated classes: propensity 0 by rule (one row per airport x class x dow x flight type x bin, same grid shape)
    gated = pd.DataFrame(list(itertools.product(AIRPORTS, GATED_CLASSES, DOWS, DWELL_BINS, FLIGHT_TYPES)), columns=FEATURE_COLS)
    for c in ("p_logit", "p_gbm", "p_casino", "p_casino_jackknife_se"):
        gated[c] = 0.0
    gated["n_train_visits"] = 0
    gated["weight_sum"] = 0.0
    gated["gated_rule"] = True
    learned = pd.concat([full, gated], ignore_index=True)

    apr = learned[FEATURE_COLS + ["gated_rule"]].copy()
    apr["p_apriori"] = apriori_prob(apr)

    shares = sample_bin_shares(train, w)
    m = grid_pred.merge(shares, on=["airport", "type_class"])
    m["p_apriori_cell"] = apriori_prob(m)
    marg = []
    for keys, g in m.groupby(["airport", "type_class", "arr_dow", "flight_type"]):
        sh = np.array([g[f"share_{b}"].iloc[0] for b in DWELL_BINS])
        gi = g.set_index("dwell_bin").loc[DWELL_BINS]
        p_l = gi["p_casino"].to_numpy()
        p_a = gi["p_apriori_cell"].to_numpy()
        marg.append({"airport": keys[0], "type_class": keys[1], "arr_dow": keys[2], "flight_type": keys[3],
                     "p_marginal_learned": float((sh * p_l).sum()),
                     "p_1_4_nights_learned": float(p_l[DWELL_BINS.index("1_4_nights")]),
                     "p_marginal_apriori_fixedmix": float(sum(APRIORI_BIN_SHARES[b] * p_a[i] for i, b in enumerate(DWELL_BINS))),
                     "p_1_4_nights_apriori": float(p_a[DWELL_BINS.index("1_4_nights")]),
                     **{f"share_{b}": float(sh[i]) for i, b in enumerate(DWELL_BINS)}})
    return learned, apr, pd.DataFrame(marg), shares


# ====================================================================================================
# 11. MONTHLY CASINO-JET INDEX FROM THE FAA TFMSC DAILY ARRIVAL COUNTS
# ====================================================================================================
INDEX_FAMILIES = {
    # family name -> (propensity column in the marginal table, uses the dwell model's multi-night share?)
    "casino_jet_index":                    ("p_marginal_learned", False),
    "casino_jet_index_multinight":         ("p_1_4_nights_learned", True),
    "casino_jet_index_apriori":            ("p_marginal_apriori_fixedmix", False),
    "casino_jet_index_apriori_multinight": ("p_1_4_nights_apriori", True),
}


def load_tfmsc_private_arrivals():
    """FAA TFMSC daily arrivals (data/tfmsc_daily_by_class.parquet) of the private-capable classes, one row per
    date x airport x flight type x class. Only the needed columns are read."""
    t = pd.read_parquet(TFMSC_DAILY_PARQUET, columns=["date", "airport", "flight_type", "type_class", "arrivals"])
    t = t[t["type_class"].isin(PRIVATE_CLASSES) & (t["arrivals"] > 0) & t["airport"].isin(AIRPORTS)]
    t = t.groupby(["date", "airport", "flight_type", "type_class"], as_index=False)["arrivals"].sum()
    check_array_budget(len(t), 12, "TFMSC daily private arrivals")
    t["arr_dow"] = t["date"].dt.day_name()          # TFMSC counts by local calendar day (checked against ADS-B)
    t["month"] = t["date"].dt.to_period("M")
    return t


def complete_months(tfmsc_path=TFMSC_DAILY_PARQUET):
    """Months for which the TFMSC file has every calendar day (the last month is only one day long)."""
    d = pd.read_parquet(tfmsc_path, columns=["date"])["date"].drop_duplicates()
    per = d.dt.to_period("M")
    days = d.groupby(per).nunique()
    dim = pd.Series(days.index.days_in_month, index=days.index)
    return set(days.index[days == dim])


def dwell_multinight_shares():
    """Dwell-model share of arrivals that stay 1-4 nights (est_share_1to4_nights) by month x airport x class, from
    data/dwell/dwell_features_monthly.csv. That file starts in 2016 (the 2015 fit has no earlier year), so 2015 months
    reuse the 2016 values (flagged 'backfilled_from_2016' in the index file)."""
    f = pd.read_csv(DWELL_FEATURES_CSV, usecols=["month", "airport", "type_class", "est_share_1to4_nights"])
    f = f[f["airport"].isin(AIRPORTS) & f["type_class"].isin(PRIVATE_CLASSES)]
    f["month"] = pd.PeriodIndex(f["month"], freq="M")
    first_year = f[f["month"].dt.year == f["month"].dt.year.min()]
    back = []
    for m in pd.period_range("2015-01", "2015-12", freq="M"):
        b = first_year[first_year["month"].dt.month == m.month].copy()
        b["month"] = m
        back.append(b)
    return pd.concat([pd.concat(back, ignore_index=True), f], ignore_index=True)


def build_index(tfmsc, marg, share14, md):
    """Monthly index = sum over days of  arrivals x propensity.  Four families (learned / a priori x total / multi-night).
      total      : propensity averaged over the dwell bins with FIXED weights (learned: the sample's own bin mix;
                   a priori: a fixed 45/45/10 mix) -> 'type-level propensity x counts' (available 2015+).
      multinight : arrivals x (dwell-model share of 1-4-night stays, from the FAA counts alone) x propensity of the
                   1-4-night bin -> 'expected multi-night casino arrivals' (available 2016+, 2015 backfilled).
    yoy = % change vs the same month a year earlier; *_excess_natl = yoy - natl_control_yoy (OPSNET national control).
    The dwell model is fitted again every year, so its shares, and with them the multi-night LEVEL, step each January even when
    stay lengths never change. The multi-night yoy of month t therefore weights BOTH months with the shares of t's own year
    (known at t); it is not level(t) / level(t-12)."""
    d = tfmsc.merge(marg, on=["airport", "type_class", "arr_dow", "flight_type"], how="left", validate="m:1")
    s14 = share14.rename(columns={"est_share_1to4_nights": "s14"})
    d = d.merge(s14, on=["month", "airport", "type_class"], how="left")
    s14_next = s14.assign(month=s14["month"] - 12).rename(columns={"s14": "s14_next_year"})      # share of the same month one year LATER
    d = d.merge(s14_next, on=["month", "airport", "type_class"], how="left")
    missing = d["p_marginal_learned"].isna().sum()
    if missing:
        raise ValueError(f"{missing} TFMSC rows have no propensity (grid mismatch)")
    levels, base_levels = {}, {}                # base_levels = the same month as the base of next year's yoy
    for fam, (pcol, uses_dwell) in INDEX_FAMILIES.items():
        contrib = d["arrivals"] * d[pcol]
        levels[fam] = (contrib * (d["s14"] if uses_dwell else 1.0)).groupby(d["month"]).sum(min_count=1)
        base_levels[fam] = (contrib * (d["s14_next_year"] if uses_dwell else 1.0)).groupby(d["month"]).sum(min_count=1)
    lv = pd.DataFrame(levels)
    # multi-night rows without a dwell-model share (a class absent from the dwell file in some month) stay NaN
    full = pd.period_range(lv.index.min(), lv.index.max(), freq="M")
    lv = lv.reindex(full)
    base = pd.DataFrame(base_levels).reindex(full)
    out = pd.DataFrame(index=full)
    ncy = md["natl_control_yoy"].reindex(full)
    for fam in INDEX_FAMILIES:
        out[fam] = lv[fam]
        out[f"{fam}_yoy"] = (lv[fam] / base[fam].shift(12) - 1.0) * 100.0
        out[f"{fam}_excess_natl"] = out[f"{fam}_yoy"] - ncy
    # extra detail for plots / audit: unweighted private-jet arrivals
    out["raw_private_arrivals"] = d.groupby("month")["arrivals"].sum().reindex(full)
    out["raw_bizjet_arrivals"] = d[d["type_class"] != "turboprop"].groupby("month")["arrivals"].sum().reindex(full)
    return out


def lookahead_labels(months, in_sample_months, first_window_start, last_window_end):
    """Plain-text caveat per month: how much of the learned weights' training data lies AFTER the month."""
    labels = []
    for m in months:
        if m.end_time < first_window_start:
            labels.append("lookahead_full")                # every training window is in the future of this month
        elif m.start_time > last_window_end:
            labels.append("after_training_clean")          # weights learned only from the past
        elif m in in_sample_months:
            labels.append("in_sample_month")               # the month contains a training window
        else:
            labels.append("lookahead_partial")             # some training windows are later than this month
    return labels


def public_dates(months, md):
    """Earliest date each monthly value could be known: TFMSC 'live' timing (same convention src/step5 uses for the other
    TFMSC series); excess columns also wait for the OPSNET national control."""
    live = pd.to_datetime(md["tfmsc_live_public"]).reindex(months)
    ops = pd.to_datetime(md["opsnet_public"]).reindex(months)
    return live, pd.concat([live, ops], axis=1).max(axis=1)


def write_index_files(idx, md, win):
    """casino_jet_index_monthly.csv (what src/step5 picks up: numeric columns + <col>__public + TEXT caveats only) and
    casino_jet_index_detail_monthly.csv (raw counts etc.; never read by the sweep). `win` has one row per training
    window with naive Timestamps win_start / win_end (end = first instant AFTER the window)."""
    months = idx.index
    first_start = win["win_start"].min()
    last_end = win["win_end"].max()
    in_sample = set()
    for ws, we in zip(win["win_start"], win["win_end"]):
        in_sample.add(pd.Period(ws, "M"))
        in_sample.add(pd.Period(we - pd.Timedelta(days=1), "M"))
    live, live_ops = public_dates(months, md)

    lean = pd.DataFrame({"month": months.astype(str)})
    for fam in INDEX_FAMILIES:
        for suffix, pub in (("", live), ("_yoy", live), ("_excess_natl", live_ops)):
            col = f"{fam}{suffix}"
            lean[col] = idx[col].to_numpy()
            lean[f"{col}__public"] = pub.dt.strftime("%Y-%m-%d").to_numpy()
    lean["period"] = np.where(live.to_numpy() <= np.datetime64(DEV_END), "dev", "holdout")   # dev = already public on 2024-12-31
    lean["lookahead_flag"] = lookahead_labels(months, in_sample, first_start, last_end)
    lean["weights_note"] = np.where(lean["lookahead_flag"] == "after_training_clean", "learned_weights_from_past_only",
                                    "learned_weights_use_later_windows_see_lookahead_flag")
    lean["dwell_share_note"] = np.where(months.year == 2015, "backfilled_from_2016", "prior_year_fit")
    lean["apriori_note"] = "apriori_columns_never_use_the_samples"
    lean.to_csv(CP_DIR / "casino_jet_index_monthly.csv", index=False)

    detail = pd.DataFrame({"month": months.astype(str), "raw_private_arrivals": idx["raw_private_arrivals"].to_numpy(),
                           "raw_bizjet_arrivals": idx["raw_bizjet_arrivals"].to_numpy()})
    for fam in INDEX_FAMILIES:
        detail[f"{fam}_share_of_private_arrivals"] = (idx[fam] / idx["raw_private_arrivals"]).to_numpy()
    detail["training_windows_after_month"] = [int((win["win_start"] > m.end_time).sum()) for m in months]
    detail["training_windows_total"] = len(win)
    detail.to_csv(CP_DIR / "casino_jet_index_detail_monthly.csv", index=False)
    return lean, detail


# ====================================================================================================
# 12. SANITY CORRELATIONS (descriptive only; dev months, COVID months removed)
# ====================================================================================================
def sanity_correlations(idx, md):
    """Pearson / Spearman correlation of the index (yoy and excess) with the gaming handle growth rates. Dev months only:
    the month's NGCB release must be on/before 2024-12-31 (D20), COVID months 2020-03..2022-06 dropped; a second sample
    also drops the COVID base-effect months (D21). Baselines = the existing aviation columns of model_data.csv.
    The p-values assume independent months and are too small (see SANITY CORRELATIONS in the module docstring)."""
    targets = ["bacc_handle_yoy", "slot_handle_yoy", "strip_total_win_yoy"]
    signals = {}
    for fam in INDEX_FAMILIES:
        kind = "apriori" if "apriori" in fam else "learned"
        for suffix in ("_yoy", "_excess_natl"):
            signals[f"{fam}{suffix}"] = (idx[f"{fam}{suffix}"], kind)
    for col in ("excess_natl", "bizjet_excess_natl", "longrange_excess_natl", "bizjet_yoy"):
        signals[col] = (md[col].reindex(idx.index), "baseline")
    dev = pd.to_datetime(md["ngcb_public"]) <= DEV_END_TS
    covid = md["covid_flag"] == 1
    base = md["covid_base_flag"] == 1
    samples = {"primary": dev & ~covid, "skip_covid_base": dev & ~covid & ~base}
    rows = []
    for sname, mask in samples.items():
        for sig, (s, kind) in signals.items():
            for tgt in targets:
                for lead in (0, 1):                      # lead 1: the jets signal of month t-1 vs the print of month t
                    x = s.shift(lead).reindex(md.index)
                    y = md[tgt]
                    ok = mask & x.notna() & y.notna()
                    if ok.sum() < 12:
                        continue
                    xr, yr = x[ok].to_numpy(float), y[ok].to_numpy(float)
                    pr, pp = stats.pearsonr(xr, yr)
                    sr, sp = stats.spearmanr(xr, yr)
                    rows.append({"sample": sname, "signal": sig, "weights": kind, "target": tgt, "lead_months": lead,
                                 "n": int(ok.sum()), "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
    out = pd.DataFrame(rows)
    out["p_values_assume_independent_months"] = (f"too small: yearly changes persist from month to month; {len(out)} correlations "
                                                 "tested, not corrected for that number")
    return out


def paired_bootstrap_vs_baseline(idx, md, n_boot=2000, block=6, seed=RNG_SEED):
    """Is a casino index really more correlated with the gaming print than the existing aviation columns? Paired moving-
    block bootstrap (block of 6 months, circular; Kunsch 1989) over the development months: difference of the Pearson
    correlations of two signals with the same target, same months. Descriptive; the COVID gap is ignored when blocks
    are cut (months are taken in calendar order). The interval is too narrow: the blocks are shorter than the 12 months that
    link two yearly changes (see SANITY CORRELATIONS in the module docstring)."""
    rng = np.random.default_rng(seed)
    dev = pd.to_datetime(md["ngcb_public"]) <= DEV_END_TS
    mask = dev & (md["covid_flag"] == 0)
    sigs = [f"{f}_excess_natl" for f in INDEX_FAMILIES]
    bases = ["longrange_excess_natl", "bizjet_excess_natl"]
    targets = ["bacc_handle_yoy", "slot_handle_yoy", "strip_total_win_yoy"]

    def corr_rows(A, B):
        A = A - A.mean(axis=1, keepdims=True)
        B = B - B.mean(axis=1, keepdims=True)
        return (A * B).sum(axis=1) / np.sqrt((A ** 2).sum(axis=1) * (B ** 2).sum(axis=1))

    rows = []
    for tgt in targets:
        for s in sigs:
            for b in bases:
                x = idx[s].reindex(md.index)
                z = md[b]
                y = md[tgt]
                ok = mask & x.notna() & z.notna() & y.notna()
                xs, zs, ys = x[ok].to_numpy(float), z[ok].to_numpy(float), y[ok].to_numpy(float)
                n = len(xs)
                n_blocks = int(np.ceil(n / block))
                starts = rng.integers(0, n, size=(n_boot, n_blocks))
                ix = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
                diff = corr_rows(xs[ix], ys[ix]) - corr_rows(zs[ix], ys[ix])
                r_s = float(np.corrcoef(xs, ys)[0, 1])
                r_b = float(np.corrcoef(zs, ys)[0, 1])
                rows.append({"signal": s, "weights": "apriori" if "apriori" in s else "learned", "baseline": b, "target": tgt,
                             "n": n, "r_signal": r_s, "r_baseline": r_b, "diff": r_s - r_b,
                             "diff_ci_lo": float(np.percentile(diff, 2.5)), "diff_ci_hi": float(np.percentile(diff, 97.5)),
                             "share_of_resamples_signal_higher": float((diff > 0).mean())})
    out = pd.DataFrame(rows)
    out[f"ci_assumes_independent_{block}_month_blocks"] = (f"too narrow: yearly changes persist longer than that; {len(out)} pairs "
                                                           "tested, not corrected for that number")
    return out


def propensity_compare(learned, apr, marg, tfmsc):
    """Mean propensity by class: plain mean over the grid, and weighted by the real 2019 TFMSC arrival mix (what the index
    actually sees). The ratio to the midsize jets shows how steeply each weighting favours big-cabin aircraft."""
    t19 = tfmsc[tfmsc["date"].dt.year == 2019].groupby(["airport", "type_class", "arr_dow", "flight_type"], as_index=False)["arrivals"].sum()
    t19 = t19.merge(marg, on=["airport", "type_class", "arr_dow", "flight_type"], how="left")
    rows = []
    for c in PRIVATE_CLASSES:
        g = t19[t19["type_class"] == c]
        rows.append({"type_class": c,
                     "learned_grid_mean": float(learned.loc[(learned["type_class"] == c), "p_casino"].mean()),
                     "apriori_grid_mean": float(apr.loc[(apr["type_class"] == c), "p_apriori"].mean()),
                     "learned_arrival_weighted": float((g["arrivals"] * g["p_marginal_learned"]).sum() / g["arrivals"].sum()),
                     "apriori_arrival_weighted": float((g["arrivals"] * g["p_marginal_apriori_fixedmix"]).sum() / g["arrivals"].sum()),
                     "tfmsc_arrivals_2019": int(g["arrivals"].sum())})
    out = pd.DataFrame(rows)
    mid = out.loc[out["type_class"] == "midsize_bizjet"].iloc[0]
    out["learned_ratio_to_midsize"] = out["learned_arrival_weighted"] / mid["learned_arrival_weighted"]
    out["apriori_ratio_to_midsize"] = out["apriori_arrival_weighted"] / mid["apriori_arrival_weighted"]
    return out


# ====================================================================================================
# 13. DWELL MODEL vs EMPIRICAL (ADS-B + OpenSky) DWELL SHARES
# ====================================================================================================
def model_bin_shares(params, year, airport, cls):
    """Dwell model shares for the three bins from data/dwell/dwell_params.csv (fit through end of year-1).
    An 8-day window can only show stays shorter than 8 days, so the comparable model shares are the ones CONDITIONAL on
    k <= 7 days: p_0 | p_1..p_4 | p_5..p_7, each divided by their sum. The unconditional shares (the last bin also holds
    p_8..p_14 and the long-stay tail) are returned too."""
    r = params[(params["year"] == year) & (params["airport"] == airport) & (params["type_class"] == cls)]
    if r.empty:
        return None
    r = r.iloc[0]
    p0 = float(r["p_0"])
    p14 = float(sum(r[f"p_{k}"] for k in range(1, 5)))
    p57 = float(sum(r[f"p_{k}"] for k in range(5, 8)))
    visible = p0 + p14 + p57
    se0 = float(r["se_p_0"])
    se14 = float(math.sqrt(sum(r[f"se_p_{k}"] ** 2 for k in range(1, 5))))     # ignores the covariance between lags
    return {"same_day": p0 / visible, "1_4_nights": p14 / visible, "5plus_nights": p57 / visible,
            "uncond_same_day": p0, "uncond_1_4_nights": p14, "uncond_5plus_nights": max(0.0, 1.0 - p0 - p14),
            "se_same_day": se0 / visible, "se_1_4_nights": se14 / visible, "insufficient": bool(r["insufficient_data"])}


def dwell_comparison(vt, params):
    """Compare the dwell model's bin shares with the censoring-corrected empirical shares of the real visits.
    Cells = window x airport x class. Empirical share = sum of IPCW weights of the complete visits in the bin /
    sum of weights; model share = dwell-model value for the fit year of the window (data through year-1, i.e. the
    model has never seen that window), conditional on a stay under 8 days (see model_bin_shares). The long bin
    (5+ nights) is only weakly identified: an 8-day window shows few stays longer than 5 days. Rows are then pooled by
    source and by window."""
    d = vt[vt["keep"] & vt["complete"] & vt["type_class"].isin(PRIVATE_CLASSES) & (vt["dwell_bin"] != "")].copy()
    d["wc"] = d["w_ipcw"] * d["w_cov"]                        # NOT the same-week 0.5: each window is compared on its own
    d["year"] = d["win_start"].dt.year
    arrivals = vt[vt["keep"] & vt["arrival_observed"] & vt["type_class"].isin(PRIVATE_CLASSES)]
    n_arr = arrivals.groupby(["window_id", "airport", "type_class"]).size().rename("n_arrivals_observed")
    n_cens = arrivals.assign(censored=~arrivals["complete"]).groupby(["window_id", "airport", "type_class"])["censored"].mean().rename("share_right_censored")
    cell_rows = []
    for (wid, a, c), g in d.groupby(["window_id", "airport", "type_class"]):
        W = g["wc"].sum()
        m = model_bin_shares(params, int(g["year"].iloc[0]), a, c)
        if m is None or W <= 0:
            continue
        row = {"source": g["source"].iloc[0], "window_id": wid, "airport": a, "type_class": c, "n_complete": len(g),
               "w_sum": W, "w2_sum": float((g["wc"] ** 2).sum()), "fit_year": int(g["year"].iloc[0])}
        for b in DWELL_BINS:
            row[f"emp_{b}"] = float(g.loc[g["dwell_bin"] == b, "wc"].sum() / W)
            row[f"model_{b}"] = m[b]
            row[f"model_uncond_{b}"] = m[f"uncond_{b}"]
        row["se_model_same_day"] = m["se_same_day"]
        row["se_model_1_4_nights"] = m["se_1_4_nights"]
        cell_rows.append(row)
    cells = pd.DataFrame(cell_rows).merge(n_arr.reset_index(), on=["window_id", "airport", "type_class"], how="left") \
                                   .merge(n_cens.reset_index(), on=["window_id", "airport", "type_class"], how="left")

    def pool(frame, keys, label_cols):
        out = []
        for key, g in frame.groupby(keys):
            W = g["w_sum"].sum()
            row = dict(zip(label_cols, key if isinstance(key, tuple) else (key,)))
            row.update({"n_complete_visits": int(g["n_complete"].sum()), "n_arrivals_observed": int(g["n_arrivals_observed"].sum()),
                        "share_right_censored": float((g["share_right_censored"] * g["n_arrivals_observed"]).sum() / max(g["n_arrivals_observed"].sum(), 1)),
                        "n_eff": float(W ** 2 / g["w2_sum"].sum())})
            for b in DWELL_BINS:
                e = float((g[f"emp_{b}"] * g["w_sum"]).sum() / W)
                mval = float((g[f"model_{b}"] * g["w_sum"]).sum() / W)
                row[f"emp_{b}"] = e
                row[f"model_{b}"] = mval
                row[f"model_uncond_{b}"] = float((g[f"model_uncond_{b}"] * g["w_sum"]).sum() / W)
                row[f"diff_{b}"] = e - mval
            for b in ("same_day", "1_4_nights"):
                se_e = math.sqrt(max(row[f"emp_{b}"] * (1 - row[f"emp_{b}"]), 1e-9) / max(row["n_eff"], 1.0))
                se_m = float((g[f"se_model_{b}"] * g["w_sum"]).sum() / W)
                row[f"se_emp_{b}"] = se_e
                row[f"se_model_{b}"] = se_m
                row[f"z_{b}"] = row[f"diff_{b}"] / math.sqrt(se_e ** 2 + se_m ** 2)
            out.append(row)
        return pd.DataFrame(out)

    cells["group"] = "all_private_classes"
    cells["is_bizjet"] = cells["type_class"].isin(PRIVATE_CLASSES[:4])
    by_class = pool(cells, ["source", "airport", "type_class"], ["source", "airport", "type_class"])
    by_class_all = pool(cells, ["airport", "type_class"], ["airport", "type_class"])
    by_class_all.insert(0, "source", "both")
    biz = cells[cells["is_bizjet"]]
    by_biz = pool(biz, ["source", "airport"], ["source", "airport"])
    by_biz.insert(2, "type_class", "bizjet_4_classes")
    by_biz_all = pool(biz, ["airport"], ["airport"])
    by_biz_all.insert(0, "source", "both")
    by_biz_all.insert(2, "type_class", "bizjet_4_classes")
    biz_all_ap = pool(biz.assign(airport_all="ALL_VEGAS"), ["source", "airport_all"], ["source", "airport"])
    biz_all_ap.insert(2, "type_class", "bizjet_4_classes")
    biz_all_both = pool(biz.assign(airport_all="ALL_VEGAS"), ["airport_all"], ["airport"])
    biz_all_both.insert(0, "source", "both")
    biz_all_both.insert(2, "type_class", "bizjet_4_classes")
    pooled = pd.concat([by_class, by_class_all, by_biz, by_biz_all, biz_all_ap, biz_all_both], ignore_index=True)
    pooled = pooled.sort_values(["type_class", "airport", "source"]).reset_index(drop=True)
    return pooled, cells.drop(columns=["group", "is_bizjet"])


def legacy_adsb_crosscheck(params):
    """Re-run the dwell job's own (conservative) ADS-B cross-check function unchanged on the full 6-window visits.csv.
    It compares the censored share (a LOWER bound for 'not same day') with the model's 1 - p_0. Output text is returned."""
    try:
        from src import step0k_dwell_model as dm
        buf = StringIO()
        p_cols = [f"p_{k}" for k in range(dm.K + 1)]
        dm.run_adsb_crosscheck(params, p_cols, buf)
        return buf.getvalue()
    except Exception as exc:      # pragma: no cover - the legacy function is read-only and optional
        return f"legacy cross-check could not run: {exc!r}"


# ====================================================================================================
# 14. PLOTS  (static PNGs, light surface; the matching tables in results/tables/casino_plane_*.csv are their "table view")
# Style follows the project's data-viz method: documented categorical slots 1-3 only (blue, orange, aqua - validated
# with --pairs all, light mode: PASS; aqua is 2.74:1 on the surface so legends, direct labels and the CSV twins carry
# the values), muted gray for context, hairline solid grid, 2 px lines, markers >= 8 px with a 2 px surface ring,
# thin bars, text in ink tokens (never in the series colour), one axis per plot (no dual axes), legends for >= 2 series.
# ====================================================================================================
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
             "#1c5cab", "#184f95", "#104281", "#0d366b"]          # sequential blue, steps 100..700
LW = 1.3                      # ~ 2 px at 150 dpi
MS = 4.8                      # marker diameter in points ~ 10 px at 150 dpi
PLOT_DPI = 150


def _setup_matplotlib():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def _style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(length=0, pad=4)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)


def _header(fig, title, subtitle=None, wrap=150):
    """Title + wrapped subtitle at the top of the figure. Returns the top edge (figure fraction) left for the plots."""
    h = fig.get_size_inches()[1]
    fig.text(0.012, 1 - 0.12 / h, title, ha="left", va="top", fontsize=11, fontweight="bold", color=INK)
    lines = textwrap.wrap(subtitle, wrap) if subtitle else []
    y = 1 - 0.40 / h
    for ln in lines:
        fig.text(0.012, y, ln, ha="left", va="top", fontsize=8.3, color=INK2)
        y -= 0.17 / h
    return 1 - (0.40 + 0.17 * len(lines) + 0.12) / h


def _save(fig, name):
    path = PLOTS / name
    fig.savefig(path, dpi=PLOT_DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


def _legend(target, handles=None, labels=None, **kw):
    if handles is not None and labels is not None:
        leg = target.legend(handles, labels, **kw)
    elif handles is not None:
        leg = target.legend(handles=handles, **kw)
    else:
        leg = target.legend(**kw)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg


def _dot_handle(colour, label):
    return plt.Line2D([0], [0], ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=colour, label=label)


def plot_calibration(cal):
    """Reliability diagram of the out-of-sample (leave-one-window-out) predictions against the label model's posterior."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), sharex=True, sharey=True)
    cal_name = "Platt sigmoid" if CALIBRATOR == "platt" else "isotonic"
    panels = [("Before recalibration", [("logit_raw", "Logistic", C_BLUE), ("gbm_raw", "Shallow GBM", C_ORANGE)]),
              (f"After {cal_name} recalibration", [("logit_cal", "Logistic", C_BLUE), ("gbm_cal", "Shallow GBM", C_ORANGE),
                                                   ("ens", "Average of the two (used)", C_AQUA)])]
    for ax, (ttl, series) in zip(axes, panels):
        _style(ax, grid="both")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0, zorder=1)
        ax.text(0.98, 0.04, "diagonal = perfect calibration", color=MUTED, fontsize=7.5, ha="right", va="bottom")
        for key, label, colour in series:
            d = cal[cal["model"] == key]
            ax.plot(d["mean_pred"], d["mean_label"], color=colour, lw=LW, marker="o", ms=MS, mec=SURFACE, mew=1.0,
                    label=label, zorder=3)
        ax.set_title(ttl, loc="left", color=INK, fontsize=9.5)
        ax.set_xlabel("predicted probability (mean per bin)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        _legend(ax, loc="upper left")
    axes[0].set_ylabel("label-model posterior (mean per bin)")
    top = _header(fig, "Out-of-sample calibration of the casino-plane classifier",
                  "Each point = one probability bin, pooled over the 11 held-out windows (every prediction comes from a model that never saw its window).")
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, "casino_plane_calibration.png")


def plot_lowo(lowo, labels):
    """Per-window skill (Brier vs a constant guess) and ranking quality (AUC) on the held-out window."""
    order = [w for w in labels if w in set(lowo["window_id"])] + ["W4+P5_together"]
    names = dict(labels)
    names["W4+P5_together"] = "W4 + P5 together"
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.8, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(order))[::-1]
    _style(axa, grid="x")
    _style(axb, grid="x")
    for key, label, colour, off in (("logit_cal", "Logistic", C_BLUE, 0.26), ("gbm_cal", "Shallow GBM", C_ORANGE, 0.0), ("ens", "Average (used)", C_AQUA, -0.26)):
        d = lowo[lowo["model"] == key].set_index("window_id").reindex(order)
        axa.plot(d["brier_skill_vs_const"], y + off, ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=colour, label=label)
    axa.axvline(0, color=AXIS, lw=1.0)
    axa.set_yticks(y)
    axa.set_yticklabels([names[w] for w in order], color=INK2)
    axa.set_xlabel("Brier skill vs constant guess (higher = better)")
    axa.set_title("Calibration skill", loc="left", color=INK)
    _legend(axa, loc="lower left")
    for key, label, colour, off in (("ens", "Learned (average)", C_BLUE, 0.13), ("apriori", "A-priori weights", C_ORANGE, -0.13)):
        d = lowo[lowo["model"] == key].set_index("window_id").reindex(order)
        axb.plot(d["auc_hard"], y + off, ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=colour, label=label)
    axb.axvline(0.5, color=AXIS, lw=1.0)
    axb.set_xlabel("AUC vs 'casino' label (0.5 = coin flip)")
    axb.set_title("Ranking quality", loc="left", color=INK)
    _legend(axb, loc="lower left")
    top = _header(fig, "Leave-one-window-out validation, 11 week-blocks",
                  "Held-out window scored against the label model's posterior (no real ground truth exists). W4 and P5 are the same calendar week seen by two "
                  "sources, so the last row holds both out together.")
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, "casino_plane_lowo_validation.png")


def _heat(ax, mat, rows, cols, title, vmax):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, color=INK2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if v > 0.55 * vmax else INK)
    ax.set_title(title, loc="left", color=INK, fontsize=9.5)
    return im


def plot_propensity(learned, apr):
    """P(casino trip) for Las Vegas (LAS), domestic arrivals: class x weekday (1-4 night stays) and class x stay length (Friday)."""
    cls = PRIVATE_CLASSES
    short = {"longrange_bizjet": "long-range jet", "large_bizjet": "large jet", "midsize_bizjet": "midsize jet",
             "light_jet": "light jet", "turboprop": "turboprop"}
    ylab = [short[c] for c in cls]
    dow_lab = [d[:3] for d in DOWS]
    bin_lab = ["same day", "1-4 nights", "5+ nights"]

    def mat(table, pcol, fix, across, across_vals):
        m = np.zeros((len(cls), len(across_vals)))
        for i, c in enumerate(cls):
            for j, v in enumerate(across_vals):
                sel = table[(table["airport"] == "LAS") & (table["type_class"] == c) & (table["flight_type"] == "Domestic")
                            & (table[across] == v) & (table[fix[0]] == fix[1])]
                m[i, j] = float(sel[pcol].iloc[0])
        return m

    L1 = mat(learned, "p_casino", ("dwell_bin", "1_4_nights"), "arr_dow", DOWS)
    A1 = mat(apr, "p_apriori", ("dwell_bin", "1_4_nights"), "arr_dow", DOWS)
    L2 = mat(learned, "p_casino", ("arr_dow", "Friday"), "dwell_bin", DWELL_BINS)
    A2 = mat(apr, "p_apriori", ("arr_dow", "Friday"), "dwell_bin", DWELL_BINS)
    vmax = max(L1.max(), A1.max(), L2.max(), A2.max(), 0.05)
    fig = plt.figure(figsize=(10.0, 6.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[7, 3, 0.28], wspace=0.12, hspace=0.42)
    ax = [[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]]
    _heat(ax[0][0], L1, ylab, dow_lab, "Learned - by arrival weekday (1-4 night stay)", vmax)
    _heat(ax[0][1], L2, ylab, bin_lab, "Learned - by stay length (Friday arrival)", vmax)
    _heat(ax[1][0], A1, ylab, dow_lab, "A priori - by arrival weekday (1-4 night stay)", vmax)
    im = _heat(ax[1][1], A2, ylab, bin_lab, "A priori - by stay length (Friday arrival)", vmax)
    ax[0][1].set_yticklabels([])
    ax[1][1].set_yticklabels([])
    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("probability of a casino trip", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=MUTED)
    top = _header(fig, "Casino-trip propensity by aircraft class, weekday and stay length",
                  "Harry Reid (LAS), domestic arrivals. Top: classifier learned from the 11 sample weeks. Bottom: unlearned expert weights.")
    fig.subplots_adjust(top=top - 0.03, left=0.12, right=0.93, bottom=0.07)
    return _save(fig, "casino_plane_propensity_heatmap.png")


def plot_index(idx, md, corr_raw, first_start, last_end):
    """Monthly index (rebased to 2019 = 100, one axis) and the yoy excess over the national control."""
    covid_lo, covid_hi = pd.Period(COVID_START, "M"), pd.Period(COVID_END, "M")
    x = idx.index.to_timestamp()
    base = idx.loc["2019-01":"2019-12"].mean()

    def rebased(col):
        return idx[col] / base[col] * 100.0

    fig, axes = plt.subplots(3, 1, figsize=(9.8, 10.2), sharex=True)
    for ax in axes:
        _style(ax, grid="y")
        ax.axvspan(covid_lo.to_timestamp(), (covid_hi + 1).to_timestamp(), color=GRID, alpha=0.55, lw=0, zorder=0)
    ax = axes[0]
    ax.plot(x, rebased("raw_private_arrivals"), color=MUTED, lw=LW, label="all private-capable arrivals (unweighted)")
    ax.plot(x, rebased("casino_jet_index_apriori"), color=C_ORANGE, lw=LW, label="a-priori weights")
    ax.plot(x, rebased("casino_jet_index"), color=C_BLUE, lw=LW, label="learned weights")
    ax.set_ylabel("2019 average = 100")
    ax.set_title("Casino-weighted arrivals (type-level propensity x FAA counts)", loc="left", color=INK, fontsize=9.5)
    _legend(ax, loc="lower left")
    ax = axes[1]
    ax.plot(x, rebased("raw_private_arrivals"), color=MUTED, lw=LW, label="all private-capable arrivals (unweighted)")
    ax.plot(x, rebased("casino_jet_index_apriori_multinight"), color=C_ORANGE, lw=LW, label="a-priori weights")
    ax.plot(x, rebased("casino_jet_index_multinight"), color=C_BLUE, lw=LW, label="learned weights")
    ax.set_ylabel("2019 average = 100")
    ax.set_title("Expected multi-night casino arrivals (dwell-model share x propensity of 1-4 night stays)", loc="left", color=INK, fontsize=9.5)
    _legend(ax, loc="lower left")
    ax = axes[2]
    bad = ((md["covid_flag"] == 1) | (md["covid_base_flag"] == 1)).reindex(idx.index).fillna(False)
    series = (("bizjet_excess_natl", MUTED, "existing: business-jet arrivals, excess over national"),
              ("casino_jet_index_apriori_excess_natl", C_ORANGE, "a-priori casino index, excess over national"),
              ("casino_jet_index_excess_natl", C_BLUE, "learned casino index, excess over national"))
    for col, colour, lab in series:
        s = (md[col] if col == "bizjet_excess_natl" else idx[col]).reindex(idx.index).where(~bad)
        ax.plot(x, s, color=colour, lw=LW, label=lab)
    ax.axhline(0, color=AXIS, lw=1.0)
    ax.set_ylabel("year-over-year, % points")
    ax.set_title("Year-over-year change minus the national control (COVID and base-effect months blanked)", loc="left", color=INK, fontsize=9.5)
    for a in axes:
        a.axvline(first_start, color=AXIS, lw=0.8)
        a.axvline(last_end, color=AXIS, lw=0.8)
    ytop = axes[0].get_ylim()[1]
    axes[0].text(first_start, ytop, "  learned weights come from sample weeks between these lines;\n  months before the left line are look-ahead",
                 color=INK2, fontsize=7.5, va="top", ha="left")
    handles = [plt.Line2D([0], [0], color=c, lw=LW) for _, c, _ in series]
    _legend(fig, handles, [s[2] for s in series], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    top = _header(fig, "Casino-jet index vs the raw private-jet count",
                  "Shaded = COVID months (2020-03..2022-06). Learned weights use sample weeks from 2019-2024, so 2016-18 values carry look-ahead; a-priori weights "
                  f"never use the samples. Weighting changes the level only slightly (correlation of the learned index with the raw count: {corr_raw:.2f}); "
                  "the information is in the year-over-year excess.")
    fig.tight_layout(rect=(0, 0.04, 1, top))
    return _save(fig, "casino_plane_index_timeseries.png")


def plot_lf(lf):
    """Labeling-function coverage and how the final posterior reacts when each one fires."""
    d = lf[lf["n_fires"] > 0].copy()
    d = d.sort_values("coverage")
    y = np.arange(len(d))
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.0, 6.0), sharey=True)
    colours = [C_BLUE if s == "pos" else C_ORANGE for s in d["side"]]
    for ax in (axa, axb):
        _style(ax, grid="x")
    axa.barh(y, d["coverage"], height=0.5, color=colours)
    axa.set_yticks(y)
    axa.set_yticklabels([n.replace("lf_", "") for n in d["lf"]], color=INK2)
    axa.set_xlabel("share of training visits where the LF fires")
    axa.set_title("Coverage", loc="left", color=INK)
    for yi, v in zip(y, d["coverage"]):
        axa.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=7.5, color=INK2)
    axa.set_xlim(0, max(d["coverage"]) * 1.15)
    base = float(d["base_rate"].iloc[0])
    axb.barh(y, d["mean_posterior_when_fires"], height=0.5, color=colours)
    axb.axvline(base, color=INK2, lw=1.0)
    for yi, v in zip(y, d["mean_posterior_when_fires"]):
        axb.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
    axb.text(base + 0.01, -0.95, f"average over all visits = {base:.2f}", color=INK2, fontsize=7.5, va="center")
    axb.set_ylim(-1.3, len(d) - 0.4)
    axb.set_xlim(0, 1.0)
    axb.set_xlabel("mean label-model P(casino) when the LF fires")
    axb.set_title("What the label model concludes", loc="left", color=INK)
    _legend(axb, [plt.Line2D([0], [0], color=C_BLUE, lw=6), plt.Line2D([0], [0], color=C_ORANGE, lw=6)],
            ["votes 'casino trip'", "votes 'not a casino trip'"], loc="lower right", bbox_to_anchor=(1.0, 0.04))
    top = _header(fig, "The 14 labeling functions",
                  "Training visits = fully observed stays of private-capable aircraft (jets, turboprops) at LAS / HND / VGT, 11 week-blocks.")
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, "casino_plane_labeling_functions.png")


def plot_dwell(pooled):
    """Dwell model vs censoring-corrected empirical shares (both sources pooled), by airport x class."""
    d = pooled[(pooled["source"] == "both") & pooled["type_class"].isin(PRIVATE_CLASSES) & pooled["airport"].isin(AIRPORTS)].copy()
    d["airport"] = pd.Categorical(d["airport"], AIRPORTS, ordered=True)
    d["type_class"] = pd.Categorical(d["type_class"], PRIVATE_CLASSES, ordered=True)
    d = d.sort_values(["airport", "type_class"]).reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    lab = [f"{a}  {str(c).replace('_bizjet', '').replace('_', ' ')}  (n={n})" for a, c, n in zip(d["airport"], d["type_class"], d["n_complete_visits"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 6.6), sharey=True)
    for ax, b, ttl in zip(axes, ("same_day", "1_4_nights"), ("Share leaving the same day", "Share staying 1-4 nights")):
        _style(ax, grid="x")
        for yi, e, m in zip(y, d[f"emp_{b}"], d[f"model_{b}"]):
            ax.plot([m, e], [yi, yi], color=AXIS, lw=1.0, zorder=1)
        ax.errorbar(d[f"emp_{b}"], y, xerr=1.96 * d[f"se_emp_{b}"], fmt="none", ecolor=C_BLUE, elinewidth=0.9, capsize=0, alpha=0.55, zorder=2)
        ax.plot(d[f"model_{b}"], y, ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=C_ORANGE, zorder=3)
        ax.plot(d[f"emp_{b}"], y, ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=C_BLUE, zorder=4)
        ax.set_title(ttl, loc="left", color=INK)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of arrivals")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(lab, color=INK2)
    _legend(fig, [_dot_handle(C_ORANGE, "FAA-count dwell model"), _dot_handle(C_BLUE, "ADS-B + OpenSky visits (censoring-corrected)")],
            None, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    top = _header(fig, "Dwell model vs real visits",
                  "Whiskers = 95% interval of the empirical share. Model fitted on FAA counts through the year before each window, shares conditional on a stay under 8 days "
                  "(all an 8-day window can show); windows pooled by visit weight.")
    fig.tight_layout(rect=(0, 0.045, 1, top))
    return _save(fig, "casino_plane_dwell_vs_empirical.png")


SIGNAL_LABELS = {
    "casino_jet_index_excess_natl": "learned, all stays: excess over national",
    "casino_jet_index_multinight_excess_natl": "learned, multi-night: excess",
    "casino_jet_index_yoy": "learned, all stays: yoy",
    "casino_jet_index_multinight_yoy": "learned, multi-night: yoy",
    "casino_jet_index_apriori_excess_natl": "a priori, all stays: excess",
    "casino_jet_index_apriori_multinight_excess_natl": "a priori, multi-night: excess",
    "casino_jet_index_apriori_yoy": "a priori, all stays: yoy",
    "casino_jet_index_apriori_multinight_yoy": "a priori, multi-night: yoy",
    "bizjet_excess_natl": "existing: business jets, excess",
    "longrange_excess_natl": "existing: long-range jets, excess",
    "excess_natl": "existing: all private ops, excess",
    "bizjet_yoy": "existing: business jets, yoy",
}


def plot_sanity(sc):
    """Pearson r (with a 95% interval that assumes independent months) of each index with the gaming-handle growth rates, dev
    months, COVID removed."""
    d = sc[(sc["sample"] == "primary") & (sc["lead_months"] == 0)].copy()
    order = [o for o in SIGNAL_LABELS if o in set(d["signal"])]
    targets = [("bacc_handle_yoy", "Baccarat handle, yoy"), ("slot_handle_yoy", "Slot handle, yoy"), ("strip_total_win_yoy", "Strip total win, yoy")]
    kind_colour = {"learned": C_BLUE, "apriori": C_ORANGE, "baseline": MUTED}
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.9), sharey=True, sharex=True)
    y = np.arange(len(order))[::-1]
    for ax, (tgt, ttl) in zip(axes, targets):
        _style(ax, grid="x")
        t = d[d["target"] == tgt].set_index("signal").reindex(order)
        r = t["pearson_r"].to_numpy(float)
        n = t["n"].to_numpy(float)
        z = np.arctanh(np.clip(r, -0.999, 0.999))
        se = 1.0 / np.sqrt(np.maximum(n - 3, 1))
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        for yi, l, h, k in zip(y, lo, hi, t["weights"]):
            ax.plot([l, h], [yi, yi], color=kind_colour.get(k, MUTED), lw=1.0, alpha=0.6, zorder=2)
        for kind in ("baseline", "apriori", "learned"):
            m = (t["weights"] == kind).to_numpy()
            ax.plot(r[m], y[m], ls="none", marker="o", ms=MS, mec=SURFACE, mew=1.0, color=kind_colour[kind], zorder=3)
        ax.axvline(0, color=AXIS, lw=1.0)
        ax.set_title(ttl, loc="left", color=INK)
        ax.set_xlabel("Pearson r")
        ax.set_xlim(-0.45, 0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SIGNAL_LABELS[o] for o in order], color=INK2)
    _legend(fig, [_dot_handle(C_BLUE, "learned casino index"), _dot_handle(C_ORANGE, "a-priori casino index"), _dot_handle(MUTED, "existing aviation columns")],
            None, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    nmin, nmax = int(d["n"].min()), int(d["n"].max())
    n_txt = f"{nmin}" if nmin == nmax else f"{nmin}-{nmax}"
    top = _header(fig, "Descriptive check: do the indices move with Las Vegas gaming volume?",
                  f"Same-month correlation, development months only (NGCB print on or before 2024-12-31), COVID months removed, N = {n_txt}. "
                  "Whiskers = 95% intervals that assume independent months, so they are too narrow; "
                  f"{len(d)} correlations shown, not corrected for that number. "
                  "Learned-weight rows include look-ahead; this is not a trading test.")
    fig.tight_layout(rect=(0, 0.045, 1, top))
    return _save(fig, "casino_plane_sanity_correlations.png")


# ====================================================================================================
# 16. EXTRA TABLES: casino volume by sample window, and a data dictionary for the files in data/casino_plane/
# ====================================================================================================
def window_casino_volume(vt, marg, win):
    """Descriptive: how many private-capable arrivals per day does each sample window show, and how many of them does the
    classifier (using ONLY the aggregate-available features class, airport, weekday, flight type; the stay-length bin is
    averaged out) count as casino-type? Event weeks (Super Bowl + Chinese New Year, F1, CES) vs baseline weeks."""
    a = vt[vt["keep"] & vt["arrival_observed"] & vt["type_class"].isin(PRIVATE_CLASSES)]
    a = a.merge(marg[["airport", "type_class", "arr_dow", "flight_type", "p_marginal_learned", "p_marginal_apriori_fixedmix"]],
                on=["airport", "type_class", "arr_dow", "flight_type"], how="left")
    rows = []
    for _, r in win.iterrows():
        g = a[a["window_id"] == r["window_id"]]
        days = (r["win_end"] - r["win_start"]).days
        rows.append({"window_id": r["window_id"], "source": r["source"], "start_utc": r["win_start"].strftime("%Y-%m-%d"), "days": days,
                     "private_arrivals_per_day": len(g) / days,
                     "casino_arrivals_per_day_learned": float(g["p_marginal_learned"].sum()) / days,
                     "casino_arrivals_per_day_apriori": float(g["p_marginal_apriori_fixedmix"].sum()) / days,
                     "casino_share_learned": float(g["p_marginal_learned"].mean()),
                     "longrange_large_share_of_arrivals": float(g["type_class"].isin(["longrange_bizjet", "large_bizjet"]).mean())})
    return pd.DataFrame(rows)


DATA_DICTIONARY = {
    "type_propensity.csv": (
        "LEARNED probability that a private-capable arrival is a casino trip, for every combination of the five features that "
        "also exist in the FAA aggregate counts (1,512 rows: 630 jet/turboprop cells + 882 gated cells).",
        {"airport": "LAS, HND or VGT", "type_class": "aircraft class (src/step0k_tfmsc_daily.py taxonomy)",
         "arr_dow": "local (Pacific) weekday of arrival", "dwell_bin": "same_day | 1_4_nights | 5plus_nights (calendar-day lag arrival->departure)",
         "flight_type": "Domestic | Foreign to US", "p_logit": "calibrated logistic model", "p_gbm": "calibrated shallow GBM",
         "p_casino": "average of the two = the learned propensity used in the index",
         "p_casino_jackknife_se": "delete-one-window jackknife standard error (how much a cell moves if one sample week is left out)",
         "n_train_visits": "training visits in the cell", "weight_sum": "censoring-corrected weight of those visits",
         "gated_rule": "True = propensity set to 0 by rule (airliners, regionals, helicopters, pistons, military, other)"}),
    "type_propensity_apriori.csv": (
        "UNLEARNED expert propensity on the same grid (class x weekday x stay length x foreign x airport, constants in the script).",
        {"p_apriori": "a-priori probability, never fitted to any data", "gated_rule": "True = 0 by rule"}),
    "type_propensity_marginal.csv": (
        "Propensity averaged over the three stay-length bins = what the monthly index multiplies TFMSC arrivals by.",
        {"p_marginal_learned": "learned, averaged with the sample's own stay-length mix (share_* columns)",
         "p_1_4_nights_learned": "learned propensity of the 1-4 night bin alone (multi-night index)",
         "p_marginal_apriori_fixedmix": "a priori, averaged with a fixed 45/45/10 mix", "p_1_4_nights_apriori": "a priori, 1-4 night bin",
         "share_same_day": "share of arrivals in the bin", "share_1_4_nights": "share of arrivals in the bin", "share_5plus_nights": "share of arrivals in the bin"}),
    "casino_jet_index_monthly.csv": (
        "Monthly index built from FAA TFMSC daily arrivals x propensity. Numeric columns are read by src/step5 (category vegas_jets); "
        "<col>__public = earliest date the value could be known; the text columns are caveats and are skipped by the sweep.",
        {"casino_jet_index": "expected number of casino-type arrivals in the month (learned weights, type-level propensity x counts)",
         "casino_jet_index_multinight": "arrivals x dwell-model share of 1-4 night stays x learned propensity of the 1-4 night bin",
         "casino_jet_index_apriori / _apriori_multinight": "same with the unlearned expert weights (no look-ahead)",
         "<index>_yoy": "percent change vs the same month a year earlier (multi-night: both months weighted with the stay shares of "
                         "the later month's year, so not the ratio of the two levels)",
         "<index>_excess_natl": "yoy minus natl_control_yoy (OPSNET national control), percentage points",
         "period": "dev (<= 2024-12) | holdout (2025+; weights still learned from <= 2024 data)",
         "lookahead_flag": "lookahead_full (month before all training weeks) | lookahead_partial | in_sample_month | after_training_clean",
         "weights_note": "text version of the look-ahead caveat", "dwell_share_note": "backfilled_from_2016 for 2015 months", "apriori_note": "a-priori columns never use the samples"}),
    "casino_jet_index_detail_monthly.csv": (
        "Audit columns for the index (never read by the sweep).",
        {"raw_private_arrivals": "unweighted TFMSC arrivals of the five private-capable classes", "raw_bizjet_arrivals": "same without turboprops",
         "<index>_share_of_private_arrivals": "index / raw count", "training_windows_after_month": "how many of the 11 sample weeks start after this month"}),
    "visit_labels.csv": (
        "Training visits (fully observed stays of private-capable aircraft) with the label model's result.",
        {"q_casino": "label-model probability that the visit is a casino trip", "w": "weight = censoring correction x coverage x same-week share",
         "net_votes": "positive minus negative labeling-function votes", "lf_*": "vote of each labeling function: 1 casino, 0 not casino, -1 abstain"}),
    "label_model_dawid_skene.csv": (
        "Fitted Dawid-Skene tables: P(response | casino) and P(response | not casino) per annotator group.",
        {"group": "annotator (merged labeling functions)", "response": "what fired", "likelihood_ratio": "P(response|casino) / P(response|not casino)"}),
    "dwell_bin_shares_sample.csv": ("Share of arrivals per stay-length bin by airport x class from the weighted sample (shrunk toward the class mean).", {}),
    "step0l_run.log": ("Full log of the last run, including the self-checks and the measured peak memory.", {}),
}


def write_data_dictionary():
    rows = []
    for fname, (desc, cols) in DATA_DICTIONARY.items():
        rows.append({"file": fname, "column": "(file)", "description": desc})
        for c, d in cols.items():
            rows.append({"file": fname, "column": c, "description": d})
    pd.DataFrame(rows).to_csv(CP_DIR / "data_dictionary.csv", index=False)


# ====================================================================================================
# 15. MAIN
# ====================================================================================================
def load_model_data():
    md = pd.read_csv(MODEL_DATA_CSV)
    md["month"] = pd.PeriodIndex(md["month"], freq="M")
    md = md.set_index("month").sort_index()
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"):
        md[c] = pd.to_datetime(md[c])
    return md


def window_table(vt):
    """One row per sample window: source, UTC start/end, naive copies for month arithmetic."""
    win = vt.groupby("window_id").agg(source=("source", "first"), win_start=("win_start", "first"),
                                      win_end=("win_end", "first"), n_visits=("icao24", "size")).reset_index()
    win["win_start_naive"] = win["win_start"].dt.tz_localize(None)
    win["win_end_naive"] = win["win_end"].dt.tz_localize(None)
    win["label"] = [f"{w.split('_')[0]}  {s:%b %Y}" for w, s in zip(win["window_id"], win["win_start_naive"])]
    return win.sort_values("win_start_naive").reset_index(drop=True)


def overview_table(vt, train, win):
    rows = []
    for _, r in win.iterrows():
        v = vt[vt["window_id"] == r["window_id"]]
        k = v[v["keep"]]
        arr = k[k["arrival_observed"]]
        t = train[train["window_id"] == r["window_id"]]
        rows.append({
            "window_id": r["window_id"], "source": r["source"], "start_utc": r["win_start"].strftime("%Y-%m-%d"),
            "end_utc_exclusive": r["win_end"].strftime("%Y-%m-%d"), "n_vegas_visits": len(v),
            "excl_touch_and_go": int((v["excl_reason"] == "touch_and_go").sum()),
            "excl_no_ground_evidence": int((v["excl_reason"] == "no_ground_evidence").sum()),
            "excl_suspect_flag": int((v["excl_reason"] == "suspect_flag").sum()),
            "n_kept": len(k), "n_arrivals_observed": len(arr), "n_complete": int(k["complete"].sum()),
            "share_arrivals_right_censored": float((~arr["complete"]).mean()) if len(arr) else np.nan,
            "n_train_private_complete": len(t), "train_n_eff": kish_n_eff(t["w"]) if len(t) else 0.0,
            "train_weight_sum": float(t["w"].sum()), "mean_ipcw_weight_complete": float(k.loc[k["complete"], "w_ipcw"].mean()),
        })
    return pd.DataFrame(rows)


def flight_type_proxy_table(vt):
    """How good is 'registration is not N-' as a stand-in for a foreign origin? Checked where OpenSky knows the origin."""
    d = vt[(vt["source"] == "opensky") & vt["keep"] & vt["flight_type_origin_known"] & vt["type_class"].isin(PRIVATE_CLASSES)]
    rows = []
    for (reg_foreign, origin_foreign), g in d.groupby(["foreign_reg_flag", "foreign_origin_flag"]):
        rows.append({"foreign_registration": bool(reg_foreign), "origin_abroad": bool(origin_foreign), "n_visits": len(g)})
    t = pd.DataFrame(rows)
    t["share_of_registration_group"] = t["n_visits"] / t.groupby("foreign_registration")["n_visits"].transform("sum")
    return t


def same_week_overlap(vt):
    """W4 (ADS-B) and P5 (OpenSky) cover the same days 2024-07-10..17: how many aircraft/visits do the sources share?"""
    a = vt[(vt["window_id"] == "W4") & vt["keep"] & vt["type_class"].isin(PRIVATE_CLASSES)]
    o = vt[(vt["window_id"] == "P5_jul2024_baseline") & vt["keep"] & vt["type_class"].isin(PRIVATE_CLASSES)]
    rows = []
    for c in PRIVATE_CLASSES + ["ALL"]:
        ac = a if c == "ALL" else a[a["type_class"] == c]
        oc = o if c == "ALL" else o[o["type_class"] == c]
        sa, so = set(ac["icao24"]), set(oc["icao24"])
        rows.append({"type_class": c, "adsb_visits": len(ac), "opensky_visits": len(oc), "adsb_aircraft": len(sa),
                     "opensky_aircraft": len(so), "aircraft_in_both": len(sa & so),
                     "share_of_adsb_aircraft_also_in_opensky": len(sa & so) / max(len(sa), 1)})
    return pd.DataFrame(rows)


def run_checks(results):
    ok_all = True
    say("\n=== SELF-CHECKS ===")
    for name, ok, detail in results:
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        ok_all &= bool(ok)
    return ok_all


def stop_run(results, why):
    """End the run with exit code 1 BEFORE the propensity tables and the index are replaced: src/step5 reads the index file
    without knowing whether the self-checks of the run that wrote it passed."""
    global _LOG
    run_checks(results)
    say(f"\n=== STOPPED: {why}. The propensity tables and casino_jet_index_monthly.csv were NOT replaced ===")
    _LOG.close()
    _LOG = None
    return 1


def main(argv=None):
    global _LOG
    ap = argparse.ArgumentParser(description="Casino-plane classifier and casino_jet_index (see module docstring).")
    ap.add_argument("--no-plots", action="store_true", help="skip the PNG files")
    args = ap.parse_args(argv)
    for p in (CP_DIR, DWELL_DIR, TABLES, PLOTS):
        p.mkdir(parents=True, exist_ok=True)
    _LOG = open(LOG_PATH, "w", encoding="utf-8")
    _setup_matplotlib()
    t0 = time.time()
    checks = []
    say(f"=== step0l_casino_plane_model  started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")

    # ------------------------------------------------------------------ 1. data
    say("\n[1] loading reference data and both visit files ...")
    ops, events, tmap = load_refs()
    vt = build_visit_table(tmap)
    vt = add_ipcw_weights(vt)
    win = window_table(vt)
    checks.append(("dev boundary", bool((win["win_end"] - pd.Timedelta(days=1)).max() <= DEV_END_TS.tz_localize("UTC")),
                   f"latest sample day {(win['win_end'].max() - pd.Timedelta(days=1)):%Y-%m-%d} (limit {DEV_END})"))
    checks.append(("11 week-blocks", len(win) == 11, f"{len(win)} windows: {', '.join(win['window_id'])}"))
    say(f"  Vegas visits: {len(vt):,}  (ADS-B {int((vt['source'] == 'adsb').sum()):,}, OpenSky {int((vt['source'] == 'opensky').sum()):,})")
    say("  excluded as not-real-visits: " + ", ".join(f"{k}={v}" for k, v in vt['excl_reason'].replace('', 'kept').value_counts().items()))
    train = vt[vt["keep"] & vt["complete"] & vt["type_class"].isin(PRIVATE_CLASSES) & (vt["dwell_bin"] != "")
               & vt["dwell_hours"].notna() & (vt["k_nights"] >= 0)].copy()
    say(f"  training visits (private-capable class, fully observed stay): {len(train):,}  "
        f"(effective sample size {kish_n_eff(train['w']):,.0f})")
    checks.append(("no 2025+ training rows", bool(train["arr_utc"].max() <= DEV_END_TS.tz_localize("UTC") + pd.Timedelta(days=1)),
                   f"latest training arrival {train['arr_utc'].max():%Y-%m-%d}"))
    ov = overview_table(vt, train, win)
    ov.to_csv(TABLES / "casino_plane_window_overview.csv", index=False)
    cells = train.groupby(["source", "airport", "type_class", "dwell_bin"]).agg(n_visits=("w", "size"), weight_sum=("w", "sum")).reset_index()
    cells.to_csv(TABLES / "casino_plane_training_cells.csv", index=False)
    flight_type_proxy_table(vt).to_csv(TABLES / "casino_plane_flight_type_proxy_check.csv", index=False)
    same_week_overlap(vt).to_csv(TABLES / "casino_plane_same_week_overlap.csv", index=False)
    ratio = []
    for wid, g in vt[vt["keep"]].groupby("window_id"):
        ratio.append(g.loc[g["complete"], "w_ipcw"].sum() / max(int(g["arrival_observed"].sum()), 1))
    checks.append(("IPCW restores the arrival count", all(0.75 <= r <= 1.25 for r in ratio),
                   f"sum of weights / observed arrivals per window: min {min(ratio):.2f}, max {max(ratio):.2f}"))

    # ------------------------------------------------------------------ 2. labeling functions + label model
    say("\n[2] labeling functions and Dawid-Skene label model ...")
    V = compute_lf_votes(train, ops, events)
    codes = lf_group_codes(V)
    w = train["w"].to_numpy(float)
    ds = dawid_skene(codes, w)
    q_all = ds["q"]
    say(f"  EM {'converged in' if ds['delta'] < DS_TOL else 'did NOT converge, stopped at the limit of'} {ds['n_iter']} iterations "
        f"(max change {ds['delta']:.1e}); P(casino) prior pi = {ds['pi']:.3f}; mean posterior {np.average(q_all, weights=w):.3f}")
    ds_tab = ds_parameter_table(ds)
    say("  label-model likelihood ratios P(response | casino) / P(response | not casino):")
    for _, r in ds_tab[ds_tab["response_code"] > 0].iterrows():
        say(f"    {r['group']:13s} {r['response']:27s} LR = {r['likelihood_ratio']:7.2f}")
    n_data_checks = len(checks)
    checks.append(("posteriors are probabilities", bool(((q_all >= 0) & (q_all <= 1)).all() and np.isfinite(q_all).all()),
                   f"min {q_all.min():.4f}, max {q_all.max():.4f}"))
    checks.append(("label model not degenerate", 0.03 < float(np.average(q_all, weights=w)) < 0.97,
                   f"mean posterior {np.average(q_all, weights=w):.3f}"))
    chk_pos = float(np.average(q_all[codes[:, 0] == 1], weights=w[codes[:, 0] == 1]))
    chk_neg = float(np.average(q_all[codes[:, 0] >= 2], weights=w[codes[:, 0] >= 2]))
    checks.append(("orientation: 1-4 night stays score higher than day trips / long parking", chk_pos > chk_neg,
                   f"{chk_pos:.3f} vs {chk_neg:.3f}"))
    # tolerance 1e-3: the 'nothing fired' response is kept >= 0.001, which rescales a table by up to that much
    checks.append(("monotone constraints hold in the fitted tables", all(
        (GROUP_DIRS[g][r] >= 0 and ds["theta"][g][1, r] >= ds["theta"][g][0, r] - 1e-3) or
        (GROUP_DIRS[g][r] <= 0 and ds["theta"][g][1, r] <= ds["theta"][g][0, r] + 1e-3)
        for g in range(len(GROUPS)) for r in range(1, GROUP_NCODES[g])), "every LF response points the way it was written"))
    if not all(ok for _, ok, _ in checks[n_data_checks:]):
        return stop_run(checks, "the label model failed a self-check")

    lf_tab = lf_summary_table(V, q_all, w, train)
    lf_tab.to_csv(TABLES / "casino_plane_lf_summary.csv", index=False)
    pair_tab = lf_pair_dependence(V, q_all, w)
    pair_tab.to_csv(TABLES / "casino_plane_lf_pair_dependence.csv", index=False)
    ds_tab.to_csv(CP_DIR / "label_model_dawid_skene.csv", index=False)
    label_summary_table(train, q_all, w).to_csv(TABLES / "casino_plane_label_summary.csv", index=False)
    sens = label_model_sensitivity(codes, w, train, q_all)
    sens.to_csv(TABLES / "casino_plane_label_model_sensitivity.csv", index=False)
    cross = pair_tab[~pair_tab["same_annotator_group"]]
    say(f"  conditional-independence check: strongest CROSS-group within-class LF correlation {cross.iloc[0]['lf_a']} vs {cross.iloc[0]['lf_b']} "
        f"(|r| = {cross.iloc[0]['max_abs_corr']:.2f}); cross-group pairs with |r| > 0.3: {int((cross['max_abs_corr'] > 0.3).sum())} of {len(cross)}")
    say("  label-model sensitivity:")
    say(sens[["variant", "pi_casino", "spearman_vs_default", "mean_q_longrange", "mean_q_midsize", "mean_q_1_4_nights", "mean_q_same_day",
              "mean_label_change_vs_default"]].round(3).to_string(index=False))
    # a start that collapsed into a single class is no rival meaning (it fails 'label model not degenerate'), so it does not count
    n_other = int((sens["variant"].str.startswith("random start") & (sens["mean_label_change_vs_default"] > MAX_LABEL_CHANGE)
                   & sens["mean_posterior"].between(0.03, 0.97)).sum())
    if n_other:
        say(f"  WARNING: {n_other} of {N_RANDOM_STARTS} random EM starts end in ANOTHER solution of the label model (labels more than "
            f"{MAX_LABEL_CHANGE} away on average). The labels used here are the solution reached from the written rules.")
    net_votes = (V == 1).sum(axis=1) - (V == 0).sum(axis=1)
    say(f"  rank correlation of the posterior with a plain vote count (positive minus negative votes): {stats.spearmanr(q_all, net_votes)[0]:.3f}")

    out = train[["source", "window_id", "airport", "icao24", "registration", "type_code", "type_class", "ownOp",
                 "faa_type_registrant", "faa_registrant_name", "faa_state", "arr_dow", "dwell_hours", "k_nights", "dwell_bin",
                 "flight_type", "origin_km", "w"]].copy()
    out["arr_time_utc"] = train["arr_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["q_casino"] = q_all
    out["net_votes"] = net_votes
    for j, name in enumerate(LF_NAMES):
        out[name] = V[:, j]
    out.to_csv(CP_DIR / "visit_labels.csv", index=False)

    # ------------------------------------------------------------------ 3. classifiers, leave-one-window-out
    say(f"\n[3] classifiers and leave-one-window-out validation (11 folds + 1 same-week fold, nested {CALIBRATOR} recalibration) ...")
    X1, X2 = design_logit(train), design_gbm(train)
    check_array_budget(*X1.shape, "logistic design matrix")
    pred, folds, jack_grids, extra = run_lowo(train, codes, X1, X2, w)
    change = fold_label_change(train, pred, extra, q_all, w)
    for f in folds:
        f["mean_label_change_vs_all_weeks"] = change[f["held_out"]]
    say("  mean change of the held-out labels against the all-weeks labels: " + ", ".join(f"{h} {c:.3f}" for h, c in change.items()))
    worst = max(change, key=change.get)
    checks.append(("every fold's label model means the same as the all-weeks one", change[worst] <= MAX_LABEL_CHANGE,
                   f"largest mean label change {change[worst]:.3f} ({worst}), limit {MAX_LABEL_CHANGE}"))
    if change[worst] > MAX_LABEL_CHANGE:
        return stop_run(checks, f"without {worst} the label model settles on another meaning of 'casino trip'")
    lowo = lowo_tables(train, pred, extra, w)
    lowo.to_csv(TABLES / "casino_plane_lowo_metrics.csv", index=False)
    pd.DataFrame(folds).to_csv(TABLES / "casino_plane_lowo_label_model_folds.csv", index=False)
    calt = calibration_table(pred, w)
    calt.to_csv(TABLES / "casino_plane_calibration_bins.csv", index=False)
    pooled = lowo[lowo["window_id"] == "POOLED"].set_index("model")
    say("  pooled out-of-sample scores against the label-model posterior:")
    say(pooled[["brier_soft", "brier_skill_vs_const", "logloss_soft", "auc_hard", "ece"]].round(4).to_string())
    grouped = lowo[(lowo["window_id"] == "W4+P5_together") & (lowo["model"] == "ens")].iloc[0]
    say(f"  same-week fold (W4 + P5 held out together): ensemble Brier {grouped['brier_soft']:.4f}, skill {grouped['brier_skill_vs_const']:.3f}, AUC {grouped['auc_hard']:.3f}")
    per_w = lowo[(lowo["model"] == "ens") & ~lowo["window_id"].isin(["POOLED", "W4+P5_together"])]
    say(f"  ensemble Brier skill vs constant guess, per held-out window: min {per_w['brier_skill_vs_const'].min():.3f}, "
        f"median {per_w['brier_skill_vs_const'].median():.3f}, max {per_w['brier_skill_vs_const'].max():.3f}")
    checks.append(("11 leave-one-window-out folds ran", len(folds) == 11, f"{len(folds)} folds"))
    checks.append(("ensemble beats the constant guess pooled", float(pooled.loc["ens", "brier_skill_vs_const"]) > 0,
                   f"Brier skill {float(pooled.loc['ens', 'brier_skill_vs_const']):.3f}"))
    checks.append(("every held-out row was predicted exactly once", bool(pred[PRED_COLS].notna().all().all()), f"{len(pred):,} rows"))

    # ------------------------------------------------------------------ 4. final models -> propensity tables
    say("\n[4] final models on all windows and propensity tables ...")
    est, cal = fit_final_models(X1, X2, w, pred, ds)
    grid_pred = predict_grid(_GRID, est, cal, jack_grids)
    learned, apr, marg, shares = propensity_tables(train, w, grid_pred)
    learned.to_csv(CP_DIR / "type_propensity.csv", index=False)
    apr.to_csv(CP_DIR / "type_propensity_apriori.csv", index=False)
    marg.to_csv(CP_DIR / "type_propensity_marginal.csv", index=False)
    shares.to_csv(CP_DIR / "dwell_bin_shares_sample.csv", index=False)
    checks.append(("propensity grid size", len(learned) == len(_GRID) + len(AIRPORTS) * len(GATED_CLASSES) * len(DOWS) * len(DWELL_BINS) * len(FLIGHT_TYPES),
                   f"{len(learned)} rows"))
    checks.append(("propensities in [0,1]", bool(learned["p_casino"].between(0, 1).all() and apr["p_apriori"].between(0, 1).all()),
                   f"learned max {learned['p_casino'].max():.3f}, a-priori max {apr['p_apriori'].max():.3f}"))
    checks.append(("gated classes are exactly 0", bool((learned.loc[learned["gated_rule"], "p_casino"] == 0).all()), "airlines, helicopters, pistons, ..."))
    checks.append(("bin shares sum to 1", bool(np.allclose(shares[[f"share_{b}" for b in DWELL_BINS]].sum(axis=1), 1.0)), ""))
    say(f"  median jackknife SE of the learned propensity over the 630 jet cells: {grid_pred['p_casino_jackknife_se'].median():.3f} "
        f"(max {grid_pred['p_casino_jackknife_se'].max():.3f}); leaving a whole sample week out moves a cell by about this much")
    volume = window_casino_volume(vt, marg, win)
    volume.to_csv(TABLES / "casino_plane_window_casino_volume.csv", index=False)
    say("  private-capable arrivals per day and classifier-counted casino-type arrivals per day, by sample window:")
    say(volume[["window_id", "private_arrivals_per_day", "casino_arrivals_per_day_learned", "casino_arrivals_per_day_apriori",
                "longrange_large_share_of_arrivals"]].round(2).to_string(index=False))

    # ------------------------------------------------------------------ 5. monthly index
    say("\n[5] monthly casino_jet_index from the FAA TFMSC daily counts ...")
    md = load_model_data()
    tfmsc = load_tfmsc_private_arrivals()
    keep_months = complete_months()
    n_before = len(tfmsc)
    tfmsc = tfmsc[tfmsc["month"].isin(keep_months)]
    say(f"  TFMSC private-capable arrival rows: {n_before:,} ({n_before - len(tfmsc)} in the incomplete last month dropped)")
    comp = propensity_compare(learned, apr, marg, tfmsc)
    comp.to_csv(TABLES / "casino_plane_propensity_compare.csv", index=False)
    say("  mean propensity by class (weighted by the real 2019 FAA arrival mix), learned vs a priori:")
    say(comp[["type_class", "learned_arrival_weighted", "apriori_arrival_weighted", "learned_ratio_to_midsize", "apriori_ratio_to_midsize"]].round(3).to_string(index=False))
    share14 = dwell_multinight_shares()
    probe = tfmsc.merge(share14, on=["month", "airport", "type_class"], how="left")
    n_no_share = int(probe["est_share_1to4_nights"].isna().sum())
    say(f"  rows without a dwell-model share (treated as missing in the multi-night index): {n_no_share} of {len(probe):,} "
        f"({probe.loc[probe['est_share_1to4_nights'].isna(), 'arrivals'].sum():,} arrivals of {int(probe['arrivals'].sum()):,})")
    del probe
    idx = build_index(tfmsc, marg, share14, md)
    win_naive = win[["win_start_naive", "win_end_naive"]].rename(columns={"win_start_naive": "win_start", "win_end_naive": "win_end"})
    lean, detail = write_index_files(idx, md, win_naive)
    say(f"  wrote casino_jet_index_monthly.csv: {len(lean)} months {lean['month'].iloc[0]}..{lean['month'].iloc[-1]}; "
        f"look-ahead flags: {lean['lookahead_flag'].value_counts().to_dict()}")
    # recompute one month by brute force as an independent check
    m_chk = pd.Period("2019-06", "M")
    sub = tfmsc[tfmsc["month"] == m_chk].merge(marg, on=["airport", "type_class", "arr_dow", "flight_type"])
    brute = float((sub["arrivals"] * sub["p_marginal_learned"]).sum())
    checks.append(("index reproduced by brute force (2019-06)", abs(brute - float(idx.loc[m_chk, "casino_jet_index"])) < 1e-6 * max(brute, 1),
                   f"{brute:.3f} vs {float(idx.loc[m_chk, 'casino_jet_index']):.3f}"))
    sub = sub.merge(share14, on=["month", "airport", "type_class"], how="left")
    brute_mn = float((sub["arrivals"] * sub["est_share_1to4_nights"] * sub["p_1_4_nights_learned"]).sum())
    checks.append(("multi-night index reproduced by brute force (2019-06)", abs(brute_mn - float(idx.loc[m_chk, "casino_jet_index_multinight"])) < 1e-6 * max(brute_mn, 1),
                   f"{brute_mn:.3f} vs {float(idx.loc[m_chk, 'casino_jet_index_multinight']):.3f}"))
    yoy_chk = (idx.loc[m_chk, "casino_jet_index"] / idx.loc[m_chk - 12, "casino_jet_index"] - 1) * 100
    checks.append(("yoy identity (2019-06)", abs(yoy_chk - float(idx.loc[m_chk, "casino_jet_index_yoy"])) < 1e-9, f"{yoy_chk:.3f}"))
    checks.append(("index never exceeds the raw arrival count", bool((idx["casino_jet_index"] <= idx["raw_private_arrivals"] + 1e-9).all()),
                   "propensity <= 1"))
    checks.append(("index finite for all complete months", bool(idx["casino_jet_index"].notna().all()), f"{len(idx)} months"))
    corr_raw = float(np.corrcoef(idx["casino_jet_index"], idx["raw_private_arrivals"])[0, 1])
    say(f"  correlation of the learned index level with the raw private-capable arrival count: {corr_raw:.3f}")
    step5_cols = [c for c in lean.columns if not c.endswith("__public") and pd.to_numeric(lean[c], errors="coerce").notna().any()]
    checks.append(("only index columns look numeric to src/step5", all(c.startswith("casino_jet_index") for c in step5_cols),
                   f"{len(step5_cols)} numeric columns; text caveat columns are skipped by the sweep"))

    # ------------------------------------------------------------------ 6. sanity correlations
    say("\n[6] descriptive sanity correlations vs gaming handle growth (dev months, COVID removed) ...")
    sc = sanity_correlations(idx, md)
    sc.to_csv(TABLES / "casino_plane_sanity_correlations.csv", index=False)
    show = sc[(sc["sample"] == "primary") & (sc["lead_months"] == 0)].pivot_table(index="signal", columns="target", values="pearson_r")
    say(show.round(3).to_string())
    pb = paired_bootstrap_vs_baseline(idx, md)
    pb.to_csv(TABLES / "casino_plane_sanity_paired_bootstrap.csv", index=False)
    pbx = pb[pb["signal"].isin(["casino_jet_index_excess_natl", "casino_jet_index_apriori_excess_natl"]) & (pb["baseline"] == "longrange_excess_natl")]
    say("  paired block bootstrap, correlation difference vs the existing long-range-jet signal (95% interval, too narrow, see the docstring):")
    say(pbx[["signal", "target", "r_signal", "r_baseline", "diff", "diff_ci_lo", "diff_ci_hi"]].round(3).to_string(index=False))
    nmax = sc.loc[sc["sample"] == "primary", "n"].max()
    checks.append(("correlation sample is dev-only", bool(nmax <= 118), f"max N = {nmax} (118 dev months with NGCB print <= {DEV_END})"))

    # ------------------------------------------------------------------ 7. dwell model vs empirical
    say("\n[7] dwell model vs real visits (ADS-B 6 windows + OpenSky 5 windows) ...")
    params = pd.read_csv(DWELL_PARAMS_CSV)
    dpool, dcell = dwell_comparison(vt, params)
    dpool.to_csv(DWELL_DIR / "adsb_vs_dwell_model_comparison.csv", index=False)
    dcell.to_csv(DWELL_DIR / "adsb_vs_dwell_model_by_window.csv", index=False)
    dpool.to_csv(TABLES / "casino_plane_dwell_vs_empirical.csv", index=False)
    legacy = legacy_adsb_crosscheck(params)
    (DWELL_DIR / "adsb_crosscheck_rerun.log").write_text(
        "Re-run of src/step0k_dwell_model.run_adsb_crosscheck on the full 6-window data/adsb/visits.csv "
        f"({time.strftime('%Y-%m-%d %H:%M')}). Censored share is a LOWER bound for 'not same day'.\n"
        "NOTE: the 'LIMITATION: ... single calendar day' sentence below is printed by the old function and is OUT OF DATE (the file now has\n"
        "6 windows x 8 days). This crude lower bound is superseded by adsb_vs_dwell_model_comparison.csv (censoring-corrected shares).\n" + legacy,
        encoding="utf-8")
    bz = dpool[(dpool["source"] == "both") & (dpool["type_class"] == "bizjet_4_classes")]
    say("  four business-jet classes pooled, both sources (empirical vs model; model shares conditional on stays < 8 days):")
    say(bz[["airport", "n_complete_visits", "emp_same_day", "model_same_day", "emp_1_4_nights", "model_1_4_nights",
            "emp_5plus_nights", "model_5plus_nights"]].round(3).to_string(index=False))

    # ------------------------------------------------------------------ 8. plots
    if not args.no_plots:
        say("\n[8] plots ...")
        labels = dict(zip(win["window_id"], win["label"]))
        paths = [plot_calibration(calt), plot_lowo(lowo, labels), plot_propensity(learned, apr), plot_index(idx, md, corr_raw, win['win_start_naive'].min(), win['win_end_naive'].max()),
                 plot_lf(lf_tab), plot_dwell(dpool), plot_sanity(sc)]
        for p in paths:
            say(f"  wrote {p.relative_to(PLOTS.parent.parent)}")

    # ------------------------------------------------------------------ 9. wrap up
    write_data_dictionary()
    ok = run_checks(checks)
    pm = peak_memory_gb()
    elapsed = time.time() - t0
    say(f"\nelapsed {elapsed:.0f} s" + (f"; PEAK MEMORY: {pm[0]:.2f} GB in RAM (peak working set), {pm[1]:.2f} GB committed "
                                        f"(the number the 4 GB memory guard limits)" if pm else ""))
    say("=== done ===" if ok else "=== done WITH FAILED CHECKS ===")
    _LOG.close()
    _LOG = None
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
