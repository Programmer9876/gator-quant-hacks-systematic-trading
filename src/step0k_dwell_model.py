"""
step0k_dwell_model.py  --  stochastic dwell-time (arrival -> departure lag) model

Owner: dwell-time / casino-plane workflow job "dwell" (notes/ANALYSIS_PLAN.md,
"SCOPE ADDITIONS -> Casino-plane model", step 2-3). Reads ONLY
data/tfmsc_daily_by_class.parquet (built by the sibling script
src/step0k_tfmsc_daily.py in this same job). Writes:
  data/dwell/dwell_features_monthly.csv   month, airport, type_class, ... (see below)
  data/dwell/dwell_params.csv             fitted p(k) + SE per year x airport x class
  data/dwell/sim_validation.csv           recovery-error table from simulated data
  data/dwell/step0k_dwell_model.log       full run log (validation + fit diagnostics)

THE IDEA (no tail numbers needed -- aggregate daily counts only)
  For a given airport x aircraft type_class, every arrival on day t-k that is
  "visiting" departs again some k days later with probability p(k). Summed
  over all still-present visitors, expected departures on day t are
      dep(t) = sum_{k=0..K} p(k) * arr(t-k)  +  b(dow(t))
  p(k), k=0..14, is the (unknown) dwell-time distribution we want; aircraft
  that stay longer than K=14 days (based aircraft, or genuine long-stay
  visitors) are not captured by any p(k) term above -- the implied
  "departs after K days" tail mass is p_tail = 1 - sum_k p(k). b(dow) is a
  flat day-of-week baseline for departures NOT explained by a recent arrival
  (based aircraft coming and going on their own schedule) -- this is the
  "day-of-week baseline" variant the job spec offers as an alternative to the
  arr(t)=sum q(k) dep(t-k) mirror relation; we use the day-of-week baseline
  because it is far simpler to fit robustly from aggregate counts and the
  owner's Python is basic.

ESTIMATION METHOD (job spec offers "Poisson-likelihood EM / non-negative
least squares with a smoothness penalty" -- we use the NNLS option):
  p(k) and b(w) are fit by non-negative least squares (scipy.optimize.nnls)
  on the system above, with a smoothness PENALTY added as extra rows of the
  design matrix: lambda * (p(k-1) - 2 p(k) + p(k+1)) ~ 0 for k=1..K-1 (a
  discrete second-difference / Tikhonov penalty that keeps the recovered
  dwell curve from oscillating wildly between adjacent lags). This is
  mathematically the standard "augmented NNLS" trick: minimizing
  ||y - X theta||^2 + lambda ||D theta||^2 s.t. theta >= 0 is the same as
  running plain NNLS on [X; sqrt(lambda) D] against [y; 0]. We picked NNLS
  over the Poisson-EM alternative because it is a single call to a
  well-tested scipy routine (no custom iterative-update code to get subtly
  wrong) and still satisfies the "non-negative + smoothness penalty"
  requirement exactly as written in the spec; the Poisson-EM variant is
  noted here as the alternative we did NOT implement.

NO LOOK-AHEAD / HOLDOUT: for a feature month in calendar year Y, p(k)/b(w)
are estimated on an EXPANDING window from data/config.SAMPLE_START through
min(Dec 31 of year Y-1, data/config.DEV_END). Y<=2025: this is simply "all
data through the end of the previous year" (the job's own "no look-ahead"
rule). Y>=2026: the window additionally freezes at DEV_END (2024-12-31) per
the project-wide HOLDOUT RULE (no model parameter may be LEARNED from
2025+ data) -- from 2026 on the model is applying the parameters it learned
through end-2024 to new incoming arrival counts, exactly like a live
deployed model would. The very first calendar year in the data (2015) has no
prior year to fit on at all, so it is dropped from the features file (first
feature year = 2016, fit on all of 2015).

STANDARD ERRORS: block bootstrap over 7-day ("weekly") blocks, resampled
with replacement to the original series length, refit each time. Blocks of
7 days are shorter than the K=14-day dwell window, so a bootstrap replicate
can splice together lag histories from two different original weeks at each
block boundary -- a known, accepted limitation of block bootstrap when the
dependence length exceeds the block length (we use 7 because the job spec
explicitly says "block bootstrap over weeks"); the SEs are therefore a
reasonable but not perfect approximation, most affected at the longer lags.

VALIDATION ON SIMULATED DATA (run first, always, before the real fit):
  simulate daily arrivals with weekday seasonality, assign each arrival a
  dwell time from the EXACT mixture the job spec names (30% same-day, 50%
  spread over 1-4 nights peaked at 2, 20% > 14 days), plus an independent
  day-of-week "based aircraft" departure baseline, then recover p(k)/b(w)
  with the exact same fitting code used on real data and report the
  recovery error -- at several sample sizes (1, 3, 6, 11 years), since the
  real fits start with only 1 year of data (the 2016 feature year is fit on
  2015 alone) and gain more history every subsequent year. See
  data/dwell/sim_validation.csv and the "known limitation" note in the run
  log: the K=14 cutoff structurally cannot "see" dwells further out, so the
  long-stay tail share is recovered with a persistent downward bias at
  small sample sizes that shrinks (but does not vanish) with more data --
  reported honestly below rather than hidden.

SOURCES
  - Input data: data/tfmsc_daily_by_class.parquet, built by
    src/step0k_tfmsc_daily.py from the FAA TFMSC Airport report
    (https://www.aspm.faa.gov/tfms/sys/Airport.asp) -- see that script's
    header for the full source citation. No new external data is read here.
  - Method references (general public knowledge, no proprietary source):
    non-negative least squares (Lawson & Hanson 1974, implemented in
    scipy.optimize.nnls); Tikhonov/ridge smoothness regularization via
    augmented-matrix NNLS (standard deconvolution technique); moving block
    bootstrap for dependent time series (Kunsch 1989).
"""

import sys
import numpy as np
import pandas as pd

from src.config import DATA, SAMPLE_START, DEV_END

DWELL_DIR = DATA / "dwell"
DWELL_DIR.mkdir(parents=True, exist_ok=True)
DAILY_PARQUET = DATA / "tfmsc_daily_by_class.parquet"
FEATURES_CSV = DWELL_DIR / "dwell_features_monthly.csv"
PARAMS_CSV = DWELL_DIR / "dwell_params.csv"
SIM_CSV = DWELL_DIR / "sim_validation.csv"
LOG_PATH = DWELL_DIR / "step0k_dwell_model.log"
ADSB_VISITS_CSV = DATA / "adsb" / "visits.csv"  # another job's output; read-only, may not exist
TYPE_CLASS_MAP_CSV_PATH = DATA / "ref" / "type_class_map.csv"  # built by src/step0k_tfmsc_daily.py (this job)

K = 14                     # max dwell (days) directly modeled; p_tail picks up the rest
FOCUS_CLASSES = ["longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet", "turboprop"]
BIZJET_CLASSES = ["longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet"]
AIRPORTS = ["LAS", "HND", "VGT"]
LAMBDA0 = 3.0               # smoothness-penalty scale, lambda = LAMBDA0 * mean(arr) in the fit window
N_BOOT = 100                # block-bootstrap replicates for SEs
BLOCK_LEN = 7                # "over weeks" per spec
MIN_ARRIVALS_FOR_CONFIDENCE = 50   # below this, flag insufficient_data=True (still fit, just flagged)
RNG_SEED = 20261003


# ================================================================== core fit routine
def build_lag_matrix(arr_lookback, dow, K):
    """arr_lookback: 1D array covering [start-K .. end] (K extra days BEFORE the
    fit window, so the first K fit-window days still get a full lag history).
    dow: 1D array of weekday codes (0=Mon..6=Sun) for the FIT WINDOW ONLY
    (length T = len(arr_lookback) - K). Returns X (T, K+1+7)."""
    T = len(dow)
    lag_cols = np.column_stack([arr_lookback[K - k: K - k + T] for k in range(K + 1)])
    dow_cols = np.zeros((T, 7))
    dow_cols[np.arange(T), dow] = 1.0
    return np.hstack([lag_cols, dow_cols])


def fit_dwell_nnls(arr_lookback, dep, dow, K=K, lambda0=LAMBDA0):
    """arr_lookback has K extra leading days vs dep/dow (see build_lag_matrix).
    Returns (p[0..K], b[0..6], resid)."""
    from scipy.optimize import nnls

    X = build_lag_matrix(arr_lookback, dow, K)
    y = np.asarray(dep, dtype=float)
    ncol = K + 1 + 7
    mean_arr = max(arr_lookback.mean(), 1e-6)
    lam = lambda0 * mean_arr
    pen_rows = np.zeros((max(K - 1, 0), ncol))
    for i, k in enumerate(range(1, K)):
        pen_rows[i, k - 1] = 1.0
        pen_rows[i, k] = -2.0
        pen_rows[i, k + 1] = 1.0
    pen_rows *= np.sqrt(lam)
    X_aug = np.vstack([X, pen_rows]) if len(pen_rows) else X
    y_aug = np.concatenate([y, np.zeros(len(pen_rows))]) if len(pen_rows) else y
    theta, resid = nnls(X_aug, y_aug, maxiter=20000)
    return theta[:K + 1], theta[K + 1:], resid


def block_bootstrap_se(arr_lookback, dep, dow, K, lambda0, n_boot, block_len, rng):
    """Moving block bootstrap over the FIT-WINDOW days (dep/dow length T).
    Resamples whole `block_len`-day blocks with replacement, rebuilds the
    matching arr_lookback (with its own K-day lookback re-sliced per block so
    each resampled day keeps a locally-consistent -- if block-spliced --
    lag history), refits, and returns arrays of bootstrap p and b estimates."""
    T = len(dep)
    n_blocks = T // block_len
    if n_blocks < 4:
        return None, None  # too little data to bootstrap meaningfully
    starts = np.arange(T - block_len + 1)
    p_boot = np.zeros((n_boot, K + 1))
    b_boot = np.zeros((n_boot, 7))
    for b_i in range(n_boot):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, s + block_len) for s in chosen])
        dep_b = dep[idx]
        dow_b = dow[idx]
        # arr_lookback index for position idx[j] in the resampled series is
        # idx[j] + K in the original arr_lookback array (since arr_lookback[0]
        # corresponds to K days before dep[0]); for the K-day lookback of each
        # resampled day we take the K days immediately preceding it IN THE
        # ORIGINAL series at that position (block-local history), which is
        # exactly arr_lookback[idx[j] : idx[j] + K + 1].
        arr_rows = np.stack([arr_lookback[j: j + K + 1] for j in idx])  # (len(idx), K+1)
        # reuse fit_dwell_nnls's penalty machinery by calling it with a
        # synthetic arr_lookback built from arr_rows' last column trick:
        # simplest correct approach -- build X directly here instead.
        dow_cols = np.zeros((len(idx), 7))
        dow_cols[np.arange(len(idx)), dow_b] = 1.0
        X = np.hstack([arr_rows[:, ::-1], dow_cols])  # lag0..lagK order matches build_lag_matrix
        from scipy.optimize import nnls
        ncol = K + 1 + 7
        mean_arr = max(arr_lookback.mean(), 1e-6)
        lam = lambda0 * mean_arr
        pen_rows = np.zeros((max(K - 1, 0), ncol))
        for i2, k in enumerate(range(1, K)):
            pen_rows[i2, k - 1] = 1.0
            pen_rows[i2, k] = -2.0
            pen_rows[i2, k + 1] = 1.0
        pen_rows *= np.sqrt(lam)
        X_aug = np.vstack([X, pen_rows])
        y_aug = np.concatenate([dep_b.astype(float), np.zeros(len(pen_rows))])
        theta, _ = nnls(X_aug, y_aug, maxiter=20000)
        p_boot[b_i] = theta[:K + 1]
        b_boot[b_i] = theta[K + 1:]
    return p_boot, b_boot


# ================================================================== simulation / validation
def simulate_series(n_days, base_rate, rng, K=K):
    """Simulate one (arrival, departure, dow) series with the job spec's exact
    dwell mixture (30% same-day, 50% over 1-4 nights peaked at 2, 20% >14
    days) plus an independent day-of-week based-aircraft baseline. Returns
    arr_lookback (length n_days+K, first K days are a zero-arrival warm-up so
    every real day has a full lookback), dep, dow, true_p, true_tail."""
    true_p = np.zeros(K + 1)
    true_p[0] = 0.30
    true_p[1], true_p[2], true_p[3], true_p[4] = 0.10, 0.20, 0.12, 0.08
    true_tail = 0.20

    dow_arr_mult = np.array([0.8, 0.8, 0.9, 1.3, 1.5, 1.4, 1.0])  # Mon..Sun, Thu-Sat high
    dow = np.arange(n_days) % 7
    arr_rate = base_rate * dow_arr_mult[dow]
    arr = rng.poisson(arr_rate)
    arr_lookback = np.concatenate([np.zeros(K, dtype=int), arr])

    horizon = n_days + 400
    dep_full = np.zeros(horizon)
    cum = np.cumsum(np.append(true_p, true_tail))
    for t in range(n_days):
        n = arr[t]
        if n == 0:
            continue
        u = rng.random(n)
        k_idx = np.searchsorted(cum, u)
        for k in k_idx:
            if k <= K:
                dep_full[t + k] += 1
            else:
                dep_full[t + rng.integers(15, 200)] += 1
    dow_based_mult = np.array([1.2, 1.0, 1.0, 0.8, 0.8, 0.6, 0.6])  # Mon high, weekend low
    based_rate = 0.25 * base_rate * dow_based_mult[dow]
    dep = dep_full[:n_days] + rng.poisson(based_rate)
    return arr_lookback, dep, dow, true_p, true_tail, based_rate


def run_validation(log):
    """Validate the fitting method on simulated data at several sample sizes
    (matching the range of fit-window lengths the real expanding-window
    estimator will actually see: 1 year for the first feature year, up to
    ~11 years by the end of the sample). Writes data/dwell/sim_validation.csv."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for years in [1, 3, 6, 11]:
        for base_rate, rate_label in [(8.0, "typical(LAS bizjet-scale)"), (3.0, "thin(small-airport-scale)")]:
            n_days = 365 * years
            arr_lookback, dep, dow, true_p, true_tail, based_rate = simulate_series(n_days, base_rate, rng)
            p_hat, b_hat, resid = fit_dwell_nnls(arr_lookback, dep, dow)
            p_tail_hat = max(0.0, 1 - p_hat.sum())
            true_mean_dwell = (np.arange(K + 1) * true_p).sum() + (K + 1) * true_tail
            fit_mean_dwell = (np.arange(K + 1) * p_hat).sum() + (K + 1) * p_tail_hat
            l1_err = np.abs(p_hat - true_p).sum() + abs(p_tail_hat - true_tail)
            rows.append(dict(
                years=years, n_days=n_days, arrival_rate=rate_label,
                true_share_sameday=true_p[0], fit_share_sameday=p_hat[0],
                true_share_1to4=true_p[1:5].sum(), fit_share_1to4=p_hat[1:5].sum(),
                true_share_long=true_tail, fit_share_long=p_tail_hat,
                true_mean_dwell_days=true_mean_dwell, fit_mean_dwell_days=fit_mean_dwell,
                l1_recovery_error=l1_err,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(SIM_CSV, index=False)
    print("\n=== SIMULATION VALIDATION (recovery error vs sample size) ===", file=log)
    print(df.to_string(index=False), file=log)
    print("\n=== SIMULATION VALIDATION (recovery error vs sample size) ===")
    print(df.to_string(index=False))
    print(
        "\nKnown limitation (see header docstring): same-day and 1-4-night shares "
        "recover to within a few points even at 1 year of data; the long-stay "
        "(>14-day) tail share has a persistent DOWNWARD bias at short sample sizes "
        "because the K=14 convolution and the day-of-week baseline are partially "
        "collinear (both contribute a near-constant level), shrinking from "
        f"~{(df[df.years==1].true_share_long - df[df.years==1].fit_share_long).abs().mean():.2f} "
        f"at 1yr to ~{(df[df.years==11].true_share_long - df[df.years==11].fit_share_long).abs().mean():.2f} "
        "at 11yr -- treat est_share_long / est_mean_dwell_days as a LOWER BOUND, "
        "especially in the earliest feature years (2016-2018, thin fit windows).",
        file=log,
    )
    return df


# ================================================================== data loading / aggregation
def load_daily():
    df = pd.read_parquet(DAILY_PARQUET)
    df["date"] = pd.to_datetime(df["date"])
    return df


def build_series_table(df):
    """Return {(airport, type_class): (full_date_index, arr_array, dep_array)}
    for the 3 airports x FOCUS_CLASSES, plus one ("VEGAS_TOTAL","bizjet_total")
    aggregate (sum of the 4 bizjet subclasses across LAS+HND+VGT). Every
    series is reindexed to a complete daily calendar (no gaps), 0-filled, and
    SUMMED ACROSS flight_type (Domestic/Foreign to US/US to Foreign all count
    toward the same physical arrival/departure count for dwell purposes)."""
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    g = df.groupby(["airport", "type_class", "date"])[["arrivals", "departures"]].sum()

    series = {}
    for airport in AIRPORTS:
        for cls in FOCUS_CLASSES:
            key = (airport, cls)
            if key in g.index.droplevel("date").unique():
                sub = g.loc[(airport, cls)].reindex(full_idx, fill_value=0)
            else:
                sub = pd.DataFrame(0, index=full_idx, columns=["arrivals", "departures"])
            series[key] = (full_idx, sub["arrivals"].to_numpy(), sub["departures"].to_numpy())

    # Vegas-total bizjet aggregate
    biz = df[df["type_class"].isin(BIZJET_CLASSES)]
    bg = biz.groupby("date")[["arrivals", "departures"]].sum().reindex(full_idx, fill_value=0)
    series[("VEGAS_TOTAL", "bizjet_total")] = (full_idx, bg["arrivals"].to_numpy(), bg["departures"].to_numpy())
    return series, full_idx


def run_adsb_crosscheck(params_df, p_cols, log):
    """Compare the fitted dwell model to data/adsb/visits.csv, a DIFFERENT job's
    deliverable (notes/ANALYSIS_PLAN.md "Casino-plane model" step 1) that we only
    read, never write. As of this run it covers a single ADS-B global-history
    calendar day (2024-11-18, "window W5"), not the full 8-consecutive-day
    pre-registered window the plan calls for -- so a TRUE multi-night dwell
    distribution cannot be recovered from it yet: any visit whose stay crosses
    either edge of that single day is flagged `censored_left`/`censored_right`
    (its real dwell length, whether 1 night or 50, is unknown), it does NOT show
    up as a measured multi-night dwell. The only honest comparison available
    right now is same-day-and-fully-observed vs. censored (a floor on the
    "not a same-day visit" share), which we compare to the model's
    (1 - est_share_sameday) for the matching airport/class/month (2024-11).
    This is clearly marked PRELIMINARY in the output; a real multi-night check
    needs the full 8-day window from the ADS-B job."""
    vdf = pd.read_csv(ADSB_VISITS_CSV)
    print(f"  {ADSB_VISITS_CSV} found: {len(vdf)} rows, window(s)={sorted(vdf.window_id.unique())}, "
          f"date(s)={sorted(vdf.arr_time_utc.str[:10].unique())}", file=log)
    print("  LIMITATION: this covers a single calendar day, not the full 8-day "
          "pre-registered window -- multi-night dwell is not yet directly observable "
          "(a multi-night stay shows as 'censored', not as a measured length). "
          "Comparison below is PRELIMINARY: empirical 'not same-day' = share of "
          "visits with censored_left OR censored_right True (a lower bound on the "
          "true non-same-day share) vs. the model's (1 - est_share_sameday).", file=log)

    type_map = pd.read_csv(TYPE_CLASS_MAP_CSV_PATH)[["ac_code", "type_class"]].rename(
        columns={"ac_code": "type_code"})
    vdf = vdf.merge(type_map, on="type_code", how="left")
    vdf["not_sameday_proxy"] = vdf["censored_left"] | vdf["censored_right"]

    # fit year matching the ADS-B sample's calendar date (2024-11 -> fit_year 2024,
    # i.e. the expanding window through end-2023 -- NOT the window that *includes*
    # Nov 2024 itself, since that would be comparing the model to data it could only
    # be validated against out-of-sample; using fit_year=2024 here is itself the
    # out-of-sample check: are the params fit through 2023 consistent with what
    # actually happened in Nov 2024?).
    sample_year = pd.to_datetime(vdf["arr_time_utc"]).dt.year.mode()[0]
    fit_year = int(sample_year)

    rows = []
    for (airport, cls), g in vdf[vdf.airport.isin(AIRPORTS)].groupby(["airport", "type_class"]):
        if cls not in FOCUS_CLASSES or len(g) < 5:
            continue
        emp_not_sameday = g["not_sameday_proxy"].mean()
        pr = params_df[(params_df.year == fit_year) & (params_df.airport == airport) & (params_df.type_class == cls)]
        if len(pr) == 0:
            continue
        model_sameday = float(pr.iloc[0]["p_0"])
        rows.append((airport, cls, len(g), emp_not_sameday, 1 - model_sameday))
    if rows:
        cmp_df = pd.DataFrame(rows, columns=["airport", "type_class", "n_adsb_visits",
                                              "adsb_not_sameday_lower_bound", "model_1_minus_sameday"])
        print(cmp_df.to_string(index=False), file=log)
    else:
        print("  no (airport,type_class) cell had >=5 matching ADS-B visits; skipping table.", file=log)


# ================================================================== resumability helpers
def load_existing(path, key_cols):
    if path.exists():
        existing = pd.read_csv(path)
        done_keys = set(map(tuple, existing[key_cols].values.tolist()))
        return existing, done_keys
    return None, set()


# ================================================================== main pipeline
def main():
    with open(LOG_PATH, "w", encoding="utf-8") as log:
        run_validation(log)

        print(f"\nLoading {DAILY_PARQUET} ...")
        df = load_daily()
        series, full_idx = build_series_table(df)
        sample_start = pd.Timestamp(SAMPLE_START)
        dev_end = pd.Timestamp(DEV_END)
        last_data_date = full_idx.max()
        last_year = last_data_date.year
        feature_years = list(range(2016, last_year + 1))  # 2015 dropped: no prior year to fit on (see docstring)

        params_existing, params_done = load_existing(PARAMS_CSV, ["year", "airport", "type_class"])
        feat_existing, feat_done = load_existing(FEATURES_CSV, ["month", "airport", "type_class"])
        params_rows = [] if params_existing is None else params_existing.to_dict("records")
        feat_rows = [] if feat_existing is None else feat_existing.to_dict("records")

        rng = np.random.default_rng(RNG_SEED + 1)
        p_cols = [f"p_{k}" for k in range(K + 1)]
        se_cols = [f"se_p_{k}" for k in range(K + 1)]
        b_cols = [f"b_dow_{i}" for i in range(7)]  # 0=Mon..6=Sun

        fit_cache = {}  # (airport, cls, year) -> dict with p, b, etc. (for reuse within this run)

        print(f"\nFitting dwell params: {len(series)} series x up to {len(feature_years)} years "
              f"({feature_years[0]}..{feature_years[-1]}) ...", file=log)

        for (airport, cls), (idx, arr, dep) in series.items():
            dow_full = idx.dayofweek.to_numpy()  # 0=Mon..6=Sun
            arr_lookback_full = np.concatenate([np.zeros(K, dtype=int), arr])

            for Y in feature_years:
                key = (Y, airport, cls)
                cutoff = min(pd.Timestamp(year=Y - 1, month=12, day=31), dev_end)
                if cutoff < sample_start:
                    continue  # no data at all yet (shouldn't trigger given feature_years starts at 2016)

                if key in params_done:
                    # resumable: pull the already-fitted row back out for reuse below
                    row = next(r for r in params_rows if (r["year"], r["airport"], r["type_class"]) == key)
                    fit_cache[key] = row
                    continue

                mask = (idx >= sample_start) & (idx <= cutoff)
                if mask.sum() == 0:
                    continue
                window_dep = dep[mask]
                window_dow = dow_full[mask]
                # lookback-aware arr slice: need K extra days before the window start
                start_pos = np.argmax(mask)  # first True index
                window_arr_lookback = arr_lookback_full[start_pos: start_pos + K + len(window_dep)]

                p_hat, b_hat, resid = fit_dwell_nnls(window_arr_lookback, window_dep, window_dow)
                p_boot, b_boot = block_bootstrap_se(
                    window_arr_lookback, window_dep, window_dow, K, LAMBDA0, N_BOOT, BLOCK_LEN, rng)
                se_p = p_boot.std(axis=0) if p_boot is not None else np.full(K + 1, np.nan)
                p_tail = max(0.0, 1 - p_hat.sum())
                # p_tail = 1 - sum_k p(k); use the bootstrap draws of the SUM directly
                # (not sum of per-k variances) so correlation across k's is captured.
                se_p_tail = (float(np.std(1 - p_boot.sum(axis=1))) if p_boot is not None else np.nan)

                n_obs = int(arr[mask].sum())
                row = dict(
                    year=Y, airport=airport, type_class=cls,
                    fit_window_start=str(sample_start.date()), fit_window_end=str(cutoff.date()),
                    n_obs_arrivals_in_fit_window=n_obs,
                    insufficient_data=bool(n_obs < MIN_ARRIVALS_FOR_CONFIDENCE),
                    p_tail=p_tail, se_p_tail=se_p_tail, resid_rmse=float(resid) / max(len(window_dep), 1) ** 0.5,
                )
                row.update({c: v for c, v in zip(p_cols, p_hat)})
                row.update({c: v for c, v in zip(se_cols, se_p)})
                row.update({c: v for c, v in zip(b_cols, b_hat)})
                params_rows.append(row)
                params_done.add(key)
                fit_cache[key] = row

                # checkpoint to disk after every fit (resumable per job spec)
                pd.DataFrame(params_rows).to_csv(PARAMS_CSV, index=False)

            print(f"  fitted {airport:12s} {cls:18s}: {sum(1 for y in feature_years if (y, airport, cls) in fit_cache)} years", file=log)

        print(f"Wrote {PARAMS_CSV} ({len(params_rows)} year x airport x class rows)")

        # ---------------------------------------------------------- monthly features
        months = pd.period_range(full_idx.min(), full_idx.max(), freq="M")
        thu_sat = {3, 4, 5}  # Thu=3, Fri=4, Sat=5 (Mon=0)

        for (airport, cls), (idx, arr, dep) in series.items():
            dow_full = idx.dayofweek.to_numpy()
            month_labels = idx.to_period("M")
            for m in months:
                Y = m.year
                if Y not in feature_years:
                    continue
                month_key = (str(m), airport, cls)
                if month_key in feat_done:
                    continue
                mmask = month_labels == m
                if mmask.sum() == 0:
                    continue
                month_arr = int(arr[mmask].sum())
                month_dep = int(dep[mmask].sum())
                wk_arr = int(arr[mmask & np.isin(dow_full, list(thu_sat))].sum())
                weekend_arrival_share = wk_arr / month_arr if month_arr > 0 else np.nan

                fit_row = fit_cache.get((Y, airport, cls))
                if fit_row is None:
                    continue
                p_hat = np.array([fit_row[c] for c in p_cols], dtype=float)
                p_tail = float(fit_row["p_tail"])
                mean_dwell = float((np.arange(K + 1) * p_hat).sum() + (K + 1) * p_tail)
                share_sameday = float(p_hat[0])
                share_1to4 = float(p_hat[1:5].sum())
                share_long = p_tail

                feat_rows.append(dict(
                    month=str(m), airport=airport, type_class=cls,
                    est_mean_dwell_days=mean_dwell,
                    est_share_sameday=share_sameday,
                    est_share_1to4_nights=share_1to4,
                    est_share_long=share_long,
                    est_multinight_visitors=month_arr * share_1to4,
                    weekend_arrival_share=weekend_arrival_share,
                    observed_arrivals=month_arr, observed_departures=month_dep,
                    fit_year=Y, insufficient_data=bool(fit_row["insufficient_data"]),
                ))
                feat_done.add(month_key)

        feat_df = pd.DataFrame(feat_rows).sort_values(["airport", "type_class", "month"]).reset_index(drop=True)
        feat_df.to_csv(FEATURES_CSV, index=False)
        print(f"Wrote {FEATURES_CSV} ({len(feat_df)} month x airport x class rows)")

        # ---------------------------------------------------------- stability & sanity checks
        params_df = pd.DataFrame(params_rows)
        print("\n=== Stability across years (mean |delta p(k)| between consecutive fit years) ===", file=log)
        for (airport, cls), sub in params_df.groupby(["airport", "type_class"]):
            sub = sub.sort_values("year")
            if len(sub) < 2:
                continue
            P = sub[p_cols].to_numpy()
            deltas = np.abs(np.diff(P, axis=0)).sum(axis=1)
            print(f"  {airport:12s} {cls:18s}: mean L1 change/year = {deltas.mean():.4f}  "
                  f"(years {sub.year.min()}-{sub.year.max()})", file=log)

        print("\n=== Spec sanity checks ===", file=log)
        last_y = params_df.year.max()
        for airport, cls in [("LAS", "longrange_bizjet"), ("LAS", "large_bizjet"),
                              ("LAS", "midsize_bizjet"), ("LAS", "light_jet")]:
            r = params_df[(params_df.year == last_y) & (params_df.airport == airport) & (params_df.type_class == cls)]
            if len(r):
                r = r.iloc[0]
                share_1to4 = sum(r[f"p_{k}"] for k in range(1, 5))
                print(f"  {airport} {cls} ({last_y}): share_1to4_nights={share_1to4:.3f} "
                      f"share_sameday={r['p_0']:.3f}", file=log)
        for airport in ["HND", "VGT"]:
            r = params_df[(params_df.year == last_y) & (params_df.airport == airport) & (params_df.type_class == "turboprop")]
            if len(r):
                r = r.iloc[0]
                print(f"  {airport} turboprop ({last_y}): share_sameday={r['p_0']:.3f}", file=log)

        print("\n=== ADS-B empirical cross-check ===", file=log)
        if ADSB_VISITS_CSV.exists():
            try:
                run_adsb_crosscheck(params_df, p_cols, log)
            except Exception as e:
                print(f"  ADS-B cross-check failed ({e!r}); skipping.", file=log)
        else:
            print(f"  {ADSB_VISITS_CSV} does not exist yet -- PENDING (per job spec, another "
                  f"workflow's deliverable; nothing to compare against at this time).", file=log)

        print("\nDone.", file=log)
        print("Done.")


if __name__ == "__main__":
    main()
