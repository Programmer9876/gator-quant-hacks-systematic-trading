"""
step1_event_study.py -- Step 1 GATE: does the market react to NGCB gaming-revenue releases?

Owned files (per the job spec): this script, results/tables/event_study_*.csv,
results/plots/event_study_*.png, results/checkpoint_step1.md.

Do NOT import src/lib/engine.py, prices.py, costs.py, metrics.py (being fixed elsewhere).
This script reads prices directly from data/ohlcv_daily.csv (adjusted closes) and the
Databento 1-minute parquet files, and only borrows src/lib/calendar.py (NYSE sessions) and
src/lib/signals.py (not actually needed here, kept out) read-only, plus src/lib/runlog.py.

What this does, in plain language
----------------------------------
For every NGCB ("Nevada Gaming Control Board") monthly revenue release R that falls in the
development sample (signal month <= 2024-12, non-COVID month), we build a hedged return:
    hedged = EW(MGM, WYNN) return  -  EW(RRR, BYD) return      (dollar-neutral)
over two windows: close(R-1)->close(R+1) [[PRIMARY]] and close(R-1)->close(R), using
adjusted closes. We then regress that hedged return on the same month's
strip_total_win_yoy, bacc_handle_yoy and hold_luck (jointly and one at a time), with
heteroskedasticity-robust (HC1) standard errors, plus "surprise" versions of each regressor
(this month's value minus the trailing 12-month mean of that same regressor, using only
months strictly before this one -- no look-ahead).
We then run five robustness checks, a 200-window placebo test, a variance-ratio test
(release-window moves vs ordinary moves), and an intraday 30-minute path using 1-minute bars.

GATE: HANDOFF Step 1 defines the event-study window as "from the close before release to the
close after" (= our primary window) and says: if the reaction is unrelated to the numbers
(|t| < 1.5), say so plainly. We apply the gate to the 8 primary-window regressions (raw +
surprise regressors, joint + one-at-a-time). notes/ANALYSIS_PLAN.md phrases it as "if all
|t| < 1.5", so the checkpoint ALSO reports every one of the 16 pre-registered regressions
(both windows) and states plainly whether that stricter all-regressions reading holds, which
regressions cross 1.5 if any, and how that compares with what chance alone produces (the
release returns shuffled across months, and the 200-window placebo's own max |t|). If the gate is
triggered we say the market does not detectably react, flag Sleeves A/B (HANDOFF) as having
limited trading value from this evidence alone, and continue with the rest of the project
regardless, per HANDOFF Step 1. A passed gate is not evidence of a reaction by itself, because
chance alone often reaches 1.5 with this many regressions: a relation is only claimed when the
permutation p-value of max |t| is below 0.05 (permutation_max_t).

Run with:  python -m src.step1_event_study
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.config import DATA, PLOTS, RESULTS, TABLES, COVID_START, COVID_END, DEV_END
from src.lib.calendar import is_trading_day, next_trading_day, prev_trading_day, trading_days
from src.lib.runlog import log_run

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------- palette (dataviz skill)
BLUE = "#2a78d6"      # series 1 / positive
ORANGE = "#eb6834"    # series 2
RED = "#e34948"       # diverging negative pole
GRAY_MID = "#f0efec"  # diverging neutral midpoint
INK = "#0b0b0b"
INK_SECOND = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

RAW_COLS = ["strip_total_win_yoy", "bacc_handle_yoy", "hold_luck"]
BASKET = ["MGM", "WYNN"]
HEDGE = ["RRR", "BYD"]
PRICE_TICKERS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]
MGM_BID_START, MGM_BID_END = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-09-23")
DEV_END_TS = pd.Timestamp(DEV_END)  # NGCB releases its data ~1-4 weeks after month-end, so a
# signal month <= 2024-12 can still carry a release DATE (and therefore a return window) in
# January 2025 -- that is holdout, not dev sample, and must be dropped, not just the month label.

TABLES.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


# ============================================================== data loading
def load_model_data() -> pd.DataFrame:
    df = pd.read_csv(DATA / "model_data.csv")
    df = df.sort_values("month").reset_index(drop=True)
    return df


def load_price_pivot() -> pd.DataFrame:
    """Wide adjusted-close pivot: index=date, columns=ticker, for the 5 names we need."""
    ohlcv = pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])
    ohlcv = ohlcv[ohlcv["ticker"].isin(PRICE_TICKERS)]
    piv = ohlcv.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    return piv


def load_corporate_events() -> pd.DataFrame:
    ce = pd.read_csv(DATA / "corporate_events.csv", parse_dates=["start_date", "end_date"])
    return ce


def load_ngcb_release_notes() -> pd.DataFrame:
    return pd.read_csv(DATA / "ngcb_release_dates.csv")


# ============================================================== surprise helper (past-only)
def trailing12_surprise(df: pd.DataFrame, col: str, covid_col: str = "covid_flag") -> pd.Series:
    """
    surprise_t = value_t - mean(last up-to-12 ELIGIBLE prior values), eligible = non-COVID,
    non-NaN. Needs >= 12 eligible prior values or the surprise is NaN. Strictly past-only:
    month t's own value is never in its own trailing window (no look-ahead).
    df must be sorted by month ascending (chronological); "month" is a "YYYY-MM" string so
    lexical sort == chronological sort.
    """
    vals = df[col].astype(float).to_numpy()
    covid = df[covid_col].to_numpy()
    out = np.full(len(df), np.nan)
    hist: list[float] = []
    for i in range(len(df)):
        if len(hist) >= 12:
            out[i] = vals[i] - np.mean(hist[-12:]) if not np.isnan(vals[i]) else np.nan
        if covid[i] == 0 and not np.isnan(vals[i]):
            hist.append(vals[i])
    return pd.Series(out, index=df.index, name=col + "_surprise")


# ============================================================== event table
def add_surprise_columns(model_data: pd.DataFrame) -> pd.DataFrame:
    """Adds `<col>_surprise` for every RAW_COLS column, computed on the FULL chronological
    series (so later dev-sample lookups have true history), past-only (see trailing12_surprise)."""
    md = model_data.copy()
    for c in RAW_COLS:
        md[c + "_surprise"] = trailing12_surprise(md, c)
    return md


def build_event_table(model_data: pd.DataFrame) -> pd.DataFrame:
    """
    One row per NGCB release in the dev, non-COVID sample (HANDOFF/ANALYSIS_PLAN population).
    Adds the rolled trading-session anchors (pre/event/post) and raw + surprise regressors.
    `model_data` must already carry the `<col>_surprise` columns (see add_surprise_columns).
    """
    md = model_data
    dev = md[(md["month"] <= "2024-12") & (md["covid_flag"] == 0)].copy()
    dev["ngcb_public"] = pd.to_datetime(dev["ngcb_public"])

    bad = [d for d in dev["ngcb_public"] if not is_trading_day(d)]
    if bad:
        # Documented fallback: roll any non-session release date forward to the next session.
        print(f"NOTE: {len(bad)} release date(s) are not NYSE sessions; rolled forward: {bad}")

    dev["event_day"] = dev["ngcb_public"].apply(lambda d: next_trading_day(d, include_self=True))
    dev["pre_day"] = dev["event_day"].apply(prev_trading_day)
    dev["post_day"] = dev["event_day"].apply(next_trading_day)

    # HARD RULE (HANDOFF / docs/DECISIONS.md D8): dev sample only, holdout (2025+) needs explicit
    # owner approval and is never touched here. Filtering on signal month <= 2024-12 is NOT enough:
    # a release dated after month-end lag can land in January 2025 even for a 2024-12 (or 2024-11)
    # signal month, which would price the event off holdout data. Drop any event whose window
    # reaches past DEV_END.
    n_before = len(dev)
    leak = dev[dev["post_day"] > DEV_END_TS]
    if len(leak):
        print(f"NOTE: dropping {len(leak)} release(s) whose window reaches into the 2025+ holdout "
              f"(signal month <= 2024-12 but release date lands in Jan 2025): "
              f"{list(zip(leak['month'], leak['ngcb_public'].dt.date))}")
    dev = dev[dev["post_day"] <= DEV_END_TS]
    assert len(dev) == n_before - len(leak)
    return dev.reset_index(drop=True)


def add_window_returns(events: pd.DataFrame, piv: pd.DataFrame) -> pd.DataFrame:
    """
    Adds per-leg returns and the primary-hedge hedged returns for both windows, plus
    MGM-only / WYNN-only variants (same hedge). `prices_ok` marks rows where every needed
    price (MGM, WYNN, RRR, BYD on pre/event/post day) is available (RRR only trades from its
    2016-04-27 IPO, so earlier releases are dropped here, not silently mispriced).
    """
    ev = events.copy()
    needed = ["MGM", "WYNN", "RRR", "BYD"]

    def px(tkr, day):
        return piv[tkr].get(day, np.nan) if tkr in piv.columns else np.nan

    for tkr in needed:
        ev[f"px_pre_{tkr}"] = ev["pre_day"].apply(lambda d, t=tkr: px(t, d))
        ev[f"px_event_{tkr}"] = ev["event_day"].apply(lambda d, t=tkr: px(t, d))
        ev[f"px_post_{tkr}"] = ev["post_day"].apply(lambda d, t=tkr: px(t, d))

    ev["prices_ok"] = ev[[f"px_{w}_{t}" for w in ("pre", "event", "post") for t in needed]].notna().all(axis=1)

    for tkr in needed:
        ev[f"r1_{tkr}"] = ev[f"px_event_{tkr}"] / ev[f"px_pre_{tkr}"] - 1.0   # close(R-1)->close(R)
        ev[f"r2_{tkr}"] = ev[f"px_post_{tkr}"] / ev[f"px_pre_{tkr}"] - 1.0    # close(R-1)->close(R+1) [primary]

    for w in ("1", "2"):
        basket = ev[[f"r{w}_{t}" for t in BASKET]].mean(axis=1)
        hedge = ev[[f"r{w}_{t}" for t in HEDGE]].mean(axis=1)
        ev[f"basket_ret_{w}"] = basket
        ev[f"hedge_ret_{w}"] = hedge
        ev[f"hedged_ret_{w}"] = basket - hedge
        ev[f"hedged_mgm_only_{w}"] = ev[f"r{w}_MGM"] - hedge
        ev[f"hedged_wynn_only_{w}"] = ev[f"r{w}_WYNN"] - hedge

    return ev


def add_spy_beta_hedge(ev: pd.DataFrame, piv: pd.DataFrame) -> pd.DataFrame:
    """
    Robustness hedge: SPY, sized by the EW(MGM,WYNN) basket's beta vs SPY, estimated from the
    252 NYSE sessions strictly before `pre_day` (no look-ahead). hedged_spy_ret_w = basket_ret_w
    - beta * spy_ret_w.
    """
    ev = ev.copy()
    daily_ret = piv[["MGM", "WYNN", "SPY"]].pct_change()
    basket_daily = daily_ret[["MGM", "WYNN"]].mean(axis=1)
    spy_daily = daily_ret["SPY"]
    all_days = piv.index  # sorted trading days actually present in the price file

    betas = []
    for pre_day in ev["pre_day"]:
        hist_days = all_days[all_days < pre_day][-252:]
        if len(hist_days) < 60:
            betas.append(np.nan)
            continue
        x = spy_daily.reindex(hist_days).dropna()
        y = basket_daily.reindex(hist_days).dropna()
        idx = x.index.intersection(y.index)
        if len(idx) < 60 or x.loc[idx].var() == 0:
            betas.append(np.nan)
            continue
        beta = np.cov(y.loc[idx], x.loc[idx])[0, 1] / np.var(x.loc[idx], ddof=1)
        betas.append(beta)
    ev["beta_spy_252d"] = betas

    piv_spy = piv["SPY"]
    r1_spy = ev.apply(lambda row: piv_spy.get(row["event_day"], np.nan) / piv_spy.get(row["pre_day"], np.nan) - 1.0, axis=1)
    r2_spy = ev.apply(lambda row: piv_spy.get(row["post_day"], np.nan) / piv_spy.get(row["pre_day"], np.nan) - 1.0, axis=1)
    ev["hedged_spy_1"] = ev["basket_ret_1"] - ev["beta_spy_252d"] * r1_spy
    ev["hedged_spy_2"] = ev["basket_ret_2"] - ev["beta_spy_252d"] * r2_spy
    return ev


def flag_mgm_bid_overlap(ev: pd.DataFrame) -> pd.DataFrame:
    """overlaps_mgm_bid = True if [pre_day, post_day] intersects the People Inc. bid window."""
    ev = ev.copy()
    ev["overlaps_mgm_bid"] = (ev["post_day"] >= MGM_BID_START) & (ev["pre_day"] <= MGM_BID_END)
    return ev


# ============================================================== regression suite
_run_counter = {"n": 0}


def run_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], run_family: str, window: str,
            regressor_set: str, spec: str, primary: bool = False) -> pd.DataFrame:
    """
    One HC1-robust OLS fit; returns a tidy one-row-per-term DataFrame, and logs the fit to
    results/runs.csv (every regression we run is a "variant" worth a paper trail).
    """
    sub = df[[y_col] + x_cols].dropna()
    rows = []
    if len(sub) < max(8, len(x_cols) + 3):
        rows.append({
            "run_family": run_family, "window": window, "regressor_set": regressor_set, "spec": spec,
            "term": "const", "coef": np.nan, "se": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "n_obs": len(sub), "r_squared": np.nan, "primary": primary,
        })
        out = pd.DataFrame(rows)
    else:
        X = sm.add_constant(sub[x_cols])
        model = sm.OLS(sub[y_col], X).fit(cov_type="HC1")
        for term in X.columns:
            rows.append({
                "run_family": run_family, "window": window, "regressor_set": regressor_set, "spec": spec,
                "term": term, "coef": model.params[term], "se": model.bse[term],
                "t_stat": model.tvalues[term], "p_value": model.pvalues[term],
                "n_obs": int(model.nobs), "r_squared": model.rsquared, "primary": primary,
            })
        out = pd.DataFrame(rows)

    # --- log every fit to results/runs.csv (paper trail; step rule #2) ---
    _run_counter["n"] += 1
    slope_rows = out[out["term"] != "const"]
    max_abs_t = float(slope_rows["t_stat"].abs().max()) if len(slope_rows) and slope_rows["t_stat"].notna().any() else float("nan")
    log_run(
        step="step1_event_study", sleeve="NGCB_release_reaction",
        variant=f"{run_family}|{window}|{regressor_set}|{spec}",
        params={"y": y_col, "x": x_cols, "window": window, "regressor_set": regressor_set, "run_family": run_family},
        sample="dev",
        metrics={"n_trades": int(out["n_obs"].iloc[0]) if len(out) else 0, "trade_t_stat": max_abs_t},
        notes=f"event-study OLS (HC1); terms={list(out['term'])}; coefs={[round(c,4) if pd.notna(c) else None for c in out['coef']]}",
        primary=primary,
    )
    return out


def regression_suite(ev: pd.DataFrame) -> pd.DataFrame:
    """Runs the full pre-registered set of real-event regressions (both windows x raw/surprise x joint/individual)."""
    all_rows = []
    for window, y_col in (("close(R-1)->close(R+1)_primary", "hedged_ret_2"), ("close(R-1)->close(R)", "hedged_ret_1")):
        is_primary_window = y_col == "hedged_ret_2"
        for regressor_set, cols in (("raw", RAW_COLS), ("surprise", [c + "_surprise" for c in RAW_COLS])):
            is_primary = is_primary_window and regressor_set == "raw"
            all_rows.append(run_ols(ev, y_col, cols, "real_event", window, regressor_set, "joint", primary=is_primary))
            for c in cols:
                all_rows.append(run_ols(ev, y_col, [c], "real_event", window, regressor_set, f"uni_{c}", primary=False))
    return pd.concat(all_rows, ignore_index=True)


def robustness_suite(ev: pd.DataFrame) -> pd.DataFrame:
    """SPY beta-neutral hedge, MGM-only, WYNN-only, with/without the MGM People Inc. bid window.
    All on the primary window (close(R-1)->close(R+1)), raw regressors, joint spec -- the same
    spec as the HANDOFF primary, just with one piece of the construction swapped each time."""
    rows = []
    rows.append(run_ols(ev, "hedged_spy_2", RAW_COLS, "robust_spy_beta_hedge", "primary_2d", "raw", "joint"))
    rows.append(run_ols(ev, "hedged_mgm_only_2", RAW_COLS, "robust_mgm_only_leg", "primary_2d", "raw", "joint"))
    rows.append(run_ols(ev, "hedged_wynn_only_2", RAW_COLS, "robust_wynn_only_leg", "primary_2d", "raw", "joint"))
    rows.append(run_ols(ev, "hedged_ret_2", RAW_COLS, "robust_with_mgm_bid_period", "primary_2d", "raw", "joint"))
    rows.append(run_ols(ev[~ev["overlaps_mgm_bid"]], "hedged_ret_2", RAW_COLS, "robust_without_mgm_bid_period", "primary_2d", "raw", "joint"))
    return pd.concat(rows, ignore_index=True)


def gate_sensitivity_suite(ev_ok: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Outlier-sensitivity check for the Step 1 GATE itself (not just the variance ratio): rerun
    every primary-window regression (raw + surprise regressors, joint + one-at-a-time -- the
    same 8 specs the gate's own max|t| is taken over) after (a) dropping the 2020-02 event alone
    and (b) dropping the 3 release windows with the largest |hedged_ret_2| (the SAME trim
    variance_ratio_test uses). Tester finding (round 2): a hardcoded checkpoint sentence claimed
    dropping these would LOWER the gate's max|t|; recomputing shows the reverse -- it RISES, past
    the 1.5 gate threshold for the 3-outlier trim. This function makes that recompute dynamic
    (no hardcoded numbers) so the checkpoint can report it honestly and it cannot silently drift
    out of sync with the data again.
    """
    abs_rel = ev_ok["hedged_ret_2"].abs()
    largest3_idx = abs_rel.nlargest(min(3, len(ev_ok))).index
    largest3_months = sorted(ev_ok.loc[largest3_idx, "month"].tolist())
    variants = {
        "gate_sensitivity_drop_2020_02": ev_ok[ev_ok["month"] != "2020-02"],
        "gate_sensitivity_drop_3_largest_moves": ev_ok[~ev_ok.index.isin(largest3_idx)],
    }
    rows = []
    for run_family, sub in variants.items():
        for regressor_set, cols in (("raw", RAW_COLS), ("surprise", [c + "_surprise" for c in RAW_COLS])):
            rows.append(run_ols(sub, "hedged_ret_2", cols, run_family,
                                 "close(R-1)->close(R+1)_primary", regressor_set, "joint"))
            for c in cols:
                rows.append(run_ols(sub, "hedged_ret_2", [c], run_family,
                                     "close(R-1)->close(R+1)_primary", regressor_set, f"uni_{c}"))
    return pd.concat(rows, ignore_index=True), largest3_months


def permutation_max_t(ev: pd.DataFrame, n_perm: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """
    What chance alone does to the gate statistic. The release returns are shuffled across the months
    (both windows together), which breaks any link with the released numbers and keeps everything else
    of this sample; each shuffle gets the largest |t| over the same regressions. One row for the 8
    primary-window regressions (the gate) and one for all 16: the observed max |t|, its permutation
    p-value (1 + #{shuffles >= observed}) / (1 + n_perm), the share of shuffles that reach 1.5, and the
    median and 95th percentile of the shuffles. Same HC1 formula as run_ols; nothing is logged, because
    no new regression is tried on the real data here.
    """
    d = ev.dropna(subset=["hedged_ret_1", "hedged_ret_2"])
    months = np.arange(len(d))
    order = np.vstack([months, np.random.default_rng(seed).permuted(np.tile(months, (n_perm, 1)), axis=1)]).T  # column 0 = as observed
    max_t = {}
    for y_col in ("hedged_ret_2", "hedged_ret_1"):
        y = d[y_col].to_numpy(dtype=float)[order]
        best = np.zeros(n_perm + 1)
        for cols in (RAW_COLS, [c + "_surprise" for c in RAW_COLS]):
            for x_cols in [cols] + [[c] for c in cols]:
                x = d[x_cols].to_numpy(dtype=float)
                ok = np.isfinite(x).all(axis=1)
                if ok.sum() < max(8, len(x_cols) + 3):   # run_ols does not fit these either
                    continue
                X = np.column_stack([np.ones(ok.sum()), x[ok]])
                pinv = np.linalg.pinv(X)
                beta = pinv @ y[ok]
                resid2 = (y[ok] - X @ beta) ** 2
                se = np.sqrt((pinv ** 2) @ resid2 * len(X) / (len(X) - X.shape[1]))
                best = np.fmax(best, np.abs(beta[1:] / se[1:]).max(axis=0))
        max_t[y_col] = best
    rows = []
    for name, m in (("primary_window_8", max_t["hedged_ret_2"]), ("both_windows_16", np.maximum(max_t["hedged_ret_2"], max_t["hedged_ret_1"]))):
        observed, null = float(m[0]), m[1:]
        rows.append({"regressions": name, "max_abs_t": observed,
                     "p_perm": (1 + int((null >= observed - 1e-9).sum())) / (1 + n_perm),
                     "share_reaching_1_5": float((null >= 1.5).mean()), "null_median": float(np.median(null)),
                     "null_p95": float(np.quantile(null, 0.95)), "n_releases": len(d), "n_perm": n_perm, "seed": seed})
    return pd.DataFrame(rows)


# ============================================================== "other" trading-day pool
def build_other_window_pool(ev: pd.DataFrame, piv: pd.DataFrame, model_data: pd.DataFrame) -> pd.DataFrame:
    """
    Every NYSE session in [RRR IPO, DEV_END], excluding non-COVID-skip months, that does NOT
    fall inside, or adjacent (+/-1 session) to, any real release's [pre_day, post_day] window
    (so "other" windows never overlap a real event window). Returns one row per anchor day with
    the same hedged_ret_1 / hedged_ret_2 construction as the real events, plus that calendar
    month's raw/surprise regressors (for the placebo regression).
    COVID rule: a window is dropped when its ANCHOR day's month is covid_flag==1 -- the same
    convention as the real events, whose covid_flag is defined on the signal month while the
    return window itself can sit anywhere (e.g. the kept 2020-02 event is priced in March 2020).
    So a pool window anchored 2022-07-01 keeps its 2022-06-30 pre_day; that is deliberate.
    """
    rrr_start = piv["RRR"].first_valid_index()
    days = trading_days(rrr_start, DEV_END)
    months = pd.Series(days).dt.strftime("%Y-%m")
    covid_months = set(model_data.loc[model_data["covid_flag"] == 1, "month"])
    keep = ~months.isin(covid_months)
    days = pd.DatetimeIndex(days[keep.to_numpy()])

    # Build the "near a real event" exclusion set from EVERY NGCB release date in model_data --
    # not just the dev-sample regression events in `ev`. "Non-release window" has to mean
    # non-release in an absolute sense: a COVID-flagged signal month's release still happened on
    # a real calendar day (e.g. the 2022-06 numbers were released 2022-07-28, after the COVID
    # calendar block ends), and a holdout-period release's pre_day can still land on/before
    # DEV_END. Using only `ev` here let a handful of real release days leak into the comparison
    # pool and the placebo sample (tester finding, round 2). Each release gets the same event/
    # pre/post construction as build_event_table, padded by one more session on each side.
    all_release_dates = pd.to_datetime(model_data["ngcb_public"].dropna().unique())
    near = set()
    for pub in all_release_dates:
        event_day = next_trading_day(pub, include_self=True)
        pre_day = prev_trading_day(event_day)
        post_day = next_trading_day(event_day)
        pad_lo = prev_trading_day(pre_day)
        pad_hi = next_trading_day(post_day)
        for d in trading_days(pad_lo, pad_hi):
            near.add(pd.Timestamp(d))
    days = pd.DatetimeIndex([d for d in days if d not in near])

    pos = {d: i for i, d in enumerate(piv.index)}  # for neighbour lookups within the price file's own calendar
    rows = []
    for d in days:
        if d not in pos:
            continue
        i = pos[d]
        if i == 0 or i >= len(piv.index) - 1:
            continue
        pre_day, post_day = piv.index[i - 1], piv.index[i + 1]
        row = {"anchor_day": d, "pre_day": pre_day, "event_day": d, "post_day": post_day, "month": d.strftime("%Y-%m")}
        ok = True
        for tkr in ("MGM", "WYNN", "RRR", "BYD"):
            for w, day in (("pre", pre_day), ("event", d), ("post", post_day)):
                v = piv[tkr].get(day, np.nan)
                if pd.isna(v):
                    ok = False
                row[f"px_{w}_{tkr}"] = v
        row["prices_ok"] = ok
        rows.append(row)
    pool = pd.DataFrame(rows)
    pool = pool[pool["prices_ok"]].reset_index(drop=True)

    # Same holdout guard as build_event_table: the anchor day itself is always <= DEV_END by
    # construction (trading_days(rrr_start, DEV_END) above), but its post_day (the next NYSE
    # session) can roll into January 2025 for the last anchor(s) of the dev sample -- drop those.
    n_before_holdout = len(pool)
    pool = pool[pool["post_day"] <= DEV_END_TS].reset_index(drop=True)
    n_dropped_holdout = n_before_holdout - len(pool)
    if n_dropped_holdout:
        print(f"NOTE: dropping {n_dropped_holdout} 'other window' anchor(s) whose post_day reaches "
              f"into the 2025+ holdout.")

    for tkr in ("MGM", "WYNN", "RRR", "BYD"):
        pool[f"r1_{tkr}"] = pool[f"px_event_{tkr}"] / pool[f"px_pre_{tkr}"] - 1.0
        pool[f"r2_{tkr}"] = pool[f"px_post_{tkr}"] / pool[f"px_pre_{tkr}"] - 1.0
    for w in ("1", "2"):
        basket = pool[[f"r{w}_{t}" for t in BASKET]].mean(axis=1)
        hedge = pool[[f"r{w}_{t}" for t in HEDGE]].mean(axis=1)
        pool[f"hedged_ret_{w}"] = basket - hedge

    md_idx = model_data.set_index("month")
    for c in RAW_COLS:
        pool[c] = pool["month"].map(md_idx[c])
        pool[c + "_surprise"] = pool["month"].map(md_idx[c + "_surprise"])
    return pool


# ============================================================== variance ratio
def variance_ratio_test(ev: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """|hedged_ret_2| and var(hedged_ret_2): release windows vs the full 'other windows' pool.
    Reports the classic variance-ratio F-test and a Welch t-test on |hedged ret| means, PLUS two
    robustness pieces the classic F-test is known to miss:
      (a) Brown-Forsythe (median-centered Levene) and Mann-Whitney-U on |ret|, which do not
          assume normality/thin tails (the F-test for equal variances is notoriously sensitive to
          excess kurtosis, and the pool here is ~1200 overlapping, non-independent 2-day windows,
          so its F-df are optimistic regardless of distribution shape);
      (b) the ratio without the 3 release windows with the largest |hedged_ret_2|, and without the
          2020-02 release (priced in the March 2020 crash; the pool has no such days). Plain numbers:
          dropping the largest moves of ONE group practically always lowers the ratio, also when every
          release window is more volatile, so they cannot tell a broad effect from a few outliers. The
          Mann-Whitney test on |ret| can: it compares the typical move. It is repeated without the
          2020-02 release, which has nothing comparable in the pool.
    """
    rel = ev.loc[ev["prices_ok"], ["month", "hedged_ret_2"]].dropna(subset=["hedged_ret_2"])
    oth = pool["hedged_ret_2"].dropna()
    rel_ret = rel["hedged_ret_2"]

    var_rel, var_oth = rel_ret.var(ddof=1), oth.var(ddof=1)
    f_stat = var_rel / var_oth
    df1, df2 = len(rel_ret) - 1, len(oth) - 1
    p_two_sided = 2 * min(stats.f.cdf(f_stat, df1, df2), stats.f.sf(f_stat, df1, df2))

    abs_rel, abs_oth = rel_ret.abs(), oth.abs()
    t_stat, t_p = stats.ttest_ind(abs_rel, abs_oth, equal_var=False)

    # (a) distribution-robust alternatives to the F-test
    bf_stat, bf_p = stats.levene(rel_ret, oth, center="median")  # Brown-Forsythe
    mw_stat, mw_p = stats.mannwhitneyu(abs_rel, abs_oth, alternative="two-sided")

    # (b) outlier sensitivity: drop the 3 largest |hedged_ret_2| release windows, recompute ratio
    n_trim = min(3, len(rel_ret))
    trim_idx = abs_rel.nlargest(n_trim).index
    trimmed_months = rel.loc[trim_idx, "month"].tolist()
    rel_trimmed = rel_ret.drop(trim_idx)
    trimmed_var = rel_trimmed.var(ddof=1)
    trimmed_ratio = trimmed_var / var_oth
    without_crash = rel.loc[rel["month"] != "2020-02", "hedged_ret_2"]
    mw_stat_wc, mw_p_wc = stats.mannwhitneyu(without_crash.abs(), abs_oth, alternative="two-sided")

    out = pd.DataFrame([
        {"group": "release_windows", "n": len(rel_ret), "mean_abs_hedged_ret": abs_rel.mean(), "var_hedged_ret": var_rel},
        {"group": "other_windows", "n": len(oth), "mean_abs_hedged_ret": abs_oth.mean(), "var_hedged_ret": var_oth},
        {"group": "ratio_release_over_other", "n": np.nan,
         "mean_abs_hedged_ret": abs_rel.mean() / abs_oth.mean(), "var_hedged_ret": f_stat},
        {"group": "tests", "n": np.nan, "mean_abs_hedged_ret": f"welch_t={t_stat:.3f}, p={t_p:.4f}",
         "var_hedged_ret": f"F={f_stat:.3f} (df={df1},{df2}), two_sided_p={p_two_sided:.4f}"},
        {"group": "robust_tests", "n": np.nan,
         "mean_abs_hedged_ret": f"mann_whitney_U={mw_stat:.1f}, p={mw_p:.4f}",
         "var_hedged_ret": f"brown_forsythe_levene_W={bf_stat:.3f}, p={bf_p:.4f}"},
        {"group": "excl_3_largest_release_moves", "n": len(rel_trimmed),
         "mean_abs_hedged_ret": f"excluded_months={trimmed_months}",
         "var_hedged_ret": trimmed_ratio},
        {"group": "excl_2020_02_release", "n": len(without_crash),
         "mean_abs_hedged_ret": f"mann_whitney_U={mw_stat_wc:.1f}, p={mw_p_wc:.4f}",
         "var_hedged_ret": without_crash.var(ddof=1) / var_oth},
        # share of all release/other pairs in which the release window has the larger |ret| (0.5 = no difference)
        {"group": "share_release_move_larger", "n": np.nan,
         "mean_abs_hedged_ret": mw_stat / (len(rel_ret) * len(oth)), "var_hedged_ret": np.nan},
    ])
    return out


# ============================================================== placebo
def build_placebo(pool: pd.DataFrame, n: int = 200, seed: int = 42) -> pd.DataFrame:
    """200 random non-release windows (seed 42), restricted to anchors whose calendar month has
    the needed regressors (so the SAME regression spec can be run on them)."""
    eligible = pool[pool[RAW_COLS].notna().all(axis=1)].reset_index(drop=True)
    rng = np.random.RandomState(seed)
    n = min(n, len(eligible))
    idx = rng.choice(len(eligible), size=n, replace=False)
    return eligible.iloc[sorted(idx)].reset_index(drop=True)


def placebo_suite(placebo: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, y_col in (("close(R-1)->close(R+1)_primary", "hedged_ret_2"), ("close(R-1)->close(R)", "hedged_ret_1")):
        for regressor_set, cols in (("raw", RAW_COLS), ("surprise", [c + "_surprise" for c in RAW_COLS])):
            rows.append(run_ols(placebo, y_col, cols, "placebo_200", window, regressor_set, "joint"))
            for c in cols:
                rows.append(run_ols(placebo, y_col, [c], "placebo_200", window, regressor_set, f"uni_{c}"))
    return pd.concat(rows, ignore_index=True)


# ============================================================== intraday 30-min path
# 09:30, 10:00, 10:30, ..., 15:30, 16:00  -> 14 half-hour-grid points spanning the RTH session
# (16:00 doubles as the Nasdaq closing-cross print for WYNN/RRR, captured separately below).
BUCKET_TIMES = ["09:30"] + [f"{h:02d}:{m:02d}" for h in range(10, 16) for m in (0, 30)] + ["16:00"]


BUCKET_MINUTES = np.array([int(t[:2]) * 60 + int(t[3:]) for t in BUCKET_TIMES])  # minutes since midnight

# Listing venue of each leg. The Databento feed is XNAS.ITCH (Nasdaq only). For a Nasdaq-LISTED
# name the 16:00 bar holds the Nasdaq closing cross (= the official close); for an NYSE-listed
# name the official close is the NYSE closing auction, which XNAS data does not carry, and the
# XNAS 16:00 bar, on the minority of days it exists at all, is a thin after-hours print (the
# checkpoint prints the measured counts/volumes). Spec (job brief): "RTH 09:30-16:00 plus the
# 16:00 closing-cross bar for Nasdaq names". Sources: Nasdaq listing -- WYNN (Nasdaq Global
# Select, https://www.nasdaq.com/market-activity/stocks/wynn), RRR (https://www.nasdaq.com/
# market-activity/stocks/rrr); NYSE listing -- MGM (https://www.nyse.com/quote/XNYS:MGM),
# BYD (https://www.nyse.com/quote/XNYS:BYD).
NASDAQ_LISTED = {"WYNN", "RRR"}


def _load_minute_by_date(sym: str, stats: dict | None = None) -> dict | None:
    """
    Pre-index one symbol's 1-minute bars into {calendar_date: (minute_of_day_sorted_array,
    close_array)}. Keeps the RTH bars (09:30..15:59 opens) for every name and, for the
    Nasdaq-LISTED names only (NASDAQ_LISTED), the 16:00 bar that holds the Nasdaq closing cross
    (flagged rth=False in the file). For NYSE-listed MGM/BYD the last kept bar of a day is the
    15:59 RTH bar (see the NASDAQ_LISTED note). Done ONCE per symbol so the per-event bucket
    lookup below is a cheap array search instead of re-scanning the full ~800k-row file.
    If `stats` (a dict) is passed, this also records per-symbol counts of trading days, 16:00
    bars and the 16:00 bars' median volume, so the checkpoint can print the evidence for the
    keep/drop rule instead of asserting it.
    """
    p = DATA / "raw" / "databento" / "ohlcv-1m" / f"{sym}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["ts", "close", "volume", "rth"])
    ts_local = df["ts"].dt.tz_convert("America/New_York").dt.tz_localize(None) if df["ts"].dt.tz is not None else df["ts"]
    minute_of_day = ts_local.dt.hour.to_numpy() * 60 + ts_local.dt.minute.to_numpy()
    is_1600 = minute_of_day == 16 * 60
    keep_1600 = sym in NASDAQ_LISTED
    if stats is not None:
        vol_1600 = df["volume"].to_numpy()[is_1600]
        stats[sym] = {
            "n_days": int(ts_local.dt.normalize().nunique()),
            "n_1600_bars": int(is_1600.sum()),
            "median_1600_volume": float(np.median(vol_1600)) if len(vol_1600) else float("nan"),
            "keep_1600": keep_1600,
        }
    keep = df["rth"].to_numpy() | (is_1600 if keep_1600 else np.zeros(len(df), dtype=bool))
    date_arr = ts_local.dt.date.to_numpy()[keep]
    minute_of_day = minute_of_day[keep]
    close_arr = df["close"].to_numpy()[keep]

    order = np.lexsort((minute_of_day, date_arr))  # sort by date, then time-of-day within date
    date_arr, minute_of_day, close_arr = date_arr[order], minute_of_day[order], close_arr[order]

    groups = {}
    # date_arr is sorted, so each date's rows are one contiguous block -- split on date changes.
    split_points = np.flatnonzero(date_arr[1:] != date_arr[:-1]) + 1
    for mod_block, close_block, d in zip(
        np.split(minute_of_day, split_points), np.split(close_arr, split_points), np.split(date_arr, split_points)
    ):
        groups[d[0]] = (mod_block, close_block)
    return groups


def _bucket_prices_for_day(day_group, lag: int = 0) -> np.ndarray:
    """
    Vectorized: for one symbol-day, the close of the last 1-minute bar whose OPEN timestamp is
    at or before (bucket time - lag minutes), for every BUCKET_MINUTES grid point. lag=0 is the
    chart's convention (bar opening at 10:00 counts for the "10:00" bucket). A 1-minute bar is
    only fully known one minute after its open, so lag=1 is the strict "known by bucket time"
    rule; the builder computes both and reports the difference instead of asserting it is small.
    """
    if day_group is None:
        return np.full(len(BUCKET_MINUTES), np.nan)
    minutes, closes = day_group
    idx = np.searchsorted(minutes, BUCKET_MINUTES - lag, side="right") - 1
    return np.where(idx >= 0, closes[np.clip(idx, 0, None)], np.nan)


def build_intraday_paths(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Mean cumulative hedged return by 30-min bucket, close(R-1) -> close(R+1), split into the
    top vs bottom tercile of strip_total_win_yoy_surprise. Restricted to events with 1-minute
    coverage (Databento XNAS.ITCH starts 2018-05-01) and a non-missing surprise value.

    Construction (all prices are UNADJUSTED XNAS 1-minute closes -- not the daily adjusted
    closes the regressions use, so the chart's endpoints differ slightly from hedged_ret_2; the
    difference is measured and returned in `diag`, not assumed away):
      * anchor = the last kept 1-minute bar on R-1 (16:00 closing-cross bar for Nasdaq-listed
        WYNN/RRR; 15:59 RTH bar for NYSE-listed MGM/BYD -- see NASDAQ_LISTED);
      * bucket point = last bar whose open is at or before the bucket time (lag=0, the chart),
        also computed with the strict known-by-bucket-time rule (lag=1) for the caveat;
      * hedged = mean(MGM, WYNN) - mean(RRR, BYD) ONLY when all four legs have a bar; if any
        leg has no XNAS bar at or before the bucket time (happens for thin names at 09:30),
        that event's point is left blank (NaN) rather than silently falling back to a
        single-name basket or hedge.

    Returns (summary, detail, diag):
      summary -- per tercile x bucket: mean/sem/n of the chart convention plus mean_known/n_known
                 under the strict known-time rule;
      detail  -- per-event tercile assignment;
      diag    -- the numbers the checkpoint's caveats are built from (worst single-event shift
                 between the two timing rules, worst tercile-mean shift, chart-endpoint vs daily
                 hedged_ret_2 discrepancy, missing-leg counts, 16:00-bar statistics per symbol).
    """
    legs = BASKET + HEDGE
    minute_start = pd.Timestamp("2018-05-01")
    elig = ev[(ev["pre_day"] >= minute_start) & ev["strip_total_win_yoy_surprise"].notna() & ev["prices_ok"]].copy()

    bar_stats: dict = {}
    bars = {s: _load_minute_by_date(s, bar_stats) for s in legs}
    missing_syms = [s for s, b in bars.items() if b is None]
    if missing_syms:
        print(f"NOTE: no 1-minute parquet for {missing_syms}; intraday path skipped for those symbols.")
        return pd.DataFrame(), pd.DataFrame(), {}

    elig["tercile"] = pd.qcut(elig["strip_total_win_yoy_surprise"], 3, labels=["bottom", "mid", "top"])

    n_b = len(BUCKET_TIMES)
    timeline = [("pre", "16:00", -1)] + [("event", t, i) for i, t in enumerate(BUCKET_TIMES)] + [("post", t, i) for i, t in enumerate(BUCKET_TIMES)]
    detail_rows, path_rows, end_rows = [], [], []
    missing_by_bucket: dict[str, int] = {}
    missing_by_symbol: dict[str, int] = {s: 0 for s in legs}
    worst_shift, worst_shift_where = 0.0, None

    for _, r in elig.iterrows():
        anchor = {}
        for s in legs:
            g = bars[s].get(r["pre_day"].date())
            anchor[s] = g[1][-1] if g is not None and len(g[1]) else np.nan
        # cum[lag][(sym, role)] = cumulative return vs the anchor, one value per bucket
        cum = {0: {}, 1: {}}
        for s in legs:
            for role, day in (("event", r["event_day"]), ("post", r["post_day"])):
                g = bars[s].get(day.date())
                for lag in (0, 1):
                    px = _bucket_prices_for_day(g, lag)
                    if pd.notna(anchor[s]) and anchor[s] != 0:
                        cum[lag][(s, role)] = px / anchor[s] - 1.0
                    else:
                        cum[lag][(s, role)] = np.full(n_b, np.nan)

        def hedged_at(lag, role, i):
            vals = np.array([cum[lag][(s, role)][i] for s in legs])
            if np.isnan(vals).any():
                return np.nan  # a leg has no bar yet -> blank, never a single-name fallback
            return vals[:2].mean() - vals[2:].mean()

        for order, (role, t, i) in enumerate(timeline):
            if role == "pre":
                h0 = h1 = 0.0
            else:
                h0, h1 = hedged_at(0, role, i), hedged_at(1, role, i)
                if np.isnan(h0):
                    missing_by_bucket[f"{role}_{t}"] = missing_by_bucket.get(f"{role}_{t}", 0) + 1
                    for s in legs:
                        if np.isnan(cum[0][(s, role)][i]):
                            missing_by_symbol[s] += 1
                d = abs(h0 - h1)
                if not np.isnan(d) and d > worst_shift:
                    worst_shift, worst_shift_where = float(d), (r["month"], f"{role}_{t}")
            path_rows.append({
                "month": r["month"], "tercile": r["tercile"], "order": order,
                "bucket_label": f"{role}_{t}", "hedged_cumret": h0, "hedged_cumret_known": h1,
            })
        end_rows.append({"month": r["month"], "tercile": r["tercile"],
                         "chart_end": hedged_at(0, "post", n_b - 1), "daily_hedged_ret_2": r["hedged_ret_2"]})
        detail_rows.append({"month": r["month"], "strip_surprise": r["strip_total_win_yoy_surprise"], "tercile": r["tercile"]})

    path = pd.DataFrame(path_rows)
    detail = pd.DataFrame(detail_rows)

    def _sem(s):
        k = s.notna().sum()
        return s.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan

    tb = path[path["tercile"].isin(["top", "bottom"])]
    keys = ["tercile", "order", "bucket_label"]
    summary = tb.groupby(keys, observed=True)["hedged_cumret"].agg(mean="mean", sem=_sem, n="count").reset_index()
    known = tb.groupby(keys, observed=True)["hedged_cumret_known"].agg(mean_known="mean", n_known="count").reset_index()
    summary = summary.merge(known, on=keys, how="left").sort_values(["tercile", "order"]).reset_index(drop=True)

    # ---- diagnostics for the checkpoint caveats (computed, never hardcoded) ----
    mean_shift = (summary["mean"] - summary["mean_known"]).abs()
    worst_mean_shift = float(mean_shift.max()) if mean_shift.notna().any() else float("nan")

    end = pd.DataFrame(end_rows)
    end["diff"] = end["chart_end"] - end["daily_hedged_ret_2"]
    i_max = end["diff"].abs().idxmax()
    tercile_end = {}
    for terc in ("top", "bottom"):
        sub = end[end["tercile"] == terc]
        tercile_end[terc] = (float(sub["chart_end"].mean()), float(sub["daily_hedged_ret_2"].mean()))

    # do the two terciles' 95% bands overlap, bucket by bucket (anchor point excluded)?
    piv_m = summary[summary["order"] > 0].pivot(index="order", columns="tercile", values="mean")
    piv_s = summary[summary["order"] > 0].pivot(index="order", columns="tercile", values="sem")
    lo, hi = piv_m - 1.96 * piv_s, piv_m + 1.96 * piv_s
    overlap = (lo["top"] <= hi["bottom"]) & (lo["bottom"] <= hi["top"])
    n_valid = int(overlap.notna().sum())

    diag = {
        "n_events": int(len(elig)),
        "n_points": int(len(elig) * 2 * n_b),
        "n_missing_points": int(sum(missing_by_bucket.values())),
        "missing_by_bucket": missing_by_bucket,
        "missing_by_symbol": {s: int(v) for s, v in missing_by_symbol.items() if v},
        "worst_shift": worst_shift, "worst_shift_where": worst_shift_where,
        "worst_mean_shift": worst_mean_shift,
        "max_end_diff": float(abs(end.loc[i_max, "diff"])), "max_end_diff_month": str(end.loc[i_max, "month"]),
        "mean_end_diff": float(end["diff"].mean()),
        "tercile_end": tercile_end,
        "band_overlap_buckets": int(overlap.sum()), "band_overlap_total": n_valid,
        "bar_stats": bar_stats,
    }
    return summary, detail, diag


# ============================================================== plots
def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_SECOND, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, axis="y", zorder=0)
    ax.set_axisbelow(True)


def plot_coefficients(ols_df: pd.DataFrame, path: Path):
    """Primary-window (close(R-1)->close(R+1)) joint, raw regressors: real event vs 200-window placebo."""
    real = ols_df[(ols_df.run_family == "real_event") & (ols_df.window.str.contains("primary")) &
                  (ols_df.regressor_set == "raw") & (ols_df.spec == "joint") & (ols_df.term != "const")]
    plac = ols_df[(ols_df.run_family == "placebo_200") & (ols_df.window.str.contains("primary")) &
                  (ols_df.regressor_set == "raw") & (ols_df.spec == "joint") & (ols_df.term != "const")]
    terms = list(real["term"])
    x = np.arange(len(terms))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3), facecolor=SURFACE)
    fig.suptitle("Hedged-return reaction to NGCB release numbers (dev sample)", color=INK, fontsize=12, fontweight="bold")

    real_t = real.set_index("term").loc[terms, "t_stat"].to_numpy()
    plac_t = plac.set_index("term").reindex(terms)["t_stat"].to_numpy()
    ax1.bar(x - w / 2, real_t, width=w, color=BLUE, label=f"Real releases (N={int(real['n_obs'].iloc[0])})", zorder=3)
    ax1.bar(x + w / 2, plac_t, width=w, color=ORANGE, label=f"Placebo, 200 random windows", zorder=3)
    ax1.axhline(1.5, color=RED, linewidth=1, linestyle="--", zorder=2)
    ax1.axhline(-1.5, color=RED, linewidth=1, linestyle="--", zorder=2, label="|t| = 1.5 gate")
    ax1.axhline(0, color=AXIS, linewidth=1, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace("_", "\n") for t in terms], fontsize=8, color=INK_SECOND)
    ax1.set_ylabel("t-statistic (HC1)", color=INK_SECOND, fontsize=9)
    ax1.set_title("Joint regression, raw regressors", color=INK, fontsize=10)
    style_axes(ax1)
    ax1.legend(frameon=False, fontsize=8, labelcolor=INK_SECOND, loc="upper right")

    real_c = real.set_index("term").loc[terms, "coef"].to_numpy()
    real_se = real.set_index("term").loc[terms, "se"].to_numpy()
    colors = [BLUE if c >= 0 else RED for c in real_c]
    ax2.bar(x, real_c, yerr=1.96 * real_se, width=0.5, color=colors, zorder=3,
            error_kw={"ecolor": INK_SECOND, "elinewidth": 1, "capsize": 3})
    ax2.axhline(0, color=AXIS, linewidth=1, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.replace("_", "\n") for t in terms], fontsize=8, color=INK_SECOND)
    ax2.set_ylabel("coefficient (95% CI)", color=INK_SECOND, fontsize=9)
    ax2.set_title("Real releases: coefficient size", color=INK, fontsize=10)
    style_axes(ax2)

    fig.text(0.01, 0.01, "Source: data/model_data.csv, data/ohlcv_daily.csv. HC1-robust SEs. Red dashed = Step 1 |t|=1.5 gate.",
              fontsize=7, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_intraday(path_summary: pd.DataFrame, path: Path):
    if path_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=SURFACE)
    for tercile, color in (("top", BLUE), ("bottom", ORANGE)):
        d = path_summary[path_summary.tercile == tercile].sort_values("order")
        ax.plot(d["order"], d["mean"] * 100, color=color, linewidth=2, marker="o", markersize=4,
                label=f"{tercile} tercile of strip_total_win_yoy surprise (N={int(d['n'].max())})", zorder=3)
        ax.fill_between(d["order"], (d["mean"] - 1.96 * d["sem"]) * 100, (d["mean"] + 1.96 * d["sem"]) * 100,
                         color=color, alpha=0.15, zorder=2)
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    n_event_buckets = len(BUCKET_TIMES)
    ax.axvline(1, color=INK_MUTED, linewidth=1, linestyle=":", zorder=1)
    ax.axvline(n_event_buckets, color=INK_MUTED, linewidth=1, linestyle=":", zorder=1)
    labels = sorted(path_summary["order"].unique())
    tick_idx = labels[::3]
    tick_labels = [path_summary.loc[path_summary.order == i, "bucket_label"].iloc[0] for i in tick_idx]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7.5, color=INK_SECOND)
    ax.set_ylabel("mean cumulative hedged return (%)", color=INK_SECOND, fontsize=9)
    ax.set_title("Intraday path: EW(MGM,WYNN) - EW(RRR,BYD), close(R-1) -> close(R+1)", color=INK, fontsize=11, fontweight="bold")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_SECOND, loc="best")
    fig.text(0.01, 0.01, "Dotted lines = release-day open and release-day close. Databento XNAS.ITCH 1-minute bars (unadjusted): "
                         "RTH bars; 16:00 closing-cross bar for Nasdaq-listed WYNN/RRR only.",
              fontsize=7, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_variance_ratio(vr: pd.DataFrame, path: Path):
    rel = vr[vr.group == "release_windows"].iloc[0]
    oth = vr[vr.group == "other_windows"].iloc[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4), facecolor=SURFACE)
    for ax, col, title, mult in ((ax1, "mean_abs_hedged_ret", "Mean |hedged return|", 100),
                                  (ax2, "var_hedged_ret", "Variance of hedged return", 1e4)):
        vals = [rel[col] * mult, oth[col] * mult]
        ax.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.55, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Release windows\n(N={int(rel['n'])})", f"Other windows\n(N={int(oth['n'])})"], fontsize=8.5, color=INK_SECOND)
        unit = "%" if mult == 100 else "(bps^2, x1e-4)"
        ax.set_ylabel(f"{title} {unit}", color=INK_SECOND, fontsize=9)
        style_axes(ax)
    fig.suptitle("Release-window moves vs ordinary 2-day windows (dev sample)", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================== checkpoint writer
def fmt_row(df, term, decimals=5):
    """decimals=5 (not 3): the _yoy regressors are in percent units, so a typical coefficient is
    a few ten-thousandths (e.g. 0.00023) and rounds to a meaningless 0.000 at 3 decimals -- the
    tester's finding. hold_luck coefficients (a fraction, ~0.1) are still perfectly readable with
    the extra digits."""
    if term not in set(df["term"]):
        return "n/a"
    r = df[df.term == term].iloc[0]
    return f"coef={r.coef:.{decimals}f}, t={r.t_stat:.2f}, p={r.p_value:.3f}, N={int(r.n_obs)}"


def _extract_p(s: str) -> float:
    """Pulls the trailing 'p=0.1234' value out of one of variance_ratio_test's formatted
    strings, so the checkpoint prose can compare p-values without re-hardcoding them."""
    import re as _re
    m = _re.search(r"p=([0-9.]+)", str(s))
    return float(m.group(1)) if m else float("nan")


def _share(p: float) -> str:
    """A share as text: '54%', or 'less than 1%'."""
    return "less than 1%" if p < 0.01 else f"{p:.0%}"


def _spec_label(row) -> str:
    """Human label for one regression row: 'close(R-1)->close(R), raw, one-at-a-time'."""
    win = "close(R-1)->close(R+1) [primary]" if "primary" in row.window else row.window
    how = "joint" if row.spec == "joint" else "one-at-a-time"
    return f"{win}, {row.regressor_set}, {how}"


def write_checkpoint(ev, ols_df, robust_df, vr, placebo_ols, release_notes, intraday_summary, intraday_detail,
                     intraday_diag, gate_fail, sens_df, largest3_months, perm) -> str:
    """The report. Every conclusion is chosen from the numbers printed next to it (never fixed text), so a
    re-run on revised or longer data cannot state the opposite of its own table."""
    real = ols_df[ols_df.run_family == "real_event"]
    is_prim = real.window.str.contains("primary")
    primary_joint = real[is_prim & (real.regressor_set == "raw") & (real.spec == "joint")]
    window1_joint = real[(real.window == "close(R-1)->close(R)") & (real.regressor_set == "raw") & (real.spec == "joint")]
    surprise_joint = real[is_prim & (real.regressor_set == "surprise") & (real.spec == "joint")]
    uni_primary = real[is_prim & real.spec.str.startswith("uni_") & (real.regressor_set == "raw") & (real.term != "const")]
    uni_primary_surprise = real[is_prim & real.spec.str.startswith("uni_") & (real.regressor_set == "surprise") & (real.term != "const")]
    uni_window1 = real[(real.window == "close(R-1)->close(R)") & real.spec.str.startswith("uni_") &
                       (real.regressor_set == "raw") & (real.term != "const")]
    window1_surprise_joint = real[(real.window == "close(R-1)->close(R)") & (real.regressor_set == "surprise") & (real.spec == "joint")]
    uni_window1_surprise = real[(real.window == "close(R-1)->close(R)") & real.spec.str.startswith("uni_") &
                                (real.regressor_set == "surprise") & (real.term != "const")]

    # ---- every pre-registered slope t-stat, both windows (the ANALYSIS_PLAN "all |t|" set) ----
    slopes = real[real.term != "const"].copy()
    slopes["abs_t"] = slopes["t_stat"].abs()
    n_prereg = int(slopes.groupby(["window", "regressor_set", "spec"]).ngroups)   # 16
    prim_slopes = slopes[slopes.window.str.contains("primary")]
    sec_slopes = slopes[~slopes.window.str.contains("primary")]
    n_prim_specs = int(prim_slopes.groupby(["regressor_set", "spec"]).ngroups)    # 8
    prim_max_t = float(prim_slopes["abs_t"].max())
    all_max_row = slopes.loc[slopes["abs_t"].idxmax()]
    over = slopes[slopes["abs_t"] >= 1.5].sort_values("abs_t", ascending=False)
    strict_all_below = over.empty
    sec_joint_max = float(sec_slopes[sec_slopes.spec == "joint"]["abs_t"].max())
    sec_surprise_max = float(sec_slopes[sec_slopes.regressor_set == "surprise"]["abs_t"].max())
    plac_slopes = placebo_ols[placebo_ols.term != "const"]
    plac_max_row = plac_slopes.loc[plac_slopes["t_stat"].abs().idxmax()]
    plac_max_t = float(abs(plac_max_row["t_stat"]))

    n_main = int(primary_joint[primary_joint.term != "const"]["n_obs"].iloc[0])
    chance8, chance16 = perm.iloc[0], perm.iloc[1]   # permutation_max_t: the 8 gate regressions / all 16
    n_perm = int(chance8["n_perm"])

    sleeves_note = ("Sleeves A and B (HANDOFF) therefore have limited demonstrated trading value from this "
                    "evidence alone -- we continue building them per the HANDOFF instruction, but this should "
                    "be read as a serious caveat on their expected edge.")
    if gate_fail and strict_all_below:
        gate_line = (f"**GATE TRIGGERED: the market does NOT detectably react to NGCB release numbers** "
                     f"(every one of the {n_prereg} pre-registered regressions, both windows, has |t| < 1.5; "
                     f"max |t| = {float(all_max_row['abs_t']):.2f}). {sleeves_note}")
    elif gate_fail:
        over_txt = "; ".join(f"{_spec_label(r)}: {r.term} t={r.t_stat:.2f} (p={r.p_value:.3f}, N={int(r.n_obs)})"
                             for _, r in over.iterrows())
        # why this is still "no detectable reaction": only the reasons that hold, then what speaks against it
        uni_only = " and to its one-at-a-time specs" if over.spec.str.startswith("uni_").all() else ""
        why = [f"the crossings are confined to the secondary window{uni_only} -- the same window's joint regression "
               f"has max |t| = {sec_joint_max:.2f} and its surprise versions max |t| = {sec_surprise_max:.2f}, and "
               f"the primary-window versions of the same regressors are below 1.5"]
        against = []
        chance_line = (f"a max |t| of {float(all_max_row['abs_t']):.2f} or more over {n_prereg} correlated regressions on "
                       f"N={n_main} comes up in {_share(chance16['p_perm'])} of {n_perm:,} shuffles of the release returns across "
                       f"the months, where no relation can exist; the 200-window placebo below, run on random NON-release "
                       f"days before the numbers are public, itself reaches |t| = {plac_max_t:.2f} "
                       f"({plac_max_row['term']}, {_spec_label(plac_max_row)})")
        (why if chance16["p_perm"] >= 0.05 else against).append(chance_line)
        n_sig = int((over["p_value"] < 0.05).sum())
        if n_sig == 0:
            why.append("no crossing clears the conventional p < 0.05 bar, let alone a multiple-testing correction")
        else:
            against.append(f"{n_sig} of the crossings {'clears' if n_sig == 1 else 'clear'} the conventional p < 0.05 bar "
                           f"(smallest p = {over['p_value'].min():.3f}, no multiple-testing correction applied)")
        numerals = ("i", "ii", "iii")
        why_txt = "; ".join(f"({numerals[i]}) {w}" for i, w in enumerate(why))
        against_txt = f" Against that: {'; '.join(against)}." if against else ""
        if chance16["p_perm"] < 0.05:
            summary = (f"the release-day window shows a relation that is significant at the 5% level (permutation p={chance16['p_perm']:.4f}), "
                       f"and it is no longer detectable at the close after the release. The gate must not be quoted as 'no reaction' "
                       f"without this")
        else:
            summary = (f"the gate is a CLOSE CALL that goes to 'no detectable reaction' on the primary window, with the release-day "
                       f"window showing |t| up to {float(all_max_row['abs_t']):.2f} -- not a clean null")
        gate_line = (
            f"**GATE TRIGGERED on the primary window: the market does NOT detectably react to NGCB release "
            f"numbers over close(R-1) -> close(R+1)** -- all {n_prim_specs} primary-window regressions (raw and "
            f"surprise regressors, joint and one-at-a-time) have |t| < 1.5 (max |t| = {prim_max_t:.2f}). "
            f"{sleeves_note}\n\n"
            f"**Gate scope -- read this before quoting the gate.** The gate above is applied to the PRIMARY window "
            f"only. That is the window HANDOFF Step 1 defines (\"from the close before release to the close "
            f"after\"), but restricting the gate to it is a judgment call made in this script, not something "
            f"HANDOFF, notes/ANALYSIS_PLAN.md or docs/DECISIONS.md spell out. notes/ANALYSIS_PLAN.md phrases the "
            f"gate as \"if ALL |t| < 1.5\", and read literally over all {n_prereg} pre-registered regressions "
            f"(both windows) that condition is **NOT met**: {len(over)} of them reach |t| >= 1.5, all on the "
            f"secondary release-day window close(R-1) -> close(R): {over_txt}. Why the gate is still called "
            f"triggered rather than 'reaction detected': {why_txt}.{against_txt} "
            f"Under the strict all-{n_prereg} reading the verdict would be 'not "
            f"clearly unrelated' rather than 'no reaction', so the honest summary is that {summary}."
        )
    else:
        if chance8["p_perm"] < 0.05:
            verdict = "below 0.05, so the hedged return around NGCB releases does appear related to the released numbers."
        elif chance16["p_perm"] < 0.05:
            verdict = (f"NOT below 0.05, so the primary window gives no evidence of a relation. Over all {n_prereg} regressions it is "
                       f"{chance16['p_perm']:.4f}: the release-day window shows a relation that is significant at the 5% level, and at the "
                       f"close after the release it can no longer be told apart from chance. {sleeves_note}")
        else:
            verdict = (f"NOT below 0.05, so this is no evidence that the hedged return is related to the released numbers. "
                       f"{sleeves_note}")
        gate_line = (f"**Gate passed**: at least one primary-window regression has |t| >= 1.5 (max |t| = "
                     f"{prim_max_t:.2f}). Clearing this loose bar proves nothing by itself: with {n_prim_specs} regressions "
                     f"chance alone clears it in {_share(chance8['share_reaching_1_5'])} of {n_perm:,} shuffles of the release returns "
                     f"across the months (median max |t| {chance8['null_median']:.2f}, 95th percentile {chance8['null_p95']:.2f}). "
                     f"The permutation p-value of the observed max |t| is {chance8['p_perm']:.4f}, {verdict} "
                     f"Regressions at or above 1.5 (both windows): " +
                     "; ".join(f"{_spec_label(r)}: {r.term} t={r.t_stat:.2f}" for _, r in over.iterrows()) + ".")

    rt = release_notes
    n_notes, n_flagged, n_high = rt["release_time_note"].nunique(), int((rt["flagged"] == 1).sum()), int((rt["confidence"] == "high").sum())
    release_time_block = (
        f"- {len(rt)} release dates loaded from `data/ngcb_release_dates.csv`.\n"
        f"- `release_time_note` {'is identical for every row' if n_notes == 1 else f'has {n_notes} different values, for example'}: "
        f"\"{rt['release_time_note'].iloc[0]}\" "
        f"-- **no intraday (hour/minute) release time is recorded in the source NGCB press releases**, "
        f"only the calendar date.\n"
        f"- `flagged` = 0 for {'all ' + str(len(rt)) if not n_flagged else f'{len(rt) - n_flagged} of {len(rt)}'} rows "
        f"({'no case' if not n_flagged else f'{n_flagged} case(s)'} needed the \"last business day of month t+1\" "
        f"fallback); `confidence` = \"high\" for {'all ' + str(len(rt)) if n_high == len(rt) else f'{n_high} of {len(rt)}'} rows.\n"
        f"- Because no intraday time is known, this event study uses whole-session close-to-close "
        f"returns (consistent with docs/DECISIONS.md D3's treatment of unknown release times)."
    )

    mgm_bid_note = (
        "The MGM People Inc. take-private bid window (2026-06-01 to 2026-09-23, "
        "`data/corporate_events.csv`) falls entirely in the 2025+ holdout period, which Step 1 "
        "never touches (dev sample ends 2024-12-31). So **0 of the dev-sample event windows overlap "
        "it**, and the 'with' vs 'without' robustness rows above are identical by construction -- "
        "this check only becomes live once/if the holdout is approved and run."
    )

    biggest = str(ev.loc[ev["hedged_ret_2"].abs().idxmax(), "month"])
    if biggest == "2020-02":
        crash_rank = ", since that one event is also the single largest mover in the sample"
    elif "2020-02" in largest3_months:
        crash_rank = f", since that one event is also one of the {len(largest3_months)} largest movers in the sample"
    else:
        crash_rank = ""
    lines = []
    lines.append("# Step 1 checkpoint -- event study: does the market react to NGCB releases?\n")
    lines.append(f"Script: `src/step1_event_study.py`. Sample: development only (signal month <= 2024-12), "
                 f"COVID months (2020-03..2022-06) skipped. Universe: EW(MGM,WYNN) vs EW(RRR,BYD), dollar-neutral, "
                 f"adjusted closes. RRR IPO'd 2016-04-27, so no event before that date can be priced against the "
                 f"primary hedge -- the usable sample is **N={n_main} releases, {ev['month'].min()} to "
                 f"{ev['month'].max()}** (full detail in `results/tables/event_study_events.csv`).\n")
    lines.append("**Holdout guard:** a signal month <= 2024-12 does not guarantee its release DATE is -- NGCB "
                 "releases with a lag of 1-4 weeks, so the 2024-11 and 2024-12 releases are dated 2025-01-10 and "
                 "2025-01-30. Both are dropped here (their windows would price off 2025 holdout data), which is "
                 f"why N is {n_main}, not the {n_main + 2} you get from the RRR-IPO cut alone. The 2020-02 signal month IS kept: "
                 "its release date (2020-03-26) is not itself a holdout date, even though it falls in the "
                 "March 2020 COVID-crash volatility spike (the covid_flag skip is defined on the signal month, "
                 f"2020-02, which is not flagged). This is a judgment call worth knowing about{crash_rank}: "
                 "see 'Gate robustness: outlier sensitivity' and the variance ratio below for what happens "
                 "if it, or the largest movers, are dropped.\n")

    lines.append("## Release-date / time-of-day coverage\n" + release_time_block + "\n")

    lines.append("## Primary result: OLS of hedged return on the released numbers\n")
    lines.append(f"Primary window = close(R-1) -> close(R+1); y = hedged return; "
                 f"x = strip_total_win_yoy, bacc_handle_yoy, hold_luck (raw units: `_yoy` columns are percent, "
                 f"e.g. -19.47 means -19.47%; hold_luck is a fraction, e.g. 0.03). HC1-robust SEs. N={n_main}.\n")
    lines.append("**Joint regression (primary window, raw regressors):**\n")
    for term in RAW_COLS:
        lines.append(f"- {term}: {fmt_row(primary_joint, term)}")
    lines.append(f"- R^2 = {primary_joint['r_squared'].iloc[0]:.4f}\n")

    lines.append("**One regressor at a time (primary window, raw):**\n")
    for term in RAW_COLS:
        row = uni_primary[uni_primary.term == term]
        lines.append(f"- {term}: {fmt_row(row, term)}")
    lines.append("")

    lines.append("**Surprise versions (value minus trailing-12-month mean, past-only), joint, primary window:**\n")
    for term in RAW_COLS:
        tcol = term + "_surprise"
        lines.append(f"- {tcol}: {fmt_row(surprise_joint, tcol)}")
    lines.append("")

    lines.append("**Surprise versions, one regressor at a time, primary window:**\n")
    for term in RAW_COLS:
        tcol = term + "_surprise"
        lines.append(f"- {tcol}: {fmt_row(uni_primary_surprise[uni_primary_surprise.term == tcol], tcol)}")
    lines.append("")

    lines.append("**Secondary window, close(R-1) -> close(R), joint raw regressors:**\n")
    for term in RAW_COLS:
        lines.append(f"- {term}: {fmt_row(window1_joint, term)}")
    lines.append("")

    lines.append("**Secondary window, close(R-1) -> close(R), one regressor at a time (raw):**\n")
    for term in RAW_COLS:
        lines.append(f"- {term}: {fmt_row(uni_window1[uni_window1.term == term], term)}")
    lines.append("")

    lines.append("**Secondary window, close(R-1) -> close(R), surprise versions (joint, then one at a time):**\n")
    for term in RAW_COLS:
        tcol = term + "_surprise"
        lines.append(f"- joint, {tcol}: {fmt_row(window1_surprise_joint, tcol)}")
    for term in RAW_COLS:
        tcol = term + "_surprise"
        lines.append(f"- one-at-a-time, {tcol}: {fmt_row(uni_window1_surprise[uni_window1_surprise.term == tcol], tcol)}")
    lines.append("")

    all_primary_t = pd.concat([
        primary_joint[primary_joint.term != "const"],
        uni_primary,
    ])["t_stat"].abs()
    lines.append(f"Max |t| across the primary-window raw regressions (joint + one-at-a-time) = "
                 f"{all_primary_t.max():.2f}.  \n"
                 f"Max |t| across all {n_prim_specs} primary-window regressions (raw + surprise, joint + one-at-a-time) = "
                 f"{prim_max_t:.2f}.  \n"
                 f"Max |t| across ALL {n_prereg} pre-registered regressions (both windows) = "
                 f"{float(all_max_row['abs_t']):.2f} ({all_max_row['term']}, {_spec_label(all_max_row)}, "
                 f"p={all_max_row['p_value']:.3f}). Regressions with |t| >= 1.5: "
                 f"{'none' if strict_all_below else ', '.join(f'{r.term} t={r.t_stat:.2f} ({_spec_label(r)})' for _, r in over.iterrows())}.\n")
    lines.append(gate_line + "\n")

    # ---- Gate robustness: outlier sensitivity (tester finding, round 2) ------------------------
    # The old checkpoint HARDCODED a claim that dropping 2020-02 (and the 3-largest-move trim)
    # would LOWER the gate's max|t|. An independent HC1 recompute showed the opposite: it RISES,
    # and crosses the 1.5 gate threshold for the 3-outlier trim. Everything below, the conclusion included,
    # is computed from `sens_df` (gate_sensitivity_suite), so it cannot silently go stale again.
    full_primary_all = ols_df[(ols_df.run_family == "real_event") & (ols_df.window.str.contains("primary")) &
                               (ols_df.term != "const")]
    full_t = float(full_primary_all["t_stat"].abs().max())

    def _sens_max_t(run_family: str) -> float:
        sub = sens_df[(sens_df.run_family == run_family) & (sens_df.term != "const")]
        return float(sub["t_stat"].abs().max())

    def _sens_raw_joint_n(run_family: str) -> int:
        sub = sens_df[(sens_df.run_family == run_family) & (sens_df.regressor_set == "raw") & (sens_df.spec == "joint")]
        return int(sub["n_obs"].iloc[0])

    drop1_t = _sens_max_t("gate_sensitivity_drop_2020_02")
    drop3_t = _sens_max_t("gate_sensitivity_drop_3_largest_moves")
    n_drop1 = _sens_raw_joint_n("gate_sensitivity_drop_2020_02")
    n_drop3 = _sens_raw_joint_n("gate_sensitivity_drop_3_largest_moves")
    n_specs = (len(RAW_COLS) + 1) * 2  # per sample: {joint + 1 uni per regressor} x {raw, surprise}

    lines.append("## Gate robustness: outlier sensitivity\n")
    lines.append(
        f"The regressions above use all N={n_main} dev releases, giving max|t|={full_t:.2f} across every "
        f"primary-window regression (raw AND surprise regressors, joint and one-at-a-time -- {n_specs} "
        f"specs in total). Two sensitivity cuts rerun the SAME {n_specs} specs on a smaller sample: "
        f"dropping the 2020-02 release alone (N={n_drop1} on the raw joint spec; its release date lands in the "
        f"March-2020 COVID-crash volatility spike -- see the holdout-guard note above) takes max|t| from "
        f"{full_t:.2f} to {drop1_t:.2f}, which is **{'ABOVE' if drop1_t >= 1.5 else 'below'} the 1.5 gate threshold**. "
        f"Dropping the {len(largest3_months)} release windows with the single "
        f"largest |hedged return| ({', '.join(largest3_months)}; N={n_drop3} on the raw joint spec -- the SAME "
        f"trim the variance-ratio check below uses) takes it to {drop3_t:.2f}, which is "
        f"**{'ABOVE' if drop3_t >= 1.5 else 'below'} the 1.5 gate threshold**.\n"
    )
    cuts = [("the 2020-02 release", drop1_t), (f"the {len(largest3_months)} largest moves", drop3_t)]
    flips = [f"{name} (max|t|={t:.2f})" for name, t in cuts if (t >= 1.5) == gate_fail]   # cuts that land on the other side of 1.5
    post_hoc = ("two post-hoc cuts of an already-small sample (picking which events to drop after seeing the data is "
                "itself a form of data mining")
    cut_p = float(sens_df.loc[sens_df.term != "const", "p_value"].min())
    if gate_fail and flips and cut_p * _run_counter["n"] < 0.05:
        lines.append(
            f"**The 'no detectable reaction' gate conclusion is SENSITIVE to a few outlier releases: it holds on "
            f"the full sample (max|t|={full_t:.2f} < 1.5) but not without {' or without '.join(flips)}.** The gate is defined on the "
            f"full sample, so it stays triggered, but chance does not explain this: the smallest p-value of the two cuts "
            f"({cut_p:.1e}) stays below 0.05 after a Bonferroni correction for the {_run_counter['n']} regressions of this script. "
            f"A few large moves may hide a reaction on the other releases, so do NOT quote 'no detectable reaction' without "
            f"these cuts.\n"
        )
    elif gate_fail and flips:
        lines.append(
            f"**The 'no detectable reaction' gate conclusion is SENSITIVE to a few outlier releases: it holds on "
            f"the full sample (max|t|={full_t:.2f} < 1.5) but not without {' or without '.join(flips)}.** This does NOT flip the "
            f"conclusion to 'the market reacts' -- the {drop1_t:.2f} and {drop3_t:.2f} t-stats come from {post_hoc}, "
            f"and with {_run_counter['n']} regressions run across this script so far "
            f"this is exactly the kind of crossing that multiple testing predicts somewhere, with no Benjamini-"
            f"Hochberg correction applied here), so they are not strong evidence of a reaction either. The honest "
            f"summary is **'weak and fragile evidence of no reaction,' not 'robustly zero'** -- Sleeves A/B "
            f"(HANDOFF) should be read with that fragility in mind, not as resting on an airtight null result.\n"
        )
    elif gate_fail:
        lines.append(
            f"The 'no detectable reaction' gate conclusion does not depend on these outlier releases: max|t| stays below 1.5 on "
            f"the full sample ({full_t:.2f}) and in both cuts ({drop1_t:.2f} and {drop3_t:.2f}). That is still absence of "
            f"evidence on N={n_main} releases, not proof of a zero reaction.\n"
        )
    elif flips:
        lines.append(
            f"**The passed gate is SENSITIVE to a few outlier releases: max|t| is {full_t:.2f} on the full sample but falls "
            f"below 1.5 without {' or without '.join(flips)}.** These are {post_hoc}), so read them as a "
            f"warning about how few releases carry the result, not as a second test.\n"
        )
    else:
        lines.append(
            f"The passed gate does not depend on these outlier releases: max|t| stays at or above 1.5 on the full sample "
            f"({full_t:.2f}) and in both cuts ({drop1_t:.2f} and {drop3_t:.2f}). What passing is worth is a separate question: see "
            f"the permutation p-value in the gate paragraph above.\n"
        )

    lines.append("## Robustness checks (primary window, raw regressors, joint)\n")
    for fam, label in [
        ("robust_spy_beta_hedge", "SPY beta-neutral hedge (beta from 252 prior sessions)"),
        ("robust_mgm_only_leg", "MGM-only leg (vs EW(RRR,BYD))"),
        ("robust_wynn_only_leg", "WYNN-only leg (vs EW(RRR,BYD))"),
        ("robust_with_mgm_bid_period", "Primary hedge, WITH MGM People Inc. bid-period windows"),
        ("robust_without_mgm_bid_period", "Primary hedge, WITHOUT MGM People Inc. bid-period windows"),
    ]:
        sub = robust_df[robust_df.run_family == fam]
        n_r = int(sub["n_obs"].iloc[0]) if len(sub) else 0
        # name each term explicitly (tester finding: the old "coef=..., coef=..." list with no
        # term labels told the owner nothing about which number belonged to which regressor).
        parts = "; ".join(f"{t}: {fmt_row(sub, t)}" for t in RAW_COLS)
        lines.append(f"- **{label}** (N={n_r}): {parts}")
    lines.append("\n" + mgm_bid_note + "\n")

    lines.append("## Placebo test: 200 random non-release windows (seed 42)\n")
    plac_primary = placebo_ols[(placebo_ols.run_family == "placebo_200") & (placebo_ols.window.str.contains("primary")) &
                                (placebo_ols.regressor_set == "raw") & (placebo_ols.spec == "joint")]
    n_plac = int(plac_primary["n_obs"].iloc[0]) if len(plac_primary) else 0
    n_plac_surprise = int(plac_slopes[plac_slopes.regressor_set == "surprise"]["n_obs"].min())
    n_plac_specs = int(plac_slopes.groupby(["window", "regressor_set", "spec"]).ngroups)
    surprise_n_txt = (f"The surprise specs have N={n_plac_surprise}, not {n_plac}: the trailing-12-month surprise needs 12 "
                      f"eligible prior months, so it is undefined for the earliest windows' months. "
                      if n_plac_surprise < n_plac else "")
    lines.append(f"Same joint, raw-regressor specification run on {n_plac} random dev non-release 2-day windows "
                 f"(each paired with its own calendar month's actual gaming numbers, so this checks whether the "
                 f"regression would \"find something\" on an arbitrary day):\n")
    for term in RAW_COLS:
        lines.append(f"- {term}: {fmt_row(plac_primary, term)}")
    lines.append("")
    lines.append(f"All {n_plac_specs} pre-registered specs (both windows, raw + surprise, joint + one-at-a-time) were also "
                 f"run on the placebo windows (`results/tables/event_study_placebo_ols.csv`). {surprise_n_txt}"
                 f"**The largest placebo |t| is {plac_max_t:.2f}** "
                 f"({plac_max_row['term']}, {_spec_label(plac_max_row)}, p={plac_max_row['p_value']:.3f}, "
                 f"N={int(plac_max_row['n_obs'])}) -- on days before the month's numbers are public, so no reaction to the "
                 f"release is possible (prices may still learn about the month's business while it happens). This is ONE "
                 f"random draw, and another seed gives another number.\n")
    lines.append(f"**Yardstick for the real-event t-stats above:** the real release returns shuffled across the months "
                 f"({n_perm:,} times, so no relation can be left) reach a max |t| over the same {n_prereg} regressions of "
                 f"{chance16['null_median']:.2f} in the median and {chance16['null_p95']:.2f} at the 95th percentile; "
                 f"{_share(chance16['share_reaching_1_5'])} of the shuffles reach 1.5. The real max |t| of "
                 f"{chance16['max_abs_t']:.2f} has a permutation p-value of {chance16['p_perm']:.4f} "
                 f"(for the {n_prim_specs} primary-window regressions alone: {chance8['max_abs_t']:.2f}, "
                 f"p={chance8['p_perm']:.4f}; `results/tables/event_study_gate_permutation.csv`).\n")

    lines.append("## Variance ratio: release windows vs other 2-day windows\n")
    rel = vr[vr.group == "release_windows"].iloc[0]
    oth = vr[vr.group == "other_windows"].iloc[0]
    ratio_row = vr[vr.group == "ratio_release_over_other"].iloc[0]
    test_row = vr[vr.group == "tests"].iloc[0]
    robust_row = vr[vr.group == "robust_tests"].iloc[0]
    trim_row = vr[vr.group == "excl_3_largest_release_moves"].iloc[0]
    crash_row = vr[vr.group == "excl_2020_02_release"].iloc[0]
    larger = float(vr[vr.group == "share_release_move_larger"]["mean_abs_hedged_ret"].iloc[0])
    lines.append(f"- Release windows: N={int(rel['n'])}, mean|hedged ret|={rel['mean_abs_hedged_ret']*100:.3f}%, "
                 f"variance={rel['var_hedged_ret']:.6f}")
    lines.append(f"- Other windows: N={int(oth['n'])}, mean|hedged ret|={oth['mean_abs_hedged_ret']*100:.3f}%, "
                 f"variance={oth['var_hedged_ret']:.6f}")
    lines.append(f"- Ratio (release/other): mean|ret| ratio={ratio_row['mean_abs_hedged_ret']:.2f}x, "
                 f"variance ratio={ratio_row['var_hedged_ret']:.2f}x")
    lines.append(f"- Classic equal-variance F-test: {test_row['var_hedged_ret']}; Welch t on |ret| means: "
                 f"{test_row['mean_abs_hedged_ret']}")
    f_p = _extract_p(test_row["var_hedged_ret"])
    bf_p = _extract_p(robust_row["var_hedged_ret"])
    mw_p = _extract_p(robust_row["mean_abs_hedged_ret"])
    lines.append(f"- **This F-test is not robust to fat tails, and the {int(oth['n'])} 'other window' draws are "
                 f"overlapping consecutive 2-day windows, not independent -- both inflate its apparent "
                 f"significance.** Distribution-robust alternatives: {robust_row['var_hedged_ret']}; "
                 f"{robust_row['mean_abs_hedged_ret']} -- {'both weaker than' if min(bf_p, mw_p) > f_p else 'against'} the F-test's p={f_p:.4f} "
                 f"(Brown-Forsythe/Levene p={bf_p:.4f}, Mann-Whitney on |ret| p={mw_p:.4f}).")
    vr_ratio = float(ratio_row["var_hedged_ret"])
    crash_txt = (f"; without only the 2020-02 release (priced in the March 2020 crash, with no such days among the other "
                 f"windows) it is {crash_row['var_hedged_ret']:.2f}x" if crash_row["n"] < rel["n"] else "")
    lines.append(f"- Outlier sensitivity: without the {int(rel['n']) - int(trim_row['n'])} release windows "
                 f"with the largest |hedged return| ({trim_row['mean_abs_hedged_ret']}) the variance ratio is "
                 f"{trim_row['var_hedged_ret']:.2f}x instead of {vr_ratio:.2f}x{crash_txt}. Dropping the largest moves of ONE "
                 f"group practically always lowers the ratio, also when every release window is more volatile, so these numbers alone "
                 f"cannot say whether the extra variance is broad or comes from a few releases.")
    # the conclusion follows the Mann-Whitney test: it compares the typical move, which a few outliers hardly change. It has
    # to hold without the 2020-02 release too: that is the like-for-like comparison, the pool has no days of the 2020 crash
    mw_p_wc = _extract_p(crash_row["mean_abs_hedged_ret"])
    mw_both = max(mw_p, mw_p_wc)
    wc_txt = (f" with and p={mw_p_wc:.4f} without the 2020-02 release, which has no comparable days among the other windows"
              if crash_row["n"] < rel["n"] else "")
    mw_txt = (f"Mann-Whitney on |ret| p={mw_p:.4f}{wc_txt}; the release window has the larger move in {larger:.1%} of all "
              f"release/other pairs, 50% = no difference")
    if mw_both < 0.05 and larger > 0.5:
        vol_verdict = (f"there is {'weak' if mw_both >= 0.01 else 'clear'} evidence that release windows move more than ordinary 2-day "
                       f"windows in general, not only in a few outliers ({mw_txt})")
    elif mw_both < 0.05:
        vol_verdict = f"the typical release window moves LESS than an ordinary 2-day window ({mw_txt})"
    else:
        vol_verdict = (f"the typical release window does not move detectably more or less than an ordinary 2-day window ({mw_txt}), so the "
                       f"{vr_ratio:.2f}x ratio should NOT be read as reliable evidence that release windows are systematically "
                       f"{'more' if vr_ratio >= 1 else 'less'} volatile")
    lines.append(f"- **Reading:** {vol_verdict}.\n")

    lines.append("## Intraday path (30-minute buckets, 1-minute bars)\n")
    n_top = int((intraday_detail.tercile == "top").sum()) if len(intraday_detail) else 0
    n_bot = int((intraday_detail.tercile == "bottom").sum()) if len(intraday_detail) else 0
    if len(intraday_detail):
        lines.append(f"Restricted to releases with Databento 1-minute coverage (from 2018-05-01) and a non-missing "
                     f"strip_total_win_yoy surprise: top tercile N={n_top}, bottom tercile N={n_bot} "
                     f"(middle tercile dropped from the chart, as usual for a tercile split). "
                     f"See `results/plots/event_study_intraday_path.png` and "
                     f"`results/tables/event_study_intraday_path.csv`.\n")
        dg = intraday_diag
        bs = dg["bar_stats"]
        te = dg["tercile_end"]
        worst_month, worst_bucket = dg["worst_shift_where"] if dg["worst_shift_where"] else ("n/a", "n/a")
        miss_sym = ", ".join(f"{s}: {n}" for s, n in dg["missing_by_symbol"].items()) or "none"
        miss_buckets = ", ".join(f"{b} ({n})" for b, n in sorted(dg["missing_by_bucket"].items())) or "none"
        # how many events actually feed the thinnest bucket of each tercile (so the chart's
        # 09:30 points are not mistaken for full-sample means)
        thin = intraday_summary[intraday_summary["order"] > 0].sort_values("n").groupby("tercile", observed=True).head(1)
        thin_txt = "; ".join(f"{r.tercile}-tercile {r.bucket_label} point averages only N={int(r.n)} of "
                             f"{int(intraday_summary.loc[intraday_summary.tercile == r.tercile, 'n'].max())} events"
                             for r in thin.itertuples())
        lines.append(
            f"**How the chart is built (read before interpreting it).** Every point is the hedged cumulative return "
            f"from an anchor on R-1 to the last 1-minute bar whose OPEN timestamp is at or before the bucket time, "
            f"using UNADJUSTED Databento XNAS.ITCH 1-minute closes -- not the daily adjusted closes the regressions "
            f"above use. RTH bars (09:30-15:59 opens) are used for all four names; the 16:00 bar is kept only for "
            f"the Nasdaq-listed names, where it holds the Nasdaq closing cross "
            f"(WYNN: {bs['WYNN']['n_1600_bars']}/{bs['WYNN']['n_days']} trading days have one, median "
            f"{bs['WYNN']['median_1600_volume']:,.0f} shares; RRR: {bs['RRR']['n_1600_bars']}/{bs['RRR']['n_days']}, "
            f"median {bs['RRR']['median_1600_volume']:,.0f} shares). MGM and BYD are NYSE-listed: their official close "
            f"is the NYSE closing auction, which XNAS data does not carry, and their XNAS 16:00 bar is a thin "
            f"after-hours print on the minority of days it exists at all "
            f"(MGM: {bs['MGM']['n_1600_bars']}/{bs['MGM']['n_days']} days, median {bs['MGM']['median_1600_volume']:,.0f} "
            f"shares; BYD: {bs['BYD']['n_1600_bars']}/{bs['BYD']['n_days']} days, median "
            f"{bs['BYD']['median_1600_volume']:,.0f} shares), so for them the anchor and the \"16:00\" buckets are the "
            f"15:59 RTH bar. Three measured consequences:\n"
            f"- **Endpoints are 1-minute prints, not daily closes.** The chart's close(R-1)->close(R+1) point "
            f"differs from the daily adjusted-close hedged_ret_2 by up to {dg['max_end_diff']*100:.2f}% for a single "
            f"event ({dg['max_end_diff_month']}) and by {abs(te['top'][0]-te['top'][1])*100:.3f}% / "
            f"{abs(te['bottom'][0]-te['bottom'][1])*100:.3f}% on the tercile means (top-tercile mean "
            f"{te['top'][0]*100:+.3f}% on the chart vs {te['top'][1]*100:+.3f}% from daily closes; bottom-tercile "
            f"mean {te['bottom'][0]*100:+.3f}% vs {te['bottom'][1]*100:+.3f}%). The regressions and the gate use the "
            f"daily closes; the chart is descriptive only.\n"
            f"- **Timing.** A 1-minute bar is only fully known one minute after its open timestamp, so the \"10:00\" "
            f"bucket uses the bar that opened at 10:00 (known at 10:01): a 1-minute label shift (documented by "
            f"`tests/test_event_study.py::test_intraday_bucket_uses_only_bars_known_by_bucket_time`, kept as an "
            f"xfail). Recomputing every point under the strict known-by-bucket-time rule (bar open + 1 min <= "
            f"bucket time; `mean_known` in the path table) moves single-event points by roughly "
            f"{dg['worst_shift']*100:.2f}% at most (worst case {worst_month} {worst_bucket}"
            f"{', inside the March-2020 crash' if worst_month == '2020-02' else ''}) and the top/bottom tercile "
            f"means by at most {dg['worst_mean_shift']*100:.3f}%. Neither affects the gate, which never uses "
            f"1-minute bars.\n"
            f"- **Missing legs.** If any of the four names has no XNAS bar at or before a bucket time, that event's "
            f"point is left blank for that bucket (never a single-name basket or hedge): "
            f"{dg['n_missing_points']} of {dg['n_points']} event-bucket points, all in bucket(s) {miss_buckets}; "
            f"legs without a bar: {miss_sym} (a point can miss more than one leg). The thinnest chart points are "
            f"therefore averages over fewer events than the tercile size: {thin_txt}."
        )
    else:
        lines.append("Could not be built (no 1-minute parquet files found for one or more of MGM/WYNN/RRR/BYD).")
    lines.append("")

    lines.append("## Notable secondary observations (not part of the pre-registered gate)\n")
    mgm_hl = robust_df[(robust_df.run_family == "robust_mgm_only_leg") & (robust_df.term == "hold_luck")]
    mgm_t = mgm_hl["t_stat"].iloc[0] if len(mgm_hl) else float("nan")
    spy_strip = robust_df[(robust_df.run_family == "robust_spy_beta_hedge") & (robust_df.term == "strip_total_win_yoy")]
    spy_t = spy_strip["t_stat"].iloc[0] if len(spy_strip) else float("nan")

    # intraday chart direction, computed from the summary table (never hardcoded)
    if len(intraday_summary):
        end_pts = intraday_summary[intraday_summary.bucket_label == "post_16:00"].set_index("tercile")["mean"]
        end_top, end_bot = float(end_pts.get("top", np.nan)), float(end_pts.get("bottom", np.nan))
        sign = lambda v: "negative" if v < 0 else "positive"
        if end_top < end_bot:
            direction = ("in the SIGN you would NOT naively expect (a better-than-trailing strip win surprise "
                         "goes with a LOWER hedged return)")
        else:
            direction = "in the naively expected direction (better surprise, higher hedged return)"
        dg = intraday_diag
        intraday_bullet = (
            f"- The **intraday path chart** shows the top vs bottom strip_total_win_yoy-surprise tercile hedged "
            f"returns ending {direction}: the top-surprise group ends {sign(end_top)} ({end_top*100:+.2f}%), the "
            f"bottom-surprise group ends {sign(end_bot)} ({end_bot*100:+.2f}%), with confidence bands that "
            f"overlap in {dg['band_overlap_buckets']} of {dg['band_overlap_total']} buckets -- i.e. "
            f"{'no visible difference between the groups' if dg['band_overlap_buckets'] == dg['band_overlap_total'] else 'the groups differ visibly in the other buckets'}. "
            f"The chart is descriptive, not a test. Worth a second look with more data (only N={n_top}/{n_bot} per "
            f"tercile here) before reading anything directional into it.\n"
        )
    else:
        intraday_bullet = "- The intraday path chart could not be built (no 1-minute data).\n"

    if not strict_all_below and gate_fail:
        secondary_bullet = (
            f"- The **secondary release-day window close(R-1) -> close(R)** has {len(over)} pre-registered "
            f"regression(s) at or above the 1.5 bar ({', '.join(f'{r.term} t={r.t_stat:.2f}, p={r.p_value:.3f}' for _, r in over.iterrows())}), "
            f"while every primary-window regression is below it. See 'Gate scope' above: this is why the gate is "
            f"not called a clean null, and why the chance yardsticks (the shuffled "
            f"returns and the placebo's own max |t| of {plac_max_t:.2f}) matter.\n"
        )
    else:
        secondary_bullet = ""

    def _against_gate(t: float, p: float) -> str:
        """What a robustness t-stat means next to the 1.5 gate, which it is not part of."""
        if not abs(t) >= 1.5:
            return "below the 1.5 gate threshold. A non-primary robustness variant, listed for the record."
        if p * _run_counter["n"] < 0.05:
            return (f"at or above the 1.5 gate threshold, and its p-value stays below 0.05 after a Bonferroni correction for the "
                    f"{_run_counter['n']} regressions of this script. It is still a robustness variant, not the primary spec.")
        return (f"at or above the 1.5 gate threshold, but this is a robustness variant, not the primary spec, and with "
                f"{_run_counter['n']} regressions run across this script a crossing of a loose threshold like this is what "
                f"multiple testing predicts somewhere by chance (no Benjamini-Hochberg correction applied here; see Step 5 "
                f"correlation-sweep plan for that). Flagged for the record, not treated as a finding.")

    lines.append(
        secondary_bullet +
        f"- The **MGM-only leg** robustness check has hold_luck t={mgm_t:.2f} (p={mgm_hl['p_value'].iloc[0]:.3f}) -- "
        f"{_against_gate(mgm_t, mgm_hl['p_value'].iloc[0])}\n"
        f"- The **SPY beta-neutral hedge** robustness check has strip_total_win_yoy t={spy_t:.2f} "
        f"(p={spy_strip['p_value'].iloc[0]:.3f}) -- {_against_gate(spy_t, spy_strip['p_value'].iloc[0])}\n"
        + intraday_bullet +
        f"- The **variance ratio** (release vs other 2-day windows, {vr_ratio:.2f}x; F-test p={f_p:.4f}, which is not robust to "
        f"fat tails or to the pool's overlapping windows): {vol_verdict}. This is about the SIZE of the moves only; whether the "
        f"released numbers explain them is what the gate above tests.\n"
    )

    lines.append("## Files written\n")
    lines.append("- `results/tables/event_study_events.csv` -- one row per dev-sample release, all windows/legs/regressors\n"
                 "- `results/tables/event_study_ols.csv` -- every regression term (real + robustness + placebo)\n"
                 "- `results/tables/event_study_other_windows.csv` -- the 'other windows' pool used for the placebo/variance-ratio tests\n"
                 "- `results/tables/event_study_variance_ratio.csv`\n"
                 "- `results/tables/event_study_gate_sensitivity.csv` -- the drop-2020-02 / drop-3-largest-moves regressions behind 'Gate robustness: outlier sensitivity' above\n"
                 "- `results/tables/event_study_gate_permutation.csv` -- max |t| of the shuffled release returns: how often chance alone passes the gate\n"
                 "- `results/tables/event_study_intraday_path.csv`, `event_study_intraday_detail.csv`\n"
                 "- `results/plots/event_study_coefficients.png`, `event_study_intraday_path.png`, `event_study_variance_ratio.png`\n"
                 "- Every regression above is also appended to `results/runs.csv` (step=step1_event_study).\n")

    text = "\n".join(lines)
    (RESULTS / "checkpoint_step1.md").write_text(text, encoding="utf-8")
    return text


# ============================================================== main
def main():
    print("Loading data...")
    model_data = add_surprise_columns(load_model_data())
    piv = load_price_pivot()
    corp_events = load_corporate_events()
    release_notes = load_ngcb_release_notes()

    print("Building event table...")
    ev = build_event_table(model_data)
    ev = add_window_returns(ev, piv)
    ev = add_spy_beta_hedge(ev, piv)
    ev = flag_mgm_bid_overlap(ev)

    n_dropped = (~ev["prices_ok"]).sum()
    print(f"{len(ev)} dev non-COVID release months; {n_dropped} dropped for missing prices (pre-RRR-IPO).")
    ev_ok = ev[ev["prices_ok"]].reset_index(drop=True)

    print("Running the pre-registered regression suite...")
    ols_real = regression_suite(ev_ok)
    ols_robust = robustness_suite(ev_ok)

    print("Gate outlier-sensitivity check (drop 2020-02; drop 3 largest release moves)...")
    ols_sensitivity, largest3_months = gate_sensitivity_suite(ev_ok)

    print("Permutation test of max |t| (release returns shuffled across months)...")
    perm = permutation_max_t(ev_ok)

    print("Building the 'other windows' pool (for placebo + variance ratio)...")
    pool = build_other_window_pool(ev_ok, piv, model_data)

    print("Variance ratio test...")
    vr = variance_ratio_test(ev_ok, pool)

    print("Placebo test (200 random windows, seed 42)...")
    placebo = build_placebo(pool, n=200, seed=42)
    ols_placebo = placebo_suite(placebo)

    print("Intraday 30-minute path...")
    intraday_summary, intraday_detail, intraday_diag = build_intraday_paths(ev_ok)

    # ---- gate check: all |t| < 1.5 on the 8 primary-window regressions (raw + surprise, joint + uni).
    # The checkpoint also reports the strict all-16-regressions (both windows) reading and says
    # plainly whether it holds -- see the module docstring and the 'Gate scope' paragraph.
    primary_block = ols_real[(ols_real.run_family == "real_event") & (ols_real.window.str.contains("primary")) &
                              (ols_real.term != "const")]
    gate_fail = bool((primary_block["t_stat"].abs() < 1.5).all())
    all_block = ols_real[(ols_real.run_family == "real_event") & (ols_real.term != "const")]
    strict_all_below = bool((all_block["t_stat"].abs() < 1.5).all())

    print("Writing tables...")
    ev_ok.to_csv(TABLES / "event_study_events.csv", index=False)
    pd.concat([ols_real, ols_robust], ignore_index=True).assign(source="real").to_csv(
        TABLES / "event_study_ols.csv", index=False)
    ols_placebo.to_csv(TABLES / "event_study_placebo_ols.csv", index=False)
    pool.to_csv(TABLES / "event_study_other_windows.csv", index=False)
    placebo.to_csv(TABLES / "event_study_placebo_windows.csv", index=False)
    vr.to_csv(TABLES / "event_study_variance_ratio.csv", index=False)
    intraday_summary.to_csv(TABLES / "event_study_intraday_path.csv", index=False)
    intraday_detail.to_csv(TABLES / "event_study_intraday_detail.csv", index=False)
    release_notes[["flagged", "confidence"]].value_counts().reset_index().to_csv(
        TABLES / "event_study_release_timing_summary.csv", index=False)
    ols_sensitivity.to_csv(TABLES / "event_study_gate_sensitivity.csv", index=False)
    perm.to_csv(TABLES / "event_study_gate_permutation.csv", index=False)

    print("Plotting...")
    ols_all = pd.concat([ols_real, ols_placebo], ignore_index=True)
    plot_coefficients(ols_all, PLOTS / "event_study_coefficients.png")
    plot_intraday(intraday_summary, PLOTS / "event_study_intraday_path.png")
    plot_variance_ratio(vr, PLOTS / "event_study_variance_ratio.png")

    print("Writing checkpoint...")
    write_checkpoint(ev_ok, ols_real, ols_robust, vr, ols_placebo, release_notes, intraday_summary, intraday_detail,
                     intraday_diag, gate_fail, ols_sensitivity, largest3_months, perm)

    print(f"\nDone. {_run_counter['n']} regressions logged to results/runs.csv.")
    print(f"Gate (primary window, 8 specs): {'TRIGGERED (no detectable reaction)' if gate_fail else 'passed (max |t| >= 1.5)'}; "
          f"permutation p-value of max |t| = {perm['p_perm'].iloc[0]:.4f}, chance alone passes the gate in "
          f"{_share(perm['share_reaching_1_5'].iloc[0])} of the shuffles")
    print(f"Strict ANALYSIS_PLAN reading (all 16 pre-registered specs, both windows): "
          f"{'all |t| < 1.5' if strict_all_below else 'NOT all |t| < 1.5' + (' -- see checkpoint Gate scope' if gate_fail else '')}")
    if intraday_diag:
        print(f"Intraday diag: worst timing shift {intraday_diag['worst_shift']:.4%} at {intraday_diag['worst_shift_where']}; "
              f"max endpoint-vs-daily diff {intraday_diag['max_end_diff']:.4%} ({intraday_diag['max_end_diff_month']}); "
              f"missing-leg points {intraday_diag['n_missing_points']}/{intraday_diag['n_points']}")


if __name__ == "__main__":
    main()
