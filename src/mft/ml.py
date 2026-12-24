"""
ml.py -- walk-forward machine-learning test of the intraday signal table.   Owner: job ml_features.

QUESTION
  Does anything built from the old signals (decayed at several half-lives), the time of day, the last hour of
  trading, liquidity, regime and the kill flag predict the next 1- and 5-session return of a stock (or of the
  hedged spread long MGM+WYNN / short RRR+BYD) better than the plain decayed-signal rule?

DESIGN (all inside 2018-05-16 .. 2024-12-31, D20; 2025-26 is never loaded)
  * Table: src/mft/features.py (decision minutes every 30 min 10:00-15:30 ET).  Stock panel = 4 stocks pooled with
    stock dummies; spread panel = one row per decision minute.  Targets y1, y5 = forward log return in bp.
  * Walk-forward, expanding window, 11 test blocks of 6 months (2019-07 .. 2024-12).  PURGE: a training row is used
    only if its whole target window (decision session .. +H sessions) ends at least EMBARGO = 1 session before the
    first test session.  Predictions are made for every row of the test block (out-of-fold, OOF).
  * Trials (every one is counted for the deflated Sharpe ratio; none is picked by inner tuning):
      base_default / base_t3 / base_t6 / base_t20   decayed-signal rules, no fitting (default = A6 B6 C20 weekly3)
      ridge_a1e2 .. a1e5      Ridge on standardised features (4 alphas)
      logit_c1e-4 .. c1e-2    L2 logistic regression on sign(y) (3 C values), score = decision function
      gb_d{2,3}_i{100,300}    HistGradientBoosting, depth 2 or 3, 100 or 300 trees, learning rate 0.03
    15 trials x 2 horizons x 2 panels = 60.  PRIMARY configs, fixed in this file before the first run:
      base_default, ridge_a1e4, logit_c1e-3, gb_d3_i100.
  * RUN 1 vs RUN 2.  Run 1 trained on raw targets; its fitted models had negative out-of-fold IC in the stock panel
    (they chased each stock's past drift through the stock dummies, log_hv and log_sigma).  Run 2 (this file) subtracts
    each stock's own training-sample mean from the training target.  Because run 1 was looked at before this change,
    DSR counts BOTH runs: N = 60 + 60 = 120 trials.  Run-1 files are kept as *_run1.*.
  * Predictions of fitted models are centred on the mean prediction of the training rows, so sign(pred) is a tilt,
    not the stocks' average drift.
  * Evaluation rows: kill flag off (the strategy holds nothing while the kill switch is on).
      IC            Pearson correlation of the ranks of pred and y (= Spearman) over all OOF rows
      permutation p circular time-shift null: predictions of session j are paired with the targets of session j+s
                    (s = 20 .. n-20 sessions, wrap-around) -- keeps the autocorrelation of both series, so the
                    overlapping 30-minute slots and 5-session targets do not inflate significance.  One-sided.
      trial return  per session, the mean of sign(pred)*y over that session's rows (gross, before costs); for H=5
                    only every 5th session is kept. Neighbouring periods still overlap a little (a 15:30 decision runs
                    to 15:30 of the first session of the next period), so the two probabilities below count
                    n / (1 + 2 x lag-1 autocorrelation) periods instead of n (column n_eff).
      DSR           Bailey & Lopez de Prado (2014) via src.lib.overfit: PSR of the trial's per-period Sharpe against
                    the expected maximum Sharpe of N = 120 trials. Its variance term is the variance of the family's
                    trial Sharpes, but at most 1/(n-1), the variance of a Sharpe without any skill: a wider spread is a
                    real difference between the trials, and counting it as luck would reject a good model because the
                    others are bad. Without that cap: column dsr_uncapped (what this file reported before December 2026).
      PBO           CSCV (S = 16) over the 15 trials of each panel x horizon family (src.lib.overfit.pbo).
  * cost_bp (one-way, $100k per leg, src.mft.costs) is stored next to the predictions for the backtest stage.
  * Methods (formulas are in src/lib/overfit.py, which cites them; the links were not re-fetched here):
    Bailey & Lopez de Prado (2014), Deflated Sharpe Ratio, J. Portfolio Management 40(5): https://doi.org/10.3905/jpm.2014.40.5.094
    Bailey, Borwein, Lopez de Prado & Zhu (2017), Probability of Backtest Overfitting, J. Computational Finance 20(4):
    https://doi.org/10.21314/JCF.2016.322 ; purged walk-forward with embargo: Lopez de Prado (2018), Advances in
    Financial Machine Learning, ch. 7.

OUTPUTS (sandbox/mft/ml/)
  oof_predictions.parquet   one row per decision minute and stock (stock = MGM/WYNN/RRR/BYD) or spread (stock =
                            SPREAD), test blocks only; pred_<cfg>_h<H> for all 15 configs plus the aliases
                            pred_base_h1, pred_ridge_h1, pred_logit_h1, pred_gb_h1 (and h5) for the primary ones
  trial_results.csv         one row per trial: IC, permutation p, hit rate, Sharpe, DSR, PBO of its family, yearly IC
  threshold_table.csv       gross and net edge of the primary models by signal-size threshold (when does it work)
  breakdown_by_stock_slot.csv   the same edge by stock and by decision slot (time of day), all rows and top quartile
  ridge_coefficients.csv    descriptive in-sample ridge fit on all dev rows (which features carry weight)
  ml_summary.txt            the printed summary
  oof_meta.json             column meaning, primary configs, fold dates, and what the predictions were made from (stamp)

RUN
  python -m src.mft.ml                run everything (about 10 minutes)      --reps N  permutation repetitions (2000)
  python -m src.mft.ml --selftest     small fast checks of the pieces
  python -m src.mft.ml --summary-only rewrite ml_summary.txt from the saved result files
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from src.lib import overfit
from src.mft import backtest as bt, costs, data
from src.mft import features as F

OUT_DIR = F.OUT_DIR
EMBARGO = 1                                       # sessions between the end of training targets and the test block
FOLD_STARTS = ["2019-07-01", "2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01", "2022-01-01",
               "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01"]
MIN_TRAIN_ROWS = 3000
PERM_MIN_SHIFT = 20                               # sessions
COST_USD = 100_000.0                              # order size behind cost_bp
N_PBO_BLOCKS = 16
N_PRIOR_TRIALS = 60                               # run 1 (raw targets, same 15 configs x 2 horizons x 2 panels) was
                                                  # looked at before the per-stock target centring was added: counted

# ---- the 15 trials: name -> (kind, params)
CONFIGS = {
    "base_default": ("base", {"col": "base_rule"}),
    "base_t3": ("base", {"col": "rule_t3"}),
    "base_t6": ("base", {"col": "rule_t6"}),
    "base_t20": ("base", {"col": "rule_t20"}),
    "ridge_a1e2": ("ridge", {"alpha": 1e2}),
    "ridge_a1e3": ("ridge", {"alpha": 1e3}),
    "ridge_a1e4": ("ridge", {"alpha": 1e4}),
    "ridge_a1e5": ("ridge", {"alpha": 1e5}),
    "logit_c1e-4": ("logit", {"C": 1e-4}),
    "logit_c1e-3": ("logit", {"C": 1e-3}),
    "logit_c1e-2": ("logit", {"C": 1e-2}),
    "gb_d2_i100": ("gb", {"depth": 2, "iters": 100}),
    "gb_d2_i300": ("gb", {"depth": 2, "iters": 300}),
    "gb_d3_i100": ("gb", {"depth": 3, "iters": 100}),
    "gb_d3_i300": ("gb", {"depth": 3, "iters": 300}),
}
PRIMARY = {"base": "base_default", "ridge": "ridge_a1e4", "logit": "logit_c1e-3", "gb": "gb_d3_i100"}
HORIZONS = F.HORIZONS


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
def stock_feature_list():
    """Model inputs of the stock panel: the common features plus four stock dummies."""
    return F.model_feature_cols() + [f"stk_{s}" for s in F.STOCKS]


def add_dummies(df):
    for s in F.STOCKS:
        df[f"stk_{s}"] = (df["stock"] == s).astype(float)
    return df


def fit_predict(kind, p, train, test, feats, ycol):
    """Fit on `train`, predict `test`. Fitted models are centred on their mean training prediction."""
    if kind == "base":
        return test[p["col"]].to_numpy("float64")
    ytr = train[ycol].to_numpy("float64")
    if train["stock"].nunique() > 1:                           # remove each stock's own training-sample drift, so the
        ytr = ytr - train.groupby("stock")[ycol].transform("mean").to_numpy()   # model cannot chase past drift
    xtr = train[feats].to_numpy("float64")
    xte = test[feats].to_numpy("float64")
    if kind in ("ridge", "logit"):
        mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
        sd[sd == 0] = 1.0
        xtr, xte = np.clip((xtr - mu) / sd, -5, 5), np.clip((xte - mu) / sd, -5, 5)
    lo, hi = np.quantile(ytr, [0.01, 0.99])                   # winsorise the regression target
    if kind == "ridge":
        m = Ridge(alpha=p["alpha"]).fit(xtr, np.clip(ytr, lo, hi))
        return m.predict(xte) - m.predict(xtr).mean()
    if kind == "logit":
        m = LogisticRegression(C=p["C"], max_iter=300).fit(xtr, ytr > 0)
        return m.decision_function(xte) - m.decision_function(xtr).mean()
    if kind == "gb":
        m = HistGradientBoostingRegressor(max_depth=p["depth"], max_iter=p["iters"], learning_rate=0.03,
                                          min_samples_leaf=500, l2_regularization=10.0, early_stopping=False,
                                          random_state=0).fit(xtr, np.clip(ytr, lo, hi))
        return m.predict(xte) - m.predict(xtr).mean()
    raise ValueError(kind)


def make_folds(df):
    """[(first_sidx, last_sidx, start_date)] of the walk-forward test blocks."""
    starts = pd.to_datetime(FOLD_STARTS)
    ends = list(starts[1:]) + [F.DEV_END + pd.Timedelta(days=1)]
    out = []
    for a, b in zip(starts, ends):
        sel = df[(df["date"] >= a) & (df["date"] < b)]
        out.append((int(sel["sidx"].min()), int(sel["sidx"].max()), a))
    return out


def train_mask(sidx, y, t0, H):
    """Training rows for a test block starting at session t0: the whole target window (session .. session+H) ends at
    least EMBARGO sessions before t0, and the target exists."""
    return (sidx <= t0 - 1 - EMBARGO - H) & np.isfinite(y)


def walk_forward(df, feats, H, folds, configs=None):
    """OOF predictions for every config: ({cfg: array aligned with df rows (NaN outside test blocks)}, fold id)."""
    configs = configs or CONFIGS
    ycol = f"y{H}"
    y = df[ycol].to_numpy("float64")
    sidx = df["sidx"].to_numpy()
    preds = {c: np.full(len(df), np.nan) for c in configs}
    fold_id = np.full(len(df), -1)
    for k, (t0, t1, start) in enumerate(folds):
        te = (sidx >= t0) & (sidx <= t1)
        tr = train_mask(sidx, y, t0, H)
        if tr.sum() < MIN_TRAIN_ROWS:
            raise RuntimeError(f"fold {k}: only {tr.sum()} training rows")
        train, test = df[tr], df[te]
        for cname, (kind, p) in configs.items():
            preds[cname][te] = fit_predict(kind, p, train, test, feats, ycol)
        fold_id[te] = k
    return preds, fold_id


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def rank_ic(pred, y):
    """Pearson correlation of the ranks (Spearman IC)."""
    return float(np.corrcoef(stats.rankdata(pred), stats.rankdata(y))[0, 1])


class PermTest:
    """Circular time-shift permutation test of the rank IC for one set of OOF rows (shared by all trials)."""

    def __init__(self, sidx, cell, n_cells, y, reps, seed=11):
        self.reps = reps
        self.seed = seed
        sess = np.unique(sidx)
        self.row_s = np.searchsorted(sess, sidx)               # session position 0..n-1
        self.row_c = cell
        self.n = len(sess)
        self.n_cells = n_cells
        yr = stats.rankdata(y)
        self.Y = np.full((self.n, n_cells), np.nan)
        self.Y[self.row_s, self.row_c] = yr

    def run(self, pred):
        pr = stats.rankdata(pred)
        P = np.full((self.n, self.n_cells), np.nan)
        P[self.row_s, self.row_c] = pr
        obs = self._corr(P, self.Y)
        rng = np.random.default_rng(self.seed)
        lo, hi = PERM_MIN_SHIFT, self.n - PERM_MIN_SHIFT
        shifts = rng.integers(lo, hi, size=self.reps)
        null = np.array([self._corr(np.roll(P, int(s), axis=0), self.Y) for s in shifts])
        p = (1 + int((null >= obs).sum())) / (1 + self.reps)
        return obs, p

    @staticmethod
    def _corr(P, Y):
        ok = np.isfinite(P) & np.isfinite(Y)
        a, b = P[ok], Y[ok]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def session_series(sidx, value, sessions):
    """Mean of `value` per session over `sessions` (sessions with no row count as 0)."""
    s = pd.Series(value).groupby(sidx).mean()
    return s.reindex(sessions).fillna(0.0).to_numpy()


def effective_n(r):
    """Number of independent returns the series is worth when neighbours overlap: n / (1 + 2 x lag-1 correlation), at most n."""
    rho = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if r[:-1].std() > 0 and r[1:].std() > 0 else 0.0
    return len(r) / (1.0 + 2.0 * max(rho, 0.0))


def sharpe_stats(r, periods_per_year):
    """Per-period Sharpe, annualised Sharpe, skew, non-excess kurtosis of a return series."""
    sd = r.std(ddof=1)
    sr = float(r.mean() / sd) if sd > 0 else 0.0
    return sr, sr * np.sqrt(periods_per_year), float(stats.skew(r)), float(stats.kurtosis(r, fisher=False))


# ---------------------------------------------------------------------------------------------
# One panel x horizon family of 15 trials
# ---------------------------------------------------------------------------------------------
def evaluate_family(panel, H, df, preds, reps, cell, n_cells):
    """Trial table rows (list of dicts) and the return matrix (T x 15) of one family."""
    y = df[f"y{H}"].to_numpy("float64")
    ok_base = (df["kill"].to_numpy() == 0) & np.isfinite(y) & (df["fold"].to_numpy() >= 0)
    sidx = df["sidx"].to_numpy()
    sessions_all = np.unique(sidx[ok_base])
    sessions = sessions_all[::H]                              # they overlap by one session at most: see effective_n
    ppy = 252.0 / H
    pt = PermTest(sidx[ok_base], cell[ok_base], n_cells, y[ok_base], reps)
    rows, cols = [], []
    year = df["date"].dt.year.to_numpy()
    fold = df["fold"].to_numpy()
    for cname in CONFIGS:
        pr = preds[cname]
        ok = ok_base & np.isfinite(pr)
        ic, p_perm = pt.run(pr[ok]) if ok.sum() == ok_base.sum() else (np.nan, np.nan)
        pos = np.sign(pr[ok])
        gross = pos * y[ok]
        r = session_series(sidx[ok], gross, sessions)
        sr_p, sr_a, sk, ku = sharpe_stats(r, ppy)
        yearly = {f"ic_{yr}": rank_ic(pr[ok][year[ok] == yr], y[ok][year[ok] == yr]) for yr in sorted(set(year[ok]))}
        fold_ic = [rank_ic(pr[ok][fold[ok] == k], y[ok][fold[ok] == k]) for k in sorted(set(fold[ok]))]
        nz = pos != 0
        rows.append({
            "panel": panel, "H": H, "config": cname, "model": CONFIGS[cname][0],
            "primary": cname in PRIMARY.values(), "n_rows": int(ok.sum()), "n_sessions": int(len(sessions_all)),
            "ic": ic, "p_perm": p_perm, "folds_ic_pos": f"{sum(f > 0 for f in fold_ic)}/{len(fold_ic)}",
            "hit": float((gross[nz] > 0).mean()), "gross_bp_per_row": float(gross.mean()),
            "n_periods": int(len(r)), "n_eff": effective_n(r), "sr_period": sr_p, "sr_annual_gross": sr_a, "skew": sk, "kurt": ku, **yearly})
        cols.append(r)
    return rows, np.column_stack(cols)


def add_deflation(rows, matrices, n_trials_total):
    """DSR per trial (benchmark = expected max Sharpe of n_trials_total trials, family variance capped at the variance of a
    skill-less Sharpe) and PBO per family."""
    out = []
    for key, mat in matrices.items():
        fam = [r for r in rows if (r["panel"], r["H"]) == key]
        srs = np.array([r["sr_period"] for r in fam])
        var = float(np.var(srs, ddof=1))
        sr0 = overfit.expected_max_sharpe(n_trials_total, min(var, 1.0 / (min(r["n_eff"] for r in fam) - 1.0)))
        sr0_uncapped = overfit.expected_max_sharpe(n_trials_total, var)
        pbo = overfit.pbo(mat, S=N_PBO_BLOCKS).pbo if mat.shape[0] >= N_PBO_BLOCKS else np.nan
        for r in fam:
            r["sr0_benchmark"] = sr0
            r["psr0"] = overfit.probabilistic_sharpe_ratio(r["sr_period"], r["n_eff"], r["skew"], r["kurt"], 0.0)
            r["dsr"] = overfit.probabilistic_sharpe_ratio(r["sr_period"], r["n_eff"], r["skew"], r["kurt"], sr0)
            r["dsr_uncapped"] = overfit.probabilistic_sharpe_ratio(r["sr_period"], r["n_eff"], r["skew"], r["kurt"], sr0_uncapped)
            r["pbo_family"] = pbo
            r["n_trials_deflation"] = n_trials_total
            out.append(r)
    return out


def threshold_table(panel, H, df, preds):
    """Gross and net edge of the primary models when only signals above a threshold are traded."""
    y = df[f"y{H}"].to_numpy("float64")
    ok0 = (df["kill"].to_numpy() == 0) & np.isfinite(y) & (df["fold"].to_numpy() >= 0)
    sidx = df["sidx"].to_numpy()
    cost = df["cost_bp"].to_numpy("float64")
    out = []
    for model, cname in PRIMARY.items():
        pr = preds[cname]
        ok = ok0 & np.isfinite(pr)
        a = np.abs(pr[ok])
        if model == "base":
            thr = [("abs>=0", 0.0), ("abs>=0.25", 0.25), ("abs>=0.5", 0.5), ("abs>=1", 1.0), ("abs>=2", 2.0)]
        else:
            thr = [(f"|pred| top {100 - q}%", float(np.quantile(a, q / 100.0))) for q in (0, 50, 75, 90, 95, 99)]
        for label, t in thr:
            sel = ok & (np.abs(np.nan_to_num(pr)) >= t) & (np.abs(np.nan_to_num(pr)) > 0)
            if sel.sum() < 30:
                continue
            gross = np.sign(pr[sel]) * y[sel]
            per = pd.Series(gross).groupby(sidx[sel]).mean()
            tstat = float(per.mean() / (per.std(ddof=1) / np.sqrt(len(per)))) if len(per) > 2 else np.nan
            out.append({"panel": panel, "H": H, "model": model, "config": cname, "threshold": label, "value": t,
                        "n_rows": int(sel.sum()), "share_rows": float(sel.sum() / ok.sum()),
                        "gross_bp": float(gross.mean()), "t_sessions": tstat, "hit": float((gross > 0).mean()),
                        "cost_oneway_bp": float(cost[sel].mean()),
                        "net_bp_roundtrip": float(gross.mean() - 2 * cost[sel].mean())})
    return out


def breakdown_tables(panel, H, df, preds):
    """Edge of the primary models by stock and by decision slot, for all rows and for the top quartile of |pred|."""
    y = df[f"y{H}"].to_numpy("float64")
    ok0 = (df["kill"].to_numpy() == 0) & np.isfinite(y) & (df["fold"].to_numpy() >= 0)
    cost = df["cost_bp"].to_numpy("float64")
    out = []
    for model, cname in PRIMARY.items():
        pr = preds[cname]
        ok = ok0 & np.isfinite(pr) & (pr != 0)
        q75 = np.quantile(np.abs(pr[ok]), 0.75)
        for sel_name, sel0 in (("all", ok), ("top25pct", ok & (np.abs(pr) >= q75))):
            for by in ("stock", "slot_min"):
                keys = df[by].to_numpy()
                for k in sorted(set(keys[sel0])):
                    sel = sel0 & (keys == k)
                    if sel.sum() < 30:
                        continue
                    gross = np.sign(pr[sel]) * y[sel]
                    out.append({"panel": panel, "H": H, "model": model, "config": cname, "rows": sel_name, "by": by,
                                "key": k, "n_rows": int(sel.sum()), "ic": rank_ic(pr[sel], y[sel]),
                                "gross_bp": float(gross.mean()), "hit": float((gross > 0).mean()),
                                "cost_oneway_bp": float(cost[sel].mean()),
                                "net_bp_roundtrip": float(gross.mean() - 2 * cost[sel].mean())})
    return out


# ---------------------------------------------------------------------------------------------
# Costs and output frame
# ---------------------------------------------------------------------------------------------
def add_cost(df, stock_panel):
    """One-way cost in bp for one order of COST_USD per leg at the decision minute (src.mft.costs; the impact uses the
    trailing daily dollar volume of the stock); spread = long side + short side."""
    if stock_panel:
        c = np.full(len(df), np.nan)
        for s in F.STOCKS:
            m = (df["stock"] == s).to_numpy()
            vol = data.day_volume_series(s).reindex(pd.DatetimeIndex(df.loc[m, "date"])).to_numpy()
            c[m] = costs.cost_bps_array(s, pd.DatetimeIndex(df.loc[m, "ts"]), np.full(m.sum(), COST_USD), vol)
        df["cost_bp"] = c
    else:
        ts = pd.DatetimeIndex(df["ts"])
        dates = pd.DatetimeIndex(df["date"])
        per = {}
        for s in F.STOCKS:
            vol = data.day_volume_series(s).reindex(dates).to_numpy()
            per[s] = costs.cost_bps_array(s, ts, np.full(len(ts), COST_USD), vol)
        df["cost_bp"] = (per["MGM"] + per["WYNN"]) / 2.0 + (per["RRR"] + per["BYD"]) / 2.0
    return df


def oof_frame(df, preds_by_h, fold_id):
    """Test-block rows with all predictions (float32) and the primary aliases."""
    base = df[["ts", "date", "stock", "sidx", "slot_min", "kill", "cost_bp", "y1", "y5"]].copy()
    base["fold"] = fold_id
    cols = {}
    for H, preds in preds_by_h.items():
        for cname, arr in preds.items():
            cols[f"pred_{cname}_h{H}"] = arr.astype("float32")
        for model, cname in PRIMARY.items():
            cols[f"pred_{model}_h{H}"] = preds[cname].astype("float32")
    out = pd.concat([base, pd.DataFrame(cols, index=base.index)], axis=1)
    return out[out["fold"] >= 0].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------------------------
def stamp():
    """What the predictions depend on: engine code and data (backtest.engine_stamp), features.py, this file and the regime flags."""
    return bt.engine_stamp(Path(F.__file__), Path(__file__), F.REGIME_FILE)


def check_oof(path=OUT_DIR / "oof_predictions.parquet"):
    """Refuse saved out-of-fold predictions that were made with other code or data than today's."""
    meta = Path(path).with_name("oof_meta.json")
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")).get("stamp") != stamp():
        raise RuntimeError(f"{path} was made with other code or data: run  python -m src.mft.ml")


def run(reps=2000):
    t0 = time.time()
    made_from = stamp()                                       # taken before the data are read
    st, sp = F.build_tables()                                 # not the saved tables: the data or the events may have changed since
    st = add_dummies(st.reset_index(drop=True))
    sp = sp.reset_index(drop=True)
    log(f"tables: stock {len(st)} rows, spread {len(sp)} rows, {st['date'].min().date()}..{st['date'].max().date()}")
    st = add_cost(st, True)
    sp = add_cost(sp, False)
    log("costs added")

    panels = {"stock": (st, stock_feature_list()), "spread": (sp, F.model_feature_cols())}
    all_rows, matrices, thresh, brk, oof_parts, meta = [], {}, [], [], [], {}
    for panel, (df, feats) in panels.items():
        folds = make_folds(df)
        meta[panel] = {"features": feats, "folds": [{"first_sidx": a, "last_sidx": b, "start": str(s.date())}
                                                    for a, b, s in folds]}
        if panel == "stock":
            cell = ((df["slot_min"].to_numpy() // 30 - 1) * len(F.STOCKS)
                    + df["stock"].map({s: i for i, s in enumerate(F.STOCKS)}).to_numpy())
            n_cells = 12 * len(F.STOCKS)
        else:
            cell = df["slot_min"].to_numpy() // 30 - 1
            n_cells = 12
        preds_by_h = {}
        for H in HORIZONS:
            log(f"{panel} H={H}: walk-forward ({len(folds)} folds x {len(CONFIGS)} configs)")
            preds, fold_id = walk_forward(df, feats, H, folds)
            preds_by_h[H] = preds
            df["fold"] = fold_id
            rows, mat = evaluate_family(panel, H, df, preds, reps, cell, n_cells)
            all_rows += rows
            matrices[(panel, H)] = mat
            thresh += threshold_table(panel, H, df, preds)
            brk += breakdown_tables(panel, H, df, preds)
            best = max(rows, key=lambda r: r["ic"])
            log(f"{panel} H={H}: base IC {rows[0]['ic']:+.4f} (p {rows[0]['p_perm']:.3f}); best IC "
                f"{best['config']} {best['ic']:+.4f} (p {best['p_perm']:.3f}); {time.time() - t0:.0f}s")
        oof_parts.append(oof_frame(df, preds_by_h, df["fold"].to_numpy()))

    n_trials = len(CONFIGS) * len(HORIZONS) * len(panels) + N_PRIOR_TRIALS
    rows = add_deflation(all_rows, matrices, n_trials)
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "trial_results.csv", index=False)
    pd.DataFrame(thresh).to_csv(OUT_DIR / "threshold_table.csv", index=False)
    pd.DataFrame(brk).to_csv(OUT_DIR / "breakdown_by_stock_slot.csv", index=False)
    oof = pd.concat(oof_parts, ignore_index=True).sort_values(["ts", "stock"]).reset_index(drop=True)
    oof.to_parquet(OUT_DIR / "oof_predictions.parquet")
    meta.update({
        "primary": PRIMARY, "n_trials": n_trials, "embargo_sessions": EMBARGO, "cost_usd_per_leg": COST_USD, "stamp": made_from,
        "notes": ["rows = decision minutes every 30 min 10:00-15:30 ET, test blocks only (2019-07..2024-12)",
                  "pred_* are centred on the training-row mean prediction; sign(pred) = tilt, |pred| = conviction",
                  "stock SPREAD rows: y = mean(MGM,WYNN) - mean(RRR,BYD) forward return in bp",
                  "kill = 1 rows should be flat; y1/y5 NaN when the target session is after 2024-12-31 (D20)",
                  "cost_bp = one-way cost of COST_USD per leg at that minute (spread: long side + short side)"]})
    (OUT_DIR / "oof_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    ridge_coefficients(st)
    write_summary(res, pd.DataFrame(thresh), pd.DataFrame(brk), oof, time.time() - t0)
    log(f"done in {time.time() - t0:.0f}s")
    return res


def ridge_coefficients(st):
    """Descriptive in-sample ridge fit (primary alpha) on all dev rows: standardised coefficients per target."""
    feats = stock_feature_list()
    rows = {}
    for H in HORIZONS:
        d = st[np.isfinite(st[f"y{H}"])]
        x = d[feats].to_numpy("float64")
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd == 0] = 1.0
        y = d[f"y{H}"].to_numpy("float64")
        lo, hi = np.quantile(y, [0.01, 0.99])
        m = Ridge(alpha=CONFIGS[PRIMARY["ridge"]][1]["alpha"]).fit(np.clip((x - mu) / sd, -5, 5), np.clip(y, lo, hi))
        rows[f"coef_h{H}_bp_per_sd"] = m.coef_
    pd.DataFrame(rows, index=feats).to_csv(OUT_DIR / "ridge_coefficients.csv")


def write_summary(res, thresh, brk, oof, secs):
    lines = ["== src.mft.ml summary (dev 2018-05-16..2024-12-31, walk-forward 2019-07..2024-12, GROSS of costs) ==", ""]
    lines.append(f"OOF rows: {len(oof)} ({int((oof['stock'] != 'SPREAD').sum())} stock rows, "
                 f"{int((oof['stock'] == 'SPREAD').sum())} spread rows); trials counted for DSR (both runs): "
                 f"{int(res['n_trials_deflation'].iloc[0])}; run time {secs:.0f}s")
    show = ["panel", "H", "config", "ic", "p_perm", "folds_ic_pos", "hit", "sr_annual_gross", "psr0", "dsr", "dsr_uncapped"]
    for (panel, H), g in res.groupby(["panel", "H"], sort=False):
        lines += ["", f"-- {panel} panel, target y{H}  (PBO of the 15 trials = {g['pbo_family'].iloc[0]:.2f}, "
                      f"deflation benchmark SR0 = {g['sr0_benchmark'].iloc[0]:.3f} per period) --",
                  g[show].to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    t = thresh[thresh["model"].isin(["base", "ridge"])]
    lines += ["", "-- threshold table, primary base rule and ridge (gross vs net of round-trip cost) --",
              t[["panel", "H", "model", "threshold", "n_rows", "share_rows", "gross_bp", "t_sessions", "hit",
                 "cost_oneway_bp", "net_bp_roundtrip"]].to_string(index=False, float_format=lambda v: f"{v:.3f}")]
    b = brk[(brk["by"] == "stock") & (brk["rows"] == "all") & (brk["model"] == "base")]
    lines += ["", "-- by stock, baseline rule, all rows (cost = one-way, $100k per leg) --",
              b[["panel", "H", "key", "n_rows", "ic", "gross_bp", "hit", "cost_oneway_bp", "net_bp_roundtrip"]].to_string(
                  index=False, float_format=lambda v: f"{v:.3f}")]
    b = brk[(brk["by"] == "slot_min") & (brk["rows"] == "all") & (brk["model"] == "base") & (brk["panel"] == "stock")]
    lines += ["", "-- by decision slot (minutes after 09:30), stock panel, baseline rule, all rows --",
              b[["H", "key", "n_rows", "ic", "gross_bp", "cost_oneway_bp"]].to_string(
                  index=False, float_format=lambda v: f"{v:.3f}")]
    text = "\n".join(lines)
    (OUT_DIR / "ml_summary.txt").write_text(text)
    print(text)


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------
def selftest():
    """Fast checks of the statistics and of the purge logic. Returns the number of failures."""
    fails = 0

    def check(name, ok, extra=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + name + (" " + extra if extra else ""))

    rng = np.random.default_rng(3)
    # 1. permutation test: a real signal is detected, noise is not
    n_s, n_c = 400, 6
    sidx = np.repeat(np.arange(n_s), n_c)
    cell = np.tile(np.arange(n_c), n_s)
    common = np.repeat(np.cumsum(rng.normal(size=n_s)), n_c)           # slowly varying (autocorrelated) component
    y = common + rng.normal(size=n_s * n_c)
    pt = PermTest(sidx, cell, n_c, y, reps=500)
    ic_sig, p_sig = pt.run(common + rng.normal(size=n_s * n_c) * 0.5)
    walk = np.repeat(np.cumsum(rng.normal(size=n_s)), n_c)             # independent random walk
    ic_noise, p_noise = pt.run(walk)
    check("permutation test finds a real signal", p_sig < 0.01, f"ic {ic_sig:.2f} p {p_sig:.3f}")
    check("permutation test does not call an unrelated random walk significant", p_noise > 0.02,
          f"ic {ic_noise:.2f} p {p_noise:.3f} (a naive row-permutation test would give p~0)")
    # 2. purge: training targets never reach the test block (checked on the real table)
    st, _ = F.load_tables()
    folds = make_folds(st)
    for H in HORIZONS:
        y = st[f"y{H}"].to_numpy("float64")
        sx = st["sidx"].to_numpy()
        okp = all(sx[train_mask(sx, y, t0, H)].max() + H <= t0 - 1 - EMBARGO for t0, _, _ in folds)
        gap = min(t0 - (sx[train_mask(sx, y, t0, H)].max() + H) for t0, _, _ in folds)
        check(f"purge H={H}: every training target window ends at least {EMBARGO} session before the test block",
              okp and gap >= 1 + EMBARGO, f"(smallest session gap between last training target and test start: {gap})")
    check("test blocks are disjoint and ordered", all(folds[i][1] < folds[i + 1][0] for i in range(len(folds) - 1)))
    check("last test block ends on the last dev session", folds[-1][1] == int(st["sidx"].max()))
    # 3. a fitted model is centred and the baseline is passed through unchanged
    d = add_dummies(st[st["sidx"] < 600].reset_index(drop=True))
    feats = stock_feature_list()
    te = d.iloc[-500:]
    tr = d.iloc[:-1500]
    base = fit_predict("base", {"col": "base_rule"}, tr, te, feats, "y1")
    check("baseline prediction = base_rule column", np.array_equal(base, te["base_rule"].to_numpy()))
    for kind, p in (("ridge", {"alpha": 1e4}), ("logit", {"C": 1e-3}), ("gb", {"depth": 2, "iters": 20})):
        pred = fit_predict(kind, p, tr[np.isfinite(tr["y1"])], te, feats, "y1")
        check(f"{kind}: finite predictions, spread of values > 0", np.isfinite(pred).all() and pred.std() > 0)
    # 3b. canary: targets that must not be used (inside the purge / embargo / test block) cannot move a prediction
    d2 = add_dummies(st[st["sidx"] < 700].reset_index(drop=True))
    fo = [f for f in make_folds(st) if f[1] < 700][:1] or [(500, 560, pd.Timestamp("2020-01-01"))]
    cfg = {"ridge": ("ridge", {"alpha": 1e3}), "gb": ("gb", {"depth": 2, "iters": 30})}
    for H in HORIZONS:
        t0 = fo[0][0]
        a, _ = walk_forward(d2, feats, H, fo, cfg)
        d3 = d2.copy()
        late = d3["sidx"] > t0 - 2 - H                        # rows whose target windows touch the embargo or the test
        d3.loc[late, f"y{H}"] = rng.normal(0, 500, late.sum())
        b, _ = walk_forward(d3, feats, H, fo, cfg)
        same = all(np.array_equal(a[c], b[c], equal_nan=True) for c in cfg)
        check(f"canary H={H}: rewriting every target in the purge/embargo/test zone leaves the predictions unchanged",
              same)
    # 4. deflation helpers on known numbers: more trials -> higher benchmark
    check("expected max Sharpe grows with the number of trials",
          overfit.expected_max_sharpe(60, 0.01) > overfit.expected_max_sharpe(5, 0.01))
    print(f"{fails} failure(s)")
    return fails


def summary_only():
    """Rewrite ml_summary.txt from the saved result files (no refitting)."""
    check_oof()
    res = pd.read_csv(OUT_DIR / "trial_results.csv")
    thresh = pd.read_csv(OUT_DIR / "threshold_table.csv")
    brk = pd.read_csv(OUT_DIR / "breakdown_by_stock_slot.csv")
    oof = pd.read_parquet(OUT_DIR / "oof_predictions.parquet", columns=["stock"])
    write_summary(res, thresh, brk, oof, float("nan"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    if a.selftest:
        return 1 if selftest() else 0
    if a.summary_only:
        summary_only()
        return 0
    run(a.reps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
