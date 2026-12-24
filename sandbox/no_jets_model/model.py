"""
EXPLORATORY (not pre-registered until sandbox/PREREG.md says so). Walk-forward ridge model WITHOUT any jet data.

What it predicts: next calendar month's return of the long-short spread  (MGM+WYNN) - (RRR+BYD).
Decision: close of the last trading day of month m.  Features: online-gambling / travel / macro / market columns of
data/factors_monthly.csv (online_*, extra_*, mkt_*) plus 10 new FRED macro changes (sandbox/macro_sweep), each used
only if its public date is STRICTLY BEFORE the decision day (see macro_sweep/signals.py).

Feature rule (fixed by column NAME only, before looking at any return):
  keep every  *_yoy  and  *_mret  column,  the 10 FRED macro changes, and a short list of already-stationary levels
  (spreads, shares, sentiment, unemployment, claims, VIX).  Drop *_level columns and trending levels.
Walk-forward: for decision month m use training rows m' <= m-2 only (1-month embargo; the label of row m' is the return
of month m'+1), expanding window, at least 36 training rows.  In every window features are standardised with the
TRAINING mean/std, missing values become 0 (= training mean), features with < 12 training values or no variance are
dropped.  Model: sklearn RidgeCV (leave-one-out choice of alpha from 10..1,000,000, using training rows only).
Trade: sign(prediction) on the spread for the next month, flat 40 bp round-trip cost charged every traded month.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
sys.path.insert(0, str(common.SANDBOX / 'macro_sweep'))
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV

import signals

ALPHAS = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 1000000)
MIN_TRAIN = 36
STATIONARY_LEVELS = {'mkt_consumer_sentiment', 'mkt_unemployment', 'mkt_t10y2y_spread', 'mkt_hy_oas_spread',
                     'mkt_vix_fred', 'mkt_personal_saving_rate', 'mkt_initial_claims',
                     'online_nj_online_share_of_total_win', 'online_nv_mobile_sports_share', 'online_us_online_share_q'}


def pick_features(names):
    keep = []
    for n in names:
        if n.startswith('macro_'):
            keep.append(n)
        elif n.startswith(('online_', 'extra_', 'mkt_')) and (n.endswith('_yoy') or n.endswith('_mret') or n in STATIONARY_LEVELS):
            keep.append(n)
    return keep


def build_tables(end):
    """Feature table X (index = decision month Period) and label y (return of the NEXT month, spread), data up to `end`."""
    adj, _ = common.load_ohlc(end)
    ret, last_day = common.monthly_returns(adj)
    sig, _, _ = signals.load_signals(end)
    names = pick_features(sig)
    dec = pd.period_range('2015-01', ret.index.max() - 1, freq='M')        # last decision whose next month is inside `end`
    X = signals.asof_table(sig, dec, last_day, names)
    y = pd.Series(ret['SPREAD'].reindex(dec + 1).values, index=dec, name='y_next')
    return X, y, names


def fit_predict(Xtr, ytr, xnew, alpha=None, demean=False):
    """Standardise with training stats, NaN -> 0, ridge. Returns (prediction, alpha used, coef Series)."""
    ok = (Xtr.notna().sum() >= 12) & (Xtr.std() > 0)
    cols = list(Xtr.columns[ok])
    mu, sd = Xtr[cols].mean(), Xtr[cols].std()
    A = ((Xtr[cols] - mu) / sd).fillna(0.0).values
    a = ((xnew[cols] - mu) / sd).fillna(0.0).values.reshape(1, -1)
    mdl = RidgeCV(alphas=ALPHAS) if alpha is None else Ridge(alpha=alpha)
    mdl.fit(A, ytr.values)
    used = float(mdl.alpha_) if alpha is None else float(alpha)
    pred = float(mdl.predict(a)[0]) - (float(mdl.intercept_) if demean else 0.0)   # demean: keep only the feature part
    return pred, used, pd.Series(mdl.coef_, index=cols)


def walk_forward(X, y, eval_months, skip=None, train_skip=False, alpha=None, demean=False):
    """One row per eval decision month. `skip` = set of decision months whose NEXT-month return falls in a skipped
    window (no trade). train_skip=True also removes such rows from the training data."""
    skip = skip or set()
    rows, coefs = [], []
    for m in eval_months:
        tr = [mm for mm in X.index if mm <= m - 2 and not np.isnan(y[mm]) and not (train_skip and mm in skip)]
        if len(tr) < MIN_TRAIN:
            continue
        pred, a, coef = fit_predict(X.loc[tr], y.loc[tr], X.loc[m], alpha, demean)
        rows.append({'decision_month': m, 'target_month': m + 1, 'n_train': len(tr), 'alpha': a, 'pred': pred,
                     'y': y[m], 'skipped': m in skip})
        coefs.append(coef.rename(m))
    return pd.DataFrame(rows), pd.concat(coefs, axis=1).T if coefs else pd.DataFrame()


def score(df, cost_mode='monthly'):
    """Turn predictions into monthly strategy returns. pos = sign(pred), 0 if skipped. Returns df with gross/net."""
    d = df.copy()
    d['pos'] = np.where(d['skipped'], 0.0, np.sign(d['pred']))
    d['gross'] = d['pos'] * d['y']
    if cost_mode == 'monthly':                     # a fresh 40 bp round trip every month that is traded
        d['cost'] = np.where(d['pos'] != 0, common.COST_RT, 0.0)
    else:                                          # hold-through: 20 bp per unit of position change, +20 bp to close at the end
        change = d['pos'].diff().abs().fillna(d['pos'].abs())
        d['cost'] = change * common.COST_RT / 2
        d.loc[d.index[-1], 'cost'] += abs(d['pos'].iloc[-1]) * common.COST_RT / 2
    d['net'] = d['gross'] - d['cost']
    return d


def stats(d, col='net'):
    """Sharpe (monthly x sqrt(12), all eval months incl. flat ones), t-stats, hit rate."""
    r = d[col]
    traded = d[d['pos'] != 0][col]
    n_all, n_tr = len(r), len(traded)
    sh = r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else np.nan
    t_tr = traded.mean() / (traded.std() / np.sqrt(n_tr)) if n_tr > 2 and traded.std() > 0 else np.nan
    t_all = r.mean() / (r.std() / np.sqrt(n_all)) if n_all > 2 and r.std() > 0 else np.nan
    eq = (1 + r).cumprod()
    return {'months_eval': n_all, 'months_traded': n_tr, 'sharpe_ann': sh, 't_trade_months': t_tr, 't_all_months': t_all,
            'mean_month': r.mean(), 'hit_rate': (traded > 0).mean() if n_tr else np.nan,
            'ann_return': r.mean() * 12, 'ann_vol': r.std() * np.sqrt(12),
            'max_dd': (eq / eq.cummax().clip(lower=1.0) - 1).min()}      # the starting capital (1.0) is a peak too


def perm_p_gross(d, n_perm=10000, seed=7):
    """Permutation p (one-sided, mean gross return of sign(pred) >= observed) by shuffling the realised returns."""
    t = d[~d['skipped']]
    s, y = np.sign(t['pred'].values), t['y'].values
    rng = np.random.default_rng(seed)
    obs = (s * y).mean()
    perm = np.array([(s * rng.permutation(y)).mean() for _ in range(n_perm)])
    p = (1 + (perm >= obs - 1e-12).sum()) / (n_perm + 1)         # 1e-12: a tie is a tie in spite of rounding
    return p if np.isfinite(obs) else np.nan                     # with a missing return every comparison is False and p would be tiny
