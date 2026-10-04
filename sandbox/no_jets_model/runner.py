"""
EXPLORATORY. The frozen set of variants for idea 2 -- used by BOTH dev.py and holdout.py so the holdout runs exactly the same code.
"""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets/sandbox'); import common  # noqa: E401
import numpy as np
import pandas as pd

import model


def skip_set(X, a, b):
    """Decision months m where m or the target month m+1 lies in [a, b] (both months free of the skipped regime)."""
    a, b = pd.Period(a, 'M'), pd.Period(b, 'M')
    return {m for m in X.index if (a <= m <= b) or (a <= m + 1 <= b)}


def run_all(X, y, eval_months):
    """Run every variant on the given decision months. Returns (summary, monthly detail, mean coefficients of the primary model)."""
    covid = skip_set(X, '2020-03', '2021-11')
    variants = {                                                     # name -> (walk_forward kwargs, cost mode)
        'primary_all_months': (dict(), 'monthly'),
        'skip_covid_2020-03_2021-11 (train excl.)': (dict(skip=covid, train_skip=True), 'monthly'),
        'skip_covid_2020-03_2021-11 (train incl.)': (dict(skip=covid, train_skip=False), 'monthly'),
        'skip_covid_2020-03_2022-06 (project window, train excl.)': (dict(skip=skip_set(X, '2020-03', '2022-06'), train_skip=True), 'monthly'),
        'intercept_only (sign of expanding mean, all months)': (dict(alpha=1e9), 'monthly'),
        'intercept_only (skip covid 2020-03_2021-11)': (dict(alpha=1e9, skip=covid, train_skip=True), 'monthly'),
        'features_only (RidgeCV pred minus intercept)': (dict(demean=True), 'monthly'),
        'features_only (alpha 1000, pred minus intercept)': (dict(alpha=1000, demean=True), 'monthly'),
        'alpha_fixed_100': (dict(alpha=100), 'monthly'),
        'alpha_fixed_1000': (dict(alpha=1000), 'monthly'),
        'alpha_fixed_10000': (dict(alpha=10000), 'monthly'),
        'primary_hold_through_cost': (dict(), 'hold'),
    }
    rows, monthly, keep, top_coefs = [], [], {}, None
    for name, (kw, cm) in variants.items():
        df, coefs = model.walk_forward(X, y, eval_months, **kw)
        d = model.score(df, cm)
        s = model.stats(d)
        s.update({'variant': name, 'first_target': str(d['target_month'].iloc[0]), 'last_target': str(d['target_month'].iloc[-1]),
                  'sharpe_gross': model.stats(d, 'gross')['sharpe_ann'], 'perm_p_gross_onesided': model.perm_p_gross(d),
                  'mean_alpha': d['alpha'].mean(), 'share_short': (d.loc[d['pos'] != 0, 'pos'] < 0).mean()})
        rows.append(s)
        d['variant'] = name
        monthly.append(d)
        keep[name] = d
        if name == 'primary_all_months':
            top_coefs = coefs.mean().sort_values(key=abs, ascending=False).head(25).rename('mean_coef')
    summ = pd.DataFrame(rows).set_index('variant')
    # do the features add anything beyond the drift?  paired difference vs the matching intercept-only variant
    for v, ref in (('primary_all_months', 'intercept_only (sign of expanding mean, all months)'),
                   ('features_only (RidgeCV pred minus intercept)', 'intercept_only (sign of expanding mean, all months)'),
                   ('skip_covid_2020-03_2021-11 (train excl.)', 'intercept_only (skip covid 2020-03_2021-11)')):
        diff = keep[v]['net'].values - keep[ref]['net'].values
        summ.loc[v, 't_paired_vs_intercept_only'] = diff.mean() / (diff.std() / np.sqrt(len(diff))) if diff.std() > 0 else np.nan
        summ.loc[v, 'mean_month_vs_intercept_only'] = diff.mean()
    # baselines on the SAME evaluation months
    b = keep['primary_all_months'][['target_month', 'y']]
    bl = []
    for nm, sgn in (('always_long_spread', 1.0), ('always_short_spread', -1.0)):
        g = sgn * b['y']
        net = g.copy()
        net.iloc[0] -= common.COST_RT                                # one round trip for buy-and-hold
        bl.append({'variant': nm, 'months_eval': len(b), 'months_traded': len(b), 'sharpe_ann': net.mean() / net.std() * np.sqrt(12),
                   'sharpe_gross': g.mean() / g.std() * np.sqrt(12), 'mean_month': net.mean(), 'hit_rate': (g > 0).mean()})
    bl.append({'variant': 'always_flat', 'months_eval': len(b), 'months_traded': 0, 'sharpe_ann': 0.0, 'sharpe_gross': 0.0, 'mean_month': 0.0})
    summ = pd.concat([summ, pd.DataFrame(bl).set_index('variant')])
    return summ, pd.concat(monthly), top_coefs
