"""
EXPLORATORY (not pre-registered) DEVELOPMENT-PERIOD sweep, 2016-01..2024-12 target months only.

Question: do interest-rate / credit-stress changes (new FRED series) predict next-month returns of MGM, WYNN, RRR, BYD
or the long-short spread (MGM+WYNN minus RRR+BYD)?  The new series are swept TOGETHER with the 209 factors already in
data/factors_monthly.csv, so they are ranked in ONE Benjamini-Hochberg family.

Timing (no look-ahead): decision = close of the last trading day of month m. A value is used only if its public date is
STRICTLY BEFORE that day (the factor library's own D3 rule). Target = return of calendar month m+1 (close to close).
Lag L (0..6): use the value that was the latest public one at the decision L months earlier (so lag 0 = freshest).
Permutation p: shuffle the target 20,000 times (two-sided); any test with p <= 0.003 is re-run with 200,000 shuffles
so BH can resolve it. Analytic (t-test) p is also saved. Minimum 36 paired months per test.
p_perm_ex_covid is the same p (20,000 shuffles) without the target months 2020-03..2021-11: a small p that is not small there comes from
a few COVID months (see common.perm_p_ex_covid).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
import time

import numpy as np
import pandas as pd
from scipy import stats

import signals

common.prefer_belownormal()
OUT = common.SANDBOX / 'macro_sweep'
END = common.DEV_END
LAGS = range(0, 7)
TARGETS = ['MGM', 'WYNN', 'RRR', 'BYD', 'SPREAD']
MIN_N = 36
t0 = time.time()

# ---------------------------------------------------------------- prices -> monthly target returns (dev only)
adj, _ = common.load_ohlc(END)
ret, last_day = common.monthly_returns(adj)
tgt_months = pd.period_range('2016-01', '2024-12', freq='M')
assert ret.index.max() <= pd.Period('2024-12', 'M')
Y = ret.reindex(tgt_months)[TARGETS]

# ---------------------------------------------------------------- signals + as-of table (see signals.py)
sig, macro_series, catalog = signals.load_signals(END)
print(f'{len(sig) - len(macro_series)} library factors + {len(macro_series)} new macro signals; {time.time()-t0:.0f}s')
dec_months = pd.period_range('2015-06', '2024-11', freq='M')
X = signals.asof_table(sig, dec_months, last_day)
print(f'as-of table {X.shape}; {time.time()-t0:.0f}s')

# ---------------------------------------------------------------- build every (signal, lag, target) pair
pairs, meta, months = [], [], []
for name in X.columns:
    for L in LAGS:
        xs = X[name].reindex(tgt_months - 1 - L).values              # decision month r-1-L for target month r
        for tg in TARGETS:
            y = Y[tg].values
            ok = ~np.isnan(xs) & ~np.isnan(y)
            if ok.sum() < MIN_N or np.std(xs[ok]) == 0 or np.std(y[ok]) == 0:
                continue
            pairs.append((xs[ok], y[ok]))
            months.append(tgt_months[ok])
            meta.append((name, 'new_macro' if name.startswith('macro_') else 'library', tg, L, int(ok.sum())))
res = pd.DataFrame(meta, columns=['signal', 'family', 'target', 'lag', 'n'])
print(f'{len(res)} tests; running permutations; {time.time()-t0:.0f}s')

r, p20 = common.perm_corr_many(pairs, n_perm=20000, seed=42)
res['r'] = r
res['p_perm_20k'] = p20
res['p_perm_ex_covid'] = common.perm_p_ex_covid(pairs, months, seed=45)
tt = r * np.sqrt((res['n'] - 2) / (1 - r ** 2))
res['p_analytic'] = 2 * stats.t.sf(np.abs(tt), res['n'] - 2)
# refine the promising ones with 200,000 shuffles so BH has resolution
hot = np.flatnonzero(p20 <= 0.003)
print(f'refining {len(hot)} tests with 200k shuffles; {time.time()-t0:.0f}s')
r2, p200 = common.perm_corr_many([pairs[i] for i in hot], n_perm=200000, seed=43, block=25000)
res['p_perm_final'] = res['p_perm_20k']
res.loc[res.index[hot], 'p_perm_final'] = p200
res['q_bh_all'] = common.bh_fdr(res['p_perm_final'].values)            # ONE family: new macro + all library factors
mac_mask = res['family'] == 'new_macro'
res.loc[mac_mask, 'q_bh_macro_only'] = common.bh_fdr(res.loc[mac_mask, 'p_perm_final'].values)
res['rank_p_all'] = res['p_perm_final'].rank(method='min')
res['desc'] = res['signal'].map(catalog).fillna('')
res = res.sort_values('p_perm_final').reset_index(drop=True)
mac_mask = res['family'] == 'new_macro'                                # recompute: row order changed by the sort
res.to_csv(OUT / 'results_all.csv', index=False)
res[res['family'] == 'new_macro'].to_csv(OUT / 'results_macro.csv', index=False)

# ---------------------------------------------------------------- diagnostic: SAME-month (NOT tradable, descriptive)
dpairs, dmeta, dmonths = [], [], []
for name, s in macro_series.items():
    for tg in TARGETS:
        j = pd.concat([s.reindex(tgt_months), Y[tg]], axis=1).dropna()
        if len(j) < MIN_N or j.iloc[:, 0].std() == 0:
            continue
        dpairs.append((j.iloc[:, 0].values, j.iloc[:, 1].values))
        dmonths.append(j.index)
        dmeta.append((name, tg, len(j)))
dres = pd.DataFrame(dmeta, columns=['signal', 'target', 'n'])
dr, dp = common.perm_corr_many(dpairs, n_perm=20000, seed=44)
dres['r_same_month'] = dr
dres['p_perm'] = dp
dres['p_perm_ex_covid'] = common.perm_p_ex_covid(dpairs, dmonths, seed=46)
dres['q_bh_diag'] = common.bh_fdr(dp)
dres.sort_values('p_perm').to_csv(OUT / 'results_diagnostic_same_month.csv', index=False)

print(f'done; tests: tradable={len(res)} (macro {mac_mask.sum()}), diagnostic={len(dres)}; {time.time()-t0:.0f}s')
print('q_bh_all<0.05:', int((res['q_bh_all'] < 0.05).sum()), ' q_bh_all<0.10:', int((res['q_bh_all'] < 0.10).sum()))
print('macro q_bh_macro_only<0.05:', int((res['q_bh_macro_only'] < 0.05).sum()))
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.head(25)[['signal', 'target', 'lag', 'n', 'r', 'p_perm_20k', 'p_perm_final', 'p_perm_ex_covid', 'p_analytic', 'q_bh_all']])
print(res[mac_mask].head(15)[['signal', 'target', 'lag', 'n', 'r', 'p_perm_final', 'p_perm_ex_covid', 'q_bh_all', 'q_bh_macro_only', 'rank_p_all']])
print(dres.sort_values('p_perm').head(12))

# ---------------------------------------------------------------- robustness of the strongest results (descriptive only)
def pair_series(name, L, tg):
    x = X[name].reindex(tgt_months - 1 - L)
    x.index = tgt_months
    return pd.concat([x, Y[tg]], axis=1).dropna()

covid = (tgt_months >= pd.Period('2020-03', 'M')) & (tgt_months <= pd.Period('2021-11', 'M'))
rows = []
for _, row in pd.concat([res[mac_mask].head(30), res.head(30)]).drop_duplicates(['signal', 'target', 'lag']).iterrows():
    j = pair_series(row['signal'], int(row['lag']), row['target'])
    j_nc = j[~np.isin(j.index, tgt_months[covid])]                  # drop target months 2020-03..2021-11
    rows.append({'signal': row['signal'], 'target': row['target'], 'lag': row['lag'], 'n': len(j), 'r': j.corr().iloc[0, 1],
                 'spearman': j.corr(method='spearman').iloc[0, 1], 'n_ex_covid': len(j_nc),
                 'r_ex_covid': j_nc.corr().iloc[0, 1], 'p_perm_final': row['p_perm_final'], 'p_perm_ex_covid': row['p_perm_ex_covid'],
                 'q_bh_all': row['q_bh_all']})
pd.DataFrame(rows).to_csv(OUT / 'robustness_top.csv', index=False)
print(pd.DataFrame(rows).head(40).round(3).to_string())
