"""
Fills the {{table_name}} placeholders in sandbox/_templates/*.md from the result csv files and writes the three REPORT.md files
and README.md. Pure formatting -- no new statistics. Run:  python sandbox/build_reports.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[0])); import common  # noqa: E401
import re

import numpy as np
import pandas as pd

S = common.SANDBOX


def md(df, fmt=None, index=False):
    """DataFrame -> markdown table. fmt: {column: python format string}."""
    fmt = fmt or {}
    d = df.reset_index() if index else df
    head = '| ' + ' | '.join(str(c) for c in d.columns) + ' |\n|' + '---|' * len(d.columns) + '\n'
    rows = []
    for _, r in d.iterrows():
        cells = []
        for c in d.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append('' if np.isnan(v) else (fmt.get(c, '{:.3f}')).format(v))
            else:
                cells.append(str(v))
        rows.append('| ' + ' | '.join(cells) + ' |')
    return head + '\n'.join(rows) + '\n'


# ---------------------------------------------------------------- idea 1
a = pd.read_csv(S / 'macro_sweep/results_all.csv')
m = a[a.family == 'new_macro']
t = {}
NC = 'perm p without 2020-03..2021-11'
top = m.head(12)[['signal', 'target', 'lag', 'n', 'r', 'p_perm_final', 'p_perm_ex_covid', 'q_bh_macro_only', 'q_bh_all', 'rank_p_all']].copy()
top['rank_p_all'] = top['rank_p_all'].astype(int)
top.columns = ['signal', 'target', 'lag', 'n', 'r', 'perm p', NC, 'q (macro only, 350 tests)', 'q (all 6,905 tests)', 'rank by p of 6,905']
t['macro_top'] = md(top, {'perm p': '{:.4f}', NC: '{:.4f}', 'q (macro only, 350 tests)': '{:.2f}', 'q (all 6,905 tests)': '{:.2f}'})
sp = m[m.target == 'SPREAD']
prof = sp.pivot(index='signal', columns='lag', values='r')
prof.columns = [f'lag {c}' for c in prof.columns]
t['lag_profile'] = md(prof, {c: '{:+.2f}' for c in prof.columns}, index=True)
lib = a[(a.family == 'library') & (a.target == 'SPREAD')].head(8)[['signal', 'lag', 'n', 'r', 'p_perm_final', 'p_perm_ex_covid', 'q_bh_all']]
lib.columns = ['library factor', 'lag', 'n', 'r', 'perm p', NC, 'q (all)']
t['lib_top'] = md(lib, {'perm p': '{:.4f}', NC: '{:.4f}', 'q (all)': '{:.2f}'})
d = pd.read_csv(S / 'macro_sweep/results_diagnostic_same_month.csv')
dd = d[d.signal.isin(['macro_BAA10Y_chg1', 'macro_UNRATE_chg1', 'macro_FEDFUNDS_chg12', 'macro_T10Y2Y_chg12'])].sort_values(['signal', 'target'])
t['diag'] = md(dd[['signal', 'target', 'n', 'r_same_month', 'p_perm', 'p_perm_ex_covid', 'q_bh_diag']].rename(
    columns={'r_same_month': 'same-month r', 'p_perm': 'perm p', 'p_perm_ex_covid': NC, 'q_bh_diag': 'q (50 diagnostic tests)'}),
    {'perm p': '{:.5f}', NC: '{:.5f}', 'q (50 diagnostic tests)': '{:.3f}'})
rb = pd.read_csv(S / 'macro_sweep/robustness_top.csv').head(8)[['signal', 'target', 'lag', 'r', 'spearman', 'r_ex_covid', 'p_perm_final', 'p_perm_ex_covid']]
rb.columns = ['signal', 'target', 'lag', 'Pearson r', 'Spearman', 'r without 2020-03..2021-11', 'perm p', NC]
t['robust'] = md(rb, {'perm p': '{:.4f}', NC: '{:.4f}'})
dv = pd.read_csv(S / 'macro_sweep/rule_eval_dev.csv')
hv = pd.read_csv(S / 'macro_sweep/rule_eval_holdout.csv')
j = dv[['signal', 'lag', 'dev_sign', 'why', 'r', 'p_perm', 'p_perm_ex_covid', 'sharpe_net_ann']].merge(
    hv[['signal', 'lag', 'r', 'p_perm', 'sharpe_net_ann', 'sign_matches_dev', 'months_traded']], on=['signal', 'lag'], suffixes=(' dev', ' holdout'))
j = j[['signal', 'lag', 'why', 'dev_sign', 'r dev', 'p_perm dev', 'p_perm_ex_covid', 'sharpe_net_ann dev', 'r holdout', 'p_perm holdout', 'sign_matches_dev', 'sharpe_net_ann holdout', 'months_traded']]
j.columns = ['signal', 'lag', 'why chosen', 'dev sign', 'dev r', 'dev perm p', 'dev ' + NC, 'dev net Sharpe', 'holdout r', 'holdout perm p', 'sign kept?', 'holdout net Sharpe', 'holdout months traded']
t['rule_eval'] = md(j, {'dev perm p': '{:.4f}', 'dev ' + NC: '{:.4f}', 'holdout perm p': '{:.3f}', 'dev r': '{:+.3f}', 'holdout r': '{:+.3f}'})

# ---------------------------------------------------------------- idea 2
KEY2 = ['primary_all_months', 'features_only (RidgeCV pred minus intercept)', 'intercept_only (sign of expanding mean, all months)',
        'skip_covid_2020-03_2021-11 (train excl.)', 'intercept_only (skip covid 2020-03_2021-11)',
        'skip_covid_2020-03_2022-06 (project window, train excl.)', 'alpha_fixed_100', 'alpha_fixed_1000', 'primary_hold_through_cost',
        'always_short_spread', 'always_long_spread', 'always_flat']


def tab2(path):
    s = pd.read_csv(path, index_col=0).loc[KEY2]
    out = s[['months_eval', 'months_traded', 'sharpe_ann', 'sharpe_gross', 't_trade_months', 'mean_month', 'hit_rate', 'max_dd', 'share_short']].copy()
    out['months_eval'] = out['months_eval'].astype(int)
    out['months_traded'] = out['months_traded'].astype(int)
    out.columns = ['months', 'traded', 'net Sharpe', 'gross Sharpe', 't (traded months)', 'mean net / month', 'hit rate', 'max DD', 'share short']
    return md(out, {'mean net / month': '{:+.4f}', 'max DD': '{:.2f}'}, index=True).replace('| variant |', '| variant |')


t['nj_dev'] = tab2(S / 'no_jets_model/summary_dev.csv')
t['nj_hold'] = tab2(S / 'no_jets_model/summary_holdout.csv')
cf = pd.read_csv(S / 'no_jets_model/coefs_dev.csv').head(8)
cf.columns = ['feature', 'mean ridge coefficient (standardised feature, return per sd)']
t['nj_coef'] = md(cf, {cf.columns[1]: '{:+.5f}'})
ps = pd.read_csv(S / 'no_jets_model/summary_dev.csv', index_col=0)
ph = pd.read_csv(S / 'no_jets_model/summary_holdout.csv', index_col=0)
pair = pd.DataFrame({'dev': [ps.loc['primary_all_months', 't_paired_vs_intercept_only'], ps.loc['features_only (RidgeCV pred minus intercept)', 't_paired_vs_intercept_only']],
                     'holdout': [ph.loc['primary_all_months', 't_paired_vs_intercept_only'], ph.loc['features_only (RidgeCV pred minus intercept)', 't_paired_vs_intercept_only']]},
                    index=['primary vs intercept-only (paired t)', 'features-only vs intercept-only (paired t)'])
pair.index.name = 'comparison'
t['nj_pair'] = md(pair, {'dev': '{:+.2f}', 'holdout': '{:+.2f}'}, index=True)

# ---------------------------------------------------------------- idea 3
KEY3 = ['official|skip_2020-03_2021-11|z|40bp', 'official|skip_2020-03_2022-06|z|40bp', 'official|no_skip|z|40bp',      # the headline first
        'official|skip_2020-03_2021-11|sign|40bp', 'official|skip_2020-03_2021-11|z|20bp', 'official|skip_2020-03_2021-11|z|80bp',
        'live|skip_2020-03_2021-11|z|40bp', 'cons30|skip_2020-03_2021-11|z|40bp', 'live|skip_2020-03_2022-06|z|40bp',
        'live|no_skip|z|40bp', 'live|skip_2020-03_2021-11|sign|40bp', 'live|skip_2020-03_2021-11|z|20bp', 'live|skip_2020-03_2021-11|z|80bp',
        'cons30|skip_2020-03_2022-06|z|40bp', 'cons30|no_skip|z|40bp', 'cons30|skip_2020-03_2021-11|sign|40bp',
        'cons30|skip_2020-03_2021-11|z|20bp', 'cons30|skip_2020-03_2021-11|z|80bp']


def tab3(path):
    s = pd.read_csv(path, index_col=0).loc[KEY3]
    s.index = [v.replace('|', ' / ') for v in s.index]            # '|' would break the markdown table
    s.index.name = 'variant'
    out = s[['data', 'n_trades', 'trades_per_year', 'sharpe_ex_skip_days', 'sharpe_all_days', 't_trade', 'mean_trade_gross_bp', 'mean_trade_net_bp', 'hit_rate', 'max_dd_cum', 'perm_p_gross_onesided']].copy()
    out['n_trades'] = out['n_trades'].astype(int)
    out.columns = ['data', 'trades', 'trades / yr', 'net Sharpe (active days)', 'net Sharpe (all days)', 't (per trade)', 'gross bp / trade', 'net bp / trade', 'hit rate', 'max DD (cum, per-side)', 'perm p (gross, 1-sided)']
    return md(out, {'trades / yr': '{:.1f}', 'gross bp / trade': '{:+.1f}', 'net bp / trade': '{:+.1f}', 'perm p (gross, 1-sided)': '{:.3f}', 'max DD (cum, per-side)': '{:.2f}'}, index=True)


t['wk_dev'] = tab3(S / 'weekly_jets/summary_dev.csv')
t['wk_hold'] = tab3(S / 'weekly_jets/summary_holdout.csv')

# ---------------------------------------------------------------- fill templates
for tpl, out in (('macro_sweep', 'macro_sweep/REPORT.md'), ('no_jets_model', 'no_jets_model/REPORT.md'),
                 ('weekly_jets', 'weekly_jets/REPORT.md'), ('README', 'README.md')):
    txt = (S / '_templates' / f'{tpl}.md').read_text(encoding='utf-8')
    for k, v in t.items():
        txt = txt.replace('{{' + k + '}}', v)
    left = re.findall(r'\{\{(\w+)\}\}', txt)
    assert not left, f'unfilled placeholders in {tpl}: {left}'
    (S / out).write_text(txt, encoding='utf-8')
    print('wrote', out)
