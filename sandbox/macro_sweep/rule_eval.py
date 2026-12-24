"""
EXPLORATORY. The FROZEN rule for idea 1 (macro sweep) and its evaluation. Usage:  python rule_eval.py dev | holdout
For each spec (signal, lag, dev_sign): correlation with next-month SPREAD return, permutation p (20,000) and the same p without the target
months 2020-03..2021-11 (p_perm_ex_covid, see common.perm_p_ex_covid), and a monthly sign trade:
position = dev_sign * sign(signal value); return = position * spread return - 40 bp on every traded month.
dev_sign is the sign of the DEVELOPMENT correlation (fixed before the holdout; never re-estimated).
Specs: 3 best macro-only spread tests by dev p, 2 a-priori 'interest/credit stress' tests (12-month changes, lag 0), 3 best spread tests overall.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
import numpy as np
import pandas as pd

import signals

SPECS = [  # (signal, lag, dev_sign, why)
    ('macro_FEDFUNDS_chg1', 0, +1, 'top macro-only #1'),
    ('macro_UNRATE_chg1', 5, +1, 'top macro-only #2'),
    ('macro_FEDFUNDS_chg1', 4, +1, 'top macro-only #3'),
    ('macro_FEDFUNDS_chg12', 0, +1, 'a-priori: rate stress (12m change)'),
    ('macro_BAA10Y_chg12', 0, +1, 'a-priori: credit stress (12m change)'),
    ('mkt_DX-Y_NYB_mret', 3, +1, 'top overall #1'),
    ('mkt_PENN_mret', 6, -1, 'top overall #2'),
    ('mkt_CLF_mret', 4, +1, 'top overall #3'),
]


def evaluate(first_target, last_target, end):
    adj, _ = common.load_ohlc(end)
    ret, last_day = common.monthly_returns(adj)
    tgt = pd.period_range(first_target, last_target, freq='M')
    y = ret['SPREAD'].reindex(tgt)
    sig, _, _ = signals.load_signals(end)
    dec = pd.period_range(tgt[0] - 7, tgt[-1] - 1, freq='M')
    X = signals.asof_table(sig, dec, last_day, sorted({s[0] for s in SPECS}))
    rows, pairs, months = [], [], []
    for name, lag, sgn, why in SPECS:
        x = X[name].reindex(tgt - 1 - lag)
        x.index = tgt
        ok = x.notna() & y.notna()
        pos = sgn * np.sign(x[ok])
        gross = pos * y[ok]
        net = gross - np.where(pos != 0, common.COST_RT, 0.0)
        pairs.append((x[ok].values, y[ok].values))
        months.append(tgt[ok.values])
        rows.append({'signal': name, 'lag': lag, 'dev_sign': sgn, 'why': why, 'n': int(ok.sum()),
                     'months_traded': int((pos != 0).sum()),
                     'sharpe_net_ann': net.mean() / net.std() * np.sqrt(12) if net.std() > 0 else np.nan,
                     't_net_trade_months': net[pos != 0].mean() / (net[pos != 0].std() / np.sqrt((pos != 0).sum())),
                     'mean_net_month': net.mean(), 'hit_rate': (gross[pos != 0] > 0).mean()})
    r, p = common.perm_corr_many(pairs, n_perm=20000, seed=5)
    out = pd.DataFrame(rows)
    out['r'], out['p_perm'] = r, p
    out['p_perm_ex_covid'] = common.perm_p_ex_covid(pairs, months, seed=5)
    out['sign_matches_dev'] = np.sign(out['r']) == out['dev_sign']
    return out


if __name__ == '__main__':
    common.prefer_belownormal()
    if sys.argv[1] == 'dev':
        res = evaluate('2016-01', '2024-12', common.DEV_END)
        res.to_csv(common.SANDBOX / 'macro_sweep' / 'rule_eval_dev.csv', index=False)
    else:
        common.require_prereg('## IDEA 1', ['common.py', 'macro_sweep/build_macro.py', 'macro_sweep/signals.py', 'macro_sweep/rule_eval.py'],
                              result='macro_sweep/rule_eval_holdout.csv')
        res = evaluate('2025-01', '2026-09', common.HOLD_END)
        res.to_csv(common.SANDBOX / 'macro_sweep' / 'rule_eval_holdout.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(res.round(3))
