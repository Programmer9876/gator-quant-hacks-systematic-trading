"""EXPLORATORY development run (target months up to 2024-12 only). Writes summary_dev.csv, monthly_dev.csv, coefs_dev.csv."""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets/sandbox'); import common  # noqa: E401
import pandas as pd

import model
import runner

common.prefer_belownormal()
OUT = common.SANDBOX / 'no_jets_model'
X, y, names = model.build_tables(common.DEV_END)
assert y.index.max() <= pd.Period('2024-11', 'M')                  # last decision month -> last target month 2024-12
print('features offered:', len(names), '| decision rows', len(X))
summ, monthly, coefs = runner.run_all(X, y, list(X.index))          # walk_forward skips months with < 36 training rows
summ.to_csv(OUT / 'summary_dev.csv')
monthly.to_csv(OUT / 'monthly_dev.csv', index=False)
coefs.to_csv(OUT / 'coefs_dev.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(summ[['months_eval', 'months_traded', 'sharpe_ann', 'sharpe_gross', 't_trade_months', 't_all_months', 'mean_month', 'hit_rate', 'max_dd', 'perm_p_gross_onesided', 'mean_alpha', 'share_short', 't_paired_vs_intercept_only']].round(3))
