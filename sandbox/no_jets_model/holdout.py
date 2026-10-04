"""EXPLORATORY holdout run, ONCE: target months 2025-01..2026-09. Refuses to run unless sandbox/PREREG.md has the rule + file hashes.
Same code as dev.py (runner.run_all); the walk-forward simply continues, training on everything realised before each decision."""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets/sandbox'); import common  # noqa: E401
import pandas as pd

common.require_prereg('## IDEA 2', ['common.py', 'macro_sweep/build_macro.py', 'macro_sweep/signals.py', 'no_jets_model/model.py',
                                    'no_jets_model/runner.py', 'no_jets_model/dev.py', 'no_jets_model/holdout.py'])
import model  # noqa: E402
import runner  # noqa: E402

common.prefer_belownormal()
OUT = common.SANDBOX / 'no_jets_model'
X, y, names = model.build_tables(common.HOLD_END)
eval_months = [m for m in X.index if m >= pd.Period('2024-12', 'M')]   # decision 2024-12 -> target 2025-01
summ, monthly, coefs = runner.run_all(X, y, eval_months)
summ.to_csv(OUT / 'summary_holdout.csv')
monthly.to_csv(OUT / 'monthly_holdout.csv', index=False)
coefs.to_csv(OUT / 'coefs_holdout.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(summ[['months_eval', 'months_traded', 'sharpe_ann', 'sharpe_gross', 't_trade_months', 'mean_month', 'hit_rate', 'max_dd', 'perm_p_gross_onesided', 'share_short', 't_paired_vs_intercept_only']].round(3))
