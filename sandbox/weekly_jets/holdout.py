"""EXPLORATORY holdout run, ONCE: trades entered 2025-01-01 .. 2026-09-30. Refuses to run unless sandbox/PREREG.md has the rule + hashes,
and refuses a second run. Same code as dev.py (runner.run_variants). The z-score history simply continues (past weeks only)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
import pandas as pd

common.require_prereg('## IDEA 3', ['common.py', 'weekly_jets/weekly.py', 'weekly_jets/runner.py', 'weekly_jets/dev.py', 'weekly_jets/holdout.py'],
                      result='weekly_jets/summary_holdout.csv')
import runner  # noqa: E402
import weekly  # noqa: E402

common.prefer_belownormal()
OUT = common.SANDBOX / 'weekly_jets'
adj, opn = common.load_ohlc(common.HOLD_END)
wk = weekly.weekly_excess(common.HOLD_END)
print('weeks with excess:', int(wk['excess'].notna().sum()), '| first/last week', wk.index.min().date(), wk.index.max().date())
wk.to_csv(OUT / 'weekly_signal_holdout.csv')
summ = runner.run_variants(wk, adj, opn, min_entry='2025-01-01', save_prefix=str(OUT / 'trades_holdout'))
summ.to_csv(OUT / 'summary_holdout.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(weekly.TIMINGS)
print(summ[['n_trades', 'trades_per_year', 'sharpe_all_days', 'sharpe_ex_skip_days', 't_trade', 'mean_trade_net_bp', 'mean_trade_gross_bp', 'hit_rate', 'max_dd_cum', 'perm_p_gross_onesided', 'first_entry']].round(3))
