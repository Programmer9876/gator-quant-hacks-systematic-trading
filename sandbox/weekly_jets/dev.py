"""EXPLORATORY development run: weekly jets signal, trades entered and closed by 2024-12-31. Writes summary_dev.csv, trades_dev_<variant>.csv."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
import pandas as pd

import runner
import weekly

common.prefer_belownormal()
OUT = common.SANDBOX / 'weekly_jets'
adj, opn = common.load_ohlc(common.DEV_END)
wk = weekly.weekly_excess(common.DEV_END)
print('weeks with excess:', int(wk['excess'].notna().sum()), '| first/last week', wk.index.min().date(), wk.index.max().date())
wk.to_csv(OUT / 'weekly_signal_dev.csv')
summ = runner.run_variants(wk, adj, opn, save_prefix=str(OUT / 'trades_dev'))
summ.to_csv(OUT / 'summary_dev.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(weekly.TIMINGS)
print(summ[['n_trades', 'trades_per_year', 'sharpe_all_days', 'sharpe_ex_skip_days', 't_trade', 'mean_trade_net_bp', 'mean_trade_gross_bp', 'hit_rate', 'max_dd_cum', 'perm_p_gross_onesided', 'first_entry']].round(3))
