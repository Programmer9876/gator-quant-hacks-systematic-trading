"""
EXPLORATORY helper used by sweep.py and trade_top3.py: loads every signal (209 library factors + new FRED macro
signals) with its PUBLIC DATE, and builds the 'latest value public strictly before the decision day' table.
`end` is the last data month that may be touched (DEV_END for development; HOLD_END only in a pre-registered holdout run).
"""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets/sandbox'); import common  # noqa: E401
import numpy as np
import pandas as pd

import build_macro


def load_signals(end):
    """Return (sig, macro_series, catalog). sig: name -> (public-date array, value array) sorted by data month."""
    sig = {}
    fm = pd.read_csv(common.DATA / 'factors_monthly.csv', parse_dates=['month'])
    fm = fm[fm['month'] <= pd.Timestamp(end)]                        # data months after `end` are never looked at
    catalog = pd.read_csv(common.DATA / 'factor_catalog.csv').set_index('factor')['description'].to_dict()
    for c in [c for c in fm.columns if c != 'month' and not c.endswith('__public')]:
        if c + '__public' in fm.columns:
            pub = pd.to_datetime(fm[c + '__public']).values.astype('datetime64[ns]')
            sig[c] = (pub, pd.to_numeric(fm[c], errors='coerce').values.astype(float))
    macro_series = {}                                                # signal -> Series indexed by data month (Period)
    for name, g in build_macro.build(end).groupby('signal'):
        g = g.sort_values('month')
        sig[name] = (g['public'].values.astype('datetime64[ns]'), g['value'].values.astype(float))
        macro_series[name] = pd.Series(g['value'].values, index=pd.PeriodIndex(g['month'], freq='M'))
    return sig, macro_series, catalog


def asof_table(sig, dec_months, last_day, names=None):
    """For each decision month (decision = close of its last trading day) and each signal: the latest data month's
    value whose public date is STRICTLY BEFORE the decision day (the factor library's D3 rule). NaN if none yet."""
    D = np.array([last_day[m] for m in dec_months], dtype='datetime64[ns]')
    out = {}
    for name in (names or sig):
        pub, val = sig[name]
        ok = ~np.isnan(val)
        col = np.full(len(D), np.nan)
        for i, d in enumerate(D):
            idx = np.flatnonzero(ok & (pub < d))
            if len(idx):
                col[i] = val[idx[-1]]                                # latest eligible data month wins
        out[name] = pd.Series(col, index=dec_months)
    return pd.DataFrame(out)
