"""
sandbox/common.py -- small shared helpers for the three EXPLORATORY sandbox ideas.

Rules: reads project data read-only, writes only inside sandbox/. Every sandbox script starts with the
memory-guard import. Nothing here looks at 2025+ unless the caller passes end=HOLD_END (holdout scripts
only, and only AFTER sandbox/PREREG.md has the idea's rule written down).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import src  # noqa: E401,F401  memory guard
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SANDBOX = ROOT / 'sandbox'

DEV_START = pd.Timestamp('2016-01-01')    # first TARGET month of the development period
DEV_END = pd.Timestamp('2024-12-31')      # last day any development script may look at
HOLD_START = pd.Timestamp('2025-01-01')
HOLD_END = pd.Timestamp('2026-09-30')     # last full month in the project price files

STOCKS = ['MGM', 'WYNN', 'RRR', 'BYD']
COST_RT = 0.0040                          # flat 40 bp round trip (owner's sandbox cost)
COVID = (pd.Period('2020-03', 'M'), pd.Period('2021-11', 'M'))      # target months left out by perm_p_ex_covid


def prefer_belownormal():
    """Put this process at below-normal priority (the main holdout agent has priority). Windows only; no psutil needed."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


# ------------------------------------------------------------------ prices
def load_ohlc(end):
    """Daily adjusted close and adjusted open (wide, one column per ticker), cut at `end`.
    Source: data/ohlcv_daily.csv (yfinance). adj_open = open * adj_close / close (dividend/split adjusted)."""
    d = pd.read_csv(DATA / 'ohlcv_daily.csv', parse_dates=['date'])
    d = d[d['ticker'].isin(STOCKS + ['SPY']) & (d['date'] <= pd.Timestamp(end))]
    d = d.assign(adj_open=d['open'] * d['adj_close'] / d['close'])
    adj = d.pivot(index='date', columns='ticker', values='adj_close').sort_index()
    opn = d.pivot(index='date', columns='ticker', values='adj_open').sort_index()
    return adj, opn


def monthly_returns(adj):
    """Month-end-to-month-end returns for each stock + the long-short spread
    spread = mean(MGM, WYNN) - mean(RRR, BYD). RRR only exists from 2016-04, so before that the hedge is BYD alone
    (mean() skips the missing leg). Index = Period('M') of the RETURN month.
    Also returns `last_day` = last trading day of each month (the close at which a decision is made)."""
    me = adj.groupby(adj.index.to_period('M')).last()
    ret = me.pct_change(fill_method=None)
    ret['SPREAD'] = ret[['MGM', 'WYNN']].mean(axis=1) - ret[['RRR', 'BYD']].mean(axis=1)
    last_day = pd.Series(adj.index, index=adj.index).groupby(adj.index.to_period('M')).last()
    return ret, last_day


# ------------------------------------------------------------------ statistics
def bh_fdr(p):
    """Benjamini-Hochberg q-values for a 1-D array of p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]       # enforce monotone q
    qq = np.empty(m)
    qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


def _std(v):
    return (v - v.mean()) / v.std()          # ddof=0 so that mean(x*y) is the Pearson r


def perm_corr_many(pairs, n_perm=20000, seed=42, block=20000):
    """Permutation p-values (two-sided, shuffle y) for a list of (x, y) numpy pairs with no NaN.
    Returns arrays r, p. Pairs of equal length share one block of random permutations (fast).
    p = (1 + #{|r_perm| >= |r_obs|}) / (n_perm + 1); NaN if there is no correlation (a series that never changes)."""
    rng = np.random.default_rng(seed)
    r = np.full(len(pairs), np.nan)
    p = np.full(len(pairs), np.nan)
    by_n = {}
    for i, (x, y) in enumerate(pairs):
        by_n.setdefault(len(x), []).append(i)
    for n, idx in by_n.items():
        count = np.zeros(len(idx))
        xs = np.array([_std(pairs[i][0]) for i in idx])          # (k, n)
        ys = np.array([_std(pairs[i][1]) for i in idx])
        r_obs = (xs * ys).mean(axis=1)
        done = 0
        while done < n_perm:
            b = min(block, n_perm - done)
            perm = np.argsort(rng.random((b, n)), axis=1)         # b random shuffles of 0..n-1
            for j in range(len(idx)):
                rp = ys[j][perm] @ xs[j] / n                      # correlation under each shuffle
                count[j] += np.sum(np.abs(rp) >= abs(r_obs[j]) - 1e-12)
            done += b
        for j, i in enumerate(idx):
            r[i] = r_obs[j]
            p[i] = (1 + count[j]) / (n_perm + 1) if np.isfinite(r_obs[j]) else np.nan
    return r, p


def perm_p_ex_covid(pairs, months, n_perm=20000, seed=42):
    """The permutation p of perm_corr_many WITHOUT the target months 2020-03..2021-11; months[i] = target months (PeriodIndex) of
    pairs[i]. The shuffle treats all months as interchangeable, but the largest rate and credit moves fall in the months with the
    wildest returns, so one chance match there makes the full-sample p far too small. Always read the two p-values together."""
    keep = [(m < COVID[0]) | (m > COVID[1]) for m in months]
    return perm_corr_many([(x[k], y[k]) for (x, y), k in zip(pairs, keep)], n_perm=n_perm, seed=seed)[1]


# ------------------------------------------------------------------ pre-registration guard (holdout scripts only)
def require_prereg(marker, files, result):
    """Refuse to touch 2025+ unless sandbox/PREREG.md contains `marker` AND records the sha256 of every file in `files`
    (paths relative to sandbox/) exactly as they are now, and refuse a second run: `result` is the summary file this holdout run
    writes. This is how 'write the rule first, then test once' is enforced."""
    import os
    txt = (SANDBOX / 'PREREG.md').read_text(encoding='utf-8') if (SANDBOX / 'PREREG.md').exists() else ''
    if marker not in txt:
        raise SystemExit(f'PREREG.md has no section "{marker}" -- write the rule before the holdout run.')
    new = [line for line in (f'{f} sha256={h}' for f, h in file_hashes(files).items()) if line not in txt]
    if new:
        raise SystemExit(', '.join(line.split()[0] for line in new) + ' changed after it was pre-registered (hash mismatch) -- holdout run refused.\n'
                         f'Only after a bug fix: write the reason and these lines into sandbox/PREREG.md under "{marker}", and keep the old lines there.\n'
                         + '\n'.join(new))
    if (SANDBOX / result).exists():
        raise SystemExit(f'{result} exists: this holdout was already run once, nothing is run again. Only to repeat it after a bug fix: '
                         'rename the old file (keep it) and report the new numbers as "corrected after registration".')
    os.environ['RUN_HOLDOUT'] = '1'          # only ever set inside a pre-registered sandbox holdout script


def file_hashes(files):
    import hashlib
    return {f: hashlib.sha256((SANDBOX / f).read_bytes()).hexdigest() for f in files}
