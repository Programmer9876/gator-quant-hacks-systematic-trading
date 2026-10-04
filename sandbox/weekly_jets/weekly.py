"""
EXPLORATORY (not pre-registered until sandbox/PREREG.md says so). A FASTER version of the jets signal: weekly, not monthly.

Signal (week = Monday..Sunday, labelled by its Sunday S):
  vegas_w   = arrivals of business-jet classes (light, midsize, large, long-range) at LAS+HND+VGT   [data/tfmsc_daily_by_class.parquet]
  control_w = national air-taxi + general-aviation itinerant ops MINUS the same ops at LAS/HND/VGT  [data/opsnet_national_daily.csv, opsnet_daily.csv]
  excess_w  = YoY(vegas_w) - YoY(control_w)   (YoY = same week 52 weeks (364 days) earlier; percentage points)
  z_w       = (excess_w - mean(past)) / std(past), past = strictly earlier weeks only, skipped (COVID) weeks excluded, >= 52 past weeks.
Trade: weight = clip(z, -2, 2); +1 = long (MGM+WYNN)/2, short (RRR+BYD)/2 with $250k per side. Enter at the OPEN of the first session
after the week's data is public (a date-only release counts as public from 17:00 ET, so strictly AFTER that date, like the factor library's
D3 rule); hold 5 sessions (exit at the close of the 5th session); flat round-trip cost = cost_bp of the per-side notional x |weight|.
Timing 'live'  : data public the day after the week ends (S+1) -- ASSUMES a live ADS-B / FAA feed matches TFMSC+OPSNET (not true of the
                 official releases: TFMSC lags ~31 days, OPSNET month+20 days).
Timing 'cons30': data public 30 days after the week ends (S+30), close to the real TFMSC lag.
"""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets/sandbox'); import common  # noqa: E401
import numpy as np
import pandas as pd

BIZ = ['light_jet', 'midsize_bizjet', 'large_bizjet', 'longrange_bizjet']
VEGAS = ['LAS', 'HND', 'VGT']
NOTIONAL = 250_000.0
HOLD = 5
MIN_HIST = 52
BASKET, HEDGE = ['MGM', 'WYNN'], ['RRR', 'BYD']


def weekly_excess(end):
    """Weekly vegas / control / YoY / excess series (index = Sunday), using data up to `end` only; complete weeks only."""
    end = pd.Timestamp(end)
    t = pd.read_parquet(common.DATA / 'tfmsc_daily_by_class.parquet')
    t = t[(t['date'] <= end) & t['type_class'].isin(BIZ) & t['airport'].isin(VEGAS)]
    vegas = t.groupby('date')['arrivals'].sum()
    nat = pd.read_csv(common.DATA / 'opsnet_national_daily.csv', parse_dates=['date']).set_index('date')
    nat = (nat['itin_air_taxi'] + nat['itin_ga'])[lambda s: s.index <= end]
    o = pd.read_csv(common.DATA / 'opsnet_daily.csv', parse_dates=['date'])
    o = o[o['facility'].isin(VEGAS) & (o['date'] <= end)]
    vegas_priv = o.groupby('date')[['itin_air_taxi', 'itin_ga']].sum().sum(axis=1)
    control = nat - vegas_priv.reindex(nat.index)
    days = pd.DataFrame({'vegas': vegas, 'control': control}).dropna()
    days = days.reindex(pd.date_range(days.index.min(), days.index.max()))
    w = days.resample('W-SUN').agg(['sum', 'count'])
    full = (w[('vegas', 'count')] == 7) & (w[('control', 'count')] == 7) & (w.index <= end)    # complete weeks only
    out = pd.DataFrame({'vegas': w[('vegas', 'sum')], 'control': w[('control', 'sum')]})[full]
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq='W-SUN'))
    out['yoy_vegas'] = (out['vegas'] / out['vegas'].shift(52) - 1) * 100
    out['yoy_control'] = (out['control'] / out['control'].shift(52) - 1) * 100
    out['excess'] = out['yoy_vegas'] - out['yoy_control']
    return out


def past_only_z(x, skip_mask, min_hist=MIN_HIST):
    """z of x[t] against mean/std (ddof=1) of strictly earlier, non-skipped, non-NaN values; NaN until min_hist values."""
    vals = x.values
    ok = ~np.isnan(vals) & ~skip_mask
    z = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        h = vals[:i][ok[:i]]
        if len(h) >= min_hist and not np.isnan(vals[i]) and h.std(ddof=1) > 0:
            z[i] = (vals[i] - h.mean()) / h.std(ddof=1)
    return pd.Series(z, index=x.index)


def make_trades(wk, sessions, skip_a, skip_b, timing, sizing='z'):
    """One trade per eligible week. Returns DataFrame [week, z, weight, entry_idx]. entry_idx indexes `sessions`."""
    skip_mask = ((wk.index >= pd.Timestamp(skip_a)) & (wk.index <= pd.Timestamp(skip_b)))   # weeks ending inside the skip window
    z = past_only_z(wk['excess'], skip_mask)
    lag = pd.Timedelta(days=1 if timing == 'live' else 30)
    rows = []
    for S, zz in z.items():
        if np.isnan(zz) or skip_mask[wk.index.get_loc(S)]:
            continue
        pub = S + lag                                                # public from 17:00 on this date -> first session AFTER it
        e = int(sessions.searchsorted(pub, side='right'))
        w = float(np.clip(zz, -2, 2)) if sizing == 'z' else float(np.sign(zz))
        rows.append((S, zz, w, e))
    return pd.DataFrame(rows, columns=['week', 'z', 'weight', 'entry_idx'])


def run_trades(trades, adj, opn, cost_bp=40.0):
    """Daily P&L (dollars) and per-trade table. Fixed shares from the entry open, marked at each close, exit at close of session e+4."""
    sessions = adj.index
    C, O = adj.reindex(columns=BASKET + HEDGE).values, opn.reindex(columns=BASKET + HEDGE).values
    nb, nh = len(BASKET), len(HEDGE)
    daily = pd.Series(0.0, index=sessions)
    rec = []
    for tr in trades.itertuples():
        e = tr.entry_idx
        if e + HOLD > len(sessions):                                 # not enough sessions left inside the data -> no trade
            continue
        legs = [(j, +1) for j in range(nb)] + [(nb + j, -1) for j in range(nh)]
        avail_b = [j for j, s in legs if s > 0 and not np.isnan(O[e, j])]
        avail_h = [j for j, s in legs if s < 0 and not np.isnan(O[e, j])]
        if not avail_b or not avail_h:
            continue
        pnl_days = np.zeros(HOLD)
        for grp, sgn in ((avail_b, +1), (avail_h, -1)):
            for j in grp:
                shares = sgn * tr.weight * NOTIONAL / len(grp) / O[e, j]
                path = np.concatenate(([O[e, j]], C[e:e + HOLD, j]))   # entry open, then the 5 closes
                pnl_days += shares * np.diff(path)
        cost = cost_bp / 1e4 * abs(tr.weight) * NOTIONAL
        pnl_days[0] -= cost                                           # round-trip cost booked on the entry day
        daily.iloc[e:e + HOLD] += pnl_days
        rec.append({'week': tr.week, 'z': tr.z, 'weight': tr.weight, 'entry': sessions[e], 'exit': sessions[e + HOLD - 1],
                    'gross_pnl': pnl_days.sum() + cost, 'net_pnl': pnl_days.sum(),
                    'spread_ret': (pnl_days.sum() + cost) / (tr.weight * NOTIONAL) if tr.weight != 0 else np.nan})
    return daily, pd.DataFrame(rec)


def summarize(daily, tr, first, last, skip_a, skip_b, n_perm=10000, seed=11):
    """Stats over the window [first, last] of sessions. Sharpe uses daily P&L / per-side notional, flat days included."""
    d = daily.loc[first:last] / NOTIONAL
    in_skip = (d.index >= pd.Timestamp(skip_a)) & (d.index <= pd.Timestamp(skip_b))
    d_act = d[~in_skip]
    yrs = len(d_act) / 252.0
    net = tr['net_pnl'] / NOTIONAL
    ex = {'n_trades': len(tr), 'trades_per_year': len(tr) / yrs if yrs else np.nan,
          'sharpe_all_days': d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan,
          'sharpe_ex_skip_days': d_act.mean() / d_act.std() * np.sqrt(252) if d_act.std() > 0 else np.nan,
          'ann_return': d_act.mean() * 252, 'ann_vol': d_act.std() * np.sqrt(252),
          'max_dd_cum': (d.cumsum() - d.cumsum().cummax()).min(),
          'mean_trade_net_bp': net.mean() * 1e4, 'hit_rate': (net > 0).mean(),
          't_trade': net.mean() / (net.std() / np.sqrt(len(net))) if len(net) > 2 and net.std() > 0 else np.nan,
          'mean_trade_gross_bp': (tr['gross_pnl'] / NOTIONAL).mean() * 1e4}
    # permutation p (one-sided): shuffle the weights across trades, compare mean gross P&L of weight x spread return
    rng = np.random.default_rng(seed)
    w, r = tr['weight'].values, tr['spread_ret'].values
    obs = (w * r).mean()
    perm = np.array([(rng.permutation(w) * r).mean() for _ in range(n_perm)])
    ex['perm_p_gross_onesided'] = (1 + (perm >= obs).sum()) / (n_perm + 1)
    return ex
