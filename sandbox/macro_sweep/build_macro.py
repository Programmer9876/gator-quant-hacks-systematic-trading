"""
EXPLORATORY (not pre-registered). Turns the raw FRED csv files in fred_raw/ into one tidy monthly table
with a PUBLIC DATE for every value (no look-ahead).

Release-lag rules assumed (also written in sandbox/SOURCES.md):
  * FEDFUNDS (monthly average): usable from the 1st business day of month t+1   (owner's rule for monthly series)
  * UNRATE   (monthly):         usable from the 10th calendar day of month t+1  (BLS jobs report is the first Friday,
                                 sometimes the 8th; 10th is a safe upper bound -- stricter than the owner's minimum), or from
                                 the real release date for the two reports the 2025 government shutdown delayed
  * DGS10, BAA10Y, T10Y2Y, BAMLH0A0HYM2 (daily): each month's value = LAST observation of the month, usable from the
                                 next business day after that observation.
  * FRED returns the CURRENT (revised) vintage. These five series are essentially never revised (rates / spreads);
    UNRATE gets small seasonal-adjustment revisions every January. We cannot rebuild the first-release vintage here.
Derived signals (per series): chg1 = value_t - value_(t-1); chg12 = value_t - value_(t-12)  (percentage points).
A derived signal is public when the month-t value is public.

Output of build(end): DataFrame [signal, month(Period M), value, public]; only DATA months <= `end` are kept.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401,F401
import pandas as pd

from src.step0u_factor_library import SHUTDOWN_RELEASE_OVERRIDE

RAW = common.SANDBOX / 'macro_sweep' / 'fred_raw'
MONTHLY = ['FEDFUNDS', 'UNRATE']
DAILY = ['DGS10', 'BAA10Y', 'T10Y2Y', 'BAMLH0A0HYM2']
BDAY = pd.offsets.BDay()


def _monthly_series(name, end):
    d = pd.read_csv(RAW / f'{name}.csv', parse_dates=['observation_date'])
    d = d[d['observation_date'] <= pd.Timestamp(end)].dropna(subset=[name])      # cut BEFORE doing anything else
    s = pd.Series(d[name].values, index=d['observation_date'].dt.to_period('M'))
    nxt = s.index + 1                                                            # month t+1
    if name == 'FEDFUNDS':
        pub = [BDAY.rollforward(p.start_time) for p in nxt]                      # 1st business day of t+1
    else:
        pub = [BDAY.rollforward(p.start_time + pd.Timedelta(days=9)) for p in nxt]  # 10th of t+1
        pub = [max(d, pd.Timestamp(SHUTDOWN_RELEASE_OVERRIDE.get(('unemployment', str(p)), d))) for p, d in zip(s.index, pub)]
    return pd.DataFrame({'value': s.values, 'public': pd.to_datetime(pub)}, index=s.index)


def _daily_series(name, end):
    d = pd.read_csv(RAW / f'{name}.csv', parse_dates=['observation_date'])
    d = d[d['observation_date'] <= pd.Timestamp(end)].dropna(subset=[name])
    g = d.groupby(d['observation_date'].dt.to_period('M')).last()                # last obs of each month
    pub = g['observation_date'] + BDAY                                            # next business day
    return pd.DataFrame({'value': g[name].values, 'public': pub.values}, index=g.index)


def build(end):
    rows = []
    for name in MONTHLY + DAILY:
        df = _monthly_series(name, end) if name in MONTHLY else _daily_series(name, end)
        df = df.reindex(pd.period_range(df.index.min(), df.index.max(), freq='M'))   # explicit gaps -> NaN
        df['public'] = df['public'].ffill()                                       # only matters for a missing month
        for tag, k in (('chg1', 1), ('chg12', 12)):
            sig = df['value'] - df['value'].shift(k)
            out = pd.DataFrame({'signal': f'macro_{name}_{tag}', 'month': df.index, 'value': sig.values,
                                'public': df['public'].values})
            rows.append(out.dropna(subset=['value']))
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    m = build(common.DEV_END)
    m.to_csv(common.SANDBOX / 'macro_sweep' / 'macro_monthly_dev.csv', index=False)
    print(m.groupby('signal').agg(first=('month', 'min'), last=('month', 'max'), n=('value', 'size')))
