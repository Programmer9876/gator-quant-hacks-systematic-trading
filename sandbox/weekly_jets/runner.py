"""
EXPLORATORY. The frozen set of variants for idea 3 -- used by BOTH dev.py and holdout.py so the holdout runs exactly the same code.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import common  # noqa: E401
import pandas as pd

import weekly

SKIPS = {'skip_2020-03_2021-11': ('2020-03-01', '2021-11-30'),     # the instruction for this idea
         'skip_2020-03_2022-06': ('2020-03-01', '2022-06-30'),     # the project's official COVID window
         'no_skip': ('2000-01-01', '2000-01-02')}


def variant_list():
    v = []
    for timing in weekly.TIMINGS:
        for sk in SKIPS:
            v.append((timing, sk, 'z', 40.0))
        v += [(timing, 'skip_2020-03_2021-11', 'sign', 40.0), (timing, 'skip_2020-03_2021-11', 'z', 20.0),
              (timing, 'skip_2020-03_2021-11', 'z', 80.0)]
    return v


def run_variants(wk, adj, opn, min_entry=None, save_prefix=None):
    """Run all variants. Only trades entered on/after `min_entry` count (holdout). Returns the summary DataFrame."""
    sessions = adj.index
    rows = []
    for timing, sk, sizing, cbp in variant_list():
        a, b = SKIPS[sk]
        trades = weekly.make_trades(wk, sessions, a, b, timing, sizing)
        if min_entry is not None:                                   # keep only trades whose entry session is on/after min_entry
            ok = [e < len(sessions) and sessions[e] >= pd.Timestamp(min_entry) for e in trades['entry_idx']]
            trades = trades[ok]
        daily, tr = weekly.run_trades(trades, adj, opn, cbp)
        first = tr['entry'].min()
        s = weekly.summarize(daily, tr, first, sessions[-1], a, b)
        name = f'{timing}|{sk}|{sizing}|{cbp:g}bp'
        s.update({'variant': name, 'data': weekly.TIMINGS[timing], 'first_entry': str(first.date()), 'last_exit': str(tr['exit'].max().date())})
        rows.append(s)
        if save_prefix:
            # a trade not made because of the skip window stays in the file, marked: src/mft/events.py takes its weekly signals from here
            no = trades[trades['skipped'] & (trades['entry_idx'] + weekly.HOLD <= len(sessions))]
            e = no['entry_idx'].to_numpy()
            no = no[['week', 'z', 'weight']].assign(entry=sessions[e], exit=sessions[e + weekly.HOLD - 1])
            out = pd.concat([tr, no]).merge(trades[['week', 'public', 'skipped']], on='week').sort_values('week')
            out.to_csv(f'{save_prefix}_{name.replace("|", "_")}.csv', index=False)
    return pd.DataFrame(rows).set_index('variant')
