"""
tests/test_pre_credit_pipeline.py -- independent verifier checks for the EXPLORATORY credit-rating pipeline
(src/credit/rating_events.py and sandbox/credit/*). No network: only the saved csv files and small fakes.

Sections
  1. the event table: every row cited, ids consistent with columns, dev period only, every cited url re-checked
  2. K3 output of to_signal_events(): columns / types, D20 period rule, entry after info_ts, strength cap
  3. timing against the opened sources: info_ts (17:00 ET rule) never lets a regular session happen before the
     source shows the action public; plus one KNOWN defect (xfail strict): a row dated before its only source
  4. event-study statistics on small samples: sign-flip / up-vs-down permutation p against exact enumeration,
     Benjamini-Hochberg, spread sign for hedge-name events, no event window running past the loaded calendar
"""
import src  # noqa: F401  (memory guard first)

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CREDIT = ROOT / 'sandbox' / 'credit'
sys.path.insert(0, str(CREDIT))

from src.credit import rating_events as re_mod  # noqa: E402
from src.credit.rating_events import load_rating_events, notch_change, to_signal_events  # noqa: E402

DEV_END = pd.Timestamp('2024-12-31')
NY = 'America/New_York'
K3_COLS = ['source', 'event_id', 'info_ts', 'stock', 'direction', 'strength', 'planned_exit', 'period', 'variant']

needs_table = pytest.mark.skipif(not (CREDIT / 'rating_events.csv').exists(), reason='rating_events.csv not built')


@pytest.fixture(scope='module')
def table():
    return pd.read_csv(CREDIT / 'rating_events.csv', parse_dates=['event_date'])


@pytest.fixture(scope='module')
def es():
    import event_study  # sandbox/credit/event_study.py
    return event_study


# ============================================================================ 1. the event table
@needs_table
def test_every_row_cited_and_inside_dev(table):
    assert table['source_url'].str.startswith('http').all()
    assert (table['event_date'] <= DEV_END).all()
    assert (table['event_date'] >= pd.Timestamp('2016-01-01')).all()
    assert set(table['date_precision']) <= {'day', 'month', 'by'}


@needs_table
def test_event_id_matches_columns(table):
    """event_id = <stock>-<agency>-<yyyymmdd>-<action>; a mismatch would mean a date was edited in one place only."""
    for r in table.itertuples():
        stock, agency, ymd, action = r.event_id.rsplit('-', 3)
        assert stock == r.stock and agency == r.agency and action == r.action, r.event_id
        assert ymd == r.event_date.strftime('%Y%m%d'), r.event_id


@needs_table
def test_direction_agrees_with_notches_and_outlooks(table):
    rated = table.dropna(subset=['from_rating', 'to_rating'])
    for r in rated.itertuples():
        nc = notch_change(r.from_rating, r.to_rating)
        if r.action in ('upgrade', 'downgrade') and not np.isnan(nc):
            assert np.sign(nc) == r.direction, r.event_id
            assert nc == r.notch_change, r.event_id
    order = {'negative': 0, 'stable': 1, 'positive': 2}
    ol = table[table['action'].isin(['outlook_up', 'outlook_down'])].dropna(subset=['from_outlook', 'to_outlook'])
    for r in ol.itertuples():
        step = order[r.to_outlook] - order[r.from_outlook]
        assert np.sign(step) == r.direction, r.event_id


@needs_table
def test_every_cited_url_was_rechecked(table):
    """verify_sources.py output covers every primary url, and every DAY-precision row passes (the study uses only those)."""
    rep = pd.read_csv(CREDIT / 'verify_report.csv')
    prim = rep[rep['which'] == 'source_url'].set_index('event_id')
    assert set(prim.index) == set(table['event_id'])
    assert (prim.loc[table['event_id'], 'url'].values == table['source_url'].values).all()
    day_ids = table.loc[table['date_precision'] == 'day', 'event_id']
    assert prim.loc[day_ids, 'opens'].all()
    assert prim.loc[day_ids, 'pass'].all()


@needs_table
def test_loader_dev_cut_and_filters(tmp_path, table):
    # a fake row after the development end must never come out of the loader
    extra = table.iloc[[0]].copy()
    extra['event_id'] = 'MGM-SP-20250115-downgrade'
    extra['stock'], extra['agency'], extra['event_date'] = 'MGM', 'SP', pd.Timestamp('2025-01-15')
    p = tmp_path / 'ev.csv'
    pd.concat([table, extra]).to_csv(p, index=False)
    ev = load_rating_events(path=p)
    assert ev['event_date'].max() <= DEV_END
    assert (ev['date_precision'] == 'day').all() and 'CZR_OLD' not in set(ev['stock'])


# ============================================================================ 2. K3 output
@pytest.fixture(scope='module')
def k3():
    return to_signal_events(load_rating_events())


@needs_table
def test_k3_columns_and_types(k3):
    assert list(k3.columns) == K3_COLS
    assert str(k3['info_ts'].dt.tz) == 'UTC' and str(k3['planned_exit'].dt.tz) == 'UTC'
    assert k3[K3_COLS].notna().all().all()
    assert set(k3['direction']) <= {-1, 1} and (k3['strength'] > 0).all()
    assert k3['event_id'].is_unique and k3['event_id'].str.startswith('credit:').all()
    assert set(k3['period']) <= {'dev', 'test2025'}
    # src/mft/events.py verify() caps strength at 2 for the jets sources; the current credit table stays inside it
    assert (k3['strength'] <= 2.0).all()


@needs_table
def test_k3_entry_after_info_and_d20_period(k3):
    """Entry session = first NYSE session that OPENS after info_ts; period 'dev' iff entry and exit session <= 2024-12-31
    (the D20 rule written in src/mft/events.py)."""
    from src.lib.calendar import next_trading_day, session_open_close, shift_trading_days
    for r in k3.itertuples():
        d = r.info_ts.tz_convert(NY).tz_localize(None).normalize()
        entry = next_trading_day(d)
        entry_open = session_open_close(entry)[0].tz_convert('UTC')
        assert r.info_ts <= entry_open, r.event_id
        exit_session = shift_trading_days(entry, 20)
        assert r.planned_exit == session_open_close(exit_session)[1].tz_convert('UTC'), r.event_id
        d20 = 'dev' if (entry <= DEV_END and exit_session <= DEV_END) else 'test2025'
        assert r.period == d20, r.event_id


def test_k3_fake_events_mapping():
    fake = pd.DataFrame({
        'event_id': ['a', 'b', 'c', 'd', 'e'],
        'stock': ['MGM', 'RRR', 'WYNN', 'CZR', 'BYD'],
        'action': ['downgrade', 'outlook_up', 'review_end', 'upgrade', 'review_down'],
        'notch_change': [-1.0, np.nan, np.nan, 1.0, np.nan],
        'direction': [-1, 1, 0, 1, -1],
        'event_date': pd.to_datetime(['2022-03-31', '2021-04-07', '2021-05-03', '2023-03-09', '2020-03-18']),
    })
    k = to_signal_events(fake).set_index('event_id')
    assert set(k.index) == {'credit:a', 'credit:b', 'credit:e'}          # neutral row and CZR (not traded) are dropped
    assert k.loc['credit:a', 'strength'] == 1.0 and k.loc['credit:a', 'direction'] == -1
    assert k.loc['credit:b', 'strength'] == 0.5 and k.loc['credit:e', 'strength'] == 0.5
    # 17:00 New York on the event date, DST handled
    assert k.loc['credit:a', 'info_ts'] == pd.Timestamp('2022-03-31 21:00', tz='UTC')
    assert to_signal_events(fake.iloc[[2]]).columns.tolist() == K3_COLS        # empty input keeps the K3 columns


# ============================================================================ 3. timing against the opened sources
# Earliest publication time shown by an opened source (page metadata in sandbox/credit/_cache, read by this verifier).
SOURCE_PUBLIC_UTC = {
    'BYD-Moodys-20210318-outlook_up': '2021-03-18 21:35:06',     # Yahoo mirror of the Moody's release
    'RRR-Moodys-20210407-outlook_up': '2021-04-07 20:53:11',
    'WYNN-Moodys-20211216-downgrade': '2021-12-16 22:17:07',
    'BYD-Moodys-20220204-upgrade': '2022-02-04 18:15:06',
    'MGM-Moodys-20220331-downgrade': '2022-04-01 00:03:33',      # AGB article (Cbonds prints the agency date 2022-03-31)
    'WYNN-SP-20231116-upgrade': '2023-11-16 04:24:00',           # BondbloX article
    'WYNN-Moodys-20231212-outlook_up': '2023-12-12 22:43:47',    # IAG article
    'WYNN-Moodys-20241127-outlook_up': '2024-11-28 08:03:19',    # gamblingnews article (the only opened source)
}


def _first_open_at_or_after(t):
    from src.lib.calendar import next_trading_day, session_open_close
    d = t.tz_convert(NY).tz_localize(None).normalize()
    for _ in range(10):
        day = next_trading_day(d, include_self=True)
        o = session_open_close(day)[0].tz_convert('UTC')
        if o >= t:
            return o
        d = day + pd.Timedelta(days=1)
    raise AssertionError('no session found')


@needs_table
def test_info_ts_never_gives_a_tradable_session_before_the_source(k3):
    """The 17:00 ET stamp is up to ~45 min EARLIER than some sources (Moody's releases after 17:00 ET). That is harmless only
    if no regular session opens between info_ts and the source time; check it for every K3 row with a known time."""
    k = k3.assign(eid=k3['event_id'].str.replace('credit:', '', regex=False)).set_index('eid')
    for eid, pub in SOURCE_PUBLIC_UTC.items():
        if eid not in k.index:
            continue
        info, pub = k.loc[eid, 'info_ts'], pd.Timestamp(pub, tz='UTC')
        if info < pub:
            assert _first_open_at_or_after(info) >= pub, eid


@needs_table
@pytest.mark.xfail(strict=True, reason='KNOWN: WYNN-Moodys-20241127 is dated "article date minus one day; unconfirmed" -- '
                                       'its only opened source is public 2024-11-28 (ET). Fix the row (date or precision) '
                                       'and this test will XPASS -> remove the xfail.')
def test_no_day_row_dated_before_its_only_source(table):
    row = table.set_index('event_id').loc['WYNN-Moodys-20241127-outlook_up']
    pub_et_day = pd.Timestamp(SOURCE_PUBLIC_UTC['WYNN-Moodys-20241127-outlook_up'], tz='UTC').tz_convert(NY).normalize()
    assert row['date_precision'] != 'day' or row['event_date'] >= pub_et_day.tz_localize(None)


# ============================================================================ 4. event-study statistics
def _exact_signflip(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    ms = [abs((np.array(s) * x).mean()) for s in itertools.product([-1.0, 1.0], repeat=len(x))]
    return float(np.mean(np.array(ms) >= obs - 1e-15))


def _exact_updown(x, up):
    x, up = np.asarray(x, float), np.asarray(up, bool)
    k, n = up.sum(), len(x)
    obs = x[up].mean() - x[~up].mean()
    diffs = []
    for idx in itertools.combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        diffs.append(abs(x[m].mean() - x[~m].mean()))
    return obs, float(np.mean(np.array(diffs) >= abs(obs) - 1e-15))


def test_signflip_matches_exact_small_n(es):
    for x in ([0.03, 0.01, -0.005, 0.02, 0.015, -0.01, 0.04],
              [0.02, -0.03, 0.01, 0.005, -0.002, 0.012],
              [0.01, 0.02, 0.03, 0.04, 0.05]):          # n=5: smallest attainable p is 2/32 = 0.0625
        assert abs(es.signflip_p(x) - _exact_signflip(x)) < 0.015, x
    assert np.isnan(es.signflip_p([0.01, 0.02]))           # n < 3 -> no p


def test_updown_matches_exact_small_n(es):
    x = np.array([0.05, 0.03, 0.04, -0.02, -0.01, 0.00, -0.03])
    up = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    obs, p = es.updown_p(x, up)
    obs_e, p_e = _exact_updown(x, up)
    assert abs(obs - obs_e) < 1e-12 and abs(p - p_e) < 0.015


def test_bh_matches_hand_computation(es):
    p = np.array([0.01, 0.04, 0.03, 0.20, np.nan])
    # sorted 0.01, 0.03, 0.04, 0.20 (m=4): raw 0.04, 0.06, 0.0533, 0.20 -> monotone 0.04, 0.0533, 0.0533, 0.20
    q = es.bh_fdr(p)
    assert np.allclose(q[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.20]) and np.isnan(q[4])


def _fake_market(n_days=60):
    cal = pd.bdate_range('2021-01-04', periods=n_days)
    ab = pd.DataFrame(0.0, index=cal, columns=['MGM', 'WYNN', 'RRR', 'BYD', 'CZR', 'LVS'])
    spread = pd.Series(0.0, index=cal)
    return ab, spread, cal


def test_event_paths_day0_and_no_window_past_calendar(es):
    ab, spread, cal = _fake_market()
    ev = pd.DataFrame({'event_id': ['wkend', 'late', 'early'], 'stock': ['MGM', 'MGM', 'MGM'], 'agency': 'SP',
                       'action': 'downgrade', 'direction': -1,
                       'event_date': [pd.Timestamp('2021-01-16'),           # Saturday -> day 0 = Monday 2021-01-18
                                      cal[-10], cal[2]]})                   # +20 runs off the end / -5 before the start
    rows = es.event_paths(ev, ab, spread, cal)
    assert [r['event_id'] for r in rows] == ['wkend']
    assert rows[0]['day0'] == pd.Timestamp('2021-01-18')
    assert len(rows[0]['own']) == es.PRE + es.POST + 1


def test_spread_sign_for_hedge_name_downgrade(es):
    """A downgrade of RRR (hedge leg) should RAISE MGM+WYNN minus RRR+BYD: a +1% spread day must count as +1% signed."""
    ab, spread, cal = _fake_market()
    day0 = cal[20]
    spread.loc[day0] = 0.01
    ev = pd.DataFrame({'event_id': ['r1', 'r2', 'r3'], 'stock': ['RRR', 'RRR', 'RRR'], 'agency': 'SP',
                       'action': 'downgrade', 'direction': -1, 'event_date': [day0] * 3})
    rows = es.event_paths(ev, ab, spread, cal)
    out = []
    es.summarise(rows, 'fake', out)
    res = pd.DataFrame(out).set_index(['target', 'window'])
    assert abs(res.loc[('spread', 'day0'), 'mean_signed_pct'] - 1.0) < 1e-9
    # and for a core name (MGM) downgrade the same +1% spread day is AGAINST the news
    ev2 = ev.assign(stock='MGM')
    out2 = []
    es.summarise(es.event_paths(ev2, ab, spread, cal), 'fake', out2)
    res2 = pd.DataFrame(out2).set_index(['target', 'window'])
    assert abs(res2.loc[('spread', 'day0'), 'mean_signed_pct'] + 1.0) < 1e-9


def test_saved_summary_matches_report_headline():
    """REPORT.md headline numbers come from event_study_summary.csv (rating changes, own stock)."""
    s = pd.read_csv(CREDIT / 'event_study_summary.csv').set_index(['sample', 'target', 'window'])
    a = s.loc[('rating_changes|all', 'own', 'd0_d1')]
    assert a['n'] == 14 and round(a['mean_signed_pct'], 1) == -1.0
    b = s.loc[('rating_changes|no_covid', 'own', 'd0_d1')]
    assert b['n'] == 10 and round(b['se_pct'], 1) == 1.5
    assert int((s['p_signflip'] < 0.05).sum()) == 5 and s['p_signflip'].notna().sum() == 192
    assert s['q_bh_all_tests'].min() > 0.8
