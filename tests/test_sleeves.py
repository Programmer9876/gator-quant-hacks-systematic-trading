"""
test_sleeves.py -- tests for src/lib/sleeves.py (Sleeves A/B/C Trade-list builders).

All synthetic data: no real data/*.csv is read by these tests except for a monkeypatched copy
of corporate_events.csv in test_mgm_bid_overlap_flag_is_set_from_corporate_events, and even
test_sleeve_builders_integrate_with_the_real_engine uses only an injected synthetic PriceStore
(no data/raw files). Release-calendar dates are generated here with the EXACT same formulas
src/step0e_release_dates.py uses (roll_forward == next_trading_day(..., include_self=True)) so
the fixtures are representative of the real data/model_data.csv shape.

Run:  python -m pytest tests/test_sleeves.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DEV_END, TZ
from src.lib import calendar as calendar_lib
from src.lib import sleeves
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore
from src.lib.signals import expanding_z, size_from_z

from src.lib.sleeves import (
    DEFAULT_PARAMS,
    DEV_END_MONTH,
    PLANNED_COLUMNS,
    build_all_sleeves,
    build_sleeve_A,
    build_sleeve_B,
    build_sleeve_C,
    summarize_counts,
    trades_to_planned_df,
    write_planned_tables,
)

@pytest.fixture(autouse=True, scope="module")
def _legacy_d4_mask_and_as_implemented_control():
    """These hand-rule tests describe the pre-audit builders: D4 covid_flag mask + B's control of month t as implemented.
    The audit fixes (D47 public-date control, D48 policy mask = the new DEFAULT_PARAMS) are tested in
    tests/test_engine_d47_d48.py, so this module pins the two defaults back for its own cases."""
    from src.lib import sleeves as _sl
    mp = pytest.MonkeyPatch()
    mp.setitem(_sl.DEFAULT_PARAMS, "regime", "d4_old")
    mp.setitem(_sl.DEFAULT_PARAMS, "control_timing", "as_implemented")
    yield
    mp.undo()



# =============================================================================================
# Fixture helpers -- build a small, realistic model_data-shaped DataFrame without touching disk.
# =============================================================================================
def _roll_forward(d) -> pd.Timestamp:
    """Smallest NYSE session >= d -- same semantics as step0e_release_dates.roll_forward."""
    return pd.Timestamp(calendar_lib.next_trading_day(d, include_self=True))


def _release_dates_for(month_str: str, ngcb_lag_days: int = 27):
    """Reproduce src/step0e_release_dates.build_release_calendar's four date formulas for one
    data month, so fixtures built here look exactly like real data/model_data.csv rows."""
    period = pd.Period(month_str, freq="M")
    t1 = period + 1
    opsnet_public = _roll_forward(pd.Timestamp(year=t1.year, month=t1.month, day=20))
    first_of_t1 = calendar_lib.trading_days(
        pd.Timestamp(year=t1.year, month=t1.month, day=1),
        pd.Timestamp(year=t1.year, month=t1.month, day=1) + pd.Timedelta(days=10),
    )[0]
    tfmsc_live_public = pd.Timestamp(first_of_t1)
    month_end_t = period.to_timestamp(how="end").normalize()
    tfmsc_conservative_public = _roll_forward(month_end_t + pd.Timedelta(days=31))
    ngcb_public = _roll_forward(month_end_t + pd.Timedelta(days=ngcb_lag_days))
    return opsnet_public, tfmsc_live_public, tfmsc_conservative_public, ngcb_public


def make_md(start="2016-01", n_months=24, seed=123, covid_months=(), ngcb_lag_days=27) -> pd.DataFrame:
    """A model_data.csv-shaped DataFrame: month, the 3 aviation signals + hold_luck, covid_flag,
    and the 4 release-calendar date columns, all built with the real formulas above."""
    months = pd.period_range(start, periods=n_months, freq="M").strftime("%Y-%m").tolist()
    rng = np.random.default_rng(seed)
    excess_natl = rng.normal(0.0, 3.0, n_months)
    longrange_excess_natl = rng.normal(0.0, 5.0, n_months)
    lr_share_chg = rng.normal(0.0, 0.01, n_months)
    hold_luck = rng.normal(0.0, 0.02, n_months)
    covid_flag = [1 if m in covid_months else 0 for m in months]

    rows = []
    for i, m in enumerate(months):
        lag = ngcb_lag_days[i] if isinstance(ngcb_lag_days, (list, tuple, np.ndarray)) else ngcb_lag_days
        opub, tlive, tcons, npub = _release_dates_for(m, ngcb_lag_days=lag)
        rows.append({
            "month": m, "excess_natl": excess_natl[i], "longrange_excess_natl": longrange_excess_natl[i],
            "lr_share_chg": lr_share_chg[i], "hold_luck": hold_luck[i], "covid_flag": covid_flag[i],
            "opsnet_public": opub, "tfmsc_live_public": tlive,
            "tfmsc_conservative_public": tcons, "ngcb_public": npub,
        })
    return pd.DataFrame(rows)


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=TZ)


# =============================================================================================
# Sleeve A
# =============================================================================================
def test_sleeve_A_fields_match_independent_z_and_timing_rule():
    md = make_md()
    trades = build_sleeve_A(md)
    assert trades, "expected at least one Sleeve A trade from a 24-month non-COVID fixture"

    raw = pd.Series(md["excess_natl"].to_numpy(), index=md["month"].to_numpy())
    covid = pd.Series(md["covid_flag"].to_numpy(), index=md["month"].to_numpy())
    z_ref = expanding_z(raw, min_periods=12, exclude=covid, past_only=True)

    by_month = {tr.signal_month: tr for tr in trades}
    md_idx = md.set_index("month")
    for month, tr in by_month.items():
        assert tr.sleeve == "A"
        z_t = z_ref.loc[month]
        assert tr.meta["z"] == pytest.approx(float(z_t), rel=1e-12)
        assert tr.weight == pytest.approx(float(size_from_z(z_t, cap=2.0)), rel=1e-12)
        assert tr.meta["raw_signal"] == pytest.approx(float(md_idx.loc[month, "excess_natl"]))

        opsnet_pub = md_idx.loc[month, "opsnet_public"]
        ngcb_pub = md_idx.loc[month, "ngcb_public"]
        expected_info = pd.Timestamp(f"{opsnet_pub.date()} 17:00", tz=TZ)
        expected_entry = calendar_lib.next_trading_day(opsnet_pub, include_self=False)
        expected_exit = calendar_lib.next_trading_day(ngcb_pub, include_self=False)
        assert tr.info_ts == expected_info
        assert tr.meta["entry_session"] == expected_entry
        assert tr.exit_rule == ("close_on", expected_exit)
        assert tr.meta["exit_session"] == expected_exit

    # No NaN-z month, no COVID month, and nothing outside the fixture's months ever appears.
    assert set(by_month).issubset(set(md["month"]))
    assert not (set(by_month) & set(md.loc[md["covid_flag"] == 1, "month"]))


def test_sleeve_A_skip_reasons_covid_and_z_nan():
    md = make_md(start="2015-01", n_months=30, covid_months=["2017-01", "2017-02", "2017-03"])
    skip_log = []
    trades = build_sleeve_A(md, skip_log=skip_log)
    months_with_trades = {tr.signal_month for tr in trades}

    # First 12 months can never have a valid z (not enough history yet), regardless of COVID.
    early_months = set(md["month"].iloc[:12])
    assert not (early_months & months_with_trades)
    reasons = {(r["signal_month"], r["reason"]) for r in skip_log}
    for m in early_months:
        assert (m, "z_nan") in reasons

    # COVID months are skipped as "covid_month" and never appear as trades, even once they'd
    # otherwise have enough history.
    for m in ("2017-01", "2017-02", "2017-03"):
        assert m not in months_with_trades
        assert (m, "covid_month") in reasons


def test_sleeve_A_skips_exit_before_or_equal_entry():
    """Engineer one month whose NGCB release lands BEFORE the OPSNET release (ngcb_lag_days=1
    instead of the usual ~27) so the Sleeve-A exit session is not after the entry session."""
    lags = [27] * 13
    lags[12] = 1  # the 13th month (first one with a valid z) gets an absurdly early NGCB date
    md = make_md(start="2016-01", n_months=13, ngcb_lag_days=lags)
    target_month = md["month"].iloc[12]
    skip_log = []
    trades = build_sleeve_A(md, skip_log=skip_log)
    assert target_month not in {tr.signal_month for tr in trades}
    assert (target_month, "exit_before_entry") in {(r["signal_month"], r["reason"]) for r in skip_log}


def test_sleeve_A_skips_missing_release_date():
    md = make_md(start="2016-01", n_months=13)
    target_month = md["month"].iloc[12]
    md.loc[md["month"] == target_month, "ngcb_public"] = pd.NaT
    skip_log = []
    trades = build_sleeve_A(md, skip_log=skip_log)
    assert target_month not in {tr.signal_month for tr in trades}
    assert (target_month, "missing_release_date") in {(r["signal_month"], r["reason"]) for r in skip_log}


def test_sleeve_A_timing_param_optimistic_and_conservative():
    md = make_md(start="2016-01", n_months=13)
    month = md["month"].iloc[12]
    opsnet_pub = md.set_index("month").loc[month, "opsnet_public"]

    base = {tr.signal_month: tr for tr in build_sleeve_A(md, params={"timing": "base"})}[month]
    opt = {tr.signal_month: tr for tr in build_sleeve_A(md, params={"timing": "optimistic"})}[month]
    cons = {tr.signal_month: tr for tr in build_sleeve_A(md, params={"timing": "conservative"})}[month]

    assert base.info_ts == pd.Timestamp(f"{opsnet_pub.date()} 17:00", tz=TZ)
    assert opt.info_ts == pd.Timestamp(f"{opsnet_pub.date()} 09:30", tz=TZ)
    assert opt.meta["entry_session"] == opsnet_pub

    nxt = calendar_lib.next_trading_day(opsnet_pub, include_self=False)
    assert cons.info_ts == pd.Timestamp(f"{nxt.date()} 10:00", tz=TZ)
    assert cons.meta["entry_session"] == nxt

    with pytest.raises(ValueError):
        build_sleeve_A(md, params={"timing": "bogus"})


# =============================================================================================
# Sleeve B
# =============================================================================================
def test_sleeve_B_live_vs_conservative_timing():
    md = make_md()
    live = build_sleeve_B(md, version="live", signal="longrange_excess_natl")
    cons = build_sleeve_B(md, version="conservative", signal="longrange_excess_natl")
    md_idx = md.set_index("month")

    assert live, "expected at least one live-version Sleeve B trade"
    for tr in live:
        tlive = md_idx.loc[tr.signal_month, "tfmsc_live_public"]
        assert tr.info_ts == pd.Timestamp(f"{tlive.date()} 09:30", tz=TZ)
        assert tr.meta["entry_session"] == tlive

    for tr in cons:
        tcons = md_idx.loc[tr.signal_month, "tfmsc_conservative_public"]
        assert tr.info_ts == pd.Timestamp(f"{tcons.date()} 17:00", tz=TZ)
        assert tr.meta["entry_session"] == calendar_lib.next_trading_day(tcons, include_self=False)

    # HANDOFF.md / docs/DECISIONS.md: TFMSC data "up to 31 days after month end (too late live)".
    # tfmsc_conservative_public (month-end + 31d) is reliably later than ngcb_public (month-end +
    # ~27d by default here, matching the real release_calendar.csv pattern), so the conservative
    # version's exit (next session after ngcb_public) should end up skipped as "exit_before_entry"
    # far more often than it produces a trade -- this documents the real finding, it is not a bug.
    assert len(cons) < len(live)


def test_sleeve_B_signal_choice_and_validation():
    md = make_md()
    by_signal = {
        sig: {tr.signal_month: tr for tr in build_sleeve_B(md, version="live", signal=sig)}
        for sig in ("longrange_excess_natl", "lr_share_chg")
    }
    common = set(by_signal["longrange_excess_natl"]) & set(by_signal["lr_share_chg"])
    assert common, "expected overlapping valid months between the two signal choices"
    for m in common:
        a = by_signal["longrange_excess_natl"][m]
        b = by_signal["lr_share_chg"][m]
        assert a.meta["raw_signal"] != pytest.approx(b.meta["raw_signal"])

    with pytest.raises(ValueError):
        build_sleeve_B(md, version="bogus")
    with pytest.raises(ValueError):
        build_sleeve_B(md, signal="bogus")


# =============================================================================================
# Sleeve C
# =============================================================================================
def _make_threshold_fixture():
    """24 months with hold_luck engineered so index 15 ("flat", |z|<1, no trade), index 20
    ("long", z << -1) and index 22 ("short", z >> +1) are unambiguous once computed as an
    expanding z-score -- verified against the real src.lib.signals.expanding_z before use."""
    md = make_md(start="2016-01", n_months=24, seed=7)
    hold = md["hold_luck"].to_numpy().copy()
    hold[15] = hold[:15].mean()                                    # forces z_15 ~= 0
    hold[20] = hold[:20].mean() - 10 * hold[:20].std(ddof=1)        # forces z_20 << -1
    hold[22] = hold[:22].mean() + 10 * hold[:22].std(ddof=1)        # forces z_22 >> +1
    md["hold_luck"] = hold

    covid = pd.Series(0, index=md["month"])
    z_ref = expanding_z(pd.Series(hold, index=md["month"].to_numpy()), min_periods=12,
                         exclude=covid, past_only=True)
    assert abs(z_ref.iloc[15]) < 1.0, "fixture bug: expected a flat (no-signal) month at index 15"
    assert z_ref.iloc[20] < -1.0, "fixture bug: expected a long signal at index 20"
    assert z_ref.iloc[22] > 1.0, "fixture bug: expected a short signal at index 22"
    return md, z_ref


def test_sleeve_C_threshold_positions_and_no_trade_when_flat():
    md, z_ref = _make_threshold_fixture()
    flat_month, long_month, short_month = md["month"].iloc[15], md["month"].iloc[20], md["month"].iloc[22]

    skip_log = []
    trades = build_sleeve_C(md, hold_days=20, skip_log=skip_log)
    by_month = {tr.signal_month: tr for tr in trades}

    assert flat_month not in by_month
    assert (flat_month, "no_signal") in {(r["signal_month"], r["reason"]) for r in skip_log}

    assert by_month[long_month].weight == 1.0
    assert by_month[short_month].weight == -1.0
    for m in (long_month, short_month):
        assert by_month[m].exit_rule == ("hold_days", 20)
        assert by_month[m].meta["exit_session"] == calendar_lib.shift_trading_days(
            by_month[m].meta["entry_session"], 20
        )


def test_sleeve_C_hold_days_changes_exit_but_not_entry_or_weight():
    md, _ = _make_threshold_fixture()
    long_month = md["month"].iloc[20]
    t20 = {tr.signal_month: tr for tr in build_sleeve_C(md, hold_days=20)}[long_month]
    t5 = {tr.signal_month: tr for tr in build_sleeve_C(md, hold_days=5)}[long_month]

    assert t20.info_ts == t5.info_ts
    assert t20.meta["entry_session"] == t5.meta["entry_session"]
    assert t20.weight == t5.weight == 1.0
    assert t20.exit_rule == ("hold_days", 20)
    assert t5.exit_rule == ("hold_days", 5)
    assert t5.meta["exit_session"] < t20.meta["exit_session"]

    with pytest.raises(ValueError):
        build_sleeve_C(md, hold_days=0)
    with pytest.raises(ValueError):
        build_sleeve_C(md, hold_days=-5)


# =============================================================================================
# RULES: development sample only (never even read a 2025+ signal month)
# =============================================================================================
def test_dev_sample_never_uses_or_is_affected_by_post_2024_12_rows():
    md = make_md(start="2023-01", n_months=30)  # 2023-01 .. 2025-06
    dev_end_month = pd.Timestamp(DEV_END).strftime("%Y-%m")
    assert dev_end_month == "2024-12"

    trades = build_sleeve_A(md)
    assert trades
    assert all(tr.signal_month <= dev_end_month for tr in trades)
    assert any(m > dev_end_month for m in md["month"]), "fixture sanity: some rows ARE post-dev"

    # Scrambling every post-dev row (including the dates, which would otherwise NaN out or
    # explode the proxy-session computation) must not change a single dev-sample trade.
    corrupted = md.copy()
    post = corrupted["month"] > dev_end_month
    corrupted.loc[post, ["excess_natl", "longrange_excess_natl", "lr_share_chg", "hold_luck"]] = 1e9
    corrupted.loc[post, ["opsnet_public", "ngcb_public"]] = pd.NaT
    trades2 = build_sleeve_A(corrupted)
    assert [(tr.signal_month, tr.weight, tr.info_ts) for tr in trades] == \
           [(tr.signal_month, tr.weight, tr.info_ts) for tr in trades2]


# =============================================================================================
# RULES: dev sample = trades ENTERING <= 2024-12-31, not just signal month <= 2024-12
# (review finding: signal-month truncation alone let a December signal month's trade enter in
# the following January -- a holdout-period entry inside a table labelled "dev only")
# =============================================================================================
def test_entry_sessions_dev_only():
    """ANALYSIS_PLAN line 3 / ENGINE_SPEC "dev = entry date <= config.DEV_END": a December signal
    month's release dates land in the following January, so `_dev_slice`'s signal-month filter
    alone is not enough to keep a 'dev-only' trade list holdout-free. Every builder must also drop
    any trade whose (proxy) entry session falls after DEV_END ("entry_after_dev_end")."""
    md = make_md(start="2023-01", n_months=24)  # 2023-01 .. 2024-12
    dev_end = pd.Timestamp(DEV_END)
    last_month = md["month"].iloc[-1]
    assert last_month == "2024-12"

    skip_log = []
    trades_a = build_sleeve_A(md, skip_log=skip_log)
    trades_b = build_sleeve_B(md, skip_log=skip_log)
    trades_c20 = build_sleeve_C(md, hold_days=20, skip_log=skip_log)

    for trades in (trades_a, trades_b, trades_c20):
        assert all(tr.meta["entry_session"] <= dev_end for tr in trades), \
            "a 'dev-only' trade's entry session fell in the 2025 holdout period"

    # December's own release dates land in January -- A/B (live) must drop it, not silently
    # include a holdout-entry trade.
    assert last_month not in {tr.signal_month for tr in trades_a}
    assert last_month not in {tr.signal_month for tr in trades_b}
    reasons = {(r["sleeve"], r["signal_month"], r["reason"]) for r in skip_log}
    assert ("A", last_month, "entry_after_dev_end") in reasons
    assert ("B", last_month, "entry_after_dev_end") in reasons


# =============================================================================================
# Binding decision D20 ("dev = WHOLE window <= DEV_END", supersedes D8 / the old entry-only rule)
# docs/DECISIONS.md D20; notes/ANALYSIS_PLAN.md "DEV/HOLDOUT BOUNDARY"; notes/ENGINE_SPEC.md
# item 6 -- all written just before this module's prior version, which only checked the ENTRY
# session (`entry_after_dev_end`). An entry <= DEV_END is NOT sufficient: a trade whose EXIT
# session lands in 2025 still uses a 2025 price and must be dropped too, reason "straddles_holdout".
# =============================================================================================
def test_whole_window_dev_only_D20_entry_ok_but_exit_in_holdout_is_dropped_AB():
    """Sleeves A/B: construct a signal month whose (proxy) ENTRY session (opsnet/tfmsc-anchored)
    is <= DEV_END but whose ngcb-anchored EXIT session is not (by lengthening just that one
    month's NGCB lag) -- A and B must drop it as 'straddles_holdout', not silently keep a
    dev-labelled trade that prices off 2025 data, and must NOT relabel it 'entry_after_dev_end'
    (that reason is for when the ENTRY itself is too late, a different D20 failure mode)."""
    n_months = 24  # 2023-01 .. 2024-12
    lags = [27] * n_months
    nov_idx = n_months - 2  # "2024-11"
    lags[nov_idx] = 32  # pushes ngcb_public(2024-11) from 2024-12-27 to 2025-01-02
    md = make_md(start="2023-01", n_months=n_months, ngcb_lag_days=lags)
    nov_month = md["month"].iloc[nov_idx]
    assert nov_month == "2024-11"
    dev_end = pd.Timestamp(DEV_END)

    # Sanity: this fixture really does produce an entry-ok-but-exit-in-holdout window.
    nov_row = md.loc[md["month"] == nov_month].iloc[0]
    assert pd.Timestamp(nov_row["opsnet_public"]) <= dev_end
    assert pd.Timestamp(nov_row["ngcb_public"]) > dev_end

    skip_log = []
    trades_a = build_sleeve_A(md, skip_log=skip_log)
    trades_b = build_sleeve_B(md, skip_log=skip_log)

    for trades in (trades_a, trades_b):
        assert nov_month not in {tr.signal_month for tr in trades}
        assert all(tr.meta["exit_session"] <= dev_end for tr in trades), \
            "a 'dev-only' trade's exit session landed in the 2025 holdout period (D20)"

    reasons = {(r["sleeve"], r["variant"], r["signal_month"], r["reason"]) for r in skip_log}
    assert ("A", "base", nov_month, "straddles_holdout") in reasons
    assert ("B", "live_longrange_excess_natl", nov_month, "straddles_holdout") in reasons
    # D20's "straddles_holdout" is a DIFFERENT reason than the entry-only D8 check -- this month's
    # entry itself never triggers "entry_after_dev_end" (only its exit is the problem).
    assert ("A", "base", nov_month, "entry_after_dev_end") not in reasons
    assert ("B", "live_longrange_excess_natl", nov_month, "entry_after_dev_end") not in reasons


def test_whole_window_dev_only_D20_hold_days_window_straddles_C():
    """Sleeve C: with the ordinary (un-engineered) release-calendar lag, a November signal
    month's entry (ngcb-anchored) is itself <= DEV_END, but its hold_days exit shift (20 or 5
    trading sessions later) lands in January 2025 -- this is a regression check that D20 (whole
    window), not just the entry-only D8 rule, also governs sleeve C's hold_days exit."""
    md = make_md(start="2023-01", n_months=24)  # 2023-01 .. 2024-12; default ngcb_lag_days=27
    nov_month = md["month"].iloc[-2]
    assert nov_month == "2024-11"
    dev_end = pd.Timestamp(DEV_END)

    skip_log = []
    trades_c20 = build_sleeve_C(md, hold_days=20, skip_log=skip_log)
    trades_c5 = build_sleeve_C(md, hold_days=5, skip_log=skip_log)

    for trades in (trades_c20, trades_c5):
        assert nov_month not in {tr.signal_month for tr in trades}
        assert all(tr.meta["exit_session"] <= dev_end for tr in trades), \
            "a 'dev-only' C trade's hold_days exit landed in the 2025 holdout period (D20)"

    reasons = {(r["sleeve"], r["variant"], r["signal_month"], r["reason"]) for r in skip_log}
    assert ("C", "hold20", nov_month, "straddles_holdout") in reasons
    assert ("C", "hold5", nov_month, "straddles_holdout") in reasons
    assert ("C", "hold20", nov_month, "entry_after_dev_end") not in reasons
    assert ("C", "hold5", nov_month, "entry_after_dev_end") not in reasons


def test_straddles_holdout_is_distinct_from_entry_after_dev_end():
    """A signal month whose (proxy) ENTRY is itself after DEV_END (e.g. December) must still be
    reported as 'entry_after_dev_end', not relabelled 'straddles_holdout' -- the two reasons cover
    different D20 failure modes (entry too late vs. exit too late) and must not collide."""
    md = make_md(start="2023-01", n_months=24)  # 2023-01 .. 2024-12; default lag=27
    dec_month = md["month"].iloc[-1]
    assert dec_month == "2024-12"

    skip_log = []
    build_sleeve_A(md, skip_log=skip_log)
    build_sleeve_B(md, skip_log=skip_log)
    reasons = {(r["sleeve"], r["signal_month"], r["reason"]) for r in skip_log}
    assert ("A", dec_month, "entry_after_dev_end") in reasons
    assert ("A", dec_month, "straddles_holdout") not in reasons
    assert ("B", dec_month, "entry_after_dev_end") in reasons
    assert ("B", dec_month, "straddles_holdout") not in reasons


# =============================================================================================
# Owner binding decision D19.5 ("weight-0 signals are not trades")
# =============================================================================================
def test_exact_zero_z_is_not_emitted_as_trade():
    """docs/DECISIONS.md D19.5: 'weight-0 signals are not trades'. Engineer a month whose raw
    signal exactly equals its own trailing (pre-month) running mean, so expanding_z returns an
    exact 0.0 and size_from_z(0.0, cap=...) == 0.0 too -- Sleeves A and B must skip that month
    ('zero_weight'), never emit a Trade with weight=0.0."""
    md = make_md(start="2016-01", n_months=13)
    i = 12  # first month with enough history (min_periods=12) for a defined z
    target_month = md["month"].iloc[i]

    def _force_exact_zero_z(col: str) -> None:
        vals = md[col].to_numpy().copy()
        vals[i] = np.cumsum(vals[:i])[-1] / i  # identical running-mean arithmetic to expanding_z
        md[col] = vals

    _force_exact_zero_z("excess_natl")
    _force_exact_zero_z("longrange_excess_natl")

    covid = pd.Series(md["covid_flag"].to_numpy(), index=md["month"].to_numpy())
    for col in ("excess_natl", "longrange_excess_natl"):
        raw = pd.Series(md[col].to_numpy(), index=md["month"].to_numpy())
        z_ref = expanding_z(raw, min_periods=12, exclude=covid, past_only=True)
        assert z_ref.loc[target_month] == 0.0, f"fixture bug: expected an exact zero z for {col}"
    assert size_from_z(0.0, cap=2.0) == 0.0

    skip_log = []
    trades_a = build_sleeve_A(md, skip_log=skip_log)
    trades_b = build_sleeve_B(md, skip_log=skip_log)

    assert target_month not in {tr.signal_month for tr in trades_a}
    assert target_month not in {tr.signal_month for tr in trades_b}
    assert not any(tr.weight == 0.0 for tr in trades_a + trades_b)
    reasons = {(r["sleeve"], r["signal_month"], r["reason"]) for r in skip_log}
    assert ("A", target_month, "zero_weight") in reasons
    assert ("B", target_month, "zero_weight") in reasons


# =============================================================================================
# MGM-bid overlap flag
# =============================================================================================
def test_mgm_bid_overlap_flag_is_set_from_corporate_events(tmp_path, monkeypatch):
    md = make_md(start="2016-01", n_months=24)
    trades = build_sleeve_A(md)
    assert len(trades) >= 2

    overlapping = trades[0]
    far_away = trades[-1]
    bid_start = overlapping.meta["entry_session"] - pd.Timedelta(days=2)
    bid_end = overlapping.meta["exit_session"] + pd.Timedelta(days=2)
    assert bid_end < far_away.meta["entry_session"], "fixture sanity: need two well-separated trades"

    events = pd.DataFrame([{
        "ticker": "MGM", "event": "test bid", "start_date": bid_start.date().isoformat(),
        "end_date": bid_end.date().isoformat(), "exclude_flag": 1, "note": "", "source": "",
    }, {
        # a non-MGM, and a flag-0 MGM row covering `far_away` too -- neither should ever match.
        "ticker": "WYNN", "event": "irrelevant", "start_date": "2000-01-01", "end_date": "",
        "exclude_flag": 1, "note": "", "source": "",
    }])
    csv_path = tmp_path / "corporate_events.csv"
    events.to_csv(csv_path, index=False)
    monkeypatch.setattr(sleeves, "CORPORATE_EVENTS_CSV", csv_path)

    trades2 = build_sleeve_A(md)
    flagged = {tr.signal_month: tr.meta["flags"]["mgm_bid_overlap"] for tr in trades2}
    assert flagged[overlapping.signal_month] is True
    assert flagged[far_away.signal_month] is False


# =============================================================================================
# Planned-trades table / CSV writer / orchestration
# =============================================================================================
def test_trades_to_planned_df_schema_and_values():
    md = make_md()
    trades = build_sleeve_A(md)
    df = trades_to_planned_df(trades)
    assert list(df.columns) == PLANNED_COLUMNS
    assert len(df) == len(trades)
    assert (df["weight"].abs() <= 2.0 + 1e-9).all()
    assert df["sleeve"].eq("A").all()
    assert df["covid_flag"].eq(0).all()
    # no return/PnL-shaped column snuck in
    assert not any("ret" in c or "pnl" in c for c in df.columns)


def test_build_all_sleeves_and_write_planned_tables(tmp_path):
    md = make_md(start="2016-01", n_months=24)
    trades_by_key, skip_log = build_all_sleeves(md)
    assert set(trades_by_key) == {"A", "B_live", "B_cons", "B_lrshare", "C20", "C5"}
    assert skip_log and all({"sleeve", "variant", "signal_month", "reason"} <= set(r) for r in skip_log)

    paths = write_planned_tables(trades_by_key, out_dir=tmp_path)
    assert set(paths) == set(trades_by_key)
    for key, path in paths.items():
        assert path.exists() and path.name == f"trades_planned_{key}.csv"
        df = pd.read_csv(path)
        assert list(df.columns) == PLANNED_COLUMNS
        assert len(df) == len(trades_by_key[key])

    # C20 and C5 hold the same signal months (same threshold crossings) with different exits.
    c20 = pd.read_csv(paths["C20"]).set_index("signal_month")["exit_session"]
    c5 = pd.read_csv(paths["C5"]).set_index("signal_month")["exit_session"]
    assert set(c20.index) == set(c5.index)
    assert (c20.index.map(lambda m: c20[m] != c5[m])).all() if len(c20) else True

    counts, skips = summarize_counts(trades_by_key, skip_log)
    assert {"key", "year", "n_trades"} <= set(counts.columns)
    assert {"sleeve", "variant", "reason", "n_skipped"} <= set(skips.columns)
    assert counts["n_trades"].sum() == sum(len(t) for t in trades_by_key.values())
    assert skips["n_skipped"].sum() == len(skip_log)


def test_default_params_not_mutated_by_callers():
    """params={} merges over a COPY of DEFAULT_PARAMS -- callers must not be able to corrupt the
    shared default dict for every subsequent call."""
    before = dict(DEFAULT_PARAMS)
    md = make_md(start="2016-01", n_months=13)
    build_sleeve_A(md, params={"z_cap": 999.0})
    assert DEFAULT_PARAMS == before


# =============================================================================================
# Integration: the Trade objects this module builds actually run through the real engine.
# =============================================================================================
def test_sleeve_builders_integrate_with_the_real_engine():
    md = make_md(start="2016-01", n_months=24)
    trades = build_sleeve_A(md)
    assert trades

    all_sessions = [tr.meta["entry_session"] for tr in trades] + [tr.meta["exit_session"] for tr in trades]
    start = min(all_sessions) - pd.Timedelta(days=130)   # cushion for 60-session sigma/ADV lookback
    end = max(all_sessions) + pd.Timedelta(days=5)
    days = calendar_lib.trading_days(start, end)

    rng = np.random.default_rng(0)
    rows = []
    for k, sym in enumerate(["MGM", "WYNN", "RRR", "BYD"]):
        px = 50.0 + 20.0 * k
        for d in days:
            px = px * (1 + rng.normal(0.0002, 0.015))
            rows.append({"date": d, "ticker": sym, "open": px, "high": px * 1.004, "low": px * 0.996,
                         "close": px, "adj_close": px, "volume": 2_000_000.0,
                         "dollar_volume": 2_000_000.0 * px})
    daily = pd.DataFrame(rows)
    prices = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")

    result = run_trades(trades, legs, prices, CostModel(), sample="dev")
    assert len(result.trades) == len(trades)
    assert (result.trades["skipped_reason"] == "").all(), result.trades["skipped_reason"].value_counts()
    assert result.trades["d0"].notna().all()
    assert (result.trades["d1"] > result.trades["d0"]).all()
    assert not result.daily.empty
