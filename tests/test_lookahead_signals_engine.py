"""
Look-ahead audit, lens "signals_engine" (results/lookahead_audit/signals_engine.md).

Read-only checks of src/lib/signals.py, src/lib/sleeves.py, src/lib/engine.py (via the sleeves' Trade
lists), src/step0h_build_model_data.py's flags and data/model_data.csv on the REAL development data.

Normal tests confirm no-look-ahead properties that hold today. Tests marked
xfail(strict=True, reason="LA-signals_engine-<n>: ...") demonstrate a finding: they fail on purpose
today and will start "passing unexpectedly" (and so turn the suite red) once the finding is fixed, at
which point the marker should be removed.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import COVID_END, COVID_START, DATA, DEV_END, TZ
from src.lib import sleeves as S
from src.lib.signals import expanding_z

MD_PATH = DATA / "model_data.csv"
REGIME_MONTHLY = DATA / "regime" / "regime_monthly.csv"

pytestmark = pytest.mark.skipif(not MD_PATH.exists(), reason="needs data/model_data.csv")

DEV_END_TS = pd.Timestamp(DEV_END)
PUB_COLS = ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public")


# --------------------------------------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def md():
    return S._dev_slice(pd.read_csv(MD_PATH))


@pytest.fixture(scope="module")
def planned(md):
    trades, skips = S.build_all_sleeves(md)
    return trades, skips


def _row(md, month):
    return md.loc[md["month"] == month].iloc[0]


def _info_date(trade):
    return trade.info_ts.tz_convert(TZ).tz_localize(None).normalize()


# ------------------------------------------------------------------- (2) decision time vs public time
def test_sleeve_A_decision_is_at_or_after_opsnet_public_and_entry_strictly_later(planned, md):
    for t in planned[0]["A"]:
        r = _row(md, t.signal_month)
        assert _info_date(t) == r["opsnet_public"].normalize()
        assert t.info_ts.hour == 17  # D3: unknown release time -> 17:00 ET, after the close
        assert pd.Timestamp(t.meta["entry_session"]) > r["opsnet_public"]
        assert pd.Timestamp(t.meta["exit_session"]) > pd.Timestamp(t.meta["entry_session"])


def test_sleeve_C_decision_is_at_or_after_ngcb_public_and_entry_strictly_later(planned, md):
    for key in ("C20", "C5"):
        for t in planned[0][key]:
            r = _row(md, t.signal_month)
            assert _info_date(t) == r["ngcb_public"].normalize() and t.info_ts.hour == 17
            assert pd.Timestamp(t.meta["entry_session"]) > r["ngcb_public"]


def test_sleeve_B_conservative_waits_for_both_of_its_inputs(planned, md):
    """longrange_excess_natl = TFMSC longrange_yoy - OPSNET natl_control_yoy: the conservative version's
    decision time (tfmsc_conservative_public) is after BOTH sources' public dates in every dev month."""
    for t in planned[0]["B_cons"]:
        r = _row(md, t.signal_month)
        assert _info_date(t) >= r["tfmsc_conservative_public"].normalize()
        assert _info_date(t) >= r["opsnet_public"].normalize()


def test_B_live_decision_is_not_before_the_opsnet_national_control_it_uses_is_public(planned, md):
    """FX-E1 / D47 (was strict xfail LA-signals_engine-1): B_live's signal subtracts the latest national control
    ALREADY PUBLISHED (meta['control_month'], usually t-1), so at its 09:30 decision that OPSNET release (17:00 ET on
    opsnet_public(control_month)) is out - and no control newer than t-1 is used."""
    early, lags = [], []
    for t in planned[0]["B_live"]:
        cm = t.meta["control_month"]
        r = _row(md, cm)
        if t.info_ts < pd.Timestamp(f"{r['opsnet_public'].date()} 17:00", tz=TZ):
            early.append(t.signal_month)
        lags.append((pd.Period(t.signal_month, "M") - pd.Period(cm, "M")).n)
    assert early == [], f"{len(early)} B_live trades use a control before its release: {early[:5]}"
    assert len(lags) > 50 and max(lags) <= 2 and sum(x == 1 for x in lags) / len(lags) > 0.9


def test_B_live_weight_ignores_unpublished_national_control(md):
    """FX-E1 / D47 (was strict xfail, canary): changing month t's OPSNET national control, which is not public at
    B_live's decision time, no longer changes month t's B_live trade weight."""
    base = {t.signal_month: t.weight for t in S.build_sleeve_B(md, version="live")}
    month = "2019-05"
    assert month in base
    r = _row(md, month)
    # a value that is not public until opsnet_public(t) ...
    info = pd.Timestamp(f"{r['tfmsc_live_public'].date()} 09:30", tz=TZ)
    assert pd.Timestamp(f"{r['opsnet_public'].date()} 17:00", tz=TZ) > info
    bumped = md.copy()
    bumped.loc[bumped["month"] == month, "natl_control_yoy"] += 5.0
    bumped["longrange_excess_natl"] = bumped["longrange_yoy"] - bumped["natl_control_yoy"]  # step0h's formula
    after = {t.signal_month: t.weight for t in S.build_sleeve_B(bumped, version="live")}
    # ... must not change the trade decided before it was public
    assert after[month] == pytest.approx(base[month], abs=0.0)


def test_every_z_history_value_was_public_before_the_decision(planned, md):
    """For every planned trade, every NON-excluded history month s < t that feeds the expanding mean/std
    was already public at the trade's decision time (release dates are strictly increasing)."""
    for col in PUB_COLS:
        s = md[col]
        assert (s.diff().dropna() > pd.Timedelta(0)).all(), col
    spec = {  # key -> (signal column, the public-date columns of every input of that signal)
        "A": ("excess_natl", ["opsnet_public"]),
        "B_live": ("longrange_excess_natl", ["tfmsc_live_public", "opsnet_public"]),
        "B_cons": ("longrange_excess_natl", ["tfmsc_conservative_public", "opsnet_public"]),
        "C20": ("hold_luck", ["ngcb_public"]),
    }
    for key, (col, pubs) in spec.items():
        for t in planned[0][key]:
            hist = md.loc[(md["month"] < t.signal_month) & (md["covid_flag"] == 0) & md[col].notna()]
            latest = max(hist[c].max() for c in pubs)
            assert latest < _info_date(t), (key, t.signal_month, latest)


# --------------------------------------------------------------------------- (1) past-only z on real data
@pytest.mark.parametrize("col", ["excess_natl", "longrange_excess_natl", "lr_share_chg", "hold_luck"])
@pytest.mark.parametrize("cut", ["2018-06", "2022-09", "2024-06"])
def test_real_data_z_unchanged_when_every_later_month_is_scrambled(md, col, cut):
    idx = md["month"].to_numpy()
    raw = pd.Series(md[col].to_numpy(float), index=idx)
    covid = pd.Series(md["covid_flag"].to_numpy(float), index=idx)
    z0 = expanding_z(raw, 12, exclude=covid)
    rng = np.random.default_rng(0)
    scr = raw.copy()
    later = scr.index > cut
    scr[later] = rng.normal(0, 1e3, later.sum())
    cov2 = covid.copy()
    cov2[later] = rng.integers(0, 2, later.sum())  # even FUTURE exclusion flags must not matter
    z1 = expanding_z(scr, 12, exclude=cov2)
    pd.testing.assert_series_equal(z0[~later], z1[~later])


def test_exp_bacc_hold_uses_only_the_prior_12_months(md):
    full = pd.read_csv(MD_PATH)
    manual = full["bacc_hold"].shift(1).rolling(12, min_periods=12).mean()
    np.testing.assert_allclose(full["exp_bacc_hold"].to_numpy(float), manual.to_numpy(float), equal_nan=True)
    np.testing.assert_allclose(full["hold_luck"].to_numpy(float),
                               (full["bacc_hold"] - manual).to_numpy(float), equal_nan=True, atol=1e-12)


# ---------------------------------------------------------------------------- (4) model_data flags
def test_covid_flags_are_pure_calendar_constants_not_data_driven():
    """covid_flag / covid_base_flag depend only on the month label and config.COVID_START/END, so they
    carry no data from later months -- their only look-ahead is the HINDSIGHT choice of COVID_END
    (D4/D21; see LA-signals_engine-2)."""
    full = pd.read_csv(MD_PATH)
    m = pd.PeriodIndex(full["month"], freq="M")
    a, b = pd.Period(COVID_START, "M"), pd.Period(COVID_END, "M")
    assert (full["covid_flag"].to_numpy() == ((m >= a) & (m <= b)).astype(int)).all()
    assert (full["covid_base_flag"].to_numpy() == (((m - 12) >= a) & ((m - 12) <= b)).astype(int)).all()


def test_dev_months_have_no_partial_month_or_low_confidence_release_flags(md):
    assert int(md["vegas_partial_month"].sum()) == 0
    assert int(md["ngcb_flagged"].sum()) == 0


@pytest.mark.skipif(not REGIME_MONTHLY.exists(), reason="needs data/regime/regime_monthly.csv")
def test_primary_regime_mask_uses_only_states_knowable_by_each_months_end(planned):
    """FX-E2 / D48 (was strict xfail LA-signals_engine-2): the PRIMARY mask is the policy-based RESTRICTED state,
    not the hindsight window.  Every signal month it masks has a RESTRICTED day that was public (knowable date) by the
    end of that month, and no month outside 2020-03..2021-11 is masked."""
    reg = pd.read_csv(S.REGIME_DAILY_CSV, parse_dates=["date", "restricted_knowable_date"])
    flagged = reg[reg["restricted"] == 1]
    assert (flagged["restricted_knowable_date"] <= flagged["date"]).all()
    masked = {x["signal_month"] for x in planned[1] if x["reason"] == "restricted_month"}
    assert masked == {str(p) for p in pd.period_range("2020-03", "2021-11", freq="M")}
    for m in masked:
        end = pd.Period(m, "M").end_time.normalize()
        assert (flagged[flagged["date"].dt.strftime("%Y-%m") == m]["restricted_knowable_date"] <= end).all()


# ------------------------------------------------------------------------------- (3) D20 boundary
def test_no_planned_dev_trade_touches_a_2025_session(planned):
    trades, skips = planned
    for key, trs in trades.items():
        for t in trs:
            assert _info_date(t) <= DEV_END_TS, (key, t.signal_month)
            assert pd.Timestamp(t.meta["entry_session"]) <= DEV_END_TS, (key, t.signal_month)
            assert pd.Timestamp(t.meta["exit_session"]) <= DEV_END_TS, (key, t.signal_month)
    reasons = {(s["variant"], s["signal_month"], s["reason"]) for s in skips}
    # 2024-11 data month: OPSNET out 2024-12-20 but NGCB not until 2025-01-10 -> straddler, never dev
    assert ("base", "2024-11", "straddles_holdout") in reasons
    assert ("live_longrange_excess_natl", "2024-11", "straddles_holdout") in reasons
