"""
test_features.py -- tests for job "features" (src/step7_features.py).

Mostly synthetic-data canary tests (same style as tests/test_engine_lookahead.py): build a tiny
fake world, compute, then check the no-look-ahead and fallback-logic invariants by hand, rather
than trusting the implementation's own bookkeeping. Also a smoke test that actually builds
data/ml/features_monthly.csv / feature_catalog.csv from the real project data (skipped if that
data isn't present yet) and re-checks the same invariants on the real output.

Run:  python -m pytest tests/test_features.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, DEV_END
from src.lib.calendar import next_trading_day, prev_trading_day, trading_days
from src.lib.factors import as_of as factors_as_of
import src.step7_features as feat


# =================================================================================== synthetic world
def make_synthetic_model_data(n_months=30, seed=0) -> pd.DataFrame:
    """
    A small, fully-synthetic model_data.csv-shaped frame: monthly rows 2020-01..2020-01+n_months,
    with release dates built the SAME way src/step0e_release_dates.py does (opsnet ~20th of
    month t+1, ngcb a bit later, both rolled to the next trading day), so decision_ts/target_end
    arithmetic exercises the real calendar.
    """
    rng = np.random.default_rng(seed)
    months = pd.period_range("2020-01", periods=n_months, freq="M")
    rows = []
    for i, p in enumerate(months):
        t = p.strftime("%Y-%m")
        nxt = p + 1
        opsnet_target = pd.Timestamp(year=nxt.year, month=nxt.month, day=20)
        opsnet_public = next_trading_day(opsnet_target, include_self=True)
        ngcb_target = opsnet_public + pd.Timedelta(days=5)
        ngcb_public = next_trading_day(ngcb_target, include_self=True)
        # Same formulas as src/step0e_release_dates.py build_release_calendar(): TFMSC Sleeve-B(i)
        # "live" = first NYSE session of month t+1; Sleeve-B(ii) "conservative" = month-end(t) + 31
        # calendar days, rolled forward to the next NYSE session.
        tfmsc_live_public = next_trading_day(pd.Timestamp(year=nxt.year, month=nxt.month, day=1), include_self=True)
        month_end = p.end_time.normalize()
        tfmsc_conservative_public = next_trading_day(month_end + pd.Timedelta(days=31), include_self=True)
        rows.append({
            "month": t,
            "excess_natl": rng.normal(0, 5) if i >= 2 else np.nan,
            "longrange_excess_natl": rng.normal(0, 5) if i >= 2 else np.nan,
            "lr_share_chg": rng.normal(0, 0.01) if i >= 2 else np.nan,
            "bizjet_excess_natl": rng.normal(0, 5) if i >= 2 else np.nan,
            "excess_tebpbi": rng.normal(0, 5) if i >= 2 else np.nan,
            "vegas_yoy": rng.normal(0, 5) if i >= 2 else np.nan,
            "strip_total_win_yoy": rng.normal(0, 10) if i >= 1 else np.nan,
            "bacc_handle_yoy": rng.normal(0, 10) if i >= 1 else np.nan,
            "slot_handle_yoy": rng.normal(0, 10) if i >= 1 else np.nan,
            "hold_luck": rng.normal(0, 0.02) if i >= 1 else np.nan,
            "cny_month": 1 if p.month == 2 else 0,
            "covid_flag": 1 if t in ("2020-03", "2020-04") else 0,
            "opsnet_public": opsnet_public,
            "ngcb_public": ngcb_public,
            "tfmsc_live_public": tfmsc_live_public,
            "tfmsc_conservative_public": tfmsc_conservative_public,
        })
    return pd.DataFrame(rows).set_index("month")


def make_synthetic_prices(start="2019-10-01", end="2021-01-31", seed=1) -> pd.DataFrame:
    """Wide adj_close pivot for MGM, WYNN, RRR, BYD, ^VIX -- plain random walks, no gaps."""
    rng = np.random.default_rng(seed)
    days = trading_days(start, end)
    cols = {}
    for k, tk in enumerate(feat.PRICE_TICKERS):
        p0 = 20.0 + 10.0 * k
        rets = rng.normal(0.0002, 0.02, len(days))
        cols[tk] = p0 * np.cumprod(1 + rets)
    return pd.DataFrame(cols, index=days)


def make_synthetic_factors(months) -> pd.DataFrame:
    """Minimal factors_monthly.csv shape: one control column, published 25 days after month end."""
    rows = []
    for p in pd.period_range(months[0], months[-1], freq="M"):
        month_end = p.end_time.normalize()
        rows.append({
            "month": p.start_time,
            "macau_macau_ggr_yoy": float(p.month),
            "macau_macau_ggr_yoy__public": month_end + pd.Timedelta(days=25),
        })
    return pd.DataFrame(rows)


def make_empty_corporate_events() -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": pd.Series(dtype="object"), "event": pd.Series(dtype="object"),
        "start_date": pd.Series(dtype="datetime64[ns]"), "end_date": pd.Series(dtype="datetime64[ns]"),
        "exclude_flag": pd.Series(dtype="int"), "note": pd.Series(dtype="object"),
        "source": pd.Series(dtype="object"),
    })


# =================================================================================== unit tests
def test_decision_ts_is_next_session_after_opsnet_public():
    md = make_synthetic_model_data()
    for t in md.index:
        opsnet_pub = md.loc[t, "opsnet_public"]
        got = feat.decision_ts_for(opsnet_pub)
        want = next_trading_day(opsnet_pub, include_self=False)
        assert got == want
        assert got > opsnet_pub  # strictly the NEXT session, never the release day itself


def test_target_end_is_next_session_after_ngcb_public():
    md = make_synthetic_model_data()
    for t in md.index:
        ngcb_pub = md.loc[t, "ngcb_public"]
        got = feat.target_end_for(ngcb_pub)
        assert got == next_trading_day(ngcb_pub, include_self=False)
        assert got > ngcb_pub


def test_shift_month():
    assert feat.shift_month("2020-01", -1) == "2019-12"
    assert feat.shift_month("2020-01", -2) == "2019-11"
    assert feat.shift_month("2020-12", 1) == "2021-01"


def test_hedged_return_matches_hand_computation():
    wide = pd.DataFrame(
        {"MGM": [100.0, 110.0], "WYNN": [50.0, 45.0], "RRR": [20.0, 22.0], "BYD": [30.0, 33.0]},
        index=[pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")],
    )
    got = feat.hedged_return(wide, wide.index[0], wide.index[1])
    basket = np.mean([110.0 / 100.0 - 1, 45.0 / 50.0 - 1])
    hedge = np.mean([22.0 / 20.0 - 1, 33.0 / 30.0 - 1])
    assert got == pytest.approx(basket - hedge)


def test_hedged_return_nan_if_any_leg_missing():
    wide = pd.DataFrame({"MGM": [100.0], "WYNN": [50.0], "RRR": [20.0], "BYD": [30.0]},
                         index=[pd.Timestamp("2024-01-02")])
    missing_date = pd.Timestamp("2024-01-03")  # not in the index at all
    assert pd.isna(feat.hedged_return(wide, wide.index[0], missing_date))


# =================================================================================== gaming lag fallback
def test_gaming_lag_uses_t_minus_1_when_already_public():
    md = make_synthetic_model_data()
    t = "2020-06"
    decision_ts = feat.decision_ts_for(md.loc[t, "opsnet_public"])
    vals, lag_used, pub = feat.lag_gaming_block(md, t, decision_ts)
    assert lag_used == 1
    assert pub == md.loc[feat.shift_month(t, -1), "ngcb_public"]
    assert pub < decision_ts
    for c in feat.GAMING_COLS:
        assert vals[c] == md.loc[feat.shift_month(t, -1), c] or (pd.isna(vals[c]) and pd.isna(md.loc[feat.shift_month(t, -1), c]))


def test_gaming_lag_falls_back_to_t_minus_2_when_t_minus_1_not_yet_public():
    """Adversarial case: month t-1's NGCB release is deliberately delayed past decision_ts(t)."""
    md = make_synthetic_model_data()
    t = "2020-08"
    m1 = feat.shift_month(t, -1)
    decision_ts = feat.decision_ts_for(md.loc[t, "opsnet_public"])
    # Force a late release: push t-1's ngcb_public to the day AFTER decision_ts.
    md.loc[m1, "ngcb_public"] = decision_ts + pd.Timedelta(days=1)

    vals, lag_used, pub = feat.lag_gaming_block(md, t, decision_ts)
    m2 = feat.shift_month(t, -2)
    assert lag_used == 2
    assert pub == md.loc[m2, "ngcb_public"]
    assert pub < decision_ts
    for c in feat.GAMING_COLS:
        assert vals[c] == md.loc[m2, c] or (pd.isna(vals[c]) and pd.isna(md.loc[m2, c]))


def test_gaming_lag_all_missing_when_both_lags_unavailable():
    md = make_synthetic_model_data()
    t = "2020-08"
    decision_ts = feat.decision_ts_for(md.loc[t, "opsnet_public"])
    for lag in (1, 2):
        m = feat.shift_month(t, -lag)
        md.loc[m, "ngcb_public"] = decision_ts + pd.Timedelta(days=1)  # delay both
    vals, lag_used, pub = feat.lag_gaming_block(md, t, decision_ts)
    assert lag_used is None
    assert pd.isna(pub)
    assert all(pd.isna(v) for v in vals.values())


# =================================================================================== TFMSC timing
def test_tfmsc_aviation_cols_stamped_with_tfmsc_live_public_not_opsnet(tmp_path):
    """longrange_excess_natl, lr_share_chg, bizjet_excess_natl come from FAA TFMSC (HANDOFF
    dictionary), not OPSNET -- stamping them opsnet_public(t) would make the no-look-ahead proof
    circular for those 3 columns. They must be stamped tfmsc_live_public(t) (the labelled Sleeve-B
    version (i) assumption) instead, and OPSNET-sourced columns must still use opsnet_public(t)."""
    md = make_synthetic_model_data()
    t = "2020-06"
    opsnet_pub, tfmsc_live_pub = md.loc[t, "opsnet_public"], md.loc[t, "tfmsc_live_public"]
    assert tfmsc_live_pub != opsnet_pub  # the synthetic world's dates must actually differ
    decision_ts = feat.decision_ts_for(opsnet_pub)

    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic_from(tmp_path, md)
    out = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path)
    row = out[out["data_month"] == t].iloc[0]
    from src.lib.factors import public_date_for      # FX-D1: latest public date over the source legs
    for c in feat.TFMSC_AVIATION_COLS:
        assert pd.Timestamp(row[f"avi_{c}_z__public"]) == public_date_for(c, md.loc[t]), c
    assert pd.Timestamp(row["avi_lr_share_chg_z__public"]) == tfmsc_live_pub          # pure TFMSC column: the TFMSC date
    for c in feat.OPSNET_AVIATION_COLS:
        assert pd.Timestamp(row[f"avi_{c}_z__public"]) == opsnet_pub, c
    assert tfmsc_live_pub < decision_ts


def test_tfmsc_conservative_lag1_uses_month_t_minus_1():
    """Conservative (assumption-free) variant: month t's own TFMSC isn't public under the
    conservative timing until after decision_ts(t), so this variant uses month t-1's TFMSC-derived
    z-score, public at tfmsc_conservative_public(t-1) (checked < decision_ts(t), same pattern as
    lag_gaming_block)."""
    md = make_synthetic_model_data()
    t = "2020-08"
    m_prev = feat.shift_month(t, -1)
    decision_ts = feat.decision_ts_for(md.loc[t, "opsnet_public"])
    assert md.loc[m_prev, "tfmsc_conservative_public"] < decision_ts  # sanity: usable in this world

    z_tables = feat.aviation_z_tables(md)
    vals, pub = feat.tfmsc_conservative_lag1(md, z_tables, t, decision_ts)
    assert pub == md.loc[m_prev, "tfmsc_conservative_public"]
    for c in feat.TFMSC_AVIATION_COLS:
        got, want = vals[c], z_tables[c].get(m_prev, float("nan"))
        assert (pd.isna(got) and pd.isna(want)) or got == want


def test_tfmsc_conservative_lag1_nan_when_not_yet_public():
    """Adversarial: month t-1's conservative TFMSC release pushed to on/after decision_ts(t) ->
    the conservative variant must be NaN, not silently fall back further."""
    md = make_synthetic_model_data()
    t = "2020-08"
    m_prev = feat.shift_month(t, -1)
    decision_ts = feat.decision_ts_for(md.loc[t, "opsnet_public"])
    md.loc[m_prev, "tfmsc_conservative_public"] = decision_ts  # exactly on decision day -> not <

    z_tables = feat.aviation_z_tables(md)
    vals, pub = feat.tfmsc_conservative_lag1(md, z_tables, t, decision_ts)
    assert pd.isna(pub)
    assert all(pd.isna(v) for v in vals.values())


def _build_synthetic_from(tmp_path, md: pd.DataFrame):
    """Like _build_synthetic(), but from an already-built synthetic model_data frame (lets a test
    inspect/tweak `md` before writing it out)."""
    months = list(md.index)
    model_data_path = tmp_path / "custom_model_data.csv"
    md.reset_index().to_csv(model_data_path, index=False)

    prices_path = tmp_path / "custom_ohlcv_daily.csv"
    wide = make_synthetic_prices()
    long = wide.reset_index().melt(id_vars="index", var_name="ticker", value_name="adj_close")
    long = long.rename(columns={"index": "date"})
    for c in ("open", "high", "low", "close"):
        long[c] = long["adj_close"]
    long["volume"] = 0.0
    long["dollar_volume"] = 0.0
    long.to_csv(prices_path, index=False)

    factors_path = tmp_path / "custom_factors_monthly.csv"
    make_synthetic_factors(months).to_csv(factors_path, index=False)

    corp_events_path = tmp_path / "custom_corporate_events.csv"
    make_empty_corporate_events().to_csv(corp_events_path, index=False)

    return model_data_path, prices_path, factors_path, corp_events_path


# =================================================================================== control factors
def test_control_value_and_public_matches_factors_as_of(tmp_path):
    months = pd.period_range("2020-01", "2020-06", freq="M").strftime("%Y-%m")
    factors_df = make_synthetic_factors(months)
    csv_path = tmp_path / "factors_monthly.csv"
    factors_df.to_csv(csv_path, index=False)

    # Patch factors.py's module-level cache to point at our synthetic file (read-only use of the
    # sanctioned reader -- see src/lib/factors.py's _FACTORS_CSV).
    import src.lib.factors as factors_mod
    old_path, old_cache, old_mtime = factors_mod._FACTORS_CSV, factors_mod._cache, factors_mod._cache_mtime
    factors_mod._FACTORS_CSV = csv_path
    factors_mod._cache = None
    try:
        decision_ts = pd.Timestamp("2020-04-15")
        raw = feat.load_factors_raw(csv_path)
        val, pub = feat.control_value_and_public(raw, decision_ts, "macau_macau_ggr_yoy")
        ref = factors_as_of(decision_ts).get("macau_macau_ggr_yoy")
        assert val == pytest.approx(ref)
        assert pub <= decision_ts
    finally:
        factors_mod._FACTORS_CSV, factors_mod._cache, factors_mod._cache_mtime = old_path, old_cache, old_mtime


def test_control_value_is_nan_before_anything_published():
    months = pd.period_range("2020-01", "2020-06", freq="M").strftime("%Y-%m")
    factors_df = make_synthetic_factors(months)
    val, pub = feat.control_value_and_public(factors_df, pd.Timestamp("2019-01-01"), "macau_macau_ggr_yoy")
    assert pd.isna(val)
    assert pd.isna(pub)


# =================================================================================== corp events
def test_corp_event_overlap_flags_window_inside_ongoing_event():
    events = pd.DataFrame({
        "ticker": ["MGM"], "exclude_flag": [1],
        "start_date": [pd.Timestamp("2026-06-01")], "end_date": [pd.NaT],  # still open
    })
    assert feat.corp_event_overlap(events, pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-15")) == 1
    assert feat.corp_event_overlap(events, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")) == 0


def test_corp_event_overlap_respects_closed_window():
    events = pd.DataFrame({
        "ticker": ["LVS"], "exclude_flag": [1],
        "start_date": [pd.Timestamp("2022-02-23")], "end_date": [pd.Timestamp("2022-02-23")],
    })
    assert feat.corp_event_overlap(events, pd.Timestamp("2022-02-20"), pd.Timestamp("2022-02-23")) == 1
    assert feat.corp_event_overlap(events, pd.Timestamp("2022-02-24"), pd.Timestamp("2022-03-01")) == 0


# =================================================================================== full synthetic build + no-lookahead
def _build_synthetic(tmp_path, n_months=24):
    md = make_synthetic_model_data(n_months=n_months)
    months = list(md.index)
    model_data_path = tmp_path / "model_data.csv"
    md.reset_index().to_csv(model_data_path, index=False)

    prices_path = tmp_path / "ohlcv_daily.csv"
    wide = make_synthetic_prices()
    long = wide.reset_index().melt(id_vars="index", var_name="ticker", value_name="adj_close")
    long = long.rename(columns={"index": "date"})
    for c in ("open", "high", "low", "close"):
        long[c] = long["adj_close"]
    long["volume"] = 0.0
    long["dollar_volume"] = 0.0
    long.to_csv(prices_path, index=False)

    factors_path = tmp_path / "factors_monthly.csv"
    make_synthetic_factors(months).to_csv(factors_path, index=False)

    corp_events_path = tmp_path / "corporate_events.csv"
    make_empty_corporate_events().to_csv(corp_events_path, index=False)

    return model_data_path, prices_path, factors_path, corp_events_path


def test_build_features_no_lookahead_on_synthetic_world(tmp_path, monkeypatch):
    import src.lib.factors as factors_mod
    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic(tmp_path)

    monkeypatch.setattr(factors_mod, "_FACTORS_CSV", factors_path)
    monkeypatch.setattr(factors_mod, "_cache", None)
    monkeypatch.setattr(feat, "MONTH_START", "2020-01")
    monkeypatch.setattr(feat, "MONTH_END", "2021-12")

    out = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path)
    assert len(out) > 0

    decision = pd.to_datetime(out["decision_ts"])
    for c in [col for col in out.columns if col.endswith("__public")]:
        pub = pd.to_datetime(out[c].replace("", pd.NA))
        bad = pub.notna() & (pub > decision)
        assert not bad.any(), f"{c} has look-ahead rows: {out.loc[bad, 'data_month'].tolist()}"

    # target_proxy's own timing column (target_end) is allowed, expected, to be AFTER decision_ts --
    # it is the target, not a feature, and must never be swept into the check above.
    assert (pd.to_datetime(out["target_end"]) > decision).all()
    assert "target_proxy__public" not in out.columns


def test_build_features_dev_sample_flag_follows_D20(tmp_path, monkeypatch):
    """docs/DECISIONS.md D20 (supersedes D8): dev_sample = target_end <= DEV_END, i.e. the WHOLE
    window, not just the signal month. (On this synthetic 2020-2021 world no row actually
    straddles the real 2024-12-31 cutoff -- that specific case is covered by
    test_dev_sample_flags_follows_D20_not_D8 below, which hand-picks the real 2024-11/2024-12
    straddling months from docs/DECISIONS.md D20's own example.)"""
    import src.lib.factors as factors_mod
    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic(tmp_path)
    monkeypatch.setattr(factors_mod, "_FACTORS_CSV", factors_path)
    monkeypatch.setattr(factors_mod, "_cache", None)
    monkeypatch.setattr(feat, "MONTH_START", "2020-01")
    monkeypatch.setattr(feat, "MONTH_END", "2021-12")

    out = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path)
    dev_end = pd.Timestamp(DEV_END)
    assert (out["dev_sample"] == (pd.to_datetime(out["target_end"]) <= dev_end)).all()
    # on this synthetic world (2020-2021, far from 2024-12-31) D8 and D20 agree everywhere
    dev_cutoff = dev_end.strftime("%Y-%m")
    assert not out["straddles_holdout"].astype(bool).any()
    assert (out["dev_sample"] == (out["data_month"] <= dev_cutoff)).all()


def test_dev_sample_flags_follows_D20_not_D8():
    """Unit test of dev_sample_flags() against docs/DECISIONS.md D20's own worked example: data
    months 2024-11 and 2024-12 would be "dev" under the superseded D8 rule (signal month <=
    2024-12) but their NGCB release (and so target_end) falls in Jan 2025, so D20 moves them to
    the holdout and flags them straddles_holdout (their target_proxy would otherwise use 2025
    prices as a training label)."""
    dev_end = pd.Timestamp(DEV_END)
    cutoff_month = dev_end.strftime("%Y-%m")

    dev, straddle = feat.dev_sample_flags("2024-11", pd.Timestamp("2025-01-13"), cutoff_month, dev_end)
    assert not dev and straddle

    dev, straddle = feat.dev_sample_flags("2024-12", pd.Timestamp("2025-01-31"), cutoff_month, dev_end)
    assert not dev and straddle

    # an ordinary dev row: D8 and D20 agree, not a straddle
    dev, straddle = feat.dev_sample_flags("2024-10", pd.Timestamp("2024-12-20"), cutoff_month, dev_end)
    assert dev and not straddle

    # already-holdout under D8 too (signal month itself is 2025+) -- not a "straddle", it was
    # never going to be dev either way
    dev, straddle = feat.dev_sample_flags("2025-01", pd.Timestamp("2025-03-01"), cutoff_month, dev_end)
    assert not dev and not straddle

    # missing target_end -> never dev, and not a straddle unless the old rule called it dev
    dev, straddle = feat.dev_sample_flags("2024-11", pd.NaT, cutoff_month, dev_end)
    assert not dev and straddle


def test_build_features_aviation_z_skips_covid_history(tmp_path, monkeypatch):
    """COVID months (2020-03/04 in the synthetic frame) get wild values; z-scores for LATER,
    non-covid months must not be dragged around by them (src.lib.signals.expanding_z's contract)."""
    import src.lib.factors as factors_mod
    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic(tmp_path)
    md = pd.read_csv(model_data_path)
    md.loc[md["month"].isin(["2020-03", "2020-04"]), "excess_natl"] = 9999.0
    md.to_csv(model_data_path, index=False)

    monkeypatch.setattr(factors_mod, "_FACTORS_CSV", factors_path)
    monkeypatch.setattr(factors_mod, "_cache", None)
    monkeypatch.setattr(feat, "MONTH_START", "2020-01")
    monkeypatch.setattr(feat, "MONTH_END", "2021-12")

    # expanding_z needs min_periods=12 ELIGIBLE (non-covid) history months before it fires; the
    # first aviation value is 2020-03 and two of those months (03, 04) are excluded as covid, so
    # the 12th eligible prior month only arrives by 2021-06 -- that's the row this test reads.
    out = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path)
    later = out[out["data_month"] == "2021-06"]["avi_excess_natl_z"]
    assert len(later) == 1
    z = float(later.iloc[0])
    assert not pd.isna(z)
    assert abs(z) < 100  # a real leak would land near 9999/5 ~= 2000, not O(1-10)


# =================================================================================== catalog + real-data smoke
def test_feature_catalog_documents_every_base_column():
    catalog = feat.build_feature_catalog()
    assert len(catalog["feature"]) == len(set(catalog["feature"])), "duplicate feature rows in catalog"
    for col in ("feature", "source_column", "category", "public_time_rule", "transformation"):
        assert col in catalog.columns
        assert catalog[col].notna().all()


@pytest.mark.skipif(not (DATA / "model_data.csv").exists(), reason="real data/model_data.csv not present")
def test_real_data_build_smoke_and_no_lookahead():
    """End-to-end build from the real project data, re-checking the same no-look-ahead invariant
    plus the catalog-completeness contract main() enforces before writing."""
    out = feat.build_features()
    assert out["data_month"].min() == feat.MONTH_START
    assert out["data_month"].max() == feat.MONTH_END
    assert out["data_month"].is_monotonic_increasing
    assert not out["data_month"].duplicated().any()

    catalog = feat.build_feature_catalog()
    base_cols = [c for c in out.columns if not c.endswith("__public")]
    missing = sorted(set(base_cols) - set(catalog["feature"]))
    assert not missing, f"feature_catalog.csv would be missing: {missing}"

    decision = pd.to_datetime(out["decision_ts"])
    for c in [col for col in out.columns if col.endswith("__public")]:
        pub = pd.to_datetime(out[c].replace("", pd.NA))
        bad = pub.notna() & (pub > decision)
        assert not bad.any(), f"{c} has look-ahead rows: {out.loc[bad, 'data_month'].tolist()}"

    # Spot-check decision_ts/target_end against an independent recomputation straight off
    # data/model_data.csv (not step7_features' own helper), for a few scattered rows.
    md_raw = pd.read_csv(DATA / "model_data.csv")
    md_raw["opsnet_public"] = pd.to_datetime(md_raw["opsnet_public"])
    md_raw["ngcb_public"] = pd.to_datetime(md_raw["ngcb_public"])
    md_raw = md_raw.set_index("month")
    sample = out["data_month"].iloc[:: max(1, len(out) // 10)]
    for t in sample:
        row = out[out["data_month"] == t].iloc[0]
        want_decision = next_trading_day(md_raw.loc[t, "opsnet_public"], include_self=False)
        want_target_end = next_trading_day(md_raw.loc[t, "ngcb_public"], include_self=False)
        assert pd.Timestamp(row["decision_ts"]) == want_decision
        assert pd.Timestamp(row["target_end"]) == want_target_end
        assert pd.Timestamp(row["meta_pre_close_date"]) == prev_trading_day(want_decision, include_self=False)
