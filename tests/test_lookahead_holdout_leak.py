"""
Look-ahead audit, lens "holdout_leak" (results/lookahead_audit/holdout_leak.md).

Checks that nothing from after config.DEV_END (2024-12-31) reaches a development result:
  * statistics that only look backward give the SAME development values whether or not the
    2025+ rows are in the input (so a full-file read before the cut cannot leak),
  * written development artifacts stop at DEV_END,
  * the D40 liquidity days after 2024 never reach a development cost input or cost-model check.

Tests marked xfail(strict=True) DEMONSTRATE a leak found by the audit (id LA-holdout_leak-<n>);
they fail today on purpose. When the owning job fixes the leak, the test XPASSes, strict mode turns
that into a failure, and the fixer removes the xfail marker.

Makes no network requests, never writes into data/ or results/ (synthetic files go to tmp_path).
Run:  python -m pytest tests/test_lookahead_holdout_leak.py -q
"""
import json

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401  (installs the memory guard)
from src.config import DATA, DEV_END, RESULTS, TABLES, allow_holdout

DEV_END_TS = pd.Timestamp(DEV_END)
DEV_END_MONTH = DEV_END[:7]


def _need(path):
    if not path.exists():
        pytest.skip(f"{path} not built yet")
    return path


# =============================================================================================
# 1. Backward-only statistics: appending the 2025+ rows never changes a development value
# =============================================================================================
@pytest.mark.parametrize("col", ["excess_natl", "longrange_excess_natl", "lr_share_chg", "excess_tebpbi"])
def test_sleeve_z_scores_identical_with_or_without_holdout_rows(col):
    """The sleeves' expanding z (D4: past-only, COVID months out of the history) computed on the
    FULL model_data.csv (2015..2026) equals the one computed on the file cut at 2024-12, for every
    development month. So even a caller that forgot to cut first could not leak 2025+ rows."""
    from src.lib.signals import expanding_z

    md = pd.read_csv(_need(DATA / "model_data.csv")).sort_values("month")
    if col not in md.columns:
        pytest.skip(f"{col} not in model_data.csv")
    full = md.set_index("month")
    dev = full.loc[full.index <= DEV_END_MONTH]
    assert (full.index > DEV_END_MONTH).any(), "model_data.csv has no 2025+ rows -- test is vacuous"
    z_full = expanding_z(full[col], exclude=full["covid_flag"], past_only=True)
    z_dev = expanding_z(dev[col], exclude=dev["covid_flag"], past_only=True)
    pd.testing.assert_series_equal(z_full.loc[dev.index], z_dev, check_names=False)


def test_sleeves_loader_never_returns_holdout_months():
    from src.lib import sleeves

    md = sleeves.load_model_data(_need(DATA / "model_data.csv"))
    assert md["month"].max() <= DEV_END_MONTH


def test_regime_detector_dev_states_unchanged_by_future_rows():
    """D38 R2 (TSA frozen-baseline detector): states up to 2024-12-31 must not depend on later
    data days. Synthetic daily series with a crash, recovery, and then a second crash in 2025."""
    from src import step0x_regime as rg

    days = pd.date_range("2018-01-01", "2025-12-31", freq="D")
    v = pd.Series(2.0e6, index=days)
    v[(days >= "2020-03-15") & (days < "2021-06-01")] = 0.3e6           # COVID-like collapse
    v[(days >= "2025-03-01") & (days < "2025-06-01")] = 0.2e6           # a 2025-only shock
    tsa = pd.DataFrame({"value": v, "public_date": days + pd.Timedelta(days=1)})
    full = rg.tsa_detector(tsa)
    cut = rg.tsa_detector(tsa.loc[tsa.index <= DEV_END_TS])
    cols = ["x", "N", "state", "B"]
    cols = [c for c in cols if c in full.columns and c in cut.columns]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], cut[cols])


# =============================================================================================
# 2. Written development artifacts stop at DEV_END
# =============================================================================================
def test_planned_trades_whole_window_inside_dev():
    files = sorted(TABLES.glob("trades_planned_*.csv"))
    if not files:
        pytest.skip("no planned-trade tables yet")
    for f in files:
        t = pd.read_csv(f)
        if len(t) == 0:
            continue
        assert pd.to_datetime(t["exit_session"]).max() <= DEV_END_TS, f.name
        assert pd.to_datetime(t["entry_session"]).max() <= DEV_END_TS, f.name


def test_model_predictions_targets_inside_dev():
    p = pd.read_csv(_need(TABLES / "model_v0_predictions.csv"))
    assert pd.to_datetime(p["target_end"]).max() <= DEV_END_TS


@pytest.mark.parametrize("name", ["event_study_events.csv", "event_study_other_windows.csv",
                                  "event_study_placebo_windows.csv"])
def test_event_study_windows_inside_dev(name):
    t = pd.read_csv(_need(TABLES / name))
    assert pd.to_datetime(t["post_day"]).max() <= DEV_END_TS


def test_runs_csv_has_no_holdout_rows():
    """Every logged run is development-only until the owner unlocks the holdout (RUN_HOLDOUT=1)."""
    if allow_holdout():
        pytest.skip("holdout unlocked by the owner")
    r = pd.read_csv(_need(RESULTS / "runs.csv"))
    sample = r["sample"].astype(str).str.lower().str.strip()
    bad = sample.str.contains("holdout|2025|2026") | (sample == "all")
    assert not bad.any(), r.loc[bad, ["run_id", "step", "sample"]].to_string()


def test_regime_files_end_at_dev_end():
    d = pd.read_csv(_need(DATA / "regime" / "regime_daily.csv"), usecols=["date"])
    assert pd.to_datetime(d["date"]).max() <= DEV_END_TS


@pytest.mark.xfail(strict=True, reason="LA-holdout_leak-2: features_monthly.csv stores Sleeve-A proxy "
                                       "returns (target_proxy) for 22 holdout/straddling months")
def test_features_file_has_no_holdout_outcomes():
    """D20: no 2025+ OUTCOME may sit in a development artifact. target_proxy is the hedged
    EW(MGM,WYNN)-EW(RRR,BYD) return over the trade window, i.e. holdout performance."""
    f = pd.read_csv(_need(DATA / "ml" / "features_monthly.csv"),
                    usecols=["data_month", "dev_sample", "target_proxy"])
    non_dev = f[~f["dev_sample"].astype(bool)]
    n_stored = int(non_dev["target_proxy"].notna().sum())   # count only: never print holdout values
    assert n_stored == 0, f"{n_stored} holdout outcomes stored"


# =============================================================================================
# 3. D40: post-2024 liquidity days never reach development cost inputs or cost-model checks
# =============================================================================================
def test_half_spread_days_dev_only():
    hs = pd.read_csv(_need(DATA / "half_spread.csv"))
    for days in hs["days_used"].astype(str):
        if days.startswith("DEFAULT"):
            continue
        assert max(pd.to_datetime(days.split(";"))) <= DEV_END_TS


def test_calibration_cost_days_dev_only():
    cal = json.loads(_need(DATA / "liquidity" / "calibration_costs.json").read_text())
    for block in cal.values():
        if isinstance(block, dict) and "day" in block:
            assert pd.Timestamp(block["day"]) <= DEV_END_TS


def _synthetic_plan():
    """A sample plan shaped like step3b.load_plan(): dev days 2018-2024 plus D40 post-dev days."""
    rows = []
    for d in ["2018-06-01", "2019-03-04", "2021-05-03", "2023-02-07", "2024-10-22"]:
        rows.append((d, "entry"))
    for d in ["2018-06-18", "2022-08-24", "2024-09-25"]:
        rows.append((d, "random_dev"))
    rows += [("2025-01-13", "exit"), ("2026-09-01", "current_snapshot"), ("2026-09-23", "current_snapshot")]
    p = pd.DataFrame(rows, columns=["date", "day_types"])
    p["year"] = pd.to_datetime(p["date"]).dt.year
    p["period"] = np.where(pd.to_datetime(p["date"]) <= DEV_END_TS, "dev", "post_dev")
    return p


def _synthetic_walk_table():
    """The real step3b.walk_table() output for the synthetic plan: dev days cost 5 bps, 2025-26 days 50 bps."""
    ana = pytest.importorskip("src.step3b_liquidity_analysis")
    plan = _synthetic_plan()
    groups = ana.build_groups(plan)
    store = {}
    for d, per in zip(plan["date"], plan["period"]):
        v = 5.0 if per == "dev" else 50.0
        for sym in ana.SYMBOLS:
            for when in ("open", "close"):
                for mode in ("multi", "XNAS", "XNYS"):
                    for side in ("buy", "sell"):
                        store[(d, sym, when, mode, side)] = (np.full((len(ana.SIZES), 2), v),
                                                             np.zeros((len(ana.SIZES), 2), bool))
    walk = ana.walk_table(store, groups)
    post_dev_labels = {g[1] for g in groups if all(pd.Timestamp(d) > DEV_END_TS for d in g[2])}
    assert post_dev_labels, "synthetic plan should create post-dev groups"
    return walk, post_dev_labels


# FX-E5 fixed: step3_costs._dev_mask reads group_type/group/period (strict xfail removed)
def test_step3_dev_mask_drops_post_dev_liquidity_groups():
    s3 = pytest.importorskip("src.step3_costs")
    walk, post_labels = _synthetic_walk_table()
    parsed = s3._parse_walk_table(walk, file_name="liquidity_walk_the_book.csv")
    assert parsed is not None, "step3 no longer parses the walk table -- update this test"
    keep = s3._dev_mask(parsed)
    leaked = parsed.loc[keep & parsed["group"].isin(post_labels)]
    assert leaked.empty, f"{len(leaked)} of {len(parsed)} rows from groups {sorted(post_labels)} kept as dev"


# FX-E5 fixed: step3_costs._dev_mask reads group_type/group/period (strict xfail removed)
def test_walk_compare_summary_uses_dev_days_only():
    s3 = pytest.importorskip("src.step3_costs")
    walk, post_labels = _synthetic_walk_table()
    parsed = s3._parse_walk_table(walk, file_name="liquidity_walk_the_book.csv")
    cmp_df = parsed.assign(model_cost_bps=5.0, diff_bps=lambda x: 5.0 - x["measured_cost_bps"],
                           diff_ex_fee_bps=lambda x: 5.0 - x["measured_cost_bps"])
    summary = s3.summarize_walk_compare(cmp_df)
    keys = ["symbol", "notional"] + [c for c in ("cost_basis",) if c in parsed.columns]
    expected_n = parsed[~parsed["group"].isin(post_labels)].groupby(keys).size()
    got_n = summary.set_index(keys)["n_rows"]
    assert (got_n.reindex(expected_n.index) == expected_n).all(), "post-dev rows counted in the dev summary"


def test_step4_liquidity_limit_comes_from_dev_days_only(tmp_path):
    """step4_metrics.find_liquidity_limit globs liquidity_deployable*.csv. With step3b's real schemas,
    the only file it may pick is liquidity_deployable_limits.csv (all_dev group, D40)."""
    ana = pytest.importorskip("src.step3b_liquidity_analysis")
    s4 = pytest.importorskip("src.step4_metrics")
    rows = []
    for gtype, gval, cap in (("all_dev", "2018-2024", 3.0e6), ("post_dev", "2025-2026", 1.0e3),
                             ("day_type", "current_snapshot", 1.0e3), ("year", "2026", 1.0e3)):
        for key, _desc, _crit in ana.PLANS:
            rows.append({"group_type": gtype, "group": gval, "criterion": f"plan_{key}", "n_days": 10,
                         "max_strategy_per_side_usd_median": cap, "max_strategy_per_side_usd_p10": cap,
                         "max_strategy_per_side_usd_p90": cap, "at_weight2_median": cap / 2,
                         "binding_name": "BYD", "binding_share_of_days": 1.0, "share_days_base_1m_fits": 1.0})
    strat = pd.DataFrame(rows)
    strat.to_csv(tmp_path / "liquidity_deployable_strategy.csv", index=False)
    ana.deployable_limits(strat).to_csv(tmp_path / "liquidity_deployable_limits.csv", index=False)
    by_name = strat.rename(columns={"max_strategy_per_side_usd_median": "capacity_usd_median"})
    by_name.to_csv(tmp_path / "liquidity_deployable.csv", index=False)
    found = s4.find_liquidity_limit(tmp_path)
    assert found is not None
    assert found["path"].endswith("liquidity_deployable_limits.csv")
    assert found["limit_usd"] == pytest.approx(3.0e6)


# =============================================================================================
# 4. Reference snapshots dated after DEV_END
# =============================================================================================
@pytest.mark.xfail(strict=True, reason="LA-holdout_leak-3: casino-index months labelled 'after_training_clean' "
                                       "still use labels built from the 2026-10-03 FAA registry snapshot")
def test_casino_index_clean_flag_respects_registry_vintage():
    """The learned casino-jet weights were trained on labels that read data/ref/faa_registry.csv, a
    snapshot accessed 2026-10-03 (src/step0m_reference_data.py LIMITATION). No month that ended before
    that snapshot can be 'clean' of later information."""
    ci = pd.read_csv(_need(DATA / "casino_plane" / "casino_jet_index_monthly.csv"), usecols=["month", "lookahead_flag"])
    month_end = pd.PeriodIndex(pd.to_datetime(ci["month"]), freq="M").end_time
    registry_snapshot = pd.Timestamp("2026-10-03")
    bad = ci[(ci["lookahead_flag"] == "after_training_clean") & (month_end < registry_snapshot)]
    assert bad.empty, f"{len(bad)} months labelled clean: {bad['month'].iloc[0]}..{bad['month'].iloc[-1]}"
