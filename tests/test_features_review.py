"""
test_features_review.py -- independent skeptical review (rounds 1+2) of job "features"
(src/step7_features.py -> data/ml/features_monthly.csv, data/ml/feature_catalog.csv).

These tests do NOT reuse the builder's own helpers to compute expected values. Each check is
re-derived from the raw project files (model_data.csv, ohlcv_daily.csv, factors_monthly.csv,
release_calendar.csv) with simple, separate pandas code, so a bug in the builder cannot hide
behind the same bug in the test.

What is checked:
  1. every __public column <= decision_ts on every row (and strictly < for anything released on a
     date -- docs/DECISIONS.md D3 treats a release as public at 17:00 ET, after a 09:30 decision);
  2. each feature's __public stamp is its TRUE source release (TFMSC features vs OPSNET);
  3. perturbing data not yet public at decision_ts(t) leaves row t's features unchanged;
  4. gaming t-1 / t-2 availability logic (real data + adversarial edge cases);
  5. target_proxy window alignment, recomputed from raw prices;
  6. momentum / VIX / aviation z / controls recomputed independently;
  7. a-priori control set documented (<= 5, rationale, source columns exist);
  8. dev_sample flag vs docs/DECISIONS.md D20 (whole window on or before 2024-12-31).

Run:  python -m pytest tests/test_features_review.py -q
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.config import DATA
import src.step7_features as feat

FEATURES_CSV = DATA / "ml" / "features_monthly.csv"
CATALOG_CSV = DATA / "ml" / "feature_catalog.csv"

pytestmark = pytest.mark.skipif(
    not FEATURES_CSV.exists() or not (DATA / "model_data.csv").exists(),
    reason="real feature file / model data not built yet",
)

# Which raw source each aviation column comes from (HANDOFF "model_data.csv dictionary").
OPSNET_AVI = ["excess_natl", "vegas_yoy", "excess_tebpbi"]
TFMSC_AVI = ["longrange_excess_natl", "lr_share_chg", "bizjet_excess_natl"]

DEV_LAST_DAY = pd.Timestamp("2024-12-31")  # src/config.py DEV_END

# Every model-input feature the spec asks for (22 = 6 aviation z + 3 TFMSC-conservative variants
# + 4 gaming + 2 momentum + VIX + cny_month + 5 controls). Each must carry a <f>__public column.
EXPECTED_FEATURES = (
    [f"avi_{c}_z" for c in OPSNET_AVI + TFMSC_AVI]
    + [f"avi_{c}_z_tfmsc_cons" for c in TFMSC_AVI]
    + [f"gaming_{c}_lag" for c in ["strip_total_win_yoy", "bacc_handle_yoy", "slot_handle_yoy", "hold_luck"]]
    + ["mom_hedged_spread_1m", "mom_hedged_spread_3m", "vix_prior_close", "cny_month"]
    + ["ctrl_macau_ggr_yoy", "ctrl_consumer_sentiment", "ctrl_jet_fuel_gulf_coast_yoy",
       "ctrl_tsa_travelers_yoy", "ctrl_sp500_yoy"]
)


def _orig_cols(df):
    """Drop the model-v1 additions (casino-jet-index and F5 regime columns)."""
    keep = [c for c in df.columns if not (c.startswith(("cji_", "reg_")) or c == "meta_cji_lookahead")]
    return df[keep]


# =================================================================================== fixtures
@pytest.fixture(scope="module")
def F():
    """The written feature file, indexed by data_month. The model-v1 columns (casino index, F5 regime features) are
    tested in tests/test_step7_v1_*.py; this file covers the original builder columns."""
    return _orig_cols(pd.read_csv(FEATURES_CSV)).set_index("data_month")


@pytest.fixture(scope="module")
def MD():
    df = pd.read_csv(DATA / "model_data.csv").set_index("month")
    for c in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        df[c] = pd.to_datetime(df[c])
    return df


@pytest.fixture(scope="module")
def PX():
    """Wide adj_close for the 4 basket/hedge names + ^VIX (read independently of the builder)."""
    df = pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])
    df = df[df["ticker"].isin(["MGM", "WYNN", "RRR", "BYD", "^VIX"])]
    return df.pivot(index="date", columns="ticker", values="adj_close").sort_index()


def _hedged(px, d0, d1):
    """EW(MGM,WYNN) - EW(RRR,BYD) simple return close(d0)->close(d1). NaN if any price missing."""
    a = px.loc[[d0, d1], ["MGM", "WYNN", "RRR", "BYD"]]
    if a.isna().any().any():
        return np.nan
    r = a.iloc[1] / a.iloc[0] - 1
    return (r["MGM"] + r["WYNN"]) / 2 - (r["RRR"] + r["BYD"]) / 2


# =================================================================================== 1. timestamps
def test_every_public_column_le_decision_ts(F):
    """The core contract: no feature may be stamped later than its row's decision_ts."""
    dec = pd.to_datetime(F["decision_ts"])
    pub_cols = [c for c in F.columns if c.endswith("__public")]
    # round 2: explicit expected set instead of a bare count (round 1 hard-coded 19, which went
    # stale when the builder added the 3 *_tfmsc_cons variants -> 22).
    assert set(pub_cols) == {f + "__public" for f in EXPECTED_FEATURES}, sorted(set(pub_cols) ^ {f + "__public" for f in EXPECTED_FEATURES})
    for c in pub_cols:
        pub = pd.to_datetime(F[c])
        bad = pub.notna() & (pub > dec)
        assert not bad.any(), f"{c} later than decision_ts in {list(F.index[bad])}"
        # value present but no timestamp = unproven feature
        base = c[: -len("__public")]
        unstamped = F[base].notna() & pub.isna()
        assert not unstamped.any(), f"{base} has values with no public date: {list(F.index[unstamped])}"


def test_release_dated_features_strictly_before_decision_day(F):
    """D3: a release is public at 17:00 ET on its date, so a release ON decision day is not
    usable at the 09:30 decision. Only cny_month (calendar fact) may equal decision_ts."""
    dec = pd.to_datetime(F["decision_ts"])
    for c in [c for c in F.columns if c.endswith("__public") and c != "cny_month__public"]:
        pub = pd.to_datetime(F[c])
        same_day = pub.notna() & (pub >= dec)
        assert not same_day.any(), f"{c} public on decision day for {list(F.index[same_day])}"


def test_tfmsc_features_stamped_with_tfmsc_release_not_opsnet(F, MD):
    """longrange_excess_natl, lr_share_chg, bizjet_excess_natl come from FAA TFMSC, not OPSNET
    (HANDOFF dictionary). HANDOFF timing table: TFMSC is posted up to 31 days after month end
    ('too late live'); month-t TFMSC is only usable at the Sleeve-A decision under the labelled
    ADS-B assumption (Sleeve B version (i), tfmsc_live_public). The __public stamp must say so --
    stamping opsnet_public(t) makes the no-look-ahead proof tautological for these 3 columns."""
    dec = pd.to_datetime(F["decision_ts"])
    cons = MD.loc[F.index, "tfmsc_conservative_public"]
    n_cons_late = int((cons.values > dec.values).sum())
    opsnet = MD.loc[F.index, "opsnet_public"].dt.strftime("%Y-%m-%d")
    problems = []
    from src.lib.factors import public_date_for
    for c in TFMSC_AVI:
        stamped = F[f"avi_{c}_z__public"]
        # FX-D1: the stamp is the LATEST public date over the column's source legs; a mixed TFMSC-minus-OPSNET column is
        # legitimately stamped opsnet_public (the later leg), a pure TFMSC column must carry the TFMSC date.
        expected = public_date_for(c, MD.loc[F.index]).dt.strftime("%Y-%m-%d")
        if not (stamped == expected).all():
            problems.append(c)
    cat = pd.read_csv(CATALOG_CSV).set_index("feature")
    undocumented = [c for c in TFMSC_AVI
                    if "tfmsc" not in str(cat.loc[f"avi_{c}_z", "public_time_rule"]).lower()]
    assert not problems and not undocumented, (
        f"TFMSC features stamped with opsnet_public: {problems}; catalog rule does not mention "
        f"TFMSC/assumption: {undocumented}. Under the conservative TFMSC date, month-t values are "
        f"NOT public at decision_ts in {n_cons_late}/{len(F)} rows."
    )


def test_opsnet_aviation_public_is_opsnet_release(F, MD):
    """The 3 OPSNET-derived z-scores are public at opsnet_public(t) and decision_ts is the next
    NYSE session after it."""
    opsnet = MD.loc[F.index, "opsnet_public"]
    for c in OPSNET_AVI:
        assert (pd.to_datetime(F[f"avi_{c}_z__public"]).values == opsnet.values).all()
    assert (pd.to_datetime(F["decision_ts"]).values > opsnet.values).all()


# =================================================================================== 2. perturbation
PERTURB_MONTHS = ["2017-06", "2019-11", "2023-03"]


def _small_inputs(tmp_path):
    """Write compact copies of the real inputs (only the columns/tickers the builder reads),
    so the 3 rebuilds below stay cheap."""
    md = pd.read_csv(DATA / "model_data.csv")
    px = pd.read_csv(DATA / "ohlcv_daily.csv")
    px = px[px["ticker"].isin(feat.PRICE_TICKERS)]
    fac = pd.read_csv(DATA / "factors_monthly.csv")
    keep = ["month"] + [c for s in feat.CONTROL_FACTORS.values() for c in (s, s + "__public")]
    fac = fac[keep]
    ce = pd.read_csv(DATA / "corporate_events.csv")
    return md, px, fac, ce


def _write(tmp_path, md, px, fac, ce, tag):
    paths = {k: tmp_path / f"{tag}_{k}.csv" for k in ("md", "px", "fac", "ce")}
    md.to_csv(paths["md"], index=False)
    px.to_csv(paths["px"], index=False)
    fac.to_csv(paths["fac"], index=False)
    ce.to_csv(paths["ce"], index=False)
    # z_regime="policy": the written file's z history leaves out the D48 policy-RESTRICTED months
    return _orig_cols(feat.build_features(paths["md"], paths["px"], paths["fac"], paths["ce"], z_regime="policy")).set_index("data_month")


def test_perturbing_not_yet_public_data_leaves_features_unchanged(tmp_path, F):
    """For several rows t: scramble everything NOT public by decision_ts(t) -- aviation values
    of later months, gaming values whose NGCB release is on/after decision_ts, prices dated
    on/after decision_ts, factor values whose __public is on/after decision_ts -- rebuild, and
    require row t's features (and their __public stamps) to be bit-identical. target_proxy is
    expected to CHANGE (proves the perturbation actually bit)."""
    rng = np.random.default_rng(123)
    md0, px0, fac0, ce0 = _small_inputs(tmp_path)
    base = _write(tmp_path, md0, px0, fac0, ce0, "base")
    feat_cols = [c for c in base.columns if c.startswith(("avi_", "gaming_", "mom_", "vix_", "cny_", "ctrl_"))]
    feat_cols += ["meta_gaming_lag_used", "decision_ts", "meta_pre_close_date"]

    aviation_raw = ["vegas_yoy", "natl_control_yoy", "excess_natl", "tebpbi_control_yoy", "excess_tebpbi",
                    "lr_share", "lr_share_chg", "longrange_yoy", "bizjet_yoy",
                    "longrange_excess_natl", "bizjet_excess_natl"]
    gaming_raw = feat.GAMING_COLS

    for t in PERTURB_MONTHS:
        dec = pd.Timestamp(base.loc[t, "decision_ts"])
        md, px, fac = md0.copy(), px0.copy(), fac0.copy()
        # aviation: months after t are released after opsnet_public(t) -> scramble
        later = md["month"] > t
        md.loc[later, aviation_raw] = rng.normal(0, 50, (later.sum(), len(aviation_raw)))
        # gaming: anything not released strictly before decision_ts -> scramble
        ngcb = pd.to_datetime(md["ngcb_public"])
        g_future = ngcb >= dec
        md.loc[g_future, gaming_raw] = rng.normal(0, 50, (g_future.sum(), len(gaming_raw)))
        # prices on/after decision day -> scramble
        p_future = pd.to_datetime(px["date"]) >= dec
        px.loc[p_future, "adj_close"] = px.loc[p_future, "adj_close"] * rng.uniform(0.5, 1.5, p_future.sum())
        # factors: values not public before decision day -> scramble
        for s in feat.CONTROL_FACTORS.values():
            f_future = pd.to_datetime(fac[s + "__public"]) >= dec
            fac.loc[f_future, s] = rng.normal(0, 1000, f_future.sum())

        pert = _write(tmp_path, md, px, fac, ce0, f"pert_{t}")
        a, b = base.loc[t, feat_cols], pert.loc[t, feat_cols]
        diff = [c for c in feat_cols if not ((pd.isna(a[c]) and pd.isna(b[c])) or a[c] == b[c])]
        assert not diff, f"row {t}: features changed when only future data was perturbed: {diff}"
        assert base.loc[t, "target_proxy"] != pert.loc[t, "target_proxy"], "perturbation did not bite"

    # the unperturbed rebuild from compact inputs must reproduce the written file exactly
    common = [c for c in F.columns]
    re = base.reset_index()[["data_month"] + [c for c in common]]
    pd.testing.assert_frame_equal(
        _orig_cols(pd.read_csv(FEATURES_CSV)),
        pd.read_csv(io.StringIO(re.to_csv(index=False))),
        check_dtype=False,
    )


def test_tfmsc_month_t_feature_depends_on_unreleased_data_under_conservative_timing(tmp_path, MD):
    """Documents the TFMSC exposure concretely: perturb ONLY month t's TFMSC long-range value
    (not public until tfmsc_conservative_public(t), which is after decision_ts(t)); the
    month-t longrange z-score changes. Passing = exposure confirmed (it is only legitimate
    under the labelled live ADS-B assumption)."""
    t = "2019-11"
    dec = feat.decision_ts_for(MD.loc[t, "opsnet_public"])
    assert MD.loc[t, "tfmsc_conservative_public"] > dec
    z0 = feat.aviation_z_tables(MD)["longrange_excess_natl"][t]
    md2 = MD.copy()
    md2.loc[t, "longrange_excess_natl"] += 100.0
    z1 = feat.aviation_z_tables(md2)["longrange_excess_natl"][t]
    assert z0 != z1


# =================================================================================== 3. gaming lag
def test_gaming_lag_independent_recompute_real(F, MD):
    """Per row: lag 1 iff ngcb_public(t-1) < decision_ts(t); else lag 2 iff ngcb_public(t-2) <
    decision_ts; values must equal model_data's month t-lag values; __public = that NGCB date."""
    for t, row in F.iterrows():
        dec = pd.Timestamp(row["decision_ts"])
        want_lag, want_m = np.nan, None
        for lag in (1, 2):
            m = (pd.Period(t, "M") - lag).strftime("%Y-%m")
            if m in MD.index and pd.notna(MD.loc[m, "ngcb_public"]) and MD.loc[m, "ngcb_public"] < dec:
                want_lag, want_m = lag, m
                break
        assert (pd.isna(want_lag) and pd.isna(row["meta_gaming_lag_used"])) or row["meta_gaming_lag_used"] == want_lag, t
        for c in feat.GAMING_COLS:
            got = row[f"gaming_{c}_lag"]
            exp = MD.loc[want_m, c] if want_m else np.nan
            assert (pd.isna(got) and pd.isna(exp)) or got == pytest.approx(exp, rel=0, abs=1e-12), (t, c)
            if want_m:
                assert pd.Timestamp(row[f"gaming_{c}_lag__public"]) == MD.loc[want_m, "ngcb_public"]
                # month t's OWN NGCB report must never be the one used
                assert want_m < t


def test_gaming_lag_edge_cases_synthetic():
    """Adversarial: NGCB(t-1) released exactly ON decision day -> not usable (strict <) -> t-2.
    Released the session before decision day -> usable. Missing date -> skip."""
    idx = ["2021-01", "2021-02", "2021-03"]
    md = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in feat.GAMING_COLS}, index=idx)
    dec = pd.Timestamp("2021-04-21")
    md["ngcb_public"] = [pd.Timestamp("2021-02-26"), pd.Timestamp("2021-04-21"), pd.Timestamp("2021-04-28")]
    vals, lag, pub = feat.lag_gaming_block(md, "2021-03", dec)
    assert lag == 2 and pub == pd.Timestamp("2021-02-26") and vals["hold_luck"] == 1.0

    md.loc["2021-02", "ngcb_public"] = pd.Timestamp("2021-04-20")
    vals, lag, pub = feat.lag_gaming_block(md, "2021-03", dec)
    assert lag == 1 and vals["hold_luck"] == 2.0

    md.loc["2021-02", "ngcb_public"] = pd.NaT
    vals, lag, pub = feat.lag_gaming_block(md, "2021-03", dec)
    assert lag == 2


# =================================================================================== 4. target window
def test_target_window_alignment_and_proxy_recompute(F, MD, PX):
    """pre_close = last session before decision_ts (= opsnet_public(t) itself, since opsnet_public
    is already rolled to a session and info is public at 17:00 that day); target_end = first
    session after ngcb_public(t); target_proxy recomputed from raw adjusted closes."""
    sessions = PX["MGM"].dropna().index
    n_checked = 0
    for t, row in F.iterrows():
        dec, pre, end = (pd.Timestamp(row[c]) for c in ("decision_ts", "meta_pre_close_date", "target_end"))
        ops, ngcb = MD.loc[t, "opsnet_public"], MD.loc[t, "ngcb_public"]
        assert pre < dec <= end, t
        assert pre >= ops, f"{t}: pre_close {pre} is before info release {ops}"
        assert end > ngcb, t
        if dec <= sessions[-1]:
            assert pre == sessions[sessions < dec][-1], t           # previous price session
            assert dec == sessions[sessions > ops][0], t           # next session after release
        if end <= sessions[-1] and end in PX.index and pre in PX.index:
            exp = _hedged(PX, pre, end)
            got = row["target_proxy"]
            if not row["dev_sample"]:                  # FX-D7: a holdout row's proxy label is NaN until the holdout is unlocked
                assert pd.isna(got), t
                continue
            assert (pd.isna(exp) and pd.isna(got)) or got == pytest.approx(exp, abs=1e-12), t
            n_checked += 1
    assert n_checked > 100


def test_momentum_and_vix_recompute(F, PX):
    """1m/3m = hedged return over the 21/63 sessions ENDING at pre_close (never touching
    decision day); VIX = ^VIX close on pre_close."""
    sessions = PX["MGM"].dropna().index
    for t, row in F.iterrows():
        pre = pd.Timestamp(row["meta_pre_close_date"])
        if pre not in sessions:
            continue
        i = sessions.get_loc(pre)
        for lab, n in (("1m", 21), ("3m", 63)):
            if i - n < 0:
                continue
            exp = _hedged(PX, sessions[i - n], pre)
            got = row[f"mom_hedged_spread_{lab}"]
            assert (pd.isna(exp) and pd.isna(got)) or got == pytest.approx(exp, abs=1e-12), (t, lab)
        v = PX.loc[pre, "^VIX"] if pre in PX.index else np.nan
        assert (pd.isna(v) and pd.isna(row["vix_prior_close"])) or row["vix_prior_close"] == pytest.approx(v), t


# =================================================================================== 5. aviation z
def test_aviation_z_independent_loop(F, MD):
    """Plain-loop expanding z: history = months strictly before t, not in the D48 policy-RESTRICTED set, non-NaN;
    NaN until 12 such months; std ddof=1."""
    months = list(MD.index)
    restricted = set(feat.regime_exclude_months(MD, "policy"))
    for c in feat.AVIATION_COLS:
        for t in F.index:
            i = months.index(t)
            hist = MD.iloc[:i]
            hist = hist.loc[(~hist.index.isin(restricted)) & hist[c].notna(), c].astype(float)
            x = MD.loc[t, c]
            exp = np.nan if len(hist) < 12 or pd.isna(x) else (x - hist.mean()) / hist.std(ddof=1)
            got = F.loc[t, f"avi_{c}_z"]
            assert (pd.isna(exp) and pd.isna(got)) or got == pytest.approx(exp, rel=1e-9, abs=1e-12), (c, t)


# =================================================================================== 6. controls
def test_controls_independent_recompute_and_sanctioned_reader(F):
    """Each control = latest factor month whose __public is <= decision_ts (non-NaN value).
    Recomputed for all rows from the raw file; plus src.lib.factors.as_of() on 2 rows."""
    fac = pd.read_csv(DATA / "factors_monthly.csv")
    for fname, src in feat.CONTROL_FACTORS.items():
        assert src in fac.columns and src + "__public" in fac.columns, src
        pub = pd.to_datetime(fac[src + "__public"])
        for t, row in F.iterrows():
            dec = pd.Timestamp(row["decision_ts"])
            ok = pub.notna() & (pub <= dec) & fac[src].notna()
            if not ok.any():
                assert pd.isna(row[fname]) and pd.isna(row[fname + "__public"]), (fname, t)
                continue
            j = ok[ok].index[-1]
            assert row[fname] == pytest.approx(float(fac.loc[j, src])), (fname, t)
            assert pd.Timestamp(row[fname + "__public"]) == pub[j], (fname, t)
    from src.lib.factors import as_of
    for t in ("2018-05", "2024-06"):
        s = as_of(pd.Timestamp(F.loc[t, "decision_ts"]))
        for fname, src in feat.CONTROL_FACTORS.items():
            ref = s.get(src, np.nan)
            assert (pd.isna(ref) and pd.isna(F.loc[t, fname])) or F.loc[t, fname] == pytest.approx(ref), (t, fname)


def test_control_set_is_small_documented_and_apriori():
    """<= 5 draw_away/macro controls, each with a written rationale, each source column present
    in factors_monthly.csv; online gambling omission is factual (not in factors_monthly yet)."""
    cat = pd.read_csv(CATALOG_CSV).set_index("feature")
    ctrls = cat[cat["category"] == "draw_away"]
    assert 1 <= len(ctrls) <= 5
    assert set(ctrls.index) == set(feat.CONTROL_FACTORS)
    assert ctrls["rationale"].fillna("").str.len().min() > 40
    for f, src in feat.CONTROL_FACTORS.items():
        assert src in cat.loc[f, "source_column"]
    # online gambling IS in factors_monthly.csv now; it enters only as an F5 (A2) regime feature, never as a control
    assert not any("online" in v.lower() for v in feat.CONTROL_FACTORS.values())
    # catalog covers every base column, and nothing in the feature set is the target
    F_cols = pd.read_csv(FEATURES_CSV, nrows=0).columns
    base = [c for c in F_cols if not c.endswith("__public")]
    assert set(base) <= set(cat.index)
    for c in ("feature", "source_column", "category", "public_time_rule", "transformation"):
        assert c in cat.reset_index().columns


# =================================================================================== 7. dev flag
def test_dev_sample_flag_basic(F):
    """dev rows never extend beyond data month 2024-12; 2025+ rows never flagged dev."""
    months = pd.Series(F.index, index=F.index)
    assert not F.loc[months > "2024-12", "dev_sample"].astype(bool).any()
    assert F.index.min() == "2016-01" and F.index.max() == "2026-08" and len(F) == 128


def test_dev_sample_flag_follows_D20_whole_window(F):
    """docs/DECISIONS.md D20 (supersedes D8): development sample = the WHOLE window (entry
    through exit, model targets) on or before 2024-12-31; Nov/Dec 2024 data months move to the
    holdout because they use 2025 prices. A dev row whose decision_ts or target_end is in 2025
    leaks holdout prices into training labels."""
    end = pd.to_datetime(F["target_end"])
    dec = pd.to_datetime(F["decision_ts"])
    expected = end <= DEV_LAST_DAY
    bad = F.index[F["dev_sample"].astype(bool) != expected]
    detail = {m: (F.loc[m, "decision_ts"], F.loc[m, "target_end"]) for m in bad}
    assert len(bad) == 0, f"dev_sample disagrees with D20 for {detail}"
    assert not (F["dev_sample"].astype(bool) & (dec > DEV_LAST_DAY)).any()



# =================================================================================== ROUND 2
# Round-2 additions (independent tester). Same rule as round 1: expected values come from raw
# files / plain pandas, not from the builder's helpers. Each rebuild uses the compact inputs from
# _small_inputs() (~6 s per build) to keep CPU modest.

ID_META_TARGET = {"decision_ts", "target_end", "dev_sample", "straddles_holdout", "covid_flag",
                  "meta_pre_close_date", "meta_gaming_lag_used", "meta_corp_event_flag", "target_proxy"}


def _same(a, b):
    """NaN-aware equality (blank CSV strings count as NaN)."""
    na = pd.isna(a) or a == ""
    nb = pd.isna(b) or b == ""
    if na or nb:
        return na and nb
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return abs(float(a) - float(b)) <= 1e-12
    return str(a) == str(b)


def test_r2_feature_set_is_exactly_spec_and_target_is_not_a_feature(F):
    """Every non-id/meta/target column is a spec'd feature with a __public twin; target_proxy has
    NO __public twin (it is a label, realised after decision_ts) and equals no feature column."""
    base = [c for c in F.columns if not c.endswith("__public")]
    features = [c for c in base if c not in ID_META_TARGET]
    assert sorted(features) == sorted(EXPECTED_FEATURES)
    assert "target_proxy__public" not in F.columns
    tp = F["target_proxy"]
    for c in features:
        both = tp.notna() & F[c].notna()
        assert not (both.sum() > 10 and np.allclose(F.loc[both, c], tp[both])), f"{c} duplicates the target"


def test_r2_assert_no_lookahead_really_raises():
    """The builder's own guard must fire on a late stamp, and must not fire on an equal stamp."""
    ok = pd.DataFrame({"data_month": ["2019-01"], "decision_ts": ["2019-02-21"], "x": [1.0],
                       "x__public": ["2019-02-21"]})
    feat._assert_no_lookahead(ok)
    bad = ok.assign(x__public=["2019-02-22"])
    with pytest.raises(AssertionError):
        feat._assert_no_lookahead(bad)


TRUNC_MONTHS = ["2016-06", "2020-02", "2022-07", "2024-12"]


def test_r2_truncating_to_information_set_reproduces_row(tmp_path, F):
    """Stronger than perturbation: for row t, DELETE everything not known at decision_ts(t)
    (model_data months > t; gaming values whose NGCB release is on/after decision_ts; prices dated
    on/after decision_ts; factor values public on/after decision_ts), rebuild, and require row t's
    features + __public stamps to be identical. Catches any full-sample statistic (e.g. a z-score
    that peeks at later months), which a scramble-only test can miss.
    TFMSC month-t values are kept: they are 'known' only under the labelled live-ADS-B assumption
    (the conservative variant is tested separately below)."""
    md0, px0, fac0, ce0 = _small_inputs(tmp_path)
    keep = [c for c in F.columns if c.startswith(("avi_", "gaming_", "mom_", "vix_", "cny_", "ctrl_"))]
    keep += ["decision_ts", "meta_pre_close_date", "meta_gaming_lag_used", "covid_flag", "target_end"]
    for t in TRUNC_MONTHS:
        dec = pd.Timestamp(F.loc[t, "decision_ts"])
        md = md0[md0["month"] <= t].copy()
        g_late = pd.to_datetime(md["ngcb_public"]) >= dec
        md.loc[g_late, feat.GAMING_COLS] = np.nan
        px = px0[pd.to_datetime(px0["date"]) < dec].copy()
        fac = fac0.copy()
        for s in feat.CONTROL_FACTORS.values():
            fac.loc[pd.to_datetime(fac[s + "__public"]) >= dec, s] = np.nan
        tr = _write(tmp_path, md, px, fac, ce0, f"trunc_{t}")
        tr = pd.read_csv(io.StringIO(tr.reset_index().to_csv(index=False))).set_index("data_month")
        diff = [c for c in keep if not _same(F.loc[t, c], tr.loc[t, c])]
        assert not diff, f"row {t} depends on information not public at {dec.date()}: " + str(
            {c: (F.loc[t, c], tr.loc[t, c]) for c in diff})
        assert pd.isna(tr.loc[t, "target_proxy"]), "truncation did not remove the target's future prices"


def test_r2_tfmsc_conservative_variant_is_assumption_free(tmp_path, F, MD):
    """The *_tfmsc_cons variant must NOT move when month t's own TFMSC data (unpublished at
    decision_ts under conservative timing) is scrambled, must be stamped tfmsc_conservative_public
    (t-1) strictly before decision_ts, and must equal the month t-1 primary z (alignment)."""
    dec = pd.to_datetime(F["decision_ts"])
    prev = [(pd.Period(t, "M") - 1).strftime("%Y-%m") for t in F.index]
    exp_pub = pd.Series([MD.loc[m, "tfmsc_conservative_public"] if m in MD.index else pd.NaT for m in prev],
                        index=F.index)
    # every month t's OWN conservative release is after decision_ts -> genuinely unusable
    own = MD.loc[F.index, "tfmsc_conservative_public"]
    assert (own.values > dec.values).all()
    for c in TFMSC_AVI:
        cons, pub = F[f"avi_{c}_z_tfmsc_cons"], pd.to_datetime(F[f"avi_{c}_z_tfmsc_cons__public"])
        has = cons.notna()
        assert has.sum() > 100
        assert (pub[has] == exp_pub[has]).all(), c
        assert (pub[has] < dec[has]).all(), c
        # alignment: cons(t) == primary z(t-1) whenever row t-1 is in the file
        for t, m in zip(F.index, prev):
            if m in F.index and has[t]:
                assert cons[t] == pytest.approx(F.loc[m, f"avi_{c}_z"], abs=1e-12), (c, t)

    md0, px0, fac0, ce0 = _small_inputs(tmp_path)
    rng = np.random.default_rng(7)
    # one rebuild per row: scramble month t's TFMSC values AND every later month's (none of them
    # is public by decision_ts(t) under conservative timing). Perturbing an EARLIER month would
    # legitimately move later z-scores through the expanding history, so each t gets its own build.
    for t in ["2018-08", "2021-10", "2023-11"]:
        md = md0.copy()
        hit = md["month"] >= t
        md.loc[hit, TFMSC_AVI] = md.loc[hit, TFMSC_AVI] + rng.normal(0, 40, (int(hit.sum()), 3))
        pert = _write(tmp_path, md, px0, fac0, ce0, f"tfmsc_cons_{t}")
        for c in TFMSC_AVI:
            assert _same(F.loc[t, f"avi_{c}_z_tfmsc_cons"], pert.loc[t, f"avi_{c}_z_tfmsc_cons"]), (t, c)
        # the primary (live-assumption) z DOES move -- the assumption is load-bearing
        assert any(F.loc[t, f"avi_{c}_z"] != pert.loc[t, f"avi_{c}_z"]
                   for c in TFMSC_AVI if pd.notna(F.loc[t, f"avi_{c}_z"]))


def test_r2_gaming_fallback_through_full_build(tmp_path, F, MD):
    """End-to-end (not just lag_gaming_block): delay NGCB(t-1) to land ON decision day for one
    row -> t-2 is used and stamped; delay both t-1 and t-2 past decision day for another row ->
    all gaming features NaN with blank stamps. Unrelated rows unchanged."""
    md0, px0, fac0, ce0 = _small_inputs(tmp_path)
    md = md0.set_index("month")
    t1, t2 = "2019-04", "2023-09"
    dec1, dec2 = pd.Timestamp(F.loc[t1, "decision_ts"]), pd.Timestamp(F.loc[t2, "decision_ts"])
    md.loc["2019-03", "ngcb_public"] = dec1.strftime("%Y-%m-%d")            # same day -> not usable
    for m in ("2023-08", "2023-07"):
        md.loc[m, "ngcb_public"] = (dec2 + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    out = _write(tmp_path, md.reset_index(), px0, fac0, ce0, "gaming_fb")

    assert out.loc[t1, "meta_gaming_lag_used"] == 2
    for c in feat.GAMING_COLS:
        exp = MD.loc["2019-02", c]
        assert _same(out.loc[t1, f"gaming_{c}_lag"], exp), c
        assert pd.Timestamp(out.loc[t1, f"gaming_{c}_lag__public"]) == MD.loc["2019-02", "ngcb_public"]
        assert pd.isna(out.loc[t2, f"gaming_{c}_lag"])
        assert _same(out.loc[t2, f"gaming_{c}_lag__public"], np.nan)
    assert pd.isna(out.loc[t2, "meta_gaming_lag_used"])
    # untouched row elsewhere is identical
    for c in [f"gaming_{g}_lag" for g in feat.GAMING_COLS]:
        assert _same(F.loc["2017-06", c], out.loc["2017-06", c])


def test_r2_real_data_gaming_t1_margin(F, MD):
    """Real data never needs the t-2 fallback; check the tightest margin so a calendar change that
    pushes NGCB(t-1) near decision day is caught here, not silently."""
    assert (F["meta_gaming_lag_used"] == 1).all()
    margins = []
    for t in F.index:
        m = (pd.Period(t, "M") - 1).strftime("%Y-%m")
        margins.append((pd.Timestamp(F.loc[t, "decision_ts"]) - MD.loc[m, "ngcb_public"]).days)
    assert min(margins) >= 7, f"NGCB(t-1) within a week of decision_ts: min margin {min(margins)} days"


def test_r2_target_proxy_endpoints_exact(tmp_path, F, PX):
    """target_proxy is close(pre_close)->close(target_end). Perturb prices on single sessions:
    the session BEFORE pre_close, the session AFTER target_end, and an interior session (decision
    day itself) must NOT change it; pre_close and target_end closes MUST change it."""
    md0, px0, fac0, ce0 = _small_inputs(tmp_path)
    sessions = PX["MGM"].dropna().index

    def nb(d, k):
        return sessions[sessions.get_loc(pd.Timestamp(d)) + k]

    plan = {}  # data_month -> (dates to perturb, should_change)
    r = F.loc["2018-05"]
    plan["2018-05"] = ([nb(r["meta_pre_close_date"], -1), nb(r["target_end"], +1)], False)
    r = F.loc["2019-05"]
    plan["2019-05"] = ([pd.Timestamp(r["meta_pre_close_date"])], True)
    r = F.loc["2022-10"]
    plan["2022-10"] = ([pd.Timestamp(r["target_end"])], True)
    r = F.loc["2023-05"]
    assert pd.Timestamp(r["decision_ts"]) < pd.Timestamp(r["target_end"])
    plan["2023-05"] = ([pd.Timestamp(r["decision_ts"])], False)

    px = px0.copy()
    d = pd.to_datetime(px["date"])
    for dates, _ in plan.values():
        sel = d.isin(dates)
        # opposite-signed shocks so the hedged spread cannot cancel out
        px.loc[sel & px["ticker"].isin(["MGM", "WYNN"]), "adj_close"] *= 1.10
        px.loc[sel & px["ticker"].isin(["RRR", "BYD"]), "adj_close"] *= 0.90
    out = _write(tmp_path, md0, px, fac0, ce0, "tgt_ends")
    for t, (_, should_change) in plan.items():
        a, b = F.loc[t, "target_proxy"], out.loc[t, "target_proxy"]
        assert pd.notna(a)
        assert (abs(a - b) > 1e-9) == should_change, (t, a, b)


def test_r2_controls_match_sanctioned_reader_at_dev_boundary(F):
    """src.lib.factors.as_of() (the sanctioned reader) on the first, last and dev-boundary rows."""
    from src.lib.factors import as_of
    for t in (F.index[0], "2024-10", "2024-11", "2024-12", F.index[-1]):
        s = as_of(pd.Timestamp(F.loc[t, "decision_ts"]))
        for fname, src in feat.CONTROL_FACTORS.items():
            assert _same(F.loc[t, fname], s.get(src, np.nan)) or \
                F.loc[t, fname] == pytest.approx(s.get(src, np.nan), abs=1e-9), (t, fname)


def test_r2_control_values_are_post_month_end_releases(F):
    """Each control's release must fall on/after the END of the factor month it reports (a monthly
    figure cannot be public before the month is over) -- guards against a factor table whose
    __public was set to the month START; and every used control is strictly older than decision_ts."""
    fac = pd.read_csv(DATA / "factors_monthly.csv")
    fac["month"] = pd.to_datetime(fac["month"])
    for fname, src in feat.CONTROL_FACTORS.items():
        d = fac[["month", src, src + "__public"]].dropna()
        pub = pd.to_datetime(d[src + "__public"])
        assert (pub >= d["month"] + pd.offsets.MonthEnd(0)).all(), src
        p = pd.to_datetime(F[fname + "__public"])
        gap = (pd.to_datetime(F["decision_ts"]) - p).dt.days[p.notna()]
        assert gap.min() >= 1, (fname, gap.min())


def test_r2_catalog_quality(F):
    """Catalog: unique feature names, every model feature has a non-empty public-time rule and
    transformation, categories from a closed set, controls carry an a-priori rationale citing the
    plan, <= 5 controls, target labelled as a proxy."""
    cat = pd.read_csv(CATALOG_CSV)
    assert cat["feature"].is_unique
    c = cat.set_index("feature")
    allowed = {"id", "meta", "target", "aviation", "gaming", "momentum", "macro", "calendar", "draw_away",
               "casino_index", "vegas_jets_lookahead", "regime_f5"}      # the last three: model-v1 additions
    assert set(c["category"]) <= allowed, set(c["category"]) - allowed
    for f in EXPECTED_FEATURES:
        for col in ("public_time_rule", "transformation"):
            v = c.loc[f, col]
            assert pd.notna(v) and len(str(v)) > 5, (f, col)
    ctrl = c[c["category"] == "draw_away"]
    assert len(ctrl) <= 5
    assert ctrl["rationale"].str.contains("ANALYSIS_PLAN|standard", regex=True).sum() >= 4
    assert c.loc["target_proxy", "category"] == "target"
    assert "PROXY" in str(c.loc["target_proxy", "transformation"]).upper()


def test_r2_dev_flag_and_covid_passthrough(F, MD):
    """dev_sample is boolean; every dev row's data month <= 2024-12; exactly 2024-11/2024-12
    straddle into the holdout (D20); covid_flag passes through model_data unchanged
    (2020-03..2022-06) so downstream can skip those rows."""
    dev = F["dev_sample"].astype(str).str.lower().map({"true": True, "false": False})
    assert dev.notna().all()
    assert (pd.Series(F.index[dev.values]) <= "2024-12").all()
    strad = F["straddles_holdout"].astype(str).str.lower() == "true"
    assert set(F.index[strad.values]) == {"2024-11", "2024-12"}
    assert (F["covid_flag"].values == MD.loc[F.index, "covid_flag"].values).all()
    cov = sorted(F.index[F["covid_flag"] == 1])
    assert cov[0] == "2020-03" and cov[-1] == "2022-06" and len(cov) == 28
    assert int(dev.sum()) == 106
