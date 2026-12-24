"""Independent tester for job "sweep" (src/lib/sweep.py + src/step5_correlation_sweep.py).

Checks (synthetic + real outputs):
  - lag sign convention "X at t-k" (k>0: X leads)
  - no look-ahead for tradeable targets: perturbing a factor value that is NOT yet public at the
    target's decision time must leave the tradeable cell unchanged; perturbing a public one must
    change it; descriptive cells are never gated
  - COVID months excluded on both the X month and the Y month
  - t-dist p-values, BH-FDR q vs an independent hand-rolled BH and statsmodels.multipletests
  - moving-block bootstrap CI sanity (ordering, determinism, coverage under the null)
  - split-half r recomputed by hand
  - real output: categories complete & valid, cell count, labels, top-table filters, checkpoint
    numbers, independent recomputation of real tradeable cells, dev-only (D8: entry <= 2024-12-31)
Methods: Benjamini & Hochberg (1995) step-up FDR; Kunsch (1989) moving-block bootstrap;
Pearson t-test p = 2*(1 - T_{n-2}(|r| sqrt((n-2)/(1-r^2)))).
Run: python -m pytest -q tests/test_sweep.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.lib.sweep import sweep
from src import step5_correlation_sweep as s5

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
SWEEP_CSV = TABLES / "corr_sweep.csv"
TOP_CSV = TABLES / "corr_sweep_top.csv"
CHECKPOINT = ROOT / "results" / "checkpoint_sweep.md"
ALLOWED_CATS = {"vegas_jets", "vegas_demand", "vegas_gaming", "draw_away", "macro_wealth", "market_control"}
DEV_END = pd.Timestamp("2024-12-31")


# ------------------------------------------------------------------ helpers
def _months(n, start="2015-01"):
    return pd.period_range(start, periods=n, freq="M")


def _bh(p):
    """Independent Benjamini-Hochberg step-up q-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.empty(m)
    out[order] = q
    return out


def _cell(out, sig, tgt, k):
    r = out[(out.signal == sig) & (out.target == tgt) & (out.lag == k)]
    assert len(r) == 1
    return r.iloc[0]


@pytest.fixture(scope="module")
def real():
    return pd.read_csv(SWEEP_CSV)


def _skipped(md):
    """Months main() leaves out: the COVID months and the months whose year-over-year base is a COVID month."""
    return md[["covid_flag", "covid_base_flag"]].max(axis=1)


@pytest.fixture(scope="module")
def inputs():
    """Rebuild X / public dates / Y / decision times exactly as step5 main() does (no sweep run)."""
    md = s5.load_model_data()
    md_dev = md.loc[md.index <= s5.DEV_END_MONTH]
    xs, ps, cat = [], [], {}
    for b, a in [(s5.build_vegas_jets, (md,)), (s5.build_factor_library, ()),
                 (s5.build_online_gambling, ()), (s5.build_casino_jet_index, (md,))]:
        x, p, c, _ = b(*a)
        if x is None:
            continue
        xs.append(x); ps.append(p); cat.update(c)
    X = pd.concat(xs, axis=1)
    X = X.loc[X.index <= s5.DEV_END_MONTH]
    P = pd.concat(ps, axis=1).reindex(index=X.index, columns=X.columns)
    y_desc, _ = s5.build_descriptive_targets(md_dev)
    y_tr, dec_tr, _ = s5.build_tradeable_targets(md_dev, s5.load_prices())
    return dict(md=md, X=X, P=P, cat=cat, y_desc=y_desc, y_tr=y_tr, dec=dec_tr)


# ------------------------------------------------------------------ synthetic: lag convention
def test_lag_sign_convention_positive_lag_means_x_leads():
    rng = np.random.default_rng(0)
    idx = _months(80)
    x = pd.Series(rng.normal(size=80), index=idx)
    y = x.shift(2)  # y_t = x_{t-2}
    out = sweep(pd.DataFrame({"x": x}), pd.DataFrame({"y": y}), range(-2, 7),
                {"category": {"x": "vegas_jets"}, "n_boot": 50})
    assert _cell(out, "x", "y", 2).pearson_r == pytest.approx(1.0, abs=1e-12)
    others = out[out.lag != 2].pearson_r.abs()
    assert (others < 0.5).all()


def test_lag_negative_means_x_after_target():
    rng = np.random.default_rng(1)
    idx = _months(80)
    x = pd.Series(rng.normal(size=80), index=idx)
    y = x.shift(-1)  # y_t = x_{t+1}
    out = sweep(pd.DataFrame({"x": x}), pd.DataFrame({"y": y}), [-1, 0, 1], {"n_boot": 50})
    assert _cell(out, "x", "y", -1).pearson_r == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------ synthetic: look-ahead gating
def _gate_setup(seed=3):
    rng = np.random.default_rng(seed)
    n = 60
    idx = _months(n, "2016-01")
    x = pd.Series(rng.normal(size=n), index=idx)
    y = pd.Series(0.5 * x.shift(1).fillna(0).values + rng.normal(size=n), index=idx)
    # signal for month m public on the 20th of month m+1; decision for target month t = 25th of t
    pub = pd.Series([(m + 1).to_timestamp() + pd.Timedelta(days=19) for m in idx], index=idx)
    dec = pd.Series([m.to_timestamp() + pd.Timedelta(days=24) for m in idx], index=idx)
    X = pd.DataFrame({"x": x})
    Y = pd.DataFrame({"trade": y, "desc": y})
    meta = dict(category={"x": "macro_wealth"}, target_type={"trade": "tradeable", "desc": "descriptive"},
                public_date=pd.DataFrame({"x": pub}), decision_time=pd.DataFrame({"trade": dec, "desc": pd.NaT}),
                n_boot=100)
    return X, Y, meta, pub, dec


def test_lookahead_lag0_fully_gated_and_lag1_open():
    X, Y, meta, *_ = _gate_setup()
    out = sweep(X, Y, [0, 1], meta)
    # lag 0: x_t public on 20th of t+1 > decision 25th of t -> never usable
    assert _cell(out, "x", "trade", 0).n == 0
    assert bool(_cell(out, "x", "trade", 0).lookahead_gated)
    # lag 1: x_{t-1} public 20th of t <= 25th of t -> usable
    assert _cell(out, "x", "trade", 1).n == 59
    # descriptive target never gated
    assert _cell(out, "x", "desc", 0).n == 60
    assert not bool(_cell(out, "x", "desc", 0).lookahead_gated)
    assert _cell(out, "x", "desc", 0).notes == "descriptive, not tradeable"


def test_lookahead_perturb_unpublished_value_does_not_change_cell():
    X, Y, meta, pub, dec = _gate_setup()
    m = X.index[30]
    # Make x_m published AFTER the decision for target month m+1 (it is used at lag 1 only there).
    pub2 = pub.copy()
    pub2[m] = dec[m + 1] + pd.Timedelta(days=1)
    meta2 = dict(meta, public_date=pd.DataFrame({"x": pub2}))
    base = sweep(X, Y, [1], meta2)
    Xp = X.copy()
    Xp.loc[m, "x"] = 1e6  # wild perturbation of the not-yet-public value
    pert = sweep(Xp, Y, [1], meta2)
    b, p = _cell(base, "x", "trade", 1), _cell(pert, "x", "trade", 1)
    assert b.n == p.n == 58
    assert b.pearson_r == pytest.approx(p.pearson_r, abs=1e-12)
    # but the descriptive (ungated) cell must react
    assert abs(_cell(pert, "x", "desc", 1).pearson_r - _cell(base, "x", "desc", 1).pearson_r) > 1e-3


def test_lookahead_perturb_published_value_changes_cell():
    X, Y, meta, *_ = _gate_setup()
    m = X.index[30]
    base = sweep(X, Y, [1], meta)
    Xp = X.copy()
    Xp.loc[m, "x"] = 50.0
    pert = sweep(Xp, Y, [1], meta)
    assert abs(_cell(pert, "x", "trade", 1).pearson_r - _cell(base, "x", "trade", 1).pearson_r) > 1e-3


def test_lookahead_boundary_and_missing_public_date():
    X, Y, meta, pub, dec = _gate_setup()
    # public only on the decision day itself -> excluded (the time of day is unknown); NaT public -> excluded
    pub2 = pub.copy()
    m = X.index[10]
    pub2[m] = dec[m + 1]
    pub2[X.index[20]] = pd.NaT
    out = sweep(X, Y, [1], dict(meta, public_date=pd.DataFrame({"x": pub2})))
    assert _cell(out, "x", "trade", 1).n == 57  # 59 - the same-day month - the NaT month


# ------------------------------------------------------------------ synthetic: COVID exclusion
def test_covid_excluded_on_x_month_and_y_month():
    rng = np.random.default_rng(5)
    idx = _months(100, "2015-01")
    x = pd.Series(rng.normal(size=100), index=idx)
    y = pd.Series(rng.normal(size=100), index=idx)
    covid = pd.Series(((idx >= pd.Period("2020-03", "M")) & (idx <= pd.Period("2022-06", "M"))).astype(int), index=idx)
    meta = {"covid_flag": covid, "n_boot": 50}
    base = sweep(pd.DataFrame({"x": x}), pd.DataFrame({"y": y}), [0, 3], meta)
    xp, yp = x.copy(), y.copy()
    xp[pd.Period("2021-01", "M")] = 1e6
    yp[pd.Period("2021-01", "M")] = -1e6
    xp[pd.Period("2022-06", "M")] = 1e6  # X in COVID used at lag 3 for target 2022-09 -> must be excluded
    pert = sweep(pd.DataFrame({"x": xp}), pd.DataFrame({"y": yp}), [0, 3], meta)
    for k in (0, 3):
        assert _cell(base, "x", "y", k).pearson_r == pytest.approx(_cell(pert, "x", "y", k).pearson_r, abs=1e-12)
    assert _cell(base, "x", "y", 0).n == 100 - 28
    assert _cell(base, "x", "y", 3).n == 100 - 3 - 28 - 3  # drop 3 edge, 28 Y-COVID, 3 X-COVID-only months


# ------------------------------------------------------------------ synthetic: p, BH, bootstrap, split-half
@pytest.fixture(scope="module")
def synth_many():
    rng = np.random.default_rng(7)
    idx = _months(120)
    X = pd.DataFrame(rng.normal(size=(120, 12)), index=idx, columns=[f"x{i}" for i in range(12)])
    Y = pd.DataFrame(rng.normal(size=(120, 3)), index=idx, columns=["a", "b", "c"])
    Y["a"] = Y["a"] + 0.6 * X["x0"].shift(1)
    out = sweep(X, Y, range(-2, 7), {"n_boot": 300, "n_jobs": 1})
    return X, Y, out


def test_pvalue_matches_t_distribution(synth_many):
    _, _, out = synth_many
    o = out.dropna(subset=["pearson_r"])
    t = o.pearson_r * np.sqrt((o.n - 2) / (1 - o.pearson_r ** 2))
    p = 2 * stats.t.sf(np.abs(t), o.n - 2)
    np.testing.assert_allclose(o.pearson_p.values, p, rtol=1e-6, atol=1e-12)


def test_bh_over_whole_sweep_matches_independent_and_statsmodels(synth_many):
    _, _, out = synth_many
    mask = out.pearson_p.notna()
    np.testing.assert_allclose(out.loc[mask, "q_bh"].values, _bh(out.loc[mask, "pearson_p"].values), rtol=1e-10)
    np.testing.assert_allclose(out.loc[mask, "q_bh"].values,
                               multipletests(out.loc[mask, "pearson_p"].values, method="fdr_bh")[1], rtol=1e-12)
    # family is the whole sweep, not per target: q must differ from a per-target BH somewhere
    per_tgt = out[mask].groupby("target").pearson_p.transform(lambda s: _bh(s.values))
    assert not np.allclose(per_tgt.values, out.loc[mask, "q_bh"].values)


def test_bootstrap_ci_sane_and_deterministic(synth_many):
    X, Y, out = synth_many
    o = out.dropna(subset=["boot_ci_low"])
    assert (o.boot_ci_low <= o.boot_ci_high).all()
    assert o.boot_ci_low.between(-1, 1).all() and o.boot_ci_high.between(-1, 1).all()
    within = ((o.boot_ci_low <= o.pearson_r) & (o.pearson_r <= o.boot_ci_high)).mean()
    assert within > 0.97
    strong = _cell(out, "x0", "a", 1)
    assert strong.boot_ci_low > 0.2  # true effect clearly excludes 0
    again = sweep(X[["x0"]], Y[["a"]], [1], {"n_boot": 300})
    assert _cell(again, "x0", "a", 1).boot_ci_low == strong.boot_ci_low  # seed 42 deterministic
    # null-coverage: ~90% of pure-noise cells should contain 0 (loose band; cells share data)
    null = o[~((o.signal == "x0") & (o.target == "a"))]
    cover0 = ((null.boot_ci_low <= 0) & (null.boot_ci_high >= 0)).mean()
    assert 0.80 < cover0 < 0.98


def test_bootstrap_perfect_correlation():
    idx = _months(60)
    x = pd.Series(np.arange(60.0) + np.sin(np.arange(60)), index=idx)
    out = sweep(pd.DataFrame({"x": x}), pd.DataFrame({"y": 3 * x + 1}), [0], {"n_boot": 200})
    c = _cell(out, "x", "y", 0)
    assert c.boot_ci_low == pytest.approx(1.0) and c.boot_ci_high == pytest.approx(1.0)


def test_split_half_by_hand(synth_many):
    X, Y, out = synth_many
    c = _cell(out, "x3", "b", 2)
    xs = X["x3"].shift(2)
    df = pd.DataFrame({"x": xs, "y": Y["b"]}).dropna()
    h1 = df.loc[pd.Period("2016-01", "M"):pd.Period("2019-12", "M")]
    h2 = df.loc[pd.Period("2022-01", "M"):pd.Period("2024-12", "M")]
    assert c.split_half1_r == pytest.approx(h1.corr().iloc[0, 1], abs=1e-10)
    assert c.split_half2_r == pytest.approx(h2.corr().iloc[0, 1], abs=1e-10)
    assert c.split_half1_n == 48 and c.split_half2_n == 36
    assert bool(c.split_half_same_sign) == (np.sign(c.split_half1_r) == np.sign(c.split_half2_r))


# ------------------------------------------------------------------ real outputs
def test_real_grid_complete(real, inputs):
    assert sorted(real.lag.unique()) == list(range(-2, 7))
    assert len(real) == real.signal.nunique() * real.target.nunique() * 9
    assert set(real.signal.unique()) == set(inputs["X"].columns)
    assert not real.duplicated(["signal", "target", "lag"]).any()


def test_real_categories_complete_and_valid(real, inputs):
    assert set(real.category.unique()) <= ALLOWED_CATS
    md_cols = set(inputs["md"].columns)
    jets = set(real.loc[real.category == "vegas_jets", "signal"])
    for c in ["vegas_yoy", "excess_natl", "excess_tebpbi", "natl_control_yoy", "bizjet_yoy",
              "bizjet_excess_natl", "longrange_yoy", "longrange_excess_natl", "lr_share", "lr_share_chg"]:
        assert c in jets
    assert {c for c in md_cols if c.startswith("foreign_")} <= jets
    # every non-empty factor in factors_monthly is in the sweep
    fm = pd.read_csv(ROOT / "data" / "factors_monthly.csv")
    fac = [c for c in fm.columns if c != "month" and not c.endswith("__public")
           and pd.to_numeric(fm[c], errors="coerce").notna().any()]
    assert set(fac) <= set(real.signal.unique())
    cats = real.drop_duplicates("signal").set_index("signal").category
    assert all(cats[c] == "vegas_demand" for c in cats.index if c.startswith(("lvcva_", "airport_")))
    assert all(cats[c] == "draw_away" for c in cats.index
               if c.startswith(("macau_", "online_", "nj_", "us_igaming", "us_online", "us_sports")))
    assert not any(c.startswith("nj_release") for c in cats.index)


def test_real_labels(real):
    desc = real[real.target_type == "descriptive"]
    tr = real[real.target_type == "tradeable"]
    assert set(tr.target.unique()) == {"hedged_sleeveA", "hedged_ngcb_window", "hedged_next_month",
                                       "hedged_sleeveA_mgm", "hedged_sleeveA_wynn"}
    assert (desc.notes == "descriptive, not tradeable").all()
    assert (~desc.lookahead_gated).all() and tr.lookahead_gated.all()
    assert real.data_mined.all()


def test_real_bh_matches_independent(real):
    mask = real.pearson_p.notna()
    np.testing.assert_allclose(real.loc[mask, "q_bh"].values, _bh(real.loc[mask, "pearson_p"].values), rtol=1e-8)


def test_real_bootstrap_ci_sane(real):
    o = real.dropna(subset=["boot_ci_low"])
    assert (o.boot_ci_low <= o.boot_ci_high).all()
    assert ((o.boot_ci_low <= o.pearson_r) & (o.pearson_r <= o.boot_ci_high)).mean() > 0.97
    assert (o.boot_block_months == 6).all() and (o.boot_n_reps == 2000).all() and (o.boot_seed == 42).all()
    assert (o.boot_ci_level == 0.9).all()


def test_real_top_table_filters(real):
    top = pd.read_csv(TOP_CSV)
    assert (top.q_bh < 0.10).all()
    assert (top.split_half_same_sign == True).all()  # noqa: E712
    assert (top.n >= 12).all() and top.data_mined.all()
    a = top.pearson_r.abs().values
    assert (np.diff(a) <= 1e-15).all()
    exp = real[(real.n >= 12) & real.pearson_r.notna() & (real.q_bh < 0.10) & (real.split_half_same_sign == True)]  # noqa: E712
    assert len(top) == len(exp)


def test_real_checkpoint_numbers(real):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    n_tests = int(((real.n >= 12) & real.pearson_r.notna()).sum())
    assert f"**{len(real)} total" in txt
    assert f"**{n_tests}**" in txt
    assert f"{round(0.05 * n_tests)}" in txt
    assert "data_mined" in txt and "MULTIPLE-TESTING" in txt


def _recompute(inputs, sig, tgt, k, drop_after=None):
    """Independent re-implementation of one tradeable cell (gating, COVID, lag)."""
    X, P, md = inputs["X"], inputs["P"], inputs["md"]
    y, dec = inputs["y_tr"][tgt], inputs["dec"][tgt]
    cov = _skipped(md)
    xs, ys = [], []
    for t in y.index:
        m = t - k
        if m not in X.index or pd.isna(y[t]) or pd.isna(X.at[m, sig]):
            continue
        if cov.get(t, 0) == 1 or cov.get(m, 0) == 1:
            continue
        if pd.isna(P.at[m, sig]) or pd.isna(dec[t]) or not (P.at[m, sig] < dec[t]):
            continue
        if drop_after is not None and dec[t] > drop_after:
            continue
        xs.append(X.at[m, sig]); ys.append(y[t])
    if len(xs) < 4:
        return len(xs), np.nan
    return len(xs), stats.pearsonr(xs, ys)[0]


@pytest.mark.parametrize("sig,tgt,k", [
    ("excess_natl", "hedged_sleeveA", 0), ("excess_natl", "hedged_sleeveA", -1),
    ("bizjet_yoy", "hedged_next_month", 1), ("lvcva_las_passengers_yoy", "hedged_sleeveA", 1),
    ("lvcva_las_passengers_yoy", "hedged_sleeveA", 2), ("mkt_SPY_mret", "hedged_next_month", 0),
    ("online_nj_igaming_win_yoy", "hedged_ngcb_window", 1),   # online-gambling factor, via the merged library
])
def test_real_tradeable_cells_recomputed_independently(real, inputs, sig, tgt, k):
    n, r = _recompute(inputs, sig, tgt, k)
    c = _cell(real, sig, tgt, k)
    assert c.n == n
    if n >= 4:
        assert c.pearson_r == pytest.approx(r, abs=1e-5)  # CSV may lag tiny price-file revisions


@pytest.mark.parametrize("tgt,k", [("hedged_sleeveA", 0), ("hedged_sleeveA", -1),
                                   ("hedged_next_month", 0), ("hedged_next_month", 1)])
def test_real_lookahead_perturbation_end_to_end(inputs, tgt, k):
    """Perturb every factor value that is NOT public by the decision time; tradeable cells must not move,
    while perturbing public values must move them."""
    X, P = inputs["X"], inputs["P"]
    sigs = ["excess_natl", "lvcva_las_passengers_yoy", "mkt_SPY_mret", "online_nj_igaming_win_yoy"]
    Y = inputs["y_tr"][[tgt]]
    dec = inputs["dec"][[tgt]]
    meta = dict(target_type={tgt: "tradeable"}, covid_flag=inputs["md"]["covid_flag"],
                public_date=P[sigs], decision_time=dec, n_boot=20)
    base = sweep(X[sigs], Y, [k], meta)
    Xp = X[sigs].copy()
    d = dec[tgt]
    hits = 0
    for s in sigs:
        for m in Xp.index:
            t = m + k
            if t in d.index and pd.notna(d[t]) and pd.notna(P.at[m, s]) and P.at[m, s] > d[t]:
                Xp.at[m, s] = 1e9; hits += 1
    assert hits > 0  # there really are unpublished values to perturb
    pert = sweep(Xp, Y, [k], meta)
    for s in sigs:
        b, p = _cell(base, s, tgt, k), _cell(pert, s, tgt, k)
        assert b.n == p.n
        if b.n >= 4:
            assert b.pearson_r == pytest.approx(p.pearson_r, abs=1e-12)


def test_dev_only_signal_months(inputs):
    assert inputs["X"].index.max() <= pd.Period("2024-12", "M")


def test_dev_only_tradeable_entries_on_or_before_2024_12_31(inputs):
    """D8: dev = trades whose ENTRY is on/before 2024-12-31. Every non-NaN tradeable target must comply."""
    y, dec = inputs["y_tr"], inputs["dec"]
    bad = {c: [str(t) for t in y.index if pd.notna(y.at[t, c]) and dec.at[t, c] > DEV_END] for c in y.columns}
    bad = {c: v for c, v in bad.items() if v}
    assert not bad, f"holdout-era entries used in sweep targets: {bad}"


def test_dev_only_real_cells_do_not_use_holdout_entries(real, inputs):
    """The published sweep cell must equal the recomputation that drops entries after 2024-12-31."""
    n_dev, _ = _recompute(inputs, "excess_natl", "hedged_sleeveA", 0, drop_after=DEV_END)
    assert _cell(real, "excess_natl", "hedged_sleeveA", 0).n == n_dev


# ==================================================================================================
# ROUND 2 (independent skeptical tester) -- exhaustive checks on the real sweep
#   - every one of the 34,830 real cells recomputed independently (lag "X at t-k", COVID on both
#     months, public<decision gate for tradeable targets): n, Pearson r, Spearman rho, split-half
#   - exhaustive value perturbation for ALL signals x 5 tradeable targets x 9 lags
#   - shifting a __public date past the decision time removes exactly that observation
#   - tradeable targets rebuilt from an independent NYSE calendar (pandas_market_calendars)
#   - BH on real output vs statsmodels (Pearson and Spearman), monotonicity
#   - bootstrap CI vs an independent moving-block bootstrap (different RNG)
#   - top table == exact filter of corr_sweep.csv, checkpoint numbers/category table
#   - casino-jet-index auto-include (in-memory file, nothing written to disk)
# Methods: Benjamini & Hochberg (1995); Kunsch (1989) moving-block bootstrap; Spearman = Pearson on
# average ranks; NYSE sessions from pandas_market_calendars.
# ==================================================================================================
import io

TRADE_TGTS = ["hedged_sleeveA", "hedged_ngcb_window", "hedged_next_month",
              "hedged_sleeveA_mgm", "hedged_sleeveA_wynn"]


_NYSE = {}


def _nyse():
    """NYSE sessions straight from pandas_market_calendars (independent of src/lib/calendar.py)."""
    if "s" not in _NYSE:
        import pandas_market_calendars as mcal
        sch = mcal.get_calendar("NYSE").schedule(start_date="2014-12-01", end_date="2025-06-30")
        i = pd.DatetimeIndex(sch.index)
        _NYSE["s"] = (i.tz_localize(None) if i.tz is not None else i).normalize()
    return _NYSE["s"]


@pytest.fixture(scope="module")
def aligned(inputs):
    """X, P, Y, decision times and covid flag on one contiguous monthly index (row shift == month shift)."""
    X, P = inputs["X"], inputs["P"]
    Y = pd.concat([inputs["y_desc"], inputs["y_tr"]], axis=1)
    idx = pd.period_range(min(X.index.min(), Y.index.min()), max(X.index.max(), Y.index.max()), freq="M")
    dec = inputs["dec"].reindex(idx)
    cov = _skipped(inputs["md"]).reindex(idx).fillna(0).astype(float) != 0
    S = _nyse()
    md = inputs["md"].reindex(idx)

    def after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right")] if pd.notna(d) else pd.NaT

    def on_after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="left")] if pd.notna(d) else pd.NaT

    def on_before(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right") - 1]

    ex = pd.DataFrame(index=idx)
    ex["hedged_sleeveA"] = [after(d) for d in md.ngcb_public]
    ex["hedged_sleeveA_mgm"] = ex["hedged_sleeveA"]
    ex["hedged_sleeveA_wynn"] = ex["hedged_sleeveA"]
    ex["hedged_ngcb_window"] = [after(on_after(d)) if pd.notna(d) else pd.NaT for d in md.ngcb_public]
    ex["hedged_next_month"] = [on_before((t + 1).end_time) for t in idx]
    return dict(idx=idx, X=X.reindex(idx), P=P.reindex(idx), Y=Y.reindex(idx), dec=dec, cov=cov,
                exit=ex, ngcb_pub=md.ngcb_public)


def _pairs(al, sig, tgt, k):
    """Independent (x, y, months) for one cell: X at t-k, both months non-COVID, gated if tradeable."""
    xk = al["X"][sig].shift(k)
    covk = al["cov"].shift(k).fillna(True).astype(bool)
    y = al["Y"][tgt]
    m = xk.notna() & y.notna() & ~al["cov"] & ~covk
    if tgt in TRADE_TGTS:
        pk = al["P"][sig].shift(k)
        d = al["dec"][tgt]
        m &= pk.notna() & d.notna() & (pk < d)
    return xk[m].values.astype(float), y[m].values.astype(float), al["idx"][m.values]


def _r(x, y):
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def indep_table(al, d20=False):
    """Independent recompute of every (signal, target, lag) cell, vectorised over signals.
    Same rules as _pairs(); with d20=True also applies decision D20 (dev = ENTIRE window <= 2024-12-31):
    tradeable trades whose EXIT is after 2024-12-31 are dropped, descriptive target months whose NGCB
    release is after 2024-12-31 are dropped, and signal values public after 2024-12-31 are dropped."""
    from scipy.stats import rankdata
    X, P, Y, idx = al["X"], al["P"], al["Y"], al["idx"]
    s1 = np.asarray((idx >= pd.Period("2016-01", "M")) & (idx <= pd.Period("2019-12", "M")))
    s2 = np.asarray((idx >= pd.Period("2022-01", "M")) & (idx <= pd.Period("2024-12", "M")))
    cov = al["cov"].values
    rows = []
    for k in range(-2, 7):
        Xk = X.shift(k)
        Pk = P.shift(k)
        covk = al["cov"].shift(k).fillna(True).astype(bool).values
        xvals = Xk.values.astype(float)
        base_m = Xk.notna().values & ~cov[:, None] & ~covk[:, None]
        if d20:
            base_m = base_m & ~(Pk.notna().values & (Pk > DEV_END).values)
        for tgt in Y.columns:
            y = Y[tgt].values.astype(float)
            ok_y = ~np.isnan(y)
            if d20 and tgt in TRADE_TGTS:
                ok_y &= (al["exit"][tgt].notna() & (al["exit"][tgt] <= DEV_END)).values
            elif d20:
                ok_y &= (al["ngcb_pub"].notna() & (al["ngcb_pub"] <= DEV_END)).values
            M = base_m & ok_y[:, None]
            if tgt in TRADE_TGTS:
                d = al["dec"][tgt]
                M = M & Pk.le(d, axis=0).values & Pk.notna().values & d.notna().values[:, None]
            for j, sig in enumerate(X.columns):
                mj = M[:, j]
                x, yy = xvals[mj, j], y[mj]
                r = _r(x, yy)
                rho = _r(rankdata(x), rankdata(yy)) if len(x) >= 4 else np.nan
                a, b = mj & s1, mj & s2
                r1 = _r(xvals[a, j], y[a]) if a.sum() >= 8 else np.nan
                r2 = _r(xvals[b, j], y[b]) if b.sum() >= 8 else np.nan
                rows.append((sig, tgt, k, int(mj.sum()), r, rho, int(a.sum()), int(b.sum()), r1, r2))
    return pd.DataFrame(rows, columns=["signal", "target", "lag", "n_i", "r_i", "rho_i", "n1_i", "n2_i", "r1_i", "r2_i"])


@pytest.fixture(scope="module")
def fresh_sweep(inputs, aligned):
    """sweep() re-run on the CURRENT input files exactly as step5 main() wires it (n_boot tiny: CI not checked)."""
    al = aligned
    tt = {c: ("tradeable" if c in TRADE_TGTS else "descriptive") for c in al["Y"].columns}
    dec = pd.DataFrame({c: (al["dec"][c] if c in TRADE_TGTS else pd.NaT) for c in al["Y"].columns}, index=al["idx"])
    meta = dict(category=inputs["cat"], target_type=tt, covid_flag=_skipped(inputs["md"]),
                public_date=al["P"], decision_time=dec, n_boot=2, n_jobs=6)
    return sweep(al["X"], al["Y"], range(-2, 7), meta)


def _compare(table, ind, label):
    m = table.merge(ind, on=["signal", "target", "lag"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts()
    bad_n = m[m.n != m.n_i]
    assert bad_n.empty, (f"{label}: {len(bad_n)} cells with wrong N; by target:\n"
                         f"{bad_n.groupby('target').size()}\n{bad_n[['signal', 'target', 'lag', 'n', 'n_i']].head(15)}")
    for a, b in [("pearson_r", "r_i"), ("spearman_rho", "rho_i"), ("split_half1_r", "r1_i"), ("split_half2_r", "r2_i")]:
        ok = m[a].notna() | m[b].notna()
        diff = (m.loc[ok, a] - m.loc[ok, b]).abs()
        assert not (diff > 1e-9).any() and m.loc[ok, a].notna().equals(m.loc[ok, b].notna()), \
            f"{label}: {int((diff > 1e-9).sum())} cells with wrong {a}; by target:\n{m.loc[ok][diff > 1e-9].groupby('target').size()}"
    assert (m.split_half1_n == m.n1_i).all() and (m.split_half2_n == m.n2_i).all(), label
    return m


def test_r2_sweep_engine_matches_independent_recompute_every_cell(fresh_sweep, aligned):
    """Engine correctness on the current inputs: all 34,830 cells (lag X at t-k, COVID on both months,
    public<decision gate for tradeable targets, Spearman, split halves, t-dist p)."""
    m = _compare(fresh_sweep, indep_table(aligned), "sweep() vs independent")
    o = m.dropna(subset=["pearson_r"])
    o = o[o.pearson_r.abs() < 1]
    t = o.pearson_r * np.sqrt((o.n - 2) / (1 - o.pearson_r ** 2))
    np.testing.assert_allclose(o.pearson_p, 2 * stats.t.sf(np.abs(t), o.n - 2), rtol=1e-6, atol=1e-12)


def test_r2_published_csv_is_fresh_and_d20_compliant(real, aligned):
    """corr_sweep.csv must equal an independent recompute on the CURRENT data files under decision D20
    (notes/ANALYSIS_PLAN.md 'DEV/HOLDOUT BOUNDARY', binding since 03:15)."""
    _compare(real, indep_table(aligned, d20=True), "corr_sweep.csv vs current data + D20")


def test_r2_d20_tradeable_targets_exit_on_or_before_2024_12_31(inputs, aligned):
    """D20 supersedes D8: the WHOLE trade window (entry AND exit) must be <= 2024-12-31."""
    y = inputs["y_tr"]
    ex = aligned["exit"].reindex(y.index)
    bad = {c: [str(t) for t in y.index if pd.notna(y.at[t, c]) and (pd.isna(ex.at[t, c]) or ex.at[t, c] > DEV_END)]
           for c in y.columns}
    bad = {c: v for c, v in bad.items() if v}
    assert not bad, f"tradeable targets whose exit uses 2025 prices (D20 'straddles_holdout'): {bad}"


@pytest.mark.parametrize("sig,tgt,k", [
    ("excess_natl", "hedged_sleeveA", 0), ("excess_natl", "hedged_sleeveA_wynn", 0),
    ("excess_natl", "hedged_next_month", 1), ("excess_natl", "strip_total_win_yoy", 0),
    ("excess_natl", "bacc_handle_yoy", 1), ("bizjet_yoy", "hold_luck", -1),
])
def test_r2_d20_real_cells_exclude_holdout_windows(real, aligned, sig, tgt, k):
    ind = indep_table(dict(aligned, X=aligned["X"][[sig]], P=aligned["P"][[sig]], Y=aligned["Y"][[tgt]]), d20=True)
    assert _cell(real, sig, tgt, k).n == ind.set_index("lag").at[k, "n_i"], \
        f"{sig} x {tgt} lag {k}: published N includes D20 holdout observations"


def test_r2_d20_checkpoint_reports_straddles_holdout():
    txt = CHECKPOINT.read_text(encoding="utf-8")
    assert "straddles_holdout" in txt, "D20 requires reporting how many items were dropped as 'straddles_holdout'"


def test_r2_tradeable_lag0_vegas_jets_opsnet_never_usable_for_next_month(real):
    # OPSNET for month t is public ~20th of t+1, after the last session of t (next-month entry) -> n = 0
    for s in ["vegas_yoy", "excess_natl", "natl_control_yoy"]:
        assert _cell(real, s, "hedged_next_month", 0).n == 0
        assert _cell(real, s, "hedged_next_month", -1).n == 0
        assert _cell(real, s, "hedged_next_month", 1).n > 40


@pytest.mark.parametrize("tgt", TRADE_TGTS)
def test_r2_exhaustive_perturbation_all_signals_all_lags(inputs, tgt):
    """For every signal and lag: values NOT public by decision time can be set to garbage without
    moving the tradeable cell; moving ONE public, used value must move it (when n>=4)."""
    X, P = inputs["X"], inputs["P"]
    Y = inputs["y_tr"][[tgt]]
    dec = inputs["dec"][[tgt]]
    cov = inputs["md"]["covid_flag"]
    meta = dict(target_type={tgt: "tradeable"}, covid_flag=cov, public_date=P, decision_time=dec, n_boot=2)
    d = dec[tgt]
    for k in (-2, -1, 0, 1, 2, 6):  # lag subset keeps runtime modest
        base = sweep(X, Y, [k], meta).set_index("signal")
        Xu, Xp = X.copy(), X.copy()
        n_unpub = 0
        for m in X.index:
            t = m + k
            if t not in d.index:
                continue
            dt = d[t]
            row_p = P.loc[m]
            if pd.isna(dt):
                unpub = pd.Series(True, index=row_p.index)
            else:
                unpub = row_p.isna() | (row_p > dt)
            cols = unpub[unpub].index
            n_unpub += int(X.loc[m, cols].notna().sum())
            Xu.loc[m, cols] = 1e9
        assert n_unpub > 0
        # one used value per signal -> perturb
        for s in X.columns:
            if base.at[s, "n"] < 4:
                continue
            for m in X.index:
                t = m + k
                if (t in d.index and pd.notna(d[t]) and pd.notna(P.at[m, s]) and P.at[m, s] < d[t]
                        and pd.notna(X.at[m, s]) and pd.notna(Y.at[t, tgt])
                        and cov.get(t, 0) != 1 and cov.get(m, 0) != 1):
                    fin = X[s].values[np.isfinite(X[s].values)]  # robust to +-inf in unused months
                    Xp.at[m, s] = X.at[m, s] + 50 * (np.std(fin) + 1)
                    break
        pu = sweep(Xu, Y, [k], meta).set_index("signal")
        pp = sweep(Xp, Y, [k], meta).set_index("signal")
        assert (pu.n == base.n).all(), f"{tgt} k={k}: n moved by unpublished perturbation"
        bad = pp.n != base.n
        assert not bad.any(), f"{tgt} k={k}: {pd.DataFrame({'base': base.n[bad], 'pert': pp.n[bad]})}"
        both = base.pearson_r.notna()
        np.testing.assert_allclose(pu.pearson_r[both], base.pearson_r[both], atol=1e-12)
        assert pu.pearson_r[~both].isna().all()
        moved = (pp.pearson_r[both] - base.pearson_r[both]).abs() > 1e-9
        assert moved.all(), f"{tgt} k={k}: public value change did not move {list(moved[~moved].index)[:5]}"


@pytest.mark.parametrize("tgt", TRADE_TGTS)
def test_r2_pushing_public_date_past_decision_drops_exactly_one_obs(inputs, tgt):
    X, P = inputs["X"], inputs["P"]
    Y = inputs["y_tr"][[tgt]]
    dec = inputs["dec"][[tgt]]
    cov = inputs["md"]["covid_flag"]
    sigs = ["excess_natl", "bizjet_yoy", "lvcva_las_passengers_yoy", "mkt_SPY_mret"]
    k = 1
    meta = dict(target_type={tgt: "tradeable"}, covid_flag=cov, public_date=P[sigs], decision_time=dec, n_boot=2)
    base = sweep(X[sigs], Y, [k], meta).set_index("signal")
    P2 = P[sigs].copy()
    d = dec[tgt]
    changed = {}
    for s in sigs:
        for m in X.index[::-1]:
            t = m + k
            if (t in d.index and pd.notna(d[t]) and pd.notna(P.at[m, s]) and P.at[m, s] < d[t]
                    and pd.notna(X.at[m, s]) and pd.notna(Y.at[t, tgt]) and cov.get(t, 0) != 1 and cov.get(m, 0) != 1):
                P2.at[m, s] = d[t] + pd.Timedelta(days=1)
                changed[s] = True
                break
    assert changed
    out = sweep(X[sigs], Y, [k], dict(meta, public_date=P2)).set_index("signal")
    for s in sigs:
        if changed.get(s):
            assert out.at[s, "n"] == base.at[s, "n"] - 1, s


@pytest.fixture(scope="module")
def nyse_sessions():
    return _nyse()


def test_r2_tradeable_targets_rebuilt_from_independent_nyse_calendar(inputs, nyse_sessions):
    S = nyse_sessions
    md = inputs["md"]
    md = md[md.index <= pd.Period("2024-12", "M")]
    px = pd.read_csv(ROOT / "data" / "prices_daily.csv", parse_dates=["date"]).set_index("date")

    def after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right")]

    def on_or_after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="left")]

    def on_or_before(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right") - 1]

    def before(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="left") - 1]

    def leg(e, x, tk):
        try:
            r = [px.at[x, t] / px.at[e, t] - 1 for t in tk]
        except KeyError:
            return np.nan
        return np.mean(r)

    def hedged(e, x, longs):
        return leg(e, x, longs) - leg(e, x, ["RRR", "BYD"])

    y, dec = inputs["y_tr"], inputs["dec"]
    n_checked = 0
    for t, row in md.iterrows():
        if pd.isna(row.opsnet_public) or pd.isna(row.ngcb_public):
            assert t not in y.index or y.loc[t].isna().all()
            continue
        ea, xa = after(row.opsnet_public), after(row.ngcb_public)
        R = on_or_after(row.ngcb_public)
        eb, xb = before(R), after(R)
        ec, xc = on_or_before(t.end_time), on_or_before((t + 1).end_time)
        exp = {
            "hedged_sleeveA": (ea, hedged(ea, xa, ["MGM", "WYNN"]) if xa > ea else np.nan),
            "hedged_sleeveA_mgm": (ea, hedged(ea, xa, ["MGM"]) if xa > ea else np.nan),
            "hedged_sleeveA_wynn": (ea, hedged(ea, xa, ["WYNN"]) if xa > ea else np.nan),
            "hedged_ngcb_window": (eb, hedged(eb, xb, ["MGM", "WYNN"])),
            "hedged_next_month": (ec, hedged(ec, xc, ["MGM", "WYNN"])),
        }
        exits = {"hedged_sleeveA": xa, "hedged_sleeveA_mgm": xa, "hedged_sleeveA_wynn": xa,
                 "hedged_ngcb_window": xb, "hedged_next_month": xc}
        for tgt, (entry, val) in exp.items():
            if entry > DEV_END or exits[tgt] > DEV_END:  # D20 (supersedes D8): entry OR exit in 2025+ -> absent
                assert pd.isna(y.at[t, tgt]) and pd.isna(dec.at[t, tgt]), (t, tgt)
                continue
            if pd.isna(val):
                assert pd.isna(y.at[t, tgt]), (t, tgt)
                continue
            assert y.at[t, tgt] == pytest.approx(val, abs=1e-12), (t, tgt)
            assert pd.Timestamp(dec.at[t, tgt]) == entry, (t, tgt)
            n_checked += 1
    assert n_checked > 300


def test_r2_real_bh_matches_statsmodels_pearson_and_spearman(real):
    for p, q in [("pearson_p", "q_bh"), ("spearman_p", "q_bh_spearman")]:
        mask = real[p].notna()
        assert real.loc[~mask, q].isna().all()
        exp = multipletests(real.loc[mask, p].values, method="fdr_bh")[1]
        np.testing.assert_allclose(real.loc[mask, q].values, exp, rtol=1e-9, atol=1e-15)
        o = real.loc[mask].sort_values(p)
        assert (np.diff(o[q].values) >= -1e-12).all()  # q monotone in p
        assert (real.loc[mask, q] >= real.loc[mask, p] - 1e-15).all()


def _mbb_ci(x, y, block=6, reps=2000, seed=12345, ci=0.90):
    """Independent moving-block bootstrap percentile CI (different RNG/seed than sweep.py)."""
    rng = np.random.RandomState(seed)
    n = len(x)
    nb = int(np.ceil(n / block))
    rs = []
    for _ in range(reps):
        st = rng.randint(0, n - block + 1, size=nb)
        ii = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        xb, yb = x[ii], y[ii]
        if xb.std() > 0 and yb.std() > 0:
            rs.append(np.corrcoef(xb, yb)[0, 1])
    return np.percentile(rs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])


@pytest.mark.parametrize("sig,tgt,k", [
    ("excess_natl", "strip_total_win_yoy", 1), ("excess_natl", "hedged_sleeveA", 0),
    ("bizjet_yoy", "bacc_handle_yoy", 0), ("lvcva_las_passengers_yoy", "slot_win_yoy", 2),
    ("mkt_SPY_mret", "hedged_next_month", 1), ("lr_share_chg", "hold_luck", 0),
])
def test_r2_bootstrap_ci_close_to_independent_mbb(aligned, sig, tgt, k):
    """sweep()'s 2000-rep, block-6, seed-42 CI on real pairs vs an independent MBB (different RNG)."""
    x, y, mo = _pairs(aligned, sig, tgt, k)
    assert len(x) >= 24
    i = pd.period_range("2000-01", periods=len(x), freq="M")  # consecutive months: pairs already aligned
    out = sweep(pd.DataFrame({"x": x}, index=i), pd.DataFrame({"y": y}, index=i), [0], {})
    c = _cell(out, "x", "y", 0)
    assert c.boot_n_reps == 2000 and c.boot_block_months == 6 and c.boot_seed == 42
    lo, hi = _mbb_ci(x, y)
    assert c.boot_ci_low == pytest.approx(lo, abs=0.06)
    assert c.boot_ci_high == pytest.approx(hi, abs=0.06)
    assert c.boot_ci_low <= c.pearson_r <= c.boot_ci_high


def test_r2_bootstrap_present_iff_n_ge_12(real):
    has = real.boot_ci_low.notna()
    assert (real.loc[has, "n"] >= 12).all()
    elig = (real.n >= 12) & real.pearson_r.notna()
    assert has[elig].mean() > 0.99


def test_r2_top_table_is_exact_filter_of_sweep(real):
    top = pd.read_csv(TOP_CSV)
    key = ["signal", "target", "lag"]
    exp = real[(real.n >= 12) & real.pearson_r.notna() & (real.q_bh < 0.10)
               & (real.split_half_same_sign == True)]  # noqa: E712
    assert set(map(tuple, top[key].values)) == set(map(tuple, exp[key].values))
    mg = top.merge(real, on=key, suffixes=("", "_all"))
    for c in ["pearson_r", "q_bh", "n", "split_half1_r", "split_half2_r", "category", "target_type"]:
        a, b = mg[c], mg[c + "_all"]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, atol=1e-12)
        else:
            assert (a == b).all(), c
    assert (top.split_half1_n >= 8).all() and (top.split_half2_n >= 8).all()
    assert (np.sign(top.split_half1_r) == np.sign(top.split_half2_r)).all()
    assert set(top.category) <= ALLOWED_CATS
    desc = top[top.target_type == "descriptive"]
    assert (desc.notes == "descriptive, not tradeable").all()


def test_r2_checkpoint_category_table_and_counts(real):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    elig = real[(real.n >= 12) & real.pearson_r.notna()]
    surv = elig[(elig.q_bh < 0.10) & (elig.split_half_same_sign == True)]  # noqa: E712
    assert f"**{len(surv)} of {len(elig)}**" in txt
    assert f"**{int(real.pearson_p.notna().sum())}** cells" in txt
    for cat, g in elig.groupby("category"):
        s = surv[surv.category == cat]
        assert f"| {cat} | {len(g)} | {len(s)} | {s.signal.nunique()} |" in txt, cat
    # expected false positives statement: 0.05 * tests, at p < 0.05
    assert f"**{0.05 * len(elig):.0f} 'significant' correlations**" in txt
    assert "p < 0.05" in txt
    # the wrong-way claim from round 1 must be gone
    assert "understate significance" not in txt


def test_r2_category_audit_consistent(real):
    aud = pd.read_csv(TABLES / "corr_sweep_factor_categories.csv").set_index("signal").category
    cats = real.drop_duplicates("signal").set_index("signal").category
    assert (aud.reindex(cats.index) == cats).all()
    assert "uncategorized" not in set(aud)
    extra = set(aud.index) - set(cats.index)
    assert set(aud[list(extra)]) <= {"dropped_empty", "dropped_nonnumeric"}
    # dropped columns really are empty / non-numeric
    fm = pd.read_csv(ROOT / "data" / "factors_monthly.csv")
    og = pd.read_csv(ROOT / "data" / "factors" / "online_gambling_monthly.csv")
    for c in extra:
        src = fm if c in fm.columns else og
        assert pd.to_numeric(src[c], errors="coerce").notna().sum() == 0, c
    # spot-check the owner's mapping rules
    assert all(cats[c] == "macro_wealth" for c in cats.index if c.startswith("extra_") and
               any(t in c for t in ("MC.PA", "RMS.PA", "CFR.SW")))
    assert cats.get("mkt_SPY_mret") == "market_control"
    # The online-gambling block reaches the sweep through the factor library as `online_<col>` (merged by
    # step0u, DECISIONS D16); the standalone file's own names must NOT also be swept (double counting).
    og_cols = [f"online_{c}" for c in og.columns if f"online_{c}" in cats.index]
    assert og_cols and all(cats[c] == "draw_away" for c in og_cols)
    assert not (set(og.columns) & set(cats.index)), "online-gambling series swept twice under two names"


def test_r2_heatmaps_exist_per_category(real):
    for cat in real.category.unique():
        for tgt in ["hedged_sleeveA", "strip_total_win_yoy"]:
            assert (ROOT / "results" / "plots" / f"corr_sweep_{cat}_{tgt}.png").exists(), (cat, tgt)


class _MemFile(io.StringIO):
    """In-memory CSV that also answers .exists() like a Path (so nothing is written to disk)."""
    def exists(self):
        return True


def test_r2_casino_jet_index_auto_included(monkeypatch, inputs):
    md = inputs["md"]
    csv = "month,casino_jet_index,casino_jet_index_yoy,note\n2019-01,1.0,,a\n2019-02,2.0,0.1,b\n2019-03,3.0,0.2,c\n"
    monkeypatch.setattr(s5, "CASINO_JET_INDEX_PATH", _MemFile(csv))
    x, p, cat, _ = s5.build_casino_jet_index(md)
    assert set(x.columns) == {"casino_jet_index", "casino_jet_index_yoy"}
    assert all(cat[c] == "vegas_jets" for c in x.columns)
    # no own __public column -> falls back to opsnet_public(t) (conservative)
    m = pd.Period("2019-02", "M")
    assert p.at[m, "casino_jet_index"] == md.at[m, "opsnet_public"]
    csv2 = "month,cji,cji__public\n2019-01,1.0,2019-02-05\n2019-02,2.0,2019-03-05\n"
    monkeypatch.setattr(s5, "CASINO_JET_INDEX_PATH", _MemFile(csv2))
    x, p, cat, _ = s5.build_casino_jet_index(md)
    assert list(x.columns) == ["cji"] and p.at[pd.Period("2019-01", "M"), "cji"] == pd.Timestamp("2019-02-05")
    # and main() wires the builder in
    import inspect
    assert "build_casino_jet_index" in inspect.getsource(s5.main)


def test_r2_no_holdout_months_anywhere_in_real_inputs(inputs):
    for k in ["y_desc", "y_tr", "dec"]:
        assert inputs[k].index.max() <= pd.Period("2024-12", "M")
    assert (inputs["dec"].stack().dropna() <= DEV_END).all()



# ==================================================================================================
# ROUND 3 (independent skeptical tester) -- end-to-end checks through step5 main() itself.
#   main() is run with sweep() replaced by a recorder that stops before any computation, and with
#   TABLES/PLOTS/RESULTS redirected to pytest's tmp_path and log_run disabled, so NOTHING in the
#   project is written. This tests the actual wiring (D20 masks, gates, meta) rather than a copy.
#   - holdout invariance: scramble every input that is only public after 2024-12-31 (2025 prices,
#     gaming prints released in 2025, aviation/factor values public in 2025) -> the sweep inputs
#     must be bit-identical; scrambling one dev-public value must change them (non-vacuous).
#   - straddles_holdout counts in the checkpoint re-derived independently (NYSE calendar).
# ==================================================================================================
class _Stop(Exception):
    pass


def _capture_main(monkeypatch, tmp_path, patches=()):
    """Run s5.main() up to the sweep() call and return the exact X, Y, lags and meta it would pass."""
    cap = {}

    def recorder(X, Y, lags, meta):
        cap.update(X=X.copy(), Y=Y.copy(), lags=list(lags), meta=meta)
        raise _Stop

    with monkeypatch.context() as mp:
        for name, val in patches:
            mp.setattr(s5, name, val)
        mp.setattr(s5, "sweep", recorder)
        for name in ("TABLES", "PLOTS", "RESULTS"):
            d = tmp_path / name.lower()
            d.mkdir(exist_ok=True)
            mp.setattr(s5, name, d)
        mp.setattr(s5, "log_run", lambda **k: None)
        with pytest.raises(_Stop):
            s5.main()
    return cap


GAMING_DESC_SRC = s5.GAMING_YOY_COLS + ["hold_luck"]


def _scramble_holdout_md(md, seed=11):
    """model_data with every value that is public only after 2024-12-31 replaced by noise."""
    rng = np.random.default_rng(seed)
    md = md.copy()
    groups = [(GAMING_DESC_SRC, "ngcb_public"), (s5.VEGAS_JETS_OPSNET, "opsnet_public"),
              (s5.VEGAS_JETS_TFMSC, "tfmsc_live_public")]
    for cols, pubc in groups:
        rows = md[pubc].isna() | (md[pubc] > DEV_END)
        for c in cols:
            md[c] = md[c].astype(float)  # int count columns -> float so noise fits
            rc = rows & md[c].notna()  # only real (non-missing) values
            md.loc[rc, c] = rng.normal(size=int(rc.sum())) * 1e3
    return md


def _scramble_builder(orig, seed):
    def wrapped(*a, **k):
        x, p, c, b = orig(*a, **k)
        if x is None:
            return x, p, c, b
        rng = np.random.default_rng(seed)
        pp = p.reindex(index=x.index, columns=x.columns)
        late = ((pp.isna() | (pp > DEV_END)) & x.notna()).values  # only real (non-missing) values
        x = x.copy().astype(float)
        noise = pd.DataFrame(rng.normal(size=x.shape) * 1e6, index=x.index, columns=x.columns)
        x = x.mask(late, noise)
        return x, p, c, b
    return wrapped


@pytest.fixture
def base_capture(monkeypatch, tmp_path):
    return _capture_main(monkeypatch, tmp_path)


def test_r3_main_sweep_inputs_dev_only_and_meta(base_capture):
    cap = base_capture
    X, Y, meta = cap["X"], cap["Y"], cap["meta"]
    P, dec = meta["public_date"], meta["decision_time"]
    assert cap["lags"] == list(range(-2, 7))  # k = -2..+6, X at t-k
    assert X.index.max() <= pd.Period("2024-12", "M") and Y.index.max() <= pd.Period("2024-12", "M")
    Pr = P.reindex(index=X.index, columns=X.columns)
    assert not (X.notna() & Pr.isna()).any().any(), "signal values with unknown public date"
    assert not (X.notna() & (Pr > DEV_END)).any().any(), "D20: signal values public in 2025 reached sweep()"
    tt = meta["target_type"]
    assert {c for c, v in tt.items() if v == "tradeable"} == set(TRADE_TGTS)
    for c in TRADE_TGTS:
        assert (Y[c].notna() <= dec[c].notna()).all(), c
        assert (dec[c].dropna() <= DEV_END).all(), c
    md = s5.load_model_data().reindex(Y.index)
    late_desc = md.ngcb_public.isna() | (md.ngcb_public > DEV_END)
    desc_cols = [c for c, v in tt.items() if v == "descriptive"]
    assert late_desc.sum() >= 2 and Y.loc[late_desc, desc_cols].isna().all().all()
    assert set(meta["category"][c] for c in X.columns) <= ALLOWED_CATS
    assert meta["n_boot"] == 2000 and meta["block_months"] == 6 and meta["seed"] == 42 and meta["ci"] == 0.90
    assert meta["n_jobs"] <= 6
    assert tuple(meta["split_half1"]) == ("2016-01", "2019-12") and tuple(meta["split_half2"]) == ("2022-01", "2024-12")


def test_r3_main_holdout_scramble_leaves_sweep_inputs_identical(monkeypatch, tmp_path, base_capture):
    """Scramble 2025 prices + every value first public after 2024-12-31 -> sweep inputs unchanged."""
    md0 = s5.load_model_data()
    px0 = s5.load_prices()
    rng = np.random.default_rng(5)
    px1 = px0.copy()
    late = px1.index > DEV_END
    num = px1.select_dtypes("number").columns
    px1.loc[late, num] = px1.loc[late, num].values * rng.uniform(0.3, 3.0, size=(int(late.sum()), len(num)))
    patches = [("load_model_data", lambda: _scramble_holdout_md(md0)), ("load_prices", lambda: px1),
               ("build_factor_library", _scramble_builder(s5.build_factor_library, 1)),
               ("build_online_gambling", _scramble_builder(s5.build_online_gambling, 2)),
               ("build_casino_jet_index", _scramble_builder(s5.build_casino_jet_index, 3))]
    cap = _capture_main(monkeypatch, tmp_path, patches)
    b = base_capture
    pd.testing.assert_frame_equal(cap["X"], b["X"], check_dtype=False)
    pd.testing.assert_frame_equal(cap["Y"], b["Y"], check_dtype=False)
    pd.testing.assert_frame_equal(cap["meta"]["decision_time"], b["meta"]["decision_time"])


def test_r3_main_dev_public_scramble_does_change_inputs(monkeypatch, tmp_path, base_capture):
    """Non-vacuity: changing a value that IS public in 2024 (excess_natl 2024-10, public 2024-11-20)
    and December-2024 WYNN prices must change the sweep inputs."""
    md0 = s5.load_model_data()
    m = pd.Period("2024-10", "M")
    assert md0.at[m, "opsnet_public"] <= DEV_END
    md1 = md0.copy()
    md1.at[m, "excess_natl"] = md1.at[m, "excess_natl"] + 123.0
    px1 = s5.load_prices().copy()
    d = px1.index[(px1.index >= "2024-12-01") & (px1.index <= DEV_END)]
    px1.loc[d, "WYNN"] = px1.loc[d, "WYNN"] * 1.5
    cap = _capture_main(monkeypatch, tmp_path, [("load_model_data", lambda: md1), ("load_prices", lambda: px1)])
    diff = cap["X"].ne(base_capture["X"]) & (cap["X"].notna() | base_capture["X"].notna())
    assert diff.values.sum() == 1 and diff.at[m, "excess_natl"]
    yd = (cap["Y"][TRADE_TGTS] - base_capture["Y"][TRADE_TGTS]).abs() > 1e-9
    assert yd.values.any(), "a dev-window price change did not reach any tradeable target"


def test_r3_checkpoint_straddles_holdout_counts_independent(inputs):
    """Re-derive the three D20 straddles_holdout counts from raw dates (NYSE sessions from
    pandas_market_calendars) and compare with results/checkpoint_sweep.md."""
    txt = CHECKPOINT.read_text(encoding="utf-8")
    X, P = inputs["X"], inputs["P"]
    n_x = int((X.notna() & P.notna() & (P > DEV_END)).sum().sum())
    md = inputs["md"]
    md = md[md.index <= pd.Period("2024-12", "M")]
    n_desc_m = int((md.ngcb_public.isna() | (md.ngcb_public > DEV_END)).sum())
    n_desc_cells = n_desc_m * len(inputs["y_desc"].columns)
    S = _nyse()

    def after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right")]

    def on_or_after(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="left")]

    def on_or_before(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="right") - 1]

    def before(d):
        return S[S.searchsorted(pd.Timestamp(d).normalize(), side="left") - 1]

    n_tr = 0
    for t, row in md.iterrows():
        if pd.isna(row.opsnet_public) or pd.isna(row.ngcb_public):
            continue
        ea, xa = after(row.opsnet_public), after(row.ngcb_public)
        R = on_or_after(row.ngcb_public)
        wins = [(ea, xa)] * 3 if xa > ea else []
        wins += [(before(R), after(R)), (on_or_before(t.end_time), on_or_before((t + 1).end_time))]
        n_tr += sum(1 for e, x in wins if e <= DEV_END < x)
    assert f"**{n_x} signal value(s)**" in txt, n_x
    assert f"**{n_desc_cells} cell(s)**" in txt and f"**{n_desc_m} descriptive-target month(s)**" in txt
    assert f"**{n_tr} tradeable target row(s)**" in txt, n_tr
    assert f"**{n_x + n_desc_cells + n_tr} total items dropped as `straddles_holdout`**" in txt


def test_r3_runs_csv_has_current_sweep_row(real):
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    r = runs[(runs.step == "step5") & (runs.variant == "full_sweep_vegas_focus")].iloc[-1]
    elig = real[(real.n >= 12) & real.pearson_r.notna()]
    surv = elig[(elig.q_bh < 0.10) & (elig.split_half_same_sign == True)]  # noqa: E712
    assert int(r.n_trades) == len(real)
    assert f"({len(elig)} with N>=12); {len(surv)} survive" in r.notes
    assert str(r.primary) in ("False", "false", "0")


def test_r3_top_table_ranked_by_abs_r_and_all_flagged_data_mined():
    top = pd.read_csv(TOP_CSV)
    assert len(top) > 0
    assert (np.diff(top.pearson_r.abs().values) <= 1e-15).all()
    assert top.data_mined.all()
    assert (top.q_bh < 0.10).all() and (top.n >= 12).all()
