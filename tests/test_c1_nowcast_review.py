"""
tests/test_c1_nowcast_review.py -- independent skeptical review of src/conf_c1_nowcast.py (C1).

Written by the TESTERS, not the builder (round 1, rewritten in round 2 for the "v2 (calibrated)"
build). Everything is re-derived from the raw CSVs with plain numpy / scipy and then compared with
the builder's code and output files. The builder's helper functions are NOT used to compute any
expected value (only its label dictionaries, to find rows in the report).

  1. Independent nowcast (own panel, own training-row filter, numpy least squares) must reproduce
     every forecast, the no-signal forecast, the benchmark and its window in conf_c1_forecasts.csv.
  2. Pre-registered metrics: R^2_OS (Campbell & Thompson 2008), Clark & West (2007), correlation,
     hit rate, surprise regression -- recomputed by hand.
  3. Calibrated metrics (v2): R^2 gain over the no-signal model, nested Clark-West (iid and
     Newey & West 1987), own placebo engine (own permutations, uncentred normal equations) for
     the shuffled-signal and circular-shift p-values, surprise-regression HAC errors, segments.
  4. Look-ahead: scrambling month t's target and everything after t (targets, signals, release
     dates, decision times, flags) leaves every forecast <= t unchanged; the explicit
     "ngcb_public(s) < decision_ts(t)" guard drops a late training row and its value.
  5. Timing: every input for month t is public by decision_ts(t); decision_ts is Sleeve A's.
  6. Dev (D20) / COVID / skip_covid_base (D21) filters; both TFMSC timings reported.
  7. Calibration of the v2 verdict rule on fake signals (iid and persistent) with the real targets.
  8. The plain-English report: every table number and every number in the short answer matches
     the CSV; no overclaim (conservative timing, D21, multiple testing, retired bar).

Permutation p-value convention: Phipson & Smyth (2010), Stat. Appl. Genet. Mol. Biol. 9(1), Art. 39.

Run:  python -m pytest -q tests/test_c1_nowcast_review.py -s     (about 2-3 minutes)
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config import DATA, ROOT, TABLES
import src.conf_c1_nowcast as c1

DEV_END = pd.Timestamp("2024-12-31")
TFMSC = {"longrange_excess_natl", "lr_share_chg"}
REPORT = ROOT / "results" / "conf_c1_nowcast.md"
N_SHUF = 2000          # my own shuffle draws per combo (builder uses 10,000)
MIN_SHIFT = 6          # plan item C2c: circular shifts of at least 6 months


# =================================================================== independent panel + nowcast
@pytest.fixture(scope="module")
def raw():
    """Model data + decision times, read straight from the CSVs (not through the builder)."""
    md = pd.read_csv(DATA / "model_data.csv").set_index("month")
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"):
        md[c] = pd.to_datetime(md[c])
    fm = pd.read_csv(DATA / "ml" / "features_monthly.csv").set_index("data_month")
    fm["decision_ts"] = pd.to_datetime(fm["decision_ts"])
    df = fm[["decision_ts", "dev_sample"]].join(md, how="left")
    # month t-1's TFMSC values and conservative release date, looked up BY MONTH LABEL (not shift)
    prev = (pd.PeriodIndex(df.index, freq="M") - 1).strftime("%Y-%m")
    for c in ("longrange_excess_natl", "lr_share_chg", "tfmsc_conservative_public"):
        df[c + "_m1"] = md[c].reindex(prev).values
    return df


def cols_for(signals, timing):
    return [s + "_m1" if (timing == "cons" and s in TFMSC) else s for s in signals]


def my_nowcast(df, target, signals, timing, skip_base):
    """Plain re-implementation of the pre-registered C1 rule.
    Returns (per-month DataFrame, list of (eval row position, training row positions))."""
    cols = cols_for(signals, timing)
    out, items = [], []
    for k, t in enumerate(df.index):
        r = df.loc[t]
        dec = r["decision_ts"]
        # evaluation month: its NGCB release is in the dev window, non-COVID, released after decision
        if not (r["ngcb_public"] <= DEV_END) or r["covid_flag"] == 1 or (skip_base and r["covid_base_flag"] == 1):
            continue
        if pd.isna(r[target]) or r[cols].isna().any() or not dec < r["ngcb_public"]:
            continue
        # training: earlier months whose own NGCB number was public before decision time
        ok = (df.index < t) & (df["ngcb_public"] < dec).to_numpy() & (df["covid_flag"] == 0).to_numpy()
        if skip_base:
            ok &= (df["covid_base_flag"] == 0).to_numpy()
        ok &= df[[target] + cols].notna().all(axis=1).to_numpy()
        tr = np.flatnonzero(ok)
        if len(tr) < 24:
            continue
        ytr = df[target].to_numpy(float)[tr]
        A = np.column_stack([np.ones(len(tr)), df[cols].to_numpy(float)[tr]])
        beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        out.append(dict(month=t, forecast=float(beta[0] + r[cols].to_numpy(float) @ beta[1:]),
                        actual=float(r[target]), benchmark=float(ytr[-12:].mean()), n_train=len(tr),
                        forecast_null=float(ytr.mean()), bench_start=df.index[tr[-12]]))
        items.append((k, tr))
    return pd.DataFrame(out), items


def combos():
    """All 22 (target, spec, signals, timing, covid_variant) combinations, in the builder's CSV order."""
    for target, spec, sigs in c1.SPEC_DEFS:
        for timing in (["live", "cons"] if TFMSC & set(sigs) else ["live"]):
            for cv in ("primary", "skip_covid_base"):
                yield target, spec, sigs, timing, cv


@pytest.fixture(scope="module")
def mine(raw):
    return {(t, s, tm, cv): my_nowcast(raw, t, sigs, tm, cv == "skip_covid_base")
            for t, s, sigs, tm, cv in combos()}


@pytest.fixture(scope="module")
def builder_fc():
    return pd.read_csv(TABLES / "conf_c1_forecasts.csv", dtype={"month": str, "bench_start": str})


@pytest.fixture(scope="module")
def builder_sum():
    return pd.read_csv(TABLES / "conf_c1_summary.csv")


def pick(df, t, s, tm, cv):
    return df[(df.target == t) & (df.spec == s) & (df.tfmsc_variant == tm) & (df.covid_variant == cv)]


@pytest.fixture(scope="module")
def report_text():
    return REPORT.read_text(encoding="utf-8")


# =================================================================== hand-written metric formulas
def r2_os(y, f, b):
    """Campbell & Thompson (2008): 1 - sum (y - f)^2 / sum (y - b)^2."""
    return 1 - np.sum((y - f) ** 2) / np.sum((y - b) ** 2)


def cw(y, f, b, hac_lags=0):
    """Clark & West (2007) MSPE-adjusted statistic, written as MSPE_b - (MSPE_f - mean (b-f)^2).
    hac_lags>0 uses a Newey-West (Bartlett) long-run variance instead of the iid one."""
    d = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
    adj = np.mean((y - b) ** 2) - (np.mean((y - f) ** 2) - np.mean((b - f) ** 2))
    assert math.isclose(adj, d.mean(), rel_tol=1e-12, abs_tol=1e-12)
    e = d - d.mean()
    n = len(d)
    lrv = np.sum(e * e) / (n - 1)
    for L in range(1, hac_lags + 1):
        lrv += 2 * (1 - L / (hac_lags + 1)) * np.sum(e[L:] * e[:-L]) / (n - 1)
    z = adj / math.sqrt(lrv / n)
    return z, 1 - stats.norm.cdf(z)


def slope_t(edge, surprise):
    """Plain OLS slope t-statistic of surprise on edge (with intercept), written out by hand."""
    n = len(edge)
    ec, sc = edge - edge.mean(), surprise - surprise.mean()
    b = (ec @ sc) / (ec @ ec)
    resid = sc - b * ec
    se = math.sqrt((resid @ resid) / (n - 2) / (ec @ ec))
    return b / se


def nw_slope(edge, surprise, lags=3, correction=False):
    """Newey-West (1987) sandwich for the slope of surprise = a + b*edge, Bartlett weights.
    correction=True multiplies by n/(n-k) (small-sample factor). Returns (t, two-sided normal p)."""
    n = len(edge)
    X = np.column_stack([np.ones(n), edge])
    beta = np.linalg.solve(X.T @ X, X.T @ surprise)
    u = surprise - X @ beta
    g = X * u[:, None]
    S = g.T @ g
    for L in range(1, lags + 1):
        G = g[L:].T @ g[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    if correction:
        S *= n / (n - 2)
    Q = np.linalg.inv(X.T @ X)
    V = Q @ S @ Q
    t = beta[1] / math.sqrt(V[1, 1])
    return t, 2 * stats.norm.sf(abs(t))


def test_cw_textbook_toy_example():
    """Tiny hand-checked case: y=[1,2,3,4], f=[1,2,3,3], b=[0,0,0,0]."""
    y, f, b = np.array([1., 2, 3, 4]), np.array([1., 2, 3, 3]), np.zeros(4)
    # d_t = y^2 - ((y-f)^2 - f^2) = [2, 8, 18, 24]
    d = np.array([2., 8, 18, 24])
    z_hand = d.mean() / (d.std(ddof=1) / 2)
    z_b, p_b = c1.clark_west(y, f, b)
    assert z_b == pytest.approx(z_hand) and z_b == pytest.approx(cw(y, f, b)[0])
    assert p_b == pytest.approx(1 - stats.norm.cdf(z_hand))
    assert r2_os(y, f, b) == pytest.approx(1 - 1 / 30)


# =================================================================== 1. forecasts reproduce
def test_independent_forecasts_match_builder_file(mine, builder_fc):
    """Every column of conf_c1_forecasts.csv, incl. the v2 no-signal forecast and benchmark window."""
    assert len(builder_fc.groupby(["target", "spec", "tfmsc_variant", "covid_variant"])) == 22
    for (t, s, tm, cv), (m, _) in mine.items():
        b = pick(builder_fc, t, s, tm, cv)
        assert list(b.month) == list(m.month), (t, s, tm, cv)
        for c in ("forecast", "actual", "benchmark", "n_train", "forecast_null"):
            np.testing.assert_allclose(b[c].to_numpy(float), m[c].to_numpy(float), rtol=1e-8, atol=1e-8,
                                       err_msg=f"{c} {t} {s} {tm} {cv}")
        assert list(b.bench_start) == list(m.bench_start), (t, s, tm, cv)


def test_builder_code_reproduces_its_own_file(builder_fc):
    """The CSV on disk is what the current code produces (not a stale run)."""
    panel = c1.load_panel()
    for t, s, sigs, tm, cv in combos():
        got = c1.run_spec(panel, t, sigs, tm, "covid_base_flag" if cv == "skip_covid_base" else None)
        b = pick(builder_fc, t, s, tm, cv)
        np.testing.assert_allclose(got.forecast.to_numpy(), b.forecast.to_numpy(), rtol=1e-10)
        np.testing.assert_allclose(got.forecast_null.to_numpy(), b.forecast_null.to_numpy(), rtol=1e-10)


# =================================================================== 2. pre-registered metrics
def test_preregistered_metrics_match_independent_formulas(mine, builder_sum):
    assert len(builder_sum) == 22
    for (t, s, tm, cv), (m, _) in mine.items():
        row = pick(builder_sum, t, s, tm, cv).iloc[0]
        y, f, b = m.actual.to_numpy(), m.forecast.to_numpy(), m.benchmark.to_numpy()
        assert row.n == len(m)
        assert row.r2_os == pytest.approx(r2_os(y, f, b), abs=1e-9)
        z, p = cw(y, f, b)
        assert row.cw_stat == pytest.approx(z, abs=1e-9) and row.cw_pvalue == pytest.approx(p, abs=1e-9)
        assert row.corr_forecast_actual == pytest.approx(np.corrcoef(f, y)[0, 1], abs=1e-9)
        edge, surprise = f - b, y - b
        assert row.hit_rate == pytest.approx(np.mean((edge > 0) == (surprise > 0)), abs=1e-9)
        lr = stats.linregress(edge, surprise)
        assert row.surprise_beta == pytest.approx(lr.slope, abs=1e-9)
        assert row.surprise_t == pytest.approx(slope_t(edge, surprise), abs=1e-8)
        assert row.surprise_pvalue == pytest.approx(lr.pvalue, abs=1e-9)
        assert row.surprise_r2 == pytest.approx(lr.rvalue ** 2, abs=1e-9)


# =================================================================== 3. calibrated metrics (v2)
def test_nested_metrics_match_independent_formulas(mine, builder_sum):
    """r2_gain (vs the expanding mean), nested CW iid / NW3, and the no-signal model's own scores."""
    for (t, s, tm, cv), (m, _) in mine.items():
        row = pick(builder_sum, t, s, tm, cv).iloc[0]
        y, f, f0, b = (m[c].to_numpy() for c in ("actual", "forecast", "forecast_null", "benchmark"))
        assert row.r2_gain == pytest.approx(r2_os(y, f, f0), abs=1e-9)
        z, p = cw(y, f, f0)
        assert row.cw_nested_stat == pytest.approx(z, abs=1e-8)
        assert row.cw_nested_p == pytest.approx(p, abs=1e-9)
        assert row.cw_nested_p_nw3 == pytest.approx(cw(y, f, f0, 3)[1], abs=1e-9)
        assert row.r2_os_nosignal == pytest.approx(r2_os(y, f0, b), abs=1e-9)
        assert row.cw_pvalue_nosignal == pytest.approx(cw(y, f0, b)[1], abs=1e-9)
        assert row.hit_rate_nosignal == pytest.approx(np.mean((f0 > b) == (y > b)), abs=1e-9)
        # surprise regression on the no-signal edge
        lr0 = stats.linregress(f0 - b, y - b)
        assert row.surprise_r2_nosignal == pytest.approx(lr0.rvalue ** 2, abs=1e-9)
        assert row.surprise_p_nosignal == pytest.approx(lr0.pvalue, abs=1e-9)
        # identity: r2_gain = (r2_os - r2_os_nosignal) / (1 - r2_os_nosignal)
        assert row.r2_gain == pytest.approx((row.r2_os - row.r2_os_nosignal) / (1 - row.r2_os_nosignal), abs=1e-9)


def test_surprise_hac_matches_hand_newey_west(mine, builder_sum):
    """statsmodels HAC(maxlags=3) == my own Bartlett sandwich (either with or without n/(n-k))."""
    used_corr = set()
    for (t, s, tm, cv), (m, _) in mine.items():
        row = pick(builder_sum, t, s, tm, cv).iloc[0]
        edge, surprise = (m.forecast - m.benchmark).to_numpy(), (m.actual - m.benchmark).to_numpy()
        hits = [corr for corr in (False, True)
                if math.isclose(nw_slope(edge, surprise, 3, corr)[0], row.surprise_t_hac, rel_tol=1e-7)]
        assert hits, (t, s, tm, cv, row.surprise_t_hac, nw_slope(edge, surprise, 3))
        used_corr.update(hits)
        tt, pp = nw_slope(edge, surprise, 3, hits[0])
        assert row.surprise_p_hac == pytest.approx(pp, abs=1e-9)
    assert len(used_corr) == 1   # one consistent convention throughout
    print(f"\n surprise HAC convention: small-sample correction = {used_corr.pop()}")


def test_segment_stats_and_benchmark_staleness(mine, builder_sum, raw):
    """Three stretches (pre-COVID / base-effect / later) and n_bench_stale, recomputed."""
    for (t, s, tm, cv), (m, _) in mine.items():
        row = pick(builder_sum, t, s, tm, cv).iloc[0]
        base = raw.loc[m.month, "covid_base_flag"].to_numpy() == 1
        mon = m.month.to_numpy()
        masks = {"pre": mon < "2021-01", "base": (mon >= "2021-01") & base, "later": (mon >= "2021-01") & ~base}
        assert masks["pre"].sum() + masks["base"].sum() + masks["later"].sum() == len(m)
        for name, k in masks.items():
            assert row[f"n_{name}"] == k.sum()
            if k.sum() >= 3:
                y, f, f0, b = (m[c].to_numpy()[k] for c in ("actual", "forecast", "forecast_null", "benchmark"))
                assert row[f"r2_gain_{name}"] == pytest.approx(r2_os(y, f, f0), abs=1e-9), (t, s, tm, cv, name)
                assert row[f"r2_os_{name}"] == pytest.approx(r2_os(y, f, b), abs=1e-9)
        if cv == "skip_covid_base":
            assert row.n_base == 0                     # D21 removes every base-effect month
        else:
            assert row.n_base == 12 and m.month[base].min() == "2022-07" and m.month[base].max() == "2023-06"
        stale = (m.month > "2022-06") & (m.bench_start < "2020-03")
        assert row.n_bench_stale == stale.sum() == 12
        first_stale = m.month[stale]
        assert first_stale.min() == ("2022-07" if cv == "primary" else "2023-07")


# ------------------------------------------------------------------- my own placebo engine
def used_positions(items):
    """Sorted row positions a spec touches: evaluated months + all their training months."""
    return np.unique(np.concatenate([np.array([k for k, _ in items])] + [tr for _, tr in items]))


def engine(y, XU, items_u, perms):
    """Forecasts (draws x eval months) when used-row j receives the signal values of used row perms[b, j].
    Written independently of the builder: raw (uncentred) normal equations on [1, signals]."""
    P = XU[perms]                                              # (B, m, k)
    B, k = P.shape[0], P.shape[2]
    out = np.empty((B, len(items_u)))
    for e, (pe, ptr, ytr) in enumerate(items_u):
        A = np.concatenate([np.ones((B, len(ptr), 1)), P[:, ptr, :]], axis=2)   # (B, n, k+1)
        G = np.einsum("bni,bnj->bij", A, A)
        c = np.einsum("bni,n->bi", A, ytr)
        beta = np.linalg.solve(G, c[..., None])[..., 0]
        out[:, e] = beta[:, 0] + np.einsum("bk,bk->b", P[:, pe, :], beta[:, 1:])
    return out


def scores(y, b, f0, F):
    """Per draw: r2_gain, plain surprise slope t, hit rate, R^2_OS vs trailing-12, CW p vs trailing-12."""
    F = np.atleast_2d(F)
    out = {"gain": 1 - ((y - F) ** 2).sum(1) / ((y - f0) ** 2).sum(),
           "r2os": 1 - ((y - F) ** 2).sum(1) / ((y - b) ** 2).sum()}
    sur, edge = y - b, F - b
    out["t"] = np.array([slope_t(e, sur) for e in edge])
    out["hit"] = ((edge > 0) == (sur > 0)).mean(1)
    d = (y - b) ** 2 - ((y - F) ** 2 - (b - F) ** 2)
    out["cwp"] = stats.norm.sf(d.mean(1) / (d.std(1, ddof=1) / np.sqrt(d.shape[1])))
    return out


def pval(obs, draws):
    """Phipson & Smyth (2010): (1 + #draws >= observed) / (1 + #draws)."""
    return (1 + np.sum(draws >= obs)) / (1 + len(draws))


def shift_perms(m):
    """perm[j] = j - k (mod m) for every k in [6, m-6]: the same SET of rotations in either direction."""
    return np.array([np.roll(np.arange(m), k) for k in range(MIN_SHIFT, m - MIN_SHIFT + 1)])


def prepare(raw, t, sigs, tm, cv, items):
    y = raw[t].to_numpy(float)
    X = raw[cols_for(sigs, tm)].to_numpy(float)
    used = used_positions(items)
    pos = {p: j for j, p in enumerate(used)}
    items_u = [(pos[k], np.array([pos[p] for p in tr]), y[tr]) for k, tr in items]
    return y, X[used], used, items_u


@pytest.fixture(scope="module")
def placebo(raw, mine):
    rng = np.random.default_rng(777)       # my own seed, my own permutations
    res = {}
    for t, s, sigs, tm, cv in combos():
        m, items = mine[(t, s, tm, cv)]
        y, XU, used, items_u = prepare(raw, t, sigs, tm, cv, items)
        mlen = len(used)
        ident = engine(y, XU, items_u, np.arange(mlen)[None, :])[0]
        shuf = np.array([rng.permutation(mlen) for _ in range(N_SHUF)])
        yy, bb, f0 = m.actual.to_numpy(), m.benchmark.to_numpy(), m.forecast_null.to_numpy()
        res[(t, s, tm, cv)] = dict(
            used=used, m=mlen, ident=ident, f=m.forecast.to_numpy(), y=yy, b=bb, f0=f0,
            obs=scores(yy, bb, f0, m.forecast.to_numpy()),
            shuf=scores(yy, bb, f0, engine(y, XU, items_u, shuf)),
            shift=scores(yy, bb, f0, engine(y, XU, items_u, shift_perms(mlen))))
    return res


def test_my_engine_matches_slow_lstsq_and_real_forecasts(raw, mine, placebo):
    """My batched engine: identity == the real forecasts; 3 random draws == explicit per-draw lstsq."""
    rng = np.random.default_rng(3)
    for key in [("bacc_handle_yoy", "all3", "live", "primary"), ("slot_handle_yoy", "excess_natl", "live", "skip_covid_base"),
                ("strip_total_win_yoy", "all3", "cons", "primary")]:
        np.testing.assert_allclose(placebo[key]["ident"], placebo[key]["f"], rtol=1e-8, atol=1e-8)
        t, s, tm, cv = key
        sigs = c1.SPEC_SIGNALS[(t, s)]
        y, XU, used, items_u = prepare(raw, t, sigs, tm, cv, mine[key][1])
        perms = np.array([rng.permutation(len(used)) for _ in range(3)])
        fast = engine(y, XU, items_u, perms)
        for b, perm in enumerate(perms):
            Xp = XU[perm]
            for e, (pe, ptr, ytr) in enumerate(items_u):
                A = np.column_stack([np.ones(len(ptr)), Xp[ptr]])
                beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
                assert fast[b, e] == pytest.approx(beta[0] + Xp[pe] @ beta[1:], rel=1e-8, abs=1e-8)


def test_placebo_rows_are_dev_non_covid_only(raw, placebo):
    """The placebo pool (rows whose signals get shuffled) never contains holdout or COVID months, and
    equals the builder's own used_rows."""
    panel = c1.load_panel()
    for (t, s, tm, cv), r in placebo.items():
        months = raw.index[r["used"]]
        assert (raw.loc[months, "ngcb_public"] <= DEV_END).all()
        assert (raw.loc[months, "covid_flag"] == 0).all()
        if cv == "skip_covid_base":
            assert (raw.loc[months, "covid_base_flag"] == 0).all()
        _, plan, _, _ = c1.spec_forecasts(panel, t, c1.SPEC_SIGNALS[(t, s)], tm,
                                          "covid_base_flag" if cv == "skip_covid_base" else None)
        np.testing.assert_array_equal(c1.used_rows(plan), r["used"])


def mc_tol(p, n=N_SHUF):
    """Allowed gap between my p (n draws) and the builder's (10,000 draws): 4 MC standard errors + 2 ranks."""
    return 4 * math.sqrt(max(p, 1 / n) * (1 - p) / n) + 2 / (n + 1)


def test_placebo_pvalues_match_independent_engine(placebo, builder_sum):
    """Circular shifts are deterministic -> exact match. Shuffles -> within Monte Carlo error.
    The verdict recomputed from my p-values must agree unless one is within MC error of 0.05."""
    print("\n target | spec | timing | covid | gain | p_shuf mine/builder | p_shift mine/builder | verdict")
    for key, r in placebo.items():
        row = pick(builder_sum, *key).iloc[0]
        g = r["obs"]["gain"][0]
        p_sh, p_sf = pval(g, r["shuf"]["gain"]), pval(g, r["shift"]["gain"])
        assert row.n_shifts == len(r["shift"]["gain"]) == r["m"] - 2 * MIN_SHIFT + 1
        assert row.n_shuffles == 10_000
        assert row.placebo_p_shift == pytest.approx(p_sf, abs=1e-12), key
        assert abs(row.placebo_p_shuffle - p_sh) <= mc_tol(p_sh), (key, row.placebo_p_shuffle, p_sh)
        assert row.placebo_p == pytest.approx(max(row.placebo_p_shuffle, row.placebo_p_shift))
        mine_v = "yes" if (g > 0 and p_sh < .05 and p_sf < .05) else ("partly" if g > 0 and (p_sh < .05 or p_sf < .05) else "no")
        borderline = abs(p_sh - 0.05) < mc_tol(p_sh)
        assert mine_v == row.verdict or borderline, (key, mine_v, row.verdict)
        # surprise regression: t placebo ranks
        ts = r["obs"]["t"][0]
        assert row.surprise_p_placebo_shift == pytest.approx(pval(ts, r["shift"]["t"]), abs=1e-12), key
        ps = pval(ts, r["shuf"]["t"])
        assert abs(row.surprise_p_placebo_shuffle - ps) <= mc_tol(ps), key
        # hit-rate placebo, retired-bar noise rate, placebo percentiles
        assert row.hit_rate_placebo_mean == pytest.approx(r["shuf"]["hit"].mean(), abs=0.01)
        ph = pval(r["obs"]["hit"][0], r["shuf"]["hit"])
        assert abs(row.hit_rate_p_placebo_shuffle - ph) <= mc_tol(ph), key
        rate = np.mean((r["shuf"]["r2os"] > 0) & (r["shuf"]["cwp"] < 0.10))
        assert abs(row.old_bar_noise_rate - rate) <= mc_tol(rate) + 0.01, key
        assert row.placebo_gain_p95 == pytest.approx(np.percentile(r["shuf"]["gain"], 95), abs=0.02)
        assert row.placebo_gain_p95_shift == pytest.approx(np.percentile(r["shift"]["gain"], 95), abs=1e-9)
        print(f" {key[0]} | {key[1]} | {key[2]} | {key[3]} | {g:+.3f} | {p_sh:.4f}/{row.placebo_p_shuffle:.4f} | "
              f"{p_sf:.4f}/{row.placebo_p_shift:.4f} | {row.verdict}")


def test_builder_calibrated_columns_reproduce_exactly_for_two_combos(builder_sum):
    """Re-run the builder's own calibrated pipeline (same seed stream, 10,000 shuffles) for two combos;
    the CSV must be what the current code writes (not a stale run)."""
    panel = c1.load_panel()
    base_flag = panel["covid_base_flag"].to_numpy(float)
    for idx in (0, 20):               # bacc/all3/live/primary and strip/all3/cons/primary
        row = builder_sum.iloc[idx]
        df, plan, y, X = c1.spec_forecasts(panel, row.target, c1.SPEC_SIGNALS[(row.target, row.spec)],
                                           row.tfmsc_variant,
                                           "covid_base_flag" if row.covid_variant == "skip_covid_base" else None)
        cal = c1.calibrated_metrics(df, plan, y, X, base_flag, np.random.default_rng([c1.SEED, idx]))
        for k in ("placebo_p_shuffle", "placebo_p_shift", "surprise_p_placebo_shuffle", "old_bar_noise_rate"):
            assert cal[k] == pytest.approx(row[k], abs=1e-12), (idx, k)
        assert cal["verdict"] == row.verdict


# =================================================================== 4. look-ahead
@pytest.mark.parametrize("cut", ["2018-06", "2019-09", "2022-10", "2023-11", "2024-08"])
def test_scrambling_month_t_and_later_leaves_forecast_t_unchanged(cut):
    """Junk the target of month `cut` and EVERYTHING after it (targets, signals, release dates, decision
    times, COVID flags): forecasts, no-signal forecasts, benchmarks and training sizes for `cut` and every
    earlier month must not move by a single bit."""
    panel = c1.load_panel()
    junk = panel.copy()
    rng = np.random.default_rng(1)
    later = junk.index > cut
    for col in c1.TARGETS:
        junk.loc[junk.index >= cut, col] = rng.normal(0, 1e4, (junk.index >= cut).sum())
    for col in c1.ALL_SIGNALS:
        junk.loc[later, col] = rng.normal(0, 1e4, later.sum())
    shift_days = pd.to_timedelta(rng.integers(-400, 400, later.sum()), unit="D")
    junk.loc[later, "ngcb_public"] = junk.loc[later, "ngcb_public"] + shift_days
    junk.loc[later, "decision_ts"] = junk.loc[later, "decision_ts"] - shift_days
    junk.loc[later, "covid_flag"] = rng.integers(0, 2, later.sum())
    junk.loc[later, "covid_base_flag"] = rng.integers(0, 2, later.sum())
    for sig in c1.TFMSC_SIGNALS:  # rebuild t-1 copies from the junked data, as load_panel would
        junk[sig + "_prev"] = junk[sig].shift(1)
    for t, s, sigs, tm, cv in combos():
        cb = "covid_base_flag" if cv == "skip_covid_base" else None
        a = c1.run_spec(panel, t, sigs, tm, cb).set_index("month")
        b = c1.run_spec(junk, t, sigs, tm, cb).set_index("month")
        keep = a.index[a.index <= cut]
        assert len(keep) > 0 and set(keep) <= set(b.index)
        for c in ("forecast", "forecast_null", "benchmark", "n_train"):
            np.testing.assert_array_equal(a.loc[keep, c].to_numpy(), b.loc[keep, c].to_numpy())


def test_release_guard_drops_a_late_training_row_and_its_value(raw):
    """Pretend month t-1's NGCB number came out AFTER month t's decision time: the builder must drop
    t-1 from month t's training set (positional slicing alone would keep it), so even a junk value
    for t-1's target cannot move forecast t."""
    panel = c1.load_panel()
    t, prev = "2023-05", "2023-04"
    late = panel.copy()
    late.loc[prev, "ngcb_public"] = late.loc[t, "decision_ts"] + pd.Timedelta(days=1)
    a = c1.run_spec(panel, "strip_total_win_yoy", c1.ALL_SIGNALS, "live", None).set_index("month")
    b = c1.run_spec(late, "strip_total_win_yoy", c1.ALL_SIGNALS, "live", None).set_index("month")
    assert b.loc[t, "n_train"] == a.loc[t, "n_train"] - 1
    late2 = late.copy()
    late2.loc[prev, "strip_total_win_yoy"] = 1e6
    c_ = c1.run_spec(late2, "strip_total_win_yoy", c1.ALL_SIGNALS, "live", None).set_index("month")
    assert c_.loc[t, "forecast"] == b.loc[t, "forecast"]
    raw2 = raw.copy()
    raw2.loc[prev, "ngcb_public"] = late.loc[prev, "ngcb_public"]
    m, _ = my_nowcast(raw2, "strip_total_win_yoy", c1.ALL_SIGNALS, "live", False)
    assert b.loc[t, "forecast"] == pytest.approx(m.set_index("month").loc[t, "forecast"], abs=1e-10)


def test_release_equal_to_decision_is_not_used(raw):
    """Strictness: a training row released ON the decision date (not before) must also be dropped."""
    panel = c1.load_panel()
    t, prev = "2019-05", "2019-04"
    eq = panel.copy()
    eq.loc[prev, "ngcb_public"] = eq.loc[t, "decision_ts"]
    a = c1.run_spec(panel, "bacc_handle_yoy", c1.ALL_SIGNALS, "live", None).set_index("month")
    b = c1.run_spec(eq, "bacc_handle_yoy", c1.ALL_SIGNALS, "live", None).set_index("month")
    assert b.loc[t, "n_train"] == a.loc[t, "n_train"] - 1


# =================================================================== 5. inputs public by decision time
def test_every_input_public_before_decision_and_target_unreleased(raw, builder_fc):
    for (tm,), g in builder_fc.groupby(["tfmsc_variant"]):
        r = raw.loc[g.month.unique()]
        assert (r.opsnet_public <= r.decision_ts).all()        # OPSNET month t (excess_natl)
        assert (r.decision_ts < r.ngcb_public).all()           # forecast is BEFORE the NGCB release
        if tm == "live":   # labelled live-ADS-B assumption: month-t TFMSC counted by month end
            assert (r.tfmsc_live_public <= r.decision_ts).all()
        else:              # assumption-free: month t-1's official TFMSC is out before decision
            assert (r.tfmsc_conservative_public_m1 < r.decision_ts).all()
    # month t's own official TFMSC is NOT out by decision time -> 'live' really is an assumption
    r = raw.loc[builder_fc.month.unique()]
    assert (r.tfmsc_conservative_public >= r.decision_ts).all()


def test_decision_ts_is_sleeve_a_decision():
    """decision_ts(t) is the first midnight after Sleeve A's info_ts (17:00 ET) for the same signal month,
    for all 66 Sleeve-A dev trades: the nowcast is made at Sleeve A's decision time, not later."""
    a = pd.read_csv(TABLES / "trades_planned_A.csv")
    a = a[a.variant == "base"].set_index("signal_month")
    assert len(a) == 66
    info = pd.to_datetime(a.info_ts, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    fm = pd.read_csv(DATA / "ml" / "features_monthly.csv").set_index("data_month")
    dec = pd.to_datetime(fm.loc[a.index, "decision_ts"])
    gap = dec.to_numpy() - info.to_numpy()
    assert (gap > np.timedelta64(0, "ns")).all() and (gap <= np.timedelta64(3, "D")).all()
    assert (pd.to_datetime(a.entry_session).to_numpy() >= dec.to_numpy()).all()


# =================================================================== 6. dev / COVID / both timings
def test_dev_and_covid_filters(raw, builder_fc, builder_sum):
    r = raw.loc[builder_fc.month]
    assert (r.ngcb_public.to_numpy() <= DEV_END).all()           # D20 for C1
    assert builder_fc.month.min() == "2018-01" and builder_fc.month.max() == "2024-10"
    assert (r.covid_flag.to_numpy() == 0).all()
    sb = builder_fc[builder_fc.covid_variant == "skip_covid_base"]
    assert (raw.loc[sb.month, "covid_base_flag"].to_numpy() == 0).all()
    for t, s, sigs, tm, cv in combos():
        assert len(pick(builder_sum, t, s, tm, cv)) == 1
    # every TFMSC-using spec has both timings; the conservative one is 1 month shorter (needs t-1)
    for (t, s, cv), g in builder_sum.groupby(["target", "spec", "covid_variant"]):
        if TFMSC & set(c1.SPEC_SIGNALS[(t, s)]):
            assert set(g.tfmsc_variant) == {"live", "cons"}


def test_runs_csv_has_all_22_v2_variants_with_matching_numbers(builder_sum):
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    c = runs[(runs.step == "confidence") & (runs.sleeve == "C1") & runs.notes.str.startswith("C1 nowcast v2")]
    keys = {(json.loads(p)["target"], v) for p, v in zip(c.params_json, c.variant)}
    assert len(keys) == 22 and len(c) >= 22
    assert (c["sample"] == "dev").all()
    last = c.drop_duplicates(subset=["params_json", "variant"], keep="last")
    for _, r in last.iterrows():
        p = json.loads(r.params_json)
        row = pick(builder_sum, p["target"], *r.variant.split("__")).iloc[0]
        gain = float(re.search(r"R2_gain_vs_nosignal=(-?[\d.]+)", r.notes).group(1))
        assert gain == pytest.approx(row.r2_gain, abs=6e-5)
        assert f"verdict={row.verdict}" in r.notes


# =================================================================== 7. calibration of the verdict rule
def ar1(rng, m, k, phi):
    e = rng.normal(size=(m, k))
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, m):
        x[i] = phi * x[i - 1] + math.sqrt(1 - phi ** 2) * e[i]
    return x


def test_verdict_rule_is_calibrated_on_fake_signals(raw, mine):
    """Fake signals (independent of the real targets, same sample/windows) should get verdict 'yes'
    about 5% of the time or less. iid and persistent (AR(1) 0.6, about the persistence of
    excess_natl) signals; 150 fakes each; 199 shuffles + all shifts. Fails above 10%."""
    rng = np.random.default_rng(42)
    rates = {}
    for key in [("bacc_handle_yoy", "all3", "live", "primary"), ("slot_handle_yoy", "excess_natl", "live", "primary")]:
        t, s, tm, cv = key
        m, items = mine[key]
        y, XU, used, items_u = prepare(raw, t, c1.SPEC_SIGNALS[(t, s)], tm, cv, items)
        yy, bb, f0 = m.actual.to_numpy(), m.benchmark.to_numpy(), m.forecast_null.to_numpy()
        mlen, k = XU.shape
        sh = shift_perms(mlen)
        for phi in (0.0, 0.6):
            yes = 0
            for _ in range(150):
                Xf = ar1(rng, mlen, k, phi)
                g = 1 - ((yy - engine(y, Xf, items_u, np.arange(mlen)[None, :])[0]) ** 2).sum() / ((yy - f0) ** 2).sum()
                gs = 1 - ((yy - engine(y, Xf, items_u, np.array([rng.permutation(mlen) for _ in range(199)]))) ** 2).sum(1) / ((yy - f0) ** 2).sum()
                gt = 1 - ((yy - engine(y, Xf, items_u, sh)) ** 2).sum(1) / ((yy - f0) ** 2).sum()
                yes += g > 0 and pval(g, gs) < 0.05 and pval(g, gt) < 0.05
            rates[(t, s, phi)] = yes / 150
    print("\n verdict 'yes' rate on fake signals:", {k: round(v, 3) for k, v in rates.items()})
    assert max(rates.values()) <= 0.10, rates


# =================================================================== 8. the report
def num(cell):
    """Parse a report cell: '+0.122' -> 0.122, '<0.001' -> ('<', 0.001)."""
    cell = cell.strip()
    if cell.startswith("<"):
        return ("<", float(cell[1:]))
    return float(cell.split("(")[0].replace("%", ""))


def close(cell_val, x, tol):
    if isinstance(cell_val, tuple):
        return x < cell_val[1]
    return abs(cell_val - x) <= tol


def section(txt, title_start):
    parts = re.split(r"\n## ", txt)
    hits = [p for p in parts if p.startswith(title_start)]
    assert len(hits) == 1, title_start
    return hits[0]


def table_rows(sec):
    """{(target label, signals label, timing label): [cells...]} for every table row of a section."""
    out = {}
    for line in sec.splitlines():
        if line.startswith("| ") and not line.startswith("| ---") and not line.startswith("| target"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[tuple(cells[:3])] = cells[3:]
    return out


def label(t, s, tm):
    return (c1.TARGET_LABEL[t], c1.SPEC_LABEL[s], c1.timing_label(t, s, tm))


def spec_keys():
    for t, s, sigs in c1.SPEC_DEFS:
        for tm in (["live", "cons"] if TFMSC & set(sigs) else ["live"]):
            yield t, s, tm


@pytest.mark.parametrize("title,cv", [("1. Results", "primary"), ("2. The same", "skip_covid_base")])
def test_report_verdict_tables_match_csv(report_text, builder_sum, title, cv):
    rows = table_rows(section(report_text, title))
    assert len(rows) == 11
    for t, s, tm in spec_keys():
        r = pick(builder_sum, t, s, tm, cv).iloc[0]
        cells = rows[label(t, s, tm)]
        assert int(cells[0]) == r.n
        assert close(num(cells[1]), r.r2_os, 5.1e-4) and close(num(cells[2]), r.r2_gain, 5.1e-4)
        assert close(num(cells[3]), r.placebo_p_shuffle, 5.1e-4) and close(num(cells[4]), r.placebo_p_shift, 5.1e-4)
        a, b = cells[5].split("/")
        assert close(num(a), r.cw_nested_p, 5.1e-4) and close(num(b), r.cw_nested_p_nw3, 5.1e-4)
        assert cells[6] == r.verdict


def test_report_segment_and_surprise_tables_match_csv(report_text, builder_sum):
    seg = table_rows(section(report_text, "3. Where"))
    sur = table_rows(section(report_text, "4. Does"))
    old = table_rows(section(report_text, "6. Why"))
    for t, s, tm in spec_keys():
        r = pick(builder_sum, t, s, tm, "primary").iloc[0]
        cells = seg[label(t, s, tm)]
        for cell, name in zip(cells, ("pre", "base", "later")):
            assert close(num(cell), r[f"r2_gain_{name}"], 5.1e-4) and f"({r[f'n_{name}']})" in cell
        assert close(num(cells[3]), r.r2_gain, 5.1e-4)
        cells = sur[label(t, s, tm)]
        assert close(num(cells[0]), r.surprise_beta, 5.1e-3)
        a, b = cells[1].split("/")
        assert close(num(a), r.surprise_pvalue, 5.1e-4) and close(num(b), r.surprise_p_hac, 5.1e-4)
        a, b = cells[2].split("/")
        assert close(num(a), r.surprise_p_placebo_shuffle, 5.1e-4) and close(num(b), r.surprise_p_placebo_shift, 5.1e-4)
        a, b = cells[3].split("/")
        assert close(num(a), r.surprise_r2, 5.1e-4) and close(num(b), r.surprise_r2_nosignal, 5.1e-4)
        h = [num(x) for x in cells[4].split("/")]
        assert close(h[0], r.hit_rate, 5.1e-3) and close(h[1], r.hit_rate_nosignal, 5.1e-3)
        assert close(h[2], r.hit_rate_placebo_mean, 5.1e-3)
        assert cells[5] == r.surprise_verdict
        cells = old[label(t, s, tm)]
        assert close(num(cells[0]), r.r2_os, 5.1e-4) and close(num(cells[1]), r.cw_pvalue, 5.1e-4)
        assert cells[2] == ("yes" if r.old_bar_pass else "no")
        assert close(num(cells[3]), r.r2_os_nosignal, 5.1e-4)
        assert close(num(cells[4]), r.cw_pvalue_nosignal, 5.1e-4)
        assert close(num(cells[5]) / 100, r.old_bar_noise_rate, 5.1e-3)


def rng_txt(v):
    """Builder-style range of signed 3-decimal values: '+a to +b' (or a single value)."""
    lo, hi = f"{min(v):+.3f}", f"{max(v):+.3f}"
    return lo if lo == hi else f"{lo} to {hi}"


def test_report_short_answer_numbers_follow_from_csv(report_text, builder_sum):
    """Every range quoted in the 'Short answer' is recomputed from the CSV and must appear verbatim."""
    S = builder_sum
    short = section(report_text, "Short answer")
    whale = S.target.isin(["bacc_handle_yoy", "strip_total_win_yoy"])
    bacc, strip, slot = S.target == "bacc_handle_yoy", S.target == "strip_total_win_yoy", S.target == "slot_handle_yoy"
    live, cons = S.tfmsc_variant == "live", S.tfmsc_variant == "cons"
    prim, d21 = S.covid_variant == "primary", S.covid_variant == "skip_covid_base"

    wl = S[whale & live & prim]
    assert (wl.verdict == "yes").all() and len(wl) == 4 and "4 of 4" in short
    assert rng_txt(wl.r2_gain) in short                                  # +0.122 to +0.177
    assert rng_txt(S[whale & live & d21].r2_gain) in short              # +0.131 to +0.243
    assert (S[whale & live & d21].verdict == "yes").all()
    assert rng_txt(S[bacc & live & prim].r2_gain_pre) in short
    assert rng_txt(S[bacc & live & prim].r2_gain_later) in short
    assert rng_txt(S[bacc & live & prim].r2_gain_base) in short
    sl = S[strip & live & prim].iloc[0]
    for v in (sl.r2_gain_pre, sl.r2_gain_base, sl.r2_gain_later):
        assert f"{v:+.3f}" in short

    wc = S[whale & cons & prim]
    assert (wc.verdict == "no").all() and "0 of 4" in short
    assert rng_txt(S[bacc & cons & prim].r2_gain) in short
    sc = S[strip & cons & prim].iloc[0]
    assert f"{sc.r2_gain:+.3f}" in short and f"{sc.placebo_p_shuffle:.3f}" in short and f"{sc.placebo_p_shift:.3f}" in short
    sc21 = S[strip & cons & d21].iloc[0]
    assert f"{sc21.r2_gain:+.3f}" in short

    sp, s21 = S[slot & prim], S[slot & d21]
    assert (sp.verdict == "yes").all() and (s21.verdict == "no").all() and "0 of 3" in short
    for col in ("r2_gain", "r2_gain_base", "r2_gain_pre", "r2_gain_later"):
        assert rng_txt(sp[col]) in short, col
    assert rng_txt(s21.r2_gain) in short

    nl = (S[live & prim].surprise_verdict == "yes").sum()
    assert f"{nl} of {len(S[live & prim])}" in short
    nl21 = (S[live & d21].surprise_verdict == "yes").sum()
    assert f"{nl21} of {len(S[live & d21])}" in short
    nc = (S[cons & prim].surprise_verdict == "yes").sum()
    assert f"{nc} of {len(S[cons & prim])}" in short
    ns = S[prim].surprise_r2_nosignal
    assert f"{ns.min():.2f}-{ns.max():.2f}" in short
    ml = S[live & prim].surprise_r2
    assert f"{ml.min():.2f}-{ml.max():.2f}" in short


def test_report_hit_rate_and_retired_bar_claims(report_text, builder_sum):
    S = builder_sum[builder_sum.covid_variant == "primary"]
    beats = S[S.hit_rate_p_placebo_shuffle < 0.05]
    assert len(beats) == 1 and beats.iloc[0].spec == "longrange_excess_natl" and beats.iloc[0].tfmsc_variant == "live"
    others = S.drop(beats.index)
    n_equal = int(np.isclose(others.hit_rate, others.hit_rate_nosignal).sum())
    sec4 = section(report_text, "4. Does")
    assert f"for {n_equal} of them it equals the no-signal model's exactly" in sec4
    assert f"For the other {len(others)} primary-rule" in sec4
    sec6 = section(report_text, "6. Why")
    st = S[(S.target == "strip_total_win_yoy") & (S.tfmsc_variant == "live")].iloc[0]
    assert f"R^2_OS = {st.r2_os_nosignal:+.3f}" in sec6 and f"p = {st.cw_pvalue_nosignal:.3f}" in sec6
    w = S[S.target.isin(["bacc_handle_yoy", "strip_total_win_yoy"]) & (S.tfmsc_variant == "live")]
    assert f"{w.old_bar_noise_rate.min():.0%}-{w.old_bar_noise_rate.max():.0%}" in sec6
    # the retired bar is documented as retired, not used for verdicts
    assert "not used for any verdict" in sec6


def test_report_benchmark_staleness_and_persistence_facts(report_text, raw, mine):
    """Section 5's '12 of the evaluated months ... as early as 2019-03' and section 8's lag-1 autocorrs."""
    m, _ = mine[("bacc_handle_yoy", "all3", "live", "primary")]
    stale = m[(m.month > "2022-06") & (m.bench_start < "2020-03")]
    assert len(stale) == 12 and stale.bench_start.min() == "2019-03"
    sec5 = section(report_text, "5. Definitions")
    assert "For 12 of the evaluated months (2022-07..2023-06)" in sec5 and "2019-03" in sec5
    assert "under D21 the same happens for 12 months (2023-07..2024-06)" in sec5
    # lag-1 autocorrelation on consecutive dev, non-COVID months (my own pairing by month label)
    ok = raw[(raw.ngcb_public <= DEV_END) & (raw.covid_flag == 0)]
    prev = (pd.PeriodIndex(ok.index, freq="M") - 1).strftime("%Y-%m")
    sec8 = section(report_text, "8. Limits")
    for col, name in [("bacc_handle_yoy", "baccarat handle"), ("slot_handle_yoy", "slot handle"),
                      ("strip_total_win_yoy", "total Strip win"), ("excess_natl", "national excess"),
                      ("longrange_excess_natl", "long-range excess"), ("lr_share_chg", "long-range share chg")]:
        pair = pd.DataFrame({"x": ok[col].to_numpy(), "x1": ok[col].reindex(prev).to_numpy()}).dropna()
        ac = np.corrcoef(pair.x, pair.x1)[0, 1]
        assert f"{name} {ac:+.2f}" in sec8, (name, ac)


def test_report_does_not_overclaim(report_text):
    """Conclusions must carry their conditions: live-ADS-B assumption, conservative 'no', D21 for slot,
    multiple testing / screening, first link only; and the retired round-1 overclaim is gone."""
    low = report_text.lower()
    short = section(report_text, "Short answer").lower()
    assert "holds under both timings" not in low
    assert "live-ads-b assumption" in short and "conservative" in short
    assert "not counted as support" in short                          # slot's base-effect-only pass
    assert "no multiple-testing adjustment" in short or "no multiple-testing correction" in low
    assert "screening result" in low
    assert "first link" in short
    for bad in ("proves", "proven", "confirms the mechanism", "conclusively", "definitively", "causal effect"):
        assert bad not in low, bad
    # 'yes' with only n~54 must be qualified somewhere in the short answer
    assert "54 months" in short


def test_report_plots_exist_and_are_referenced(report_text):
    for name in ("conf_c1_bacc_handle_yoy.png", "conf_c1_slot_handle_yoy.png",
                 "conf_c1_strip_total_win_yoy.png", "conf_c1_placebo.png"):
        p = ROOT / "results" / "plots" / name
        assert p.exists() and p.stat().st_size > 10_000, name
        assert f"(plots/{name})" in report_text, name


def test_report_citations_are_the_real_references(report_text):
    """Only real, verifiable references, with their real bibliographic details."""
    cites = section(report_text, "Citations")
    assert "Review of Financial Studies*, 21(4), 1509-1531" in cites          # Campbell & Thompson 2008
    assert "Journal of Econometrics*, 138(1), 291-311" in cites               # Clark & West 2007
    assert "Econometrica*, 55(3), 703-708" in cites                           # Newey & West 1987
    assert "Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39" in cites  # Phipson & Smyth
    assert len([l for l in cites.splitlines() if l.startswith("- ")]) == 4
