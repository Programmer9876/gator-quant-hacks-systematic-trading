"""Independent tester checks for the Step 1 event study (src/step1_event_study.py).

Everything is recomputed from the raw inputs with code written here (own NYSE calendar via
pandas_market_calendars, own HC1 sandwich estimator in numpy), then compared against the
builder's outputs in results/tables/ and results/checkpoint_step1.md.

Reads: data/model_data.csv, data/ohlcv_daily.csv, data/raw/databento/ohlcv-1m/*.parquet,
       results/tables/event_study_*.csv, results/checkpoint_step1.md
Run:   python -m pytest tests/test_event_study.py -q
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TAB = ROOT / "results" / "tables"
DEV_END = pd.Timestamp("2024-12-31")
RAW = ["strip_total_win_yoy", "bacc_handle_yoy", "hold_luck"]
LEGS = ["MGM", "WYNN", "RRR", "BYD"]


# ----------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def sessions():
    nyse = mcal.get_calendar("NYSE")
    return pd.DatetimeIndex(nyse.schedule("2014-01-01", "2026-12-31").index).normalize()


@pytest.fixture(scope="module")
def md():
    return pd.read_csv(DATA / "model_data.csv").sort_values("month").reset_index(drop=True)


@pytest.fixture(scope="module")
def adj():
    o = pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])
    o = o[o.ticker.isin(LEGS + ["SPY"])]
    return o.pivot(index="date", columns="ticker", values="adj_close").sort_index()


@pytest.fixture(scope="module")
def ev():
    return pd.read_csv(TAB / "event_study_events.csv",
                       parse_dates=["ngcb_public", "pre_day", "event_day", "post_day"])


@pytest.fixture(scope="module")
def ols():
    return pd.read_csv(TAB / "event_study_ols.csv")


@pytest.fixture(scope="module")
def pool():
    return pd.read_csv(TAB / "event_study_other_windows.csv",
                       parse_dates=["anchor_day", "pre_day", "event_day", "post_day"])


@pytest.fixture(scope="module")
def placebo():
    return pd.read_csv(TAB / "event_study_placebo_windows.csv",
                       parse_dates=["anchor_day", "pre_day", "event_day", "post_day"])


# ----------------------------------------------------------------- helpers
def roll(sessions, d, k):
    """k-th NYSE session relative to the first session >= d (k=0 -> that session)."""
    i = sessions.searchsorted(pd.Timestamp(d).normalize(), side="left")
    return sessions[i + k]


def hedged(adj, a, b):
    r = adj.loc[b, LEGS] / adj.loc[a, LEGS] - 1.0
    return (r["MGM"] + r["WYNN"]) / 2 - (r["RRR"] + r["BYD"]) / 2


def hc1_ols(y, X):
    """Plain numpy OLS with White HC1 SEs: V = n/(n-k) (X'X)^-1 X' diag(e^2) X (X'X)^-1."""
    X = np.column_stack([np.ones(len(X)), X])
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    V = XtXi @ (X.T * e**2) @ X @ XtXi * n / (n - k)
    return b, b / np.sqrt(np.diag(V))


def true_events(md, sessions):
    """Own reconstruction of the dev, non-COVID release list with NYSE-aligned windows."""
    d = md[(md.month <= "2024-12") & (md.covid_flag == 0)].copy()
    d["R"] = d["ngcb_public"].apply(lambda x: roll(sessions, x, 0))
    d["pre"] = d["ngcb_public"].apply(lambda x: roll(sessions, x, -1))
    d["post"] = d["ngcb_public"].apply(lambda x: roll(sessions, x, 1))
    return d


# ----------------------------------------------------------------- sample rules
def test_no_covid_or_post_2024_signal_months(ev, md):
    covid = set(md.loc[md.covid_flag == 1, "month"])
    assert not set(ev.month) & covid
    assert ev.month.max() <= "2024-12"
    # N=76, not the 92 dev non-COVID months or the 78 that remain after only the RRR-IPO cut:
    # the 2024-11 and 2024-12 signal months are released in January 2025 (see
    # test_event_windows_do_not_use_holdout_prices below), so their windows are dropped too.
    assert len(ev) == 76 and ev.month.is_unique


def test_dropped_events_are_only_pre_rrr_ipo_or_holdout_leak(ev, md, sessions, adj):
    """92 dev non-COVID months; dropped iff (a) the window starts before RRR's first price, or
    (b) the window's post day reaches past DEV_END into the 2025+ holdout (a <=2024-12 signal
    month can still carry a release DATE in January 2025, because NGCB releases with a lag)."""
    t = true_events(md, sessions)
    rrr0 = adj["RRR"].first_valid_index()
    expected = set(t.loc[(t.pre >= rrr0) & (t.post <= DEV_END), "month"])
    assert expected == set(ev.month)


def test_event_windows_do_not_use_holdout_prices(ev):
    """Project rule: events dated <= 2024-12-31 / trades entering <= 2024-12-31 (D8).
    The 2024-11 and 2024-12 releases are dated January 2025, so their windows are holdout prices."""
    leak = ev.loc[ev.post_day > DEV_END, ["month", "pre_day", "event_day", "post_day"]]
    assert leak.empty, f"release windows in the 2025 holdout:\n{leak}"


def test_other_window_pool_does_not_use_holdout_prices(pool):
    leak = pool.loc[pool.post_day > DEV_END, ["anchor_day", "pre_day", "post_day"]]
    assert leak.empty, f"pool windows touching 2025 prices:\n{leak}"


# ----------------------------------------------------------------- window alignment + returns
def test_window_alignment_nyse(ev, sessions):
    for _, r in ev.iterrows():
        assert r.event_day == roll(sessions, r.ngcb_public, 0)
        assert r.pre_day == roll(sessions, r.ngcb_public, -1)
        assert r.post_day == roll(sessions, r.ngcb_public, 1)


def test_ngcb_public_matches_model_data(ev, md):
    m = md.set_index("month")["ngcb_public"]
    assert (ev.ngcb_public.dt.strftime("%Y-%m-%d") == ev.month.map(m)).all()


@pytest.mark.parametrize("month", ["2016-07", "2018-11", "2020-02", "2023-03", "2024-08"])
def test_recompute_five_hedged_returns(month, md, sessions, adj, ev):
    pub = md.set_index("month").loc[month, "ngcb_public"]
    pre, R, post = (roll(sessions, pub, k) for k in (-1, 0, 1))
    row = ev.set_index("month").loc[month]
    assert hedged(adj, pre, post) == pytest.approx(row.hedged_ret_2, abs=1e-12)
    assert hedged(adj, pre, R) == pytest.approx(row.hedged_ret_1, abs=1e-12)


def test_recompute_all_hedged_returns(ev, sessions, adj):
    mine = ev.apply(lambda r: hedged(adj, r.pre_day, r.post_day), axis=1)
    assert np.allclose(mine, ev.hedged_ret_2, atol=1e-12)


# ----------------------------------------------------------------- regressors
def test_regressors_match_model_data(ev, md):
    m = md.set_index("month")
    for c in RAW:
        assert np.allclose(ev[c], ev.month.map(m[c]), equal_nan=True)


def test_surprise_is_past_only(ev, md):
    """Own trailing-12 mean over prior non-COVID non-NaN months (strictly before t)."""
    for c in RAW:
        s = md.loc[(md.covid_flag == 0) & md[c].notna(), ["month", c]]
        out = {}
        for m_ in ev.month:
            prior = s.loc[s.month < m_, c]
            v = md.set_index("month").loc[m_, c]
            out[m_] = v - prior.iloc[-12:].mean() if len(prior) >= 12 else np.nan
        assert np.allclose(ev.month.map(out), ev[c + "_surprise"], equal_nan=True, atol=1e-12)


# ----------------------------------------------------------------- main regression (HC1)
def _builder(ols, family, window_sub, rset, spec):
    return ols[(ols.run_family == family) & ols.window.str.contains(window_sub, regex=False)
               & (ols.regressor_set == rset) & (ols.spec == spec)].set_index("term")


def test_main_joint_regression_hc1(ev, sessions, adj, ols):
    y = ev.apply(lambda r: hedged(adj, r.pre_day, r.post_day), axis=1).to_numpy()
    b, t = hc1_ols(y, ev[RAW].to_numpy())
    bld = _builder(ols, "real_event", "primary", "raw", "joint")
    assert bld.n_obs.iloc[0] == 76
    for i, c in enumerate(["const"] + RAW):
        assert b[i] == pytest.approx(bld.loc[c, "coef"], rel=1e-8, abs=1e-12)
        assert t[i] == pytest.approx(bld.loc[c, "t_stat"], rel=1e-8)


def test_univariate_and_secondary_window_hc1(ev, ols):
    for c in RAW:
        _, t = hc1_ols(ev.hedged_ret_2.to_numpy(), ev[[c]].to_numpy())
        assert t[1] == pytest.approx(_builder(ols, "real_event", "primary", "raw", f"uni_{c}").loc[c, "t_stat"], rel=1e-8)
    _, t = hc1_ols(ev.hedged_ret_1.to_numpy(), ev[RAW].to_numpy())
    w1 = ols[(ols.run_family == "real_event") & (ols.window == "close(R-1)->close(R)")
             & (ols.regressor_set == "raw") & (ols.spec == "joint")].set_index("term")
    assert np.allclose(t[1:], w1.loc[RAW, "t_stat"], rtol=1e-8)


def test_surprise_joint_hc1(ev, ols):
    cols = [c + "_surprise" for c in RAW]
    d = ev.dropna(subset=cols)
    _, t = hc1_ols(d.hedged_ret_2.to_numpy(), d[cols].to_numpy())
    bld = _builder(ols, "real_event", "primary", "surprise", "joint")
    assert len(d) == bld.n_obs.iloc[0] == 66
    assert np.allclose(t[1:], bld.loc[cols, "t_stat"], rtol=1e-8)


# ----------------------------------------------------------------- placebo
def test_placebo_windows_never_overlap_release_windows(placebo, ev, sessions):
    """Return-days of a placebo window {anchor, anchor+1} must be disjoint from every release's
    return-days {event_day, post_day}; and the placebo pre/post must be adjacent NYSE sessions."""
    rel_days = set(ev.event_day) | set(ev.post_day)
    for _, r in placebo.iterrows():
        assert r.pre_day == roll(sessions, r.anchor_day, -1)
        assert r.post_day == roll(sessions, r.anchor_day, 1)
        assert not ({r.anchor_day, r.post_day} & rel_days)


def test_placebo_sampling_seed42_and_rules(placebo, pool, md):
    assert len(placebo) == 200 and placebo.anchor_day.is_unique
    covid = set(md.loc[md.covid_flag == 1, "month"])
    assert not set(placebo.month) & covid
    elig = pool[pool[RAW].notna().all(axis=1)].reset_index(drop=True)
    idx = np.random.RandomState(42).choice(len(elig), size=200, replace=False)
    assert set(elig.iloc[idx].anchor_day) == set(placebo.anchor_day)


def test_placebo_regression_hc1(placebo):
    plo = pd.read_csv(TAB / "event_study_placebo_ols.csv")
    _, t = hc1_ols(placebo.hedged_ret_2.to_numpy(), placebo[RAW].to_numpy())
    bld = _builder(plo, "placebo_200", "primary", "raw", "joint")
    assert np.allclose(t[1:], bld.loc[RAW, "t_stat"], rtol=1e-8)


# ----------------------------------------------------------------- variance ratio
def test_variance_ratio_recompute(ev, pool):
    vr = pd.read_csv(TAB / "event_study_variance_ratio.csv").set_index("group")
    ratio = ev.hedged_ret_2.var() / pool.hedged_ret_2.var()
    assert ratio == pytest.approx(float(vr.loc["ratio_release_over_other", "var_hedged_ret"]), rel=1e-9)


def test_variance_ratio_trim_recomputes_and_the_conclusion_follows_mann_whitney(ev, pool):
    """Real data: the raw ~1.8x ratio falls to ~1.0x once the 3 largest |release| moves are dropped. The
    table's trimmed ratio must match a recompute, but it carries no conclusion: dropping the largest moves
    of ONE group practically always lowers the ratio, also when every release window is more volatile
    (audit confidence-pack-1). What the checkpoint concludes follows the Mann-Whitney test on |ret|, and
    it has to hold without the 2020-02 release too (the pool has no days of the March 2020 crash)."""
    from scipy import stats
    vr = pd.read_csv(TAB / "event_study_variance_ratio.csv").set_index("group")
    r = ev.hedged_ret_2
    trimmed = r.drop(r.abs().nlargest(3).index)
    ratio_trim = trimmed.var() / pool.hedged_ret_2.var()
    assert ratio_trim == pytest.approx(float(vr.loc["excl_3_largest_release_moves", "var_hedged_ret"]), rel=1e-9)
    assert ratio_trim < 1.2
    text = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8")
    assert "driven by a small number of outlier" not in text
    u, p = stats.mannwhitneyu(r.abs(), pool.hedged_ret_2.abs(), alternative="two-sided")
    p = max(p, stats.mannwhitneyu(r[ev.month != "2020-02"].abs(), pool.hedged_ret_2.abs(), alternative="two-sided").pvalue)
    if p >= 0.05:
        assert "should NOT be read as reliable" in text
    elif u > len(r) * len(pool) / 2:
        assert "evidence that release windows move more than ordinary 2-day windows" in text
    else:
        assert "moves LESS than an ordinary 2-day window" in text


def test_variance_ratio_robust_tests_recompute(ev, pool):
    """Brown-Forsythe (median Levene) and Mann-Whitney on |ret| recomputed with scipy directly."""
    from scipy import stats
    vr = pd.read_csv(TAB / "event_study_variance_ratio.csv").set_index("group")
    _, bf_p = stats.levene(ev.hedged_ret_2, pool.hedged_ret_2, center="median")
    _, mw_p = stats.mannwhitneyu(ev.hedged_ret_2.abs(), pool.hedged_ret_2.abs(), alternative="two-sided")
    assert f"p={bf_p:.4f}" in vr.loc["robust_tests", "var_hedged_ret"]
    assert f"p={mw_p:.4f}" in vr.loc["robust_tests", "mean_abs_hedged_ret"]


# ----------------------------------------------------------------- intraday known-time
@pytest.mark.xfail(strict=True, reason="builder buckets include the bar whose OPEN ts equals the "
                   "bucket time (known only at ts+1min): 1-minute label shift, descriptive path only")
def test_intraday_bucket_uses_only_bars_known_by_bucket_time():
    from src.step1_event_study import BUCKET_MINUTES, _bucket_prices_for_day
    minutes = np.array([599, 600])        # bars opening 09:59 and 10:00
    closes = np.array([1.0, 2.0])
    px = _bucket_prices_for_day((minutes, closes))
    i10 = int(np.flatnonzero(BUCKET_MINUTES == 600)[0])
    assert px[i10] == 1.0                 # at 10:00 only the 09:59 bar (known 10:00) is known


def test_intraday_path_sample_sizes():
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    assert (det.month >= "2018-04").all()  # 1m coverage starts 2018-05-01
    # 17, not 18: the holdout-leak fix drops the 2024-11 and 2024-12 events from `ev` upstream;
    # both had 1-minute coverage and a non-missing surprise, so the eligible pool shrinks by 2
    # (53 -> 51), and the equal-tercile split becomes 17/17/17 instead of ~18/17/18.
    assert det.tercile.value_counts().loc[["top", "bottom"]].tolist() == [17, 17]


# ----------------------------------------------------------------- gate statement
def test_gate_statement_matches_numbers(ols):
    text = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8")
    prim = ols[(ols.run_family == "real_event") & ols.window.str.contains("primary")
               & (ols.term != "const")]
    maxt = prim.t_stat.abs().max()
    assert maxt < 1.5
    assert "GATE TRIGGERED" in text and "does NOT detectably react" in text
    raw_max = prim[prim.regressor_set == "raw"].t_stat.abs().max()
    assert f"= {raw_max:.2f}" in text
    # every t printed for the primary joint raw regression matches the table
    bld = _builder(ols, "real_event", "primary", "raw", "joint")
    for c in RAW:
        assert re.search(rf"- {c}: coef=[-0-9.]+, t={bld.loc[c, 't_stat']:.2f}", text)


# ================================================================= round-2 tester additions
def test_no_window_shares_a_return_day_with_any_ngcb_release(pool, placebo, md, sessions):
    """'Non-release windows' means non-release: the pool/placebo must also avoid the release
    windows of COVID-flagged signal months (those months are dropped from the REGRESSION, but
    their releases still happened -- e.g. the 2022-06 numbers were released 2022-07-28, after
    the COVID calendar block ends, so that day is eligible as an anchor unless excluded)."""
    rel = md.dropna(subset=["ngcb_public"])
    rel_days = set(rel.ngcb_public.apply(lambda x: roll(sessions, x, 0))) | \
        set(rel.ngcb_public.apply(lambda x: roll(sessions, x, 1)))
    for name, df in (("placebo", placebo), ("pool", pool)):
        bad = df.loc[df.anchor_day.isin(rel_days) | df.post_day.isin(rel_days), ["anchor_day", "post_day"]]
        assert bad.empty, f"{name} windows overlapping an actual NGCB release:\n{bad}"


def test_spy_beta_hedge_recompute(ev, adj):
    """Beta of EW(MGM,WYNN) daily returns on SPY over the 252 sessions strictly before pre_day."""
    r = adj[["MGM", "WYNN", "SPY"]].pct_change()
    b = (r.MGM + r.WYNN) / 2
    for _, e in ev.iterrows():
        h = r.index[r.index < e.pre_day][-252:]
        beta = np.cov(b[h], r.SPY[h])[0, 1] / r.SPY[h].var()
        assert beta == pytest.approx(e.beta_spy_252d, rel=1e-9)
        spy2 = adj.SPY[e.post_day] / adj.SPY[e.pre_day] - 1
        assert e.basket_ret_2 - beta * spy2 == pytest.approx(e.hedged_spy_2, abs=1e-12)


def _single_leg(adj, leg):
    def f(r):
        own = adj.loc[r.post_day, leg] / adj.loc[r.pre_day, leg] - 1
        hed = (adj.loc[r.post_day, ["RRR", "BYD"]] / adj.loc[r.pre_day, ["RRR", "BYD"]] - 1).mean()
        return own - hed
    return f


@pytest.mark.parametrize("family", ["robust_spy_beta_hedge", "robust_mgm_only_leg", "robust_wynn_only_leg"])
def test_robustness_regressions_hc1(family, ev, adj, ols):
    if family == "robust_mgm_only_leg":
        y = ev.apply(_single_leg(adj, "MGM"), axis=1)
    elif family == "robust_wynn_only_leg":
        y = ev.apply(_single_leg(adj, "WYNN"), axis=1)
    else:
        y = ev["hedged_spy_2"]          # beta itself checked in test_spy_beta_hedge_recompute
    _, t = hc1_ols(y.to_numpy(), ev[RAW].to_numpy())
    bld = ols[ols.run_family == family].set_index("term")
    assert np.allclose(t[1:], bld.loc[RAW, "t_stat"], rtol=1e-8)


def _max_primary_t(d):
    out = []
    for cols in (RAW, [c + "_surprise" for c in RAW]):
        for spec in [cols] + [[c] for c in cols]:
            dd = d.dropna(subset=spec)
            _, t = hc1_ols(dd.hedged_ret_2.to_numpy(), dd[spec].to_numpy())
            out.append(np.abs(t[1:]).max())
    return max(out)


def test_checkpoint_outlier_claim_about_gate_is_true(ev):
    """The checkpoint says dropping the 2020-02 event (alone or with the 3-outlier trim) 'would lower
    the primary gate's max|t| further, not raise it'. Recompute max |t| over every primary-window
    regression (raw+surprise, joint+uni) with those events dropped; the claim must hold."""
    text = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8")
    if "would lower the primary gate's max|t|" not in text:
        pytest.skip("claim no longer made")
    full = _max_primary_t(ev)
    drop1 = _max_primary_t(ev[ev.month != "2020-02"])
    drop3 = _max_primary_t(ev[~ev.month.isin(["2020-02", "2024-03", "2024-08"])])
    assert drop1 <= full and drop3 <= full, (
        f"max|t| full={full:.2f}, drop 2020-02={drop1:.2f}, drop 3 largest={drop3:.2f}: "
        f"the checkpoint's claim is false")


def test_gate_sensitivity_to_outliers_is_disclosed(ev):
    """If trimming the 3 largest |release| moves (the same trim the checkpoint itself uses for the
    variance ratio) pushes any primary-window |t| to >= 1.5, the checkpoint must say the gate
    conclusion is sensitive to those outliers instead of presenting it as robust."""
    drop3 = _max_primary_t(ev[~ev.month.isin(["2020-02", "2024-03", "2024-08"])])
    if drop3 < 1.5:
        return
    text = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8").lower()
    assert "sensitive" in text and f"{drop3:.2f}" in text, (
        f"dropping the 3 largest release moves gives max|t|={drop3:.2f} (>=1.5) but the checkpoint "
        f"does not disclose the gate's outlier sensitivity with that number")


def test_release_time_of_day_statement_matches_csv():
    rd = pd.read_csv(DATA / "ngcb_release_dates.csv")
    text = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8")
    assert rd.release_time_note.nunique() == 1 and "time of day not stated" in rd.release_time_note.iloc[0]
    assert (rd.flagged == 0).all() and (rd.confidence == "high").all()
    assert f"{len(rd)} release dates loaded" in text and "no intraday (hour/minute) release time" in text


# ----------------------------------------------------------------- intraday path recompute
NASDAQ_LISTED = ("WYNN", "RRR")   # spec: 16:00 closing-cross bar kept for Nasdaq-listed names only


def _minute_px(sym):
    b = pd.read_parquet(DATA / "raw" / "databento" / "ohlcv-1m" / f"{sym}.parquet", columns=["ts", "close", "rth"])
    ts = b.ts.dt.tz_convert("America/New_York").dt.tz_localize(None) if b.ts.dt.tz is not None else b.ts
    mod = ts.dt.hour * 60 + ts.dt.minute
    # round-4 fixer edit (spec conformance, was flagged by the tester as a strict xfail): RTH bars
    # for every name; the 16:00 bar only for the Nasdaq-listed names whose closing cross it holds.
    keep = b.rth | ((mod == 960) if sym in NASDAQ_LISTED else False)
    return pd.DataFrame({"day": ts.dt.normalize()[keep], "mod": mod[keep], "close": b.close[keep]})


@pytest.fixture(scope="module")
def mins():
    return {s: _minute_px(s) for s in LEGS}


def _path_point(mins, e, day, hhmm, lag):
    """Hedged cum. return from close(pre_day) to the last bar KNOWN by hhmm (bar known at ts+lag min).
    round-4 fixer edit: a point with ANY leg missing is NaN (np.mean, not np.nanmean) -- the
    builder no longer falls back to a single-name basket/hedge when one leg has no bar yet."""
    T = int(hhmm[:2]) * 60 + int(hhmm[3:])
    r = {}
    for s, m in mins.items():
        a = m[m.day == e.pre_day].close.iloc[-1]
        d = m[(m.day == day) & (m["mod"] + lag <= T)]
        r[s] = d.close.iloc[-1] / a - 1 if len(d) else np.nan
    return np.mean([r["MGM"], r["WYNN"]]) - np.mean([r["RRR"], r["BYD"]])


def test_intraday_path_recompute_matches_builder(ev, mins):
    """Own recompute of tercile means at event 10:00, event 16:00 and post 16:00 with the builder's
    (bar ts <= bucket) convention, against results/tables/event_study_intraday_path.csv."""
    path = pd.read_csv(TAB / "event_study_intraday_path.csv")
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e_by_m = ev.set_index("month")
    for terc in ("top", "bottom"):
        months = det.loc[det.tercile == terc, "month"]
        for label, role, hhmm in (("event_10:00", "event_day", "10:00"), ("event_16:00", "event_day", "16:00"),
                                  ("post_16:00", "post_day", "16:00")):
            vals = [_path_point(mins, e_by_m.loc[m], e_by_m.loc[m, role], hhmm, 0) for m in months]
            bld = path[(path.tercile == terc) & (path.bucket_label == label)]["mean"].iloc[0]
            assert np.nanmean(vals) == pytest.approx(bld, abs=1e-10)


def test_intraday_tercile_direction_prose_matches_table():
    """Checkpoint prose (hardcoded): top-surprise group ends slightly negative, bottom slightly positive."""
    path = pd.read_csv(TAB / "event_study_intraday_path.csv")
    end = path[path.bucket_label == "post_16:00"].set_index("tercile")["mean"]
    assert end["top"] < 0 < end["bottom"]


def test_intraday_tercile_split_uses_strip_surprise(ev):
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    s = ev.set_index("month").loc[det.month, "strip_total_win_yoy_surprise"].to_numpy()
    assert np.allclose(s, det.strip_surprise)
    assert det.loc[det.tercile == "top", "strip_surprise"].min() > det.loc[det.tercile == "bottom", "strip_surprise"].max()


# ================================================================= round-3 tester additions
# Independent re-derivations that do NOT read results/tables/event_study_events.csv for their
# inputs: prices come from data/prices_daily.csv (the get_market_data.py adjusted-close file),
# sessions from pandas_market_calendars, regressors straight from data/model_data.csv, and the
# HC1 sandwich is computed through a QR decomposition (different numerical route from hc1_ols).
CKPT = ROOT / "results" / "checkpoint_step1.md"


def _ckpt():
    return CKPT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pdaily():
    return pd.read_csv(DATA / "prices_daily.csv", parse_dates=["date"]).set_index("date")[LEGS + ["SPY"]]


def hc1_qr(y, X):
    """OLS via QR (X = QR, b = R^-1 Q'y); HC1 cov = n/(n-k) * R^-1 Q' diag(e^2) Q R^-T."""
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    n, k = X.shape
    Q, Rm = np.linalg.qr(X)
    Ri = np.linalg.inv(Rm)
    b = Ri @ (Q.T @ y)
    e = y - X @ b
    M = Ri @ (Q.T * e**2) @ Q @ Ri.T * n / (n - k)
    return b, b / np.sqrt(np.diag(M))


def _own_event_list(md, sessions, pdaily):
    """Dev + non-COVID signal months, NYSE-rolled windows, RRR priced, window inside dev sample."""
    d = md[(md.month <= "2024-12") & (md.covid_flag == 0)].dropna(subset=["ngcb_public"]).copy()
    for k, name in ((-1, "pre"), (0, "R"), (1, "post")):
        d[name] = d.ngcb_public.apply(lambda x, k=k: roll(sessions, x, k))
    rrr0 = pdaily["RRR"].first_valid_index()
    return d[(d.pre >= rrr0) & (d.post <= DEV_END)].reset_index(drop=True)


def _hedged_from(px, a, b):
    r = px.loc[b, LEGS] / px.loc[a, LEGS] - 1.0
    return (r["MGM"] + r["WYNN"]) / 2 - (r["RRR"] + r["BYD"]) / 2


@pytest.mark.parametrize("month", ["2016-03", "2017-09", "2019-06", "2022-07", "2024-10"])
def test_r3_five_hedged_returns_from_prices_daily(month, md, sessions, pdaily, ev):
    """First and last usable events, a pre-COVID one, the first post-COVID one, a mid-sample one."""
    pub = md.set_index("month").loc[month, "ngcb_public"]
    pre, R, post = (roll(sessions, pub, k) for k in (-1, 0, 1))
    assert pre < pd.Timestamp(pub).normalize() <= R < post
    row = ev.set_index("month").loc[month]
    assert (row.pre_day, row.event_day, row.post_day) == (pre, R, post)
    assert _hedged_from(pdaily, pre, post) == pytest.approx(row.hedged_ret_2, abs=1e-12)
    assert _hedged_from(pdaily, pre, R) == pytest.approx(row.hedged_ret_1, abs=1e-12)


def test_r3_main_regression_fully_independent(md, sessions, pdaily, ols):
    """Primary joint regression rebuilt end to end without touching the builder's event table."""
    d = _own_event_list(md, sessions, pdaily)
    assert len(d) == 76
    assert not (set(d.month) & set(md.loc[md.covid_flag == 1, "month"]))
    assert d.month.max() <= "2024-12" and d.post.max() <= DEV_END
    y = np.array([_hedged_from(pdaily, a, b) for a, b in zip(d.pre, d.post)])
    b, t = hc1_qr(y, d[RAW].to_numpy())
    bld = _builder(ols, "real_event", "primary", "raw", "joint")
    for i, c in enumerate(["const"] + RAW):
        assert b[i] == pytest.approx(bld.loc[c, "coef"], rel=1e-8, abs=1e-12)
        assert t[i] == pytest.approx(bld.loc[c, "t_stat"], rel=1e-7)
    import statsmodels.api as sm  # cross-check my QR-HC1 against statsmodels' HC1
    sm_t = sm.OLS(y, sm.add_constant(d[RAW].to_numpy())).fit(cov_type="HC1").tvalues
    assert np.allclose(sm_t, t, rtol=1e-9)


def _specs(cols):
    return [("joint", cols)] + [(f"uni_{c}", [c]) for c in cols]


def _pick(tab, wsub, rset, spec):
    b = tab[(tab.regressor_set == rset) & (tab.spec == spec)]
    b = b[b.window.str.contains("primary")] if wsub == "primary" else b[b.window == wsub]
    return b.set_index("term")


WINDOWS = (("primary", "hedged_ret_2"), ("close(R-1)->close(R)", "hedged_ret_1"))
SETS = ((RAW, "raw"), ([c + "_surprise" for c in RAW], "surprise"))


def test_r3_every_real_event_regression_recomputed(ev, ols):
    """All 16 pre-registered real-event fits (2 windows x raw/surprise x joint + 3 uni)."""
    real = ols[ols.run_family == "real_event"]
    n = 0
    for wsub, ycol in WINDOWS:
        for cols, rset in SETS:
            for spec, xs in _specs(cols):
                b = _pick(real, wsub, rset, spec)
                dd = ev.dropna(subset=xs)
                _, t = hc1_qr(dd[ycol], dd[xs])
                assert b.n_obs.iloc[0] == len(dd)
                assert np.allclose(t[1:], b.loc[xs, "t_stat"], rtol=1e-8)
                n += 1
    assert n == 16


def test_r3_gate_statement_accounts_for_every_pre_registered_tstat(ols):
    """ANALYSIS_PLAN Step 1: 'Gate: if ALL |t| < 1.5 say plainly market does not react'; HANDOFF
    phrases it as the 'release-day reaction'. Both windows are pre-registered. If any real-event
    regression (either window) reaches |t| >= 1.5, the checkpoint may still argue the gate on the
    primary window, but it must at least REPORT those t-stats instead of omitting them."""
    real = ols[(ols.run_family == "real_event") & (ols.term != "const")]
    over = real[real.t_stat.abs() >= 1.5]
    text = _ckpt()
    missing = [f"{r.window}|{r.regressor_set}|{r.spec}: t={r.t_stat:.2f}" for _, r in over.iterrows()
               if f"t={r.t_stat:.2f}" not in text]
    assert not missing, ("pre-registered real-event regressions with |t| >= 1.5 that the checkpoint "
                         f"never reports, while stating the market does not react: {missing}")


def test_r3_checkpoint_numbers_match_tables(ols):
    """Every coef/t/p/N printed for primary raw, surprise-joint, secondary-window joint, robustness
    and placebo rows must equal the tables (5-dp coef, 2-dp t, 3-dp p)."""
    text = _ckpt()
    plo = pd.read_csv(TAB / "event_study_placebo_ols.csv")
    real = ols[ols.run_family == "real_event"]
    blocks = [
        real[real.window.str.contains("primary") & (real.regressor_set == "raw")],
        real[real.window.str.contains("primary") & (real.regressor_set == "surprise") & (real.spec == "joint")],
        real[(real.window == "close(R-1)->close(R)") & (real.regressor_set == "raw") & (real.spec == "joint")],
        ols[ols.run_family.str.startswith("robust_")],
        plo[plo.window.str.contains("primary") & (plo.regressor_set == "raw") & (plo.spec == "joint")],
    ]
    for b in blocks:
        for _, r in b[b.term != "const"].iterrows():
            s = f"{r.term}: coef={r.coef:.5f}, t={r.t_stat:.2f}, p={r.p_value:.3f}, N={int(r.n_obs)}"
            assert s in text, f"not in checkpoint: {s}"


def test_r3_gate_sensitivity_table_recomputed(ev):
    sens = pd.read_csv(TAB / "event_study_gate_sensitivity.csv")
    top3 = sorted(ev.loc[ev.hedged_ret_2.abs().nlargest(3).index, "month"])
    assert top3 == ["2020-02", "2024-03", "2024-08"]
    subsets = {"gate_sensitivity_drop_2020_02": ev[ev.month != "2020-02"],
               "gate_sensitivity_drop_3_largest_moves": ev[~ev.month.isin(top3)]}
    for fam, d in subsets.items():
        for cols, rset in SETS:
            for spec, xs in _specs(cols):
                dd = d.dropna(subset=xs)
                _, t = hc1_qr(dd.hedged_ret_2, dd[xs])
                b = sens[(sens.run_family == fam) & (sens.regressor_set == rset) & (sens.spec == spec)].set_index("term")
                assert np.allclose(t[1:], b.loc[xs, "t_stat"], rtol=1e-8)
                assert b.n_obs.iloc[0] == len(dd)
    mx = sens[sens.term != "const"].groupby("run_family").t_stat.apply(lambda s: s.abs().max())
    text = _ckpt()
    assert f"from 1.39 to {mx['gate_sensitivity_drop_2020_02']:.2f}" in text
    assert f"to {mx['gate_sensitivity_drop_3_largest_moves']:.2f}" in text


def test_r3_pool_windows_are_adjacent_nyse_sessions_and_clean(pool, md, sessions, pdaily):
    """Every 'other window' (not just the 200 placebo draws): pre/post are the NYSE sessions
    around the anchor, anchor month not COVID, RRR priced, returns re-derived from prices_daily."""
    pos = sessions.get_indexer(pool.anchor_day)
    assert (pos >= 0).all()
    assert (sessions[pos - 1] == pool.pre_day.to_numpy()).all()
    assert (sessions[pos + 1] == pool.post_day.to_numpy()).all()
    covid = set(md.loc[md.covid_flag == 1, "month"])
    assert not (set(pool.anchor_day.dt.strftime("%Y-%m")) & covid)
    assert pool.pre_day.min() >= pdaily["RRR"].first_valid_index()
    a = pdaily.loc[pool.pre_day, LEGS].to_numpy()
    b = pdaily.loc[pool.post_day, LEGS].to_numpy()
    r = b / a - 1
    mine = (r[:, 0] + r[:, 1]) / 2 - (r[:, 2] + r[:, 3]) / 2
    assert np.allclose(mine, pool.hedged_ret_2, atol=1e-12)


def test_r3_pool_excludes_padded_window_of_every_release(pool, md, sessions):
    """Anchor never within [pre-1, post+1] sessions of ANY ngcb_public date (all months, incl.
    COVID-flagged and holdout releases) -- the builder's stated exclusion rule."""
    near = set()
    for pub in md.ngcb_public.dropna():
        i = sessions.searchsorted(pd.Timestamp(pub).normalize())
        near |= set(sessions[i - 2:i + 3])
    bad = pool[pool.anchor_day.isin(near)]
    assert bad.empty, bad[["anchor_day"]]


def test_r3_all_placebo_regressions_recomputed(placebo):
    plo = pd.read_csv(TAB / "event_study_placebo_ols.csv")
    for wsub, ycol in WINDOWS:
        for cols, rset in SETS:
            for spec, xs in _specs(cols):
                b = _pick(plo, wsub, rset, spec)
                dd = placebo.dropna(subset=xs)
                _, t = hc1_qr(dd[ycol], dd[xs])
                assert np.allclose(t[1:], b.loc[xs, "t_stat"], rtol=1e-8)


def test_r3_placebo_regressors_are_anchor_month_values(placebo, md):
    m = md.set_index("month")
    assert (placebo.month == placebo.anchor_day.dt.strftime("%Y-%m")).all()
    for c in RAW:
        assert np.allclose(placebo[c], placebo.month.map(m[c]))


def test_r3_variance_ratio_f_and_welch(ev, pool):
    from scipy import stats
    vr = pd.read_csv(TAB / "event_study_variance_ratio.csv").set_index("group")
    a, b = ev.hedged_ret_2, pool.hedged_ret_2
    F = a.var() / b.var()
    p = 2 * min(stats.f.cdf(F, len(a) - 1, len(b) - 1), stats.f.sf(F, len(a) - 1, len(b) - 1))
    assert f"two_sided_p={p:.4f}" in vr.loc["tests", "var_hedged_ret"]
    wt, wp = stats.ttest_ind(a.abs(), b.abs(), equal_var=False)
    assert f"welch_t={wt:.3f}, p={wp:.4f}" == vr.loc["tests", "mean_abs_hedged_ret"]
    assert len(b) == int(float(vr.loc["other_windows", "n"])) and f"N={len(b)}" in _ckpt()


def test_r3_mgm_bid_window_matches_corporate_events_and_no_dev_overlap(ev):
    from src.step1_event_study import MGM_BID_START, MGM_BID_END
    ce = pd.read_csv(DATA / "corporate_events.csv", parse_dates=["start_date", "end_date"])
    bid = ce[(ce.ticker == "MGM") & ce.event.str.contains("People Inc") & (ce.exclude_flag == 1)].iloc[0]
    assert (bid.start_date, bid.end_date) == (MGM_BID_START, MGM_BID_END)
    assert not ev.overlaps_mgm_bid.any() and ev.post_day.max() < MGM_BID_START


def test_r3_runs_csv_has_latest_full_run(ols):
    """The latest step1 batch in results/runs.csv = 53 distinct variants, exactly one primary."""
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    s = runs[runs.step == "step1_event_study"].sort_values("timestamp_utc").tail(53)
    assert s.variant.nunique() == 53 and (s["sample"] == "dev").all()
    is_prim = s.primary.astype(str).str.lower().eq("true")
    assert int(is_prim.sum()) == 1
    prim = s[is_prim].iloc[0]
    assert prim.variant == "real_event|close(R-1)->close(R+1)_primary|raw|joint"
    bld = _builder(ols, "real_event", "primary", "raw", "joint")
    assert prim.trade_t_stat == pytest.approx(bld.loc[RAW, "t_stat"].abs().max(), rel=1e-9)


# ----------------------------------------------------------------- round-3 intraday checks
@pytest.fixture(scope="module")
def minidx(mins):
    """{(sym, day): (minute_of_day array, close array)} for fast known-time lookups."""
    out = {}
    for s, m in mins.items():
        for day, g in m.groupby("day"):
            g = g.sort_values("mod")
            out[(s, day)] = (g["mod"].to_numpy(), g.close.to_numpy())
    return out


def _pt(minidx, pre, day, T, lag):
    """Hedged cum. return close(pre) -> last bar known by minute T (bar known at ts + lag min).
    NaN when any leg has no bar yet (round-4 fixer edit, matches the builder's all-legs rule)."""
    r = {}
    for s in LEGS:
        a = minidx[(s, pre)][1][-1]
        mod, c = minidx.get((s, day), (np.array([]), np.array([])))
        k = np.flatnonzero(mod + lag <= T)
        r[s] = c[k[-1]] / a - 1 if len(k) else np.nan
    return np.mean([r["MGM"], r["WYNN"]]) - np.mean([r["RRR"], r["BYD"]])


def test_r3_intraday_timing_caveat_magnitude_is_true(ev, minidx):
    """Checkpoint: the bar-open vs bar-known (ts+1min) label shift 'moves single-event points by
    roughly 0.1% at most'. Recompute the largest single-event, single-bucket shift (allow 2x)."""
    from src.step1_event_study import BUCKET_MINUTES
    m = re.search(r"by roughly ([0-9.]+)% at most", _ckpt())
    if not m:
        pytest.skip("claim no longer made")
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e = ev.set_index("month").loc[det.month]
    worst, where = 0.0, None
    for mo, r in e.iterrows():
        for role, day in (("event", r.event_day), ("post", r.post_day)):
            for T in BUCKET_MINUTES:
                d = abs(_pt(minidx, r.pre_day, day, T, 0) - _pt(minidx, r.pre_day, day, T, 1))
                if d > worst:
                    worst, where = d, (mo, role, int(T))
    assert worst <= 2 * float(m.group(1)) / 100, (
        f"largest single-event shift is {worst:.2%} at {where}; checkpoint says ~{m.group(1)}% at most")


def test_r3_intraday_endpoint_claim_daily_adjusted_closes(ev):
    """Checkpoint: the chart's close(R-1)->close(R+1) endpoints 'use daily adjusted closes, not
    1-minute bars'. If so, the post_16:00 tercile mean must equal the mean daily hedged_ret_2."""
    if "endpoints (which use daily adjusted closes" not in _ckpt():
        pytest.skip("claim no longer made")
    path = pd.read_csv(TAB / "event_study_intraday_path.csv")
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e = ev.set_index("month")
    for terc in ("top", "bottom"):
        daily = e.loc[det.loc[det.tercile == terc, "month"], "hedged_ret_2"].mean()
        chart = path[(path.tercile == terc) & (path.bucket_label == "post_16:00")]["mean"].iloc[0]
        assert chart == pytest.approx(daily, abs=1e-6), (
            f"{terc}: chart endpoint {chart:.5f} vs daily-adjusted {daily:.5f}")


def test_r3_1600_bar_only_kept_for_nasdaq_listed_names():
    """Spec: RTH bars plus the 16:00 closing-cross bar for Nasdaq names only. (Was a strict xfail
    documenting the deviation; the round-4 fix made the builder symbol-aware.)"""
    from src.step1_event_study import _load_minute_by_date
    (ROOT / "data" / "raw" / "databento" / "ohlcv-1m").stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    for sym in ("MGM", "BYD"):
        g = _load_minute_by_date(sym)
        assert all(960 not in mods for mods, _ in g.values()), sym
    for sym in ("WYNN", "RRR"):
        g = _load_minute_by_date(sym)
        n_1600 = sum(960 in mods for mods, _ in g.values())
        assert n_1600 > 0.9 * len(g), f"{sym}: 16:00 closing-cross bar kept on only {n_1600}/{len(g)} days"


# ================================================================= round-4 fixer additions
# The round-3 intraday caveat claims were hardcoded and false; the builder now computes them.
# These two tests verify the printed numbers the same way the round-3 tests would have.
def test_r4_intraday_endpoint_discrepancy_claim_is_true(ev, mins):
    """The checkpoint states by how much the chart's close(R-1)->close(R+1) endpoint (unadjusted
    1-minute prints) differs from the daily adjusted-close hedged_ret_2: recompute both."""
    m = re.search(r"by up to ([0-9.]+)% for a single event \((\d{4}-\d{2})\)", _ckpt())
    assert m, "endpoint-discrepancy sentence missing from the checkpoint"
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e = ev.set_index("month").loc[det.month]
    diffs = {mo: _path_point(mins, r, r.post_day, "16:00", 0) - r.hedged_ret_2 for mo, r in e.iterrows()}
    worst_mo = max(diffs, key=lambda k: abs(diffs[k]))
    assert worst_mo == m.group(2) and abs(diffs[worst_mo]) * 100 == pytest.approx(float(m.group(1)), abs=0.0051)
    path = pd.read_csv(TAB / "event_study_intraday_path.csv")
    for terc in ("top", "bottom"):
        months = det.loc[det.tercile == terc, "month"]
        chart = path[(path.tercile == terc) & (path.bucket_label == "post_16:00")]["mean"].iloc[0]
        daily = e.loc[months, "hedged_ret_2"].mean()
        pat = (rf"{terc}-tercile mean {re.escape(f'{chart*100:+.3f}')}% (?:on the chart )?vs "
               rf"{re.escape(f'{daily*100:+.3f}')}%")
        assert re.search(pat, _ckpt()), f"tercile-mean sentence for {terc} does not match: {pat}"


def test_r4_intraday_missing_leg_points_are_blank(ev, mins):
    """No single-name fallback: whenever any leg has no bar at or before the bucket time, the
    per-event point must be NaN, and the checkpoint's missing-point count must match."""
    from src.step1_event_study import BUCKET_TIMES
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e = ev.set_index("month").loc[det.month]
    n_missing = 0
    for _, r in e.iterrows():
        for day in (r.event_day, r.post_day):
            for t in BUCKET_TIMES:
                if np.isnan(_path_point(mins, r, day, t, 0)):
                    n_missing += 1
    m = re.search(r"(\d+) of (\d+) event-bucket points", _ckpt())
    assert m and int(m.group(1)) == n_missing and int(m.group(2)) == len(e) * 2 * len(BUCKET_TIMES)


# ================================================================= round-4 tester additions
# Fresh, independent re-derivations (own calendar = SPY trading days in ohlcv_daily.csv; own
# 1-minute loader that filters on CLOCK time, not the parquet's rth flag; own HC0/HC1/HC3).
def _spy_sessions():
    o = pd.read_csv(DATA / "ohlcv_daily.csv", usecols=["date", "ticker", "adj_close"], parse_dates=["date"])
    return pd.DatetimeIndex(sorted(o.loc[(o.ticker == "SPY") & o.adj_close.notna(), "date"].unique()))


@pytest.mark.parametrize("month", ["2016-11", "2018-05", "2019-12", "2022-08", "2024-06"])
def test_r4_five_hedged_returns_spy_calendar(month, md, sessions, adj, ev):
    """Third calendar source (days SPY actually traded) must agree with the NYSE calendar, and the
    hedged returns recomputed from those sessions must equal the builder's (both windows)."""
    spy_days = _spy_sessions()
    pub = pd.Timestamp(md.set_index("month").loc[month, "ngcb_public"])
    i = spy_days.searchsorted(pub, side="left")
    pre, R, post = spy_days[i - 1], spy_days[i], spy_days[i + 1]
    assert (pre, R, post) == tuple(roll(sessions, pub, k) for k in (-1, 0, 1))
    row = ev.set_index("month").loc[month]
    assert (row.pre_day, row.event_day, row.post_day) == (pre, R, post)
    r2 = adj.loc[post, LEGS] / adj.loc[pre, LEGS] - 1
    r1 = adj.loc[R, LEGS] / adj.loc[pre, LEGS] - 1
    assert r2[["MGM", "WYNN"]].mean() - r2[["RRR", "BYD"]].mean() == pytest.approx(row.hedged_ret_2, abs=1e-12)
    assert r1[["MGM", "WYNN"]].mean() - r1[["RRR", "BYD"]].mean() == pytest.approx(row.hedged_ret_1, abs=1e-12)


def test_r4_no_holdout_or_covid_in_any_event_study_output(ev, pool, placebo, md):
    covid = set(md.loc[md.covid_flag == 1, "month"])
    for name, df, cols in (("events", ev, ["ngcb_public", "pre_day", "event_day", "post_day"]),
                           ("pool", pool, ["anchor_day", "pre_day", "event_day", "post_day"]),
                           ("placebo", placebo, ["anchor_day", "pre_day", "event_day", "post_day"])):
        for c in cols:
            assert df[c].max() <= DEV_END, f"{name}.{c} reaches {df[c].max()}"
        assert df.month.max() <= "2024-12" and not (set(df.month) & covid), name
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    assert set(det.month) <= set(ev.month)
    for f in ("event_study_gate_sensitivity.csv", "event_study_placebo_ols.csv", "event_study_ols.csv"):
        n = pd.read_csv(TAB / f).query("term != 'const'").n_obs.max()
        assert n <= 200, f   # no table can have more observations than the dev samples built above


def _sandwich_t(y, X, kind):
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    w = {"HC0": e**2, "HC1": e**2 * n / (n - k), "HC3": e**2 / (1 - h) ** 2}[kind]
    V = XtXi @ (X.T * w) @ X @ XtXi
    return b / np.sqrt(np.diag(V))


def test_r4_ses_are_hc1_not_hc0_or_hc3_and_p_values_normal(ev, ols):
    """Builder t-stats must equal HC1 and be distinguishable from HC0 / HC3; p-values are the
    large-sample normal ones statsmodels reports with cov_type='HC1' (use_t=False)."""
    from scipy import stats
    bld = _builder(ols, "real_event", "primary", "raw", "joint")
    t1, t0, t3 = (_sandwich_t(ev.hedged_ret_2, ev[RAW], k)[1:] for k in ("HC1", "HC0", "HC3"))
    assert np.allclose(t1, bld.loc[RAW, "t_stat"], rtol=1e-9)
    assert not np.allclose(t0, bld.loc[RAW, "t_stat"], rtol=1e-4)
    assert not np.allclose(t3, bld.loc[RAW, "t_stat"], rtol=1e-4)
    p_norm = 2 * stats.norm.sf(np.abs(bld.loc[RAW, "t_stat"]))
    assert np.allclose(p_norm, bld.loc[RAW, "p_value"], rtol=1e-9)


def test_r4_placebo_windows_disjoint_from_every_release_window(placebo, md, sessions):
    """The closed price window [pre_day, post_day] of each placebo draw shares no day with the
    [pre_day, post_day] window of ANY NGCB release (dev, COVID-flagged and holdout months alike),
    so a placebo return cannot contain any part of a release reaction."""
    rel = set()
    for pub in md.ngcb_public.dropna():
        rel |= {roll(sessions, pub, k) for k in (-1, 0, 1)}
    for _, r in placebo.iterrows():
        win = set(sessions[(sessions >= r.pre_day) & (sessions <= r.post_day)])
        assert len(win) == 3 and not (win & rel), r.anchor_day


# ---- own 1-minute loader: clock-time filter (09:30 <= open <= 15:59, plus 16:00 for Nasdaq-listed)
@pytest.fixture(scope="module")
def own_min():
    out = {}
    for s in LEGS:
        b = pd.read_parquet(DATA / "raw" / "databento" / "ohlcv-1m" / f"{s}.parquet", columns=["ts", "close"])
        ts = b.ts.dt.tz_convert("America/New_York")
        mod = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
        hi = 960 if s in ("WYNN", "RRR") else 959
        keep = (mod >= 570) & (mod <= hi)
        df = pd.DataFrame({"day": ts.dt.tz_localize(None).dt.normalize()[keep].to_numpy(),
                           "mod": mod[keep], "close": b.close.to_numpy()[keep]})
        for day, g in df.groupby("day"):
            g = g.sort_values("mod")
            out[(s, day)] = (g["mod"].to_numpy(), g["close"].to_numpy())
    return out


def _own_pt(om, pre, day, T, lag):
    r = []
    for s in LEGS:
        a = om[(s, pre)][1][-1]
        mod, c = om.get((s, day), (np.array([]), np.array([])))
        k = np.flatnonzero(mod + lag <= T)
        r.append(c[k[-1]] / a - 1 if len(k) else np.nan)
    return (r[0] + r[1]) / 2 - (r[2] + r[3]) / 2          # NaN if any leg missing


def test_r4_intraday_known_time_column_and_caveat_numbers(ev, own_min):
    """mean_known/n_known must be the strict known-by-bucket-time rule (bar open + 1 min <= bucket),
    mean the bar-open rule; the checkpoint's worst single-event shift and worst tercile-mean shift
    must equal a fresh recompute (not just be within 2x)."""
    from src.step1_event_study import BUCKET_TIMES
    path = pd.read_csv(TAB / "event_study_intraday_path.csv")
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    e = ev.set_index("month")
    for terc in ("top", "bottom"):
        months = det.loc[det.tercile == terc, "month"]
        for role, col in (("event", "event_day"), ("post", "post_day")):
            for t in BUCKET_TIMES:
                T = int(t[:2]) * 60 + int(t[3:])
                v0 = np.array([_own_pt(own_min, e.loc[m, "pre_day"], e.loc[m, col], T, 0) for m in months])
                v1 = np.array([_own_pt(own_min, e.loc[m, "pre_day"], e.loc[m, col], T, 1) for m in months])
                row = path[(path.tercile == terc) & (path.bucket_label == f"{role}_{t}")].iloc[0]
                assert row.n == np.isfinite(v0).sum() and row.n_known == np.isfinite(v1).sum()
                assert np.nanmean(v0) == pytest.approx(row["mean"], abs=1e-12, nan_ok=True)
                assert np.nanmean(v1) == pytest.approx(row.mean_known, abs=1e-12, nan_ok=True)  # 09:30 strict = no bar known yet
    # worst single-event shift over ALL eligible events (mid tercile included, as the builder does)
    worst, where = 0.0, None
    for m, r in e.loc[det.month].iterrows():
        for role, day in (("event", r.event_day), ("post", r.post_day)):
            for t in BUCKET_TIMES:
                T = int(t[:2]) * 60 + int(t[3:])
                d = abs(_own_pt(own_min, r.pre_day, day, T, 0) - _own_pt(own_min, r.pre_day, day, T, 1))
                if d > worst:
                    worst, where = d, (m, f"{role}_{t}")
    txt = _ckpt()
    m1 = re.search(r"by roughly ([0-9.]+)% at most \(worst case (\d{4}-\d{2}) (\w+_\d\d:\d\d)", txt)
    assert m1 and (m1.group(2), m1.group(3)) == where, (m1 and m1.groups(), where)
    assert worst * 100 == pytest.approx(float(m1.group(1)), abs=0.0051)
    mshift = (path["mean"] - path["mean_known"]).abs().max()
    m2 = re.search(r"tercile means by at most ([0-9.]+)%", txt)
    assert m2 and mshift * 100 == pytest.approx(float(m2.group(1)), abs=0.00051)


def test_r4_intraday_anchor_is_closing_cross_for_nasdaq_and_1559_for_nyse(ev, own_min):
    """Anchor = last kept bar on R-1: 16:00 cross for WYNN/RRR, <=15:59 RTH bar for MGM/BYD."""
    det = pd.read_csv(TAB / "event_study_intraday_detail.csv")
    for pre in ev.set_index("month").loc[det.month, "pre_day"]:
        for s in ("WYNN", "RRR"):
            assert own_min[(s, pre)][0][-1] == 960, (s, pre)
        for s in ("MGM", "BYD"):
            assert own_min[(s, pre)][0][-1] <= 959, (s, pre)


def test_r4_gate_prose_claims_hold(ols):
    """Every quantitative claim in the gate + 'Gate scope' paragraphs, recomputed from the tables."""
    txt = _ckpt()
    real = ols[(ols.run_family == "real_event") & (ols.term != "const")].copy()
    real["a"] = real.t_stat.abs()
    prim = real[real.window.str.contains("primary")]
    sec = real[~real.window.str.contains("primary")]
    over = real[real.a >= 1.5]
    assert f"(joint + one-at-a-time) = {prim[prim.regressor_set == 'raw'].a.max():.2f}" in txt
    assert f"8 primary-window regressions (raw + surprise, joint + one-at-a-time) = {prim.a.max():.2f}" in txt
    assert f"ALL 16 pre-registered regressions (both windows) = {real.a.max():.2f}" in txt
    assert real.groupby(["window", "regressor_set", "spec"]).ngroups == 16
    if (real.a < 1.5).all():
        assert "every one of the 16 pre-registered" in txt
    elif (prim.a < 1.5).all():
        assert "GATE TRIGGERED on the primary window" in txt and "**NOT met**" in txt
        assert "every one of the 16 pre-registered" not in txt
        # (i) crossings only on the secondary window, one-at-a-time specs
        assert set(over.window) == {"close(R-1)->close(R)"} and over.spec.str.startswith("uni_").all()
        assert f"{len(over)} of them reach |t| >= 1.5" in txt
        assert f"joint regression has max |t| = {sec[sec.spec == 'joint'].a.max():.2f}" in txt
        assert f"surprise versions max |t| = {sec[sec.regressor_set == 'surprise'].a.max():.2f}" in txt
        # (iii) no crossing clears p < 0.05
        assert (real.p_value >= 0.05).all()
        # (ii) placebo max |t| yardstick, and the disclosed placebo surprise N
        plo = pd.read_csv(TAB / "event_study_placebo_ols.csv").query("term != 'const'")
        assert f"itself reaches |t| = {plo.t_stat.abs().max():.2f}" in txt
        assert f"N={int(plo[plo.regressor_set == 'surprise'].n_obs.min())}, not 200" in txt
    else:
        assert "Gate passed" in txt


def test_r4_gate_logic_in_main_covers_all_8_primary_specs():
    """main() sets gate_fail from the primary-window raw AND surprise rows (not raw only)."""
    import inspect
    from src import step1_event_study as m
    src_main = inspect.getsource(m.main)
    blk = src_main[src_main.index("primary_block"):src_main.index("gate_fail =")]
    assert "regressor_set" not in blk and 'window.str.contains("primary")' in blk


def test_r4_plots_written():
    for f in ("event_study_coefficients.png", "event_study_intraday_path.png", "event_study_variance_ratio.png"):
        p = ROOT / "results" / "plots" / f
        assert p.stat().st_size > 10_000, f        # FileNotFoundError: skipped without the private files (tests/conftest.py)
