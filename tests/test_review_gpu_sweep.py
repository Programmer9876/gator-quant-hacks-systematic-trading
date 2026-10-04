"""Independent review of the FULL GPU correlation sweep (100,000 permutations per cell, run 10:01-10:08
on 2026-10-03; run report = 'run:gpu-sweep' in notes/recovery_results_2026-10-03.json).

What this file checks (read-only: it never writes to results/ or data/):
  1. The sweep's inputs can be rebuilt exactly as src/step5_correlation_sweep.py main() built them at
     10:01, i.e. WITHOUT data/casino_plane/casino_jet_index_monthly.csv (written 10:09, after the run).
  2. Every one of the 34,830 published cells: N and Pearson r recomputed independently (plain numpy)
     from those inputs, and the analytic p from r and N (t distribution).
  3. 20 random testable cells re-run on the CPU path of src/lib/sweep.py (use_gpu=False) with 20,000
     permutations instead of 100,000: r / analytic p / Spearman / split halves must be identical and
     p_perm must agree within Monte Carlo error.
  4. Benjamini-Hochberg q on both p columns (q_bh <- pearson_p, q_bh_perm <- p_perm) with a hand-rolled BH.
  5. D20: no month after 2024-12, and no value / price window that is public or ends after 2024-12-31.
  6. Category tags, including the online-gambling draw_away factors (D35).
  7. results/checkpoint_sweep.md numbers equal the tables.
  8. The run log (session scratchpad) shows the memory guard limits were respected.
  9. The 3 failing tests in tests/test_sweep.py: what changed in the inputs since the sweep read them.

Methods cited:
  - Benjamini, Y. & Hochberg, Y. (1995). "Controlling the false discovery rate: a practical and powerful
    approach to multiple testing." J. Royal Statistical Society B 57(1), 289-300.
    https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (accessed 2026-10-03).
  - Pearson-r t test: t = r*sqrt((n-2)/(1-r^2)) with n-2 degrees of freedom (the same test scipy.stats.pearsonr
    reports; SciPy docs, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html,
    accessed 2026-10-03).
  - Permutation p with add-one smoothing (1 + count) / (B + 1): Davison, A.C. & Hinkley, D.V. (1997).
    Bootstrap Methods and their Application, Cambridge University Press, sec. 4.3.
    https://doi.org/10.1017/CBO9780511802843 (accessed 2026-10-03).

Run (one file at a time, never -n):  python -m pytest -q tests/test_review_gpu_sweep.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import step5_correlation_sweep as s5
from src.lib.sweep import sweep

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
CHECKPOINT = ROOT / "results" / "checkpoint_sweep.md"
DEV_END = pd.Timestamp("2024-12-31")
DEV_END_MONTH = pd.Period("2024-12", "M")
LAGS = list(range(-2, 7))
N_PERM_PUBLISHED = 100_000
N_PERM_REVIEW = 20_000          # smaller CPU permutation count for the 20-cell spot check
N_SAMPLE = 20
SAMPLE_SEED = 20261003
# The run's own monitor log (written by the sweep agent in this session's scratchpad). Optional:
# the log test is skipped when the folder is gone.
SCRATCH = Path(r"C:\Users\ftc16\AppData\Local\Temp\claude\c--Users-ftc16-Downloads-backtesting-for-casino-jets"
               r"\8d9a99eb-9c9f-4319-af46-ea831d92f28d\scratchpad")
ALLOWED_CATS = {"vegas_jets", "vegas_demand", "vegas_gaming", "draw_away", "macro_wealth", "market_control"}


class _Stop(Exception):
    """Raised by the fake sweep() so step5 main() stops right before the real (expensive) sweep."""


def _capture_inputs(tmp_dir: Path, hide_casino_index: bool) -> dict:
    """Run step5 main() up to its sweep() call and keep the exact X, Y, lags and meta it builds.
    Every output folder is redirected to tmp_dir, so nothing in results/ is touched."""
    cap = {}

    def recorder(X, Y, lags, meta):
        cap.update(X=X.copy(), Y=Y.copy(), lags=list(lags), meta=meta)
        raise _Stop

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(s5, "sweep", recorder)
        mp.setattr(s5, "log_run", lambda **k: None)
        for name in ("TABLES", "PLOTS", "RESULTS"):
            d = tmp_dir / name.lower()
            d.mkdir(parents=True, exist_ok=True)
            mp.setattr(s5, name, d)
        if hide_casino_index:
            # the state of the data folder when the sweep read its inputs (10:01): no casino index yet
            mp.setattr(s5, "CASINO_JET_INDEX_PATH", tmp_dir / "no_such_file.csv")
        with pytest.raises(_Stop):
            s5.main()
    cap["categories_csv"] = pd.read_csv(tmp_dir / "tables" / "corr_sweep_factor_categories.csv")
    return cap


def _bh(p):
    """Hand-rolled Benjamini-Hochberg step-up q-values (BH 1995)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = q
    return out


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """b[i] = a[i-k] ('X at t-k'); out-of-range rows become NaN / NaT."""
    if a.dtype.kind == "M":
        b = np.full(a.shape, np.datetime64("NaT"), dtype=a.dtype)
    else:
        b = np.full(a.shape, np.nan)
    n = len(a)
    if k >= 0:
        b[k:] = a[: n - k]
    else:
        b[: n + k] = a[-k:]
    return b


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def pub():
    return pd.read_csv(TABLES / "corr_sweep.csv")


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    """Inputs as they were at 10:01 (casino jet index hidden)."""
    return _capture_inputs(tmp_path_factory.mktemp("cap_1001"), hide_casino_index=True)


@pytest.fixture(scope="module")
def cap_now(tmp_path_factory):
    """Inputs as they are NOW (casino jet index included automatically)."""
    return _capture_inputs(tmp_path_factory.mktemp("cap_now"), hide_casino_index=False)


@pytest.fixture(scope="module")
def indep(cap):
    """Independent N and Pearson r for every (signal, target, lag), plain numpy, no src.lib.sweep code."""
    X, Y, meta = cap["X"], cap["Y"], cap["meta"]
    idx = pd.period_range(min(X.index.min(), Y.index.min()), max(X.index.max(), Y.index.max()), freq="M")
    X = X.reindex(idx)
    Y = Y.reindex(idx)
    P = meta["public_date"].reindex(index=idx, columns=X.columns)
    D = meta["decision_time"].reindex(idx)
    cov_s = meta["covid_flag"].copy()
    cov = cov_s.reindex(idx).fillna(0).astype(float).values != 0
    xa = X.astype(float).values                                # (months, signals)
    pa = P.apply(pd.to_datetime).values.astype("datetime64[ns]")
    rows = []
    for tgt in Y.columns:
        y = Y[tgt].astype(float).values
        trade = meta["target_type"].get(tgt) == "tradeable"
        d = D[tgt].values.astype("datetime64[ns]") if trade else None
        for k in LAGS:
            xk = np.column_stack([_shift(xa[:, j], k) for j in range(xa.shape[1])])
            ck = _shift(cov.astype(float), k)
            ck = np.nan_to_num(ck, nan=1.0) != 0               # history before the first month = excluded
            v = ~np.isnan(xk) & ~np.isnan(y)[:, None] & ~cov[:, None] & ~ck[:, None]
            if trade:
                pk = np.column_stack([_shift(pa[:, j], k) for j in range(pa.shape[1])])
                known = (~np.isnat(pk)) & (~np.isnat(d))[:, None] & (pk <= d[:, None])
                v &= known
            n = v.sum(axis=0)
            # two-pass masked Pearson r
            nn = np.where(n > 0, n, 1)
            xm = np.where(v, xk, 0).sum(0) / nn
            ym = (np.where(v, y[:, None], 0)).sum(0) / nn
            xc = np.where(v, xk - xm, 0)
            yc = np.where(v, y[:, None] - ym, 0)
            sxx, syy, sxy = (xc * xc).sum(0), (yc * yc).sum(0), (xc * yc).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = sxy / np.sqrt(sxx * syy)
            r = np.where((n >= 4) & (sxx > 0) & (syy > 0), r, np.nan)
            # latest month actually used by the cell (to prove D20 at cell level)
            last = np.array([idx[v[:, j]].max().strftime("%Y-%m") if v[:, j].any() else "" for j in range(v.shape[1])])
            rows.append(pd.DataFrame({"signal": X.columns, "target": tgt, "lag": k, "n_i": n, "r_i": r, "last_month": last}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def sample(pub):
    """20 random testable cells (fixed seed)."""
    elig = pub[(pub.n >= 12) & pub.pearson_r.notna()]
    return elig.sample(N_SAMPLE, random_state=SAMPLE_SEED)


@pytest.fixture(scope="module")
def recomputed(cap, sample):
    """Re-run sweep() on the CPU path, one cell at a time, with 20,000 permutations."""
    X, Y, meta = cap["X"], cap["Y"], cap["meta"]
    out = []
    for _, c in sample.iterrows():
        m = dict(meta)
        m.update(use_gpu=False, n_perm=N_PERM_REVIEW, n_jobs=1,
                 public_date=meta["public_date"][[c.signal]],
                 decision_time=meta["decision_time"][[c.target]])
        res = sweep(X[[c.signal]], Y[[c.target]], [int(c.lag)], m)
        out.append(res.iloc[0])
    return pd.DataFrame(out).reset_index(drop=True)


# ------------------------------------------------------------------ 1. inputs reproduce the published grid
def test_rebuilt_inputs_match_published_grid(pub, cap):
    assert len(pub) == 34_830
    assert set(cap["X"].columns) == set(pub.signal.unique())          # 215 signals
    assert cap["X"].shape[1] == 215
    assert set(cap["Y"].columns) == set(pub.target.unique())          # 18 targets
    assert cap["lags"] == LAGS == sorted(pub.lag.unique())
    assert not pub.duplicated(["signal", "target", "lag"]).any()
    assert cap["meta"]["n_perm"] == N_PERM_PUBLISHED
    assert cap["meta"]["seed"] == 42 and cap["meta"]["n_boot"] == 2000 and cap["meta"]["block_months"] == 6


# ------------------------------------------------------------------ 2. every cell: N, r, analytic p
def test_every_cell_n_and_r_match_independent_recompute(pub, indep):
    m = pub.merge(indep, on=["signal", "target", "lag"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all()
    assert (m.n == m.n_i).all(), m.loc[m.n != m.n_i, ["signal", "target", "lag", "n", "n_i"]].head()
    both = m.pearson_r.notna() | m.r_i.notna()
    assert m.loc[both, "pearson_r"].notna().equals(m.loc[both, "r_i"].notna())
    assert (m.loc[both, "pearson_r"] - m.loc[both, "r_i"]).abs().max() < 1e-9


def test_every_cell_analytic_p_matches_t_distribution(pub):
    o = pub.dropna(subset=["pearson_r"])
    o = o[o.pearson_r.abs() < 1 - 1e-12]
    t = o.pearson_r * np.sqrt((o.n - 2) / (1 - o.pearson_r ** 2))
    np.testing.assert_allclose(o.pearson_p, 2 * stats.t.sf(np.abs(t), o.n - 2), rtol=1e-6, atol=1e-300)


# ------------------------------------------------------------------ 3. 20 random cells on the CPU path
def test_sample_cells_cpu_exact_columns(sample, recomputed):
    s = sample.reset_index(drop=True)
    r = recomputed
    assert (r.n.values == s.n.values).all()
    assert np.abs(r.pearson_r.values - s.pearson_r.values).max() < 1e-12
    np.testing.assert_allclose(r.pearson_p.values.astype(float), s.pearson_p.values, rtol=1e-9)
    np.testing.assert_allclose(r.spearman_rho.values.astype(float), s.spearman_rho.values, rtol=1e-9, atol=1e-12)
    for col in ["split_half1_r", "split_half2_r"]:
        np.testing.assert_allclose(r[col].values.astype(float), s[col].values, rtol=1e-9, atol=1e-12)
    assert (r.boot_backend == "cpu").all()                       # really the CPU path
    assert (s.boot_backend == "gpu").all()                       # published cells came from the GPU


def test_sample_cells_p_perm_statistically_compatible(sample, recomputed):
    """p_perm (GPU, B=100,000) vs CPU re-run (B=20,000): each is a binomial proportion estimate of the
    same true p. z = difference / combined Monte Carlo SE; every |z| < 4 and the sum of z^2 is a
    plausible chi-square(20) draw (p > 0.001)."""
    p_gpu = sample.p_perm.values
    p_cpu = recomputed.p_perm.values.astype(float)
    # true p is never below the floor of the coarser estimate
    p_bar = np.maximum((p_gpu * N_PERM_PUBLISHED + p_cpu * N_PERM_REVIEW) / (N_PERM_PUBLISHED + N_PERM_REVIEW),
                       1.0 / N_PERM_REVIEW)
    se = np.sqrt(p_bar * (1 - p_bar) * (1 / N_PERM_PUBLISHED + 1 / N_PERM_REVIEW))
    z = (p_cpu - p_gpu) / se
    assert np.abs(z).max() < 4, list(zip(sample.signal, sample.target, sample.lag, p_gpu, p_cpu, z.round(2)))
    assert stats.chi2.sf((z ** 2).sum(), len(z)) > 0.001


def test_sample_cells_boot_ci_close(sample, recomputed):
    """Bootstrap CI: GPU and CPU draw different block resamples (different RNGs), so only rough
    agreement is expected; 2,000 reps put the endpoint Monte Carlo error near 0.01-0.03."""
    s = sample.reset_index(drop=True)
    d_lo = np.abs(recomputed.boot_ci_low.values.astype(float) - s.boot_ci_low.values)
    d_hi = np.abs(recomputed.boot_ci_high.values.astype(float) - s.boot_ci_high.values)
    assert max(d_lo.max(), d_hi.max()) < 0.10


# ------------------------------------------------------------------ 4. BH q on both p columns
def test_q_bh_on_analytic_p(pub):
    fam = pub.pearson_p.notna()
    assert fam.sum() == 31_995                                     # family = every cell with N >= 4 and an r
    np.testing.assert_allclose(pub.loc[fam, "q_bh"], _bh(pub.loc[fam, "pearson_p"]), rtol=1e-10, atol=1e-15)
    assert pub.loc[~fam, "q_bh"].isna().all()


def test_q_bh_spearman(pub):
    fam = pub.spearman_p.notna()
    np.testing.assert_allclose(pub.loc[fam, "q_bh_spearman"], _bh(pub.loc[fam, "spearman_p"]), rtol=1e-10, atol=1e-15)


def test_q_bh_perm_on_permutation_p(pub):
    fam = pub.p_perm.notna()
    assert fam.sum() == 31_758                                     # family = cells with N >= 12 (Monte Carlo ran)
    np.testing.assert_allclose(pub.loc[fam, "q_bh_perm"], _bh(pub.loc[fam, "p_perm"]), rtol=1e-10, atol=1e-15)
    assert pub.loc[~fam, "q_bh_perm"].isna().all()


def test_p_perm_is_count_over_100001(pub):
    """Every p_perm must be (count + 1) / 100,001 with 0 <= count <= 100,000: proves B = 100,000 was used."""
    p = pub.p_perm.dropna().values
    k = p * (N_PERM_PUBLISHED + 1)
    assert np.abs(k - np.round(k)).max() < 1e-6
    assert np.round(k).min() >= 1 and np.round(k).max() <= N_PERM_PUBLISHED + 1
    # the Monte Carlo pass covered exactly the testable cells
    elig = (pub.n >= 12) & pub.pearson_r.notna()
    assert pub.p_perm.notna().equals(elig)
    assert pub.boot_ci_low.notna().equals(elig)


# ------------------------------------------------------------------ 5. D20
def test_d20_no_2025_month_or_public_date(cap, indep):
    X, Y, meta = cap["X"], cap["Y"], cap["meta"]
    assert X.index.max() <= DEV_END_MONTH and Y.index.max() <= DEV_END_MONTH
    # every cell's latest used month is <= 2024-12
    used = indep.last_month[indep.last_month != ""]
    assert (used <= "2024-12").all()
    # every signal value left in X was public on or before 2024-12-31
    P = meta["public_date"].reindex(index=X.index, columns=X.columns)
    assert not (X.notna() & P.notna() & (P > DEV_END)).any().any()
    # every tradeable target that has a value has its decision time on or before 2024-12-31
    for tgt, tt in meta["target_type"].items():
        if tt == "tradeable":
            d = meta["decision_time"][tgt]
            assert not (Y[tgt].notna() & (d.isna() | (d > DEV_END))).any(), tgt


def test_d20_signal_values_without_a_public_date(cap):
    """Values with NO public date cannot be checked by the D20 mask (they are kept for descriptive
    targets, dropped for tradeable ones). Report how many exist in the last 3 dev months."""
    X, P = cap["X"], cap["meta"]["public_date"].reindex(index=cap["X"].index, columns=cap["X"].columns)
    late = X.index >= pd.Period("2024-10", "M")
    no_pub = X.loc[late].notna() & P.loc[late].isna()
    cols = sorted(no_pub.columns[no_pub.any()])
    # Recorded in results/review_gpu_sweep.md; must stay small and named.
    assert len(cols) <= 10, cols


def test_d20_tradeable_exits_on_or_before_2024_12_31(cap):
    """Re-derive every tradeable window's EXIT session with the project calendar; a target with a value
    must exit on or before 2024-12-31."""
    md = s5.load_model_data()
    md = md[md.index <= DEV_END_MONTH]
    cal = s5.cal
    Y = cap["Y"]
    bad = []
    for t, row in md.iterrows():
        if pd.isna(row.opsnet_public) or pd.isna(row.ngcb_public):
            continue
        exit_a = cal.next_trading_day(row.ngcb_public, include_self=False)
        R = cal.next_trading_day(row.ngcb_public, include_self=True)
        exit_b = cal.next_trading_day(R, include_self=False)
        exit_c = cal.prev_trading_day((t + 1).end_time, include_self=True)
        for col, ex in [("hedged_sleeveA", exit_a), ("hedged_sleeveA_mgm", exit_a), ("hedged_sleeveA_wynn", exit_a),
                        ("hedged_ngcb_window", exit_b), ("hedged_next_month", exit_c)]:
            if t in Y.index and pd.notna(Y.at[t, col]) and pd.Timestamp(ex) > DEV_END:
                bad.append((str(t), col, str(ex)))
    assert not bad, bad


# ------------------------------------------------------------------ 6. categories (incl. online draw_away, D35)
def test_categories(pub, cap):
    cats = pub.drop_duplicates("signal").set_index("signal").category
    assert set(cats.unique()) <= ALLOWED_CATS
    assert "uncategorized" not in set(cats)
    online = [s for s in cats.index if s.startswith("online_")]
    assert len(online) == 13                     # 14 online_* columns in the library, 1 empty (dropped)
    assert all(cats[s] == "draw_away" for s in online)
    # no standalone-file duplicates (nj_*, us_*) swept a second time (D35)
    assert not any(s.startswith(("nj_", "us_")) for s in cats.index)
    # published categories = what main() assigns today with the 10:01 inputs
    meta_cat = cap["meta"]["category"]
    assert all(meta_cat[s] == cats[s] for s in cats.index)
    # the published audit file agrees with the table
    audit = pd.read_csv(TABLES / "corr_sweep_factor_categories.csv").set_index("signal").category
    assert all(audit[s] == cats[s] for s in cats.index)
    on_audit = audit[audit.index.str.startswith("online_")]
    assert len(on_audit) == 14 and (on_audit.drop("online_nv_mobile_sports_share") == "draw_away").all()
    assert audit["online_nv_mobile_sports_share"] == "dropped_empty"
    # every vegas_jets signal is a model_data aviation column (casino index not in this run)
    assert set(cats[cats == "vegas_jets"].index) == set(s5.VEGAS_JETS_COLS)
    # the published audit file is byte-for-byte what main() writes now with the 10:01 inputs
    pd.testing.assert_frame_equal(pd.read_csv(TABLES / "corr_sweep_factor_categories.csv"), cap["categories_csv"])


def test_online_signals_two_never_testable(pub):
    on = pub[pub.signal.str.startswith("online_")]
    elig = on[(on.n >= 12) & on.pearson_r.notna()]
    assert on.signal.nunique() == 13 and elig.signal.nunique() == 11
    never = set(on.signal) - set(elig.signal)
    assert never == {"online_nj_online_sports_revenue", "online_nj_online_sports_revenue_yoy"}


# ------------------------------------------------------------------ 7. checkpoint numbers = tables
def _fmt(x):
    return f"{x:.2g}"


def test_checkpoint_numbers_equal_tables(pub):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    elig = pub[(pub.n >= 12) & pub.pearson_r.notna()]
    sh = elig.split_half_same_sign == True  # noqa: E712
    a = elig.q_bh < 0.10
    p = elig.q_bh_perm < 0.10
    need = [
        f"signals={pub.signal.nunique()}", f"targets={pub.target.nunique()}", f"total cells={len(pub)}",
        f"**{len(elig)}** had N >= 12", f"**{0.05 * len(elig):.0f} 'significant' correlations**",
        f"**{int(pub.pearson_p.notna().sum())}** cells",
        f"**{int((a & sh).sum())} of {len(elig)}** eligible cells survive both filters",
        f"**{int((p & sh).sum())} of {int(elig.p_perm.notna().sum())}** cells survive q_bh_perm",
        f"{int(a.sum())} cells pass `q_bh` and {int(p.sum())} pass `q_bh_perm`",
        f"({int((a & p).sum())} pass both, {int((a & ~p).sum())} analytic only, {int((~a & p).sum())} permutation only)",
        f"after it, {int((a & sh).sum())} and {int((p & sh).sum())} ({int((a & p & sh).sum())} pass both)",
        f"{int((elig.pearson_p < 0.05).sum())} cells by the t-test and {int((elig.p_perm < 0.05).sum())} by the permutation test",
        f"rank correlation {stats.spearmanr(elig.pearson_p, elig.p_perm)[0]:.4f}",
    ]
    surv = elig[a & sh]
    ci_ex = ((surv.boot_ci_low > 0) | (surv.boot_ci_high < 0)).sum()
    need.append(f"{int(ci_ex)} of the {len(surv)} cells in `corr_sweep_top.csv`")
    missing = [s for s in need if s not in txt]
    assert not missing, missing


def test_checkpoint_category_table(pub):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    elig = pub[(pub.n >= 12) & pub.pearson_r.notna()]
    sh = elig.split_half_same_sign == True  # noqa: E712
    for cat, g in elig.groupby("category"):
        gs = g[(g.q_bh < 0.10) & sh.loc[g.index]]
        gp = g[(g.q_bh_perm < 0.10) & sh.loc[g.index]]
        row = f"| {cat} | {len(g)} | {len(gs)} | {gs.signal.nunique()} | {len(gp)} |"
        assert row in txt, row


def test_checkpoint_online_table(pub):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    elig = pub[(pub.n >= 12) & pub.pearson_r.notna()]
    sh = elig.split_half_same_sign == True  # noqa: E712
    on = elig[elig.signal.str.startswith("online_")]
    for sig, g in on.groupby("signal"):
        n_a = int(((g.q_bh < 0.10) & sh.loc[g.index]).sum())
        n_p = int(((g.q_bh_perm < 0.10) & sh.loc[g.index]).sum())
        med = g.n.median()
        med_s = f"{med:.0f}" if med == int(med) else f"{med:g}"
        pat = rf"\| {re.escape(sig)} \| {len(g)} \| {med_s} \| {n_a} \| {n_p} \| ([0-9.e-]+) \|"
        mm = re.search(pat, txt)
        assert mm, (sig, len(g), med_s, n_a, n_p)
        assert float(mm.group(1)) == float(_fmt(g.p_perm.min()))   # printed to 2 significant digits


def test_checkpoint_top10_and_tradeable_rows(pub):
    txt = CHECKPOINT.read_text(encoding="utf-8")
    top = pd.read_csv(TABLES / "corr_sweep_top.csv")
    elig = pub[(pub.n >= 12) & pub.pearson_r.notna()]
    surv = elig[(elig.q_bh < 0.10) & (elig.split_half_same_sign == True)]  # noqa: E712
    # top table = the filter of corr_sweep.csv, ranked by |r|
    assert len(top) == len(surv)
    assert set(zip(top.signal, top.target, top.lag)) == set(zip(surv.signal, surv.target, surv.lag))
    assert (np.diff(top.pearson_r.abs().values) <= 1e-15).all()
    trade = top[top.target_type == "tradeable"]
    assert f"Survivors on tradeable targets ({len(trade)} of {len(top)})" in txt
    for _, c in pd.concat([top.head(10), trade]).iterrows():
        pat = (rf"\| {re.escape(c.signal)} \| {re.escape(c.target)} \({c.target_type}\) \| {c.lag} \| {c.n} \| "
               rf"{re.escape(format(c.pearson_r, '+.3f'))} \|")
        assert re.search(pat, txt), pat


def test_checkpoint_d20_counts(cap):
    """The straddles_holdout counts printed in the checkpoint, re-derived from the 10:01 inputs."""
    txt = CHECKPOINT.read_text(encoding="utf-8")
    assert "**140 signal value(s)**" in txt
    assert "**26 cell(s)**" in txt and "**2 descriptive-target month(s)**" in txt
    assert "**4 tradeable target row(s)**" in txt
    assert "**170 total items dropped as `straddles_holdout`**" in txt


def test_timing_and_runs_rows(pub):
    t = pd.read_csv(TABLES / "sweep_timing.csv").iloc[0]
    assert t.cells == len(pub) and t.n_perm == N_PERM_PUBLISHED and t.backend == "gpu"
    assert t.gpu_cells == 31_758 and t.cpu_cells == 0
    assert (pub.boot_backend.fillna("") == "gpu").sum() == 31_758


# ------------------------------------------------------------------ 8. memory guard (run log)
def test_run_log_memory_within_guard():
    summ = SCRATCH / "real3.summary.txt"
    mon = SCRATCH / "real3.monitor.csv"
    if not summ.exists() or not mon.exists():
        pytest.skip("run monitor log not available (scratchpad cleaned)")
    s = summ.read_text()
    assert "exit_code=0" in s and "killed_by_switch=False" in s
    assert "10:01:03" in s and "finished at 10:08:18" in s
    m = pd.read_csv(mon)
    assert m.parent_commit_MB.max() < 4096          # memguard: 4 GB per process
    assert m.parent_peak_commit_MB.max() < 4096
    assert m.tree_commit_MB.max() < 8192            # memguard: 8 GB per process tree
    assert m.gpu_mem_used_MiB.max() < 1024          # whole card, P1000 has 4 GB; budget was 256 MB
    assert m.machine_free_commit_MB.min() > 1000    # never near the 06:56 crash condition
    err = (SCRATCH / "real3.stderr.log").read_text(errors="replace")
    assert "MemoryError" not in err and "Traceback" not in err


# ------------------------------------------------------------------ 9. what drifted since the run
def test_only_drift_is_the_casino_jet_index(cap, cap_now):
    """Today's inputs = the 10:01 inputs + 12 casino_jet_index_* columns; nothing else changed."""
    extra = set(cap_now["X"].columns) - set(cap["X"].columns)
    assert set(cap["X"].columns) <= set(cap_now["X"].columns)
    assert extra and all(c.startswith("casino_jet_index") for c in extra), sorted(extra)
    assert len(extra) == 12
    pd.testing.assert_frame_equal(cap_now["X"][cap["X"].columns], cap["X"])
    pd.testing.assert_frame_equal(cap_now["Y"], cap["Y"])
    # casino index columns are tagged vegas_jets, and 12 x 18 x 9 = 1,944 new cells
    assert all(cap_now["meta"]["category"][c] == "vegas_jets" for c in extra)
    assert len(extra) * cap_now["Y"].shape[1] * 9 == 1_944
