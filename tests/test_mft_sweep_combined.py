"""
Independent verifier tests for src/mft/sweep_decay_combined.py (job sweep_combined, round 1).

What is checked (everything recomputed WITHOUT the builder's signal / return / IC code where it matters):
  - family test count = 512 tau combinations x 6 horizons x 5 targets = 15,360, as the report says;
  - BH q recomputed by hand, best-per-cell tables and marginal tau profiles re-derived from ic_grid.csv;
  - the IC of selected rows recomputed end to end: own decision grid, C1 inventory.decayed_signal for the
    numeric taus, own 'hold' rule, own forward returns with pandas merge_asof (strictly before), scipy Spearman;
  - the circular-shift permutation p of one row by brute-force np.roll over all shifts;
  - look-ahead guards on synthetic events (an event stamped exactly at the decision is not counted);
  - the permutation test detects a planted signal and does not reject on noise (synthetic data).
Run:  python -m pytest tests/test_mft_sweep_combined.py -q
"""
import src  # noqa: F401  (memory guard first)

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.mft import sweep_decay_combined as sw

OUT = Path(sw.OUT_DIR)
NY = "America/New_York"
TAU_STR = {"tau_monthly": str, "tau_c20": str, "tau_weekly": str}


# ------------------------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grid():
    if not (OUT / "ic_grid.csv").exists():
        pytest.skip("sweep outputs not present")
    return pd.read_csv(OUT / "ic_grid.csv", dtype=TAU_STR)


@pytest.fixture(scope="module")
def best():
    return pd.read_csv(OUT / "best_by_horizon.csv", dtype=TAU_STR)


@pytest.fixture(scope="module")
def indep():
    """Independent decision grid, events and forward returns (no builder helpers used)."""
    from src.mft import data
    s = data.sessions()
    s = s[(s["date"] >= "2018-05-01") & (s["date"] <= "2024-12-31")].reset_index(drop=True)
    rows = []
    for i, r in s.iterrows():
        for m in range(600, 931, 30):                       # 10:00 .. 15:30
            if m <= r["close_min"] - 30:
                rows.append((i, pd.Timestamp(r["date"]).tz_localize(NY) + pd.Timedelta(minutes=m), m, r["close_min"]))
    pts = pd.DataFrame(rows, columns=["sidx", "t", "slot", "close"])
    # targets per horizon (NY times); NaT where the horizon is invalid
    tg = {}
    tg["1h"] = pts["t"] + pd.Timedelta(minutes=60)
    tg["1h"] = tg["1h"].where(pts["slot"] + 60 <= pts["close"])
    tg["eod"] = pts["t"].dt.normalize() + pd.to_timedelta(pts["close"], unit="min")
    for h, n in (("1s", 1), ("3s", 3), ("5s", 5), ("10s", 10)):
        j = pts["sidx"] + n
        ok = j < len(s)
        jj = j.clip(upper=len(s) - 1)
        d2 = pd.DatetimeIndex(s["date"].to_numpy()[jj]).tz_localize(NY)
        mins = np.minimum(pts["slot"].to_numpy(), s["close_min"].to_numpy()[jj])
        t2 = pd.Series(d2 + pd.to_timedelta(mins, unit="min"), index=pts.index)
        tg[h] = t2.where(ok)

    def price_before(bars, times):
        """Last close strictly before `times`, same NY day, at most 30 minutes old."""
        q = pd.DataFrame({"t": times.dt.tz_convert("UTC").dt.as_unit("ns"), "k": np.arange(len(times))})
        valid = q["t"].notna()
        q2 = q[valid].sort_values("t")
        b = pd.DataFrame({"t": bars["ts"].dt.tz_convert("UTC").dt.as_unit("ns"), "bt": bars["ts"].dt.tz_convert("UTC").dt.as_unit("ns"), "px": bars["close"]})
        m = pd.merge_asof(q2, b, on="t", direction="backward", allow_exact_matches=False)
        good = ((m["t"] - m["bt"]) <= pd.Timedelta(minutes=30)) & \
               (m["t"].dt.tz_convert(NY).dt.date == m["bt"].dt.tz_convert(NY).dt.date)
        out = np.full(len(times), np.nan)
        out[m["k"].to_numpy()] = np.where(good, m["px"], np.nan)
        return out

    ret = {}
    for st in sw.STOCKS:
        bars = data.load_minutes(st)
        p0 = price_before(bars, pts["t"])
        for h, t in tg.items():
            ret[(h, st)] = np.log(price_before(bars, t) / p0)
    ev = pd.read_parquet(sw.EVENTS_PATH)
    ev = ev[(ev["period"] == "dev") & (ev["variant"] == "hedged") & ev["source"].isin(["A", "B_live", "C20", "weekly"])]
    return {"pts": pts, "ret": ret, "ev": ev, "max_target": max(t.max() for t in tg.values() if t.notna().any())}


def indep_signal(ix, taus, theta=0.05):
    """MGM sleeve signal for a tau triple {group: float or 'hold'} at all decision points (C1 for numeric taus)."""
    from src.bot import inventory
    ev = ix["ev"]
    groups = {"monthly": ["A", "B_live"], "C20": ["C20"], "weekly": ["weekly"]}
    now = ix["pts"]["t"].dt.tz_convert("UTC")
    now_ns = now.to_numpy().astype("datetime64[ns]").astype("int64")
    out = np.zeros(len(now))
    numeric = {}
    for g, srcs in groups.items():
        e = ev[(ev["stock"] == "MGM") & ev["source"].isin(srcs)]
        if taus[g] == "hold":
            info = pd.to_datetime(e["info_ts"], utc=True).to_numpy().astype("datetime64[ns]").astype("int64")
            ex = pd.to_datetime(e["planned_exit"], utc=True).to_numpy().astype("datetime64[ns]").astype("int64")
            w = (info[None, :] < now_ns[:, None]) & (now_ns[:, None] < ex[None, :])
            out += w.astype(float) @ (e["strength"] * e["direction"]).to_numpy(float)
        else:
            for s_ in srcs:
                numeric[s_] = float(taus[g])
    if numeric:
        e = ev[(ev["stock"] == "MGM") & ev["source"].isin(list(numeric))]
        prep = inventory.prepare_events(e)
        par = {"tau_sessions": numeric}
        out += np.array([sum(inventory.decayed_signal(prep, t, par).values()) for t in now])
    out[np.abs(out) < theta] = 0.0
    return out


def indep_target(ret, h, tg):
    if tg == "spread":
        return 0.5 * (ret[(h, "MGM")] + ret[(h, "WYNN")]) - 0.5 * (ret[(h, "RRR")] + ret[(h, "BYD")])
    return (1.0 if tg in ("MGM", "WYNN") else -1.0) * ret[(h, tg)]


def indep_mask(ret, h):
    hs = ("1h",) if h == "1h" else ("eod", "1s", "3s", "5s", "10s")
    ok = np.ones(len(ret[("eod", "MGM")]), bool)
    for hh in hs:
        for st in sw.STOCKS:
            ok &= np.isfinite(ret[(hh, st)])
    return ok


# ------------------------------------------------------------------------------------------------
# Output-file consistency
# ------------------------------------------------------------------------------------------------
def test_family_count_and_layout(grid):
    fam = grid[grid["in_family"]]
    assert len(fam) == 15360 == 512 * 6 * 5
    assert len(grid) == 15360 + 30
    assert fam.groupby(["horizon", "target"]).size().eq(512).all()
    assert fam[["tau_monthly", "tau_c20", "tau_weekly"]].drop_duplicates().shape[0] == 512
    assert set(fam["tau_monthly"]) == set(sw.TAU_LABELS)
    assert set(grid["horizon"]) == set(sw.HORIZONS) and set(grid["target"]) == set(sw.TARGETS)
    rep = (OUT / "REPORT.md").read_text(encoding="utf-8")
    assert "15,360" in rep


def test_bh_q_recomputed_by_hand(grid):
    fam = grid[grid["in_family"]]
    p = fam["p_perm_1s"].to_numpy()
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    qq = np.empty(n)
    qq[o] = np.minimum(q, 1.0)
    assert np.allclose(qq, fam["q_bh"].to_numpy(), atol=1e-12)
    assert (fam["q_bh"] < 0.10).sum() == 0
    assert (fam["p_perm_1s"] < 0.05).sum() == 728


def test_permutation_invariants(grid):
    fam = grid[grid["in_family"]]
    # best-of-512 at each shift >= this combination at that shift  =>  p_maxT >= p
    assert (fam["p_maxT_cell"] >= fam["p_perm_1s"] - 1e-12).all()
    assert fam["p_perm_1s"].between(0, 1).all() and fam["p_perm_2s"].between(0, 1).all()
    # p is a multiple of 1/n_points (exact enumeration of all shifts, k=0 included)
    k = fam["p_perm_1s"] * fam["n_points"]
    assert np.allclose(k, np.round(k), atol=1e-6)
    assert set(fam.loc[fam["horizon"] == "1h", "n_points"]) == {18379}
    assert set(fam.loc[fam["horizon"] != "1h", "n_points"]) == {19944}


def test_best_tables_reproduce(grid, best):
    fam = grid[grid["in_family"]]
    for (h, tg), sub in fam.groupby(["horizon", "target"]):
        b = sub.loc[sub["ic"].idxmax()]
        row = best[(best["horizon"] == h) & (best["target"] == tg) & (best["rule"] == "max_ic")].iloc[0]
        assert row["combo_id"] == b["combo_id"] and abs(row["ic"] - b["ic"]) < 1e-15
        assert abs(row["median_ic_all_512"] - sub["ic"].median()) < 1e-15
        s2 = sub[(sub["ic_2018_2021"] > 0) & (sub["ic_2022_2024"] > 0)]
        if len(s2):
            r2 = best[(best["horizon"] == h) & (best["target"] == tg) & (best["rule"] == "max_ic_both_halves_positive")].iloc[0]
            assert r2["combo_id"] == s2.loc[s2["ic"].idxmax(), "combo_id"]
    # the headline numbers quoted in the builder report
    sp = best[(best["target"] == "spread") & (best["rule"] == "max_ic")].set_index("horizon")
    assert abs(sp.loc["3s", "ic"] - 0.0441) < 5e-5 and (sp.loc["3s", ["tau_monthly", "tau_c20", "tau_weekly"]] == ["1", "hold", "1"]).all()
    assert abs(sp.loc["1h", "p_perm_1s"] - 0.031) < 5e-4
    assert (best.loc[best["rule"] == "max_ic", "p_maxT_cell"] >= 0.05).all()
    assert abs(best.loc[best["rule"] == "max_ic", "p_maxT_cell"].min() - 0.085) < 1e-3


def test_marginal_profile_equals_mean_of_grid(grid):
    """mean IC over the other two groups' taus at shift 0 must equal the mean of the ic_grid rows."""
    bt = pd.read_csv(OUT / "best_tau_by_source.csv", dtype={"best_tau": str})
    fam = grid[grid["in_family"]]
    col = {"monthly": "tau_monthly", "C20": "tau_c20", "weekly": "tau_weekly"}
    for _, r in bt.sample(20, random_state=0).iterrows():
        sub = fam[(fam["horizon"] == r["horizon"]) & (fam["target"] == r["target"])]
        m = sub.groupby(col[r["group"]])["ic"].mean()
        for lab in sw.TAU_LABELS:
            assert abs(m[lab] - r[f"ic_tau_{lab}"]) < 1e-12
        assert m.idxmax() == r["best_tau"]


# ------------------------------------------------------------------------------------------------
# End-to-end independent recomputation
# ------------------------------------------------------------------------------------------------
CASES = [  # (taus monthly, C20, weekly), horizon, target
    (("1", "hold", "1"), "3s", "spread"),
    (("2", "hold", "1"), "1h", "spread"),
    (("5", "1", "5"), "3s", "MGM"),
    (("10", "20", "5"), "eod", "BYD"),
    (("40", "3", "hold"), "10s", "RRR"),
]


def test_decision_grid_and_no_holdout(indep):
    pts = indep["pts"]
    assert len(pts) == 20058
    assert indep["max_target"] < pd.Timestamp("2025-01-01", tz=NY)
    assert indep["ev"]["info_ts"].max() < pd.Timestamp("2025-01-01", tz="UTC")


@pytest.mark.parametrize("taus,h,tg", CASES)
def test_ic_recomputed_independently(indep, grid, taus, h, tg):
    g = dict(zip(("monthly", "C20", "weekly"), taus))
    s = indep_signal(indep, g)
    mask = indep_mask(indep["ret"], h)
    x = indep_target(indep["ret"], h, tg)
    rho = spearmanr(s[mask], x[mask])[0]
    row = grid[(grid["tau_monthly"] == taus[0]) & (grid["tau_c20"] == taus[1]) & (grid["tau_weekly"] == taus[2])
               & (grid["horizon"] == h) & (grid["target"] == tg)].iloc[0]
    assert row["n_points"] == mask.sum()
    assert abs(rho - row["ic"]) < 1e-9, (rho, row["ic"])
    # split halves
    h2 = (indep["pts"]["t"] >= pd.Timestamp("2022-01-01", tz=NY)).to_numpy()
    for sel, c in ((mask & ~h2, "ic_2018_2021"), (mask & h2, "ic_2022_2024")):
        assert abs(spearmanr(s[sel], x[sel])[0] - row[c]) < 1e-9
    assert abs((s[mask] != 0).mean() - row["coverage"]) < 1e-12


def test_c1_reference_row_recomputed(indep, grid):
    s = indep_signal(indep, {"monthly": 6.0, "C20": 20.0, "weekly": 3.0})
    mask = indep_mask(indep["ret"], "eod")
    x = indep_target(indep["ret"], "eod", "spread")
    ref = grid[(~grid["in_family"]) & (grid["horizon"] == "eod") & (grid["target"] == "spread")].iloc[0]
    assert abs(spearmanr(s[mask], x[mask])[0] - ref["ic"]) < 1e-9


def test_permutation_p_brute_force(indep, grid):
    """All circular shifts by np.roll on independently built ranks reproduce p_perm_1s and p_perm_2s."""
    taus = ("1", "hold", "1")
    s = indep_signal(indep, dict(zip(("monthly", "C20", "weekly"), taus)))
    mask = indep_mask(indep["ret"], "3s")
    a = pd.Series(s[mask]).rank().to_numpy()
    b = pd.Series(indep_target(indep["ret"], "3s", "spread")[mask]).rank().to_numpy()
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    T = len(a)
    ics = np.array([np.dot(np.roll(a, k), b) / T for k in range(T)])
    p1 = (ics >= ics[0] - 1e-12).mean()
    p2 = (np.abs(ics) >= abs(ics[0]) - 1e-12).mean()
    row = grid[(grid["tau_monthly"] == "1") & (grid["tau_c20"] == "hold") & (grid["tau_weekly"] == "1")
               & (grid["horizon"] == "3s") & (grid["target"] == "spread")].iloc[0]
    assert abs(p1 - row["p_perm_1s"]) < 1e-12 and abs(p2 - row["p_perm_2s"]) < 1e-12
    assert T - 1 >= 2000


# ------------------------------------------------------------------------------------------------
# Synthetic checks of the builder's functions
# ------------------------------------------------------------------------------------------------
def test_kernel_strictly_before_and_hold():
    t0 = pd.Timestamp("2024-03-05 15:00", tz=NY)
    ev = pd.DataFrame({"ns": sw.to_ns([t0, t0 - pd.Timedelta(days=1)]),
                       "exit_ns": sw.to_ns([t0 + pd.Timedelta(days=3), t0]),
                       "pos": sw.session_pos(pd.DatetimeIndex([t0, t0 - pd.Timedelta(days=1)]).tz_convert("UTC")),
                       "signed": [1.0, 2.0]})
    ns = sw.to_ns([t0])
    pos = sw.session_pos(pd.DatetimeIndex([t0]).tz_convert("UTC"))
    k = sw.kernel(ev, ns, pos, 2.0)[0]
    assert k[0] == 0.0                                  # stamped exactly now: not known yet
    assert abs(k[1] - 0.5 ** (1.0 / 2.0)) < 1e-12       # one session old, tau 2
    kh = sw.kernel(ev, ns, pos, None)[0]
    assert kh[0] == 0.0 and kh[1] == 0.0                # hold ends AT planned_exit (exit == now -> off)


def test_analyse_detects_planted_signal_and_respects_null():
    rng = np.random.default_rng(7)
    P = 3000
    T = P
    noise = {(h, st): rng.standard_normal(P) * 0.01 for h in sw.HORIZONS for st in sw.STOCKS}
    sig = np.zeros((sw.N_GRID + 1, P))
    sig[:] = rng.standard_normal(P)                       # same series in every row
    planted = dict(noise)
    for st in ("MGM", "WYNN"):
        planted[("eod", st)] = noise[("eod", st)] + 0.01 * sig[0]
    is_h2 = np.arange(P) >= P // 2
    mask = np.ones(T, bool)
    res, _ = sw.analyse(sig, mask, [("eod", "spread"), ("1s", "spread")], planted, is_h2)
    assert res["ic"][0, 0] > 0.3 and res["p1"][0, 0] <= 1.0 / T + 1e-12
    assert res["p1"][0, 1] > 0.01                          # noise column not significant
