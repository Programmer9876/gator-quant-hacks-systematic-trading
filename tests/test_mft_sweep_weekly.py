"""
Verifier tests (round 1) for job `sweep_weekly`: the decay (tau) correlation sweep of the weekly jets signal family
('weekly' = assumed live, 'weekly_lag30' = 30 days later), development 2018-05..2024-12 only.

Two engines are checked:
  * the wrapper  src/mft/sweep_decay_weekly.py (+ src/mft/sweep_decay.py) -> sandbox/mft/sweep/weekly/{results_family,best_tau}.csv, prep.npz
  * the builder's own cross-check engine  sandbox/mft/sweep/weekly/own_engine/{cells,best_tau}.csv, fwd_returns.parquet

The core test re-computes selected ICs from scratch with code written here (own decision grid, own as-of prices from the raw
minute bars, own decayed signal from the C3 events file, scipy Spearman) and requires them to equal the published numbers.
Outputs are only read; nothing is written. Tests skip when the outputs are missing.
"""
import src  # noqa: F401  (always first: memory cap)

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
WK = ROOT / "sandbox" / "mft" / "sweep" / "weekly"
OWN = WK / "own_engine"
EVENTS = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
SOURCES = ("weekly", "weekly_lag30")
TAUS = ("1", "2", "3", "5", "10", "20", "40", "hold")
HORIZONS = ("1h", "eod", "1s", "3s", "5s", "10s")
AHEAD = {"1s": 1, "3s": 3, "5s": 5, "10s": 10}
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SIGN = {"MGM": 1.0, "WYNN": 1.0, "RRR": -1.0, "BYD": -1.0}
DEV_START, DEV_END = np.datetime64("2018-05-01"), np.datetime64("2024-12-31")
SKIP = (np.datetime64("2020-03-01"), np.datetime64("2021-11-30"))

need = pytest.mark.skipif(not (OWN / "cells.csv").exists() or not (WK / "results_family.csv").exists(), reason="sweep outputs missing")


def _read(p):
    return pd.read_csv(p, dtype={"tau": str, "best_tau": str})


# ------------------------------------------------------------------ fixtures (computed once)
@pytest.fixture(scope="module")
def cells():
    return _read(OWN / "cells.csv")


@pytest.fixture(scope="module")
def own_best():
    return _read(OWN / "best_tau.csv")


@pytest.fixture(scope="module")
def fam():
    return _read(WK / "results_family.csv")


@pytest.fixture(scope="module")
def fam_best():
    return _read(WK / "best_tau.csv")


@pytest.fixture(scope="module")
def events():
    """Per source: info_ns, planned_exit ns, basket-side signed strength (MGM leg), dev period, hedged variant. Written here."""
    ev = pd.read_parquet(EVENTS)
    out = {}
    for s in SOURCES:
        e = ev[(ev.source == s) & (ev.variant == "hedged") & (ev.period == "dev") & (ev.stock == "MGM")].sort_values("info_ts")
        out[s] = {"info": pd.DatetimeIndex(e.info_ts).tz_convert("UTC").as_unit("ns"),
                  "exit": pd.DatetimeIndex(e.planned_exit).tz_convert("UTC").as_unit("ns"),
                  "v": (e.strength * e.direction).to_numpy(float),
                  "id": e.event_id.to_numpy()}
    return out


def my_signal(dec_utc, ev, tau):
    """Decayed signal, basket side, my own loop-free code: sum_e v_e * 0.5**((pos_t - pos_e)/tau) over info_e < t.
    'hold' (v1 rule) = v_e while info_e < t <= exit_e (the own engine's convention; the wrapper uses t < exit)."""
    from src.bot.inventory import session_position
    dec_utc = dec_utc.as_unit("ns")
    t = dec_utc.asi8
    known = ev["info"].asi8[None, :] < t[:, None]
    if tau == "hold":
        return ((known & (t[:, None] <= ev["exit"].asi8[None, :])) * ev["v"][None, :]).sum(1)
    age = session_position(dec_utc)[:, None] - session_position(ev["info"])[None, :]
    return (np.where(known, 0.5 ** (np.where(known, age, 0.0) / float(tau)), 0.0) * ev["v"][None, :]).sum(1)


@pytest.fixture(scope="module")
def indep():
    """Decision grid + forward returns rebuilt independently from the raw minute bars (as-of = last bar strictly before)."""
    from src.mft import data
    sess = data.sessions().reset_index(drop=True)
    days = sess.date.to_numpy().astype("datetime64[D]")
    cm = sess.close_min.to_numpy()
    rows = [(i, m) for i in np.where((days >= DEV_START) & (days <= DEV_END))[0] for m in range(600, 931, 30) if m <= cm[i] - 30]
    si = np.array([r[0] for r in rows])
    mm = np.array([r[1] for r in rows])

    def utc(day_idx, minute):
        wall = pd.DatetimeIndex(days[day_idx].astype("datetime64[ns]")) + pd.to_timedelta(minute, unit="m")
        return wall.tz_localize("America/New_York").tz_convert("UTC")

    t0 = utc(si, mm).as_unit("ns")
    q, okm, j = {}, {}, {}
    for h in HORIZONS:
        if h == "1h":
            jj, qq, ok = si, utc(si, mm + 60), mm + 60 <= cm[si]
        elif h == "eod":
            jj, qq, ok = si, utc(si, cm[si]), np.ones(len(si), bool)
        else:
            jj = si + AHEAD[h]
            ok = jj < len(sess)
            jj = np.minimum(jj, len(sess) - 1)
            ok &= days[jj] <= DEV_END
            qq = utc(jj, np.minimum(mm, cm[jj]))
        q[h], okm[h], j[h] = qq, ok, jj
    ret = {}
    for st in STOCKS:
        b = data.load_minutes(st)
        bt = b.ts.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        bars = pd.DataFrame({"bt": bt.values, "c": b.close.to_numpy(float), "bday": b.ts.dt.tz_localize(None).dt.normalize().values.astype("datetime64[D]")})

        def asof(qts, want_day):
            left = pd.DataFrame({"qt": qts.values, "k": np.arange(len(qts))}).sort_values("qt")
            mrg = pd.merge_asof(left, bars, left_on="qt", right_on="bt", direction="backward", allow_exact_matches=False).sort_values("k")
            same = mrg.bday.to_numpy() == want_day          # bar must belong to the session of the query
            return np.where(same, mrg.c.to_numpy(), np.nan)
        p0 = asof(t0, days[si])
        r = {}
        for h in HORIZONS:
            p1 = asof(q[h], days[j[h]])
            r[h] = np.where(okm[h], p1 / p0 - 1.0, np.nan)
        ret[st] = r
    return {"t": t0, "date": days[si], "minute": mm, "exit_day": {h: days[j[h]] for h in HORIZONS}, "ret": ret}


def target_return(ind, h, target):
    r = ind["ret"]
    if target == "SPREAD":
        return 0.5 * (r["MGM"][h] + r["WYNN"][h]) - 0.5 * (r["RRR"][h] + r["BYD"][h])
    return SIGN[target] * r[target][h]


def valid_rows(ind, h):
    fin = np.all([np.isfinite(ind["ret"][s][h]) for s in STOCKS], axis=0)
    touches = (ind["exit_day"][h] >= SKIP[0]) & (ind["date"] <= SKIP[1])
    return fin & ~touches


# ------------------------------------------------------------------ own engine: structure and internal consistency
@need
def test_own_cells_shape_and_family(cells):
    assert len(cells) == 480
    assert not cells.duplicated(["source", "tau", "horizon", "target"]).any()
    assert set(cells.source) == set(SOURCES) and set(cells.tau) == set(TAUS) and set(cells.horizon) == set(HORIZONS)
    assert (cells.n_perm == 10000).all()
    assert cells.p_perm_2s.between(1 / 10001 - 1e-15, 1).all()


@need
def test_own_bh_recomputed(cells):
    q = multipletests(cells.p_perm_2s, method="fdr_bh")[1]
    assert np.allclose(q, cells.q_bh, atol=1e-12)
    assert (cells.q_bh >= 0.10).all()
    assert abs(cells.q_bh.min() - 0.9066) < 1e-3                      # builder: "minimum BH q is 0.907"


@need
def test_own_headline_counts(cells):
    sig = cells[cells.p_perm_2s < 0.05]
    assert len(sig) == 18 and (sig.ic < 0).all()                     # builder: 18 cells, all negative
    assert int((cells.ic > 0).sum()) == 163
    top = cells.set_index(["source", "tau", "horizon", "target"])
    assert abs(top.loc[("weekly_lag30", "20", "10s", "SPREAD"), "ic"] - (-0.217)) < 6e-4
    assert abs(top.loc[("weekly", "40", "10s", "SPREAD"), "ic"] - (-0.197)) < 6e-4


@need
def test_own_best_tau_consistent(cells, own_best):
    assert len(own_best) == 60 and (own_best.n_tests_family == 480).all()
    for r in own_best.itertuples():
        sub = cells[(cells.source == r.source) & (cells.horizon == r.horizon) & (cells.target == r.target)]
        assert len(sub) == 8
        assert sub.loc[sub.ic.idxmax(), "tau"] == r.best_tau
        one_sided = sub.loc[sub.ic.idxmax(), "p_perm_1s_pos"]
        assert r.p_best_adj >= one_sided - 1e-12                     # max-statistic p can never beat the single-cell p


# ------------------------------------------------------------------ own engine: independent recomputation
CHECK_CELLS = [("weekly_lag30", "20", "10s", "SPREAD"), ("weekly", "40", "10s", "SPREAD"), ("weekly_lag30", "1", "1h", "SPREAD"),
               ("weekly", "2", "3s", "SPREAD"), ("weekly", "hold", "5s", "SPREAD"), ("weekly_lag30", "3", "eod", "RRR"),
               ("weekly", "10", "1s", "WYNN")]


@need
def test_own_grid_and_returns_match_independent(indep):
    f = pd.read_parquet(OWN / "fwd_returns.parquet")
    assert len(f) == len(indep["t"])
    assert np.array_equal(f.t_ns.to_numpy(), indep["t"].asi8)
    assert pd.DatetimeIndex(f.date).max() <= pd.Timestamp("2024-12-31")
    for h in HORIZONS:
        for tg in STOCKS + ("SPREAD",):
            mine, theirs = target_return(indep, h, tg), f[f"{h}_{tg}"].to_numpy()
            assert np.array_equal(np.isnan(mine), np.isnan(theirs)), (h, tg)
            assert np.allclose(mine[~np.isnan(mine)], theirs[~np.isnan(theirs)], rtol=0, atol=1e-12), (h, tg)


@need
@pytest.mark.parametrize("cell", CHECK_CELLS)
def test_own_ic_recomputed_independently(cell, cells, events, indep):
    src_, tau, h, tg = cell
    S = my_signal(indep["t"], events[src_], tau)
    rows = valid_rows(indep, h)
    y = target_return(indep, h, tg)
    pub = cells.set_index(["source", "tau", "horizon", "target"]).loc[cell]
    assert int(rows.sum()) == int(pub.n_obs)
    assert abs(spearmanr(S[rows], y[rows]).statistic - pub.ic) < 1e-9
    h1 = rows & (indep["date"] < np.datetime64("2022-01-01"))
    h2 = rows & (indep["date"] >= np.datetime64("2022-01-01"))
    assert abs(spearmanr(S[h1], y[h1]).statistic - pub.ic_h1) < 1e-9
    assert abs(spearmanr(S[h2], y[h2]).statistic - pub.ic_h2) < 1e-9


@need
def test_my_signal_equals_contract_c1(events, indep):
    """My signal == src.bot.inventory.decayed_signal (contract C1) on a few decision times, so the recomputation above is C1."""
    from src.bot import inventory
    ev = pd.read_parquet(EVENTS)
    rng = np.random.default_rng(7)
    for s in SOURCES:
        raw = ev[(ev.source == s) & (ev.variant == "hedged") & (ev.period == "dev")]
        prep = inventory.PreparedEvents(raw)
        for k in rng.choice(len(indep["t"]), 15, replace=False):
            t = indep["t"][k:k + 1]
            mine = my_signal(t, events[s], 5)[0]
            c1 = inventory.decayed_signal(prep, t[0], {"tau_sessions": {s: 5}})
            assert abs(c1.get((s, "MGM"), 0.0) - mine) < 1e-9 and abs(c1.get((s, "BYD"), 0.0) + mine) < 1e-9


# ------------------------------------------------------------------ timing: live vs lag-30 kept separate, no look-ahead, no 2025
@need
def test_lag30_is_later_than_live_and_dev_only(events):
    live = dict(zip([i.split(":", 1)[1] for i in events["weekly"]["id"]], events["weekly"]["info"]))
    lag = dict(zip([i.split(":", 1)[1] for i in events["weekly_lag30"]["id"]], events["weekly_lag30"]["info"]))
    common = sorted(set(live) & set(lag))
    assert len(common) > 300
    gaps = np.array([(lag[k] - live[k]).days for k in common])
    assert (gaps >= 25).all()                                        # lag30 is public ~a month after the live assumption
    for s in SOURCES:
        assert events[s]["info"].max() < pd.Timestamp("2025-01-01", tz="UTC")


@need
def test_wrapper_prep_dev_only_and_decision_minutes():
    z = np.load(WK / "prep.npz", allow_pickle=False)
    t = pd.DatetimeIndex(z["dec_ns"], tz="UTC").tz_convert("America/New_York")
    mins = t.hour * 60 + t.minute
    assert set(np.unique(mins)) <= set(range(600, 931, 30))
    assert t.min() >= pd.Timestamp("2018-05-01", tz="America/New_York")
    assert t.max() < pd.Timestamp("2024-12-31 16:00", tz="America/New_York")
    ev = pd.read_parquet(EVENTS)
    for s in SOURCES:                                                 # each source's events are its own dev events, nothing else
        e = ev[(ev.source == s) & (ev.variant == "hedged") & (ev.period == "dev") & (ev.stock == "MGM")]
        assert np.array_equal(np.sort(z[f"{s}_ns"]), np.sort(pd.DatetimeIndex(e.info_ts).as_unit("ns").asi8))


# ------------------------------------------------------------------ wrapper (main deliverable)
@need
def test_wrapper_family_and_bh(fam):
    assert len(fam) == 576 and set(fam.group) == set(SOURCES)        # no 'ALL' group mixing live and lag-30
    assert not fam.duplicated(["group", "tau", "horizon", "target"]).any()
    assert np.allclose(multipletests(fam.p_two, method="fdr_bh")[1], fam.q_family, atol=1e-12)
    assert (fam.q_family > 0.10).all() and not fam.works.any()
    assert abs(fam.q_family.min() - 0.832) < 1e-3
    assert (fam.n_tests_family == 576).all()


@need
def test_wrapper_report_numbers_match_csv(fam, fam_best):
    rep = (WK / "REPORT.md").read_text(encoding="utf-8")
    assert f"p < 0.05 in {int((fam.p_two < 0.05).sum())} of 576" in rep
    assert f"IC > 0 in {int((fam.ic > 0).sum())}" in rep
    assert "No cell survives" in rep
    for r in fam_best.itertuples():
        sub = fam[(fam.group == r.group) & (fam.horizon == r.horizon) & (fam.target == r.target)]
        assert sub.loc[sub.ic.idxmax(), "tau"] == r.best_tau
    # section-3 spread grid in REPORT equals the CSV
    for s in SOURCES:
        block = rep.split(f"**{s}** (tau in trading sessions)")[1].split("\n\n")[1]
        for line in block.splitlines()[2:]:
            cols = [c.strip() for c in line.strip("|").split("|")]
            for tau, txt in zip(TAUS, cols[1:]):
                v = float(re.sub(r"\*", "", txt))
                ic = fam[(fam.group == s) & (fam.tau == tau) & (fam.horizon == cols[0]) & (fam.target == "spread")].ic.iloc[0]
                assert abs(round(ic, 3) - v) < 1.5e-3


@need
@pytest.mark.parametrize("cell", [("weekly_lag30", "20", "10s", "spread"), ("weekly", "3", "1h", "MGM"), ("weekly", "40", "5s", "spread"),
                                  ("weekly_lag30", "1", "eod", "BYD")])
def test_wrapper_ic_recomputed_with_my_signal(cell, fam, events):
    """The wrapper's IC from its own returns Z but MY decayed signal (so its signal path and target signs are checked)."""
    z = np.load(WK / "prep.npz", allow_pickle=False)
    s, tau, h, tg = cell
    S = my_signal(pd.DatetimeIndex(z["dec_ns"], tz="UTC"), events[s], tau)
    Z = z["Z"][:, :, HORIZONS.index(h)]
    y = (Z[:, 0] + Z[:, 1] - Z[:, 2] - Z[:, 3]) / 4.0 if tg == "spread" else SIGN[tg] * Z[:, STOCKS.index(tg)]
    pub = fam[(fam.group == s) & (fam.tau == tau) & (fam.horizon == h) & (fam.target == tg)].ic.iloc[0]
    assert abs(spearmanr(S, y).statistic - pub) < 1e-9


@need
def test_engines_use_same_prices(indep):
    """Wrapper Z = log(p1/p0)/sigma(day): on rows both engines share, log(1+r_mine)/Z must be one constant per (day, stock)."""
    z = np.load(WK / "prep.npz", allow_pickle=False)
    pos = pd.Index(indep["t"].asi8).get_indexer(z["dec_ns"])
    assert (pos >= 0).all()
    for k, st in enumerate(STOCKS):
        for h in ("1h", "10s"):
            r = indep["ret"][st][h][pos]
            Z = z["Z"][:, k, HORIZONS.index(h)]
            ok = np.isfinite(r) & (np.abs(Z) > 1e-6) & (np.abs(r) > 1e-6)
            ratio = pd.Series(np.log1p(r[ok]) / Z[ok]).groupby(indep["date"][pos][ok]).agg(lambda x: x.max() / x.min() - 1 if len(x) > 1 else 0.0)
            assert ratio.abs().max() < 1e-8, (st, h, ratio.abs().max())


@need
def test_engines_agree_on_spread_ic_direction(cells, fam):
    """Different return definitions (simple vs sigma-scaled log, COVID rows dropped vs kept), so only broad agreement is required."""
    a = cells[cells.target == "SPREAD"].set_index(["source", "tau", "horizon"]).ic
    b = fam[fam.target == "spread"].set_index(["group", "tau", "horizon"]).ic
    b.index.names = a.index.names
    j = pd.concat([a, b], axis=1, keys=["own", "wrap"]).dropna()
    assert len(j) == 96
    assert np.corrcoef(j.own, j.wrap)[0, 1] > 0.8
    big = j[(j.own.abs() > 0.1) | (j.wrap.abs() > 0.1)]
    assert (np.sign(big.own) == np.sign(big.wrap)).all()
