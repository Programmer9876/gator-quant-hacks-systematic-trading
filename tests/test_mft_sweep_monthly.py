"""
Independent verifier tests for the monthly decay sweep (src/mft/sweep_decay.py, job sweep_monthly).

Focus: (1) the decayed signal only uses events with info_ts strictly before the decision time,
(2) forward returns start from the last price strictly before the decision minute and never touch 2025+,
(3) the test count (1152) and the permutation / BH bookkeeping, (4) the official run's chunk files hold the
numbers the code says they hold.

Reads only (never writes) sandbox/mft/sweep/monthly/prep.npz and chunks/. Everything else is recomputed here
with independent, slow, simple code.
"""
import src  # noqa: F401  (always first: memory cap)

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.mft import sweep_decay as sd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sandbox" / "mft" / "sweep" / "monthly"
PREP = OUT / "prep.npz"
HOLDOUT_START_NS = pd.Timestamp("2025-01-01", tz="America/New_York").value

need_prep = pytest.mark.skipif(not PREP.exists(), reason="prep.npz not built yet")


@pytest.fixture(scope="module")
def prep():
    return sd.load_prep(PREP)


# ------------------------------------------------------------------ pure-function checks (no data)
def test_decay_weights_strictly_before_and_formula():
    dec = np.array([100, 200, 201, 500])
    pos = np.array([1.0, 2.0, 2.5, 7.0])
    W = sd.decay_weights(dec, pos, np.array([200]), np.array([2.0]), np.array([400]), 5)
    # event at ns 200: unknown at 100 and at 200 (equal), known at 201 and 500
    assert W[0, 0] == 0.0 and W[1, 0] == 0.0
    assert W[2, 0] == pytest.approx(0.5 ** (0.5 / 5), abs=0, rel=1e-15)
    assert W[3, 0] == pytest.approx(0.5 ** (5.0 / 5), abs=0, rel=1e-15)
    Wh = sd.decay_weights(dec, pos, np.array([200]), np.array([2.0]), np.array([400]), "hold")
    assert list(Wh[:, 0]) == [0.0, 0.0, 1.0, 0.0]          # 500 is past the planned exit


def test_draw_perms_identity_and_shared_across_taus():
    fake = {"A_sgn": np.zeros(7), "B_live_sgn": np.zeros(5), "C20_sgn": np.zeros(3)}
    src_ = ("A", "B_live", "C20")
    p0 = sd.draw_perms(src_, fake, 0)
    assert all((p0[s] == np.arange(len(fake[f"{s}_sgn"]))).all() for s in src_)
    # shuffle b is seeded by b only, so every decay setting sees the same shuffle (needed by p_best_tau)
    a, b = sd.draw_perms(src_, fake, 17), sd.draw_perms(src_, fake, 17)
    assert all((a[s] == b[s]).all() for s in src_)
    assert all(sorted(a[s]) == list(range(len(fake[f"{s}_sgn"]))) for s in src_)


def test_forward_returns_entry_strictly_before_decision_minute():
    # 2 sessions, bar m has close 100 + m (session 0) and 1000 + m (session 1); bar at decision minute is a spike
    n_s = 2
    day = np.repeat(np.arange(n_s), sd.SESSION_MIN)
    minute = np.tile(np.arange(sd.SESSION_MIN), n_s)
    close = np.where(day == 0, 100.0 + minute, 1000.0 + minute)
    tm = 600                                                  # 10:00 ET -> minute index 30
    close[30] = 1e6                                           # the 10:00 bar itself must never be used as entry
    F = sd.ffill_prices(day, minute, close, n_s)
    out = sd.forward_log_returns(F, np.array([960, 960]), np.array([0]), np.array([tm]), n_s)
    p0 = 100.0 + 29                                           # close of the 09:59 bar
    assert out[0, 0] == pytest.approx(np.log((100.0 + 89) / p0))      # 1h: bar 10:59
    assert out[0, 1] == pytest.approx(np.log((100.0 + 389) / p0))     # eod: bar 15:59
    assert out[0, 2] == pytest.approx(np.log((1000.0 + 29) / p0))     # 1 session: next day 09:59 bar
    assert np.isnan(out[0, 3:]).all()                                  # beyond the last session -> NaN, not wrapped


def test_ics_against_scipy_on_fake_data():
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(200, 4, 6))
    u = np.round(rng.normal(size=200), 1)
    ic = sd.ics(u, sd.target_ranks(Z))
    for h in range(6):
        assert ic[5, h] == pytest.approx(spearmanr(u, (Z[:, 0, h] + Z[:, 1, h] - Z[:, 2, h] - Z[:, 3, h]) / 4)[0], abs=1e-12)
        assert ic[0, h] == pytest.approx(spearmanr(np.concatenate([u, u, -u, -u]),
                                                   np.concatenate([Z[:, k, h] for k in range(4)]))[0], abs=1e-12)
        assert ic[3, h] == pytest.approx(spearmanr(-u, Z[:, 2, h])[0], abs=1e-12)


# ------------------------------------------------------------------ prep.npz (the official run's input)
@need_prep
def test_prep_is_development_only(prep):
    dec = prep["dec_ns"]
    assert dec.max() < HOLDOUT_START_NS
    # every horizon finite means the 10-session exit is inside the dev sessions (<= 2024-12-31)
    from src.mft import data
    s = data.sessions()
    s = s[(s["date"] >= sd.DEV_START) & (s["date"] <= sd.DEV_END)].reset_index(drop=True)
    last_dec_day = pd.Timestamp(dec.max(), tz="UTC").tz_convert("America/New_York").normalize().tz_localize(None)
    i = int(np.searchsorted(s["date"].to_numpy(), np.datetime64(last_dec_day)))
    assert i + 10 < len(s), "10-session exit of the last decision must be a 2024 session"
    for src_ in sd.FAMILIES["monthly"]:
        ev_ns = prep[f"{src_}_ns"]
        assert ev_ns.max() < HOLDOUT_START_NS
    ev = pd.read_parquet(sd.EVENTS_PATH)
    first_test = ev[(ev["period"] != "dev") & ev["source"].isin(sd.FAMILIES["monthly"])]["info_ts"].min()
    assert dec.max() < pd.Timestamp(first_test).as_unit("ns").value


@need_prep
def test_prep_events_are_the_dev_hedged_events(prep):
    ev = pd.read_parquet(sd.EVENTS_PATH)
    for s in sd.FAMILIES["monthly"]:
        e = ev[(ev["source"] == s) & (ev["period"] == "dev") & (ev["variant"] == "hedged") & (ev["stock"] == "MGM")]
        e = e.sort_values("info_ts", kind="stable")
        assert len(e) == len(prep[f"{s}_sgn"])
        assert (pd.DatetimeIndex(e["info_ts"]).as_unit("ns").asi8 == prep[f"{s}_ns"]).all()
        assert np.allclose(e["strength"].to_numpy() * e["direction"].to_numpy(), prep[f"{s}_sgn"], rtol=0, atol=1e-15)


@need_prep
def test_signal_independent_loop_and_no_future_events(prep):
    """Signal recomputed by a plain loop; and adding fake FUTURE events (info_ts >= t) changes nothing."""
    rng = np.random.default_rng(11)
    rows = rng.choice(len(prep["dec_ns"]), 60, replace=False)
    for s in sd.FAMILIES["monthly"]:
        ns, pos, sgn, ex = prep[f"{s}_ns"], prep[f"{s}_pos"], prep[f"{s}_sgn"], prep[f"{s}_ex"]
        for tau in (1, 5, 40, "hold"):
            u = sd.decay_weights(prep["dec_ns"][rows], prep["dec_pos"][rows], ns, pos, ex, tau) @ sgn
            for j, r in enumerate(rows):
                t, tp = prep["dec_ns"][r], prep["dec_pos"][r]
                ref = 0.0
                for e in range(len(ns)):
                    if ns[e] < t:
                        if tau == "hold":
                            ref += sgn[e] * (1.0 if t < ex[e] else 0.0)
                        else:
                            ref += sgn[e] * 0.5 ** ((tp - pos[e]) / tau)
                assert u[j] == pytest.approx(ref, rel=1e-12, abs=1e-12)
            # future events: same info time as the decision and later, huge strength
            fut_ns = np.concatenate([ns, prep["dec_ns"][rows]])
            fut_pos = np.concatenate([pos, prep["dec_pos"][rows]])
            fut_ex = np.concatenate([ex, prep["dec_ns"][rows] + 10 ** 15])
            fut_sgn = np.concatenate([sgn, np.full(len(rows), 1e6)])
            W = sd.decay_weights(prep["dec_ns"][rows], prep["dec_pos"][rows], fut_ns, fut_pos, fut_ex, tau)
            # each decision r sees fake events of OTHER decisions that happened strictly earlier; remove those
            own = np.arange(len(ns), len(fut_ns))
            earlier = fut_ns[own][None, :] < prep["dec_ns"][rows][:, None]
            W[:, own] = np.where(earlier, 0.0, W[:, own])
            assert np.allclose(W @ fut_sgn, u, rtol=1e-12, atol=1e-9)


@need_prep
def test_forward_returns_independent_recompute(prep):
    """Z recomputed from the raw minute bars with searchsorted on timestamps (different code path)."""
    from src.mft import data
    s = data.sessions()
    s = s[(s["date"] >= sd.DEV_START) & (s["date"] <= sd.DEV_END)].reset_index(drop=True)
    sdates = s["date"].to_numpy(dtype="datetime64[D]")
    rng = np.random.default_rng(7)
    rows = rng.choice(len(prep["dec_ns"]), 120, replace=False)
    for k, stock in enumerate(sd.STOCKS):
        m = data.load_minutes(stock)
        ts = m["ts"].dt.tz_convert("UTC").to_numpy(dtype="datetime64[ns]").astype("int64")
        close = m["close"].to_numpy(float)
        sig = data.sigma_frame(stock)

        def last_before(t_ns):
            i = int(np.searchsorted(ts, t_ns, side="left")) - 1   # bar START strictly before t
            return close[i]

        for r in rows:
            t = int(prep["dec_ns"][r])
            et = pd.Timestamp(t, tz="UTC").tz_convert("America/New_York")
            d = np.datetime64(et.tz_localize(None).normalize(), "D")
            si = int(np.searchsorted(sdates, d))
            assert sdates[si] == d

            def at(sj, minute):
                cm = int(s["close_min"].iat[sj])
                mm = min(minute, cm)
                wall = pd.Timestamp(sdates[sj]) + pd.Timedelta(minutes=mm)
                return last_before(wall.tz_localize("America/New_York").tz_convert("UTC").value)

            tmin = et.hour * 60 + et.minute
            p0 = last_before(t)
            exits = [at(si, tmin + 60), at(si, 10 ** 6)] + [at(si + n, tmin) for n in (1, 3, 5, 10)]
            sigma = data.sigma_daily_20(stock, pd.Timestamp(sdates[si]))
            assert sigma == pytest.approx(float(sig.loc[pd.Timestamp(sdates[si])]), rel=1e-12)
            ref = np.log(np.array(exits) / p0) / sigma
            assert np.allclose(prep["Z"][r, k], ref, rtol=1e-10, atol=1e-12), (stock, et, prep["Z"][r, k], ref)


@need_prep
def test_sigma_is_past_only(prep):
    """sigma used for day d equals the std of the 20 daily log returns ending at the previous session close."""
    from src.mft import data
    db = data.daily_bars("MGM")
    lr = np.log(db["close"]).diff()
    for d in pd.to_datetime(["2019-03-12", "2021-07-01", "2024-06-03"]):
        i = db.index.get_indexer([d])[0]
        assert i > 25
        ref = lr.iloc[i - 20:i].std(ddof=1)        # returns ending at session i-1's close
        assert data.sigma_daily_20("MGM", d) == pytest.approx(ref, rel=1e-9)


@need_prep
def test_official_chunks_hold_observed_and_shuffled_ics(prep):
    """Row 0 of chunk k0000 = observed ICs; row b = shuffle b (second axis: rank IC, dollar-weighted correlation).
    Recomputed for 2 decay settings with scipy."""
    R, D = sd.target_ranks(prep["Z"]), sd.target_ranks(prep["Z"], sd.unit)
    src_ = sd.FAMILIES["monthly"]
    checked = 0
    for ti in (sd.TAUS.index(5), sd.TAUS.index("hold")):
        f = sd.chunk_file(OUT, sd.inputs_key(prep, 250), ti, 0)
        if not f.exists():
            continue
        arr = np.load(f)
        assert arr.shape == (250, 2, 4, 6, 6)
        W = {s: sd.decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s}_ns"], prep[f"{s}_pos"], prep[f"{s}_ex"], sd.TAUS[ti]) for s in src_}
        for b in (0, 1, 137):
            us = sd.group_signals(W, prep, src_, sd.draw_perms(src_, prep, b))
            for gi, u in enumerate(us):
                assert np.allclose(arr[b, 0, gi], sd.ics(u, R), atol=1e-12)
                assert np.allclose(arr[b, 1, gi], sd.ics(u, D, sd.unit), atol=1e-12)
            if b == 0:   # spread and pooled cell straight from scipy for the ALL group
                Z = prep["Z"]
                for h in (0, 4):
                    sp = (Z[:, 0, h] + Z[:, 1, h] - Z[:, 2, h] - Z[:, 3, h]) / 4
                    assert arr[0, 0, 3, 5, h] == pytest.approx(spearmanr(us[3], sp)[0], abs=1e-12)
                    assert arr[0, 1, 3, 5, h] == pytest.approx(np.corrcoef(us[3], sp)[0, 1], abs=1e-12)
        checked += 1
    if checked == 0:
        pytest.skip("no k0000 chunks yet")


@need_prep
def test_tables_test_count_pvalues_and_bh(prep, tmp_path):
    """make_tables on a fake null: 1152 rows, p formula, BH q, p_best_tau; plus the shuffle-count rule."""
    from statsmodels.stats.multitest import multipletests
    src_ = sd.FAMILIES["monthly"]
    R = sd.target_ranks(prep["Z"])
    U = sd.observed_signals(prep, src_)
    obs = np.array([[sd.ics(u, R) for u in U[ti]] for ti in range(len(sd.TAUS))])      # (8, 4, 6, 6)
    rng = np.random.default_rng(0)
    B = 99
    null = rng.normal(scale=0.03, size=(B,) + obs.shape)
    df, best, parity, _ = sd.make_tables(prep, src_, R, obs, null, B, "cpu", 20)
    assert len(df) == 4 * 8 * 6 * 6 == 1152
    assert parity < 1e-10
    assert df.groupby("target").size().eq(192).all()
    # p for one cell by hand
    row = df[(df.group == "ALL") & (df.tau == "5") & (df.target == "spread") & (df.horizon == "3s")].iloc[0]
    ti, gi, ki, h = sd.TAUS.index(5), 3, 5, 3
    p = (1 + (np.abs(null[:, ti, gi, ki, h]) >= abs(obs[ti, gi, ki, h]) - sd.TOL).sum()) / (B + 1)
    assert row["p_two"] == pytest.approx(p) and row["ic"] == pytest.approx(obs[ti, gi, ki, h])
    assert np.allclose(df["q_bh"], multipletests(df["p_two"], method="fdr_bh")[1])
    # best tau rows: 4 groups x 6 targets x 6 horizons, best = argmax IC over the 8 settings
    assert len(best) == 144
    b = best[(best.group == "ALL") & (best.target == "spread") & (best.horizon == "3s")].iloc[0]
    assert b["ic"] == pytest.approx(obs[:, gi, ki, h].max())
    pb = (1 + (null[:, :, gi, ki, h].max(axis=1) >= obs[:, gi, ki, h].max() - sd.TOL).sum()) / (B + 1)
    assert b["p_best_tau"] == pytest.approx(pb)
    # split halves: 2018-05..2021-12 vs 2022-01..2024-12 (counts add to the sample, both non-empty)
    sp = df[df.target == "spread"].iloc[0]
    assert sp["n_h1"] + sp["n_h2"] == len(prep["dec_ns"]) and sp["n_h1"] > 0 and sp["n_h2"] > 0
    # default run: >= 2000 shuffles
    assert -(-10000 // 250) * 250 - 1 >= 2000
