"""
Independent verifier tests (round 1) for job ml_features: src/mft/features.py and src/mft/ml.py.

Focus: (1) every feature uses only bars strictly before the decision minute (brute-force recomputation from the
           minute bars, plus a perturbation test on a stock the builder's selftest does not use);
       (2) decayed signals equal contract C1 inventory.decayed_signal, including events just before the minute;
       (3) the walk-forward purge / embargo: refitting a fold here, with an independently written purge, gives the
           saved out-of-fold predictions; a leaky refit does not (the test has power);
       (4) out-of-fold only: oof rows are test-block rows, fold ids match the block dates, no 2025+ rows;
       (5) PBO / DSR / IC / permutation p are recomputed here from oof_predictions.parquet and match trial_results.csv;
       (6) the builder's headline claims (IC ranges, DSR <= 0.30, PBO values, trial count 120) match the files.
Reference numbers are recomputed with code written here; builder helpers are called only where the contract says
they define the quantity (inventory.decayed_signal, data.sigma_daily_20, data.hour_usd_volume_5d).

Run:  python -m pytest tests/test_mft_ml_features.py -q
"""
import src  # noqa: F401  (always first: memory cap)

import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

from src.config import ROOT
from src.mft import data

ML_DIR = ROOT / "sandbox" / "mft" / "ml"
ET = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SOURCES = ("A", "B_live", "C20", "weekly")
DEFAULT_TAU = {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}
DEV_END = pd.Timestamp("2024-12-31")
FOLD_STARTS = pd.to_datetime(["2019-07-01", "2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01", "2022-01-01",
                              "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01"])
FEATS = ([f"sig_{s}_t{t}" for s in SOURCES for t in (3, 6, 20)] + ["base_rule"]
         + ["ret_1h_z", "vol_1h_rel", "relvol_1h", "dist_vwap_z", "ret_day_z", "gap_z", "ret_5d_z"]
         + ["log_hv", "log_sigma", "tod", "dow", "r1_closure", "restricted", "r3", "kill"])


# ---------------------------------------------------------------------------------------------
# Shared data (module scope: read once)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def st():
    return pd.read_parquet(ML_DIR / "features_dev.parquet")


@pytest.fixture(scope="module")
def sp():
    return pd.read_parquet(ML_DIR / "features_spread.parquet")


@pytest.fixture(scope="module")
def oof():
    return pd.read_parquet(ML_DIR / "oof_predictions.parquet")


@pytest.fixture(scope="module")
def trials():
    return pd.read_csv(ML_DIR / "trial_results.csv")


@pytest.fixture(scope="module")
def dev_dates():
    s = data.sessions()
    return pd.DatetimeIndex(s.loc[s["date"] <= DEV_END, "date"]).normalize()


# ---------------------------------------------------------------------------------------------
# 1. Brute-force feature recomputation from the minute bars (past bars only)
# ---------------------------------------------------------------------------------------------
class Bars:
    """Minute bars of one stock with simple 'what was known before time t' lookups."""

    def __init__(self, stock):
        m = data.load_minutes(stock)
        m = m[m["ts"].dt.tz_localize(None) < DEV_END + pd.Timedelta(days=1)]
        self.ts = m["ts"].dt.tz_localize(None).to_numpy("datetime64[m]")     # NY wall clock
        self.o = m["open"].to_numpy(float)
        self.c = m["close"].to_numpy(float)
        self.v = m["volume"].to_numpy(float)

    def last_close_before(self, t):
        """Close of the last bar that started strictly before wall time t."""
        i = np.searchsorted(self.ts, np.datetime64(t, "m"), side="left")
        return self.c[i - 1] if i > 0 else np.nan

    def price_at(self, t):
        """Open of the bar at minute t, else the last close before t (what a trade placed at t gets)."""
        t = np.datetime64(t, "m")
        i = np.searchsorted(self.ts, t, side="left")
        if i < len(self.ts) and self.ts[i] == t:
            return self.o[i]
        return self.c[i - 1] if i > 0 else np.nan

    def window(self, a, b):
        """Index range of bars with a <= ts < b."""
        return (np.searchsorted(self.ts, np.datetime64(a, "m"), side="left"),
                np.searchsorted(self.ts, np.datetime64(b, "m"), side="left"))


def brute_row(bars, row, dates, close_min):
    """Recompute the intraday features and targets of one table row using only explicit bar lookups."""
    ts = row["ts"].tz_convert(ET).tz_localize(None)
    day = ts.normalize()
    i = dates.get_loc(day)
    m = int(row["slot_min"])
    open_t = day + pd.Timedelta(minutes=570)
    ws_t = open_t + pd.Timedelta(minutes=max(m - 60, 0))
    wlen = m - max(m - 60, 0)
    sigma = data.sigma_daily_20(row["stock"], day)
    lc = bars.last_close_before(ts)
    out = {}
    out["ret_1h_z"] = math.log(lc / bars.price_at(ws_t)) / (sigma * math.sqrt(wlen / 390))
    # realised vol of the window: squared 1-minute changes of the carried last close (first minute: open->close)
    rv = 0.0
    for k in range(max(m - 60, 0), m):
        t_k = open_t + pd.Timedelta(minutes=k)
        now = bars.last_close_before(t_k + pd.Timedelta(minutes=1))
        prev = bars.price_at(t_k) if k == 0 else bars.last_close_before(t_k)
        rv += math.log(now / prev) ** 2
    out["vol_1h_rel"] = math.sqrt(rv * 390 / wlen) / sigma
    a, b = bars.window(open_t, ts)
    vwap = (bars.c[a:b] * bars.v[a:b]).sum() / bars.v[a:b].sum()
    out["dist_vwap_z"] = math.log(lc / vwap) / sigma
    open_px = bars.price_at(open_t)
    out["ret_day_z"] = math.log(lc / open_px) / (sigma * math.sqrt(m / 390))
    out["gap_z"] = math.log(open_px / bars.last_close_before(open_t)) / sigma
    c_prev = bars.last_close_before(dates[i - 1] + pd.Timedelta(days=1))      # close of session i-1
    c_prev6 = bars.last_close_before(dates[i - 6] + pd.Timedelta(days=1))     # close of session i-6
    out["ret_5d_z"] = math.log(c_prev / c_prev6) / (sigma * math.sqrt(5.0))
    # relative $ volume of the window vs the same window of the 5 previous sessions (>= 4 usable)

    def usd_win(j):
        d = dates[j]
        if m > close_min[j] - 30:            # slot not a decision minute that day (early close)
            return np.nan
        a2, b2 = bars.window(d + pd.Timedelta(minutes=570 + max(m - 60, 0)), d + pd.Timedelta(minutes=570 + m))
        return float((bars.c[a2:b2] * bars.v[a2:b2]).sum())

    past = [usd_win(j) for j in range(i - 5, i) if j >= 0]
    past = [x for x in past if np.isfinite(x)]
    base = np.mean(past) if len(past) >= 4 else np.nan
    out["relvol_1h"] = math.log((usd_win(i) + 1.0) / (base + 1.0))
    out["log_sigma"] = math.log(sigma)
    out["log_hv"] = math.log(data.hour_usd_volume_5d(row["stock"], row["ts"]))
    for h in (1, 5):
        if i + h < len(dates):
            fut = dates[i + h] + pd.Timedelta(minutes=570 + m)
            out[f"y{h}"] = 1e4 * math.log(bars.price_at(fut) / bars.price_at(ts))
        else:
            out[f"y{h}"] = np.nan
    return out


@pytest.mark.parametrize("stock", STOCKS)
def test_features_equal_brute_force_from_past_bars(st, dev_dates, stock):
    """Intraday features, liquidity, sigma and targets equal an explicit recomputation that only reads bars that
    started before the decision minute (targets: bars at the decision minute and h sessions later)."""
    s = data.sessions()
    s = s[s["date"] <= DEV_END]
    close_min = (s["close_min"].to_numpy() - 570)
    bars = Bars(stock)
    sub = st[st["stock"] == stock]
    rng = np.random.default_rng({"MGM": 1, "WYNN": 2, "RRR": 3, "BYD": 4}[stock])
    pick = list(rng.choice(len(sub), 40, replace=False))
    pick += [int(np.argmax(sub["slot_min"].to_numpy() == 30)), len(sub) - 1]   # a 10:00 row and the last row
    bad = []
    for k in pick:
        row = sub.iloc[k]
        want = brute_row(bars, row, dev_dates, close_min)
        for col, w in want.items():
            g = float(row[col])
            if not (np.isnan(w) and np.isnan(g)) and not np.isclose(g, w, rtol=1e-7, atol=1e-9):
                bad.append((str(row["ts"]), col, g, w))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:5]}"


def test_perturbing_later_bars_leaves_earlier_rows_unchanged():
    """Perturbation test on MGM (builder's selftest used RRR): scale every bar from T on; no feature of a row with
    ts <= T may change, and the targets of later rows must change (power)."""
    from src.mft import features as F
    day_ord, close_m, dates = F.dev_sessions()
    events = F.load_events()
    mins = data.load_minutes("MGM")
    mins = mins[mins["ts"].dt.tz_localize(None) < DEV_END + pd.Timedelta(days=1)].copy()
    T = pd.Timestamp("2022-05-10 13:00", tz=ET)
    base = F.stock_table("MGM", day_ord, close_m, dates, events, minutes=mins)
    pert = mins.copy()
    pert["volume"] = pert["volume"].astype(float)
    late = pert["ts"] >= T
    rng = np.random.default_rng(99)
    for col in ("open", "high", "low", "close"):
        pert.loc[late, col] = pert.loc[late, col] * rng.uniform(0.6, 1.6, late.sum())
    pert.loc[late, "volume"] = pert.loc[late, "volume"] * rng.uniform(0.1, 9.0, late.sum())
    alt = F.stock_table("MGM", day_ord, close_m, dates, events, minutes=pert)
    early = (base["ts"] <= T.tz_convert("UTC")).to_numpy()
    feat_cols = [c for c in FEATS if c in base.columns]
    a = base.loc[early, feat_cols].to_numpy(float)
    b = alt.loc[early, feat_cols].to_numpy(float)
    assert np.array_equal(a, b, equal_nan=True), "a feature of a row at or before T moved when bars after T changed"
    same_day_after = (~early) & (base["date"] == T.tz_localize(None).normalize()).to_numpy()
    assert same_day_after.any()
    assert not np.allclose(base.loc[same_day_after, "ret_day_z"], alt.loc[same_day_after, "ret_day_z"])


# ---------------------------------------------------------------------------------------------
# 2. Decayed signals, regime flags, spread construction
# ---------------------------------------------------------------------------------------------
def test_signals_equal_inventory_decayed_signal_at_event_boundaries(st):
    """Rows whose decision minute is within 30 min AFTER an event's info_ts (the event must count) and rows where
    an event lands exactly at or just after the decision minute (must not count) equal C1 decayed_signal."""
    from src.bot import inventory
    ev = pd.read_parquet(ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet")
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(SOURCES)].reset_index(drop=True)
    info = pd.DatetimeIndex(ev["info_ts"]).tz_convert("UTC")
    ts = pd.DatetimeIndex(st["ts"]).tz_convert("UTC")
    tsn = ts.as_unit("ns").asi8
    infon = info.as_unit("ns").asi8
    idx = set()
    for x in np.unique(infon):
        j = np.searchsorted(tsn, x, side="left")          # first row with ts >= info_ts
        for k in (j - 1, j, j + 1):
            if 0 <= k < len(st) and abs(tsn[k] - x) <= 30 * 60 * 10**9:
                idx.add(k)
    idx = sorted(idx)
    assert len(idx) > 50
    rng = np.random.default_rng(5)
    idx = list(rng.choice(idx, min(300, len(idx)), replace=False))
    worst = 0.0
    for k in idx:
        row = st.iloc[k]
        ref = inventory.decayed_signal(ev, row["ts"], {"tau_sessions": DEFAULT_TAU})
        for s in SOURCES:
            want = ref.get((s, row["stock"]), 0.0)
            worst = max(worst, abs(want - row[f"sig_{s}_t{DEFAULT_TAU[s]}"]))
    assert worst < 1e-9, worst
    # an event exactly at the decision minute is not yet known: check by hand on a constructed case
    rows = st[st["stock"] == "MGM"].iloc[[5000]]
    t = rows["ts"].iloc[0]
    fake = pd.DataFrame({"source": ["A", "A"], "stock": ["MGM", "MGM"], "info_ts": [t, t - pd.Timedelta(minutes=1)],
                         "direction": [1, 1], "strength": [1.0, 2.0], "variant": ["hedged", "hedged"]})
    from src.mft import features as F
    got = F.signal_columns("MGM", pd.DatetimeIndex([t]), fake)
    ref = inventory.decayed_signal(fake, t, {"tau_sessions": DEFAULT_TAU})
    assert abs(got["sig_A_t6"][0] - ref[("A", "MGM")]) < 1e-12
    assert 1.99 < got["sig_A_t6"][0] <= 2.0                  # only the event one minute earlier counts


def test_rule_columns_are_sums_of_source_columns(st):
    base = sum(st[f"sig_{s}_t{DEFAULT_TAU[s]}"] for s in SOURCES)
    assert np.allclose(st["base_rule"], base, rtol=0, atol=1e-12)
    for tau in (3, 6, 20):
        assert np.allclose(st[f"rule_t{tau}"], sum(st[f"sig_{s}_t{tau}"] for s in SOURCES), rtol=0, atol=1e-12)


def test_regime_flags_come_from_the_previous_calendar_day(st):
    reg = pd.read_csv(ROOT / "data" / "regime" / "regime_daily.csv", parse_dates=["date"]).set_index("date")
    prev = pd.DatetimeIndex(st["date"]) - pd.Timedelta(days=1)
    want = reg.reindex(prev)[["r1_closure", "restricted", "r3"]].fillna(0).astype(int).to_numpy()
    assert reg.index.is_unique and (reg.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert np.array_equal(st[["r1_closure", "restricted", "r3"]].to_numpy(), want)
    assert st["r3"].sum() > 0                                  # COVID period flagged at all


def test_kill_flag_equals_kill_switch(st):
    from src.mft import kill_switch
    rng = np.random.default_rng(8)
    rows = st.iloc[rng.choice(len(st), 200, replace=False)]
    for _, r in rows.iterrows():
        assert int(kill_switch.active(r["stock"], r["ts"].tz_convert(ET))) == int(r["kill"]), r["ts"]
    killed = st[st["kill"] == 1].iloc[::97]
    assert len(killed) > 10
    for _, r in killed.iterrows():
        assert kill_switch.active(r["stock"], r["ts"].tz_convert(ET))


def test_spread_rows_are_the_hedged_combination_of_stock_rows(st, sp):
    w = st.pivot_table(index="ts", columns="stock", values=["y1", "y5", "base_rule", "ret_1h_z"], aggfunc="first")
    s = sp.set_index("ts")
    common = s.index.intersection(w.index)
    assert len(common) > 0.95 * len(s)
    w, s = w.loc[common], s.loc[common]
    for col in ("y1", "y5", "ret_1h_z"):
        want = (w[(col, "MGM")] + w[(col, "WYNN")]) / 2 - (w[(col, "RRR")] + w[(col, "BYD")]) / 2
        ok = want.notna()
        assert np.allclose(s.loc[ok, col], want[ok], rtol=1e-12, atol=1e-9), col
    want = (w[("base_rule", "MGM")] + w[("base_rule", "WYNN")] - w[("base_rule", "RRR")] - w[("base_rule", "BYD")]) / 4
    assert np.allclose(s["base_rule"], want, atol=1e-12)


def test_table_bounds(st, sp, dev_dates):
    for df in (st, sp):
        assert df["ts"].max() < pd.Timestamp("2025-01-01", tz=ET)
        assert set(df["slot_min"].unique()) <= set(range(30, 361, 30))
        assert not df[FEATS].isna().any().any()
    # y5 exists only when session + 5 is still a dev session
    last_ok = dev_dates[-6]
    assert st.loc[st["y5"].notna(), "date"].max() == last_ok
    assert st.loc[st["date"] > last_ok, "y5"].isna().all()
    assert len(st) == 79704 and len(sp) == 19926                # numbers in the builder's report


# ---------------------------------------------------------------------------------------------
# 3. Walk-forward purge and out-of-fold predictions
# ---------------------------------------------------------------------------------------------
def my_purged_train(df, t0, H, embargo=1):
    """Rows whose target window [sidx, sidx+H] ends at least `embargo` full sessions before session t0."""
    end = df["sidx"] + H
    return df[(end < t0 - embargo) & df[f"y{H}"].notna()]


def my_fit(kind, param, train, test, feats, ycol, stock_panel):
    """Independent re-implementation of the documented fitting recipe."""
    y = train[ycol].to_numpy(float)
    if stock_panel:
        y = y - train.groupby("stock")[ycol].transform("mean").to_numpy()
    xtr, xte = train[feats].to_numpy(float), test[feats].to_numpy(float)
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd == 0] = 1.0
    xtr, xte = np.clip((xtr - mu) / sd, -5, 5), np.clip((xte - mu) / sd, -5, 5)
    if kind == "ridge":
        lo, hi = np.quantile(y, [0.01, 0.99])
        m = Ridge(alpha=param).fit(xtr, np.clip(y, lo, hi))
        return m.predict(xte) - m.predict(xtr).mean()
    m = LogisticRegression(C=param, max_iter=300).fit(xtr, y > 0)
    return m.decision_function(xte) - m.decision_function(xtr).mean()


def fold_bounds(df, k):
    a = FOLD_STARTS[k]
    b = FOLD_STARTS[k + 1] if k + 1 < len(FOLD_STARTS) else DEV_END + pd.Timedelta(days=1)
    sel = df[(df["date"] >= a) & (df["date"] < b)]
    return int(sel["sidx"].min()), int(sel["sidx"].max())


@pytest.mark.parametrize("panel,k,H,kind,param,cfg", [
    ("stock", 3, 5, "ridge", 1e4, "ridge_a1e4"),
    ("stock", 0, 1, "ridge", 1e2, "ridge_a1e2"),
    ("spread", 6, 5, "ridge", 1e2, "ridge_a1e2"),
    ("spread", 9, 5, "logit", 1e-2, "logit_c1e-2"),
])
def test_oof_predictions_equal_independent_purged_refit(st, sp, oof, panel, k, H, kind, param, cfg):
    """Refit one fold here with an independently written purge; the saved OOF predictions must match, and a leaky
    fit (training targets reaching into the embargo / test block) must NOT match (the check has power)."""
    df = st.copy() if panel == "stock" else sp.copy()
    feats = list(FEATS)
    if panel == "stock":
        for s in STOCKS:
            df[f"stk_{s}"] = (df["stock"] == s).astype(float)
        feats += [f"stk_{s}" for s in STOCKS]
    t0, t1 = fold_bounds(df, k)
    test = df[(df["sidx"] >= t0) & (df["sidx"] <= t1)]
    train = my_purged_train(df, t0, H)
    assert (train["sidx"] + H).max() <= t0 - 2
    pred = my_fit(kind, param, train, test, feats, f"y{H}", panel == "stock")
    o = oof[oof["stock"] != "SPREAD"] if panel == "stock" else oof[oof["stock"] == "SPREAD"]
    o = o.set_index(["ts", "stock"])
    saved = o.loc[pd.MultiIndex.from_arrays([test["ts"], test["stock"]]), f"pred_{cfg}_h{H}"].to_numpy(float)
    assert (o.loc[pd.MultiIndex.from_arrays([test["ts"], test["stock"]]), "fold"] == k).all()
    scale = np.std(pred)
    assert np.max(np.abs(saved - pred)) < 1e-4 * scale + 1e-5, np.max(np.abs(saved - pred)) / scale
    leaky = df[(df["sidx"] < t0) & df[f"y{H}"].notna()]          # no purge, no embargo
    pred_leak = my_fit(kind, param, leaky, test, feats, f"y{H}", panel == "stock")
    assert np.max(np.abs(saved - pred_leak)) > 1e-3 * scale


def test_oof_rows_are_test_block_rows_only(st, sp, oof):
    assert oof["date"].min() == FOLD_STARTS[0] or oof["date"].min() >= FOLD_STARTS[0]
    assert oof["date"].max() <= DEV_END
    assert (oof["fold"] >= 0).all()
    want = np.searchsorted(FOLD_STARTS.values, oof["date"].values.astype("datetime64[ns]"), side="right") - 1
    assert np.array_equal(oof["fold"].to_numpy(), want)
    assert len(oof) == 82800 and (oof["stock"] != "SPREAD").sum() == 66240
    # base predictions are the rule columns, no fitting
    m = oof[oof["stock"] != "SPREAD"].merge(st[["ts", "stock", "base_rule", "rule_t3", "y5"]], on=["ts", "stock"])
    assert len(m) == 66240
    assert np.allclose(m["pred_base_default_h1"], m["base_rule"].astype("float32"), rtol=0, atol=0)
    assert np.allclose(m["pred_base_t3_h5"], m["rule_t3"].astype("float32"), rtol=0, atol=0)
    assert np.array_equal(m["y5_x"].to_numpy(), m["y5_y"].to_numpy(), equal_nan=True)


def test_ml_train_mask_boundary():
    """ml.train_mask keeps a row iff its target window ends >= 1 full session before the test block."""
    from src.mft import ml
    t0 = 500
    sidx = np.arange(480, 520)
    y = np.ones(len(sidx))
    for H in (1, 5):
        keep = ml.train_mask(sidx, y, t0, H)
        assert keep[sidx == t0 - 2 - H].all() and not keep[sidx == t0 - 1 - H].any()
        assert not keep[sidx >= t0].any()


# ---------------------------------------------------------------------------------------------
# 4. IC, permutation p, Sharpe, DSR, PBO recomputed from the OOF file
# ---------------------------------------------------------------------------------------------
CFGS = ["base_default", "base_t3", "base_t6", "base_t20", "ridge_a1e2", "ridge_a1e3", "ridge_a1e4", "ridge_a1e5",
        "logit_c1e-4", "logit_c1e-3", "logit_c1e-2", "gb_d2_i100", "gb_d2_i300", "gb_d3_i100", "gb_d3_i300"]


def family(oof, panel, H):
    o = oof[oof["stock"] == "SPREAD"] if panel == "spread" else oof[oof["stock"] != "SPREAD"]
    o = o[(o["kill"] == 0) & o[f"y{H}"].notna()].sort_values(["ts", "stock"])
    return o


def period_returns(o, cfg, H):
    """Per-session mean of sign(pred)*y, every H-th session (non-overlapping)."""
    g = (np.sign(o[f"pred_{cfg}_h{H}"].astype(float)) * o[f"y{H}"]).groupby(o["sidx"]).mean()
    return g.loc[np.sort(o["sidx"].unique())[::H]].to_numpy()


@pytest.mark.parametrize("panel,H", [("stock", 1), ("stock", 5), ("spread", 1), ("spread", 5)])
def test_ic_sharpe_dsr_pbo_recomputed(oof, trials, panel, H):
    o = family(oof, panel, H)
    tr = trials[(trials["panel"] == panel) & (trials["H"] == H)].set_index("config")
    assert list(tr.index) == CFGS
    y = o[f"y{H}"].to_numpy(float)
    srs, mats = [], []
    for c in CFGS:
        p = o[f"pred_{c}_h{H}"].to_numpy(float)
        ic = stats.spearmanr(p, y)[0]
        assert abs(ic - tr.loc[c, "ic"]) < 2e-3, (c, ic, tr.loc[c, "ic"])
        r = period_returns(o, c, H)
        mats.append(r)
        sr = r.mean() / r.std(ddof=1)
        srs.append(sr)
        assert abs(sr - tr.loc[c, "sr_period"]) < 2e-3, (c, sr, tr.loc[c, "sr_period"])
        assert len(r) == tr.loc[c, "n_periods"]
    # DSR: Bailey & Lopez de Prado (2014), benchmark = expected max Sharpe of N = 120 trials. Neighbouring periods overlap, so a
    # series counts n / (1 + 2 x lag-1 correlation) periods; the variance of the trial Sharpes counts at most 1 / (periods - 1)
    assert "n_eff" in tr.columns, "trial_results.csv is from before December 2026: run python -m src.mft.ml again"
    n_eff = [len(r) / (1 + 2 * max(np.corrcoef(r[:-1], r[1:])[0, 1], 0.0)) for r in mats]
    N = 120
    g = 0.5772156649015329
    var = min(np.var(srs, ddof=1), 1 / (min(n_eff) - 1))
    sr0 = math.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e)))
    assert abs(sr0 - tr["sr0_benchmark"].iloc[0]) < 1e-3
    for c, r, sr, ne in zip(CFGS, mats, srs, n_eff):
        sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
        z = (sr - sr0) * math.sqrt(ne - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr * sr)
        assert abs(stats.norm.cdf(z) - tr.loc[c, "dsr"]) < 5e-3, c
    # PBO: own vectorised CSCV, S = 16 contiguous blocks after dropping the first T mod 16 periods
    M = np.column_stack(mats)
    M = M[len(M) % 16:]
    B = M.reshape(16, -1, M.shape[1])
    n_b = B.shape[1]
    s1, s2 = B.sum(1), (B ** 2).sum(1)
    lam = []
    for combo in combinations(range(16), 8):
        isb = np.zeros(16, bool)
        isb[list(combo)] = True
        out = []
        for sel in (isb, ~isb):
            n = 8 * n_b
            mu = s1[sel].sum(0) / n
            var = (s2[sel].sum(0) - n * mu * mu) / (n - 1)
            out.append(mu / np.sqrt(var))
        best = int(np.argmax(out[0]))
        omega = (1 + (out[1] < out[1][best]).sum()) / (M.shape[1] + 1)
        lam.append(math.log(omega / (1 - omega)))
    pbo = float(np.mean(np.array(lam) <= 0))
    assert abs(pbo - tr["pbo_family"].iloc[0]) < 0.02, (pbo, tr["pbo_family"].iloc[0])


@pytest.mark.parametrize("panel,H,cfg", [("stock", 5, "base_t3"), ("spread", 5, "ridge_a1e2"),
                                         ("stock", 1, "base_default")])
def test_permutation_p_independent(oof, trials, panel, H, cfg):
    """Own circular session-shift null (shift 20..n-20 sessions, grid session x (slot, stock)); 600 reps."""
    o = family(oof, panel, H)
    sess = np.sort(o["sidx"].unique())
    rs = np.searchsorted(sess, o["sidx"].to_numpy())
    cell = (o["slot_min"].to_numpy() // 30 - 1) * 5 + o["stock"].map(
        {"MGM": 0, "WYNN": 1, "RRR": 2, "BYD": 3, "SPREAD": 4}).to_numpy()
    P = np.full((len(sess), 60), np.nan)
    Y = np.full((len(sess), 60), np.nan)
    P[rs, cell] = stats.rankdata(o[f"pred_{cfg}_h{H}"].to_numpy(float))
    Y[rs, cell] = stats.rankdata(o[f"y{H}"].to_numpy(float))

    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        x, z = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        return (x * z).sum() / math.sqrt((x * x).sum() * (z * z).sum())

    obs = corr(P, Y)
    rng = np.random.default_rng(2024)
    null = np.array([corr(np.roll(P, int(s), axis=0), Y) for s in rng.integers(20, len(sess) - 20, 600)])
    p = (1 + (null >= obs).sum()) / 601
    rep = trials[(trials["panel"] == panel) & (trials["H"] == H) & (trials["config"] == cfg)]["p_perm"].iloc[0]
    assert abs(p - rep) < 0.06, (p, rep)


# ---------------------------------------------------------------------------------------------
# 5. Headline claims of the builder's report
# ---------------------------------------------------------------------------------------------
def test_report_claims_match_trial_results(trials):
    t = trials.set_index(["panel", "H", "config"])
    assert (trials["n_trials_deflation"] == 120).all()
    assert len(pd.read_csv(ML_DIR / "trial_results_run1.csv")) == 60
    fitted = trials[(trials["model"] != "base")]
    s1 = fitted[(fitted["panel"] == "stock") & (fitted["H"] == 1)]
    assert s1["ic"].min() > -0.032 and s1["ic"].max() < 0.006
    assert s1["sr_annual_gross"].max() < 0
    assert trials["dsr"].max() <= 0.30
    pbo = trials.groupby(["panel", "H"])["pbo_family"].first().round(2).to_dict()
    assert pbo == {("spread", 1): 0.79, ("spread", 5): 0.28, ("stock", 1): 0.43, ("stock", 5): 0.17}
    assert abs(t.loc[("stock", 5, "base_t3"), "ic"] - 0.037) < 5e-4
    assert abs(t.loc[("stock", 5, "base_t3"), "dsr"] - 0.023) < 5e-4
    assert abs(t.loc[("spread", 5, "ridge_a1e2"), "ic"] - 0.091) < 5e-4
    assert abs(t.loc[("spread", 5, "logit_c1e-2"), "p_perm"] - 0.035) < 1e-3
