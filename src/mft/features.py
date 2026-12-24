"""
features.py -- intraday ML feature table for the v2 inventory + intraday study.   Owner: job ml_features.

WHAT IT BUILDS
  One row per (decision minute, stock) on the development sample 2018-05-01 .. 2024-12-31 (D20), decision
  minutes every 30 minutes from 10:00 to 15:30 ET (12 per normal session, fewer on the 18 early-close days:
  the last slot is 30 minutes before the close).  A second table has one row per decision minute for the
  hedged SPREAD (long MGM+WYNN, short RRR+BYD, equal weight inside each side).

  Columns (stock table; the spread table has the same names without the stock dummies):
    ts            decision minute, UTC          date, sidx   New York date and index in the dev session list
    stock, slot_min    slot_min = minutes after 09:30
    sig_<source>_t<tau>   decayed signal of source A / B_live / C20 / weekly at half-life 3, 6 or 20 sessions
                          = sum over events with info_ts < ts of strength*direction*0.5**(age_sessions/tau)
                          (hedged variant of the C3 events; age on the trading-session clock of
                          src.bot.inventory.session_position, so it equals inventory.decayed_signal)
    base_rule             sum over sources at their default half-life (A 6, B_live 6, C20 20, weekly 3)
                          = the baseline decayed-signal rule;  rule_t3 / rule_t6 / rule_t20 = same tau for all
    tod, dow              slot_min / 390, weekday 0..4
    ret_1h_z              return over the last 60 minutes (30 at 10:00) / (daily sigma * sqrt(window/390))
    vol_1h_rel            realised 1-minute vol of that window, annualised to a day, / daily sigma
    relvol_1h             log of ($ volume of that window) / (mean of the same window in the 5 previous sessions)
    dist_vwap_z           log(last price / running session VWAP) / daily sigma
    ret_day_z, gap_z, ret_5d_z   return since the open / overnight gap / past 5-session return, in sigma units
    log_hv, log_sigma     log of data.hour_usd_volume_5d and of data.sigma_daily_20 (both past-only)
    r1_closure, restricted, r3   regime flags (data/regime/) as knowable the evening BEFORE the session
    kill                  1 if src.mft.kill_switch.active(stock, ts)
    y1, y5                forward log return in bp, from the open of the decision minute to the open of the SAME
                          minute 1 / 5 sessions later (NaN if that session is after 2024-12-31: D20)
  Features use only bars with time strictly BEFORE the decision minute; volume and volatility come from
  src.mft.data (past sessions only).  The 2025-26 minute bars are never loaded into the table.

RUN
  python -m src.mft.features              build both tables -> sandbox/mft/ml/features_dev.parquet / features_spread.parquet
  python -m src.mft.features --selftest   look-ahead test (perturb bars after T), parity with inventory.decayed_signal,
                                          bounds, volume lookup
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.mft import data, kill_switch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "sandbox" / "mft" / "ml"
EVENTS_FILE = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
REGIME_FILE = ROOT / "data" / "regime" / "regime_daily.csv"
TABLE_FILE = OUT_DIR / "features_dev.parquet"
SPREAD_FILE = OUT_DIR / "features_spread.parquet"

STOCKS = tuple(data.STOCKS)                       # MGM, WYNN, RRR, BYD
SOURCES = ("A", "B_live", "C20", "weekly")
TAUS = (3, 6, 20)
DEFAULT_TAU = {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}
SPREAD_SIGN = {"MGM": 1.0, "WYNN": 1.0, "RRR": -1.0, "BYD": -1.0}   # hedged basket: long casinos, short RRR/BYD
HORIZONS = (1, 5)
DEV_END = pd.Timestamp("2024-12-31")              # D20: nothing after this date enters the table
N_MIN = 390                                       # minutes in a normal session
SLOTS = np.arange(30, 361, 30)                    # minutes after 09:30: 10:00 .. 15:30
ET = "America/New_York"

SIG_COLS = [f"sig_{s}_t{t}" for s in SOURCES for t in TAUS]
RULE_COLS = ["base_rule", "rule_t3", "rule_t6", "rule_t20"]
INTRADAY_COLS = ["ret_1h_z", "vol_1h_rel", "relvol_1h", "dist_vwap_z", "ret_day_z", "gap_z", "ret_5d_z"]
LIQ_COLS = ["log_hv", "log_sigma"]
TIME_COLS = ["tod", "dow"]
REGIME_COLS = ["r1_closure", "restricted", "r3"]
TARGET_COLS = ["y1", "y5"]


# ---------------------------------------------------------------------------------------------
# Sessions and dense minute grids
# ---------------------------------------------------------------------------------------------
def dev_sessions():
    """(day ordinals since 1970, close minute after 09:30, dates) of the sessions on or before 2024-12-31."""
    s = data.sessions()
    s = s[s["date"] <= DEV_END].reset_index(drop=True)
    day = s["date"].values.astype("datetime64[D]").astype("int64")
    close_m = s["close_min"].to_numpy("int64") - 570          # 390 normally, 210 on early-close days
    return day, close_m, pd.DatetimeIndex(s["date"])


def dense_grids(minutes, day_ord):
    """Minute bars -> arrays [n_sessions, 390] of open, close, volume (NaN / 0 where no bar traded)."""
    wall = minutes["ts"].dt.tz_localize(None)                 # New York wall-clock time
    d = wall.values.astype("datetime64[D]").astype("int64")
    mod = (wall.dt.hour.to_numpy() * 60 + wall.dt.minute.to_numpy()) - 570
    si = np.searchsorted(day_ord, d)
    si_c = np.minimum(si, len(day_ord) - 1)
    ok = (si < len(day_ord)) & (day_ord[si_c] == d) & (mod >= 0) & (mod < N_MIN)
    shape = (len(day_ord), N_MIN)
    o = np.full(shape, np.nan)
    c = np.full(shape, np.nan)
    v = np.zeros(shape)
    o[si_c[ok], mod[ok]] = minutes["open"].to_numpy("float64")[ok]
    c[si_c[ok], mod[ok]] = minutes["close"].to_numpy("float64")[ok]
    v[si_c[ok], mod[ok]] = minutes["volume"].to_numpy("float64")[ok]
    return o, c, v


def decision_index(day_ord, close_m):
    """(session row, slot column, valid) grids for the decision minutes; valid = at least 30 min before the close."""
    valid = SLOTS[None, :] <= (close_m[:, None] - 30)
    return valid


def decision_times(day_ord, slot_min):
    """New York wall-clock decision minutes as a UTC DatetimeIndex (one entry per given session/slot pair)."""
    wall = day_ord.astype("datetime64[D]").astype("datetime64[m]") + (570 + slot_min).astype("timedelta64[m]")
    return pd.DatetimeIndex(wall).tz_localize(ET).tz_convert("UTC")


# ---------------------------------------------------------------------------------------------
# Price features of one stock
# ---------------------------------------------------------------------------------------------
def price_features(stock, day_ord, close_m, minutes=None):
    """DataFrame for one stock, one row per valid (session, slot): intraday features and targets. Past bars only."""
    if minutes is None:
        minutes = data.load_minutes(stock)
        minutes = minutes[minutes["ts"].dt.tz_localize(None) < DEV_END + pd.Timedelta(days=1)]   # never 2025+
    S = len(day_ord)
    o, c, v = dense_grids(minutes, day_ord)
    lc = pd.Series(c.ravel()).ffill().to_numpy()              # last traded price, carried across nights
    lc_prev = np.concatenate([[np.nan], lc[:-1]])
    px = np.where(np.isfinite(o.ravel()), o.ravel(), lc_prev)  # price a trade placed at that minute gets
    lc2, px2 = lc.reshape(S, N_MIN), px.reshape(S, N_MIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(lc / lc_prev).reshape(S, N_MIN)
        r[:, 0] = np.log(lc2[:, 0] / px2[:, 0])               # first minute: open -> close only (no overnight gap)
    cs_r2 = np.zeros((S, N_MIN + 1))
    cs_r2[:, 1:] = np.cumsum(np.nan_to_num(r) ** 2, axis=1)
    usd = np.nan_to_num(c * v)
    cs_usd = np.zeros((S, N_MIN + 1))
    cs_usd[:, 1:] = np.cumsum(usd, axis=1)
    cs_vol = np.zeros((S, N_MIN + 1))
    cs_vol[:, 1:] = np.cumsum(v, axis=1)

    m = SLOTS                                                 # 12 slots
    ws = np.maximum(m - 60, 0)                                # start of the past-hour window
    wlen = (m - ws).astype(float)
    valid = decision_index(day_ord, close_m)
    sigma = data.sigma_at_days(stock, day_ord)[:, None]       # past-only daily vol
    sig_safe = np.where(sigma > 0, sigma, np.nan)

    lc_before = lc2[:, m - 1]                                 # last price strictly before the decision minute
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_1h = np.log(lc_before / px2[:, ws])
        rv = cs_r2[:, m] - cs_r2[:, ws]
        usd_win = cs_usd[:, m] - cs_usd[:, ws]
        usd_win = np.where(valid, usd_win, np.nan)
        base = pd.DataFrame(usd_win).rolling(5, min_periods=4).mean().shift(1).to_numpy()   # previous sessions only
        relvol = np.log((usd_win + 1.0) / (base + 1.0))
        vwap = cs_usd[:, m] / cs_vol[:, m]
        dist = np.where(cs_vol[:, m] > 0, np.log(lc_before / vwap), 0.0)
        open_px = px2[:, [0]]
        ret_day = np.log(lc_before / open_px)
        prev_close = np.vstack([np.full((1, 1), np.nan), lc2[:-1, [N_MIN - 1]]])
        gap = np.log(open_px / prev_close)
        c5 = lc2[:, N_MIN - 1]
        ret_5d = np.full(S, np.nan)
        ret_5d[6:] = np.log(c5[5:-1] / c5[:-6])               # close of session i-1 vs close of session i-6
        ret_5d = ret_5d[:, None] * np.ones((1, len(m)))

    feats = {
        "ret_1h_z": ret_1h / (sig_safe * np.sqrt(wlen / N_MIN)[None, :]),
        "vol_1h_rel": np.sqrt(rv * N_MIN / wlen[None, :]) / sig_safe,
        "relvol_1h": relvol,
        "dist_vwap_z": dist / sig_safe,
        "ret_day_z": ret_day / (sig_safe * np.sqrt(m / N_MIN)[None, :]),
        "gap_z": gap / sig_safe * np.ones((1, len(m))),
        "ret_5d_z": ret_5d / (sig_safe * np.sqrt(5.0)),
        "log_sigma": np.log(sig_safe) * np.ones((1, len(m))),
    }
    # liquidity: hour_usd_volume_5d of the clock hour of the decision minute (past sessions only)
    hv = data.hour_volume_frame(stock)
    dates = pd.DatetimeIndex(day_ord.astype("datetime64[D]"))
    hv = hv.reindex(dates).to_numpy()                         # [S, 7] clock hours 9..15
    hour = (570 + m) // 60
    feats["log_hv"] = np.log(hv[:, hour - 9])
    # targets: open of the same minute h sessions later (only if that session is inside the dev window)
    for h in HORIZONS:
        y = np.full((S, len(m)), np.nan)
        if S > h:
            with np.errstate(divide="ignore", invalid="ignore"):
                y[: S - h] = 1e4 * np.log(px2[h:, :][:, m] / px2[: S - h, :][:, m])
        feats[f"y{h}"] = y

    si, ki = np.nonzero(valid)
    out = pd.DataFrame({"sidx": si, "slot_min": m[ki]})
    for name, arr in feats.items():
        out[name] = arr[si, ki]
    out.insert(0, "stock", stock)
    out["ts"] = decision_times(day_ord[si], m[ki])
    return out


# ---------------------------------------------------------------------------------------------
# Decayed signals (vectorised twin of src.bot.inventory.decayed_signal)
# ---------------------------------------------------------------------------------------------
def load_events():
    """Hedged C3 events of the four contract sources."""
    ev = pd.read_parquet(EVENTS_FILE)
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(SOURCES)]
    return ev.reset_index(drop=True)


def signal_columns(stock, ts_utc, events):
    """{column: array} of the 12 source x tau decayed signals, plus the baseline rules, at the given UTC times."""
    from src.bot.inventory import session_position           # lazy: pulls in the NYSE calendar
    now_ns = ts_utc.values.astype("datetime64[ns]").astype("int64")
    now_pos = session_position(ts_utc)
    out = {c: np.zeros(len(ts_utc)) for c in SIG_COLS}
    sub = events[events["stock"] == stock]
    for source in SOURCES:
        e = sub[sub["source"] == source].sort_values("info_ts", kind="stable")
        if len(e) == 0:
            continue
        info = pd.DatetimeIndex(e["info_ts"])
        ev_ns = info.tz_convert("UTC").values.astype("datetime64[ns]").astype("int64")
        ev_pos = session_position(info)
        signed = e["strength"].to_numpy("float64") * e["direction"].to_numpy("float64")
        known = ev_ns[None, :] < now_ns[:, None]              # info_ts strictly before the decision minute
        age = now_pos[:, None] - ev_pos[None, :]
        for tau in TAUS:
            w = np.where(known, signed[None, :] * 0.5 ** (age / tau), 0.0)
            out[f"sig_{source}_t{tau}"] = w.sum(axis=1)
    out["base_rule"] = sum(out[f"sig_{s}_t{DEFAULT_TAU[s]}"] for s in SOURCES)
    for tau in TAUS:
        out[f"rule_t{tau}"] = sum(out[f"sig_{s}_t{tau}"] for s in SOURCES)
    return out


def regime_columns(dates):
    """Regime flags knowable the evening before each New York date (row dated d-1 of regime_daily.csv)."""
    reg = pd.read_csv(REGIME_FILE, parse_dates=["date"]).set_index("date")[REGIME_COLS]
    prev = pd.DatetimeIndex(dates) - pd.Timedelta(days=1)
    return reg.reindex(prev).fillna(0).astype(int).to_numpy()


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------
def stock_table(stock, day_ord, close_m, dates, events, minutes=None):
    """All features and targets of one stock (rows with NaN features kept; build_tables drops them)."""
    df = price_features(stock, day_ord, close_m, minutes)
    sig = signal_columns(stock, pd.DatetimeIndex(df["ts"]), events)
    for k, arr in sig.items():
        df[k] = arr
    df["date"] = dates[df["sidx"].to_numpy()]
    df["tod"] = df["slot_min"] / N_MIN
    df["dow"] = df["date"].dt.dayofweek.astype(float)
    reg = regime_columns(df["date"])
    for j, col in enumerate(REGIME_COLS):
        df[col] = reg[:, j]
    df["kill"] = kill_switch.active_mask(stock, pd.DatetimeIndex(df["ts"]).tz_convert(ET)).astype(int)
    return df


def spread_table(stock_dfs):
    """One row per decision minute: hedged spread features / targets from the four stock tables."""
    keys = ["sidx", "slot_min"]
    wide = {s: stock_dfs[s].set_index(keys) for s in STOCKS}
    idx = wide[STOCKS[0]].index
    for s in STOCKS[1:]:
        idx = idx.intersection(wide[s].index)
    wide = {s: w.loc[idx] for s, w in wide.items()}
    sgn = SPREAD_SIGN
    out = pd.DataFrame(index=idx)
    out["ts"] = wide[STOCKS[0]]["ts"]
    out["date"] = wide[STOCKS[0]]["date"]
    # signals: signed exposure of the hedged basket (equals strength * decay for a hedged event)
    for col in SIG_COLS + RULE_COLS:
        out[col] = sum(sgn[s] * wide[s][col] for s in STOCKS) / 4.0
    # directional price features: casino-pair average minus RRR/BYD average
    for col in ["ret_1h_z", "dist_vwap_z", "ret_day_z", "gap_z", "ret_5d_z"]:
        out[col] = (wide["MGM"][col] + wide["WYNN"][col]) / 2.0 - (wide["RRR"][col] + wide["BYD"][col]) / 2.0
    for col in ["vol_1h_rel", "relvol_1h", "log_hv", "log_sigma"]:
        out[col] = sum(wide[s][col] for s in STOCKS) / 4.0
    for col in TIME_COLS + REGIME_COLS:
        out[col] = wide[STOCKS[0]][col]
    out["kill"] = sum(wide[s]["kill"] for s in STOCKS).clip(upper=1)
    for col in TARGET_COLS:
        out[col] = (wide["MGM"][col] + wide["WYNN"][col]) / 2.0 - (wide["RRR"][col] + wide["BYD"][col]) / 2.0
    out = out.reset_index()
    out.insert(0, "stock", "SPREAD")
    return out


def model_feature_cols():
    """Columns the models see (before the stock dummies of the stock panel)."""
    return SIG_COLS + ["base_rule"] + INTRADAY_COLS + LIQ_COLS + TIME_COLS + REGIME_COLS + ["kill"]


def build_tables(verbose=True, save=True):
    """Build and save the stock table and the spread table. Returns (stock_df, spread_df)."""
    t0 = time.time()
    day_ord, close_m, dates = dev_sessions()
    events = load_events()
    dfs = {s: stock_table(s, day_ord, close_m, dates, events) for s in STOCKS}
    sp = spread_table(dfs)
    need = model_feature_cols()
    parts = []
    for s in STOCKS:
        parts.append(dfs[s])
    st = pd.concat(parts, ignore_index=True)
    n_all = len(st)
    st = st.dropna(subset=need).sort_values(["ts", "stock"]).reset_index(drop=True)
    n_sp = len(sp)
    sp = sp.dropna(subset=need).sort_values("ts").reset_index(drop=True)
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        st.to_parquet(TABLE_FILE)
        sp.to_parquet(SPREAD_FILE)
    if verbose:
        print(f"stock table {len(st)} rows ({n_all - len(st)} dropped for NaN features), "
              f"{st['date'].min().date()}..{st['date'].max().date()}, kill rows {int(st['kill'].sum())}")
        print(f"spread table {len(sp)} rows ({n_sp - len(sp)} dropped), {time.time() - t0:.1f}s")
    return st, sp


def load_tables():
    """Both tables, built from today's bars, events and kill windows. The saved files may be older, so they are not read. They are
    not replaced either: src.mft.ml_backtest compares them with today's data to notice that src.mft.ml has to run again."""
    return build_tables(save=False)


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------
def selftest():
    """Look-ahead, parity and bounds checks. Prints PASS/FAIL lines; returns the number of failures."""
    fails = 0

    def check(name, ok, extra=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + name + (" " + extra if extra else ""))

    day_ord, close_m, dates = dev_sessions()
    events = load_events()
    rng = np.random.default_rng(7)

    # 1. look-ahead: change every bar from T on; rows with ts <= T must not move
    stock = "RRR"
    base = stock_table(stock, day_ord, close_m, dates, events)
    mins = data.load_minutes(stock)
    mins = mins[mins["ts"].dt.tz_localize(None) < DEV_END + pd.Timedelta(days=1)].copy()
    for T in (pd.Timestamp("2021-03-16 12:00", tz=ET), pd.Timestamp("2023-09-12 10:30", tz=ET)):
        pert = mins.copy()
        pert["volume"] = pert["volume"].astype(float)
        late = pert["ts"] >= T
        for col in ("open", "high", "low", "close"):
            pert.loc[late, col] = pert.loc[late, col] * rng.uniform(0.7, 1.4, late.sum())
        pert.loc[late, "volume"] = pert.loc[late, "volume"] * rng.uniform(0.2, 5.0, late.sum())
        alt = stock_table(stock, day_ord, close_m, dates, events, minutes=pert)
        early = base["ts"] <= T.tz_convert("UTC")
        cols = [c for c in model_feature_cols() if c in base.columns]
        a, b = base.loc[early, cols].to_numpy(float), alt.loc[early, cols].to_numpy(float)
        same = np.allclose(a, b, equal_nan=True, rtol=0, atol=0)
        check(f"no look-ahead: {int(early.sum())} rows with ts <= {T} identical after perturbing later bars", same)
        later = ~early & (base["ts"] <= T.tz_convert("UTC") + pd.Timedelta(days=1))
        moved = not np.allclose(base.loc[later, "y1"].to_numpy(float), alt.loc[later, "y1"].to_numpy(float),
                                equal_nan=True)
        check("perturbation is visible in later targets (test has power)", moved)

    # 2. signal parity with the contract function src.bot.inventory.decayed_signal
    from src.bot import inventory
    prep = inventory.prepare_events(events, "hedged")
    worst = 0.0
    for s in STOCKS:
        df = stock_table(s, day_ord, close_m, dates, events)
        pick = rng.choice(len(df), 25, replace=False)
        for i in pick:
            ts = df["ts"].iloc[i]
            ref = inventory.decayed_signal(prep, ts, {"tau_sessions": DEFAULT_TAU})
            for src_name in SOURCES:
                want = ref.get((src_name, s), 0.0)
                got = df[f"sig_{src_name}_t{DEFAULT_TAU[src_name]}"].iloc[i]
                worst = max(worst, abs(want - got))
    check("decayed signals equal inventory.decayed_signal (100 random rows x 4 sources)", worst < 1e-9, f"max diff {worst:.2e}")

    # 3. liquidity lookup equals the scalar contract function
    df = load_tables()[0]
    worst = 0.0
    for i in rng.choice(len(df), 60, replace=False):
        r = df.iloc[i]
        want = np.log(data.hour_usd_volume_5d(r["stock"], r["ts"]))
        worst = max(worst, abs(want - r["log_hv"]))
    check("log_hv equals log(data.hour_usd_volume_5d) (60 random rows)", worst < 1e-9, f"max diff {worst:.2e}")

    # 4. bounds and shape
    check("no decision minute after 2024-12-31", df["ts"].max() < pd.Timestamp("2025-01-01", tz=ET).tz_convert("UTC"))
    h5 = df[df["y5"].notna()]
    check("5-session targets exist only for decisions at least 5 sessions before the end of the dev window",
          h5["sidx"].max() <= len(day_ord) - 1 - 5)
    check("decision minutes are on the 30-minute grid 10:00-15:30",
          set(df["slot_min"].unique()) <= set(SLOTS.tolist()))
    check("signal columns have no NaN", not df[SIG_COLS + RULE_COLS].isna().any().any())
    print(f"{fails} failure(s)")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 1 if selftest() else 0
    build_tables()
    return 0


if __name__ == "__main__":
    sys.exit(main())
