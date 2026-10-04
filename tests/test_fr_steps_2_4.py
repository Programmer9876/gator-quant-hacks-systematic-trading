"""Independent verifier checks for the Steps 2-4 run (src/step4_final.py outputs).

Recomputes trades BY HAND from the raw price files (not through src.lib.engine / PriceStore):
  - free headline: Yahoo cache data/public_prices/<SYM>.csv, fill = next-session OPEN, marks with Yahoo's own
    adj_close (independent of our adjusted-close rebuild), exit at d1 close (or d1 open for a D48 forced exit);
  - Databento realism: first RTH 1-minute bar at/after the information time (data/raw/databento/ohlcv-1m),
    marks with data/ohlcv_daily.csv.
Costs: 1 bp fee + measured half-spread (3 bp default) + 0.7 sigma60 sqrt(leg/ADV60$), both sides, borrow 0.5%/yr.
Also: D47 control timing, D48 mask, nothing after 2024-12-31, turnover, checkpoint == tables.
"""
import src  # noqa: F401  (memory guard first)

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
TDB = T / "execution_databento"
DEV_END = pd.Timestamp("2024-12-31")
BASKET, HEDGE = ["MGM", "WYNN"], ["RRR", "BYD"]
PRIMARY = ["A", "B_live", "C20"]


# ------------------------------------------------------------------ raw data, read directly
def yahoo(sym):
    d = pd.read_csv(ROOT / "data" / "public_prices" / f"{sym}.csv", parse_dates=["date"])
    d = d[d["date"] <= DEV_END].set_index("date").sort_index()
    d["adj"] = d["adj_close_yahoo"]
    d["ret"] = d["adj"].pct_change()
    d["dv"] = d["close"] * d["volume"]
    return d


PX = {s: yahoo(s) for s in BASKET + HEDGE}
HS = pd.read_csv(ROOT / "data" / "half_spread.csv").set_index("symbol")["median_eff_half_spread_bps"].to_dict()


def leg_gross(px, fill, d0, d1, open_exit=False):
    """Return of one leg from fill to exit (compounded, no rebalancing)."""
    days = px.loc[d0:d1].index
    v = px.loc[d0, "close"] / fill
    for prev, d in zip(days[:-1], days[1:]):
        if open_exit and d == days[-1]:
            adj_open = px.loc[d, "open"] * px.loc[d, "adj"] / px.loc[d, "close"]
            v *= adj_open / px.loc[prev, "adj"]
        else:
            v *= px.loc[d, "adj"] / px.loc[prev, "adj"]
    return v - 1.0


def trade_by_hand(row, px_by_sym, fills, notional=1e6, open_exit=False):
    """(gross, net) per unit of |w| x notional for one trade, dollar-neutral EW basket vs EW hedge."""
    w = row["weight"]
    d0, d1 = pd.Timestamp(row["d0"]), pd.Timestamp(row["d1"])
    gross_pnl, cost = 0.0, 0.0
    for sym, sign, n in [(s, 1, 2) for s in BASKET] + [(s, -1, 2) for s in HEDGE]:
        px = px_by_sym[sym]
        leg = sign * w * notional / n
        gross_pnl += leg * leg_gross(px, fills[sym], d0, d1, open_exit)
        hist = px[px.index < d0].tail(60)                   # strictly before d0
        sigma, adv = hist["ret"].std(ddof=1), hist["dv"].mean()
        side = 1e-4 + HS.get(sym, 3.0) * 1e-4 + 0.7 * sigma * math.sqrt(abs(leg) / adv)
        cost += 2 * side * abs(leg)
        if leg < 0:
            cost += abs(leg) * 0.005 * (d1 - d0).days / 365.0
    base = abs(w) * notional
    return gross_pnl / base, (gross_pnl - cost) / base


def free_fills(d0):
    return {s: PX[s].loc[pd.Timestamp(d0), "open"] for s in BASKET + HEDGE}


def recompute_all(cfg):
    tr = pd.read_csv(T / f"trades_{cfg}.csv")
    tr = tr[tr["skipped_reason"].fillna("") == ""]
    out = []
    for _, r in tr.iterrows():
        g, n = trade_by_hand(r, PX, free_fills(r["d0"]))
        forced = False
        if abs(g - r["gross_ret"]) > 5e-4:                  # maybe a D48 forced exit at the open
            g2, n2 = trade_by_hand(r, PX, free_fills(r["d0"]), open_exit=True)
            if abs(g2 - r["gross_ret"]) < abs(g - r["gross_ret"]):
                g, n, forced = g2, n2, True
        out.append({"d0": r["d0"], "csv_gross": r["gross_ret"], "gross": g, "net": n, "forced": forced})
    return pd.DataFrame(out)


SUMMARY = pd.read_csv(T / "results_summary.csv")


# ------------------------------------------------------------------ 1. trades by hand (free headline)
@pytest.mark.parametrize("cfg", PRIMARY)
def test_free_trades_gross_and_net_by_hand(cfg):
    df = recompute_all(cfg)
    row = SUMMARY[SUMMARY["config"] == cfg].iloc[0]
    print(f"\n{cfg}: n={len(df)} forced_open_exits={int(df.forced.sum())} "
          f"max|gross diff|={np.abs(df.gross - df.csv_gross).max():.2e} "
          f"mean gross {df.gross.mean():.5f} (table {row.mean_trade_gross:.5f}) "
          f"mean net {df.net.mean():.5f} (table {row.mean_trade_net:.5f}) "
          f"hit {np.mean(df.net > 0):.3f} (table {row.hit_rate:.3f})")
    assert len(df) == row["n_trades"]
    assert np.abs(df.gross - df.csv_gross).max() < 5e-4
    assert abs(df.gross.mean() - row["mean_trade_gross"]) < 2e-4
    assert abs(df.net.mean() - row["mean_trade_net"]) < 2e-4
    assert abs(np.mean(df.net > 0) - row["hit_rate"]) < 0.03


def test_single_free_trade_A_printout():
    """One A trade spelled out (the first in the table)."""
    r = pd.read_csv(T / "trades_A.csv").iloc[0]
    g, n = trade_by_hand(r, PX, free_fills(r["d0"]))
    print(f"\nA {r.signal_month} info {r.info_ts} d0 {r.d0} d1 {r.d1} w {r.weight:.4f}: "
          f"gross {g:.6f} (csv {r.gross_ret:.6f}) net {n:.6f}")
    assert pd.Timestamp(r["d0"]) > pd.Timestamp(r["info_ts"]).tz_localize(None).normalize()
    assert abs(g - r["gross_ret"]) < 5e-4


# ------------------------------------------------------------------ 2. one Databento minute fill by hand
def test_databento_minute_fill_by_hand():
    tr = pd.read_csv(TDB / "trades_A.csv")
    r = tr[tr["fill_source"] == "1m"].iloc[0]
    info = pd.Timestamp(r["info_ts"]).tz_convert("America/New_York")
    d0 = pd.Timestamp(r["d0"])
    daily = pd.read_csv(ROOT / "data" / "ohlcv_daily.csv", parse_dates=["date"])
    pxd, fills = {}, {}
    for s in BASKET + HEDGE:
        d = daily[(daily.ticker == s) & (daily.date <= DEV_END)].set_index("date").sort_index()
        d["adj"], d["dv"] = d["adj_close"], d["close"] * d["volume"]
        d["ret"] = d["adj"].pct_change()
        pxd[s] = d
        m = pd.read_parquet(ROOT / "data" / "raw" / "databento" / "ohlcv-1m" / f"{s}.parquet")
        m = m[m["rth"].astype(bool)].sort_values("ts")
        target = max(info, pd.Timestamp(f"{d0.date()} 09:30", tz="America/New_York"))
        bar = m[m["ts"] >= target].iloc[0]
        assert bar["ts"].normalize().tz_localize(None) == d0 and bar["ts"] >= info   # no look-ahead
        fills[s] = bar["open"]
    g, n = trade_by_hand(r, pxd, fills)
    print(f"\nDatabento A {r.signal_month} info {info} fill {r.entry_ts} gross {g:.6f} (csv {r.gross_ret:.6f}) net {n:.6f}")
    assert abs(g - r["gross_ret"]) < 5e-4


# ------------------------------------------------------------------ 3. nothing after the dev end
def test_no_date_after_dev_end():
    for folder in (T, TDB):
        for f in list(folder.glob("trades_*.csv")) + list(folder.glob("daily_*.csv")):
            d = pd.read_csv(f)
            for c in ("d1", "date", "d0"):
                if c in d.columns and len(d):
                    assert pd.to_datetime(d[c]).max() <= DEV_END, f
            if "entry_ts" in d.columns and "info_ts" in d.columns:
                ok = d.dropna(subset=["entry_ts", "info_ts"])
                assert (pd.to_datetime(ok.entry_ts, utc=True) >= pd.to_datetime(ok.info_ts, utc=True)).all(), f
        for f in ("combined_daily_returns.csv", "combined_overlays_daily.csv", "daily_net_all_configs.csv"):
            d = pd.read_csv(folder / f)
            assert pd.to_datetime(d.iloc[:, 0]).max() <= DEV_END, f


# ------------------------------------------------------------------ 4. D48 primary mask
def test_d48_primary_mask():
    reg = pd.read_csv(ROOT / "data" / "regime" / "regime_daily.csv", parse_dates=["date"]).set_index("date")
    restricted = reg.index[reg["restricted"] == 1]
    assert restricted.min() == pd.Timestamp("2020-03-17") and restricted.max() == pd.Timestamp("2021-11-07")
    for cfg in PRIMARY:
        tr = pd.read_csv(T / f"trades_{cfg}.csv")
        tr = tr[tr["skipped_reason"].fillna("") == ""]
        d0 = pd.to_datetime(tr.d0)
        assert not d0.isin(restricted).any(), cfg            # no entry while RESTRICTED
        # no position held through a RESTRICTED day except an exit at the first restricted open
        for a, b in zip(d0, pd.to_datetime(tr.d1)):
            inside = restricted[(restricted > a) & (restricted < b)]
            # closure announced the evening of 2020-03-17 (knowable that day) -> exit at the 2020-03-18 open is allowed
            assert len(inside) == 0 or (list(inside) == [pd.Timestamp("2020-03-17")]
                                        and b == pd.Timestamp("2020-03-18")), (cfg, a, b)


# ------------------------------------------------------------------ 5. D47 B_live control at its public date
def test_d47_b_live_control_public():
    from src.lib.sleeves import load_model_data
    md = load_model_data()
    md = md[md["month"] <= "2024-12"]
    tr = pd.read_csv(T / "trades_B_live.csv")
    tr = tr[tr["skipped_reason"].fillna("") == ""]
    old = pd.read_csv(T / "trades_B_live_control_as_implemented.csv")
    pub = {m: pd.Timestamp(f"{pd.Timestamp(d).date()} 17:00", tz="America/New_York")
           for m, d in zip(md.month, md.opsnet_public) if pd.notna(d)}
    n_tminus1 = 0
    for _, r in tr.iterrows():
        info = pd.Timestamp(r["info_ts"])
        usable = [m for m in pub if m <= r["signal_month"] and pub[m] <= info]
        assert usable, r["signal_month"]
        n_tminus1 += max(usable) < r["signal_month"]
    print(f"\nB_live: {n_tminus1}/{len(tr)} trades use an earlier month's national control")
    assert n_tminus1 == len(tr)                                   # month t control is never public by 1st of t+1
    # the primary file differs from the as-implemented variant (the fix actually ran)
    m = tr.merge(old, on="signal_month", suffixes=("", "_old"))
    assert (np.abs(m.weight - m.weight_old) > 1e-9).any()


# ------------------------------------------------------------------ 6. turnover formula
@pytest.mark.parametrize("cfg", PRIMARY)
def test_turnover(cfg):
    tr = pd.read_csv(T / f"trades_{cfg}.csv")
    tr = tr[tr["skipped_reason"].fillna("") == ""]
    years = (pd.to_datetime(tr.d1).max() - pd.to_datetime(tr.d0).min()).days / 365.25
    to = (2 * tr.weight.abs() * 2).sum() / years             # entry+exit, basket + equal hedge
    row = SUMMARY[SUMMARY["config"] == cfg].iloc[0]
    assert abs(to - row["turnover"]) < 0.05, (to, row["turnover"])


# ------------------------------------------------------------------ 7. checkpoint == tables
def test_checkpoint_matches_tables():
    text = (ROOT / "results" / "checkpoint_step4.md").read_text(encoding="utf-8").splitlines()
    for cfg in PRIMARY:
        line = next(l for l in text if l.startswith(f"| {cfg} |"))
        cells = [c.strip() for c in line.strip("|").split("|")]
        row = SUMMARY[SUMMARY["config"] == cfg].iloc[0]
        assert int(cells[1]) == row.n_trades
        assert float(cells[2]) == pytest.approx(row.sharpe, abs=0.006)
        assert float(cells[3]) == pytest.approx(row.max_drawdown, abs=0.006)
        assert float(cells[4]) == pytest.approx(row.turnover, abs=0.006)
        assert float(cells[5]) == pytest.approx(row.calmar, abs=0.006)
    sz = pd.read_csv(T / "combined_sizing.csv")
    sz = sz[sz.book == "combined"].set_index("sizing")
    for rule in ("base", "vol_target", "half_kelly"):
        cells = [c.strip() for c in next(l for l in text if l.startswith(f"| {rule} |")).strip("|").split("|")]
        assert float(cells[1]) == pytest.approx(sz.loc[rule, "ann_return"], abs=6e-4)
        assert float(cells[3]) == pytest.approx(sz.loc[rule, "sharpe"], abs=0.006)
        assert float(cells[4]) == pytest.approx(sz.loc[rule, "max_drawdown"], abs=6e-4)
    # summary Sharpe equals the daily file
    daily = pd.read_csv(T / "daily_net_all_configs.csv", index_col=0)
    for cfg in PRIMARY:
        x = daily[cfg].dropna()
        assert x.mean() / x.std(ddof=1) * np.sqrt(252) == pytest.approx(
            SUMMARY.loc[SUMMARY.config == cfg, "sharpe"].iloc[0], abs=1e-6)
