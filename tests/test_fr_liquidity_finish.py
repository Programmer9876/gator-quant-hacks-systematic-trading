"""Independent verifier checks for the finished liquidity study (round 1).

Checks: Databento spend ledger vs caps, coverage ledger, an independent re-computation of the quoted NBBO
half-spread on two real days (one development day, one 2026 day), decision D40, and that the numbers printed in
results/liquidity_study.md equal the result tables.  Run:  python -m pytest -q tests/test_fr_liquidity_finish.py
"""
import re
from pathlib import Path

import src  # noqa: F401  (memory guard)
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "data/raw/databento/book"
TAB = ROOT / "results/tables"
MD = (ROOT / "results/liquidity_study.md").read_text(encoding="utf-8")
VENUES = ["XNAS", "XNYS", "ARCX", "BATS", "EDGX", "EDGA", "BATY", "XPSX", "XBOS", "XASE",
          "MEMX", "XCHI", "EPRL", "IEXG", "XCIS"]


# ---------------------------------------------------------------- spend ledger
def test_spend_within_caps_and_matches_report():
    s = pd.read_csv(ROOT / "data/raw/databento/spend_log.csv")
    total = s["cost"].sum()
    job = s.loc[s["request"].str.match(r"^(book|trades|imbalance) "), "cost"].sum()
    assert total <= 125.0 and job <= 40.0
    assert f"${job:.2f}" in MD and f"${total:.2f}" in MD      # $16.50 / $20.95 printed in section 1


def test_coverage_ledger_one_row_per_task_and_xcis():
    cv = pd.read_csv(BOOK / "_coverage.csv", dtype=str)
    assert not cv.duplicated(["date", "venue", "window", "kind"]).any()
    x = cv[cv["venue"] == "XCIS"]
    assert (x["date"] >= "2023-03-28").all()
    tr = x[x["kind"] == "trades"]
    assert len(tr) == 63 and (tr["status"] == "ok").all()


# ---------------------------------------------------------------- independent NBBO re-computation
def _excluded(date):
    cv = pd.read_csv(BOOK / "_coverage.csv", dtype=str).fillna("")
    bad = cv[(cv["date"] == date) & (cv["status"].str.contains("crossed|degraded"))]
    return set(bad["venue"])


def _nbbo(date, window, start, n):
    """Best bid / ask across venues at every grid second (last 1 s snapshot at or before it), per symbol."""
    grid = pd.date_range(pd.Timestamp(f"{date} {start}", tz="America/New_York"), periods=n, freq="1s")
    bb, ba = {}, {}
    skip = _excluded(date)
    for v in VENUES:
        f = BOOK / date / f"{v}_{window}_1s.parquet"
        if v in skip or not f.exists():
            continue
        df = pd.read_parquet(f, columns=["symbol", "ts_1s", "bid_px_00", "bid_sz_00", "ask_px_00", "ask_sz_00"])
        for sym, g in df.groupby("symbol"):
            g = g.sort_values("ts_1s").drop_duplicates("ts_1s", keep="last").set_index("ts_1s")
            g = g.reindex(grid, method="ffill")
            bid = g["bid_px_00"].where(g["bid_sz_00"] > 0).round(4).to_numpy(dtype=float)
            ask = g["ask_px_00"].where(g["ask_sz_00"] > 0).round(4).to_numpy(dtype=float)
            bid[bid <= 0] = np.nan
            ask[ask <= 0] = np.nan
            stale = np.isfinite(bid) & np.isfinite(ask) & (bid >= ask)   # venue's own book crossed: not a quote
            bid[stale] = np.nan
            ask[stale] = np.nan
            bb[sym] = np.fmax(bb.get(sym, np.full(n, np.nan)), bid)
            ba[sym] = np.fmin(ba.get(sym, np.full(n, np.nan)), ask)
    return bb, ba


def _mean_hs(b, a):
    ok = np.isfinite(b) & np.isfinite(a) & (b < a)
    return float(np.mean((a[ok] - b[ok]) / (a[ok] + b[ok]) * 1e4))


@pytest.mark.parametrize("date", ["2018-06-01", "2026-06-02"])
def test_quoted_half_spread_recomputed(date):
    d = pd.read_csv(TAB / "liquidity_daily_detail.csv", usecols=["date", "symbol", "qhs_open_bps", "qhs_close_bps"])
    d = d[d["date"] == date].set_index("symbol")
    bb, ba = _nbbo(date, "pm", "15:30:00", 1799)
    for sym in ["MGM", "WYNN", "RRR", "BYD"]:
        mine = _mean_hs(bb[sym][1740:1799], ba[sym][1740:1799])
        assert mine == pytest.approx(d.loc[sym, "qhs_close_bps"], rel=1e-3), (date, sym, "close")
    bb, ba = _nbbo(date, "am", "09:30:00", 3600)
    for sym in ["MGM", "WYNN", "RRR", "BYD"]:
        mine = _mean_hs(bb[sym][0:59], ba[sym][0:59])
        assert mine == pytest.approx(d.loc[sym, "qhs_open_bps"], rel=1e-3), (date, sym, "open")


# ---------------------------------------------------------------- D40
def test_d40_dev_cost_inputs_end_2024():
    hs = pd.read_csv(ROOT / "data/liquidity/half_spread_multivenue.csv")
    assert (hs["last_day"] <= "2024-12-31").all() and (hs["n_days"] == 115).all()
    d = pd.read_csv(TAB / "liquidity_daily_detail.csv", usecols=["date", "period"])
    assert ((d["date"] <= "2024-12-31") == (d["period"] == "dev")).all()
    cm = pd.read_csv(TAB / "liquidity_cost_model_check.csv")
    # post-2024 rows exist only as their own group; section 1.8 quotes the 2018-2024 group (n <= 2 x 115)
    assert not cm.loc[cm["group_type"] == "all_dev", "group"].ne("2018-2024").any()
    n_in_md = [int(n) for n in re.findall(r"n (\d+)\)", MD.split("### 1.8")[1].split("### 1.9")[0])]
    assert max(n_in_md) <= 230
    dc = pd.read_csv(TAB / "liquidity_deployable_capital.csv")
    dev = dc[dc["stratum"].str.startswith("development")]
    assert dev[[c for c in dc.columns if c.endswith("_n_days")]].max().max() <= 115
    post = dc[~dc["stratum"].str.startswith("development")]
    assert post[[c for c in dc.columns if c.endswith("_n_days")]].max().max() <= 24


# ---------------------------------------------------------------- md == tables
def _fmt(x):
    """Same rounding the report uses for $ amounts."""
    if x == 0:
        return "$0"
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    if x >= 1e4:
        return f"${x / 1e3:.0f}k"
    if x >= 1e3:
        return f"${x / 1e3:.1f}k"
    return f"${x:.0f}"


def test_section0_matches_deployable_capital_csv():
    dc = pd.read_csv(TAB / "liquidity_deployable_capital.csv")
    sec0 = MD.split("## 0.")[1].split("## 1.")[0]
    for _, r in dc.iterrows():
        name = r["row"].split(" ")[0]
        lines = [ln for ln in sec0.splitlines() if ln.startswith(f"| {name}")]
        # development table comes first, 2025-26 second
        line = lines[0] if r["stratum"].startswith("development") else lines[1]
        for rule in ["auction", "patient", "immediate_10bps", "immediate_25bps"]:
            want = f"**{_fmt(r[rule + '_usd_median'])}** ({_fmt(r[rule + '_usd_p10'])})"
            assert want in line, (r["stratum"], name, rule, want, line)


def test_section17_matches_limits_csv():
    lim = pd.read_csv(TAB / "liquidity_deployable_limits.csv")
    for _, r in lim.iterrows():
        line = [ln for ln in MD.splitlines() if ln.startswith("| " + r["description"])][0]
        cells = [c.strip() for c in line.split("|")[1:-1]]
        assert cells[1] == _fmt(r["deployable_usd_per_side_median"]), line
        assert cells[2] == _fmt(r["deployable_usd_per_side_p10"]), line
        assert cells[3] == _fmt(r["deployable_usd_per_side_at_weight2_median"]), line
        assert cells[5] == f"{r['share_days_1m_base_fits']:.0%}" and cells[6] == str(int(r["n_days"])), line


def test_section111_matches_half_spread_csv():
    hs = pd.read_csv(ROOT / "data/liquidity/half_spread_multivenue.csv").set_index("symbol")
    for sym in hs.index:
        line = [ln for ln in MD.split("### 1.11")[1].splitlines() if ln.startswith(f"| {sym} ")][0]
        assert f"{hs.loc[sym, 'half_spread_bps']:.2f}" in line and f"{hs.loc[sym, 'quoted_open_bps']:.2f}" in line
