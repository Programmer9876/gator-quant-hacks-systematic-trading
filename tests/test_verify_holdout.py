"""
Independent verification of the one-time holdout run (src/step8_holdout.py --stage holdout, D44/D52-D56).
Reads only the files the run wrote plus raw inputs; it NEVER runs the holdout stage (no RUN_HOLDOUT, no run_cell on
'holdout', nothing written, nothing logged). Trades are re-priced here from data/public_prices/*.csv with the cost
formula written out by hand (1 bp fee + half-spread + 0.7 sigma60 sqrt(N / ADV60$) + 0.5%/yr borrow on shorts).

Run:  python -m pytest tests/test_verify_holdout.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT

RES = ROOT / "results"
HOLD = RES / "holdout"
SYMS, LONG, HEDGE = ["MGM", "WYNN", "RRR", "BYD"], ["MGM", "WYNN"], ["RRR", "BYD"]
HALF_SPREAD_BPS = {"MGM": 1.2606, "WYNN": 1.5896}          # data/half_spread.csv; RRR/BYD use the 3 bp default
PRIMARY = ("$1000k|plain|open", 1e6, "plain", "open")
REALISTIC = ("$250k|D54+D53|close", 2.5e5, "D54+D53", "close")
# files the holdout pipeline executes (src/lib/*.py is added below); other src/*.py may change for unrelated jobs
CORE = ["src/__init__.py", "src/config.py", "src/step8_holdout.py", "src/step2_sleeves.py", "src/step3_costs.py",
        "src/step4_execution.py", "src/step4_metrics.py", "src/step3d_holdout_liquidity.py"]


# ------------------------------------------------------------------ shared fixtures
@pytest.fixture(scope="module")
def grids():
    return pd.read_csv(HOLD / "grid_insample.csv"), pd.read_csv(HOLD / "grid_holdout.csv")


@pytest.fixture(scope="module")
def prices():
    out = {}
    for s in SYMS:
        d = pd.read_csv(ROOT / "data" / "public_prices" / f"{s}.csv", parse_dates=["date"]).set_index("date")
        assert (d["split_ratio"].fillna(0) == 0).all(), f"{s}: split in the file; this hand check assumes none"
        d["ratio"] = d["close"] / (d["close"].shift(1) - d["dividend"].fillna(0.0))   # adj_close(d)/adj_close(d-1)
        d["ret"] = d["ratio"] - 1.0
        d["dv"] = d["close"] * d["volume"]
        out[s] = d
    return out


@pytest.fixture(scope="module")
def holdout_trade_list():
    """The frozen builders' holdout trades (builder only: no pricing, no logging, no RUN_HOLDOUT needed)."""
    import src.step8_holdout as h
    hold, _dev, _skips = h.holdout_trades()
    return hold


# ------------------------------------------------------------------ (1) freeze integrity
def test_frozen_code_and_data_hashes():
    spec = json.loads((RES / "frozen_spec.json").read_text(encoding="utf-8"))
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    core = CORE + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src" / "lib").glob("*.py"))]
    changed = [p for p in core if spec["code_sha256"].get(p) != sha(p)]
    assert changed == [], f"holdout code changed since the freeze: {changed}"
    others = [k for k, v in spec["code_sha256"].items() if k not in core and (not (ROOT / k).exists() or sha(k) != v)]
    print("non-core src files changed since the freeze (named, not judged):", others)
    for p, v in spec["data_sha256"].items():
        assert sha(p) == v, f"{p} changed since the freeze"
    assert sha("results/frozen_model_v1.json") == spec["model"]["file_sha256"]


# ------------------------------------------------------------------ (2) exactly one logged holdout run
def test_one_holdout_run_logged():
    runs = pd.read_csv(RES / "runs.csv")
    h = runs[runs["step"] == "step8_holdout"]
    assert len(h) == 48 and h["variant"].nunique() == 12 and set(h["sample"]) == {"holdout"}
    ts = pd.to_datetime(h["timestamp_utc"])
    assert (ts.max() - ts.min()).total_seconds() < 5, "holdout rows come from more than one run"
    assert set(runs.loc[runs["sample"].astype(str).str.contains("holdout"), "step"]) == {"step8_holdout"}
    spec_ts = pd.Timestamp(json.loads((RES / "frozen_spec.json").read_text(encoding="utf-8"))["written_utc"])
    assert ts.min() > spec_ts, "holdout logged before the freeze"


# ------------------------------------------------------------------ (3) re-price trades by hand
def _hand_trade(tr, P, base, sizing, entry):
    sess = P["MGM"].index
    info = tr.info_ts.tz_convert("America/New_York")
    day, hhmm = pd.Timestamp(info.date()), info.strftime("%H:%M")
    cutoff = "09:30" if entry == "open" else "16:00"
    d0 = sess[sess.searchsorted(day, side="left" if hhmm <= cutoff else "right")]
    fill_ts = pd.Timestamp(f"{d0.date()} {cutoff}", tz="America/New_York")
    kind, val = tr.exit_rule
    assert kind in ("close_on", "hold_days")
    d1 = sess[sess.searchsorted(pd.Timestamp(val).tz_localize(None).normalize(), side="left")] if kind == "close_on" \
        else sess[sess.get_loc(d0) + int(val)]
    past = lambda s, n, col: P[s].loc[P[s].index < d0, col].dropna().iloc[-n:]   # sessions STRICTLY before entry
    sigma = lambda s: float(past(s, 60, "ret").std(ddof=1))
    adv = lambda s, n=60: float(past(s, n, "dv").mean())
    longs, shorts = (LONG, HEDGE) if tr.weight > 0 else (HEDGE, LONG)
    mult, amounts, planned = 1.0, {}, abs(tr.weight) * base
    if sizing == "plain":
        amounts = {s: planned / 2 for s in SYMS}
    else:                                                   # D54 multiplier + inverse-vol weights, then the D53 cap
        sp = pd.concat([P[s]["ret"] for s in longs], axis=1, sort=True).mean(axis=1) \
            - pd.concat([P[s]["ret"] for s in shorts], axis=1, sort=True).mean(axis=1)
        v = sp.rolling(60, min_periods=60).std(ddof=1)
        v = v[v.index < d0].dropna()
        mult = float(np.clip(v.iloc[-252:].median() / v.iloc[-1], 0.5, 2.0)) if len(v) >= 60 else 1.0
        planned *= mult
        for side in (longs, shorts):
            iv = np.array([1.0 / sigma(s) for s in side])
            for s, w in zip(side, iv / iv.sum()):
                assert planned * w <= 0.10 * adv(s, 30), "D53 cap binds: the spill-over rule would be needed"
                amounts[s] = planned * w
    days = P["MGM"].index[(P["MGM"].index >= d0) & (P["MGM"].index <= d1)]
    gross = cost = 0.0
    legs = {}
    for s in SYMS:
        n, sign = amounts[s], (1.0 if s in longs else -1.0)
        fill = P[s].loc[d0, "open" if entry == "open" else "close"]
        value, pnl = sign * n, 0.0
        for i, d in enumerate(days):
            r = P[s].loc[d, "close"] / fill - 1.0 if i == 0 else P[s].loc[d, "ratio"] - 1.0
            pnl += value * r
            value *= 1.0 + r
        side_frac = 1e-4 + HALF_SPREAD_BPS.get(s, 3.0) * 1e-4 + 0.7 * sigma(s) * math.sqrt(n / adv(s))
        cost += 2.0 * side_frac * n + (n * 0.005 * (d1 - d0).days / 365.0 if sign < 0 else 0.0)
        gross += pnl
        legs[s] = (n, side_frac)
    bt = abs(tr.weight) * base
    return {"sleeve": tr.sleeve, "sm": tr.signal_month, "w": tr.weight, "info": info, "fill": fill_ts, "d0": d0, "d1": d1,
            "gross": gross / bt, "net": (gross - cost) / bt, "legs": legs}


@pytest.fixture(scope="module")
def hand(holdout_trade_list, prices):
    return {cell[0]: {k: [_hand_trade(t, prices, *cell[1:]) for t in v] for k, v in holdout_trade_list.items()}
            for cell in (PRIMARY, REALISTIC)}


def test_fills_never_before_information_time(hand):
    for cell in hand.values():
        for trades in cell.values():
            for t in trades:
                assert t["fill"] >= t["info"], (t["sleeve"], t["sm"], t["fill"], t["info"])
                assert t["d1"] > t["d0"]


@pytest.mark.parametrize("cell", [PRIMARY, REALISTIC], ids=["primary", "realistic"])
def test_sleeve_means_match_grid(hand, grids, cell):
    g = grids[1]
    ob = pd.read_csv(HOLD / "orderbook_costs.csv")
    for k, trades in hand[cell[0]].items():
        r = pd.DataFrame(trades)
        row = g[(g.sleeve == k) & (g.base_usd == cell[1]) & (g.sizing == cell[2]) & (g.entry == cell[3])].iloc[0]
        assert len(r) == row.n_trades
        assert r.gross.mean() == pytest.approx(row.mean_trade_gross, abs=1e-12)
        assert r.net.mean() == pytest.approx(row.mean_trade_net, abs=1e-12)
        assert (r.net > 0).mean() == pytest.approx(row.hit_rate, abs=1e-12)
        o = ob[(ob.cell == cell[0]) & (ob.sleeve == k) & (ob.event == "entry")]
        for t in trades:                                   # leg sizes and model cost per leg, as written by the run
            for s, (n, frac) in t["legs"].items():
                x = o[(o.signal_month == t["sm"]) & (o.symbol == s)].iloc[0]
                assert x.notional == pytest.approx(n, rel=1e-9)
                assert x.model_bps + x.fee_bps == pytest.approx(frac * 1e4, abs=1e-9)
                assert str(x.date) == str(t["d0"].date())


@pytest.mark.parametrize("cell,sleeve,month,gross,net", [
    (PRIMARY, "A", "2025-09", -0.057887, -0.063233),
    (PRIMARY, "B_live", "2025-01", 0.027046, 0.022134),
    (REALISTIC, "C20", "2025-09", 0.033399, 0.029962),
])
def test_three_trades_by_hand(hand, cell, sleeve, month, gross, net):
    t = [x for x in hand[cell[0]][sleeve] if x["sm"] == month][0]
    assert t["gross"] == pytest.approx(gross, abs=1e-6) and t["net"] == pytest.approx(net, abs=1e-6)
    daily = pd.read_csv(HOLD / "holdout_daily_net.csv", index_col=0, parse_dates=True)[f"{cell[0]}::{sleeve}"]
    file_net = daily[(daily.index >= t["d0"]) & (daily.index <= t["d1"])].sum() / abs(t["w"])   # no other trade of the sleeve overlaps
    assert file_net == pytest.approx(t["net"], abs=1e-12)


# ------------------------------------------------------------------ (4) in-sample primary cell = results_summary.csv
def test_insample_primary_equals_results_summary(grids):
    ins = grids[0]
    summ = pd.read_csv(RES / "tables" / "results_summary.csv").set_index("config")
    for k in ("A", "B_live", "C20"):
        mine = ins[(ins.sleeve == k) & (ins.base_usd == 1e6) & (ins.sizing == "plain") & (ins.entry == "open")].iloc[0]
        for col in ("n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross", "mean_trade_net",
                    "ann_return", "ann_vol", "turnover"):
            assert float(mine[col]) == pytest.approx(float(summ.loc[k, col]), abs=1e-9), (k, col)
    assert pd.read_csv(HOLD / "grid_insample_check.csv")["abs_diff"].max() < 1e-9


# ------------------------------------------------------------------ (5) D20 boundary
def test_d20_boundary_trades(holdout_trade_list, grids):
    boundary = sorted((k, t.signal_month) for k, v in holdout_trade_list.items() for t in v
                      if pd.Timestamp(t.meta["entry_session"]) <= pd.Timestamp("2024-12-31"))
    assert boundary == [("A", "2024-11"), ("B_live", "2024-11"), ("C20", "2024-10")]
    for k, v in holdout_trade_list.items():
        for t in v:
            assert pd.Timestamp(t.meta["exit_session"]) > pd.Timestamp("2024-12-31")
            if pd.Timestamp(t.meta["entry_session"]) <= pd.Timestamp("2024-12-31"):
                assert pd.Timestamp(t.meta["entry_session"]) >= pd.Timestamp("2024-12-01")   # all entered in Dec 2024
    ins, hol = grids
    assert pd.to_datetime(ins.span_end).max() <= pd.Timestamp("2024-12-31")
    for df, want in ((ins, {"A": 72, "B_live": 72, "C20": 33, "combined": 177}), (hol, {"A": 14, "B_live": 21, "C20": 7, "combined": 42})):
        assert {k: set(v) for k, v in df.groupby("sleeve").n_trades} == {k: {n} for k, n in want.items()}


# ------------------------------------------------------------------ (6) checkpoint numbers = CSVs
def test_checkpoint_tables_match_csv(grids):
    ins, hol = grids
    text = (RES / "checkpoint_holdout.md").read_text(encoding="utf-8")
    sharpe = lambda df, b, sz, en, k: df[(df.base_usd == b) & (df.sizing == sz) & (df.entry == en) & (df.sleeve == k)].sharpe.iloc[0]
    n = 0
    for m in re.finditer(r"^\| \$(\d+)(M|k) / (\S+) / (open|close) \|(.+)\|$", text, re.M):
        base = float(m.group(1)) * (1e6 if m.group(2) == "M" else 1e3)
        for k, pair in zip(("A", "B_live", "C20", "combined"), m.group(5).split("|")):
            a, b = (float(x) for x in pair.split("/"))
            assert round(sharpe(ins, base, m.group(3), m.group(4), k), 2) == pytest.approx(a, abs=0.0051)
            assert round(sharpe(hol, base, m.group(3), m.group(4), k), 2) == pytest.approx(b, abs=0.0051)
        n += 1
    assert n == 12
    # the two side-by-side tables (section 2): Sharpe, SE, max DD, ann return, hit, mean gross / net
    blocks = text.split("**Realistic cell")
    bad = []
    names = ("sharpe", "sharpe_se", "max_dd", "ann_ret", "hit", "mean_gross", "mean_net")
    for block, cell in ((blocks[0].split("**Primary cell")[1], PRIMARY), (blocks[1], REALISTIC)):
        rows = re.findall(r"^\| (A|B_live|C20|combined) [^|]*\| (2016-24|holdout) \| (\d+) \| ([-+\d.]+) \(([\d.]+)\) \| "
                          r"([-\d.]+)% \| ([-+\d.]+)% \| (\d+)% \| ([-+\d.]+)% \| ([-+\d.]+)% \|", block, re.M)
        assert len(rows) == 8
        for k, smp, nt, sr, se, dd, ar, hit, mg, mn in rows:
            df = ins if smp == "2016-24" else hol
            r = df[(df.sleeve == k) & (df.base_usd == cell[1]) & (df.sizing == cell[2]) & (df.entry == cell[3])].iloc[0]
            assert int(nt) == r.n_trades
            for name, (got, want, scale, tol) in zip(names, ((sr, r.sharpe, 1, 0.0051), (se, r.sharpe_se_approx, 1, 0.0051),
                                                             (dd, r.max_drawdown, 100, 0.051), (ar, r.ann_return, 100, 0.051),
                                                             (hit, r.hit_rate, 100, 0.51), (mg, r.mean_trade_gross, 100, 0.0051),
                                                             (mn, r.mean_trade_net, 100, 0.0051))):
                if abs(float(got) - want * scale) > tol:
                    bad.append((cell[0], k, smp, name, float(got), round(want * scale, 4)))
    print("checkpoint section-2 mismatches:", bad)
    # one known display slip: B_live holdout max drawdown is -17.15% in grid_holdout.csv, printed as -17.2%
    assert [b[:4] for b in bad] == [("$1000k|plain|open", "B_live", "holdout", "max_dd")]


# ------------------------------------------------------------------ (7) Sleeve A data gap: cause
def _table_of_the_published_run():
    """True while data/model_data.csv is byte for byte the table the published holdout was computed from. That table
    was built before the repair of step0a (DB-1), when a missing HND day also blanked the NATIONAL control."""
    spec = json.loads((RES / "frozen_spec.json").read_text(encoding="utf-8"))
    return hashlib.sha256((ROOT / "data" / "model_data.csv").read_bytes()).hexdigest() == spec["data_sha256"]["data/model_data.csv"]


def test_sleeve_a_gap_is_hnd_completeness_rule():
    md = pd.read_csv(ROOT / "data" / "model_data.csv")
    ops = pd.read_csv(ROOT / "data" / "opsnet_monthly.csv").set_index("month")
    hold = md[(md.month >= "2024-11") & (md.month <= "2026-08")].set_index("month")
    gap = hold.index[hold.excess_natl.isna()].tolist()
    assert gap == ["2025-07", "2025-08", "2025-10", "2025-12", "2026-01", "2026-05", "2026-07", "2026-08"]
    days = {m: pd.Period(m).days_in_month for m in hold.index}
    hnd_short = [m for m in hold.index if ops.loc[m, "HND_days_reported"] < days[m]]
    assert hnd_short == ["2025-07", "2025-08", "2025-10", "2025-12", "2026-01", "2026-05"]
    for m in hold.index:                                   # the national series was fetched complete every month
        assert ops.loc[m, "natl_days_reported"] == days[m] and ops.loc[m, "natl_private"] > 0
        assert ops.loc[m, "LAS_days_reported"] == days[m] and ops.loc[m, "VGT_days_reported"] == days[m]
    # 2026-07 / 2026-08 have complete data but their year-ago base (2025-07 / 2025-08) was blanked -> YoY NaN
    assert hold.loc[["2026-07", "2026-08"], "vegas_private"].notna().all()
    natl_blank = hold.index[hold.natl_control_yoy.isna()].tolist()
    assert natl_blank == (gap if _table_of_the_published_run() else [])    # a rebuilt table has every national month


def test_b_live_control_staleness_in_holdout():
    """In the published run B_live kept trading through the gap, but on an older national control than it ever used
    in-sample. With a table rebuilt after the repair of step0a the control is always one month old."""
    import src.step8_holdout as h
    from src.lib import sleeves as sl
    with h.extended_sample():
        md = sl.load_model_data()
    _sig, cm = sl.b_signal_public_control(md, "tfmsc_live_public", "09:30", "base")
    age = {m: (pd.Period(m) - pd.Period(c)).n for m, c in cm.items() if c}
    assert {a for m, a in age.items() if m <= "2024-12"} == {1}
    stale = sorted(m for m, a in age.items() if "2024-11" <= m <= "2026-08" and a >= 2)
    published = ["2025-08", "2025-09", "2025-11", "2026-01", "2026-02", "2026-06", "2026-08"]
    assert stale == (published if _table_of_the_published_run() else [])
