"""
Tests for src/step3b_liquidity_analysis.py (the multi-venue liquidity study).  Makes ZERO Databento requests and never
writes into results/ (synthetic files go to pytest's tmp_path).

  1. The book maths (NBBO, depth within x bps, walk-the-book, capacity at x bps) against a slow, obviously-correct
     pure-Python reference on random books.
  2. REAL snapshots: five second-snapshots read straight from the saved parquet files with plain pandas / Python loops
     (no module code), recomputed by hand and compared with what the module's grid + maths give.
  3. Volume bookkeeping: venue trade files, completeness (NYSE National included), shares of consolidated volume,
     the off-exchange residual, the first/last-hour estimate.
  4. D20 / D40: groups, and the half-spread table that may feed the development cost model, never contain a 2025+ day.
  5. The finished outputs (skipped until the study has been run): tables exist, markdown numbers equal table numbers.

Run:  python -m pytest tests/test_liquidity_analysis.py -q
"""
import math
import re

import numpy as np
import pandas as pd
import pytest

import src.step3b_liquidity_analysis as ana
from src.config import DATA, RAW_DB, RESULTS, TABLES, PLOTS

BOOK = RAW_DB / "book"
PLAN_CSV = DATA / "liquidity" / "sample_plan.csv"
STUDY = RESULTS / "liquidity_study.md"


# =================================================================== 1. maths vs a slow reference
def ref_walk(levels, notional, mid, side):
    """Cost in bps of a marketable order of `notional` dollars: take the best-priced levels one by one."""
    lv = sorted(levels, key=lambda x: x[0], reverse=(side == "bid"))
    left, shares, spent = notional, 0.0, 0.0
    for px, sz in lv:
        take = min(left / px, sz)
        shares, spent, left = shares + take, spent + take * px, left - take * px
        if left <= 1e-9:
            break
    if left > 1e-6:
        return math.nan
    vwap = spent / shares
    return ((vwap / mid - 1) if side == "ask" else (1 - vwap / mid)) * 1e4


def ref_depth(levels, mid, band_bps, side):
    lim = mid * (1 + band_bps / 1e4) if side == "ask" else mid * (1 - band_bps / 1e4)
    return sum(px * sz for px, sz in levels if sz > 0 and ((px <= lim + 1e-9) if side == "ask" else (px >= lim - 1e-9)))


def arrays(venues):
    """venues = [{'bid': [(px, sz)..best first], 'ask': [...]}, ...] -> (V, 1, 10) arrays like the module uses."""
    v = len(venues)
    out = {k: np.full((v, 1, 10), np.nan) for k in ("bid_px", "ask_px")}
    out.update({k: np.zeros((v, 1, 10)) for k in ("bid_sz", "ask_sz")})
    for i, ven in enumerate(venues):
        for side in ("bid", "ask"):
            for j, (px, sz) in enumerate(ven[side]):
                out[f"{side}_px"][i, 0, j], out[f"{side}_sz"][i, 0, j] = px, sz
    return out


def random_venues(rng):
    venues = []
    for _ in range(int(rng.integers(1, 6))):
        n_b, n_a = int(rng.integers(0, 11)), int(rng.integers(0, 11))
        bids = [(round(100.0 - 0.01 * (j + 1 + int(rng.integers(0, 3))), 2), float(rng.integers(1, 800))) for j in range(n_b)]
        asks = [(round(100.0 + 0.01 * (j + 1 + int(rng.integers(0, 3))), 2), float(rng.integers(1, 800))) for j in range(n_a)]
        venues.append({"bid": sorted(bids, key=lambda x: -x[0]), "ask": sorted(asks, key=lambda x: x[0])})
    return venues


def test_module_selftest_passes():
    ana.selftest()


@pytest.mark.parametrize("seed", range(8))
def test_nbbo_depth_walk_match_slow_reference_on_random_books(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        venues = random_venues(rng)
        a = arrays(venues)
        bids = [lv for v in venues for lv in v["bid"]]
        asks = [lv for v in venues for lv in v["ask"]]
        bb, ba = ana.best_prices(a["bid_px"][:, :, 0], a["ask_px"][:, :, 0])
        exp_bb = max((p for p, _ in bids), default=math.nan)
        exp_ba = min((p for p, _ in asks), default=math.nan)
        assert (np.isnan(bb[0]) and math.isnan(exp_bb)) or bb[0] == pytest.approx(exp_bb)
        assert (np.isnan(ba[0]) and math.isnan(exp_ba)) or ba[0] == pytest.approx(exp_ba)
        if not (bids and asks):
            continue
        mid = np.array([(exp_bb + exp_ba) / 2.0])
        for band in (5, 10, 25, 50):
            for side, key in (("ask", "ask"), ("bid", "bid")):
                got = ana.depth_by_venue(a[f"{key}_px"], a[f"{key}_sz"], mid, band, side).sum()
                want = ref_depth(asks if side == "ask" else bids, mid[0], band, side)
                assert got == pytest.approx(want, rel=1e-9, abs=1e-6)
        sizes = [20_000.0, 100_000.0, 250_000.0]
        for side, key, lv in (("ask", "ask", asks), ("bid", "bid", bids)):
            cost, exh = ana.walk_costs(a[f"{key}_px"], a[f"{key}_sz"], mid, sizes, side)
            for i, size in enumerate(sizes):
                want = ref_walk(lv, size, mid[0], side)
                if math.isnan(want):
                    assert exh[i, 0] and np.isnan(cost[i, 0])
                else:
                    assert not exh[i, 0] and cost[i, 0] == pytest.approx(want, abs=1e-7)


def test_capacity_is_the_inverse_of_the_walk():
    rng = np.random.default_rng(99)
    for _ in range(40):
        venues = random_venues(rng)
        asks = [lv for v in venues for lv in v["ask"]]
        if not asks:
            continue
        a = arrays(venues)
        mid = np.array([100.0])
        cap, limited = ana.max_notional_for_cost(a["ask_px"], a["ask_sz"], mid, 12.0, "ask")
        if cap[0] <= 0:
            continue
        assert ref_walk(asks, cap[0], 100.0, "ask") <= 12.0 + 1e-6            # the capacity itself costs <= the cap
        if not limited[0]:
            assert math.isnan(ref_walk(asks, cap[0] * 1.01 + 10, 100.0, "ask")) or ref_walk(asks, cap[0] * 1.01 + 10, 100.0, "ask") > 12.0 - 1e-6


def test_locked_crossed_and_missing_moments_are_flagged_not_used():
    bb = np.array([10.00, 10.00, 10.02, np.nan, 10.00])
    ba = np.array([10.01, 10.00, 10.01, 10.01, np.nan])
    assert list(ana.nbbo_status(bb, ba)) == [0, 1, 2, 3, 3]
    # a venue whose own book is crossed is blanked before the NBBO is built
    a = arrays([{"bid": [(10.05, 100)], "ask": [(10.01, 100)]}, {"bid": [(10.00, 100)], "ask": [(10.02, 100)]}])
    bk = {k: a[k] for k in a}
    assert ana.drop_self_crossed(bk) == 1
    bb2, ba2 = ana.best_prices(bk["bid_px"][:, :, 0], bk["ask_px"][:, :, 0])
    assert bb2[0] == 10.00 and ba2[0] == 10.02


def test_round_lot_nbbo_ignores_odd_lot_levels():
    a = arrays([{"bid": [(10.00, 1), (9.99, 500)], "ask": [(10.02, 500)]}])
    rb, ra = ana.best_prices(ana.round_lot_best(a["bid_px"], a["bid_sz"]), ana.round_lot_best(a["ask_px"], a["ask_sz"]))
    assert rb[0] == 9.99 and ra[0] == 10.02                                    # the 1-share bid at 10.00 does not set the NBBO


# =================================================================== 2. real snapshots recomputed by hand
def _real_cases(n=5):
    """Deterministic pick of (date, window) pairs that have at least four venue files and a real second to test."""
    days = sorted(p.name for p in BOOK.iterdir() if p.is_dir() and len(list(p.glob("*_am_1s.parquet"))) >= 4
                  and len(list(p.glob("*_pm_1s.parquet"))) >= 4)
    if len(days) < 3:
        pytest.skip("book files not available")
    rng = np.random.default_rng(2026)
    picks = rng.choice(len(days), size=n, replace=False)
    cases = []
    for i, ix in enumerate(sorted(picks)):
        cases.append((days[ix], "am" if i % 2 == 0 else "pm", ["MGM", "WYNN", "RRR", "BYD"][i % 4]))
    return cases


def raw_state(date, window, symbol, k, excl):
    """{venue: (bids, asks)} straight from the parquet files: the last row at or before grid second k (no module code)."""
    start = ana.day_epoch_s(date, "09:30:00" if window == "am" else "15:30:00")
    cutoff = pd.Timestamp(start + k, unit="s", tz="UTC")
    out = {}
    for path in sorted((BOOK / date).glob(f"*_{window}_1s.parquet")):
        venue = path.name.split("_")[0]
        if (date, venue, window) in excl:
            continue
        df = pd.read_parquet(path)
        df = df[(df["symbol"] == symbol) & (df["ts_1s"] <= cutoff)]
        if df.empty:
            continue
        row = df.sort_values("ts_1s", kind="stable").iloc[-1]
        sides = {}
        for side in ("bid", "ask"):
            lv = []
            for j in range(10):
                px, sz = row.get(f"{side}_px_{j:02d}", np.nan), row.get(f"{side}_sz_{j:02d}", 0)
                if pd.notna(px) and sz > 0 and px > 0:
                    lv.append((round(float(px), 4), float(sz)))
            sides[side] = lv
        out[venue] = (sides["bid"], sides["ask"])
    return out


@pytest.mark.parametrize("case_ix", range(5))
def test_real_snapshots_nbbo_depth_and_walk_equal_the_hand_recomputation(case_ix):
    date, window, symbol = _real_cases()[case_ix]
    excl, _ = ana.load_exclusions()
    books = ana.load_window_books(date, window, excl)
    assert books, f"no usable book on {date} {window}"
    bk = books[symbol]
    ana.drop_self_crossed(bk)
    bb, ba = ana.best_prices(bk["bid_px"][:, :, 0], bk["ask_px"][:, :, 0])
    status = ana.nbbo_status(bb, ba)
    n = len(status)
    rng = np.random.default_rng(case_ix)
    ks = [int(k) for k in rng.permutation(np.arange(40, n - 40)) if status[int(k)] == 0][:3]     # three usable seconds
    assert ks, "no second with a usable NBBO"
    checked = 0
    for k in ks:
        state = raw_state(date, window, symbol, k, excl)
        # hand NBBO: a venue whose own best bid >= own best ask is not a usable quote
        good = {v: (b, a) for v, (b, a) in state.items() if not (b and a and b[0][0] >= a[0][0])}
        bids = [lv for b, _ in good.values() for lv in b]
        asks = [lv for _, a in good.values() for lv in a]
        exp_bb, exp_ba = max(p for p, _ in bids), min(p for p, _ in asks)
        assert bb[k] == pytest.approx(exp_bb, abs=1e-6) and ba[k] == pytest.approx(exp_ba, abs=1e-6), (date, window, symbol, k)
        mid = (exp_bb + exp_ba) / 2.0
        assert ((exp_ba - exp_bb) / (exp_ba + exp_bb)) * 1e4 == pytest.approx(ana.half_spread_bps(bb, ba)[k])
        for band in (10, 25):
            for side, lv in (("bid", bids), ("ask", asks)):
                got = ana.depth_by_venue(bk[f"{side}_px"][:, [k]], bk[f"{side}_sz"][:, [k]], np.array([mid]), band, side).sum()
                assert got == pytest.approx(ref_depth(lv, mid, band, side), rel=1e-9, abs=1e-6), (date, window, symbol, k, band, side)
        for size in (100_000, 500_000, 2_000_000):
            for side, key, lv in (("buy", "ask", asks), ("sell", "bid", bids)):
                cost, exh = ana.walk_costs(bk[f"{key}_px"][:, [k]], bk[f"{key}_sz"][:, [k]], np.array([mid]), [float(size)],
                                           "ask" if key == "ask" else "bid")
                want = ref_walk(lv, float(size), mid, "ask" if key == "ask" else "bid")
                if math.isnan(want):
                    assert exh[0, 0]
                else:
                    assert cost[0, 0] == pytest.approx(want, abs=1e-6), (date, window, symbol, k, size, side)
        checked += 1
    assert checked == len(ks)


def test_real_walk_costs_rise_with_order_size_and_single_venue_never_beats_all_venues():
    date, window, symbol = _real_cases()[0]
    excl, _ = ana.load_exclusions()
    bk = ana.load_window_books(date, window, excl)[symbol]
    ana.drop_self_crossed(bk)
    bb, ba = ana.best_prices(bk["bid_px"][:, :, 0], bk["ask_px"][:, :, 0])
    ok = np.flatnonzero(ana.nbbo_status(bb, ba) == 0)
    mid = ((bb + ba) / 2)[ok]
    px, sz = bk["ask_px"][:, ok], bk["ask_sz"][:, ok]
    all_cost, all_exh = ana.walk_costs(px, sz, mid, ana.SIZES, "ask")
    for i in range(len(ana.SIZES) - 1):                                           # monotone in size where both are filled
        both = np.isfinite(all_cost[i]) & np.isfinite(all_cost[i + 1])
        assert (all_cost[i + 1][both] >= all_cost[i][both] - 1e-9).all()
    for vi, name in enumerate(bk["venues"]):
        one_cost, one_exh = ana.walk_costs(px[[vi]], sz[[vi]], mid, ana.SIZES, "ask")
        both = np.isfinite(all_cost) & np.isfinite(one_cost)
        assert (one_cost[both] >= all_cost[both] - 1e-9).all(), name               # more venues can only help the buyer
        assert (all_exh <= one_exh).all(), name                                    # and can only reduce 'not fillable'


# =================================================================== 3. volume bookkeeping
def _bars(sym, volume, minute="09:30", date="2024-05-01"):
    return pd.DataFrame({"symbol": [sym], "minute": [pd.Timestamp(f"{date} {minute}", tz="America/New_York")],
                         "open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0], "volume": [volume], "n_trades": [1]})


def test_nyse_national_is_an_expected_venue_only_from_2023_03_28():
    assert "XCIS" in ana.VENUE_ORDER and ana.VENUE_LABEL["XCIS"] == "NYSE National" and ana.VENUE_GROUP["XCIS"] == "Other lit"
    assert "XCIS" not in ana.expected_venues("2023-03-27") and "XCIS" in ana.expected_venues("2023-03-28")
    assert len(ana.expected_venues("2023-03-27")) == 10 and len(ana.expected_venues("2023-03-28")) == 15


def test_trade_volume_is_complete_only_when_every_expected_venue_file_exists(tmp_path, monkeypatch):
    day = "2024-05-01"
    monkeypatch.setattr(ana, "TRADES_DIR", tmp_path)
    (tmp_path / day).mkdir()
    for v in ana.expected_venues(day):
        _bars("MGM", 100).to_parquet(tmp_path / day / f"{v}_1m.parquet", index=False)
    vs = ana.read_volume_stats(day, set())
    assert vs["_meta"]["complete"] and vs["MGM"]["lit_rth"] == 100 * 15           # 15 venues, NYSE National included
    assert vs["MGM"]["by_venue"]["XCIS"] == 100
    (tmp_path / day / "XCIS_1m.parquet").unlink()                                   # the top-up file is missing
    vs2 = ana.read_volume_stats(day, set())
    assert not vs2["_meta"]["complete"] and vs2["MGM"]["lit_rth"] == 100 * 14
    # a Databento-degraded day is never complete
    _bars("MGM", 100).to_parquet(tmp_path / day / "XCIS_1m.parquet", index=False)
    assert not ana.read_volume_stats(day, {(day, "BATS")})["_meta"]["complete"]


def test_listing_venue_late_closing_bars_count_but_other_venues_after_hours_do_not(tmp_path, monkeypatch):
    day = "2024-05-01"
    monkeypatch.setattr(ana, "TRADES_DIR", tmp_path)
    (tmp_path / day).mkdir()
    for v in ana.expected_venues(day):
        parts = [_bars("MGM", 100), _bars("MGM", 50, minute="16:03")]              # MGM is NYSE-listed: only XNYS' 16:03 bar is the cross
        pd.concat(parts).to_parquet(tmp_path / day / f"{v}_1m.parquet", index=False)
    vs = ana.read_volume_stats(day, set())["MGM"]
    assert vs["late_listing"] == 50 and vs["by_venue"]["XNYS"] == 150 and vs["by_venue"]["XNAS"] == 100
    assert vs["lit_rth"] == 100 * 15 + 50


def _daily_row(**kw):
    base = {"date": "2024-05-01", "symbol": "MGM", "year": 2024, "period": "dev", "vol_complete": True, "yf_volume": 1000.0,
            "lit_rth_shares": 700.0, "lit_fh_shares": 140.0, "lit_lh_shares": 200.0, "fh_price": 10.0, "lh_price": 10.0,
            "close_cross_shares": 100.0, "close_cross_price": 10.0, "open_cross_shares": 20.0, "open_cross_price": 10.0,
            "first_bar_listing_shares": 40.0, "close_imb_paired_shares": 80.0}
    base.update({f"vol_{v}": 0.0 for v in ana.VENUE_ORDER})
    base["vol_XNAS"], base["vol_XNYS"], base["vol_XCIS"] = 300.0, 399.0, 1.0
    base.update(kw)
    return base


def test_venue_shares_offexchange_residual_and_hour_estimates_are_plain_arithmetic():
    d = ana.add_volume_shares(pd.DataFrame([_daily_row()])).iloc[0]
    assert d["share_XNAS"] == pytest.approx(0.30) and d["share_XCIS"] == pytest.approx(0.001)
    assert d["share_lit"] == pytest.approx(0.70) and d["share_offex_residual"] == pytest.approx(0.30)
    assert d["share_lit"] + d["share_offex_residual"] == pytest.approx(1.0)
    # continuous lit = 700 - 100 closing - 20 opening cross; continuous consolidated = 1000 - 120;
    # first hour = (140-20)/580*880 + 20 ; last hour = (200-100)/580*880 + 100
    assert d["fh_cons_shares_est"] == pytest.approx(120 / 580 * 880 + 20) and d["lh_cons_shares_est"] == pytest.approx(100 / 580 * 880 + 100)
    assert d["close_cross_frac_of_day"] == pytest.approx(0.10) and d["open_cross_frac_of_day"] == pytest.approx(0.02)
    assert d["open_cross_ratio_to_first_bar"] == pytest.approx(0.5) and d["close_print_vs_imb_ratio"] == pytest.approx(1.25)
    # an incomplete day gets no share at all (it would overstate the off-exchange residual)
    inc = ana.add_volume_shares(pd.DataFrame([_daily_row(vol_complete=False)])).iloc[0]
    assert np.isnan(inc["share_lit"]) and np.isnan(inc["share_XNAS"])


def test_closing_cross_is_the_biggest_same_timestamp_cluster_after_16_00():
    t = pd.Timestamp("2024-05-01 16:00:00.4", tz="America/New_York")
    small = pd.Timestamp("2024-05-01 16:00:07", tz="America/New_York")
    df = pd.DataFrame({"ts_event": [t, t, t, small, small], "symbol": ["WYNN"] * 5, "price": [90.0, 90.0, 90.0, 90.1, 90.2],
                       "size": [1000, 2000, 3000, 100, 100], "side": ["N"] * 5, "flags": [0] * 5})
    cc = ana.closing_cross({"XNAS": df}, "2024-05-01", "WYNN")
    assert cc["shares"] == 6000 and cc["n_prints"] == 3 and cc["price"] == pytest.approx(90.0)
    assert cc["seconds_after_16"] == pytest.approx(0.4)


# =================================================================== 4. D20 / D40
def test_development_groups_never_contain_a_2025_or_2026_day():
    plan = ana.load_plan()
    assert (plan[plan["period"] == "dev"]["date"] <= "2024-12-31").all() and (plan[plan["period"] == "post_dev"]["date"] > "2024-12-31").all()
    for gtype, gval, dates in ana.build_groups(plan):
        if gtype in ("all_dev",) or (gtype == "day_type" and gval in ("entry", "exit", "random_dev")):
            assert max(dates) <= "2024-12-31", (gtype, gval)
        if gtype == "post_dev" or gval == "current_snapshot":
            assert min(dates) > "2024-12-31", (gtype, gval)
    n_post = int((plan["period"] == "post_dev").sum())
    assert n_post == 24, "D40: 4 January-2025 days + 20 days in 2026-06..09 are description only"


def test_multivenue_half_spread_table_uses_development_days_only():
    rows = []
    for d, p, q in (("2023-05-01", "dev", 2.0), ("2024-05-01", "dev", 4.0), ("2026-07-01", "post_dev", 999.0)):
        for s in ana.SYMBOLS:
            rows.append({"date": d, "symbol": s, "period": p, "qhs_open_bps": q, "qhs_close_bps": q / 2, "qhs_fh_bps": q, "eff_eff_bps_sizew": q / 4})
    t = ana.half_spread_multivenue(pd.DataFrame(rows))
    assert list(t["symbol"]) == ana.SYMBOLS and (t["last_day"] <= "2024-12-31").all() and (t["n_days"] == 2).all()
    assert (t["quoted_open_bps"] == 3.0).all() and (t["quoted_close_bps"] == 1.5).all() and (t["half_spread_bps"] == 2.25).all()
    # the layout matches data/half_spread.csv so Step 3 can load it
    assert {"symbol", "half_spread_bps"} <= set(t.columns)
    with pytest.raises(AssertionError):                                          # a 2025+ day mislabeled 'dev' is caught
        ana.half_spread_multivenue(pd.DataFrame([{"date": "2025-02-03", "symbol": "MGM", "period": "dev", "qhs_open_bps": 1.0,
                                                  "qhs_close_bps": 1.0, "qhs_fh_bps": 1.0, "eff_eff_bps_sizew": 1.0}]))


# =================================================================== 5. the finished outputs
NEED = ["liquidity_daily_detail.csv", "liquidity_quoted_spread.csv", "liquidity_depth.csv", "liquidity_depth_by_venue.csv",
        "liquidity_walk_the_book.csv", "liquidity_venue_shares.csv", "liquidity_auctions.csv", "liquidity_cost_model_check.csv",
        "liquidity_deployable.csv", "liquidity_deployable_strategy.csv", "liquidity_profile.csv", "liquidity_data_coverage.csv",
        "liquidity_auction_checks.csv", "liquidity_half_spread_multivenue.csv", "liquidity_capacity_daily.csv",
        "liquidity_deployable_limits.csv"]


def _need_outputs():
    if not all((TABLES / f).exists() for f in NEED) or not STUDY.exists():
        pytest.skip("the study has not been run yet")


def test_all_tables_plots_and_the_report_exist():
    _need_outputs()
    for f in NEED:
        assert len(pd.read_csv(TABLES / f)) > 0, f
    plots = sorted(p.name for p in PLOTS.glob("liquidity_*.png"))
    assert len(plots) >= 5, plots
    md = STUDY.read_text(encoding="utf-8")
    for must in ("Caveats", "References", "Deployable", "NYSE National", "XCIS", "D40", "cost model"):
        assert must.lower() in md.lower(), must


def test_daily_detail_has_one_row_per_day_and_name_and_dev_only_cost_input():
    _need_outputs()
    daily = pd.read_csv(TABLES / "liquidity_daily_detail.csv", dtype={"date": str})
    plan = pd.read_csv(PLAN_CSV, dtype=str)
    assert len(daily) == 4 * plan["date"].nunique() and not daily.duplicated(["date", "symbol"]).any()
    hs = pd.read_csv(TABLES / "liquidity_half_spread_multivenue.csv", dtype=str)
    assert (hs["last_day"] <= "2024-12-31").all()
    assert (DATA / "liquidity" / "half_spread_multivenue.csv").exists()
    dev = daily[daily["period"] == "dev"]
    assert dev["date"].max() <= "2024-12-31"
    # sanity of the economics: spreads in the single digits of bps, shares between 0 and 1, lit share well above half
    assert dev["qhs_open_bps"].median() < 30 and dev["qhs_close_bps"].median() < 15
    ok = dev["share_lit"].dropna()
    assert len(ok) > 100 and 0.45 < ok.median() < 0.95 and (ok > 0).all()


def test_xcis_is_in_the_lit_volume_on_2023_plus_days():
    _need_outputs()
    daily = pd.read_csv(TABLES / "liquidity_daily_detail.csv", dtype={"date": str})
    late = daily[(daily["date"] >= "2023-03-28") & daily["share_lit"].notna()]
    early = daily[daily["date"] < "2023-03-28"]
    assert len(late) > 0 and (late["vol_XCIS"] >= 0).all() and late["vol_XCIS"].sum() > 0
    assert early["vol_XCIS"].fillna(0).sum() == 0
    assert (late["share_XCIS"] < 0.05).all()                                      # NYSE National is a very small venue


def test_markdown_numbers_equal_table_numbers():
    _need_outputs()
    md = STUDY.read_text(encoding="utf-8")
    qs = pd.read_csv(TABLES / "liquidity_quoted_spread.csv")
    row = qs[(qs["group_type"] == "all_dev") & (qs["symbol"] == "MGM")].iloc[0]
    # section 1.1 table row for MGM: | MGM | NYSE | quoted 09:30 | round-lot | first hour | close | effective | model |
    line = next(l for l in md.splitlines() if l.startswith("| MGM | NYSE |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert float(cells[2]) == pytest.approx(round(row["qhs_open_bps_median"], 1), abs=0.051)
    assert float(cells[5]) == pytest.approx(round(row["qhs_close_bps_median"], 2), abs=0.0051)
    plan = pd.read_csv(PLAN_CSV, dtype=str)
    n_dev = plan[plan["date"] <= "2024-12-31"]["date"].nunique()
    assert f"{n_dev} development days" in md
    spend = pd.read_csv(RAW_DB / "spend_log.csv")
    job = spend[spend["request"].str.match(r"^(book|trades|imbalance) ")]["cost"].sum()
    m = re.search(r"Databento spend of the whole pull: \*\*\$([0-9.]+)\*\*", md)
    assert m and float(m.group(1)) == pytest.approx(job, abs=0.006)


def test_deployable_strategy_size_is_recomputed_from_the_daily_capacities():
    _need_outputs()
    strat = pd.read_csv(TABLES / "liquidity_deployable_strategy.csv")
    cap = pd.read_csv(TABLES / "liquidity_capacity_daily.csv", dtype={"date": str})
    assert set(strat["binding_name"]) <= set(ana.SYMBOLS)
    dev = cap[cap["date"] <= "2024-12-31"]
    for crit in [c for c in cap.columns if c.startswith(("plan_", "entry_", "exit_"))]:
        r = strat[(strat["group_type"] == "all_dev") & (strat["criterion"] == crit)]
        if r.empty:
            continue
        wide = dev.pivot(index="date", columns="symbol", values=crit).reindex(columns=ana.SYMBOLS).dropna()
        want = wide.min(axis=1) / 0.5                                          # two names per side, each carries half
        assert int(r["n_days"].iloc[0]) == len(wide), crit
        assert r["max_strategy_per_side_usd_median"].iloc[0] == pytest.approx(want.median(), rel=1e-4), crit
        assert r["binding_name"].iloc[0] == wide.idxmin(axis=1).value_counts().index[0], crit


def test_step4_finder_sees_only_the_development_only_limits_file():
    """src/step4_metrics.find_liquidity_limit() (written before this study existed) globs results/tables/liquidity_deployable*.csv and
    takes the first numeric column whose name contains 'deployable' / 'max_notional' / 'capacity_limit'.  Only the tiny limits file
    (development days, one row per execution plan) may match - the big tables mix groups and the 2025-26 days (decision D40)."""
    _need_outputs()
    tokens = ("deployable", "max_notional", "capacity_limit")
    matching = []
    for path in sorted(TABLES.glob("liquidity_deployable*.csv")):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if any(tok in c.lower() for tok in tokens) and pd.api.types.is_numeric_dtype(df[c])]
        if cols:
            matching.append((path.name, cols[0], float(df[cols[0]].min())))
    assert [m[0] for m in matching] == ["liquidity_deployable_limits.csv"], matching
    limits = pd.read_csv(TABLES / "liquidity_deployable_limits.csv")
    assert set(limits["rule"]) == {"auction", "patient", "immediate_10bps", "immediate_25bps"} and (limits["n_days"] > 20).all()
    assert (limits["sample"] == "development days 2018-2024").all()
    strat = pd.read_csv(TABLES / "liquidity_deployable_strategy.csv")
    for _, r in limits.iterrows():                                                # same numbers as the big table, nothing new
        big = strat[(strat["group_type"] == "all_dev") & (strat["criterion"] == f"plan_{r['rule']}")].iloc[0]
        assert r["deployable_usd_per_side_median"] == pytest.approx(big["max_strategy_per_side_usd_median"], rel=1e-5)
    try:
        from src.step4_metrics import find_liquidity_limit
    except Exception:                                                              # that module belongs to another job: never fail on it
        return
    got = find_liquidity_limit(TABLES)
    assert got is not None and got["path"].endswith("liquidity_deployable_limits.csv")
    plans = limits.set_index("rule")["deployable_usd_per_side_median"]
    assert got["by_plan"] == pytest.approx(plans.to_dict(), rel=1e-5)              # alternatives, not limits that all hold
    assert got["limit_usd"] == pytest.approx(plans.max(), rel=1e-5)


def test_walk_table_cell_needs_both_sides_filled_often_enough():
    rows = [{"group_type": "all_dev", "symbol": "MGM", "when": "09:30-09:31", "book": "all venues", "side": side, "order_usd": 500_000,
             "cost_bps_median": cost, "exhausted_share": exh, "n_filled": nf}
            for side, cost, exh, nf in (("buy", 2.0, 0.1, 100), ("sell", 4.0, 0.3, 100))]
    wk = pd.DataFrame(rows)
    assert ana.walk_text(wk, "all_dev", "MGM", "09:30-09:31", "all venues", 500_000) == "3.0 (20%)"      # average of the two sides
    wk.loc[wk["side"] == "sell", "n_filled"] = 5                                                            # one side almost never fills
    assert ana.walk_text(wk, "all_dev", "MGM", "09:30-09:31", "all venues", 500_000) == "n/a (20%)"
    assert ana.walk_text(wk, "all_dev", "WYNN", "09:30-09:31", "all venues", 500_000).startswith("n/a")      # no such row at all


def test_single_venue_mode_is_skipped_when_the_venue_has_no_record_of_the_name():
    """NYSE has no WYNN / RRR book before about 2019-11: that day must not count as 'NYSE-only book exhausted'."""
    venues = [{"bid": [(9.99, 500)], "ask": [(10.01, 500)]}, {"bid": [(9.98, 500)], "ask": [(10.02, 500)]}]
    a = arrays(venues)
    bk = {"venues": ["XNAS", "XNYS"], "has_symbol": np.array([True, False]), **a}
    mid = np.array([10.0])
    out = ana.depth_walk_block(bk, mid, np.array([0]))
    assert {m for m, _ in out["walk"]} == {"multi", "XNAS"}
    bk["has_symbol"] = np.array([True, True])
    out2 = ana.depth_walk_block(bk, mid, np.array([0]))
    assert {m for m, _ in out2["walk"]} == {"multi", "XNAS", "XNYS"}
