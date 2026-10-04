"""
Look-ahead audit, lens "canary_harness" (results/lookahead_audit/canary_harness.md).

FUTURE-PERTURBATION CANARIES on the REAL project files, run in memory (no source or data file is
written; perturbed copies of input CSVs go to pytest's tmp_path only).

The idea, for a cut time T: scramble every input value that was NOT yet public at T (or every
price printed after T), re-run the real code, and check that every output decided at or before T
is bit-for-bit unchanged. If a decision made at T moves when only post-T information moved, that
decision used post-T information - a look-ahead - whatever the code's own `__public` stamps say.

Cuts: T in {2018-06-30, 2020-12-31, 2023-06-30} (end of day, ET), as the audit brief asks, plus
mid-month / per-decision ("dense") cuts. Month-end cuts alone are BLIND to leaks that live inside a
month (a decision on the 1st that uses a value published on the 20th of the SAME month): both
dates fall on the same side of every month-end cut. The dense cuts (T = each trade's own info_ts)
close that gap.

Public-time ORACLE for data/model_data.csv columns (independent of the code under test; the rules
are HANDOFF.md's timing table + docs/DECISIONS.md D3):
  OPSNET columns                    -> opsnet_public(t) 17:00 ET (D3: time of day unknown)
  pure TFMSC columns                -> tfmsc_live_public(t) 09:30 ET (the labelled live-ADS-B
                                       assumption; already-known limitation, taken as given here)
  TFMSC minus OPSNET-national mixes  -> the LATER of the two (longrange_/bizjet_excess_natl)
  NGCB columns, hold_luck            -> ngcb_public(t) 17:00 ET; exp_bacc_hold -> ngcb_public(t-1)
  calendar flags (cny/covid)         -> not perturbed (covid_flag's hindsight end is already known)
Daily price bars dated D are treated as public at 16:00 ET on D; factor values (data/
factors_monthly.csv) and casino-jet-index values at 17:00 ET on their own `__public` date (D3).

Normal tests confirm properties that hold today. Tests marked
xfail(strict=True, reason="LA-canary_harness-<n>: ...") demonstrate a finding: they fail on purpose
today, and once the owning job fixes the finding they "pass unexpectedly" and turn the suite red -
the fixer then removes the marker.

Run:  python -m pytest tests/test_lookahead_canaries.py -q        (~5-6 min, one process, < 2 GB)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, RAW_DB, TZ

MD_PATH = DATA / "model_data.csv"
FACTORS_PATH = DATA / "factors_monthly.csv"
PX_PATH = DATA / "ohlcv_daily.csv"

pytestmark = pytest.mark.skipif(
    not (MD_PATH.exists() and FACTORS_PATH.exists() and PX_PATH.exists()),
    reason="needs the real data/ files (model_data, factors_monthly, ohlcv_daily)",
)

CUTS = ["2018-06-30", "2020-12-31", "2023-06-30"]
MID_MONTH_CUTS = ["2018-06-10 12:00", "2023-06-10 12:00"]
PRIMARY_KEYS = ("A", "B_live", "C20")

# ----------------------------------------------------------------------------- public-time oracle
OPSNET_COLS = ["vegas_partial_month", "vegas_private", "vegas_yoy", "natl_ex_vegas_private",
               "natl_control_yoy", "excess_natl", "tebpbi_private", "tebpbi_control_yoy", "excess_tebpbi"]
TFMSC_COLS = ["bizjet_ops", "longrange_ops", "lr_share", "lr_share_chg", "longrange_yoy", "bizjet_yoy",
              "foreign_arrivals_total", "foreign_bizjet_arrivals", "foreign_longrange_arrivals"]
MIXED_COLS = ["longrange_excess_natl", "bizjet_excess_natl"]     # TFMSC Vegas YoY - OPSNET national YoY
NGCB_COLS = ["bacc_handle", "bacc_win", "bacc_hold", "slot_handle", "slot_win", "nonbacc_table_handle",
             "strip_total_win", "bacc_handle_yoy", "bacc_win_yoy", "slot_handle_yoy", "slot_win_yoy",
             "nonbacc_table_handle_yoy", "strip_total_win_yoy", "hold_luck", "luck_dollars_k"]
RELEASE_COLS = ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public")


def _at(dates: pd.Series, hhmm: str) -> pd.Series:
    """Date series -> tz-aware ET timestamps at hh:mm (NaT stays NaT)."""
    d = pd.to_datetime(dates)
    return pd.to_datetime(d.dt.strftime("%Y-%m-%d") + " " + hhmm, errors="coerce").dt.tz_localize(TZ)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)


def model_data_public_ts(md: pd.DataFrame) -> dict:
    """{column: tz-aware public timestamp per row} from the oracle in the module docstring."""
    ops = _at(md["opsnet_public"], "17:00")
    live = _at(md["tfmsc_live_public"], "09:30")
    ngcb = _at(md["ngcb_public"], "17:00")
    out = {c: ops for c in OPSNET_COLS}
    out.update({c: live for c in TFMSC_COLS})
    out.update({c: pd.concat([ops, live], axis=1).max(axis=1) for c in MIXED_COLS})
    out.update({c: ngcb for c in NGCB_COLS})
    out["exp_bacc_hold"] = ngcb.shift(1)          # mean of bacc_hold over t-12..t-1
    return out


def _scramble(rng, s: pd.Series, mask: pd.Series) -> pd.Series:
    """Values under `mask` -> -3x + big noise (changes sign, scale and rank); others untouched."""
    sd = float(s.std()) or 1.0
    out = s.astype(float).copy()
    out[mask] = -3.0 * out[mask] + rng.normal(0.0, 5.0 * sd, int(mask.sum()))
    return out


def perturb_model_data(md_raw: pd.DataFrame, T, seed: int = 0, cols=None) -> pd.DataFrame:
    """Copy of model_data.csv (raw strings kept for the date columns) with every value whose
    oracle public time is > T scrambled. `cols` limits which columns are touched."""
    T = _ts(T)
    rng = np.random.default_rng(seed)
    pub = model_data_public_ts(md_raw)
    md = md_raw.copy()
    for c, p in pub.items():
        if cols is not None and c not in cols:
            continue
        mask = (p > T) & md[c].notna()
        md[c] = _scramble(rng, md[c], mask)
    return md


@pytest.fixture(scope="module")
def md_raw():
    return pd.read_csv(MD_PATH)


# ======================================================================== (a) factors.as_of canary
@pytest.fixture(scope="module")
def factors_df():
    from src.lib import factors
    return factors._load().copy()


def _perturbed_factors(df: pd.DataFrame, public_after) -> pd.DataFrame:
    """Scramble every factor value whose own `__public` stamp is in `public_after` (a callable
    pub_series -> bool mask)."""
    rng = np.random.default_rng(7)
    out = df.copy()
    for c in [c for c in df.columns if c != "month" and not c.endswith("__public")]:
        pc = c + "__public"
        if pc not in df.columns:
            continue
        mask = public_after(df[pc]) & df[c].notna()
        if mask.any():
            out[c] = _scramble(rng, pd.to_numeric(df[c], errors="coerce"), mask)
    return out


@pytest.mark.parametrize("cut", CUTS)
def test_factors_as_of_unchanged_when_values_published_after_T_are_scrambled(cut, factors_df, monkeypatch):
    from src.lib import factors
    T = pd.Timestamp(cut)
    expected = factors.as_of(T)
    perturbed = _perturbed_factors(factors_df, lambda p: p > T)
    n_scrambled = int(sum(((factors_df[c] > T) & factors_df[c[:-8]].notna()).sum()
                          for c in factors_df.columns if c.endswith("__public")))
    assert n_scrambled > 1000            # the canary really moved a lot of future values
    monkeypatch.setattr(factors, "_load", lambda: perturbed)
    got = factors.as_of(T)
    pd.testing.assert_series_equal(expected, got)


@pytest.mark.parametrize("cut", CUTS)
def test_factors_as_of_unchanged_when_values_published_after_T_are_deleted(cut, factors_df, monkeypatch):
    """Survivorship-style canary: values that do not exist yet at T (blanked) must not matter either."""
    from src.lib import factors
    T = pd.Timestamp(cut)
    expected = factors.as_of(T)
    blanked = factors_df.copy()
    for c in [c for c in factors_df.columns if c.endswith("__public")]:
        blanked.loc[factors_df[c] > T, c[:-8]] = np.nan
    monkeypatch.setattr(factors, "_load", lambda: blanked)
    pd.testing.assert_series_equal(expected, factors.as_of(T))


# FX-E4 fixed by the factor-library job (as_of now uses a strict '<' for date-only stamps): strict xfail
# LA-canary_harness-3 removed.
def test_factors_as_of_follows_D3_on_the_release_day(factors_df, monkeypatch):
    """Minimal reproduction: pick a real factor month published on a weekday D; ask as_of at D 09:30.
    Under D3 that value is public from 17:00, so scrambling it must not change the answer."""
    from src.lib import factors
    col = "mkt_consumer_sentiment"                       # FRED UMCSENT, a real control used by step7
    pc = col + "__public"
    row = factors_df.loc[factors_df[pc].notna() & factors_df[col].notna()].iloc[60]
    D = pd.Timestamp(row[pc]).normalize()
    T = D + pd.Timedelta(hours=9, minutes=30)            # 09:30 on the release day (naive, as as_of wants)
    expected = factors.as_of(T)
    # scramble every value whose D3 public time (its date at 17:00) is after T
    perturbed = _perturbed_factors(factors_df, lambda p: (p + pd.Timedelta(hours=17)) > T)
    monkeypatch.setattr(factors, "_load", lambda: perturbed)
    got = factors.as_of(T)
    assert got[col] == expected[col]


# ===================================================== (b) model_data -> z-scores / sleeve weights
def _decisions(trades_by_key: dict, T) -> set:
    """Every trade decision made at or before T: (key, month, info_ts, weight, z)."""
    T = _ts(T)
    return {
        (k, tr.signal_month, str(tr.info_ts), round(float(tr.weight), 12), round(float(tr.meta["z"]), 12))
        for k, trades in trades_by_key.items() for tr in trades if tr.info_ts <= T
    }


@pytest.fixture(scope="module")
def sleeves_base(md_raw):
    from src.lib import sleeves as S
    trades, _ = S.build_all_sleeves(md_raw)
    return trades


@pytest.mark.parametrize("cut", [c + " 23:59" for c in CUTS])
def test_sleeve_decisions_unchanged_at_month_end_cuts(cut, md_raw, sleeves_base):
    """All six planned sleeves/variants, at the three month-end cuts. Passes today, B_live
    included - which is exactly why month-end cuts are not enough (see the dense tests)."""
    from src.lib import sleeves as S
    pert, _ = S.build_all_sleeves(perturb_model_data(md_raw, cut))
    base_dec, pert_dec = _decisions(sleeves_base, cut), _decisions(pert, cut)
    assert len(base_dec) > 50
    assert base_dec == pert_dec


@pytest.mark.parametrize("cut", MID_MONTH_CUTS)
def test_sleeve_decisions_unchanged_at_mid_month_cuts(cut, md_raw, sleeves_base):
    """Mid-month cuts, ALL six sleeves incl. B_live (D47: its national control enters at its own public date, so the
    LA-canary_harness-1 leak is gone; the old timing is the xfail below)."""
    from src.lib import sleeves as S
    pert, _ = S.build_all_sleeves(perturb_model_data(md_raw, cut))
    assert _decisions(sleeves_base, cut) == _decisions(pert, cut)


_SLEEVE_SPECS = {
    "A": ("build_sleeve_A", {}),
    "B_live": ("build_sleeve_B", {"version": "live", "signal": "longrange_excess_natl"}),
    "B_cons": ("build_sleeve_B", {"version": "conservative", "signal": "longrange_excess_natl"}),
    "B_lrshare": ("build_sleeve_B", {"version": "live", "signal": "lr_share_chg"}),
    "C20": ("build_sleeve_C", {"hold_days": 20}),
    "C5": ("build_sleeve_C", {"hold_days": 5}),
}


def _dense_changed(key, md_raw, sleeves_base) -> list:
    """T = each planned trade's own info_ts: scramble everything public after T, rebuild that
    sleeve, and list the trades whose weight (or existence) moved."""
    from src.lib import sleeves as S
    fn_name, kw = _SLEEVE_SPECS[key]
    fn = getattr(S, fn_name)
    changed = []
    for i, tr in enumerate(sleeves_base[key]):
        pert = fn(perturb_model_data(md_raw, tr.info_ts, seed=i), **kw)
        same = [p for p in pert if p.signal_month == tr.signal_month]
        if not same or same[0].info_ts != tr.info_ts or abs(same[0].weight - tr.weight) > 1e-12:
            changed.append((tr.signal_month, tr.weight, same[0].weight if same else None))
    return changed


@pytest.mark.parametrize("key", ["A", "C20", "B_cons", "B_lrshare", "C5", "B_live"])
def test_dense_canary_every_trade_ignores_inputs_published_after_its_own_info_ts(key, md_raw, sleeves_base):
    """FX-E1 / D47: B_live is in the list now (it was the strict xfail LA-canary_harness-1)."""
    assert _dense_changed(key, md_raw, sleeves_base) == []


def test_B_live_minimal_reproduction_is_fixed(md_raw, sleeves_base):
    """Scrambling ONLY 2018-05's national control (OPSNET public 2018-06-20 17:00) no longer moves the B_live 2018-05
    trade decided 2018-06-01 09:30: the live signal uses the latest PUBLISHED control (2018-04)."""
    from src.lib import sleeves as S
    base = {t.signal_month: t for t in sleeves_base["B_live"]}["2018-05"]
    md = md_raw.copy()
    row = md["month"] == "2018-05"
    md["natl_control_yoy"] = md["natl_control_yoy"].astype(float)
    md.loc[row, "natl_control_yoy"] = md.loc[row, "natl_control_yoy"] + 0.25
    pert = {t.signal_month: t for t in S.build_sleeve_B(md, version="live")}["2018-05"]
    assert pert.info_ts == base.info_ts == pd.Timestamp("2018-06-01 09:30", tz=TZ)
    assert pert.weight == base.weight and base.meta["control_month"] == "2018-04"


@pytest.mark.xfail(strict=True, reason=(
    "DISCLOSED VARIANT (control_timing='as_implemented', D47): the old B_live reads the national control of month t "
    "11-21 days before it was published - scrambling only 2018-05's control moves the trade decided 2018-06-01 09:30. "
    "This is the leak that was fixed in the primary; the variant keeps it on purpose."))
def test_B_live_as_implemented_variant_still_leaks_by_design(md_raw, sleeves_base):
    from src.lib import sleeves as S
    kw = dict(version="live", params={"control_timing": "as_implemented"})
    base = {t.signal_month: t for t in S.build_sleeve_B(md_raw, **kw)}["2018-05"]
    md = md_raw.copy()
    row = md["month"] == "2018-05"
    md["longrange_excess_natl"] = md["longrange_excess_natl"].astype(float)
    md.loc[row, "longrange_excess_natl"] = md.loc[row, "longrange_yoy"] - (md.loc[row, "natl_control_yoy"] + 0.25)
    pert = {t.signal_month: t for t in S.build_sleeve_B(md, **kw)}["2018-05"]
    assert pert.weight == base.weight


def test_future_release_dates_do_not_change_past_decisions(md_raw, sleeves_base):
    """Release DATES that lie after T (a later NGCB/OPSNET/TFMSC publication) are shifted 3 days
    later; every decision taken at or before T must keep its month, time and weight."""
    from src.lib import sleeves as S
    T = _ts("2020-12-31 23:59")
    md = md_raw.copy()
    for c in RELEASE_COLS:
        d = pd.to_datetime(md[c])
        later = _at(d, "00:00") > T
        md.loc[later, c] = (d[later] + pd.Timedelta(days=3)).dt.strftime("%Y-%m-%d")
    pert, _ = S.build_all_sleeves(md)
    strip = lambda s: {x[:4] for x in s}   # noqa: E731 -- (key, month, info_ts, weight)
    assert strip(_decisions(sleeves_base, T)) == strip(_decisions(pert, T))


# ============================================================== (c) engine: prices after T
ENGINE_SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]
_PX_COLS = ["open", "high", "low", "close", "adj_close", "volume", "dollar_volume"]


@pytest.fixture(scope="module")
def engine_inputs(md_raw):
    from src.lib import sleeves as S
    from src.lib.costs import CostModel, load_half_spreads
    from src.lib.engine import LegSpec
    trades = (S.build_sleeve_A(md_raw) + S.build_sleeve_B(md_raw, version="live")
              + S.build_sleeve_C(md_raw, hold_days=20))
    daily = pd.read_csv(PX_PATH, parse_dates=["date"])
    daily = daily[daily["ticker"].isin(ENGINE_SYMS)].reset_index(drop=True)
    minute = {}
    for s in ENGINE_SYMS:
        p = RAW_DB / "ohlcv-1m" / f"{s}.parquet"
        if p.exists():
            minute[s] = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "volume", "rth"])
    legs = {"dollar_RRR_BYD": LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar"),
            "beta_SPY": LegSpec(["MGM", "WYNN"], ["SPY"], "beta")}
    return dict(trades=trades, daily=daily, minute=minute, legs=legs,
                costs=CostModel(half_spread_bps=load_half_spreads()))


def _run(inp, daily, minute, legs_key, trades=None):
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    return run_trades(trades if trades is not None else inp["trades"], inp["legs"][legs_key],
                      PriceStore(daily=daily, minute=minute), inp["costs"])


@pytest.fixture(scope="module")
def engine_base(engine_inputs):
    return {k: _run(engine_inputs, engine_inputs["daily"], engine_inputs["minute"], k)
            for k in engine_inputs["legs"]}


def _perturb_prices_after(inp, T: pd.Timestamp, seed=0):
    """Every daily bar dated after T and every 1-minute bar on a date after T scaled by U(0.5,1.5)."""
    rng = np.random.default_rng(seed)
    d = inp["daily"].copy()
    m = d["date"] > T
    for c in _PX_COLS:
        if c in d:
            d[c] = d[c].astype(float)
            d.loc[m, c] = d.loc[m, c] * rng.uniform(0.5, 1.5, int(m.sum()))
    mins = {}
    for s, df in inp["minute"].items():
        df = df.copy()
        day = pd.to_datetime(df["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
        mm = (day > T).to_numpy()
        for c in ("open", "high", "low", "close"):
            df[c] = df[c].astype(float)
            df.loc[mm, c] = df.loc[mm, c] * rng.uniform(0.5, 1.5, int(mm.sum()))
        mins[s] = df
    return d, mins


@pytest.mark.parametrize("cut", CUTS)
def test_engine_trades_closed_by_T_and_daily_pnl_to_T_unchanged(cut, engine_inputs, engine_base):
    T = pd.Timestamp(cut)
    d, mins = _perturb_prices_after(engine_inputs, T)
    for legs_key, base in engine_base.items():
        pert = _run(engine_inputs, d, mins, legs_key)
        bt, pt = base.trades.reset_index(drop=True), pert.trades.reset_index(drop=True)
        closed = bt["d1"] <= T
        assert closed.sum() >= 30
        pd.testing.assert_frame_equal(bt[closed], pt[closed])
        # trades still open at T: fill, dates, hedge ratio and the whole cost (sigma/ADV strictly
        # before d0) are fixed at entry and must not move either
        open_ = (bt["d0"] <= T) & ~closed
        cols = ["entry_ts", "d0", "d1", "hedge_ratio", "cost_ret", "fill_source", "skipped_reason"]
        pd.testing.assert_frame_equal(bt.loc[open_, cols], pt.loc[open_, cols])
        # the canary bites: later trades did move
        assert ((bt["d0"] > T) & (bt["gross_ret"] != pt["gross_ret"])).sum() > 0
        bd = base.daily[base.daily.index <= T]
        pd.testing.assert_frame_equal(bd, pert.daily.loc[bd.index])


def test_engine_hedge_ratio_and_costs_ignore_prices_from_d0_on(engine_inputs, engine_base):
    """Dense, per trade: scramble close/adj_close/volume/dollar_volume on every session >= d0
    (leave the opens and 1-minute bars that make the fill). Beta and sigma/ADV are 'strictly
    before d0', so hedge_ratio and cost_ret must not move."""
    inp = engine_inputs
    rng = np.random.default_rng(3)
    bt = engine_base["beta_SPY"].trades
    sample = bt[bt["skipped_reason"] == ""].iloc[::12]
    assert len(sample) >= 10
    for idx, row in sample.iterrows():
        tr = inp["trades"][idx]
        d = inp["daily"].copy()
        m = d["date"] >= row["d0"]
        for c in ("high", "low", "close", "adj_close", "volume", "dollar_volume"):
            d[c] = d[c].astype(float)
            d.loc[m, c] = d.loc[m, c] * rng.uniform(0.5, 1.5, int(m.sum()))
        for legs_key in ("beta_SPY", "dollar_RRR_BYD"):
            b = engine_base[legs_key].trades.loc[idx]
            p = _run(inp, d, inp["minute"], legs_key, trades=[tr]).trades.iloc[0]
            assert (p["d0"], p["entry_ts"], p["hedge_ratio"]) == (b["d0"], b["entry_ts"], b["hedge_ratio"])
            assert p["cost_ret"] == b["cost_ret"]


# ============================================================== (d) ML features (step7_features)
@pytest.fixture(scope="module")
def feature_inputs():
    from src import step7_features as F
    md = pd.read_csv(MD_PATH)
    px = pd.read_csv(PX_PATH, parse_dates=["date"])
    px = px[px["ticker"].isin(F.PRICE_TICKERS)].reset_index(drop=True)
    fac = pd.read_csv(FACTORS_PATH)
    # only the 5 control columns build_features reads (identical result, ~10x faster than 209 cols)
    fac = fac[["month"] + [c for s in F.CONTROL_FACTORS.values() for c in (s, s + "__public")]].copy()
    ci = pd.read_csv(F.CASINO_INDEX_CSV) if F.CASINO_INDEX_CSV.exists() else None
    return dict(md=md, px=px, fac=fac, ci=ci)


def _write_inputs(inp: dict, folder, T=None, seed=0) -> dict:
    """Write (optionally perturbed) copies of the four inputs; T=None -> unperturbed."""
    from src import step7_features as F
    rng = np.random.default_rng(seed)
    md, px, fac = inp["md"].copy(), inp["px"].copy(), inp["fac"].copy()
    ci = inp["ci"].copy() if inp["ci"] is not None else None
    if T is not None:
        T = _ts(T)
        md = perturb_model_data(md, T, seed=seed)
        mp = _at(px["date"], "16:00") > T
        for c in _PX_COLS:
            if c in px:
                px[c] = px[c].astype(float)
                px.loc[mp, c] = px.loc[mp, c] * rng.uniform(0.5, 1.5, int(mp.sum()))
        for s in F.CONTROL_FACTORS.values():
            m = (_at(fac[s + "__public"], "17:00") > T) & fac[s].notna()
            fac[s] = _scramble(rng, fac[s], m)
        if ci is not None:
            for c in [c for c in ci.columns if c + "__public" in ci.columns]:
                m = (_at(ci[c + "__public"], "17:00") > T) & ci[c].notna()
                ci[c] = _scramble(rng, ci[c], m)
    paths = {}
    for name, df in (("md", md), ("px", px), ("fac", fac), ("ci", ci)):
        if df is None:
            paths[name] = None
            continue
        p = folder / f"{name}.csv"
        df.to_csv(p, index=False)
        paths[name] = p
    return paths


def _build(paths):
    from src import step7_features as F
    return F.build_features(model_data_path=paths["md"], prices_path=paths["px"],
                            factors_path=paths["fac"], casino_index_path=paths["ci"])


@pytest.fixture(scope="module")
def features_base(feature_inputs, tmp_path_factory):
    return _build(_write_inputs(feature_inputs, tmp_path_factory.mktemp("feat_base")))


def _feature_cuts():
    cuts = [c + " 23:59" for c in CUTS]
    # intraday cuts at the 09:30 decision of 2018-05, 2020-11, 2023-05 (first session after OPSNET)
    cuts += ["2018-06-21 09:30", "2020-12-22 09:30", "2023-06-21 09:30"]
    return cuts


@pytest.mark.parametrize("cut", _feature_cuts())
def test_ml_feature_rows_decided_by_T_unchanged(cut, feature_inputs, features_base, tmp_path):
    T = _ts(cut)
    pert = _build(_write_inputs(feature_inputs, tmp_path, T=T))
    base = features_base
    dec = _at(base["decision_ts"], "09:30")
    rows = dec <= T
    assert rows.sum() >= 25
    cols = [c for c in base.columns if c != "target_proxy"]
    pd.testing.assert_frame_equal(base.loc[rows, cols], pert.loc[rows, cols])
    # the label is allowed to depend on the future only after its own window closes
    done = _at(base["target_end"], "16:00") <= T
    np.testing.assert_array_equal(base.loc[done, "target_proxy"].to_numpy(), pert.loc[done, "target_proxy"].to_numpy())


def test_ml_features_dense_canary_sampled_rows(feature_inputs, features_base, tmp_path):
    """Dense version on every 9th development row: T = that row's own 09:30 decision."""
    base = features_base
    dev_rows = base.index[base["dev_sample"].astype(bool)][::9]
    cols = [c for c in base.columns if c != "target_proxy"]
    for i in dev_rows:
        T = _ts(f"{base.loc[i, 'decision_ts']} 09:30")
        folder = tmp_path / f"r{i}"
        folder.mkdir()
        pert = _build(_write_inputs(feature_inputs, folder, T=T, seed=int(i)))
        pd.testing.assert_series_equal(base.loc[i, cols], pert.loc[i, cols])


# ============================================================== (e) correlation-sweep alignment
# The canary watches the sweep's own ALIGNED arrays: src.lib.sweep._split_half receives, for every
# (signal, target, lag) cell, the exact (x, y, months) the statistics are computed on (after the lag
# shift, COVID mask and the public<=decision gate). It is wrapped (monkeypatch) to record them.
# A subset of signals keeps this fast: the 13 vegas-jets columns (where the stamp question lives)
# plus 6 mkt_* and 6 extra_* factors. Only tradeable targets matter for look-ahead.
SWEEP_TRUE_OPSNET = ["vegas_yoy", "excess_natl", "natl_control_yoy", "excess_tebpbi"]
SWEEP_TRUE_MIXED = ["longrange_excess_natl", "bizjet_excess_natl"]


@pytest.fixture(scope="module")
def sweep_inputs():
    from src import step5_correlation_sweep as S5
    md = S5.load_model_data()
    md_dev = md.loc[md.index <= S5.DEV_END_MONTH]
    xv, pv, cat, _ = S5.build_vegas_jets(md)
    xf, pf, catf, _ = S5.build_factor_library()
    cat.update(catf)
    pick = [c for c in xf.columns if c.startswith("mkt_")][:6] + [c for c in xf.columns if c.startswith("extra_")][:6]
    X = pd.concat([xv, xf[pick]], axis=1)
    X = X.loc[X.index <= S5.DEV_END_MONTH]
    pub = pd.concat([pv, pf[pick]], axis=1).reindex(index=X.index, columns=X.columns)
    X = X.mask(pub.notna() & (pub > S5.DEV_END_TS))                 # same D20 step as step5.main
    yd, ttd = S5.build_descriptive_targets(md_dev)
    px = S5.load_prices()
    yt, dect, ttt = S5.build_tradeable_targets(md_dev, px)
    Y = pd.concat([yd, yt], axis=1)
    dec = pd.DataFrame(index=Y.index)
    for c in yd.columns:
        dec[c] = pd.NaT
    for c in dect.columns:
        dec[c] = dect[c]
    # oracle public DATE per X cell (not the sweep's own stamp): OPSNET-only and TFMSC-minus-OPSNET
    # columns wait for opsnet_public; pure TFMSC keeps the live assumption; factors keep their stamp
    true = pub.copy()
    for c in SWEEP_TRUE_OPSNET:
        true[c] = md["opsnet_public"].reindex(true.index)
    for c in SWEEP_TRUE_MIXED:
        true[c] = pd.concat([md["opsnet_public"], md["tfmsc_live_public"]], axis=1).max(axis=1).reindex(true.index)
    meta = dict(category=cat, target_type={**ttd, **ttt}, public_date=pub, decision_time=dec,
                covid_flag=md["covid_flag"].reindex(X.index.union(Y.index)),
                n_boot=10, n_perm=0, use_gpu=False, n_jobs=1, min_n=12)
    return dict(S5=S5, md_dev=md_dev, X=X, Y=Y, px=px, dec=dec, true=true, meta=meta, tradeable=list(yt.columns))


def _run_sweep(inp, X, Y, monkeypatch):
    from src.lib import sweep as SW
    captured = []
    orig = SW._split_half

    def cap(x, y, months, *a, **k):
        captured.append((x.copy(), months))
        return orig(x, y, months, *a, **k)

    monkeypatch.setattr(SW, "_split_half", cap)
    out = SW.sweep(X, Y, list(inp["S5"].LAGS), inp["meta"])
    monkeypatch.setattr(SW, "_split_half", orig)
    assert len(out) == len(captured)
    return out, captured


@pytest.fixture(scope="module")
def sweep_base(sweep_inputs):
    mp = pytest.MonkeyPatch()
    try:
        return _run_sweep(sweep_inputs, sweep_inputs["X"], sweep_inputs["Y"], mp)
    finally:
        mp.undo()


def _changed_cells_after_perturbing(inp, base, cut, monkeypatch) -> list:
    """Scramble X cells whose ORACLE public date is after T and every price after T (rebuilding
    the tradeable targets from them); return the tradeable cells whose aligned signal series over
    months decided on/before T moved."""
    T = pd.Timestamp(cut)
    rng = np.random.default_rng(11)
    X, true = inp["X"], inp["true"]
    noise = pd.DataFrame(rng.normal(0, 1, X.shape), index=X.index, columns=X.columns) * 5 * X.std()
    Xp = X.mask(true.notna() & (true > T) & X.notna(), -3.0 * X + noise)
    px = inp["px"].astype(float).copy()
    later = px.index > T
    px.loc[later] = px.loc[later] * rng.uniform(0.5, 1.5, px.loc[later].shape)
    yt, _, _ = inp["S5"].build_tradeable_targets(inp["md_dev"], px)
    Yp = inp["Y"].copy()
    for c in yt.columns:
        Yp[c] = yt[c]
    out, cap_p = _run_sweep(inp, Xp, Yp, monkeypatch)
    base_out, cap_b = base
    bad = []
    for (_, r), (xb, mb), (xq, mq) in zip(base_out.iterrows(), cap_b, cap_p):
        if r["target_type"] != "tradeable":
            continue
        d = inp["dec"][r["target"]]
        kb = (d.reindex(mb) <= T).to_numpy()
        kq = (d.reindex(mq) <= T).to_numpy()
        if list(mb[kb]) != list(mq[kq]) or not np.array_equal(xb[kb], xq[kq]):
            bad.append((r["signal"], r["target"], int(r["lag"])))
    return bad


@pytest.mark.parametrize("cut", CUTS)
def test_sweep_aligned_signal_unchanged_when_future_values_and_prices_are_scrambled(cut, sweep_inputs, sweep_base, monkeypatch):
    assert _changed_cells_after_perturbing(sweep_inputs, sweep_base, cut, monkeypatch) == []


@pytest.mark.xfail(strict=True, reason=(
    "LA-canary_harness-2: at T=2024-12-03 the sweep admits X(2024-11) of excess_tebpbi / bizjet_ / "
    "longrange_excess_natl (stamped tfmsc_live 2024-12-02, OPSNET public 2024-12-20) into the lag -1 "
    "hedged_ngcb_window cell decided 2024-12-03 (= LA-faa_flight-2 mis-stamp, 3 observations)"))
def test_sweep_canary_at_a_late_ngcb_release(sweep_inputs, sweep_base, monkeypatch):
    assert _changed_cells_after_perturbing(sweep_inputs, sweep_base, "2024-12-03", monkeypatch) == []


def _oracle_violations(inp, base, same_day: bool) -> list:
    """Dense oracle canary: for EVERY observation the sweep actually used in a tradeable cell, is
    the oracle public date of the signal value strictly before (same_day=True: before or on)
    the target's decision date?"""
    base_out, cap = base
    out = []
    for (_, r), (_x, months) in zip(base_out.iterrows(), cap):
        if r["target_type"] != "tradeable":
            continue
        k = int(r["lag"])
        for m in months:
            src_m = m - k
            tp = inp["true"].at[src_m, r["signal"]] if src_m in inp["true"].index else pd.NaT
            d = inp["dec"].at[m, r["target"]]
            if pd.isna(tp) or tp > d or (same_day and tp == d):
                out.append((r["signal"], r["target"], k, str(m)))
    return out


@pytest.mark.xfail(strict=True, reason=(
    "LA-canary_harness-2: dense oracle - 3 used tradeable observations have a signal value whose "
    "OPSNET leg is public after the target's decision date (all lag -1, hedged_ngcb_window, 2024-10)"))
def test_sweep_every_used_observation_was_public_by_its_decision_date(sweep_inputs, sweep_base):
    assert _oracle_violations(sweep_inputs, sweep_base, same_day=False) == []


@pytest.mark.xfail(strict=True, reason=(
    "LA-canary_harness-4: (= LA-sweep_conf_bot-1, quantified) under D3 a value published on the "
    "decision date itself is not known at that day's close; the sweep's <= gate uses it (636 obs in "
    "this 25-signal subset, 5,416 obs / 141 signals in the full sweep, mostly hedged_next_month lag 0)"))
def test_sweep_every_used_observation_was_public_before_its_decision_day(sweep_inputs, sweep_base):
    assert _oracle_violations(sweep_inputs, sweep_base, same_day=True) == []


# ============================================================== (f) D48 regime / inperson_scaled / D51 half-Kelly
# FX-E7: canaries for the new paths.  Cut T (end of day): every regime / in-person row dated AFTER T is flipped.  An
# entry at the open of session S reads the row dated S-1 (D3), so every trade with entry_session <= T + 1 day must be
# bit-for-bit the same; a trade whose EXIT is on or before T must also keep its exit rule (forced exits read only
# flags that were already usable by then).
REGIME_CUTS = ["2018-06-30", "2020-03-10", "2020-12-31", "2021-09-30", "2022-12-31"]
FLAG_COLUMNS = ["restricted", "restricted_casino_only", "restricted_full", "r3", "r1_closure", "r2_tsa"]


@pytest.fixture(scope="module")
def regime_raw():
    from src.lib import sleeves as S
    return S.load_regime_daily().copy()


def _flip_after(reg: pd.DataFrame, T) -> pd.DataFrame:
    T = pd.Timestamp(T).normalize()
    out = reg.copy()
    later = out.index > T
    for c in FLAG_COLUMNS:
        if c in out.columns:
            out.loc[later, c] = 1 - out.loc[later, c].fillna(0).astype(int)
    return out


def _entry_decisions(trades, T) -> set:
    """(month, info_ts, weight, z, entry_session) of every trade entered at/before the open of T+1 day."""
    lim = pd.Timestamp(T).normalize() + pd.Timedelta(days=1)
    return {(t.signal_month, str(t.info_ts), round(float(t.weight), 12), round(float(t.meta["z"]), 12),
             str(t.meta["entry_session"]))
            for t in trades if pd.Timestamp(t.meta["entry_session"]) <= lim}


@pytest.mark.parametrize("regime", ["policy", "r3", "casino_reopen", "base_effect_guard"])
@pytest.mark.parametrize("cut", REGIME_CUTS)
def test_regime_flags_after_T_do_not_change_entries_up_to_T(regime, cut, md_raw, regime_raw):
    from src.lib import sleeves as S
    pert_reg = _flip_after(regime_raw, cut)
    for build, kw in ((S.build_sleeve_A, {}), (S.build_sleeve_B, {}), (S.build_sleeve_C, {"hold_days": 20})):
        base = build(md_raw, params={"regime": regime}, **kw)
        pert = build(md_raw, params={"regime": regime, "regime_daily": pert_reg}, **kw)
        got, want = _entry_decisions(pert, cut), _entry_decisions(base, cut)
        assert want, (regime, cut, build.__name__)
        assert got == want, (regime, cut, build.__name__)


@pytest.mark.parametrize("regime", ["policy", "r3"])
@pytest.mark.parametrize("cut", ["2020-03-10", "2020-12-31", "2022-12-31"])
def test_forced_exits_read_only_flags_usable_by_the_exit(regime, cut, md_raw, regime_raw):
    from src.lib import sleeves as S
    pert_reg = _flip_after(regime_raw, cut)
    T = pd.Timestamp(cut)
    for build, kw in ((S.build_sleeve_A, {}), (S.build_sleeve_B, {}), (S.build_sleeve_C, {"hold_days": 20})):
        base = {t.signal_month: t for t in build(md_raw, params={"regime": regime}, **kw)}
        pert = {t.signal_month: t for t in build(md_raw, params={"regime": regime, "regime_daily": pert_reg}, **kw)}
        for m, t in base.items():
            if pd.Timestamp(t.meta["exit_session"]) <= T and m in pert:
                assert pert[m].exit_rule == t.exit_rule, (regime, cut, m)


def test_policy_mask_closure_trade_exits_at_the_open_after_the_announcement_even_if_later_flags_move(md_raw, regime_raw):
    """The announced closure (2020-03-17 17:00) is all the B_live 2020-02 trade needs: scrambling every flag after
    2020-03-18 keeps its exit at the 2020-03-18 open."""
    from src.lib import sleeves as S
    pert = S.build_sleeve_B(md_raw, params={"regime_daily": _flip_after(regime_raw, "2020-03-18")})
    t = {x.signal_month: x for x in pert}["2020-02"]
    assert t.exit_rule == ("open_on", pd.Timestamp("2020-03-18"))


@pytest.mark.parametrize("cut", ["2019-06-30", "2020-12-31", "2023-06-30"])
def test_inperson_scale_rows_after_T_do_not_change_inperson_scaled_weights_up_to_T(cut, md_raw):
    from src.lib import sleeves as S
    tab = S.load_in_person_table().copy()
    pert = tab.copy()
    later = pert.index > pd.Timestamp(cut)
    for c in ("scale_vs_rrr_byd_hedge", "scale_vs_spy_hedge"):
        pert.loc[later, c] = 1.5 + 0.0 * pert.loc[later, c]
    p0 = {"inperson_scaled": True}
    base = S.build_sleeve_A(md_raw, params=p0)
    got = S.build_sleeve_A(md_raw, params={**p0, "inperson_table": pert})
    assert _entry_decisions(got, cut) == _entry_decisions(base, cut) and _entry_decisions(base, cut)


def test_half_kelly_fraction_uses_only_returns_before_each_day_canary():
    """D51: change every daily return from day c on -> the fractions for days <= c do not move (day c's own
    fraction uses returns up to c-1)."""
    from src.lib import metrics as M
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2016-01-04", "2024-12-31")
    r = pd.Series(0.0, index=idx)
    r.iloc[::21] = rng.normal(0.004, 0.02, len(r.iloc[::21]))
    base = M.half_kelly_scale(r)
    for c in (300, 900, 1500):
        pert = r.copy()
        pert.iloc[c:] = rng.normal(0, 0.3, len(pert) - c)
        pd.testing.assert_series_equal(base.iloc[:c + 1], M.half_kelly_scale(pert).iloc[:c + 1])
