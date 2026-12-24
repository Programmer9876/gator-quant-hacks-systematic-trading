"""
ml_backtest.py -- does the machine-learning signal beat the simple decayed rule inside the SAME inventory backtest?
(job ml_in_backtest)

QUESTION
  src/mft/backtest.py replays src/bot/inventory.step on the minute bars.  Its signal is the decayed event rule.
  Here the signal strength is replaced by the walk-forward ML predictions of src/mft/ml.py and NOTHING ELSE changes:
  same liquidity limits, gross cap, kill switch, k_stop stop, participation cap, costs, fills and accounting
  (src.mft.backtest.run / account / summarize are called, never copied), same thresholds (the configuration chosen
  by src/mft/walkforward.py: tier 0.02, part_cap 0.02, k_stop 1.5, theta 0).

HOW A PREDICTION BECOMES A SIGNAL
  z(stock, decision minute) = gain x prediction, then the unchanged chain: dollars = base_usd x z if |z| >= theta.
    panel 'stock'   the stock's own prediction (a stock-panel model);  panel 'spread'  the hedged-spread prediction,
                    long MGM+WYNN / short RRR+BYD for a positive value (src.mft.features.SPREAD_SIGN).
    universe        'casino2' = MGM + WYNN only (the universe of the chosen simple rule, variant 'unhedged')
                    'all4'    = all four stocks (stock panel: no neutrality; spread panel: neutrality rule on).
    gain            ONE constant per (panel, universe, model, horizon): the mean |z| of the simple rule's own signal
                    (pred_base_default on the same rows) divided by the mean |prediction| over the dev out-of-fold
                    rows.  It only matches the SIZE of the book to the simple rule's size, uses no returns, and is
                    reused unchanged in 2025-26.  So both books carry about the same dollars and the comparison is
                    about direction/conviction, not leverage.
    stop            an "episode" = consecutive decision minutes in which a stock's z keeps its sign; a new episode
                    (sign change) re-arms the stop exactly like a newer event does for the simple rule.
    missing         a minute without a prediction (features not available) counts as z = 0.
  The injection point is inventory.decayed_signal: this module wraps it so an MLSignal object returns its z and
  everything else (including every other module) still gets the original function.

DATA (nothing is tuned on 2025-26)
  dev        sandbox/mft/ml/oof_predictions.parquet: out-of-fold predictions 2019-07-01 .. 2024-12-31 (src.mft.ml).
  test       the SAME models (src.mft.ml.fit_predict, same features, same 3 primary configs) fitted on development
             rows only and then applied to 2025-01..2026-09.  'frozen' = one fit on all dev rows (the final
             walk-forward model, headline); 'rolling' = the walk-forward continues every 6 months on rows whose
             target windows are already finished (sensitivity).  Feature rows come from src.mft.features' own
             functions run over the longer session list; the dev part is checked equal to the saved dev table and
             the 2024-07 fold is re-fitted and checked equal to the saved out-of-fold predictions.
  selection  ML configuration (variant x model x horizon x theta [x smoothing half-life]) = best dev net Sharpe among
             216 trials, counted as N trials for the deflated Sharpe (plus 96 trials of a first pass whose stop-episode
             rule was corrected: an episode starts when the signal becomes tradable, |z| >= theta).  2025-26 is run for
             that configuration; all other ML trials are shown too and labelled NOT selected.

EXTRA CONTROLS (so the comparison is fair)
  B           the simple signal itself pushed through this harness (sign-episode stops): like-for-like reference.
  simple x theta   the simple signal also gets the theta grid {0 .. 2}, so ML is not compared with a rule that cannot go sparse.
  smoothed ML the prediction smoothed over decision steps with a 0.5 / 2-session half-life (casino2 only), size re-matched.
  gain on test the selected ML with its size re-matched on the 2025-26 inputs (no returns used) because the frozen
             predictions are about half as large as the dev ones.
  paired block bootstrap of Sharpe differences; walk-forward by year over the trials; rank transfer dev -> test.

RUN (project root)
  python -m src.mft.ml_backtest --selftest
  python -m src.mft.ml_backtest --predict-test      # 2025-26 features + final-model predictions
  python -m src.mft.ml_backtest --dev               # simple rule + ML grid on the dev out-of-fold window
  python -m src.mft.ml_backtest --test              # selected ML + table, 2025-26
  python -m src.mft.ml_backtest --summary           # writes sandbox/mft/ml/backtest/summary.txt
  A saved run is used again only if its predictions, thresholds, engine and data are unchanged (see _key); --force runs all again.
Outputs: sandbox/mft/ml/backtest/ (runs/*.json + *.npz, csv tables, summary.txt, test predictions).
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.bot import inventory as inv
from src.mft import backtest as bt
from src.mft import data, features as F, ml
from src.mft import walkforward as wf

ROOT = data.ROOT
ML_DIR = ROOT / "sandbox" / "mft" / "ml"
OUT_DIR = ML_DIR / "backtest"
RUN_DIR = OUT_DIR / "runs"
STOCKS = inv.STOCKS                                     # ('MGM', 'WYNN', 'RRR', 'BYD')
UNIVERSE = {"casino2": ("MGM", "WYNN"), "all4": STOCKS}
VARIANTS = [("stock", "casino2"), ("stock", "all4"), ("spread", "casino2"), ("spread", "all4")]
MODELS = {"ridge": "ridge_a1e4", "logit": "logit_c1e-3", "gb": "gb_d3_i100"}   # the primary configs of src.mft.ml
HORIZONS = (1, 5)
THETAS = (0.0, 0.25, 0.5, 1.0, 2.0)                     # the simple grid's thresholds plus 2.0 (units of z)
CHOSEN = {"theta": 0.0, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02}   # walkforward.py selection (c072)
DEV_OOF = ("2019-07-01", "2024-12-31")                  # window with out-of-fold predictions
TEST = bt.TEST                                          # ("2025-01-01", "2026-09-30")
BLOCKS = ("2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")   # 6-month blocks of the rolling re-fit
EMA_HALF_LIVES = (0.5, 2.0)                             # sessions; the smoothed-ML family (casino2 universes only)
EMA_THETAS = (0.0, 0.5, 1.0, 2.0)
PRED_CFGS = ["base_default"] + list(MODELS.values())
EPS_NS = 1000                                           # an episode starts 1 microsecond before its first step


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# The ML signal object and the one hook into inventory.py
# ------------------------------------------------------------------------------------------------
class MLSignal(inv.PreparedEvents):
    """z per decision step and stock (array n_steps x 4, STOCKS order) in place of the event table.
    `groups` holds the stop episodes ((source 'ML', stock) -> episode start times) so backtest._stop_flags works as is.
    z below theta in absolute value is zeroed here, so an episode starts only when the signal becomes TRADABLE (|z| >= theta)
    or flips sign: the stop's reference price is the price at that moment, as for an event in the simple rule."""

    def __init__(self, mkt, Z, theta=0.0):
        super().__init__([])                                           # no events; groups filled below
        Z = np.nan_to_num(np.asarray(Z, dtype=float), nan=0.0)         # no prediction -> no position
        self.Z = np.where(np.abs(Z) >= theta, Z, 0.0)
        self.lookup = {int(ns): k for k, ns in enumerate(mkt.step_ns)}
        for j, s in enumerate(STOCKS):
            sg = np.sign(self.Z[:, j])
            start = np.concatenate([[True], sg[1:] != sg[:-1]]) & (sg != 0)
            ks = np.nonzero(start)[0]
            if len(ks):
                self.groups[("ML", s)] = ((mkt.step_ns[ks] - EPS_NS).astype(np.int64), np.zeros(len(ks)), np.ones(len(ks)))


_ORIG_DECAYED = inv.decayed_signal


def _decayed_or_ml(events, now_ts, params=None):
    """inventory.decayed_signal, except that an MLSignal answers with its z at that decision minute."""
    if isinstance(events, MLSignal):
        k = events.lookup.get(pd.Timestamp(now_ts).value)
        if k is None:
            return {}
        z = events.Z[k]
        return {("ML", s): float(z[j]) for j, s in enumerate(STOCKS) if z[j] != 0.0}
    return _ORIG_DECAYED(events, now_ts, params)


inv.decayed_signal = _decayed_or_ml       # step() and backtest.run look the name up at call time


# ------------------------------------------------------------------------------------------------
# Predictions -> z
# ------------------------------------------------------------------------------------------------
def add_ts_ns(pred):
    pred = pred.copy()
    pred["ts_ns"] = pd.DatetimeIndex(pred["ts"]).as_unit("ns").asi8     # UTC nanoseconds
    return pred


def raw_signal(mkt, pred, panel, uni, col):
    """n_steps x 4 array of the column `col` (NaN where no row) mapped to the universe; panel 'spread' signs the legs."""
    Z = np.zeros((mkt.n_steps, 4))
    for j, s in enumerate(STOCKS):
        if s not in UNIVERSE[uni]:
            continue
        sub = pred[pred["stock"] == (s if panel == "stock" else "SPREAD")]
        ix = pd.Index(sub["ts_ns"].to_numpy()).get_indexer(mkt.step_ns)
        v = np.where(ix >= 0, sub[col].to_numpy(float)[np.maximum(ix, 0)], np.nan)
        Z[:, j] = (1.0 if panel == "stock" else F.SPREAD_SIGN[s]) * v
    return Z


def smooth(mkt, Z, half_life):
    """Past-only exponential smoothing of the signal over the decision steps, half-life in trading sessions (the same
    clock as the simple rule's decay): z_s[k] = w z_s[k-1] + (1 - w) z[k], w = 0.5 ** (session gap / half_life).
    A missing prediction counts as 0.  Slows the signal down the way the decay slows the simple rule."""
    Z = np.nan_to_num(np.asarray(Z, dtype=float), nan=0.0)
    pos = np.asarray(inv.session_position(mkt.step_ts), dtype=float)
    out = np.empty_like(Z)
    out[0] = Z[0]
    for k in range(1, len(Z)):
        w = 0.5 ** ((pos[k] - pos[k - 1]) / half_life)
        out[k] = w * out[k - 1] + (1.0 - w) * Z[k]
    return out


def gain_for(pred_dev, panel, uni, cfg, H):
    """mean |simple rule signal| / mean |prediction| over the dev out-of-fold rows of the universe (no returns used)."""
    names = UNIVERSE[uni] if panel == "stock" else ("SPREAD",)
    sub = pred_dev[pred_dev["stock"].isin(names)]
    base, mod = sub["pred_base_default_h1"].abs().mean(), sub[f"pred_{cfg}_h{H}"].abs().mean()
    return float(base / mod)


# ------------------------------------------------------------------------------------------------
# One run
# ------------------------------------------------------------------------------------------------
_CACHE = {}


def get_market(period):
    if ("mkt", period) not in _CACHE:
        _CACHE[("mkt", period)] = bt.Market(*(DEV_OOF if period == "dev" else TEST))
    return _CACHE[("mkt", period)]


def pred_file(source):
    return ML_DIR / "oof_predictions.parquet" if source == "oof" else OUT_DIR / f"test_pred_{source}.parquet"


def pred_hash(source):
    """Content hash of the prediction file this process works with (taken once, before the file is loaded)."""
    if ("hash", source) not in _CACHE:
        _CACHE[("hash", source)] = bt.file_hash(pred_file(source))
    return _CACHE[("hash", source)]


def get_pred(source):
    """source 'oof' (dev), 'frozen' or 'rolling' (2025-26)."""
    if ("pred", source) not in _CACHE:
        pred_hash(source)
        _CACHE[("pred", source)] = add_ts_ns(pd.read_parquet(pred_file(source)))
    return _CACHE[("pred", source)]


def get_gain_ema(panel, uni, cfg, H, E):
    """Gain for a smoothed signal: mean |z| of the simple rule's signal / mean |smoothed prediction| on the dev steps."""
    key = ("gema", panel, uni, cfg, H, E)
    if key not in _CACHE:
        mk, dev = get_market("dev"), get_pred("oof")
        cols = [j for j, st in enumerate(STOCKS) if st in UNIVERSE[uni]]
        ref = np.nanmean(np.abs(raw_signal(mk, dev, panel, uni, "pred_base_default_h1"))[:, cols])
        mod = np.abs(smooth(mk, raw_signal(mk, dev, panel, uni, f"pred_{cfg}_h{H}"), E))[:, cols].mean()
        _CACHE[key] = float(ref / mod)
    return _CACHE[key]


def get_gains():
    if "gains" not in _CACHE:
        dev = get_pred("oof")
        _CACHE["gains"] = {(p, u, c, h): gain_for(dev, p, u, c, h) for p, u in VARIANTS for c in PRED_CFGS for h in HORIZONS}
    return _CACHE["gains"]


def name_of(sp):
    if sp["kind"] == "simple":
        return f"{sp['period']}__simple_{sp['variant']}__th{sp['theta']:g}__s{int(sp['stops'])}"
    return (f"{sp['period']}__{sp['source']}__{sp['panel']}-{sp['uni']}__{sp['cfg']}__h{sp['H']}"
            f"__th{sp['theta']:g}__s{int(sp['stops'])}" + (f"__e{sp['ema']:g}" if sp.get("ema") else "")
            + ("__gtest" if sp.get("gain") == "test" else ""))


def _key(sp):
    """Everything a run's numbers depend on (as JSON gives it back). The dev predictions set the size of every ML book."""
    key = {"spec": sp, "thresholds": CHOSEN, "dates": DEV_OOF if sp["period"] == "dev" else TEST,
           "stamp": bt.engine_stamp(MLSignal, _decayed_or_ml, raw_signal, smooth, gain_for, get_gain_ema, execute)}
    if sp["kind"] == "ml":
        key["predictions"] = [pred_hash("oof"), pred_hash(sp["source"])]
    return json.loads(json.dumps(key))


def execute(sp, force=False):
    """Run one spec (dict) unless a result of the same spec, predictions, thresholds, engine and data is already saved.
    Returns the summary dict."""
    name, key = name_of(sp), _key(sp)
    jf = RUN_DIR / f"{name}.json"
    if jf.exists() and not force:
        sm = json.loads(jf.read_text(encoding="utf-8"))
        if sm.pop("key", None) == key:
            log(f"saved result reused: {name}")
            return sm
        log(f"saved result replaced (other predictions, thresholds, engine or data): {name}")
    t0 = time.time()
    mkt = get_market(sp["period"])
    params = dict(CHOSEN, theta=sp["theta"])
    if sp["kind"] == "simple":
        if ("prep", sp["variant"]) not in _CACHE:
            _CACHE[("prep", sp["variant"])] = bt.load_prepared(sp["variant"])
        prepared, variant = _CACHE[("prep", sp["variant"])], sp["variant"]
    else:
        pred = get_pred(sp["source"])
        col = f"pred_{sp['cfg']}_h{sp['H']}"
        E = float(sp.get("ema") or 0.0)
        if E > 0:                                      # smoothed prediction; size matched on the dev steps
            g = get_gain_ema(sp["panel"], sp["uni"], sp["cfg"], sp["H"], E)
        elif sp["cfg"] == "base_default":
            g = 1.0
        elif sp.get("gain") == "test":                 # sensitivity: size re-matched on the test-period inputs (no returns)
            g = gain_for(pred, sp["panel"], sp["uni"], sp["cfg"], sp["H"])
        else:                                          # headline: the gain fixed on the dev out-of-fold rows
            g = get_gains()[(sp["panel"], sp["uni"], sp["cfg"], sp["H"])]
        Zraw = raw_signal(mkt, pred, sp["panel"], sp["uni"], col)
        n_missing = int(np.isnan(Zraw).any(axis=1).sum())              # steps with no prediction row (counted as z = 0)
        if E > 0:
            Zraw = smooth(mkt, Zraw, E)
        cols = [j for j, s in enumerate(STOCKS) if s in UNIVERSE[sp["uni"]]]
        mean_abs_z = float(np.nanmean(np.abs(g * Zraw[:, cols])))
        prepared = MLSignal(mkt, g * Zraw, sp["theta"])
        variant = "hedged" if (sp["panel"] == "spread" and sp["uni"] == "all4") else "unhedged"   # neutrality on / off
    res = bt.run(mkt, prepared, params, variant, use_kill=True, use_stops=sp["stops"])
    ac = bt.account(mkt, res)
    sm = bt.summarize(mkt, res, ac)
    d = ac["daily"]
    sm.update({"name": name, "kind": sp["kind"], "period": sp["period"], "source": sp.get("source", "events"),
               "panel": sp.get("panel", ""), "uni": sp.get("uni", ""), "cfg": sp.get("cfg", ""), "H": sp.get("H", 0),
               "variant": variant, "theta": sp["theta"], "stops": bool(sp["stops"]), "gain_src": sp.get("gain", "dev"),
               "ema": float(sp.get("ema") or 0.0),
               "net_exposure_usd_mean": float((d["long"] - d["short"]).mean()), "seconds": time.time() - t0})
    if sp["kind"] == "ml":
        sm["steps_missing_pred"], sm["mean_abs_z"] = n_missing, mean_abs_z
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN_DIR / f"{name}.npz", date=d["date"].values.astype("datetime64[D]").astype(np.int64),
                        pnl=d["pnl"].to_numpy(), pnl_before_costs=d["pnl_before_costs"].to_numpy(),
                        gross=d["gross"].to_numpy(), cost=d["cost"].to_numpy())
    jf.write_text(json.dumps({**sm, "key": key}), encoding="utf-8")
    return sm


def ml_spec(period, source, panel, uni, cfg, H, theta=0.0, stops=True, gain="dev", ema=0.0):
    return {"kind": "ml", "period": period, "source": source, "panel": panel, "uni": uni, "cfg": cfg, "H": H,
            "theta": theta, "stops": stops, "gain": gain, "ema": ema}


def load_runs(period=None):
    """The saved runs that belong to today's predictions, thresholds, engine and data (all others are left out)."""
    rows = []
    for f in sorted(RUN_DIR.glob("*.json")):
        sm = json.loads(f.read_text(encoding="utf-8"))
        key = sm.pop("key", None)
        if key and period in (None, sm["period"]) and key == _key(key["spec"]):
            rows.append(sm)
    return pd.DataFrame(rows)


def runs_of(period, specs):
    """load_runs(period), refused if a run of `specs` is not there: a selection from a part of the trials would be wrong."""
    df = load_runs(period)
    missing = {name_of(s) for s in specs} - set(df["name"] if len(df) else ())
    if missing:
        raise RuntimeError(f"{len(missing)} of the {len(specs)} {period} runs are missing or were made with other predictions, thresholds, "
                           f"engine or data: run  python -m src.mft.ml_backtest --{period}")
    return df


def load_daily(name):
    z = np.load(RUN_DIR / f"{name}.npz")
    return pd.Series(z["pnl"], index=pd.to_datetime(z["date"], unit="D"))


# ------------------------------------------------------------------------------------------------
# 2025-26 features and the final-model predictions
# ------------------------------------------------------------------------------------------------
def extended_tables():
    """The ml.py stock / spread tables over ALL sessions up to the end of the v2 test, built with features.py's functions
    (those only refuse bars after 2024-12-31 by default; here the minutes are passed in explicitly)."""
    s = data.sessions()
    s = s[s["date"] <= pd.Timestamp(TEST[1])].reset_index(drop=True)
    day_ord = s["date"].values.astype("datetime64[D]").astype("int64")
    close_m = s["close_min"].to_numpy("int64") - 570
    dates = pd.DatetimeIndex(s["date"])
    events = F.load_events()
    dfs = {st: F.stock_table(st, day_ord, close_m, dates, events, minutes=data.load_minutes(st)) for st in F.STOCKS}
    sp = F.spread_table(dfs)
    need = F.model_feature_cols()
    st = pd.concat([dfs[x] for x in F.STOCKS], ignore_index=True)
    st = st.dropna(subset=need).sort_values(["ts", "stock"]).reset_index(drop=True)
    sp = sp.dropna(subset=need).sort_values("ts").reset_index(drop=True)
    return ml.add_dummies(st), sp, dates


def parity_with_saved_dev(st_ext, sp_ext):
    """The dev part of the extended tables must equal the saved dev tables (features and base rule); returns max |diff|."""
    out = {}
    for name, ext, saved in (("stock", st_ext, F.TABLE_FILE), ("spread", sp_ext, F.SPREAD_FILE)):
        old = add_ts_ns(pd.read_parquet(saved))
        key = ["ts_ns", "stock"]
        cols = F.model_feature_cols() + ["rule_t3", "rule_t6", "rule_t20"]
        new = add_ts_ns(ext[ext["date"] <= F.DEV_END])
        m = old[key + cols].merge(new[key + cols], on=key, how="outer", suffixes=("_o", "_n"), indicator=True)
        both = m[m["_merge"] == "both"]
        diff = max(float(np.nanmax(np.abs(both[c + "_o"].to_numpy(float) - both[c + "_n"].to_numpy(float)))) for c in cols)
        out[name] = {"rows_saved": len(old), "rows_new_dev": len(new), "rows_only_one_side": int((m["_merge"] != "both").sum()),
                     "max_abs_diff": diff}
    return out


def fit_blocks(tbl, feats, panel, dates, H, blocks, refit_check=None):
    """Fit PRED models on rows with finished target windows before each block start; returns
    {cfg: (rolling prediction array aligned with tbl rows, NaN outside blocks)} and the frozen (block-0 model) prediction."""
    ycol = f"y{H}"
    y = tbl[ycol].to_numpy("float64")
    sidx = tbl["sidx"].to_numpy()
    t_start = [int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(b)))) for b in blocks]
    t_end = t_start[1:] + [int(sidx.max()) + 1]
    rolling = {c: np.full(len(tbl), np.nan) for c in PRED_CFGS}
    frozen = {c: np.full(len(tbl), np.nan) for c in PRED_CFGS}
    for b, (a, z) in enumerate(zip(t_start, t_end)):
        tr = ml.train_mask(sidx, y, a, H)
        te_block = (sidx >= a) & (sidx < z)
        te_after = sidx >= t_start[0]
        assert sidx[tr].max() + H <= a - 1 - ml.EMBARGO, "training target window reaches the test block"
        for cname in PRED_CFGS:
            kind, p = ml.CONFIGS[cname]
            if b == 0:                                              # frozen: this one model, all of 2025-26
                frozen[cname][te_after] = ml.fit_predict(kind, p, tbl[tr], tbl[te_after], feats, ycol)
                rolling[cname][te_block] = frozen[cname][te_block]
            else:
                rolling[cname][te_block] = ml.fit_predict(kind, p, tbl[tr], tbl[te_block], feats, ycol)
        log(f"  {panel} H={H} block {b} ({blocks[b]}): {int(tr.sum())} training rows, {int(te_block.sum())} predicted")
    return rolling, frozen


def predict_test():
    """Build the 2025-26 predictions (frozen + rolling) and verify the pipeline against the saved dev files."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_hash = bt.file_hash(pred_file("oof"))
    st, sp, dates = extended_tables()
    log(f"extended tables: stock {len(st)} rows, spread {len(sp)} rows, to {st['date'].max().date()}  ({time.time() - t0:.0f}s)")
    par = parity_with_saved_dev(st, sp)
    log(f"parity of the dev part with the saved dev tables: {par}")
    assert all(v["max_abs_diff"] < 1e-9 for v in par.values()), "extended build differs from the saved dev tables"
    # end-to-end check: re-fit the 2024-07 fold with this code and compare with the saved out-of-fold predictions
    oof = add_ts_ns(pd.read_parquet(ML_DIR / "oof_predictions.parquet"))
    checks = {}
    for panel, tbl, feats, names in (("stock", st, ml.stock_feature_list(), ("MGM", "WYNN", "RRR", "BYD")),
                                     ("spread", sp, F.model_feature_cols(), ("SPREAD",))):
        H = 1
        y = tbl[f"y{H}"].to_numpy("float64")
        sidx = tbl["sidx"].to_numpy()
        a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp("2024-07-01"))))
        tr = ml.train_mask(sidx, y, a, H)
        te = (sidx >= a) & (tbl["date"] <= F.DEV_END).to_numpy()
        for cname in ("ridge_a1e4", "logit_c1e-3", "gb_d3_i100"):
            kind, p = ml.CONFIGS[cname]
            mine = ml.fit_predict(kind, p, tbl[tr], tbl[te], feats, f"y{H}")
            ref = oof[oof["stock"].isin(names)].set_index(["ts_ns", "stock"])[f"pred_{cname}_h{H}"]
            got = pd.Series(mine, index=pd.MultiIndex.from_frame(add_ts_ns(tbl.loc[te, ["ts", "stock"]])[["ts_ns", "stock"]]))
            j = ref.index.intersection(got.index)
            checks[f"{panel}:{cname}"] = (len(j), float(np.max(np.abs(ref.loc[j].to_numpy(float) - got.loc[j].to_numpy(float)))))
    log(f"re-fit of the 2024-07 fold vs saved OOF (rows, max abs diff): {checks}")
    assert all(n > 1000 and d < 1e-3 for n, d in checks.values()), "re-fit does not reproduce the saved OOF predictions"
    # the real thing: 2025-26
    pre = {}
    for panel, tbl, feats in (("stock", st, ml.stock_feature_list()), ("spread", sp, F.model_feature_cols())):
        base = tbl.loc[tbl["date"] >= pd.Timestamp(TEST[0]), ["ts", "date", "stock", "sidx", "slot_min", "kill", "y1", "y5"]].reset_index(drop=True)
        for kind_name in ("rolling", "frozen"):
            pre[(panel, kind_name)] = base.copy()
        for H in HORIZONS:
            log(f"{panel} H={H}: fitting the final models")
            rolling, frozen = fit_blocks(tbl, feats, panel, dates, H, BLOCKS)
            sel = (tbl["date"] >= pd.Timestamp(TEST[0])).to_numpy()
            for c in PRED_CFGS:
                pre[(panel, "rolling")][f"pred_{c}_h{H}"] = rolling[c][sel].astype("float32")
                pre[(panel, "frozen")][f"pred_{c}_h{H}"] = frozen[c][sel].astype("float32")
    for kind_name in ("rolling", "frozen"):
        out = pd.concat([pre[("stock", kind_name)], pre[("spread", kind_name)]], ignore_index=True)
        out = out.sort_values(["ts", "stock"]).reset_index(drop=True)
        out.to_parquet(OUT_DIR / f"test_pred_{kind_name}.parquet")
        log(f"saved test_pred_{kind_name}.parquet: {len(out)} rows, {out['date'].min().date()}..{out['date'].max().date()}")
    # simple descriptive IC on 2025-26 (rank correlation of prediction and realised return)
    fz = pd.read_parquet(OUT_DIR / "test_pred_frozen.parquet")
    ic = []
    for panel, names in (("stock", ("MGM", "WYNN", "RRR", "BYD")), ("spread", ("SPREAD",))):
        sub = fz[fz["stock"].isin(names)]
        for H in HORIZONS:
            for c in PRED_CFGS:
                ok = sub[f"y{H}"].notna() & (sub["kill"] == 0)
                ic.append({"panel": panel, "H": H, "cfg": c, "n": int(ok.sum()),
                           "rank_ic": float(sub.loc[ok, f"pred_{c}_h{H}"].corr(sub.loc[ok, f"y{H}"], method="spearman"))})
    pd.DataFrame(ic).to_csv(OUT_DIR / "test_ic_frozen.csv", index=False)
    (OUT_DIR / "predict_test_checks.json").write_text(json.dumps({"parity": par, "refit_2024_07": checks, "oof": oof_hash}, indent=1))
    log(f"predict-test done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------------
def paired_sharpe_diff(a, b, block=10, reps=4000, seed=7):
    """Moving-block bootstrap of Sharpe(a) - Sharpe(b) for two daily P&L series on the same days.
    Returns (observed, 2.5%, 97.5%, share of resamples with a difference <= 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    nb = -(-n // block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    A, B = a[idx], b[idx]
    sa = A.mean(1) / A.std(1, ddof=1)
    sb = B.mean(1) / B.std(1, ddof=1)
    d = (sa - sb) * math.sqrt(252)
    obs = bt.sharpe(a) - bt.sharpe(b)
    return obs, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float((d <= 0).mean())


def year_walk_forward(dates, M, names):
    """Expanding folds by year (as walkforward.py): choose the column with the best net Sharpe before the year, run the
    year.  dates: DatetimeIndex of the rows of M.  Returns (table, OOF pnl series)."""
    years = np.asarray(dates.year)
    rows, parts = [], []
    for Y in sorted(set(years))[1:]:
        tr, te = years < Y, years == Y
        sr_tr = np.array([bt.sharpe(M[tr, j]) for j in range(M.shape[1])])
        best = int(np.nanargmax(sr_tr))
        rows.append({"test_year": int(Y), "chosen": names[best], "train_sharpe": float(sr_tr[best]),
                     "test_sharpe": bt.sharpe(M[te, best]), "test_pnl": float(M[te, best].sum())})
        parts.append(pd.Series(M[te, best], index=dates[te]))
    return pd.DataFrame(rows), pd.concat(parts)


# ------------------------------------------------------------------------------------------------
# The studies
# ------------------------------------------------------------------------------------------------
def dev_specs():
    sp = []
    for variant in ("unhedged", "hedged"):                                   # the simple rule, chosen thresholds
        for stops in (True, False):
            sp.append({"kind": "simple", "period": "dev", "variant": variant, "theta": 0.0, "stops": stops})
    for panel, uni in VARIANTS:                                              # control: the simple signal through this harness
        for stops in (True, False):
            sp.append(ml_spec("dev", "oof", panel, uni, "base_default", 1, 0.0, stops))
    for theta in THETAS[1:]:                                                 # the simple signal with the same thresholds as ML
        sp.append({"kind": "simple", "period": "dev", "variant": "unhedged", "theta": theta, "stops": True})
        sp.append(ml_spec("dev", "oof", "stock", "casino2", "base_default", 1, theta, True))
    for panel, uni in VARIANTS:
        for cfg in MODELS.values():
            for H in HORIZONS:
                for theta in THETAS:
                    sp.append(ml_spec("dev", "oof", panel, uni, cfg, H, theta, True))
                sp.append(ml_spec("dev", "oof", panel, uni, cfg, H, 0.0, False))      # no-stop control
    for panel, uni in VARIANTS:                                              # smoothed ML (extension): same trials with a half-life
        if uni != "casino2":
            continue
        for cfg in MODELS.values():
            for H in HORIZONS:
                for E in EMA_HALF_LIVES:
                    for theta in EMA_THETAS:
                        sp.append(ml_spec("dev", "oof", panel, uni, cfg, H, theta, True, "dev", E))
    return sp


def run_dev(force=False):
    specs = dev_specs()
    t0 = time.time()
    for i, sp in enumerate(specs, 1):
        sm = execute(sp, force)
        if i % 10 == 0 or i == len(specs):
            log(f"[{i}/{len(specs)}] {sm['name']} net Sharpe {sm['sharpe_net']:+.3f} ({time.time() - t0:.0f}s)")


def ml_trials_dev():
    """Dev rows of the ML trials with stops on (the selection pool): name, panel, uni, cfg, H, theta, Sharpe, ..."""
    r = runs_of("dev", dev_specs())
    return r[(r["kind"] == "ml") & (r["cfg"] != "base_default") & (r["stops"])].reset_index(drop=True)


def select_ml():
    """Best ML trial by dev net Sharpe (stops on).  Returns the row (Series)."""
    t = ml_trials_dev()
    return t.loc[t["sharpe_net"].idxmax()]


def test_specs(best):
    sp = [{"kind": "simple", "period": "test", "variant": "unhedged", "theta": 0.0, "stops": True},
          {"kind": "simple", "period": "test", "variant": "unhedged", "theta": 0.0, "stops": False},
          {"kind": "simple", "period": "test", "variant": "hedged", "theta": 0.0, "stops": True}]
    E = float(best.get("ema", 0.0) or 0.0)
    for source in ("frozen", "rolling"):                                     # the dev-selected configuration
        sp.append(ml_spec("test", source, best["panel"], best["uni"], best["cfg"], int(best["H"]), float(best["theta"]), True, "dev", E))
    sp.append(ml_spec("test", "frozen", best["panel"], best["uni"], best["cfg"], int(best["H"]), float(best["theta"]), False, "dev", E))
    if E == 0:                                                               # size re-matched on test inputs (unsmoothed only)
        sp.append(ml_spec("test", "frozen", best["panel"], best["uni"], best["cfg"], int(best["H"]), float(best["theta"]), True, "test"))
    for panel, uni in VARIANTS:                                              # control: the simple signal through this harness
        sp.append(ml_spec("test", "frozen", panel, uni, "base_default", 1, 0.0, True))
        sp.append(ml_spec("test", "frozen", panel, uni, "base_default", 1, 0.0, False))
    for theta in THETAS[1:]:                                                 # the simple signal with the same thresholds as ML
        sp.append({"kind": "simple", "period": "test", "variant": "unhedged", "theta": theta, "stops": True})
        sp.append(ml_spec("test", "frozen", "stock", "casino2", "base_default", 1, theta, True))
    for panel, uni in VARIANTS:                                              # every ML trial of the dev grid, NOT selected
        for cfg in MODELS.values():
            for H in HORIZONS:
                for theta in THETAS:
                    sp.append(ml_spec("test", "frozen", panel, uni, cfg, H, theta, True))
                sp.append(ml_spec("test", "frozen", panel, uni, cfg, H, 0.0, True, "test"))     # size re-matched on test inputs
                sp.append(ml_spec("test", "rolling", panel, uni, cfg, H, 0.0, True))            # walk-forward continued
    for panel, uni in VARIANTS:                                              # smoothed ML family
        if uni != "casino2":
            continue
        for cfg in MODELS.values():
            for H in HORIZONS:
                for E in EMA_HALF_LIVES:
                    for theta in EMA_THETAS:
                        sp.append(ml_spec("test", "frozen", panel, uni, cfg, H, theta, True, "dev", E))
    return sp


def run_test(force=False):
    checks = OUT_DIR / "predict_test_checks.json"
    if not checks.exists() or json.loads(checks.read_text(encoding="utf-8")).get("oof") != pred_hash("oof"):
        raise RuntimeError("the 2025-26 predictions were not made by the models behind the present dev predictions: run  "
                           "python -m src.mft.ml_backtest --predict-test")
    best = select_ml()
    log(f"selected on dev: {best['name']}  net Sharpe {best['sharpe_net']:+.3f}")
    specs = test_specs(best)
    for i, sp in enumerate(specs, 1):
        sm = execute(sp, force)
        log(f"[{i}/{len(specs)}] {sm['name']} net Sharpe {sm['sharpe_net']:+.3f}")
    (OUT_DIR / "selected_ml.json").write_text(json.dumps(
        {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items() if k in
         ("name", "panel", "uni", "cfg", "H", "theta", "ema", "sharpe_net", "net_pnl")}, indent=1))


# ------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------
COLS = ["sharpe_net", "sharpe_before_costs", "net_pnl", "pnl_before_costs", "trade_costs", "cost_bps_of_traded",
        "max_dd_usd", "ann_return_on_cap", "avg_gross", "turnover_x_gross_per_year", "fills", "lot_hit_rate",
        "net_exposure_usd_mean"]


def fmt(df, cols=COLS, extra=()):
    f = df[list(extra) + cols].copy()
    return f.to_string(index=False, float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}")


def label_of(df):
    ema = df["ema"] if "ema" in df.columns else pd.Series(0.0, index=df.index)
    return pd.Series([f"{p}-{u} {str(c).split('_')[0]} h{int(h)}" + (f" ema{e:g}" if e and e > 0 else "")
                      for p, u, c, h, e in zip(df["panel"], df["uni"], df["cfg"], df["H"], ema)], index=df.index)


def superseded_dev_sharpes():
    """Daily Sharpes of the dev ML trials of the first pass (theta > 0 with the first stop-episode definition). They were
    looked at, so they count as trials in the deflation even though the definition was then corrected."""
    out = []
    for f in sorted((OUT_DIR / "superseded_first_pass").glob("dev__*__s1.npz")):
        x = np.load(f)["pnl"]
        if x.std(ddof=1) > 0:
            out.append(x.mean() / x.std(ddof=1))
    return out


def plain_answer(ci, ml_test, simple_test):
    """The headline. ci = (difference, lower, upper 95% bound) of the walk-forward Sharpe ML minus simple rule on dev;
    ml_test / simple_test = net Sharpe in 2025-26 (NaN = no trade, which confirms nothing)."""
    if ci[1] > 0 and ml_test > simple_test:
        return "YES, the machine-learning signal beats the simple decayed rule: significantly on dev, and again in the 2025-26 test."
    if ci[1] > 0:
        return "NOT CONFIRMED: the machine-learning signal beats the simple decayed rule significantly on dev, but not in the 2025-26 test."
    if ci[2] < 0:
        return "NO, the machine-learning signal is significantly worse than the simple decayed rule in this backtest."
    return "NO, the machine-learning signal does not beat the simple decayed rule in this backtest: the difference is not distinguishable from zero."


def write_summary():
    from scipy import stats as sps
    L = []
    dev = runs_of("dev", dev_specs())
    dev_ml = ml_trials_dev()
    best = select_ml()
    test = runs_of("test", test_specs(best))
    A_dev = dev[(dev["kind"] == "simple") & (dev["variant"] == "unhedged") & (dev["stops"]) & (dev["theta"] == 0.0)].iloc[0]
    A_test = test[(test["kind"] == "simple") & (test["variant"] == "unhedged") & (test["stops"]) & (test["theta"] == 0.0)].iloc[0]

    def harness_simple(df, panel, uni):
        return df[(df["cfg"] == "base_default") & (df["panel"] == panel) & (df["uni"] == uni) & (df["stops"]) & (df["theta"] == 0.0)].iloc[0]

    B_dev, B_test = harness_simple(dev, best["panel"], best["uni"]), harness_simple(test, best["panel"], best["uni"])
    L.append("ML IN THE SAME INVENTORY BACKTEST -- does the machine-learning signal beat the simple decayed rule?")
    L.append("v2 inventory + intraday strategy. ML replaces ONLY the signal strength (size matched to the simple rule); every other rule, cost, fill and the "
             f"accounting are src/mft/backtest.py unchanged. Thresholds = the walk-forward choice ({', '.join(f'{k} {v:g}' for k, v in CHOSEN.items())}).")
    L.append(f"Dev window {DEV_OOF[0]}..{DEV_OOF[1]} uses out-of-fold ML predictions (each from a model fitted on earlier data only). Test {TEST[0]}..{TEST[1]}: the same models fitted on "
             "development rows only (frozen = the final walk-forward model; rolling = re-fitted every 6 months). The v2 design changes came from the v1 review; 2025-26 was not used to choose anything.")
    L.append("Comparators: A = the simple rule as chosen by walkforward.py (event-based stops); B = the SAME simple signal pushed through the ML harness "
             "(sign-episode stops), the like-for-like reference for ML because ML has no events; ML = a prediction in place of the signal.")
    sel_file = wf.OUT / "selection.json"
    wf_sel = json.loads(sel_file.read_text(encoding="utf-8")) if sel_file.exists() else None
    if wf_sel is None:
        why = "is missing"
    elif wf.chosen_params(wf_sel) != ("unhedged", CHOSEN):
        why = f"now names {wf_sel['chosen_label']}"
    else:
        why = f"was {wf._stale(wf_sel)}" if wf._stale(wf_sel) else ""
    if why:
        L.append(f"WARNING: rule A and the thresholds are the ones written in ml_backtest.py (CHOSEN), but the selection.json of walkforward.py {why}.")
    # ---- 1 control
    L += ["", "1. CONTROL: with stops off the simple signal through the ML harness is the simple rule (same window), so the hook changes nothing else"]
    ctrl = pd.concat([dev[(dev["kind"] == "simple") & (~dev["stops"])], dev[(dev["cfg"] == "base_default") & (~dev["stops"])]])
    L.append(fmt(ctrl, COLS[:8], ["name"]))
    # ---- 2 dev at chosen thresholds
    L += ["", f"2. DEV OUT-OF-FOLD {DEV_OOF[0]}..{DEV_OOF[1]}, chosen thresholds (theta 0, stops on): A, B and every ML variant (best net Sharpe first)"]
    at0 = dev_ml[(dev_ml["theta"] == 0.0) & (dev_ml["ema"] == 0.0)].copy()
    at0["label"] = label_of(at0)
    rows = pd.concat([A_dev.to_frame().T.assign(label="A  simple rule as chosen (event stops)"),
                      B_dev.to_frame().T.assign(label=f"B  simple signal in the harness ({best['panel']}-{best['uni']})"),
                      at0.sort_values("sharpe_net", ascending=False)])
    for c in COLS:
        rows[c] = pd.to_numeric(rows[c])
    L.append(fmt(rows, COLS, ["label"]))
    L.append(f"   ML variants above A ({A_dev['sharpe_net']:+.3f}): {int((at0['sharpe_net'] > A_dev['sharpe_net']).sum())} of {len(at0)};  above B ({B_dev['sharpe_net']:+.3f}): "
             f"{int((at0['sharpe_net'] > B_dev['sharpe_net']).sum())} of {len(at0)};  above zero: {int((at0['sharpe_net'] > 0).sum())} of {len(at0)}.")
    L.append(f"   Before costs: mean ML Sharpe {at0['sharpe_before_costs'].mean():+.3f} (B {B_dev['sharpe_before_costs']:+.3f}); mean ML trade costs ${at0['trade_costs'].mean():,.0f} "
             f"vs B ${B_dev['trade_costs']:,.0f}; mean ML fills {at0['fills'].mean():,.0f} vs B {B_dev['fills']:,.0f}.")
    # ---- 3 theta sweep
    L += ["", "3. WHEN DOES IT WORK: dev net Sharpe by threshold theta (|z| below theta is not traded; z = gain x prediction, "
          f"simple rule mean |z| = {B_dev['mean_abs_z']:.2f}), best 12 by best theta"]
    d2 = dev_ml[dev_ml["ema"] == 0.0].assign(label=label_of(dev_ml[dev_ml["ema"] == 0.0]))
    piv = d2.pivot_table(index="label", columns="theta", values="sharpe_net")
    L.append(piv.loc[piv.max(axis=1).sort_values(ascending=False).index[:12]].to_string(float_format=lambda v: f"{v:+.3f}"))
    L.append("   mean over all variants by theta: " + ", ".join(f"{t:g}: {v:+.2f}" for t, v in piv.mean().items()))
    pc = d2.pivot_table(index="label", columns="theta", values="fills")
    L.append("   mean fills by theta: " + ", ".join(f"{t:g}: {v:,.0f}" for t, v in pc.mean().items()))
    # ---- 3b smoothed ML
    sm_ = dev_ml[dev_ml["ema"] > 0].copy()
    L += ["", "3b. EXTENSION, SMOOTHED ML (the prediction is smoothed over decision steps with a half-life of 0.5 or 2 sessions, like the simple rule's decay; casino2 only; "
              "size re-matched on the dev steps).  Dev net Sharpe by theta, best 12 by best theta"]
    sm_["label"] = label_of(sm_)
    ps = sm_.pivot_table(index="label", columns="theta", values="sharpe_net")
    L.append(ps.loc[ps.max(axis=1).sort_values(ascending=False).index[:12]].to_string(float_format=lambda v: f"{v:+.3f}"))
    L.append(f"   smoothed ML at theta 0: mean net Sharpe {sm_[sm_['theta'] == 0]['sharpe_net'].mean():+.2f} (unsmoothed casino2 at theta 0: "
             f"{at0[at0['uni'] == 'casino2']['sharpe_net'].mean():+.2f}), mean fills {sm_[sm_['theta'] == 0]['fills'].mean():,.0f} (unsmoothed {at0[at0['uni'] == 'casino2']['fills'].mean():,.0f}), "
             f"mean trade costs ${sm_[sm_['theta'] == 0]['trade_costs'].mean():,.0f} (unsmoothed ${at0[at0['uni'] == 'casino2']['trade_costs'].mean():,.0f}; B ${B_dev['trade_costs']:,.0f}); "
             f"above B ({B_dev['sharpe_net']:+.3f}) at theta 0: {int((sm_[sm_['theta'] == 0]['sharpe_net'] > B_dev['sharpe_net']).sum())} of {int((sm_['theta'] == 0).sum())}")
    # ---- 3c the simple signal with the same threshold freedom
    def simple_family(df):
        m = ((df["kind"] == "simple") & (df["variant"] == "unhedged") & df["stops"]) | \
            ((df["cfg"] == "base_default") & (df["panel"] == "stock") & (df["uni"] == "casino2") & df["stops"])
        f = df[m].copy()
        f["family"] = np.where(f["kind"] == "simple", "A event stops", "B harness stops")
        return f.drop_duplicates(subset=["name"])

    sf_dev, sf_test = simple_family(dev), simple_family(test)
    L += ["", "3c. THE SIMPLE SIGNAL WITH THE SAME THRESHOLDS (so ML is not compared with a rule that has no sparse mode): net Sharpe and fills by theta"]
    for nm, f in (("dev", sf_dev), ("test 2025-26", sf_test)):
        pv_ = f.pivot_table(index="family", columns="theta", values="sharpe_net")
        pf_ = f.pivot_table(index="family", columns="theta", values="fills")
        L.append(f"   {nm}: net Sharpe")
        L.append(pv_.to_string(float_format=lambda v: f"{v:+.3f}"))
        L.append(f"   {nm}: fills")
        L.append(pf_.to_string(float_format=lambda v: f"{v:,.0f}"))
    # ---- 4 selection and deflation
    names = list(dev_ml["name"])
    M = np.column_stack([load_daily(n).to_numpy() for n in names])
    dates = load_daily(names[0]).index
    daily_sr = [M[:, j].mean() / M[:, j].std(ddof=1) for j in range(M.shape[1]) if M[:, j].std(ddof=1) > 0]
    prior = superseded_dev_sharpes()
    n_counted = len(daily_sr) + len(prior)
    L += ["", f"4. SELECTION ON DEV: best of {len(dev_ml)} ML trials = {best['name']}"]
    L.append(f"   dev net Sharpe {best['sharpe_net']:+.3f}, before costs {best['sharpe_before_costs']:+.3f}, net P&L ${best['net_pnl']:,.0f}, trade costs ${best['trade_costs']:,.0f}, "
             f"max drawdown ${best['max_dd_usd']:,.0f}, fills {int(best['fills'])}")
    x = load_daily(best["name"]).to_numpy()
    d = wf.dsr_block(x, np.array(daily_sr + prior), n_counted)
    L.append(f"   deflated Sharpe, N = {n_counted} trials counted (the {len(dev_ml)} of the final pass + {len(prior)} theta>0 trials of a first pass whose stop-episode rule was then corrected): "
             f"SR {d['sharpe_annual']:+.3f}/yr, benchmark SR0 {d['sr0_annual']:.2f}/yr, DSR {d['dsr']:.3g} (without the cap on the trial variance {d['dsr_uncapped']:.3g}), "
             f"PSR vs 0 {d['psr_vs_zero']:.3f}")
    folds, oof = year_walk_forward(dates, M, names)
    L.append("   walk-forward by year over the ML trials (choose on earlier years, run the year):")
    L.append(folds.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    L.append(f"   ML walk-forward OOF {oof.index.year.min()}..{oof.index.year.max()}: net Sharpe {bt.sharpe(oof.to_numpy()):+.3f}, net P&L ${oof.sum():,.0f}, max drawdown ${bt.max_drawdown(oof.to_numpy()):,.0f}")
    goof = None
    try:
        gd, GM, _gcs = wf.load_grid("dev")
        _gf, goof = wf.walk_forward(gd, GM, wf.configs())
        goof = goof.set_index("date")["pnl"]
        goof = goof[goof.index >= oof.index.min()]
        L.append(f"   simple-rule walk-forward OOF, same years: net Sharpe {bt.sharpe(goof.to_numpy()):+.3f}, net P&L ${goof.sum():,.0f}, max drawdown ${bt.max_drawdown(goof.to_numpy()):,.0f}")
    except Exception as e:  # the stored grid is optional
        L.append(f"   (simple-rule walk-forward not available: {e})")
    s_names = list(sf_dev["name"])
    Ms = np.column_stack([load_daily(n).to_numpy() for n in s_names])
    _sf, oof_s = year_walk_forward(dates, Ms, s_names)
    L.append(f"   simple signal with the same theta grid (A and B x 5 thetas = {len(s_names)} trials) walk-forward OOF, same years: net Sharpe {bt.sharpe(oof_s.to_numpy()):+.3f}, "
             f"net P&L ${oof_s.sum():,.0f}, max drawdown ${bt.max_drawdown(oof_s.to_numpy()):,.0f}")
    ix = oof.index.intersection(oof_s.index)
    obs, lo, hi, p = paired_sharpe_diff(oof.loc[ix].to_numpy(), oof_s.loc[ix].to_numpy())
    wf_ci = (obs, lo, hi)
    L.append(f"   ML walk-forward minus simple-family walk-forward: Sharpe difference {obs:+.3f}  (block bootstrap 95% CI {lo:+.3f} .. {hi:+.3f}; share <= 0: {p:.2f})")
    try:
        ix2 = oof.index.intersection(goof.index)         # goof is None if the stored grid was missing
        obs, lo, hi, p = paired_sharpe_diff(oof.loc[ix2].to_numpy(), goof.loc[ix2].to_numpy())
        L.append(f"   ML walk-forward minus the official 144-config simple walk-forward: Sharpe difference {obs:+.3f}  (95% CI {lo:+.3f} .. {hi:+.3f}; share <= 0: {p:.2f})")
    except AttributeError:
        pass
    best_s = sf_dev.loc[sf_dev["sharpe_net"].idxmax()]
    L.append(f"   best single simple-signal trial on dev: {best_s['name']} net Sharpe {best_s['sharpe_net']:+.3f} ({int(best_s['fills'])} fills) vs best single ML trial {best['sharpe_net']:+.3f} "
             f"({int(best['fills'])} fills); trials searched: simple {len(s_names)}, ML {len(dev_ml)}")
    for nm, ref in (("A", A_dev), ("B", B_dev)):
        obs, lo, hi, p = paired_sharpe_diff(x, load_daily(ref["name"]).reindex(dates).to_numpy())
        L.append(f"   selected ML minus {nm}, dev net Sharpe difference {obs:+.3f}  (block bootstrap 95% CI {lo:+.3f} .. {hi:+.3f}; share of resamples <= 0: {p:.2f})")
    # ---- 5 test
    L += ["", "5. TEST 2025-01..2026-09 (v2 test, next to v1; the ML models never saw these rows)"]
    key = f"{best['panel']}-{best['uni']}__{best['cfg']}__h{int(best['H'])}__th{best['theta']:g}__s1"
    ekey = f"__e{best['ema']:g}" if best["ema"] > 0 else ""

    def pick(source, suffix="", stops_off=False):
        k = key[:-1] + "0" if stops_off else key
        r = test[test["name"] == f"test__{source}__{k}{ekey}{suffix}"]
        return r.iloc[0] if len(r) else None

    cand = [(A_test, "A  simple rule as chosen (event stops)"), (B_test, f"B  simple signal in the harness ({best['panel']}-{best['uni']})"),
            (pick("frozen"), "ML selected on dev, frozen model"), (pick("rolling"), "ML selected on dev, rolling re-fit"),
            (pick("frozen", "__gtest"), "ML selected, frozen, size re-matched on test inputs"),
            (pick("frozen", stops_off=True), "ML selected, frozen, stops off")]
    rows = pd.DataFrame([c[0].to_dict() | {"label": c[1]} for c in cand if c[0] is not None])
    for c in COLS:
        rows[c] = pd.to_numeric(rows[c])
    L.append(fmt(rows, COLS, ["label"]))
    sel_t = pick("frozen")
    if sel_t is not None and sel_t["fills"] > 0:
        xt = load_daily(sel_t["name"])
        for nm, ref in (("A", A_test), ("B", B_test)):
            obs, lo, hi, p = paired_sharpe_diff(xt.to_numpy(), load_daily(ref["name"]).reindex(xt.index).to_numpy())
            L.append(f"   selected ML (frozen) minus {nm}, test net Sharpe difference {obs:+.3f}  (block bootstrap 95% CI {lo:+.3f} .. {hi:+.3f}; share <= 0: {p:.2f})")
    L.append("   v1 holdout for reference (combined book, different size and execution): Sharpe -0.64 primary / -0.56 realistic (results/checkpoint_holdout.md)")
    # ---- 6 all ML on test
    L += ["", "6. TEST, every ML variant at theta 0, frozen model (NOT selected; shown so the test cannot be cherry-picked), best first"]
    t0_ = test[(test["kind"] == "ml") & (test["source"] == "frozen") & (test["stops"]) & (test["theta"] == 0.0) & (test["gain_src"] == "dev") & (test["cfg"] != "base_default") & (test["ema"] == 0.0)].copy()
    t0_["label"] = label_of(t0_)
    L.append(fmt(t0_.sort_values("sharpe_net", ascending=False), COLS, ["label"]))
    L.append(f"   ML variants above A ({A_test['sharpe_net']:+.3f}): {int((t0_['sharpe_net'] > A_test['sharpe_net']).sum())} of {len(t0_)};  above B ({B_test['sharpe_net']:+.3f}): "
             f"{int((t0_['sharpe_net'] > B_test['sharpe_net']).sum())} of {len(t0_)};  above zero: {int((t0_['sharpe_net'] > 0).sum())} of {len(t0_)}.")
    r0 = test[(test["kind"] == "ml") & (test["source"] == "rolling") & (test["stops"]) & (test["theta"] == 0.0) & (test["cfg"] != "base_default") & (test["ema"] == 0.0)]
    g0 = test[(test["gain_src"] == "test") & (test["cfg"] != "base_default") & (test["theta"] == 0.0) & (test["source"] == "frozen") & (test["ema"] == 0.0)]
    L.append(f"   rolling re-fit, same {len(r0)}: above A {int((r0['sharpe_net'] > A_test['sharpe_net']).sum())}, above zero {int((r0['sharpe_net'] > 0).sum())}; "
             f"frozen with size re-matched on the test inputs: above A {int((g0['sharpe_net'] > A_test['sharpe_net']).sum())} of {len(g0)}, above zero {int((g0['sharpe_net'] > 0).sum())}.")
    ts_ = test[(test["kind"] == "ml") & (test["source"] == "frozen") & (test["stops"]) & (test["ema"] > 0)].copy()
    if len(ts_):
        ts_["label"] = label_of(ts_)
        L += ["", "6b. TEST, smoothed ML (extension), frozen model, all thetas, best 10 by test Sharpe (NOT selected; for reading only)"]
        L.append(fmt(ts_.assign(th=ts_["theta"]).sort_values("sharpe_net", ascending=False).head(10), COLS, ["label", "th"]))
        t00 = ts_[ts_["theta"] == 0.0]
        L.append(f"   smoothed ML at theta 0 on the test: {int((t00['sharpe_net'] > A_test['sharpe_net']).sum())} of {len(t00)} above A ({A_test['sharpe_net']:+.3f}), "
                 f"{int((t00['sharpe_net'] > B_test['sharpe_net']).sum())} above B ({B_test['sharpe_net']:+.3f}), {int((t00['sharpe_net'] > 0).sum())} above zero; "
                 f"mean net Sharpe {t00['sharpe_net'].mean():+.2f}, mean trade costs ${t00['trade_costs'].mean():,.0f}, mean fills {t00['fills'].mean():,.0f}")
    # ---- 7 transfer of the dev ranking
    L += ["", "7. DOES THE DEV RANKING TRANSFER?  (frozen test vs dev out-of-fold, same ML trial = variant x model x horizon x theta, stops on)"]
    tt = test[(test["kind"] == "ml") & (test["source"] == "frozen") & (test["stops"]) & (test["gain_src"] == "dev") & (test["cfg"] != "base_default")]
    j = dev_ml.merge(tt, on=["panel", "uni", "cfg", "H", "theta", "ema"], suffixes=("_dev", "_test"))
    ok = j["sharpe_net_dev"].notna() & j["sharpe_net_test"].notna()
    rho, pv = sps.spearmanr(j.loc[ok, "sharpe_net_dev"], j.loc[ok, "sharpe_net_test"])
    L.append(f"   {int(ok.sum())} trials with a Sharpe in both periods: Spearman rank correlation of dev and test net Sharpe {rho:+.3f} (p {pv:.2f}); "
             f"mean test Sharpe of the traded trials {j.loc[ok, 'sharpe_net_test'].mean():+.3f}; "
             f"the 10 best dev trials: {int((j.nlargest(10, 'sharpe_net_dev')['fills_test'] == 0).sum())} made no trade in the test; "
             f"trials with dev Sharpe > 0: {int((j.loc[ok, 'sharpe_net_dev'] > 0).sum())}, of which test Sharpe > 0: {int(((j.loc[ok, 'sharpe_net_dev'] > 0) & (j.loc[ok, 'sharpe_net_test'] > 0)).sum())}")
    by_fills = [sps.spearmanr(j.loc[ok, f"fills_{p}"], j.loc[ok, f"sharpe_net_{p}"])[0] for p in ("dev", "test")]
    L.append(f"   (rank correlation of net Sharpe with the number of fills: dev {by_fills[0]:+.2f}, test {by_fills[1]:+.2f}; if both are strongly negative, the ranking "
             "mostly sorts the trials by trading intensity)")
    zero = int((tt["fills"] == 0).sum())
    L.append(f"   {zero} of {len(tt)} test trials (smoothed ones included) made no trade at all. Mean |z| of the variants of section 6: {t0_['mean_abs_z'].min():.2f}-{t0_['mean_abs_z'].max():.2f} "
             f"in 2025-26 against {at0['mean_abs_z'].min():.2f}-{at0['mean_abs_z'].max():.2f} on dev (thresholds are fixed in z).")
    j.to_csv(OUT_DIR / "dev_vs_test_by_trial.csv", index=False)
    ic = OUT_DIR / "test_ic_frozen.csv"
    if ic.exists():
        L += ["", "8. 2025-26 rank IC of the frozen predictions (kill rows excluded; prediction vs realised H-session return)", pd.read_csv(ic).to_string(index=False, float_format=lambda v: f"{v:+.4f}")]
    # ---- plain answer (inserted at the top) and verdict
    sel_txt = (f"{sel_t['sharpe_net']:+.2f} on {int(sel_t['fills'])} fills" if (sel_t is not None and sel_t["fills"] > 0)
               else "no trade at all (0 fills; no 2025-26 prediction reaches the dev-chosen threshold)")

    def short(r):
        return "not run" if r is None else f"{r['sharpe_net']:+.2f} on {int(r['fills'])} fills" if r["fills"] > 0 else "no trade"

    top10 = j.nlargest(10, "sharpe_net_dev")
    ml_test = sel_t["sharpe_net"] if sel_t is not None else float("nan")
    ci_words = "significantly better" if wf_ci[1] > 0 else "significantly worse" if wf_ci[2] < 0 else "not distinguishable from zero"
    v1 = "/".join(f"{v['sharpe']:.2f}" for v in wf.V1_HOLDOUT.values())
    plain = ["", "PLAIN ANSWER: " + plain_answer(wf_ci, ml_test, A_test["sharpe_net"]),
             f" 1. Same thresholds, dev out-of-fold: {int((at0['sharpe_net'] > 0).sum())} of {len(at0)} ML variants earn a positive net Sharpe (best {at0['sharpe_net'].max():+.2f}, median "
             f"{at0['sharpe_net'].median():+.2f}); the simple signal earns {B_dev['sharpe_net']:+.2f} in the same harness and {A_dev['sharpe_net']:+.2f} as chosen. "
             f"ML trades {at0['fills'].mean() / B_dev['fills']:.1f}x as often, pays ${at0['trade_costs'].mean():,.0f} of costs on average vs ${B_dev['trade_costs']:,.0f}; before costs its mean Sharpe is "
             f"{at0['sharpe_before_costs'].mean():+.2f} vs {B_dev['sharpe_before_costs']:+.2f}; worst drawdown ${at0['max_dd_usd'].min():,.0f}, median ${at0['max_dd_usd'].median():,.0f} vs ${B_dev['max_dd_usd']:,.0f}.",
             f" 2. Thresholds and smoothing: unsmoothed ML variants with a positive net Sharpe by threshold on |z|: {', '.join(f'{t:g}: {int((piv[t] > 0).sum())} of {len(piv)}' for t in piv.columns)}. "
             f"Best of {len(dev_ml)} ML trials: {best['sharpe_net']:+.2f} on {int(best['fills'])} fills "
             f"(max drawdown ${best['max_dd_usd']:,.0f}), deflated-Sharpe probability {d['dsr']:.2g} with N = {n_counted}; the year-by-year walk-forward over the ML trials gives {bt.sharpe(oof.to_numpy()):+.2f} vs "
             f"{bt.sharpe(oof_s.to_numpy()):+.2f} for the simple signal given the same thresholds (difference {wf_ci[0]:+.2f}, 95% CI {wf_ci[1]:+.2f} .. {wf_ci[2]:+.2f}: {ci_words}).",
             f" 3. 2025-26 test (models fitted on dev rows only): simple rule as chosen {A_test['sharpe_net']:+.2f} (v1 holdout {v1}: {wf.V1_BOOK}); dev-selected ML (frozen): {sel_txt}; "
             f"rolling re-fit: {short(pick('rolling'))}; size re-matched: {short(pick('frozen', '__gtest'))}. "
             f"Of the {len(t0_)} ML variants at the chosen thresholds {int((t0_['sharpe_net'] > 0).sum())} are positive and {int((t0_['sharpe_net'] > A_test['sharpe_net']).sum())} beat the simple rule; "
             f"of the 10 best dev trials {int((top10['fills_test'] == 0).sum())} made no trade at all in 2025-26 and the others averaged {top10['sharpe_net_test'].mean():+.2f}; "
             f"{int((j['sharpe_net_dev'] > 0).sum())} trials had a positive dev Sharpe and {int(((j['sharpe_net_dev'] > 0) & (j['sharpe_net_test'] > 0)).sum())} of them a positive test Sharpe.",
             f" 4. Edge net of costs: the best ML trial {'has' if d['dsr'] > 0.95 else 'has not'} passed the deflated-Sharpe test on dev (probability {d['dsr']:.2g}, needed 0.95); the simple rule earns "
             f"{A_dev['sharpe_net']:+.2f} on dev and {A_test['sharpe_net']:+.2f} in 2025-26. The choice of stop alone (event stops A vs sign-episode stops B) moves the Sharpe by "
             f"{abs(B_dev['sharpe_net'] - A_dev['sharpe_net']):.2f} on dev and {abs(B_test['sharpe_net'] - A_test['sharpe_net']):.2f} in the test."]
    L[4:4] = plain
    L += ["", "VERDICT (numbers above)",
          f" * Dev out-of-fold, chosen thresholds: {int((at0['sharpe_net'] > 0).sum())} of {len(at0)} ML variants earn a positive net Sharpe; best {at0['sharpe_net'].max():+.3f}, median {at0['sharpe_net'].median():+.3f}; "
          f"the simple signal in the same harness (B) earns {B_dev['sharpe_net']:+.3f} and the rule as chosen (A) {A_dev['sharpe_net']:+.3f}"
          + (f" (A on all of 2018-05..2024, from walkforward.py: {wf_sel['chosen_dev_summary']['sharpe_net']:+.3f})." if not why else "."),
          f" * Best ML of {len(dev_ml)} dev trials ({best['name'].split('__', 2)[2]}): dev Sharpe {best['sharpe_net']:+.3f} on {int(best['fills'])} fills, deflated-Sharpe probability {d['dsr']:.3g}.",
          f" * 2025-26: A {A_test['sharpe_net']:+.3f}, B {B_test['sharpe_net']:+.3f}, dev-selected ML (frozen): {sel_txt}."]
    text = "\n".join(L)
    (OUT_DIR / "summary.txt").write_text(text, encoding="utf-8")
    dev.to_csv(OUT_DIR / "dev_runs.csv", index=False)
    test.to_csv(OUT_DIR / "test_runs.csv", index=False)
    pd.DataFrame({"A_simple": load_daily(A_dev["name"]), "B_simple_in_harness": load_daily(B_dev["name"]),
                  "ml_selected": pd.Series(x, index=dates)}).to_csv(OUT_DIR / "daily_pnl_dev.csv")
    if sel_t is not None:
        pd.DataFrame({"A_simple": load_daily(A_test["name"]), "B_simple_in_harness": load_daily(B_test["name"]),
                      "ml_selected_frozen": load_daily(sel_t["name"])}).to_csv(OUT_DIR / "daily_pnl_test.csv")
    print(text)


# ------------------------------------------------------------------------------------------------
# Self-test
# ------------------------------------------------------------------------------------------------
def selftest():
    bad = []

    def check(name, ok, info=""):
        print(f"[{'ok' if ok else 'FAIL'}] {name} {info}")
        if not ok:
            bad.append(name)

    t0 = time.time()
    mkt = bt.Market("2024-03-01", "2024-05-31")
    params = dict(CHOSEN)
    # 1. the simple signal through the ML hook gives the same fills as the event rule (stops off)
    ft = pd.read_parquet(F.TABLE_FILE)
    fake = add_ts_ns(pd.DataFrame({"ts": ft["ts"], "stock": ft["stock"], "pred_base_default_h1": ft["base_rule"]}))
    Z = raw_signal(mkt, fake, "stock", "casino2", "pred_base_default_h1")
    res_ml = bt.run(mkt, MLSignal(mkt, Z), params, "unhedged", use_stops=False)
    res_ev = bt.run(mkt, bt.load_prepared("unhedged"), params, "unhedged", use_stops=False)
    same_n = len(res_ml["fills"]) == len(res_ev["fills"])
    worst = max((abs(a[2] - b[2]) / max(abs(b[2]), 1e-9) for a, b in zip(res_ml["fills"], res_ev["fills"])), default=0.0)
    check("ML hook with the simple signal reproduces the event backtest (stops off)", same_n and worst < 1e-9,
          f"{len(res_ml['fills'])} vs {len(res_ev['fills'])} fills, worst relative share diff {worst:.1e}")
    # 2. events that are not an MLSignal still get the original function
    prep = bt.load_prepared("unhedged")
    check("non-ML events still use the original decayed_signal",
          inv.decayed_signal(prep, mkt.step_ts_list[100], None) == _ORIG_DECAYED(prep, mkt.step_ts_list[100], None))
    # 3. no look-ahead in the harness: changing z after step k0 cannot change any earlier fill
    k0 = mkt.n_steps // 2
    Z2 = Z.copy()
    Z2[k0:] = np.random.default_rng(3).normal(0, 2, Z2[k0:].shape)
    ra = bt.run(mkt, MLSignal(mkt, Z), params, "unhedged", use_stops=True)
    rb = bt.run(mkt, MLSignal(mkt, Z2), params, "unhedged", use_stops=True)
    fa = [f for f in ra["fills"] if f[5] < k0]
    fb = [f for f in rb["fills"] if f[5] < k0]
    check("z after step k0 cannot move fills before k0", fa == fb, f"{len(fa)} early fills")
    # 4. stop episodes: a stock that flips sign re-arms the stop, a steady one keeps one episode
    z = np.zeros((mkt.n_steps, 4))
    z[:50, 0], z[50:80, 0], z[80:, 0] = 1.0, -1.0, 1.0
    ms = MLSignal(mkt, z)
    check("one stop episode per sign run", len(ms.groups[("ML", "MGM")][0]) == 3 and ("ML", "WYNN") not in ms.groups)
    z2 = np.zeros((mkt.n_steps, 4))
    z2[:30, 0], z2[30:60, 0], z2[60:90, 0] = 0.5, 1.5, 0.5                 # tradable only in the middle run when theta = 1
    m1 = MLSignal(mkt, z2, theta=1.0)
    check("with theta 1 the episode starts when the signal becomes tradable",
          len(m1.groups[("ML", "MGM")][0]) == 1 and m1.groups[("ML", "MGM")][0][0] == mkt.step_ns[30] - EPS_NS and m1.Z[:, 0].max() == 1.5 and m1.Z[0, 0] == 0.0)
    # 4b. smoothing: a constant stays constant, and z after step k cannot change the smoothed value at or before k
    zc = np.full((mkt.n_steps, 4), 1.7)
    check("smoothing keeps a constant signal constant", np.allclose(smooth(mkt, zc, 2.0), 1.7))
    zr = np.random.default_rng(5).normal(size=(mkt.n_steps, 4))
    zr2 = zr.copy()
    zr2[200:] += 3.0
    check("smoothing is past-only", np.array_equal(smooth(mkt, zr, 0.5)[:200], smooth(mkt, zr2, 0.5)[:200]))
    # 5. gain matching: matched mean |z|
    dev = get_pred("oof")
    g = gain_for(dev, "stock", "casino2", "ridge_a1e4", 1)
    sub = dev[dev["stock"].isin(["MGM", "WYNN"])]
    check("gain makes mean |z| equal the simple rule's", abs(g * sub["pred_ridge_a1e4_h1"].abs().mean() - sub["pred_base_default_h1"].abs().mean()) < 1e-6, f"gain {g:.4f}")
    # 6. the predictions line up with the decision grid: every dev OOF step has a prediction row
    mk = get_market("dev")
    Zs = raw_signal(mk, dev, "stock", "all4", "pred_ridge_a1e4_h1")
    check("dev OOF rows cover every decision step of the window", np.isfinite(Zs).all(), f"{int(np.isnan(Zs).sum())} missing")
    print(f"selftest done in {time.time() - t0:.0f}s, {len(bad)} failure(s)")
    return len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    for k in ("selftest", "predict-test", "dev", "test", "summary", "all"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--force", action="store_true", help="run every configuration again, also those with a fitting saved result")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    if a.selftest:
        return 1 if selftest() else 0
    if a.predict_test or a.all:
        predict_test()
    if a.dev or a.all:
        run_dev(a.force)
    if a.test or a.all:
        run_test(a.force)
    if a.summary or a.all:
        write_summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
