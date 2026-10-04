"""
test_step7_support.py -- shared SYNTHETIC world for the model-v1 tests (tests/test_step7_v1_*.py).

Nothing here touches real data, real prices, results/ or data/. It builds, under a tmp folder:

  * a model_data-shaped table `md` (monthly, real NYSE-session release dates, a COVID block, a
    COVID-base block with inflated values so the D21 z-score rebuild really changes numbers);
  * a features_monthly.csv-shaped table named like the REAL file (avi_<x>_z, gaming_<x>_lag, ...),
    built with the real timing helpers and z-score tables of src/step7_features.py;
  * engine TRADE TABLES written by the REAL src/step2_sleeves.run_configs (gross) and the REAL
    src/step3_costs.run_cost_variant (net), driven by a FAKE engine whose "true" long-spread return of
    every month is known to the test (World.spread), so expected unit-weight targets can be computed
    independently of the loader;
  * optional casino-jet-index and regime files in the shapes the model-v1 code reads.

It also provides ORACLE_WALKFORWARD, a tiny numpy re-implementation of the ML_SPEC walk-forward
protocol (purge + embargo, ridge) used to test the orchestration without any trainer binary.
The file has no tests of its own beyond two sanity checks of the builders.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import src.step2_sleeves as step2
import src.step3_costs as step3
import src.step7_features as feat
from src.lib.calendar import next_trading_day

COVID_FIRST, COVID_LAST = "2020-03", "2022-06"
PRICES_SENTINEL = object()          # the fake engine never reads prices
ZERO_COSTS = type("ZeroCosts", (), {"charges": False})()
FULL_COSTS = type("FullCosts", (), {"charges": True})()
TRADE_COLUMNS = ["sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight", "gross_ret", "cost_ret",
                 "net_ret", "basket_ret", "hedge_ret", "hedge_ratio", "fill_source", "skipped_reason"]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


def unit_cost(weight: float) -> float:
    """The fake engine's round-trip cost per $1 of |weight| (a fixed part + a square-root-impact part)."""
    return 0.0004 + 0.0002 * float(np.sqrt(abs(weight)))


def month_range(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def make_md(start: str = "2015-01", end: str = "2025-03", seed: int = 0) -> pd.DataFrame:
    """model_data-shaped table (column 'month', all six aviation columns, gaming columns, release dates)."""
    rng = np.random.default_rng(seed)
    months = month_range(start, end)
    rows = []
    for i, t in enumerate(months):
        p = pd.Period(t, "M")
        nxt = p + 1
        opsnet_public = next_trading_day(pd.Timestamp(year=nxt.year, month=nxt.month, day=20), include_self=True)
        ngcb_public = next_trading_day(opsnet_public + pd.Timedelta(days=5), include_self=True)
        tfmsc_live = next_trading_day(pd.Timestamp(year=nxt.year, month=nxt.month, day=1), include_self=True)
        tfmsc_cons = next_trading_day(p.end_time.normalize() + pd.Timedelta(days=31), include_self=True)
        in_covid = COVID_FIRST <= t <= COVID_LAST
        base = pd.Period(t, "M") - 12
        covid_base = int(pd.Period(COVID_FIRST, "M") <= base <= pd.Period(COVID_LAST, "M"))
        scale = 1.0
        shift = 0.0
        if in_covid:
            shift, scale = -12.0, 3.0               # extreme values, as in the real COVID months
        elif covid_base:
            shift, scale = 8.0, 1.5                 # inflated bounce-back months (only the covid_base ones)
        has = i >= 12                               # yoy-type columns need 12 months of history
        draw = lambda s: float(rng.normal(shift, 5.0 * scale * s)) if has else np.nan   # noqa: E731
        rows.append({
            "month": t, "excess_natl": draw(1.0), "longrange_excess_natl": draw(1.0), "lr_share_chg": draw(0.2),
            "bizjet_excess_natl": draw(1.0), "excess_tebpbi": draw(1.0), "vegas_yoy": draw(1.0),
            "strip_total_win_yoy": float(rng.normal(0, 10)), "bacc_handle_yoy": float(rng.normal(0, 10)),
            "slot_handle_yoy": float(rng.normal(0, 10)), "hold_luck": float(rng.normal(0, 3)),
            "cny_month": int(p.month == 2), "covid_flag": int(in_covid), "covid_base_flag": covid_base,
            "opsnet_public": opsnet_public, "ngcb_public": ngcb_public, "tfmsc_live_public": tfmsc_live,
            "tfmsc_conservative_public": tfmsc_cons,
        })
    return pd.DataFrame(rows)


def make_features(md: pd.DataFrame, spread: dict | None = None, seed: int = 1) -> pd.DataFrame:
    """A features_monthly.csv-shaped frame with the REAL file's column names, built from `md` with the
    real timing helpers (decision_ts_for / target_end_for / dev_sample_flags) and z-score tables."""
    rng = np.random.default_rng(seed)
    mdi = md.set_index("month")
    # v1 (D48): the features file's z history leaves out the policy-RESTRICTED months, like the engine's Sleeve A
    z = feat.aviation_z_tables(mdi, extra_exclude=feat.regime_exclude_months(mdi, "policy"), use_covid_flag=False)
    dev_cut = "2024-12"
    dev_end = pd.Timestamp("2024-12-31")
    rows = []
    for i, t in enumerate(md["month"]):
        if t < "2016-01":
            continue                                   # the real file starts in 2016-01
        dec = feat.decision_ts_for(mdi.loc[t, "opsnet_public"])
        end = feat.target_end_for(mdi.loc[t, "ngcb_public"])
        dev, straddle = feat.dev_sample_flags(t, end, dev_cut, dev_end)
        prev = md["month"].iloc[i - 1]
        row = {"data_month": t, "decision_ts": dec.strftime("%Y-%m-%d"), "target_end": end.strftime("%Y-%m-%d"),
               "dev_sample": dev, "straddles_holdout": straddle, "covid_flag": int(mdi.loc[t, "covid_flag"]),
               "meta_pre_close_date": (dec - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), "meta_corp_event_flag": 0,
               # a DECOY: the features file carries a proxy of the very return being predicted. The
               # engine-target runs must never use it as a feature.
               "target_proxy": float(spread.get(t, np.nan)) * 1.05 if spread else float(rng.normal(0, 0.02))}
        for name in ("excess_natl", "longrange_excess_natl", "lr_share_chg"):
            row[f"avi_{name}_z"] = float(z[name].get(t, np.nan))
            row[f"avi_{name}_z__public"] = mdi.loc[t, "opsnet_public"].strftime("%Y-%m-%d")
        for g in ("strip_total_win_yoy", "bacc_handle_yoy", "slot_handle_yoy", "hold_luck"):
            row[f"gaming_{g}_lag"] = float(mdi.loc[prev, g])
            row[f"gaming_{g}_lag__public"] = mdi.loc[prev, "ngcb_public"].strftime("%Y-%m-%d")
        row["vix_prior_close"] = float(rng.normal(18, 4))
        row["vix_prior_close__public"] = row["meta_pre_close_date"]
        row["ctrl_sp500_yoy"] = float(rng.normal(0.08, 0.1))
        row["ctrl_sp500_yoy__public"] = (dec - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        row["ctrl_tsa_travelers_yoy"] = float(rng.normal(0.03, 0.1))
        row["ctrl_tsa_travelers_yoy__public"] = (dec - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        rows.append(row)
    return pd.DataFrame(rows)


def make_catalog() -> pd.DataFrame:
    cats = {"vix_prior_close": "macro", "ctrl_sp500_yoy": "draw_away", "ctrl_tsa_travelers_yoy": "draw_away",
            "avi_excess_natl_z": "aviation", "target_proxy": "target"}
    return pd.DataFrame([{"feature": k, "category": v} for k, v in cats.items()])


def make_casino_index(md: pd.DataFrame, seed: int = 5) -> pd.DataFrame:
    """casino_jet_index_monthly.csv-shaped: the two source columns + __public + lookahead_flag."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, t in enumerate(md["month"]):
        p = pd.Period(t, "M")
        nxt = p + 1
        pub = next_trading_day(pd.Timestamp(year=nxt.year, month=nxt.month, day=20), include_self=True)
        has = i >= 12
        rows.append({
            "month": t,
            "casino_jet_index_excess_natl": float(rng.normal(0, 4)) if has else np.nan,
            "casino_jet_index_excess_natl__public": pub.strftime("%Y-%m-%d") if has else "",
            "casino_jet_index_apriori_excess_natl": float(rng.normal(0, 4)) if has else np.nan,
            "casino_jet_index_apriori_excess_natl__public": pub.strftime("%Y-%m-%d") if has else "",
            "lookahead_flag": "lookahead_full" if t < "2019-01" else ("lookahead_partial" if t < "2023-01" else "after_training_clean"),
        })
    return pd.DataFrame(rows)


def make_fake_run_trades(spread: dict, skip_months: tuple = ()):
    """A fake `run_trades(trades, legs, prices, costs, base_notional, sample)` that follows the REAL
    engine's accounting conventions for the quantities the model reads: the trade's entry/exit
    sessions come from the sleeve builder's own meta; gross_ret = sign(weight) * the month's true
    long-spread return (per unit |weight|); cost_ret = -unit_cost(|weight|) when `costs.charges`;
    net_ret = gross_ret + cost_ret. Months in `skip_months` come back as skipped rows (NaN returns)."""
    def fake(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        rows = []
        for t in trades:
            m = t.signal_month
            if m in skip_months:
                rows.append({c: np.nan for c in TRADE_COLUMNS} | {
                    "sleeve": t.sleeve, "signal_month": m, "info_ts": t.info_ts, "weight": t.weight,
                    "skipped_reason": "leg_fill_mismatch", "fill_source": ""})
                continue
            sign = float(np.sign(t.weight))
            gross = sign * float(spread[m])
            cost = -unit_cost(t.weight) if getattr(costs, "charges", False) else 0.0
            d0, d1 = pd.Timestamp(t.meta["entry_session"]).normalize(), pd.Timestamp(t.meta["exit_session"]).normalize()
            rows.append({"sleeve": t.sleeve, "signal_month": m, "info_ts": t.info_ts, "entry_ts": d0, "d0": d0, "d1": d1,
                         "weight": t.weight, "gross_ret": gross, "cost_ret": cost, "net_ret": gross + cost,
                         "basket_ret": gross, "hedge_ret": 0.0, "hedge_ratio": 1.0, "fill_source": "1m",
                         "skipped_reason": ""})
        trades_df = pd.DataFrame(rows, columns=TRADE_COLUMNS)

        class _Result:
            pass
        r = _Result()
        r.trades = trades_df
        r.daily = pd.DataFrame(columns=DAILY_COLUMNS)
        return r
    return fake


@dataclass
class World:
    root: Path
    md: pd.DataFrame
    features: pd.DataFrame
    features_csv: Path
    catalog_csv: Path
    tables_dir: Path
    spread: dict
    fake_run_trades: object
    model_data_csv: Path
    casino_csv: Path
    regime_csv: Path
    runs_csv: Path
    trades: list = field(default_factory=list)


def make_world(root: Path, *, seed: int = 0, beta: float = 0.012, noise: float = 0.01, skip_months: tuple = (),
               end: str = "2025-03") -> World:
    """Builds the whole synthetic world under `root` (see the module docstring)."""
    root.mkdir(parents=True, exist_ok=True)
    md = make_md(end=end, seed=seed)
    mdi = md.set_index("month")
    z = feat.aviation_z_tables(mdi, extra_exclude=feat.regime_exclude_months(mdi, "policy"), use_covid_flag=False)["excess_natl"]
    rng = np.random.default_rng(seed + 100)
    # the hidden TRUE long-spread return of every month: a real link to the Sleeve-A signal plus noise
    spread = {t: float(beta * (z.get(t, 0.0) if pd.notna(z.get(t, np.nan)) else 0.0) + noise * rng.normal())
              for t in md["month"]}
    features = make_features(md, spread)
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    fake = make_fake_run_trades(spread, skip_months=skip_months)
    calls: list = []

    def recording_log_run(**kwargs):
        calls.append(kwargs)
        return f"run{len(calls):04d}"

    cfg = next(c for c in step2.CONFIGS if c["name"] == "A")
    # GROSS table: the real Step 2 runner writes results/tables/trades_A.csv (into our tmp tables dir)
    step2.run_configs(configs=[cfg], md=md, run_trades_fn=fake, price_store=PRICES_SENTINEL, cost_model=ZERO_COSTS,
                      log_run_fn=recording_log_run, tables_dir=tables, plots_dir=root / "plots",
                      checkpoint_path=root / "checkpoint_step2.md")
    # NET table: the real Step 3 cost-variant wrapper over the same trade list
    trades = step2.build_trades(cfg, md)
    res = step3.run_cost_variant(trades, step2.build_legs(cfg), PRICES_SENTINEL, FULL_COSTS, run_trades_fn=fake)
    res.trades.to_csv(tables / "trades_A_net.csv", index=False)

    features_csv, catalog_csv = root / "features_monthly.csv", root / "feature_catalog.csv"
    features.to_csv(features_csv, index=False)
    make_catalog().to_csv(catalog_csv, index=False)
    model_data_csv = root / "model_data.csv"
    md.assign(opsnet_public=md["opsnet_public"].dt.strftime("%Y-%m-%d"), ngcb_public=md["ngcb_public"].dt.strftime("%Y-%m-%d"),
              tfmsc_live_public=md["tfmsc_live_public"].dt.strftime("%Y-%m-%d"),
              tfmsc_conservative_public=md["tfmsc_conservative_public"].dt.strftime("%Y-%m-%d")).to_csv(model_data_csv, index=False)
    casino_csv = root / "casino_jet_index_monthly.csv"
    make_casino_index(md).to_csv(casino_csv, index=False)
    regime_csv = root / "regime_monthly.csv"          # not written by default: tests create it when they need it
    return World(root=root, md=md, features=features, features_csv=features_csv, catalog_csv=catalog_csv,
                 tables_dir=tables, spread=spread, fake_run_trades=fake, model_data_csv=model_data_csv,
                 casino_csv=casino_csv, regime_csv=regime_csv, runs_csv=root / "runs.csv", trades=trades)


# ======================================================================================
# ORACLE_WALKFORWARD: ML_SPEC section 2 (purge + embargo) + ridge, in numpy -- no binary needed
# ======================================================================================
def oracle_walkforward(dataset_csv, cfg_overrides, out_dir, name, backend="python", timeout=180):
    """Same call signature and return shape as src.step7_train.run_walkforward. For each row i the
    training set is every row j with a realised y and day(target_end_j) + embargo_days < day(decision_i)
    (strict '<'), needs >= min_train rows, standardises on the training rows (NaN -> 0), and predicts with
    ridge (lambda = 1, intercept = mean y). Used only to test the orchestration quickly."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_csv)
    emb = int(cfg_overrides.get("embargo_days", 0))
    min_train = int(cfg_overrides.get("min_train", 36))
    feats = [c for c in df.columns if c not in ("row_id", "decision_ts", "target_end", "y")]
    dec = pd.to_datetime(df["decision_ts"]).to_numpy("datetime64[D]").astype(np.int64)
    tend = pd.to_datetime(df["target_end"]).to_numpy("datetime64[D]").astype(np.int64)
    y = df["y"].to_numpy(float)
    X = df[feats].to_numpy(float)
    rows = []
    for i in range(len(df)):
        train = np.flatnonzero(np.isfinite(y) & (tend + emb < dec[i]))
        if len(train) < min_train:
            rows.append((df["row_id"][i], df["decision_ts"][i], len(train), np.nan, np.nan, np.nan, 0, "too_few"))
            continue
        Xt = X[train]
        with warnings.catch_warnings():              # an all-NaN training column is legal (it is dropped)
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(Xt, axis=0)
            sd = np.nanstd(Xt, axis=0)
        keep = np.isfinite(sd) & (sd > 1e-12)
        Xs = np.where(np.isfinite(Xt), (Xt - mu) / np.where(keep, sd, 1.0), 0.0)[:, keep]
        xi = np.where(np.isfinite(X[i]), (X[i] - mu) / np.where(keep, sd, 1.0), 0.0)[keep]
        yb = y[train].mean()
        n = len(train)
        b = np.linalg.solve(Xs.T @ Xs / n + 1.0 * np.eye(Xs.shape[1]), Xs.T @ (y[train] - yb) / n) if keep.any() else np.zeros(0)
        rows.append((df["row_id"][i], df["decision_ts"][i], n, yb + float(xi @ b), np.nan, 1.0, int(keep.sum()), "ok"))
    preds = pd.DataFrame(rows, columns=["row_id", "decision_ts", "n_train", "pred", "prob", "lambda_used",
                                        "n_features_used", "status"])
    out_preds = out_dir / f"{name}_{backend}_preds.csv"
    preds.to_csv(out_preds, index=False)
    return preds, None, {"out_preds": out_preds, "out_coefs": out_dir / f"{name}_{backend}_coefs.csv",
                         "cfg_path": out_dir / f"{name}_{backend}_config.txt", "wall_s": 0.0, "backend": backend}


# ======================================================================================
# sanity checks of the builders themselves
# ======================================================================================
def test_world_trade_tables_have_the_engine_schema(tmp_path):
    w = make_world(tmp_path, end="2018-12")
    gross = pd.read_csv(w.tables_dir / "trades_A.csv")
    net = pd.read_csv(w.tables_dir / "trades_A_net.csv")
    assert list(gross.columns) == TRADE_COLUMNS and list(net.columns) == TRADE_COLUMNS
    assert (gross["cost_ret"] == 0).all() and (net["cost_ret"] < 0).all()
    ok = gross["skipped_reason"].isna() | (gross["skipped_reason"] == "")
    assert ok.sum() > 10


def test_oracle_walkforward_respects_the_purge_rule(tmp_path):
    w = make_world(tmp_path, end="2019-12")
    df = w.features.copy()
    ds = pd.DataFrame({"row_id": df["data_month"], "decision_ts": df["decision_ts"], "target_end": df["target_end"],
                       "y": df["target_proxy"], "f": df["avi_excess_natl_z"]})
    p = tmp_path / "ds.csv"
    ds.to_csv(p, index=False)
    preds, _, _ = oracle_walkforward(p, {"embargo_days": 30, "min_train": 5}, tmp_path, "t")
    dec = pd.to_datetime(ds["decision_ts"]).to_numpy()
    te = pd.to_datetime(ds["target_end"]).to_numpy()
    for i in (10, 25, 40):
        expect = int(np.isfinite(ds["y"].to_numpy(float))[te + np.timedelta64(30, "D") < dec[i]].sum())
        assert preds["n_train"][i] == expect
