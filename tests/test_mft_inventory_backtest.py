"""
Independent verifier tests (round 1) for job inventory_backtest: src/mft/backtest.py + src/mft/walkforward.py and the
outputs in sandbox/mft/backtest/.

What is checked (all read-only on the builder's files; temporary outputs go to pytest's tmp_path)
  * the decision core is src/bot/inventory.step (called once per live decision step, not a fork)
  * no look-ahead: marks strictly before the decision minute, hourly volume and sigma recomputed by brute force from
    PAST sessions only, an event stamped exactly at a decision minute is not used until the next step, and scrambling
    every input after a cut-off step leaves all earlier fills unchanged
  * costs: every fill's cost equals notional x src.mft.costs.cost_bps(...) / 1e4 with the trailing daily dollar volume and
    the dollars already traded that day in the same stock and direction; the fill price is the close of the first bar
    at/after the decision minute; the daily cost column adds up to the fill costs
  * walk-forward: the fold choice is recomputed from the saved per-config P&L, and replacing the test year (and every
    later year) with noise does not change the fold's choice (truly out-of-fold); the OOF series and Sharpe match
  * the grid was run on 2018-05..2024 only, the chosen config is the arg-max of dev net Sharpe, and re-running the
    chosen config reproduces the reported dev and 2025-26 (v2 test) numbers
  * 2025-26 is labelled v2 next to v1, with v1's numbers as in results/checkpoint_holdout.md
  * the C2 parity export is complete (every live step of dev + test, 4 rows per step), python_out.csv is recomputed
    bit for bit from steps.csv with inventory.allocate/orders, and ml_trainer inventory reproduces it bit for bit
Runs on the real data cache (skipped if the outputs are missing). About 1-2 minutes.
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import copy
import json
import math
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.bot import inventory as inv
from src.mft import backtest as bt
from src.mft import costs, data
from src.mft import walkforward as wf

OUT = bt.OUT_DIR
PAR = OUT / "parity"
pytestmark = pytest.mark.skipif(not (OUT / "selection.json").exists(), reason="inventory_backtest outputs missing")


def _sel():
    return json.loads((OUT / "selection.json").read_text(encoding="utf-8"))


def _chosen():
    return wf.chosen_params(_sel())


@pytest.fixture(scope="module")
def mkt():
    """A small real-data market (first half of 2024)."""
    return bt.Market("2024-01-02", "2024-06-28")


@pytest.fixture(scope="module")
def prep_chosen():
    variant, _ = _chosen()
    return bt.load_prepared(variant)


# ------------------------------------------------------------------------------------------------ decision core
def test_inventory_step_is_the_decision_core(mkt, prep_chosen, monkeypatch):
    """run() must call src.bot.inventory.step exactly once per live decision step and act on its orders."""
    variant, params = _chosen()
    base = bt.run(mkt, prep_chosen, params, variant)
    calls = []
    real = inv.step

    def counting(state, inputs, p=None):
        calls.append(inputs["now_ts"])
        return real(state, inputs, p)

    monkeypatch.setattr(bt.inv, "step", counting)
    again = bt.run(mkt, prep_chosen, params, variant)
    assert len(calls) == int(again["diag"]["active"].sum()) > 0
    assert again["fills"] == base["fills"]
    # and if step() orders nothing, nothing trades (the backtest does not trade on its own)
    monkeypatch.setattr(bt.inv, "step", lambda s, i, p=None: ({"current": s.get("current", {})}, [], real(s, i, p)[2]))
    none = bt.run(mkt, prep_chosen, params, variant)
    assert none["fills"] == []


# ------------------------------------------------------------------------------------------------ look-ahead
def test_marks_strictly_before_and_fills_at_or_after(mkt):
    rng = np.random.default_rng(7)
    for k in rng.choice(mkt.n_steps, size=25, replace=False):
        ts = mkt.step_ts[k]
        for j, s in enumerate(bt.STOCKS):
            m = data.load_minutes(s)
            before = m[m["ts"] < ts]
            assert before["ts"].iloc[-1] < ts
            assert before["close"].iloc[-1] == mkt.mark_before[k, j]
            if mkt.fill_idx[k, j] >= 0:
                at = m[m["ts"] >= ts].iloc[0]
                assert at["close"] == mkt.fill_px[k, j]
                assert 0 <= (at["ts"] - ts).total_seconds() / 60 <= bt.MAX_FILL_WAIT


def test_volume_and_sigma_use_past_sessions_only(mkt):
    """Brute force from the raw per-session arrays: vol_now = mean of the 5 latest PREVIOUS sessions of that clock hour;
    sigma = std of the 20 latest daily log returns ending at the previous close (>= 10 needed)."""
    rng = np.random.default_rng(3)
    for j, s in enumerate(bt.STOCKS):
        st = data._state(s)
        days, cons, close = st["days"], st["cons"], st["close"]
        for k in rng.choice(mkt.n_steps, size=15, replace=False):
            d = int((mkt.sess_dates[mkt.step_sess[k]] - data.EPOCH).days)
            i = int(np.searchsorted(days, d))
            assert days[i] == d
            h = min(max(int(mkt.step_min[k]) // 60, data.HOURS[0]), data.HOURS[-1]) - data.HOURS[0]
            col = cons[:i, h]                                   # sessions strictly before d
            col = col[np.isfinite(col)][-5:]
            assert math.isclose(mkt.vol_now[k, j], col.mean(), rel_tol=1e-12)
            r = np.diff(np.log(close[:i]))[-20:]                # returns through the previous close
            assert math.isclose(mkt.sigma_stop[k, j], r.std(ddof=1), rel_tol=1e-9)


def test_event_at_decision_minute_is_not_used_until_next_step(mkt):
    """An event stamped EXACTLY at a decision minute must not change that step, only later ones."""
    variant, params = _chosen()
    ev = bt.mft_events.load_events(variant=variant, sources=list(bt.SOURCES))
    k = int(mkt.n_steps // 2)
    ts_utc = mkt.step_ts[k].tz_convert("UTC")
    fake = ev.iloc[[0]].copy()
    fake["event_id"] = "A:fake"
    fake["info_ts"] = ts_utc
    fake["stock"] = "MGM"
    fake["direction"] = 1
    fake["strength"] = 50.0
    a = bt.run(mkt, inv.prepare_events(ev), params, variant, record_parity=True)
    b = bt.run(mkt, inv.prepare_events(pd.concat([ev, fake], ignore_index=True)), params, variant, record_parity=True)
    out_a = [r for r in a["parity_out"] if r[0] <= k]
    out_b = [r for r in b["parity_out"] if r[0] <= k]
    assert out_a == out_b
    assert [r for r in a["parity_out"] if r[0] == k + 1] != [r for r in b["parity_out"] if r[0] == k + 1]


def test_future_inputs_cannot_change_earlier_fills(mkt, prep_chosen):
    variant, params = _chosen()
    cut = int(mkt.n_steps * 0.6)
    m2 = copy.copy(mkt)
    for name in ("mark_before", "fill_px", "vol_now", "vol_avg", "vol_day", "sigma_stop", "sigma_cost", "half_bps", "kill"):
        arr = getattr(mkt, name).copy()
        if arr.dtype == bool:
            arr[cut + 1:] = True
        else:
            arr[cut + 1:] = arr[cut + 1:] * 1.7 + 3.0
        setattr(m2, name, arr)
    a = bt.run(mkt, prep_chosen, params, variant)["fills"]
    b = bt.run(m2, prep_chosen, params, variant)["fills"]
    assert [f for f in a if f[5] <= cut] == [f for f in b if f[5] <= cut]
    assert a != b                                               # the scramble did bite later on


# ------------------------------------------------------------------------------------------------ costs
def test_fill_costs_equal_public_cost_model(mkt, prep_chosen):
    variant, params = _chosen()
    res = bt.run(mkt, prep_chosen, params, variant)
    assert len(res["fills"]) > 20
    worst, done = 0.0, {}
    for (fi, j, nsh, px, cost, k) in res["fills"]:
        s, ts = bt.STOCKS[j], mkt.step_ts[k]
        notional = abs(nsh) * px
        parent = (s, ts.date(), nsh > 0)
        want = notional * costs.cost_bps(s, ts, notional, data.day_usd_volume_5d(s, ts), done.get(parent, 0.0)) / 1e4
        done[parent] = done.get(parent, 0.0) + notional
        assert cost > 0
        worst = max(worst, abs(cost / want - 1))
        assert px == mkt.fill_px[k, j]
    assert worst < 1e-9
    ac = bt.account(mkt, res)
    assert math.isclose(ac["daily"]["cost"].sum(), sum(f[4] for f in res["fills"]), rel_tol=1e-12)


# ------------------------------------------------------------------------------------------------ walk-forward
@pytest.fixture(scope="module")
def grid():
    dates, M, gm = wf.load_grid("dev")
    return dates, M, gm, wf.configs()


def test_grid_definition_and_dev_only(grid):
    dates, M, gm, cs = grid
    assert len(cs) == 144 and M.shape[1] == 144
    assert sorted({c["theta"] for c in cs}) == [0.0, 0.25, 0.5, 1.0]
    assert sorted({c["k_stop"] for c in cs}) == [1.5, 2.0, 3.0]
    assert sorted({c["tier"] for c in cs}) == [0.02, 0.05, 0.10]
    assert sorted({c["part_cap"] for c in cs}) == [0.02, 0.05]
    assert {c["variant"] for c in cs} == {"hedged", "unhedged"}
    assert dates.min() >= pd.Timestamp("2018-05-01") and dates.max() <= pd.Timestamp("2024-12-31")
    assert not list((OUT / "grid").glob("*_test*")), "grid must never be run on 2025-26"


def test_walk_forward_is_out_of_fold(grid):
    dates, M, gm, cs = grid
    folds = pd.read_csv(OUT / "walkforward_folds.csv")
    oof = pd.read_csv(OUT / "walkforward_oof_daily.csv", parse_dates=["date"])
    years = np.asarray(dates.year)
    rng = np.random.default_rng(11)
    pieces = []
    for Y in range(2019, 2025):
        tr = years < Y
        sr = np.array([bt.sharpe(M[tr, j]) for j in range(M.shape[1])])
        best = int(np.nanargmax(sr))
        assert folds.loc[folds["test_year"] == Y, "chosen"].item() == cs[best]["id"]
        pieces.append(M[years == Y, best])
        # replace the test year and everything after it with noise: the fold's choice must not move
        M2 = M.copy()
        M2[years >= Y] = rng.normal(0, 5000, size=M2[years >= Y].shape)
        f2, _ = wf.walk_forward(dates, M2, cs)
        assert f2.loc[f2["test_year"] == Y, "chosen"].item() == cs[best]["id"]
    o = np.concatenate(pieces)
    assert np.allclose(oof["pnl"].to_numpy(), o, atol=5e-5)      # csv written with 4 decimals
    assert math.isclose(bt.sharpe(o), _sel()["oof"]["sharpe_net"], rel_tol=1e-9)
    assert oof["date"].min() >= pd.Timestamp("2019-01-01") and oof["date"].max() <= pd.Timestamp("2024-12-31")


def test_chosen_is_argmax_of_dev_and_dsr_uses_144(grid):
    dates, M, gm, cs = grid
    sel = _sel()
    sr = np.array([bt.sharpe(M[:, j]) for j in range(M.shape[1])])
    assert cs[int(np.nanargmax(sr))]["id"] == sel["chosen"]["id"]
    assert sel["dsr_chosen_full_dev"]["n_trials"] == 144 and sel["n_configs"] == 144


def test_rerun_reproduces_reported_dev_and_v2_test():
    variant, params = _chosen()
    sel = _sel()
    tr = json.loads((OUT / "test_result.json").read_text(encoding="utf-8"))
    prep = bt.load_prepared(variant)
    sm_t, *_ = bt.run_period(*bt.TEST, params, variant, prepared=prep)
    assert math.isclose(sm_t["sharpe_net"], tr["test_summary"]["sharpe_net"], rel_tol=1e-9)
    assert math.isclose(sm_t["net_pnl"], tr["test_summary"]["net_pnl"], rel_tol=1e-9)
    assert sm_t["steps"] == tr["test_summary"]["steps"]
    sm_d, *_ = bt.run_period(*bt.DEV, params, variant, prepared=prep)
    assert math.isclose(sm_d["sharpe_net"], sel["chosen_dev_summary"]["sharpe_net"], rel_tol=1e-9)
    assert sm_d["trade_costs"] > 0 and sm_t["trade_costs"] > 0


# ------------------------------------------------------------------------------------------------ v2 labelling
def test_2025_26_is_labelled_v2_next_to_v1():
    txt = (OUT / "summary.txt").read_text(encoding="utf-8")
    assert "v2 test 2025-01..2026-09" in txt
    assert "design changes came from the v1 review" in txt
    assert "v2 NEXT TO v1" in txt
    tr = json.loads((OUT / "test_result.json").read_text(encoding="utf-8"))
    v1 = tr["v1_holdout"]
    md = (bt.ROOT / "results" / "checkpoint_holdout.md").read_text(encoding="utf-8")
    assert v1["primary ($1M / plain / open)"]["sharpe"] == -0.64 and "-0.64 (0.82)" in md
    assert v1["realistic ($250k / D54+D53 / close)"]["sharpe"] == -0.56 and "-0.56 (0.80)" in md


# ------------------------------------------------------------------------------------------------ C2 parity export
@pytest.fixture(scope="module")
def parity():
    st = pd.read_csv(PAR / "steps.csv", float_precision="round_trip")
    po = pd.read_csv(PAR / "python_out.csv", float_precision="round_trip")
    pp = pd.read_csv(PAR / "params.csv", float_precision="round_trip").set_index("key")["value"].to_dict()
    return st, po, pp


def test_parity_export_complete(parity):
    st, po, pp = parity
    assert list(st.columns) == ["step_id", "stock", "net_usd", "current_usd", "limit_usd", "hour_usd_volume_now"]
    assert list(po.columns) == ["step_id", "stock", "target_usd", "order_usd"]
    assert set(pp) == {"gross_cap_usd", "part_cap", "neutral_tol"}
    variant, params = _chosen()
    assert pp["part_cap"] == params["part_cap"] and pp["gross_cap_usd"] == 800000.0
    assert pp["neutral_tol"] == (1.0 if variant == "unhedged" else 0.05)
    assert st["step_id"].tolist() == po["step_id"].tolist() and st["stock"].tolist() == po["stock"].tolist()
    ids = st["step_id"].drop_duplicates()
    assert (st.groupby("step_id", sort=False)["stock"].apply(tuple) == tuple(bt.STOCKS)).all()
    n_dev, n_test = ids.str.startswith("d").sum(), ids.str.startswith("t").sum()
    tr = json.loads((OUT / "test_result.json").read_text(encoding="utf-8"))
    assert n_dev == _sel()["chosen_dev_summary"]["steps"]
    assert n_test == tr["test_summary"]["steps"]
    assert len(st) == 4 * (n_dev + n_test)
    if variant == "unhedged":
        assert (st.loc[st["stock"].isin(["RRR", "BYD"]), "net_usd"] == 0).all()


def test_python_out_recomputed_from_steps(parity):
    """python_out.csv must equal inventory.allocate() then orders() on steps.csv, bit for bit."""
    st, po, pp = parity
    p = {"gross_cap_usd": pp["gross_cap_usd"], "part_cap": pp["part_cap"], "neutral_tol": pp["neutral_tol"]}
    tg, od = [], []
    cols = [st[c].to_numpy() for c in ("stock", "net_usd", "current_usd", "limit_usd", "hour_usd_volume_now")]
    for a in range(0, len(st), 4):
        s, n, c, lim, v = (x[a:a + 4] for x in cols)
        net = dict(zip(s, map(float, n)))
        cur = dict(zip(s, map(float, c)))
        target = inv.allocate(net, cur, dict(zip(s, map(float, lim))), p)
        o = {x["stock"]: x["usd"] for x in inv.orders(cur, target, dict(zip(s, map(float, v))), p)}
        for name in s:
            tg.append(target[name] + 0.0)
            od.append(o.get(name, 0.0) + 0.0)
    assert np.array_equal(np.array(tg), po["target_usd"].to_numpy())
    assert np.array_equal(np.array(od), po["order_usd"].to_numpy())


def test_cpp_inventory_matches_python_bitwise(tmp_path, parity):
    exe = bt.ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
    if not exe.exists():
        pytest.skip("ml_trainer.exe not built")
    out = tmp_path / "cpp_out.csv"
    r = subprocess.run([str(exe), "inventory", "--steps", str(PAR / "steps.csv"), "--params", str(PAR / "params.csv"),
                        "--out", str(out)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    _, po, _ = parity
    cp = pd.read_csv(out, float_precision="round_trip")
    assert cp["step_id"].tolist() == po["step_id"].tolist() and cp["stock"].tolist() == po["stock"].tolist()
    assert np.array_equal(cp["target_usd"].to_numpy(), po["target_usd"].to_numpy())
    assert np.array_equal(cp["order_usd"].to_numpy(), po["order_usd"].to_numpy())
