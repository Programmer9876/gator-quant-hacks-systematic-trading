"""Verifier (round 1) spot checks of the fix_engine stage: D47 / D48 / D51 / turnover on the REAL dev inputs.
No P&L is computed (Steps 2-4 are not run); only the trade lists the sleeve builders plan."""
import src  # noqa: F401  (memory guard first)

import numpy as np
import pandas as pd
import pytest

from src.lib import sleeves as S
from src.lib import metrics as M

TZ = "America/New_York"


@pytest.fixture(scope="module")
def md():
    return S.load_model_data()


@pytest.fixture(scope="module")
def regime():
    return S.load_regime_daily().copy()


def _builders():
    return {
        "A": lambda md, p: S.build_sleeve_A(md, params=p),
        "B_live": lambda md, p: S.build_sleeve_B(md, version="live", params=p),
        "C20": lambda md, p: S.build_sleeve_C(md, hold_days=20, params=p),
    }


def _entry(t):
    return pd.Timestamp(t.meta["entry_session"]).normalize()


# ---- D48 canary: flip the regime flags AFTER T -> trades entered at/before T keep weight and z ----
@pytest.mark.parametrize("cut", ["2018-06-30", "2020-03-10", "2020-03-16", "2021-07-01", "2022-03-01"])
@pytest.mark.parametrize("name", ["A", "B_live", "C20"])
@pytest.mark.parametrize("col_regime", [("restricted", "policy"), ("r3", "r3"), ("restricted", "base_effect_guard")])
def test_regime_flip_after_T_changes_nothing_decided_at_or_before_T(md, regime, cut, name, col_regime):
    col, reg = col_regime
    T = pd.Timestamp(cut)
    pert = regime.copy()
    after = pert.index > T
    pert.loc[after, col] = 1 - pert.loc[after, col].fillna(0).astype(int)
    b = _builders()[name]
    base = b(md, {"regime": reg, "regime_daily": regime})
    alt = b(md, {"regime": reg, "regime_daily": pert})
    # entry at the open of session S uses the row dated S-1, so trades entering on or before T+1 day are decided <= T
    keyb = {t.signal_month: t for t in base if _entry(t) <= T + pd.Timedelta(days=1)}
    keya = {t.signal_month: t for t in alt if _entry(t) <= T + pd.Timedelta(days=1)}
    assert set(keyb) == set(keya)
    for m in keyb:
        assert keyb[m].weight == pytest.approx(keya[m].weight)
        assert keyb[m].info_ts == keya[m].info_ts
        # an exit may move (forced exit) but never to a day at or before T
        if keyb[m].exit_rule != keya[m].exit_rule:
            assert pd.Timestamp(keya[m].exit_rule[1]) > T


# ---- D48: no entry while RESTRICTED is usable; B_live 2020-02 exits at the 2020-03-18 open ----
def test_primary_no_entry_while_restricted_and_closure_exit(md, regime):
    for name, b in _builders().items():
        for t in b(md, {"regime": "policy", "regime_daily": regime}):
            assert S.regime_flag_usable(_entry(t), "restricted", regime) == 0, (name, t.signal_month)
            assert t.signal_month not in {"2020-03", "2020-04", "2021-06", "2021-11"}
    bl = {t.signal_month: t for t in S.build_sleeve_B(md, version="live", params={"regime": "policy"})}
    t = bl.get("2020-02")
    assert t is not None and t.exit_rule[0] == "open_on"
    assert pd.Timestamp(t.exit_rule[1]).normalize() == pd.Timestamp("2020-03-18")


# ---- D47: control month never later than the decision allows; perturbing unpublished controls changes nothing ----
def test_B_live_control_public_at_decision_and_perturbation(md):
    trades = S.build_sleeve_B(md, version="live", params={"regime": "policy"})
    pub = dict(zip(md["month"], md["opsnet_public"]))
    for t in trades:
        cm = t.meta["control_month"]
        assert cm <= t.signal_month
        assert pd.Timestamp(f"{pd.Timestamp(pub[cm]).date()} 17:00", tz=TZ) <= t.info_ts
    # set every control whose OPSNET release is after a given trade's decision to garbage -> its weight is unchanged
    t0 = trades[len(trades) // 2]
    md2 = md.copy()
    late = pd.to_datetime(md2["opsnet_public"]).dt.tz_localize(TZ) + pd.Timedelta(hours=17) > t0.info_ts
    md2.loc[late, "natl_control_yoy"] = 999.0
    alt = {t.signal_month: t for t in S.build_sleeve_B(md2, version="live", params={"regime": "policy"})}
    assert alt[t0.signal_month].weight == pytest.approx(t0.weight)


def test_as_implemented_variant_is_disclosed_and_differs(md):
    a = S.build_sleeve_B(md, version="live", params={"regime": "policy", "control_timing": "as_implemented"})
    p = S.build_sleeve_B(md, version="live", params={"regime": "policy"})
    assert all(t.meta["control_timing"] == "as_implemented" for t in a)
    assert all(t.meta["control_timing"] == "public_date" for t in p)
    wa = {t.signal_month: t.weight for t in a}
    assert any(abs(wa.get(t.signal_month, 0) - t.weight) > 1e-9 for t in p)


# ---- variants REPLACE the mask: the A1 window does not also block on the policy flag ----
def test_window_variant_does_not_layer_policy_mask(md, regime):
    m = S.RegimeMask(md, {**S.DEFAULT_PARAMS, "regime": "covid_flat_to_2021"})
    # 2022-01 lies outside the D43 window but is NOT outside the policy mask's base-effect; only the window acts
    assert m.skip_reason("2022-01") is None
    reason, rule, forced = m.check_trade(pd.Timestamp("2021-10-01"), pd.Timestamp("2021-10-20"), ("close_on", 0))
    assert reason == "covid_window_overlap"  # window rule, not "restricted_entry_blocked"


# ---- D51 independent recomputation ----
def test_half_kelly_by_hand_and_past_only():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2016-01-01", periods=800)
    r = pd.Series(rng.normal(4e-4, 0.01, len(idx)), index=idx)
    f = M.half_kelly_scale(r, warmup_trades=10 ** 9)  # warm-up by months only
    i = 600
    mu, var = r.iloc[:i].mean(), r.iloc[:i].var(ddof=1)
    assert f.iloc[i] == pytest.approx(min(4.0, 0.5 * max(0.0, mu) / var))
    assert (f[idx < idx[0] + pd.Timedelta(days=360)] == 1.0).all()
    r2 = r.copy()
    r2.iloc[i:] = 0.5
    assert np.allclose(M.half_kelly_scale(r2, warmup_trades=10 ** 9).iloc[: i + 1], f.iloc[: i + 1])


def test_turnover_formula():
    tr = pd.DataFrame({"skipped_reason": ["", "", "x"], "weight": [1.0, -0.5, 2.0], "hedge_ratio": [1.0, 0.0, 1.0],
                       "d0": ["2020-01-02", "2020-06-01", "2020-07-01"], "d1": ["2020-02-01", "2021-01-01", "2020-08-01"]})
    out = M.turnover(tr, base_notional=1e6, years=1.0)
    assert out["turnover"] == pytest.approx(2 * (1.0 * 2 + 0.5 * 1))
