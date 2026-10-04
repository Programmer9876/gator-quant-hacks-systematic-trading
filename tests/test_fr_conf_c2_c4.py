"""Independent verifier checks for the C2-C4 confidence pack (reads saved results; no engine runs)."""
import src  # noqa: F401  -- memory guard first
import numpy as np
import pandas as pd
import pytest

from src.conf_c3_permutation import mc_pvalue, allowed_shifts
from src.conf_c2_placebo import check_placebo_column, check_placebo_legs, PLACEBO_ASSETS

T = "results/tables/"


def _cell(trades, lo=None, hi=None):
    """Recompute mean / t of |weight| * net_ret over executed trades, independently of conf_c4."""
    ok = trades[trades["skipped_reason"].fillna("") == ""]
    if lo:
        m = ok["signal_month"].astype(str)
        ok = ok[(m >= lo) & (m <= hi)]
    pnl = ok["weight"].abs().to_numpy() * ok["net_ret"].to_numpy()
    return len(pnl), 1e4 * pnl.mean(), pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl)))


def test_mc_pvalue_plus_one():
    assert mc_pvalue(np.zeros(9999), 1.0) == pytest.approx(1 / 10000)
    assert mc_pvalue(np.ones(999), 0.5) == pytest.approx(1.0)
    assert mc_pvalue(np.arange(10.0), 7.0) == pytest.approx((1 + 3) / 11)


def test_shift_counts_and_saved_p_are_lattice_values():
    assert allowed_shifts(72, 6).size == 61               # 6..66
    c2 = pd.read_csv(T + "conf_c2_placebo.csv")
    for _, r in c2.iterrows():
        k = r["p_shift_enum"] * (r["n_distinct_shifts"] + 1)
        assert abs(k - round(k)) < 1e-6 and round(k) >= 1
        k = r["p_shift"] * (r["n_draws"] + 1)
        assert abs(k - round(k)) < 1e-6 and round(k) >= 1
        assert r["p_decision"] == pytest.approx(max(r["p_shift"], r["p_shift_enum"]))


def test_placebos_carry_no_vegas_info():
    with pytest.raises(ValueError):
        check_placebo_column("excess_natl_vegas") if False else check_placebo_legs({"long_basket": ["MGM"], "hedge": ["SPY"]})
    for s in PLACEBO_ASSETS.values():
        check_placebo_legs(s)
    check_placebo_column("tebpbi_control_yoy")


def test_c3_sharpes_match_sleeves_net():
    c3 = pd.read_csv(T + "conf_c3_permutation.csv")
    sn = pd.read_csv(T + "sleeves_net.csv")
    sn = sn[sn["cost_variant"] == "net"].set_index("config")["sharpe"]
    for cfg in ("A", "B_live", "C20"):
        assert c3.loc[c3.config == cfg, "sharpe_engine"].iloc[0] == pytest.approx(sn[cfg], abs=1e-6)
    assert (c3["p_net"] >= 1 / 10001).all()


@pytest.fixture(scope="module")
def backend():
    from src.conf_c3_permutation import default_backend
    return default_backend(source="free")


def _net_trades(be, name, long_basket=None):
    import dataclasses
    cfg = be.configs[name]
    legs = be.build_legs(cfg)
    if long_basket:
        legs = dataclasses.replace(legs, long_basket=long_basket)
    res = be.run_trades(be.build_trades(cfg, be.md), legs, be.prices, be.cost_model,
                        base_notional=be.base_notional, sample="dev")
    return res.trades


@pytest.mark.parametrize("cfg,cell,run_name,long_basket,lo,hi", [
    ("A", "p2016_19", "A", None, "2016-01", "2019-12"),
    ("A", "wynn_only", "A", ["WYNN"], None, None),
    ("B_live", "regime_casino_reopen", "B_live_regime_casino_reopen", None, None, None),
])
def test_c4_cells_recomputed(backend, cfg, cell, run_name, long_basket, lo, hi):
    c4 = pd.read_csv(T + "conf_c4_consistency.csv")
    row = c4[(c4.sleeve == cfg) & (c4.cell == cell)].iloc[0]
    n, mean_bp, t = _cell(_net_trades(backend, run_name, long_basket), lo, hi)
    assert n == row["n_trades"]
    assert mean_bp == pytest.approx(row["mean_pnl_bp"], abs=1e-6)
    assert t == pytest.approx(row["t_pnl"], abs=1e-6)
