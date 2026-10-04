"""Tests for the participation-cap logic and the sizing/turnover helper in src/step4_final.py (fake price store)."""
import numpy as np
import pandas as pd
import src  # noqa: F401  (memory guard first)
from src import step4_final as sf
from src.lib.engine import LegSpec, Trade


class FakeStore:
    """sigma_adv returns (0.02, ADV$) with a different ADV per name."""
    ADV = {"MGM": 100e6, "WYNN": 100e6, "RRR": 10e6, "BYD": 40e6}

    def sigma_adv(self, sym, d):
        return 0.02, self.ADV[sym]


def _trade(w):
    return Trade(sleeve="A", signal_month="2019-01", info_ts=pd.Timestamp("2019-02-20 17:00", tz="America/New_York"),
                 exit_rule=("hold_days", 5), weight=w, meta={})


def test_cap_binds_on_thinnest_leg():
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
    out, fill = sf.cap_trades([_trade(1.0)], legs, FakeStore(), notional=10e6, cap=0.10)
    # RRR leg = 10M*1/2 = 5M; cap = 10% of 10M = 1M -> scale 0.2
    assert abs(out[0].weight - 0.2) < 1e-9 and abs(fill - 0.2) < 1e-9


def test_cap_not_binding_small_notional_keeps_sign():
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
    out, _ = sf.cap_trades([_trade(-1.5)], legs, FakeStore(), notional=1e5, cap=0.10)
    assert out[0].weight == -1.5


def test_sizing_rows_have_turnover():
    idx = pd.bdate_range("2019-01-01", periods=300)
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, len(idx)), index=idx)
    tr = pd.DataFrame({"d0": [idx[10]], "d1": [idx[40]], "weight": [1.0], "hedge_ratio": [1.0], "skipped_reason": [""]})
    out = sf.sizing_with_turnover(r, [tr])
    assert set(out["sizing"]) == {"base", "vol_target", "half_kelly"} and out["turnover"].notna().all()
