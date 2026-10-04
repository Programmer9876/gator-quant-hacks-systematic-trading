"""
test_step7_v1_targets.py -- the engine TARGET loader of src/step7_train.py (model v1).

The code under test was prepared AHEAD of the real Step 2-4 run, so every table here is SYNTHETIC: the
gross table is written by the REAL src/step2_sleeves.run_configs and the net table by the REAL
src/step3_costs.run_cost_variant, both driven by a fake engine whose "true" long-spread return of each
month is known (tests/test_step7_support.py). Expected targets are computed from that hidden truth, not
from the loader's own formulas.

Run: python -m pytest -q tests/test_step7_v1_targets.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from tests.test_step7_support import (FULL_COSTS, PRICES_SENTINEL, TRADE_COLUMNS, make_world, unit_cost)

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("targets_world"), end="2019-12")


# ----------------------------------------------------------------------------------------------
# unit-weight semantics, by hand
# ----------------------------------------------------------------------------------------------
def _table(rows):
    df = pd.DataFrame(rows, columns=["sleeve", "signal_month", "d0", "d1", "weight", "gross_ret", "cost_ret", "net_ret",
                                     "skipped_reason"])
    for c in ("d0", "d1"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_unit_weight_removes_the_direction_but_keeps_the_cost_drag():
    # Short bet (weight -1.5): the basket beat the hedge by +1.2%, so the engine booked gross -1.2%
    # per unit |weight| and a -0.05% cost. The unit-weight LONG-spread return is +1.2% gross, +1.15% net.
    # Long bet (weight +0.8): gross +0.4%, cost -0.04% -> +0.4% / +0.36%.
    tbl = _table([
        ("A", "2017-01", "2017-02-21", "2017-03-01", -1.5, -0.012, -0.0005, -0.0125, ""),
        ("A", "2017-02", "2017-03-21", "2017-03-30", 0.8, 0.004, -0.0004, 0.0036, ""),
    ])
    out = s7.unit_weight_table(s7.read_trade_table(tbl))
    assert out.loc["2017-01", "y_gross"] == pytest.approx(0.012)
    assert out.loc["2017-01", "cost_unit"] == pytest.approx(0.0005)
    assert out.loc["2017-01", "y_net"] == pytest.approx(0.0115)
    assert out.loc["2017-02", "y_gross"] == pytest.approx(0.004)
    assert out.loc["2017-02", "y_net"] == pytest.approx(0.0036)


def test_pnl_formula_returns_the_engines_own_number_at_the_sleeves_weight_and_never_gains_from_cost():
    # The Sleeve bet SHORT (weight -1.5); the engine booked gross -1.2% and cost -0.05% per unit |weight|.
    w, gross, cost = -1.5, -0.012, -0.0005
    y_gross, cost_unit = np.sign(w) * gross, -cost
    y_net = y_gross - cost_unit
    # at the Sleeve's own weight the P&L per unit base notional is exactly |w| * net_ret (the engine's number)
    pnl_short = s7.monthly_pnl([w], [y_gross], [cost_unit])[0]
    assert pnl_short == pytest.approx(abs(w) * (gross + cost))
    # the naive m * y_net would book the cost as a GAIN on a short (here +0.15% of notional too high)
    naive_short = w * y_net
    assert naive_short == pytest.approx(pnl_short + 2 * abs(w) * cost_unit)
    assert pnl_short < naive_short
    # on the long side the two coincide: the cost is a drag either way
    pnl_long = s7.monthly_pnl([-w], [y_gross], [cost_unit])[0]
    assert pnl_long == pytest.approx(abs(w) * (y_gross - cost_unit))
    assert pnl_long == pytest.approx((-w) * y_net)


@pytest.mark.parametrize("bad, message", [
    ({"weight": 0.0}, "zero/missing weight"),
    ({"gross_ret": np.nan}, "zero/missing weight"),
    ({"net_ret": 0.5}, "net_ret != gross_ret"),
    ({"cost_ret": 0.001, "net_ret": 0.013}, "cost_ret must be <= 0"),
])
def test_read_trade_table_refuses_inconsistent_executed_rows(bad, message):
    row = dict(sleeve="A", signal_month="2017-01", d0="2017-02-21", d1="2017-03-01", weight=1.0, gross_ret=0.012,
               cost_ret=-0.0005, net_ret=0.0115, skipped_reason="")
    row.update(bad)
    tbl = _table([tuple(row[c] for c in ["sleeve", "signal_month", "d0", "d1", "weight", "gross_ret", "cost_ret", "net_ret", "skipped_reason"])])
    with pytest.raises(ValueError, match=message):
        s7.read_trade_table(tbl)


def test_read_trade_table_refuses_a_duplicate_month_and_a_holdout_exit():
    a = ("A", "2017-01", "2017-02-21", "2017-03-01", 1.0, 0.01, -0.0005, 0.0095, "")
    with pytest.raises(ValueError, match="duplicate"):
        s7.read_trade_table(_table([a, a]))
    late = ("A", "2024-12", "2024-12-23", "2025-01-13", 1.0, 0.01, -0.0005, 0.0095, "")
    with pytest.raises(ValueError, match="holdout"):
        s7.read_trade_table(_table([late]))
    # the same row is fine when the engine SKIPPED it (that is what a straddling trade looks like)
    skipped = ("A", "2024-12", "2024-12-23", "2025-01-13", 1.0, np.nan, np.nan, np.nan, "straddles_holdout")
    out = s7.read_trade_table(_table([skipped]))
    assert s7.unit_weight_table(out).empty


def test_read_trade_table_names_the_missing_columns():
    with pytest.raises(ValueError, match="missing column"):
        s7.read_trade_table(pd.DataFrame({"signal_month": ["2017-01"], "weight": [1.0]}))


# ----------------------------------------------------------------------------------------------
# the loader against tables written by the real Step 2 / Step 3 code
# ----------------------------------------------------------------------------------------------
def test_loader_recovers_the_hidden_unit_weight_returns_from_step2_and_step3_files(world):
    tg = s7.load_engine_targets("A", tables_dir=world.tables_dir)
    assert tg.has_net and tg.config == "A"
    assert tg.sources["gross"].endswith("trades_A.csv") and tg.sources["net"].endswith("trades_A_net.csv")
    weights = {t.signal_month: t.weight for t in world.trades}
    assert set(tg.table.index) == set(weights) and len(weights) > 20
    for month, w in weights.items():
        row = tg.table.loc[month]
        assert row["weight"] == pytest.approx(w)
        assert row["y_gross"] == pytest.approx(world.spread[month])                     # direction removed
        assert row["cost_unit"] == pytest.approx(unit_cost(w))                           # cost drag, >= 0
        assert row["y_net"] == pytest.approx(world.spread[month] - unit_cost(w))
    assert (tg.table["cost_unit"] > 0).all()


def test_loader_dates_come_from_the_engine_trade_not_from_the_features(world):
    tg = s7.load_engine_targets("A", tables_dir=world.tables_dir)
    by_month = {t.signal_month: t for t in world.trades}
    for month, t in list(by_month.items())[:10]:
        assert tg.table.loc[month, "d0"] == pd.Timestamp(t.meta["entry_session"]).normalize()
        assert tg.table.loc[month, "d1"] == pd.Timestamp(t.meta["exit_session"]).normalize()


def test_net_equals_gross_when_the_cost_model_is_zero_and_target_gross_needs_no_net_table(world, tmp_path):
    only_gross = tmp_path / "t"
    only_gross.mkdir()
    (only_gross / "trades_A.csv").write_bytes((world.tables_dir / "trades_A.csv").read_bytes())
    tg = s7.load_engine_targets("A", tables_dir=only_gross)
    assert not tg.has_net
    assert any("NET target unavailable" in n for n in tg.notes)
    # y_net == y_gross because the table has no costs; the gross target is fine, the net target is refused
    assert np.allclose(tg.table["y_net"], tg.table["y_gross"])
    frame = pd.DataFrame({"data_month": ["2017-03"], "decision_ts": ["2017-04-20"]})
    with pytest.raises(s7.TargetUnavailable, match="engine_net needs a per-trade NET"):
        s7.attach_targets(frame, "data_month", s7.ENGINE_NET, tg)
    out = s7.attach_targets(frame, "data_month", s7.ENGINE_GROSS, tg)
    assert out["_cost_unit"].iloc[0] == 0.0 and out["_y"].iloc[0] == out["_y_gross"].iloc[0]


def test_a_table_that_already_carries_costs_serves_as_the_net_table(world, tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    (d / "trades_A.csv").write_bytes((world.tables_dir / "trades_A_net.csv").read_bytes())    # Step 3 overwrote it
    tg = s7.load_engine_targets("A", tables_dir=d)
    assert tg.has_net and any("already carries non-zero costs" in n for n in tg.notes)


def test_explicit_paths_override_the_discovery(world, tmp_path):
    tg = s7.load_engine_targets("A", tables_dir=tmp_path / "empty", gross_csv=world.tables_dir / "trades_A.csv",
                                net_csv=world.tables_dir / "trades_A_net.csv")
    assert tg.has_net and len(tg.table) > 20


def test_a_net_table_from_a_different_trade_list_is_refused(world):
    gross = pd.read_csv(world.tables_dir / "trades_A.csv")
    net = pd.read_csv(world.tables_dir / "trades_A_net.csv")
    shifted = net.copy()
    shifted.loc[shifted.index[3], "weight"] = shifted.loc[shifted.index[3], "weight"] + 0.25      # another z
    with pytest.raises(ValueError, match="disagree on weight"):
        s7.load_engine_targets("A", gross_df=gross, net_df=shifted)
    fewer = net.iloc[:-2]
    with pytest.raises(ValueError, match="execute different months"):
        s7.load_engine_targets("A", gross_df=gross, net_df=fewer)


def test_missing_tables_raise_with_an_instruction(tmp_path):
    with pytest.raises(s7.TargetUnavailable, match="step2_sleeves"):
        s7.load_engine_targets("A", tables_dir=tmp_path)


def test_variant_config_without_its_own_table_falls_back_to_the_primary_one(world):
    tg = s7.load_engine_targets("A_skip_covid_base", tables_dir=world.tables_dir)
    assert tg.config == "A" and any("used the 'A' table" in n for n in tg.notes)
    with pytest.raises(s7.TargetUnavailable):
        s7.load_engine_targets("A_skip_covid_base", tables_dir=world.tables_dir, fallback_config=None)


def test_months_the_engine_skipped_have_no_target_not_a_zero(tmp_path):
    w = make_world(tmp_path, end="2018-12", skip_months=("2017-06", "2017-07"))
    tg = s7.load_engine_targets("A", tables_dir=w.tables_dir)
    assert "2017-06" not in tg.table.index and "2017-07" not in tg.table.index
    assert tg.skipped == {"2017-06": "leg_fill_mismatch", "2017-07": "leg_fill_mismatch"}
    frame = pd.DataFrame({"data_month": ["2017-05", "2017-06", "2017-08"]})
    out = s7.attach_targets(frame, "data_month", s7.ENGINE_NET, tg)
    assert out["_y"].iloc[0] == pytest.approx(tg.table.loc["2017-05", "y_net"])
    assert np.isnan(out["_y"].iloc[1]) and np.isnan(out["_y_gross"].iloc[1])        # missing, NOT zero
    assert out["_y"].iloc[2] == pytest.approx(tg.table.loc["2017-08", "y_net"])


def test_attach_targets_for_a_plain_column_keeps_the_old_behaviour():
    frame = pd.DataFrame({"data_month": ["2017-01", "2017-02"], "target_proxy": [0.01, np.nan]})
    out = s7.attach_targets(frame, "data_month", "target_proxy", None)
    assert out["_y"].tolist()[0] == 0.01 and np.isnan(out["_y"].iloc[1])
    assert (out["_cost_unit"] == 0.0).all() and out["_y_gross"].equals(out["_y"])
    with pytest.raises(KeyError):
        s7.attach_targets(frame, "data_month", "no_such_column", None)


def test_compute_net_trades_via_step3_uses_the_same_trade_list_and_cost_hook(world):
    """The in-process fallback (--net-from-step3): Step 2's own builder + Step 3's run_cost_variant. With the fake
    engine it must reproduce the net table that run_cost_variant wrote to disk, and the loader must accept it
    together with the gross file (same trade list -> the cross-check passes)."""
    net = s7.compute_net_trades_via_step3("A", md=world.md, prices=PRICES_SENTINEL, run_trades_fn=world.fake_run_trades,
                                          cost_model=FULL_COSTS)
    assert list(net.columns) == TRADE_COLUMNS
    on_disk = pd.read_csv(world.tables_dir / "trades_A_net.csv")
    np.testing.assert_allclose(net["net_ret"].to_numpy(float), on_disk["net_ret"].to_numpy(float))
    tg = s7.load_engine_targets("A", tables_dir=world.tables_dir, net_df=net, net_csv=None)
    assert tg.has_net
    with pytest.raises(s7.TargetUnavailable, match="no config named"):
        s7.compute_net_trades_via_step3("NOPE", md=world.md, prices=PRICES_SENTINEL, run_trades_fn=world.fake_run_trades,
                                        cost_model=FULL_COSTS)


def test_resolve_engine_targets_prefers_the_variants_own_config(world, tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    for name in ("trades_A.csv", "trades_A_net.csv"):
        (d / name).write_bytes((world.tables_dir / name).read_bytes())
    # a variant-specific pair of tables (here: copies with a recognisable change in one month's spread)
    gross = pd.read_csv(d / "trades_A.csv")
    net = pd.read_csv(d / "trades_A_net.csv")
    gross.loc[0, "gross_ret"] *= 2
    net.loc[0, "gross_ret"] *= 2
    net.loc[0, "net_ret"] = net.loc[0, "gross_ret"] + net.loc[0, "cost_ret"]
    gross.loc[0, "net_ret"] = gross.loc[0, "gross_ret"]
    gross.to_csv(d / "trades_A_skip_covid_base.csv", index=False)
    net.to_csv(d / "trades_A_skip_covid_base_net.csv", index=False)
    tg = s7.resolve_engine_targets("skip_covid_base", tables_dir=d)
    assert tg.config == "A_skip_covid_base" and not any("used the" in n for n in tg.notes)   # its own tables, no fallback
    prim = s7.resolve_engine_targets("primary", tables_dir=d)
    m0 = gross.loc[0, "signal_month"]
    assert tg.table.loc[m0, "y_gross"] == pytest.approx(2 * prim.table.loc[m0, "y_gross"])
