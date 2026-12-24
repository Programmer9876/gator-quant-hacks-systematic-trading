

# =================================================================================================
# F2. D48 forced exits: ("open_on", day) closes the position at the OPEN of `day`
# =================================================================================================
def _open_exit_trade(rule="open_on"):
    """The _hand_world trade, but with a D48 forced exit at the OPEN of 03-07 (meta as sleeves.py writes it)."""
    return Trade("A", "2024-02", et("2024-03-01 09:30"), (rule, pd.Timestamp("2024-03-07")), 0.5,
                 meta={"entry_session": pd.Timestamp("2024-03-01"), "exit_session": pd.Timestamp("2024-03-07")})


def test_a_forced_exit_trade_is_flat_from_the_open_of_its_exit_session_a_normal_one_from_the_close():
    forced, normal = _open_exit_trade("open_on"), _open_exit_trade("close_on")
    live = lambda t, ts: strat._is_live(t, pd.Timestamp(ts).normalize(), as_of_ts=et(ts))   # noqa: E731
    for ts in ("2024-03-01 09:30", "2024-03-06 15:59", "2024-03-07 09:29"):
        assert live(forced, ts) and live(normal, ts), ts
    assert live(forced, "2024-03-07 09:30") is False                  # D48: closed at the open
    assert live(normal, "2024-03-07 09:30") and live(normal, "2024-03-07 15:59")
    assert live(normal, "2024-03-07 16:00") is False                  # unchanged: the close
    assert strat._resolve_exit_date(pd.Timestamp("2024-03-01"), ("open_on", pd.Timestamp("2024-03-07"))) == pd.Timestamp("2024-03-07")
    assert strat.is_open_exit(forced) and not strat.is_open_exit(normal)


def test_decompose_handles_a_forced_open_exit_and_needs_to_be_told_about_it():
    """Real engine, hand-checked: the engine's growth ends at adj_open(d1) = 42.80 (not the 43.00 close the frozen ledger
    books). Without the keys the legs no longer add up to the engine's P&L (the old failure on the 2020-03 trade)."""
    prices, actions, costs, legs, _t = _hand_world()
    trade = _open_exit_trade()
    res = run_trades([trade], legs, prices, costs, base_notional=1_000_000.0, sample="dev")
    assert res.trades.iloc[0]["skipped_reason"] == ""
    fills, pos, acct = L.build_ledger(res, legs, prices, costs, corporate_actions=actions)
    keys = {("A", "2024-02", pd.Timestamp(trade.info_ts))}
    legs_df = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions, open_exit_keys=keys).set_index("symbol")
    n, p0 = 500_000.0, 40.3
    adj0 = 41.0 * (1 - 0.30 / 41.5)                                                   # adj_close(03-01)
    assert legs_df.loc["MGM", "growth_G"] == pytest.approx((41.0 / p0) * (42.8 / adj0), rel=1e-12)    # adj_open(03-07) = 42.80
    assert legs_df.loc["MGM", "engine_gross"] == pytest.approx(n * ((41.0 / p0) * (42.8 / adj0) - 1), rel=1e-12)
    row = res.trades.iloc[0]
    assert legs_df["engine_net"].sum() == pytest.approx(row["net_ret"] * abs(row["weight"]) * 1_000_000.0, abs=1e-6)
    assert legs_df["unexplained"].abs().max() < 1e-9
    checks = RR.reconcile_checks(legs_df.reset_index(), res, fills, acct, 1_000_000.0)
    assert max(checks["engine_trade_pnl_max_abs_diff"], checks["ledger_costs_diff"], checks["ledger_gross_diff"]) < 1e-6
    # control: assume the usual close exit and the legs miss the engine's P&L by thousands of dollars
    blind = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions)
    wrong = RR.reconcile_checks(blind, res, fills, acct, 1_000_000.0)["engine_trade_pnl_max_abs_diff"]
    assert wrong > 1_000.0, wrong


def test_replay_of_a_forced_open_exit_is_in_parity_with_the_real_engine(tmp_path, monkeypatch):
    """The bot sells at the 03-07 OPEN (daily open 42.80 / 51.00 here: no minute bars), the reference fills move to the open
    too, and the whole replay + report reconciles. Control: a reference that keeps the ledger's close exit fails parity."""
    prices, actions, costs, legs, _t = _hand_world()
    trade = _open_exit_trade()
    monkeypatch.setattr(run_bot, "build_reference_trades", lambda md, sleeve_params=None: [trade])
    rep = run_bot.run_replay("2024-03-01", "2024-03-08", pd.DataFrame(), prices, costs, legs=legs, corporate_actions=actions,
                             out_dir=tmp_path / "forced", write_reports=True)
    assert rep["ok"] is True and rep["fills_match"] and rep["holdings_match"], {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    blotter = pd.read_csv(tmp_path / "forced" / "paper_ledger_fills.csv")
    exits = blotter[blotter["shares"] * np.sign(blotter["shares"].iloc[0]) < 0]
    sells = blotter[(blotter["symbol"] == "MGM") & (blotter["shares"] < 0)]
    assert len(sells) == 1 and sells["ts"].iloc[0].startswith("2024-03-07 09:30"), blotter
    assert sells["price"].iloc[0] == 42.8 and sells["liquidity_source"].iloc[0] == "daily_open"
    assert float(blotter[(blotter["symbol"] == "RRR") & (blotter["shares"] > 0)]["price"].iloc[0]) == 51.0       # the short is covered at the open
    assert rep["reconciliation"]["checks"]["engine_trade_pnl_max_abs_diff"] < 1e-6
    assert rep["reconciliation"]["trades_closed_in_window"]["unexplained"] < 1e-9
    assert len(exits) >= 1
    # the position is flat before the 03-07 close: the 03-07 positions-history rows hold nothing
    hist = pd.read_csv(tmp_path / "forced" / "paper_ledger_positions_history.csv")
    assert (hist[hist["date"].astype(str).str.startswith("2024-03-07")]["shares"].abs().sum()) == 0

    build = run_bot.build_ledger
    monkeypatch.setattr(run_bot, "build_ledger", lambda result, *a, **k: build(
        SimpleNamespace(trades=result.trades.drop(columns="exit_at"), daily=result.daily), *a, **k))
    bad = run_bot.run_replay("2024-03-01", "2024-03-08", pd.DataFrame(), prices, costs, legs=legs, corporate_actions=actions)
    assert bad["ok"] is False and bad["fills_match"] is False
