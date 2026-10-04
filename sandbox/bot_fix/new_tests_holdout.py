

def test_holdout_window_moves_the_sleeve_wall_only_inside_the_call_and_never_past_2026_09(monkeypatch):
    """`load_model_data_for(end)`: development sample by default; a 2025-26 end needs RUN_HOLDOUT=1, moves the sleeve wall
    out to the window end for that one read only, and never goes past the holdout's end (D44)."""
    wall = lambda: (strat.sleeves.DEV_END_MONTH, strat.sleeves.DEV_END_TS)            # noqa: E731
    before, seen = wall(), []
    monkeypatch.setattr(run_bot, "load_model_data", lambda: seen.append(wall()) or pd.DataFrame())
    monkeypatch.setattr(run_bot, "allow_holdout", lambda: False)
    run_bot.load_model_data_for("2024-12-31")                                          # development: no switch needed
    assert seen == [before]
    with pytest.raises(PermissionError, match="holdout is locked"):
        run_bot.load_model_data_for("2025-06-30")
    monkeypatch.setattr(run_bot, "allow_holdout", lambda: True)
    run_bot.load_model_data_for("2026-09-30")
    assert seen[-1] == ("2026-09", pd.Timestamp("2026-09-30")) and wall() == before    # moved for the read, then put back
    with pytest.raises(PermissionError, match="after the holdout"):
        run_bot.load_model_data_for("2026-10-01")
    assert wall() == before


def test_a_replay_that_runs_into_2025_asks_the_engine_for_the_holdout_sample(paper_world, tmp_path, monkeypatch):
    """With the holdout unlocked, a window past 2024-12-31 is run with sample="all" (the engine's "dev" sample would drop every
    2025-26 trade and the replay would have nothing to compare); a window inside 2024 keeps "dev". Later than 2026-09-30: refused."""
    md = paper_world["md"]
    prices = store(_synthetic_closes_for(md))
    seen = []

    def recorder(trades, legs, prices_, costs, base_notional=1_000_000.0, sample="all"):
        seen.append(sample)
        return fake_run_trades(trades, legs, prices_, costs, base_notional=base_notional, sample=sample)

    monkeypatch.setattr(run_bot, "allow_holdout", lambda: True)
    run_bot.run_replay("2025-01-02", "2025-01-10", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "a",
                       corporate_actions=ZERO_CORP_ACTIONS)
    run_bot.run_replay("2024-12-02", "2024-12-31", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "b",
                       corporate_actions=ZERO_CORP_ACTIONS)
    assert seen == ["all", "dev"]
    with pytest.raises(PermissionError, match="after the holdout"):
        run_bot.run_replay("2026-09-01", "2026-10-02", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "c")
    assert not (tmp_path / "c").exists()
