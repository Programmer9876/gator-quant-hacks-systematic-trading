# One-off patch script (bot_fix): edits the replay CLI in src/bot/run_bot.py (label, holdout window, default folder).
p = "src/bot/run_bot.py"
s = open(p, encoding="utf-8").read()


def sub(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, 1)


sub('''def _run_replay_cli(args, limits: RiskLimits) -> int:
    model_data = load_model_data()
    prices = PriceStore()
    costs = default_costs()
    print(f"Replay {args.start} .. {args.end} on the development sample (real prices, fills, fees); the "
          f"backtest it must reproduce is built afterwards.", flush=True)
    kwargs = {"out_dir": args.out_dir} if args.out_dir else {}
    try:
        report = run_replay(args.start, args.end, model_data, prices, costs, write_reports=True, limits=limits,
                            progress=_month_progress(), **kwargs)
    except PermissionError as e:
        print(f"REFUSED: {e}")
        return 2''', '''def _run_replay_cli(args, limits: RiskLimits) -> int:
    prices = PriceStore()
    costs = default_costs()
    sample = "the 2025-26 holdout window (RUN_HOLDOUT=1)" if pd.Timestamp(args.end) > pd.Timestamp(DEV_END) else "the development sample"
    print(f"Replay [{args.label}] {args.start} .. {args.end} on {sample} (real prices, fills, fees); the "
          f"backtest it must reproduce is built afterwards.", flush=True)
    # a replay never touches the paper account: its own folder per label and window unless --out-dir says otherwise
    out_dir = args.out_dir or str(BOT_DIR / f"replay_{args.label}_{args.start}_{args.end}")
    try:
        model_data = load_model_data_for(args.end)
        report = run_replay(args.start, args.end, model_data, prices, costs, write_reports=True, limits=limits,
                            progress=_month_progress(), out_dir=out_dir, label=args.label)
    except PermissionError as e:
        print(f"REFUSED: {e}")
        return 2''')
sub('''    print(replay_report.header_text(first, log[-1]["date"], len(log), report["start_capital"], base, costs, limits))''',
    '''    print(replay_report.header_text(first, log[-1]["date"], len(log), report["start_capital"], base, costs, limits,
                                    args.label))''')
sub('''    p.add_argument("--end", default=None, help="--mode replay: last session (YYYY-MM-DD, development sample only)")''',
    '''    p.add_argument("--end", default=None,
                   help="--mode replay: last session (YYYY-MM-DD). Up to 2024-12-31 (development sample); later, up to "
                        "2026-09-30, only with the holdout unlocked (set RUN_HOLDOUT=1)")
    p.add_argument("--label", default="v1",
                   help="--mode replay: the strategy version printed in the reports (v1 = the pre-registered strategy, the "
                        "only one this bot trades)")''')
sub('''                   help="where the ledger and reports go (replay default: results/bot/replay; paper default: results/bot)")''',
    '''                   help="where the ledger and reports go (replay default: results/bot/replay_<label>_<start>_<end>; "
                        "paper default: results/bot)")''')
# module docstring
sub('''    that ends after config.DEV_END is refused (D20 / D37).''',
    '''    that ends after config.DEV_END is refused (D20 / D37) unless the owner unlocked the holdout (env
    RUN_HOLDOUT=1): then it may run to 2026-09-30 with the SAME frozen v1 rules (--label v1; nothing is tuned).''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
