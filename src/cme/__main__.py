"""
CME futures research: real data, classic strategies, AI traders that compete, audits, paper trading.

    python -m src.cme demo                    # one-minute tour on made-up prices, needs only the C++ engine
    python -m src.cme data fetch|build|audit  # get and clean the real data (about 1 GB of public git data)
    python -m src.cme zoo                     # all classic strategies on the development years
    python -m src.cme league                  # train the AI traders year by year and rank them
    python -m src.cme arena                   # duels, Elo, joint decisions, and the stress test
    python -m src.cme holdout plan|run|show   # the locked years
    python -m src.cme paper step|show|replay  # paper trading on the newest closes
    python -m src.cme yahoo import|update     # the newest closes
    python -m src.cme options fetch|build|audit|zoo   # covered calls, puts, spreads, hedges on real option quotes

`zoo`, `league` and `arena` accept further engine options, e.g.  python -m src.cme zoo --rules combo_all --cost 2
Another panel (--panel) that shows years whose locked test has not been run is refused. After 2018 the contest was opened for its own traders
(league, arena); for the rules of `zoo`, for options and for all new strategies the years stay locked until the test of the book (alpha_book.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.cme import engine
from src.cme.data import CME_DATA, DESIGN_END, OUT, _guard


def call(*args) -> int:
    """Run the engine with its output going straight to the screen."""
    from src.cme.holdout import PLAN, guard, new_guard
    who = [n for flag, a in zip(args, args[1:]) if flag == "--agents" for n in str(a).split(",")]          # given twice: the engine takes the last
    tested = bool(who) and {*who} <= {*PLAN["traders"], "council_equal", "council_merit"}
    for flag, panel in zip(args, args[1:]):
        if flag == "--panel":
            guard(panel, tested)
        if flag == "--chain" and (head := Path(f"{panel}.txt")).is_file():
            last = head.read_text().split("\n", 5)[4].split()[-1]            # option quotes after DEV_END: locked like the prices, and no test has opened them yet
            _guard(last)
            new_guard(last)
    exe = engine.binary()
    if exe is None:
        print("the C++ engine is missing: bash cpp/cme_engine/build.sh  (needs g++ with C++20)", file=sys.stderr)
        return 1
    print("$ cme_engine", *args, flush=True)
    return subprocess.run([str(exe), *map(str, args)]).returncode


def demo() -> int:
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    stem = OUT / "demo" / "panel"
    print("MADE-UP PRICES with a hidden slow drift that trend followers can find. This shows how the programs work, not what they earn.\n")
    save_panel(make_panel(n_days=2600, per_group=3, groups=4, seed=1, trend=2.0, start="1996-01-02"), stem)
    who, years = "human_mix,human_long,ridge", ("--from", 20000101, "--split", 20030101)
    return (call("rules", "--panel", stem, "--rules", "long_only,ewmac_32,carry_60,rev_5,combo_all", *years)
            or call("canary", "--panel", stem, "--rules", "ewmac_32,carry_60,combo_all", "--cuts", 3)
            or call("league", "--panel", stem, "--agents", who, *years, "--out", OUT / "demo" / "x")
            or call("arena", "--panel", stem, "--agents", who, *years, "--forecasts", OUT / "demo" / "x", "--out", OUT / "demo" / "x"))


def arena(dev: tuple, out, rest: list[str]) -> int:
    """The duels, then the stress test of the same traders on the same days."""
    from src.cme.holdout import PLAN
    given = dict(zip(rest, rest[1:]))
    if other := {"--forecasts", "--out"} & set(rest):
        print(f"{', '.join(sorted(other))}: for files in another folder call the engine itself, see cpp/cme_engine/README.md", file=sys.stderr)
        return 2
    who = given.get("--agents", ",".join(PLAN["traders"]))
    council = ",".join(n for n in PLAN["council"] if n in who.split(",")) or who
    if failed := call("arena", *dev, "--forecasts", out, "--agents", who, "--council", council, "--out", out, *rest):
        return failed
    built = engine.binary().stat().st_mtime
    if old := [n for n in who.split(",") if out.with_name(f"{out.name}_{n}.forecast").stat().st_mtime < built]:
        print(f"\nnote: the engine is newer than the forecasts of {', '.join(old)}. If one of these traders was changed, run  python -m src.cme league  again")
    print(f"\nnote: the settings of the AI traders were chosen on the years up to {DESIGN_END[:4]}. Part of any lead, star or title earned in those years\n"
          f"      is the luck of the best of many tries. Elo, stars and Sharpe ratios of the later years alone: --eval {int(DESIGN_END[:4]) + 1}0101")
    if ignored := [x for x in rest if x in ("--cost", "--lag", "--whole", "--capital")]:
        print(f"note: {', '.join(ignored)} counted above only. The tables below use the normal rules of the league")
    print(flush=True)
    same = [x for k in ("--panel", "--from", "--eval", "--reps") if k in given for x in (k, given[k])]
    return call("stress", *dev, "--forecasts", out, "--agents", who + ",council_equal,council_merit", "--out", out,
                "--trials", PLAN["trials"], "--trial-sd", PLAN["trial_sd"], *same)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    cmd, rest = argv[0], argv[1:]
    dev, out = ("--panel", CME_DATA / "panel_dev"), OUT / "league"
    OUT.mkdir(parents=True, exist_ok=True)               # the engine cannot create folders
    if cmd == "demo":
        return demo()
    if cmd == "zoo":
        return call("rules", *dev, "--own", 0.5, "--cost-buffer", "--buffer", 0.2, "--out", OUT / "zoo", *rest)
    if cmd == "league":
        return call("league", *dev, "--out", out, *rest)
    if cmd == "arena":
        return arena(dev, out, rest)
    if cmd in ("data", "holdout", "paper", "yahoo", "options"):
        from importlib import import_module
        return import_module(f"src.cme.{dict(options='option_data').get(cmd, cmd)}").main(rest)
    print(f"unknown command: {cmd}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
