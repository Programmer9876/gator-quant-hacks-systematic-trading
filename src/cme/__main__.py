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

`zoo`, `league` and `arena` accept further engine options, e.g.  python -m src.cme zoo --rules combo_all --cost 2
Another panel (--panel) that shows years whose locked test has not been run is refused.
"""
from __future__ import annotations

import subprocess
import sys

from src.cme import engine
from src.cme.data import CME_DATA, OUT


def call(*args) -> int:
    """Run the engine with its output going straight to the screen."""
    from src.cme.holdout import guard
    for flag, panel in zip(args, args[1:]):
        if flag == "--panel":
            guard(panel)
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


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    cmd, rest = argv[0], argv[1:]
    dev, out = ("--panel", CME_DATA / "panel_dev"), OUT / "league"
    if cmd == "demo":
        return demo()
    if cmd == "zoo":
        return call("rules", *dev, "--own", 0.5, "--cost-buffer", "--buffer", 0.2, "--out", OUT / "zoo", *rest)
    if cmd == "league":
        return call("league", *dev, "--out", out, *rest)
    if cmd == "arena":
        from src.cme.holdout import PLAN
        who = ",".join(PLAN["traders"])
        return (call("arena", *dev, "--forecasts", out, "--agents", who, "--council", ",".join(PLAN["council"]), "--out", out, *rest)
                or call("stress", *dev, "--forecasts", out, "--agents", who + ",council_equal,council_merit", "--out", out,
                        "--trials", PLAN["trials"], "--trial-sd", PLAN["trial_sd"]))
    if cmd in ("data", "holdout", "paper", "yahoo"):
        from importlib import import_module
        return import_module(f"src.cme.{cmd}").main(rest)
    print(f"unknown command: {cmd}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
