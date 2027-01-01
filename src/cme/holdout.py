"""
holdout.py -- the locked years. This file is the plan; it is committed BEFORE any strategy result after 2018 is computed.

    python -m src.cme.holdout plan               # what will be tested and what counts as a success
    python -m src.cme.holdout run main           # 2019-01-01 .. 2024-03-28, once
    python -m src.cme.holdout run newer          # 2024-03-29 .. 2025-09-22, 25 markets
    python -m src.cme.holdout run yahoo          # 2025-09-23 .. newest free close, 11 markets, no carry data
    python -m src.cme.holdout show               # all runs so far, also broken-off ones

A holdout is worth something only if it cannot be used twice without a trace. So:
  * a line "started" is written to log.jsonl before anything is computed, a line "finished" with the results afterwards;
  * a window that was started cannot be run again without --again "reason", and the reason stays in the log;
  * results are not part of the repository, so every opened window is also written down in OPENED below and committed;
  * the code must be committed; the commit, a fingerprint of the code and of the data, and the plan are part of the line;
  * the engine is rebuilt from the committed code;
  * the window "main" comes first, because the files of the later windows contain its years;
  * before the results are shown, the years up to 2018 are compared with a run that never saw the later years. They must
    agree exactly, otherwise something looks into the future and there is no result.
The traders keep learning inside the window, once a year from data up to that day, as they would in real life.
Only the window "main" decides. The other two are a year or so long: their numbers are shown, but whatever they are, they
prove nothing (the 95% range of a Sharpe ratio over 1.5 years is about plus or minus 1.6).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import engine
from src.cme.data import CME_DATA, DEV_END, FORWARD_END, HOLDOUT_END, OUT, build_panel, load_panel, save_panel
from src.cme.paper import alone, data_id
from src.cme.universe import CORE, UNIVERSE
from src.config import ROOT

PLAN = {
    # CORE = 43 markets. Bitcoin and Ether are in the list only because we know what became of them: second line, no verdict.
    "markets": [c.sym for c in CORE],
    # The champion is the plain average of the council. Its members follow from a rule written down before any result of an AI
    # trader after 2012 was seen: the classic mix, and every AI trader whose reviewer accepted it as clean, whatever its
    # results. If a newer trader uses the method of an older one, only the newer one sits in the council. So: forest, not
    # trees; rl_learned, not rl, which learns nothing; ridge and linear both, because one learns all weights and the other
    # keeps the textbook ones. Two more traders were not finished and never reviewed, so they are not part of the contest.
    "champion": "council_equal",
    "council": ["human_mix", "ridge", "linear", "forest", "mlp", "lstm", "rl_learned", "network", "experts", "allocator"],
    # All who compete. The first one holds the title at the start.
    "traders": ["human_mix", "human_trend", "human_long", "ridge", "linear", "trees", "forest", "mlp", "lstm", "rl", "rl_learned", "network", "experts", "allocator"],
    "windows": {"main": ("2019-01-01", HOLDOUT_END), "newer": ("2024-03-29", FORWARD_END), "yahoo": ("2025-09-23", None)},
    # One question decides: is the champion's net Sharpe ratio in the window "main" above zero (one-sided, block bootstrap)?
    "alpha": 0.05,
    # Free closes are a good stand-in for the contract we hold only in these markets (5-day correlation above .9 in 2024-25).
    "yahoo_markets": ["ES", "NQ", "ZF", "ZN", "ZB", "GC", "SI", "HG", "CL", "ZW", "ZS"],
    # What we expect: less than the development result, because the best of many was picked and because edges fade.
    "expected_sharpe": 0.7,
    # Attempts on the development years: 86 rules, 45 ways of sizing, 6 rules left out, and about 400 test runs of the authors
    # and reviewers of the AI traders (also of the two that were not finished), rounded up. `python -m src.cme arena` asks
    # whether the best of so many can be luck. Chance alone would spread the Sharpe ratios of 34 years by 0.17; 0.3 is
    # stricter. In the locked years only those who compete count.
    "trials": 600,
    "trial_sd": 0.3,
}
# Windows that have been opened, and when. Filled in by hand after a run, so that a new clone knows it too.
OPENED: dict[str, str] = {
    "main": "2026-12-24 01:53 UTC (commit 28f1190): net Sharpe 1.00, 95% range 0.14 to 1.90, PASSED",
    "newer": "2026-12-24 02:02 UTC (commit 21646b0): net Sharpe 0.11, 95% range -1.17 to 1.39, too short to decide anything",
    "yahoo": "2026-12-24 02:08 UTC (commit f29cbc5): net Sharpe 0.21, 95% range -1.47 to 1.87, too short to decide anything",
}
CODE = ["src/cme", "src/config.py", "cpp/cme_engine"]
FOLDER = OUT / "holdout"


def code_state() -> dict:
    """Commit, uncommitted changes of the code that matters, and a fingerprint of that code."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    h = hashlib.sha256()
    for f in sorted(git("ls-files", "--", *CODE).split("\n")):
        if f:
            h.update(f.encode() + (ROOT / f).read_bytes())
    return {"commit": git("rev-parse", "HEAD").strip(), "changed": git("status", "--porcelain", "--", *CODE).split("\n")[:-1], "code": h.hexdigest()[:16]}


def log() -> list[dict]:
    f = FOLDER / "log.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.is_file() else []


def _write(entry: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(FOLDER / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds")} | entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def looks(window: str) -> list[str]:
    """When this window was opened, first look first: from the log or, on a computer without it, from OPENED."""
    return [e["time"] for e in log() if e["window"] in (window, "all") and e["event"] != "finished"] or [OPENED[w] for w in (window,) if w in OPENED]


def finished(window: str) -> bool:
    return window in OPENED or any(e["window"] == window and e["event"] == "finished" and "table" in e for e in log())


def readable(window: str) -> bool:
    """Could anybody have read results of this window? After a finished run, after one that broke off when its first table
    (x_net.csv) was already written, and after the lock was given up."""
    return finished(window) or any(e["window"] == "all" or (e["window"] == window and (FOLDER / e["folder"] / "x_net.csv").is_file()) for e in log())


def still_locked(last_day: str = "9999-12-31") -> list[str]:
    """Windows that data up to this day would show although their test has not been run (nor the lock given up)."""
    given_up = any(e["window"] == "all" for e in log())
    return [w for w, (first, _) in PLAN["windows"].items() if first <= last_day and not given_up and not finished(w)]


def new_until() -> str:
    """The last day that NEW strategies may see: those of the alpha lab and its book, and the option contest. The windows above were opened for the traders of
    this file and for nobody else, so the book has its own two (alpha_book.WINDOWS). One is open when its test has given a result: by the log, or by
    alpha_book.OPENED on a computer without it. While that test runs, it opens its window for its own programs (CME_BOOK)."""
    from src.cme import alpha_book as book
    last, tested = DEV_END, {e["window"] for e in log() if e["event"] == "finished" and "changed_before_2019" not in e}
    for w, (_, end) in book.WINDOWS.items():                                # one after the other: the files of the second contain the first
        if not (w in book.OPENED or f"book_{w}" in tested or os.environ.get("CME_BOOK") == w):
            break
        last = end
    return last


def new_guard(end: str) -> None:
    """Refuse a last day that new strategies must not see yet."""
    if pd.Timestamp(end) > pd.Timestamp(until := new_until()):
        raise PermissionError(f"{pd.Timestamp(end).date()}: new strategies may see the days up to {until} only. The later ones are locked until the one test of the book "
                              "has been made (python -m src.cme.alpha_book final); the opened windows of the first contest change nothing about that")


def _of_the_lab(names: set[str]) -> bool:
    """Is this a panel of the alpha lab? Those have the VIX future and the gauges, or the markets of both lists together; no test of the contest had them."""
    from src.cme.cross_data import GAUGES
    from src.cme.world import WORLD
    return bool(names & {"VX", *GAUGES}) or bool(names & {c.sym for c in WORLD} and names & {c.sym for c in CORE})


def guard(panel: Path | str, tested: bool = True) -> None:
    """Refuse a saved panel (stem or file) that shows a window whose test has not been run. tested=False: somebody who was not in the contest wants to use it.
    For him, and for the panels of the alpha lab in any case, the lock of the new strategies counts. The engine itself takes any file: this protects from
    accidents, not from intent."""
    head = Path(str(panel).removesuffix(".txt").removesuffix(".bin") + ".txt")
    if head.is_file():
        text = head.read_text().split("\n")
        last = pd.Timestamp(text[3].split()[-1])
        if shown := still_locked(str(last.date())):
            raise SystemExit(f"{panel} ends on {last.date()} and shows locked years ({', '.join(shown)}): first  python -m src.cme.holdout run {shown[0]}")
        if not tested or _of_the_lab({line.split()[0] for line in text[4:] if line}):
            try:
                new_guard(str(last.date()))
            except PermissionError as e:
                raise SystemExit(f"{panel} ends on {e}") from None


def give_up(why: str) -> None:
    """Somebody wants to see the locked years without the test: allowed, but it leaves a trace, and no test can pass any more."""
    _write({"window": "all", "event": "lock given up", "again": why})


def make_panel(window: str, contracts: list = CORE) -> dict:
    """The panel up to the end of a window. This is the only place that opens the lock."""
    os.environ["CME_HOLDOUT"] = "1"
    if window == "main":
        return build_panel(HOLDOUT_END, contracts=contracts)
    p = build_panel(FORWARD_END, contracts=contracts)
    if window == "yahoo":
        from src.cme import yahoo
        p = yahoo.extend(p, syms=PLAN["yahoo_markets"])
    return p


def _compete(p: dict, stem: Path, first: str, stress: bool = True) -> pd.DataFrame:
    """League, arena and stress test of the planned traders, judged from `first` on. Returns the daily net returns of all."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    save_panel(p, Path(f"{stem}_panel"))
    day, who = first.replace("-", ""), PLAN["traders"]
    texts = [engine.run("league", panel=f"{stem}_panel", agents=",".join(who), out=stem, split=day),
             engine.run("arena", panel=f"{stem}_panel", forecasts=stem, agents=",".join(who), council=",".join(PLAN["council"]), out=stem, eval=day, split=day)]
    if stress:
        texts.append(engine.run("stress", panel=f"{stem}_panel", forecasts=stem, agents=",".join(who + ["council_equal", "council_merit"]), out=stem, eval=day, years=1,
                                trials=len(who) + 2, trial_sd=PLAN["trial_sd"]))
    Path(f"{stem}.txt").write_text("\n\n".join(texts))
    return engine.read_series(f"{stem}_arena_net.csv")


def verdict(window: str, x: pd.DataFrame, duels: pd.DataFrame) -> list[str]:
    """The sentences of the report, written by the numbers (x: trader, test, value from the stress test)."""
    c = x[x["trader"] == PLAN["champion"]].set_index("test")["value"]
    ok = c["p_zero"] < PLAN["alpha"] and c["sharpe"] > 0
    d = duels.set_index(["a", "b"]).loc[(PLAN["champion"], "human_mix")]
    return [f"{PLAN['champion']}: net Sharpe {c['sharpe']:.2f} (95% range {c['lo']:.2f} .. {c['hi']:.2f}), chance of this without an edge {c['p_zero']:.3f}: "
            + ("too short to decide anything" if window != "main" else "PASSED" if ok else "NOT PASSED"),
            f"the expected {PLAN['expected_sharpe']:.2f} is {'inside' if c['lo'] <= PLAN['expected_sharpe'] <= c['hi'] else 'outside'} the 95% range",
            f"against the classic mix without learning: Sharpe difference {d['sharpe_diff']:+.2f} (95% range {d['lo']:+.2f} .. {d['hi']:+.2f})"]


def run(window: str, again: str | None = None) -> dict:
    with alone(FOLDER):
        return _run(window, again)


def _run(window: str, again: str | None) -> dict:
    first, _ = PLAN["windows"][window]
    if window != "main" and not finished("main"):
        raise SystemExit("run the window 'main' first: the files of the later windows contain its years")
    before, seen = looks(window), readable(window)
    if before and not again:
        raise SystemExit(f"window '{window}' was already opened on {before[0]}. A second look is not a holdout any more; if it is needed: --again \"reason\"")
    if os.environ.get("CME_ENGINE"):
        raise SystemExit("unset CME_ENGINE first: the locked test uses the engine that is built from the committed code")
    s = code_state()
    if s["changed"]:
        raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(s["changed"]))
    dev = load_panel(CME_DATA / "panel_dev")
    if data_id(build_panel(DEV_END, contracts=CORE)) != data_id(dev):
        raise SystemExit("data/cme/panel_dev was not made by this code: run  python -m src.cme.data build")
    engine.build_engine()
    n = 1 + len(before)
    stem = FOLDER / (window if n == 1 else f"{window}_{n}") / "x"
    _write({"window": window, "event": "started", "again": again, "folder": stem.parent.name, "plan": PLAN, "dev_data": data_id(dev)} | s)
    known = FOLDER / f"dev_{s['code']}_{data_id(dev)}" / "x"             # the same for every window: computed once per code and data
    complete = Path(f"{known}.txt").is_file()                            # written last
    old = engine.read_series(f"{known}_arena_net.csv") if complete else _compete(dev, known, "2013-01-01", stress=False)
    p = make_panel(window)
    new = _compete(p, stem, first)
    # Every opinion up to 2018 must be the same bit for bit, that of the last day included: there a forecast that knows
    # tomorrow has nowhere to hide. The daily returns must agree up to the day before: whether a contract is rolled at the
    # last close shows only in the next session, so the development run does not know the cost of that night.
    tables = [[engine.read_table(f"{x}_{n}.forecast")[:len(dev["dates"])] for x in (known, stem)] for n in PLAN["traders"] + ["council_equal", "council_merit"]]
    peek = [n for n, (a, b) in zip(PLAN["traders"] + ["council_equal", "council_merit"], tables) if not np.array_equal(a, b, equal_nan=True)]
    both = old.index[:-1]
    gap = float(np.abs(old.loc[both].to_numpy() - new.loc[both].to_numpy()).max())
    out = {"window": window, "event": "finished", "folder": stem.parent.name, "data": data_id(p), "days": int((new.index >= first).sum()), "gap_before_2019": gap}
    if peek or not gap <= 1e-12:
        _write(out | {"verdict": ["INVALID: results up to 2018 change when later data are added"], "forecasts_changed": peek})
        raise SystemExit(f"results up to 2018 change when later years are added (returns by {gap:.2e}, forecasts of: {', '.join(peek) or 'nobody'}): something looks ahead, no result")
    if window == "main":
        extra = _compete(make_panel(window, UNIVERSE), stem.with_name("with_crypto"), first, stress=False)[PLAN["champion"]].loc[first:]
        out["champion_with_crypto"] = round(float(extra.mean() / extra.std() * 252 ** 0.5), 4)
    x = pd.read_csv(f"{stem}_stress.csv")
    out |= {"verdict": verdict(window, x, pd.read_csv(f"{stem}_duels.csv")), "table": {t: g.set_index("test")["value"].round(4).to_dict() for t, g in x[x["test"].isin(["sharpe", "t", "lo", "hi", "p_zero", "max_dd", "cost x2", "lag 2"])].groupby("trader")}}
    if before:
        out["verdict"].insert(0, f"NOT THE FIRST RUN ({len(before)} before, " + ("whose results could be read: this is no holdout result any more" if seen else "broken off before any result was written") + f"; reason: {again})")
    if any(code_state()[k] != s[k] for k in ("changed", "code")):
        out["verdict"].append("NOTE: the code was changed while the test was running")
    _write(out)
    return out


def together() -> str:
    """The champion on all locked days seen so far. For information: the verdict belongs to the window "main" alone."""
    first_looks = {}
    for e in log():
        if e["event"] == "finished" and "table" in e:
            first_looks.setdefault(e["window"], e)
    plans = {e["folder"]: e["plan"] for e in log() if e["event"] == "started" and "plan" in e}            # the book writes into the same log, without a plan
    if any(plans[e["folder"]]["champion"] != PLAN["champion"] for e in first_looks.values()):
        return "the champion of the plan was changed after a window had been opened: no common number"
    parts = [engine.read_series(FOLDER / first_looks[w]["folder"] / "x_arena_net.csv").loc[PLAN["windows"][w][0]:, PLAN["champion"]] for w in PLAN["windows"] if w in first_looks]
    if not parts:
        return "no window has been opened"
    x = pd.concat(parts)
    s, years = x.mean() / x.std() * 252 ** 0.5, len(x) / 252
    return (f"{PLAN['champion']} on all {len(x)} locked days so far ({x.index[0].date()} .. {x.index[-1].date()}): net Sharpe {s:.2f}, "
            f"plus or minus {1.96 * (1 / years) ** 0.5:.2f} (95%), {100 * x.mean() * 252:.1f}% a year at {100 * x.std() * 252 ** 0.5:.1f}% volatility")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["plan", "run", "show"])
    ap.add_argument("window", nargs="?", choices=list(PLAN["windows"]))
    ap.add_argument("--again", default=None, help="reason for opening a window a second time")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(PLAN, indent=1))
    elif a.cmd == "show":
        for w, when in OPENED.items():
            print(when, w, "opened (noted in holdout.py)", sep="  ")
        for e in log():
            print(e["time"], e["window"], e["event"], *(e.get("verdict") or [e.get("again") or ""]), sep="  ")
        print(together())
    else:
        if not a.window:
            ap.error("which window?")
        r = run(a.window, a.again)
        print(*r["verdict"], sep="\n")
        print(pd.DataFrame(r["table"]).T.sort_values("sharpe", ascending=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
