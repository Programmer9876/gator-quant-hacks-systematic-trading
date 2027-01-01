"""
option_contest.py -- the contest between the option traders on real prices. This file is the plan; it is committed BEFORE any trader has seen one.

    python -m src.cme.option_contest plan       # who plays and what counts as a success
    python -m src.cme.option_contest run        # 2011 to 2018, SPY, QQQ and IWM, once
    python -m src.cme.option_contest show       # all runs so far

Every trader was written and audited in made-up worlds only, and learns while it trades, from deals that are over. So the years up to 2018 are
already a test for them, although not for the game: whoever wrote the menu and the yardsticks knew that selling options on SPY had paid.
That is why two questions are asked:
  1  Does the champion earn anything after costs?
  2  Does it earn more than the three rules that never think (hold the fund, sell puts, sell everything) explain? Only that is skill.
PASSED = both, and a profit in both halves, at double cost and one day later. Yes to the first and no to the second is called PREMIUM ONLY: the
machine collects what anybody can collect. Eight years are short: a true Sharpe ratio of 0.5 beyond the simple rules is found only in two of five
cases, one of 1.0 in nearly nine of ten. So "not passed" does not prove that there is nothing, and a single trader that looks better than the champion proves nothing.
The runs replace the prices after three dates by junk, too: if any trader changes its mind about the days before, there is no result.
The option prices after 2018 stay closed. They are opened once, for the champion of this file, if it passed here and the owner of the project says so.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.cme import alpha_book, engine, holdout, option_data
from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, OUT
from src.cme.paper import alone

PLAN = {
    "funds": ["SPY", "QQQ", "IWM"],
    "first": "2011-01-01", "second_half": "2015-01-01", "last": DEV_END,      # the prices start in 2008: three years to learn from
    # The plain average of all traders that learn, as in the first contest. Nobody is left out for its results: none has any yet.
    "champion": "council_equal",
    "learners": ["memory", "pricer", "ridge", "experts", "analog", "regimes", "network", "forest", "policy"],
    "yardsticks": ["hold", "sell_puts", "sell_all", "sell_calm"],
    "never_think": ["hold", "sell_puts", "sell_all"],                         # question 2 is asked against these; sell_calm already chooses its days
    "alpha": 0.05,                                                            # question 1, one-sided, days drawn in blocks
    "t_min": 1.65,                                                            # question 2, one-sided 5%, errors after Newey and West
    "expected_sharpe": 0.5,
    "crashes": ["2011-08", "2015-08", "2018-02", "2018-12"],                  # shown for everybody, decide nothing
}
# The three runs: what is changed, and after which day the junk begins (before a crash, in a quiet year, shortly before the jump of February 2018).
RUNS = {"normal": {"canary": 20150630}, "double cost": {"cost": 2, "canary": 20130628}, "a day later": {"lag": 2, "canary": 20180131}}
# When it was run, and what came out. Filled in by hand afterwards, so that a new clone knows it too.
RESULT = ""
FOLDER = OUT / "option_contest"


def log() -> list[dict]:
    f = FOLDER / "log.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def _write(entry: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(FOLDER / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds")} | entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def too_late(stems: list[Path]) -> list[str]:
    """Chain files that are missing or show a day after the last one of the plan."""
    out = []
    for s in stems:
        head = Path(f"{s}.txt")
        if not head.is_file():
            out.append(f"{s} is missing: python -m src.cme options build")
        elif (day := head.read_text().split()[-1]) > PLAN["last"].replace("-", ""):
            out.append(f"{s} ends on {day}")
    return out


def play(stems: list[Path], folder: Path, traders: str = "all", first: str = PLAN["first"], half: str = PLAN["second_half"], runs: dict = RUNS, **more) -> dict[str, pd.DataFrame]:
    """The three runs of the engine: the daily results of everybody after costs. An engine that finds look-ahead stops with an error."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, change in runs.items():
        stem = folder / name.replace(" ", "_")
        text = engine.run("optleague", chains=",".join(map(str, stems)), traders=traders, out=stem, **{"from": first.replace("-", ""), "split": half.replace("-", "")}, **change, **more)
        Path(f"{stem}.txt").write_text(text)
        out[name] = engine.read_series(f"{stem}.csv")
    return out


def verdict(r: dict[str, pd.DataFrame]) -> tuple[str, list[str]]:
    """The word and the sentences of the report, written by the numbers."""
    who, half = PLAN["champion"], PLAN["second_half"]
    if lost := [n for n in PLAN["learners"] + PLAN["yardsticks"] + [who] if n not in r["normal"]]:
        return "INVALID", [f"INVALID: did not play: {', '.join(lost)}"]
    x = r["normal"][who].dropna()
    lo, hi, p = alpha_book.chance(x)
    b, se, _ = lab.regression(x.to_numpy(), r["normal"].loc[x.index, PLAN["never_think"]].fillna(0.0).to_numpy())
    t = float(b[0] / se[0])
    hard = {"2011 to 2014": x[x.index < half], "2015 to 2018": x[x.index >= half], "double cost": r["double cost"][who].dropna(), "a day later": r["a day later"][who].dropna()}
    earns, skill, tough = p < PLAN["alpha"] and x.mean() > 0, t >= PLAN["t_min"], all(len(v) and v.mean() > 0 for v in hard.values())
    word = "PASSED" if earns and skill and tough else "PREMIUM ONLY" if earns and tough else "NOT PASSED"
    return word, [f"{who}: net Sharpe {alpha_book.sharpe(x):.2f} (95% range {lo:.2f} .. {hi:.2f}), chance of this without an edge {p:.4f}: {word}",
                  f"beyond hold, sell_puts and sell_all: {100 * b[0] * 252:+.1f}% a year, t {t:.2f} (needed {PLAN['t_min']})",
                  "Sharpe " + ", ".join(f"{k} {alpha_book.sharpe(v):.2f}" for k, v in hard.items()),
                  f"the expected {PLAN['expected_sharpe']:.2f} is {'inside' if lo <= PLAN['expected_sharpe'] <= hi else 'outside'} the 95% range"]


def table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Everybody, best first. luck = chance that the best of them all would look this good without an edge. Falls are for 10% volatility a year
    over the whole time, which nobody knew beforehand: they compare the traders, they are no forecast."""
    x = r["normal"]
    x = x.loc[:, x.std() > 1e-12]
    even = x / x.std() / 252 ** 0.5 * 0.10
    eq, month = even.cumsum(), even.groupby(even.index.strftime("%Y-%m")).sum()
    d = pd.DataFrame({"sharpe": x.apply(alpha_book.sharpe), "to 2014": x.loc[x.index < PLAN["second_half"]].apply(alpha_book.sharpe), "after": x.loc[x.index >= PLAN["second_half"]].apply(alpha_book.sharpe),
                      "cost x2": r["double cost"].apply(alpha_book.sharpe), "day later": r["a day later"].apply(alpha_book.sharpe), "luck": lab.luck(x),
                      "fall%": 100 * (eq.cummax().clip(lower=0) - eq).max(), "worst day%": 100 * even.min()}).loc[x.columns]
    for m in PLAN["crashes"]:
        d[f"{m} %"] = 100 * month.loc[m] if m in month.index else float("nan")
    return d.sort_values("sharpe", ascending=False).round(3)


def run(again: str | None = None) -> dict:
    with alone(FOLDER):
        before = [e["time"] for e in log() if e["event"] == "started"] or ([RESULT] if RESULT else [])
        if before and not again:
            raise SystemExit(f"already run: {before[0]}. Whoever has seen a result cannot judge fairly any more; if it is needed: --again \"reason\"")
        if os.environ.get("CME_ENGINE"):
            raise SystemExit("unset CME_ENGINE first: the contest uses the engine that is built from the committed code")
        if (s := holdout.code_state())["changed"]:
            raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(s["changed"]))
        stems = [option_data.stem(f) for f in PLAN["funds"]]
        if bad := too_late(stems):
            raise SystemExit("\n".join(bad))
        engine.build_engine()
        _write({"event": "started", "again": again, "plan": PLAN} | s)
        try:
            r = play(stems, FOLDER / f"run_{1 + len(before)}")
        except RuntimeError as e:
            _write({"event": "broken off", "verdict": [str(e)[-1500:]]})
            raise
        word, text = verdict(r)
        if before:
            text.insert(0, f"NOT THE FIRST RUN ({len(before)} before)")
        if any(holdout.code_state()[k] != s[k] for k in ("changed", "code")):
            text.append("NOTE: the code was changed while the contest was running")
        _write({"event": "finished", "word": word, "verdict": text})
        return {"word": word, "verdict": text, "table": table(r)}


def main(argv: list[str]) -> int:
    if argv[:1] == ["plan"] and len(argv) == 1:
        print(json.dumps(PLAN | {"runs": RUNS}, indent=1))
    elif argv[:1] == ["show"] and len(argv) == 1:
        print(RESULT or "no result is noted in option_contest.py")
        for e in log():
            print(e["time"], e["event"], *(e.get("verdict") or [e.get("again") or ""]), sep="  ")
    elif argv[:1] == ["run"] and (len(argv) == 1 or len(argv) == 3 and argv[1] == "--again" and argv[2].strip()):
        r = run(argv[2] if len(argv) == 3 else None)
        print(*r["verdict"], sep="\n")
        print(r["table"].to_string())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
