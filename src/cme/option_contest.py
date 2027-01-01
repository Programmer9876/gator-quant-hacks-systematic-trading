"""
option_contest.py -- the contest between the option traders on real prices. This file is the plan; it is committed BEFORE any trader has seen one.

    python -m src.cme.option_contest plan       # who plays and what counts as a success
    python -m src.cme.option_contest run        # 2011 to 2018, SPY, QQQ and IWM, once
    python -m src.cme.option_contest show       # all runs so far

Every trader was written and audited in made-up worlds only, and learns while it trades, from deals that are over. All are judged on the same days, from the first
day of 2011 on; a day without a deal counts as zero. SPY and IWM have prices since 2008. QQQ has them since March 2011 and joins for everybody a year later; until
then the money is in the other two. So the years up to 2018 are already a test for them, although not for the game: whoever wrote the menu and the yardsticks
knew that selling options on SPY had paid.
That is why two questions are asked:
  1  Does the champion earn anything after costs?
  2  Does it earn more than rules that never think explain: holding the fund, and selling one structure all the time, one rule for each of the ten structures on the
     menu that sell options? Only that is skill. (First there were three such rules: hold, sell puts, sell everything. In made-up worlds in which options are always
     equally too dear, so that there is nothing to choose, the champion "passed" that in 14 of 25, because it sold other structures than the rules did. Against all ten
     it is 3 of 25, and a trader that really knows when options are dear is still found in 8 of 8. Changed before anybody saw a real price.)
PASSED = both, and a profit in both halves, at double cost and one day later. PREMIUM ONLY = all of this except the second question: the machine collects
what anybody can collect. Everything else is NOT PASSED. Eight years are short: question 2 finds a true Sharpe ratio of 0.5 beyond the simple rules only in two
of five cases, one of 1.0 in nearly nine of ten, and the other conditions lower that a little. So "not passed" does not prove that there is nothing, and a
single trader that looks better than the champion proves nothing. What to expect: a Sharpe ratio of 0.5 in all, about 0.2 of it beyond the rules that never think;
NOT PASSED in about one of two cases, PREMIUM ONLY in one of three, PASSED in one of six.
What the two questions cannot do: because small gains and rare falls fool them, a champion without an edge passes in about 7% of cases, not in 5%, and question 2 alone is wrong
in about one of ten. A crash that did not come in these eight years is not seen: PREMIUM ONLY is no proof of a profit, it can be the pay for that crash. And a
small gain beyond the rules (below 0.5% a year) can come from the limit on the size of positions alone.
Each of the three runs is played a second time with junk in place of the prices after a date of its own: if any trader changes its mind about the days before,
there is no result.

WHAT HAPPENS AFTERWARDS, fixed now so that nobody can choose when the numbers are known:
  * The first run that ends with one of the three words counts, whatever it says. Nothing but RESULT is changed in this file after it, and no other trader takes
    the place of the champion. All other numbers (single traders, the other council, months, luck) are shown and decide nothing.
  * A run that breaks off shows why, but no result, and its files are deleted. That also goes for a trader that looks ahead or does not play, for missing days and
    for code that was changed meanwhile. It may be repaired and repeated with --again "reason".
  * A repeated run does NOT COUNT if a word was known before, if the plan is not that of the first start, or if files of a broken run were left (the computer or
    somebody stopped it) and code or prices are no longer the same.
  * The log and the files stay on the computer where it ran. So it is run on one computer only, and RESULT below is filled in and committed at once.
  * The option prices after 2018 stay closed unless the word is PASSED. Then they are opened once, for the champion of this file, if the owner of the project says so.
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.cme import alpha_book, engine, holdout, option_data
from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, OUT
from src.cme.paper import alone

ONLY = ["only_sell_put_far", "only_sell_put_week", "only_sell_call", "only_sell_spread", "only_strangle", "only_sell_put_h", "only_sell_call_h", "only_straddle_h", "only_straddle_week_h"]
PLAN = {
    "funds": ["SPY", "QQQ", "IWM"],
    "begin": {"SPY": "2008", "QQQ": "2011-03", "IWM": "2008"},                # first prices; a fund is traded from its 252nd day on
    "first": "2011-01-01", "second_half": "2015-01-01", "last": DEV_END,
    # The plain average of all traders that learn, as in the first contest. Nobody is left out for its results: none has any yet.
    "champion": "council_equal",
    "learners": ["memory", "pricer", "ridge", "experts", "analog", "regimes", "network", "forest", "policy"],
    "yardsticks": ["hold", "sell_puts", *ONLY, "sell_all", "sell_calm"],
    "only_shown": ["council_merit"],                                          # the council in which those with the better record have more to say
    # Question 2 is asked against these. Not against sell_calm, which already chooses its days, nor against sell_all, which is nearly the sum of four others: the
    # small difference between the two would swallow real skill (5 of 8 found instead of 8 of 8).
    "never_think": ["hold", "sell_puts", *ONLY],
    "alpha": 0.05,                                                            # question 1, one-sided, days drawn in blocks
    "t_min": 1.65,                                                            # question 2, one-sided 5%, errors after Newey and West
    "expected_sharpe": 0.5,
    "crashes": ["2011-08", "2015-08", "2018-02", "2018-12"],                  # shown for everybody, decide nothing
}
# The three runs: what is changed, and after which day the junk begins. It is always the first day of a quarter: the traders have learned at the close before, and
# if they learned from deals that were not over, it shows. A month or a quarter later those deals are over and the same mistake stays hidden (tried with an
# engine that made it on purpose). Before the crash of August 2015; in a quiet year; a month before the jump of February 2018.
RUNS = {"normal": {"canary": 20150701}, "double cost": {"cost": 2, "canary": 20130701}, "a day later": {"lag": 2, "canary": 20180102}}
# When it was run, and what came out. Filled in by hand at once (the program prints the line), so that a new clone knows it too.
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


def unfit(fund: str) -> str:
    """What is wrong with the chain file of a fund, "" = nothing. Looked at before the start, so that a wrong file does not cost the only run."""
    stem, build = option_data.stem(fund), "python -m src.cme options build"
    if not all(Path(f"{stem}{x}").is_file() for x in (".txt", ".bin")):
        return f"{stem} is missing: {build}"
    days = (Path(f"{stem}.txt").read_text().splitlines() + [""] * 5)[4].split() or ["nowhere"]
    if days[-1] > PLAN["last"].replace("-", "") or days[-1] < PLAN["last"][:7].replace("-", ""):
        return f"{stem} ends on {days[-1]}, not at the end of {PLAN['last'][:7]}"
    if not days[0].startswith(PLAN["begin"][fund].replace("-", "")):
        return f"{stem} begins on {days[0]}, not in {PLAN['begin'][fund]}"
    with TemporaryDirectory(dir=FOLDER) as new:                                # an old file has the mistakes that were repaired since
        option_data.save(option_data.build(fund), Path(new) / "x")
        if not all(filecmp.cmp(f"{stem}{x}", f"{new}/x{x}", shallow=False) for x in (".txt", ".bin")):
            return f"{stem} is not what this code makes of the raw prices: {build}"
    return ""


def fingerprint(stems: list[Path]) -> str:
    h = hashlib.sha256()
    for s in stems:
        for x in (".txt", ".bin"):
            h.update(Path(f"{s}{x}").read_bytes())
    return h.hexdigest()[:16]


def play(stems: list[Path], folder: Path, traders: str = "all", first: str = PLAN["first"], half: str = PLAN["second_half"], runs: dict = RUNS, **more) -> dict[str, pd.DataFrame]:
    """The three runs of the engine: the daily results of everybody after costs. An engine that finds look-ahead stops with an error,
    and so does a learner to whom it is all the same what the prices do."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, change in runs.items():
        stem = folder / name.replace(" ", "_")
        text = engine.run("optleague", chains=",".join(map(str, stems)), traders=traders, out=stem, **{"from": first.replace("-", ""), "split": half.replace("-", "")}, **change, **more)
        if blind := [n for n in PLAN["learners"] if any(x.startswith(f"canary {n} ") and "does not react" in x for x in text.splitlines())]:
            raise RuntimeError(f"{name}: junk changes nothing for {', '.join(blind)}: a learner that does not learn")
        Path(f"{stem}.txt").write_text(text)
        out[name] = engine.read_series(f"{stem}.csv")
    return out


def sharpe(x: pd.Series) -> float:
    """Over all days of the contest, for everybody: also those on which a trader had nothing."""
    return float(x.mean() / x.std() * 252**0.5) if x.std() > 1e-12 else float("nan")


def faults(r: dict[str, pd.DataFrame]) -> list[str]:
    """What makes the three tables worthless: no word may be built on them."""
    want, days, out = {*PLAN["learners"], *PLAN["yardsticks"], *PLAN["only_shown"], PLAN["champion"]}, r["normal"].index, []
    if str(days[0].date())[:7] != PLAN["first"][:7] or str(days[-1].date())[:7] != PLAN["last"][:7]:
        out.append(f"the days go from {days[0].date()} to {days[-1].date()}")
    for name, x in r.items():
        if lost := sorted(want - set(x)):
            out.append(f"{name}: did not play: {', '.join(lost)}")
        if more := sorted(set(x) - want):
            out.append(f"{name}: not in the plan: {', '.join(more)}")
        if not x.index.equals(days):
            out.append(f"{name}: other days than the normal run")
        if bad := [n for n in x if not np.isfinite(x[n]).all()]:
            out.append(f"{name}: days without a result: {', '.join(bad)}")
        if idle := [n for n in PLAN["never_think"] if n in x and not x[n].std() > 1e-12]:
            out.append(f"{name}: never had a deal: {', '.join(idle)}")
    return out


def verdict(r: dict[str, pd.DataFrame]) -> tuple[str, list[str]]:
    """The word and the sentences of the report, written by the numbers."""
    who, half = PLAN["champion"], PLAN["second_half"]
    if bad := faults(r):
        return "INVALID", ["INVALID: " + "; ".join(bad)]
    x = r["normal"][who]
    lo, hi, p = alpha_book.chance(x)
    b, se, _ = lab.regression(x.to_numpy(), r["normal"][PLAN["never_think"]].to_numpy())
    t = float(b[0] / se[0])
    hard = {"2011 to 2014": x[x.index < half], "2015 to 2018": x[x.index >= half], "double cost": r["double cost"][who], "a day later": r["a day later"][who]}
    earns, skill, tough = p < PLAN["alpha"] and x.mean() > 0, t >= PLAN["t_min"], all(len(v) and v.mean() > 0 for v in hard.values())
    word = "PASSED" if earns and skill and tough else "PREMIUM ONLY" if earns and tough else "NOT PASSED"
    idle = [n for n in PLAN["learners"] if not r["normal"][n].std() > 1e-12]
    return word, [f"{who}: net Sharpe {sharpe(x):.2f} (95% range {lo:.2f} .. {hi:.2f}), chance of this without an edge {p:.4f}: {word}",
                  f"beyond the fund and the constant sellers of every structure on the menu: {100 * b[0] * 252:+.1f}% a year, t {t:.2f} (needed {PLAN['t_min']})",
                  "Sharpe " + ", ".join(f"{k} {sharpe(v):.2f}" for k, v in hard.items()),
                  f"the expected {PLAN['expected_sharpe']:.2f} is {'inside' if lo <= PLAN['expected_sharpe'] <= hi else 'outside'} the 95% range"] + ([f"never found a deal, but had a voice all the same: {', '.join(idle)}"] if idle else [])


def table(r: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Everybody, best first. luck = chance that the best of them all would look this good without an edge. Falls are for 10% volatility a year
    over the whole time, which nobody knew beforehand: they compare the traders, they are no forecast."""
    x = r["normal"]
    x = x.loc[:, x.std() > 1e-12]                                             # the others stand at the end, without numbers
    even = x / x.std() / 252 ** 0.5 * 0.10
    eq, month = even.cumsum(), even.groupby(even.index.strftime("%Y-%m")).sum()
    d = pd.DataFrame({"sharpe": x.apply(sharpe), "to 2014": x.loc[x.index < PLAN["second_half"]].apply(sharpe), "after": x.loc[x.index >= PLAN["second_half"]].apply(sharpe),
                      "cost x2": r["double cost"].apply(sharpe), "day later": r["a day later"].apply(sharpe), "luck": lab.luck(x),
                      "fall%": 100 * (eq.cummax().clip(lower=0) - eq).max(), "worst day%": 100 * even.min()}).reindex(r["normal"].columns)
    for m in PLAN["crashes"]:
        d[f"{m} %"] = 100 * month.loc[m] if m in month.index else float("nan")
    return d.sort_values("sharpe", ascending=False).round(3)


def why(e: BaseException) -> str:
    """Why a run broke off, without any result: whoever repairs it must not have seen one. (The engine prints results while it plays.)"""
    if isinstance(e, engine.EngineError):
        said = [x for x in e.out.splitlines() if "LOOK-AHEAD" in x] + e.err.strip().splitlines()[-5:]
        return "; ".join(said) or f"the engine stopped without a word (code {e.code})"
    if type(e) is RuntimeError:                                                # a sentence of ours
        return str(e)[-1500:]
    return " ".join("".join(traceback.format_exception(e)[-3:]).split())[-1500:]


def void(plan: dict, state: dict) -> str:
    """Why a repeated run does not count, "" = it does: nobody can have seen a result, or it is the same run once more."""
    old = [e for e in log() if e["event"] == "started"]
    if RESULT or any(e["event"] == "finished" for e in log()):
        return "the result was known"
    if any(e["plan"] != plan for e in old):
        return "the plan was changed after the first start"
    if any(FOLDER.glob("run_*/*.csv")) and any(e[k] != state[k] for e in old for k in ("code", "prices")):
        return "a broken run left results, and code or prices were changed since"
    return ""


def run(again: str | None = None) -> dict:
    with alone(FOLDER):
        before = [e["time"] for e in log() if e["event"] == "started"] or ([RESULT] if RESULT else [])
        if before and not again:
            raise SystemExit(f"already run: {before[0]}. Whoever has seen a result cannot judge fairly any more; if it is needed: --again \"reason\"")
        if os.environ.get("CME_ENGINE"):
            raise SystemExit("unset CME_ENGINE first: the contest uses the engine that is built from the committed code")
        if (s := holdout.code_state())["changed"]:
            raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(s["changed"]))
        if bad := [x for f in PLAN["funds"] if (x := unfit(f))]:
            raise SystemExit("\n".join(bad))
        engine.build_engine()
        stems, plan = [option_data.stem(f) for f in PLAN["funds"]], json.loads(json.dumps(PLAN | {"runs": RUNS}))
        s["prices"] = fingerprint(stems)
        no = void(plan, s) if before else ""
        folder = FOLDER / f"run_{1 + len(before)}"
        _write({"event": "started", "again": again, "plan": plan} | s)
        try:
            r = play(stems, folder)
            word, text = verdict(r)
            if word == "INVALID":
                raise RuntimeError(text[0])
            if any(holdout.code_state()[k] != s[k] for k in ("changed", "code")) or fingerprint(stems) != s["prices"]:
                raise RuntimeError("code or prices were changed while the contest was running")
            if no:
                word, text[0] = "DOES NOT COUNT", text[0].removesuffix(word) + "DOES NOT COUNT"
            if before:
                text.insert(0, f"NOT THE FIRST RUN ({len(before)} before; {again}): " + (f"it does not count, {no}" if no else "nobody has seen a result before, it counts"))
            t = table(r)
            (folder / "report.txt").write_text("\n".join(text) + "\n\n" + t.to_string() + "\n")
        except BaseException as e:
            _write({"event": "broken off", "verdict": [why(e)]})
            if not isinstance(e, Exception):                                  # stopped by hand: the files stay, void() looks at them
                raise
            shutil.rmtree(folder, ignore_errors=True)
            raise SystemExit(f"broken off, no result: {why(e)}") from None
        _write({"event": "finished", "word": word, "verdict": text})
        return {"word": word, "verdict": text, "table": t, "note": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC (commit {s['commit'][:7]}): {' | '.join(text)}"}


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
        print(f"\nWrite this into option_contest.py and commit it now, whatever it says:\nRESULT = {json.dumps(r['note'])}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
