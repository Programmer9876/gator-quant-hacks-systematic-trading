"""
alpha_book.py -- from many ideas to one book, and its one test on the locked years.

    python -m src.cme.alpha_book collect          # every variant of every topic up to 2018 -> results/cme/alpha/book/
    python -m src.cme.alpha_book choose           # who gets in and why, the book up to 2018, how much of it may be luck
    python -m src.cme.alpha_book final main       # the locked years, once; then: final later

THE RULES OF THE BOOK (committed on 2026-12-24, before any result of the topics was known)
 1. Who may get in: a variant that its author names in CANDIDATES and its auditor did not call broken (AUDIT below).
 2. Who gets in: everyone of these with
      - a t-value of at least 2.5 for what stocks, bonds, trend, carry and put selling do not explain,
      - a net profit in both halves of its own life,
      - a net profit when everything costs twice as much, and when it trades one day later (a module that ignores both dials does not pass).
 3. Families: members whose daily returns are correlated by more than 0.5 (directly or through a third one) are one family. Every family
    gets the same risk, and so does every member inside a family. No weight is fitted.
 4. Size: every member, every family and the whole book are brought to 10% volatility a year with what was known two days before, by the
    volatility of the last quarter or that of the whole life so far, whichever is larger. (Repaired before any result was known: a rehearsal
    with a made-up topic on 2017 and 2018 sold puts at five times the size after the calm of 2017.)
 5. The test: is the book's net Sharpe ratio from 2019-01-02 to 2024-03-28 above zero (one-sided, days drawn in blocks, 5%)? Everything
    else (each member, alpha, the time after, a mix with the champion of the first contest) is shown and decides nothing.
 6. What we expect: half of what the years up to 2018 show, because the best of many were picked.
Nobody who worked on this has seen a result of these strategies after 2018. But everybody knows the history of those years, and the first contest
(holdout.py) has shown how trend, carry and the AI traders did in them: the test is clean for the strategies, not for the people.
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.cme import alpha, alpha_lab as lab, engine, holdout, option_data
from src.cme.data import DEV_END, FORWARD_END, HOLDOUT_END
from src.cme.paper import alone

T_MIN, LIKE, VOL, YEAR = 2.5, 0.5, 0.10, lab.YEAR
# The auditors' word on the candidates, "topic.variant": "sound", "sound with limits" or "broken", and how many variants each topic tried.
AUDIT: dict[str, str] = {}
TRIED: dict[str, int] = {}
# The book: families of members, copied from `choose` and committed before `final`.
BOOK: list[list[str]] = []
# Windows that have been opened, and when. Filled in by hand after `final` and committed: results and log are not part of the repository, a new clone must know it too.
OPENED: dict[str, str] = {}
WINDOWS = {"main": ("2019-01-02", HOLDOUT_END), "later": ("2024-03-29", FORWARD_END)}
FOLDER = lab.FOLDER / "book"


# ------------------------------------------------------------------------------------------------ collecting
def topics() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(alpha.__path__))


def _module(topic: str):
    return importlib.import_module(f"src.cme.alpha.{topic}")


def _one(job: tuple[str, str, float, int]) -> pd.DataFrame:
    topic, end, cost, delay = job
    with lab.stressed(cost, delay):
        return _module(topic).run(end).add_prefix(f"{topic}.")


def collect(end: str = DEV_END, names: list[str] | None = None, cost: float = 1.0, delay: int = 0, workers: int = 3) -> pd.DataFrame:
    """Daily net returns of all variants, one column "topic.variant" each."""
    jobs = [(t, end, cost, delay) for t in names or topics()]
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(list(ex.map(_one, jobs)), axis=1).sort_index()


# ------------------------------------------------------------------------------------------------ choosing
def life(x: pd.Series) -> pd.Series:
    """From the first day with a profit or loss on; days without one are zero."""
    x = x.fillna(0.0)
    return x[x.ne(0).cumsum() > 0]


def sharpe(x: pd.Series) -> float:
    x = life(x)
    return float(x.mean() / x.std() * YEAR**0.5) if len(x) > 1 and x.std() > 1e-12 else float("nan")


def entry(normal: pd.DataFrame, dear: pd.DataFrame, late: pd.DataFrame, base: pd.DataFrame, tried: int | None = None) -> pd.DataFrame:
    """Rule 2 for every column of `normal`: one line each, `in` = passes. tried = variants of all topics, also those not in the table (for p_luck)."""
    d = lab.judge(normal, tried, base=base)
    d["cost x2"], d["a day later"] = ([sharpe(z[c]) for c in d.index] for z in (dear, late))
    d["dials work"] = [not np.array_equal(normal[c], dear[c], equal_nan=True) and not np.array_equal(normal[c], late[c], equal_nan=True) for c in d.index]
    d["in"] = (d["t"] >= T_MIN) & (d[["half1", "half2", "cost x2", "a day later"]] > 0).all(axis=1) & d["dials work"]
    return d


def families(r: pd.DataFrame, limit: float = LIKE) -> list[list[str]]:
    """Groups of columns that are linked by correlations above the limit, on the days both have lived."""
    alive = r.apply(life).reindex(r.index)
    c = alive.corr(min_periods=250).fillna(0.0)
    left, out = list(r.columns), []
    while left:
        group, new = [], [left.pop(0)]
        while new:
            a = new.pop()
            group.append(a)
            near = [b for b in left if c.loc[a, b] > limit]
            left = [b for b in left if b not in near]
            new += near
        out.append(sorted(group))
    return out


def make_book(r: pd.DataFrame, groups: list[list[str]]) -> pd.Series:
    """Rules 3 and 4. A member that has not started yet leaves its risk to the others of its family, a family to the other families."""
    member = {c: lab.target_volatility(life(r[c]), VOL).reindex(r.index) for g in groups for c in g}
    family = pd.concat([lab.target_volatility(pd.concat([member[c] for c in g], axis=1).mean(axis=1), VOL) for g in groups], axis=1)
    return lab.target_volatility(family.mean(axis=1).dropna(), VOL).reindex(r.index)


def chance(x: pd.Series, draws: int = 10000, block: int = 20, seed: int = 7) -> tuple[float, float, float]:
    """(2.5% and 97.5% end of the range of the Sharpe ratio, chance of such a mean without an edge), days drawn in blocks of 20 on average."""
    v = x.dropna().to_numpy()
    T, rng = len(v), np.random.default_rng(seed)
    s, m = np.empty(draws), np.empty(draws)
    for i in range(draws):
        new = rng.random(T) < 1 / block
        new[0] = True
        start, first = rng.integers(0, T, T), np.maximum.accumulate(np.where(new, np.arange(T), 0))
        z = v[(start[first] + np.arange(T) - first) % T]
        m[i], sd = z.mean(), z.std()
        s[i] = m[i] / sd * YEAR**0.5 if sd > 1e-12 else 0.0       # a draw without a single trade, as in the engine
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)), float((1 + (m - v.mean() >= v.mean()).sum()) / (draws + 1))


def replay(normal: pd.DataFrame, dear: pd.DataFrame, late: pd.DataFrame, base: pd.DataFrame, first: int = 2000) -> pd.Series:
    """The rules as a procedure: at the end of every year choose among ALL variants with what was known, hold the book for the next year. Not
    a clean test (the ideas themselves were found on the whole history), but it shows what choosing by past results is worth."""
    parts = []
    for y in range(first, int(DEV_END[:4])):
        cut = f"{y}-12-31"
        seen = normal.loc[:cut]
        d = entry(seen, dear.loc[:cut], late.loc[:cut], base.loc[:cut])
        who = list(d.index[d["in"]])
        if not who:
            parts.append(pd.Series(0.0, index=normal.loc[f"{y + 1}"].index))
            continue
        parts.append(make_book(normal.loc[:f"{y + 1}", who], families(seen[who])).loc[f"{y + 1}"].fillna(0.0))
    return pd.concat(parts)


def line(name: str, x: pd.Series, base: pd.DataFrame) -> str:
    x = life(x)
    b, se, e = lab.regression(x.to_numpy(), base.reindex(x.index).fillna(0.0).to_numpy())
    eq, (lo, hi, p) = x.cumsum(), chance(x, 2000)
    return (f"{name:34s} {x.index[0].date()} .. {x.index[-1].date()}  Sharpe {sharpe(x):5.2f} ({lo:5.2f} .. {hi:5.2f})  chance {p:.4f}  {100 * x.mean() * YEAR:5.1f}% a year at "
            f"{100 * x.std() * YEAR**0.5:4.1f}%  worst fall {100 * (eq.cummax().clip(lower=0) - eq).max():4.1f}%  alpha t {b[0] / se[0]:5.2f}")


def choose() -> dict:
    normal, dear, late = (pd.read_csv(FOLDER / f"{k}.csv", index_col=0, parse_dates=True) for k in ("normal", "cost", "delay"))
    base = lab.known()
    named = [f"{t}.{c}" for t in topics() for c in _module(t).CANDIDATES]
    tried = max(sum(TRIED.values()), normal.shape[1])
    d = entry(normal, dear, late, base, tried)
    d["named"], d["audit"] = d.index.isin(named), [AUDIT.get(c, "") for c in d.index]
    who = [c for c in d.index if d.at[c, "in"] and d.at[c, "named"] and AUDIT.get(c, "missing") not in ("missing", "broken")]
    d["member"] = d.index.isin(who)
    d.to_csv(FOLDER / "entry.csv")
    print(f"{normal.shape[1]} variants in the table, {tried} tried; {len(named)} named, {len(who)} members")
    print(d[d["named"]].drop(columns=["named", "vol"]).round(2).to_string())
    if missing := [c for c in named if c not in AUDIT]:
        print("no word of an auditor yet:", ", ".join(missing))
    if not who:
        return {"book": []}
    groups = families(normal[who])
    b = make_book(normal, groups)
    print("BOOK =", json.dumps(groups))
    print(line("the book", b, base), line("equal to the procedure, year by year", replay(normal, dear, late, base), base), sep="\n")
    b.to_csv(FOLDER / "book.csv")
    return {"book": groups}


# ------------------------------------------------------------------------------------------------ the one test
def final(window: str, again: str | None = None) -> dict:
    """Opens the locked years for the committed book. The same precautions as in holdout.py."""
    with alone(holdout.FOLDER):
        return _final(window, again)


def _final(window: str, again: str | None) -> dict:
    name, (first, end) = f"book_{window}", WINDOWS[window]
    if not BOOK:
        raise SystemExit("the book is empty: run  collect  and  choose,  copy the families into BOOK and commit")
    if window != "main" and "main" not in OPENED and not any(e["window"] == "book_main" and e["event"] == "finished" and "changed_before_2019" not in e for e in holdout.log()):
        raise SystemExit("run the window 'main' first")
    if (before := [e["time"] for e in holdout.log() if e["window"] == name and e["event"] == "started"] or [OPENED[w] for w in (window,) if w in OPENED]) and not again:
        raise SystemExit(f"already opened on {before[0]}. A second look is not a test any more; if it is needed: --again \"reason\"")
    if os.environ.get("CME_ENGINE"):
        raise SystemExit("unset CME_ENGINE first: the locked test uses the engine that is built from the committed code")
    if (s := holdout.code_state())["changed"]:
        raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(s["changed"]))
    engine.build_engine()
    names, who = sorted({c.split(".")[0] for g in BOOK for c in g}), [c for g in BOOK for c in g]
    # Everything that can fail or has to be fetched comes before "started": the test can be made only once.
    if lost := [f"{n}: {len(x)} files, {x[0]} ..." for n in names if (x := getattr(_module(n), "missing", lambda end: [])(end))]:
        raise SystemExit(f"fetch these files up to {end} first:\n" + "\n".join(lost))
    if fetched := option_data.complete():
        print(f"{len(fetched)} price files that ended at the lock were completed; the files up to {DEV_END} are built again from them")
        lab.build(DEV_END)
    os.environ["CME_OFFLINE"] = "1"
    old = collect(DEV_END, names)[who]
    holdout._write({"window": name, "event": "started", "again": again, "book": BOOK} | s)
    os.environ["CME_HOLDOUT"] = "1"
    lab.build(end)
    new = collect(end, names)[who]
    days = old.index[:-1]
    if peek := [c for c in who if not np.allclose(old.loc[days, c], new[c].reindex(days), rtol=1e-9, atol=1e-13, equal_nan=True)]:
        holdout._write({"window": name, "event": "finished", "verdict": ["INVALID"], "changed_before_2019": peek})
        raise SystemExit(f"results up to 2018 change when later years are added: {', '.join(peek)}. Something looks ahead, no result")
    base = lab.known(end).loc[first:]
    x = pd.concat([make_book(new, BOOK).rename("the book")] + [lab.target_volatility(life(new[c]), VOL).reindex(new.index).rename(c) for c in who], axis=1).loc[first:].fillna(0.0)
    FOLDER.mkdir(parents=True, exist_ok=True)
    x.to_csv(FOLDER / f"final_{window}.csv")
    lo, hi, p = chance(x["the book"])
    word = "too short to decide anything" if window != "main" else "PASSED" if p < 0.05 and x["the book"].mean() > 0 else "NOT PASSED"
    out = [f"the book: net Sharpe {sharpe(x['the book']):.2f} (95% range {lo:.2f} .. {hi:.2f}), chance of this without an edge {p:.4f}: {word}"]
    out += [line(c, x[c], base) for c in x if x[c].ne(0).any()]
    out += [f"  {y}: {100 * g.sum():+.1f}%" for y, g in x["the book"].groupby(x.index.year)]
    f = holdout.FOLDER / window / "x_arena_net.csv"
    if f.is_file():
        c = engine.read_series(f)["council_equal"].reindex(x.index).fillna(0.0)
        out += [line("the champion of the first contest", c, base), line("half of each", (c + x["the book"]) / 2, base), f"correlation of the two: {c.corr(x['the book']):.2f}"]
    holdout._write({"window": name, "event": "finished", "verdict": out})
    print(*out, sep="\n")
    return {"verdict": out}


def main(argv: list[str]) -> int:
    if argv == ["collect"]:
        FOLDER.mkdir(parents=True, exist_ok=True)
        for k, cost, delay in (("normal", 1.0, 0), ("cost", 2.0, 0), ("delay", 1.0, 1)):
            x = collect(cost=cost, delay=delay)
            x.to_csv(FOLDER / f"{k}.csv")
            print(k, x.shape)
    elif argv == ["choose"]:
        choose()
    elif argv[:1] == ["final"] and len(argv) in (2, 4) and argv[1] in WINDOWS and (len(argv) == 2 or argv[2] == "--again"):
        final(argv[1], argv[3] if len(argv) == 4 else None)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
