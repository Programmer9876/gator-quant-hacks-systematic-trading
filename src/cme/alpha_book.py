"""
alpha_book.py -- from many ideas to one book, and its one test on the locked years.

    python -m src.cme.alpha_book collect          # every variant of every topic up to 2018 -> results/cme/alpha/book/
    python -m src.cme.alpha_book choose           # who gets in and why, the book up to 2018, how much of it may be luck
    python -m src.cme.alpha_book fetch main       # the later rows of the raw files that the members read; shows nothing of them
    python -m src.cme.alpha_book final main       # the locked years, once; then: fetch later, final later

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
 7. The test begins ("started" in holdout/log.jsonl) when its result is ready, and only then can anybody see a number of the locked years. Before that the
    program works with them alone, and what goes wrong there costs nothing: a file or a download that fails, a crash, results up to 2018 that change when the
    later years are added, a member that sleeps in the locked years because its data end,
    members that are not those of `choose` any more. Every such try is in the log too ("prepared", "refused").
Nobody who worked on this has seen a result of these strategies after 2018. But everybody knows the history of those years, and the first contest
(holdout.py) has shown how trend, carry and the AI traders did in them: the test is clean for the strategies, not for the people.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pkgutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd

from src.cme import alpha, alpha_lab as lab, engine, holdout, option_data
from src.cme.data import DEV_END, FORWARD_END, HOLDOUT_END
from src.cme.paper import alone

T_MIN, LIKE, VOL, YEAR = 2.5, 0.5, 0.10, lab.YEAR
# The auditors' word on the candidates, "topic.variant": "sound", "sound with limits" or "broken", and how many variants each topic tried.
# Every auditor was somebody else than the author, rebuilt the candidate from its text and attacked it. What the limits are:
AUDIT: dict[str, str] = {
    "boom_bust.vix_premium": "sound with limits",                   # short VIX futures: one night like February 2018 costs about a third of the capital, the worst size more than all of it
    "countries.bonds_stocks_world_63": "sound with limits",         # a day like October 1987 costs a third to a half of the capital; whole contracts need about $1 million
    "curves.world_plan_2": "sound with limits",                     # little before 2005; 0.38 without its five best markets
    "discounts.january_all": "sound with limits",                   # borrows 2.5 to 4.6 times the capital; its funds fell 39% in 30 days of 2008, which is all of it
    "macro.bonds_stocks_63": "broken",                              # no result of its own beside bonds_stocks_world_63
    "macro.macro_book_all_slow": "sound with limits",               # the auditor's own version: 0.86 instead of 1.13
    "option_flow.book_sized": "sound with limits",                  # most of it is gone one day later
    "option_flow.calm_sized": "sound with limits",                  # sells options: a fall of 10% overnight on its worst evening costs more than the capital
    "option_volatility.book": "sound with limits",                  # five times the capital in options, portfolio margin; VX doubling costs up to half
    "tax_selling.us_mlp_all": "sound with limits",                  # only funds that still exist, only for a small account
    "vix.fair_rich": "sound with limits",                           # the four of vix are one idea; volatility doubling in a day costs up to 93% of the capital
    "vix.p_near_limit": "sound with limits",                        # ten days earned 68% of the profit
    "vix.rich_funds": "sound with limits",                          # the fee for borrowed shares is an assumption and takes a third of it when doubled
    "vix.straddle_SPY": "sound with limits",
}
# (Two groups worked on most topics without knowing of each other. The tries of both count, also where only one version is in this repository.)
TRIED: dict[str, int] = {
    "boom_bust": 173, "countries": 60, "curves": 213, "discounts": 39, "events": 78, "flows_gemini": 17, "formulas": 90, "funds": 151, "hourly": 362, "learners": 214, "macro": 202,
    "margin": 90, "option_flow": 152, "option_income": 245, "option_volatility": 145, "relative_value": 129, "tax_selling": 16, "vix": 269,
}
# The book: families of members, copied from `choose` and committed before `final`.
# With 2,645 tries only vix.fair_rich and macro_book_all_slow are beyond luck at 5%: read the others as insurance premiums and habits of others, not as proofs.
BOOK: list[list[str]] = [
    ["boom_bust.vix_premium", "vix.fair_rich", "vix.rich_funds"],
    ["macro.macro_book_all_slow"],
    ["curves.world_plan_2"],
    ["vix.straddle_SPY"],
    ["option_flow.book_sized", "option_flow.calm_sized"],
    ["tax_selling.us_mlp_all"],
    ["discounts.january_all"],
    ["countries.bonds_stocks_world_63"],
    ["option_volatility.book"],
    ["vix.p_near_limit"],
]
# Members that may stand still for years in the locked window, "topic.variant": why. Every other member that does so stops the test before it begins.
MAY_SLEEP: dict[str, str] = {}
# Windows that have been opened, and when. Filled in by hand after `final` and committed: results and log are not part of the repository, a new clone must know it too.
OPENED: dict[str, str] = {}
WINDOWS = {"main": ("2019-01-02", HOLDOUT_END), "later": ("2024-03-29", FORWARD_END)}
FOLDER = lab.FOLDER / "book"


# ------------------------------------------------------------------------------------------------ collecting
def topics() -> list[str]:
    """All but the bitcoin future: it has other development years and a test of its own, so it names no CANDIDATES."""
    return [t for t in sorted(m.name for m in pkgutil.iter_modules(alpha.__path__)) if hasattr(_module(t), "CANDIDATES")]


def _module(topic: str):
    return importlib.import_module(f"src.cme.alpha.{topic}")


def _one(job: tuple[str, str, float, int]) -> pd.DataFrame:
    topic, end, cost, delay = job
    with lab.stressed(cost, delay):
        x = _module(topic).run(end).add_prefix(f"{topic}.")
    x.attrs = {"price_ends": dict(lab.price_ends)}
    return x


def _end_with(parent: int) -> None:
    """A helper process ends when the program that started it is gone. Otherwise the helpers of a killed program wait for work for ever."""
    def watch():
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def collect(end: str = DEV_END, names: list[str] | None = None, cost: float = 1.0, delay: int = 0, workers: int = 3) -> pd.DataFrame:
    """Daily net returns of all variants, one column "topic.variant" each. attrs["price_ends"]: last day of every Yahoo price they asked for."""
    jobs = [(t, end, cost, delay) for t in names or topics()]
    with ProcessPoolExecutor(workers, initializer=_end_with, initargs=(os.getpid(),)) as ex:
        parts = list(ex.map(_one, jobs))
    x = pd.concat(parts, axis=1).sort_index()
    x.attrs = {"price_ends": {t: d for p in parts for t, d in p.attrs["price_ends"].items()}}
    return x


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


@contextmanager
def _opened(window: str):
    """The lock is open for this program and those that it starts, until the end of the block."""
    names = ("CME_HOLDOUT", "CME_BOOK")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update(dict(zip(names, ("1", window))))
    try:
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def _tested(window: str) -> list[str]:
    """When this window was opened, first time first: from the log or, on a computer without it, from OPENED."""
    return [e["time"] for e in holdout.log() if e["window"] == f"book_{window}" and e["event"] == "started"] or [OPENED[w] for w in (window,) if w in OPENED]


def _ready(window: str) -> dict:
    """The state of the code, if a program may touch the locked files of this window at all."""
    if not BOOK:
        raise SystemExit("the book is empty: run  collect  and  choose,  copy the families into BOOK and commit")
    if window != "main" and "main" not in OPENED and not any(e["window"] == "book_main" and e["event"] == "finished" and "changed_before_2019" not in e for e in holdout.log()):
        raise SystemExit("run the window 'main' first")
    if (s := holdout.code_state())["changed"]:
        raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(s["changed"]))
    return s


def _topics() -> list[str]:
    return sorted({c.split(".")[0] for g in BOOK for c in g})


def _missing(end: str) -> list[str]:
    """What has to be fetched before the test, one line for each topic."""
    lost = {"the lab": lab.missing(end)} | {n: getattr(_module(n), "missing", lambda end: [])(end) for n in _topics()}
    return [f"{n}: {len(x)} files, {x[0]} ..." for n, x in lost.items() if x]


def fetch(window: str) -> list[str]:
    """The raw files up to the end of the window, for the topics of the book that keep files of their own. Prints names of files, never a price. -> what is still missing."""
    _ready(window)
    end = WINDOWS[window][1]
    with alone(holdout.FOLDER), _opened(window):
        for n in _topics():
            if get := getattr(_module(n), "fetch_until", None):
                get(end)
    return _missing(end)


def longest_sleep(x: pd.Series) -> int:
    """Most days in a row without a profit or loss."""
    idle = ~x.fillna(0.0).ne(0)
    return int(idle.groupby((~idle).cumsum()).sum().max()) if len(x) else 0


def not_as_chosen(old: pd.DataFrame) -> list[str]:
    """Members whose returns up to 2018 are not those that `choose` saw: files that are not on this computer, or a program that was changed since. The last digits may
    differ, because files are fetched again. Without the table of `collect` nobody can tell."""
    f = FOLDER / "normal.csv"
    seen = pd.read_csv(f, index_col=0, parse_dates=True) if f.is_file() else old
    alike = {c: old[c].fillna(0.0).corr(seen[c].reindex(old.index).fillna(0.0)) if c in seen else 0.0 for c in old}
    return [f"{c}: up to 2018 not the returns that were chosen (correlation {r:.3f}). Files are missing here, or the program is another one: collect and choose again" for c, r in alike.items() if not r > 0.99]


def unfit(old: pd.DataFrame, new: pd.DataFrame, held: pd.DataFrame, end: str) -> list[str]:
    """Why these returns cannot be judged. old and new = returns by data up to 2018 and up to `end`, held = those of the members in the book in the locked window.
    Tells nothing of a profit or loss after 2018, only whether there is one."""
    why = [f"{c}: rows after {day}, its topic does not listen to the last day" for x, day in ((old, DEV_END), (new, end)) for c in x if x[c].loc[pd.Timestamp(day) + pd.Timedelta(days=1):].notna().any()]
    if why:
        return why
    why = [f"{c}: its rows stop at {d.date() if pd.notna(d) else 'no day at all'}, long before {end}" for c in new if not (d := new[c].last_valid_index() or pd.NaT) >= pd.Timestamp(end) - pd.Timedelta(days=10)]
    days = old.index.union(new.index)                                      # a day that is there only with the later years counts, too
    days = days[days <= DEV_END][:-1]
    peek = [c for c in old if not np.allclose(old[c].reindex(days), new[c].reindex(days), rtol=1e-9, atol=1e-13, equal_nan=True)]
    if peek:
        why.append(f"results up to 2018 change when later years are added: {', '.join(peek)}. Something looks ahead, or the files were not all made from the same rows")
    why += [f"{c}: a result that is not a number" for c in new if np.isinf(new[c]).any()]
    for c in old:
        asleep, usual = longest_sleep(held[c]), longest_sleep(life(old[c]))
        if c not in MAY_SLEEP and (not held[c].ne(0).any() or asleep > max(2 * usual, 63)):
            traded = held.index[held[c].ne(0)]
            why.append(f"{c}: " + (f"stands still for {asleep} days in a row in the locked years, last trade {traded[-1].date()}, up to 2018 never more than {usual}" if len(traded) else "never trades in the locked years")
                       + ". Its data end or its program does not go on; if it is right to sleep, write the reason into MAY_SLEEP and commit")
    return why


def _final(window: str, again: str | None) -> dict:
    name, (first, end) = f"book_{window}", WINDOWS[window]
    if (before := _tested(window)) and BOOK and not again:
        raise SystemExit(f"already opened on {before[0]}. A second look is not a test any more; if it is needed: --again \"reason\"")
    s = _ready(window)
    if os.environ.get("CME_ENGINE"):
        raise SystemExit("unset CME_ENGINE first: the locked test uses the engine that is built from the committed code")
    engine.build_engine()
    # Everything that can fail or has to be fetched comes before "started": the test can be made only once.
    if lost := _missing(end):
        raise SystemExit(f"fetch these files up to {end} first (python -m src.cme.alpha_book fetch {window}):\n" + "\n".join(lost))
    if fetched := option_data.complete():
        print(f"{len(fetched)} price files that ended at the lock were completed")
    offline = os.environ.get("CME_OFFLINE")
    os.environ["CME_OFFLINE"] = "1"
    try:
        lab.build(DEV_END)                              # by this code and from the same raw files as the longer ones; older files would look like a look ahead
        old = collect(DEV_END, _topics())
        holdout._write({"window": name, "event": "prepared", "again": again, "book": BOOK} | s)
        with _opened(window):
            try:
                r = _compute(window, old)
            except BaseException as e:
                holdout._write({"window": name, "event": "refused", "why": e.args[0] if isinstance(e, _Unfit) else f"stopped by {type(e).__name__}"})
                raise
            if before:
                r["out"].insert(0, f"NOT THE FIRST RUN ({len(before)} before, the first on {before[0]}): this is no test any more; reason: {again}")
            if any((now := holdout.code_state())[k] != s[k] for k in ("changed", "code")):
                r["out"].append(f"NOTE: the code was changed while the test was running {now['changed']}")
            holdout._write({"window": name, "event": "started", "again": again, "book": BOOK, "returns": r["id"]} | s)
            FOLDER.mkdir(parents=True, exist_ok=True)
            r["table"].to_csv(FOLDER / f"final_{window}{f'_{len(before) + 1}' if before else ''}.csv")
            holdout._write({"window": name, "event": "finished", "verdict": r["out"]})
    finally:
        os.environ.pop("CME_OFFLINE") if offline is None else os.environ.update({"CME_OFFLINE": offline})
    print(*r["out"], sep="\n")
    return {"verdict": r["out"]}


class _Unfit(SystemExit):
    pass


def _compute(window: str, old: pd.DataFrame) -> dict:
    """The whole result, in memory only: nobody sees a number of it before the test has begun."""
    (first, end), who = WINDOWS[window], [c for g in BOOK for c in g]
    lab.build(end)
    new = collect(end, _topics())
    ends = new.attrs.pop("price_ends", {})
    if lost := [c for c in who if c not in old or c not in new]:
        raise _Unfit(f"not in the table of its topic: {', '.join(lost)}")
    old, new = old[who], new[who]
    held = pd.concat([lab.target_volatility(life(new[c]), VOL).reindex(new.index).rename(c) for c in who], axis=1).loc[first:end].fillna(0.0)
    if why := not_as_chosen(old) + unfit(old, new, held, end):
        raise _Unfit("the test was not begun, nothing is lost:\n" + "\n".join(why))
    new = new.loc[:end]                                                    # the table has later days when a variant that is not in the book ignores the last one
    base = lab.known(end).loc[first:]
    x = pd.concat([make_book(new, BOOK).loc[first:].fillna(0.0).rename("the book"), held], axis=1)
    lo, hi, p = chance(x["the book"])
    word = "too short to decide anything" if window != "main" else "PASSED" if p < 0.05 and x["the book"].mean() > 0 else "NOT PASSED"
    out = [f"the book: net Sharpe {sharpe(x['the book']):.2f} (95% range {lo:.2f} .. {hi:.2f}), chance of this without an edge {p:.4f}: {word}"]
    for c in x:
        out.append(line(c, x[c], base) if x[c].ne(0).any() else f"{c:34s} NEVER TRADED in these years: {MAY_SLEEP[c]}")
        if c in old and x[c].ne(0).any() and (n := longest_sleep(x[c])) > max(1.2 * (usual := longest_sleep(life(old[c]))), 20):
            out.append(f"  stood still for up to {n} days in a row, up to 2018 never more than {usual}; last trade {x.index[x[c].ne(0)][-1].date()}{'. ' + MAY_SLEEP[c] if c in MAY_SLEEP else ''}")
    out += [f"  {y}: {100 * g.sum():+.1f}%" for y, g in x["the book"].groupby(x.index.year)]
    f = holdout.FOLDER / window / "x_arena_net.csv"
    if f.is_file():
        c = engine.read_series(f)["council_equal"].reindex(x.index).fillna(0.0)
        out += [line("the champion of the first contest", c, base), line("half of each", (c + x["the book"]) / 2, base), f"correlation of the two: {c.corr(x['the book']):.2f}"]
    out += [f"data: {text}" for text in lab.silent(end, first)]
    if short := [f"{t} ({d.date()})" for t, d in sorted(ends.items()) if pd.Timestamp(first) - pd.Timedelta(days=365) <= d < pd.Timestamp(end) - pd.Timedelta(days=90)]:
        out.append(f"data: Yahoo prices that stop early: {', '.join(short)}")
    return {"table": x, "out": out, "id": hashlib.sha256(new.to_numpy("<f8").tobytes()).hexdigest()[:16]}


def main(argv: list[str]) -> int:
    if argv == ["collect"]:
        FOLDER.mkdir(parents=True, exist_ok=True)
        for k, cost, delay in (("normal", 1.0, 0), ("cost", 2.0, 0), ("delay", 1.0, 1)):
            x = collect(cost=cost, delay=delay)
            x.to_csv(FOLDER / f"{k}.csv")
            print(k, x.shape)
    elif argv == ["choose"]:
        choose()
    elif len(argv) == 2 and argv[0] == "fetch" and argv[1] in WINDOWS:
        lost = fetch(argv[1])
        print("still missing:" if lost else "everything is here", *lost, sep="\n")
        return int(bool(lost))
    elif argv[:1] == ["final"] and len(argv) in (2, 4) and argv[1] in WINDOWS and (len(argv) == 2 or argv[2] == "--again"):
        final(argv[1], argv[3] if len(argv) == 4 else None)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
