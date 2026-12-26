"""
wide.py -- does the council of AI traders get better when it trades 79 markets instead of 43, and why?

    python -m src.cme.world build           # first: the panels world_dev (36 markets outside CME) and both_dev (79)
    python -m src.cme.wide train            # all traders on the three panels, and the transfer runs (long)
    python -m src.cme.wide report           # the tables below
    python -m src.cme.wide attack           # the main result under double cost, delay, without groups and years

THE PLAN (committed before the first result on these 79 markets; known before: some results on the 36 alone, 1990 to 2018, made by others: classic
mix 1.03, linear 1.15, forest 1.07, trend 0.80, long only 0.91, and the council's 1.39 on the 43)
Traders, council and settings are those of PLAN in holdout.py, unchanged. Development years only. Periods: 1990 to 2012, 2013 to 2018, all.
Differences of Sharpe ratios come with a 95% range (days drawn in blocks of 20, the same for both sides).
  1 wider     council and members trained and traded on 79 markets ("both") against the same on 43 ("core"). The one main question: is the council on
              both better than on core, with a range that does not contain zero?
  2 why       A = core council on its 43 markets; B = the core council on 43 and the council trained on the 36 alone ("world"), side by side in one
              account; C = trained on all 79. B - A is what more markets give, C - B what learning from more examples gives. Then the part of C that
              trades CME markets alone against A, and its part outside CME against the world council, on the same days and markets.
  3 transfer  ridge, forest, mlp, lstm, rl_learned trained on 79 markets where only the 43, only the 36, or all of them teach (--teach): each part
              traded with lessons from itself, from the others, from all; and the average of the five. Left out: linear, network, experts and allocator,
              which learn something of every market or risk group for itself, so that nothing can be handed over (no metals, currencies or meats
              outside CME). Yardstick without learning: the classic mix.
  4 dear      the council on both without markets whose round trip (two trades at the cost of that time) is dearer than 0.20 of a usual day's move; judged
              on the first session of a month by the day before; a market comes back below 0.15. Neighbours 0.10 and 0.40 (back at three quarters).
  5 shares    Fact: the league does not share risk by groups; it solves for positions with half the correlations (own = 0.5). The one alternative: the
              shares by the root of the number of markets in a group (own = 0). For the reader: how much risk each group really had.
Expected: 1 a gain of 0.1 to 0.2 for the council, from B - A; C - B about zero; transfer about as good as own lessons, because these learners learn little;
4 a small gain, 5 worse. Everything that is tried is shown.

WHAT CAME OUT
  1 The council on 79 markets makes 1.59 against 1.39: +0.20 (range 0.03 to 0.38), the same +0.20 before and after 2013. Its worst fall is deeper, 20%
    against 16%.
  2 All of it comes from more markets: side by side 1.58, learned together 1.59. More examples do not make better forecasts for the 43 (1.36 against
    1.39); outside CME they help ridge only.
  3 Lessons travel: five learners taught by the other markets lose 0.07 (43) and 0.01 (36) against own lessons, both inside the noise. Ridge, which
    starts from zero, is the exception on the 43 (-0.41). It is as much a sign that they learn little as that what they learn is general.
  4 Leaving out dear markets costs 0.27 at the limit written down (0.08 at 0.40, 0.51 at 0.10), nearly all of it before 2013.
  5 Shares by the root of the group: worse by 0.24.
  Attacks: a day later +0.20. Double cost +0.14 (-0.03 to 0.31), double cost of the new markets alone +0.08. Without the 11 new bond futures only +0.05
  (-0.08 to 0.20): most of the gain is foreign bonds in a time when yields fell almost everywhere.
"""
from __future__ import annotations

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import engine, world
from src.cme.alpha.learners import LEAGUE, difference, sharpe
from src.cme.data import CME_DATA, OUT, load_panel
from src.cme.holdout import PLAN

FOLDER = OUT / "wide"
STEMS = {"core": CME_DATA / "panel_dev", "world": world.stem("world"), "both": world.stem("both")}
FIVE = ["ridge", "forest", "mlp", "lstm", "rl_learned"]
FIRST = "19900101"


def trained(name: str, panel_id: int) -> bool:
    """Is this run complete, and was it made from the panel as it is now?"""
    who = [*PLAN["traders"], "council_equal", "council_merit"] if name in STEMS else FIVE
    files = [FOLDER / f"{name}_{n}.forecast" for n in who]
    return (FOLDER / f"{name}.txt").is_file() and all(f.is_file() and engine.table_id(f) == panel_id for f in files)


def train(only: list[str] | None = None) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    who, council, ids = ",".join(PLAN["traders"]), ",".join(PLAN["council"]), {}
    for name in only or [*STEMS, "from_core", "from_world"]:
        stem = STEMS[name if name in STEMS else "both"]
        ids[stem] = ids.get(stem) or engine.panel_id(load_panel(stem))
        if trained(name, ids[stem]):
            continue
        (FOLDER / f"{name}.txt").unlink(missing_ok=True)                        # it is written last: no text, no complete run
        if name in STEMS:
            text = engine.run("league", panel=STEMS[name], agents=who, out=FOLDER / name)
            text += engine.run("arena", panel=STEMS[name], forecasts=FOLDER / name, agents=who, council=council, out=FOLDER / name)
        else:
            teach = ",".join(load_panel(STEMS[name[5:]])["sym"])
            text = engine.run("league", panel=STEMS["both"], agents=",".join(FIVE), teach=teach, out=FOLDER / name)
        (FOLDER / f"{name}.txt").write_text(text)


class Panel:
    """Dates, names and costs of a panel, and the back-test of a table on it under the league's rules."""

    def __init__(self, stem: Path):
        self.stem, p = stem, load_panel(stem)
        self.dates, self.sym, self.cls, self.p = p["dates"], p["sym"], np.array(p["cls"]), p
        with tempfile.TemporaryDirectory() as tmp:
            engine.run("dump", panel=stem, what="sig", out=f"{tmp}/sig")
            self.sig = engine.read_table(f"{tmp}/sig")

    @cached_property
    def id(self) -> int:
        return engine.panel_id(load_panel(self.stem))

    def trade(self, f: pd.DataFrame, held: bool = False, **settings):
        x = f.reindex(index=self.dates, columns=self.sym).to_numpy(float)
        with tempfile.TemporaryDirectory() as tmp:
            engine.write_table(f"{tmp}/x", x)
            engine.run("sim", panel=self.stem, forecast=f"{tmp}/x", out=f"{tmp}/r", threads=1, **{"from": FIRST}, **(LEAGUE | settings))
            r = engine.read_series(f"{tmp}/r.csv")
            return (r, engine.read_table(f"{tmp}/r.held")) if held else r


def opinion(run: str, trader: str, panel: Panel) -> pd.DataFrame:
    return pd.DataFrame(engine.read_table(FOLDER / f"{run}_{trader}.forecast", panel.id), index=panel.dates, columns=panel.sym)


def on_days(f: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The table on another calendar: on a day it does not have, the last opinion before it."""
    return f.reindex(days.union(f.index)).ffill(limit=5).reindex(days) if not days.isin(f.index).all() else f.reindex(days)


def too_dear(p: Panel, limit: float) -> np.ndarray:
    """True = left out. Decided on the first session of a month with the numbers of the day before."""
    d = p.p
    era = np.select([p.dates < "1995-01-01", p.dates < "2005-01-01"], [3.0, 2.0], 1.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        trip = 2 * era * (d["fee"] + d["hs"] * d["mult"]) / (p.sig * d["mult"])
    out, now = np.zeros(trip.shape, bool), np.zeros(trip.shape[1], bool)
    month = p.dates.month
    for t in range(1, len(trip)):
        if month[t] != month[t - 1]:
            now = np.where(trip[t - 1] > limit, True, np.where(trip[t - 1] < 0.75 * limit, False, now))
        out[t] = now
    return out


def line(r: pd.DataFrame, base: pd.DataFrame | None = None) -> dict:
    x = r["net"]
    eq = x.cumsum()
    d = {"1990-2012": sharpe(x[:"2012"]), "2013-2018": sharpe(x["2013":]), "all": sharpe(x), "gross": sharpe(r["gross"]), "cost % a year": 100 * r["cost"].mean() * 252, "worst fall %": 100 * (eq.cummax().clip(lower=0) - eq).max()}
    if base is not None:
        days = x.index.union(base.index)
        a, b = x.reindex(days, fill_value=0.0), base["net"].reindex(days, fill_value=0.0)
        g, lo, hi = difference(a, b)
        d |= {"gain": g, "low": lo, "high": hi, "gain 1": difference(a[:"2012"], b[:"2012"], 2)[0], "gain 2": difference(a["2013":], b["2013":], 2)[0], "correlation": a.corr(b)}
    return d


def _all(jobs: dict) -> dict:
    with ThreadPoolExecutor(3) as ex:
        return dict(zip(jobs, ex.map(lambda f: f(), jobs.values())))


def _show(title: str, rows: dict) -> pd.DataFrame:
    d = pd.DataFrame(rows).T
    print(f"\n{title}\n{d.round(2).to_string()}")
    d.to_csv(FOLDER / f"table_{title.split()[0]}.csv")
    return d


def report() -> None:
    P = {k: Panel(s) for k, s in STEMS.items()}
    c = "council_equal"
    who = [c, "council_merit", *PLAN["traders"]]
    # 1
    r = _all({(k, n): (lambda k=k, n=n: P[k].trade(opinion(k, n, P[k]))) for k in P for n in who})
    _show("1 wider: 79 markets, gains against the same trader on the 43", {n: line(r["both", n], r["core", n]) for n in who})
    _show("1b the 43 alone", {n: line(r["core", n]) for n in who})
    _show("1c the 36 alone", {n: line(r["world", n]) for n in who})
    # 2
    A, C = r["core", c], r["both", c]
    both, core, out = P["both"], P["core"], P["world"]

    def side_by_side(n):
        return pd.concat([on_days(opinion("core", n, core), both.dates), on_days(opinion("world", n, out), both.dates)], axis=1)
    B = both.trade(side_by_side(c))
    _show("2 why: A core, B side by side, C learned together", {"A": line(A), "B against A": line(B, A), "C against B": line(C, B), "C against A": line(C, A),
                                                               "half A half world": line((A + r["world", c].reindex(A.index).fillna(0.0)) / 2, A)})
    part = _all({(s, n): (lambda s=s, n=n: P[s].trade(on_days(opinion("both", n, both)[P[s].sym], P[s].dates))) for s in ("core", "world") for n in [c, *PLAN["council"]]})
    _show("2b lessons from 79, traded on the 43 alone, against lessons from the 43", {n: line(part["core", n], r["core", n]) for n in [c, *PLAN["council"]]})
    _show("2c lessons from 79, traded on the 36 alone, against lessons from the 36", {n: line(part["world", n], r["world", n]) for n in [c, *PLAN["council"]]})
    # 3
    t = {}
    for s, own, other in (("core", "from_core", "from_world"), ("world", "from_world", "from_core")):
        get = lambda run, n: on_days(opinion(run, n, both)[P[s].sym], P[s].dates)
        mean = lambda run: sum(get(run, n) for n in FIVE) / 5
        q = _all({(run, n): (lambda run=run, n=n: P[s].trade(mean(run) if n == "five" else get(run, n))) for run in (own, other, "both") for n in [*FIVE, "five"]})
        for n in [*FIVE, "five"]:
            t[f"{s} {n}: own lessons"] = line(q[own, n], r[s, "human_mix"])
            t[f"{s} {n}: from the others"] = line(q[other, n], q[own, n])
            t[f"{s} {n}: from all"] = line(q["both", n], q[own, n])
    _show("3 transfer: own lessons against the classic mix; the others against own lessons", t)
    # 4
    f, rows = opinion("both", c, both), {}
    for lim in (0.2, 0.1, 0.4):
        dear = too_dear(both, lim)
        used = np.isfinite(f.to_numpy()) & (both.dates >= "1990")[:, None]
        rows[f"limit {lim}: leaves out {100 * dear[used].mean():.0f}%"] = line(both.trade(f.mask(dear)), C)
    _show("4 dear markets left out, against the council on both", rows)
    # 5
    _show("5 shares by the root of the group (own = 0), against own = 0.5", {"both": line(both.trade(f, own=0), C), "core": line(core.trade(opinion("core", c, core), own=0), A)})
    rows = {}
    for own in (0.5, 0):
        _, h = both.trade(f, held=True, own=own)
        size = pd.DataFrame(np.abs(h) * np.nan_to_num(both.sig) * both.p["mult"], index=both.dates, columns=both.cls)["1990":].T.groupby(level=0).sum().T
        rows |= {f"own {own} {a}-{b}": size[a:b].mean() / size[a:b].mean().sum() * 100 for a, b in (("1990", "1999"), ("2000", "2009"), ("2010", "2018"))}
    _show("5b sum of the risks of all positions, % by group", rows)


def attack() -> None:
    """The answer to question 1 when life is harder (added after the tables, to test their main number; nothing is chosen by it)."""
    c, core, both = "council_equal", Panel(STEMS["core"]), Panel(STEMS["both"])
    a, b = opinion("core", c, core), opinion("both", c, both)
    new = np.array([s not in core.sym for s in both.sym])
    jobs = {"as it is": (a, b, {})} | {t: (a, b, k) for t, k in (("cost x2", {"cost": 2}), ("a day later", {"lag": 2}), ("both", {"cost": 2, "lag": 2}))}
    for g in sorted(set(both.cls[new])):                                        # the new markets of one group are not traded
        jobs[f"without the new {g} ({(new & (both.cls == g)).sum()})"] = (a, b.mask(np.broadcast_to(new & (both.cls == g), b.shape)), {})
    for g in sorted(set(both.cls)):                                             # a whole group is missing on both sides
        jobs[f"no {g} at all"] = (a.mask(np.broadcast_to(core.cls == g, a.shape)), b.mask(np.broadcast_to(both.cls == g, b.shape)), {})
    jobs["the new markets cost x2"] = (a, b, {"dear": True})
    rows = {}

    def one(k):
        x, y, o = jobs[k]
        if not o.get("dear"):
            return core.trade(x, **o), both.trade(y, **o)
        p = dict(both.p)
        p["fee"], p["hs"] = (np.where(new, 2, 1) * p[v] for v in ("fee", "hs"))
        with tempfile.TemporaryDirectory() as tmp:
            from src.cme.data import save_panel
            save_panel(p, Path(tmp) / "p")
            return core.trade(x), Panel(Path(tmp) / "p").trade(y)
    for k, (x, y) in _all({k: (lambda k=k: one(k)) for k in jobs}).items():
        rows[k] = {"core": sharpe(x["net"])} | line(y, x)
        if k == "as it is":
            days = x.index.union(y.index)
            u, v = y["net"].reindex(days, fill_value=0.0), x["net"].reindex(days, fill_value=0.0)
            year = (u - v).groupby(days.year).sum()
            keep = days.year != year.idxmax()
            rows[f"without {year.idxmax()}, its best year"] = {"core": sharpe(v[keep]), "all": sharpe(u[keep])} | dict(zip(("gain", "low", "high"), difference(u[keep], v[keep])))
            rows["blocks of 120 days"] = {"core": sharpe(v), "all": sharpe(u)} | dict(zip(("gain", "low", "high"), difference(u, v, block=120)))
            print(f"volatility a year: core {100 * v.std() * 252**0.5:.1f}%, both {100 * u.std() * 252**0.5:.1f}%; years in which both earned more: {(year > 0).sum()} of {len(year)}")
    _show("6 attacks on question 1", rows)
    n = np.array([np.isfinite(b.to_numpy()[both.dates.year == y][:, new]).any(0).sum() for y in range(1990, 2019)])
    print("new markets traded, 1990 to 2018:", *n)


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train(sys.argv[2:] or None)
    elif sys.argv[1:] == ["report"]:
        report()
    elif sys.argv[1:] == ["attack"]:
        attack()
    else:
        print(__doc__)
