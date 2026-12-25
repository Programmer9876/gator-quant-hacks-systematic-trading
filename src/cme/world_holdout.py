"""
world_holdout.py -- one locked test on futures outside CME, 2019-01-01 .. 2024-03-28. This plan is committed BEFORE the window is opened.

    python -m src.cme.world_holdout plan      # what will be tested and what counts as a success
    python -m src.cme.world_holdout run       # once: a line in the log before, a line with the result after

WHAT IS TESTED. The champion of holdout.py, unchanged in every setting: the same traders, the same ten members of the council, plain average. It trades
the 36 markets of world.py alone and learns from them alone, once a year, from data up to that day. No rule, setting or market was changed after its
result on the development years of these markets (up to 2018: council 1.13, classic mix 1.03, plain trend 0.80, long only 0.91, net Sharpe).

WHAT DECIDES. Net Sharpe ratio above zero in the window, one-sided 5%, block bootstrap, as in the first test. Expected: 0.7, the same as there.

WHAT THIS TEST CANNOT SAY. It is a test on new MARKETS, not in new YEARS. We already know that the same champion earned a Sharpe of 1.00 on the CME markets
in these years, and that 2020 to 2022 were good for trends everywhere. German and American bonds move together, so part of a success would only repeat what
we know. Therefore a second number is written down in advance: the profit that the CME champion of the same days does not explain (regression of the daily
return on the CME champion's return of the day before, the same day and the day after, because the exchanges close at different hours; Newey-West t-value).
Two more numbers are shown, also written down in advance:
  * the champion without the eleven bond and rate futures. In the development years foreign bonds carried most of what these markets add, and yields fell
    almost all the time. From 2021 on they rose;
  * the two champions side by side, half the money each, against the CME champion alone. In the development years the council on all 79 markets had a Sharpe of
    1.59 against 1.39 (difference 0.03 to 0.38 with 95%), all of it because more markets spread the risk better, none because the learners learned more.
All three are shown whatever they are, and none of them changes the verdict.

The rules of holdout.py hold here too: committed code, engine built from it, a trace of every look, and no result if any opinion up to 2018 changes when
the later years are added.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.cme import engine, holdout, world
from src.cme.data import CME_DATA, HOLDOUT_END, OUT, load_panel
from src.cme.paper import alone, data_id

PLAN = {"markets": [c.sym for c in world.WORLD], "window": ("2019-01-01", HOLDOUT_END), "alpha": 0.05, "expected_sharpe": 0.7,
        **{k: holdout.PLAN[k] for k in ("champion", "council", "traders", "trial_sd")}}
# Filled in by hand after the run, so that a new clone knows it too.
OPENED = ("2026-12-25 00:25 UTC, code of commit 2c271f1: council_equal net Sharpe 1.43 (0.39 .. 2.48), p 0.005, passed; at double cost 1.31, a day later 1.35, without "
          "the eleven bond futures 1.55. Beyond the CME champion 8.4% a year, t 1.9; half of the money in each: 1.37 against 0.98, difference +0.39 (-0.12 .. +0.92). "
          "Looked at afterwards: without cocoa 1.15, without the soft commodities 0.99, without all farm products 0.59; bonds alone 0.09")
FOLDER = OUT / "world_holdout"
LOG = FOLDER / "log.jsonl"


def _write(entry: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds")} | entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def beyond(y: pd.Series, x: pd.Series, lags: int = 10) -> dict:
    """Yearly profit of y that x (the day before, the same day, the day after) does not explain, with its t-value."""
    d = pd.concat([y, x.shift(1), x, x.shift(-1)], axis=1, keys=["y", "before", "same", "after"]).dropna()
    a = np.column_stack([np.ones(len(d)), d[["before", "same", "after"]].to_numpy()])
    b = np.linalg.lstsq(a, d["y"].to_numpy(), rcond=None)[0]
    e = a * (d["y"].to_numpy() - a @ b)[:, None]
    s = e.T @ e
    for k in range(1, lags + 1):
        g = e[k:].T @ e[:-k]
        s += (1 - k / (lags + 1)) * (g + g.T)
    inv = np.linalg.inv(a.T @ a)
    return {"yearly": round(252 * b[0], 4), "t": round(float(b[0] / np.sqrt((inv @ s @ inv)[0, 0])), 2), "slope": round(float(b[1:].sum()), 2), "days": len(d)}


def side_by_side(y: pd.Series, x: pd.Series, n: int = 4000, block: int = 21, seed: int = 1) -> dict:
    """Net Sharpe ratio of half x, half y against x alone, with the 95% range of the difference (blocks of days drawn together for both)."""
    d = pd.concat([x, (x + y) / 2], axis=1).dropna().to_numpy()
    sharpe = lambda a: a.mean(axis=-2) / a.std(axis=-2) * 252**0.5                                                      # noqa: E731
    start = np.random.default_rng(seed).integers(0, len(d), (n, -(-len(d) // block)))
    days = (start[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(d)] % len(d)
    one, both = sharpe(d)
    lo, hi = np.quantile(np.diff(sharpe(d[days]), axis=-1), [0.025, 0.975])
    return {k: round(float(v), 2) for k, v in {"alone": one, "together": both, "difference": both - one, "lo": lo, "hi": hi}.items()}


def verdict(x: pd.DataFrame) -> str:
    c = x[x["trader"] == PLAN["champion"]].set_index("test")["value"]
    return (f"{PLAN['champion']} on 36 markets outside CME: net Sharpe {c['sharpe']:.2f} (95% range {c['lo']:.2f} .. {c['hi']:.2f}), chance of this without an edge "
            f"{c['p_zero']:.3f}: " + ("PASSED" if c["p_zero"] < PLAN["alpha"] and c["sharpe"] > 0 else "NOT PASSED"))


def run() -> dict:
    if OPENED or LOG.is_file():
        raise SystemExit("this window was already opened: a second look is not a test any more")
    if os.environ.get("CME_ENGINE"):
        raise SystemExit("unset CME_ENGINE first: the test uses the engine that is built from the committed code")
    state = holdout.code_state()
    if state["changed"]:
        raise SystemExit("commit first, these files differ from the last commit:\n" + "\n".join(state["changed"]))
    dev = load_panel(CME_DATA / "world_dev")
    if data_id(world.build("world")) != data_id(dev):
        raise SystemExit("data/cme/world_dev was not made by this code: run  python -m src.cme.world build")
    engine.build_engine()
    first, last = PLAN["window"]
    old = holdout._compete(dev, FOLDER / "dev" / "x", "20050101", stress=False)
    _write({"event": "started", "plan": PLAN, "dev_data": data_id(dev)} | state)
    os.environ["CME_HOLDOUT"] = "1"
    p, stem = world.build("world", last), FOLDER / "main" / "x"
    new = holdout._compete(p, stem, first)
    who, both = [*PLAN["traders"], "council_equal", "council_merit"], old.index[:-1]
    peek = [n for n in who if not np.array_equal(*(engine.read_table(f"{x}_{n}.forecast")[:len(dev["dates"])] for x in (FOLDER / "dev" / "x", stem)), equal_nan=True)]
    gap = float(np.abs(old.loc[both].to_numpy() - new.loc[both].to_numpy()).max())
    out = {"event": "finished", "data": data_id(p), "days": int((new.index >= first).sum()), "gap_before_2019": gap}
    if peek or not gap <= 1e-12:
        _write(out | {"verdict": "INVALID: results up to 2018 change when later data are added", "forecasts_changed": peek})
        raise SystemExit(f"results up to 2018 change when later years are added (returns by {gap:.2e}, forecasts of: {', '.join(peek) or 'nobody'}): no result")
    x = pd.read_csv(f"{stem}_stress.csv")
    out |= {"verdict": verdict(x), "table": {t: g.set_index("test")["value"].round(4).to_dict() for t, g in x[x["test"].isin(["sharpe", "t", "lo", "hi", "p_zero", "max_dd", "cost x2", "lag 2", "without RATES"])].groupby("trader")}}
    cme = holdout.FOLDER / "main" / "x_arena_net.csv"
    if cme.is_file():
        home = engine.read_series(cme)[PLAN["champion"]]
        out["beyond the CME champion"] = beyond(new[PLAN["champion"]].loc[first:], home.loc[first:])
        out["side by side"] = side_by_side(new[PLAN["champion"]].loc[first:], home.loc[first:])
    _write(out)
    return out


def main(argv: list[str]) -> int:
    if argv == ["plan"]:
        print(json.dumps(PLAN, indent=1))
    elif argv == ["run"]:
        with alone(FOLDER):
            r = run()
        print(r["verdict"], *[f"{k}: {r.get(k, 'not known here')}" for k in ("beyond the CME champion", "side by side")], sep="\n")
        print(pd.DataFrame(r["table"]).T.sort_values("sharpe", ascending=False).to_string())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
