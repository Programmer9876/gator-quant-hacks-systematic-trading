"""
paper.py -- a paper-trading account on the newest closes. No broker, no real money, no way to send an order anywhere.

    python -m src.cme.paper step                 # every morning (New York) before 13:00: settle, then write today's orders
    python -m src.cme.paper show                 # the account so far
    python -m src.cme.paper replay --days 60     # act day by day on old data and compare with the back-test (must be equal)

Why this exists: a back-test can always be repaired afterwards. Orders that were written to a file with a time stamp BEFORE
the prices were known cannot. orders.csv is only ever appended to; every line says when it was made, up to which day data
existed, and the fingerprint of that data. Free closes are final only on the next morning, so that is when to run it: with
yesterday's close, for today's. A step after 13:00 is refused, because by then today's close is no longer the future.

One step, exactly like one day of the engine (cpp/cme_engine/src/sim.hpp):
  1. new sessions: yesterday's positions earn dollars per point x change of the close; if an older close came in late or was
     corrected, the difference is booked as well;
  2. the orders of the last step are filled at the close of the first session after them, if the market has a close that day
     (otherwise they lapse), and pay commission and half the spread; a roll pays two commissions and half a spread;
  3. the trader looks at everything up to the last close and writes the orders for the next session.
A day on which nobody runs `step` is a day without new orders, as in real life. A real step looks at prices after 2018, so it
opens the lock of the holdout years, but only after the holdout has been run (or with --unlock).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import engine
from src.cme.data import CME_DATA, FIELDS, OUT, load_panel, save_panel

ORDER_COLS = ["made_at", "data_until", "data_id", "sym", "have", "order", "low", "high", "forecast", "price"]


def era_cost(day: pd.Timestamp) -> float:
    """The engine's assumption on older, dearer markets (derived.cpp). 1 for every date a paper account will ever see."""
    return 3.0 if day < pd.Timestamp("1995-01-01") else 2.0 if day < pd.Timestamp("2005-01-01") else 1.0


def cut(p: dict, last_row: int) -> dict:
    """The panel as it was known at the close of a row."""
    return p | {"dates": p["dates"][:last_row + 1]} | {k: p[k][:last_row + 1] for k in FIELDS}


def data_id(p: dict) -> str:
    """Fingerprint of all numbers in the panel."""
    h = hashlib.sha256()
    for k in FIELDS:
        h.update(np.ascontiguousarray(p[k], "<f8").tobytes())
    return h.hexdigest()[:16]


def check_clock(data_until: pd.Timestamp, now: pd.Timestamp) -> None:
    """Orders made from the close of `data_until` are filled at the close of the next business day. Refuse to write them when
    that close is known already, or nearly."""
    from src.cme.yahoo import business_days
    days = business_days()
    fill = days[days.searchsorted(data_until, side="right")]
    now = now.tz_convert("America/New_York")
    if now.tz_localize(None) >= fill + pd.Timedelta(hours=13):
        raise RuntimeError(f"too late: the newest close is of {data_until.date()}, its orders were due before 13:00 New York time on {fill.date()}, "
                           f"and it is {now:%Y-%m-%d %H:%M} there. Run this in the morning, when the last close has arrived.")


class Account:
    """The files of one paper account: settings.json, positions.csv, and, only ever appended to, orders.csv, days.csv and
    book.csv (contracts of every market after every close)."""

    def __init__(self, folder: Path, trader: str = "human_mix", capital: float = 1e6, vol: float = 0.10):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / "settings.json"
        if f.is_file():
            self.set = json.loads(f.read_text())
        else:
            self.set = {"trader": trader, "capital": capital, "vol": vol, "last_day": None}
            self._save()

    def _save(self) -> None:
        (self.dir / "settings.json").write_text(json.dumps(self.set, indent=1))

    def positions(self) -> dict[str, float]:
        f = self.dir / "positions.csv"
        return dict(pd.read_csv(f).itertuples(index=False, name=None)) if f.is_file() else {}

    def orders(self) -> pd.DataFrame:
        f = self.dir / "orders.csv"
        return pd.read_csv(f, dtype={"data_until": str}) if f.is_file() else pd.DataFrame(columns=ORDER_COLS)

    def days(self) -> pd.DataFrame:
        f = self.dir / "days.csv"
        return pd.read_csv(f, parse_dates=["date"]) if f.is_file() else pd.DataFrame(columns=["date", "gross", "cost", "net", "equity"])

    def book(self) -> pd.DataFrame:
        f = self.dir / "book.csv"
        return pd.read_csv(f, parse_dates=["date"]).set_index("date") if f.is_file() else pd.DataFrame()

    # ------------------------------------------------------------------------------------------------ one step
    def check_history(self, p: dict) -> int:
        """Is this the data set the account was run on? A few corrected closes are normal (returns how many of the last 250
        days x markets changed), anything more would silently rewrite the past."""
        old = load_panel(self.dir / "panel_now")
        rows = p["dates"].get_indexer(old["dates"][-250:])
        if old["sym"] != p["sym"] or rows[-1] < 0 or (rows < 0).mean() > 0.02:
            raise RuntimeError("other markets or other dates than before: this is not the data set the account was run on")
        a, b = old["price"][-250:][rows >= 0], p["price"][rows[rows >= 0]]
        changed = np.abs(a - b) > 1e-6 * np.abs(a)
        if changed.mean() > 0.05:
            raise RuntimeError(f"{changed.mean():.0%} of the known closes changed: this is not the data set the account was run on")
        return int(changed.sum())

    def late_news(self, p: dict) -> float:
        """Dollars by which the last ten settled sessions would look different with today's knowledge of their closes."""
        old, book = load_panel(self.dir / "panel_now"), self.book().iloc[-11:]
        total = 0.0
        for a, b in zip(book.index[:-1], book.index[1:]):
            new = p["chg"][(p["dates"] > a) & (p["dates"] <= b)].sum(axis=0)
            was = old["chg"][(old["dates"] > a) & (old["dates"] <= b)].sum(axis=0)
            total += float((book.loc[a, p["sym"]].to_numpy(float) * p["mult"] * (new - was)).sum())
        return total

    def settle(self, p: dict) -> int:
        """Book all sessions after the last one we know. Returns how many."""
        if self.set["last_day"] is None:
            self.set["last_day"] = str(p["dates"][-1].date())
            return 0
        changed = self.check_history(p)
        if changed:
            print(f"note: {changed} closes of the last 250 days were corrected since the last step")
        rows = np.flatnonzero(p["dates"] > pd.Timestamp(self.set["last_day"]))
        held = np.array([self.positions().get(s, 0.0) for s in p["sym"]])
        o = self.orders()
        o = o[o["data_until"] == self.set["last_day"]].drop_duplicates("sym", keep="last").set_index("sym")["order"]
        pending = np.array([o.get(s, 0.0) for s in p["sym"]])
        equity = self.days()["equity"].iloc[-1] if len(self.days()) else self.set["capital"]
        late = self.late_news(p) if changed else 0.0
        out, book = [], []
        for t in rows:
            gross = float((held * p["mult"] * p["chg"][t]).sum()) + late
            late = 0.0
            fill = np.where(p["ok"][t] == 1, pending, 0.0)
            side = p["fee"] + p["hs"] * p["mult"]
            held = held + fill
            cost = float((np.abs(fill) * side + (p["roll"][t] == 1) * np.abs(held) * (side + p["fee"])).sum()) * era_cost(p["dates"][t])
            equity += gross - cost
            out.append([p["dates"][t].date(), gross, cost, gross - cost, equity])
            book.append([p["dates"][t].date(), *held])
            pending = np.zeros_like(pending)
        if out:
            f = self.dir / "days.csv"
            pd.DataFrame(out, columns=["date", "gross", "cost", "net", "equity"]).to_csv(f, mode="a", header=not f.is_file(), index=False)
            f = self.dir / "book.csv"
            pd.DataFrame(book, columns=["date", *p["sym"]]).to_csv(f, mode="a", header=not f.is_file(), index=False)
            pd.DataFrame({"sym": p["sym"], "contracts": held}).to_csv(self.dir / "positions.csv", index=False)
            self.set["last_day"] = str(p["dates"][-1].date())
        return len(rows)

    def decide(self, p: dict, **options) -> pd.DataFrame:
        """Ask the engine what to do in the next session and write it down."""
        stem = self.dir / "panel_now"
        save_panel(p, stem)
        pos = self.dir / "positions.csv"
        if not pos.is_file():
            pd.DataFrame({"sym": p["sym"], "contracts": 0.0}).to_csv(pos, index=False)
        engine.run("orders", panel=stem, trader=self.set["trader"], capital=self.set["capital"], vol=self.set["vol"],
                   positions=pos, out=self.dir / "next.csv", **options)
        n = pd.read_csv(self.dir / "next.csv").rename(columns={"last_quote": "quote"})
        n["made_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        n["data_until"], n["data_id"] = str(p["dates"][-1].date()), data_id(p)
        f = self.dir / "orders.csv"
        n[ORDER_COLS].to_csv(f, mode="a", header=not f.is_file(), index=False)
        return n

    def step(self, p: dict, now: pd.Timestamp | None = None, **options) -> pd.DataFrame | None:
        """Settle and decide. None when there is no new session since the last step. `now` = the clock; without it (replays)
        nobody checks whether the orders come in time."""
        fresh = self.set["last_day"] is None
        if now is not None and (fresh or p["dates"][-1] > pd.Timestamp(self.set["last_day"])):
            check_clock(p["dates"][-1], now)
        if self.settle(p) == 0 and not fresh:
            return None
        n = self.decide(p, **options)
        self._save()                     # last: a step that failed half-way is simply repeated
        return n


def newest_panel(base: Path | None = None, download: bool = True) -> dict:
    """Contract-level history (saved by  python -m src.cme.data build) continued with the newest free closes, in the markets
    of the locked test's last window (elsewhere a free close is no good stand-in for the contract we hold)."""
    from src.cme import yahoo
    from src.cme.holdout import PLAN
    p = load_panel(Path(base) if base else CME_DATA / "panel_live")
    if download:
        try:
            print("downloaded:", ", ".join(f"{s} {k}" for s, k in yahoo.update().items()))
        except ConnectionError as e:
            print(f"no download ({e}); going on with the closes on disk")
    return yahoo.extend(p, syms=PLAN["yahoo_markets"])


def replay(p: dict, days: int, folder: Path, trader: str = "human_mix", capital: float = 1e6, **options) -> pd.DataFrame:
    """Run the account day by day over the last `days` sessions of a panel, each day seeing only its own past, and put the
    engine's back-test of the same days next to it. Both columns must agree to rounding."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty: a replay must start from nothing")
    a, T = Account(folder, trader, capital), len(p["dates"])
    for t in range(T - 1 - days, T):
        a.step(cut(p, t), **options)
    stem = folder / "panel_all"
    save_panel(p, stem)
    first = p["dates"][T - days].strftime("%Y%m%d")
    engine.run("league", panel=stem, agents=trader, out=folder / "bt", **options)
    if "," in trader:                    # a council: the arena writes its common forecast
        engine.run("arena", panel=stem, agents=trader, forecasts=folder / "bt", out=folder / "bt")
    engine.run("sim", "whole", "cost-buffer", panel=stem, capital=capital, own=0.5, buffer=0.2, out=folder / "bt_sim",
               forecast=f"{folder}/bt_{'council_equal' if ',' in trader else trader}.forecast", **{"from": first})
    b, d = engine.read_series(folder / "bt_sim.csv"), a.days().set_index("date")
    return pd.DataFrame({"paper": d["net"], "backtest": b["net"].reindex(d.index) * capital})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["step", "show", "replay"])
    ap.add_argument("--trader", default="human_mix")
    ap.add_argument("--capital", type=float, default=1e6)
    ap.add_argument("--base", default=None, help="saved panel without suffix (default data/cme/panel_live)")
    ap.add_argument("--account", default=None, help="folder of the account (default results/cme/paper/<trader>)")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--offline", action="store_true", help="do not download, use the closes on disk")
    ap.add_argument("--unlock", action="store_true", help="step although the holdout has not been run: its years are then no holdout any more")
    a = ap.parse_args(argv)
    folder = Path(a.account) if a.account else OUT / "paper" / a.trader
    if a.cmd == "replay":
        x = replay(load_panel(Path(a.base) if a.base else CME_DATA / "panel_dev"), a.days, Path(str(folder) + "_replay"), a.trader, a.capital)
        print(x.round(2).tail(10).to_string())
        gap = float((x["paper"] - x["backtest"]).abs().max())
        print(f"{len(x)} days, largest difference between paper account and back-test: {gap:.6f} dollars")
        return int(not gap < 0.01)
    acc = Account(folder, a.trader, a.capital)
    if a.cmd == "step":
        from src.cme import holdout
        if not a.unlock and not any(e["window"] == "main" and e["event"] == "finished" for e in holdout.log()):
            ap.error("the holdout years are still locked: run  python -m src.cme.holdout run main  first, or give them up with --unlock")
        os.environ["CME_HOLDOUT"] = "1"
        n = acc.step(newest_panel(a.base, not a.offline), pd.Timestamp.now(tz="UTC"))
        if n is None:
            print("no new session since the last step")
        else:
            todo = n[n["order"] != 0]
            print(f"orders for the session after {n['data_until'].iloc[0]} ({len(todo)}):")
            print(todo[["sym", "have", "order", "low", "high", "price"]].to_string(index=False) if len(todo) else "nothing to do")
    d = acc.days()
    if len(d):
        r = d["net"] / acc.set["capital"]
        print(f"{acc.set['trader']}: {len(d)} sessions since {d['date'].iloc[0].date()}, equity {d['equity'].iloc[-1]:,.0f}, "
              f"costs {d['cost'].sum():,.0f}, last day {d['net'].iloc[-1]:+,.0f}" + (f", Sharpe {r.mean() / r.std() * 252 ** 0.5:.2f}" if len(d) > 20 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
