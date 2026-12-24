"""
cross_data.py -- the panel for strategies ACROSS markets: the 43 futures, volatility futures, and gauges to look at.

    python -m src.cme.cross_data build [end]     # -> data/cme/cross_dev.{txt,bin}, up to DEV_END; another end: cross_<end>

* VX, the VIX future (Cboe, not CME), is the one extra market that can be traded: it is what cross-market hedges need most. The
  public data set holds the second month and knows the first one, so the slope of the curve is the usual `carry` column.
* Gauges are series nobody can trade here: volatility indexes, Treasury yields, the dollar index, funds of corporate bonds. They
  are columns like the others, so a rule can read them and the look-ahead test covers them, but their trading cost is set so high
  that the engine never holds them. Yields and indexes are closes; the bond funds are total-return indexes.

All closes are those of the same afternoon in New York; a rule sees them at the close of day t and trades one day later.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme.data import CME_DATA, DEV_END, START, _guard, build_panel, clean_market, half_spread, save_panel
from src.cme.option_data import daily
from src.cme.universe import CORE, Contract

# Before 2007 the VIX future hardly traded.
VX = Contract("VX", "VIX", "CFE", "VOL", 1000, 0.05, 2.50, "VIX future", since="2007-01-01")
GAUGES = {"_VIX": "^VIX", "_VIX3M": "^VIX3M", "_IRX": "^IRX", "_FVX": "^FVX", "_TNX": "^TNX", "_DX": "DX-Y.NYB", "_SPX": "^GSPC", "_HYG": "HYG", "_LQD": "LQD", "_IEF": "IEF"}
FUNDS = {"_HYG", "_LQD", "_IEF"}
UNTRADABLE = 1e12                       # half-spread of a gauge


def gauge(name: str, end: str) -> pd.DataFrame:
    d = daily(GAUGES[name]).loc[:end]
    price = d["close"]
    if name in FUNDS:
        price = 100 * (1 + ((d["close"] + d["dividend"]) / d["close"].shift() - 1).fillna(0)).cumprod()
    return pd.DataFrame({"price": price, "chg": price.diff().fillna(0.0), "carry": np.nan, "roll": 0.0})


def build(end: str = DEV_END, start: str = START, workers: int = 3) -> dict:
    """CORE exactly as in the main panel (same calendar), then VX and the gauges."""
    _guard(end)
    p = build_panel(end, start, workers)
    # The extra series never add or remove a day of the main panel.
    x = _on(p["dates"], [clean_market(VX, end)] + [gauge(g, end) for g in GAUGES])
    for k in ("price", "chg", "carry", "ok", "roll"):
        p[k] = np.column_stack([p[k], x[k]])
    extra = [VX] + [Contract(g, "", "", "GAUGE", 1.0, 0.01, 0.0, t) for g, t in GAUGES.items()]
    p["sym"] += [c.sym for c in extra]
    p["cls"] += [c.cls for c in extra]
    for k in ("mult", "tick", "fee"):
        p[k] = np.r_[p[k], [float(getattr(c, k)) for c in extra]]
    p["hs"] = np.r_[p["hs"], half_spread(VX), [UNTRADABLE] * len(GAUGES)]
    return p


def _on(dates: pd.DatetimeIndex, per: list) -> dict:
    """Put series on a given calendar: a quote on another day is not lost, its change is added to the next day of the calendar."""
    T, N = len(dates), len(per)
    out = {k: np.full((T, N), np.nan) for k in ("price", "carry")} | {k: np.zeros((T, N)) for k in ("chg", "ok", "roll")}
    for j, q in enumerate(per):
        q = q[q.index >= dates[0]]
        pos = np.searchsorted(dates, q.index)                       # the first kept day on or after the quote
        q, pos = q[pos < T], pos[pos < T]
        if q.empty:
            continue
        on = dates[pos] == q.index
        np.add.at(out["chg"][:, j], pos, q["chg"].to_numpy(float))
        np.maximum.at(out["roll"][:, j], pos, q["roll"].to_numpy(float))
        out["ok"][pos[on], j] = 1.0
        for k in ("price", "carry"):
            s = pd.Series(q[k].to_numpy(float), index=pos).groupby(level=0).last().reindex(range(T))
            out[k][:, j] = s.ffill() if k == "price" else s.ffill(limit=10)
        out["chg"][pos[0], j] = 0.0
        late = (out["ok"][:, j] == 0) & (out["chg"][:, j] != 0)      # the day itself has no own quote: book the move on the next one
        for t in np.flatnonzero(late):
            nxt = np.flatnonzero(out["ok"][t:, j] == 1)
            if len(nxt):
                out["chg"][t + nxt[0], j] += out["chg"][t, j]
                out["roll"][t + nxt[0], j] = max(out["roll"][t + nxt[0], j], out["roll"][t, j])
            out["chg"][t, j] = out["roll"][t, j] = 0.0
    return out


def stem(end: str = DEV_END) -> Path:
    return CME_DATA / ("cross_dev" if end == DEV_END else f"cross_{end}")


def main(argv: list[str]) -> int:
    if argv[:1] != ["build"] or len(argv) > 2:
        print(__doc__)
        return 2
    end = argv[1] if len(argv) == 2 else DEV_END
    p = build(end)
    save_panel(p, stem(end))
    T, N = p["price"].shape
    print(f"{stem(end)}: {T} days x {N} columns, {p['dates'][0].date()} .. {p['dates'][-1].date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
