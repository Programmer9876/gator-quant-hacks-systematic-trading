"""
world.py -- futures outside CME Group: markets that nobody looked at while our strategies and AI traders were made.

    python -m src.cme.world build       # development years, up to 2018  -> data/cme/world_dev and data/cme/both_dev
    python -m src.cme.world audit       # dates, holes and trading cost of these files, as a table

TWO QUESTIONS
  1. Does the method work where nobody tuned it? The unchanged code (same rules, same settings, same yearly learning) runs on these markets
     ALONE ("world"). Whatever was fitted to the CME markets by accident is of no use here.
  2. How much does a wider universe add? The same code on the CME markets and these together ("both").

HOW THE LIST WAS CHOSEN. Written down before any strategy was run on these markets. Of all futures in the public data set that are not in universe.py:
  * the first price is from before 2015, so there are at least four development years;
  * since 2010 (or its start) there is a price on at least 90% of all weekdays (drops the Korean bonds);
  * a round trip costs at most a third of a usual day's move (in the CME list only fed funds is dearer). This drops Swiss bonds, the Helsinki
    index, orange juice, British wheat, European coal and the Straits Times index;
  * one contract for each thing: no small copies, no copy of an American market at another exchange (oil, heating oil and gas at ICE, cotton at
    NYMEX), no basket of markets that are already there (commodity indices, dollar index, developed or emerging markets as a whole);
  * the same exceptions as in universe.py: no sector and company-size indices, no thin currencies, no cross rates. Volatility futures are a topic of
    their own (alpha/vix.py);
  * at least two markets in a risk group: iron ore, the only metal left, is out.
The softs (sugar, cotton, cocoa, coffee) and canola are in the group GRAINS, which here means: what grows on fields.

MONEY. `mult` holds the dollars per point at one fixed exchange rate per currency. The profit in foreign money counts as changed into dollars on
the same day, so the rate only decides how many contracts are held for a given risk, and how much the fee of a contract weighs.

DATES. In the same row of the panel Asia closes about ten hours before New York. That is harmless: an order from the closes of one day is filled at
each market's NEXT close, which comes after all of them. It would be harmful if a file held yesterday's prices under today's date. `audit` shows
that no Asian market does so as a rule: they follow the American day before (0.15 to 0.46), never the one two days before (0.04 at most). That is an average
over all days. It does not see single days or months, and a check in December 2026 did find files that hold an old price for a time.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import data
from src.cme.data import CME_DATA, DEV_END, build_panel, ended, save_panel
from src.cme.universe import BY_SYM, CORE, Contract

# Dollars for one unit of foreign money: round averages of the development years.
MONEY = {"USD": 1.0, "EUR": 1.2, "GBP": 1.6, "JPY": 0.0095, "CHF": 0.9, "CAD": 0.85, "HKD": 0.128, "SGD": 0.7, "KRW": 0.0009}


def _c(sym: str, pst: str, exchange: str, cls: str, points: float, money: str, tick: float, fee: float, name: str, since: str = "") -> Contract:
    return Contract(sym, pst, exchange, cls, points * MONEY[money], tick, fee, name, since=since)


# fee: dollars per contract and side, 2.50 or 3.00 as in universe.py, or the commission of the data set if that is higher
WORLD = [
    _c("GILT", "GILT", "ICE", "RATES", 1000, "GBP", 0.01, 2.50, "British ten-year bond"),
    _c("BUND", "BUND", "EUREX", "RATES", 1000, "EUR", 0.01, 2.50, "German ten-year bond"),
    _c("BOBL", "BOBL", "EUREX", "RATES", 1000, "EUR", 0.01, 2.50, "German five-year bond"),
    _c("SHATZ", "SHATZ", "EUREX", "RATES", 1000, "EUR", 0.005, 2.50, "German two-year bond"),
    _c("BTP", "BTP", "EUREX", "RATES", 1000, "EUR", 0.01, 2.50, "Italian ten-year bond"),
    _c("BTP3", "BTP3", "EUREX", "RATES", 1000, "EUR", 0.01, 2.50, "Italian three-year bond"),
    _c("OAT", "OAT", "EUREX", "RATES", 1000, "EUR", 0.01, 2.50, "French ten-year bond"),
    _c("EURIBOR", "EURIBOR-ICE", "ICE", "RATES", 2500, "EUR", 0.005, 2.50, "European three-month rate"),
    _c("CGB", "CAD10", "MX", "RATES", 1000, "CAD", 0.01, 2.50, "Canadian ten-year bond"),
    _c("CGF", "CAD5", "MX", "RATES", 1000, "CAD", 0.01, 2.50, "Canadian five-year bond"),
    _c("JGB", "JGB", "OSE", "RATES", 1e6, "JPY", 0.01, 4.75, "Japanese ten-year bond"),
    _c("FTSE", "FTSE100", "ICE", "EQUITY", 10, "GBP", 0.5, 2.70, "FTSE 100"),
    _c("DAX", "DAX", "EUREX", "EQUITY", 5, "EUR", 0.5, 2.50, "DAX"),
    _c("CAC", "CAC", "EURONEXT", "EQUITY", 10, "EUR", 0.5, 2.50, "CAC 40"),
    _c("AEX", "AEX", "EURONEXT", "EQUITY", 200, "EUR", 0.05, 3.40, "AEX"),
    _c("IBEX", "IBEX", "MEFF", "EQUITY", 10, "EUR", 5.0, 3.60, "IBEX 35"),            # its spread is missing in the data set: that of the small contract
    _c("SMI", "SMI", "EUREX", "EQUITY", 10, "CHF", 1.0, 3.60, "Swiss market index"),
    _c("ESTX", "EUROSTX", "EUREX", "EQUITY", 10, "EUR", 1.0, 2.50, "Euro Stoxx 50"),
    _c("STXE", "EURO600", "EUREX", "EQUITY", 50, "EUR", 0.1, 2.50, "Stoxx Europe 600"),
    _c("HSI", "HANG", "HKEX", "EQUITY", 50, "HKD", 1.0, 3.85, "Hang Seng"),
    _c("SIMSCI", "MSCISING", "SGX", "EQUITY", 100, "SGD", 0.05, 2.80, "MSCI Singapore"),
    _c("TOPIX", "TOPIX", "OSE", "EQUITY", 1000, "JPY", 0.25, 2.50, "Topix"),
    _c("NIKKEI", "NIKKEI", "OSE", "EQUITY", 100, "JPY", 5.0, 2.50, "Nikkei 225"),
    _c("KOSPI", "KOSPI", "KRX", "EQUITY", 250000, "KRW", 0.05, 24.0, "Kospi 200"),
    _c("A50", "FTSECHINAA", "SGX", "EQUITY", 1, "USD", 1.0, 2.85, "FTSE China A50"),
    _c("BRENT", "BRENT_W", "ICE", "ENERGY", 1000, "USD", 0.01, 3.00, "Brent oil"),
    _c("GASOIL", "GASOIL", "ICE", "ENERGY", 100, "USD", 0.25, 3.00, "European diesel"),
    _c("SUGAR", "SUGAR11", "ICE", "GRAINS", 1120, "USD", 0.01, 3.00, "raw sugar"),
    _c("WSUGAR", "SUGAR_WHITE", "ICE", "GRAINS", 50, "USD", 0.1, 3.00, "white sugar", "1994-01-01"),       # wrong prices between contracts until 1993
    _c("COTTON", "COTTON2", "ICE", "GRAINS", 500, "USD", 0.01, 3.00, "cotton"),
    _c("COCOA", "COCOA", "ICE", "GRAINS", 10, "USD", 1.0, 3.00, "cocoa, New York"),
    _c("LCOCOA", "COCOA_LDN", "ICE", "GRAINS", 10, "GBP", 1.0, 3.00, "cocoa, London"),
    _c("COFFEE", "COFFEE", "ICE", "GRAINS", 375, "USD", 0.05, 3.00, "coffee"),
    _c("ROBUSTA", "ROBUSTA", "ICE", "GRAINS", 10, "USD", 1.0, 3.00, "robusta coffee"),
    _c("CANOLA", "CANOLA", "ICE", "GRAINS", 20, "CAD", 0.1, 3.00, "canola"),
    _c("EWHEAT", "MILLWHEAT", "EURONEXT", "GRAINS", 50, "EUR", 0.25, 3.00, "European wheat", "2007-01-01"),  # stands still on a third of the days before
]
SETS = {"world": WORLD, "both": CORE + WORLD}


def stem(which: str, end: str = DEV_END) -> Path:
    return CME_DATA / (f"{which}_dev" if end == DEV_END else f"{which}_{end}")


def build(which: str, end: str = DEV_END, workers: int = 3) -> dict:
    """The panel of one list. "both" after 2018 is for the alpha lab and has its lock; "world" alone has had its test (world_holdout.py)."""
    if which == "both" and pd.Timestamp(end) > pd.Timestamp(DEV_END):
        from src.cme.holdout import new_guard
        new_guard(end)
    return build_panel(end, contracts=SETS[which], workers=workers)


# ------------------------------------------------------------------------------------------------ are these files fit for use?
PARTNER = {"RATES": "ZN", "EQUITY": "ES", "ENERGY": "CL", "GRAINS": "ZC"}


def _clean(c: Contract) -> pd.DataFrame:
    return data._chain(data.read_raw(c), DEV_END)


def audit(workers: int = 3) -> pd.DataFrame:
    """One line per market: first day, share of weekdays with a price since 2010, days without a change, largest jump against the last three months'
    volatility, cost of a round trip in % of a usual day's move, and the correlation with the American partner's day: same, one before, two before."""
    partners = [BY_SYM[s] for s in PARTNER.values()]
    with ProcessPoolExecutor(workers) as ex:
        files = dict(zip([c.sym for c in partners + WORLD], ex.map(_clean, partners + WORLD)))
    out = {}
    for c in WORLD:
        x, us = files[c.sym], files[PARTNER[c.cls]]
        y = x[x.index >= "2010-01-01"]
        sd = np.sqrt((x["chg"] ** 2).ewm(span=60, min_periods=20).mean().shift())
        usual = y["chg"][y["chg"] != 0].abs().median() / 0.6745
        r, u = (d["chg"] / d["price"].shift().abs() for d in (x, us))
        r = r[r != 0].dropna().clip(-0.2, 0.2)
        same = [round(float(np.corrcoef(r, u.reindex(r.index.union(u.index)).fillna(0.0).shift(k).reindex(r.index).fillna(0.0).clip(-0.2, 0.2))[0, 1]), 2) for k in (0, 1, 2)]
        out[c.sym] = {"from": x.index[0].date(), "days": round(len(y) / np.busday_count(y.index[0].date(), pd.Timestamp(DEV_END).date()), 2),
                      "unchanged": round(float((y["chg"] == 0).mean()), 3), "largest jump": round(float((x["chg"] / sd).abs().max()), 1),
                      "round trip %": round(100 * 2 * (data.half_spread(c) + c.fee / c.mult) / usual, 1), "US same day": same[0], "one before": same[1], "two before": same[2]}
    return pd.DataFrame(out).T


def main(argv: list[str]) -> int:
    if argv[:1] == ["build"]:
        for which in argv[1:] or SETS:
            p = build(which)
            save_panel(p, stem(which))
            print(f"{stem(which)}: {len(p['sym'])} markets, {len(p['dates'])} days, {p['dates'][0].date()} to {p['dates'][-1].date()}")
            print(ended(p, DEV_END) or "every market has prices up to the end")
    elif argv[:1] == ["audit"]:
        print(audit().to_string())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
