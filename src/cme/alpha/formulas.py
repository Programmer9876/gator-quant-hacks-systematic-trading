"""
formulas.py -- a machine that writes its own trading formulas, judged as a whole procedure in years its search had not seen.

    python -m src.cme.alpha.formulas                      # the table of run() and the verdict
    python -m src.cme.alpha.formulas luck [1-12]          # the same procedure on markets whose daily moves got random signs
    python -m src.cme.alpha.formulas seeds [1-6]          # other random numbers in the search

The search is C++ (cpp/cme_engine/src/ai_genes.cpp; its design was written there and committed before the first result). Every column here is
the profit of a PROCEDURE: at every year end it searches the past and trades the next year with what it found. No column is a formula picked by us.

First design: random, evolved, fresh, strict, crowd, each alone and in equal parts with the classic mix (mix_and_...).
Second design, made after the first results: rest and broad.

DATA. On the panel cross_dev (43 futures, VX, gauges) if it is there, trading from 1990. Otherwise on the substitute yahoo_dev (32 futures and
six gauges from Yahoo closes since 2000, estimated roll yields; yahoo_panel.py), trading from 2005. The source is printed and never mixed.

VERDICT on the substitute panel, 2005 to 2018: no candidate. The search is not fooling itself, on scrambled markets it only loses its costs. But what it
finds is mostly known: be long, more so what is calm or pays to be held. No version alone reaches t = 2.5 beyond the known sources, the second half is
weaker than the first, and the two versions made to find something new (fresh, rest) lose money. The high t-values of mix_and_... belong to the mix.

VERDICT on the contract-level panel, 1990 to 2018 (run later, same seven versions, nothing changed): every version earns, but again nothing that the classic
mix does not hold already, and the two main lines of the design do not both pass. Sharpe ratio, halves, t beyond the seven known sources, double cost, a day later,
correlation with the classic mix (combo_all: Sharpe 1.29, t 4.3), t when that mix counts as known too:
  formulas_evolved  1.06   1.34  0.80   t 2.3   0.88  1.07   0.72   t 0.7      the main line for trading alone: below 2.5 (3.4 with other random numbers)
  formulas_fresh    1.09   1.15  1.04   t 2.8   0.90  1.09   0.64   t 1.4      the main line for adding to the mix
  formulas_rest     1.09   1.30  0.87   t 3.1   0.89  1.08   0.68   t 1.6
  formulas_broad    1.13   1.12  1.15   t 3.0   0.87  1.10   0.68   t 1.7
  formulas_random   1.20   1.44  0.96   t 3.1   1.03  1.20   0.81   t 1.2      formulas_strict is the same to the last digit: its bar never binds
  formulas_crowd    1.06   1.26  0.85   t 2.1   0.90  1.06   0.74   t 0.5
  mix_and_...       1.27 to 1.37, t 3.7 to 4.6, correlation 0.92 to 0.98
On three scrambled markets the single versions had Sharpe ratios of -0.41 to 0.13, the mixtures less: the profit is no fault of the search.
Five single versions and all mixtures pass the numbers of the book (t of at least 2.5, both halves, double cost, a day later). They are NOT put into CANDIDATES:
what they add to the classic mix has a t of at most 1.7, and the locked years of that mix have been opened already. CANDIDATES stays empty.
Look-ahead test, forecasts of every version included, at the ends 2008-10-03 and 2018-02-02: nothing found; shorter data change nothing.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src.cme import alpha_lab as lab, yahoo_panel
from src.cme.data import CME_DATA, DEV_END, load_panel, save_panel

VOTES = ["random", "evolved", "fresh", "strict", "crowd", "rest", "broad"]
CANDIDATES: dict[str, str] = {}


def source(end: str = DEV_END) -> tuple[Path, str, str]:
    """Panel, first trading day, name of the source. The substitute is built when nothing else is there."""
    lab.guard(end)
    from src.cme.cross_data import stem
    if Path(f"{stem(end)}.bin").is_file():
        return stem(end), "19900101", "contract-level panel"
    s = yahoo_panel.stem(end)
    if not Path(f"{s}.bin").is_file():
        save_panel(yahoo_panel.build(end), s)
    return s, "20050101", "SUBSTITUTE panel from Yahoo closes"


@contextmanager
def _spoiled(stem: Path):
    """In a peek test the engine must read the junk as well: it gets a copy of the panel, spoiled by the lab."""
    if lab._junk_after is None:
        yield stem
        return
    p = load_panel(stem)
    for k in ("price", "chg", "carry"):
        p[k] = lab._spoil(pd.DataFrame(p[k], index=p["dates"]), name=k, signs=k != "price").to_numpy()
    for k, share in (("ok", 0.8), ("roll", 0.05)):
        p[k] = lab._spoil_flags(pd.DataFrame(p[k], index=p["dates"]), share, k).to_numpy()
    p["ok"] = lab.quoted(pd.DataFrame(p["ok"]), pd.DataFrame(p["price"])).to_numpy()
    with tempfile.TemporaryDirectory() as tmp:
        save_panel(p, Path(tmp) / "p")
        yield Path(tmp) / "p"


def trade(stem: Path, first: str, out: str | None = None, **settings) -> pd.DataFrame:
    """Daily net returns of the procedures and of two traders that learn nothing, under the rules of the league. settings: those of the
    engine command `genes` (votes, seed, pool, keep, node_price, cost, lag ...)."""
    from src.cme import engine
    with _spoiled(stem) as s, tempfile.TemporaryDirectory() as tmp:
        engine.run("genes", panel=s, **{"from": first}, out=out or f"{tmp}/g", **lab._harder(settings))
        if lab._decided is not None:                                            # a peek test compares the forecasts too
            for v in str(settings.get("votes", ",".join(VOTES))).split(","):
                lab._note(pd.DataFrame(engine.read_table(f"{out or f'{tmp}/g'}_formulas_{v}.forecast"), load_panel(s)["dates"], load_panel(s)["sym"]))
        return engine.read_series(f"{out or f'{tmp}/g'}_net.csv")


def run(end: str = DEV_END) -> pd.DataFrame:
    stem, first, _ = source(end)
    d = trade(stem, first, votes=",".join(VOTES))
    return d.drop(columns=["human_mix", "human_trend"])


def known(end: str = DEV_END) -> pd.DataFrame:
    """The lab's seven known sources of profit, measured on the panel that is used here."""
    stem, _, _ = source(end)
    old = lab._stem, lab.FOLDER
    with tempfile.TemporaryDirectory() as tmp:
        lab._stem, lab.FOLDER = (lambda _: stem), Path(tmp)
        try:
            return lab.known(end)
        finally:
            lab._stem, lab.FOLDER = old


def _numbers(arg: str) -> list[int]:
    a, _, b = arg.partition("-")
    return list(range(int(a), int(b or a) + 1))


def many(kind: str, which: list[int]) -> pd.DataFrame:
    """Yearly net Sharpe ratio of every version, one row per scrambled market or per seed."""
    from src.cme.synthetic import coin_flip
    stem, first, _ = source()
    rows = {}
    for k in which:
        with tempfile.TemporaryDirectory() as tmp:
            s = stem
            if kind == "luck":
                s = Path(tmp) / "coin"
                save_panel(coin_flip(load_panel(stem), k), s)
            d = trade(s, first, votes=",".join(VOTES), seed=1 if kind == "luck" else k)
        rows[k] = d.mean() / d.std() * lab.YEAR**0.5
        print(kind, k, rows[k].round(2).to_dict(), flush=True)
    return pd.DataFrame(rows).T


def main(argv: list[str]) -> int:
    print(source()[2])
    if argv[:1] in (["luck"], ["seeds"]):
        d = many(argv[0], _numbers(argv[1] if len(argv) > 1 else "1-6"))
        print(d.describe().loc[["mean", "std", "min", "max"]].round(2).T.to_string())
        return 0
    r = run()
    lab.FOLDER.mkdir(parents=True, exist_ok=True)
    r.to_csv(lab.FOLDER / "formulas.csv")
    print(lab.judge(r, base=known()).round(2).to_string())
    for k, text in CANDIDATES.items():
        print(f"candidate {k}: {text}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e}")
