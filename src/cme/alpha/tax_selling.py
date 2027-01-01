"""
tax_selling.py -- do private owners sell their losers at the end of the tax year, wherever and whenever that is?

    python -m src.cme.alpha.tax_selling fetch           # Yahoo's daily rows up to 2018-12-31, kept on disk (for the locked test: alpha_book fetch main)
    python -m src.cme.alpha.tax_selling audit     # which papers are there, and every jump above 25% (no strategy)
    python -m src.cme.alpha.tax_selling           # the list -> results/cme/alpha/tax_selling.csv, and the verdict
    python -m src.cme.alpha.tax_selling months    # placebo: the same rule at the end of each of the twelve months
    python -m src.cme.alpha.tax_selling attack    # double cost, one more day, junk future, shorter data, without the best year, without a hedge

THE QUESTION. American closed-end bond funds rise from mid-December to the end of January (alpha/funds.py). If tax selling is the cause, papers
of private owners must do the same where the tax year ends at another time: 30 June in Australia, 5 April in Britain.

THE RULE, one for all, copied from the American one and written with the lists below BEFORE any price of these papers was loaded:
  decide at the first close from 16 days before the end of the tax year on, buy at the next close, sell at the first close later than 29 days after the end.
  _all     every paper of the group in equal parts;   _losers  the third whose price fell most in 240 sessions.
  A paper takes part if it has 250 closes, traded on at least 5 of the last 10 sessions and turned over 20,000 a day (local money, median of 120 sessions). A season needs six papers.
  Hedge: index fund of the country short, by the slope of the group on it (5-day moves, 250 sessions, between 0 and 1.5); American preferred papers: IEF.
  Size: 10% volatility a year while the trade runs, by the hedged group's 5-day moves in the year before, at most 3 times the capital.
COSTS a side by a paper's own median turnover a day, known at the decision: above 5 million 0.10%, above 1 million 0.25%, above 200,000 0.50%, less 1%. In Britain 0.50% stamp
  duty on every purchase on top. Hedge 0.05%. Money costs the American bill rate, 2.5% more in Australia, 1% more in Britain (their rates are not in our data: an assumption).
PLACEBO: the same rule with the end of the tax year moved by 1 to 11 months. The true month must stand out. (Neighbouring months share half of the days.)
GROUPS: au_lic, au_trust (property, income, infrastructure), uk_trust, ca_trust, us_pref (preferred shares, exchange-traded bonds), us_reit, us_mlp (partnerships, royalty trusts);
  books: abroad = au_lic, au_trust, uk_trust, ca_trust; everything = all seven; _all only, equal risk.
REPAIRS (decided after `audit`, before the first result): a close that jumps by a factor of about 4, 5, 10 or 100 and stays there is a change of unit or a split on the wrong day (many British
  papers in January 2009 to 2013): that day counts as no change. A dividend above 10% of the price, or one that brings twelve months above 15%, is taken for a wrong unit and
  left out (a true special one is then a loss for us). Papers with more than ten other moves above 25% on days with turnover are out (BAD), and AMH, whose first year is in several units. The
  index funds of Australia and Britain begin at Yahoo in 2008 and 2009; before that the index itself, plus 4% and 3.5% of dividends a year.
Yahoo has lost most papers that ended. That flatters the level; it hardly explains a difference between months.

RESULT (development years, 16 variants). The calendar follows the tax where the test is sharpest: Australian investment companies gain 2.6% before costs around 30 June (t 6.3, 17 seasons), the best of
the twelve months; Canadian trusts, American property trusts and partnerships are best in December. British trusts and Australian property trusts show nothing clear.
After costs only the American partnerships and royalty trusts pass: 4.6% a season net of hedge and costs, 21 of 25 seasons up, t 3.5 beyond the known. Abroad the papers are too thin: double cost turns
Australia and Canada negative. Losers do about as well as the whole group.
AFTER THE REPAIRS of the shared code us_mlp_all is the same: Sharpe 0.79, t 3.5; double cost 0.54, a day later 0.81, without its best season (2013) and without a hedge 0.70. The other groups
were not made again: their files are not on this computer. The peek test reached neither turnover nor the repairs of the prices before; now it does, and finds nothing.
The repairs look up to five closes ahead to tell a stray price from a crash: 7 rows of all papers, without them 0.79 as well.
LIMITS (found when the result was checked again). The list of partnerships was written with today's names: 28 of 36 have a file, the 8 others (MMP, NS, FGP, APU, BPL, TCP, HEP, BPT) are gone from Yahoo
and those that went bankrupt after the fall of oil in 2015 were never on it. The group therefore rises in most months, hedged as well, and part of the 4.6% is that. But December gains 4.8% before costs more than the
average of the nine windows that do not touch it (t 4.6, both halves): the month is real, the level flattered. Hedged, the group lost 27% in the 30 sessions up to 2008-10-10. Papers that turn over
less than 50,000 dollars a day get the same share as the large ones: with equal parts this is a trade for 100,000 dollars, a million must leave out or wait for the smallest trusts.
At double costs the t-value is 2.5.
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import CME_DATA, DEV_END

YEAR = 252
BEFORE, AFTER = 16, 29
AU_LIC = ("AFI ARG AUI BKI CDM CIN DJW DUI MLT WHF MIR AMH WAM WAX CAM CTN CYA KAT OZG PIC PMC TGG ALF AYF WIC OEQ HHV MFF PAI NCC BTI EAI BEL LSX IBC FSI AIQ AGF EGI "
          "GFL PGF WDE WMK RYD ACQ ECP SNC TOP ABW AEG AWQ NGE KBC TEK CVF").split()
AU_TRUST = ("GPT MGR SGP DXS CHC SCG CQR ABP BWP CMW GOZ IOF TGP CIP ARF AOF RFF GDF LEP APA SKI AST DUE SYD ENV HDF TCL MQA CDI CRF IDR INA SCP AVN BLA FET GMG AJA TOF GJT RNY "
            "UPG LLC NSR HPI").split()
UK_TRUST = ("FCIT ATST SMT WTAN CTY MRCH TMPL EDIN MYI JAM JMG JFJ BRWM BRSC BRGE BNKR HSL HRI HFEL LWI LWDB CLDN RCP PNL CGT MNKS SCIN STS SDP SCF TEM TRY TIGT MUT MCT IVI IIT "
            "IPU PLI SHRS SLS DIG EWI BGFD BGS PCT PCGH PAC PHI WWH BIOG IBT NAIT FCS FEV FSV FCSS FJV FAS HOT AAS ASL ANII AUSC ABD FGT GSS JCH JESC JETI JGGI JII JMI JRS JUS LTI "
            "MAJE MIGO MNL MWY MTE MTU NAVF OIT RIII SIGT SOI SDV THRG VIN HINT HNE HVPE PIN PEY EAT SEC BUT BTEM VOF CTPE").split()
CA_TRUST = ("CGI EVT ENS FFN DFN DF DGS LBS LFE FTN BK GDV PDV SBC SBN WFS PIC-A CIC MID-UN INC-UN FAP REI-UN HR-UN CAR-UN AP-UN AX-UN CUF-UN CRR-UN D-UN DIR-UN MRT-UN PLZ-UN BEI-UN "
            "SRU-UN NWH-UN HOT-UN KMP-UN MRG-UN IIP-UN BPF-UN AW-UN PZA KEG-UN SRV-UN EIF CHE-UN EXE SIA").split()
US_PREF = ("BAC-PE BAC-PL BML-PG BML-PH BML-PJ BML-PL GS-PA GS-PC GS-PD MS-PA MET-PA WFC-PL C-PN USB-PH USB-PA KTB KTH KTN GJP GJR GJT GJO GJS GJH PYT IPB JBK DDT ENO EMP CHSCP CHSCO "
           "PFH SLMBP VNO-PL VNO-PM EPR-PC EPR-PE LXP-PC RLJ-PA FRT-PC KIM-PL").split()
US_REIT = ("O NNN FRT REG KIM SPG VNO BXP EQR AVB ESS MAA UDR CPT AIV PSA HST WELL VTR DOC OHI LTC NHI UHT ELME EGP FR PLD HIW CUZ SLG ARE BDN LXP GTY SKT MAC WPC EPR SUI ELS ADC BFS "
           "UBA RPT PEI CBL MPW DHC SVC GOOD OLP NLY MFA RWT DX CMO").split()
US_MLP = ("EPD ET MMP PAA NS SUN SPH FGP APU BPL TCP NRP ARLP AB IEP GEL HEP MPLX WES CQP GLP MMLP CAPL SGU USAC DKL UAN DMLP BPT SBR PBT SJT MTR MARPS CRT NRT").split()
# group: papers, ending of the ticker, hedge, end of the tax year (month, day), stamp duty, bills above the American ones
GROUPS = {"au_lic": (AU_LIC, ".AX", "STW.AX", (6, 30), 0.0, 0.025), "au_trust": (AU_TRUST, ".AX", "STW.AX", (6, 30), 0.0, 0.025), "uk_trust": (UK_TRUST, ".L", "ISF.L", (4, 5), 0.005, 0.01),
          "ca_trust": (CA_TRUST, ".TO", "XIU.TO", (12, 31), 0.0, 0.0), "us_pref": (US_PREF, "", "IEF", (12, 31), 0.0, 0.0), "us_reit": (US_REIT, "", "SPY", (12, 31), 0.0, 0.0),
          "us_mlp": (US_MLP, "", "SPY", (12, 31), 0.0, 0.0)}
ABROAD = ["au_lic", "au_trust", "uk_trust", "ca_trust"]
CANDIDATES: dict[str, str] = {
    "us_mlp_all": "American pipeline partnerships and royalty trusts in equal parts: decide at the first close from 15 December on, buy at the next close, sell after 29 January, SPY short by slope",
}
BEFORE_IT = {"STW.AX": ("^AXJO", 0.04), "ISF.L": ("^FTSE", 0.035)}
INDEX = {name for name, _ in BEFORE_IT.values()}
BAD: set[str] = {"AMH.AX", "CTN.AX", "OEQ.AX", "TOP.AX", "NGE.AX", "TEK.AX", "ENV.AX", "BDN", "DX"}            # papers left out after `audit`


# ------------------------------------------------------------------------------------------------ data
def _file(ticker: str, end: str):
    return CME_DATA / f"tax_raw_{end}" / f"{ticker.replace('.', '_')}.json"


def _best(ticker: str, end: str):
    """The file that goes furthest, among those that reach `end`; daily() cuts it. So the run up to 2018 and the run up to a later day read the same numbers: two
    downloads of the same days differ in their last digits after every split, and the locked test would take that for a look ahead."""
    there = [f for f in sorted(CME_DATA.glob("tax_raw_*")) if f.name >= f"tax_raw_{end}" and (f / _file(ticker, end).name).is_file()]
    return (there[-1] if there else _file(ticker, end).parent) / _file(ticker, end).name


def fetch(ticker: str, end: str = DEV_END) -> bool:
    """The request itself ends at `end`: no later price is ever on this disk."""
    from src.cme.yahoo import CHART, _get
    lab.guard(end)
    f = _file(ticker, end)
    if f.is_file():
        return True
    stop = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    try:
        text = _get(CHART.format(quote(ticker), 0, stop).replace("events=history", "events=div%2Csplit"))
    except Exception:                                               # noqa: BLE001  (a ticker that Yahoo does not know)
        return False
    if b'"timestamp"' not in text:
        return False
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(text)
    return True


def missing(end: str) -> list[str]:
    """Papers with a file up to DEV_END but none up to `end`: alpha_book asks before its only test."""
    there = _file("X", DEV_END).parent
    return sorted(f.stem for f in there.glob("*") if f.is_file() and not (_file("X", end).parent / f.name).is_file())


def fetch_all(end: str = DEV_END) -> tuple[int, int]:
    want = sorted({t + g[1] for g in GROUPS.values() for t in g[0]} | {g[2] for g in GROUPS.values()} | INDEX)
    with ThreadPoolExecutor(3) as ex:
        return sum(ex.map(lambda t: fetch(t, end), want)), len(want)


def fetch_until(end: str) -> None:
    fetch_all(end)


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Without days whose close is off by more than a quarter and back within five closes (a wrong unit or a stray price)."""
    p = d["close"]
    before, after = p.shift().rolling(5, min_periods=1).median(), p.shift(-5).rolling(5, min_periods=1).median()
    wrong = ((p / before - 1).abs() > 0.25) & ((p / after - 1).abs() > 0.2) & ((after / before - 1).abs() < 0.1)
    return d[~wrong]


def rebase(d: pd.DataFrame) -> pd.DataFrame:
    """Closes without changes of unit, in the unit of the last day; without dividends that cannot be true."""
    f = d["close"] / d["close"].shift()
    unit = np.any([np.abs(np.log(f) - np.log(k)) < 0.14 for n in (4, 5, 10, 100) for k in (n, 1 / n)], axis=0)
    step = pd.Series(np.where(unit, f, 1.0), d.index)
    y = (d["dividend"] / d["close"]).where(lambda x: x <= 0.10, 0.0)
    y = y.where(y.rolling("365D").sum() <= 0.15, 0.0)
    close = d["close"] / step.cumprod() * step.prod()
    return d.assign(close=close, dividend=y * close)


def daily(ticker: str, end: str = DEV_END) -> pd.DataFrame:
    r = json.loads(_best(ticker, end).read_bytes())["chart"]["result"][0]
    tz, q = r["meta"]["exchangeTimezoneName"], r["indicators"]["quote"][0]
    day = lambda s: pd.DatetimeIndex(pd.to_datetime(s, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize())      # noqa: E731
    d = pd.DataFrame({k: np.array(q[k], float) for k in ("close", "volume")}, index=day(r["timestamp"]))
    d = lab._spoil(d, 0.1, ticker)                                  # in a test for peeking the repairs below read the junk as well, and so does the choice by turnover
    x = pd.Series({day([e["date"]])[0]: e["amount"] for e in r.get("events", {}).get("dividends", {}).values()}, dtype=float)
    d = d[~d.index.duplicated(keep="last")]
    d["dividend"] = x.reindex(d.index).fillna(0.0)
    d = d.loc[:end]                                                 # before clean(), which judges a day by those around it
    d = clean(d[d["close"] > 0])
    d["money"] = d["close"] * d["volume"].fillna(0) / (100 if ticker.endswith(".L") and r["meta"].get("currency") == "GBp" else 1)
    if ticker not in INDEX:
        d = rebase(d)
    return d


def hedge_fund(ticker: str, end: str = DEV_END) -> pd.DataFrame:
    """close and total return index of the hedge; before the fund's first day those of the index with its usual dividends. American funds from the files of the lab."""
    d = lab.yahoo(ticker, end) if ticker in ("SPY", "IEF") else daily(ticker, end)
    ret = (d["close"] + d["dividend"]) / d["close"].shift() - 1
    if ticker in BEFORE_IT:
        name, y = BEFORE_IT[ticker]
        x = daily(name, end)["close"].pct_change() + y / YEAR
        ret = pd.concat([x[x.index <= d.index[0]], ret.iloc[1:]])
    index = (1 + ret.fillna(0.0)).cumprod()
    return pd.DataFrame({"close": index, "dividend": 0.0, "money": 1.0})


def load(group: str, end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """close, total (the day's return with dividends) and money (turnover), days x papers; the last column of close and total is the hedge."""
    lab.guard(end)
    names, tail, hedge, *_ = GROUPS[group]
    # The list of papers was fixed by the download up to 2018: one that Yahoo only knew the second time does not join.
    q = {t + tail: daily(t + tail, end) for t in names if t + tail not in BAD and _best(t + tail, end).is_file() and (end <= DEV_END or _file(t + tail, DEV_END).is_file())}
    h = hedge_fund(hedge, end)
    days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in q.values()))))
    n = pd.DataFrame({t: d["close"] for t, d in q.items()}).reindex(days).notna().sum(axis=1)
    days = days[(n >= 0.4 * n.rolling(20, min_periods=1).max()).to_numpy()]                      # no days on which hardly anything is quoted
    q["hedge"] = h
    out = {"close": {}, "total": {}, "money": {}}
    for t, d in q.items():
        index = ((d["close"] + d["dividend"]) / d["close"].shift()).fillna(1.0).cumprod()
        out["close"][t], out["money"][t] = d["close"].reindex(days), d["money"].reindex(days)
        out["total"][t] = index.reindex(index.index.union(days)).ffill().reindex(days).pct_change()
    return {k: pd.DataFrame(v, index=days) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ the rule
def side(money: pd.Series) -> pd.Series:
    """Cost of a side by the turnover of a day."""
    return pd.Series(np.select([money > 5e6, money > 1e6, money > 2e5], [0.0010, 0.0025, 0.0050], 0.0100), money.index)


def seasons(p: dict[str, pd.DataFrame], bill: pd.Series, who: str = "all", tax: tuple = (12, 31), shift: int = 0, stamp: float = 0.0, hedged: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """Daily net return above bills, and one line per season. shift: the end of the tax year moved by so many months."""
    close, total, money = p["close"], p["total"], p["money"].drop(columns="hedge")
    days, k, late = close.index, lab._stress["cost"], 1 + lab._stress["delay"]
    papers, out, rows = money.columns, pd.Series(0.0, close.index), []
    count = close[papers].notna().cumsum()
    traded = (money > 0).rolling(10).sum()
    usual = money.fillna(0).rolling(120, min_periods=60).median()
    picks = {}
    for year in range(days[0].year, days[-1].year + 1):
        base = pd.Timestamp(year, *tax) + pd.DateOffset(months=shift)
        if tax[1] >= 30:
            base += pd.offsets.MonthEnd(0)
        a, z = days.searchsorted(base - pd.Timedelta(days=BEFORE)), days.searchsorted(base + pd.Timedelta(days=AFTER), side="right")
        if a < 250 or a + late >= len(days):
            continue
        ok = papers[(count.iloc[a] >= 250) & (traded.iloc[a] >= 5) & (usual.iloc[a] > 2e4) & close[papers].iloc[a].notna()]
        if who == "losers":
            fall = close[ok].iloc[a] / close[ok].ffill().iloc[a - 240] - 1
            ok = fall.nsmallest(max(len(ok) // 3, 1)).index if len(ok) >= 6 else ok[:0]
        elif len(ok) < 6:
            ok = ok[:0]
        if not len(ok):
            continue
        past = total.iloc[a - 249:a + 1]
        g, h = past[ok].mean(axis=1).rolling(5).sum(), past["hedge"].rolling(5).sum()
        both = g.notna() & h.notna()
        beta = float(np.clip(np.cov(g[both], h[both])[0, 1] / h[both].var(), 0, 1.5)) if hedged and both.sum() >= 120 else 0.0
        if hedged and beta == 0.0 and both.sum() < 120:
            continue                                                         # no hedge fund yet: no season
        size = min(0.10 / ((g - beta * h.fillna(0)).std() / 5**0.5 * YEAR**0.5), 3.0 / (1 + beta))
        picks[days[a]] = pd.Series(size / len(ok), ok)
        i, j = a + late, min(z + lab._stress["delay"], len(days) - 1)
        run = total.iloc[i + 1:j + 1]
        value = (1 + run[ok].fillna(0)).cumprod().mean(axis=1)
        gain = value.diff().fillna(value - 1) - beta * run["hedge"].fillna(0) - (1 - beta) * bill.reindex(days, method="ffill").iloc[i:j].to_numpy()
        c = side(usual[ok].iloc[a]).mean()
        pay = k * np.array([c + stamp + 0.0005 * beta, c + 0.0005 * beta])
        out.iloc[i] -= size * pay[0]
        out.iloc[i + 1:j + 1] += size * gain.to_numpy()
        done = z + lab._stress["delay"] < len(days)
        out.iloc[j] -= size * pay[1] * done
        rows.append({"season": days[a].date(), "papers": len(ok), "beta": beta, "size": size, "gross": gain.sum(), "cost": pay.sum(), "net": gain.sum() - pay.sum(), "done": done})
    lab._note(pd.DataFrame(picks).T.reindex(columns=papers).fillna(0.0))
    return out, pd.DataFrame(rows)


def bills(end: str, more: float) -> pd.Series:
    """The bill rate of a session."""
    return (lab.yahoo("^IRX", end)["close"] / 100 + more) / YEAR


def ready(end: str) -> list[str]:
    """The groups whose files are on this computer. Nothing is fetched in the middle of a test; a group without a single paper is left out with a warning."""
    there = [g for g, (names, tail, *_) in GROUPS.items() if any(_file(t + tail, end).is_file() for t in names)]
    if lost := [g for g in GROUPS if g not in there]:
        warnings.warn(f"no files up to {end} for {', '.join(lost)}: these variants and the mixes that need them are missing (python -m src.cme.alpha.tax_selling fetch)", stacklevel=2)
    return there


def one(group: str, who: str = "all", end: str = DEV_END, p: dict | None = None, **how) -> tuple[pd.Series, pd.DataFrame]:
    _, _, _, tax, stamp, more = GROUPS[group]
    return seasons(p or load(group, end), bills(end, more), who, tax, stamp=stamp, **how)


def run(end: str = DEV_END, hedged: bool = True) -> pd.DataFrame:
    lab.guard(end)
    out, there = {}, ready(end)
    for g in there:
        p = load(g, end)
        for who in ("all", "losers"):
            out[f"{g}_{who}"] = one(g, who, end, p, hedged=hedged)[0]
    d = pd.DataFrame(out).fillna(0.0)
    for name, parts in (("abroad", ABROAD), ("everything", list(GROUPS))):
        if set(parts) <= set(there):
            d[name] = d[[f"{g}_all" for g in parts]].mean(axis=1)
    return d


# ------------------------------------------------------------------------------------------------ tables
def t_value(x: pd.Series) -> float:
    return float(x.mean() / x.std() * len(x) ** 0.5) if len(x) > 2 else np.nan


def summary(end: str = DEV_END, **how) -> pd.DataFrame:
    rows = {}
    for g in ready(end):
        p = load(g, end)
        for who in ("all", "losers"):
            s = one(g, who, end, p, **how)[1]
            s = s[s["done"]] if len(s) else s
            if len(s):
                h = len(s) // 2
                rows[f"{g}_{who}"] = {"from": s["season"].iloc[0], "seasons": len(s), "papers": s["papers"].median(), "beta": s["beta"].mean(), "gross%": 100 * s["gross"].mean(), "cost%": 100 * s["cost"].mean(),
                                      "net%": 100 * s["net"].mean(), "t_gross": t_value(s["gross"]), "t_net": t_value(s["net"]), "up": (s["net"] > 0).sum(), "half1%": 100 * s["net"][:h].mean(), "half2%": 100 * s["net"][h:].mean()}
    return pd.DataFrame(rows).T


def months(end: str = DEV_END) -> pd.DataFrame:
    """Average gross gain of a season in per cent (costs are the same in all months), its t-value, and the rank of the true month among the twelve."""
    rows = {}
    for g in ready(end):
        p = load(g, end)
        for who in ("all", "losers"):
            x = {}
            for k in range(12):
                s = one(g, who, end, p, shift=k)[1]
                x[k] = s.loc[s["done"], "gross"] if len(s) else pd.Series(dtype=float)
            mean = pd.Series({k: 100 * v.mean() for k, v in x.items()})
            far = mean.drop([0, 1, 11])
            rows[f"{g}_{who}"] = {**{f"+{k}": v for k, v in mean.items()}, "t": t_value(x[0]), "rank": int(mean.rank(ascending=False)[0]), "others": far.mean(), "above": mean[0] - far.mean()}
    return pd.DataFrame(rows).T


def audit(end: str = DEV_END) -> None:
    for g, (names, tail, hedge, *_) in GROUPS.items():
        there = [t for t in names if _file(t + tail, end).is_file()]
        q = {t: daily(t + tail, end) for t in there}
        first = pd.Series({t: d.index[0].year for t, d in q.items()})
        print(f"\n{g}: {len(there)} of {len(names)} papers, hedge {hedge} from {daily(hedge, end).index[0].date()}; first year: {first.value_counts().sort_index().to_dict()}")
        print("  missing:", *[t for t in names if t not in there])
        for t, d in q.items():
            wild = int(((d["close"].pct_change().abs() > 0.25) & (d["money"] > 0)).sum())
            if wild > 10:
                print(f"  {t}{tail}: {wild} moves above 25% on days with turnover")
            r = d["close"].pct_change()
            for when in r.index[r.abs() > 0.25]:
                i = d.index.get_loc(when)
                print(f"  {t} {when.date()} {r[when]:+.0%}  closes {[round(float(v), 3) for v in d['close'].iloc[max(i - 2, 0):i + 3]]} money {d['money'].iloc[i]:,.0f}")
            for when in d.index[d["dividend"] > 0.10 * d["close"]]:
                print(f"  {t} {when.date()} dividend {d['dividend'][when]:.3f} on a price of {d['close'][when]:.3f}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["fetch"] and len(argv) <= 2:
        end = argv[1] if len(argv) == 2 else DEV_END
        print("{} of {} answered".format(*fetch_all(end)))
        return 0
    if argv == ["audit"]:
        audit()
        return 0
    if argv == ["months"]:
        print(months().round(2).to_string())
        return 0
    if argv == ["attack"]:
        attack()
        return 0
    if argv:
        print(__doc__)
        return 2
    print(summary().to_string(float_format=lambda v: f"{v:.2f}"))
    lab.finish("tax_selling", run(), CANDIDATES)
    return 0


def attack(end: str = DEV_END) -> None:
    sh = lambda x: x[x.ne(0).cumsum() > 0].mean() / x[x.ne(0).cumsum() > 0].std() * YEAR**0.5              # noqa: E731
    r = run(end)
    d = pd.DataFrame({"net": r.apply(sh)})
    with lab.stressed(cost=2):
        d["double_cost"] = run(end).apply(sh)
    with lab.stressed(delay=1):
        d["day_later"] = run(end).apply(sh)
    year = pd.Series(r.index.year + (r.index.month == 12), r.index)
    d["no_best_season"] = r.apply(lambda x: sh(x[year != x.groupby(year).sum().idxmax()]))
    d["no_hedge"] = run(end, hedged=False).apply(sh)
    print(d.round(2).to_string())
    print("junk future:", lab.peek(run, cuts=("2010-06-16", "2012-03-27", "2014-12-19", "2016-01-10"), end=end))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
