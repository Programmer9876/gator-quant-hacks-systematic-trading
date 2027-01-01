"""
funds.py -- exchange-traded and closed-end funds on daily prices: night and day, forced trades, neighbours, discounts, months.

    python -m src.cme.alpha.funds fetch       # Yahoo's daily rows, one fund after the other (about six minutes, kept on disk)
    python -m src.cme.alpha.funds audit       # what is wrong with the prices, and which funds are missing (no strategy)
    python -m src.cme.alpha.funds             # the list below on the development years -> results/cme/alpha/funds.csv
    python -m src.cme.alpha.funds attack      # double cost, one more day, peek, shorter, without the best year and the best fund

WHICH FUNDS (rule written before the first download). Not "the largest today", but whole families as they were launched: all nine sector funds of
December 1998, all seventeen country funds of March 1996 and the four that joined by 2003, the broad and style funds of iShares by 2001, the first
bond funds, the first commodity funds, the first set of leveraged funds of 2006/07 and the 3x funds of 2008-10. A fund that has disappeared is
missing at Yahoo; `audit` names those that do not answer. Closed-end funds: names that were listed by 2003, and there many have merged since.

MONEY. night = weight held from a close to the next open, day = from the open to the close. A decision is made after the close of a day; it is traded at
the next open (day trades only) or at the next close. A side costs one cent a share or 0.02%, whichever is more, at the close; twice that at the open;
closed-end funds one cent or 0.10%. Shorts pay 1% a year above bills, leveraged, inverse and closed-end funds 4%. Size: 10% volatility a year
by what was known at the decision, looked at every 21 days, at most five times the capital on both sides together.

RESULT (development years, 61 variants on two lists; the texts FIRST and SECOND below were written before their results). One idea is left:
the turn of the year in closed-end bond funds. Private owners sell their losers in December for the tax; there is no way to the assets, so the price falls
below them, and comes back in January. Municipal funds (first list): Sharpe 1.1, t 3.1, 22 of 25 seasons up. The same rule, unchanged, on taxable bond
funds (second list, untouched until then): Sharpe 1.2, t about 3.9. What weakens it:
  - six weeks a year; January 2009 alone is a quarter to a third of the profit (without it t is higher, because that season is also most of the risk);
  - since 2008 there are funds that hold the bonds themselves. They also rise at the turn of the year, and explain a third to a half of the gain: municipal
    funds against MUB earn 1.8% a season from 2008 to 2018 without 2009, t 1.9 (against Treasuries 2.8%; an older version of this text had 1.3%,
    t 1.6, worked out in another way). The yardsticks of the lab hold neither municipal bonds nor credit, so its t-value is too kind;
  - losing funds are not much better than all funds: it is the month more than the loss;
  - 10% volatility over the year means two to three times the capital and nearly 30% while it runs; the funds trade less than a million dollars a day each;
  - 30 of 69 municipal and 17 of 60 taxable funds are missing at Yahoo. Most were probably merged into others (not checked); other months show no such
    gain with the same surviving funds, so this can flatter the level, hardly the month.
Funds with good nights go on having good nights, and the same by day (Sharpe 1.6 before costs), but two trades a day cost several times that. So with
reversal among countries from day to day; overreaction in Asia is not there even before costs. Forced trades of
leveraged funds paid until 2012 and lost afterwards. Short leveraged funds do not earn 4% borrowing. Rotation, volume and months: nothing.
AFTER THE REPAIRS of the shared code and data: muni_january 1.09 (t 3.1), taxable_january 1.24 (t 3.9), double cost 1.03 and 1.18, a day later 1.15 and 1.25, as before. In the book
january_all of discounts.py stands for this trade, so nothing is named here.
DATA: Yahoo put the reverse split of DHY (2026) into its prices but not into its dividends, which are ten times too high: the fund is left out.
REPEATED on the repaired code and data: no number moved by more than 0.05 (municipal 1.09, halves 1.28 and 1.05, t 3.1, double cost 1.03, a day later 1.15;
taxable 1.25, halves 1.14 and 1.35, t 3.9, 1.19, 1.26). The look-ahead test now sees the positions of this module's own back-test (before, only its
profits): nothing found with the last day known on 2000-12-15, 2008-10-03, 2008-12-15, 2011-08-03, 2015-08-20, 2018-02-02; shorter data change nothing.
CANDIDATES is empty: both rules pass the numbers of the book, but january_all of discounts.py is the same trade on all funds and stands in the book for both.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

YEAR = lab.YEAR
US = "SPY QQQ DIA MDY IWM".split()
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
COUNTRIES = "EWA EWO EWK EWC EWQ EWG EWH EWI EWJ EWM EWW EWN EWS EWP EWD EWL EWU EWY EWT EWZ EZA".split()
ASIA = "EWA EWH EWJ EWM EWS EWY EWT".split()                   # home market closed while New York trades
STYLES = "IWD IWF IWN IWO IWS IWP".split()
BONDS = "SHY IEF TLT LQD TIP AGG HYG JNK EMB MUB PFF BKLN".split()
RAW = "GLD SLV USO UNG DBC DBA DBB DBE DBP".split()
# underlying: (bull, bear)
LEVER2 = {"SPY": ("SSO", "SDS"), "QQQ": ("QLD", "QID"), "DIA": ("DDM", "DXD"), "MDY": ("MVV", "MZZ"), "IWM": ("UWM", "TWM"), "XLF": ("UYG", "SKF"),
          "XLE": ("DIG", "DUG"), "IYR": ("URE", "SRS"), "XLB": ("UYM", "SMN"), "XLK": ("ROM", "REW"), "TLT": ("UBT", "TBT"), "EEM": ("EET", "EEV")}
LEVER3 = {"SPY": ("UPRO", "SPXU"), "QQQ": ("TQQQ", "SQQQ"), "IWM": ("TNA", "TZA"), "XLF": ("FAS", "FAZ"), "XLK": ("TECL", "TECS"), "TLT": ("TMF", "TMV")}
MUNI = ("NUV NEA NAD NVG NZF NAC NAN NXJ NQP NMZ NIM NXP NXC NXN VKQ VMO VGM VCV VTN VPV IIM VKI OIA IQI MYD MYI MUC MUJ MQT MQY MVF MUA MUE MHD MHN MIY MPA MYN MFL "
        "MVT BFK BLE BTA BFZ BBK BKN EIM EVN ENX EVM PMF PML PMX PCQ PNF MMU MHF SBI DMF DSM LEO KTF KSM MFM CXE CMU MHI MAV MNP").split()
CLOSED_COUNTRY = {"MXF": "EWW", "MXE": "EWW", "TWN": "EWT", "KF": "EWY", "KEF": "EWY", "JEQ": "EWJ", "JOF": "EWJ", "SWZ": "EWL", "GF": "EWG", "SGF": "EWS", "MAY": "EWM", "MF": "EWM",
                  "BZF": "EWZ", "IAF": "EWA", "APB": "EWH", "GCH": "EWH", "CHN": "EWH", "TDF": "EWH", "EEA": "EFA", "SNF": "EWP", "NGF": "EWG"}
CLOSED_STOCK = "GAM ADX TY USA ASG ZF GAB CET SOR RVT BIF SPE DNP".split()
# Second list: bond funds that pay taxable interest, and preferred-stock and convertible funds, listed by 2003.
TAXABLE = ("PMM PIM PPT MIN MMT MCR MGF CIF JHS JHI CIK KHI KMM KST ACG AWF FAX GIM TEI VBF VLT VVR BKT BHK BNA PCF PCM PCN PHK PTY RCS NCV NCZ HPI HPF PDT PGD DSU HYT FRA "
           "FRB EVF EVV MSD EHI HIX HIO PAI SBW ESD CHI CHY JPC DUC TSI HTR INSI PFD PFO WEA").split()
CLOSED = set(TAXABLE) | set(MUNI) | set(CLOSED_COUNTRY) | set(CLOSED_STOCK)
LEVERED = {f for d in (LEVER2, LEVER3) for pair in d.values() for f in pair}
OTHER = ["EFA", "EEM", "IYR", "VIXY", "VIXM", "PBP"]
ALL = [*US, *SECTORS, *COUNTRIES, *STYLES, *BONDS, *RAW, *OTHER, *sorted(LEVERED), *MUNI, *CLOSED_COUNTRY, *CLOSED_STOCK, *TAXABLE]
# muni_january and taxable_january pass the rules of the book, but january_all of discounts.py takes their place: the same dates and hedge, both groups in one line and
# nothing to choose (the losers were no better than all funds). One trade, one line in the book.
CANDIDATES: dict[str, str] = {}


# ------------------------------------------------------------------------------------------------ data
def fetch(pause: float = 1.5) -> dict[str, str]:
    """Downloads what is not on disk yet -> {fund: why it is missing}."""
    from src.cme.option_data import daily, raw_folder
    lost = {}
    for t in ["^IRX", *dict.fromkeys(ALL)]:
        if not (raw_folder() / (t.replace("^", "_") + ".json")).is_file():
            try:
                daily(t)
            except (ValueError, KeyError, TypeError) as e:
                lost[t] = str(e)
            time.sleep(pause)
    return lost


def fund(ticker: str, end: str = DEV_END) -> pd.DataFrame:
    """The table of lab.yahoo() with the volume."""
    from src.cme.option_data import raw_folder
    f = raw_folder() / f"{ticker}.json"
    if not f.is_file():                             # never asks Yahoo in the middle of a test
        raise FileNotFoundError(f"{ticker}: not on disk (python -m src.cme.alpha.funds fetch)")
    d = lab.yahoo(ticker, end)
    r = json.loads(f.read_bytes())["chart"]["result"][0]
    day = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(r["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()
    v = pd.Series(np.array(r["indicators"]["quote"][0]["volume"], float), day)
    v = v[~v.index.duplicated(keep="last")].reindex(d.index).to_frame("volume")
    return d.assign(volume=lab._spoil(v)["volume"])


def audit(end: str = DEV_END) -> pd.DataFrame:
    """One line per fund: first day, share of days whose open equals the close before or lies outside high and low, days without volume, jumps that
    are taken back the next day."""
    rows = {}
    for t in dict.fromkeys(ALL):
        try:
            d = fund(t, end)
        except (ValueError, FileNotFoundError):
            continue
        if len(d) < 250:
            rows[t] = {"from": d.index[0].date() if len(d) else None, "days": len(d)}
            continue
        c, r = d["close"], np.log((d["close"] + d["dividend"]) / d["close"].shift())
        wide = 8 * r.rolling(63, min_periods=20).std().shift()
        back = (r.abs() > wide) & (r.shift(-1).abs() > 0.6 * r.abs()) & (np.sign(r) != np.sign(r.shift(-1)))
        rows[t] = {"from": d.index[0].date(), "days": len(d), "open_is_old": (d["open"] == c.shift()).mean(), "open_bad": (d["open"].isna() | (d["open"] > d["high"] * 1.0001) | (d["open"] < d["low"] * 0.9999)).mean(),
                   "no_volume": (d["volume"].fillna(0) == 0).mean(), "still": (r == 0).mean(), "yield": (d["dividend"] / c).groupby(d.index.year).sum().median(), "jump_back": int(back.sum()), "largest": r.abs().max(), "price": (c * d["quoted"]).median()}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------ the back-test
def tables(names: list[str], end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """Days x funds: close (last known), seen (a price that day), night and day returns, total return, dollar volume, cost of a side at the close, bill."""
    d = {}
    for t in names:
        try:
            d[t] = fund(t, end)
        except (ValueError, FileNotFoundError):
            continue
        if d[t].empty:
            del d[t]
    days = pd.DatetimeIndex(sorted(set().union(*(x.index for x in d.values()))))
    get = lambda k: pd.DataFrame({t: x[k] for t, x in d.items()}).reindex(days)                                                                 # noqa: E731
    close, open_, div = get("close"), get("open"), get("dividend").fillna(0.0)
    open_ = open_.where((open_ >= get("low") * 0.9999) & (open_ <= get("high") * 1.0001))
    last = close.ffill()
    total = ((last + div) / last.shift() - 1).fillna(0.0)
    day = (close / open_ - 1).fillna(0.0)                                      # without a good open the whole move counts as night
    night = (1 + total) / (1 + day) - 1
    least = pd.Series({t: 0.0010 if t in CLOSED else 0.0002 for t in d})
    side = (0.01 / (last * get("quoted").bfill())).clip(lower=least, axis=1)
    bill = lab.yahoo("^IRX", end)["close"].reindex(days, method="ffill") / 100 * np.r_[0, np.diff(days).astype("timedelta64[D]").astype(int)] / 360
    return {"close": last, "seen": close.notna(), "good_open": open_.notna(), "night": night, "day": day, "total": total, "div": div, "side": side,
            "money": close * get("volume"), "bill": bill.fillna(0.0)}


def account(p: dict, night: pd.DataFrame, day: pd.DataFrame | None = None, lag: int = 1) -> pd.DataFrame:
    """Daily net, gross and cost above bills. A row holds the weights decided after that day's close (missing = as before). night alone: traded `lag`
    closes later and kept through nights and days. With day: row t of `day` is held from the open to the close of day t + lag, row t of `night` from the
    close of day t + lag until the open after it, and each is bought and sold every time unless both want the same."""
    for x in (night, day):                         # for the peek test: what was wanted, on the days on which it changed
        if x is not None and lab._decided is not None:
            x = x.dropna(how="all")
            lab._note(x[x.ne(x.shift()).any(axis=1)])
    lag, cost = lag + lab._stress["delay"], lab._stress["cost"]
    for x in (night, day):                                                     # a peek test compares the weights too: a look one day ahead earns only after it
        if x is not None:
            lab._note(x)
    names = list(night.columns)
    seen, side = p["seen"][names], p["side"][names].fillna(0.0)
    fee = pd.Series({t: 0.04 if t in CLOSED | LEVERED else 0.01 for t in names}) / YEAR
    if day is None:
        want = night.reindex(seen.index).ffill().shift(lag).fillna(0.0).where(seen).ffill().fillna(0.0)
        held = want.shift().fillna(0.0)
        gross = (held * p["total"][names]).sum(axis=1)
        paid = ((want - held * (1 + p["total"][names])).abs().where((want - held).abs() > 1e-12, 0.0) * side).sum(axis=1)
        short, lent = held.clip(upper=0).abs(), held.sum(axis=1)
    else:
        good = p["good_open"][names]
        eve = night.reindex(seen.index).fillna(0.0).shift(lag).fillna(0.0).where(seen, 0.0)         # from this close on
        held = eve.shift().fillna(0.0)
        noon = day.reindex(seen.index).fillna(0.0).shift(lag).fillna(0.0).where(good, 0.0)
        gross = (held * p["night"][names] + noon * p["day"][names]).sum(axis=1)
        paid = ((noon - held).abs() * 2 * side + (eve - noon).abs() * side).sum(axis=1)
        short, lent = held.clip(upper=0).abs(), held.sum(axis=1)
    gross = gross - lent * p["bill"] - (short * fee).sum(axis=1)
    return pd.DataFrame({"net": gross - cost * paid, "gross": gross, "cost": cost * paid})


def sized(p: dict, night: pd.DataFrame, day: pd.DataFrame | None = None, vol: float = 0.10) -> pd.Series:
    """The net return at about 10% volatility a year: the table times a factor that is set every 21 days by what the plain table did up to then."""
    grid = p["seen"].index
    raw = account(p, night, day)["gross"]
    raw = raw.where(raw.ne(0).cumsum() > 0)
    q = raw**2
    size = np.sqrt(np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(40).mean()) * YEAR)
    full = [x.reindex(grid).ffill() if day is None else x.reindex(grid).fillna(0.0) for x in ([night] if day is None else [night, day])]
    much = pd.concat([x.abs().sum(axis=1) for x in full], axis=1).max(axis=1)
    much = much.rolling(252, min_periods=1).max()
    factor = np.minimum(vol / size, 5.0 / much.replace(0, np.nan))
    factor = factor.where(np.arange(len(grid)) % 21 == 0).ffill()
    new = night.reindex(grid).notna().any(axis=1) | factor.ne(factor.shift())
    if day is None:
        table = only(full[0].mul(factor, axis=0), new)
        return account(p, table)["net"]
    return account(p, full[0].mul(factor, axis=0), full[1].mul(factor, axis=0))["net"]


# ------------------------------------------------------------------------------------------------ tools of the signals
def only(x: pd.DataFrame, rows: pd.Series | np.ndarray, other: float = np.nan) -> pd.DataFrame:
    """The table with `other` in all rows that are not marked."""
    return x.where(np.repeat(np.asarray(rows, bool)[:, None], x.shape[1], axis=1), other)


def every(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """Decide on every n-th day only. The count starts on a fixed date, not with the file."""
    count = np.busday_count("1990-01-01", x.index.values.astype("datetime64[D]"))
    block = pd.Series(count // n, x.index)
    return only(x, block.ne(block.shift()))


def ends(x: pd.DataFrame) -> pd.DataFrame:
    """Decide on the first day of a month (the row before is not known to be the last one of its month)."""
    month = pd.Series(x.index.to_period("M"), x.index)
    return only(x, month.ne(month.shift()))


def ranks(score: pd.DataFrame, share: float = 1 / 3, least: int = 6) -> pd.DataFrame:
    """Long the best third, short the worst third, equal weights, one unit on each side. Rows with too few funds: nothing."""
    n = score.notna().sum(axis=1)
    k = np.maximum(1, np.floor(n * share))
    up, down = score.rank(axis=1, ascending=False, method="first"), score.rank(axis=1, method="first")
    w = up.le(k, axis=0).astype(float) - down.le(k, axis=0).astype(float)
    return only(w.div(k, axis=0), n >= least, 0.0)


def beta(y: pd.DataFrame, x: pd.Series, n: int = 252) -> pd.DataFrame:
    """Slope of every column on x over the last n days, on sums of three days (prices of thinly traded funds are late)."""
    a, b = y.rolling(3).sum(), x.rolling(3).sum()
    return a.rolling(n, min_periods=n // 2).cov(b).div(b.rolling(n, min_periods=n // 2).var(), axis=0)


def alive(p: dict, names: list[str], n: int = 260) -> pd.DataFrame:
    """Funds with n days of history and a price today."""
    s = p["seen"][names]
    return (s.cumsum() >= n) & s


def hedged(w: pd.DataFrame, slope: pd.DataFrame, hedge: str) -> pd.DataFrame:
    """The table with a position in `hedge` that takes out its slope."""
    w = w.copy()
    w[hedge] = w.get(hedge, 0.0) - (w[slope.columns] * slope).sum(axis=1)
    return w


# ------------------------------------------------------------------------------------------------ the first list
FIRST = """
NIGHT AND DAY (Lou, Polk, Skouras 2019: different people trade at the open and at the close, and each group goes on doing what it did)
  night_us, day_us          the five broad funds, nights only / days only. Yardsticks: more is earned at night.
  night_less_day            long at night, short by day.
  tug_night                 sectors and countries: long at night the third with the best nights of the last 60 days, short the worst. Sign +.
  tug_day                   the same by day with the last 60 days' day returns. Sign +.
  tug_20, _60, _250         whole days, monthly: rank by (day return - night return) of the last n days. Buying in the day is the patient money. Sign +.
  asia_day                  country funds whose home market sleeps overreact to New York (Levy, Lieberman 2013): against yesterday's day return beyond
                            the fund's slope on SPY, from the open to the close. Sign: reversal.
  asia_hold                 the same, held from the next close for a day.
NEIGHBOURS
  country_rev_1, _5, _20    country funds: against the return of n days beyond the slope on EFA, held n days. Sign: reversal.
  sector_rev_5, _20         the nine sectors, the same against SPY.
  calm_sector, calm_country low against high slope on SPY, both sides brought to slope one (Frazzini, Pedersen 2014), monthly.
  mom_sector, mom_country   best third of the last 250 days less the last 20 against the worst, monthly.
  dogs_country              countries: worst third of the last three years against the best (Richards 1997), monthly.
  same_month_sector, _country   best average return in the same calendar month of earlier years, at least five (Heston, Sadka 2008).
CROWDS SEEN IN VOLUME
  loud_rev_5                sectors, countries, styles: against the week's return beyond the group, times dollar volume of the week over its usual level. Reversal.
  flow_20, flow_60          dollar volume signed by the day's return, summed over n days, over all volume: against it. Reversal.
  bear_volume               dollar volume of the 2x bear funds of SPY, QQQ, IWM and DIA over that of the bulls, against its last 250 days: many bears = buy the
                            stock funds, many bulls = sell. Weekly.
LEVERAGED FUNDS
  forced_day                after a close the funds have pushed the price in the direction of the day. Fund moved more than 1.5 usual days: against it from the
                            next open to the close, size by the dollar volume of its leveraged funds over its own.
  forced_5                  the same from the next close, for five days.
  decay_2x, decay_3x        short bull and bear of one index in equal amounts, brought back every month; borrowing costs 4% a year each.
  bear_2x                   short the bear, and short the index twice as much against it: only the fund's own decay. Monthly.
CLOSED-END FUNDS (small owners, no way to the assets: the discount wanders and comes back: Pontiff 1995)
  muni_5, _20, _60          municipal funds: long the third with the worst return of n days beyond the group, held n days, short MUB or IEF by slope.
  muni_pair_20              the same, short the best third (borrowing at 4%).
  muni_january              long the third that fell most in the year up to 15 December, until the end of January, hedged by IEF (Starks, Yong, Zheng 2006).
  country_gap_60, _120, _250    closed-end country fund against the exchange-traded fund of the same country: long the fund when its price relative to the
                            neighbour is one usual distance below its average of n days, out at the average. Neighbour short by slope. Never short the closed-end fund.
  stock_gap_120             American stock funds against SPY, the same.
  muni_dividend             municipal funds: bought two closes before the day without dividend, sold at that day's close, hedged by IEF.
CREDIT, VOLATILITY, CALLS
  credit_lag                junk bonds are late: HYG and JNK after five days of IWM beyond what they followed themselves, held five days, hedged. Sign +.
  credit_month              LQD, HYG, JNK, EMB, PFF hedged by IEF and SPY: with their own rest of the last 60 days. Sign +.
  vol_curve                 long VIXM, short VIXY by slope, always (the front of the curve costs most).
  buywrite                  long PBP, short SPY by slope: is the premium of sold calls left over?
"""


SECOND = """
THE SECOND LIST, written after the first results. muni_january was the only one that passed: t 3.1. Does the same rule work on other funds that nobody had
looked at, and is it a hill or a needle? Signs as before; the thirds, the dates and the hedge of the first rule are kept, one thing changes at a time.
  taxable_january           the same rule on the taxable bond funds. This is the real test: other funds, same reason, first and only setting.
  stock_january, country_january    the same on closed-end stock funds (hedge SPY) and country funds (hedge EFA).
  january_all               a third of the risk each: municipal, taxable, and stock funds.
  muni_january_everyone     all municipal funds, not the losers: is it the month or the loss?
  muni_january_winners      the third that fell least. Expected: less than the losers.
  muni_january_120, _early, _late, _short, _long   loss measured over 120 days; bought from 1 December or 22 December; sold after 15 January or 15 February.
  muni_autumn               before: sellers push the losers down. Short the third that fell most from 1 November to 14 December (4% to borrow).
  taxable_20, taxable_60    reversal within the taxable bond funds, as muni_20 and muni_60 (IEF by slope).
  country_rev_10, _40       half and double of country_rev_20, the second best of the first list.
"""


def _split(p: dict, x: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return p["total"][x], p["night"][x], p["day"][x]


def _rest(p: dict, names: list[str], market: str, n: int, slope: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return of n days beyond the slope on the market, in units of its usual size; the slope."""
    r = p["total"][names]
    b = beta(r, p["total"][market]) if slope is None else slope
    e = r - b.shift().mul(p["total"][market], axis=0)
    return e.rolling(n).sum() / (e.rolling(250, min_periods=120).std() * n**0.5), b


def night_and_day(p: dict) -> dict[str, pd.Series]:
    out, zero = {}, None
    us = alive(p, US).astype(float)
    us = us.div(us.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    zero = us * 0.0
    out["night_us"], out["day_us"], out["night_less_day"] = sized(p, us, zero), sized(p, zero, us), sized(p, us, -us)
    x = SECTORS + COUNTRIES
    ok, (_, night, day) = alive(p, x), _split(p, x)
    w = ranks(night.rolling(60).mean().where(ok))
    out["tug_night"] = sized(p, w, w * 0.0)
    w = ranks(day.rolling(60).mean().where(ok))
    out["tug_day"] = sized(p, w * 0.0, w)
    for n in (20, 60, 250):
        out[f"tug_{n}"] = sized(p, ends(ranks((day - night).rolling(n).sum().where(ok))))
    b = beta(p["day"][ASIA], p["day"]["SPY"])
    e = p["day"][ASIA] - b.shift().mul(p["day"]["SPY"], axis=0)
    w = -(e / e.rolling(250, min_periods=120).std()).where(alive(p, ASIA)).clip(-3, 3).fillna(0.0)
    out["asia_day"], out["asia_hold"] = sized(p, w * 0.0, hedged(w, b, "SPY")), sized(p, hedged(w, b, "SPY"))
    return out


def neighbours(p: dict) -> dict[str, pd.Series]:
    out = {}
    for n in (1, 5, 20):
        z, b = _rest(p, COUNTRIES, "EFA", n)
        out[f"country_rev_{n}"] = sized(p, every(hedged(ranks(-z.where(alive(p, COUNTRIES))), b, "EFA"), n))
    for n in (5, 20):
        z, b = _rest(p, SECTORS, "SPY", n)
        out[f"sector_rev_{n}"] = sized(p, every(hedged(ranks(-z.where(alive(p, SECTORS))), b, "SPY"), n))
    for name, x in (("sector", SECTORS), ("country", COUNTRIES)):
        ok, r = alive(p, x), np.log1p(p["total"][x])
        b = (0.6 * beta(p["total"][x], p["total"]["SPY"]) + 0.4).where(ok)
        w = ranks(-b)
        up, down = w.clip(lower=0), w.clip(upper=0)
        out[f"calm_{name}"] = sized(p, ends(up.div((up * b).sum(axis=1).replace(0, np.nan), axis=0).fillna(0) + down.div(-(down * b).sum(axis=1).replace(0, np.nan), axis=0).fillna(0)))
        out[f"mom_{name}"] = sized(p, ends(ranks((r.rolling(250).sum() - r.rolling(20).sum()).where(ok))))
        if name == "country":
            out["dogs_country"] = sized(p, ends(ranks(-r.rolling(750).sum().where(alive(p, x, 760)))))
        month = r.groupby(r.index.to_period("M")).sum().where(p["seen"][x].groupby(r.index.to_period("M")).sum() >= 15)
        # the decision of the first day of a month knows the same month of earlier years only
        past = month.groupby(month.index.month).transform(lambda s: s.shift().expanding(5).mean())
        score = past.reindex(r.index.to_period("M")).set_axis(r.index)
        out[f"same_month_{name}"] = sized(p, ends(ranks(score.where(ok))))
    return out


def crowds(p: dict) -> dict[str, pd.Series]:
    out, x = {}, SECTORS + COUNTRIES + STYLES
    ok, r, money = alive(p, x), p["total"][x], p["money"][x].fillna(0.0)
    groups = [SECTORS, COUNTRIES, STYLES]
    own = pd.concat([r[g].sub(r[g].where(ok[g]).mean(axis=1), axis=0) for g in groups], axis=1)[x]
    z = own.rolling(5).sum() / (own.rolling(250, min_periods=120).std() * 5**0.5)
    loud = (money.rolling(5).mean() / money.rolling(250, min_periods=120).mean().replace(0, np.nan)).clip(0.2, 5)
    out["loud_rev_5"] = sized(p, every(ranks(-(z * loud).where(ok)), 5))
    for n in (20, 60):
        flow = (np.sign(r) * money).rolling(n).sum() / money.rolling(n).sum().replace(0, np.nan)
        flow = flow.sub(flow.where(ok).mean(axis=1), axis=0)
        out[f"flow_{n}"] = sized(p, every(ranks(-flow.where(ok)), n))
    m = p["money"]
    ratio = np.log(sum(m[LEVER2[u][1]].fillna(0) for u in ("SPY", "QQQ", "IWM", "DIA")).rolling(5).mean() / sum(m[LEVER2[u][0]].fillna(0) for u in ("SPY", "QQQ", "IWM", "DIA")).rolling(5).mean().replace(0, np.nan))
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    z = ((ratio - ratio.rolling(250, min_periods=120).mean()) / ratio.rolling(250, min_periods=120).std()).clip(-2, 2)
    out["bear_volume"] = sized(p, every(pd.DataFrame({u: z / 4 for u in ("SPY", "QQQ", "IWM", "DIA")}).fillna(0.0), 5))
    return out


def forced(p: dict) -> dict[str, pd.Series]:
    out, w = {}, {}
    for u in dict.fromkeys([*LEVER2, *LEVER3]):
        r = p["total"][u]
        z = r / r.rolling(63, min_periods=40).std().shift()
        geared = sum(k * p["money"][f].fillna(0.0) for d, k in ((LEVER2, 2), (LEVER3, 3)) if u in d for f in d[u] if f in p["money"])
        share = (geared.rolling(20).sum() / p["money"][u].rolling(20, min_periods=10).sum()).clip(upper=3)
        w[u] = -(np.sign(z) * (z.abs() - 0.5).clip(0, 3) * share).where(z.abs() > 1.5, 0.0).fillna(0.0)
    w = pd.DataFrame(w)
    out["forced_day"] = sized(p, w * 0.0, w)
    out["forced_5"] = sized(p, w.rolling(5, min_periods=1).mean())
    for name, d in (("decay_2x", LEVER2), ("decay_3x", LEVER3)):
        ok = pd.DataFrame({u: alive(p, list(d[u]), 20).all(axis=1) for u in d if set(d[u]) <= set(p["total"])})
        n = ok.sum(axis=1).replace(0, np.nan)
        out[name] = sized(p, ends(pd.concat([pd.DataFrame({f: -0.5 * ok[u] / n for f in d[u]}) for u in ok], axis=1).fillna(0.0)))
    ok = pd.DataFrame({u: alive(p, [LEVER2[u][1]], 20).all(axis=1) for u in LEVER2 if LEVER2[u][1] in p["total"]})
    n = ok.sum(axis=1).replace(0, np.nan)
    w = pd.concat([pd.DataFrame({LEVER2[u][1]: -ok[u] / n for u in ok}), pd.DataFrame({u: -2.0 * ok[u] / n for u in ok})], axis=1)
    out["bear_2x"] = sized(p, ends(w.fillna(0.0)))
    return out


def gap(p: dict, pairs: dict[str, str], n: int, enter: float = 1.0) -> pd.DataFrame:
    """Weights: long the closed-end fund while it is cheap against its neighbour, the neighbour short by slope."""
    w = {}
    for f, u in pairs.items():
        if f not in p["total"] or u not in p["total"]:
            continue
        b = beta(p["total"][[f]], p["total"][u])[f].clip(0.2, 1.5)
        apart = (np.log1p(p["total"][f]) - b.shift() * np.log1p(p["total"][u])).where(p["seen"][f].cumsum() * p["seen"][u].cumsum() > 0).cumsum()
        z = (apart - apart.rolling(n, min_periods=n).mean()) / apart.rolling(n, min_periods=n).std()
        on = pd.Series(np.where(z < -enter, 1.0, np.where(z > 0, 0.0, np.nan)), z.index).ffill().fillna(0.0) * z.notna()
        w[f] = on * p["seen"][f].rolling(5).max()
        w[u] = w.get(u, 0.0) - on * b
    w = pd.DataFrame(w).fillna(0.0)
    names = [f for f in pairs if f in w]
    return every(w / max(4, len(names) / 3), 5)


def january(p: dict, names: list[str], hedge: str, start: tuple = (12, 15), stop: tuple = (1, 29), back: int = 240, who: str = "losers", least: int = 12) -> pd.DataFrame:
    """Decided at the first close from `start` on and traded at the next one; given up at the first close after `stop`. The price without dividends counts, as
    for the tax. who: losers, winners (thirds) or everyone."""
    x = [t for t in names if t in p["total"]]
    d, ok = p["seen"].index, alive(p, x)
    at = d.month * 100 + d.day
    a, b = start[0] * 100 + start[1], stop[0] * 100 + stop[1]
    season = pd.Series((at >= a) & (at <= b) if a < b else (at >= a) | (at <= b), d)
    first = season & ~season.shift(fill_value=False)
    loss = -np.log(p["close"][x]).diff(back).where(ok)
    if who == "everyone":
        n = ok.sum(axis=1)
        w = only(ok.astype(float).div(n.replace(0, np.nan), axis=0).fillna(0.0), n >= least, 0.0)
    else:
        w = ranks(loss if who == "losers" else -loss, least=least).clip(lower=0)
    slope = beta(p["total"][x], p["total"][hedge]).clip(-0.5, 1.5).fillna(0.0)
    return only(only(hedged(w, slope, hedge), first | ~season), season, 0.0)


def second(p: dict) -> dict[str, pd.Series]:
    out = {}
    tables_ = {"taxable_january": january(p, TAXABLE, "IEF"), "stock_january": january(p, CLOSED_STOCK, "SPY", least=6), "country_january": january(p, list(CLOSED_COUNTRY), "EFA", least=6)}
    out.update({k: sized(p, w) for k, w in tables_.items()})
    out["january_all"] = (sized(p, january(p, MUNI, "IEF")) + out["taxable_january"] + out["stock_january"]) / 3
    for name, k in (("everyone", {"who": "everyone"}), ("winners", {"who": "winners"}), ("120", {"back": 120}), ("early", {"start": (12, 1)}), ("late", {"start": (12, 22)}),
                    ("short", {"stop": (1, 15)}), ("long", {"stop": (2, 15)})):
        out[f"muni_january_{name}"] = sized(p, january(p, MUNI, "IEF", **k))
    out["muni_autumn"] = sized(p, -january(p, MUNI, "IEF", (11, 1), (12, 14)))
    x = [t for t in TAXABLE if t in p["total"]]
    ok, r = alive(p, x), p["total"][x]
    ief, own = beta(r, p["total"]["IEF"]).clip(-0.5, 1.5).fillna(0.0), r.sub(r.where(ok).mean(axis=1), axis=0)
    for n in (20, 60):
        w = only(ranks(-own.rolling(n).sum().where(ok), least=12).clip(lower=0), p["seen"]["IEF"].cumsum() >= 130, 0.0)
        out[f"taxable_{n}"] = sized(p, every(hedged(w, ief, "IEF"), n))
    for n in (10, 40):
        z, b = _rest(p, COUNTRIES, "EFA", n)
        out[f"country_rev_{n}"] = sized(p, every(hedged(ranks(-z.where(alive(p, COUNTRIES))), b, "EFA"), n))
    return out


def closed(p: dict) -> dict[str, pd.Series]:
    out, x = {}, [t for t in MUNI if t in p["total"]]
    ok, r = alive(p, x), p["total"][x]
    ief = beta(r, p["total"]["IEF"])
    own = r.sub(r.where(ok).mean(axis=1), axis=0)
    since = p["seen"]["IEF"].cumsum() >= 130                              # both kinds of trades from the first day with a hedge
    for n in (5, 20, 60):
        w = only(ranks(-own.rolling(n).sum().where(ok), least=12), since, 0.0)
        out[f"muni_{n}"] = sized(p, every(hedged(w.clip(lower=0), ief.clip(-0.5, 1.5).fillna(0.0), "IEF"), n))
        if n == 20:
            out["muni_pair_20"] = sized(p, every(w, n))
    out["muni_january"] = sized(p, january(p, x, "IEF"))
    ex = (p["div"][x] > 0) & ok
    # the day without dividend is announced weeks before: bought at the close two days before it, sold at its close
    soon = (ex.shift(-2, fill_value=False) | ex.shift(-3, fill_value=False)).astype(float)
    w = soon.div(soon.sum(axis=1).clip(lower=5), axis=0)
    out["muni_dividend"] = sized(p, hedged(w, ief.clip(-0.5, 1.5).fillna(0.0), "IEF"))
    for n in (60, 120, 250):
        out[f"country_gap_{n}"] = sized(p, gap(p, CLOSED_COUNTRY, n))
    out["stock_gap_120"] = sized(p, gap(p, {t: "SPY" for t in CLOSED_STOCK}, 120))
    return out


def credit(p: dict) -> dict[str, pd.Series]:
    out, x, t = {}, ["HYG", "JNK"], p["total"]
    b = beta(t[x], t["IWM"])
    miss = b.mul(t["IWM"].rolling(5).sum(), axis=0) - t[x].rolling(5).sum()
    w = (miss / miss.rolling(250, min_periods=120).std()).where(alive(p, x)).clip(-2, 2).fillna(0.0)
    out["credit_lag"] = sized(p, every(hedged(w, b.fillna(0.0), "IWM"), 5))
    x = "LQD HYG JNK EMB PFF".split()
    a, c = beta(t[x], t["IEF"]), beta(t[x].sub(beta(t[x], t["IEF"]).shift().mul(t["IEF"], axis=0)), t["SPY"])
    rest = t[x] - a.shift().mul(t["IEF"], axis=0) - c.shift().mul(t["SPY"], axis=0)
    w = np.sign(rest.rolling(60).sum()).where(alive(p, x)) / rest.rolling(250, min_periods=120).std() * 0.002
    out["credit_month"] = sized(p, ends(hedged(hedged(w.fillna(0.0), a.fillna(0.0), "IEF"), c.fillna(0.0), "SPY")))
    for name, f, h in (("vol_curve", "VIXM", "VIXY"), ("buywrite", "PBP", "SPY")):
        b = beta(t[[f]], t[h])
        out[name] = sized(p, ends(hedged(alive(p, [f, h], 130).all(axis=1).astype(float).to_frame(f), b.fillna(0.0), h)))
    return out


NEEDS = {night_and_day: US + SECTORS + COUNTRIES, neighbours: ["SPY", "EFA"] + SECTORS + COUNTRIES, crowds: US + SECTORS + COUNTRIES + STYLES + sorted(LEVERED),
         forced: [*dict.fromkeys([*LEVER2, *LEVER3]), *sorted(LEVERED)], closed: ["SPY", "IEF", *MUNI, *CLOSED_COUNTRY, *sorted(set(CLOSED_COUNTRY.values())), *CLOSED_STOCK],
         credit: "IWM SPY IEF LQD HYG JNK EMB PFF VIXM VIXY PBP".split(),
         second: ["SPY", "IEF", "EFA", *COUNTRIES, *MUNI, *TAXABLE, *CLOSED_STOCK, *CLOSED_COUNTRY]}


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    out = {}
    for part, names in NEEDS.items():
        out.update(part(tables(list(dict.fromkeys(names)), end)))
    d = pd.DataFrame(out)
    return d.loc[d.index <= pd.Timestamp(end)].fillna(0.0)


def without(r: pd.Series, year: int) -> pd.Series:
    """The returns with nothing from December of the year before to February."""
    return r.where((r.index < f"{year - 1}-12-01") | (r.index > f"{year}-02-28"), 0.0)


def attack(end: str = DEV_END) -> pd.DataFrame:
    """The candidates under stress, one line each."""
    p, out = tables(["IEF", "MUB", "HYG", *MUNI, *TAXABLE], end), {}
    for name, names, bonds in (("muni_january", MUNI, "MUB"), ("taxable_january", TAXABLE, "HYG")):
        w = january(p, names, "IEF")
        base = out[name] = sized(p, w)
        for text, k in (("cost x2", {"cost": 2}), ("cost x5", {"cost": 5}), ("1 day later", {"delay": 1}), ("5 days later", {"delay": 5})):
            with lab.stressed(**k):
                out[f"{name}, {text}"] = sized(p, w)
        season = base.groupby((base.index + pd.Timedelta(days=60)).year).sum()
        out[f"{name}, without {season.idxmax()}"] = without(base, season.idxmax())
        held = w.ffill().shift(2).fillna(0.0)
        best = (held * p["total"][w.columns]).sum().drop("IEF").idxmax()
        out[f"{name}, without {best}"] = sized(p, january(p, [t for t in names if t != best], "IEF"))
        out[f"{name}, not sized"] = account(p, w)["net"]
        out[f"{name}, against {bonds}"] = account(p, january(p, names, bonds).where(p["seen"][bonds].cumsum() > 130))["net"]
    return lab.judge(pd.DataFrame(out).fillna(0.0)).reindex(out)


def main(argv: list[str]) -> int:
    if argv[:1] == ["fetch"]:
        print(fetch())
        return 0
    if argv[:1] == ["audit"]:
        print(audit().to_string())
        return 0
    if argv[:1] == ["attack"]:
        print(attack().drop(columns="p_luck").round(2).to_string())
        for cut in ("2009-01-05", "2015-06-30"):
            print("junk future:", lab.peek(run, cuts=(cut,)) or "nothing changes")
        print("shorter data:", lab.shorter(run) or "nothing changes")
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("funds", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
