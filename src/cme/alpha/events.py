"""
events.py -- go with those who have to trade on days that everybody knows: bond indexes that get longer on the last day of the month, cash
that must be ready by then, meetings of the Federal Reserve, payroll and inflation releases, auctions, expiries, holidays, the tax year.

    python -m src.cme.alpha.events            # every variant after costs -> results/cme/alpha/events.csv and the verdict

RESULT (development years, 78 variants on three lists, 12 of them looked at outside the table). Two things are left, and the first is not new.
 1. JANUARY in closed-end funds: muni_january (first list) has Sharpe 1.11, t 3.6, cef_january 1.23, t 3.9, 27 and 26 of 30 seasons up; at double cost 0.80 and 0.82, a day later
    1.17 and 1.34. It is the trade of funds.py and discounts.py with other funds (all that are still quoted), other days and no hedge. In the book january_all of discounts.py
    stands for it, so neither is named here. Funds that hold stocks: 0.23, t 1.5. Countries and sectors that fell most: a loss.
 2. MONTH-END IN BONDS: bonds_extension 0.81, t 3.3 (last 3 sessions 0.70, last 10 0.52, the same size in every month 0.83), but luck among 78 variants is not ruled out (4%).
 book_learned, the rules of the first list that had earned money by then, has Sharpe 1.08, t 3.7; double cost 0.86, a day later 0.88. muni_january is part of it since 1995: without
    that rule 0.86, t 2.6, so the January trade counts twice when january_all is in the book as well (the two move together by 0.1 only).
    book_kept (1.22) was chosen after the test and is no candidate; "book", fixed before the test, has 0.86, t 2.6, first half 0.34.
 WHAT book_learned IS (found when the result was checked again): 23% of its profit is muni_january, 40% is the month-end in Treasuries, which the first list holds four times over (extension, refunding,
    other months, race). Without the January trade it has t 1.4 at double costs (the first half -0.1) and 1.3 a day later; with the month-end counted once as well 0.70,
    t 2.0; without both 0.55, t 1.4. And bonds_belly was barred because a result of the locked years for the month-end trade had been met by accident: the same trade is in here.
    So it is no candidate for the book any more.
 News days, auctions, drifts after the news, currencies, holidays, the VIX future and both option rules: nothing after costs, several lose.
AFTER THE REPAIRS of the shared code and data (before -> now, Sharpe ratio, changes above 0.05): cef_january_bonds 1.10 -> 1.02 and cef_january 1.28 -> 1.23, a cent a share now counts
 at the price that was really paid, also where a fund joined its shares after 2018; options_news -0.46 -> -0.56, the repaired option chains; options_fed_ahead -0.69 -> -0.59,
 most of it the repaired option simulator; vix_news 0.32 -> 0.27, the prices of the VIX future now reach the end of 2018. book_learned 1.09 -> 1.08.

Timing. A calendar is known long before, so the row of day t holds what is wanted in the second session after t: it is traded at the
next close and earns from then on. Sessions are counted with the holiday rules of the exchange, never with the later rows of the
price table; days on which the exchange closed without warning are not known in advance and shift a trade by a day, as in life.
A rule that is in the market on few days is scaled up by a fixed number (from the calendar) to about 10% volatility a year.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.alpha.funds import SECTORS
from src.cme.alpha_lab import DEV_END, YEAR, guard

# ------------------------------------------------------------------------------------------------ the first list
# Written on 2026-12-24 before the first test: rule, sign and reason. Events are counted in sessions: 0 = the day itself.
FIRST = {
    # bonds
    "bonds_extension":      "long ZF, ZN, ZB in the last 5 sessions of the month, twice the size in Feb, May, Aug, Nov: index funds must buy what makes the index longer "
                            "(Hartley, Schwarz 2019), and it gets longest when the new ten- and thirty-year bonds enter",
    "bonds_refunding":      "the same (ZN, ZB) in Feb, May, Aug, Nov only",
    "bonds_other_months":   "the same (ZN, ZB) in the other eight months: should be weaker",
    "bonds_flattener":      "long ZB against ZF at equal risk in the last 5 sessions: most of the extension is bought at the long end",
    "bonds_giveback":       "short ZN, ZB in the first 3 sessions of the month: the price pressure is temporary",
    "bonds_extension_race": "long ZN, ZB in the last 5 sessions, size 0 to 2: more when stocks have beaten bonds this month, because balanced funds then buy bonds too",
    "bonds_fed":            "long ZN, ZB from the day before to the day after a scheduled Fed meeting: most of the fall in yields came in these days (Hillenbrand 2025)",
    "bonds_news":           "long ZN, ZB on payroll, inflation and Fed days: a premium for holding bonds through the news (Savor, Wilson 2013)",
    "bonds_auction":        "short ZN, ZB in the 5 sessions up to the ten-year auction of Feb, May, Aug, Nov, long in the 5 after the thirty-year auction a day later: dealers "
                            "make room (Lou, Yan, Zhang 2013)",
    "bonds_coupons":        "long ZN, ZB from 2 sessions before to 2 after the 15th of Feb, May, Aug, Nov: coupons and old notes are paid out and reinvested",
    "bonds_issuance":       "short ZN, ZB in the first 5 sessions after Labor Day and after New Year: companies issue most and lock in rates by selling Treasuries",
    "bonds_fed_drift":      "ZF, ZN, ZB in the direction in which ZF moved on the Fed day, for the 20 sessions after it: fund investors follow slowly (Brooks, Katz, Lustig 2018)",
    "bonds_news_drift":     "the same after payroll and inflation days, for 5 sessions, ZN only",
    # stocks
    "stocks_news":          "long ES on payroll, inflation and Fed days: the premium for news days (Savor, Wilson 2013)",
    "stocks_fed_press":     "long ES on Fed days with a press conference (from 2011) only (Boguth, Gregoire, Martineau 2019)",
    "stocks_fed_fear":      "long ES on Fed days when the VIX is above its median of the past year: the drift before the Fed pays for fear (Lucca, Moench 2015)",
    "stocks_cash":          "short ES in the 5 sessions before the last day on which a sale still settles by the end of the month, long from that day to the third session of "
                            "the next: institutions need cash (Etula, Rinne, Suominen, Vaittinen 2020)",
    "stocks_holiday":       "long ES in the last session before an exchange holiday: short sellers and dealers go home flat (Ariel 1990)",
    "stocks_tax":           "long ES in the 10 sessions up to 15 April: last chance to pay into retirement accounts for the old year",
    "stocks_buyback":       "long ES from session 20 of a quarter to 10 sessions before its end: companies may buy their own shares then",
    "stocks_paydays":       "long ES in the first 3 sessions from the 15th on: retirement plans invest the half-month pay (Ogden 1990)",
    "stocks_witching":      "long ES in the 5 sessions up to the third Friday of Mar, Jun, Sep, Dec, short in the 5 after: hedges of options are unwound, then missing (Stivers, "
                            "Sun 2013)",
    "small_russell":        "short IWM against SPY in the 10 sessions after the Russell indexes are rebuilt on the last Friday of June: what index funds had to buy falls back",
    "small_quarter_end":    "long IWM against SPY in the last session of a quarter, the other way round in the next: managers lift the prices they are paid for (Carhart, "
                            "Kaniel, Musto, Reed 2002)",
    # currencies
    "dollar_fed":           "long 6E, 6B, 6J, 6S, 6A, 6C on Fed days: selling dollars into the Fed pays a premium (Mueller, Tahbaz-Salehi, Vedolin 2017)",
    "dollar_fed_ahead":     "the same six in the 2 sessions before the Fed, dollar up if bill yields rose over 60 sessions, down if they fell (Karnaukh 2016)",
    "dollar_month_end":     "the same six in the last 3 sessions of the month, long if the S&P is up this month, short if down, in proportion: foreign owners of US shares must "
                            "adjust their currency hedges (Melvin, Prins 2015)",
    "yen_fiscal_year":      "long 6J in the last 15 sessions of March, short in the first 15 of April: Japanese companies bring money home before their year ends",
    # commodities
    "commodity_reweight":   "in the first 10 sessions of January long the commodities that lost last year, short those that won, by rank: the indexes go back to their fixed "
                            "weights",
    "gold_new_year":        "long GC in the 20 sessions before the Chinese New Year: jewellers stock up",
    "energy_reports":       "long CL, HO, RB on the day of the weekly stock report (Wednesday, after a holiday Thursday), NG on Thursday, from 2003: a premium for holding "
                            "through the number",
    "grain_weekend":        "short ZC, ZS, ZW over the weekend from 15 May to 15 August: who needs cover against the weather buys it before the days without trading",
    # the VIX future
    "vix_news":             "short VX on payroll, inflation and Fed days: the fear leaves with the news",
    "vix_expiry":           "short VX in the 5 sessions up to the third Friday, long in the 5 after: dealers' option hedges calm the market until they expire",
    # funds
    "spy_overnight_news":   "SPY from the close before to the open of payroll and inflation days, half past eight in the morning: the premium is paid overnight (Hu, Pan, Wang, "
                            "Zhu 2022)",
    "funds_tax_loss":       "the 3 worst against the 3 best of 17 country and 9 sector funds of the year, from the 7th last session of December to the end of January: losses "
                            "are sold for tax until the year ends",
    "muni_january":         "a basket of tax-free closed-end funds, from the 7th last session of December to the end of January: their private owners sell losses in December "
                            "(Starks, Yong, Zheng 2006)",
    # options on SPY
    "options_news":         "sell an at-the-money straddle of about 10 days, hedged daily, only over payroll, inflation and Fed days: the options are dear before and fall with "
                            "the news",
    "options_fed_ahead":    "buy a straddle of about 14 days, hedged daily, 5 sessions before the Fed and sell it before the meeting: its price is held up by the date",
    # everything with a published reason, at equal weights that were fixed before the test
    "book":                 "equal parts of bonds_extension, bonds_fed, bonds_news, stocks_news, stocks_cash, stocks_holiday, dollar_fed, dollar_month_end, vix_news, muni_january",
}
BOOK = ["bonds_extension", "bonds_fed", "bonds_news", "stocks_news", "stocks_cash", "stocks_holiday", "dollar_fed", "dollar_month_end", "vix_news", "muni_january"]

# ------------------------------------------------------------------------------------------------ the second list
# Written after the results of the first list were seen, before its own test. What the first test had shown: one-day trades lose their profit to costs; at the end of
# the month all maturities gain alike for their risk, most on the last day; currencies react on the last day only; more than half of the January gain of tax-free funds
# is a smaller discount, and the losers of the year gain most. Repaired at the same time, because the code did not do what the first list says: pairs of funds were held
# before both were quoted, the tax-free basket began four years late, the scale of the option rules was wrong.
# bonds_belly can never be a candidate: a result of the locked years for a similar trade was met by accident in the literature.
SECOND = {
    "bonds_calendar":       "one position in ZN, ZB: the sum of all calendar rules for bonds of the first list (extension, Fed, news, auction, coupons, issuance, give-back), "
                            "none left out: windows that touch pay one trade instead of two",
    "stocks_calendar":      "the same for ES (news, cash, holiday, tax, buyback, paydays, witching)",
    "bonds_belly":          "long ZT, ZF, ZN in the last 3 sessions of the month: the short end gains as much for its risk",
    "credit_month_end":     "LQD against IEF in the last 3 sessions of the month, from 2002: corporate bond indexes take in the new issues of the month on the same day",
    "dollar_month_end_relative": "the six currencies in the last 3 sessions of the month, each long if its own share market did worse than the S&P this month, short if better: "
                                 "both sides adjust their hedges (Melvin, Prins 2015)",
    "dollar_month_end_turn": "dollar_month_end, and the opposite in the first 3 sessions of the next month, when the hedgers are done",
    "muni_january_losers":  "muni_january with the third of the funds whose price fell most since last New Year: they have the losses to sell",
    "cef_january_stocks":   "the same days, closed-end funds that hold stocks, against SPY: the same owners, the same tax",
    "cef_january_bonds":    "the same days, closed-end funds that hold taxable bonds",
    "japan_april":          "EWJ against SPY in the first 20 sessions of April: foreigners buy Japanese shares when the new fiscal year begins",
    "book_all":             "equal parts of all 39 rules of the first list, nothing chosen",
    "book_kept":            "equal parts of the rules of the first list that earned money after costs in both halves of the years, without variants of a rule that is in it: "
                            "chosen after the test, so flattered",
}
KEPT = ["muni_january", "bonds_extension", "bonds_fed", "bonds_coupons", "stocks_witching", "stocks_cash", "stocks_fed_fear", "stocks_buyback", "stocks_tax", "gold_new_year",
        "dollar_fed", "vix_news", "spy_overnight_news"]
# The third list: written after the second test, before its own, to answer two questions. How much of book_kept is hindsight? Is the January gain one thing in all funds with bonds?
THIRD = {
    "book_learned":         "book_kept without hindsight: from every 1 July on for a year, equal parts of all rules of the first list that have earned money after costs until "
                            "25 June, each from its sixth year on",
    "book_learned_1":       "the same with the rules whose profit so far has a t-value above 1",
    "cef_january":          "muni_january and cef_january_bonds as one basket of closed-end funds that hold bonds, all at equal weights",
}
# Half and double settings of what looked good: to show the neighbourhood, not to choose from it.
NEIGHBOURS = {
    "bonds_extension_3":    "bonds_extension, last 3 sessions",
    "bonds_extension_10":   "bonds_extension, last 10 sessions",
    "bonds_extension_flat": "bonds_extension, the same size in every month",
    "muni_january_late":    "muni_january from the 4th last session of December",
    "muni_january_early":   "muni_january from the 14th last session of December",
    "muni_january_short":   "muni_january to the 10th session of January",
    "muni_january_long":    "muni_january to the 40th session of the year",
    "stocks_witching_3":    "stocks_witching, 3 sessions up to the day and 3 after",
    "stocks_witching_10":   "stocks_witching, 10 and 10",
    "dollar_month_end_1":   "dollar_month_end, last session only",
    "dollar_month_end_6":   "dollar_month_end, last 6 sessions",
}

# ------------------------------------------------------------------------------------------------ calendars, up to the end of 2026
LAST = "2027-12-31"


def _days(text: str) -> pd.DatetimeIndex:
    """One line per year: 2018 0131 0321 ..."""
    return pd.DatetimeIndex([pd.Timestamp(line[:4] + d) for line in text.strip().splitlines() for d in line.split()[1:]])


# Scheduled meetings of the Federal Reserve, day of the announcement. The same dates as kFed in cpp/cme_engine/src/rules_cross_flow.cpp up to 2018; all compared
# with the minutes and yearly schedules of the Fed and with a second source (Lucca and Moench, table 1; the archive of the St. Louis Fed; fedprimerate.com).
# The schedule of a year is published in the summer before. The meeting of March 2020 was held three days early, on a Sunday, and is left out.
FED = _days("""
1994 0204 0322 0517 0706 0816 0927 1115 1220
1995 0201 0328 0523 0706 0822 0926 1115 1219
1996 0131 0326 0521 0703 0820 0924 1113 1217
1997 0205 0325 0520 0702 0819 0930 1112 1216
1998 0204 0331 0519 0701 0818 0929 1117 1222
1999 0203 0330 0518 0630 0824 1005 1116 1221
2000 0202 0321 0516 0628 0822 1003 1115 1219
2001 0131 0320 0515 0627 0821 1002 1106 1211
2002 0130 0319 0507 0626 0813 0924 1106 1210
2003 0129 0318 0506 0625 0812 0916 1028 1209
2004 0128 0316 0504 0630 0810 0921 1110 1214
2005 0202 0322 0503 0630 0809 0920 1101 1213
2006 0131 0328 0510 0629 0808 0920 1025 1212
2007 0131 0321 0509 0628 0807 0918 1031 1211
2008 0130 0318 0430 0625 0805 0916 1029 1216
2009 0128 0318 0429 0624 0812 0923 1104 1216
2010 0127 0316 0428 0623 0810 0921 1103 1214
2011 0126 0315 0427 0622 0809 0921 1102 1213
2012 0125 0313 0425 0620 0801 0913 1024 1212
2013 0130 0320 0501 0619 0731 0918 1030 1218
2014 0129 0319 0430 0618 0730 0917 1029 1217
2015 0128 0318 0429 0617 0729 0917 1028 1216
2016 0127 0316 0427 0615 0727 0921 1102 1214
2017 0201 0315 0503 0614 0726 0920 1101 1213
2018 0131 0321 0502 0613 0801 0926 1108 1219
2019 0130 0320 0501 0619 0731 0918 1030 1211
2020 0129 0429 0610 0729 0916 1105 1216
2021 0127 0317 0428 0616 0728 0922 1103 1215
2022 0126 0316 0504 0615 0727 0921 1102 1214
2023 0201 0322 0503 0614 0726 0920 1101 1213
2024 0131 0320 0501 0612 0731 0918 1107 1218
2025 0129 0319 0507 0618 0730 0917 1029 1210
2026 0128 0318 0429 0617 0729 0916 1028 1209""")
# Meetings followed by a press conference: announced beforehand, four or five a year from April 2011, every meeting from 2019.
PRESS = _days("""
2011 0427 0622 1102
2012 0125 0425 0620 0913 1212""").append(FED[(FED.year >= 2013) & (FED.year <= 2018) & FED.month.isin([3, 6, 9, 12])]).append(FED[FED.year >= 2019])
# Consumer prices, half past eight in New York: the historical table and the yearly schedules of the Bureau of Labor Statistics, compared with its dated releases.
CPI = _days("""
1990 0221 0320 0417 0516 0615 0718 0816 0918 1018 1116 1218
1991 0116 0220 0319 0412 0514 0614 0717 0814 0913 1017 1114 1213
1992 0116 0219 0317 0410 0513 0612 0714 0813 0915 1015 1113 1211
1993 0115 0218 0317 0409 0513 0615 0714 0813 0914 1015 1110 1210
1994 0113 0217 0316 0413 0513 0614 0713 0812 0913 1014 1116 1214
1995 0111 0215 0316 0412 0512 0613 0714 0811 0913 1013 1115 1214
1996 0201 0228 0315 0412 0514 0612 0716 0813 0913 1016 1114 1212
1997 0114 0219 0319 0415 0515 0617 0716 0814 0916 1016 1118 1216
1998 0113 0224 0319 0414 0514 0616 0714 0818 0917 1016 1117 1215
1999 0114 0219 0318 0413 0514 0616 0715 0817 0915 1019 1117 1214
2000 0114 0218 0317 0414 0516 0614 0718 0816 0915 1018 1116 1215
2001 0117 0221 0321 0417 0516 0615 0718 0816 0918 1019 1116 1214
2002 0116 0220 0321 0416 0515 0618 0719 0816 0918 1018 1119 1217
2003 0116 0221 0321 0416 0516 0617 0716 0815 0916 1016 1118 1216
2004 0115 0220 0317 0414 0514 0615 0716 0817 0916 1019 1117 1217
2005 0119 0223 0323 0420 0518 0615 0714 0816 0915 1014 1116 1215
2006 0118 0222 0316 0419 0517 0614 0719 0816 0915 1018 1116 1215
2007 0118 0221 0316 0417 0515 0615 0718 0815 0919 1017 1115 1214
2008 0116 0220 0314 0416 0514 0613 0716 0814 0916 1016 1119 1216
2009 0116 0220 0318 0415 0515 0617 0715 0814 0916 1015 1118 1216
2010 0115 0219 0318 0414 0519 0617 0716 0813 0917 1015 1117 1215
2011 0114 0217 0317 0415 0513 0615 0715 0818 0915 1019 1116 1216
2012 0119 0217 0316 0413 0515 0614 0717 0815 0914 1016 1115 1214
2013 0116 0221 0315 0416 0516 0618 0716 0815 0917 1030 1120 1217
2014 0116 0220 0318 0415 0515 0617 0722 0819 0917 1022 1120 1217
2015 0116 0226 0324 0417 0522 0618 0717 0819 0916 1015 1117 1215
2016 0120 0219 0316 0414 0517 0616 0715 0816 0916 1018 1117 1215
2017 0118 0215 0315 0414 0512 0614 0714 0811 0914 1013 1115 1213
2018 0112 0214 0313 0411 0510 0612 0712 0810 0913 1011 1114 1212
2019 0111 0213 0312 0410 0510 0612 0711 0813 0912 1010 1113 1211
2020 0114 0213 0311 0410 0512 0610 0714 0812 0911 1013 1112 1210
2021 0113 0210 0310 0413 0512 0610 0713 0811 0914 1013 1110 1210
2022 0112 0210 0310 0412 0511 0610 0713 0810 0913 1013 1110 1213
2023 0112 0214 0314 0412 0510 0613 0712 0810 0913 1012 1114 1212
2024 0111 0213 0312 0410 0515 0612 0711 0814 0911 1010 1113 1211
2025 0115 0212 0312 0410 0513 0611 0715 0812 0911 1024 1218
2026 0113 0213 0311 0410 0512 0610 0714 0812 0911 1014 1110 1210""")
# First day of the Chinese year: the new moon (Chinese time) of late January or February; compared with the formula of Meeus for every year.
CHINA = _days("""
1990 0127\n1991 0215\n1992 0204\n1993 0123\n1994 0210\n1995 0131\n1996 0219\n1997 0207\n1998 0128\n1999 0216\n2000 0205\n2001 0124
2002 0212\n2003 0201\n2004 0122\n2005 0209\n2006 0129\n2007 0218\n2008 0207\n2009 0126\n2010 0214\n2011 0203\n2012 0123\n2013 0210
2014 0131\n2015 0219\n2016 0208\n2017 0128\n2018 0216\n2019 0205\n2020 0125\n2021 0212\n2022 0201\n2023 0122\n2024 0210\n2025 0129\n2026 0217""")


@lru_cache
def payroll() -> pd.DatetimeIndex:
    """Employment report: the third Friday after the week with the 12th of the month before, a week later if that falls before 4 January, a day earlier on
    the holiday of 4 July. The rule gives all 266 dates we could read from the Bureau's schedules. Shutdowns of the government moved a few, announced days before."""
    moved = {"1996-01-05": "1996-01-19", "2013-10-04": "2013-10-22", "2013-11-01": "2013-11-08", "2025-10-03": "2025-11-20", "2025-11-07": None,
             "2025-12-05": "2025-12-16", "2026-02-06": "2026-02-11"}
    out = []
    for m in pd.date_range("1989-12-01", LAST, freq="MS")[:-1]:
        d = m + pd.Timedelta(days=11)
        d += pd.Timedelta(days=(5 - d.dayofweek) % 7 + 20)
        if d < pd.Timestamp(d.year, 1, 4):
            d += pd.Timedelta(days=7)
        if d.month == 7 and d.day in (3, 4):
            d -= pd.Timedelta(days=1)
        d = moved.get(str(d.date()), d)
        out += [pd.Timestamp(d)] if d else []
    return pd.DatetimeIndex(sorted(out))


@lru_cache
def closed() -> pd.DatetimeIndex:
    """Holidays of the exchanges that were known beforehand."""
    from src.cme.yahoo import _Holidays
    h = _Holidays().holidays("1980-01-01", LAST)
    return h[(h.dayofweek < 5) & ~((h.month == 1) & (h.day >= 15) & (h.year < 1998))]        # Martin Luther King Day: closed since 1998


@lru_cache
def sessions() -> pd.DatetimeIndex:
    return pd.bdate_range("1980-01-01", LAST).difference(closed())


@lru_cache
def place() -> pd.DataFrame:
    """Where a session stands in its month, quarter and year: no, q_no = 1 for the first; left, q_left, y_left = 0 for the last."""
    s = sessions()
    x = pd.DataFrame({"year": s.year, "month": s.month, "quarter": s.quarter, "n": 1}, index=s)
    m, q, y = (x.groupby(k)["n"] for k in (["year", "month"], ["year", "quarter"], ["year"]))
    return x.assign(no=m.cumcount() + 1, left=m.cumcount(ascending=False), q_no=q.cumcount() + 1, q_left=q.cumcount(ascending=False), y_left=y.cumcount(ascending=False))


def near(days: pd.DatetimeIndex, a: int = 0, b: int = 0) -> pd.Series:
    """True in the sessions a to b around each day; 0 = the day itself, or the first session after it when the exchange is closed."""
    s = sessions()
    x = np.zeros(len(s), bool)
    for i in s.searchsorted(days):
        x[max(i + a, 0):max(i + b + 1, 0)] = True
    return pd.Series(x, s)


def _nth(weekday: int, n: int, months=range(1, 13)) -> pd.DatetimeIndex:
    """The n-th Monday (0) .. Friday (4) of each of these months."""
    m = pd.date_range("1980-01-01", LAST, freq="MS")
    m = m[m.month.isin(list(months))]
    return m + pd.to_timedelta((weekday - m.dayofweek) % 7 + 7 * (n - 1), unit="D")


def _on_or_before(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = sessions()
    return s[s.searchsorted(days, side="right") - 1]


def expiries(months=range(1, 13)) -> pd.DatetimeIndex:
    """The third Friday, the day before if that is Good Friday."""
    return _on_or_before(_nth(4, 3, months))


def refunding() -> pd.DatetimeIndex:
    """Auction of the ten-year note in the middle of a quarter: the Wednesday from the 6th to the 12th, the day before on Veterans Day. Of the 20 dates we could read in
    statements of the Treasury (1991 to 2026) this gives 17; one is a day off, two are a week off. The full list (treasurydirect.gov) was out of reach."""
    m = pd.date_range("1980-01-01", LAST, freq="MS")
    d = m[m.month.isin([2, 5, 8, 11])] + pd.Timedelta(days=5)
    d += pd.to_timedelta((2 - d.dayofweek) % 7, unit="D")
    return _on_or_before(d.where(~((d.month == 11) & (d.day == 11)), d - pd.Timedelta(days=1)))


def russell() -> pd.DatetimeIndex:
    """The Russell indexes are rebuilt after the close of the last Friday of June, a week earlier if that is the 29th or 30th."""
    d = pd.date_range("1980-06-30", LAST, freq="YE-JUN")
    d -= pd.to_timedelta((d.dayofweek - 4) % 7, unit="D")
    return pd.DatetimeIndex([x - pd.Timedelta(days=7) if x.day >= 29 else x for x in d])


def news() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted({*payroll(), *CPI, *FED}))


def earns(rows: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The session in which a decision at the close of each row first earns: the second one after it. Since the end of 2013 the price files of the futures also
    have rows on American holidays with a short electronic session. Such a row is expected if the holiday before it had one; it belongs to the session after it."""
    s, h = sessions(), closed()
    h = h[~h.month.isin([3, 4, 12]) & ~((h.month == 1) & (h.day < 15))]
    steps = s.union(h[1:][h[:-1].isin(rows)])
    return s[s.searchsorted(steps[steps.searchsorted(rows, side="right") + 1])]


def days_a_year(size: pd.Series) -> float:
    """Days in the market in a usual year, from the calendar alone."""
    n = size.notna().groupby(size.index.year).sum().loc[1990:2018]
    return float(n[n > 0].median())


# ------------------------------------------------------------------------------------------------ rules for futures
FX = ["6E", "6B", "6J", "6S", "6A", "6C"]
COMMODITIES = ["CL", "NG", "HO", "RB", "GC", "SI", "HG", "ZC", "ZW", "KE", "ZS", "ZM", "ZL", "LE", "HE", "GF"]          # in the big commodity indexes


def put(long: pd.Series | None = None, short: pd.Series | None = None, size: float = 1.0) -> pd.Series:
    """Position per session, 10 = one unit of risk, missing = out of the market."""
    y = pd.Series(np.nan, sessions())
    if long is not None:
        y[long] = 10.0 * size
    if short is not None:
        y[short] = -10.0 * size
    return y


def cash_window() -> tuple[pd.Series, pd.Series]:
    """(sessions of selling, sessions of the rebound) around the last day on which a sale of shares is paid by the end of the month: they were paid after five
    sessions until June 1995, then after three, from September 2017 after two, from 28 May 2024 after one."""
    c = place()
    d = c.index
    pay = np.select([d < "1995-06-07", d < "2017-09-05", d < "2024-05-28"], [5, 3, 2], 1)
    return c.left.between(pay + 1, pay + 5), (c.left <= pay) | (c.no <= 3)


def moves(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily moves in units of the risk known the day before."""
    x = p["chg"].where(p["ok"] == 1)
    risk = (x**2).ewm(halflife=32, min_periods=60, ignore_na=True).mean() ** 0.5
    return x / risk.ffill().shift()


def month_to_date(z: pd.Series) -> pd.Series:
    """Sum of the moves since the start of the month in standard deviations."""
    m = z.index.to_period("M")
    return z.fillna(0).groupby(m).cumsum() / z.notna().groupby(m).cumsum().clip(lower=1) ** 0.5


def follow(days: pd.DatetimeIndex, z: pd.Series, n: int) -> tuple[pd.Series, float]:
    """In the direction of the move on each of these days: the rows from that day on, n of them (it earns from the second session after it)."""
    rows, y = z.index, np.full(len(z), np.nan)
    for i in rows.searchsorted(sessions()[sessions().searchsorted(days)]):
        if 0 < i < len(rows):
            y[i:i + n] = 10 * np.clip(z.iloc[i], -2, 2)
    return pd.Series(y, rows), float(n * len(days[(days.year >= 1994) & (days.year <= 2018)]) / 25)


def futures_rules(p: dict[str, pd.DataFrame], end: str = DEV_END) -> dict[str, tuple[pd.DataFrame, float]]:
    """name -> (table of positions, days in the market a year)"""
    rows, z, c = p["chg"].index, moves(p), place()
    first = earns(rows)
    out, sizes = {}, {}

    def add(name, size, markets, signal=None):
        sizes[name] = size
        y = size.reindex(first).to_numpy() * (1.0 if signal is None else signal.to_numpy())
        out[name] = pd.DataFrame({m: y * k for m, k in (markets if isinstance(markets, dict) else dict.fromkeys(markets, 1.0)).items()}, index=rows), days_a_year(size)

    # bonds
    last, big = c.left <= 4, c.month.isin([2, 5, 8, 11])
    add("bonds_extension", put(last).where(~big, put(last, size=2)), ["ZF", "ZN", "ZB"])
    add("bonds_refunding", put(last & big), ["ZN", "ZB"])
    add("bonds_other_months", put(last & ~big), ["ZN", "ZB"])
    add("bonds_flattener", put(last), {"ZB": 1, "ZF": -1})
    add("bonds_giveback", put(short=c.no <= 3), ["ZN", "ZB"])
    race = (month_to_date(z["ES"]) - month_to_date(z["ZN"])) / 2**0.5
    add("bonds_extension_race", put(last), ["ZN", "ZB"], 1 + race.clip(-1, 1))
    add("bonds_fed", put(near(FED, -1, 1)), ["ZN", "ZB"])
    add("bonds_news", put(near(news())), ["ZN", "ZB"])
    add("bonds_auction", put(near(refunding(), 2, 6), near(refunding(), -4, 0)), ["ZN", "ZB"])
    add("bonds_coupons", put(near(_middle([2, 5, 8, 11]), -2, 2)), ["ZN", "ZB"])
    labor = closed()[closed().month == 9]
    add("bonds_issuance", put(short=near(labor, 0, 4) | ((c.month == 1) & (c.no <= 5))), ["ZN", "ZB"])
    for name, days, n, markets, by in (("bonds_fed_drift", FED, 20, ["ZF", "ZN", "ZB"], "ZF"), ("bonds_news_drift", payroll().union(CPI), 5, ["ZN"], "ZN")):
        y, k = follow(days, z[by], n)
        out[name] = pd.DataFrame({m: y for m in markets}), k
    # stocks
    fear = p["price"]["_VIX"].where(p["ok"]["_VIX"] == 1).ffill()
    sell, back = cash_window()
    weekday_after = c.index + pd.offsets.BDay(1)
    add("stocks_news", put(near(news())), ["ES"])
    add("stocks_fed_press", put(near(PRESS)), ["ES"])
    add("stocks_fed_fear", put(near(FED)), ["ES"], (fear > fear.rolling(252).median()).astype(float).where(lambda x: x > 0))
    out["stocks_fed_fear"] = out["stocks_fed_fear"][0], 4.0                      # about every second meeting
    add("stocks_cash", put(back, sell), ["ES"])
    add("stocks_holiday", put(pd.Series(weekday_after.isin(closed()), c.index)), ["ES"])
    add("stocks_tax", put(near(_middle([4]), -9, 0)), ["ES"])
    add("stocks_buyback", put((c.q_no >= 20) & (c.q_left >= 10)), ["ES"])
    add("stocks_paydays", put(near(_middle(range(1, 13)), 0, 2)), ["ES"])
    quarter = expiries([3, 6, 9, 12])
    add("stocks_witching", put(near(quarter, -4, 0), near(quarter, 1, 5)), ["ES"])
    # currencies
    bill = p["price"]["_IRX"].where(p["ok"]["_IRX"] == 1).ffill()
    add("dollar_fed", put(near(FED)), FX)
    add("dollar_fed_ahead", put(near(FED, -2, -1)), FX, -np.sign(bill - bill.shift(60)))
    add("dollar_month_end", put(c.left <= 2), FX, month_to_date(z["ES"]).clip(-2, 2))
    add("yen_fiscal_year", put((c.month == 3) & (c.left <= 14), (c.month == 4) & (c.no <= 15)), ["6J"])
    # commodities
    size = put((c.month == 1) & (c.no <= 10))
    out["commodity_reweight"] = last_years_losers(p, first).mul(size.reindex(first).to_numpy(), axis=0), days_a_year(size)
    add("gold_new_year", put(near(CHINA, -20, -1)), ["GC"])
    oil, gas = reports()
    a, b = put(near(oil)), put(near(gas))
    out["energy_reports"] = pd.DataFrame({"CL": a, "HO": a, "RB": a, "NG": b}).reindex(first).set_index(rows), days_a_year(a) + days_a_year(b)
    d = c.index
    weekend = pd.Series(np.r_[False, np.diff(d) >= np.timedelta64(3, "D")], d) & (
        ((d.month > 5) | ((d.month == 5) & (d.day >= 15))) & ((d.month < 8) | ((d.month == 8) & (d.day <= 15))))
    add("grain_weekend", put(short=weekend), ["ZC", "ZS", "ZW"])
    # the VIX future
    add("vix_news", put(short=near(news())), ["VX"])
    add("vix_expiry", put(near(expiries(), 1, 5), near(expiries(), -4, 0)), ["VX"])

    # the second list
    for name, markets, rules in (("bonds_calendar", ["ZN", "ZB"], ("extension", "fed", "news", "auction", "coupons", "issuance", "giveback")),
                                 ("stocks_calendar", ["ES"], ("news", "cash", "holiday", "tax", "buyback", "paydays", "witching"))):
        votes = sum(np.sign(sizes[f"{name.split('_')[0]}_{k}"]).fillna(0.0) for k in rules)
        add(name, 10 * votes.where(votes != 0), markets)
    add("bonds_belly", put(c.left <= 2), ["ZT", "ZF", "ZN"])
    own = pd.DataFrame({k: lab.yahoo(t, end)["close"].reindex(rows, method="ffill", limit=5) for k, t in SHARES.items()})
    ahead = np.log(p["price"]["_SPX"].where(p["ok"]["_SPX"] == 1).ffill()).diff().to_numpy()[:, None] - np.log(own).diff()
    worse = month_to_date(ahead / ((ahead**2).ewm(halflife=32, min_periods=60).mean() ** 0.5).shift()).clip(-2, 2)
    size = put(c.left <= 2)
    out["dollar_month_end_relative"] = worse.mul(size.reindex(first).to_numpy(), axis=0), days_a_year(size)
    push = month_to_date(z["ES"]).clip(-2, 2)
    before = push.groupby(rows.to_period("M")).last().shift().reindex(rows.to_period("M")).set_axis(rows)             # of the whole month before
    add("dollar_month_end_turn", put(c.left <= 2, c.no <= 3), FX, pd.Series(np.where(first.month == rows.month, np.where(first.day > 15, push, before), push), rows))

    # neighbours: half and double settings
    for name, w, more in (("bonds_extension_3", 2, 2), ("bonds_extension_10", 9, 2), ("bonds_extension_flat", 4, 1)):
        add(name, put(c.left <= w).where(~big, put(c.left <= w, size=more)), ["ZF", "ZN", "ZB"])
    for k in (3, 10):
        add(f"stocks_witching_{k}", put(near(quarter, 1 - k, 0), near(quarter, 1, k)), ["ES"])
    for k in (1, 6):
        add(f"dollar_month_end_{k}", put(c.left < k), FX, push)
    return out


SHARES = {"6E": "^GDAXI", "6B": "^FTSE", "6J": "^N225", "6S": "^SSMI", "6A": "^AXJO", "6C": "^GSPTSE"}


def _middle(months) -> pd.DatetimeIndex:
    """The 15th of these months."""
    m = pd.date_range("1980-01-01", LAST, freq="MS")
    return m[m.month.isin(list(months))] + pd.Timedelta(days=14)


def reports() -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Weekly numbers of the energy agency since 2003: oil on Wednesday, a day later after a holiday on Monday to Wednesday; gas on Thursday, a day earlier if that is a holiday."""
    monday = pd.date_range("2003-01-06", LAST, freq="W-MON")
    off = np.array([(monday + pd.Timedelta(days=k)).isin(closed()) for k in range(4)])
    oil = monday + pd.to_timedelta(np.where(off[:3].any(0), 3, 2), unit="D")
    return oil, monday + pd.to_timedelta(np.where(off[3], 2, 3), unit="D")


def last_years_losers(p: dict[str, pd.DataFrame], first: pd.DatetimeIndex) -> pd.DataFrame:
    """From +1 for the commodity that fell most in the calendar year before the session in question to -1 for the one that rose most, as far as known on the row."""
    x = p["chg"][COMMODITIES].where(p["ok"][COMMODITIES] == 1) / p["price"][COMMODITIES].abs().ffill().shift()
    year = x.index.year
    so_far = x.fillna(0).groupby(year).cumsum().where(x.notna().groupby(year).cumsum() >= 200)
    whole = so_far.groupby(year).last()
    past = pd.DataFrame(np.where((first.year > year)[:, None], so_far, whole.shift().reindex(year)), x.index, x.columns)
    rank = past.rank(axis=1)
    n = rank.notna().sum(axis=1)
    return -(2 * rank.sub((n + 1) / 2, axis=0)).div((n - 1).clip(lower=1), axis=0)


# ------------------------------------------------------------------------------------------------ funds and options
COUNTRIES = ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL", "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW"]
# Closed-end funds that are quoted today: those that were merged or closed on the way are missing.
MUNIS = ["NUV", "NXP", "NAC", "NAD", "NAN", "NAZ", "NCA", "NEA", "NIM", "NMI", "NMT", "NMZ", "NNY", "NPV", "NVG", "NZF", "MYI", "MYN", "MQY", "MUA", "MUC", "MUJ", "MHD", "MPA",
         "VGM", "VKQ", "VMO", "VKI", "VTN", "VCV", "VPV", "EIM", "EVN", "BHV", "OIA", "PML", "PCQ", "PNI"]          # all that could be fetched, chosen before their returns were seen
STOCK_FUNDS = ["ADX", "GAM", "USA", "PEO", "GAB", "SOR", "RVT", "ASG", "HQH", "HQL", "CLM", "CRF", "BME", "EOS", "EOI", "ETG", "ETO", "EVT", "ETV", "ETW", "ETB", "ETY", "EXG", "BDJ",
               "BOE", "CII", "GDV", "NIE", "JCE"]
# without DHY: Yahoo's dividends for it are ten times too large
BOND_FUNDS = ["NCV", "NCZ", "PFD", "PFO", "PCF", "PCM", "PCN", "PTY", "PHK", "RCS", "MMT", "MIN", "MGF", "PPT", "PIM", "DSU", "HIO", "DHF", "CIK", "VBF", "VLT", "VVR", "EFR",
              "EVF", "JFR", "BHK", "BTZ", "HYT", "BKT", "BGT", "FRA", "FFC", "FLC", "HPI", "HPS", "HPF", "PDT", "AWF", "TEI", "MSD", "EMD"]


def level(r: pd.Series, days: float, guess: float) -> pd.Series:
    """About 10% volatility a year for a rule that is in the market on `days` days a year: sized by the risk of its own earlier days in the market, at first by a guess."""
    num, den, risk = 30 * guess**2, 30.0, {}
    for t, x in r[r.abs() > 1e-9].items():                      # not != 0: the option simulator leaves dust of rounding on days without a position
        num, den = 0.98 * num + x * x, 0.98 * den + 1
        risk[t] = num / den
    return r * 0.10 / (days * pd.Series(risk, dtype=float).reindex(r.index).ffill().shift(2).fillna(guess**2)) ** 0.5


def total_return(ticker: str, end: str) -> pd.Series:
    d = lab.yahoo(ticker, end)
    return (d["close"] + d["dividend"]) / d["close"].shift() - 1


def overnight(ticker: str, days: pd.DatetimeIndex, end: str) -> pd.Series:
    """Bought at the close before each of these days, sold at its open."""
    d = lab.yahoo(ticker, end)
    on = pd.Series(d.index.isin(days), d.index).shift(lab._stress["delay"], fill_value=False)
    bill = lab.yahoo("^IRX", end)["close"].reindex(d.index, method="ffill").shift() / 36000 * d.index.to_series().diff().dt.days
    side = np.maximum(0.01 / (d["close"] * d["quoted"]), 0.0002).shift() * lab._stress["cost"]
    return ((d["open"] + d["dividend"]) / d["close"].shift() - 1 - bill - 2 * side).where(on, 0.0).fillna(0.0)


def basket(tickers: list[str], days: pd.DatetimeIndex, end: str, year_old: int = 252) -> pd.DataFrame:
    """1 for each fund that has been quoted for a year."""
    return pd.DataFrame({t: lab.yahoo(t, end)["close"].reindex(days).notna().cumsum() > year_old for t in tickers}) * 1.0


def funds_rules(end: str) -> dict[str, pd.Series]:
    c, out = place(), {}
    days = lab.yahoo("^GSPC", end).loc["1986":].index
    first = earns(days)
    held = lambda mask: mask.reindex(first).to_numpy()                                              # noqa: E731
    quoted = lambda t: lab.yahoo(t, end)["close"].reindex(days).ffill().notna().to_numpy()         # noqa: E731

    def test(size: pd.DataFrame) -> pd.Series:
        return lab.funds(size.fillna(0.0), end)["net"]

    def thin(size: pd.DataFrame) -> pd.Series:
        """Closed-end funds are thinly traded: 7 cents a side while prices moved in eighths, 4 in sixteenths, 3 since April 2001."""
        r = lab.funds(size.fillna(0.0), end)
        return r["gross"] - r["cost"] * np.select([r.index < "1997-07", r.index < "2001-04-09"], [7, 4], 3)

    def pair(long: str, short: str, mask, a_year: float, guess: float) -> pd.Series:
        y = held(mask) * 1.0 * quoted(long) * quoted(short)
        return level(test(pd.DataFrame({long: y, short: -y}, days)), a_year, guess)
    out["small_russell"] = pair("SPY", "IWM", near(russell(), 1, 10), 10, 0.007)
    out["small_quarter_end"] = pair("IWM", "SPY", (c.q_left == 0) * 1.0 - (c.q_no == 1) * 1.0, 8, 0.007)
    out["credit_month_end"] = pair("LQD", "IEF", c.left <= 2, 36, 0.003)
    out["japan_april"] = pair("EWJ", "SPY", (c.month == 4) & (c.no <= 20), 20, 0.011)
    out["spy_overnight_news"] = level(overnight("SPY", payroll().union(CPI), end), 24, 0.004)

    # the turn of the year: from the k-th last session of December to the n-th of the new year
    def turn(k: int = 7, n: int = 0) -> np.ndarray:
        return held((c.month == 12) & (c.y_left < k) | ((c.q_no <= n) & (c.quarter == 1) if n else c.month == 1))
    tickers = COUNTRIES + SECTORS
    r = pd.DataFrame({t: total_return(t, end) for t in tickers}).reindex(days)
    out["funds_tax_loss"] = level(test(choose(so_far(r), turn(), 3, 3)), 28, 0.01)
    old = basket(MUNIS, days, end)
    evenly = lambda x, on: x.div(x.sum(axis=1).clip(lower=1), axis=0).mul(on, axis=0)              # noqa: E731
    for name, on, a_year in (("muni_january", turn(), 28), ("muni_january_late", turn(4), 25), ("muni_january_early", turn(14), 35), ("muni_january_short", turn(n=10), 17),
                             ("muni_january_long", turn(n=40), 47)):
        out[name] = level(thin(evenly(old, on)), a_year, 0.005)
    price = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in MUNIS}).reindex(days).where(old > 0)
    out["muni_january_losers"] = level(thin(choose(so_far(price.pct_change(fill_method=None)), turn(), 1 / 3)), 28, 0.005)
    w = evenly(basket(STOCK_FUNDS, days, end), turn() * 1.0 * quoted("SPY"))
    out["cef_january_stocks"] = level(thin(w.assign(SPY=-w.sum(axis=1))), 28, 0.005)
    for name, tickers in (("cef_january_bonds", BOND_FUNDS), ("cef_january", MUNIS + BOND_FUNDS)):
        out[name] = level(thin(evenly(basket(tickers, days, end), turn() * 1.0)), 28, 0.005)
    return out


def so_far(r: pd.DataFrame) -> pd.DataFrame:
    """Sum of the log returns since New Year, for funds that lived through the whole year."""
    year = r.index.year
    return np.log1p(r).fillna(0.0).groupby(year).cumsum().where(r.notna().groupby(year).cumsum() >= 220)


def choose(past: pd.DataFrame, on: np.ndarray, worst: float, best: int = 0) -> pd.DataFrame:
    """Chosen on the first row of each stay in the market and held: the worst (a number, or a share of all) bought, the best sold."""
    w = pd.DataFrame(0.0, past.index, past.columns)
    for i in np.flatnonzero(on & ~np.r_[False, on[:-1]]):
        rank = past.iloc[i].dropna().sort_values().index
        if len(rank) >= 12:
            stay = i + int(np.argmin(np.r_[on[i:], False]))
            n = worst if worst >= 1 else round(len(rank) * worst)
            w.iloc[i:stay, past.columns.get_indexer(rank[:n])] = 1 / n
            if best:
                w.iloc[i:stay, past.columns.get_indexer(rank[-best:])] = -1 / best
    return w


def options_rules(end: str) -> dict[str, pd.Series]:
    days = lab.yahoo("SPY", end).loc["2007":].index
    first = earns(days)
    signs = pd.DataFrame({"news": near(news()).reindex(first).to_numpy() * 1.0, "ahead": near(FED, -5, -1).reindex(first).to_numpy() * 1.0}, days)
    r = lab.options("options_news: legs=-1P:atm,-1C:atm dte=10 hedge=daily if=news>0 while=news>0; "
                    "options_fed_ahead: legs=+1P:atm,+1C:atm dte=14 hedge=daily if=ahead>0 while=ahead>0", "SPY", end, extra=signs)
    return {"options_news": level(r["options_news"], days_a_year(put(near(news()))), 0.01), "options_fed_ahead": level(r["options_fed_ahead"], 40, 0.01)}


# ------------------------------------------------------------------------------------------------ all of them
def learned(r: pd.DataFrame, least: float) -> pd.Series:
    """From 1 July to 30 June equal parts of the columns whose profit up to 25 June has a t-value above `least`, if they began to trade five years ago or earlier."""
    out = pd.Series(0.0, r.index)
    for y in range(r.index[0].year + 5, r.index[-1].year + 1):
        past = r.loc[:f"{y}-06-25"]
        t = past.sum() / (past**2).sum().clip(lower=1e-12) ** 0.5
        old = (past != 0).idxmax() <= pd.Timestamp(y - 5, 6, 25)
        now = r.loc[f"{y}-07-01":f"{y + 1}-06-30", (t > least) & old & (past != 0).any()]
        out[now.index] = now.sum(axis=1) / max(now.shape[1], 1) ** 0.5
    return out


# book_learned was named here until its audit. It was taken out before the book was put together: 40% of its profit is the month-end trade that bonds_belly was barred for
# (somebody had met a result of it in the locked years), so the one test would not be blind for it. Who decided this does not know whether that result was good or bad.
CANDIDATES: dict[str, str] = {}
ASIDE = 12              # looked at outside the table: nine more windows and two more groups of funds for the January trade, month-end bonds with one size in ZN and ZB


def run(end: str = DEV_END) -> pd.DataFrame:
    """Daily net returns above bills, one column per variant."""
    guard(end)
    plain, lab.yahoo = lab.yahoo, lru_cache(None)(lab.yahoo)                     # the same funds are needed in many tests: read each file once
    try:
        return _run(end)
    finally:
        lab.yahoo = plain


def _run(end: str) -> pd.DataFrame:
    out = {name: lab.futures(t.loc["1988":], end)["net"] * (YEAR / days) ** 0.5
           for name, (t, days) in futures_rules(lab.prices(end), end).items()}
    out |= funds_rules(end) | options_rules(end)
    r = pd.DataFrame(out)
    r = r[(r.index >= "1990") & r.index.isin(out["bonds_fed"].index)].fillna(0.0)
    for name, parts in (("book", BOOK), ("book_all", [k for k in FIRST if k != "book"]), ("book_kept", KEPT)):
        r[name] = r[parts].sum(axis=1) / len(parts) ** 0.5
    for name, least in (("book_learned", 0.0), ("book_learned_1", 1.0)):
        r[name] = learned(r[[k for k in FIRST if k != "book"]], least)
    return r[[*FIRST, *SECOND, *THIRD, *NEIGHBOURS]]


if __name__ == "__main__":
    lab.finish("events", run(), CANDIDATES, tried=len(FIRST) + len(SECOND) + len(THIRD) + len(NEIGHBOURS) + ASIDE)
