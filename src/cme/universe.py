"""
universe.py -- which CME Group futures we trade, with their contract terms and trading costs.

Plain words: one line per market. `mult` turns one full price point into dollars (E-mini S&P: 1 point = $50). `tick` is
the smallest price step. `fee` is the all-in commission + exchange + clearing fee in dollars per contract per SIDE.

How the list was chosen (before any backtest was run, and never changed afterwards): the liquid outright futures of
CME, CBOT, NYMEX and COMEX that the public data set covers, one contract size per market (E-mini, not also Micro).
Left out, with the reason:
  * thin or cash-settled niche products (sector index, dairy components, steel, ethanol, weather, housing);
  * thin currency pairs (NOK, SEK, PLN, CZK, ZAR, cross rates) and the rouble, whose contract stopped trading in 2022;
  * markets whose data set series is the version of another exchange (Nikkei from Osaka, renminbi from Singapore).

WHAT THIS LIST CANNOT TELL (known weaknesses)
  * It holds contracts that are alive and liquid TODAY. Contracts that died (pork bellies, older currency contracts) are
    missing, so the early years are a little too friendly.
  * Bitcoin and Ether were picked because we know today that they became big. They have no history in the development years
    and no learner has ever seen their group, so the main result is computed on CORE, without them.
  * Early history belongs to the contract that existed then: S&P before 1997 is the pit contract ($500 a point, dearer to
    trade than today's E-mini), 3-month SOFR before 2022 is the Eurodollar contract.
  * A few single quotes of the source are wrong and stay, because every published result was made with them: heating oil gains 0.054 on 1981-06-16, just before
    a roll, which neither neighbouring month did; milk loses 1.00 on 1997-03-18 that it had "gained" the day before out of a standstill (that gain is not
    counted); the placeholder 93.425 of Fed funds (until 2000-12-05 and 2001-04-20 to 26) gives no profit but a senseless roll yield; the VIX future's
    neighbour stands at 5.20 on 2014-07-04; copper's neighbour stood still from 2011-08-24 to 10-04. Without them (copper: not measured) the Sharpe ratios of carry_5, combo_carry, combo_trend_carry,
    combo_all and vx_carry change by 0.01 at most.
  * The roll yield compares two contracts, and where the exchange changed the bond behind a Treasury future they are two different bonds. ZB, ZN and ZF from
    1999-08-30 to 11-26 (8% against 6% coupon from March 2000 on) show a yield of 79, 46 and 33 points a year, before and after it 1 to 3; ZB from 2014-11-28
    to 2015-03-03 (longer bonds from June 2015 on) one of -45 to -64. No false profit, but a false wish to hold or to sell them. It stays for the same reason;
    without the three months of 1999 the Sharpe ratios of the carry rules and mixes change by 0.01 at most (the winter 2014/15 was not measured).
    In world.py the same happens to GILT (spring 1988, winter 1997/98, end of 2003 and of 2011), CGB (early 2000) and CGF (winter 2012/13).
  * A roll yield that is carried forward (up to ten sessions) also outlives a change of contract: 3,660 market days since 1980, mostly harmless, not in December 1999 and February 2015.
  * Copper prices are rounded to one cent in the source from 2013 to 2019.
  * Oil, corn, wheat and soybeans are one contract a year, as their names below say. Lean hogs and live cattle are far contracts until spring
    2015 too: June or July hogs and August or October cattle, bought up to a year ahead; all months only since then. They are charged the half-spread
    of a near contract of the 2020s, which is too little for a far one.

Fees are ASSUMPTIONS on the careful side of a non-member's all-in rate ($2.50 for financial contracts, $3.00 for
commodities, more for crypto). Half-spreads are the data set's own table, measured in the 2020s, never less than half a
tick, for most markets that of the time when ticks were larger (data.OLD_TICK; the 5-year note is missing there); costs before 2005 are multiplied (cpp/cme_engine/src/derived.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    sym: str        # CME ticker root
    pst: str        # file name in the public data set
    exchange: str
    cls: str        # risk group: EQUITY, RATES, FX, METALS, ENERGY, GRAINS, MEATS, CRYPTO
    mult: float     # dollars per 1.0 of price
    tick: float     # smallest price step
    fee: float      # dollars per contract per side
    name: str
    yahoo: str = ""     # Yahoo Finance continuous-contract ticker (used only for data checks and the forward test)
    since: str = ""     # earlier quotes are not used (hardly any trading, prices that stand still for weeks)


_F, _C = 2.50, 3.00

UNIVERSE = [
    Contract("ES", "SP500", "CME", "EQUITY", 50, 0.25, _F, "E-mini S&P 500", "ES=F"),
    Contract("NQ", "NASDAQ", "CME", "EQUITY", 20, 0.25, _F, "E-mini Nasdaq-100", "NQ=F"),
    Contract("YM", "DOW", "CBOT", "EQUITY", 5, 1.0, _F, "E-mini Dow", "YM=F"),
    Contract("RTY", "RUSSELL", "CME", "EQUITY", 50, 0.1, _F, "E-mini Russell 2000", "RTY=F"),
    Contract("EMD", "SP400", "CME", "EQUITY", 100, 0.1, _F, "E-mini S&P MidCap 400"),
    Contract("ZT", "US2", "CBOT", "RATES", 2000, 0.00390625, _F, "2-year Treasury note", "ZT=F"),
    Contract("ZF", "US5", "CBOT", "RATES", 1000, 0.0078125, _F, "5-year Treasury note", "ZF=F"),
    Contract("ZN", "US10", "CBOT", "RATES", 1000, 0.015625, _F, "10-year Treasury note", "ZN=F"),
    Contract("TN", "US10U", "CBOT", "RATES", 1000, 0.015625, _F, "Ultra 10-year Treasury note", "TN=F"),
    Contract("ZB", "US20", "CBOT", "RATES", 1000, 0.03125, _F, "Treasury bond", "ZB=F"),
    Contract("UB", "US30", "CBOT", "RATES", 1000, 0.03125, _F, "Ultra Treasury bond", "UB=F"),
    Contract("ZQ", "FED", "CBOT", "RATES", 4167, 0.005, _F, "30-day Fed funds", "ZQ=F", "1999-01-01"),
    Contract("SR3", "SOFR", "CME", "RATES", 2500, 0.005, _F, "3-month SOFR (Eurodollar before 2022)", "SR3=F"),
    Contract("6A", "AUD", "CME", "FX", 100000, 0.00005, _F, "Australian dollar", "6A=F"),
    Contract("6B", "GBP", "CME", "FX", 62500, 0.0001, _F, "British pound", "6B=F"),
    Contract("6C", "CAD", "CME", "FX", 100000, 0.00005, _F, "Canadian dollar", "6C=F"),
    Contract("6E", "EUR", "CME", "FX", 125000, 0.00005, _F, "Euro", "6E=F"),
    Contract("6J", "JPY", "CME", "FX", 12500000, 0.0000005, _F, "Japanese yen", "6J=F"),
    Contract("6S", "CHF", "CME", "FX", 125000, 0.00005, _F, "Swiss franc", "6S=F"),
    Contract("6N", "NZD", "CME", "FX", 100000, 0.00005, _F, "New Zealand dollar", "6N=F"),
    Contract("6M", "MXP", "CME", "FX", 500000, 0.00001, _F, "Mexican peso", "6M=F"),
    Contract("6L", "BRE", "CME", "FX", 100000, 0.00005, _F, "Brazilian real", "6L=F", "2007-01-01"),
    Contract("GC", "GOLD", "COMEX", "METALS", 100, 0.1, _C, "Gold", "GC=F"),
    Contract("SI", "SILVER", "COMEX", "METALS", 5000, 0.005, _C, "Silver", "SI=F"),
    Contract("HG", "COPPER", "COMEX", "METALS", 25000, 0.0005, _C, "Copper", "HG=F"),
    Contract("PL", "PLAT", "NYMEX", "METALS", 50, 0.1, _C, "Platinum", "PL=F"),
    Contract("PA", "PALLAD", "NYMEX", "METALS", 100, 0.5, _C, "Palladium", "PA=F"),
    Contract("CL", "CRUDE_W", "NYMEX", "ENERGY", 1000, 0.01, _C, "WTI crude oil (December contract)", "CL=F"),
    Contract("NG", "GAS_US", "NYMEX", "ENERGY", 10000, 0.001, _C, "Henry Hub natural gas", "NG=F"),
    Contract("RB", "GASOILINE", "NYMEX", "ENERGY", 42000, 0.0001, _C, "RBOB gasoline", "RB=F"),
    Contract("HO", "HEATOIL", "NYMEX", "ENERGY", 42000, 0.0001, _C, "NY Harbor ULSD (heating oil)", "HO=F"),
    Contract("ZC", "CORN", "CBOT", "GRAINS", 50, 0.25, _C, "Corn (December contract)", "ZC=F"),
    Contract("ZW", "WHEAT", "CBOT", "GRAINS", 50, 0.25, _C, "Chicago wheat (December contract)", "ZW=F"),
    Contract("KE", "REDWHEAT", "CBOT", "GRAINS", 50, 0.25, _C, "KC hard red winter wheat", "KE=F"),
    Contract("ZS", "SOYBEAN", "CBOT", "GRAINS", 50, 0.25, _C, "Soybeans (November contract)", "ZS=F"),
    Contract("ZM", "SOYMEAL", "CBOT", "GRAINS", 100, 0.1, _C, "Soybean meal", "ZM=F"),
    Contract("ZL", "SOYOIL", "CBOT", "GRAINS", 600, 0.01, _C, "Soybean oil", "ZL=F"),
    Contract("ZO", "OATIES", "CBOT", "GRAINS", 50, 0.25, _C, "Oats", "ZO=F"),
    Contract("ZR", "RICE", "CBOT", "GRAINS", 2000, 0.005, _C, "Rough rice", "ZR=F"),
    Contract("HE", "LEANHOG", "CME", "MEATS", 400, 0.025, _C, "Lean hogs (June and July contracts until 2015)", "HE=F"),
    Contract("LE", "LIVECOW", "CME", "MEATS", 400, 0.025, _C, "Live cattle (August and October contracts until 2015)", "LE=F"),
    Contract("GF", "FEEDCOW", "CME", "MEATS", 500, 0.025, _C, "Feeder cattle", "GF=F"),
    Contract("DC", "MILK", "CME", "MEATS", 2000, 0.01, _C, "Class III milk", "DC=F"),
    Contract("BTC", "BITCOIN", "CME", "CRYPTO", 5, 5.0, 12.0, "Bitcoin", "BTC=F"),
    Contract("ETH", "ETHEREUM", "CME", "CRYPTO", 50, 0.5, 6.0, "Ether", "ETH=F"),
]

BY_SYM = {c.sym: c for c in UNIVERSE}
CORE = [c for c in UNIVERSE if c.cls != "CRYPTO"]
CLASSES = ["EQUITY", "RATES", "FX", "METALS", "ENERGY", "GRAINS", "MEATS", "CRYPTO"]
assert len(BY_SYM) == len(UNIVERSE), "duplicate ticker in UNIVERSE"
assert {c.cls for c in UNIVERSE} == set(CLASSES)
