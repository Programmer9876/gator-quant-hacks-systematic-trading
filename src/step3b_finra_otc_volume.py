"""
step3b_finra_otc_volume.py -- name-level volume evidence for the deployable-liquidity section.

Why this exists (owner, 02:10: "need to emphasize amount of liquidity can deploy for this strat"):
market-wide shares (off-exchange ~45-50%, closing auction ~10-12%) only become a dollar figure
once they are multiplied by EACH NAME's own volume. This script builds that per-name table from
public, citable sources, with ZERO Databento spend and no API key:

  1. FINRA OTC Transparency weekly summary (FINRA Query API, public dataset, no credential):
     per-symbol weekly share volume that printed OFF-exchange, split into ATS ("dark pools") and
     non-ATS OTC (wholesalers / internalisers). Symbol totals = summaryTypeCode ATS_W_SMBL and
     OTC_W_SMBL. Coverage via the API starts with the week of 2021-12-06.
  2. Consolidated daily volume per name from data/ohlcv_daily.csv (yfinance; consolidated tape,
     i.e. all exchanges + TRF), already in the project.
  3. Nasdaq-only (XNAS.ITCH) share of each name's volume from data/databento_coverage.csv
     (project measurement: XNAS RTH 1-minute volume / yfinance daily volume, median by year).

Outputs (both CSV, both small):
  data/liquidity/finra_otc_weekly.csv     one row per (symbol, week): ATS shares, non-ATS OTC
                                          shares, consolidated shares, off-exchange share
  data/liquidity/name_volume_summary.csv  one row per symbol: ADV in shares and dollars, 10th-pct
                                          dollar ADV, XNAS share, off-exchange share, and the
                                          strategy's $500k / $1M / $20M per-name sizes as % of ADV

Also prints a markdown table (pasted into docs/data/liquidity_sources.md, section 5).

Run:  python -m src.step3b_finra_otc_volume
Sources (cited in docs/data/liquidity_sources.md section 5):
  FINRA Query API    https://api.finra.org/data/group/otcMarket/name/weeklySummary
  field definitions  https://api.finra.org/metadata/group/otcMarket/name/weeklySummary
  dataset catalog    https://developer.finra.org/catalog  ("Weekly Summary")
"""
from __future__ import annotations

import sys
import time

import pandas as pd
import requests

from src.config import DATA

SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]
LIQ_DIR = DATA / "liquidity"
OUT_WEEKLY = LIQ_DIR / "finra_otc_weekly.csv"
OUT_SUMMARY = LIQ_DIR / "name_volume_summary.csv"

FINRA_API = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"
HEADERS = {
    "User-Agent": "casino-jets-thesis research (contact@example.org)",
    "Content-Type": "application/json",
    "Accept": "application/json",
}

# Windows used for the summary table. DEV matches docs/DECISIONS.md D20 (everything <= 2024-12-31).
DEV_START, DEV_END = "2018-05-01", "2024-12-31"      # ADV window (Databento XNAS coverage starts 2018-05)
OTC_START, OTC_END = "2022-01-01", "2024-12-31"      # FINRA API coverage starts 2021-12-06
POST_START = "2025-01-01"                            # post-dev weeks: liquidity description only

# Strategy order sizes per name (HANDOFF: $1M per side at weight 1 = ~$500k per name; weight 2 = ~$1M per name;
# capacity curve runs $100k..$20M per trade).
SIZES_USD = {"500k": 500_000, "1M": 1_000_000, "20M": 20_000_000}


def finra_symbol_weeks(symbol: str, code: str) -> pd.DataFrame:
    """One FINRA query: all weekly symbol-level totals of one report type for one symbol.

    code = "ATS_W_SMBL" (all ATSs combined) or "OTC_W_SMBL" (all non-ATS OTC firms combined).
    The API returns at most 5000 rows per call; ~250 weeks per code is well under that.
    """
    body = {
        "compareFilters": [
            {"compareType": "EQUAL", "fieldName": "issueSymbolIdentifier", "fieldValue": symbol},
            {"compareType": "EQUAL", "fieldName": "summaryTypeCode", "fieldValue": code},
        ],
        "limit": 5000,
    }
    for attempt in range(3):                      # simple retry; FINRA occasionally returns 5xx
        r = requests.post(FINRA_API, headers=HEADERS, json=body, timeout=120)
        if r.status_code == 200:
            break
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return pd.DataFrame(columns=["symbol", "week_start", "tier", "shares", "trades", "notional"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "symbol": symbol,
        "week_start": pd.to_datetime(df["weekStartDate"]),
        "tier": df["tierIdentifier"],
        "shares": df["totalWeeklyShareQuantity"].astype("float64"),
        "trades": df["totalWeeklyTradeCount"].astype("float64"),
        "notional": df["totalNotionalSum"].astype("float64"),
    })
    # De-duplicate. FINRA partitions this dataset by (weekStartDate, tierIdentifier) and, for 17 weeks in
    # Jun-Nov 2023, serves the SAME symbol-week twice: once under tierIdentifier "T1" and once under "NMS",
    # with identical share/trade/notional values (checked 2026-10-03 for MGM, e.g. week 2023-11-06:
    # ATS 4,471,057 shares under both keys). Summing would double those weeks, so take the max, which
    # equals the single true value whether the week appears once or twice.
    return out.groupby(["symbol", "week_start"], as_index=False).agg(
        tier=("tier", "first"), shares=("shares", "max"), trades=("trades", "max"), notional=("notional", "max"))


def consolidated_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Sum yfinance daily consolidated volume into Monday-start weeks (same convention as FINRA)."""
    d = daily.copy()
    d["week_start"] = d["date"] - pd.to_timedelta(d["date"].dt.weekday, unit="D")
    return d.groupby(["ticker", "week_start"], as_index=False).agg(
        consolidated_shares=("volume", "sum"), consolidated_dollars=("dollar_volume", "sum"),
        sessions=("volume", "size"))


def main() -> None:
    LIQ_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(DATA / "ohlcv_daily.csv", parse_dates=["date"])
    daily = daily[daily["ticker"].isin(SYMBOLS)].copy()

    # ---- 1. FINRA weekly off-exchange volume per name --------------------------------------
    frames = []
    for sym in SYMBOLS:
        ats = finra_symbol_weeks(sym, "ATS_W_SMBL").rename(
            columns={"shares": "ats_shares", "trades": "ats_trades", "notional": "ats_notional"})
        otc = finra_symbol_weeks(sym, "OTC_W_SMBL").rename(
            columns={"shares": "otc_nonats_shares", "trades": "otc_nonats_trades", "notional": "otc_nonats_notional"})
        m = ats.drop(columns="tier").merge(otc.drop(columns="tier"), on=["symbol", "week_start"], how="outer")
        frames.append(m)
        print(f"{sym}: FINRA weeks ATS={len(ats)} nonATS={len(otc)} "
              f"({m['week_start'].min().date()} .. {m['week_start'].max().date()})")
    otc_weekly = pd.concat(frames, ignore_index=True).fillna({"ats_shares": 0.0, "otc_nonats_shares": 0.0})
    otc_weekly["off_exchange_shares"] = otc_weekly["ats_shares"] + otc_weekly["otc_nonats_shares"]

    cons = consolidated_weekly(daily).rename(columns={"ticker": "symbol"})
    weekly = otc_weekly.merge(cons, on=["symbol", "week_start"], how="inner")
    weekly["off_exchange_share"] = weekly["off_exchange_shares"] / weekly["consolidated_shares"]
    weekly["ats_share"] = weekly["ats_shares"] / weekly["consolidated_shares"]
    weekly = weekly.sort_values(["symbol", "week_start"])
    weekly.to_csv(OUT_WEEKLY, index=False)
    print(f"wrote {OUT_WEEKLY} ({len(weekly)} symbol-weeks)")

    # ---- 2. XNAS-only share of volume (project measurement, by year) -------------------------
    cov = pd.read_csv(DATA / "databento_coverage.csv")
    cov = cov[cov["symbol"].isin(SYMBOLS) & cov["year"].between(2022, 2024)]
    xnas_share = cov.groupby("symbol")["median_rth_volume_share_vs_yf"].median()

    # ---- 3. Per-name summary table --------------------------------------------------------------
    rows = []
    for sym in SYMBOLS:
        d_dev = daily[(daily["ticker"] == sym) & daily["date"].between(DEV_START, DEV_END)]
        d_rec = daily[(daily["ticker"] == sym) & daily["date"].between(OTC_START, OTC_END)]
        w_dev = weekly[(weekly["symbol"] == sym) & weekly["week_start"].between(OTC_START, OTC_END)]
        w_post = weekly[(weekly["symbol"] == sym) & (weekly["week_start"] >= POST_START)]
        med_usd_dev = d_dev["dollar_volume"].median()
        med_usd_rec = d_rec["dollar_volume"].median()
        p10_usd_rec = d_rec["dollar_volume"].quantile(0.10)
        row = {
            "symbol": sym,
            "dev_days": len(d_dev),
            "adv_shares_dev_median": d_dev["volume"].median(),
            "adv_usd_dev_median": med_usd_dev,
            "adv_shares_2022_24_median": d_rec["volume"].median(),
            "adv_usd_2022_24_median": med_usd_rec,
            "adv_usd_2022_24_p10": p10_usd_rec,
            "xnas_share_2022_24": xnas_share.get(sym),
            "off_exchange_share_2022_24_median": w_dev["off_exchange_share"].median(),
            "ats_share_2022_24_median": w_dev["ats_share"].median(),
            "off_exchange_weeks_2022_24": len(w_dev),
            "off_exchange_share_post2024_median": w_post["off_exchange_share"].median(),
            "off_exchange_weeks_post2024": len(w_post),
        }
        for lab, usd in SIZES_USD.items():
            row[f"size_{lab}_pct_of_median_adv_2022_24"] = 100.0 * usd / med_usd_rec
            row[f"size_{lab}_pct_of_p10_adv_2022_24"] = 100.0 * usd / p10_usd_rec
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"wrote {OUT_SUMMARY}")

    # ---- 4. Markdown table for the citations doc --------------------------------------------------
    print("\n| Name | Median daily volume 2022-24 (shares / $) | 10th-pct daily $ volume | XNAS-only share of volume | "
          "Off-exchange share (FINRA ATS + non-ATS) | $500k order = % of median $ADV | $1M | $20M |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['symbol']} | {r['adv_shares_2022_24_median']/1e6:.2f}M sh / ${r['adv_usd_2022_24_median']/1e6:.0f}M "
              f"| ${r['adv_usd_2022_24_p10']/1e6:.0f}M | {100*r['xnas_share_2022_24']:.0f}% "
              f"| {100*r['off_exchange_share_2022_24_median']:.0f}% ({r['off_exchange_weeks_2022_24']} wks; "
              f"post-2024: {100*r['off_exchange_share_post2024_median']:.0f}%, {r['off_exchange_weeks_post2024']} wks) "
              f"| {r['size_500k_pct_of_median_adv_2022_24']:.1f}% | {r['size_1M_pct_of_median_adv_2022_24']:.1f}% "
              f"| {r['size_20M_pct_of_median_adv_2022_24']:.0f}% |")


if __name__ == "__main__":
    sys.exit(main())
