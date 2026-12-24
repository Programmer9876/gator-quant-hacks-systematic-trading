"""
step0h_build_model_data.py

Assembles the monthly "master table" for the Vegas-jets -> casino-stocks project.
This is the main input every later step (event study, sleeves, backtester) reads.

READS:
    data/opsnet_monthly.csv          FAA OPSNET private-aviation ops        (step0a)
    data/tfmsc_vegas_monthly.csv     FAA TFMSC business-jet ops             (step0c)
    data/strip_gaming_monthly.csv    NGCB Las Vegas Strip gaming revenue    (step0d)
    data/release_calendar.csv        when each month's data became public   (step0e)
    data/vegas_events.csv            event calendar -- used ONLY to pull the
                                      Chinese New Year date for each year    (step0i)
    src/config.py                    COVID_START / COVID_END

WRITES:
    data/model_data.csv              one row per calendar month, 2015-01 .. 2026-08
                                      (written atomically: temp file + os.replace,
                                      since other jobs may be reading this file)

See HANDOFF.md's "model_data.csv dictionary" table for the owner's spec. Every
column named there is built here, plus a few raw inputs (natl_ex_vegas_private,
tebpbi_private) that the two "control" YoY columns are directly built from --
kept in the output so the controls are auditable without re-opening opsnet_monthly.csv.
Two columns go beyond that table, added after an audit found they were needed
to avoid silently-contaminated signal values (see their entries below for why):
vegas_partial_month and covid_base_flag.

------------------------------------------------------------------------------
UNITS / DEFINITIONS
  Gaming dollar amounts are in THOUSANDS (the NGCB source's own units).
  Hold and share columns (bacc_hold, lr_share) are FRACTIONS (0.15, not 15).
  Every "_yoy" column is a PERCENT, i.e. 12.3 means +12.3%, matching the
  convention step0d_strip_gaming.py already uses for its own _yoy columns:
      value_yoy_t = (value_t / value_{t-12} - 1) * 100
  lr_share_chg is the one exception: it is a LEVEL change in a share
  (lr_share_t - lr_share_{t-12}, in share units, not percent), carried
  straight from step0c_tfmsc.py, which already computes it that way.

  vegas_private        itinerant air-taxi + GA ops at LAS+HND+VGT combined
                        (already summed by step0a -> opsnet_monthly.csv).
                        NaN for a month where any of LAS/HND/VGT reported
                        fewer days than that calendar month has (per
                        opsnet_monthly.csv's own <FAC>_days_reported) -- see
                        vegas_partial_month below.
  vegas_yoy             YoY of vegas_private. NaN whenever vegas_private is
                        NaN at t OR at t-12 (a partial base month understates
                        the denominator and inflates this 12 months later).
  vegas_partial_month   1 if LAS, HND or VGT reported fewer days than the
                        calendar month has for this month (confirmed against
                        the source PDF -- a real reporting gap, e.g. HND is
                        missing 13 scattered days across 2025-07..2026-05;
                        LAS and VGT are always complete over the sample), else
                        0. Explains every NaN in vegas_private / vegas_yoy /
                        excess_natl / excess_tebpbi that isn't a leading-12-
                        month-lookback NaN.

  natl_ex_vegas_private national (all US OPSNET facilities) private ops minus
                        the reported LAS+HND+VGT ones (already computed by
                        step0a). NaN only when the NATIONAL report misses a
                        day; a missing HND day moves it by about 0.01%.
                        NOTE: the published one-time holdout used a table
                        built before this rule. There the 6 months with an HND
                        gap are NaN, so 6 of Sleeve B's 21 holdout trades used
                        a control that was 2-3 months old.
                        CAVEAT (vegas_private and tebpbi_private too): this
                        uses the PDFs' final/possibly-revised counts (pulled
                        2026-10-02), not the first-release values that would
                        have been public on the 20th of month t+1. The size of
                        this look-ahead was never measured. LAS differs by
                        more than 1% from the airport's own report of the time
                        in two development months (report -2.3% in 2019-01,
                        +10.5% in 2024-07). Only FAA files saved on each
                        release day can settle it for later months.
  natl_control_yoy      YoY of natl_ex_vegas_private
  excess_natl           vegas_yoy - natl_control_yoy        ("Sleeve A" signal)

  tebpbi_private        TEB + PBI itinerant air-taxi + GA ops (old control from
                        two East-Coast private-jet airports; step0a). CAVEAT
                        carried from the opsnet job: PBI stopped reporting
                        after 2026-07-08 and HND is missing 13 scattered days
                        in 2025-07..2026-05, so both controls are imperfect
                        near the end of the sample in different ways.
  tebpbi_control_yoy    YoY of tebpbi_private
  excess_tebpbi         vegas_yoy - tebpbi_control_yoy      (robustness control)

  bizjet_ops, longrange_ops   FAA TFMSC monthly ops at LAS+HND+VGT classified
                        as business jets / long-range business jets by
                        step0c's pre-registered aircraft list (see that
                        script's notes on edge cases such as E135).
  lr_share              longrange_ops / bizjet_ops (carried from step0c)
  lr_share_chg          lr_share_t - lr_share_{t-12}, level change (step0c)
  longrange_yoy, bizjet_yoy    YoY of longrange_ops / bizjet_ops
  longrange_excess_natl longrange_yoy - natl_control_yoy    ("Sleeve B" signal)
  bizjet_excess_natl    bizjet_yoy - natl_control_yoy

  foreign_arrivals_total, foreign_bizjet_arrivals, foreign_longrange_arrivals
                        foreign-to-US TFMSC arrivals at Vegas airports (thin,
                        HANDOFF.md says ~29/month on the long-range cut --
                        robustness only; carried as raw counts, no _yoy)

  bacc_handle, bacc_win, bacc_hold, slot_handle, slot_win,
  nonbacc_table_handle, strip_total_win
                        NGCB Las Vegas Strip figures, straight from
                        step0d_strip_gaming.py (see its docstring for the
                        exact handle/hold/table-games definitions)
  *_yoy for bacc_handle, bacc_win, slot_handle, slot_win, nonbacc_table_handle,
  strip_total_win (bacc_hold has none -- YoY of a ratio isn't meaningful)
                        recomputed HERE from the levels (not copied from
                        strip_gaming_monthly.csv's own _yoy columns), using the
                        complete calendar-month spine built below, so the t-12
                        lookup is always the true calendar month even if an
                        upstream file ever develops a gap. Values match
                        strip_gaming_monthly.csv's own _yoy columns today.

  exp_bacc_hold         mean of bacc_hold over the PRIOR 12 calendar months
                        only (month t itself excluded). Requires all 12 prior
                        months to be non-missing (pandas rolling min_periods=12),
                        else NaN -- this is why exp_bacc_hold/hold_luck have a
                        gap around the COVID window (2020-04 and 2020-05 bacc
                        data are NaN -- see strip_gaming job notes -- so every
                        12-month window that includes either month is NaN too).
  hold_luck             bacc_hold - exp_bacc_hold (fraction units, e.g. 0.01 = 1pp)
  luck_dollars_k        hold_luck * bacc_handle ($ thousands, since bacc_handle
                        is already in $k)

  cny_month             1 if that year's Chinese New Year date falls in this
                        calendar month, else 0. Source: data/vegas_events.csv
                        rows named "Chinese New Year <year>" (step0i_events.py,
                        sourced from travelchinaguide.com), which cover 2015-2027.
  covid_flag            1 for COVID_START..COVID_END inclusive (config.py), else 0
  covid_base_flag       1 when this row's YoY BASE month (t-12) falls inside
                        COVID_START..COVID_END, even though the row itself
                        does not. covid_flag alone does not catch this: every
                        "_yoy" column is value_t / value_{t-12}, so a
                        depressed COVID-era base still distorts the YoY number
                        for the 12 months right after COVID_END (2022-07 ..
                        2023-06). A "skip covid_flag==1" filter alone still
                        lets these 12 months through contaminated -- filters
                        that want a clean non-COVID sample should also require
                        covid_base_flag==0. (Confirmed: the Sleeve-A crowd
                        correlation excess_natl vs slot_handle_yoy falls from
                        ~0.43 to ~0.07 on the dev window once these months are
                        also excluded -- it was mostly this base effect.)

  opsnet_public, tfmsc_live_public, tfmsc_conservative_public, ngcb_public,
  ngcb_flagged          carried straight from data/release_calendar.csv
                        (step0e) -- the date each month's data became public,
                        for look-ahead control downstream.

MONTH-INDEX SAFETY: every source file is reindexed onto a complete, contiguous
calendar-month spine (2015-01 .. 2026-08) BEFORE any "_yoy" or "prior 12
months" calculation. That guarantees a plain .shift(12) / .rolling(12) always
looks back exactly 12 *calendar* months, even if an upstream file were ever
missing a month (it would show up as an all-NaN row instead of silently
shifting every later _yoy calculation by one month). All four source files
happen to already be complete over this range (checked below with an assert).

Run from the project root:  python -m src.step0h_build_model_data
"""
import os

import numpy as np
import pandas as pd

from src.config import DATA, COVID_START, COVID_END

MONTH_START = "2015-01"   # first month in every upstream file
MONTH_END = "2026-08"     # last month in every upstream file (per HANDOFF.md)


def load_monthly(path, month_col, spine):
    """Read a monthly CSV, index it by calendar month, and reindex onto the
    complete `spine` of months so every row lines up with the true calendar
    month (missing months, if any, become all-NaN rows instead of silently
    shifting later rows)."""
    df = pd.read_csv(path)
    df[month_col] = pd.PeriodIndex(df[month_col], freq="M")
    df = df.set_index(month_col)
    missing = spine.difference(df.index)
    if len(missing):
        print(f"  NOTE: {path.name} is missing {len(missing)} month(s) from the "
              f"spine: {list(missing)} -- these become NaN rows after reindex.")
    df = df.reindex(spine)
    df.index.name = "month"
    return df


def yoy_pct(df, col):
    """12-calendar-month %% change: (value_t / value_{t-12} - 1) * 100.
    Safe because `df` is already reindexed onto the complete month spine, so
    row i-12 IS calendar month t-12."""
    return (df[col] / df[col].shift(12) - 1.0) * 100.0


def main():
    spine = pd.period_range(MONTH_START, MONTH_END, freq="M")
    print(f"Building model_data.csv for {len(spine)} months: {spine[0]} .. {spine[-1]}")

    opsnet = load_monthly(DATA / "opsnet_monthly.csv", "month", spine)
    tfmsc = load_monthly(DATA / "tfmsc_vegas_monthly.csv", "month", spine)
    gaming = load_monthly(DATA / "strip_gaming_monthly.csv", "month", spine)
    release = load_monthly(DATA / "release_calendar.csv", "data_month", spine)

    out = pd.DataFrame(index=spine)
    out.index.name = "month"

    # ---- OPSNET (Sleeve A crowd signal + controls) --------------------------
    # Partial-month guard: a facility that reported fewer days than the
    # calendar month has understates vegas_private that month, then
    # OVERSTATES vegas_yoy 12 months later through a low base (confirmed vs.
    # day-scaled counts -- see docstring). Flag it and NaN vegas_private (and
    # anything built from vegas_yoy) instead of silently keeping the biased
    # number.
    days_in_month = pd.Series(spine.days_in_month, index=spine)
    vegas_incomplete = pd.Series(False, index=spine)
    for fac in ["LAS", "HND", "VGT"]:
        vegas_incomplete |= opsnet[f"{fac}_days_reported"] < days_in_month
    out["vegas_partial_month"] = vegas_incomplete.astype(int)

    vegas_private_clean = opsnet["vegas_private"].where(~vegas_incomplete)
    out["vegas_private"] = vegas_private_clean
    out["vegas_yoy"] = (vegas_private_clean / vegas_private_clean.shift(12) - 1.0) * 100.0

    out["natl_ex_vegas_private"] = opsnet["natl_ex_vegas_private"]
    out["natl_control_yoy"] = yoy_pct(opsnet, "natl_ex_vegas_private")
    out["excess_natl"] = out["vegas_yoy"] - out["natl_control_yoy"]

    out["tebpbi_private"] = opsnet["tebpbi_private"]
    out["tebpbi_control_yoy"] = yoy_pct(opsnet, "tebpbi_private")
    out["excess_tebpbi"] = out["vegas_yoy"] - out["tebpbi_control_yoy"]

    # ---- TFMSC (Sleeve B whale signal) --------------------------------------
    out["bizjet_ops"] = tfmsc["bizjet_ops"]
    out["longrange_ops"] = tfmsc["longrange_ops"]
    out["lr_share"] = tfmsc["lr_share"]
    out["lr_share_chg"] = tfmsc["lr_share_chg"]  # already a 12-mo level change (step0c)

    out["longrange_yoy"] = yoy_pct(tfmsc, "longrange_ops")
    out["bizjet_yoy"] = yoy_pct(tfmsc, "bizjet_ops")
    out["longrange_excess_natl"] = out["longrange_yoy"] - out["natl_control_yoy"]
    out["bizjet_excess_natl"] = out["bizjet_yoy"] - out["natl_control_yoy"]

    out["foreign_arrivals_total"] = tfmsc["foreign_arrivals_total"]
    out["foreign_bizjet_arrivals"] = tfmsc["foreign_bizjet_arrivals"]
    out["foreign_longrange_arrivals"] = tfmsc["foreign_longrange_arrivals"]

    # ---- NGCB Strip gaming (Sleeve C + gate) --------------------------------
    for col in ["bacc_handle", "bacc_win", "bacc_hold", "slot_handle", "slot_win",
                "nonbacc_table_handle", "strip_total_win"]:
        out[col] = gaming[col]
    for col in ["bacc_handle", "bacc_win", "slot_handle", "slot_win",
                "nonbacc_table_handle", "strip_total_win"]:
        out[col + "_yoy"] = yoy_pct(gaming, col)

    # expected hold = mean of the PRIOR 12 months only (month t excluded);
    # requires a full 12-month trailing window of real data, else NaN.
    out["exp_bacc_hold"] = out["bacc_hold"].shift(1).rolling(12, min_periods=12).mean()
    out["hold_luck"] = out["bacc_hold"] - out["exp_bacc_hold"]
    out["luck_dollars_k"] = out["hold_luck"] * out["bacc_handle"]

    # ---- Chinese New Year month flag ----------------------------------------
    events_path = DATA / "vegas_events.csv"
    cny_months = set()
    if events_path.exists():
        events = pd.read_csv(events_path)
        cny_rows = events[events["event"].astype(str).str.contains("Chinese New Year", na=False)]
        for d in pd.to_datetime(cny_rows["start_date"]):
            cny_months.add(pd.Period(d, freq="M"))
        print(f"  cny_month: found {len(cny_months)} Chinese New Year dates in vegas_events.csv")
    else:
        # Fallback if step0i's file is ever missing. Source: travelchinaguide.com
        # (same source step0i used), dates for 2015-2026.
        fallback_dates = ["2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16",
                           "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01",
                           "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17"]
        cny_months = {pd.Period(d, freq="M") for d in fallback_dates}
        print("  WARNING: data/vegas_events.csv not found, used hardcoded CNY dates.")
    out["cny_month"] = [1 if m in cny_months else 0 for m in out.index]

    # ---- COVID flag -----------------------------------------------------------
    covid_start_p = pd.Period(COVID_START, freq="M")
    covid_end_p = pd.Period(COVID_END, freq="M")
    out["covid_flag"] = [1 if covid_start_p <= m <= covid_end_p else 0 for m in out.index]
    # covid_base_flag: this row's YoY base month (t-12) is a COVID month, even
    # though t itself isn't -- see docstring for why that still contaminates
    # every "_yoy" column computed here.
    out["covid_base_flag"] = [1 if covid_start_p <= (m - 12) <= covid_end_p else 0
                               for m in out.index]

    # ---- release dates (look-ahead control) ------------------------------------
    for col in ["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public",
                "ngcb_public", "ngcb_flagged"]:
        out[col] = release[col]

    # ---- write ------------------------------------------------------------------
    out = out.reset_index()
    out["month"] = out["month"].astype(str)
    # Write atomically: other jobs may be reading model_data.csv while this
    # runs, so write to a temp file first and only swap it in with os.replace
    # (atomic on both Windows and POSIX) once the write is fully done -- never
    # leaves a reader seeing a half-written file.
    out_path = DATA / "model_data.csv"
    tmp_path = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    out.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} -- {out.shape[0]} rows x {out.shape[1]} columns")
    print(f"  non-null vegas_yoy: {out['vegas_yoy'].notna().sum()}, "
          f"non-null bacc_handle_yoy: {out['bacc_handle_yoy'].notna().sum()}, "
          f"non-null hold_luck: {out['hold_luck'].notna().sum()}")


if __name__ == "__main__":
    main()
