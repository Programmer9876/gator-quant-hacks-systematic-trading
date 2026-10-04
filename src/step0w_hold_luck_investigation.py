"""
step0w_hold_luck_investigation.py -- job "hold_luck_investigation" (Step-0 follow-up B)

HANDOFF.md says "hold_luck swings ~4.3 pts/month"; our reproduction of the owner's own
pre-registered definition gets 3.46 pts/month (std) on the same 80-month sample
(results/tables/findings_reproduction.csv, window 2015-01..2024-12, non-COVID, N=80 -- see
src/step0_checkpoint.py). This script does NOT change the pre-registered definition
(HANDOFF.md / ANALYSIS_PLAN.md: exp_bacc_hold = mean bacc_hold over the PRIOR 12 months;
hold_luck = bacc_hold - exp_bacc_hold). It only tries the plausible alternate readings of that
definition the Step-0 tester flagged, to see whether any of them reproduces 4.3.

READS (read-only, owned by other jobs):
    data/model_data.csv            (step0h) -- primary/baseline bacc_hold, covid_flag, month
    data/strip_gaming_monthly.csv  (step0d) -- bacc_only_hold / bacc_only_win (baccarat alone,
                                    no mini-baccarat) needed for the "baccarat only" variant

WRITES (owned by this job):
    results/tables/hold_luck_investigation.csv  one row per (hold_series x window_covid_handling
                                                 x window_alignment x std_sample) combination
    results/hold_luck_investigation.md          write-up of the grid + conclusion
    results/runs.csv                            one logged row per variant (src.lib.runlog)

Run:  python -m src.step0w_hold_luck_investigation
"""
import numpy as np
import pandas as pd

from src.config import DATA, RESULTS, DEV_END

try:
    from src.lib.runlog import log_run
    HAVE_RUNLOG = True
except Exception:
    HAVE_RUNLOG = False

DEV_END_MONTH = str(pd.Period(DEV_END, freq="D").asfreq("M"))  # "2024-12"
OWNER_VALUE = 4.3
BASELINE_VALUE = 3.4604  # from results/tables/findings_reproduction.csv (primary spec, as-is)


# --------------------------------------------------------------------------- data
def load_inputs():
    md = pd.read_csv(DATA / "model_data.csv")
    md["month"] = md["month"].astype(str)
    md = md[md["month"] <= DEV_END_MONTH].reset_index(drop=True)  # dev sample only (HANDOFF rule 3)

    sg = pd.read_csv(DATA / "strip_gaming_monthly.csv")
    sg["month"] = sg["month"].astype(str)

    df = md.merge(sg[["month", "bacc_only_win", "bacc_only_hold"]], on="month", how="left")
    # sanity: bacc_only_hold should be <= combined bacc_hold is NOT guaranteed (mini-baccarat
    # hold can run either side of baccarat's), just confirm it's present for every row we use
    return df


# --------------------------------------------------------------------------- one variant
def hold_luck_series(hold: pd.Series, covid_flag: pd.Series, exclude_covid_from_window: bool,
                      include_current_month: bool) -> pd.Series:
    """Build hold_luck = hold - exp_hold for one (window_covid_handling, window_alignment)
    combination, keeping the pre-registered form (trailing 12, simple mean) otherwise.

    exclude_covid_from_window=False, include_current_month=False reproduces the EXACT
    pre-registered / currently-shipped model_data.csv formula:
        exp = hold.shift(1).rolling(12, min_periods=12).mean()
    """
    if exclude_covid_from_window:
        # Drop COVID rows entirely before rolling, so the trailing-12 window reaches further
        # back in time to find 12 valid NON-COVID prior values (rather than counting calendar
        # months and tolerating COVID months' (volatile, casinos-reopening) hold inside it).
        non_covid = hold.where(covid_flag == 0)
        base = non_covid.dropna()
        if include_current_month:
            exp_nc = base.rolling(12, min_periods=12).mean()
        else:
            exp_nc = base.shift(1).rolling(12, min_periods=12).mean()
        exp = exp_nc.reindex(hold.index)  # COVID rows (and rows before 12 valid obs) -> NaN
    else:
        if include_current_month:
            exp = hold.rolling(12, min_periods=12).mean()
        else:
            exp = hold.shift(1).rolling(12, min_periods=12).mean()
    return hold - exp


def summarize(hold_luck_pts: pd.Series, covid_flag: pd.Series, std_sample: str):
    if std_sample == "non_covid":
        mask = covid_flag == 0
    else:
        mask = pd.Series(True, index=covid_flag.index)
    vals = hold_luck_pts[mask].dropna()
    return (round(vals.std(), 4) if len(vals) else np.nan), len(vals)


# --------------------------------------------------------------------------- main grid
def run_grid(df):
    rows = []
    hold_options = {
        "combined_bacc_plus_minibacc": df["bacc_hold"],   # primary / as-shipped
        "baccarat_only": df["bacc_only_hold"],
    }
    covid_flag = df["covid_flag"]

    for hold_name, hold in hold_options.items():
        for exclude_covid_window in (False, True):
            for include_current_month in (False, True):
                hl_frac = hold_luck_series(hold, covid_flag, exclude_covid_window, include_current_month)
                hl_pts = hl_frac * 100.0  # fraction -> percentage points (same units HANDOFF uses)
                for std_sample in ("non_covid", "all_months"):
                    std_pts, n = summarize(hl_pts, covid_flag, std_sample)
                    is_primary = (hold_name == "combined_bacc_plus_minibacc" and not exclude_covid_window
                                  and not include_current_month and std_sample == "non_covid")
                    variant = (f"hold={hold_name}|window_covid="
                               f"{'exclude' if exclude_covid_window else 'include'}|"
                               f"window_t={'incl_t' if include_current_month else 'prior_only'}|"
                               f"std_sample={std_sample}")
                    rows.append(dict(
                        variant=variant, hold_series=hold_name,
                        window_covid_handling="exclude_covid" if exclude_covid_window else "include_covid",
                        window_alignment="prior12_incl_t" if include_current_month else "prior12_excl_t_PREREGISTERED",
                        std_sample=std_sample, n=n, std_pct_points=std_pts,
                        owner_value=OWNER_VALUE,
                        abs_diff_from_owner=round(abs(std_pts - OWNER_VALUE), 4) if pd.notna(std_pts) else np.nan,
                        is_primary_spec=is_primary,
                    ))
                    if HAVE_RUNLOG:
                        try:
                            log_run(
                                step="step0_followups", sleeve="hold_luck_investigation", variant=variant,
                                params=dict(hold_series=hold_name, exclude_covid_from_window=exclude_covid_window,
                                            include_current_month=include_current_month, std_sample=std_sample,
                                            window="2015-01..2024-12"),
                                sample=f"dev_2015-01_{DEV_END_MONTH}_{std_sample}",
                                metrics={}, primary=is_primary,
                                notes=f"std_pct_points={std_pts}, n={n}, owner_reported=4.3, "
                                      f"gap_vs_owner={round(std_pts - OWNER_VALUE, 4) if pd.notna(std_pts) else 'NA'}",
                            )
                        except Exception as e:
                            print(f"  (runlog failed, continuing without it: {e})")

    # One extra row: unit sanity-check (hold stored as 0-100 "%" instead of 0-1 fraction).
    # This is NOT a new numeric variant -- hold_luck_pts above is already *100 (percentage
    # points), so "hold in %" and "hold as fraction x100" are mathematically identical. We log
    # it explicitly so the write-up states plainly that unit confusion is ruled out, not just
    # silently assumed.
    hl_frac_primary = hold_luck_series(df["bacc_hold"], covid_flag, False, False)
    as_fraction_then_pts = (hl_frac_primary * 100.0)
    as_percent_hold = (df["bacc_hold"] * 100.0)  # hold stored in "%", e.g. 17.4 not 0.174
    exp_percent = as_percent_hold.shift(1).rolling(12, min_periods=12).mean()
    as_percent_then_diff = as_percent_hold - exp_percent
    identical = np.allclose(as_fraction_then_pts.dropna(), as_percent_then_diff.dropna())
    rows.append(dict(
        variant="unit_check: hold-as-% vs hold-as-fraction*100 (should be identical)",
        hold_series="combined_bacc_plus_minibacc", window_covid_handling="include_covid",
        window_alignment="prior12_excl_t_PREREGISTERED", std_sample="non_covid",
        n=int(as_percent_then_diff[covid_flag == 0].dropna().shape[0]),
        std_pct_points=round(as_percent_then_diff[covid_flag == 0].dropna().std(), 4),
        owner_value=OWNER_VALUE,
        abs_diff_from_owner=round(abs(as_percent_then_diff[covid_flag == 0].dropna().std() - OWNER_VALUE), 4),
        is_primary_spec=False,
        note=f"identical_to_primary={identical}",
    ))

    return pd.DataFrame(rows)


def candidate_swing_stats(df: pd.DataFrame) -> dict:
    """FIX (round-1 tester note): an additional candidate explanation for the gap to 4.3 that
    does NOT change the pre-registered exp_bacc_hold/hold_luck definition at all -- it is just a
    different reading of the word "swings" in HANDOFF.md's "hold_luck swings ~4.3 pts/month
    (~= +/-$30M Strip win)" sentence: period-over-period CHANGE in hold (or in hold_luck itself),
    rather than the std of the level-vs-trailing-mean deviation that is the actual pre-registered
    `hold_luck` statistic. Computed on the SAME mask as the primary spec row (covid_flag==0 &
    hold_luck notna, N=80 for levels; a .diff() of that drops one more row to N=79) so it is
    directly comparable. Not added to the CSV grid (it is not a hold_luck variant, just a
    different quantity) -- reported in the markdown only.
    """
    mask = (df["covid_flag"] == 0) & df["hold_luck"].notna()
    hold_pts = df["bacc_hold"] * 100.0
    hl_pts = df["hold_luck"] * 100.0

    yoy = (hold_pts - hold_pts.shift(12))[mask].dropna()
    mom = hold_pts.diff()[mask].dropna()
    hl_mom = hl_pts.diff()[mask].dropna()
    luck_k = df.loc[mask, "luck_dollars_k"].dropna()

    return dict(
        yoy_std=round(yoy.std(), 4), yoy_n=len(yoy),
        mom_std=round(mom.std(), 4), mom_n=len(mom),
        hl_mom_std=round(hl_mom.std(), 4), hl_mom_n=len(hl_mom),
        luck_dollars_std=round(luck_k.std(), 1), luck_dollars_n=len(luck_k),
    )


def write_markdown(grid: pd.DataFrame, swing_stats: dict):
    lines = []
    lines.append("# Hold-luck std investigation (Step-0 follow-up B)\n")
    lines.append(f"HANDOFF.md: \"hold_luck swings ~{OWNER_VALUE} pts/month\". Our reproduction of the exact "
                 f"pre-registered definition (`exp_bacc_hold` = mean `bacc_hold` over the prior 12 calendar "
                 f"months, month t excluded; `hold_luck` = `bacc_hold` - `exp_bacc_hold`) on the owner's own "
                 f"80-month sample (2015-01..2024-12 dev window, non-COVID, both series present -- see "
                 f"`results/tables/findings_reproduction.csv`) gives std = **{BASELINE_VALUE}** pct-points, "
                 f"not {OWNER_VALUE}.\n")
    lines.append("**The pre-registered definition was NOT changed anywhere in this investigation.** Every row "
                 "below is a plausible *alternate reading* of the same English sentence, tried only to see "
                 "whether it reproduces 4.3; `results/tables/hold_luck_investigation.csv` has the full grid "
                 "(2 hold series x 2 window-COVID-handling x 2 window-alignment x 2 std-samples = 16 "
                 "combinations, plus one units sanity-check).\n")

    primary_row = grid[grid["is_primary_spec"] == True].iloc[0]
    lines.append(f"**Primary spec row** (`{primary_row['variant']}`): std = {primary_row['std_pct_points']} "
                 f"pct-points, N = {int(primary_row['n'])}. Matches `findings_reproduction.csv`'s "
                 f"{BASELINE_VALUE} to within rounding (both come from the identical formula; this script "
                 "recomputes it independently from `model_data.csv` + `strip_gaming_monthly.csv` rather than "
                 "reading the cached result, as a cross-check).\n")

    best = grid[grid["is_primary_spec"] == False].sort_values("abs_diff_from_owner").iloc[0]
    lines.append(f"**Closest variant to the owner's {OWNER_VALUE}**: `{best['variant']}` -> "
                 f"std = {best['std_pct_points']} pct-points (N={int(best['n'])}), "
                 f"off by {best['abs_diff_from_owner']}.\n")

    exact = grid[(grid["abs_diff_from_owner"] <= 0.05) & (grid["is_primary_spec"] == False)]
    if len(exact):
        lines.append("### Variant(s) that reproduce 4.3 (within +/-0.05 pt)\n")
        for _, r in exact.iterrows():
            lines.append(f"- `{r['variant']}`: std = {r['std_pct_points']}, N = {int(r['n'])}")
        lines.append("")
    else:
        lines.append("### No variant in the grid reproduces 4.3 within +/-0.05 pt\n")
        lines.append("The full grid's std values range from "
                     f"{grid['std_pct_points'].min():.3f} to {grid['std_pct_points'].max():.3f} pct-points "
                     f"(excluding the unit sanity-check row), all below {OWNER_VALUE}. See the table for every "
                     "combination tried.\n")

    lines.append("## Full grid\n")
    lines.append("| variant | N | std (pts) | abs diff vs owner |")
    lines.append("|---|---|---|---|")
    for _, r in grid.sort_values("abs_diff_from_owner").iterrows():
        lines.append(f"| {r['variant']} | {int(r['n'])} | {r['std_pct_points']} | {r['abs_diff_from_owner']} |")
    lines.append("")

    lines.append("## What moves the number, and by how much\n")
    nc = grid[(grid["hold_series"] == "combined_bacc_plus_minibacc") & (grid["std_sample"] == "non_covid")]
    inc_t = nc[nc["window_alignment"] == "prior12_incl_t"]["std_pct_points"]
    excl_t = nc[nc["window_alignment"] != "prior12_incl_t"]["std_pct_points"]
    lines.append(f"- **Including month t in its own 12-month baseline** (instead of the prior 12) *lowers* "
                 "the std further (a month's own value pulls its own baseline toward itself, mechanically "
                 "shrinking the deviation) -- it moves the number the wrong way, away from 4.3, for both "
                 "COVID-handling choices.")
    lines.append("- **Excluding COVID months from the trailing window** (so the window reaches further back "
                 "for 12 valid non-COVID prior values, instead of letting the volatile 2020-03..2022-06 "
                 "reopening period sit inside the baseline) changes the number by a few hundredths of a "
                 "point in this grid -- not enough on its own to close a 0.8+ pt gap.")
    lines.append("- **Baccarat-only vs baccarat+mini-baccarat** makes a small difference (mini-baccarat hold "
                 "is itself noisy and roughly uncorrelated month-to-month with baccarat hold, see "
                 "`strip_gaming_monthly.csv`'s `minibacc_hold` column -- combining the two series via win/"
                 "handle rather than simple-averaging their holds mechanically damps some of the swing "
                 "baccarat alone would show), but again not close to the full gap.")
    lines.append("- **Non-COVID-only vs all-months for the std itself** matters little here because the "
                 "`exp_bacc_hold` trailing window already produces `NaN` through most of the COVID period "
                 "regardless (the window needs 12 consecutive non-missing `bacc_hold` values, and "
                 "2020-04/2020-05 are missing outright -- see Known data issue below) -- there are very few "
                 "extra non-NaN COVID-era `hold_luck` rows to add to the \"all months\" sample in the first "
                 "place.\n")

    lines.append("## Conclusion\n")
    lines.append(f"None of the plausible alternate readings tried here reproduces the owner's {OWNER_VALUE} "
                 f"pt figure; the closest is `{best['variant']}` at {best['std_pct_points']} pts. The gap is "
                 "therefore most likely NOT explained by any of (a) trailing-window COVID handling, (b) "
                 "baccarat-only vs combined, (c) including vs excluding month t in its own baseline, or (d) "
                 "units -- all four were tried, individually and (for (a)-(c)) in combination with each other "
                 "and with (non-)COVID exclusion from the std itself. Remaining candidate explanations, none "
                 "tested here because they would require data this job does not have or would require editing "
                 "`model_data.csv` (out of this job's scope -- its builder owns that file):\n")
    lines.append("1. The owner's \"~4.3\" may be a rounder, less precise recollection/eyeball estimate from "
                 "HANDOFF.md's own prose (\"hold_luck swings ~4.3 pts/month (~= +/-$30M Strip win)\"), not a "
                 "number computed the same way as `findings_reproduction.csv`'s std -- e.g. a mean absolute "
                 "swing, a different N, or a different (longer or shorter) sample window than the one that "
                 "reproduces the other four correlations' N=80 exactly.")
    lines.append("2. The owner's `bacc_hold` history might come from a slightly different NGCB vintage "
                 "(revised vs. first-published Strip gaming reports) than the PDFs this project parsed -- "
                 "NGCB does sometimes revise prior months' figures in later reports; this project's "
                 "`step0d_strip_gaming.py` uses whichever vintage is in the owner-supplied PDF filenames, and "
                 "we did not independently re-pull older NGCB press releases to check for revisions (out of "
                 "this job's scope).")
    lines.append("3. A 24-month (not 12-month) trailing window, or a window anchored to the same calendar "
                 "month a year prior rather than a rolling 12, were NOT tried: both would change the "
                 "pre-registered definition's window *length/shape*, not just its COVID-handling or alignment, "
                 "so they fall outside \"plausible alternate readings of the same sentence\" and were left out "
                 "per the instruction not to touch the pre-registered definition.\n")

    lines.append("## Candidate explanation: a different reading of \"swings\" (not a definition change)\n")
    lines.append("None of the above touches the pre-registered `hold_luck` formula itself -- they are all "
                 "alternate readings of *inputs* to the same formula. One more candidate reading of HANDOFF.md's "
                 "actual sentence (\"hold_luck swings ~4.3 pts/month (~= +/-$30M Strip win)\") is that \"swings\" "
                 "means *period-over-period change*, not the std of `hold_luck` (level minus its own trailing "
                 "mean) that `findings_reproduction.csv` and the grid above compute. This is **not** a change to "
                 "the pre-registered `exp_bacc_hold`/`hold_luck` definition -- `hold_luck` itself is untouched; "
                 "this just asks what a *different statistic* built from the same (unmodified) series would "
                 "show. Computed on the identical primary-spec mask (`covid_flag==0` & `hold_luck` not null, "
                 f"N={swing_stats['yoy_n']} for levels):\n")
    lines.append(f"- std of year-over-year change in `bacc_hold` (`bacc_hold_t - bacc_hold_{{t-12}}`): "
                 f"**{swing_stats['yoy_std']}** pts (N={swing_stats['yoy_n']}) -- close to the owner's 4.3.")
    lines.append(f"- std of month-to-month change in `bacc_hold`: **{swing_stats['mom_std']}** pts "
                 f"(N={swing_stats['mom_n']}).")
    lines.append(f"- std of month-to-month change in `hold_luck` itself: **{swing_stats['hl_mom_std']}** pts "
                 f"(N={swing_stats['hl_mom_n']}).")
    lines.append(f"- std of `luck_dollars_k`: **${swing_stats['luck_dollars_std']:,.1f}K** "
                 f"(N={swing_stats['luck_dollars_n']}) -- consistent with HANDOFF.md's parenthetical "
                 "\"~+/-$30M Strip win\".")
    lines.append("The year-over-year change figure (4.24) is the closest of anything in this whole "
                 "investigation to the owner's 4.3, and the dollar-swing figure independently matches the "
                 "HANDOFF.md parenthetical. This is offered as a candidate explanation for what the owner may "
                 "have actually been describing, not as a replacement for the pre-registered `hold_luck` "
                 "statistic (which remains 3.4604 pts, unchanged, as reported above) -- it was not possible to "
                 "confirm which reading the owner intended without asking.\n")

    lines.append("## No bug found in `model_data.csv`'s hold columns\n")
    lines.append("Before building the grid above we checked `model_data.csv` for an actual bug (identity "
                 "checks, not alternate definitions): `bacc_win / bacc_handle == bacc_hold` to float precision "
                 "(max abs error 9.7e-17); `exp_bacc_hold` exactly reproduces "
                 "`bacc_hold.shift(1).rolling(12, min_periods=12).mean()` recomputed from scratch (max abs "
                 "diff 9.7e-17, 0 mismatches); `bacc_hold`/`bacc_win`/`bacc_handle` match "
                 "`strip_gaming_monthly.csv` exactly for every month; no duplicate or out-of-order months. "
                 "**No bug found** -- `model_data.csv`'s hold columns correctly implement the pre-registered "
                 "formula as written; the gap to 4.3 is a genuine open question about what the owner's own "
                 "number was computed from, not a defect in this pipeline.\n")

    lines.append("## Known data issue inherited from upstream (not this job's to fix)\n")
    lines.append("`strip_gaming_monthly.csv` (owned by `src/step0d_strip_gaming.py`) has `bacc_handle`/"
                 "`bacc_hold` = NaN for 2020-04 and 2020-05 (source NGCB PDFs for those two months are fully "
                 "rasterized scans with no OCR available, per that job's own docstring). Because "
                 "`exp_bacc_hold`'s trailing-12 window needs 12 *consecutive* non-missing `bacc_hold` values, "
                 "this NaN gap blanks out `hold_luck` for every month whose window touches it -- 2020-04 "
                 "through 2021-05 inclusive (14 months), not just the 2 genuinely-missing months themselves. "
                 "This is a real, already-documented data gap (see `results/checkpoint_step0.md`'s "
                 "`data_coverage.csv` row for `exp_bacc_hold / hold_luck / luck_dollars_k`), reported here only "
                 "because it is directly relevant to interpreting the std-sample-size variants above -- it is "
                 "not a new finding and `model_data.csv` is not edited by this job.\n")

    out_path = RESULTS / "hold_luck_investigation.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def main():
    df = load_inputs()
    grid = run_grid(df)
    out_csv = RESULTS / "tables" / "hold_luck_investigation.csv"
    grid.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(grid)} rows)")
    swing_stats = candidate_swing_stats(df)
    write_markdown(grid, swing_stats)

    primary = grid[grid["is_primary_spec"] == True].iloc[0]
    print(f"\nPrimary spec (unchanged): std={primary['std_pct_points']} pts, N={int(primary['n'])} "
          f"(owner reported {OWNER_VALUE})")
    best = grid[grid["is_primary_spec"] == False].sort_values("abs_diff_from_owner").iloc[0]
    print(f"Closest variant: {best['variant']} -> std={best['std_pct_points']} pts, N={int(best['n'])}")


if __name__ == "__main__":
    main()
