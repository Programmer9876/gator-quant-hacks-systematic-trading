# Step 0 — data build

**Bottom line:** `data/model_data.csv` (140 months, 2015-01..2026-08) is built, checkpointed, and
reproduces the owner's 5 reference correlations within about 0.03–0.06 on the N=80 non-COVID
development window. A follow-up round fixed one blocking look-ahead bug (a macro release date). An
independent eyes-on-the-PDF check found **zero parser bugs** in the FAA OPSNET/TFMSC parsers.

## What was built

| Output | Rows x cols | Script | Column dictionary |
|---|---|---|---|
| `data/model_data.csv` | 140 x 45 | `src/step0h_build_model_data.py` | [`../data/model_data.md`](../data/model_data.md) |
| `data/factors_monthly.csv` + `data/factor_catalog.csv` | 142 x 391 / 195 rows | `src/step0u_factor_library.py` | [`../data/factor_library.md`](../data/factor_library.md) |

Full coverage detail: [`../../results/checkpoint_step0.md`](../../results/checkpoint_step0.md) and
`results/tables/data_coverage.csv` (41 rows).

## Findings reproduction (the owner's "findings so far" check)

`results/tables/findings_reproduction.csv`, N=80 non-COVID months, 2015-01..2024-12 (the window that
reproduces exactly — the 2016-03 start the task prompt hinted at gives N=78 instead and was not
needed):

| Signal | Target | Owner's number | Rebuilt number | N |
|---|---|---:|---:|---:|
| `excess_natl` | `slot_handle_yoy` | 0.46 | 0.4263 | 80 |
| `excess_natl` | `bacc_handle_yoy` | 0.08 | 0.0517 | 80 |
| `longrange_excess_natl` | `bacc_handle_yoy` | 0.45 | 0.4168 | 80 |
| `lr_share_chg` | `bacc_handle_yoy` | 0.46 | 0.3988 | 80 |
| `longrange_excess_natl` | `slot_handle_yoy` | 0.0 | 0.0502 | 80 |
| `hold_luck` | std, pct points | 4.3 | 3.4604 | 80 |

All five correlations match the owner's sign and sit within about 0.03–0.06 of the owner's point
estimate. `hold_luck`'s standard deviation is in the same ballpark as 4.3 but noticeably lower
(3.46) — not reconciled further (see
[`../../results/hold_luck_investigation.md`](../../results/hold_luck_investigation.md) for the
candidate explanations tried).

## Step 0 follow-up fix: UMCSENT release-lag look-ahead (blocking, now fixed)

**Bug:** `src/step0f_market_data.py` assumed FRED's `UMCSENT` (University of Michigan final
consumer-sentiment reading) became public 31 days after the start of the observation month. UMich's
final reading is actually released at 10:00 ET on a Friday that can land as late as the first Friday
of month t+1 — up to +32 days. Two development-sample months were confirmed look-ahead (the assumed
public date was one day *before* the real release):

| Month | Old assumed public date | Real release | Source |
|---|---|---|---|
| 2019-07 | 2019-08-01 | 2019-08-02 | CNBC, "US consumer sentiment July 2019 final," JSON-LD `datePublished` 2019-08-02T14:01:58Z |
| 2024-01 | 2024-02-01 | 2024-02-02 | Bloomberg, "US Consumer Sentiment Increases Sharply at Start of 2024" |

**Fix:** `release_lag_days_assumed` for `UMCSENT` raised from 31 to 33 days. A full ALFRED
first-release scan of every 2015+ `UMCSENT` observation (cached at
`data/raw/tester2_alfred_first_release_UMCSENT.csv`, excluding one documented Mar-2018
FRED-ingestion outlier) confirms 32 days is the worst observed first-release lag, so 33 gives a
1-day buffer and lands strictly after the release day in every case checked.

**Verified directly** in the rebuilt data (2026-10-03, this round):

```
data/factors_monthly.csv: mkt_consumer_sentiment__public
  2019-07 -> 2019-08-03   (was 2019-08-01)
  2024-01 -> 2024-02-03   (was 2024-02-01)
```

Re-run after the fix: `python -m src.step0f_market_data` then `python -m src.step0u_factor_library`.
Tests: `tests/test_step0_followups.py` — 54 passed, 4 xfailed, 6 xpassed, 0 failed (the 3 tests the
previous round reported failing, including
`test_r2_umcsent_public_not_before_umich_final_date`, now pass); `tests/test_step0_market_yf.py` — 65
passed; `tests/test_factor_library.py` — 19 passed, 2 skipped (same skip count as before — no
regression). This fix only touches `UMCSENT`/`mkt_consumer_sentiment`; it does not touch
`data/model_data.csv` (OPSNET/TFMSC/NGCB only) or any other macro series.

## Vision-vs-parser check: no parser bugs found

An independent check hand-transcribed sampled FAA OPSNET and TFMSC PDF pages from rendered page
images (not the code's own text extraction) and compared every cell to the parsers' CSV output.
Full write-up: [`../../results/vision_vs_parser.md`](../../results/vision_vs_parser.md).

| Comparison | Cells compared | Cells matched | Rate |
|---|---:|---:|---:|
| OPSNET facility (16 pages, incl. the report's own grand-total rows) | 3,270 | 3,270 | 100% |
| OPSNET national (10 pages) | 2,160 | 2,160 | 100% |
| TFMSC data rows (10 pages vs raw `.xls`) | 2,552 (2,535 checkable) | 2,535 | 99.3% (data rows: 100%) |
| TFMSC data rows vs parquet (`data/tfmsc_daily_by_class.parquet`) | 926 | 926 | 100% |
| TFMSC parquet vs raw `.xls`, every key, full 69-day span (2015-01-01..2015-03-10) | 19,776 | 19,776 | 100% |

The only mismatches (17 cells, 6 rows) are FAA TFMSC PDF **"Sub-Total" rows**. These are not vision
errors and not parser bugs: the FAA report writer closes a subtotal level only when that column's
own value changes between consecutive rows, not when a parent level (date/airport) changes, so some
subtotals run on across a date or airport boundary. Re-creating that exact rule on the raw `.xls`
rows reproduces all 80 sampled subtotal rows exactly (240/240 cells) — a textbook "parent break
closes child levels" rule only gets 73/80. `src/step0k_tfmsc_daily.py` and `src/step0c_tfmsc.py`
build data from data rows only and reconcile against date/airport-level subtotals (always correct),
never flight-type/weight-class subtotals, so this quirk has no effect on any project data. Run:
`python -m src.check_vision_vs_parser` (~30s); logged to `results/runs.csv` (step=`data_qa`).

## Known data issues (carried from upstream jobs, not fixed this round)

- OPSNET: HND missing 13 scattered days (2025-07..2026-05), PBI missing 54 consecutive days through
  2026-07-08 — both confirmed genuine against the source PDFs (not a parser drop, per the
  vision-vs-parser check above).
- OPSNET is built from final/revised PDFs (pulled 2026-10-02), not first-release counts — a small
  look-ahead risk for `natl_ex_vegas_private` / `tebpbi_private` that is not yet corrected.
- TFMSC: E135 (~82k ops) excluded from `is_bizjet`; itself not available live (up to a 31-day
  posting lag) — Sleeve B needs a day-1 ADS-B proxy for live trading.
- NGCB Strip gaming: 2020-04 and 2020-05 unparseable (scanned PDFs, no OCR) — inside the COVID
  exclusion window.
- NGCB release dates: 2024-10 and 2024-11 were genuinely late (34 and 41 days after month end), not
  a parsing error — see `release_calendar.csv` / `model_data.csv`'s `ngcb_public` column.
- Databento: 3 reduced-quality days (2021-07-07, 2021-10-26, 2022-09-19); 2 SPY 1-minute
  after-hours bars with NaN OHLC but volume>0 — both already documented and tolerated by `step0g`'s
  own tests.

## Files

- `data/model_data.csv`, `data/factors_monthly.csv`, `data/factor_catalog.csv`
- `results/checkpoint_step0.md`, `results/tables/data_coverage.csv`,
  `results/tables/findings_reproduction.csv`, `results/tables/release_dates.csv`
- `results/vision_vs_parser.md`, `results/tables/vision_vs_parser.csv`,
  `results/tables/vision_vs_parser_tfmsc_xls_vs_parquet.csv`
