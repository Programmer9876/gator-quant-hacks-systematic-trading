# `data/model_data.csv` — column dictionary

This is the monthly "master table" nearly every later step reads (event study, sleeves, correlation
sweep). One row per calendar month, **140 rows, 2015-01 .. 2026-08**, 45 columns. Built by
[`src/step0h_build_model_data.py`](../../src/step0h_build_model_data.py) from four upstream files:

| Upstream file | What it holds | Built by |
|---|---|---|
| `data/opsnet_monthly.csv` | FAA OPSNET private-aviation ops (LAS/HND/VGT + national + TEB/PBI control) | `src/step0a_opsnet.py` |
| `data/tfmsc_vegas_monthly.csv` | FAA TFMSC business-jet ops at LAS/HND/VGT | `src/step0c_tfmsc.py` |
| `data/strip_gaming_monthly.csv` | NGCB Las Vegas Strip gaming revenue | `src/step0d_strip_gaming.py` |
| `data/release_calendar.csv` | The date each month's data became public | `src/step0e_release_dates.py` |

Rebuild with `python -m src.step0h_build_model_data` (reads the four files above plus
`data/vegas_events.csv` for the Chinese New Year date; writes atomically — temp file + rename — so a
job reading `model_data.csv` mid-write never sees a half-written file).

**Validated against the owner's reference numbers**: see
[`../results/step0_data.md`](../results/step0_data.md) and
[`../../results/tables/findings_reproduction.csv`](../../results/tables/findings_reproduction.csv) —
5 of 5 reference correlations reproduce within about 0.03–0.06 on the N=80 non-COVID development
window (2015-01..2024-12); `hold_luck`'s standard deviation (3.46 pct points) is noticeably lower
than the owner's 4.3, not yet reconciled.

## Units

- Gaming dollar amounts (`bacc_handle`, `bacc_win`, `slot_handle`, `slot_win`,
  `nonbacc_table_handle`, `strip_total_win`, `luck_dollars_k`) are in **thousands of dollars**
  (NGCB's own unit).
- Hold and share columns (`bacc_hold`, `exp_bacc_hold`, `hold_luck`, `lr_share`) are **fractions**
  (0.15, not 15).
- Every `_yoy` column is a **percent**: `value_yoy_t = (value_t / value_{t-12} - 1) * 100`, so 12.3
  means +12.3%. The one exception is `lr_share_chg`, which is a **level change in a share**
  (`lr_share_t - lr_share_{t-12}`, in share units, carried from `step0c_tfmsc.py`).

## Columns

### OPSNET — Sleeve A crowd signal + controls

| Column | Meaning | Non-null / 140 |
|---|---|---:|
| `vegas_private` | Itinerant air-taxi + GA operations at LAS+HND+VGT combined. NaN whenever any of the three facilities reported fewer days than that calendar month has (`vegas_partial_month`=1) | 134 |
| `vegas_partial_month` | 1 if LAS, HND or VGT reported fewer days than the calendar month has (confirmed against the source PDF — e.g. HND is missing 13 scattered days across 2025-07..2026-05), else 0 | 140 (flag) |
| `vegas_yoy` | YoY % of `vegas_private`. NaN if `vegas_private` is NaN at t or at t-12 | 120 |
| `natl_ex_vegas_private` | National (all US OPSNET facilities) private ops minus `vegas_private`. Built from the PDFs' final/possibly-revised counts (pulled 2026-10-02), not first-release values — a documented small look-ahead risk, not corrected here | 134 |
| `natl_control_yoy` | YoY % of `natl_ex_vegas_private` | 120 |
| `excess_natl` | `vegas_yoy - natl_control_yoy` — **the Sleeve A signal** | 120 |
| `tebpbi_private` | TEB + PBI itinerant air-taxi + GA ops (an older East-Coast control pair). PBI stopped reporting after 2026-07-08; HND is missing 13 scattered days 2025-07..2026-05 — both controls are imperfect near the end of the sample | 138 |
| `tebpbi_control_yoy` | YoY % of `tebpbi_private` | 126 |
| `excess_tebpbi` | `vegas_yoy - tebpbi_control_yoy` — robustness control for Sleeve A | 120 |

### TFMSC — Sleeve B whale signal

| Column | Meaning | Non-null / 140 |
|---|---|---:|
| `bizjet_ops` | Monthly TFMSC ops at LAS+HND+VGT classified as business jets (pre-registered aircraft list; E135 excluded) | 140 |
| `longrange_ops` | Subset of `bizjet_ops` classified as long-range business jets | 140 |
| `lr_share` | `longrange_ops / bizjet_ops` | 140 |
| `lr_share_chg` | `lr_share_t - lr_share_{t-12}` (level change, not percent) | 128 |
| `longrange_yoy`, `bizjet_yoy` | YoY % of `longrange_ops` / `bizjet_ops` | 128 each |
| `longrange_excess_natl` | `longrange_yoy - natl_control_yoy` — **the Sleeve B signal** | 120 |
| `bizjet_excess_natl` | `bizjet_yoy - natl_control_yoy` | 120 |
| `foreign_arrivals_total`, `foreign_bizjet_arrivals`, `foreign_longrange_arrivals` | Foreign-to-US TFMSC arrivals at the three Vegas airports (thin counts — robustness only, no `_yoy`) | 140 each |

### NGCB Strip gaming — Sleeve C + the Step 1 gate

| Column | Meaning | Non-null / 140 |
|---|---|---:|
| `bacc_handle`, `bacc_win`, `bacc_hold`, `slot_handle`, `slot_win`, `nonbacc_table_handle`, `strip_total_win` | NGCB Las Vegas Strip figures (handle/win in $k, hold as a fraction), straight from `strip_gaming_monthly.csv` | 138 each |
| `bacc_handle_yoy`, `bacc_win_yoy`, `slot_handle_yoy`, `slot_win_yoy`, `nonbacc_table_handle_yoy`, `strip_total_win_yoy` | YoY % of the levels above, **recomputed here** (not copied from `strip_gaming_monthly.csv`'s own `_yoy` columns) on the complete calendar-month spine, so a gap upstream can never silently shift the t-12 lookup. `bacc_hold` has no `_yoy` (YoY of a ratio isn't meaningful) | 124 each |
| `exp_bacc_hold` | Mean of `bacc_hold` over the **prior 12 calendar months only** (month t excluded), needs all 12 prior months non-missing | 115 |
| `hold_luck` | `bacc_hold - exp_bacc_hold` (fraction, e.g. 0.01 = 1 percentage point) — **the Sleeve C signal** | 114 |
| `luck_dollars_k` | `hold_luck * bacc_handle` ($ thousands) | 114 |

`exp_bacc_hold`/`hold_luck`/`luck_dollars_k` have a gap around the COVID window because 2020-04 and
2020-05 `bacc_hold` are NaN (NGCB's scanned, un-OCR'able PDFs for those two months) — every trailing
12-month window that includes either month is also NaN.

### Flags

| Column | Meaning | Non-null / 140 |
|---|---|---:|
| `cny_month` | 1 if that year's Chinese New Year date falls in this calendar month, else 0. Source: `data/vegas_events.csv` rows named "Chinese New Year `<year>`" (`step0i_events.py`, citing travelchinaguide.com), covering 2015–2027 | 140 (flag) |
| `covid_flag` | 1 for `COVID_START..COVID_END` inclusive (`src/config.py`: 2020-03..2022-06), else 0 | 140 (flag) |
| `covid_base_flag` | 1 when this row's YoY **base month** (t-12) falls inside the COVID window, even though the row itself does not. `covid_flag` alone does not catch this — every `_yoy` column divides by month t-12, so a depressed COVID-era base still distorts the YoY number for the 12 months right after COVID ends (2022-07..2023-06). Filters wanting a clean non-COVID sample should require **both** `covid_flag==0` and `covid_base_flag==0` (confirmed: `excess_natl` vs `slot_handle_yoy` falls from ~0.43 to ~0.07 on the dev window once these 12 months are also excluded — docs/DECISIONS.md D21) | 140 (flag) |

### Release dates (look-ahead control)

Carried straight from `data/release_calendar.csv` (`step0e_release_dates.py`):

| Column | Meaning |
|---|---|
| `opsnet_public` | Date OPSNET's data for month t became public |
| `tfmsc_live_public` | **Assumed** date TFMSC's data for month t is usable under the Sleeve B(i) "live ADS-B" assumption. The FAA does not publish TFMSC on this date; it is the date the project assumes the numbers can be rebuilt from live ADS-B. See the column rule table below |
| `tfmsc_conservative_public` | Date TFMSC's data for month t became public under the conservative (slower, safer) convention |
| `ngcb_public` | Date NGCB's gaming revenue release for month t became public |
| `ngcb_flagged` | 1 if the release-date logic had to fall back to a rule ("last business day of month t+1") instead of a confirmed date. **All 140 rows are 0** — every month has a real confirmed NGCB date, even the two unusually slow ones (2024-10 released 2024-12-04, 34 days after month end; 2024-11 released 2025-01-10, 41 days after month end). `ngcb_flagged` means "needed the fallback rule," not "was late" — don't read it as a lateness flag |

### Which public date does each aviation column use? (FX-D1)

`data/factors/column_public_rule.csv`, read through `src.lib.factors.public_date_for(col, md, tfmsc="live"|"conservative")`, is the single registry. A column built from two sources is public only when BOTH are.

| Columns | Source legs | Public date |
|---|---|---|
| `vegas_yoy`, `natl_control_yoy`, `excess_natl`, `tebpbi_control_yoy`, `excess_tebpbi` | OPSNET only | `opsnet_public` |
| `bizjet_yoy`, `longrange_yoy`, `lr_share`, `lr_share_chg`, `foreign_*` | TFMSC only | `tfmsc_live_public` (or `tfmsc_conservative_public`) |
| `bizjet_excess_natl`, `longrange_excess_natl` | TFMSC minus the OPSNET national control | later of `tfmsc_*_public` and `opsnet_public` |

`strip_total_win` for 2017-09 is the first-published figure (FX-D5; the revised file value is in `data/strip_gaming_monthly.csv`, column `strip_total_win_revised`).

## Known gaps (as of this write-up)

- `nonbacc_table_handle_ex_sports` (and its `_yoy`) is **not yet a column** in `model_data.csv`. A
  vision/audit swarm (see `notes/PROGRESS.md`, "VISION+AUDIT SWARM DONE") found a 3-month sports-hold
  misparse in `step0d_strip_gaming.py` and added `nonbacc_table_handle_ex_sports` to
  `strip_gaming_monthly.csv`, but `step0h_build_model_data.py` has not yet been updated to carry it
  into `model_data.csv`. Flagged in `notes/PROGRESS.md`'s TODO list, not done as part of this
  documentation batch (code is out of scope for the doc agent).
- `hold_luck`'s standard deviation (3.4604 pct points, N=80 dev window) is noticeably lower than the
  owner's reference figure (4.3) — not reconciled. See
  [`../../results/hold_luck_investigation.md`](../../results/hold_luck_investigation.md) for the
  candidate explanations tried so far (year-over-year hold-change std 4.2403; `luck_dollars_k` std
  ≈$27.0M).
- 2020-04 and 2020-05 `bacc_handle`/`bacc_hold` are NaN (unparseable scanned NGCB PDFs, no OCR
  available) — inside the COVID exclusion window, so low impact on the primary spec.
