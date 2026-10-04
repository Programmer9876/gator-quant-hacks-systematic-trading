# Factor library

The factor library is the set of outside-world monthly series the correlation sweep and the
model use as candidate signals and controls (tourism, airport traffic, Macau gaming, macro,
market prices, online gambling). Every factor is point-in-time: alongside each value there is a
date on which that value actually became public, so nothing can leak future information into a
past decision.

**Files**

| File | What it is |
|---|---|
| `data/factors_monthly.csv` | 142 months (2015-01 .. 2026-08) x 391 columns = 195 factors, each stored as two columns: the value and `<factor>__public` (the date it became known) |
| `data/factor_catalog.csv` | One row per factor (195 rows): description, units, frequency, publisher, source URL, citation, release rule, whether the public date is an `actual` confirmed date or a `rule`-based assumption, first/last month covered, and how many months are missing |
| `src/lib/factors.py` | The only sanctioned reader. `as_of(date)` returns, for every factor, the most recently published value as of `date` — never a future one |
| `data/factors/lvcva_monthly.csv`, `harry_reid_monthly.csv`, `macau_monthly.csv`, `extra_monthly.csv`, `extra_daily.csv`, `online_gambling_monthly.csv` | The per-source files the library is assembled from (each owned by its own build script) |

**Build scripts**: `src/step0p_lvcva.py` -> `lvcva_monthly.csv`, `src/step0q_harry_reid.py` ->
`harry_reid_monthly.csv`, `src/step0r_macau.py` -> `macau_monthly.csv`, `src/step0s_extra_factors.py`
-> `extra_daily.csv`/`extra_monthly.csv`, `src/step0v_online_gambling.py` -> `online_gambling_monthly.csv`,
`src/step0t_tfmsc_control.py` -> TFMSC control-airport series (manual step, see
[tfmsc_manual_download.md](tfmsc_manual_download.md)), `src/step0u_factor_library.py` assembles all
of the above (plus two files owned by other jobs, `data/market_macro_monthly.csv` and
`data/macro_daily.csv`) into `factors_monthly.csv` + `factor_catalog.csv`.

Rebuild with: `python -m src.step0p_lvcva && python -m src.step0q_harry_reid && python -m src.step0r_macau && python -m src.step0s_extra_factors && python -m src.step0v_online_gambling && python -m src.step0u_factor_library` (each script is safe to run on its own; it only touches the file(s) it owns).

## Groups of factors (195 total)

| Group (column prefix) | Count | Publisher | Coverage | Built by |
|---|---|---|---|---|
| `airport_*` | 38 | Clark County Dept. of Aviation / Harry Reid Intl (monthly "Traffic Summary" PDF) | 2019-01 .. 2026-08 (levels), 2020-01 .. 2026-08 (YoY) | step0q + step0u |
| `lvcva_*` | 26 | LVCVA Research Center ("Executive Summary of Southern Nevada Tourism Indicators") | 2019-01 .. 2026-08 | step0p + step0u |
| `macau_*` | 6 | DICJ (Macao SAR Gaming Inspection and Coordination Bureau), monthly GGR XML feed | 2015-01 .. 2026-09 (GGR only; see Known limits) | step0r + step0u |
| `extra_*` (TSA) | 2 | TSA Passenger Volumes | 2019-01/2020-01 .. 2026-09 | step0s + step0u |
| `extra_*` (yfinance tickers) | 51 | Yahoo! Finance (yfinance): BTC-USD, luxury/travel names (MC.PA, CFR.SW, RMS.PA, MAR, HLT, UP, GD, TXT, EMBJ), gaming REITs (VICI, GLPI), Asia FX/indices (^N225, ^KS11, KRW=X, HKD=X, SGD=X) | 2015-01/02 .. 2026-09 | step0s + step0u |
| `extra_*` (FRED) | 18 | FRED (St. Louis Fed): broad dollar index, Chicago Fed NFCI, continued claims, CPI, PCE, retail sales, housing starts, jet fuel (Gulf Coast), S&P 500 index | 2014-12/2015-12 .. 2026-09 | step0s + step0u |
| `mkt_*` (yfinance via market_macro_monthly.csv) | 44 | Yahoo! Finance: casino tickers (MGM/WYNN/RRR/BYD/LVS/CZR/PENN/CHDN), Macau-exposed tickers (0027.HK/1128.HK/1928.HK/2282.HK/MLCO), market tickers (SPY/XLY/JETS/^HSI/^TNX/^VIX/CNY=X/DX-Y.NYB/CL=F) | 2015-01 .. 2026-10 | step0f (another job, read-only here) + step0u |
| `mkt_*` (FRED via market_macro_monthly.csv / macro_daily.csv) | 10 | FRED macro indicators: real disposable income, consumer sentiment, unemployment, gas price, 10y-2y spread, HY OAS spread, initial claims, VIX, WTI spot, personal saving rate | 2015-01 .. 2026-08/09/10 | step0f (another job, read-only here) + step0u |

`public_date_kind` across all 195 factors: **41 actual** (a real confirmed publish date was found),
**154 rule** (a documented, conservative assumption — see each row's `release_rule` column in
`factor_catalog.csv`).

**Not yet folded in**: `data/factors/online_gambling_monthly.csv` (NJ DGE iGaming/sports wagering,
Nevada mobile sports share, AGA quarterly US online share — the "online gambling as a draw-away
factor" the owner asked for) finished building at 02:02 EDT, **after** the 01:55 EDT
`step0u_factor_library` assembly run. None of its columns are in `factors_monthly.csv` /
`factor_catalog.csv` yet. Fix: re-run `python -m src.step0u_factor_library` (it will need a small
loader added, since this file already stores `<col>__public` pairs directly rather than a single
`public_date` column like the other four source files).

## No-look-ahead design

Every factor column `f` has a companion `f__public` column: the date that month's value actually
became known (or was assumed known, under a documented rule). `src/lib/factors.py`'s `as_of(date)`
looks up, independently for every factor, the latest month whose `f__public <= date`, so a stock
return (public same day) and LVCVA visitor volume (public ~2 months later) are each used at the
right time, never ahead of it.

**Release rules actually used**
- Tradeable prices/indices (`mkt_*_level`, `mkt_*_mret` for stock/index tickers): public the same
  calendar day as that month's last close.
- Macro indicator levels sourced through `data/macro_daily.csv` (unemployment, personal income,
  initial claims, etc.): a **per-series** release lag already measured in that file
  (`known_date_assumed`), not a flat assumption.
- **Shutdown fix** (this is the "macro look-ahead" bug a tester caught and a fix closed): a
  2018-19 government shutdown, and later 2025-26 delays, pushed several BEA/BLS releases weeks
  past their normal schedule. `step0u_factor_library.py` carries a `SHUTDOWN_RELEASE_OVERRIDE`
  table with the actual confirmed release dates for `real_disp_income`/`personal_saving_rate`
  (2018-10, -11, -12 -> all released 2019-03-01) and `unemployment`/`real_disp_income`/
  `personal_saving_rate` (several 2025-09 .. 2026-02 months), plus a generic +30-day buffer for
  any other month flagged `shutdown_risk_flag=1` without a specific confirmed date. **This fix
  applies only inside `factors_monthly.csv`** (the `mkt_real_disp_income` / `mkt_personal_saving_rate`
  / `mkt_unemployment` columns) — the upstream `data/market_macro_monthly.csv` / `data/macro_daily.csv`
  files it reads from are owned by a different job (`src/step0f_market_data.py`) and still carry the
  original, un-shutdown-adjusted dates. This has no effect on `data/model_data.csv` (the primary
  spec), which only uses OPSNET/TFMSC/NGCB columns, not these macro series.
- LVCVA / DICJ / TSA / yfinance-extra: rule-based (last business day of month t+1, or DICJ's own
  stated "1st-3rd of month t+1"), per each script's header citation.
- Harry Reid Intl: PDF metadata `creationDate` used as the public-date lower bound where found
  (41 of the library's 195 factors have an `actual` date; most of those are `airport_*`), rule-based
  fallback otherwise. A tester found and fixed a mislabeling bug where the upstream tag
  `pdf_metadata_creation_date` didn't match the code's check for `pdf_metadata`, which had
  wrongly marked all 56 real-dated airport-months as `rule` instead of `actual`.

## Known limits (read before using a factor)

1. **LVCVA and Harry Reid Intl start 2019-01**, not 2015-01. Both airports' current websites only
   publish per-year statistics pages back to 2019; the Wayback Machine was checked and does not
   have usable 2015-2018 monthly files (one exception, a single January 2017 LVCVA PDF — not
   enough to fill the gap). Documented in each script's own header, not silently back-filled.
2. **FRED values are today's revised vintage**, not the point-in-time (ALFRED) first-release
   value, except for the specific shutdown-delay dates above which use confirmed first-release
   dates but still the currently-stored value. A revision-aware re-pull is future work.
3. **DICJ (Macau) public date is a flat rule** ("1st calendar day of month t+1"), confirmed against
   only 2 independent news citations, not every historical month; consider a 1-day buffer if using
   this near a decision boundary.
4. **Macau VIP/mass GGR split and visitor arrivals are NaN for every month** (141 of 141 missing
   for `macau_macau_visitors`, `macau_macau_visitors_yoy`, `macau_vip_ggr_mop_m`, `macau_mass_ggr_mop_m`).
   DICJ stopped publishing the VIP/mass split after the 2022 junket-law overhaul and is not in this
   feed; visitor arrivals (DSEC) were not found at a comparably cheap machine-readable endpoint
   within this run's budget. Documented as NaN, not fabricated or interpolated.
5. **TFMSC control airports** (10 bizjet airports used to check whether the Vegas jets signal is
   genuinely Vegas-specific, not just "jets in general") need the owner's own FAA ASPM login — the
   query form is not served to an anonymous/logged-out client. See
   [tfmsc_manual_download.md](tfmsc_manual_download.md) for exact steps. Until that file lands,
   the library has **no `tfmsc_control_*` columns**; the national OPSNET all-GA count
   (no aircraft-type detail) is the documented stand-in wherever a long-range/bizjet control is
   needed.
6. **`online_gambling_monthly.csv` is built but not yet in the catalog** — see "Not yet folded in"
   above. Its `nv_mobile_sports_share` column is also present but entirely `NaN` by design: Nevada
   Gaming Control Board's monthly revenue report was checked and does not publish a clean
   mobile-vs-retail sports-wagering split, so the column is kept (for schema parity with the spec)
   but never populated — documented, not fabricated.
7. **`extra_*` release lags for FRED/TSA/yfinance series are typical-lag rules**, not a
   confirmed date for every single historical month (`release_lag_is_rule` column in
   `extra_daily.csv`/`extra_monthly.csv` flags which).

## Validation

`step0t_tfmsc_control.py`'s job and the four upstream factor jobs (LVCVA, Harry Reid, Macau,
extras) each report `pass_with_notes` after their own fix rounds (see
[../CHANGELOG.md](../CHANGELOG.md) for the specific bugs an Opus tester caught: shutdown-delayed
macro releases, the Harry Reid actual/rule mislabeling above, a Harry Reid `'-'`-as-zero parser
bug, missing per-factor citations in the catalog, and an LVCVA "Clark County" gaming-revenue row
label bug). No separate validation report file is produced by `step0u`; correctness is checked via
the catalog's own `first_month`/`last_month`/`n_missing` columns plus the fix history in the
script headers (`src/step0p_lvcva.py`, `src/step0q_harry_reid.py`, `src/step0r_macau.py`,
`src/step0s_extra_factors.py`, `src/step0u_factor_library.py`).

## Look-ahead audit fixes (2026-10-03)

Source: `results/lookahead_audit/factor_library.md` (findings LA-factor_library-1 to -10), fix ids FX-D1 to FX-D9. No factor VALUE changed; only public dates, one first-published override, the partial month and two new columns/files.

| Fix | What changed | Size |
|---|---|---|
| FX-D2 ALFRED floor | `data/factors/alfred_first_release.csv` (built by `src/step0s_alfred_first_release.py`, ALFRED vintages scanned 2014-12-01 to 2026-10-03) gives the date each observation first appeared. A public date is never earlier than it. Applied to CPI, jet fuel, PCE, HOUST, CCSA, NFCI, RSAFS (`step0s`) and DSPIC96, PSAVERT, UNRATE, UMCSENT (`step0u.load_market`). Jet fuel also follows EIA's Wednesday-after-the-week rule. | CPI 19 months, jet fuel 45 months (up to 33 days), PCE 5, HOUST 2, NFCI 1, CCSA 1, DSPIC96/PSAVERT 1 each, UMCSENT 1 (2018-03, 24 days later) |
| FX-D3 TSA | Public date = max(next weekday, 2020-03-21). Days before 2020-03-04 have no public date, so the 14 monthly rows 2019-01 to 2020-02 are never returned by `as_of()` (`ctrl_tsa_travelers_yoy` is NaN for 2020-01/02). A further 21 months move by up to 2 days (weekend posting). Residual: 2020-03 still sums 3/1 to 3/3, first captured by Wayback only on 2020-07-01. | 35 months changed, 14 blank |
| FX-D4 Harry Reid, AGA | Airport PDF creation dates get +2 US business days (92 months; new column `public_date_adj` in `harry_reid_monthly.csv`, not a factor); the catalog now says `rule`, not `actual`, for the 38 airport factors. AGA quarters use `max(PDF creation, press release)`: Q1-2022 +1 day, Q3-2022 +1, Q1-2024 +2 (9 months). Residual: the June-2025 airport report (created 07-24, reported 07-30) is still 2 days early. | 92 + 9 months |
| FX-D5 NGCB | `strip_gaming_monthly.csv` 2017-09 `strip_total_win` = first-published 567,889.878 (revised file value kept in `strip_total_win_revised`, `vintage` column); step0d now flags any GRI report created more than 180 days after its month. `strip_total_win_yoy`: 2017-09 4.516 to 4.672, 2018-09 -3.706 to -3.850. | 1 value, 2 yoy values |
| FX-D6 partial month | `factors_monthly.csv` ends at 2026-09 (the 2026-10 row, 2 days of data, is dropped); catalog `last_month` moved back for 47 factors. | 1 row |
| FX-E4 / FX-D1 helpers | `as_of(t, d3=True)` applies D3 exactly (known when `__public` + 17:00 <= t; a time-of-day `t` uses it by default, a bare date keeps the old inclusive meaning for the bot). `public_date_for(col, md)` and `data/factors/column_public_rule.csv` give the one public date per aviation column (OPSNET, TFMSC, or the later of both). | - |

Rebuild without refetching: `python -m src.step0s_extra_factors --redate-only`, `python -m src.step0q_harry_reid --redate-only`, `python -m src.step0v_online_gambling --redate-only`, then `python -m src.step0u_factor_library` and `python -m src.step0h_build_model_data`. Tests: `tests/test_lookahead_data_fixes.py`.
