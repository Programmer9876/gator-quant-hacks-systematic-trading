# What the quant note reads (contract for the jobs that produce results)

`python -m src.build_note` looks every number up in these files. A file or key that does not exist yet shows up in the PDF as a
bright `[PENDING:key]` marker and in the build report, so nothing is guessed. To change which file feeds a number, edit
`docs/quant_note/numbers_map.json` (`sources`, `aliases`, `tables`, `figures`), not the code.

## 1. `results/headline/headline.json` (written by `src.reproduce`)

The note reads the REAL schema (`schema_version` 1). Friendly keys in the text are translated to these paths:

| key in the text | real path | meaning |
|---|---|---|
| `headline.A.sharpe_is` | `in_sample.sleeves.A.net.sharpe` | rows `A`, `B` (= `B_live`), `C` (= `C20`); `_oos` uses `out_of_sample.` |
| `headline.combined.sharpe_is` | `in_sample.combined.vol_targeted.net.sharpe` | the vol-targeted book; `combined_unscaled` = `equal_average_unscaled` |
| `...maxdd_is`, `...annret_is`, `...annvol_is`, `...calmar_is`, `...n_trades_is`, `...hit_rate_is`, `...t_stat_is` | `net.max_drawdown`, `net.ann_return`, `net.ann_vol`, `net.calmar`, `net.n_trades`, `net.hit_rate`, `net.trade_t_stat` | net of costs |
| `...gross_sharpe_is`, `...gross_annret_is` | `gross.sharpe`, `gross.ann_return` | before costs |
| `...turnover_is` | `turnover.two_way_x_per_year` | traded notional per year / capital (two-way); `turnover_one_way_is` = half |
| `...years_is`, `...cost_bps_is`, `...exposure_is`, `...cost_drag_is` | `turnover.years`, `costs.mean_cost_per_trade_bps_of_long_leg`, `invested_share_of_sessions`, `costs.ann_return_drag` | |
| `...dsr_is`, `...dsr_oos` | computed by the note from `results/headline/daily_*.csv` (`oos_daily_*.csv`) and `results/runs.csv` with `src.lib.overfit` | deflated Sharpe ratio |
| `headline.meta.is_start` ... `oos_end` | `in_sample.combined.vol_targeted.span.first_day` / `last_day` (and `out_of_sample.`) | realized spans |
| `headline.definitions.<name>` | `definitions.<name>` | the code's own metric definitions, printed in Appendix E |

**Rows the tables expect but `src.reproduce` does not write yet** (they show as `[PENDING:...]` until a job provides them; tell the note
builder if a name differs and add an alias):

* variants of the combined book as `variants.<name>` in each sample block, each with `net` (`sharpe`, `max_drawdown`, `n_trades`,
  `hit_rate`) and `turnover` (`two_way_x_per_year`): `combined_kelly` (D51 half-Kelly), `combined_reopen` (casino-reopening-only regime),
  `combined_A1` (fixed COVID window, hindsight), `combined_R3` (TSA-detector rule), `model_A2` (model v1 with regime features),
  `combined_RM` (RM1 + RM2 overlays, D46);
* execution realism: `exec_minute.in_sample.combined.vol_targeted.net.sharpe` (also `max_drawdown`, `turnover`) and the same for `exec_vwap`
  (or `in_sample.exec_minute...`; both layouts are tried) and the `out_of_sample` twins.

If the primary spec changes (D47 B fix, D48 policy regime) the producer just re-runs `src.reproduce`; the note follows.

## 2. Daily return files (equity curves)

`results/headline/daily_{A,B_live,C20}.csv` (columns `date, net_ret, gross_ret, exposure`) and `daily_combined.csv`
(`date, equal_avg_net, equal_avg_gross, leverage_factor, vol_targeted_net, vol_targeted_gross`); out-of-sample twins start with `oos_`
(`oos_daily_A.csv` ...). Written by `src.reproduce`.

## 3. Other results files

| file | used for | columns the note needs |
|---|---|---|
| `results/runs.csv` | number of variants tested (`runs.*`), the appendix variant list, the DSR trial pool | `step, sleeve, variant, primary, sharpe, n_trades, max_drawdown` |
| `results/tables/capacity_curve_<key>.csv` (`<key>` = `A`, `B_live`, `C20`, `combined`; suffix `_vwap` / `_participation` / `_cap` = capped-fill variant, dashed) | capacity figure | `notional, sharpe` |
| `results/tables/liquidity_deployable_limits.csv` | liquidity table and capacity lines | `rule` (`auction`, `patient`, `immediate_10bps`, `immediate_25bps`), `deployable_usd_per_side_median`, `deployable_usd_per_side_p10`, `binding_name`, `share_days_1m_base_fits`, `n_days` |
| `results/tables/conf_c1_summary.csv`, `conf_c1_forecasts.csv` | mechanism figure and nowcast numbers | as written by `src.conf_c1_nowcast` |
| `results/tables/conf_c5_power.csv` | detectable Sharpe | as written by `src.conf_c5_power` |
| `results/tables/conf_c2_placebo.csv`, `conf_c3_permutation.csv` (`config`, `primary_test`, `p_net`), `conf_c4_summary.csv` (`sleeve`, `n_cells`, `n_same_sign`) | overfitting paragraph | as written by `src.conf_c2..c4` |
| `results/tables/corr_sweep.csv` | sweep funnel (`sweep.*`) | `target_type, low_n, pearson_r, q_bh, split_half_same_sign` |
| `results/tables/event_study_ols.csv` | event-study gate (`event.*`) | `run_family, window, term, t_stat, n_obs` |
| `results/lookahead_audit/findings.csv`, `inventory.csv` | audit counts (`audit.*`) | `lens, final_severity, affects_primary_spec, verdict, status` |
| `results/lookahead_audit/canary.json` | "perturb the future" test result | `{"passed": true}` (until it exists the note says the test must pass before the holdout) |
| `data/release_calendar.csv`, `data/factor_catalog.csv`, `data/model_data.csv` | counts and the release-timeline panel | `data_month`, `opsnet_public`, `tfmsc_live_public`, `tfmsc_conservative_public`, `ngcb_public`; `month, covid_flag, excess_natl` |
| `data/half_spread.csv`, `data/liquidity/name_volume_summary.csv` | cost and liquidity facts | `symbol, median_eff_half_spread_bps, n_days`; `symbol, adv_usd_2022_24_median, xnas_share_2022_24, off_exchange_share_2022_24_median, size_500k_pct_of_median_adv_2022_24` |
| `docs/DECISIONS.md` | number of dated decisions | table rows starting `\| D<number> \|` |
| `results/tables/econ_facts.json` (written by `python -m src.econ_facts`, script text in `docs/thesis_sections/economic_foundation.md` Part C) | the `{{econ.<group>.<name>}}` numbers of sections 1 and 2 (groups `lead`, `bacc`, `repro`, `planned_A`, `casino_plane`, `mix`); the lead times between the FAA and NGCB releases are also computed from `data/release_calendar.csv` when the file is missing | nested dict |

## 4. What the note build writes

* `docs/quant_note.pdf` (only if the body is at most 5 pages; with `--strict` only if nothing is pending),
* `docs/quant_note/expected_numbers.json`: the headline numbers the note shows, with the SAME paths as `headline.json` (full precision), so
  `python -m src.reproduce --check` compares a fresh run with the note. Numbers that are not part of `reproduce` (the DSR) are listed under `note_computed`,
  the printed text under `note_display`, and unresolved keys under `pending` (both ignored by the check),
* `docs/quant_note/_build/` (HTML, figures, `build_report.json`; git-ignored).
