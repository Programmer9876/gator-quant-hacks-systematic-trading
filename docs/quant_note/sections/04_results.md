## Results: in-sample and out-of-sample, net of costs

**Protocol.** Daily returns, net of all costs, on capital. Sharpe = mean over standard deviation × √{{spec.periods_per_year}}; max drawdown on the compounded net curve; turnover = {{spec.turnover_definition}}; hit = share of trades with a positive net return; DSR = deflated Sharpe ratio [@bailey2014]. **N = {{runs.n_variants|int}} strategy variants were tested** ({{runs.n_rows|int}} analyses logged; Appendix) and every DSR is charged for that N. In-sample (IS) covers {{headline.meta.is_start|ym}} to {{headline.meta.is_end|ym}}; out-of-sample (OOS), {{headline.meta.oos_start|ym}} to {{headline.meta.oos_end|ym}}, was run once.

::: cols
{{table:results_is}}
|||
{{table:results_oos}}
:::

**Reading the two samples.** {{verdict.is_sentence}} {{verdict.cost_sentence}} {{verdict.oos_sentence}} With {{c5[check=sleeve_power;sleeve=A;scenario=primary;power=0.8].n_trades|int}} Sleeve A trades the development sample detects only a true Sharpe ratio above about {{c5[check=sleeve_power;sleeve=A;scenario=primary;power=0.8].min_detectable_sharpe_ann_exact_t|f1}} (power {{c5[check=sleeve_power;sleeve=A;scenario=primary;power=0.8].power|pct0}}, size {{c5[check=sleeve_power;sleeve=A;scenario=primary;power=0.8].alpha|pct0}}) and the shorter holdout detects less: a weak out-of-sample number is not proof of no edge.

{{fig:equity}}

**Regime, sizing and execution variants.** COVID is the one black swan, and a rule fitted to one event is partly fitted to it. The primary book therefore uses public policy events only (D48): no new entry while Nevada's casino closure, or the later of Nevada's distancing limits and the US international air-travel limits, is in force. @tab:variants repeats the book under alternatives, never instead of it: reopening only; the fixed window {{spec.covid_window_start}} to {{spec.covid_window_end}} (A1, hindsight); R3, a TSA-throughput detector [@tsa_archive] that stops trading below {{spec.r2_onset|pct0}} of the prior-year level until {{spec.r2_recovery|pct0}}; A2, model v1 with online-gambling and casino-traffic features trained on all months; the risk overlays; and Databento minute fills [@databento_xnas] or a {{spec.participation_cap|pct0}} participation cap in place of next-open fills. These are safety rules, not edges.

{{table:variants}}

**Does the mechanism hold?** Jets to gaming volume: a walk-forward nowcast of baccarat handle growth, made before the state publishes it, has out-of-sample R² {{c1[target=bacc_handle_yoy;spec=all3;tfmsc_variant=live;covid_variant=primary].r2_os|f2}} with a live ADS-B count assumed and {{c1[target=bacc_handle_yoy;spec=all3;tfmsc_variant=cons;covid_variant=primary].r2_os|f2}} with the official TFMSC file (@fig:mechanism). Gaming volume to the stocks: {{verdict.event_sentence}}

**Is it overfit?** The DSR charges for N. The correlation sweep ({{sweep.n_cells|int}} cells, {{sweep.n_survive|int}} passing false-discovery [@benjamini1995] and split-half checks, all labelled data-mined) did not choose the primary specification, which predates it. Permuting each sleeve's weights over the months gives p = {{c3[config=A;primary_test=True].p_net|f3}} (A), {{c3[config=B_live;primary_test=True].p_net|f3}} (B) and {{c3[config=C20;primary_test=True].p_net|f3}} (C); {{c4[sleeve=ALL].n_same_sign|int}} of {{c4[sleeve=ALL].n_cells|int}} one-at-a-time variants share the primary's sign; placebo airports, assets and timing shifts (C2) are in the repository. The holdout was touched once.
