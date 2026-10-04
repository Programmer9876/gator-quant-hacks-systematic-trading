# Quant note: writer's guide (read this before editing any file in `sections/`)

The quant note is the **judged deliverable** of the hackathon (`notes/RUBRIC.md`): a PDF of at most **5 body pages**
(References and Appendix start on new pages and are counted separately). It is **assembled by code, never typed**:

```
python -m src.build_note                       # build docs/quant_note.pdf (pending markers allowed; page limit enforced)
python -m src.build_note --strict              # final build: fails on any [PENDING] marker, unresolved citation, spec/code drift
python -m src.build_note --fixture             # layout estimate with SYNTHETIC numbers (never written to docs/quant_note.pdf)
python -m src.build_note --fixture --filler-others   # same, with budget-sized filler for sections 1, 2 and 5 (does the body fit?)
python -m pytest tests/test_build_note.py -q   # 76 tests, ~20 s
```

Files: `sections/NN_name.md` (text), `numbers_map.json` (where each number comes from, table and figure setup),
`spec.json` (design constants, checked against the code), `references.json` (central reference list), `meta.json` (title, team, repo),
`template.html` + `style.css` (print layout), `INPUTS.md` (the files other jobs must produce), `expected_numbers.json` (written by the build).

| file | section | written by |
|---|---|---|
| `00_abstract.md` | Abstract (hypothesis first) | note_build |
| `01_hypothesis_economics.md` | 1 Hypothesis and economic foundation | hypothesis job |
| `02_data_innovation.md` | 2 Data and innovation | hypothesis job |
| `03_method_nolookahead.md` | 3 Method and no-look-ahead design | note_build |
| `04_results.md` | 4 Results, in-sample and out-of-sample separately | note_build |
| `05_risk.md` | 5 Risk management plan | hypothesis job |
| `06_liquidity_capacity.md` | 6 Liquidity and capacity | note_build |
| `07_limitations_conclusion.md` | 7 Limitations and conclusion | note_build |
| `99_appendix.md` | Appendix (variant list, reading rules, reproduction, data policy, definitions) | note_build |

A missing file shows a visible pending box. Figure 1 (the mechanism) is added to the end of section 1 unless some section already contains `{{fig:mechanism}}`.

## 1. Hard rules

1. **No project number is typed by hand.** Every figure about our data or results is a placeholder (section 3) that the build looks up in a
   results file. If it does not exist yet the PDF shows a bright `[PENDING:key]` marker, never a guess. The build lists numbers that look
   hand-typed (advisory). Design facts in words ("three sleeves", "ten-level books") are fine; a Sharpe ratio, a count, a percentage, a dollar amount is not.
2. **Every external claim is cited** (publisher, title, year, URL, accessed 2026-10-03). Use `[@key]` from `references.json`
   (list in section 5) or your own numbered list under a final `## References` heading in the same file. No invented sources.
3. **Honesty beats persuasion.** There is no leaderboard; judges score the argument and the rigor (rubric: "honest weak results are acceptable").
   The in-sample headline is weak (net Sharpe near zero: costs eat the gross edge), so do not write a sentence whose truth depends on a result unless it
   goes through a `{{verdict.*}}` slot (computed from the numbers by fixed rules, Appendix B).
4. **Development data only** (D20): nothing from 2025 onward appears before the holdout has been run, once (D44).
5. **No API keys, no licensed data** in the text (the build scans for key patterns).
6. **Respect the word budget** of your section: the whole body fits 5 pages only if sections 1, 2 and 5 stay within it.

Budgets (words of prose, headings and captions included): abstract 125, **s1 350, s2 300**, s3 430, s4 400, **s5 330**, s6 300, s7 290.
Measured: with sections 1, 2 and 5 at these sizes the body is 5 pages with room to spare (`--fixture --filler-others`); every 100 extra words cost about 0.12 page.

## 2. What the judges look for (rubric criteria, each 10 points) and what each section must therefore contain

| rubric | 10/10 wording | where | what to write |
|---|---|---|---|
| 01 Economic Foundation | "Exceptional economic understanding, with highly compelling and well-evidenced reasoning" | **section 1** | State the hypothesis **before any result** in a `>` callout (H1 and the null H0, dated, pre-registered). Then the causal chain, each link with evidence and a citation: private jets, high-limit baccarat visitors, hold-volatile baccarat handle and win, the NGCB monthly report, the equity reaction. Why a gap can exist (information friction, who is on the other side, why it is not arbitraged), why RRR + BYD is the hedge, why LVS and Macau are excluded, and what would **falsify** the idea (the pre-registered event-study gate, placebo airports, conservative timing). Do not claim more than the numbers show: link 1 (jets to gaming volume) is evidenced under live-ADS-B timing only; link 2 (gaming volume to the stocks) is weak in the event study. |
| 02 Innovation | "Highly innovative, groundbreaking approach, original and distinct from conventional strategies" | **section 2** | What is new and distinct: FAA operations counts by aircraft type as a nowcast of high-end gaming demand; a point-in-time release calendar for every series; the casino-plane classifier (weak supervision, dwell-time deconvolution from aggregate counts); the factor library with a public date per factor; the pre-registered confidence pack and the look-ahead audit; GPU/C++ sweep; the policy-based COVID regime rule and the online-gambling treatment. Data table: source, frequency, public lag, role. Specific, with evidence; no adjectives alone. |
| 03 Risk Management Plan | "Highly detailed and effective approach, with multiple contingencies and a thorough understanding of strategy risks" | **section 5** | Risk map (signal decay and overfitting, regime break, event risk such as take-over bids, liquidity and crowding, data outage or revision, execution, hedge basis risk, short borrow) with, for each, the control, the contingency and the measured effect. Controls (`docs/DECISIONS.md` D29, D38, D46, D48, D51): z cap, dollar neutrality, volatility target and half-Kelly sizing, RM1 drawdown breaker, RM2 earnings blackout, the policy-based regime rule (R1/R3 as alternatives), participation cap, skip-on-mismatched-fills, bot limits and kill switch; stress tests (Feb-Mar 2020, 2022), worst trades, CVaR, beta to SPY; and a **pre-declared decommission rule** (put its thresholds in `spec.json`, not in the text). Use `{{headline.exec_*...}}` and the variants table for measured effects. |
| 04 Liquidity & Capital | "Excellent, thorough analysis demonstrating deep market knowledge and practical application" | section 6 | (note_build) |
| 05 Performance & Analytical Evidence | "Exceptional analytical rigor, with thorough and convincing evidence" | sections 3, 4 | (note_build). **Cap rule:** if the code does not reproduce the note, or there is look-ahead or tuning on out-of-sample, criterion 5 is capped at 4. Everything in sections 1, 2 and 5 must stay consistent with that. |

Facts that changed during the build and must be reflected: D47 (B_live uses the national control only at its own public date), D48 (the primary COVID rule is the
policy-based reopening rule; the fixed 2020-03..2022-06 window is the hindsight variant A1), D49 and D50 (the public repository holds code only; the note PDF is a Devpost document), D51 (half-Kelly sizing reported next to the 10% volatility target).

## 3. Syntax (a small Markdown subset; no pandoc, no packages)

* Headings: **one `##` per file**, written *without* a number (the build adds "1." ... "7." from the file name). `###` = a small heading.
* `**bold**`, `*italic*`, `` `code` ``, `[text](https://url)`, `<sup>x</sup>`, `<sub>x</sub>`. Lists with `-` or `1.` (one nested level). Underscore italics are not supported.
* Callout box (use it for the hypothesis): lines starting with `> `.
* Pipe tables; a line `Table: caption` right after the table is its caption. A pipe inside `{{ }}` (a number format) is not a cell border.
* Generated blocks, each alone on a line: `{{table:results_is}}`, `{{table:results_oos}}`, `{{table:variants}}`, `{{table:liquidity_deployable}}`,
  `{{table:variant_list}}`, `{{table:runs_summary}}`, `{{fig:equity}}`, `{{fig:mechanism}}`, `{{fig:capacity}}`, `{{pagebreak}}`.
  A line `Figure: caption` or `Table: caption` right after a directive replaces its default caption.
* Side by side: `::: cols` ... `|||` ... `:::` (parts separated by a line of `|||`; `::: cols 55:45` sets the widths).
* Cross-references: `@tab:results_is`, `@fig:equity` become "Table 2", "Figure 1" in order of appearance.
* **Values:** `{{key}}` or `{{key|fmt}}`, also inside tables, captions and `` `code` ``. Formats: `f0..f4` decimals, `pct0..pct2` (fraction to percent),
  `pp1` (already a percent), `g` (shortest), `int` (thousands separators), `usd` (auto $1.2M / $500k), `usd0`, `usdm1`, `sgn2`, `sci2`, `year`, `ym` (YYYY-MM),
  `date`, `str`. A negative number prints with a real minus sign. Without a format: integers as integers, decimals with 2 places.
* **Citations:** `[@faa_opsnet]`, `[@bailey2014; @bailey2017]`. Or local labels `[1]`, `[E3]` with a final `## References` block of
  `[1] Publisher, Title, year, URL, Accessed 2026-10-03.` lines. The build renumbers everything into one list in order of first use and merges duplicates by URL.
* HTML comments are dropped. A literal `[PENDING: ...]` or `{{RESULT: ...}}` is shown as a pending marker and blocks `--strict`.

## 4. Numbers catalogue (placeholders that exist; full file contract in `INPUTS.md`)

| key | meaning (source) |
|---|---|
| `headline.<row>.<metric>_is` / `_oos` | rows `A`, `B`, `C`, `combined`, `combined_unscaled` and the variants `combined_kelly`, `combined_reopen`, `combined_A1`, `combined_R3`, `model_A2`, `combined_RM`; metrics `sharpe`, `maxdd`, `annret`, `annvol`, `calmar`, `turnover` (two-way, times capital a year), `turnover_one_way`, `n_trades`, `hit_rate`, `t_stat`, `gross_sharpe`, `gross_annret`, `cost_drag`, `cost_bps`, `exposure`, `years`, `dsr` (`results/headline/headline.json`, net of costs) |
| `headline.exec_minute.combined.sharpe_is`, `headline.exec_vwap.combined.sharpe_is` | execution realism: Databento minute fills, participation-capped fills |
| `headline.in_sample.combined.vol_targeted.leverage_factor.mean` | any real path of `headline.json` also works as written |
| `headline.meta.is_start`, `is_end`, `oos_start`, `oos_end`, `headline.definitions.<name>` | realized spans; the code's own metric definitions |
| `runs.n_variants` | **number of strategy variants tested** (distinct step/sleeve/variant with a Sharpe in `results/runs.csv`, the same rule as the deflated Sharpe ratio); `runs.n_rows` all logged analyses |
| `sweep.n_cells`, `n_eligible`, `n_survive`, `n_survive_tradeable` | correlation sweep funnel |
| `event.n_releases`, `event.max_abs_t_primary`, `event.max_abs_t_release_day`, `event.gate` | event-study gate |
| `c1[target=bacc_handle_yoy;spec=all3;tfmsc_variant=live;covid_variant=primary].r2_os` | nowcast check; also `c5[...]` power, `c2[...]`, `c3[config=A;primary_test=True].p_net`, `c4[sleeve=ALL].n_same_sign` |
| `data.n_release_months`, `n_factors`, `n_signal_months_dev` | counts from `data/` |
| `docs.n_decisions`, `docs.last_decision` | decision log |
| `audit.n_findings`, `n_major`, `n_primary`, `n_confirmed`, `n_fixed`, `n_disclosed`, `n_lenses`, `n_inventory`, `audit.canary_sentence` | look-ahead audit (`results/lookahead_audit/`) |
| `cfg.dev_end`, `holdout_start`, `covid_start`, `covid_end`, `core`, `hedge`, `hedge_robust` | `src/config.py` |
| `spec.*` | design constants with their decision ids (`spec.json`) |
| `vol.<SYM>.adv_usd_2022_24_median` ..., `hs.<SYM>.median_eff_half_spread_bps`, `liq.<rule>.deployable_usd_per_side_median` ... | liquidity and cost inputs |
| `verdict.is_sentence`, `oos_sentence`, `cost_sentence`, `event_sentence` | full sentences chosen by fixed rules (Appendix B), safe whatever the sign of the result |
| `meta.team`, `meta.repo_url`, `meta.repro_command`, `meta.check_command` | title block (`meta.json`; the owner fills team and repo) |

Unknown key = pending marker (and the build report lists it), so ask for the number to be produced rather than typing it.

## 5. Central references (`references.json`)

Cite with `[@key]`: `faa_opsnet`, `faa_tfmsc`, `faa_tfmsc_help`, `faa_tfmsc_manual`, `faa_opsnet_defs`, `ngcb_gri`, `lvcva`, `harryreid`, `tsa_archive`, `fred`, `nj_dge`,
`databento_xnas`, `regnms`, `gensler2024`, `cboe_share`, `finra_otc`, `nyse_closing`, `nasdaq_cross`, `tethys_auction`, `toth2011`, `bouchaud2018`,
`kyle1985`, `almgren2005`, `frazzini2018`, `nosek2018`, `harvey2016`, `bailey2014` (deflated Sharpe), `bailey2017` (PBO), `white2000`, `lopezdeprado2018`,
`newey_west1987`, `benjamini1995`, `phipson2010`, `kunsch1989`, `hastie2009`, `lo2002`, `gelman_carlin2014`, `campbell_thompson2008`, `clark_west2007`,
`opensky2014`, `opensky_api`, `opensky_faq`, `opensky_terms`, `adsblol`, `faa_ladd`, `faa_adsb_privacy`, `faa_adsb_compliance`, `nv_directive002`,
`ngcb_notice_2020_19`, `nv_directive021`, `backtrader_broker`, `mckinney2010`, `harris2020`, `hunter2007`, `yfinance`.

## 6. Checks the build prints

Page count of the body (limit 5) and how full each body page is; words per section against budget; pending markers by key; unresolved or incomplete
references; spec.json against the code constants; numbers that look hand-typed (advisory); the submission checklist (`notes/RUBRIC.md` items 1-9); a scan for API-key patterns.
