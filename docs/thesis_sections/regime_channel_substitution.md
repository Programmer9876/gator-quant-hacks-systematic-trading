<!-- THESIS.md target: ADDS a new subsection "4.7 Regime change and channel substitution" (background, pre-registered design, limits) after the "4.6 Verification and reproducibility" that docs/thesis_sections/methods_engine_verification.md adds, and ADDS its results block as "8.7 Regime and online-offset variants" (the part of this file headed "Results so far", whose [PENDING] items wait for Steps 2-4). It replaces nothing: docs/THESIS.md has no regime section yet, only the covid_flag row of the 2.1 table, the COVID sentence in 2.1.4 and item 1 of 11 Limitations; add a one-line pointer to this section at each of those places. -->
<!-- MERGE NOTES for the final thesis job (invisible when rendered). (1) Citation numbers are local to this file. The comment under each reference gives its existing id where one exists: THESIS ref [9] (TSA), [6] (Harry Reid airport), [5] (NGCB gaming revenue reports), [11] (NJ DGE), [12] (AGA; this file supplies the exact per-report paths that ref 12 still marks [verify]); the LVCVA historic-statistics entry is the same source as local ref 9 of docs/thesis_sections/literature_review.md. Where the body mentions a THESIS reference it writes "reference N of docs/THESIS.md" without brackets on purpose, so the citation checker does not read it as a local marker. (2) The five SEC 10-K filings are NOT yet in docs/SOURCES.md; each reference gives company, form, fiscal period, filing date, accession number, EDGAR URL and accessed date as notes/ANALYSIS_PLAN.md (final-thesis-wave item 7) requires: add them there. (3) Numbers from data/regime/* come from the first builds of those files (regime_*.csv and nv_closure.csv written 2026-10-03 12:35 EDT; online_exposure*.csv, in_person_share_daily.csv and online_offset_summary.csv re-written 13:20 EDT), before the regime job's own review; results/opensky_round2.md (13:13 EDT) holds two-day slices only. Re-check every number under "Results so far" and in the operator tables against the final files. (4) Every [PENDING: ...] needs the real Steps 2-4, model v1, C2-C4 or bot results; none is estimated here. (5) docs/DECISIONS.md D32 says "no regime-change detector"; D38 and D39 (about 12:00 EDT the same day) supersede that for the new variants while keeping D32's hindsight variant: say so once in the merged thesis. (6) Two data-timing findings for the regime job, stated under Limits: the TSA posting schedule and the Harry Reid public dates. (7) Open design question for the Step 2 runner, stated under Limits: whether R3 is applied on top of, or instead of, the calendar covid_flag skip. (8) D32 and docs/STATUS.md quote a Sharpe of 0.82 falling to 0.73 for the simple rule B1 of the first model run; the current results/checkpoint_model_v0.md prints 0.038 for B1 on its common window, so this file quotes only the trade-level 13.5% from D32, flagged as preliminary. (9) BetMGM's revenue is not in any MGM filing (data/regime/mgm_betmgm_disclosure_scan.csv: 54 filings scanned); the regime job takes it from Entain's results releases, which are non-SEC sources and are listed as references here but not in docs/SOURCES.md yet. docs/SOURCES.md also needs data/regime/sec_filings_used.csv (64 SEC filings read by the regime job). -->

## Regime change and channel substitution

*Numbers in square brackets are citation numbers local to this file. The list at the end gives author or publisher, title, year, URL or DOI and the access date (2026-10-03) for each, and a comment beside each entry holds the quotation that supports the sentence. A number that comes from this project names its file the first time it appears. `[PENDING: ...]` marks a result that needs the real Steps 2-4, model v1, confidence C2-C4 or bot runs, which were still running when this was written; no such number is estimated here.*

Two things can break a model that was fitted on ordinary years. The first is a regime change: in March 2020 Nevada closed its casinos by order and air travel almost stopped. The second is a change of channel: part of what casinos lost in person was won back online, and a signal built from private-jet traffic sees in-person demand only. The owner called the second point a real hole in the thesis (`notes/OWNER_DIRECTIVES.md`, entry at about 12:00 on 2026-10-03).

This section sets out what happened, how far online play could have replaced in-person play and where, and the rules the project fixed in advance to deal with both. The results of those rules on the real backtest are still pending.

### In brief

- Nevada ordered all gaming shut down from 11:59 pm on 2020-03-17 and allowed casinos to reopen from 12:01 am on 2020-06-04 [1][2][3]. The Strip's gaming win fell 43.3% in 2020, and its April 2020 win was $3.4 million against $481.9 million a year earlier [4][5].
- Air travel fell first and came back slowly. The TSA's archive shows 113,147 people screened on 2020-04-14, 5.1% of the count on the same weekday of 2019 [6]. The TSA later revised its 2020 counts upward (see Limits). At Harry Reid airport, international passengers were still 80% below 2019 in 2021, when total passengers were 23% below [7][8]. Private arrivals at Las Vegas came back faster than airline arrivals: two days after the reopening they were 19% to 33% below normal, against 63% to 64% for airlines (two-day slices in `results/opensky_round2.md`).
- Nevada does not allow online casino games. Its only online products are poker and mobile sports wagering [9][10], and mobile sports win was $117.6 million in 2020, 1.5% of the state total [4]. Almost none of the Strip's loss could be offset online on the Strip itself.
- Where online casino is legal, the offset was partial. New Jersey's internet gaming win rose by $487.6 million in 2020 while land-based casino win fell by $1,174.0 million [11]. That is 41.5% of the fall, or about 15% once the growth already under way is taken out (arithmetic below).
- At the operators, online revenue was a small part of gaming revenue and the online units lost money. In 2021 it was 7.3% at MGM (its 50% share of BetMGM), 5.8% at Caesars, 6.0% at Boyd and 2.7% at Wynn (`data/regime/online_exposure.csv`). In 2020 the online lines offset 2.4% of MGM's in-person loss and 0.2% of Wynn's (`data/regime/online_offset_summary.csv`). Caesars Digital's Adjusted EBITDA was minus $476 million in 2021 [12].
- The project's answer is a set of rules fixed before any real profit and loss existed. Real-time: R1 (no trade during the Nevada closure), R2 (no trade while a frozen-baseline TSA detector says air travel is disrupted) and R3 (R1 or R2). Hindsight: A1, "trade = 0 until COVID is done" (the old D32 variant, now the headline simple one). Data-driven: A2, a model that takes regime features from travel, visits and online play and is trained on all months. Sizing: O1, which scales trades by the in-person share of revenue. Results are pending, but three facts are already clear from the inputs. R2 would have stopped none of the March 2020 trades, while R1 as first written removes one that was entered before the closure was announced; a look-ahead audit flagged that (`results/tables/trades_planned_A.csv` and its siblings, `data/regime/regime_daily.csv`, `results/lookahead_audit/regime_online.md`). The TSA numbers behind R2 are a later, revised vintage. And the O1 scale factor is exactly 1.000 until 2021-03-04 and never leaves the range 0.923 to 1.005 in the development sample (`data/regime/in_person_share_daily.csv`).

### What happened in 2020

#### Nevada closed its casinos by order

| Date | What changed | Source |
|---|---|---|
| 2020-03-17 | The governor orders every gaming device, machine, table and game shut down by 11:59 pm; licensed online gaming and mobile wagering are exempt. The Gaming Control Board (NGCB) enforces it the same day for 30 days. Directive 002 is signed on 03-18 and records that the order was given verbally on 03-17. | [1][2] |
| 2020-04-02 | Directive 010 (issued 04-01) extends the shutdown to 11:59 pm on 04-30. | [13] |
| 2020-05-01 | Under Directive 016 (issued 04-29), gaming may not resume until the Board deems it safe. The Board issues reopening policies, including a cap of 50% of the fire-code occupancy of each gaming area. | [14] |
| 2020-05-28 | Directive 021 ends Directive 002 and tells the Board to plan a phased resumption "with openings commencing no sooner than 12:01 am June 4, 2020". | [3] |
| 2020-06-04 | Gaming operations are authorized to resume, under the Board's health and safety policies. | [15][14] |
| 2020-11-24 | Directive 035: gaming-floor occupancy cut to 25% of capacity. | [16] |
| 2021-02-16 | Directive 037: 35% of capacity, then 50% from 2021-03-15. | [17] |
| 2021-05-01 | County plans take over: Clark County 80%, rising to 100% once 60% of eligible residents had a first vaccine dose. | [18] |
| 2021-06-01 | The Board rescinds all COVID-19 mitigation protocols. No Nevada county keeps an occupancy or distancing limit for gaming. | [19] |

Two details matter for the rules. The order took effect at 11:59 pm on 2020-03-17 and was announced that afternoon, so rule R1 starts on 2020-03-17 and runs to 2020-06-03, which is 79 calendar days (`data/regime/regime_daily.csv`). The Board itself speaks of a 78-day closure, one day fewer than R1's window, which fits a count that starts on 03-18, and says the whole industry was closed within 24 hours of the directive [15].

The reopening was also not a return to normal. Capacity limits lasted almost another year. The full list of steps, with sources, is in `data/regime/nv_closure.csv`.

#### Air travel collapsed first and recovered slowly

The TSA's daily checkpoint counts are the cleanest national measure of air travel from 2019 on. The table shows the average number of people screened per day [6].

| Month | Mean per day, 2019 | Mean per day, later year | Later year as % of 2019 |
|---|---:|---:|---:|
| February | 2,090,555 | 2,135,856 (2020) | 102.2% |
| March | 2,345,638 | 1,197,117 (2020) | 51.0% |
| April | 2,325,167 | 136,261 (2020) | 5.9% |
| May | 2,405,884 | 252,961 (2020) | 10.5% |
| June | 2,549,645 | 511,052 (2020) | 20.0% |
| December | 2,357,661 | 896,292 (2020) | 38.0% |
| June | 2,549,645 | 1,908,501 (2021) | 74.9% |
| December | 2,357,661 | 1,914,180 (2021) | 81.2% |

The monthly means are computed from `data/factors/extra_daily.csv` (series `tsa_checkpoint_travelers`). The collapse took about three weeks: the daily count fell 83.5% between 2020-03-01 (2,353,150) and 2020-03-23 (388,154). The lowest day was 2020-04-14, with 113,147 people, against 2,208,688 on the same weekday of 2019, or 5.1% [6]. We re-read the TSA archive pages for 2019, 2020 and 2021, and all 1,096 daily values equal the values in that file [6].

Two cautions apply to these numbers. They are the TSA's figures as shown today. The TSA says its archive "has been updated including Known Crewmembers and later flight travel numbers" [6], and the project's look-ahead audit compared them with archived copies of the TSA page and found that values first posted in 2020 were later revised up, by a median of 9.0% for the snapshot of 2020-07-01 and 5.5% for 2021-01-01 (`results/lookahead_audit/factor_library.md`, finding 5). And the TSA began posting daily numbers only in March 2020 [20], so no TSA-based detector could have run before then.

Private flying fell less than airline traffic, but still sharply. At the three Las Vegas airports, air-taxi plus general-aviation operations were 75.3% lower than a year earlier in April 2020 and 69.2% lower in May, against 53.3% and 37.1% lower for the rest of the country (`data/model_data.csv`, columns `vegas_yoy` and `natl_control_yoy`, built from the FAA operations counts of reference 1 of docs/THESIS.md). This is the owner's point that air travel kept mattering during the crisis.

A finer view comes from the OpenSky round-2 snapshot (`results/opensky_round2.md`). It compares arrivals at Harry Reid airport with the same weekdays of spring 2019, using OpenSky (reference 25 of docs/THESIS.md) and the FAA TFMSC counts (reference 2 of docs/THESIS.md). The slices are two days each, so read the direction, not the decimals. On 2020-04-15 and 04-16, with the casinos closed, arrivals of business jets and turboprops were 77.5% lower in OpenSky and 80.3% lower in TFMSC, and airline-type arrivals were 76.1% and 77.7% lower. On 2020-06-04 and 06-05, the first two days after the reopening, private arrivals were 18.9% lower in OpenSky and 33.3% lower in TFMSC, while airline arrivals were still 64.4% and 62.9% lower. Private flying therefore fell as hard as airline traffic during the closure and recovered much faster at the reopening. The full eight-day windows and three more windows wait for OpenSky's daily credit refill: [PENDING: results/opensky_round2.md, windows P6, P9 and P10 and the full P7 and P8].

#### Visits, airport traffic and gaming win

| Measure | 2019 | 2020 | 2021 |
|---|---:|---:|---:|
| Visitors to Las Vegas [8] | 42,523,700 | 19,031,100 (-55.2%) | 32,230,600 (-24.2%) |
| Harry Reid airport passengers, total [8][7] | 51,528,524 | 22,200,595 (-56.9%) | 39,710,493 (-22.9%) |
| of which international [7] | 3,806,241 | 781,280 (-79.5%) | 757,642 (-80.1%) |
| Las Vegas Strip gaming win, $ million [4] | 6,587.5 | 3,733.4 (-43.3%) | 7,076.5 (+7.4%) |
| Nevada gaming win, $ million [4] | 12,031.5 | 7,873.3 (-34.6%) | 13,429.9 (+11.6%) |

Percentages in the 2020 and 2021 columns are changes from 2019. The international totals are sums of the monthly reports in `data/factors/harry_reid_monthly.csv`; the same file's yearly totals for all passengers equal the LVCVA figures exactly.

The monthly figures show how complete the stop was. LVCVA counted 106,900 visitors in April 2020, 97.0% fewer than a year earlier (`data/factors/lvcva_monthly.csv`, built from reference 7 of docs/THESIS.md). Harry Reid had no international passengers at all in April 2020 against 322,256 a year earlier, and 152,470 passengers in total, 96.4% fewer [7]. The Strip's gaming win was $3,396,919 in April 2020 and $3,769,618 in May 2020, against $481,855,234 and $517,347,625 a year earlier [5].

Two features of the recovery matter later. International travelers came back last: by 2024 their total was still 2.6% below 2019, while total passengers had passed 2019 in 2022 (`data/factors/harry_reid_monthly.csv`). And the link between visitors and win moved: the Strip's win in 2021 was 7.4% above 2019 with 24.2% fewer visitors [4][8].

#### Casino stocks fell before the order

The table uses closing prices from `data/ohlcv_daily.csv` (Yahoo! Finance daily prices pulled with the `yfinance` client, reference 43 of docs/THESIS.md). SPY is the S&P 500 ETF. 2020-02-19 is its last high close before the crash, 2020-03-16 is the day before the Nevada order, and 2020-03-23 is its low close.

| Change in closing price | MGM | WYNN | RRR | BYD | SPY |
|---|---:|---:|---:|---:|---:|
| 2020-02-19 to 03-16 | -68.1% | -59.8% | -77.0% | -68.2% | -29.1% |
| 2020-03-16 to 03-23 | -10.7% | +5.1% | +22.6% | +12.3% | -7.0% |
| 2020-03-23 to 03-27 (the planned Sleeve A trade) | +33.2% | +10.0% | +31.7% | +25.7% | +13.7% |
| 2020-03-23 to 06-03 (casinos still closed) | +121.4% | +62.4% | +98.8% | +88.2% | +40.0% |

Using dividend-adjusted closes changes each figure by less than one percentage point.

The stocks had lost most of their value before the order and rose steeply while the casinos were still dark. Prices moved on expectations, not on operations. A rule that waits for an order or for travel data therefore cannot protect against the first drop. What it can do is keep the strategy out of a market whose prices were driven by that event.

The planned Sleeve A trade was entered on 2020-03-23 and exited on 2020-03-27 (`results/tables/trades_planned_A.csv`). `docs/DECISIONS.md` D32 records a preliminary figure of about 13.5% of notional for it, earned from crash volatility and not from jets information. That figure comes from a proxy target, not from the engine's costed returns. The trade's weight was -1.58, which means short the MGM and WYNN basket against the RRR and BYD hedge, and the table shows why it paid: the hedge names rebounded more (equal-weighted +28.7%, against +21.6% for the basket). The real Step 2 figure is [PENDING: Step 2 per-trade result for the 2020-03-23 trade].

### Channel substitution: how far did online replace in-person?

#### Nevada: online casino is not allowed

Nevada law separates "interactive gaming" from sports betting. The statute defines interactive gaming as gambling games played through communications technology. It says the term "includes, without limitation, Internet poker" and "does not include" race books and sports pools that take wagers by approved communications technology [10].

The Gaming Commission's Regulation 5A.140 then says operators "shall not accept or facilitate a wager" on any game other than poker and its approved derivatives. The section's history line reads "Adopted: 12/11. Amended: 10/13.", so the rule applied unchanged through 2019-2021 [9].

In plain terms, a person in Nevada could play online poker and bet on sport from a phone, but could not play online slots, blackjack or roulette. Directive 002 drew the same line: the shutdown "does not extend to licensed online gaming or mobile wagering operations" [1]. The American Gaming Association (AGA) counts four iGaming markets for 2020 and says its total is "excluding Nevada online poker" [21].

What Nevada does allow is small. The NGCB's statewide table has a "Sports - Mobile" line: $117.6 million of win in 2020 and $194.3 million in 2021, which is 1.5% and 1.4% of statewide gaming win [4]. Online poker is not shown separately. The Strip's own win fell by $2,854 million in 2020, so even if every dollar of mobile sports win had been earned on the Strip, which it was not, it would equal 4.1% of that drop.

This is the key point of the section. Any online offset to the Strip's in-person loss was earned by the same companies in other states, through online units that the Strip's own gaming win never shows and that a Las Vegas jets signal cannot see.

#### New Jersey and the United States

New Jersey is the nearest test. Its Atlantic City casinos closed at 8:00 pm on 2020-03-16 and began reopening on 2020-07-02, while internet gaming kept running [22][23].

| $ million | 2019 | 2020 | 2021 |
|---|---:|---:|---:|
| Land-based casino win [11][23] | 2,686.5 | 1,512.5 (-43.7%) | 2,554.5 (-4.9%) |
| Internet gaming win | 482.7 | 970.3 (+101.0%) | 1,366.9 (+183.2%) |
| Sports wagering gross revenue (retail and online together) | 299.4 | 398.5 (+33.1%) | 815.8 (+172.5%) |
| Total gaming revenue | 3,468.6 | 2,881.4 (-16.9%) | 4,737.1 (+36.6%) |
| Internet gaming as % of total | 13.9% | 33.7% | 28.9% |

Percentages in the 2020 and 2021 columns are changes from 2019. The 2019 and 2020 columns come from the December 2020 release and the 2021 column from the December 2021 release, which revises 2020 casino win down by $1.5 million; we use the original. The monthly file `data/factors/online_gambling_monthly.csv` carries the same series, and its yearly sums are within $0.5 million of the releases' totals.

The offset can be read off the table, with a warning. Land-based casino win fell by $1,174.0 million between 2019 and 2020, and internet gaming win rose by $487.6 million. That is 41.5% of the fall, or 50.0% if the $99.1 million rise in sports wagering, retail and online together, is added.

Part of that growth was not substitution. The DGE reported internet gaming win up 64.5% in the first three months of 2020, before most of the closure [24]. At that pace for the whole year it would have reached $794.0 million, and the $176.3 million above that line is 15.0% of the land-based fall. This is arithmetic done for this thesis from the DGE totals, not a DGE statement, and a slower pre-COVID pace would give a larger share. So for New Jersey in 2020 the honest range is about 15% to 41% of the land-based loss replaced online, depending on how much of the growth would have happened anyway.

The deepest month shows the same thing. In April 2020, with the casinos shut, total New Jersey gaming revenue was 68.9% below April 2019 although internet gaming win more than doubled to $80.0 million, up 118.6% [22]. Adoption is not a constant either. Internet gaming was 13.9% of New Jersey's total in 2019, 33.7% in 2020 (96.9% in April 2020 alone) and 28.9% in 2021.

The national picture from the AGA is the same in kind and smaller in scale.

| U.S. commercial gaming | 2019 | 2020 | 2021 |
|---|---:|---:|---:|
| Total gaming revenue, $ billion | 43.65 [25] | 29.98 (-31.3%) [21] | 53.0, a record [25] |
| iGaming revenue, $ billion | not given | 1.55 (+198.9%) [21] | 3.71 [25] |
| Sports betting revenue, $ billion | not given | 1.53 (+68.9%) [21] | 4.29 [25] |
| Sports betting plus iGaming as % of total | 3% [21] | more than 10% [21] | 15.1% [25] |

AGA's +198.9% on $1.55 billion implies that iGaming grew by about $1.0 billion in 2020, while total revenue fell by $13.7 billion. The online gain was small next to the loss, and part of the jump in the online share, from 3% to more than 10%, is the shrinking total underneath it.

#### What peer-reviewed studies say

The studies below ask how people and markets switched between land-based and online play. None of them is about Las Vegas visitors specifically. Industry-sponsored reports on whether online casino helps or hurts land-based casinos are left out because they are not peer reviewed.

| Study | Setting and data | Finding on online versus land-based play |
|---|---|---|
| Xuereb et al. (2021), *International Gambling Studies* [26] | 424 U.S. adults who gambled, surveyed on 2020-04-09 | Online gambling fell overall after casinos closed. 15% of those with no earlier online play moved online, and they had more problem-gambling symptoms and lower income |
| Gainsbury et al. (2021), *Journal of Addiction Medicine* [27] | 764 Australian adults, after the 2020 venue shutdown | Median gambling frequency fell, online and overall. Most people moderated their gambling when venues were closed |
| Håkansson (2020), *International Journal of Environmental Research and Public Health* [28] | 2,016 Swedish web-panel members | 4% reported an overall increase. The ratio of people reporting an increase to those reporting a decrease was 0.62 for online casinos, 0.76 for online horse betting and 0.11 for sports betting |
| Auer and Griffiths (2022), *International Journal of Mental Health and Addiction* [29] | Tracking data on 133,286 online casino players of one European operator, January to May 2020 | The number of active online casino players rose while the average daily bet fell |
| Auer, Malischnig and Griffiths (2023), same journal [30] | 5,396 sports bettors of one operator | No conversion of money from sports betting into online casino games |
| Brodeur et al. (2021), *Progress in Neuro-Psychopharmacology and Biological Psychiatry* [31] | Scoping review of 24 articles | Gambling often decreased or stayed the same. The minority who gambled more were often problem gamblers |
| Can, Nichols and Pyun (2026), *Journal of Gambling Studies* [32] | State casino revenue after the 2013 online legalizations in New Jersey and Delaware (before COVID) | Land-based revenue fell a persistent 13% after online casino legalization: 18% in New Jersey, where a large online market emerged, and no detectable fall in Delaware, where it stayed negligible |

Read together, the person-level studies from the first months of the pandemic say that most gamblers cut back when venues closed, and that the minority who moved online were disproportionately higher-risk and lower-income. The market-level evidence says that where online casino was legal and mature, it took a real share of land-based revenue.

So substitution was real but partial. It was concentrated in a minority of customers, and it depended on whether the online product was legal and available. That is the part of the owner's concern about how much depends on user behavior, and it is why the project does not fit a substitution parameter.

#### What the operators report

Rule O1 needs each operator's online revenue as a share of its gaming revenue, stamped with the date the number first became public. `data/regime/online_exposure.csv` holds that series, built from SEC filings. Gaming revenue is the casino line of the income statement plus any online revenue booked outside it. Figures are in the order 2019 / 2020 / 2021, and "n/d" means the company had not disclosed the number.

| Company | What counts as online revenue | Online revenue, $ million | Share of gaming revenue | First public |
|---|---|---|---|---|
| MGM Resorts [33] | 50% of BetMGM's revenue. BetMGM is an equity-method joint venture with Entain, so its revenue is not in MGM's statements | n/d / 89.0 / 425.0 | n/d / 3.0% / 7.3% | 2021-03-04 and 2022-03-03, in Entain's results [34][35] |
| Caesars Entertainment [12] | Caesars Digital segment, which also holds retail sportsbooks | 26 / 95 / 337 | 1.4% / 4.1% / 5.8% | 2022-02-24, in the 2021 annual report |
| Wynn Resorts [36] | Wynn Interactive segment | 0 / 6.2 / 59.4 | 0.0% / 0.5% / 2.7% | 2022-02-28, in the 2021 annual report |
| Boyd Gaming [37][38] | "Online" segment, recast in later filings. The 5% FanDuel stake is an investment, not revenue | n/d / n/d / 172.5 | n/d / n/d / 6.0% | 2024-02-26, in the 2023 annual report |
| Red Rock Resorts [39] | None. Internet gaming is described only as competition | 0 / 0 / 0 | 0% | each year's annual report |

MGM's own filings never state BetMGM's revenue. A scan of 54 of its 10-Ks, 10-Qs and earnings releases from 2019-01 to 2025-02 found no such statement (`data/regime/mgm_betmgm_disclosure_scan.csv`). BetMGM's revenue comes from Entain: $178 million for 2020 [34] and net gaming revenue of about $850 million for 2021 [35]. The 50% share is the $89.0 million and $425.0 million in the table. Boyd's 2021 online revenue, $172.5 million, first appeared in the annual report for 2023, which recast earlier years [38].

The next table sets the online lines against the in-person loss, taking the casino line as in-person revenue (`data/regime/online_offset_summary.csv`).

| Company | Change in in-person gaming revenue, 2019 to 2020 | Change in online revenue | Online as % of the in-person loss | 2019 to 2021: in-person / online / % |
|---|---:|---:|---:|---|
| MGM | -$3,646 million | +$89 million | 2.4% | -$1,155 million / +$425 million / 36.8% |
| Wynn | -$3,337 million | +$6 million | 0.2% | -$2,441 million / +$59 million / 2.4% |
| Boyd | -$708 million | not disclosed | 0%, understated | +$222 million / +$173 million / not meaningful |
| Red Rock | -$220 million | 0 | 0% | +$158 million / 0 / not meaningful |

Caesars is left out because the 2020-07-20 merger with Eldorado Resorts makes its two years not comparable. MGM's 2021 percentage is large because the in-person gap had shrunk by then (in-person revenue was 82% of its 2019 level), and because it counts half of BetMGM's revenue, not MGM's own.

The filings add three points.

1. **In 2020, the year of the closure, online lines offset a few percent at most of what the operators lost in person.** The reason is where the loss fell. MGM's Las Vegas Strip Resorts segment alone lost $3,585 million of revenue between 2019 and 2020, 46% of MGM's total fall of $7,738 million [33], and Nevada does not allow online casino.
2. **The online units lost money while they grew,** so an in-person share measured in revenue overstates the economic offset. MGM's share of BetMGM's result was $(15.8) million, $(61.7) million and $(211.2) million in 2019, 2020 and 2021. Caesars Digital's Adjusted EBITDA was $13 million, $26 million and $(476) million. Wynn Interactive's Adjusted Property EBITDA was $(7.4) million in 2020 and $(267.4) million in 2021 [33][12][36].
3. **At MGM the online business is an equity stake,** so its effect on the stock runs through a loss share and capital calls ($80 million in 2020, $225 million in 2021), not through revenue [33].

### Design: what the project fixed in advance

#### Principles

The owner framed the problem as a simple case, "trade = 0", and a complex case, the online offset. The primary specification does not change. It is the three sleeves of `HANDOFF.md` (A, B_live and C20), which skip signal months flagged `covid_flag` (2020-03 to 2022-06). Everything below is a logged variant, reported next to it.

The rules were written into `notes/ANALYSIS_PLAN.md` ("REGIME + ONLINE-OFFSET PRE-REGISTRATION") and `docs/DECISIONS.md` D38 and D39 at about 12:00 on 2026-10-03, before any real Step 2-4 profit and loss existed. They are not blind to the event: the March 2020 trade had already been discussed (D32). They replace D32's earlier decision, taken at 07:15 the same day, not to build a detector. At about 12:55 the owner added two approaches for the final retrain (D43, the owner addendum in the same section of the plan), also fixed before any real profit and loss existed. A1 is the simple one, "trade = 0 until COVID is done", which is D32's hindsight variant promoted to headline status. A2 is data-driven: let the model learn the regime from online and other casino traffic. R3 stands next to A1 as the real-time alternative. Everything in this section is development sample, through 2024-12-31; the holdout is run once, after all training (D44). Four principles shaped the rules.

1. **Domain-based, not price-based.** COVID was a black swan: an event that is unpredictable, has a massive impact, and is explained only after the fact [40]. A study of market history back to 1900 finds that no earlier pandemic moved stock prices as forcefully, and traces the reaction to government restrictions on commercial activity and social distancing [41]. There is no earlier episode of this kind on which a price-based threshold could be validated, whereas the cause, closure orders and collapsing travel, can be observed directly.
2. **As simple as "trade = 0".** When a rule fires, the weight is zero and no trade is made. This follows the engine rule that a zero-weight signal is not a trade (D19).
3. **No fitted parameters.** Every threshold is a round number fixed in advance, and a sensitivity grid is reported.
4. **A safety rule, not an edge.** There is one black swan in the sample, so any rule is partly shaped by it. It is reported as a safeguard.

#### Why no finance indicators

The owner ruled out the usual finance indicators such as the VIX. The reasons are the four principles above, and one more: such indicators measure fear, which also rises when the mechanism the strategy trades is intact. In `data/prices_daily.csv` the VIX closed above 30 on 48 days in 2022, a year in which Nevada casinos operated without restrictions.

The cost should be stated plainly. In March 2020 a VIX filter would have switched on earlier than the domain rules. The VIX first closed above 30 on 2020-02-27 (39.16), 19 days before the Nevada order, while R1 starts on 03-17 and R2 on 04-01. The thesis lists a VIX>30 filter for Sleeve A among its other logged variants (section 6), not as a regime rule. Neither the rules nor the A2 regime features use prices.

#### The rules

| Name | What it does | Fixed in advance | Information used and when it is public |
|---|---|---|---|
| R1 closure | As pre-registered: no trade whose holding window overlaps the Nevada closure, 2020-03-17 to 2020-06-03 inclusive. The look-ahead audit notes that this drops trades entered before the closure was announced. The real-time form skips only trades entered once the closure is in force and closes open positions at the next open | The window dates | The governor's order and the NGCB notice, public on 2020-03-17 |
| R2 air-travel disruption | No trade whose entry falls while the state is DISRUPTED. x is the 28-day average of TSA daily travelers and N is the average of x over the prior 365 days. The state turns DISRUPTED when x is below 0.50 N, and the baseline B = N at that moment is frozen. It returns to NORMAL when x is at least 0.85 B and at least 28 days after onset | 0.50, 0.85, 28 days, 365 days. Sensitivity: onset 0.40 and 0.60, recovery 0.80 and 0.90. Before the TSA series has a full baseline (first value 2019-01-01, first N on 2020-01-28) the state is NORMAL by rule | TSA daily counts, treated as public the next day |
| R2 robustness | The same rule on Harry Reid monthly total passengers and on monthly international passengers. N is the mean of the prior 12 months, and "28 days" becomes the next month | The same thresholds | The airport's monthly report, on its own public date. An idealized version dated month-end plus 35 days is also reported, as an assumption |
| R3 | R1 or R2: the main regime variant | None | Both |
| A1 "trade = 0 until COVID is done" (D32, D43) | No trade whose holding window touches 2020-03-01 to 2022-06-30. For the model, training rows in that window are dropped too. Headline simple variant. Sensitivity `covid_flat_to_2021`: the window ends 2021-12-31 | The calendar window | Known only in hindsight, shown next to R3 |
| A2 data-driven regime model (D43) | Model feature set F5 is the feature set F4 (which adds the casino-plane index) plus regime features: New Jersey internet-gaming growth, the AGA online share where available, the operators' in-person share (O1), the TSA 28-day level against its frozen baseline, growth in Harry Reid total and international passengers, and growth in LVCVA visitor volume. Trained on all development months, COVID included, with O1 sizing. The ridge, elastic-net, logistic and gradient-boosting versions are added trials | No regime threshold; the model weights are fitted, as in every model trial | Each input only after its public date |
| O1 `inperson_scaled` | Multiply each trade's weight by the mean in-person share of the basket (MGM, WYNN) divided by that of the hedge (RRR, BYD), as known at decision time, capped to the range 0.5 to 1.5. The in-person share is 1 minus online revenue divided by gaming revenue, from SEC filings (BetMGM's revenue from Entain's results) | No fitted parameter | Each operator's latest filing, dated by its filing date |

Which of these could have been run in real time:

| Variant | Real-time? | Caveat |
|---|---|---|
| R1 as pre-registered | No | The window test uses the closure to drop trades entered before it was announced |
| R1, entry-state form | Yes | Not the pre-registered text; [PENDING: which form Steps 2-4 use] |
| R2 | Yes | The TSA values are a later vintage, and the series started in March 2020 |
| R3 | Only with the entry-state form of R1 | |
| A1 | No | The calendar window is known only in hindsight |
| A2 | Yes, if every input is dated by its public date | The TSA and airport dates carry the limits listed below |
| O1 | Yes | Each share is known only from its filing date, which can be late |

Freezing the baseline matters. Without it, a detector that compares today with the last 365 days would slowly accept the depressed COVID level as normal and switch itself off while air travel was still far below its usual level.

O1 is the dock on in-person revenue that the owner asked for, with the size of the dock taken from filings instead of a fitted parameter. The thesis also reports national context beside it, the New Jersey internet-gaming share and the AGA figures above.

Information timing follows the project's rule (`docs/DECISIONS.md` D3): anything with a public date is usable from 17:00 New York time that day, so an entry at the open of session S may use only the flag dated S minus one calendar day. Every variant is logged to `results/runs.csv` and counts as a trial for the Deflated Sharpe Ratio (reference 32 of docs/THESIS.md).

#### How the flags line up

Each row shows the flags in `data/regime/regime_daily.csv` on the date the information was public. A 1 means no trade.

| Date | Event | R1 | R2 | R3 |
|---|---|:-:|:-:|:-:|
| 2020-02-19 | SPY closes at its pre-crash high | 0 | 0 | 0 |
| 2020-03-16 | Casino stocks are 60% to 77% below 02-19; Atlantic City casinos close at 8 pm | 0 | 0 | 0 |
| 2020-03-17 | Nevada orders gaming shut down | 1 | 0 | 1 |
| 2020-03-23 | Planned Sleeve A entry. The TSA 28-day average, from data through 03-22, is 73.3% of normal | 1 | 0 | 1 |
| 2020-04-01 | The TSA 28-day average of 03-31 is 47.7% of normal, so R2 turns on | 1 | 1 | 1 |
| 2020-06-04 | Casinos reopen | 0 | 1 | 1 |
| 2021-06-01 | Nevada rescinds its capacity limits | 0 | 1 | 1 |
| 2021-07-06 | The TSA 28-day average of 07-05 is back above 85% of the frozen normal | 0 | 0 | 0 |
| 2022-06-30 | End of the calendar COVID window of the primary spec and of D32 | 0 | 0 | 0 |

The table makes one point plainly: R2 would not have stopped either March 2020 entry (2020-03-02 and 2020-03-23). R1 as first written removes both trades, but the 03-02 trade only because it looks ahead at the holding window (see Limits). R2 matters for the recovery, where it ends about a year before the calendar window does.

### Results so far

The files read below are first builds, written on 2026-10-03 (`data/regime/regime_*.csv` at 12:35, the online-share files at 13:20 New York time), and the regime job had not yet reviewed them. The real Steps 2-4 results are not in yet.

#### Detected periods

The periods below are from `data/regime/regime_periods.csv`, with the pre-registered settings (onset 0.50, recovery 0.85). "Knowable" is the first date the flag could be used.

| Detector | Onset (data day) | Knowable | Back to normal (data day) | Knowable |
|---|---|---|---|---|
| R1 Nevada closure | 2020-03-17 | 2020-03-17 | 2020-06-03 | set by Directive 021, issued 2020-05-28 |
| R2 TSA, 28-day average | 2020-03-31 | 2020-04-01 | 2021-07-05 | 2021-07-06 |
| Harry Reid total passengers, file's own dates | 2020-03 | 2021-08-16 | 2021-06 | 2022-01-24 |
| Harry Reid international passengers, file's own dates | 2020-03 | 2021-08-16 | 2022-10 | 2023-01-26 |
| Harry Reid total, month-end plus 35 days (assumed) | 2020-03 | 2020-05-05 | 2021-06 | 2021-08-04 |
| Harry Reid international, month-end plus 35 days (assumed) | 2020-03 | 2020-05-05 | 2022-10 | 2022-12-05 |

The same file's daily flags (`data/regime/regime_daily.csv`) count 79 days for R1, 461 for R2 on TSA data (2020-04-01 to 2021-07-05) and 476 for R3 (2020-03-17 to 2021-07-05).

The sensitivity grid (`data/regime/regime_sensitivity.csv`) moves the TSA onset between 2020-03-27 (threshold 0.60) and 2020-04-03 (threshold 0.40). It moves the end between 2021-06-21 (onset 0.40, recovery 0.80) and 2022-03-31 (onset 0.60, recovery 0.90). One episode is found in every setting.

International passengers came back last, as the owner expected. Total airport passengers reach 85% of the frozen normal in June 2021, international passengers only in October 2022.

Two caveats come from the look-ahead audit (provisional, `results/lookahead_audit/`). First, the TSA values are a later vintage. If the 2020-21 values were 5.5% lower, as the revisions suggest, the 0.85 recovery date would move from 2021-07-05 to 2021-08-01, and with a 9% haircut to 2022-05-17. At the 0.80 threshold the dates would be 2021-07-02 and 2021-07-14, against 2021-06-22 now (`factor_library.md`, finding 5). Second, the month-end plus 35 days airport version is optimistic: the airport's observed lag was longer than 35 days in 13 of 38 development months and reached 87 days (`regime_online.md`, finding 2).

#### The O1 scale factor

`data/regime/in_person_share_daily.csv` turns the filing-dated shares into a daily factor: the basket's mean in-person share divided by the hedge's, carried forward from each filing date. No operator had published an online figure before 2021-03-04, so the factor is exactly 1.000 on every day from 2015 to 2021-03-03, including all 2020 trades. After that it steps as new numbers appear.

| From | Factor | What entered |
|---|---:|---|
| 2021-03-04 | 0.985 | MGM's share for 2020 (3.0%) |
| 2022-02-25 | 1.000 | MGM's annual report for 2021 appears without a BetMGM figure; Entain's follows on 03-03 |
| 2022-02-28 | 0.986 | Wynn's share for 2021 (2.7%) |
| 2022-03-03 | 0.950 | MGM's share for 2021 (7.3%) |
| 2023-02-24 | 0.931 | MGM's share for 2022 (11.2%) |
| 2023-02-27 | 0.923 | Wynn's share for 2022 (4.2%) |
| 2024-02-23 | 0.935 | MGM's share for 2023 (10.8%) and Wynn's for 2023 (2.2%) |
| 2024-02-26 | 1.005 | Boyd's online segment first appears in a filing and enters the hedge (13.9% for 2023) |

The factor never leaves the range 0.923 to 1.005 in the development sample, far inside the cap of 0.5 to 1.5, so on revenue shares the dock trims weights by at most 7.7% and raises them by at most 0.5%. The file carries a second version that also updates with quarterly filings (columns ending `_latest`); it ranges from 0.923 to 1.031. Boyd's online business is invisible to O1 until 2024-02-26, so in 2021-2023 the hedge looks more purely in person than it was. [PENDING: which version Step 2 uses, and the effect of the factor on Sharpe ratio and drawdown]

#### What the rules touch in the development sample

The planned-trade lists written before the engine ran (`results/tables/trades_planned_A.csv` and its siblings) show how few trades are involved. The counts apply R1 to the holding window as pre-registered, and also in its entry-state form (the closure flag of the day before entry). R2 is applied to the entry date, R3 is R1 as pre-registered or R2, and A1 and D32 use the window 2020-03-01 to 2022-06-30. All use `data/regime/regime_daily.csv`.

| Planned list | Trades, 2017-2024 | R1 as pre-registered (window overlap) | R1, entry-state form | Entered while R2 is on | R3 with the pre-registered R1 | A1 and D32 window |
|---|---:|---:|---:|---:|---:|---:|
| Sleeve A | 66 | 1 (2020-03-23 to 03-27) | 1 | 0 | 1 | 2 |
| Sleeve B, live timing | 66 | 1 (2020-03-02 to 03-27) | 0 | 0 | 1 | 2 |
| Sleeve B, long-range share variant | 66 | 1 (2020-03-02 to 03-27) | 0 | 0 | 1 | 2 |
| Sleeve C, 20-day hold | 31 | 0 | 0 | 0 | 0 | 1 |
| Sleeve C, 5-day hold | 32 | 0 | 0 | 0 | 0 | 0 |

The primary specification already skips signal months 2020-03 to 2022-06, so these lists hold no entry between 2020-03-28 and 2022-07-31. R2 therefore has nothing left to remove from the primary trade lists.

The two forms of R1 differ on the two Sleeve B trades entered on 2020-03-02, before the closure was announced. The audit measured the gross return of the live-timing one at minus 1.53% of notional with no costs (`results/lookahead_audit/regime_online.md`, finding 1), so dropping it with the window rule flatters the R3 variant by about 1.5% of notional. With the entry-state form, R1 and R3 touch one trade in the whole list, Sleeve A's entry on 2020-03-23. These lists are plans, not results, and the real Step 2 lists may differ.

#### Still pending

- [PENDING: Steps 2-4 on real data for R1, R2, R3, A1, `covid_flat_to_2021` and O1 next to the primary spec: trades kept and dropped, net Sharpe ratio, maximum drawdown, turnover and trade count per sleeve, with costs]
- [PENDING: which form of R1 Steps 2-4 use (window overlap or entry-state), and whether R3 is applied on top of the calendar skip (then it changes only the March 2020 trades above) or instead of it (then it also admits signal months 2021-07 to 2022-06, which the primary spec skips)]
- [PENDING: model v1 with the A2 regime features, and confidence checks C2-C4, with the regime variants]
- [PENDING: the Sleeve C sensitivity with a real-time COVID exclusion in the z-score history, which the audit asks for]
- [PENDING: R2 under a haircut to the 2020-21 TSA values, as the audit suggests]
- [PENDING: results/opensky_round2.md, the full eight-day windows for the closure and the reopening and the 2018, 2021 and 2022 windows]

### Limits

1. **One black swan.** Every rule here was set knowing what 2020 looked like. The thresholds are round numbers fixed before any profit and loss existed, but the sample has no second episode on which to test them. They are safety rules, not evidence of skill.
2. **The rules react after the event, and R1 as first written looks ahead.** The casino stocks had lost 60% to 77% by the day before the order, and the TSA detector turned on 15 days after it. R1 as pre-registered drops a trade because its holding window overlaps the closure, which removes the Sleeve B trade entered on 2020-03-02 using news from 15 days later. The look-ahead audit calls this a major finding. The fix is the entry-state form, with open positions closed at the next open.
3. **National data for a local shock.** The TSA series covers the whole country, so a shock confined to Las Vegas would not trip R2. The Harry Reid series is local but monthly. R2 also measures airline passengers, and private flying recovered faster: two days after the reopening, private arrivals at Las Vegas were 19% to 33% below normal while R2 stayed on for another 13 months. R2 may therefore keep a private-jet strategy out longer than it needs to be. Steps 2-4 will show what that costs.
4. **The TSA numbers are a later vintage and had a late start.** The TSA began posting daily numbers in March 2020 [20], so the one-year normal level of R2 rests on 2019 values that appeared as calendar-dated data only later (`results/lookahead_audit/factor_library.md`, finding 4). Before the series existed the state is NORMAL by rule, and the audit finds the R2 flag itself unaffected, because its onset (2020-04-01) comes after the earliest public use it found (2020-03-30). The 2020 values were revised up after first posting (median +5.5% to +9%, maximum +31%), which moves R2's recovery date, as shown above. Any model feature that uses the TSA ratio before April 2020 would leak; the audit has flagged the A2 feature and a model control for this (`results/lookahead_audit/regime_online.md`, finding 3, and `factor_library.md`, findings 4 and 10).
5. **Other data-timing limits.** The public dates in the airport file for 2019-01 to 2021-04 are all in August 2021, when the airport appears to have re-published its archive, so the strict airport detectors are blind until 2021-08-16 (`src/step0x_regime.py`). Elsewhere the dates are PDF creation dates, which can be a day or more before posting. The month-end plus 35 days version is an assumption, not an observed date, and it is optimistic. The TSA page says numbers "are updated Monday through Friday by 9 a.m." [6], so weekend days are not public on the next calendar day, which is the rule the project file uses. The audit counts 626 of 2,191 development TSA rows dated one or two days too early. That does not matter for entries at a session open, but it would for a bot acting on a weekend row.
6. **The online offset is hard to measure.** Adoption changes quickly: New Jersey's internet share went from 13.9% to 33.7% to 28.9% in three years. A filing gives one number per quarter or year, stamped with its filing date, so the share used is always stale, and sometimes very late: Boyd's 2021 online revenue first appeared on 2024-02-26, and MGM's own filings never show BetMGM's revenue at all. Revenue is not profit: the digital units lost money and BetMGM is an equity stake, so a revenue-based in-person share can overstate the cushion. O1 only changes trade size by the relative in-person share of the two legs and does not model what customers choose. A company-wide share also averages states where online is legal with a Strip that sells almost only in person. And the peer-reviewed evidence is early-pandemic, from other places, and mostly self-reported.
7. **The signal changed too.** After reopening, the Strip's win was above 2019 with fewer visitors, so the old link between traffic and win did not simply return when the rules switch off. The z-score history leaves COVID months out (D4), and a separate variant handles the months whose year-over-year base is depressed (D21 and D36). The end date of that exclusion, 2022-06, was chosen in hindsight. The audit found that keeping the COVID months in the history would turn 3 of the 31 Sleeve C 20-day trades flat (`results/lookahead_audit/ngcb_gaming.md`, finding 2).
8. **Hindsight and one-event learning.** A1 uses the known dates of the COVID window and is kept to show what the real-time rules do differently. A2 is trained on all months including COVID, so it can learn the regime from a single event and cannot be validated on a second one. Its regime inputs carry the timing limits above.
9. **Redundancy with the primary specification.** Because the primary specification already skips the COVID months, R2 and R3 change the primary trade lists only through R1's treatment of the March 2020 trades. They matter more in variants that stop skipping those months, such as A2. [PENDING: which way Step 2 applies them, as above]
10. **Multiplicity.** Each variant, including the A2 model versions, is a trial and is counted in the Deflated Sharpe Ratio.

## References

[1] State of Nevada, Office of the Governor (Steve Sisolak), *Declaration of Emergency Directive 002* (page title "2020-03-18 - COVID-19 Declaration of Emergency Directive 002"; signed 2020-03-18, with the measure ordered verbally on 2020-03-17). Copy of the governor's page captured by the Internet Archive on 2020-04-02: `http://web.archive.org/web/20200402075713/http://gov.nv.gov:80/News/Emergency_Orders/2020/2020-03-18_-_COVID-19_Declaration_of_Emergency_Directive_002/`. The live governor's page at that path now returns HTTP 404 (checked 2026-10-03), which is why the archived copy is cited. Accessed 2026-10-03.
<!-- evidence: "SECTION 1: The Nevada general public shall cease gathering at gaming establishments, and all gaming devices, machines, tables, games, and any equipment related to gaming activity shall cease operations effective March 17, 2020, at 11:59 p.m., for the duration that this Directive shall be in effect. This prohibition does not extend to licensed online gaming or mobile wagering operations"; "WHEREAS, on March 17, 2020, I verbally ordered implementation of the following measure"; "SECTION 3: ... Directive shall remain in effect until April 16, 2020, unless renewed" (text of the archived page; its OCR-like typos are not copied). -->

[2] Nevada Gaming Control Board (NGCB), *Notice to Licensees #2020-19, "Temporary Suspension of Licensee Operations"*, 2020-03-17. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf`. Accessed 2026-10-03.
<!-- evidence: "All gaming devices, machines, tables, games, and any equipment related to gaming activity must be shut down by 11:59pm on March 17, 2020." and "The above restriction remains in effect for 30 days from the time and date it becomes effective, subject to further notice." -->

[3] State of Nevada, Office of the Governor (Steve Sisolak), *Declaration of Emergency Directive 021 - Phase Two Reopening Plan* (page title "2020-05-28 - COVID-19 Declaration of Emergency Directive 021 - Phase Two Reopening Plan (Attachments)"). Copy of the governor's page captured by the Internet Archive on 2020-06-01: `http://web.archive.org/web/20200601143644/http://gov.nv.gov:80/News/Emergency_Orders/2020/2020-05-28_-_COVID-19_Declaration_of_Emergency_Directive_021_-_Phase_Two_Reopening_Plan_%28Attachments%29/`. The live governor's page no longer serves the 2020 directives (HTTP 404 checked 2026-10-03). Accessed 2026-10-03.
<!-- evidence (SECTION 35): "Directive 002 and Section 021 of Directive 018 are hereby terminated. The Nevada Gaming Control Board shall promulgate requirements for a phased and incremental resumption of gaming operations, with openings commencing no sooner than 12:01 am June 4, 2020." -->

[4] Nevada Gaming Control Board, *Monthly Revenue Report* ("Gaming Revenue Information"), December 2019, December 2020 and December 2021 editions (twelve-month columns = calendar years 2019, 2020, 2021; Statewide and Clark County Las Vegas Strip Area, all nonrestricted locations): `https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/2019Dec-gri.pdf`, `https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/2020Dec-gri.pdf`, `https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/2021Dec-gri.pdf`; index `https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [5] (NGCB GRI index; this entry names the three reports read). evidence ("Total Gaming" rows, twelve-month win in $ thousand and % change): Strip 2019: 6,587,454 (-0.02); 2020: 3,733,427 (-43.33); 2021: 7,076,507 (+89.56). Statewide 2019: 12,031,501 (+0.96); 2020: 7,873,313 (-34.56); 2021: 13,429,949 (+70.59). Statewide "Sports - Mobile" twelve-month win: 2020: 117,611; 2021: 194,286; "Sports Pool": 2019: 329,137; 2020: 262,797; 2021: 445,133. Footnote: "Mobile Sports data is being displayed in total for all sports and represents wagering activity from personal devices (phones, computers, tablets etc.,)." -->

[5] Nevada Gaming Control Board, press releases "Monthly Win and Percentage Fee Tax Collections": April 2020 (released 2020-05-29), `https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/abb-revenue/arrapr20.pdf`; May 2020 (released 2020-06-30), `https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/abb-revenue/arrmay20.pdf`. Accessed 2026-10-03.
<!-- evidence (April 2020): "Nevada's nonrestricted gaming licensees reported a total "gaming win" of $3,646,658 for the month of April 2020. This amounts to a 99.61% decrease compared to April 2019"; table row "LV Strip 3,396,919 | 481,855,234 | -99.30%". May 2020 table row "LV Strip 3,769,618 | 517,347,625 | -99.27%". -->

[6] Transportation Security Administration (TSA), *TSA checkpoint travel numbers*, archive pages for 2019, 2020 and 2021: `https://www.tsa.gov/travel/passenger-volumes/2019`, `https://www.tsa.gov/travel/passenger-volumes/2020`, `https://www.tsa.gov/travel/passenger-volumes/2021`; current page (posting schedule) `https://www.tsa.gov/travel/passenger-volumes`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [9] (current TSA page only; this entry adds the three archive pages). evidence: 2020 page, row 4/14/2020: 113,147; 2019 page, row 4/16/2019: 2,208,688 (both Tuesdays); archive note on both pages: "Archived Data has been updated including Known Crewmembers and later flight travel numbers."; current page: "Passenger travel numbers are updated Monday through Friday by 9 a.m. Travel numbers during holiday weeks though may be slightly delayed." Check run 2026-10-03: all 1,096 daily values on the three archive pages (2019-01-01 to 2021-12-31) equal the values in data/factors/extra_daily.csv (series tsa_checkpoint_travelers), maximum absolute difference 0. -->

[7] Clark County Department of Aviation, Harry Reid International Airport, *Monthly Airport Traffic Report* ("Traffic Summary"), April 2020 edition: `https://assets.ctfassets.net/2pnrhs9eukyp/1wPfDcdrPNza8MXUuNY7cI/3cce1f55fdcb62e568d5163231e9366a/2020-04_Traffic_Summary.pdf`; index page for the 2020 reports `https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/2020-aviation-statistics`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [6] (same publisher; this entry names the file read). evidence (April 2020 report, "Monthly Passengers"): International: - (2020), 322,256 (2019), -100.0%; Grand Total 152,470 (2020), 4,277,550 (2019), -96.4%. Annual totals and the international series in the thesis are sums of the 36 monthly reports 2019-2021 in data/factors/harry_reid_monthly.csv; the yearly totals for all passengers equal the LVCVA figures exactly (51,528,524; 22,200,595; 39,710,493). -->

[8] Las Vegas Convention and Visitors Authority (LVCVA) Research Center, "Las Vegas Historic Tourism Statistics, 1970-2025" (annual table of visitor volume, convention attendance, room inventory, occupancy, room tax, air passengers, auto traffic and Clark County gaming revenue; page "Historical Visitation Statistics: 1970-2025", updated 2026-04-07). `https://www.lvcva.com/research/reports/post/historical-visitation-statistics-1970-2025/`; PDF `https://assets.simpleviewcms.com/simpleview/image/upload/v1/clients/lasvegas/Las_Vegas_Historical_1970_to_2025_f2a79f3a-e9ec-47df-b0c3-dc92f67a3e89.pdf`. Accessed 2026-10-03.
<!-- same source as the Related Work draft (docs/thesis_sections/literature_review.md, local ref 9); docs/SOURCES.md section 2 lists the page; not yet in the THESIS.md list (THESIS ref [7] is the LVCVA Executive Summary page). evidence (rows of the PDF; columns "Visitor Volume" and "En/Deplaned Air Passengers"): 2019: 42,523,700 and 51,528,524; 2020: 19,031,100 and 22,200,595; 2021: 32,230,600 and 39,710,493. -->

[9] Nevada Gaming Commission and Nevada Gaming Control Board, *Regulation 5A, Operation of Interactive Gaming* (Rev. 02/26), section 5A.140 "Acceptance of Wagers". `https://www.gaming.nv.gov/contentassets/d6342a488e944e6aa02337fa9d3c94e5/regulation-5a-as-of-02-26.pdf`. Accessed 2026-10-03.
<!-- evidence (5A.140, subsection 1): "Operators shall not accept or facilitate a wager: (a) On any game other than the game of poker and its derivatives as approved by the Chair and published on the Board's website"; the section's own history line reads "(Adopted: 12/11. Amended: 10/13.)", so the poker-only rule applied unchanged through 2019-2021. The Rev. 05/24 edition (https://www.gaming.nv.gov/siteassets/content/home/features/Regulation5A.pdf) carries the same text and history line. -->

[10] Nevada Legislature, *Nevada Revised Statutes, Chapter 463 (Licensing and Control of Gaming)*: NRS 463.016425 ("Interactive gaming" defined; added 2013) and NRS 463.750 (regulations governing the licensing and operation of interactive gaming). `https://www.leg.state.nv.us/nrs/nrs-463.html`. Accessed 2026-10-03.
<!-- evidence (NRS 463.016425): "'Interactive gaming' means the conduct of gambling games through the use of communications technology that allows a person, utilizing money, checks, electronic checks, electronic transfers of money, credit cards, debit cards or any other instrumentality, to transmit to a computer information to assist in the placing of a bet or wager ... The term: (a) Includes, without limitation, Internet poker. (b) Does not include the operation of a race book or sports pool that uses communications technology approved by the Board pursuant to regulations adopted by the Commission to accept wagers originating within this state for races, or sporting events or other events." NRS 463.750(1): "The Commission shall, with the advice and assistance of the Board, adopt regulations governing: (a) The licensing and operation of interactive gaming" -->

[11] New Jersey Division of Gaming Enforcement (DGE), "DGE Announces December 2020 Total Gaming Revenue Results," released 2021-01-13 (calendar-year 2020 and 2019 totals). `https://www.nj.gov/oag/ge/docs/Financials/PressRel2020/December2020.pdf`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [11]. evidence: "For 2020, the Industry's Total Gaming Revenue was $2.881 billion compared to $3.469 billion, reflecting a decrease of 16.9%. Internet Gaming Win increased 101.0% to $970.3 million when compared to the prior period." Table (December YTD, 2020 vs 2019): Casino Win 1,512,522,083 vs 2,686,540,452; Internet Gaming Win 970,337,571 vs 482,695,308; Sports Wagering Revenue 398,522,934 vs 299,398,035; Total Gaming Revenue 2,881,382,588 vs 3,468,633,795. -->

[12] Caesars Entertainment, Inc., Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-24, accession no. 0001590895-22-000061, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/1590895/000159089522000061/czr-20211231.htm`. Accessed 2026-10-03.
<!-- evidence (read on the filing's XBRL pages R98, R118 and R119, segment note): net revenues "Caesars Digital | $337,000 | $95,000 | $26,000" and "Total Net Revenues | $9,570,000 | $3,628,000 | $2,528,000" (thousand, 2021 / 2020 / 2019; the segments add to the total in every year); Adjusted EBITDA "Caesars Digital | $(476) | $26 | $13" (million). The company's pre-2020-07-20 history is that of Eldorado Resorts, the legal acquirer (data/corporate_events.csv, row for 2020-07-20). -->

[13] Nevada Gaming Control Board, *Notice to Licensees #2020-23, "Additional Temporary Suspension of Licensee Operations"*, 2020-04-02. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-23.pdf`. Accessed 2026-10-03.
<!-- evidence: "Pursuant to Governor Sisolak's Declaration of Emergency Directive 010 issued on April 1, 2020, the Nevada Gaming Control Board will be enforcing the following temporary suspension of licensee operations: All gaming devices, machines, tables, games, and any equipment related to gaming activity must be shut down until 11:59pm on April 30, 2020." -->

[14] Nevada Gaming Control Board, *Notice to Licensees #2020-25, "Health and Safety Policies for Reopening after Temporary Closure"*, 2020-05-01, `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-25.pdf`; and the Board's *Health and Safety Policies for the Resumption of Gaming Operations: Nonrestricted Licensees*, copy hosted by White Pine County, Nevada, `https://whitepinecounty.net/DocumentCenter/View/5560/Health-and-Safety-Policy-for-Nonrestricted-Gaming-Licensees?bidId=`. Accessed 2026-10-03.
<!-- evidence (notice): "Pursuant to section 13 of Governor Sisolak's Declaration of Emergency Directive 016, issued on April 29, 2020, gaming operations in this State may not resume until the Nevada Gaming Control Board deems it is safe to do so." Evidence (policy, "Occupancy Limits"): "Plans must limit a property's occupancy to no more than fifty percent (50%) of the occupancy limit assigned to each gaming area of the property by local building and fire codes." (The notice PDF names the policy but does not print the 50%; the copy of the policy does.) -->

[15] Nevada Gaming Control Board, *COVID-19 Response (prior to June 4, 2020)* and *COVID-19 Response (since reopening)*, Exhibit D to the Nevada Assembly Committee on the Judiciary, 2021-02-09 (submitted by Michael Morton), Nevada Legislature archive. `https://archive.leg.state.nv.us/Session/81st2021/Exhibits/Assembly/JUD/AJUD169D.pdf`. Accessed 2026-10-03.
<!-- evidence: "Confirmed that the entire gaming industry was closed within 24 hours of the Governor's issuance of Emergency Directive 002."; "Issued Policy Memoranda during the 78-day closure (April 21 and May 5)"; (second page) "When gaming operations were authorized to resume on June 4, the Board implemented a concerted statewide plan to complete health and safety inspections statewide." -->

[16] Nevada Gaming Control Board, *Notice to Licensees #2020-108, "Emergency Directive 035"*, 2020-11-24. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-108.pdf`. Accessed 2026-10-03.
<!-- evidence: "Pursuant to section 13 of Emergency Directive 035, licensees must reduce the maximum occupancy on the gaming floors and other gaming areas to 25% of its maximum capacity assigned to it by local building and fire codes." -->

[17] Nevada Gaming Control Board, *Notice to Licensees #2021-13, "Emergency Directive 037"*, 2021-02-16. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2021-13.pdf`. Accessed 2026-10-03.
<!-- evidence: "Pursuant to section 7 of Emergency Directive 037, licensees must limit the maximum occupancy on the gaming floor and other gaming areas to 35% of its maximum capacity ... Effective March 15, 2021, licensees must limit the maximum occupancy on the gaming floor and other gaming areas to 50% of its maximum capacity" -->

[18] Nevada Gaming Control Board, *Notice to Licensees #2021-41, "Transition to Local Control for COVID-19 Mitigation Protocols"*, 2021-05-04. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2021-41.pdf`. Accessed 2026-10-03.
<!-- evidence (table of county limits): "Clark County Occupancy Limit: 80% (Increase to 100% once 60% of eligible population receives first vaccine dose)" -->

[19] Nevada Gaming Control Board, *Notice to Licensees #2021-48, "COVID-19 Mitigation Protocols Update"*, 2021-05-26. `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2021-48.pdf`. Accessed 2026-10-03.
<!-- evidence (the PDF has no text layer; read from the rendered page image): "Effective 12:00am on Tuesday, June 1, 2021, the Board rescinds all applicable COVID-19 mitigation protocols" and "As of June 1, 2021, none of Nevada's counties will retain social distancing or occupancy limitations that would apply to a gaming licensee." -->

[20] Calculated Risk (blog), "TSA Checkpoint Travel Numbers," post of Monday 2020-03-30. `https://www.calculatedriskblog.com/2020/03/tsa-checkpoint-travel-numbers.html`. Accessed 2026-10-03.
<!-- evidence: "The TSA is providing daily travel numbers." and "This data shows the daily total traveler throughput from the TSA for 2019 (Blue) and 2020 (Red)." Used as the earliest dated public use of the TSA daily series that the look-ahead audit found (results/lookahead_audit/regime_online.md, finding 3); the audit's own archived-page evidence (first Wayback capture 2020-03-21 listing 3/4 to 3/19/2020 with a same-weekday-2019 column) could not be re-opened here because the archive is blocked for the page reader. -->

[21] American Gaming Association (AGA), *Commercial Gaming Revenue Tracker, 2020 Fourth Quarter* (PDF; creation date 2021-02-17). `https://www.americangaming.org/wp-content/uploads/2021/02/Q4-Email-PDF.pdf`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [12] (AGA tracker; its per-quarter path was marked [verify]; this is the verified path for 2020 Q4, also the file cached at data/raw/factors/online/aga_cgrt/2020Q4.pdf, byte-identical to the live file). evidence: "For the full year, the U.S. commercial casino industry reported annual gaming revenue of $30.0 billion, marking the first year-over-year market contraction since 2014."; "iGaming generated nearly $1.6 billion in revenue across the four markets that were operational in 2020 (excluding Nevada online poker), or triple (199%) the amount produced in 2019."; "In 2020, combined revenue from sports betting and iGaming made up more than 10 percent of annual GGR, compared to three percent in 2019."; table: CY2020 Total GGR $29.98B (-31.3%), Sports Betting $1.53B (+68.9%), iGaming $1.55B (+198.9%). -->

[22] New Jersey Division of Gaming Enforcement (DGE), "DGE Announces April 2020 Total Gaming Revenue Results," released 2020-05-13. `https://www.nj.gov/oag/ge/docs/Financials/PressRel2020/April2020.pdf`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [11]. evidence: "Due to COVID-19, Atlantic City Casinos closed at 8:00 p.m. on March 16, 2020. Internet gaming and online sports wagering operations have continued, but most sporting events have been canceled." and "Total Gaming Revenue for April was $82.6 million compared to $265.4 million in April 2019, reflecting a 68.9% decrease. Internet Gaming Win was $80.0 million in April compared to $36.6 million in the prior period, reflecting an increase of 118.6%." -->

[23] New Jersey Division of Gaming Enforcement (DGE), "DGE Announces December 2021 Total Gaming Revenue Results," released 2022-01-14 (calendar-year 2021 totals). `https://www.nj.gov/oag/ge/docs/Financials/PressRelease2021/December2021.pdf`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [11]. evidence: "Please note that, due to COVID-19, Atlantic City Casinos closed on March 16, 2020 and began reopening on July 2, 2020 with operating restrictions. Internet Casino Gaming and Online Sports Wagering operations continued". Table (December YTD 2021): Casino Win 2,554,493,369; Internet Gaming Win 1,366,891,492; Sports Wagering Revenue 815,759,995; Total Gaming Revenue 4,737,144,856. The 2020 comparison column in this release shows Casino Win 1,511,011,776 (the December 2020 release printed 1,512,522,083), a $1.5 million revision. -->

[24] New Jersey Division of Gaming Enforcement (DGE), Office of the Attorney General, "DGE Announces March 2020 Total Gaming Revenue Results," released 2020-04-15. `https://www.nj.gov/oag/ge/docs/Financials/PressRel2020/March2020.pdf`. Accessed 2026-10-03.
<!-- existing THESIS.md reference [11] (URL pattern for the DGE releases). evidence: "For the first three months, the Industry's Total Gaming Revenue was $751.3 million through March 2020 ... Internet Gaming Win increased 64.5% to $171.9 million when compared to the prior period." -->

[25] American Gaming Association, "2021 Commercial Gaming Revenue Shatters Industry Record, Reaches $53B," press release, PR Newswire, 2022-02-15. `https://www.prnewswire.com/news-releases/2021-commercial-gaming-revenue-shatters-industry-record-reaches-53b-301482174.html`. Accessed 2026-10-03.
<!-- evidence: "2021 set a new record as the highest-grossing year ever for the U.S. commercial gaming industry, reaching $53 billion in revenue ... The total breaks 2019's previous industry record of $43.65 billion by more than 21 percent."; "Combined sports betting and iGaming revenue for the year totaled $8.00 billion, up 158.0 percent from 2020 and accounting for a record 15.1 percent of annual industry gaming revenue."; "a record $3.71 billion in revenue" (iGaming); "$4.29 billion in revenue" (sports betting). -->

[26] Xuereb, S., Kim, H. S., Clark, L., & Wohl, M. J. A. (2021). "Substitution behaviors among people who gamble during COVID-19 precipitated casino closures." *International Gambling Studies*, 21(3), 411-425. DOI: 10.1080/14459795.2021.1903062. `https://doi.org/10.1080/14459795.2021.1903062`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the OpenAlex record for this DOI because the publisher page answers HTTP 403 to scripted requests; bibliographic data confirmed in Crossref): "Overall, online gambling decreased following the onset of COVID-19 casino closures, while alcohol, tobacco, and cannabis use increased. Among respondents who reported no online gambling involvement prior to COVID-19, 15% reported migrating to online gambling. These migrators had higher levels of problem gambling and lower income than respondents who had never gambled online." Sample: "424 Americans who gambled in the last three months" recruited on 9 April 2020. -->

[27] Gainsbury, S. M., Swanton, T. B., Burgess, M. T., & Blaszczynski, A. (2021). "Impacts of the COVID-19 Shutdown on Gambling Patterns in Australia: Consideration of Problem Gambling and Psychological Distress." *Journal of Addiction Medicine*, 15(6), 468-476 (first published online 2020-12-08). DOI: 10.1097/ADM.0000000000000793. `https://doi.org/10.1097/ADM.0000000000000793`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the OpenAlex record; bibliographic data confirmed in Crossref): "Significant median decreases in gambling frequency were observed, both online and overall." and "Most people moderated their gambling when venue-based gambling was unavailable and opportunities for sports betting were limited." Sample: Australian adults who had gambled in the past 12 months (N = 764). -->

[28] Håkansson, A. (2020). "Changes in Gambling Behavior during the COVID-19 Pandemic—A Web Survey Study in Sweden." *International Journal of Environmental Research and Public Health*, 17(11), 4013. DOI: 10.3390/ijerph17114013. `https://doi.org/10.3390/ijerph17114013`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the OpenAlex record; bibliographic data confirmed in Crossref): "Four percent reported an overall gambling increase during the pandemic. The proportion of individuals reporting an increase, compared to individuals reporting a decrease, was markedly higher for online casinos (0.62), online horse betting (0.76) and online lotteries (0.73), and lower for sports betting (0.11)." Sample: 2016 web-survey members. -->

[29] Auer, M., & Griffiths, M. D. (2022). "Gambling Before and During the COVID-19 Pandemic Among Online Casino Gamblers: An Empirical Study Using Behavioral Tracking Data." *International Journal of Mental Health and Addiction*, 20(3), 1722-1732 (first published online 2021-02-02). DOI: 10.1007/s11469-020-00462-2. `https://doi.org/10.1007/s11469-020-00462-2`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the OpenAlex record; bibliographic data confirmed in Crossref): "the (i) number of active online casino gamblers significantly increased over time, (ii) mean average amount of money bet by online casino gamblers daily significantly decreased over time" ... "gambling intensity decreased, at least among Swedish gamblers." Data: "behavioral tracking data of a representative sample of 133,286 online casino gamblers by a large European online gambling operator", 1 January to 31 May 2020. -->

[30] Auer, M., Malischnig, D., & Griffiths, M. D. (2023). "Gambling Before and During the COVID-19 Pandemic Among European Regular Sports Bettors: An Empirical Study Using Behavioral Tracking Data." *International Journal of Mental Health and Addiction*, 21(1), 20-27 (first published online 2020-05-29). DOI: 10.1007/s11469-020-00327-8. `https://doi.org/10.1007/s11469-020-00327-8`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the OpenAlex record; bibliographic data confirmed in Crossref): "This indicates that there was no conversion of money spent from sports betting to online casino games, at least for this particular online gambling operator." Sample: 5,396 sports bettors of one European operator (Sweden, Germany, Finland, Norway). -->

[31] Brodeur, M., Audette-Chapdelaine, S., Savard, A.-C., & Kairouz, S. (2021). "Gambling and the COVID-19 pandemic: A scoping review." *Progress in Neuro-Psychopharmacology and Biological Psychiatry*, 111, 110389. DOI: 10.1016/j.pnpbp.2021.110389. `https://doi.org/10.1016/j.pnpbp.2021.110389`. Accessed 2026-10-03.
<!-- evidence (abstract, PubMed record PMID 34146652, read through the NCBI E-utilities): "Contrary to expectations, preliminary evidence suggested that gambling behavior often either decreased or stayed the same for most gamblers during the pandemic. However, for the minority who showed increased gambling behavior, there was frequently an association with problem gambling." Review of 24 full-text articles. -->

[32] Can, E., Nichols, M. W., & Pyun, C. (2026). "Online Casino Legalization and Onsite Casino Revenue: Evidence from Early Adopters in the United States." *Journal of Gambling Studies*, published online 2026-09-09. DOI: 10.1007/s10899-026-10554-8. `https://doi.org/10.1007/s10899-026-10554-8`. Accessed 2026-10-03.
<!-- evidence (abstract on the Springer article page): "Exploiting the concurrent 2013 legalization wave in New Jersey and Delaware, our synthetic difference-in-differences specifications estimate a persistent 13% contraction in land-based revenue." and "the decline is concentrated in New Jersey, where a substantial regulated online market emerged (an 18% contraction ...), while Delaware, whose online market remained negligible, exhibits no detectable decline under a synthetically weighted counterfactual." Volume and issue numbers were not assigned yet. -->

[33] MGM Resorts International, Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-25, accession no. 0000789570-22-000005, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/789570/000078957022000005/mgm-20211231.htm`. Accessed 2026-10-03.
<!-- evidence (read on the filing's XBRL pages R15, R57, R58, R60 and R92): "BetMGM (50%)" accounted for with the equity method; "During the years ended December 31, 2021 and 2020, the Company contributed $225 million and $80 million to BetMGM, respectively."; share of income (loss) from unconsolidated affiliates, BetMGM: $(211,182) thousand (2021), $(61,663) thousand (2020), $(15,804) thousand (2019); net revenues $9,680,140 / $5,162,082 / $12,899,672 thousand (2021 / 2020 / 2019); Las Vegas Strip Resorts net revenues $4,737,185 / $2,245,785 / $5,831,051 thousand. -->

[34] Entain plc, "Final results for the year ended 31 December 2020," Regulatory News Service announcement released 07:00 UK time on 2021-03-04. `https://www.entaingroup.com/media/q3aj4sf3/entain-full-rns-fy20-final2.pdf`. Accessed 2026-10-03.
<!-- not an SEC filing. evidence (Operational Highlights): "BetMGM, the joint venture with MGM Resorts, now live in 12 states with strong momentum as a leading player in the US market ... Full year revenues of $178m, ahead of expectations". Used by data/regime/online_exposure_facts.csv as the 2020 BetMGM revenue (100% basis). -->

[35] Entain plc, "2021 Full Year Results," press release of 2022-03-03. `https://www.entaingroup.com/news-insights/latest-news/2022/2021-full-year-results/`. Accessed 2026-10-03.
<!-- not an SEC filing. evidence (highlights): "BetMGM (the Group's joint venture in the US) continues to perform strongly, with FY21 NGR of approximately $850m, up nearly 5 times versus the prior year". Used by data/regime/online_exposure_facts.csv as the 2021 BetMGM revenue (100% basis; MGM's 50% share is $425m). -->

[36] Wynn Resorts, Limited, Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-28, accession no. 0001174922-22-000031, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/1174922/000117492222000031/wynn-20211231.htm`. Accessed 2026-10-03.
<!-- evidence (read on the filing's XBRL page R29, segment note): the reportable segments include "(v) Wynn Interactive"; Wynn Interactive operating revenues $59,438 thousand (2021) and $6,171 thousand (2020), none in 2019; Adjusted Property EBITDA $(267,360) thousand (2021) and $(7,351) thousand (2020); Las Vegas Operations revenues $1,503,681 / $747,947 / $1,633,457 thousand (2021 / 2020 / 2019); Total Operating Revenues $3,763,664 / $2,095,861 / $6,611,099 thousand. -->

[37] Boyd Gaming Corporation, Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-28, accession no. 0001437749-22-004655, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/906553/000143774922004655/bgc20211231_10k.htm`. Accessed 2026-10-03.
<!-- evidence (Item 1 and the segment note, XBRL page R20): "Through our strategic partnership with and as a 5% equity owner of FanDuel Group, the nation's leading sports-betting and iGaming operator"; "we operate Stardust-branded iGaming casinos in Pennsylvania and New Jersey"; "Results for Lattner, our Illinois distributed gaming operator, and for our online gaming initiatives are included in our Midwest & South segment." The segment table (R87) has no online line. -->

[38] Boyd Gaming Corporation, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-26, accession no. 0001437749-24-005525, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/906553/000143774924005525/bgc20231231_10k.htm`. Accessed 2026-10-03.
<!-- evidence (XBRL page R93, "Revenues for Reportable Segments", $ thousand, 2023 / 2022 / 2021): "Online (Segment) | 422,211 | 253,898 | 172,518" and the note "revenues for the years ended December 31, 2022 and 2021 have been recast to reflect the breakout of online revenue and management fee revenue and the segment changes." -->

[39] Red Rock Resorts, Inc., Form 10-K for the fiscal year ended 2021-12-31, filed 2022-02-25, accession no. 0001653653-22-000004, SEC EDGAR: `https://www.sec.gov/Archives/edgar/data/1653653/000165365322000004/rrr-20211231.htm`. Accessed 2026-10-03.
<!-- evidence (Item 1, Competition): "internet gaming has commenced in Nevada, New Jersey, Delaware, Pennsylvania, Michigan and West Virginia" and "Expansion of internet gaming in new or existing jurisdictions and on Native American land could result in additional competition for our Las Vegas operations"; the passages read describe internet gaming only as competition. -->

[40] Taleb, N. N. (2010). *The Black Swan: The Impact of the Highly Improbable*, second edition. Random House Trade Paperbacks (first edition: Random House, 2007). ISBN 978-0-8129-7381-5. Publisher page: `https://www.penguinrandomhouse.com/books/176226/the-black-swan-second-edition-by-nassim-nicholas-taleb/`. Accessed 2026-10-03.
<!-- evidence (publisher's description): "A black swan is a highly improbable event with three principal characteristics: It is unpredictable; it carries a massive impact; and, after the fact, we concoct an explanation that makes it appear less random, and more predictable, than it was." -->

[41] Baker, S. R., Bloom, N., Davis, S. J., Kost, K., Sammon, M., & Viratyosin, T. (2020). "The Unprecedented Stock Market Reaction to COVID-19." *The Review of Asset Pricing Studies*, 10(4), 742-758. DOI: 10.1093/rapstu/raaa008. `https://doi.org/10.1093/rapstu/raaa008`. Accessed 2026-10-03.
<!-- evidence (abstract, read through the Crossref record for this DOI): "No previous infectious disease outbreak, including the Spanish Flu, has affected the stock market as forcefully as the COVID-19 pandemic." and "government restrictions on commercial activity and voluntary social distancing, operating with powerful effects in a service-oriented economy, are the main reasons the U.S. stock market reacted so much more forcefully to COVID-19 than to previous pandemics" -->
