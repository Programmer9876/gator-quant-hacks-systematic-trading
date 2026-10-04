# Sources

Every source this project uses or cites, in one place: government and regulator data, market and flight data,
news and event calendars, academic and statistical methods, and software. For each one: who published it, what it
is, the URL or DOI, and where the project uses it.

**How to read this file**

- **Reference numbers.** `[n]` is the reference number in `docs/THESIS.md`; `[En]` is a local number in
  `docs/thesis_sections/execution_liquidity.md` (the merge step renumbers those). A source with no number is cited
  in a script header, a data file or a results file but is not (yet) a numbered thesis reference.
- **Accessed.** 2026-10-03 for everything pulled over the network, except the FAA files, which the owner downloaded
  on 2026-10-02. Where the owner supplied a file, that is said.
- **DOIs.** Every DOI below was looked up in the Crossref API on 2026-10-03; the title, authors, journal, volume
  and year matched the citation. A source that has no DOI or URL is marked "no DOI" or "no URL" with the reason, and
  a detail that could not be checked says so ("not independently verified").
- **Internal records** (design documents, decision log, scripts, project data files) are not external sources and
  have no URL by design; they are listed in section 6.
- **Links.** `python -m src.check_links --force` opens every URL in `docs/`, `notes/`, `src/`, `results/` and the
  source columns of `data/*.csv`. Its latest output is `results/link_check.md` and `results/tables/link_check.csv`;
  section 7 below says what was fixed and what could not be verified by a script. URL patterns with a placeholder such
  as `<year>` are descriptions, not links, and are skipped by the checker.

---

## 1. Government and regulator data

### 1.1 Aviation and airports

| Source | URL | Used by |
|---|---|---|
| FAA Air Traffic Organization, **OPSNET** (Operations Network), Airport Operations Standard Report [1]. Owner-downloaded 2026-10-02: "OPSNET Report.pdf" (591 pp, LAS/HND/VGT/TEB/PBI daily) and "OPSNET Report all planes.pdf" (119 pp, national). U.S. Government public data | https://aspm.faa.gov/opsnet/sys/ | `src/step0a_opsnet.py` |
| FAA **TFMSC** (Traffic Flow Management System Counts), Airport report [2]. `TFMSC-Report-98189.xls` (an HTML table of about 479 MB, LAS/HND/VGT daily 2015-01-01..2026-08-31, owner-downloaded 2026-10-02) and `TFMSC Report las Vegas.pdf` (spot checks). The query form sits behind an FAA ASPM login: an anonymous request is redirected to the landing page, there is no public API | https://www.aspm.faa.gov/tfms/sys/Airport.asp | `src/step0c_tfmsc.py`, `src/step0k_tfmsc_daily.py`, `src/step0k_dwell_model.py`, `src/step0l_casino_plane_model.py`, `src/step0j_adsb_visits.py` (cross-check) |
| FAA TFMSC, control-airport version (needs the owner's ASPM login; manual steps in `docs/data/tfmsc_manual_download.md`) | https://www.aspm.faa.gov/ | `src/step0t_tfmsc_control.py` (investigation only) |
| FAA **Releasable Aircraft Database** [51] (`MASTER.txt` registrations, `ACFTREF.txt` model table). A current snapshot, not a historical registry. U.S. Government public data | https://registry.faa.gov/database/ReleasableAircraft.zip | `src/step0m_reference_data.py`, `data/ref/faa_registry.csv` |
| ICAO **Doc 8643**, *Aircraft Type Designators*, 54th edition (April 2026). Replaces the link cited in the code comments: ICAO's free designator page (www.icao.int/publications/DOC8643) answers scripted requests with HTTP 403 and the Wayback Machine's only snapshot of it is from 2017, http://web.archive.org/web/20170607233652/https://www.icao.int/publications/DOC8643/ ; the ICAO Store page for the same document loads | https://store.icao.int/en/aircraft-type-designators-doc-8643 | `src/step0k_tfmsc_daily.py` (aircraft-type classifier) |

### 1.2 Gaming regulators and gaming statistics

| Source | URL | Used by |
|---|---|---|
| **Nevada Gaming Control Board (NGCB)**, *Gaming Revenue Information* (GRI) [5]. One PDF per month, Las Vegas Strip summary page; pulled directly from NGCB, not through a third-party archive. Pattern `https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/gaming-revenue/<YYYY><Mon>-gri.pdf`; the 138 distinct monthly URLs are in `data/strip_gaming_monthly.csv` (`source_url`). NGCB changed its file naming for the newest months (from 2025-06: `.../siteassets/content/about/gaming-revenue/<name>.pdf` and `.../contentassets/<hash>/<name>.pdf`); the CSV holds the exact URL of every month | https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/ | `src/step0d_strip_gaming.py` |
| NGCB, **Abbreviated Revenue Release** (ARR) archive. Each monthly PDF prints its own "Release:" date, read straight off the document. Pattern `https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/abb-revenue/arr<mon><yy>.pdf`; the 140 URLs are in `data/ngcb_release_dates.csv` (`source`); the newest months use `.../siteassets/content/about/abb-revenue/<name>.pdf` and `.../contentassets/<hash>/<name>.pdf` | https://www.gaming.nv.gov/about-us/abbreviated-revenue-release-arr/ | `src/step0e_release_dates.py` |
| NGCB, press releases and public statements (human cross-check of the release dates) | https://www.gaming.nv.gov/about-us/press-releases-public-statements/ | `src/step0e_release_dates.py` |
| NGCB, monthly *Gaming Revenue Report* PDF, May 2026 (read to look for a statewide mobile-sports share; none could be extracted cheaply, so that column is empty) | https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/monthly-revenue-report----may-2026.pdf | `src/step0v_online_gambling.py` |
| NGCB, **Notices to Licensees** 2020-18, 2020-19, 2020-23, 2020-25, 2020-30, 2020-108, 2021-06, 2021-13, 2021-37, 2021-41, 2021-48 (the COVID-19 closure and reopening timeline, decision D38). Pattern `https://www.gaming.nv.gov/siteassets/content/about/industry-notices/<year>-<number>.pdf`; each URL, title and date is in `data/regime/nv_closure.csv` | https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf (closure order, 2020-03-17) | `src/step0x_regime.py` |
| Office of the Governor of Nevada, *COVID-19 Declaration of Emergency Directive 002* (2020-03-18), which formalised the 2020-03-17 closure order. The original page on gov.nv.gov (`data/regime/nv_closure.csv`) now answers HTTP 404; replaced here by the Internet Archive's snapshot of 2022-12-02 | http://web.archive.org/web/20221202160531/https://gov.nv.gov/News/Emergency_Orders/2020/2020-03-18_-_COVID-19_Declaration_of_Emergency_Directive_002/ | `src/step0x_regime.py` |
| **New Jersey Division of Gaming Enforcement** (NJ Office of the Attorney General), monthly "DGE Announces ... Gaming Revenue Results" press releases [11]. One PDF per month: `https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf` (2021-2026) and `https://www.nj.gov/oag/ge/docs/Financials/PressRel<year>/<Month><year>.pdf` (2016-2020). Public state record. The December 2024 release's own CY2023/CY2024 Internet Gaming Win figures match the parsed values | archive index https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/ ; division page https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/ | `src/step0v_online_gambling.py`, `src/step0u_factor_library.py` |
| **DICJ**, Macao SAR Gaming Inspection and Coordination Bureau, "Monthly Gross Revenue from Games of Fortune" [8]. A structured XML feed per year, found by reading the year page's `loadContent()` call. Pattern `https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml` (written `<year>` in some scripts); the index page states the next update date (data for month t appears on the 1st-3rd of month t+1) | https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/index.html ; example feed https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/2024/report_en.xml | `src/step0r_macau.py`, `src/step0u_factor_library.py` |

### 1.3 Statistics, macro and calendars

| Source | URL | Used by |
|---|---|---|
| **TSA**, *Passenger Volumes* (daily checkpoint throughput, current and archived years) [9]. U.S. Government work. Per-year pages: `https://www.tsa.gov/travel/passenger-volumes/<year>` (2019-2025) | https://www.tsa.gov/travel/passenger-volumes | `src/step0s_extra_factors.py`, `src/step0x_regime.py` |
| **FRED**, Federal Reserve Bank of St. Louis, keyless CSV endpoint [10]. Pattern `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE>`. Series: DSPIC96, UMCSENT, UNRATE, GASREGW, T10Y2Y, BAMLH0A0HYM2, ICSA, VIXCLS, DCOILWTICO, PSAVERT (`src/step0f_market_data.py`); DTWEXBGS, NFCI, CCSA, CPIAUCSL, HOUST, DJFUELUSGULF, PCE, RSAFS, SP500 (`src/step0s_extra_factors.py`). Public domain unless a series page says otherwise | https://fred.stlouisfed.org/ | `src/step0f_market_data.py`, `src/step0s_extra_factors.py`, `src/step0u_factor_library.py` |
| **ALFRED**, the St. Louis Fed's archival vintage database: first-release dates of UMCSENT, DSPIC96 and PSAVERT, used to confirm release lags | https://alfred.stlouisfed.org/ | `src/step0f_market_data.py` |
| **BEA**, Personal Income and Outlays release schedule (cited to size the release lag: the December 2025 release was scheduled for February 20, 2026) | https://www.bea.gov/news/2026/personal-income-and-outlays-december-2025 | `src/step0f_market_data.py`, `src/step0u_factor_library.py` |
| NYSE, *Holidays & Trading Hours* (early-close calendar) | https://www.nyse.com/markets/hours-calendars | `src/lib/calendar.py` |

### 1.4 Securities regulation and filings

| Source | URL | Used by |
|---|---|---|
| **SEC**, *Final Rule: Regulation NMS*, Release No. 34-51808, File No. S7-10-04 (2005); 523 pages [14], [E11] | https://www.sec.gov/files/rules/final/34-51808.pdf | `docs/data/liquidity_sources.md` section 6 |
| **17 C.F.R. section 242.611** (Rule 611, Order Protection Rule), Electronic Code of Federal Regulations [14], [E12]. The eCFR site challenges scripted requests, so the text was retrieved through its versioner API, `https://www.ecfr.gov/api/versioner/v1/full/2026-10-01/title-17.xml?part=242&section=242.611` | https://www.ecfr.gov/current/title-17/part-242/section-242.611 | same |
| SEC Division of Trading and Markets, memorandum to the SEC Market Structure Advisory Committee, *Rule 611 of Regulation NMS*, April 30, 2015; 21 pages | https://www.sec.gov/spotlight/emsac/memo-rule-611-regulation-nms.pdf | `docs/data/liquidity_sources.md` section 6 |
| SEC Chair Gary Gensler, "Modernizing Equity Markets: Even the Leader Must Keep Training," remarks at the SIFMA Annual Meeting, 2024-10-21 [16], [E13] | https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124 | `docs/data/liquidity_sources.md` section 5 |
| SEC, company ticker and exchange file: confirms WYNN and RRR are Nasdaq-listed and MGM and BYD NYSE-listed, correcting an internal brief [E19]. Companion: EDGAR submissions API, pattern `https://data.sec.gov/submissions/CIK<CIK10>.json` (example, Wynn: CIK0001174922) | https://www.sec.gov/files/company_tickers_exchange.json ; https://data.sec.gov/submissions/CIK0001174922.json | `docs/data/liquidity_sources.md` section 0; `src/step1_event_study.py` |
| **SEC EDGAR filings used as event evidence** (8-K exhibits, titles as read on 2026-10-03): Las Vegas Sands, "Sands Completes Sale of The Venetian Resort in Las Vegas," 2022-02-23 [4]; Red Rock Resorts, "Red Rock Resorts, Inc. Announces Agreement with a San Manuel Band of Mission Indians Subsidiary to Sell the Palms Casino Resort," 2021-05-04; MGM Resorts, "MGM Resorts International Statement on Cybersecurity Issue," 2023-09-12; Wynn Resorts, "Wynn Resorts, Limited Reports First Quarter 2023 Results," 2023-05-09; Caesars Entertainment, Inc. (formerly Eldorado Resorts), Form 8-K with event date 2020-07-20 (completion of the acquisition of Caesars Entertainment Corporation); Wynn Resorts 8-K filing list | https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm ; https://www.sec.gov/Archives/edgar/data/1653653/000156459021023007/d184077dex991.htm ; https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm ; https://www.sec.gov/Archives/edgar/data/1174922/000117492223000104/ex991wrlq12023pressrelease.htm ; https://www.sec.gov/Archives/edgar/data/1590895/000119312520195568/d39058d8k.htm ; https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001174922&type=8-K&dateb=&owner=include&count=40 | `src/step0i_events.py`, `data/corporate_events.csv` |
| SEC EDGAR, Boyd Gaming Corp. Form 8-K exhibit, "BOYD GAMING TO SELL FANDUEL INTEREST FOR $1.755 BILLION," 2025-07-10 (replaces the dead newsroom link cited in the code, see section 7) | https://www.sec.gov/Archives/edgar/data/906553/000119312525159374/d15462dex991.htm | `data/corporate_events.csv` (row 12) |
| SEC EDGAR, VICI Properties Form 8-K exhibit, "VICI PROPERTIES INC. COMPLETES $17.2 BILLION STRATEGIC ACQUISITION OF MGM GROWTH PROPERTIES LLC," 2022-04-29 (the same press release that `data/corporate_events.csv` row 8 cites on Business Wire, which refuses scripted requests) | https://www.sec.gov/Archives/edgar/data/1705696/000119312522134159/d291163dex992.htm ; Nasdaq-hosted copy https://www.nasdaq.com/press-release/vici-properties-inc.-completes-$17.2-billion-strategic-acquisition-of-mgm-growth | `data/corporate_events.csv` (row 8) |
| **SEC EDGAR annual and quarterly reports behind the online-share measurement** (decision D39): 64 filings, listed one per row with form, filing date, accession number and URL in `data/regime/sec_filings_used.csv`: MGM Resorts (CIK 789570) six 10-Ks, FY2019-FY2024; Caesars (CIK 1590895) six 10-Ks and 17 10-Qs (quarters ending 2019-06 to 2024-09); Wynn Resorts (CIK 1174922) six 10-Ks; Boyd Gaming (CIK 906553) six 10-Ks and 17 10-Qs; Red Rock Resorts (CIK 1653653) six 10-Ks. Pattern `https://www.sec.gov/Archives/edgar/data/<CIK>/<accession without dashes>/<document>.htm`. Public record | example: https://www.sec.gov/Archives/edgar/data/789570/000156459020007393/mgm-10k_20191231.htm | `src/step0y_online_exposure.py` |
| Federal Register, SEC Release No. 34-104739, File No. SR-BX-2026-006, 91 FR 4989 (published 2026-02-03): Nasdaq BX renamed Nasdaq Texas, LLC | https://www.federalregister.gov/documents/2026/02/03/2026-02116/self-regulatory-organizations-nasdaq-bx-inc-notice-of-filing-and-immediate-effectiveness-of-proposed | `docs/data/liquidity_sources.md` section 3 |
| **FINRA**, OTC Transparency weekly summary, Query API (group `otcMarket`, dataset `weeklySummary`; public credential, no API key for GET) [E15]. Data, field definitions (answers HEAD with 404 and GET with 200, so a HEAD-only checker reports it wrongly; `check_links.py` now retries a HEAD 404 with GET), dataset catalog, API documentation | https://api.finra.org/data/group/otcMarket/name/weeklySummary ; https://api.finra.org/metadata/group/otcMarket/name/weeklySummary ; https://developer.finra.org/catalog ; https://developer.finra.org/docs | `src/step3b_finra_otc_volume.py`, `docs/data/liquidity_sources.md` section 5 |
| FINRA, *OTC Transparency Data* tool (JavaScript application) and *OTC Transparency (ATS and Non-ATS) Data Website User Guide*, October 31, 2019, Version 6, 42 pages (Cloudflare refuses scripted requests; the PDF was opened through a second fetcher, section 7) | https://otctransparency.finra.org/otctransparency/ ; https://www.finra.org/sites/default/files/2019-11/OTC-transparency-website-user-guide-v6.pdf | `docs/data/liquidity_sources.md` section 5 |

---

## 2. Market, flight and industry data

| Source | URL | Used by |
|---|---|---|
| **Databento** (paid, project subscription) [13], [E18]. Datasets: XNAS.ITCH (the `ohlcv-1h` and `ohlcv-1m` bars, `tbbo` half-spreads, MBP-10 books), XNYS.PILLAR, ARCX.PILLAR, XASE.PILLAR, XCHI.PILLAR (now NYSE Texas), XBOS.ITCH (now Nasdaq Texas), XPSX.ITCH, BATS.PITCH, BATY.PITCH, EDGA.PITCH, EDGX.PITCH, MEMX.MEMOIR, EPRL.DOM, IEXG.TOPS, and XCIS.TRADESBBO (NYSE National, trades and best bid/offer only). Terms of use | https://databento.com ; https://databento.com/legal/terms-of-use ; dataset pages https://databento.com/datasets/XNAS.ITCH , https://databento.com/datasets/XNYS.PILLAR , https://databento.com/datasets/ARCX.PILLAR , https://databento.com/datasets/XASE.PILLAR , https://databento.com/datasets/XCHI.PILLAR , https://databento.com/datasets/XBOS.ITCH , https://databento.com/datasets/XPSX.ITCH , https://databento.com/datasets/BATS.PITCH , https://databento.com/datasets/BATY.PITCH , https://databento.com/datasets/EDGA.PITCH , https://databento.com/datasets/EDGX.PITCH , https://databento.com/datasets/MEMX.MEMOIR , https://databento.com/datasets/EPRL.DOM , https://databento.com/datasets/IEXG.TOPS , https://databento.com/datasets/XCIS.TRADESBBO | `src/step0g_databento.py`, `src/step3a_liquidity_pull.py` |
| Databento documentation and blog: schema pages (`mbp-10` [15], `trades`, `imbalance`), "What are market data schemas?" [E5] (`tbbo` and `trades` definitions), "Introducing real-time NYSE imbalance data", "Databento US Equities Mini now available", the equities product page. The historical API's keyed metadata calls (`metadata.list_datasets`, `metadata.list_schemas`, `metadata.get_dataset_range`; free but need the account key, so a keyless request returns 401) were used to check the venue list [E6] | https://databento.com/docs/schemas-and-data-formats/mbp-10 ; https://databento.com/docs/schemas-and-data-formats/trades ; https://databento.com/docs/schemas-and-data-formats/imbalance ; https://databento.com/blog/market-data-schemas ; https://databento.com/blog/NYSE-imbalance-feeds ; https://databento.com/blog/databento-us-equities-mini-now-available ; https://databento.com/equities ; https://hist.databento.com/v0/metadata.list_datasets | `docs/data/liquidity_sources.md` sections 3-4 |
| **Yahoo! Finance**, through the `yfinance` Python package (unofficial; Yahoo's terms of service apply, no redistribution implied). Core tickers MGM, WYNN, CZR, LVS, RRR, BYD, SPY, ^HSI, CNY=X, ^VIX; extras MLCO, PENN, CHDN, XLY, JETS, 0027.HK, 1928.HK, 2282.HK, 1128.HK, DX-Y.NYB, CL=F, ^TNX; factor-library extras BTC-USD, MC.PA, CFR.SW, RMS.PA, MAR, HLT, UP, GD, TXT, EMBJ, VICI, GLPI, ^N225, ^KS11, KRW=X, HKD=X, SGD=X. Also the source of the consolidated daily volume used as the denominator of the liquidity shares [E4] | https://finance.yahoo.com/ | `src/step0f_market_data.py`, `src/step0s_extra_factors.py`, `src/step0u_factor_library.py`, `data/ohlcv_daily.csv` |
| **OpenSky Network** [25], [50]: authenticated historical-flights API (credit-metered; the daily budget is tracked in `data/raw/opensky/credit_log.csv`; the calls are `/flights/arrival` and `/flights/departure` under the API root) and the aircraft metadata database (tail number, ICAO24, type, owner). The token endpoint and the bare API root are not loadable pages by design | https://opensky-network.org/ ; https://openskynetwork.github.io/opensky-api/rest.html ; https://opensky-network.org/datasets/metadata/ ; https://opensky-network.org/datasets/metadata/aircraftDatabase.csv ; token endpoint https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token ; API root https://opensky-network.org/api | `src/step0n_opensky_visits.py`, `src/step0n2_opensky_extra_fetch.py` |
| **adsb.lol**, open "globe_history" ADS-B track archive [26] (one GitHub release per UTC day, 2023 and 2024). Open Database License (ODbL) v1.0; required attribution: "Contains information from adsb.lol aircraft tracking data, which is made available here under the Open Database License (ODbL)." (`data/adsb/README_SOURCES.txt`) | https://github.com/adsblol/globe_history_2023 ; https://github.com/adsblol/globe_history_2024 ; licence https://opendatacommons.org/licenses/odbl/1-0/ | `src/step0j_adsb_visits.py` |
| **OurAirports**, David Megginson, `airports.csv` (coordinates and elevation). Public domain [49] | https://davidmegginson.github.io/ourairports-data/airports.csv | `src/step0j_adsb_visits.py`, `src/step0m_reference_data.py`, `src/step0n_opensky_visits.py` |
| **LVCVA** Research Center, "Executive Summary of Southern Nevada Tourism Indicators" (monthly; per-year summary workbooks hosted at `assets.simpleviewcms.com`, URLs saved by the script to `data/raw/factors/lvcva/_source_urls.csv`) [7] and "Las Vegas Historical Visitation Statistics, 1970-2025" (annual, cross-check). Public, no reuse licence posted | https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/ ; https://www.lvcva.com/research/reports/post/historical-visitation-statistics-1970-2025/ | `src/step0p_lvcva.py` |
| **Harry Reid International Airport** (Clark County Department of Aviation), monthly "Traffic Summary" PDFs [6]; files `https://assets.ctfassets.net/2pnrhs9eukyp/<id>/<hash>/<YYYY-MM>_Traffic_Summary.pdf`. Public government record; the airport's site publishes 2019 onward only | https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/ ; press: https://news.harryreidairport.com/press-releases/ | `src/step0q_harry_reid.py` |
| **American Gaming Association**, *Commercial Gaming Revenue Tracker*, national quarterly report PDFs [12]. No stable URL pattern; the eight quarters read are listed with their URLs in THESIS reference [12]: Q4 2020, Q2 2021, Q1-Q3 2022, Q1-Q2 2023, Q1 2024. AGA says the figures can be revised | https://www.americangaming.org/wp-content/uploads/2021/02/Q4-Email-PDF.pdf ; https://www.americangaming.org/wp-content/uploads/2021/08/Q2-2021-Email-PDF-v2.pdf ; https://www.americangaming.org/wp-content/uploads/2022/05/CGRT-Q1-2022-Report.pdf ; https://www.americangaming.org/wp-content/uploads/2022/08/CGRT_Q2_2022_Report.pdf ; https://www.americangaming.org/wp-content/uploads/2022/11/CGRT_Q3_2022_Report31.pdf ; https://www.americangaming.org/wp-content/uploads/2023/05/Q12023_CGRT_Report.pdf ; https://www.americangaming.org/wp-content/uploads/2023/08/Q2-2023-CGRT-Report.pdf ; https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf | `src/step0v_online_gambling.py` |
| **BetMGM / Entain / MGM** results announcements (BetMGM net revenue, which MGM's own filings never state; `source_type = company_release` in `data/regime/online_exposure_facts.csv`) | https://www.entaingroup.com/media/q3aj4sf3/entain-full-rns-fy20-final2.pdf ; https://www.entaingroup.com/news-insights/latest-news/2022/2021-full-year-results/ ; https://www.investegate.co.uk/announcement/rns/entain--ent/betmgm-business-update/7230600 ; https://www.prnewswire.com/news-releases/betmgm-fy23-update-fy23-net-revenue-from-operations-of-1-96-billion-at-top-end-of-guidance-302057217.html ; https://www.entaingroup.com/news-insights/latest-news/2025/2024-betmgm-fy-update/ | `src/step0y_online_exposure.py` |
| **Cboe Global Markets**, "US Equities Market Volume Summary" (live venue-share dashboard; snapshot stamped "Data as of 23:59 02/10/2026", the 2026-10-02 session) [17], [E14]. The page asks to be cited as "Cboe Global Markets". The durable historical hub is "U.S. Equities Market Statistics" | https://www.cboe.com/us/equities/market_share/ ; https://www.cboe.com/us/equities/market_statistics/ | `docs/data/liquidity_sources.md` section 5 |
| **NYSE**: "NYSE Closing Auction: price discovery opportunities reach new highs," NYSE Data Insights, 2024-08-29 (closing auction 10.52% of NYSE-listed volume in Q2 2024) [18]; the Auctions page (closing-auction timeline); listing pages for MGM and BYD | https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs ; https://www.nyse.com/trade/auctions ; https://www.nyse.com/quote/XNYS:MGM ; https://www.nyse.com/quote/XNYS:BYD | `docs/data/liquidity_sources.md` section 7; `src/step1_event_study.py` |
| **Nasdaq**: "Nasdaq Closing Cross Frequently Asked Questions" (PDF) [20]; *North American Markets Order Types and Modifiers* (PDF) [E10]; *Nasdaq TotalView-ITCH 5.0* specification (PDF; NOII message fields and the statement that non-displayed orders generate no Add Order message) [E20]; the Nasdaq Texas venue page; listing pages for WYNN and RRR | https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf ; https://www.nasdaqtrader.com/content/productsservices/trading/ordertypesg.pdf ; https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf ; https://www.nasdaqtrader.com/Trader.aspx?id=Nasdaq_Texas ; https://www.nasdaq.com/market-activity/stocks/wynn ; https://www.nasdaq.com/market-activity/stocks/rrr | `docs/data/liquidity_sources.md` sections 4, 7; `src/step1_event_study.py` |
| **Intercontinental Exchange**, press release announcing NYSE Texas (NYSE Chicago to be reincorporated in Texas and renamed), 2025-02-12 | https://ir.theice.com/press/news-details/2025/The-New-York-Stock-Exchange-to-Launch-NYSE-Texas/default.aspx | `docs/data/liquidity_sources.md` section 3 |
| **Tethys Technology**, "Auction Volume Report: Americas," December 2024 (industry vendor; six-month median closing-auction share NYSE 12.48%, Nasdaq 10.08%) [19] | https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf | `docs/data/liquidity_sources.md` section 7 |
| **Internet Archive**, Wayback Machine availability API and CDX API (the CDX API confirmed that no usable 2015-2018 monthly LVCVA captures exist) | https://archive.org/wayback/available ; https://web.archive.org/cdx/search/cdx | `src/step0p_lvcva.py`, `src/check_links.py` |
| **Crossref** REST API: bibliographic records used to verify every DOI in this file and in the thesis (also `src/check_links.py`'s fallback for DOI links that publishers block) | https://api.crossref.org/works/10.2307/1913210 (example) | this file; `src/check_links.py` |

---

## 3. News, press releases and event calendars

### 3.1 Corporate events and one-off shocks (`data/corporate_events.csv`, `src/step0i_events.py`)

| Event | Source (publisher, title, date) | URL |
|---|---|---|
| People Inc. (formerly IAC) non-binding take-private bid for MGM, 2026-06-01, withdrawn 2026-09-23 [54] | MGM Resorts International, "MGM Resorts International Confirms Receipt of Acquisition Proposal from People Incorporated," PR Newswire, 2026-06-01. CNBC, "MGM Resorts shares sink 11% after Barry Diller's People Inc. rescinds takeover offer," 2026-09-24 | https://www.prnewswire.com/news-releases/mgm-resorts-international-confirms-receipt-of-acquisition-proposal-from-people-incorporated-302787276.html ; https://www.cnbc.com/2026/09/24/barry-diller-people-mgm-resorts.html |
| MGM reportedly discussing a bid for People Inc., 2026-09-24 and 2026-09-30 | Bloomberg, "MGM Resorts Is Discussing Making a Bid for People: WSJ" (headline as a web search lists it), 2026-09-24. CNBC, "MGM CEO leaves door open to People Inc. bid as casino dealmaking heats up," 2026-09-30 | https://www.bloomberg.com/news/articles/2026-09-24/mgm-resorts-is-discussing-making-a-bid-for-people-wsj ; https://www.cnbc.com/2026/09/30/mgm-barry-diller-people-inc-casino-dealmaking.html |
| Fertitta Entertainment take-private of Caesars at $31.00 a share [3] | Bloomberg, "Caesars Casino Chain Draws Buyout Interest From Fertitta, Report Says" (headline as a web search lists it; the URL slug reads "...-ft-says"), 2026-02-26. CDC Gaming, "Caesars Entertainment considering takeover offers; Tilman Fertitta could bid: report," 2026-02-26 (the same Financial Times story). Nasdaq, "Caesars Entertainment Enters Into Agreement to Be Acquired by Fertitta Entertainment," 2026-05-28. CDC Gaming, "Caesars shareholders approve $17.6 billion merger with Fertitta Entertainment," 2026-09-23 | https://www.bloomberg.com/news/articles/2026-02-26/caesars-casino-chain-draw-buyout-interest-from-fertitta-ft-says ; https://cdcgaming.com/caesars-entertainment-considering-takeover-offers-tilman-fertitta-could-bid-report/ ; https://www.nasdaq.com/press-release/caesars-entertainment-enters-agreement-be-acquired-fertitta-entertainment-2026-05-28 ; https://cdcgaming.com/caesars-shareholders-approve-17-6-billion-merger-with-fertitta-entertainment/ |
| Las Vegas Sands completes the sale of The Venetian/Palazzo/Venetian Expo, 2022-02-23 [4] | Las Vegas Sands Corp. press release (Exhibit 99.1 to an 8-K), SEC EDGAR | https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm |
| WSJ report on allegations against Steve Wynn, 2018-01-26; Wynn resigns 2018-02-06 | CNBC, "Wynn shares tumble 10% after reports of 'decades-long pattern of sexual misconduct' by CEO Steve Wynn," 2018-01-26 | https://www.cnbc.com/2018/01/26/wynn-stock-drops-7-percent-after-alleged-sexual-misconduct-by-steve-wynn-report.html |
| MGM Resorts cyberattack, September 2023 | MGM Resorts International, "MGM Resorts International Statement on Cybersecurity Issue," 2023-09-12 (Exhibit 99.1 to an 8-K) | https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm |
| Eldorado Resorts completes the acquisition of Caesars Entertainment Corporation, 2020-07-20 (structural break in the CZR series) | Form 8-K of Caesars Entertainment, Inc., SEC EDGAR | https://www.sec.gov/Archives/edgar/data/1590895/000119312520195568/d39058d8k.htm |
| VICI Properties acquires MGM Growth Properties, announced 2021-08-04, closed 2022-04-29 | VICI Properties, "VICI Properties Inc. Completes $17.2 Billion Strategic Acquisition of MGM Growth Properties LLC," 2022-04-29. The code cites the Business Wire copy (www.businesswire.com/news/home/20220429005444/en/...), which answers scripted requests with HTTP 403; the same release is on the SEC and Nasdaq pages | https://www.sec.gov/Archives/edgar/data/1705696/000119312522134159/d291163dex992.htm ; https://www.nasdaq.com/press-release/vici-properties-inc.-completes-$17.2-billion-strategic-acquisition-of-mgm-growth |
| Wynn suspends its dividend (Q1 2020 results, 2020-05-06), resumed at $0.25 with Q1 2023 results (2023-05-09) | Casino.org, "Wynn Q1 Loss Wider Than Estimates, Revenue Tops Forecasts, Dividend 'Temporarily' Suspended," 2020-05-06 (the URL slug reads "wynn-posted-a-q1-loss-suspends-dividend-due-to-coronavirus"). Wynn Resorts, "Wynn Resorts, Limited Reports First Quarter 2023 Results," 2023-05-09 | https://www.casino.org/news/wynn-posted-a-q1-loss-suspends-dividend-due-to-coronavirus/ ; https://www.sec.gov/Archives/edgar/data/1174922/000117492223000104/ex991wrlq12023pressrelease.htm |
| Route 91 Harvest Festival shooting from Mandalay Bay, 2017-10-01 | Wikipedia, "2017 Las Vegas shooting". CNBC, "Casino stocks fall, led by Mandalay Bay-owner MGM, after Las Vegas shooting," 2017-10-02 (replaces the Reuters article cited in the code, reuters.com/article/us-lasvegas-shooting-mgm-idUSKCN1C7222, which answers scripted requests with HTTP 401) | https://en.wikipedia.org/wiki/Las_Vegas_shooting ; https://www.cnbc.com/2017/10/02/casino-stocks-fall-led-by-mandalay-bay-owner-mgm-after-las-vegas-shooting.html |
| Red Rock Resorts agrees to sell the Palms to the San Manuel Band of Mission Indians for $650 million, 2021-05-04 | Red Rock Resorts press release (SEC exhibit above). Las Vegas Sun, "Red Rock Resorts to sell Palms to California tribe for $650M," 2021-05-04 | https://www.sec.gov/Archives/edgar/data/1653653/000156459021023007/d184077dex991.htm ; https://lasvegassun.com/news/2021/may/04/red-rock-resorts-to-sell-palms-for-650m/ |
| Boyd Gaming agrees to sell its roughly 5% FanDuel stake to Flutter for $1.755 billion, 2025-07-10 | Boyd Gaming, "BOYD GAMING TO SELL FANDUEL INTEREST FOR $1.755 BILLION," 2025-07-10. The newsroom URL cited in the code redirects to the site's 404 page and is dead; replaced by the investor-relations page and the SEC exhibit | https://investors.boydgaming.com/2025-07-10-BOYD-GAMING-TO-SELL-FANDUEL-INTEREST-FOR-1-755-BILLION ; https://www.sec.gov/Archives/edgar/data/906553/000119312525159374/d15462dex991.htm |
| Nevada governor orders casinos closed, 2020-03-17; reopening 2020-06-04 | Las Vegas Sun, "Sisolak orders statewide shutdown of casinos, other nonessential businesses," 2020-03-17. Casino.org, "Gov. Sisolak Affirms June 4 Reopening Date for Nevada Casinos, Promises Visitor Safety," 2020-05-27 | https://lasvegassun.com/news/2020/mar/17/sisoak-to-announce-statewide-shutdown-of-casinos-n/ ; https://www.casino.org/news/gov-sisolak-affirms-june-4-reopening-date-for-nevada-casinos-promises-visitor-safety/ |

### 3.2 Confirming when data became public (`src/step0f_market_data.py`, `src/step0r_macau.py`)

| Fact confirmed | Source (publisher, title, date) | URL |
|---|---|---|
| University of Michigan final consumer sentiment for July 2019 was released on Friday 2019-08-02 (one day after a 31-day lag would have assumed) | CNBC, "US consumer sentiment index hits 98.4 in July, slightly topping June numbers," 2019-08-02 | https://www.cnbc.com/2019/08/02/us-consumer-sentiment-july-2019-final.html |
| Final sentiment for January 2024 was released on Friday 2024-02-02 | Bloomberg, "US Consumer Sentiment Increases Sharply at Start of 2024" (headline as listed by a web search), 2024-02-02 | https://www.bloomberg.com/news/articles/2024-02-02/us-consumer-sentiment-increases-sharply-at-start-of-2024 |
| Macao DICJ monthly revenue appears on the 1st calendar day of the following month (two spot checks) | asgam.com, "Macau GGR up 14.4% year-on-year to MOP$21.1 billion in November," 2025-12-01; asgam.com, "Macau GGR up 15% year-on-year to MOP$22.6 billion in March," 2026-04-01 | https://asgam.com/2025/12/01/macau-ggr-up-14-4-year-on-year-to-mop21-1-billion-in-november/ ; https://asgam.com/2026/04/01/macau-ggr-up-15-year-on-year-to-mop22-6-billion-in-march/ |

### 3.3 Las Vegas event calendar (`data/vegas_events.csv`, `src/step0i_events.py`)

Hand-curated, one source per row (125 rows). The distinct sources, by page:

| Event family | URL |
|---|---|
| CES (annual technology trade show) | https://en.wikipedia.org/wiki/CES_(annual_technology_trade_show) |
| Chinese New Year dates, 2015-2027 | https://www.travelchinaguide.com/essential/holidays/new-year/dates.htm |
| Golden Week (China): Wikipedia page, and the State Council holiday notice named in the data file (www.gov.cn does not resolve from this machine's network, section 7) | https://en.wikipedia.org/wiki/Golden_Week_(China) |
| NCAA men's basketball tournament | https://en.wikipedia.org/wiki/NCAA_Division_I_men%27s_basketball_tournament |
| NAB Show; SEMA Show; ConExpo-Con/Agg; National Finals Rodeo | https://en.wikipedia.org/wiki/NAB_Show ; https://www.sema.org/event/sema-show ; https://www.conexpoconagg.com/conexpo-con-agg-construction-trade-show ; https://www.visitlasvegas.com/nfr/ |
| Labor Day; New Year's Eve | https://en.wikipedia.org/wiki/Labor_Day ; https://en.wikipedia.org/wiki/New_Year%27s_Eve |
| Boxing and UFC cards: Mayweather vs. Pacquiao, Mayweather vs. McGregor, Canelo vs. Golovkin I-III, Canelo vs. Crawford, Fury vs. Wilder II-III, UFC 196, 202, 229, 264 | https://en.wikipedia.org/wiki/Mayweather_vs._Pacquiao ; https://en.wikipedia.org/wiki/Mayweather_vs._McGregor ; https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin ; https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin_II ; https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin_III ; https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Terence_Crawford ; https://en.wikipedia.org/wiki/Deontay_Wilder_vs._Tyson_Fury_II ; https://en.wikipedia.org/wiki/Tyson_Fury_vs._Deontay_Wilder_III ; https://en.wikipedia.org/wiki/UFC_196 ; https://en.wikipedia.org/wiki/UFC_202 ; https://en.wikipedia.org/wiki/UFC_229 ; https://en.wikipedia.org/wiki/UFC_264 |
| Formula 1 Las Vegas Grand Prix 2023-2025 (the code builds the other years' page URLs from the pattern `https://en.wikipedia.org/wiki/<year>_Las_Vegas_Grand_Prix`); Super Bowl LVIII | https://en.wikipedia.org/wiki/2023_Las_Vegas_Grand_Prix ; https://en.wikipedia.org/wiki/2024_Las_Vegas_Grand_Prix ; https://en.wikipedia.org/wiki/2025_Las_Vegas_Grand_Prix ; https://en.wikipedia.org/wiki/Super_Bowl_LVIII |

### 3.4 Nevada COVID-19 closure and reopening timeline (`data/regime/nv_closure.csv`, decision D38)

The NGCB notices and the Governor's directive are in section 1.2. News sources for the same timeline, each with its
title and date in the data file:

| Publisher, title, date | URL |
|---|---|
| Carson Now, "Nevada governor orders statewide closure of non-essential businesses, including casinos, following in footsteps of other states," 2020-03-17 (WordPress.com answers scripted requests with HTTP 429; the article was opened through a second fetcher, section 7) | https://www.carsonnow.org/03/17/2020/nevada-governor-order-statewide-closure-non-essential-businesses-including-casinos |
| The Nevada Independent, "Sisolak targeting June 4 reopening date for casinos," 2020-05-22 | https://thenevadaindependent.com/article/sisolak-targeting-june-4-reopening-date-for-casinos |
| NBC News (Associated Press), "Nevada eyes June 4 as reopening date for casinos," 2020-05-22 | https://www.nbcnews.com/card/nevada-eyes-june-4-are-reopening-date-casinos-n1213626 |
| CDC Gaming Reports, "Governor: Nevada casinos can welcome back visitors on June 4," 2020-05-27 | https://cdcgaming.com/governor-nevada-casinos-can-welcome-back-visitors-on-june-4/ |
| Sierra Nevada Ally (repost of the State of Nevada press release), "Nevada Health Response Releases Phase 2 Directive, Guidance," 2020-05-28 | https://sierranevadaally.org/2020/05/28/nevada-health-response-releases-phase-2-directive-guidance/ |
| CDC Gaming Reports, "Nevada: Casinos face 25% capacity restrictions over next three weeks to bring down COVID numbers," 2020-11-22 | https://cdcgaming.com/nevada-casinos-face-25-capacity-restrictions-over-next-three-weeks-to-bring-down-covid-numbers/ |
| CDC Gaming Reports, "Nevada Gaming Control Board issues notice on end of COVID-19 casino restrictions," 2021-05-27 | https://cdcgaming.com/brief/nevada-gaming-control-board-issues-notice-on-end-of-covid-19-casino-restrictions/ |

The Casino.org and Las Vegas Sun articles of 2020-03-17 and 2020-05-27 are in section 3.1. The data file also
cites the NGCB's "Health and Safety Policies for the Resumption of Gaming Operations: Nonrestricted Licensees"
(version of 2020-05-01) as hosted by White Pine County, Nevada
(whitepinecounty.net/DocumentCenter/View/5560/...). That copy now answers HTTP 404 and has no Wayback Machine
snapshot; the same policy is NGCB Notice to Licensees 2020-25 (section 1.2), which loads, so that is the link to use.

---

## 4. Academic and statistical methods

Methods actually implemented in this project's code (checked against the citing script). Page ranges are the
published ones; where Crossref carries only a first page, the end page comes from the publisher or a standard
citation and is not separately checked.

### 4.1 Inference, resampling and multiple testing

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator and a Direct Test for Heteroskedasticity." *Econometrica* 48(4), 817-838 | DOI: 10.2307/1912934 | HC1 heteroskedasticity-robust standard errors | `src/step1_event_study.py` (statsmodels `cov_type="HC1"`) |
| Newey, W. K. & West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." *Econometrica* 55(3), 703-708 [24] | DOI: 10.2307/1913610 | HAC t-statistics | `src/lib/metrics.py` (`newey_west_t`), `src/step4_metrics.py`, `src/conf_c1_nowcast.py` |
| Benjamini, Y. & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society, Series B* 57(1), 289-300 [29] | DOI: 10.1111/j.2517-6161.1995.tb02031.x | `q_bh` false-discovery-rate control over the correlation sweep | `src/lib/sweep.py`, `src/step5_correlation_sweep.py` |
| Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." *Annals of Statistics* 7(1), 1-26 [30] | DOI: 10.1214/aos/1176344552 | Bootstrap | `src/lib/sweep.py`, `src/lib/overfit.py` |
| Künsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary Observations." *Annals of Statistics* 17(3), 1217-1241 [31] | DOI: 10.1214/aos/1176347265 | Moving-block bootstrap for dependent series | `src/lib/sweep.py`, `src/lib/overfit.py`, `src/step0k_dwell_model.py`, `src/step0l_casino_plane_model.py` |
| Davison, A. C. & Hinkley, D. V. (1997). *Bootstrap Methods and their Application.* Cambridge University Press | DOI: 10.1017/CBO9780511802843 | Add-one smoothing so a resampling p-value is never exactly 0 | `src/lib/sweep.py` |
| Phipson, B. & Smyth, G. K. (2010). "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn." *Statistical Applications in Genetics and Molecular Biology* 9(1) | DOI: 10.2202/1544-6115.1585 | Placebo p-value (1 + hits) / (1 + draws) | `src/conf_c1_nowcast.py` |
| Brown, M. B. & Forsythe, A. B. (1974). "Robust Tests for the Equality of Variances." *Journal of the American Statistical Association* 69(346), 364-367 | DOI: 10.1080/01621459.1974.10482955 | Median-centred Levene test on release-day returns | `src/step1_event_study.py` (`scipy.stats.levene(center="median")`) |
| Mann, H. B. & Whitney, D. R. (1947). "On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other." *Annals of Mathematical Statistics* 18(1), 50-60 | DOI: 10.1214/aoms/1177730491 | Rank test on absolute release-day returns | `src/step1_event_study.py` (`scipy.stats.mannwhitneyu`) |
| Lawson, C. L. & Hanson, R. J. (1974). *Solving Least Squares Problems.* Prentice-Hall (SIAM Classics edition 1995) | DOI: 10.1137/1.9781611971217 (SIAM edition) | Non-negative least squares for the dwell-time deconvolution | `src/step0k_dwell_model.py` (`scipy.optimize.nnls`) |
| Fisher, R. A. (1921). "On the 'Probable Error' of a Coefficient of Correlation Deduced from a Small Sample." *Metron* 1, 3-32 (no DOI; bibliographic details as given in the script headers, not independently verified) | no URL | atanh variance-stabilising transform for correlation intervals and power | `src/conf_c5_power.py`, `src/step0l_casino_plane_model.py` |
| Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Lawrence Erlbaum (Routledge reprint) | DOI: 10.4324/9780203771587 | Minimum detectable effect size | `src/conf_c5_power.py` |

### 4.2 Backtest overfitting and performance statistics

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| Bailey, D. H. & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *Journal of Portfolio Management* 40(5), 94-107 [32] | DOI: 10.3905/jpm.2014.40.5.094 | Probabilistic and Deflated Sharpe Ratio over the logged trials | `src/lib/overfit.py`, `src/step7_train.py` |
| Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance* 20(4), 39-69 [33] (Crossref dates first online publication to September 2016) | DOI: 10.21314/JCF.2016.322 | PBO by combinatorially symmetric cross-validation | `src/lib/overfit.py` |
| Lo, A. W. (2002). "The Statistics of Sharpe Ratios." *Financial Analysts Journal* 58(4), 36-52 | DOI: 10.2469/faj.v58.n4.2453 | Standard error of a Sharpe ratio; detectable Sharpe | `src/conf_c5_power.py`, `src/step7_train.py` |
| Mertens, E. (2002). "Comments on Variance of the IID Estimator in Lo (2002)." Working paper (cited by Bailey & López de Prado 2014; details as in `src/conf_c5_power.py`, not located online by this project) | no DOI, no URL | Skewness and kurtosis correction to the variance of a Sharpe ratio: used inside the probabilistic Sharpe ratio, deliberately not applied in the power calculation | `src/lib/overfit.py` (`probabilistic_sharpe_ratio`), `src/conf_c5_power.py` |
| Gelman, A. & Carlin, J. (2014). "Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors." *Perspectives on Psychological Science* 9(6), 641-651 | DOI: 10.1177/1745691614551642 | Why a barely significant result in a low-power study overstates the effect | `src/conf_c5_power.py` |

### 4.3 Forecast evaluation

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| Campbell, J. Y. & Thompson, S. B. (2008). "Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?" *Review of Financial Studies* 21(4), 1509-1531 | DOI: 10.1093/rfs/hhm055 | Out-of-sample R-squared against a historical-average benchmark | `src/conf_c1_nowcast.py` |
| Clark, T. E. & West, K. D. (2007). "Approximately normal tests for equal predictive accuracy in nested models." *Journal of Econometrics* 138(1), 291-311 | DOI: 10.1016/j.jeconom.2006.05.023 | Test of the jets model against the nested no-signal model | `src/conf_c1_nowcast.py` |

### 4.4 Machine learning, weak supervision and calibration

Implemented in `src/ml/trainer_py.py` and `cpp/ml_trainer` (ridge, elastic net, logistic regression, gradient
boosting) and in `src/step0l_casino_plane_model.py` (the casino-plane classifier).

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| Hoerl, A. E. & Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics* 12(1), 55-67 [34] | DOI: 10.1080/00401706.1970.10488634 | Ridge regression | `src/ml/trainer_py.py` |
| Zou, H. & Hastie, T. (2005). "Regularization and Variable Selection via the Elastic Net." *Journal of the Royal Statistical Society, Series B* 67(2), 301-320 [35] | DOI: 10.1111/j.1467-9868.2005.00503.x | Elastic net | `src/ml/trainer_py.py` |
| Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics* 29(5), 1189-1232 [36] | DOI: 10.1214/aos/1013203451 | Gradient boosting | `src/ml/trainer_py.py`, `src/step0l_casino_plane_model.py` |
| Dawid, A. P. & Skene, A. M. (1979). "Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm." *Journal of the Royal Statistical Society, Series C (Applied Statistics)* 28(1), 20-28 [27] | DOI: 10.2307/2346806 | EM label model for the casino-plane labeling functions | `src/step0l_casino_plane_model.py` |
| Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S. & Ré, C. (2017). "Snorkel: Rapid Training Data Creation with Weak Supervision." *Proceedings of the VLDB Endowment* 11(3), 269-282 [28] | DOI: 10.14778/3157794.3157797 | Weak supervision; noise-aware discriminative training | `src/step0l_casino_plane_model.py` |
| Platt, J. C. (1999). "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods." In *Advances in Large Margin Classifiers*, MIT Press, 61-74 [37] (the volume is dated 2000; Crossref lists the chapter as "Probabilities for SV Machines") | DOI: 10.7551/mitpress/1113.003.0008 | Sigmoid probability calibration | `src/step0l_casino_plane_model.py` |
| Zadrozny, B. & Elkan, C. (2002). "Transforming Classifier Scores into Accurate Multiclass Probability Estimates." *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694-699 [38] | DOI: 10.1145/775047.775151 | Calibration (isotonic) | `src/step0l_casino_plane_model.py` |
| Niculescu-Mizil, A. & Caruana, R. (2005). "Predicting good probabilities with supervised learning." *Proceedings of the 22nd International Conference on Machine Learning*, 625-632 | DOI: 10.1145/1102351.1102430 | Calibration comparison | `src/step0l_casino_plane_model.py` |
| Brier, G. W. (1950). "Verification of Forecasts Expressed in Terms of Probability." *Monthly Weather Review* 78(1), 1-3 | DOI: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2 | Brier score | `src/step0l_casino_plane_model.py` |
| Pakdaman Naeini, M., Cooper, G. F. & Hauskrecht, M. (2015). "Obtaining Well Calibrated Probabilities Using Bayesian Binning." *Proceedings of the AAAI Conference on Artificial Intelligence* 29(1) | DOI: 10.1609/aaai.v29i1.9602 | Expected calibration error | `src/step0l_casino_plane_model.py` |
| Horvitz, D. G. & Thompson, D. J. (1952). "A Generalization of Sampling Without Replacement from a Finite Universe." *Journal of the American Statistical Association* 47(260), 663-685 | DOI: 10.1080/01621459.1952.10483446 | Inverse-probability weighting of visits | `src/step0l_casino_plane_model.py` |
| Robins, J. M. & Finkelstein, D. M. (2000). "Correcting for Noncompliance and Dependent Censoring in an AIDS Clinical Trial with Inverse Probability of Censoring Weighted (IPCW) Log-Rank Tests." *Biometrics* 56(3), 779-788 | DOI: 10.1111/j.0006-341X.2000.00779.x | Censoring correction for incomplete visits | `src/step0l_casino_plane_model.py` |
| Kish, L. (1965). *Survey Sampling.* Wiley (no DOI; details as in the script header, not independently verified) | no URL | Effective sample size of weighted data | `src/step0l_casino_plane_model.py` |

### 4.5 Market microstructure, price impact and costs

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." *Econometrica* 53(6), 1315-1335 [45], [E9]. End page 1335 follows JSTOR; Crossref has only the first page and the Econometric Society's own page prints 1336 | DOI: 10.2307/1913210 ; https://www.jstor.org/stable/1913210 ; https://ideas.repec.org/a/ecm/emetrp/v53y1985i6p1315-35.html ; publisher's abstract page https://www.econometricsociety.org/publications/econometrica/1985/11/01/continuous-auctions-and-insider-trading | Linear price impact; depth measured against order flow | `docs/data/liquidity_sources.md` section 8 |
| Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. & Bouchaud, J.-P. (2011). "Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X* 1, 021006 [21], [E7] | DOI: 10.1103/PhysRevX.1.021006 ; https://arxiv.org/abs/1105.1694 | The square-root impact law used in the cost model (D13) | `src/lib/costs.py`, `src/step3_costs.py` |
| Bouchaud, J.-P., Bonart, J., Donier, J. & Gould, M. (2018). *Trades, Quotes and Prices: Financial Markets Under the Microscope.* Cambridge University Press [22], [E8] | DOI: 10.1017/9781316659335 | Order-book dynamics, V-shaped liquidity, metaorder impact | same |
| Almgren, R., Thum, C., Hauptmann, E. & Li, H. (2005). "Direct Estimation of Equity Market Impact." *Risk* 18(7), 58-62 [23], [E16]. This paper's own data rejects the square-root exponent in favour of a 3/5 power law, so it is cited for "impact is concave and sub-linear", not as the source of the square-root model. Page range as cited in secondary sources, not independently verified | https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf (working paper, May 10, 2005) | Empirical impact study | `src/step3b_liquidity_analysis.py` |
| Frazzini, A., Israel, R. & Moskowitz, T. J. (2018). "Trading Costs." AQR Capital Management working paper [46], [E17] | https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs | Realised institutional costs are below naive estimates, so the cost model's constant is an upper bound | `src/step3b_liquidity_analysis.py` |
| Hasbrouck, J. (2007). *Empirical Market Microstructure: The Institutions, Economics, and Econometrics of Securities Trading.* Oxford University Press. ISBN 978-0-19-530164-9 [47] | DOI: 10.1093/oso/9780195301649.001.0001 ; https://global.oup.com/academic/product/empirical-market-microstructure-9780195301649 | General microstructure reference | `src/step3b_liquidity_analysis.py` |

### 4.6 Aircraft data and queueing

| Citation | DOI / URL | Used for | Where |
|---|---|---|---|
| Schäfer, M., Strohmeier, M., Lenders, V., Martinovic, I. & Wilhelm, M. (2014). "Bringing Up OpenSky: A Large-scale ADS-B Sensor Network for Research." *Proceedings of the 13th International Symposium on Information Processing in Sensor Networks (IPSN 2014)*, 83-94 [25] | DOI: 10.1109/IPSN.2014.6846743 | Describes the OpenSky Network data source | `src/step0n_opensky_visits.py` |
| Little, J. D. C. (1961). "A Proof for the Queuing Formula: L = λW." *Operations Research* 9(3), 383-387 [48] | DOI: 10.1287/opre.9.3.383 | The queueing identity behind the dwell-time convolution | THESIS section 5.1 |

---

## 5. Software

Versions are those installed in the project's environment (`pip show`, 2026-10-03). Project pages accessed 2026-10-03.

| Package | Version | Citation or project page | Used for |
|---|---|---|---|
| Python | 3.13 | https://www.python.org/ | everything |
| pandas | 3.0.6 | McKinney, W. (2010). "Data Structures for Statistical Computing in Python." *Proceedings of the 9th Python in Science Conference*, 56-61 [39]. DOI: 10.25080/Majora-92bf1922-00a ; https://pandas.pydata.org/ | tables and time series |
| NumPy | 2.5.3 | Harris, C. R. et al. (2020). "Array programming with NumPy." *Nature* 585, 357-362 [40]. DOI: 10.1038/s41586-020-2649-2 ; https://numpy.org/ | arrays |
| SciPy | 1.18.1 | Virtanen, P. et al. (2020). "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." *Nature Methods* 17(3), 261-272 [52]. DOI: 10.1038/s41592-019-0686-2 ; https://scipy.org/ ; `scipy.stats.pearsonr` documentation https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html | statistics, optimisation (`nnls`), distributions, Pearson and Spearman correlations |
| scikit-learn | 1.9.1 | Pedregosa, F. et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research* 12, 2825-2830 [41]. https://jmlr.org/papers/v12/pedregosa11a.html ; https://scikit-learn.org/ | logistic regression, histogram gradient boosting, isotonic regression |
| statsmodels | 0.15.0 (with patsy 1.0.3) | Seabold, S. & Perktold, J. (2010). "statsmodels: Econometric and statistical modeling with python." *Proceedings of the 9th Python in Science Conference*, 92-96 [42]. DOI: 10.25080/Majora-92bf1922-011 ; https://www.statsmodels.org/ | OLS with HC1 errors, power calculations |
| matplotlib | 3.11.2 | Hunter, J. D. (2007). "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering* 9(3), 90-95. DOI: 10.1109/MCSE.2007.55 ; https://matplotlib.org/ | plots |
| plotly | 7.1.0 | https://plotly.com/python/ ; https://pypi.org/project/plotly/ | interactive plots |
| PyMuPDF (`pymupdf`) | 1.28.2 | https://pymupdf.readthedocs.io/ ; https://pypi.org/project/PyMuPDF/ | PDF text extraction and page rendering (NGCB, TFMSC, vision cross-check) |
| lxml | 6.1.3 | https://lxml.de/ ; https://pypi.org/project/lxml/ | HTML and XML parsing |
| openpyxl | 3.1.5 | https://openpyxl.readthedocs.io/ ; https://pypi.org/project/openpyxl/ | Excel workbooks (LVCVA) |
| pyarrow | 25.0.1 | https://arrow.apache.org/ ; https://pypi.org/project/pyarrow/ | Parquet files |
| joblib | 1.6.0 | https://joblib.readthedocs.io/ ; https://pypi.org/project/joblib/ | parallel loops |
| requests | 2.34.2 (with urllib3 2.8.0) | https://requests.readthedocs.io/ ; https://urllib3.readthedocs.io/ ; https://pypi.org/project/requests/ ; https://pypi.org/project/urllib3/ | web pulls and the link checker |
| yfinance | 1.7.0 | Ran Aroussi. Apache-2.0. https://github.com/ranaroussi/yfinance ; https://pypi.org/project/yfinance/ [E4] | Yahoo! Finance prices |
| databento (Python client) | 0.87.0 (with databento-dbn 0.70.0) | https://docs.databento.com/ ; https://pypi.org/project/databento/ ; the DBN encoding library https://github.com/databento/dbn , whose `publishers.rs` (release v0.71.0, 2026-09-29, https://github.com/databento/dbn/blob/v0.71.0/rust/dbn/src/publishers.rs) names each dataset's venue [E6] | market-data pulls |
| pandas_market_calendars | 5.4.0 (with exchange_calendars 4.13.2) | https://pandas-market-calendars.readthedocs.io/ ; https://pypi.org/project/pandas-market-calendars/ | NYSE session calendar (`src/lib/calendar.py`) |
| backtrader | 1.9.78.123 | Daniel Rodriguez. GPLv3+. https://github.com/mementum/backtrader ; https://pypi.org/project/backtrader/ ; documentation https://www.backtrader.com/docu/broker/ , https://www.backtrader.com/docu/filler/ , https://www.backtrader.com/docu/slippage/slippage/ [E1]-[E4] | the owner's starter framework; independent engine cross-check (`src/lib/bt_crosscheck.py`) |
| CuPy | `cupy-cuda12x` 14.2.0 | Okuta, R., Unno, Y., Nishino, D., Hido, S. & Loomis, C. (2017). "CuPy: A NumPy-Compatible Library for GPU Calculations." *Workshop on Machine Learning Systems (LearningSys) at NIPS 2017* [53]. http://learningsys.org/nips17/assets/papers/paper_16.pdf ; https://cupy.dev/ | GPU float32 resampling for the correlation sweep |
| pytest | 9.1.1 | https://docs.pytest.org/ ; https://pypi.org/project/pytest/ | the test suites |
| C++ toolchain for the dual Python/C++ ML trainer (`notes/ML_SPEC.md`) | MinGW g++ 13.1 with OpenMP; MSVC 2022 (`/fsanitize=address`); clang-tidy | https://gcc.gnu.org/ ; https://www.openmp.org/ ; https://www.mingw-w64.org/ ; https://visualstudio.microsoft.com/ ; https://clang.llvm.org/extra/clang-tidy/ | `cpp/ml_trainer` |

---

## 6. Owner-supplied materials and internal records

| Item | What it is | Where |
|---|---|---|
| `HANDOFF.md` | The owner's hand-off document: goal, files, ground rules, the pre-registered sleeves A, B and C, steps and checkpoints | project root |
| Owner's starter backtesting framework [44] | `gqh-webull-backtrader-starter.zip`, unpacked to `_framework/`: backtrader example strategies (`dual_ma`, momentum rotation) and `examples/backtest/main.py`, used as the blending reference and for the execution-model comparison | `_framework/` |
| Owner-downloaded FAA files | `TFMSC-Report-98189.xls`, "TFMSC Report las Vegas.pdf", "OPSNET Report.pdf", "OPSNET Report all planes.pdf" (2026-10-02) | section 1.1 |
| Project design and decision records | `notes/ANALYSIS_PLAN.md`, `notes/ENGINE_SPEC.md`, `notes/ML_SPEC.md`, `notes/OWNER_DIRECTIVES.md`, `docs/DECISIONS.md` (D1-D41), `docs/data/*.md` | internal; no URL by design |
| Hand-curated project data | `data/vegas_events.csv` [55], `data/corporate_events.csv`, `data/regime/*.csv`, `data/ref/operator_categories.csv`; each row carries its own `source` | internal; sources in sections 3.1, 3.3, 3.4 |
| Project measurements | `data/half_spread.csv`, `data/databento_coverage.csv`, `data/liquidity/*.csv`, `data/raw/databento/spend_log.csv` | internal |

---

## 7. Link-check record (revision of 2026-10-03)

LINKCHECK_PLACEHOLDER
