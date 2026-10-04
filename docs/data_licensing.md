# Data sources, licences and what is published

Written 2026-10-03 for the Gator Quant Hacks submission. Every terms page named below was opened on **2026-10-03**
(the "accessed" date of every citation in this file). This is an engineering summary of public terms, not legal advice.
Dataset citations with full bibliographic detail are in [SOURCES.md](SOURCES.md); how each table is built is in
[data/](data/).

## 1. What is published and why

The public repository holds **code and documentation text only** (decisions D49 and D50 in
[DECISIONS.md](DECISIONS.md)): `src/`, the C++ trainer sources in `cpp/`, `tests/`, `README.md`, the two requirements
files and the text files in `docs/`. It contains **no data file, no result table, no picture, no price and no key**.
The quant-note PDF is submitted on Devpost only. Every dataset below is downloaded again from its publisher by the
script named in section 2; the README lists the three small input tables that the one-command reproduction needs.

Why a uniform "no data" rule, in order of strength:

1. **Databento** minute bars, quotes and order books are licensed exchange data. They are never published, not even
   row-level extracts such as minute-bar slices, book snapshots or per-trade fill prices (decision D45). Aggregate
   statistics that we computed from them (a median half-spread, a calibrated cost coefficient) are results, and appear
   in the documents.
2. Several sources **forbid or restrict copying**: Yahoo Finance, FRED series with a third-party copyright (S&P 500,
   ICE BofA, Cboe VIX, University of Michigan, ...), FINRA, OpenSky, LVCVA, Clark County (Harry Reid airport) and the
   American Gaming Association.
3. **Aircraft tail numbers, owner names and flight tracks are personal data.** OpenSky's terms require aircraft
   identifiers to be anonymised in any publication, and the FAA registry page itself says owners can ask for their name
   and address to be withheld (49 U.S.C. 44114(b)).
4. U.S. Government data and openly licensed data could be published, but they sit in the same files as the restricted
   data, so the owner chose one rule for everything (D49, D50). Section 2 states for each dataset whether it could
   have been published, so that an exception can be made on facts.

## 2. Dataset by dataset

"Published?" is **no** for every row (D49, D50). "Could be published?" is the licence reading only.

| # | Dataset | Publisher and terms (accessed 2026-10-03) | Could be published? | Rebuilt by |
|---|---|---|---|---|
| 1 | FAA OPSNET airport operations (daily counts, LAS HND VGT TEB PBI and national) | FAA Air Traffic Organization. U.S. Government work: "Copyright protection under this title is not available for any work of the United States Government" (17 U.S.C. 105(a), https://www.law.cornell.edu/uscode/text/17/105). OPSNET page: "The Operations Network (OPSNET) is the official source of FAA air traffic operations and delay data ... not publicly accessible until after the 20th of the next month" (https://aspm.faa.gov/opsnet/sys/main.asp). | Yes | `src/step0a_opsnet.py` (parses the owner's report PDFs) |
| 2 | FAA TFMSC (Traffic Flow Management System Counts), LAS HND VGT by aircraft type | Same basis as row 1. The query form needs a free FAA ASPM account (https://www.aspm.faa.gov/tfms/sys/Airport.asp); the login page publishes no data-use terms. | Yes (the 479 MB raw report is also too big) | `src/step0c_tfmsc.py`, `src/step0k_tfmsc_daily.py` |
| 3 | FAA Releasable Aircraft Database (registry) | FAA, https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download . U.S. Government work, **but** the page says the FAA lets private owners ask that "personally identifiable information, such as names and addresses" be withheld (49 U.S.C. 44114(b)). | No (personal data) | `src/step0m_reference_data.py` (downloads the zip) |
| 4 | Nevada Gaming Control Board (NGCB): monthly *Gaming Revenue Information* (Strip summary) and *Abbreviated Revenue Release* dates | State of Nevada. The agency site footer reads "Copyright (c) 2026 State of Nevada - All Rights Reserved" (https://www.gaming.nv.gov/ ; https://www.nv.gov/privacy-policy); no reuse licence is stated. USA.gov: "The U.S. government work designation does not apply to works of state and local governments. Those works may be protected by copyright" (https://www.usa.gov/government-copyright). We keep **figures** (facts) with the source URL of each month, never the PDFs. | Facts only, with attribution | `src/step0d_strip_gaming.py`, `src/step0e_release_dates.py` |
| 5 | LVCVA *Executive Summary of Southern Nevada Tourism Indicators* | Las Vegas Convention and Visitors Authority, Terms of Use (https://www.lvcva.com/privacy/, last modified 2022-03-21): "Copying or storing of any content for other than personal, noncommercial use is expressly prohibited without the prior written permission of the LVCVA or the copyright holder identified in the specific copyright notice." | No (permission needed) | `src/step0p_lvcva.py` |
| 6 | Harry Reid International Airport monthly *Traffic Summary* | Clark County Department of Aviation, Terms and Conditions (https://www.harryreidairport.com/terms-and-conditions): all site materials "are protected by copyright ... You cannot use the Content, except as specified herein." | No | `src/step0q_harry_reid.py` |
| 7 | TSA checkpoint passenger volumes (daily) | TSA, https://www.tsa.gov/travel/passenger-volumes . U.S. Government work (17 U.S.C. 105); the page states no further terms. | Yes | `src/step0s_extra_factors.py`, `src/step0x_regime.py` |
| 8 | NJ Division of Gaming Enforcement monthly revenue releases | State of New Jersey legal statement (https://nj.gov/nj/legal.shtml): "anyone may view, copy or distribute State information found here without obligation to the State, unless otherwise stated on particular material or information to which a restriction on free use may apply" (the State adds that it gives no warranty that the material is free of copyright claims). | Yes, with attribution | `src/step0v_online_gambling.py` |
| 9 | American Gaming Association *Commercial Gaming Revenue Tracker* (a few national quarterly figures) | AGA Terms of Use (https://www.americangaming.org/terms-of-use/): "You agree not to copy materials on the Sites"; licence "solely for your own personal use and not for republication, distribution". We keep only the individual statistics (eight quarterly online-share percentages and the CY2020 revenue split), cited by report URL, never the reports. | No (a few facts only) | `src/step0v_online_gambling.py` |
| 10 | SEC EDGAR filings (10-K, 10-Q, 8-K exhibits) | SEC, https://www.sec.gov/about/privacy-information : "Information presented on sec.gov is considered public information and may be copied or further distributed by users of the web site without the SEC's permission." Fair access: no more than 10 requests per second; automated clients must identify themselves. | Yes | `src/step0y_online_exposure.py` |
| 11 | FRED (St. Louis Fed), 19 series | Per series; see section 3. 13 public domain, 4 "citation required", 2 "pre-approval required". Terms: https://fred.stlouisfed.org/legal/ . | 13 yes, 6 no | `src/step0f_market_data.py`, `src/step0s_extra_factors.py` |
| 12 | DICJ Macao *Monthly Gross Revenue from Games of Fortune* | Gaming Inspection and Coordination Bureau, https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/index.html . The site carries no reuse terms (only a note that legislation text is "for reference"). | Facts, with attribution | `src/step0r_macau.py` |
| 13 | OurAirports `airports.csv` | David Megginson, https://ourairports.com/data/ : "All data is released to the Public Domain, and comes with no guarantee of accuracy or fitness for use." | Yes | `src/step0m_reference_data.py` |
| 14 | FINRA OTC Transparency weekly volumes (API) | FINRA, *Specific Terms for Equity Data* (last updated 2022-12-20, https://www.finra.org/developers/developers-products-solutions/finra-api-platform/specific-terms-equity-data ): redistribution to third-party end users only "for such End Users' non-commercial personal or professional use only"; "End Users shall not be permitted to further redistribute"; FINRA must be identified "as the owner and source". Derivative data is allowed. | No (raw weekly rows); aggregates with attribution | `src/step3b_finra_otc_volume.py` |
| 15 | adsb.lol ADS-B history (`globe_history_2023`, `globe_history_2024`) | https://www.adsb.lol/docs/open-data/historical/ : "License: ODbL 1.0". The repository README: "This database is made available under the Open Database License: http://opendatacommons.org/licenses/odbl/1.0/". ODbL requires attribution and share-alike for derived databases (https://opendatacommons.org/licenses/odbl/1-0/). | Aggregates yes (attribution); per-aircraft rows no (privacy) | `src/step0j_adsb_visits.py` |
| 16 | OpenSky Network REST API (flights per airport and day) | OpenSky Network, *General Terms of Use & Data License Agreement* (https://opensky-network.org/about/terms-of-use): licence "solely for the purpose of non-profit research and non-profit education"; 3(i) any publication must "anonymize or de-identify personally-identifiable information, aircraft identifiers, sensor locations"; 3(iii) "You will not distribute, disclose, transfer or otherwise make available the data set(s) to any person other than those employed by your institute"; 4(i) a publication must cite Schaefer et al. (2014) and give OpenSky a copy or link. | No (raw and per-aircraft); counts yes, with citation | `src/step0n_opensky_visits.py` (needs your own credentials) |
| 17 | Yahoo Finance prices, through `yfinance` | Yahoo Terms of Service, version of May 15, 2025 (https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html): "Unless you have explicit written permission, you must not reproduce, modify, rent, lease, sell, trade, distribute, transmit, broadcast, publicly perform, create derivative works based on, or exploit for any commercial purposes, any portion or use of, or access to, the Services", and members must not "access or collect data ... from our Services using any automated means, devices, programs, algorithms or methodologies, including but not limited to robots, spiders, scrapers, data mining tools"; the `yfinance` README (https://github.com/ranaroussi/yfinance , Apache-2.0) says the tool is "intended for research and educational purposes" and the Yahoo API "is intended for personal use only". | No | `src/lib/free_prices.py` (run by `python -m src.reproduce`), `src/step0f_market_data.py` |
| 18 | Databento (XNAS.ITCH and other venues: 1-minute bars, top of book, MBP-10) | Databento, https://databento.com/legal/terms-of-use (the page is script-rendered; we could not read the signed terms). Databento's blog says "You do NOT need a license to access historical (T+1) data" but lists "You plan to redistribute the data" among the situations where "you must have a license for historical data" (https://databento.com/blog/introduction-market-data-licensing , 2023-10-02), and a Databento representative wrote that most venues treat historical data as free to redistribute with attribution, with CME and ICE as exceptions (Elite Trader forum, https://www.elitetrader.com/et/threads/does-redistribution-of-historical-data-need-licensing-from-brokers-or-exchnages.372254/ , posts of January to March 2023: "Most trading venues take the position that their data becomes free to redistribute once the data becomes historical"; Databento "require[s] attribution"). **We apply the strictest reading: never publish.** | No (project decision D45) | `src/step0g_databento.py`, `src/step3a_liquidity_pull.py` (needs your own key) |
| 19 | Organisers' starter code (`gqh-webull-backtrader-starter.zip`) | Gator Quant Hacks / Webull. The zip carries no licence file, so all rights stay with its authors. No file of it is copied into this repository. `src/step4_blend_framework.py` loads its example strategies from an unpacked copy in `_framework/` at run time (optional), and `src/lib/report_html.py` borrows only the look of its report page. | No | (provided by the organisers) |
| 20 | Hand-curated event calendars and corporate events | Our own tables of dates (Chinese New Year, CES, boxing cards, M&A announcements); each row cites one public page (SEC filings, press releases, news, Wikipedia). Dates are facts; we copy no text. Wikipedia text is CC BY-SA 4.0 and is not used. | Yes | `src/step0i_events.py` (no network) |
| 21 | Company press-release quotations (BetMGM / Entain results, operators' 8-K exhibits) | Short quotations in `data/regime/online_exposure_facts.csv`, each with the source URL; the SEC filings are public information (row 10), the Entain announcements are copyright of their publishers and are quoted briefly for the online-share measurement. | Short quotations only | `src/step0y_online_exposure.py` |

## 3. FRED series (row 11), read from each series page on 2026-10-03

FRED labels every series with one of three licences (https://fred.stlouisfed.org/legal/):
*public domain, citation requested* (may be used without permission); *copyrighted, citation required* (may be used
with attribution; FRED forbids mirroring and bulk redistribution of its content); *copyrighted, pre-approval required*
("these series may only be used for non-commercial educational or personal use" without the copyright holder's written
permission). The label below is the `license` field in the JSON-LD block of each series page
(`results/repo_audit/fred_licence_check.py` re-reads them).

| Series | Title | FRED licence | Downloaded by |
|---|---|---|---|
| DSPIC96 | Real Disposable Personal Income (BEA) | public domain | step0f |
| UNRATE | Unemployment Rate (BLS) | public domain | step0f |
| GASREGW | US Regular All Formulations Gas Price (EIA) | public domain | step0f |
| ICSA | Initial Claims (DOL) | public domain | step0f |
| DCOILWTICO | Crude Oil Prices: WTI Cushing (EIA) | public domain | step0f |
| PSAVERT | Personal Saving Rate (BEA) | public domain | step0f |
| DTWEXBGS | Nominal Broad U.S. Dollar Index (Fed) | public domain | step0s |
| CCSA | Continued Claims (DOL) | public domain | step0s |
| CPIAUCSL | CPI for All Urban Consumers (BLS) | public domain | step0s |
| HOUST | New Privately-Owned Housing Units Started (Census) | public domain | step0s |
| DJFUELUSGULF | Kerosene-Type Jet Fuel Prices: U.S. Gulf Coast (EIA) | public domain | step0s |
| PCE | Personal Consumption Expenditures (BEA) | public domain | step0s |
| RSAFS | Advance Retail Sales (Census) | public domain | step0s |
| UMCSENT | University of Michigan: Consumer Sentiment | **citation required** ("Copyright, 2016, Surveys of Consumers, University of Michigan. Reprinted with permission.") | step0f |
| VIXCLS | CBOE Volatility Index: VIX | **citation required** ("Copyright, 2016, Chicago Board Options Exchange, Inc. Reprinted with permission.") | step0f |
| T10Y2Y | 10-Year minus 2-Year Treasury Constant Maturity | **citation required** | step0f |
| NFCI | Chicago Fed National Financial Conditions Index | **citation required** | step0s |
| BAMLH0A0HYM2 | ICE BofA US High Yield Index Option-Adjusted Spread | **pre-approval required** ("Reproduction of this data in any form is prohibited except with the prior written permission of ICE Data Indices"; FRED keeps 3 years of history from April 2026) | step0f |
| SP500 | S&P 500 | **pre-approval required** ("Reproduction of S&P 500 in any form is prohibited except with the prior written permission of S&P Dow Jones Indices LLC") | step0s |

Citation format FRED asks for: "<source>, <series title> [<series id>], retrieved from FRED, Federal Reserve Bank of
St. Louis; https://fred.stlouisfed.org/series/<series id>".

## 4. What each source asks of a published work

| Source | Obligation | Where we meet it |
|---|---|---|
| adsb.lol (ODbL 1.0) | Keep the licence notice and credit the source: "Contains information from adsb.lol aircraft tracking data, which is made available here under the Open Database License (ODbL)." A derived database that is made public must itself be offered under ODbL. | This file; the thesis and note cite adsb.lol; no derived ADS-B database is published. |
| OpenSky Network | Cite Schaefer, Strohmeier, Lenders, Martinovic and Wilhelm, "Bringing up OpenSky: A large-scale ADS-B sensor network for research", IPSN 2014 (https://doi.org/10.1109/IPSN.2014.6846743), and send OpenSky a copy or link of the publication (Terms of Use 4(i)). **Owner action: email the repo link and the note to OpenSky after submission.** | The thesis cites the paper. Only airport-day counts appear in the documents; no aircraft identifier is published. |
| FINRA | Identify FINRA as the owner and source of equity data and of data derived from it. | The liquidity section cites FINRA for the off-exchange shares. |
| Databento | Databento asks for attribution. | Documents that use the measured spreads name Databento (XNAS.ITCH) as the source. |
| FRED | Cite series as in section 3. | `docs/SOURCES.md`. |
| SEC | None (public information). Do not use the SEC name or EDGAR logo in a business name. | - |
| NJ DGE, NGCB, DICJ, TSA, FAA | Name the publisher; facts are not copyrighted, so no licence text applies to the figures. | `docs/SOURCES.md`. |

## 5. Keys and credentials (never committed)

| Secret | Where it goes | Used by |
|---|---|---|
| Databento API key (starts with `db-`) | environment variable `DATABENTO_API_KEY`, or one line `DATABENTO_API_KEY=...` in a file named `.env` in the project folder | `src/config.py` (`databento_key()`), `src/step0g_databento.py`, `src/step3a_liquidity_pull.py` |
| OpenSky OAuth2 client | a JSON file `credentials.json` in the project folder: `{"clientId": "...", "clientSecret": "..."}` | `src/step0n_opensky_visits.py`, `src/step0n2_opensky_extra_fetch.py` |

`.gitignore` hides `.env`, `.env.*`, `credentials*.json`, `secrets.*`, key files and the scratch script
`import databento as db.py`. `python -m src.check_secrets` lists the files git would commit and fails on a key pattern,
on the exact key strings stored in those local files (compared without printing them), on any data file, picture or
internal note, on a file over 50 MB and on a pasted price table. It prints only file names.

## 6. Software licences (packages used)

Licence strings are read from each installed package's metadata (`importlib.metadata`, 2026-10-03). Nothing below is
copied into this repository; the packages are installed by `pip`.

| Package (version) | Licence | File |
|---|---|---|
| numpy 2.5.3 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | requirements.txt |
| pandas 3.0.6 | BSD-3-Clause | requirements.txt |
| scipy 1.18.1 | BSD-3-Clause | requirements.txt |
| matplotlib 3.11.2 | Matplotlib licence (PSF-based, BSD-compatible) | requirements.txt |
| statsmodels 0.15.0 | BSD-3-Clause | requirements.txt |
| scikit-learn 1.9.1 | BSD-3-Clause | requirements.txt |
| joblib 1.6.0 | BSD-3-Clause | requirements.txt |
| requests 2.34.2 | Apache-2.0 | requirements.txt |
| yfinance 1.7.0 | Apache-2.0 (the Yahoo data it downloads is not covered by it, row 17) | requirements.txt |
| pandas-market-calendars 5.4.0 | MIT | requirements.txt |
| exchange-calendars 4.13.2 | Apache-2.0 | requirements.txt |
| pyarrow 25.0.1 | Apache-2.0 | requirements.txt |
| lxml 6.1.3 | BSD-3-Clause | requirements.txt |
| openpyxl 3.1.5 | MIT | requirements.txt |
| beautifulsoup4 4.15.0 | MIT | requirements.txt |
| PyMuPDF 1.28.2 | **GNU AGPL-3.0 or Artifex commercial licence.** We only import it to read PDFs and do not distribute it; if you redistribute software built on it, or run it as a network service, read the AGPL or buy the commercial licence. | requirements.txt |
| pytest 9.1.1 | MIT | requirements.txt |
| databento 0.87.0 | Apache-2.0 (the data it downloads is licensed separately, row 18) | requirements-optional.txt |
| cupy-cuda12x 14.2.0 | MIT | requirements-optional.txt |
| backtrader 1.9.78.123 | **GPLv3+.** Optional; none of its code is copied into this repository. | requirements-optional.txt |
| plotly 7.1.0 | MIT | requirements-optional.txt |

Licence of this repository's own code: not chosen yet (the owner adds a `LICENSE` file; until then the default
"all rights reserved" applies).
