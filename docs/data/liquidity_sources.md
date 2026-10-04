# Liquidity & market-structure sources (for the deployable-liquidity thesis section)

Owns: this file. Scope: every citation needed to (a) describe the multi-venue order-book sample pulled
under D14, and (b) support the thesis claim "how much liquidity this strategy can deploy." Every link
below was opened and its HTTP status recorded on **2026-10-03** (`curl`/`requests`, with a browser
user-agent unless noted; a few sites required a different user-agent — see the "fetch notes"). Does not
cover the NGCB/FAA/jets sources (see `docs/data/tfmsc_manual_download.md` and HANDOFF.md) or the Databento
spend ledger (`data/raw/databento/spend_log.csv`). This file cost **$0** of Databento budget: it is
research only; the one data pull it adds (§5.1) is FINRA's free public API.

## 0. Correction the thesis needs to make (found while verifying, not assumed)

**WYNN is NASDAQ-listed, not NYSE-listed.** The brief this job started from states "MGM, WYNN, BYD are
NYSE-listed; RRR is Nasdaq-listed." That is wrong for WYNN. Verified two independent ways, both primary
(SEC) sources:

1. SEC's own reference file, `https://www.sec.gov/files/company_tickers_exchange.json` (HTTP 200) —
   `[1174922,"WYNN RESORTS LTD","WYNN","Nasdaq"]`.
2. SEC EDGAR company submissions API, `https://data.sec.gov/submissions/CIK0001174922.json` (HTTP 200) —
   `"exchanges":["Nasdaq"]`, `"tickers":["WYNN"]`.

The same two SEC files confirm MGM and BYD on NYSE, and RRR on Nasdaq:

| Ticker | Company | Exchange | Source (both checked 2026-10-03, HTTP 200; US-government public-domain data) |
|---|---|---|---|
| MGM | MGM Resorts International | **NYSE** | `sec.gov/files/company_tickers_exchange.json`; `data.sec.gov/submissions/CIK0000789570.json` |
| WYNN | Wynn Resorts, Limited | **Nasdaq** (not NYSE) | `sec.gov/files/company_tickers_exchange.json`; `data.sec.gov/submissions/CIK0001174922.json` |
| BYD | Boyd Gaming Corp | **NYSE** | `sec.gov/files/company_tickers_exchange.json`; `data.sec.gov/submissions/CIK0000906553.json` |
| RRR | Red Rock Resorts, Inc. | **Nasdaq** | `sec.gov/files/company_tickers_exchange.json`; `data.sec.gov/submissions/CIK0001653653.json` |

**Why this matters for the thesis:** the strategy's "basket" leg (MGM+WYNN) and "hedge" leg (RRR+BYD) are
each split one NYSE name + one Nasdaq name, not "basket/hedge = NYSE vs. Nasdaq." The multi-venue point is
actually *stronger* than the original framing: a Nasdaq-only book would misstate depth for 2 of the 4 names
in each leg (MGM and BYD), not just the hedge leg. Recommend fixing this sentence in `notes/ANALYSIS_PLAN.md`
and `docs/DECISIONS.md` D13/D14 the next time either is touched (not changed here — out of scope for this
file; flagging it is this job's job).

## 1. Fetch-verification method (so the HTTP status column means what it looks like it means)

Plain `curl` status checks are not reliable for several of the sites used here, and each trap is worth
recording so nobody re-cites a dead link later:

- **databento.com is a single-page app that returns HTTP 200 for every path, including ones that don't
  exist.** `curl -o /dev/null -w "%{http_code}" https://databento.com/datasets/FAKE.NOTREAL` → `200`, same
  byte-for-byte generic shell (17,781 bytes, `<title>Databento</title>`) as a made-up dataset code. A **real**
  dataset page is server-rendered with a venue-specific `<title>` (confirmed via Astro `generator` meta tag),
  e.g. `XNYS.PILLAR` → `<title>NYSE Integrated | NYSE Historical Data API</title>`. Every dataset URL cited
  below was checked this way (fetch the raw HTML, grep `<title>`, confirm it's venue-specific and not the
  generic 17,781-byte shell), not just by status code. (`databento.com/datasets/XNYS.PILLAR` now 301-redirects
  to `databento.com/datasets/nyse-integrated`; both forms are real, server-rendered pages.)
- **nasdaqtrader.com returns HTTP 200 for dead links too**, serving a custom "Page Not Available" HTML page
  instead of a real 404. Several commonly-cited Closing Cross FAQ / NOII URLs (e.g.
  `.../productsservices/trading/crosses/openclose_faq.pdf`, `.../ClosingCrossfaq.pdf`,
  `Trader.aspx?id=NOII`, `.../crosses/noii_factsheet.pdf`) are dead this way — do not cite them even though
  a bare status check says 200. The working ones are listed in §4 and §7 below. **A third trap on the same
  host:** nasdaqtrader.com sits behind Incapsula, and after repeated scripted fetches in one session it
  starts answering even the *real* PDF URLs with HTTP 200 and a 200–950-byte HTML stub reading "Request
  unsuccessful. Incapsula incident ID: …" (observed 2026-10-03 after ~20 fetches: the Closing Cross FAQ
  PDF came back as 54,435 bytes of real PDF at first, then as this stub). Any automated link check of this
  file should therefore treat a tiny `text/html` body from nasdaqtrader.com as "rate-limited, retry later",
  not as "document gone"; the PDFs open normally in a browser.
- **sec.gov blocks a plain browser user-agent (403) but serves a declared, contact-identified user-agent
  fine (200)** — consistent with SEC's stated fair-access policy for automated requests. All sec.gov fetches
  below used `curl -A "research-agent casino-jets-thesis contact@example.org"` (a generic project contact,
  not a personal address — this file may end up in the thesis appendix, so no personal email is recorded here).
- **JSTOR (and the Crossref DOI that resolves to it) answers HTTP 200 with a 3 KB "Client Challenge" bot
  page, not the article**, so a 200 there proves only that the server is up. **APS (`link.aps.org`) answers
  403** to scripts. **SSRN and some OUP pages return a Cloudflare/Akamai bot-check (403 / 202)**. Where this
  happened, the bibliographic record was verified through Crossref's open API (`api.crossref.org/works/<DOI>`,
  HTTP 200) and a second, independently working mirror is cited alongside (e.g. arXiv, or AQR's own copy of the
  Frazzini–Israel–Moskowitz paper).
- **www.finra.org is behind Cloudflare (403 "Just a moment…" to scripts)**, but FINRA's data properties are
  not: `api.finra.org` (the Query API) and `developer.finra.org` (its documentation) answer 200, and the
  `otctransparency.finra.org` tool answers 200.
- **Terms of use, in brief** (the per-row notes give specifics): SEC, eCFR and Federal Register material is
  US-government public domain; Cboe asks that its market-share data be cited as "Cboe Global Markets";
  FINRA's developer documentation (developer.finra.org/docs, read 2026-10-03) says of its *Individual Accounts*
  (the account type through which a person provisions a Public Credential) that they "are intended for developers
  who want to begin exploring and testing the API Platform before committing to an integration effort, and for
  individual investors, researchers, etc. that need access to public data provided by FINRA via the API Platform.
  It is not intended for commercial purposes at this time" - the sentence describes that account type, it is not a
  licence term of the datasets themselves, and this project's FINRA pull used no credential at all (unauthenticated
  requests to the public dataset, see §5); Databento pages carry
  `conditionsOfAccess: "Access to this dataset can be obtained by signing up with Databento"`; NYSE, Nasdaq,
  Tethys and AQR documents are publisher-copyright and are quoted here under academic fair use with
  attribution; arXiv entries are author-deposited preprints.

## 2. Listing exchange — see §0 (table above). Also the primary source for "which venue's book is the
*listing* venue," relevant because the NYSE/Nasdaq listing exchange runs the opening and closing auctions
for its own listed names regardless of where the stock trades intraday.

## 3. Databento — dataset pages (one per venue used in the D14 book sample)

All fetched 2026-10-03 with a browser UA; "valid" means verified per the §1 method (venue-specific
server-rendered title, not the generic SPA shell).

| Databento code | Venue | URL | HTTP | Valid page? | Verified page `<title>` and notes |
|---|---|---|---|---|---|
| XNAS.ITCH | Nasdaq (TotalView-ITCH) | https://databento.com/datasets/XNAS.ITCH | 200 | Yes | "Nasdaq TotalView-ITCH \| Live and historical Nasdaq data API". Page text (verified 2026-10-03) also gives a venue-share figure usable in the thesis: "Nasdaq is the most active US equity exchange by volume and represented 13.03% of the average daily volume (ADV) as of January 2025," and states the feed carries "auction imbalance data, and the Net Order Imbalance Indicator (NOII) for the Nasdaq Opening and Closing Crosses" (see §4). |
| XNYS.PILLAR | NYSE (Integrated) | https://databento.com/datasets/XNYS.PILLAR (301 → https://databento.com/datasets/nyse-integrated) | 200 | Yes | "NYSE Integrated \| NYSE Historical Data API" — page text also states coverage "Starting May 1, 2018", the schema list (MBO/L3, MBP-10/L2, MBP-1/L1, BBO, trades, OHLCV, imbalance, statistics, status), and a venue-share figure: "As of January 2025, the NYSE represented approximately 6.31% of the average daily volume (ADV) across all exchange-listed US securities" (verified 2026-10-03). |
| ARCX.PILLAR | NYSE Arca | https://databento.com/datasets/ARCX.PILLAR | 200 | Yes | "NYSE Arca Integrated \| Real-time and historical ETF data feed" |
| XASE.PILLAR | NYSE American | https://databento.com/datasets/XASE.PILLAR | 200 | Yes | "NYSE American Integrated \| NYSE order imbalance data and more" |
| XCHI.PILLAR | NYSE Chicago | https://databento.com/datasets/XCHI.PILLAR | 200 | Yes | "NYSE Texas Integrated \| Real-time L3 data without license fees" — **note: NYSE Chicago was renamed "NYSE Texas"; ICE's press release announced this 2025-02-12 (`ir.theice.com/press/news-details/2025/The-New-York-Stock-Exchange-to-Launch-NYSE-Texas/default.aspx`, HTTP 200, verified text "NYSE Chicago will reincorporate in Texas and be renamed NYSE Texas") and the exchange began operating under the new name in 2025, not 2024 as an earlier draft of this doc said**; same Databento code, new venue name, cite as "NYSE Chicago / NYSE Texas" |
| XBOS.ITCH | Nasdaq BX | https://databento.com/datasets/XBOS.ITCH | 200 | Yes | "Nasdaq Texas TotalView-ITCH \| Nasdaq Texas L3 historical API" — **note: Nasdaq BX (Boston) was renamed "Nasdaq Texas"; unrelated to NYSE Texas above.** Primary source for the rename: SEC Release No. 34-104739, File No. SR-BX-2026-006, *Federal Register* 91 FR 4989 (published 2026-02-03), https://www.federalregister.gov/documents/2026/02/03/2026-02116/self-regulatory-organizations-nasdaq-bx-inc-notice-of-filing-and-immediate-effectiveness-of-proposed (HTTP 200; full text verified: the exchange "intends to convert from a corporation organized under the laws of the state of Delaware to a limited liability company … organized under the laws of the state of Texas. In conjunction with the conversion, the Exchange is changing its legal name to Nasdaq Texas, LLC"; filed under Section 19(b)(3)(A) so effective on filing; the filing gives no separate operative date, so none is asserted here). Nasdaq's own venue page: https://www.nasdaqtrader.com/Trader.aspx?id=Nasdaq_Texas (HTTP 200, real page titled "Nasdaq Texas", not the soft-404 shell). Same Databento code (XBOS), new venue name. |
| XPSX.ITCH | Nasdaq PSX | https://databento.com/datasets/XPSX.ITCH | 200 | Yes | "Nasdaq PSX TotalView-ITCH \| Nasdaq PSX historical API" |
| BATS.PITCH | Cboe BZX (formerly BATS) | https://databento.com/datasets/BATS.PITCH | 200 | Yes | "Cboe BZX Depth \| Historical API for Cboe equities, previously BATS Exchange" |
| BATY.PITCH | Cboe BYX | https://databento.com/datasets/BATY.PITCH | 200 | Yes | "Cboe BYX Depth \| Historical API for Cboe equities, previously BATS Exchange" |
| EDGA.PITCH | Cboe EDGA | https://databento.com/datasets/EDGA.PITCH | 200 | Yes | "Cboe EDGA Depth \| Cboe EDGA equities historical API" |
| EDGX.PITCH | Cboe EDGX | https://databento.com/datasets/EDGX.PITCH | 200 | Yes | "Cboe EDGX Depth \| Cboe EDGX equities historical API" |
| MEMX.MEMOIR | MEMX | https://databento.com/datasets/MEMX.MEMOIR | 200 | Yes | "MEMX MEMOIR Depth \| MEMX L3 historical API" |
| EPRL.DOM | MIAX Pearl Equities | https://databento.com/datasets/EPRL.DOM | 200 | Yes | "MIAX Pearl Depth \| MIAX Pearl Equities L3 historical API" |
| IEXG.TOPS | IEX | https://databento.com/datasets/IEXG.TOPS | 200 | Yes | "IEX TOPS \| Top of book market data API" — top-of-book only (mbp-1), matches D14/pricing note that IEX is mbp-1-only |
| XCIS.TRADESBBO | NYSE National (**added to the pull 2026-10-03**) | https://databento.com/datasets/XCIS.TRADESBBO | 200 (248,125-byte server-rendered page) | Yes | "NYSE National Trades and BBO \| Free to license NYSE real-time data". Databento's own API (`metadata.list_schemas`, `metadata.get_dataset_range`, called 2026-10-03) confirms the product is **trades + BBO only, no depth**: schemas `mbp-1, tbbo, trades, bbo-1s, bbo-1m, ohlcv-1s/1m/1h/1d, definition, imbalance, statistics, status` (no `mbp-10`), available from 2023-03-28. The first pull runs omitted it, so lit volume was understated and the off-exchange share overstated on 2023+ days (FINAL-THESIS-WAVE TODO 3); the top-up pulls its trades (venue share) and its top-of-book (`mbp-1`, so the NBBO is complete). |
| EQUS.MINI | Composite top-of-book, **derived** (a Databento blend of "several NMS exchanges and ATSs" — NOT the SIP/consolidated tape, see note below) | **no dedicated `/datasets/EQUS.MINI` page exists** — resolves to the generic 17,781-byte SPA shell, same as a made-up code | 200 (but soft-404, see §1) | **No — use the two URLs below instead** | — |

**EQUS.MINI replacement citations** (the product is real; it just doesn't have a standalone dataset page
under that URL pattern):
- https://databento.com/blog/databento-us-equities-mini-now-available — HTTP 200, verified title "Databento
  US Equities Mini now available \| Databento Blog". Describes it as a derived, aggregated top-of-book
  dataset "constructed from a proprietary blend of direct feeds sourced from several NMS exchanges and ATSs
  that have approved its use under derived data licensing terms," supporting MBP-1, TBBO, trades, BBO
  intervals, OHLCV, and definitions.
- https://databento.com/equities — HTTP 200, verified title "Equities Market Data - Real-time & historical
  equities API" (general product page listing EQUS.MINI/EQUS.SUMMARY alongside the per-venue feeds).

**EQUS.MINI is not a consolidated-volume denominator.** Because it is a *blend* of some exchanges and some
ATSs (its own description above), its trade volume is neither "all lit exchanges" nor "all of the consolidated
tape," so D14's "off-exchange share = consolidated − lit" must **not** use EQUS.MINI as the consolidated
total. Use instead: (i) FINRA's per-name weekly off-exchange volume divided by the consolidated daily volume
already in the project (`data/ohlcv_daily.csv`, yfinance) — done in §5.1 below; or (ii) Cboe's market-wide
TRF-vs-exchange split (§5; every row is a share of total consolidated volume) for the market-wide figure.

**Multi-venue scope statement — corrected citation.** An earlier draft of this doc attributed "covers 15
exchanges and 30 ATSs" to the generic catalog page `https://databento.com/datasets`. That URL is the
soft-404 SPA shell (§1) and does **not** contain that text (confirmed: `b"15 exchanges" not in` its raw
HTML). The sentence is real, but it lives on the individual, server-rendered dataset pages instead — e.g.
fetching https://databento.com/datasets/XNYS.PILLAR directly (not through the generic catalog) returns:
"This dataset is part of our Databento US Equities service, which covers 15 exchanges and 30 ATSs." Cite
the dataset page (XNYS.PILLAR, already in the table above), not the catalog URL, for this figure.

## 4. Databento — schema documentation (mbp-10, trades, imbalance)

These doc pages (unlike the `/datasets/` pages above) are a client-rendered app that does not serve a
page-specific `<title>` — the raw HTML is the same generic "Databento | Docs" shell (15,008 bytes) for every
page, so a status-code or title check can't distinguish real content here. All three URLs are reachable
(HTTP 200, checked 2026-10-03) and match Databento's own site navigation, but the exact defining text had to
be corroborated from pages that *do* render server-side (the per-venue dataset pages' structured data, and
Databento's blog, which uses the same Astro engine and gave distinct, verified titles):

| Schema | Docs URL (HTTP 200, content not independently extractable — see above) | Corroborating, independently-verified source |
|---|---|---|
| `mbp-10` | https://databento.com/docs/schemas-and-data-formats/mbp-10 | **Corrected citation**: an earlier draft quoted a phrase describing MBP-10 as something between limited-depth and order-by-order data, attributed to `databento.com/blog/market-data-schemas` — that exact wording is absent from that page (verified: "order count" and "sometimes called" do not appear there either) and has been dropped. The verifiable definition instead lives in every per-venue dataset page's own structured data (e.g. fetched directly from https://databento.com/datasets/XNYS.PILLAR, confirmed 2026-10-03): **"Every order book event across the top ten price levels, keyed by price, including every trade and change to aggregate market depth, with total size and order count at each level. Often called L2 data."** (alternate names given on the same page: "MBP-10", "Market depth", "L2 data"). |
| `trades` | https://databento.com/docs/schemas-and-data-formats/trades | Databento blog, "What are market data schemas?", https://databento.com/blog/market-data-schemas (HTTP 200, title verified 2026-10-03). Verbatim: **"Trades includes every individual trade event, providing a comprehensive record of executed trades."** — i.e. the per-print execution feed (one record per matched trade), distinct from the book-update schemas; it is the schema D14 aggregates into per-venue 1-minute bars and closing-auction prints. |
| `imbalance` — generic definition | https://databento.com/docs/schemas-and-data-formats/imbalance | Two server-rendered Databento sources agree on what the schema holds. (a) Every per-venue dataset page's structured data (verified on XNAS.ITCH, XNYS.PILLAR and XBOS.ITCH, 2026-10-03) lists a property named "Auction imbalance" with alternate names "Imbalance", "Order imbalance", "NOII" and the description: **"Auction imbalance data including paired quantity, total imbalance quantity, reference price, hypothetical auction clearing prices, auction collars, and auction status."** (b) The schemas blog above: "Imbalance provides auction imbalance data, including paired quantity, total quantity, and auction status." Paired quantity and imbalance quantity are the two inputs this project uses when it estimates how much of an auction an order could be; neither Databento source itself makes any capacity claim. |
| `imbalance` — **NYSE-group venues only** (XNYS, ARCX, XASE) | (same docs URL) | Databento blog, "Introducing real-time NYSE imbalance data", https://databento.com/blog/NYSE-imbalance-feeds (HTTP 200, title verified). **Scope limited to NYSE**: the post says it covers "these three NYSE-operated exchanges" (NYSE, NYSE Arca, NYSE American) and never mentions Nasdaq in its body (the word appears only in an unrelated "Related posts" footer link, verified 2026-10-03). For those three venues it documents the fields: reference price (`ref_price`), total imbalance quantity (`total_imbalance_qty`), paired quantity (`paired_qty`), and the indicative-clearing-price variants (`ind_match_price`, `cont_book_clr_price`, `auct_interest_clr_price`, `ssr_filling_price`). The NYSE Integrated dataset page (§3) says the same in prose: "Auction imbalances offer valuable insights into NYSE's opening and closing auctions by providing details like imbalance quantity, paired quantity, imbalance reference price, and book clearing price." Cite this row for the XNYS/ARCX side of D14's imbalance pull **only**. |
| `imbalance` — **Nasdaq (XNAS) side** | (same docs URL) | Primary source: Nasdaq, *Nasdaq TotalView-ITCH 5.0* specification (PDF, 36 pages; PDF metadata created 2024-02-28; revision log on the last pages dated to 2023-04-28), https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf (HTTP 200, confirmed real PDF, not the soft-404 shell; text extracted 2026-10-03). §1.6 "Net Order Imbalance Indicator (NOII) Message" defines the fields: Paired Shares ("The total number of shares that are eligible to be matched at the Current Reference Price"), Imbalance Shares ("The number of shares not paired at the Current Reference Price"), Imbalance Direction (B/S), Far Price, Near Price, Current Reference Price. Dissemination schedule stated in the same PDF: NOII begins "at 9:25 a.m. for the Opening Cross and 3:50 p.m. for the Closing Cross"; "Between 9:25 and 9:28 a.m. and 3:50 and 3:55 p.m., Nasdaq disseminates the NOII information every 10 seconds"; "Between 9:28 and 9:30 a.m. and 3:55 and 4:00 p.m., Nasdaq disseminates the NOII information every second." Corroboration that Databento's XNAS.ITCH dataset carries this: its dataset page (§3) states the feed includes "auction imbalance data, and the Net Order Imbalance Indicator (NOII) for the Nasdaq Opening and Closing Crosses and Nasdaq IPO/Halt Cross" and lists "Imbalance" among supported schemas. The Nasdaq Closing Cross FAQ (§7) repeats the 3:50 p.m. start and 10-second/1-second cadence in plain language. Cite this row for the XNAS side of D14's imbalance pull. |

## 5. Venue market share / off-exchange volume (the core "how much liquidity exists" evidence)

| Source | URL | HTTP | Accessed | What it supports |
|---|---|---|---|---|
| Cboe Global Markets, "US Equities Market Volume Summary" (live page; cite as "Cboe Global Markets" — the page asks: "If using this data in a published report, please cite Cboe Global Markets as the source") | https://www.cboe.com/us/equities/market_share/ | 200 | 2026-10-03 (a Saturday); the page is stamped **"Data as of 23:59 02/10/2026"**, i.e. the snapshot is the **2026-10-02 session**, the last session before access — cite the data date, not the access date | **Snapshot for the 2026-10-02 session, labels as the page prints them**; every percentage below is a share of **total consolidated volume** (**corrected**: an earlier draft said "of matched volume", but the exchange rows and the TRF row are shares of the same total - 49.38% + 50.62% = 100% - while "Matched Total" is the exchanges' own sum, not the denominator): "NYSE (P,N,A,C,M)" 19.12% (19.44% 5-day avg); "NASDAQ (B,X,Q)" 13.92% (13.89%); "Cboe (Z,Y,K,J)" 9.13% (8.84%); "Investors Exchange (V)" 4.67% (4.55%); "Members Exchange (U)" 1.63% (1.66%); "MIAX Pearl (H)" 0.66% (0.62%); "Texas Stock Exchange (F)" 0.19% (0.18%); "24X National Exchange (G)" 0.05% (0.05%); "LTSE (L)" 0.00% (0.01%); "Matched Total" 49.38% (49.24%); **"FINRA &TRF Volume — TRFs (DQ,DN,DB)", i.e. off-exchange, = 50.62% of total consolidated volume for that session (50.76% 5-day)**. (The letters in parentheses are exchange participant IDs, not "tapes"; the tapes are A/B/C, which this page breaks out as separate columns.) This is a real-time number that moves daily — cite as a methodology example / point-in-time snapshot, not a fixed historical constant, and note the page offers a CSV download and 30-day history for a less noisy multi-day average. |
| Cboe Global Markets, "U.S. Equities Market Statistics" hub | https://www.cboe.com/us/equities/market_statistics/ (301 → https://www.cboe.com/markets/us/equities/market-statistics) | 200 | 2026-10-03 | Verified title "Cboe U.S. Equities Market Statistics \| Cboe"; the durable historical/downloadable version of the above (daily and monthly volume and market share by venue, further back than the live snapshot) — use this one, not the live page, for any multi-month venue-share average quoted in the thesis. |
| SEC Chair Gary Gensler, remarks at SIFMA Annual Meeting | https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124 | 200 (needs declared UA, see §1) | 2026-10-03; speech dated 2024-10-21 | Primary-source (on-the-record SEC statement) quote: *"As of 2023, approximately 45 percent of share volume was executed in the dark markets, up from 25 percent in 2009."* Supports "off-exchange execution is a large and structurally rising share of consolidated volume," independent of and consistent with the Cboe snapshot above (45% in 2023 → ~50% in the 2026-10-02 snapshot is a plausible continued trend, not a contradiction). |
| FINRA, "OTC Transparency Data" tool | https://otctransparency.finra.org/otctransparency/ | 200 | 2026-10-03 | Verified title "OTC Transparency Data." This is FINRA's public tool for off-exchange volume **by individual firm and by security**: weekly ATS volume and weekly non-ATS/OTC volume by firm. The page itself is a JS app (content not scrapable via plain `curl`); the same data is served machine-readably by the FINRA Query API (next rows), which is what §5.1 uses. |
| FINRA Query API — "OTC Transparency Weekly Summary" dataset (group `otcMarket`, name `weeklySummary`); public credential type, no API key needed for GET/POST | data: https://api.finra.org/data/group/otcMarket/name/weeklySummary ; field definitions: https://api.finra.org/metadata/group/otcMarket/name/weeklySummary ; catalog entry: https://developer.finra.org/catalog ; docs: https://developer.finra.org/docs | 200, 200, 200, 200 | 2026-10-03 | Catalog description (verbatim): "Weekly Summary — Weekly aggregate trade data for OTC (ATS and non-ATS) trading data for each ATS/firm with trade reporting obligations under FINRA rules." Metadata endpoint defines the report types used in §5.1: `ATS_W_SMBL` = "ATS Weekly Symbol" (all ATSs combined, per symbol) and `OTC_W_SMBL` = "OTC Weekly Symbol" (all non-ATS OTC firms combined, per symbol); tiers: "T1 - Securities included in the S&P 500, Russell 1000 and selected exchange-traded products; T2 - All other NMS stocks"; publication lag: "NMS Tier 1 (two week delay), NMS Tier 2 (four week delay)". Terms wording (developer.finra.org/docs, read 2026-10-03; **corrected**: an earlier draft attributed this sentence to "public access" or to the datasets, but the page's subject is the *Individual Accounts* account type, the one that can hold a Public Credential): "Individual Accounts are intended for developers who want to begin exploring and testing the API Platform before committing to an integration effort, and for individual investors, researchers, etc. that need access to public data provided by FINRA via the API Platform. It is not intended for commercial purposes at this time." This project used no credential (unauthenticated requests to the public dataset, `src/step3b_finra_otc_volume.py`) and uses the numbers for research only. Symbol-level weekly totals are available via the API from the week of 2021-12-06 onward (verified: MGM `ATS_W_SMBL` returns weeks 2021-12-06 … 2026-09-07). |
| FINRA, OTC Transparency Data Website User Guide (filename says v6; the `2019-11` path implies late-2019 — neither verified, see status) | https://www.finra.org/sites/default/files/2019-11/OTC-transparency-website-user-guide-v6.pdf | **403** (Cloudflare "Just a moment…" interstitial to every scripted fetch, with or without browser UA; ordinary in a browser) | 2026-10-03 | Cited only as a pointer to the data definitions behind the tool above; **not content-verified** here. The FINRA metadata endpoint (row above, HTTP 200) now supplies the same definitions machine-readably, so nothing in this file depends on the PDF. |

### 5.1 Name-level volume — what the market-wide shares multiply (project measurement, reproducible)

Market-wide shares only become a dollar figure once multiplied by each name's own volume. The table below
is computed by `python -m src.step3b_finra_otc_volume` (simple, commented; **zero Databento spend**, no API
key) from three sources: (1) FINRA Query API weekly symbol totals, `ATS_W_SMBL` + `OTC_W_SMBL` (row above),
saved to `data/liquidity/finra_otc_weekly.csv` (994 symbol-weeks, 2021-12-06 … 2026-09-07; 157 weeks per
name in 2022–2024); (2) consolidated daily volume from `data/ohlcv_daily.csv` (yfinance, i.e. Yahoo
Finance's redistribution of consolidated-tape volume, the project's existing price file documented in
`docs/THESIS.md`; a third-party source, so the off-exchange shares below are a cross-check against FINRA,
not a FINRA figure); (3) the Nasdaq-only share from `data/databento_coverage.csv` (project measurement:
XNAS.ITCH RTH 1-minute volume ÷ yfinance daily volume, median by year; 2022–2024 median shown). Window
2022-01-01 … 2024-12-31 (inside the D20 dev boundary); "post-2024" = weeks from 2025-01-06 to 2026-09-07,
liquidity description only, no strategy returns. Summary rows in `data/liquidity/name_volume_summary.csv`.
Data-handling note (found while verifying, documented in the script): for 17 weeks in Jun–Nov 2023 FINRA's
API returns the same symbol-week under two partition keys (`tierIdentifier` "T1" and "NMS") with identical
values; the script de-duplicates them (a naive sum doubles those weeks).

| Name | Median daily volume 2022-24 (shares / $) | 10th-pct daily $ volume | XNAS-only share of volume | Off-exchange share (FINRA ATS + non-ATS ÷ consolidated), median of weeks | $500k order = % of median $ADV | $1M | $20M |
|---|---|---|---|---|---|---|---|
| MGM (NYSE) | 4.22M sh / $168M | $112M | 13% | 32% (157 wks; post-2024: 39%, 88 wks) | 0.3% | 0.6% | 12% |
| WYNN (Nasdaq) | 2.18M sh / $189M | $115M | 26% | 39% (157 wks; post-2024: 42%, 88 wks) | 0.3% | 0.5% | 11% |
| RRR (Nasdaq) | 0.44M sh / $20M | $12M | 28% | 35% (157 wks; post-2024: 40%, 86 wks) | 2.5% | 5.0% | 99% |
| BYD (NYSE) | 0.85M sh / $51M | $35M | 14% | 34% (157 wks; post-2024: 39%, 88 wks) | 1.0% | 1.9% | 39% |

Reading it: (a) the four names' off-exchange shares (medians 32–39%; interquartile ranges 29–43%; of which
ATS/dark-pool volume is 14–22%) sit *below* the market-wide ~45–51% (Gensler / Cboe rows above) — exactly why
a name-level number is needed and why the market-wide figure must not be applied to these names directly;
(b) lit exchange books, which D14 samples, therefore carry ~61–68% of each name's volume, and Nasdaq's book
alone only 13–28% — the D13
single-venue (XNAS) sample represents between one-eighth and one-quarter of traded volume; (c) at the
strategy's base size (~$500k per name at weight 1, ~$1M at weight 2) an order is 0.3% (MGM, WYNN), 1.0%
(BYD) or 2.5% (RRR) of the name's median daily dollar volume, the regime D13 treats as half-spread-dominated;
(d) the $20M top of the capacity curve is 11–12% of median $ADV for MGM/WYNN but 39% for BYD and ~99% for RRR,
so **the hedge leg (RRR first, then BYD), not the basket leg, is what caps deployable size**, and any
$20M-per-name figure for RRR must be stated as "worked over the session / through the auction", never "at
the 09:30 fill minute". The D14 book and auction-print pull measures the intraday and auction depth
directly; this table is the volume denominator it needs.

## 6. Regulation NMS / Rule 611 (why a single-venue book cannot be read as "the" market)

| Source | URL | HTTP | What it is |
|---|---|---|---|
| SEC, Final Rule: Regulation NMS (adopting release) | https://www.sec.gov/files/rules/final/34-51808.pdf | 200 (declared UA; 403 with a plain browser UA, see §1) | **Primary legal source.** Release No. 34-51808, File No. S7-10-04 (2005). PDF metadata confirmed: Title "Final Rule: Regulation NMS", Author "U.S. Securities and Exchange Commission". Contains Rule 611, the Order Protection Rule — trading centers must prevent trade-throughs of protected (automated, displayed) quotations at *other* trading centers. This is the regulatory reason a strategy that only looks at one venue's book misstates both available liquidity and the price a marketable order would actually get, since the NBBO is constructed across all of NYSE/Nasdaq/Arca/Cboe/IEX/etc. |
| 17 CFR § 242.611, current codified text (eCFR) | https://www.ecfr.gov/current/title-17/part-242/section-242.611 | 200 | Current, plain-English-ish codified rule text (as subsequently amended), useful to cite alongside the original adopting release for "this is still the rule today." |
| SEC Market Structure Advisory Committee (EMSAC), memo on Rule 611 | https://www.sec.gov/spotlight/emsac/memo-rule-611-regulation-nms.pdf | 200 (declared UA) | SEC staff's own plain-language summary of Rule 611's exceptions (incl. intermarket sweep orders), useful as an accessible secondary explainer next to the primary adopting release. |

## 7. Opening/closing auction mechanics and share of daily volume (relevant to the 09:30 entry / 16:00 exit design)

| Source | URL | HTTP | What it supports |
|---|---|---|---|
| NYSE, "Closing Auction" hub | https://www.nyse.com/auctions | 200, **redirects to** `https://www.nyse.com/trade/auctions` (title "Auctions") | General landing page for NYSE's auction products/mechanics; cite the final `trade/auctions` URL if a thesis tool flags redirects. (Note: `nyse.com/markets/nyse/trading-info/closing-auction` and `nyse.com/market-data/closing-auction` are **real 404s**, not soft-404s — don't cite those paths.) |
| NYSE, "Auctions" (nyse.com/trade/auctions, accessed 2026-10-03). The older URL for "NYSE Closing Auction: An Insider's Guide" below now 301-redirects to this generic Auctions page, so cite the title "Auctions" and the `trade/auctions` URL, not the Insider's Guide title | https://www.nyse.com/article/nyse-closing-auction-insiders-guide (200 after redirect to `nyse.com/trade/auctions`) | 200 | **Closing-auction timeline, verbatim from the live page (NYSE-listed names MGM, BYD):** "3:50 p.m. Cutoff time for Market on Close/Limit on Close (MOC/LOC) order entry: Imbalance publication begins and disseminated every 1 second until auction is complete … MOC/LOC orders that are offsetting the significant imbalance are allowed after this time … Requests to cancel MOC/LOC and Closing Offset orders will be rejected" → "3:59:50 p.m. D orders may no longer be entered or modified" → "4:00 p.m. Closing auction process begins". So: **3:50 p.m. is the MOC/LOC entry cutoff, the start of the no-cancel rule for MOC/LOC and Closing Offset orders, and the start of imbalance publication (every 1 second); 3:59:50 p.m. is only the entry/modify cutoff for floor-broker D orders; 4:00 p.m. is the auction.** For this strategy that means an MOC exit must be entered before 3:50 p.m. and is irrevocable from then on. **The 30/50/70% figures on the same page are NYSE's "significant imbalance" test**, which only decides whether *other* participants may submit offsetting MOC/LOC/Closing Offset orders after the 3:50 p.m. cutoff: the 3:50:00 p.m. Closing Imbalance must be >= 30% of the 20-day Average Closing Size for NYSE-listed securities in the S&P 500, >= 50% for S&P 400 and S&P 600 names, or >= 70% for all other securities, **and** its notional value must be >= $200,000. That is a trigger condition on the market-wide imbalance, not a cap on one participant's order size — it must not be used to size this strategy's own MOC/LOC orders. Separately, NYSE's *opening* auction publishes its own imbalance starting at 8:00 a.m., after Pillar gateways open at 6:30 a.m. for order entry — those times belong to the opening auction, not the closing-auction timeline (an earlier draft of this row conflated the two). |
| NYSE Data Insights, "NYSE Closing Auction: price discovery opportunities reach new highs" (Stefanos Bazinas, 2024-08-29) | https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs | 200 | Verified quote: *"the NYSE Closing Auction has increased by +1.39% to 10.52% as a share of total NYSE-listed trading volume"* (Q2 2024). Direct, NYSE-published stat for "closing auction as % of daily volume," for NYSE-listed names (MGM, BYD) specifically. |
| Nasdaq, "Nasdaq Closing Cross Frequently Asked Questions" (n.d.; PDF metadata: created 2025-05-23 in Adobe InDesign; 2 pages, 54 KB; the "1.7" in the file header is the PDF format version, not a document version) | https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf | 200, confirmed real PDF (54,435 bytes, `%PDF-1.7`; not the soft-404 shell — see §1). Later in the same session the host rate-limited scripted fetches and served an Incapsula stub instead (§1) — a block, not a dead link | Nasdaq's own closing-cross mechanics document. **Confirmed by direct PDF-text extraction** (`pymupdf`, not just search-index cache) to state "Almost 10% of Nasdaq's average daily volume occurs in the closing auction," giving the Nasdaq-side (WYNN, RRR) analogue to the NYSE stat above. **Nasdaq closing timeline, from the same PDF (verbatim apart from removed bullet glyphs and one line-break hyphen):** "Prior to 3:50 p.m. ET Nasdaq begins accepting Market-On-Close (MOC), Limit-On-Close (LOC), and Imbalance-Only (IO) orders." / "3:50 p.m. ET Early dissemination of closing information begins. Nasdaq continues accepting MOC, LOC and IO orders, but they may not be canceled or modified." / "3:55 p.m. ET Dissemination of closing information begins. Nasdaq stops accepting MOC orders. LOC orders may be entered until 3:58 p.m. ET, but may not be canceled or modified after posting on the order book. IO orders may be entered until 4:00 p.m. ET" / "3:58 p.m. ET Nasdaq stops accepting entry of LOC orders." / "4:00 p.m. ET Closing process begins." It also states "Nasdaq begins disseminating the Net Order Imbalance Indicator (NOII) at 3:50 p.m. ET" with 10-second updates until 3:55 p.m. (then every second), matching the TotalView-ITCH specification in §4. For this strategy: on both listing venues an on-close exit is irrevocable from 3:50 p.m.; the MOC entry cutoff is 3:50 p.m. on NYSE and 3:55 p.m. on Nasdaq. |
| Tethys Technology, "Auction Volume Report: Americas" (Dec 2024) | https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf | 200, confirmed real PDF (27 pages, 4.3MB) | Industry (not regulatory) market-structure research report. **Corrected citation**: an earlier draft credited this PDF with a notional-dollar figure and an index-rebalance-day percentage; direct extraction of the PDF's text (`pymupdf`) found neither figure anywhere in the document and they have been dropped. What the PDF actually reports, Table 1, six-month daily-median / notional-weighted closing-auction share of total volume: **NYSE (US) 12.48% / 14.18%** and **NSDQ (US) 10.08% / 9.31%** — independent, industry-vendor corroboration of the NYSE/Nasdaq auction-share rows above. Cite as an industry vendor source, not a regulator. |

## 8. Academic cost / market-impact literature

Full bibliographic entries, each checked 2026-10-03.

| # | Full citation | Link(s) checked | HTTP | What it supports in this thesis |
|---|---|---|---|---|
| 1 | Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." *Econometrica*, 53(6), 1315–1335. DOI: 10.2307/1913210. | https://www.jstor.org/stable/1913210 ; https://doi.org/10.2307/1913210 ; bibliographic record verified via https://api.crossref.org/works/10.2307/1913210 | 200, 200 — but both JSTOR responses are a 3 KB "Client Challenge" bot page, not the article (see §1); Crossref 200 (confirms volume 53, issue 6, first page 1315) | Foundational model of linear price impact: a single informed trader trades against noise traders, and risk-neutral market makers set prices as a linear function of net order flow, so liquidity is supplied by the market makers (and noise traders) and consumed by the informed trader. Kyle's λ (price change per unit of order flow) is the theoretical basis for treating impact as a function of order size relative to liquidity, which motivates measuring book depth before sizing trades. |
| 2 | Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). "Direct Estimation of Equity Market Impact." *Risk*, 18(7), 58–62 (also widely circulated as a working paper). | https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf | 200, confirmed real PDF of 26 total pages (257KB; page count verified with `pymupdf` — an earlier draft of this doc wrongly described it as a short, six page, Risk-magazine excerpt) | **Corrected citation — does NOT support a square-root model.** The paper's own abstract (confirmed by direct extraction) says: "We reject the common square-root model for temporary impact as function of trade rate, in favor of a 3/5 power law," and p. 20 of the PDF (verbatim): "At the 95% confidence level, the square-root model β = 1/2 is rejected. We will therefore fix on the temporary cost exponent β = 3/5." It is a large-sample (Citigroup institutional order flow) empirical study finding temporary impact scales as roughly (Q/ADV)^0.6 — close to, but not, square-root. Cite it for "impact is a concave, sub-linear, roughly-3/5-power function of size," not as the source of this project's square-root impact model; **Tóth et al. (2011) and Bouchaud et al. (2018) below (rows 3 and 5) are the correct citations for the square-root form actually used in D13.** |
| 3 | Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., & Bouchaud, J.-P. (2011). "Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X*, 1, 021006. DOI: 10.1103/PhysRevX.1.021006. | https://arxiv.org/abs/1105.1694 ; https://doi.org/10.1103/PhysRevX.1.021006 | 200 (arXiv); 403 (the DOI resolves to link.aps.org, which bot-checks scripts — ordinary in a browser; record verified via Crossref, HTTP 200, full author list matches) | Confirmed title/authors/abstract match on arXiv. The abstract itself says the paper is "explaining the 'square-root' impact law" and that "the average supply/demand profile is V-shaped and vanishes around the current price" — i.e. *why* the square-root law holds even though visible book depth is thin relative to metaorder size. Directly supports the note in `notes/ANALYSIS_PLAN.md` that instantaneous book depth understates capacity for large ($5M+) orders, which must be worked over time. |
| 4 | Frazzini, A., Israel, R., & Moskowitz, T. J. (2018). "Trading Costs." AQR Capital Management working paper / SSRN Working Paper No. 3229719. | https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs (primary mirror used — SSRN itself returns a Cloudflare bot-check to automated fetches, see §1) | 200 | **Corrected citation** — an earlier draft stitched two separate abstract sentences into one quotation and dropped words doing it; replaced below with the two real sentences, each verified verbatim against the live page. Page title confirmed as Trading Costs. Real abstract text: "Using $1.7 trillion of live trade execution data from a large institutional money manager across 21 developed equity markets over a 19-year period, we measure the real-world trading costs and price impact function of a large trader." and, separately, "We find actual trading costs to be an order of magnitude smaller than previous studies suggest, and describe the trading process leading to these costs." What the paper itself claims: realized institutional costs are far below earlier academic estimates. *Our inference from that* (not a statement in the abstract, which never mentions the square-root model): the constant in this project's square-root cost model should be read as an upper bound on realistic costs at this strategy's size, not a worst case. |
| 5 | Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018). *Trades, Quotes and Prices: Financial Markets Under the Microscope.* Cambridge University Press. DOI: 10.1017/9781316659335. ISBN 978-1-107-15605-0. | https://doi.org/10.1017/9781316659335 | 200 | Standard textbook reference for order-book dynamics, the V-shaped liquidity profile, and metaorder impact — general microstructure citation backing the impact-model discussion. |
| 6 | Hasbrouck, J. (2007). *Empirical Market Microstructure: The Institutions, Economics, and Econometrics of Securities Trading.* Oxford University Press. ISBN 978-0-19-530164-9. | https://global.oup.com/academic/product/empirical-market-microstructure-9780195301649 | 202 (bot-check intermediate response, not a dead link — see §1); independently confirmed to exist via Google Books ISBN lookup (200) | Standard graduate reference for market-microstructure econometrics generally (price discovery, the Kyle/Glosten-Milgrom tradition, trade-and-quote data analysis) — general-citation support for the thesis's microstructure framing. |

## 9. One-paragraph summary for the thesis liquidity section (claims → sources)

The strategy trades MGM and BYD (NYSE-listed) and WYNN and RRR (**both Nasdaq-listed — corrected, §0**) —
so a Nasdaq-only order book materially misstates available depth for half the names in *each* leg, not just
one leg. US equity trading is fragmented across Databento's own count of 15 exchanges plus 30 ATSs (confirmed
on its individual dataset pages, e.g. XNYS.PILLAR, §3 — not on the generic, soft-404 catalog page) and
off-exchange wholesalers; Rule 611 of Regulation NMS (§6) is the reason a marketable order's execution price
is governed by the best quote across *all* of them, not just the listing exchange's own book. Market-wide,
roughly half of consolidated US equity share volume prints off-exchange rather than on any lit exchange (SEC
Chair Gensler, Oct 2024, §5; Cboe's venue-share page for the 2026-10-02 session, §5); for these four names
specifically the off-exchange share is lower, 32–39% of each name's volume in 2022–2024 (FINRA weekly
symbol totals ÷ consolidated volume, §5.1), so lit exchange books hold roughly 61–68% of their volume and
Nasdaq's own book only 13–28% (§5.1) — depth visible in one exchange's order book is therefore a lower bound
on, not the full picture of, the liquidity this strategy could access, and EQUS.MINI is not the consolidated
total to measure that against (§3). In dollar terms, the names trade a median of about $168M (MGM), $189M
(WYNN), $51M (BYD) and $20M (RRR) a day (2022–2024, §5.1): the strategy's ~$500k-per-name base order is
0.3–2.5% of a day's volume, while the $20M top of the capacity curve is ~11–12% of MGM/WYNN's day but 39% of
BYD's and ~99% of RRR's — the hedge leg, not the basket, is the binding constraint on deployable size. At the
other end of the trading day, the closing auction the strategy's 16:00 exit relies on handles a meaningful
share of a typical day's volume on both NYSE (§7: 10.52% of NYSE-listed volume, NYSE's own Q2 2024 stat; a
six-month median of 12.48% per the independent Tethys Technology industry report) and Nasdaq (§7: "almost
10%" per Nasdaq's own FAQ; a six-month median of 10.08% per the same Tethys report) — a meaningful,
separately-sized pool of contra-side (opposite-side) liquidity at the exact exit time this strategy uses —
exactly what an exit order needs, since it must trade against, not alongside, the rest of the imbalance;
indicatively (market-wide auction share × name ADV, not a measured per-name auction volume — the D14
auction-print pull measures that), that is on the order of $18M a day for MGM and $2M for RRR, and an on-close
exit is irrevocable from 3:50 p.m. on both listing venues (§7). Finally, the square-root-like impact model used
in this project's cost model (D13) should be attributed to Tóth et al. (2011) and Bouchaud et al. (2018) (§8) —
**not** to Almgren, Thum, Hauptmann & Li (2005), whose own data instead rejects a square-root exponent in favor
of a 3/5 power law (§8); Frazzini, Israel & Moskowitz (2018) separately finds that realized institutional
trading costs tend to run below naive estimates from any of these models.

## 10. Known gaps / follow-ups

- The `mbp-10`/`trades`/`imbalance` **docs** pages themselves (§4, the `/docs/schemas-and-data-formats/...`
  URLs) are still a client-rendered app with no server-side per-page title or body text to scrape — the
  defining quotes in §4 are corroborated from elsewhere (per-venue dataset pages' structured data, the
  Databento blog, and for Nasdaq NOII the exchange's own TotalView-ITCH specification) instead of the docs
  pages directly; if the thesis needs an exact sentence from the docs pages themselves, open them in a
  browser and quote by hand.
- Resolved (previously flagged as unverified): the Nasdaq Closing Cross FAQ's "Almost 10%" figure and the
  Tethys Technology report's NYSE (US) 12.48% / NSDQ (US) 10.08% six-month-median figures (§7) have been
  directly extracted from the PDFs with `pymupdf` and confirmed present verbatim.
- Resolved (round 3): name-specific off-exchange share for MGM/WYNN/RRR/BYD no longer needs a manual session
  on FINRA's JS tool — §5.1 pulls the same weekly symbol totals from FINRA's public Query API and the script
  is re-runnable. Remaining caveat: the consolidated denominator is yfinance volume (third-party), so §5.1's
  shares are "FINRA numerator over a third-party consolidated total"; a SIP-sourced consolidated daily volume
  would make them fully primary.
- FINRA's PDF user guide (§5) answers 403 (Cloudflare) to every scripted fetch; it is cited but not
  content-verified, and nothing in this file depends on it (the API metadata endpoint supplies the same
  definitions, HTTP 200).
- The §7 "Insider's Guide" URL serves the generic NYSE "Auctions" page; the citation now names that page
  and the final URL. The two Nasdaq rename sources (§3 XBOS.ITCH) establish the legal name change but no
  separate operative date, so none is asserted.
- `tests/test_liquidity_sources.py::test_nasdaq_closing_cross_almost_10pct` re-downloads the Nasdaq FAQ
  PDF on every run; once nasdaqtrader.com's Incapsula layer starts serving its rate-limit stub (§1) the test
  fails with empty PDF text even though the document and the quote are unchanged (it passed on the first run
  of 2026-10-03 and failed on later runs the same hour). Treat that failure as "retry later" unless the
  browser also fails; the tester may want to skip on an `Incapsula` body the way it already skips offline.
- D14 pull log (`data/liquidity/_run_log.txt`, first run) contains 12 Databento warnings that "WYNN, RRR"
  did not resolve on XNYS.PILLAR for sampled days — i.e. the NYSE book may be empty for the two Nasdaq-listed
  names. The second run's log (`_pull_run2.log`) instead shows Databento "reduced quality … (degraded)"
  warnings for 2023-11-21 and 2023-12-01. Neither is a citation problem, but the data job should (a) confirm
  whether XNYS.PILLAR carries Tape C symbols for the sampled dates before the thesis claims an NYSE book
  exists for WYNN/RRR, and (b) flag the degraded days in the sample plan.
- §0's WYNN-exchange correction should be propagated into `notes/ANALYSIS_PLAN.md` and
  `docs/DECISIONS.md` (D13/D14 phrasing) by whoever next touches those files — not done here to avoid
  colliding with the parallel jobs currently writing to them.
- **Corrections made in the first pass** (see inline "Corrected citation" notes in §3, §4, §7, §8, and the NYSE
  Texas rename-year fix in §3's XCHI.PILLAR row): the Databento "15 exchanges / 30 ATSs" quote was re-pointed
  from the generic catalog shell to a real dataset page; the MBP-10 defining quote was re-pointed from the
  schema blog (where it does not appear) to dataset-page structured data; the Tethys Technology row's
  unsupported dollar-notional and rebalance-day figures were replaced with the report's actual Table 1
  numbers; the Almgren et al. (2005) row and the §9 summary no longer credit that paper with the square-root
  impact model it explicitly rejects (credit moved to Tóth et al. 2011 and Bouchaud et al. 2018); NYSE
  Chicago's rename to NYSE Texas is now dated 2025, not 2024; and the personal email previously embedded in
  the §1 fetch-method note has been replaced with a generic project contact.
- **Corrections made in the round-2 pass** (skeptical re-tester, 2026-10-03): the §7 NYSE row wrongly
  described the 30%/70% figures as MOC/LOC order-size thresholds useful for sizing this strategy's own
  orders, and wrongly folded the 8:00 a.m. opening-auction imbalance / 6:30 a.m. Pillar-gateway-open time into
  the *closing*-auction timeline; both were rewritten against the live page, the missing 50% (S&P 400/600)
  tier and the $200,000 notional floor added. The §8 Frazzini, Israel & Moskowitz (2018) row quoted a
  sentence that does not appear verbatim on the AQR page; replaced with the two real sentences. §9's
  "same-side" pool was corrected to "contra-side (opposite-side)."
- **Corrections made in the round-3 pass** (2026-10-03, this revision): (1) §7 NYSE timeline — 3:59:50 p.m.
  had been called a general order freeze; per the live page it is only the floor-broker D-order cutoff, while
  MOC/LOC entry closes and MOC/LOC/Closing-Offset cancels are already rejected from 3:50 p.m. (2) §4 — the
  NYSE-only Databento imbalance blog had been cited for both NYSE and Nasdaq; the row is now NYSE-group only,
  a Nasdaq NOII row (TotalView-ITCH 5.0 spec + Databento XNAS.ITCH page + Nasdaq FAQ) was added, and the
  unsupported "exactly what's needed to size auction capacity" wording was removed. (3) §5 Cboe row — snapshot
  dated to the 2026-10-02 session, participant IDs no longer called "tapes", cited as "Cboe Global Markets"
  as the page requests; stats-hub redirect recorded. (4) §7 "Insider's Guide" retitled to the "Auctions" page
  the URL serves; Nasdaq FAQ dated n.d. (PDF created 2025-05-23) and no longer given a spurious document
  version (the "1.7" is the PDF format version); Nasdaq's own closing timeline added. (5) §3 EQUS.MINI no longer labelled as consolidated, with an explicit note that it
  cannot be the off-exchange-share denominator; Nasdaq BX → Nasdaq Texas rename given a Federal Register
  source; XNAS/XNYS venue-share sentences from the dataset pages recorded. (6) §8 — Kyle statuses annotated as
  bot-challenge pages and the liquidity-provision wording fixed (market makers/noise traders supply, the
  insider consumes); Almgren page reference corrected to p. 20 with the verbatim sentence; Tóth DOI status
  recorded as 403; Frazzini "upper bound" sentence labelled as our inference. (7) §4 trades row cites the
  schemas blog URL explicitly with its verbatim sentence. (8) §0's unsourced "cross-checked against
  third-party listing pages" line removed; the two SEC sources stand alone. (9) New §5.1 with per-name volume,
  off-exchange share and order-size-as-%-of-ADV, computed by `src/step3b_finra_otc_volume.py` from FINRA's
  public API (zero Databento spend).
- **Corrections made in the final-wave pass** (2026-10-03, `liquidity_finish` job): (1) the FINRA "individual
  investors, researchers, etc. ... not intended for commercial purposes at this time" sentence was attributed to
  FINRA's public datasets / "public access"; the FINRA developer page (https://developer.finra.org/docs, re-read
  2026-10-03) says it about **Individual Accounts**, the account type that can hold a Public Credential - fixed in
  §1 (terms of use) and in the §5 FINRA Query API row, together with the fact that this project used no
  credential. (2) §5 Cboe row: the venue percentages are shares of **total consolidated volume** (49.38% exchanges
  + 50.62% TRFs = 100%), not "of matched volume"; "Matched Total" is the exchanges' own sum. (3) §3: NYSE National
  (`XCIS.TRADESBBO`) added - a real, server-rendered Databento page (title "NYSE National Trades and BBO"), trades +
  top-of-book only; its trades and top-of-book were pulled for the sampled days from 2023-03-28 (D14 amended).
  (4) LTSE, the Texas Stock Exchange and 24X appear on Cboe's page (0.00% / 0.19% / 0.05% of the 2026-10-02
  session) but Databento's dataset list (`metadata.list_datasets`, 29 datasets, 2026-10-03) has no feed for them,
  so the lit total on the 2026 snapshot days is understated by at most about 0.24 percentage points of consolidated
  volume.
