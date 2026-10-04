# tests/test_liquidity_sources.py
#
# Tester checks for docs/data/liquidity_sources.md (the citation file for the
# "how much liquidity can this strategy deploy" thesis section).
#
# Two kinds of tests:
#   1. OFFLINE tests: read the markdown file and check it has every citation the
#      thesis needs, with correct bibliographic details, and that it does not make
#      claims the sources do not support.
#   2. ONLINE tests: actually open the cited links (browser User-Agent, or a
#      contact-style User-Agent for sec.gov as SEC asks) and check the page is real
#      and contains the quoted text. If the internet is down these are skipped.
#
# No Databento API calls are made here (zero spend).
#
# Run:  python -m pytest tests/test_liquidity_sources.py -v

import functools
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "data" / "liquidity_sources.md"

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
# SEC blocks plain browser UAs for scripts; it wants "who you are + contact".
# A generic contact is used on purpose (no personal email in test code).
SEC_UA = "casino-jets-thesis-tester research contact@example.org"

# Hosts that put a bot-check (Cloudflare/Akamai "Just a moment" / "Client
# Challenge" / 202) in front of scripts. For these we only require the server
# to answer; the citation itself is verified through Crossref/ISBN instead.
BOT_CHECK_HOSTS = ("jstor.org", "doi.org/10.2307", "doi.org/10.1103",
                   "link.aps.org", "global.oup.com", "www.finra.org")


# ---------------------------------------------------------------- helpers ---
@functools.lru_cache(maxsize=1)
def doc_text():
    return DOC.read_text(encoding="utf-8")


def section(number):
    """Return the text of markdown section '## <number>.' up to the next '## '."""
    text = doc_text()
    m = re.search(r"^## %s\..*?(?=^## |\Z)" % re.escape(str(number)), text, re.M | re.S)
    assert m, f"section {number} missing"
    return m.group(0)


def table_row(containing):
    """Return the first markdown table row (line starting with '|') containing a string."""
    for line in doc_text().splitlines():
        if line.startswith("|") and containing in line:
            return line
    raise AssertionError(f"no table row containing {containing!r}")


def cited_urls():
    urls = re.findall(r"https?://[^\s`|)\]>\"]+", doc_text())
    return sorted({u.rstrip(").,;*`") for u in urls})


@functools.lru_cache(maxsize=None)
def fetch(url):
    """GET a URL once per test session. Returns (status, final_url, bytes) or skips."""
    requests = pytest.importorskip("requests")
    ua = SEC_UA if "sec.gov" in url else BROWSER_UA
    try:
        r = requests.get(url, headers={"User-Agent": ua}, timeout=45, allow_redirects=True)
    except requests.RequestException as e:  # offline / DNS / TLS problems
        pytest.skip(f"network unavailable for {url}: {e}")
    return r.status_code, r.url, r.content


def page_text(url):
    import html
    _, _, body = fetch(url)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body.decode("utf-8", "replace")))
    return re.sub(r"\s+", " ", text)


def pdf_text(url):
    pymupdf = pytest.importorskip("pymupdf")
    _, _, body = fetch(url)
    skip_if_rate_limited(url, body)
    doc = pymupdf.open(stream=body, filetype="pdf")
    text = "\n".join(p.get_text() for p in doc)
    return doc.page_count, re.sub(r"\s+", " ", text)


def skip_if_rate_limited(url, body):
    """nasdaqtrader.com sits behind Incapsula. After ~20 scripted fetches it answers
    HTTP 200 with a tiny 'Request unsuccessful. Incapsula incident ID' HTML stub
    instead of the real PDF/page (doc §1). That is a temporary block, not a dead
    link, so skip instead of failing. (Added in round 4.)"""
    # stub variants seen: "Request unsuccessful. Incapsula incident ID" and a bare
    # "/_Incapsula_Resource?..." JS challenge; both are tiny HTML, never a PDF
    if b"Incapsula" in body[:5000] and len(body) < 20_000 and not body.startswith(b"%PDF"):
        pytest.skip(f"{url}: Incapsula rate-limit stub, retry later")


# ======================================================== OFFLINE TESTS ====
def test_doc_exists_and_has_sections():
    assert DOC.exists()
    for n in range(0, 11):
        section(n)


REQUIRED_URLS = [
    # Databento dataset pages for venues in the D14 multi-venue sample
    "https://databento.com/datasets/XNAS.ITCH",
    "https://databento.com/datasets/XNYS.PILLAR",
    "https://databento.com/datasets/ARCX.PILLAR",
    "https://databento.com/datasets/BATS.PITCH",
    "https://databento.com/datasets/EDGX.PITCH",
    "https://databento.com/datasets/MEMX.MEMOIR",
    "https://databento.com/datasets/IEXG.TOPS",
    # schema docs
    "https://databento.com/docs/schemas-and-data-formats/mbp-10",
    "https://databento.com/docs/schemas-and-data-formats/trades",
    "https://databento.com/docs/schemas-and-data-formats/imbalance",
    # venue share / off-exchange
    "https://www.cboe.com/us/equities/market_share/",
    "https://otctransparency.finra.org/otctransparency/",
    # Reg NMS Rule 611 primary + codified
    "https://www.sec.gov/files/rules/final/34-51808.pdf",
    "https://www.ecfr.gov/current/title-17/part-242/section-242.611",
    # auctions
    "https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf",
    "https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs",
    # listing exchange source
    "https://www.sec.gov/files/company_tickers_exchange.json",
]


@pytest.mark.parametrize("url", REQUIRED_URLS)
def test_required_url_is_cited(url):
    assert url in doc_text()


@pytest.mark.parametrize("needle", [
    # Kyle (1985)
    "Econometrica*, 53(6), 1315", "10.2307/1913210",
    # Almgren et al. (2005)
    "Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005)", "Direct Estimation of Equity Market Impact",
    # Toth et al. (2011)
    "Physical Review X*, 1, 021006", "10.1103/PhysRevX.1.021006",
    # Frazzini, Israel & Moskowitz (2018)
    "Frazzini, A., Israel, R., & Moskowitz, T. J. (2018)", "3229719",
    # Bouchaud et al. (2018)
    "10.1017/9781316659335", "978-1-107-15605-0",
    # Hasbrouck (2007)
    "978-0-19-530164-9", "Empirical Market Microstructure",
])
def test_academic_bibliographic_details(needle):
    assert needle in doc_text()


@pytest.mark.parametrize("ticker,exchange", [
    ("MGM", "NYSE"), ("BYD", "NYSE"), ("WYNN", "Nasdaq"), ("RRR", "Nasdaq")])
def test_listing_table(ticker, exchange):
    row = table_row(f"| {ticker} |")
    assert f"**{exchange}**" in row


def test_almgren_row_does_not_claim_square_root_as_its_finding():
    # Almgren et al. (2005) abstract: "We reject the common square-root model for
    # temporary impact ... in favor of a 3/5 power law". The doc must not present
    # the paper as the empirical source of impact proportional to sqrt(Q/ADV).
    row = table_row("Direct Estimation of Equity Market Impact")
    assert "3/5" in row or "0.6" in row, "Almgren row should state the paper's 3/5 exponent"
    assert "∝ σ·√(Q/ADV)" not in row


def test_summary_does_not_attribute_square_root_law_to_almgren():
    s9 = section(9)
    bad = re.search(r"square-root impact model.{0,300}empirically estimated.{0,120}Almgren", s9, re.S)
    assert bad is None, "§9 says the square-root form is 'empirically estimated' by Almgren et al. (2005), which rejects it"


def test_almgren_pdf_page_count_matches_pdf():
    # The cited UPenn mirror is a 26-page PDF, not 6 pages.
    row = table_row("costestim.pdf")
    assert "6-page" not in row


def test_tethys_unsupported_numbers_not_claimed():
    # The Tethys PDF (Dec 2024) has no "$50 billion" and no "~20% on rebalance
    # days"; its US numbers are NYSE 12.48% / NSDQ 10.08% median closing auction %.
    row = table_row("tethystech.com")
    assert "$50 billion" not in row
    assert "~20%" not in row


def test_summary_does_not_use_unsupported_20pct_rebalance_figure():
    assert "roughly 20% on index-rebalance days" not in section(9)


def test_catalog_shell_not_cited_as_source_of_quote():
    # https://databento.com/datasets is the 17,781-byte generic SPA shell (same as
    # a made-up path). The "15 exchanges and 30 ATSs" text lives on the dataset
    # pages (e.g. /datasets/XNYS.PILLAR), so the catalog URL cannot be its source.
    m = re.search(r"Catalog page.*?https://databento\.com/datasets\s.*?15 exchanges", section(3), re.S)
    assert m is None


def test_mbp10_quote_not_attributed_to_schema_blog():
    # The "hybrid between MBP with limited depth ... and order-by-order data" quote
    # is not on https://databento.com/blog/market-data-schemas.
    row = table_row("| `mbp-10` |")
    assert "hybrid between" not in row


def test_nyse_texas_rename_year():
    # NYSE Chicago -> NYSE Texas was announced 2025-02-12 (ICE press release), not 2024.
    row = table_row("XCHI.PILLAR")
    assert "renamed \"NYSE Texas\" in 2024" not in row


def test_venue_count_consistent_with_cited_catalog():
    # §9 cites the Databento catalog for "at least 16 lit venues", but the quoted
    # Databento text says "15 exchanges".
    s9 = section(9)
    assert not ("at least 16 lit venues" in s9 and "15 exchanges" in doc_text())


# ========================================================= ONLINE TESTS ====
def _ok_status(url, status):
    if any(h in url for h in BOT_CHECK_HOSTS):
        return status in (200, 202, 403)
    return 200 <= status < 300


@pytest.mark.parametrize("url", cited_urls())
def test_every_cited_url_answers(url):
    status, final, _ = fetch(url)
    assert _ok_status(url, status), f"{url} -> {status} ({final})"


DATASET_TITLES = {
    "XNAS.ITCH": "Nasdaq TotalView-ITCH", "XNYS.PILLAR": "NYSE Integrated",
    "ARCX.PILLAR": "NYSE Arca", "XASE.PILLAR": "NYSE American",
    "XCHI.PILLAR": "NYSE Texas", "XBOS.ITCH": "Nasdaq Texas", "XPSX.ITCH": "Nasdaq PSX",
    "BATS.PITCH": "Cboe BZX", "BATY.PITCH": "Cboe BYX", "EDGA.PITCH": "Cboe EDGA",
    "EDGX.PITCH": "Cboe EDGX", "MEMX.MEMOIR": "MEMX", "EPRL.DOM": "MIAX Pearl",
    "IEXG.TOPS": "IEX TOPS",
}


@pytest.mark.parametrize("code,title", sorted(DATASET_TITLES.items()))
def test_databento_dataset_page_is_real_not_spa_shell(code, title):
    status, _, body = fetch(f"https://databento.com/datasets/{code}")
    m = re.search(rb"<title[^>]*>(.*?)</title>", body, re.S)
    assert status == 200 and m and title.encode() in m.group(1)
    assert len(body) > 50_000  # generic shell is ~17.8 KB


def test_databento_fake_dataset_is_shell_and_catalog_is_shell():
    # documents the soft-404 trap; catalog URL is the same size as a fake path
    _, _, fake = fetch("https://databento.com/datasets/FAKE.NOTREAL")
    _, _, cat = fetch("https://databento.com/datasets")
    assert len(fake) == len(cat)
    assert b"15 exchanges" not in cat


def test_sec_listing_exchanges():
    import json
    _, _, body = fetch("https://www.sec.gov/files/company_tickers_exchange.json")
    rows = {r[2]: r[3] for r in json.loads(body)["data"]}
    assert rows["MGM"] == "NYSE" and rows["BYD"] == "NYSE"
    assert rows["WYNN"] == "Nasdaq" and rows["RRR"] == "Nasdaq"


@pytest.mark.parametrize("url,quote", [
    ("https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124",
     "As of 2023, approximately 45 percent of share volume was executed in the dark markets"),
    ("https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs",
     "increased by +1.39% to 10.52% as a share of total NYSE-listed trading volume"),
    ("https://www.nyse.com/article/nyse-closing-auction-insiders-guide",
     "30% of the 20-day Average Closing Size for NYSE-listed securities in the S&P 500"),
    ("https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs",
     "order of magnitude smaller than previous studies suggest"),
    ("https://arxiv.org/abs/1105.1694", "V-shaped"),
    ("https://www.ecfr.gov/current/title-17/part-242/section-242.611", "trade-throughs"),
    ("https://databento.com/blog/databento-us-equities-mini-now-available", "proprietary blend of direct feeds"),
    ("https://databento.com/blog/NYSE-imbalance-feeds", "Reference price"),
    ("https://databento.com/datasets/XNYS.PILLAR", "covers 15 exchanges and 30 ATSs"),
])
def test_quoted_text_is_on_page(url, quote):
    assert quote in page_text(url)


def test_nasdaq_closing_cross_almost_10pct():
    _, text = pdf_text("https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf")
    assert "Almost 10%" in text and "closing auction" in text


def test_almgren_pdf_rejects_square_root():
    pages, text = pdf_text("https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf")
    assert pages == 26
    assert "3/5 power law" in text


def test_tethys_pdf_actual_us_numbers():
    pages, text = pdf_text("https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf")
    assert pages == 27
    assert "NYSE (US) 12.48%" in text and "NSDQ (US) 10.08%" in text
    assert "50 billion" not in text  # the doc's "$50 billion" is not in this PDF


@pytest.mark.parametrize("doi,title,first_author", [
    ("10.2307/1913210", "Continuous Auctions and Insider Trading", "Kyle"),
    ("10.1103/PhysRevX.1.021006", "Anomalous Price Impact", "Tóth"),
    ("10.1017/9781316659335", "Trades, Quotes and Prices", "Bouchaud"),
    ("10.2139/ssrn.3229719", "Trading Costs", "Frazzini"),
])
def test_crossref_metadata(doi, title, first_author):
    import json
    status, _, body = fetch(f"https://api.crossref.org/works/{doi}")
    assert status == 200
    msg = json.loads(body)["message"]
    assert title.lower() in msg["title"][0].lower()
    assert msg["author"][0]["family"] == first_author


# ================================================== ROUND 2 TESTER CHECKS ===
# Added by the round-2 skeptical tester (2026-10-03). These check that each
# claim in the doc is what the cited source actually says, not just that the
# link is alive. A failing test here = the doc mis-describes its source.

def quoted_strings(text, min_len=40):
    """Return every "..." quotation in a piece of markdown that is long enough
    to be a real quote (short ones are usually titles)."""
    # a quote never crosses a table cell boundary '|'
    found = re.findall(r"[\"“]([^\"”|]{%d,})[\"”]" % min_len, text)
    return [q.strip() for q in found]


# ---- NYSE closing auction row (§7) -------------------------------------
# What the NYSE page really says (fetched 2026-10-03, nyse.com/trade/auctions):
#   "Significant imbalance" = "The Closing Imbalance at 3:50:00pm is equal to or
#   greater than 30% of the 20-day Average Closing Size for NYSE-listed securities
#   in the S&P 500 Index / 50% ... S&P 400 and S&P 600 / 70% ... all other
#   securities, and the notional value of the 3:50:00pm Closing Imbalance ...
#   is equal to or greater than $200,000."
# So the 30/50/70% numbers describe the size of the whole auction IMBALANCE that
# lets offsetting MOC/LOC orders in after 3:50pm. They are NOT a cap on the size
# of one firm's MOC/LOC order, so they cannot be used to "size how large an
# MOC/LOC order this strategy could place".

def test_nyse_30pct_threshold_not_described_as_order_size_limit():
    row = table_row("nyse-closing-auction-insiders-guide")
    assert "order-eligibility size threshold" not in row
    assert "how large an MOC/LOC order" not in row


def test_nyse_closing_timeline_not_misdescribed():
    # NYSE closing imbalance publication starts 3:50pm; 6:30am is when Pillar
    # gateways open for the OPENING auction.
    row = table_row("nyse-closing-auction-insiders-guide")
    assert "6:30am imbalance publication" not in row


def test_nyse_page_30pct_is_significant_imbalance_definition():
    # Evidence for the two tests above, taken from the live page.
    t = page_text("https://www.nyse.com/trade/auctions")
    i = t.find("The Closing Imbalance at 3:50:00pm is equal to or greater than")
    assert i >= 0
    window = t[i:i + 1500]
    assert "30% of the 20-day Average Closing Size" in window
    assert "70% of the 20-day Average Closing Size for all other securities" in window
    assert "$200,000" in window
    # the closing imbalance feed starts at the 3:50pm cutoff, not 6:30am
    assert re.search(r"3:50 p\.m\. Cutoff time for Market on Close/Limit on Close \(MOC/LOC\) "
                     r"order entry: Imbalance publication begins", t)


# ---- quotes must be verbatim ---------------------------------------------
def test_frazzini_row_quotes_are_verbatim_on_aqr_page():
    # The doc puts a sentence in quotation marks that is stitched together from
    # two different sentences of the AQR abstract (the real one starts
    # "Using $1.7 trillion of live trade execution data ... across 21 developed
    # equity markets over a 19-year period, we measure ...").
    row = table_row("Frazzini, A., Israel, R., & Moskowitz, T. J. (2018)")
    page = page_text("https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs")
    for q in quoted_strings(row):
        assert q.rstrip(".") in page, f"not verbatim on AQR page: {q!r}"


def test_aqr_abstract_real_wording():
    page = page_text("https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs")
    assert ("Using $1.7 trillion of live trade execution data from a large institutional "
            "money manager across 21 developed equity markets over a 19-year period") in page


def test_gensler_quote_verbatim_and_date():
    t = page_text("https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124")
    assert "As of 2023, approximately 45 percent of share volume was executed in the dark markets" in t
    assert "up from 25 percent in 2009" in t
    assert "Oct. 21, 2024" in t and "SIFMA" in t


def test_toth_abstract_quote():
    t = page_text("https://arxiv.org/abs/1105.1694")
    assert "average supply/demand profile is V-shaped" in t
    assert "vanishes" in t and "around the current price" in t


def test_equs_mini_quote_verbatim():
    t = page_text("https://databento.com/blog/databento-us-equities-mini-now-available")
    assert ("constructed from a proprietary blend of direct feeds sourced from several NMS "
            "exchanges and ATSs that have approved its use under derived data licensing terms") in t


def test_mbp10_definition_on_dataset_page():
    t = page_text("https://databento.com/datasets/XNYS.PILLAR")
    assert ("Every order book event across the top ten price levels, keyed by price, including "
            "every trade and change to aggregate market depth, with total size and order count "
            "at each level. Often called L2 data.") in t
    assert "Starting May 1, 2018" in t


def test_imbalance_blog_fields():
    t = page_text("https://databento.com/blog/NYSE-imbalance-feeds")
    for field in ("paired_qty", "ind_match_price", "cont_book_clr_price",
                  "auct_interest_clr_price", "ssr_filling_price"):
        assert field in t


def test_all_dataset_pages_carry_15_exchanges_30_ats_text():
    for code in DATASET_TITLES:
        _, _, body = fetch(f"https://databento.com/datasets/{code}")
        assert b"15 exchanges and 30 ATSs" in body, code


def test_equs_mini_dataset_url_is_soft_404():
    _, _, fake = fetch("https://databento.com/datasets/FAKE.NOTREAL")
    _, _, equs = fetch("https://databento.com/datasets/EQUS.MINI")
    assert len(equs) == len(fake)


# ---- listing exchanges: second independent SEC source --------------------
@pytest.mark.parametrize("cik,ticker,exchange", [
    ("0000789570", "MGM", "NYSE"), ("0001174922", "WYNN", "Nasdaq"),
    ("0000906553", "BYD", "NYSE"), ("0001653653", "RRR", "Nasdaq")])
def test_edgar_submissions_exchange(cik, ticker, exchange):
    import json
    status, _, body = fetch(f"https://data.sec.gov/submissions/CIK{cik}.json")
    assert status == 200
    j = json.loads(body)
    assert ticker in j["tickers"]
    assert j["exchanges"][j["tickers"].index(ticker)] == exchange


# ---- regulatory primary sources ------------------------------------------
def test_reg_nms_adopting_release_is_34_51808():
    pymupdf = pytest.importorskip("pymupdf")
    _, _, body = fetch("https://www.sec.gov/files/rules/final/34-51808.pdf")
    d = pymupdf.open(stream=body, filetype="pdf")
    assert d.metadata.get("title") == "Final Rule: Regulation NMS"
    first = re.sub(r"\s+", " ", d[0].get_text())
    assert "Release No. 34-51808; File No. S7-10-04" in first


def test_emsac_memo_is_about_rule_611():
    _, text = pdf_text("https://www.sec.gov/spotlight/emsac/memo-rule-611-regulation-nms.pdf")
    assert "Rule 611 of Regulation NMS" in text and "Order Protection Rule" in text
    assert "intermarket sweep" in text.lower()


def test_ice_press_release_nyse_texas():
    t = page_text("https://ir.theice.com/press/news-details/2025/"
                  "The-New-York-Stock-Exchange-to-Launch-NYSE-Texas/default.aspx")
    assert "Feb 12, 2025" in t
    assert "NYSE Chicago will reincorporate in Texas and be renamed NYSE Texas" in t


def test_cboe_snapshot_numbers_on_page_today():
    # Live page; numbers will drift after 2026-10-03. Skip rather than fail then.
    t = page_text("https://www.cboe.com/us/equities/market_share/")
    if "50.62" not in t:
        pytest.skip("Cboe live snapshot has moved on since 2026-10-03")
    for n in ("50.62", "49.38", "19.12", "13.92", "9.13", "4.67"):
        assert n in t


# ---- bibliographic: books (ISBN) and author lists ------------------------
@pytest.mark.parametrize("isbn,title,publisher", [
    ("9780195301649", "Empirical Market Microstructure", "Oxford University Press"),
    ("9781107156050", "Trades, Quotes and Prices", "Cambridge University Press")])
def test_isbn_open_library(isbn, title, publisher):
    import json
    status, _, body = fetch(f"https://openlibrary.org/isbn/{isbn}.json")
    if status != 200:
        pytest.skip(f"Open Library returned {status}")
    j = json.loads(body)
    assert j["title"] == title
    assert any(publisher in p for p in j.get("publishers", []))


def test_crossref_full_author_lists():
    import json
    _, _, b = fetch("https://api.crossref.org/works/10.1103/PhysRevX.1.021006")
    fams = [a["family"] for a in json.loads(b)["message"]["author"]]
    assert fams == ["Tóth", "Lempérière", "Deremble", "de Lataillade", "Kockelkoren", "Bouchaud"]
    _, _, b = fetch("https://api.crossref.org/works/10.1017/9781316659335")
    fams = [a["family"] for a in json.loads(b)["message"]["author"]]
    assert fams == ["Bouchaud", "Bonart", "Donier", "Gould"]
    _, _, b = fetch("https://api.crossref.org/works/10.2307/1913210")
    m = json.loads(b)["message"]
    assert (m["volume"], m["issue"], m["page"].split("-")[0]) == ("53", "6", "1315")


def test_almgren_pdf_metadata_and_square_root_rejection_page():
    pymupdf = pytest.importorskip("pymupdf")
    _, _, body = fetch("https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf")
    d = pymupdf.open(stream=body, filetype="pdf")
    assert d.metadata["author"] == "Robert Almgren, Chee Thum, Emmanuel Hauptmann, and Hong Li"
    p20 = re.sub(r"\s+", " ", d[19].get_text())
    assert "the square-root model β = 1/2 is rejected" in p20
    assert "Citigroup" in re.sub(r"\s+", " ", d[0].get_text())


# ---- smaller accuracy issues (non-blocking; xfail documents them) --------
# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3,
# so it is now a normal regression test. Original note: "non-blocking: rejection sentence is on PDF page 20; doc says p.~13 and paraphrases 'We will therefore fix on' as 'we fix on'"
def test_almgren_row_page_reference():
    assert "p.~13" not in table_row("costestim.pdf")


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3,
# so it is now a normal regression test. Original note: "non-blocking: '1.7' is the PDF format version, not a document version of the Nasdaq FAQ"
def test_nasdaq_faq_not_called_v1_7():
    assert "v1.7" not in table_row("closing_cross_faqs.pdf")


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3,
# so it is now a normal regression test. Original note: "non-blocking: doi.org/10.1103/PhysRevX.1.021006 answers 403 (APS bot check); doc records '200, 200'"
def test_toth_doi_status_recorded_correctly():
    status, _, _ = fetch("https://doi.org/10.1103/PhysRevX.1.021006")
    row = table_row("Anomalous price impact")
    assert str(status) in row.split("|")[4]


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3,
# so it is now a normal regression test. Original note: "non-blocking: Nasdaq BX -> Nasdaq Texas rename is stated without a source URL" (round 4: the "2026-02-13" date in the round-2 note had no source and is dropped; the Federal Register filing gives none)
def test_nasdaq_texas_rename_has_source():
    row = table_row("XBOS.ITCH")
    assert "nasdaqtrader.com/TraderNews" in row or "federalregister.gov" in row


# ================================================== ROUND 3 TESTER CHECKS ===
# Added by the round-3 skeptical tester (2026-10-03). Same idea as round 2:
# each test checks that what the doc SAYS a source says is really on the page.

def page_text_clean(url):
    """Like page_text() but drops <script>/<style> blocks first, so related-post
    links and JS do not count as page content."""
    import html
    _, _, body = fetch(url)
    body = re.sub(rb"<script.*?</script>|<style.*?</style>", b" ", body, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body.decode("utf-8", "replace")))
    return re.sub(r"\s+", " ", text)


# ---- NYSE closing timeline: what happens at 3:50 vs 3:59:50 ----------------
# The live NYSE page (nyse.com/trade/auctions) says, for the NYSE closing auction:
#   "3:50 p.m. Cutoff time for MOC/LOC order entry ... Requests to cancel MOC/LOC
#    and Closing Offset orders will be rejected
#    3:59:50 p.m. D orders may no longer be entered or modified"
# So cancels of MOC/LOC are already blocked from 3:50pm, and 3:59:50pm is only the
# cutoff for floor-broker D orders. Calling 3:59:50pm a general "order freeze, no
# further cancels/modifies" implies an MOC exit could still be cancelled until
# 3:59:50 - wrong, and it matters for the strategy's 16:00 exit.

def test_nyse_page_3_50_cancel_cutoff_and_3_59_50_d_orders():
    t = page_text("https://www.nyse.com/trade/auctions")
    assert ("Requests to cancel MOC/LOC and Closing Offset orders will be rejected "
            "3:59:50 p.m. D orders may no longer be entered or modified") in t


def test_doc_does_not_call_3_59_50_a_general_cancel_freeze():
    row = table_row("nyse-closing-auction-insiders-guide")
    bad = re.search(r"3:59:50\s*pm\s*\(order freeze, no further cancels", row)
    assert bad is None, ("§7 says 3:59:50pm is the point after which no cancels are "
                         "allowed; NYSE says MOC/LOC cancels are rejected from 3:50pm "
                         "and 3:59:50pm is the D-order entry/modify cutoff")


# ---- imbalance blog covers NYSE-group exchanges only -----------------------
def test_imbalance_blog_is_nyse_group_only():
    t = page_text_clean("https://databento.com/blog/NYSE-imbalance-feeds")
    assert "across these three NYSE-operated exchanges" in t
    # 'Nasdaq' only shows up in the unrelated "Related posts" footer
    i = t.find("Related posts")
    assert i > 0 and "Nasdaq" not in t[:i]


def test_doc_does_not_cite_nyse_blog_for_nasdaq_imbalance():
    row = table_row("NYSE-imbalance-feeds")
    assert "NYSE/Nasdaq auction imbalance" not in row, (
        "§4 cites the NYSE-only imbalance blog for 'NYSE/Nasdaq auction imbalance'; "
        "the blog covers only NYSE, NYSE Arca and NYSE American - a Nasdaq "
        "(NOII / XNAS.ITCH imbalance) source is missing")


# ---- positive checks on rows that were not content-checked before ----------
def test_tethys_notional_weighted_numbers():
    _, text = pdf_text("https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf")
    assert "NYSE (US) 12.48% -0.42% 14.18%" in text
    assert "NSDQ (US) 10.08% -0.84% 9.31%" in text
    assert "six-month straight median and notional weighted" in text


def test_nyse_insights_article_date_author_and_q2_2024_context():
    t = page_text("https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs")
    assert "Aug. 29, 2024" in t and "Stefanos Bazinas" in t
    assert "In Q2 2024 closing auctions within the US equity markets" in t


def test_market_data_schemas_blog_supports_trades_row():
    # §4 trades row relies on "Same blog post (above)" = blog/market-data-schemas
    t = page_text_clean("https://databento.com/blog/market-data-schemas")
    assert "Trades includes every individual trade event" in t


def test_toth_abstract_supports_square_root_attribution():
    t = page_text("https://arxiv.org/abs/1105.1694")
    assert 'explaining the "square-root" impact law' in t


def test_databento_dataset_url_redirects_but_still_real():
    # XNYS.PILLAR now 301s to /datasets/nyse-integrated; still a real Astro page
    status, final, body = fetch("https://databento.com/datasets/XNYS.PILLAR")
    assert status == 200 and b"Astro" in body and b"NYSE Integrated" in body


def test_cboe_page_carries_citation_instruction():
    t = page_text("https://www.cboe.com/us/equities/market_share/")
    assert "please cite Cboe Global Markets as the source" in t


# ---- non-blocking accuracy notes (xfail documents them) --------------------
# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3,
# so it is now a normal regression test. Original note: "non-blocking: 2026-10-03
# is a Saturday; the Cboe snapshot is stamped 'Data as of 23:59 02/10/2026' (last
# session), doc calls it 'today'"
def test_cboe_snapshot_not_called_today():
    row = table_row("cboe.com/us/equities/market_share/")
    assert "50.62% of total volume today" not in row


# Still an xfail: the URL itself redirects, which the doc cannot fix. The doc now
# names the page the URL serves ("Auctions"), checked by the round-4 test below.
@pytest.mark.xfail(strict=False, reason="non-blocking: the Insider's Guide URL 301s to the "
                   "generic 'Auctions' page; the cited title is not what the URL serves")
def test_insiders_guide_url_serves_cited_title():
    _, final, _ = fetch("https://www.nyse.com/article/nyse-closing-auction-insiders-guide")
    assert "insiders-guide" in final


def test_insiders_guide_row_names_the_auctions_page():
    # round 4: the doc now cites the title the URL actually serves
    row = table_row("nyse-closing-auction-insiders-guide")
    assert 'NYSE, "Auctions"' in row and "nyse.com/trade/auctions" in row


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3.
# Original note: "FINRA user-guide PDF answers 403 (Cloudflare); §5 records 'not
# re-checked' instead of the status"
def test_finra_user_guide_status_recorded():
    row = table_row("OTC-transparency-website-user-guide-v6.pdf")
    assert "403" in row


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3.
# Original note: "EQUS.MINI is a blend of 'several NMS exchanges and ATSs', not the
# consolidated tape; it cannot be the 'consolidated' denominator for off-exchange
# share (D14)"
def test_equs_mini_not_labelled_consolidated():
    row = table_row("| EQUS.MINI |")
    assert "Consolidated" not in row


# Round 4: was an xfail (non-blocking note), fixed by the builder in round 3.
# Original note: "P,N,A,C,M / B,X,Q are exchange participant IDs, not 'tapes'
# (tapes are A/B/C)"
def test_cboe_row_does_not_call_participant_ids_tapes():
    assert "tapes P/N/A/C/M" not in table_row("cboe.com/us/equities/market_share/")


# ================================================== ROUND 4 TESTER CHECKS ===
# Added by the round-4 skeptical tester (2026-10-03). Round 3 added new content:
# a Nasdaq NOII row (ITCH 5.0 spec), Nasdaq's own closing timeline, Databento
# venue-share sentences, a Federal Register source for Nasdaq BX -> Nasdaq Texas,
# FINRA API definitions/terms, and section 5.1 (per-name volume, off-exchange
# share, order size as % of ADV). Each check below opens the source (or the
# project CSV) and confirms the doc says what the source says.
# The FINRA API calls are free and need no key. No Databento calls.

LIQ = ROOT / "data" / "liquidity"
ITCH_SPEC = ("https://www.nasdaqtrader.com/content/technicalsupport/specifications/"
             "dataproducts/NQTVITCHspecification.pdf")
NASDAQ_FAQ = "https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf"
FED_REG_BX = ("https://www.federalregister.gov/documents/2026/02/03/2026-02116/"
              "self-regulatory-organizations-nasdaq-bx-inc-notice-of-filing-and-"
              "immediate-effectiveness-of-proposed")
FINRA_API = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"


def num(s):
    """'3,312,130,124' -> 3312130124.0"""
    return float(s.replace(",", ""))


# ---- Cboe venue shares: what is the denominator? ---------------------------
# The live Cboe table (2026-10-02 session) prints, for NYSE (P,N,A,C,M):
#   market volume 3,312,130,124 ... 19.12%
# and "Total Consolidated Volume Total ... 17,321,325,036 ... 100%",
#     "Matched Total ... 8,553,370,575 ... 49.38%".
# 3,312,130,124 / 17,321,325,036 = 19.12%  -> share of TOTAL consolidated volume
# 3,312,130,124 /  8,553,370,575 = 38.7%   -> what "share of matched volume" would be
# The venue rows add up to the Matched Total (49.38%), which is itself a share of
# total volume. So every venue % on that page is a share of total consolidated
# volume (lit + off-exchange), not of matched (lit) volume.

def test_cboe_page_percentages_are_share_of_total_consolidated_volume():
    t = page_text("https://www.cboe.com/us/equities/market_share/")
    nyse = re.search(r"NYSE \(P,N,A,C,M\) ([\d,]+) ([\d,]+) ([\d,]+) ([\d,]+) ([\d.]+)%", t)
    matched = re.search(r"Matched Total ([\d,]+) ([\d,]+) ([\d,]+) ([\d,]+) ([\d.]+)%", t)
    total = re.search(r"Total Consolidated Volume Total ([\d,.]+) ([\d,.]+) ([\d,.]+) ([\d,.]+) 100%", t)
    assert nyse and matched and total, "Cboe table layout changed"
    nyse_mkt, nyse_pct = num(nyse.group(4)), float(nyse.group(5))
    tot, mat = num(total.group(4)), num(matched.group(4))
    assert abs(100 * nyse_mkt / tot - nyse_pct) < 0.02     # it IS % of total volume
    assert abs(100 * nyse_mkt / mat - nyse_pct) > 5         # it is NOT % of matched volume


def test_doc_cboe_venue_shares_not_called_share_of_matched_volume():
    # BLOCKING (round 4): §5 says '"NYSE (P,N,A,C,M)" 19.12% of matched volume'.
    # 19.12% is NYSE's share of TOTAL consolidated volume (matched + TRF); its
    # share of matched (on-exchange) volume is ~38.7%. A thesis sentence copied
    # from this row would understate NYSE's share of lit volume by half.
    row = table_row("cboe.com/us/equities/market_share/")
    assert re.search(r"19\.12% of matched volume", row) is None, (
        "§5 Cboe row: 19.12% is NYSE's share of total consolidated volume, not of matched volume")


def test_cboe_venue_rows_sum_to_matched_total():
    # internal-consistency evidence for the test above, from the doc's own numbers
    shares = [19.12, 13.92, 9.13, 4.67, 1.63, 0.66, 0.19, 0.05, 0.00]
    assert abs(sum(shares) - 49.38) < 0.05
    row = table_row("cboe.com/us/equities/market_share/")
    for s in ("19.12%", "13.92%", "9.13%", "4.67%", "1.63%", "0.66%", "0.19%", "0.05%",
              "49.38%", "50.62%"):
        assert s in row


# ---- Nasdaq NOII: TotalView-ITCH 5.0 spec (§4) ------------------------------
def test_itch_spec_noii_fields_and_schedule():
    pages, t = pdf_text(ITCH_SPEC)
    assert pages == 36
    for q in ("Net Order Imbalance Indicator (NOII) Message",
              "The total number of shares that are eligible to be matched at the Current Reference Price",
              "The number of shares not paired at the Current Reference Price",
              "at 9:25 a.m. for the Opening Cross and 3:50 p.m. for the Closing Cross",
              "Between 9:25 and 9:28 a.m. and 3:50 and 3:55 p.m., Nasdaq disseminates the NOII "
              "information every 10 seconds",
              "Between 9:28 and 9:30 a.m. and 3:55 and 4:00 p.m., Nasdaq disseminates the NOII "
              "information every second",
              "Far Price", "Near Price"):
        assert q in t, q
    # newest revision-log entry (the doc says the log is dated to 2023-04-28)
    assert "April 28, 2023: Nasdaq TotalView-ITCH Version 5.0" in t


def test_itch_spec_pdf_creation_date():
    pymupdf = pytest.importorskip("pymupdf")
    _, _, body = fetch(ITCH_SPEC)
    skip_if_rate_limited(ITCH_SPEC, body)
    d = pymupdf.open(stream=body, filetype="pdf")
    assert d.metadata["creationDate"].startswith("D:20240228")


# ---- Nasdaq closing timeline (§7), from Nasdaq's own FAQ --------------------
def test_nasdaq_faq_closing_timeline_quotes():
    pages, t = pdf_text(NASDAQ_FAQ)
    assert pages == 2
    for q in ("3:50 p.m. ET Early dissemination of closing information begins",
              "Nasdaq continues accepting MOC, LOC and IO orders, but they may not be canceled or modified",
              "3:55 p.m. ET Dissemination of closing information begins",
              "Nasdaq stops accepting MOC orders",
              "LOC orders may be entered until 3:58 p.m. ET, but may not be canceled or modified "
              "after posting on the order book",
              "IO orders may be entered until 4:00 p.m. ET",
              "3:58 p.m. ET Nasdaq stops accepting entry of LOC orders",
              "4:00 p.m. ET Closing process begins",
              "Nasdaq begins disseminating the Net Order Imbalance Indicator (NOII) at 3:50 p.m. ET"):
        assert q in t, q
    # the doc admits one line-break hyphen ("Imbalance- Only") in this quote
    assert ("Prior to 3:50 p.m. ET Nasdaq begins accepting Market-On-Close (MOC), "
            "Limit-On-Close (LOC)") in t


def test_nasdaq_faq_pdf_metadata():
    pymupdf = pytest.importorskip("pymupdf")
    _, _, body = fetch(NASDAQ_FAQ)
    skip_if_rate_limited(NASDAQ_FAQ, body)
    d = pymupdf.open(stream=body, filetype="pdf")
    assert d.metadata["creationDate"].startswith("D:20250523")
    assert "InDesign" in d.metadata["creator"]


# ---- Databento dataset pages: venue-share and NOII sentences (§3/§4) -------
@pytest.mark.parametrize("url,quote", [
    ("https://databento.com/datasets/XNAS.ITCH",
     "Nasdaq is the most active US equity exchange by volume and represented 13.03% of the "
     "average daily volume (ADV) as of January 2025"),
    ("https://databento.com/datasets/XNAS.ITCH",
     "auction imbalance data, and the Net Order Imbalance Indicator (NOII) for the Nasdaq Opening "
     "and Closing Crosses and Nasdaq IPO/Halt Cross"),
    ("https://databento.com/datasets/XNYS.PILLAR",
     "As of January 2025, the NYSE represented approximately 6.31% of the average daily volume (ADV) "
     "across all exchange-listed US securities"),
    ("https://databento.com/blog/market-data-schemas",
     "Imbalance provides auction imbalance data, including paired quantity, total quantity, and "
     "auction status."),
])
def test_databento_round3_quotes(url, quote):
    assert quote in page_text(url)


@pytest.mark.parametrize("code", ["XNAS.ITCH", "XNYS.PILLAR", "XBOS.ITCH"])
def test_databento_imbalance_structured_definition(code):
    t = page_text(f"https://databento.com/datasets/{code}")
    assert ("Auction imbalance data including paired quantity, total imbalance quantity, reference "
            "price, hypothetical auction clearing prices, auction collars, and auction status.") in t


def test_databento_nyse_imbalance_prose_modulo_curly_apostrophe():
    # the page uses a curly apostrophe (NYSE’s); the doc a straight one
    t = page_text("https://databento.com/datasets/XNYS.PILLAR").replace("’", "'")
    assert ("Auction imbalances offer valuable insights into NYSE's opening and closing auctions by "
            "providing details like imbalance quantity, paired quantity, imbalance reference price, "
            "and book clearing price") in t


# ---- Nasdaq BX -> Nasdaq Texas (§3) ----------------------------------------
def test_federal_register_bx_rename():
    t = page_text(FED_REG_BX)
    for q in ("34-104739", "SR-BX-2026-006", "91 FR 4989", "19(b)(3)(A)",
              "In conjunction with the conversion, the Exchange is changing its legal name to "
              "Nasdaq Texas, LLC"):
        assert q in t, q


def test_nasdaq_texas_venue_page_is_real():
    url = "https://www.nasdaqtrader.com/Trader.aspx?id=Nasdaq_Texas"
    status, _, body = fetch(url)
    skip_if_rate_limited(url, body)
    m = re.search(rb"<title[^>]*>(.*?)</title>", body, re.S)
    assert status == 200 and m and m.group(1).strip() == b"Nasdaq Texas"
    assert b"Page Not Available" not in body


# ---- FINRA definitions and terms (§5) ---------------------------------------
def test_finra_metadata_definitions():
    import json
    status, _, body = fetch("https://api.finra.org/metadata/group/otcMarket/name/weeklySummary")
    assert status == 200
    j = json.loads(body)
    assert j["partitionFields"] == ["weekStartDate", "tierIdentifier"]
    f = {x["name"]: x["description"] for x in j["fields"]}
    assert "ATS_ W_SMBL: ATS Weekly Symbol" in f["summaryTypeCode"]
    assert "OTC_ W_SMBL: OTC Weekly Symbol" in f["summaryTypeCode"]
    assert f["tierIdentifier"].startswith(
        "T1 - Securities included in the S&P 500, Russell 1000 and selected exchange-traded "
        "products; T2 - All other NMS stocks")
    assert "NMS Tier 1 (two week delay), NMS Tier 2 (four week delay)" in f["initialPublishedDate"]


def test_finra_catalog_and_terms_quotes():
    cat = page_text("https://developer.finra.org/catalog")
    assert ("Weekly aggregate trade data for OTC (ATS and non-ATS) trading data for each ATS/firm "
            "with trade reporting obligations under FINRA rules") in cat
    docs = page_text("https://developer.finra.org/docs")
    assert ("individual investors, researchers, etc. that need access to public data provided by "
            "FINRA via the API Platform") in docs
    assert "It is not intended for commercial purposes at this time" in docs


@functools.lru_cache(maxsize=None)
def finra_rows(symbol, code):
    """Same public, key-less FINRA query as src/step3b_finra_otc_volume.py (free)."""
    requests = pytest.importorskip("requests")
    body = {"compareFilters": [
        {"compareType": "EQUAL", "fieldName": "issueSymbolIdentifier", "fieldValue": symbol},
        {"compareType": "EQUAL", "fieldName": "summaryTypeCode", "fieldValue": code}],
        "limit": 5000}
    try:
        r = requests.post(FINRA_API, json=body, timeout=120,
                          headers={"User-Agent": SEC_UA, "Accept": "application/json"})
    except requests.RequestException as e:
        pytest.skip(f"FINRA API unreachable: {e}")
    assert r.status_code == 200
    return r.json()


def test_finra_api_matches_saved_csv_for_mgm_ats():
    # The saved CSV must equal what FINRA serves today (after collapsing duplicates).
    pd = pytest.importorskip("pandas")
    raw = pd.DataFrame(finra_rows("MGM", "ATS_W_SMBL"))
    assert raw["weekStartDate"].min() == "2021-12-06"
    live = raw.groupby("weekStartDate")["totalWeeklyShareQuantity"].max()
    saved = pd.read_csv(LIQ / "finra_otc_weekly.csv")
    saved = saved[saved["symbol"] == "MGM"].set_index("week_start")["ats_shares"]
    common = saved.index.intersection(live.index)
    assert len(common) >= 240
    assert (saved.loc[common] - live.loc[common]).abs().max() == 0


def test_finra_duplicate_partitions_are_17_weeks_jun_nov_2023():
    pd = pytest.importorskip("pandas")
    raw = pd.DataFrame(finra_rows("MGM", "ATS_W_SMBL"))
    dup = raw[raw.duplicated("weekStartDate", keep=False)]
    weeks = sorted(dup["weekStartDate"].unique())
    assert len(weeks) == 17 and weeks[0] == "2023-06-05" and weeks[-1] == "2023-11-06"
    assert set(dup["tierIdentifier"]) == {"T1", "NMS"}
    wk = raw[raw["weekStartDate"] == "2023-11-06"]["totalWeeklyShareQuantity"].tolist()
    assert wk == [4471057, 4471057]


@pytest.mark.xfail(strict=False, reason="non-blocking (round 4): §5.1 and the script comment say "
                   "the duplicated T1/NMS rows carry identical values. True for MGM ATS rows, but "
                   "for MGM OTC_W_SMBL 4 of the 17 duplicated weeks differ slightly (a later "
                   "revision with a different lastUpdateDate; e.g. 2023-10-02: 4,397,914 vs "
                   "4,395,910). max() keeps the OLDER value there; keeping the row with the latest "
                   "lastUpdateDate would be right. Effect on the medians is negligible (<0.1%).")
def test_finra_duplicate_partitions_identical_for_nonats_too():
    pd = pytest.importorskip("pandas")
    raw = pd.DataFrame(finra_rows("MGM", "OTC_W_SMBL"))
    dup = raw[raw.duplicated("weekStartDate", keep=False)]
    assert (dup.groupby("weekStartDate")["totalWeeklyShareQuantity"].nunique() == 1).all()


# ---- §5.1 table reproduces from the project CSVs (offline) -----------------
def summary_csv():
    pd = pytest.importorskip("pandas")
    return pd.read_csv(LIQ / "name_volume_summary.csv").set_index("symbol")


@pytest.mark.parametrize("sym,shares_m,usd_m,p10_m,xnas,offx,post,post_wks,s500,s1m,s20m", [
    ("MGM", 4.22, 168, 112, 13, 32, 39, 88, 0.3, 0.6, 12),
    ("WYNN", 2.18, 189, 115, 26, 39, 42, 88, 0.3, 0.5, 11),
    ("RRR", 0.44, 20, 12, 28, 35, 40, 86, 2.5, 5.0, 99),
    ("BYD", 0.85, 51, 35, 14, 34, 39, 88, 1.0, 1.9, 39),
])
def test_section_5_1_table_matches_csv(sym, shares_m, usd_m, p10_m, xnas, offx, post, post_wks,
                                       s500, s1m, s20m):
    r = summary_csv().loc[sym]
    assert round(r.adv_shares_2022_24_median / 1e6, 2) == shares_m
    assert round(r.adv_usd_2022_24_median / 1e6) == usd_m
    assert round(r.adv_usd_2022_24_p10 / 1e6) == p10_m
    assert round(100 * r.xnas_share_2022_24) == xnas
    assert round(100 * r.off_exchange_share_2022_24_median) == offx
    assert round(100 * r.off_exchange_share_post2024_median) == post
    assert r.off_exchange_weeks_2022_24 == 157 and r.off_exchange_weeks_post2024 == post_wks
    # % of ADV arithmetic = order size / median daily $ volume
    assert round(100 * 500_000 / r.adv_usd_2022_24_median, 1) == s500
    assert round(100 * 1_000_000 / r.adv_usd_2022_24_median, 1) == s1m
    assert round(100 * 20_000_000 / r.adv_usd_2022_24_median) == s20m
    # and the doc row says the same
    row = table_row(f"| {sym} (")
    assert f"${usd_m}M" in row and f"{offx}% (157 wks" in row and f"{s20m}%" in row


def test_section_5_1_adv_recomputed_from_ohlcv():
    # independent recomputation from the raw daily file, not the script's output
    pd = pytest.importorskip("pandas")
    d = pd.read_csv(ROOT / "data" / "ohlcv_daily.csv", parse_dates=["date"])
    d = d[d["ticker"].isin(["MGM", "WYNN", "RRR", "BYD"])
          & d["date"].between("2022-01-01", "2024-12-31")]
    med = (d.groupby("ticker")["dollar_volume"].median() / 1e6).round()
    assert med.to_dict() == {"BYD": 51, "MGM": 168, "RRR": 20, "WYNN": 189}


def test_section_5_1_iqr_and_ats_ranges():
    pd = pytest.importorskip("pandas")
    w = pd.read_csv(LIQ / "finra_otc_weekly.csv", parse_dates=["week_start"])
    w = w[w["week_start"].between("2022-01-01", "2024-12-31")]
    assert (w["week_start"].dt.weekday == 0).all()             # Monday keys, like FINRA's
    assert not w.duplicated(["symbol", "week_start"]).any()    # de-duplicated
    q = w.groupby("symbol")["off_exchange_share"].quantile([0.25, 0.75]).unstack()
    assert round(100 * q[0.25].min()) == 29 and round(100 * q[0.75].max()) == 43
    ats = w.groupby("symbol")["ats_share"].median()
    assert round(100 * ats.min()) == 14 and round(100 * ats.max()) == 22


def test_lit_share_and_auction_pool_arithmetic():
    s = summary_csv()
    lit = (1 - s["off_exchange_share_2022_24_median"]) * 100
    assert round(lit.min()) == 61 and round(lit.max()) == 68           # "~61-68%"
    # "~$18M/day MGM" = NYSE 10.52% x MGM median $ADV; "~$2M/day RRR" = Nasdaq ~10% x RRR
    assert round(0.1052 * s.loc["MGM", "adv_usd_2022_24_median"] / 1e6) == 18
    assert round(0.10 * s.loc["RRR", "adv_usd_2022_24_median"] / 1e6) == 2
    s9 = section(9)
    assert "$18M a day for MGM" in s9 and "$2M for RRR" in s9


def test_xnas_share_is_median_of_yearly_medians():
    pd = pytest.importorskip("pandas")
    c = pd.read_csv(ROOT / "data" / "databento_coverage.csv")
    c = c[c["symbol"].isin(["MGM", "WYNN", "RRR", "BYD"]) & c["year"].between(2022, 2024)]
    m = (100 * c.groupby("symbol")["median_rth_volume_share_vs_yf"].median()).round()
    assert m.to_dict() == {"BYD": 14, "MGM": 13, "RRR": 28, "WYNN": 26}


# ---- doc hygiene -----------------------------------------------------------
def test_doc_contains_no_databento_key():
    # Databento keys look like "db-" + 29 letters/digits; none may be pasted in the doc
    assert re.search(r"\bdb-[A-Za-z0-9]{20,}", doc_text()) is None


# ---- final-wave wording fixes (liquidity_finish job, 2026-10-03) -------------
def test_doc_finra_terms_sentence_is_attributed_to_individual_accounts():
    """The 'individual investors, researchers, etc. ... not intended for commercial purposes at this time' sentence
    is FINRA's description of its *Individual Accounts* (the account type that can hold a Public Credential), not a
    statement about 'public access' or about the datasets.  The doc used to attribute it wrongly (§1 and the §5 row)."""
    flat = re.sub(r"\s+", " ", doc_text())
    assert "Individual Accounts" in flat and "Public Credential" in flat
    terms = re.search(r"\*\*Terms of use, in brief\*\*.*?arXiv entries", flat, re.S).group(0)
    assert "Individual Accounts" in terms and "not a licence term of the datasets themselves" in terms
    row = re.sub(r"\s+", " ", table_row("api.finra.org/data/group/otcMarket/name/weeklySummary"))
    assert "Individual Accounts are intended for developers who want to begin exploring and testing" in row
    assert "It is not intended for commercial purposes at this time." in row
    assert 'public access is for "individual investors' not in row                  # the old, misattributed wording
    assert "FINRA's public API datasets are offered to" not in flat


def test_doc_cboe_row_says_total_consolidated_volume_and_xcis_is_documented():
    row = table_row("cboe.com/us/equities/market_share/")
    assert "of matched volume" not in re.sub(r'"of matched volume"', "", row)       # only inside the quoted correction note
    assert "share of **total consolidated volume**" in row
    x = table_row("XCIS.TRADESBBO")
    assert "NYSE National" in x and "no depth" in x and "2023-03-28" in x
