"""
check_links.py   --  JOB "links" (allowlist / HEAD-404 fixes: job "citation_tooling")

Owns ONLY: this file, results/tables/link_check.csv, results/link_check.md,
tests/test_check_links.py. Does not touch any other job's files. Reads other
files (docs/, notes/, src/, data/, results/) but never writes to them.

WHAT THIS DOES
1. Walks docs/**/*.md, notes/*.md, src/**/*.py, results/**/*.md and pulls every
   http(s) URL out of the raw text (so URLs in comments, docstrings and prose
   are all caught).
2. Walks data/*.csv, data/factors/*.csv and data/regime/*.csv and pulls URLs out of
   any column whose name contains "source", "url" or "citation" (e.g. source_url,
   source_publisher, citation, source).
3. De-duplicates (the same airport/FAA/NGCB URL is cited on dozens of rows --
   we only ever hit the network for it once) and checks each unique URL:
   browser User-Agent, HEAD first then GET fallback, 20s timeout, 2 retries on
   transient errors, at most 8 URLs in flight at once, >=0.5s between requests
   to the same domain. A HEAD answer of 404 (or 403/405/429/5xx) is never
   final: the GET is tried too, because some data APIs reject HEAD with 404 and
   serve GET with 200 (FINRA's metadata endpoint does), and the rescue is
   recorded in the "error" column of link_check.csv.
4. Classifies each result as ok / not_found / blocked_by_site / error /
   api_endpoint (an API's base/auth URL, correctly non-2xx when hit bare; an
   exact-URL allowlist plus a prefix allowlist, e.g. Databento's keyed
   hist.databento.com/v0/metadata.* calls, which answer 401 without a key) /
   skipped_template (placeholder URLs like ".../<year>/report.xml") /
   skipped_invalid (a regex-extraction artifact, not a real URL at all) /
   network_down (no connectivity at run time, see preflight below) --
   api_endpoint, skipped_template, skipped_invalid and network_down are never
   sent over the network. A connection reset/timeout under the browser UA is
   retried once with a plain UA before being called anything (some sites,
   e.g. FRED, block browser-looking UAs but answer a plain one fine; FRED is
   in PLAIN_UA_FIRST_DOMAINS and is asked with the plain UA straight away); if
   that still fails the same way, it's recorded as blocked_by_site, not error,
   unless the failure looks like a DNS/network problem rather than a block.
   A 2xx that was reached by redirecting to the site's own not-found page (final
   URL ends in /404, /not-found ...) is a "soft 404" and is reported as not_found.
   A URL written with a trailing ellipsis ("https://host/dir/...") is a pattern,
   so it is a skipped_template; a path cut off at a hyphen (".../income-and-")
   is a line-wrap artifact, so it is skipped_invalid.
4b. A BLOCKED verdict gets a second look (second_look) before it is called
   broken. A doi.org link is checked against the Crossref API (a registered DOI
   is ok; the publisher refusing scripts is not the DOI's fault). A URL in the
   dated VERIFIED_ELSEWHERE register (opened by another fetcher, or listed by a
   web search without being opened) is reported as verified_elsewhere /
   listed_in_search with what was seen. The register only ever replaces a
   blocked verdict: a genuine 404 on a later run is still reported.
5. For everything that isn't ok, asks the Wayback Machine availability API for
   a snapshot (through the same per-domain rate limiter as every other site)
   and records it as a suggested replacement. A failed lookup (e.g. archive.org
   itself rate-limiting us) is recorded as a lookup error, never silently
   treated as "no snapshot exists".
6. Writes results/tables/link_check.csv (one row per unique URL) and
   results/link_check.md (counts + a table of broken links to fix).

EFFICIENCY NOTES (so this job doesn't waste time or hammer sites)
- URLs are de-duplicated BEFORE any network call -- a URL cited from 50 CSV
  rows or 10 files costs exactly one request, not 50.
- Results are cached on disk (data/raw/web/link_check_cache.json, which is
  gitignored, like every other raw/ cache in this project) keyed by URL, with
  a timestamp. A re-run within --cache-ttl-hours (default 12) reuses the
  cached verdict instead of re-hitting the network, so re-running this script
  while iterating on the thesis doesn't recheck links that were just fine an
  hour ago. Pass --force to ignore the cache (use this for the final run).
- This is pure network I/O (no numpy/pandas-heavy math), so it doesn't touch
  the GPU/C++ compute budget other jobs are using -- the only resource it
  spends is polite, rate-limited network requests, bounded by --max-concurrent.
- A one-time preflight connectivity probe runs before the real job starts: if
  it fails, every cache-miss URL is recorded as network_down immediately
  instead of each one burning a full timeout x retries to discover the same
  thing (this machine's network has been seen to go down mid-run).

USAGE
    python -m src.check_links                  # normal run, uses the cache
    python -m src.check_links --force           # ignore cache, recheck everything
    python -m src.check_links --offline         # extract + report from cache only, no network
    python -m src.check_links --force --only docs/SOURCES.md docs/THESIS.md
                                                # recheck just these files; prints to the terminal and
                                                # leaves results/link_check.md and the CSV untouched
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import requests

from src.config import ROOT, RAW_WEB, RESULTS, TABLES

# ---------------------------------------------------------------- settings
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 "
    "(link-checker for a student research project; contact via repo)"
)
DEFAULT_TIMEOUT = 20.0
DEFAULT_RETRIES = 2
DEFAULT_MAX_CONCURRENT = 8
DEFAULT_DOMAIN_DELAY = 0.5          # seconds between requests to the same domain
DEFAULT_CACHE_TTL_HOURS = 12.0
CACHE_PATH = RAW_WEB / "link_check_cache.json"
WAYBACK_API = "https://archive.org/wayback/available"
WAYBACK_DOMAIN = urlparse(WAYBACK_API).netloc

# status codes that mean "the bot got blocked / throttled", not "the page is gone"
BLOCKED_CODES = {401, 403, 429}
NOT_FOUND_CODES = {404, 410}
# if HEAD gives us one of these, a plain GET sometimes succeeds (some servers
# only reject HEAD, or only rate-limit the first touch). 404 is in the list on
# purpose: some data APIs answer HEAD with 404 and GET with 200 -- confirmed
# live 2026-10-03 for FINRA's metadata endpoint
# (https://api.finra.org/metadata/group/otcMarket/name/weeklySummary: HEAD 404,
# GET 200) -- so a HEAD 404 is never believed until a GET also says 404. (410
# "Gone" is deliberate and stays final.)
HEAD_RETRY_CODES = {403, 404, 405, 429, 500, 501, 502, 503}

# Some citations are to an API's base/auth endpoint -- cited as documentation of
# where the data comes from, not as a page meant to load on its own. Hit bare with
# HEAD/GET they correctly return a non-2xx by design (a POST-only OAuth token
# endpoint -> 405; an API root with no resource path -> 404; a search endpoint with
# no query params -> 400). That is the endpoint working as intended, not a broken
# citation, so these are recognized by exact URL and reported as their own class
# instead of "not_found"/"error".
API_ENDPOINT_ALLOWLIST = {
    "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token":
        "OAuth token endpoint, POST-only -- a bare GET/HEAD correctly returns 405 "
        "(see TOKEN_URL in src/step0n_opensky_visits.py)",
    "https://opensky-network.org/api":
        "API root with no resource path -- correctly 404 "
        "(see API_BASE in src/step0n_opensky_visits.py, used as API_BASE + '/flights/...')",
    "https://web.archive.org/cdx/search/cdx":
        "CDX search API called with no query parameters -- correctly 400 "
        "(see src/step0p_lvcva.py; the real calls always add a 'url=' param)",
    "https://archive.org/wayback/available":
        "Wayback Machine availability API called with no 'url=' parameter (the real calls, "
        "WAYBACK_API in this file, always add one); it also answers 429 to a burst of "
        "lookups, which says nothing about the citation",
    "https://fred.stlouisfed.org/graph/fredgraph.csv":
        "FRED keyless CSV endpoint called with no 'id=' parameter -- correctly 404 "
        "(the real calls add id=<SERIES CODE>, see src/step0f_market_data.py)",
}
# The same idea for a whole family of endpoints, recognized by URL prefix. The
# prefix is written WITHOUT the "https://" scheme on purpose: this file is itself
# scanned for URLs (src/**/*.py), and a literal URL here would be extracted as a
# cut-off link and reported as broken. Matching ignores the scheme.
# Databento's historical API metadata calls (metadata.list_datasets,
# metadata.list_schemas, metadata.get_dataset_range, ...) are free but need the
# account's API key as HTTP Basic auth: with no key, HEAD answers 405 and GET
# answers 401 (confirmed live 2026-10-03). That is the key check working as
# designed, not a dead link. The thesis cites the list_datasets URL to show how
# the venue list was checked (docs/thesis_sections/execution_liquidity.md, [E6]).
API_ENDPOINT_PREFIX_ALLOWLIST = {
    "hist.databento.com/v0/metadata.":
        "Databento historical API metadata endpoint, needs the account's API key (HTTP Basic auth) -- "
        "a keyless request correctly returns 401 (HEAD gets 405); the call itself is free with a key "
        "(see docs/thesis_sections/execution_liquidity.md, [E6])",
}


def api_endpoint_note(url: str) -> str | None:
    """Why `url` is an API endpoint that correctly answers non-2xx when hit
    bare (the allowlist text), or None if it is not on either allowlist: an
    exact URL in API_ENDPOINT_ALLOWLIST, or a (scheme-less) prefix in
    API_ENDPOINT_PREFIX_ALLOWLIST."""
    if url in API_ENDPOINT_ALLOWLIST:
        return API_ENDPOINT_ALLOWLIST[url]
    without_scheme = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    for prefix, note in API_ENDPOINT_PREFIX_ALLOWLIST.items():
        if without_scheme.startswith(prefix):
            return note
    return None


# Sites that answer a script with 401/403 (bot defense) although the page is fine in a
# browser, and that cannot be asked a different way (sec.gov, for example, is asked with
# a declared User-Agent instead, see DOMAIN_USER_AGENTS, and is checked live). A
# "blocked_by_site" verdict means "this script could not tell", so for the links the
# thesis depends on we looked a second way and wrote down what we saw. An entry here only
# ever replaces a BLOCKED verdict -- a real 404 or a working 200 from the live check still
# wins, so a page that later disappears is still reported. Two kinds of evidence, kept
# apart on purpose:
#   "opened"        the exact URL was opened by a second, independent fetcher (the
#                   Claude Code WebFetch tool, or a PDF it saved) and the content read;
#   "search_listed" the exact URL (and a matching headline) is listed by a web search
#                   engine, but the page itself could not be opened by anything we have.
# Each value: (kind, date checked, what was seen).
VERIFIED_ELSEWHERE = {
    "https://www.finra.org/sites/default/files/2019-11/OTC-transparency-website-user-guide-v6.pdf":
        ("opened", "2026-10-03",
         "42-page PDF 'OTC Transparency (ATS and Non-ATS) Data Website User Guide', October 31, 2019, Version 6 "
         "(Cloudflare refuses this script; the PDF came through the second fetcher)"),
    "https://www.carsonnow.org/03/17/2020/nevada-governor-order-statewide-closure-non-essential-businesses-including-casinos":
        ("opened", "2026-10-03",
         "article 'Nevada governor orders statewide closure of non-essential businesses, including casinos, following in "
         "footsteps of other states', Tuesday March 17, 2020 (WordPress.com answers this script with HTTP 429; the article "
         "came through the second fetcher)"),
    "https://www.bloomberg.com/news/articles/2026-02-26/caesars-casino-chain-draw-buyout-interest-from-fertitta-ft-says":
        ("search_listed", "2026-10-03",
         "listed by a web search at this exact URL under the headline 'Caesars Casino Chain Draws Buyout Interest "
         "From Fertitta, Report Says' (Feb 26, 2026); the page itself answers 403 to every fetcher we have"),
    "https://www.bloomberg.com/news/articles/2024-02-02/us-consumer-sentiment-increases-sharply-at-start-of-2024":
        ("search_listed", "2026-10-03",
         "listed by a web search at this exact URL under the headline 'US Consumer Sentiment Increases Sharply at "
         "Start of 2024 - Bloomberg' (Feb 2, 2024); the page itself answers 403 to every fetcher we have"),
    "https://www.bloomberg.com/news/articles/2026-09-24/mgm-resorts-is-discussing-making-a-bid-for-people-wsj":
        ("search_listed", "2026-10-03",
         "listed by a web search at this exact URL under the headline 'MGM Resorts Is Discussing Making a Bid for "
         "People: WSJ - Bloomberg'; the page itself answers 403 to every fetcher we have"),
}
VERIFIED_ELSEWHERE_CLASS = {"opened": "verified_elsewhere", "search_listed": "listed_in_search"}

# doi.org links go to publishers (Wiley, ACM, APS, T&F ...) that answer scripts with
# 403. The DOI itself can still be checked: Crossref, the DOI registration agency
# for nearly all journal articles, serves its record through an open API.
CROSSREF_API = "https://api.crossref.org/works/"
CROSSREF_DOMAIN = urlparse(CROSSREF_API).netloc
DOI_HOSTS = {"doi.org", "www.doi.org", "dx.doi.org"}


def doi_from_url(url: str) -> str | None:
    """'10.1103/PhysRevX.1.021006' for 'https://doi.org/10.1103/PhysRevX.1.021006',
    or None if `url` is not a doi.org link to a DOI."""
    parsed = urlparse(url)
    if parsed.netloc.lower() in DOI_HOSTS and parsed.path.startswith("/10."):
        return unquote(parsed.path[1:])
    return None

# Connection resets/timeouts under a browser User-Agent that persist even with a
# plain, non-browser one are a strong bot-defense signal, not evidence of a dead
# link -- but a DNS/route failure (the machine has no network, or the hostname
# genuinely doesn't resolve) looks identical at the exception-type level and must
# NOT be reported as "the site is blocking us". Distinguish by message content;
# requests/urllib3 always name the resolver failure explicitly.
_DNS_FAILURE_HINTS = (
    "nameresolutionerror", "getaddrinfo failed", "name or service not known",
    "no address associated", "temporary failure in name resolution",
)


def _looks_like_dns_failure(exc: Exception) -> bool:
    return any(h in str(exc).lower() for h in _DNS_FAILURE_HINTS)


def _looks_like_bot_defence(exc: Exception | None) -> bool:
    """A reset or a timeout. Not a host name that does not resolve, not a refused connection (nothing listens there) and
    not a bad TLS certificate: requests reports those as ConnectionError too."""
    return (isinstance(exc, (requests.ConnectionError, requests.Timeout)) and not isinstance(exc, requests.exceptions.SSLError)
            and not _looks_like_dns_failure(exc) and "refused" not in str(exc).lower())


# Confirmed live (2026-10-03 review): FRED resets/times out every request carrying
# a browser-looking User-Agent, but answers a plain http-library UA with a normal
# 200 -- a bot-defense rule keyed on the UA string, not the resource being down.
PLAIN_USER_AGENT = "python-requests/2.32"
# Hosts where that is known, so the plain UA is sent FIRST. Re-confirmed live
# 2026-10-03 with curl: fred.stlouisfed.org answered the plain UA in 0.2 s (HTTP
# 200) and let the browser UA hang until the 12 s timeout. Trying the browser UA
# first cost about two minutes per FRED URL (20 s timeout x 3 attempts, for HEAD and
# again for GET) and stalled a whole-project run for ~7 minutes on the 24 FRED links.
#
# sec.gov is the opposite case: it answers every browser-looking or plain UA with 403
# ("undeclared automated tool") and serves a script that DECLARES itself. SEC's fair-
# access policy asks scripts to identify themselves with a name and a contact; this
# project's convention (src/step3b_finra_otc_volume.py, src/step0y_online_exposure.py,
# docs/data/liquidity_sources.md section 1) is the project name plus a PLACEHOLDER contact,
# because no personal address may be sent to a third party. Confirmed live 2026-10-03:
# HEAD with this string gave HTTP 200 for the SEC pages the thesis cites, 403 without it.
# Replace the placeholder with a real contact address if the owner wants one on record.
# (Politeness: the per-domain limiter keeps requests to sec.gov >= 0.5 s apart; the SEC
# limit is 10 requests per second.)
SEC_USER_AGENT = "casino-jets-thesis research (contact@example.org)"
DOMAIN_USER_AGENTS = {
    "fred.stlouisfed.org": PLAIN_USER_AGENT,
    "alfred.stlouisfed.org": PLAIN_USER_AGENT,       # same St. Louis Fed filter: browser UA reset, plain UA HTTP 200
    "www.sec.gov": SEC_USER_AGENT,
    "sec.gov": SEC_USER_AGENT,
    "data.sec.gov": SEC_USER_AGENT,
}
PLAIN_UA_FIRST_DOMAINS = {d for d, ua in DOMAIN_USER_AGENTS.items() if ua == PLAIN_USER_AGENT}

# ---------------------------------------------------------------- what to scan
TEXT_GLOBS = [
    ("docs", "**/*.md"),
    ("notes", "*.md"),
    ("src", "**/*.py"),
    ("results", "**/*.md"),
]
CSV_GLOBS = [
    ("data", "*.csv"),
    ("data/factors", "*.csv"),
    # the regime / online-exposure tables (decisions D38, D39) carry one source URL per fact:
    # NGCB notices and news for the COVID timeline, SEC filings and company releases for the online share
    ("data/regime", "*.csv"),
]
URL_COLUMN_KEYWORDS = ("source", "url", "citation")

# a URL is matched greedily then trimmed of characters that are almost always
# trailing punctuation/markdown, not part of the URL itself. Backtick is
# excluded from the match entirely because docs/THESIS.md cites URLs inside
# markdown inline-code spans (`https://...`) -- without this a huge fraction
# of citations would get a bogus trailing backtick baked into the "URL" and
# fail with a wrong status code for an otherwise-fine link.
#
# '<' and '>' are excluded from the main run of characters (so a markdown
# auto-link "<https://example.com>" still extracts cleanly), BUT a short
# bracketed token right in the middle of a URL -- "<year>", "<CODE>", "<id>" --
# is a placeholder, not markup, and real citations in this repo use exactly
# this pattern (e.g. ".../PressRelease<year>/<Month><year>.pdf"). Without the
# second alternative below, the match stops dead at the first '<', the rest of
# the placeholder is silently dropped, and the truncated stub (e.g.
# ".../PressRelease") gets reported as a broken link instead of being
# recognized by is_template_url() as the placeholder it is.
# The match also ends at "](": in a markdown link "[https://a](https://a)" two URLs stand side by side.
URL_RE = re.compile(r"https?://(?:[^\s<>\"'\\`\]]|\](?!\()|<[^\s<>\"'\\`]{0,40}>)+")
TRAILING_CHARS = ".,;:!?)]}>\"'`*"
# A key in a URL must reach neither the report files nor another server: its value is replaced by a placeholder, so the
# URL is listed as skipped (is_template_url) and never requested.
SECRET_PARAM_RE = re.compile(r"([?&](?:[a-z]+[_-])*(?:key|apikey|token|secret|password|passwd|pwd|auth|sig|signature)=)[^&#\s<>]+", re.IGNORECASE)
# closing punctuation in TRAILING_CHARS that should NOT be stripped when it
# balances an opener earlier in the URL -- e.g. a Wikipedia disambiguation
# link ".../Foo_(bar)", or a placeholder like "...id=<CODE>" (see URL_RE above).
_CLOSER_TO_OPENER = {")": "(", "]": "[", "}": "{", ">": "<"}


def normalize_url(raw: str) -> str:
    """Strip markdown/prose punctuation that regex greediness sweeps up, e.g. a
    URL inside `[link text](URL).` picks up a trailing ').'. A trailing closer
    is only stripped when it is an unmatched extra one -- a URL that
    legitimately ends in a balanced bracket/paren is left alone."""
    url = raw.strip()
    while url and url[-1] in TRAILING_CHARS:
        closer = url[-1]
        opener = _CLOSER_TO_OPENER.get(closer)
        if opener and url.count(closer) <= url.count(opener):
            break
        url = url[:-1]
    return url


def is_template_url(url: str) -> bool:
    """True for placeholder URLs like '.../<year>/x.xml' or '.../{month}/x' --
    real citations in this repo sometimes keep the pattern, not a fetchable link."""
    return bool(re.search(r"[<>{}]", url))


# A URL written with a trailing ellipsis, "https://host/dir/..." or with the one-
# character "…", is a pattern ("one URL per quarter, see the table"), not a link.
ELLIPSIS_TAIL_RE = re.compile(r"(?:\.\.\.|…)+[)\]}>\"'`,;:!?]*$")


def url_from_match(raw: str) -> str:
    """normalize_url(raw), except that an elided URL (trailing "..." or "…")
    that still has a host gets the placeholder suffix "<...>", so it is reported
    as a skipped placeholder instead of a cut-off link that 'fails'. A bare
    "https://..." has no host and stays an extraction artifact (skipped_invalid).
    The value of a key, token or password in the query is replaced by "<redacted>"."""
    stripped = SECRET_PARAM_RE.sub(r"\1<redacted>", raw.strip())
    core = ELLIPSIS_TAIL_RE.sub("", stripped)
    url = normalize_url(core)
    if core != stripped and urlparse(url).netloc:
        return url + "<...>"
    return normalize_url(stripped) if core == stripped else url


def is_checkable_url(url: str) -> bool:
    """False for things the regex scooped up that were never a real URL to
    begin with -- an empty host (a commented-out example like "https://...",
    where trailing-dot stripping leaves bare "https://"), a single-label
    host with no dot (e.g. "https://assets" from a URL string that was split
    across two source lines), or a path that stops at a hyphen (a URL cut at
    the end of a line, e.g. ".../personal-income-and-"). Hitting the network
    for these would just waste a request on a guaranteed failure."""
    parsed = urlparse(url)
    netloc = parsed.netloc
    if not netloc:
        return False
    if parsed.path.endswith("-"):
        return False
    host = netloc.split("@")[-1].split(":")[0]
    return host == "localhost" or "." in host


# ---------------------------------------------------------------- extraction
@dataclass
class Hit:
    url: str
    location: str  # "relative/path:line_or_row"


# this script's own output -- never treat our own generated report as a
# citation to validate, or every run would re-scan (and re-hit the network
# for) the Wayback suggestion links it just wrote on the previous run.
SELF_OUTPUT_FILES = {(RESULTS / "link_check.md").resolve()}


def find_text_files() -> list[Path]:
    files: list[Path] = []
    for base, pattern in TEXT_GLOBS:
        d = ROOT / base
        if d.exists():
            files.extend(
                p for p in sorted(d.glob(pattern)) if p.resolve() not in SELF_OUTPUT_FILES
            )
    return files


def find_csv_files() -> list[Path]:
    files: list[Path] = []
    for base, pattern in CSV_GLOBS:
        d = ROOT / base
        if d.exists():
            files.extend(sorted(d.glob(pattern)))
    return files


def _rel(path: Path) -> str:
    """Path relative to ROOT for a readable where_found; falls back to the
    plain path when it isn't under ROOT (e.g. a test's tmp_path fixture)."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def extract_from_text(path: Path) -> list[Hit]:
    """Regex over the raw file text, line by line, so comments/docstrings/prose
    URLs are all caught and we can report a line number."""
    hits: list[Hit] = []
    rel = _rel(path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return hits
    for lineno, line in enumerate(lines, start=1):
        for m in URL_RE.finditer(line):
            url = url_from_match(m.group(0))
            if url:
                hits.append(Hit(url=url, location=f"{rel}:{lineno}"))
    return hits


def extract_from_csv(path: Path) -> list[Hit]:
    """Scan columns whose header contains source/url/citation for http(s) URLs.
    Row number reported is the CSV data row (1 = first row after the header),
    which is the closest sensible analogue to a "line" for tabular data."""
    hits: list[Hit] = []
    rel = _rel(path)
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return hits
            url_cols = [c for c in reader.fieldnames if any(k in c.lower() for k in URL_COLUMN_KEYWORDS)]
            if not url_cols:
                return hits
            for row_idx, row in enumerate(reader, start=1):
                for col in url_cols:
                    val = row.get(col) or ""
                    for m in URL_RE.finditer(val):
                        url = url_from_match(m.group(0))
                        if url:
                            hits.append(Hit(url=url, location=f"{rel}:row{row_idx}({col})"))
    except OSError:
        return hits
    return hits


def collect_all_hits(
    text_files: list[Path] | None = None, csv_files: list[Path] | None = None
) -> dict[str, list[str]]:
    """Returns {url: [where_found, ...]} de-duplicated and sorted. With no
    arguments it searches the whole project (find_text_files / find_csv_files);
    pass explicit lists to scan only those files (the --only option)."""
    if text_files is None:
        text_files = find_text_files()
    if csv_files is None:
        csv_files = find_csv_files()
    by_url: dict[str, set[str]] = {}
    for path in text_files:
        for hit in extract_from_text(path):
            by_url.setdefault(hit.url, set()).add(hit.location)
    for path in csv_files:
        for hit in extract_from_csv(path):
            by_url.setdefault(hit.url, set()).add(hit.location)
    return {url: sorted(locs) for url, locs in sorted(by_url.items())}


def resolve_only_files(names: list[str]) -> tuple[list[Path], list[Path]]:
    """Turn the --only file names into (text_files, csv_files). A relative name
    is taken from the project root; a .csv is scanned by its source/url/citation
    columns, anything else as plain text. A missing file raises FileNotFoundError
    so a typo is an error, not an empty (and falsely clean) report."""
    text_files: list[Path] = []
    csv_files: list[Path] = []
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"--only: {name} is not a file (looked for {path})")
        (csv_files if path.suffix.lower() == ".csv" else text_files).append(path)
    return text_files, csv_files


# ---------------------------------------------------------------- rate limiting
class DomainRateLimiter:
    """Guarantees >= delay seconds between requests that hit the same netloc,
    while letting different domains run concurrently."""

    def __init__(self, delay: float):
        self.delay = delay
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}

    def wait(self, domain: str) -> None:
        with self._lock:
            now = time.monotonic()
            last = self._last.get(domain)
            sleep_for = 0.0
            if last is not None:
                sleep_for = max(0.0, (last + self.delay) - now)
            self._last[domain] = now + sleep_for
        if sleep_for > 0:
            time.sleep(sleep_for)


# ---------------------------------------------------------------- checking
@dataclass
class CheckResult:
    url: str
    status_code: object = None
    final_url: str = ""
    ok: object = None  # True / False / None (None = not checked, e.g. template)
    classification: str = "error"
    error: str = ""
    checked_at_utc: str = ""
    wayback_available: bool = False
    wayback_snapshot_url: str = ""
    wayback_lookup_error: str = ""


# A "soft 404": the server answers 200 but has redirected a dead address to its own
# not-found page (found 2026-10-03: Boyd Gaming's newsroom URL for the FanDuel sale
# ends up at https://www.boydgaming.com/404 with status 200). The final path segment
# is exactly "404", "not-found", "page-not-found" or "error-404" (optionally .html/.aspx/.php).
SOFT_404_PATH_RE = re.compile(r"(?:^|/)(?:404|not-?found|page-?not-?found|error-?404)(?:\.html?|\.aspx?|\.php)?/?$", re.IGNORECASE)


def looks_like_soft_404(requested_url: str, final_url: str) -> bool:
    """True when following redirects moved `requested_url` to a not-found page that
    it did not ask for (so a page that really is called /404 is not flagged)."""
    if not final_url or final_url == requested_url:
        return False
    return bool(SOFT_404_PATH_RE.search(urlparse(final_url).path)) and not SOFT_404_PATH_RE.search(urlparse(requested_url).path)


def classify(status_code, exc: Exception | None) -> tuple[bool, str, str]:
    if exc is not None:
        return False, "error", f"{type(exc).__name__}: {exc}"
    if status_code is None:
        return False, "error", "no response"
    if 200 <= status_code < 400:
        return True, "ok", ""
    if status_code in BLOCKED_CODES:
        return False, "blocked_by_site", f"HTTP {status_code}"
    if status_code in NOT_FOUND_CODES:
        return False, "not_found", f"HTTP {status_code}"
    return False, "error", f"HTTP {status_code}"


def _one_request(session: requests.Session, method: str, url: str, timeout: float, user_agent: str | None = None):
    fn = session.head if method == "HEAD" else session.get
    kwargs = dict(timeout=timeout, allow_redirects=True, stream=(method == "GET"))
    if user_agent is not None:
        # per-call header, NOT session.headers -- the session is shared across
        # every worker thread, so mutating it here would race with concurrent
        # requests for other URLs. requests merges a per-call header over the
        # session default for that one call only.
        kwargs["headers"] = {"User-Agent": user_agent}
    # GET without streaming the whole body: close the connection once headers
    # are in, we only need the status code / final URL, not the page content.
    return fn(url, **kwargs)


def crossref_title(
    session: requests.Session,
    doi: str,
    rate_limiter: DomainRateLimiter,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[bool, str, str]:
    """Ask Crossref whether `doi` is a registered DOI. Returns (found, title,
    lookup_error): found=True with the work's title when Crossref has a record;
    found=False with lookup_error "" when Crossref answers 404 (no such DOI); and
    found=False with the error text when the lookup itself failed. Never raises."""
    rate_limiter.wait(CROSSREF_DOMAIN)
    try:
        resp = session.get(CROSSREF_API + quote(doi, safe="/()<>:;"), timeout=timeout)
        if resp.status_code == 404:
            return False, "", ""
        resp.raise_for_status()
        titles = (resp.json().get("message") or {}).get("title") or []
        return True, (titles[0] if titles else ""), ""
    except (requests.RequestException, ValueError) as e:
        return False, "", f"{type(e).__name__}: {e}"


def second_look(
    session: requests.Session,
    result: CheckResult,
    rate_limiter: DomainRateLimiter,
    timeout: float = DEFAULT_TIMEOUT,
) -> CheckResult:
    """Give a BLOCKED live check a second look before it is called broken.
    (1) A doi.org link the publisher refused: ask Crossref; a registered DOI is
        reported ok, with the Crossref title in the note, because the DOI is real
        and the publisher's bot defense is the only thing that failed.
    (2) A URL in VERIFIED_ELSEWHERE (opened or search-listed by another route,
        written down with its date) is reported under its own class.
    Anything that is not a plain "blocked_by_site" -- a real 404, a DNS failure, a
    working 200 -- is returned untouched, so a page that disappears is still caught."""
    if result.classification != "blocked_by_site":
        return result
    doi = doi_from_url(result.url)
    if doi is not None:
        found, title, lookup_error = crossref_title(session, doi, rate_limiter, timeout)
        if found:
            result.ok = True
            result.classification = "ok"
            result.error = (f"doi.org answered the script with {result.status_code or 'a refusal'} (publisher bot "
                            f"defense); the DOI is registered per the Crossref API: \"{title}\"")
            return result
        if not lookup_error:
            result.error += "; Crossref has no record of this DOI (HTTP 404) -- check the DOI"
        return result
    entry = VERIFIED_ELSEWHERE.get(result.url)
    if entry is not None:
        kind, date, seen = entry
        result.ok = None
        result.classification = VERIFIED_ELSEWHERE_CLASS[kind]
        result.error = f"live check: {result.error}. Checked another way on {date} ({kind}): {seen}"
    return result


def check_url(
    session: requests.Session,
    url: str,
    rate_limiter: DomainRateLimiter,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> CheckResult:
    """Live check of one URL (_live_check), then a second look at a blocked
    verdict (second_look): the Crossref lookup for doi.org links and the
    VERIFIED_ELSEWHERE register."""
    result = _live_check(session, url, rate_limiter, timeout, retries)
    return second_look(session, result, rate_limiter, timeout)


def _live_check(
    session: requests.Session,
    url: str,
    rate_limiter: DomainRateLimiter,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> CheckResult:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    allowlist_note = api_endpoint_note(url)
    if allowlist_note is not None:
        return CheckResult(
            url=url, ok=None, classification="api_endpoint",
            error=allowlist_note,
            checked_at_utc=now,
        )
    if is_template_url(url):
        return CheckResult(
            url=url, ok=None, classification="skipped_template",
            error="placeholder URL (contains <...> / {...}), not a real link to check",
            checked_at_utc=now,
        )
    if not is_checkable_url(url):
        return CheckResult(
            url=url, ok=None, classification="skipped_invalid",
            error="not a real, resolvable URL (empty or dot-less host, or a path cut off "
                  "at a hyphen) -- likely a regex-extraction artifact, e.g. a commented-out "
                  "placeholder or a URL string split across two source lines",
            checked_at_utc=now,
        )

    domain = urlparse(url).netloc
    last_exc: Exception | None = None
    status_code = None
    final_url = url
    method_used = "HEAD"
    head_status = None   # what HEAD answered, kept so a HEAD-404 / GET-200 rescue can be recorded
    # per-call UA for the first pass: a host-specific one (plain for FRED, declared for sec.gov) or the session's
    first_ua = DOMAIN_USER_AGENTS.get(domain.lower())

    for method in ("HEAD", "GET"):
        attempts = retries + 1
        for attempt in range(attempts):
            rate_limiter.wait(domain)
            try:
                resp = _one_request(session, method, url, timeout, user_agent=first_ua)
                status_code = resp.status_code
                final_url = resp.url
                resp.close()
                last_exc = None
                break
            except (requests.ConnectionError, requests.Timeout) as e:
                last_exc = e
                if attempt < attempts - 1:
                    time.sleep(1.0 * (attempt + 1))  # 1s, then 2s backoff
                continue
            except requests.RequestException as e:
                last_exc = e
                break
        method_used = method
        if method == "HEAD" and last_exc is None:
            head_status = status_code
        if last_exc is None and status_code is not None and status_code not in HEAD_RETRY_CODES:
            break
        if method == "HEAD" and (last_exc is not None or status_code in HEAD_RETRY_CODES):
            continue  # fall through to GET
        break

    if first_ua is not None and status_code is None and _looks_like_bot_defence(last_exc):
        # This host was already asked with its own UA (DOMAIN_USER_AGENTS), so there is
        # no other UA left to try: reset/timeout under it is bot defense.
        return CheckResult(
            url=url, status_code=None, final_url=final_url, ok=False,
            classification="blocked_by_site",
            error=f"{type(last_exc).__name__}: connection reset/timeout under the User-Agent "
                  "this host is asked with -- treated as bot defense, not a dead link",
            checked_at_utc=now,
        )
    if first_ua is None and status_code is None and _looks_like_bot_defence(last_exc):
        # Browser UA got a connection reset/timeout on both HEAD and GET -- retry
        # once with a plain, non-browser UA before giving up (confirmed pattern:
        # FRED). This one retry also goes through the rate limiter: it's still a
        # request to the same domain.
        rate_limiter.wait(domain)
        try:
            resp = _one_request(session, "GET", url, timeout, user_agent=PLAIN_USER_AGENT)
            status_code = resp.status_code
            final_url = resp.url
            resp.close()
            last_exc = None
            method_used = "GET (plain UA)"
        except (requests.ConnectionError, requests.Timeout) as e2:
            last_exc = e2
            if _looks_like_bot_defence(e2):
                # Still can't get through even without a browser-looking UA, and
                # it's not a DNS/network problem -- that's the site's bot defense,
                # not a dead link.
                return CheckResult(
                    url=url, status_code=None, final_url=final_url, ok=False,
                    classification="blocked_by_site",
                    error=f"{type(e2).__name__}: connection reset/timeout under both a "
                          "browser and a plain User-Agent -- treated as bot defense, not "
                          "a dead link",
                    checked_at_utc=now,
                )
            # else: DNS, refused connection or bad certificate -- fall through to classify() as "error"
        except requests.RequestException as e2:
            last_exc = e2

    if last_exc is not None and status_code in BLOCKED_CODES:
        # A clean "blocked" status from an earlier attempt (e.g. HEAD -> 429) is a
        # more useful verdict than a connection failure on the GET retry that
        # followed it -- a site that already told us it's blocking bots and then
        # refuses the follow-up outright is still "blocked", not a fresh, unrelated
        # error.
        return CheckResult(
            url=url, status_code=status_code, final_url=final_url, ok=False,
            classification="blocked_by_site",
            error=f"HTTP {status_code}, then {type(last_exc).__name__} on the retry",
            checked_at_utc=now,
        )

    ok, classification, error = classify(status_code, last_exc)
    if ok and looks_like_soft_404(url, final_url):
        ok, classification = False, "not_found"
        error = f"soft 404: the server answered {status_code} but redirected to its not-found page {final_url}"
    elif ok and head_status == 404:
        # The endpoint refuses HEAD ("not found") but serves GET (FINRA's metadata
        # URL does exactly this). Counted as ok; the note keeps that visible in
        # results/tables/link_check.csv instead of hiding the rescue.
        error = f"HEAD returned {head_status} but GET returned {status_code} (endpoint rejects HEAD); counted as ok"
    return CheckResult(
        url=url,
        status_code=status_code,
        final_url=final_url,
        ok=ok,
        classification=classification,
        error=error if error else ("" if ok else f"failed via {method_used}"),
        checked_at_utc=now,
    )


def wayback_snapshot(
    session: requests.Session,
    url: str,
    rate_limiter: DomainRateLimiter,
    domain: str = WAYBACK_DOMAIN,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[bool, str, str]:
    """Query the Wayback availability API for a broken URL. Returns
    (available, snapshot_url, lookup_error). Never raises -- a failure here just
    means no suggested replacement, not a crash of the whole run. lookup_error is
    "" whenever the API call itself completed (whether or not a snapshot was
    found) and is only set when the lookup couldn't be completed at all (e.g.
    archive.org rate-limited us with 429) -- that must be reported as "the lookup
    failed, retry it", not silently treated as "no snapshot exists"."""
    rate_limiter.wait(domain)  # archive.org gets the same per-domain spacing as
                                # every other site -- a pool of workers all doing
                                # Wayback lookups at once is not "polite".
    try:
        resp = session.get(WAYBACK_API, params={"url": url}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        snap = (data.get("archived_snapshots") or {}).get("closest") or {}
        if snap.get("available"):
            return True, snap.get("url", ""), ""
        return False, "", ""
    except (requests.RequestException, ValueError) as e:
        return False, "", f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- cache
def load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def cache_is_fresh(entry: dict, ttl_hours: float) -> bool:
    try:
        checked = datetime.fromisoformat(entry["checked_at_utc"])
    except (KeyError, ValueError):
        return False
    if checked.tzinfo is None:
        checked = checked.replace(tzinfo=timezone.utc)
    age_hours = (datetime.now(timezone.utc) - checked).total_seconds() / 3600.0
    return age_hours < ttl_hours


def preflight_network_check(timeout: float = 5.0) -> bool:
    """Cheap connectivity probe run once before the real job. If the machine has
    no network at all, every one of several hundred URLs would otherwise have to
    time out individually (seconds each, x retries) before that becomes obvious --
    this costs a couple of seconds and saves all of that. Tries a couple of
    well-known, almost-never-down hosts (one of them is the Wayback host itself)
    and succeeds if any answers at all, so a single flaky DNS answer doesn't
    produce a false "network is down"."""
    probe_session = requests.Session()
    probe_session.headers.update({"User-Agent": USER_AGENT})
    for host in ("https://www.google.com", "https://archive.org"):
        try:
            probe_session.head(host, timeout=timeout, allow_redirects=True)
            return True
        except requests.RequestException:
            continue
    return False


# ---------------------------------------------------------------- orchestration
def run_checks(
    urls: list[str],
    max_concurrent: int,
    timeout: float,
    retries: int,
    domain_delay: float,
    cache: dict,
    ttl_hours: float,
    force: bool,
    offline: bool,
    network_available: bool = True,
) -> dict[str, CheckResult]:
    results: dict[str, CheckResult] = {}
    to_check: list[str] = []
    for url in urls:
        cached = cache.get(url)
        if cached and (offline or (not force and cache_is_fresh(cached, ttl_hours))):
            results[url] = CheckResult(**cached)
        elif offline:
            # offline + no cache entry: report as not-checked rather than guessing
            results[url] = CheckResult(url=url, classification="not_checked", error="offline run, no cached result")
        elif not network_available:
            # The preflight probe found no connectivity: don't burn a timeout x
            # retries on every single cache-miss URL just to learn that again.
            results[url] = CheckResult(
                url=url, classification="network_down",
                error="preflight connectivity probe failed before this run started -- "
                      "not attempted; re-run once the network is back",
                checked_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        else:
            to_check.append(url)

    if to_check:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        limiter = DomainRateLimiter(domain_delay)
        with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
            futures = {
                pool.submit(check_url, session, url, limiter, timeout, retries): url
                for url in to_check
            }
            for fut in as_completed(futures):
                url = futures[fut]
                try:
                    results[url] = fut.result()
                except Exception as e:  # noqa: BLE001 - never let one bad URL kill the run
                    results[url] = CheckResult(
                        url=url, classification="error", error=f"{type(e).__name__}: {e}",
                        checked_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    )
                # Save after every URL, not just at the end: this is a long-running,
                # best-effort network job over someone else's servers (FRED/SEC/etc.
                # can reset a connection or rate-limit us) -- if the run gets cut off
                # partway through, nothing already checked should have to be re-done.
                cache[url] = results[url].__dict__.copy()
                save_cache(cache)

        # Wayback lookups only for genuinely broken links (not templates, not ok).
        broken = [u for u in to_check if results[u].ok is False]
        if broken:
            with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
                # same DomainRateLimiter instance as the main checks above, so the
                # up-to-max_concurrent workers here still serialize to >= domain_delay
                # seconds apart for archive.org, instead of all hitting it at once.
                wb_futures = {
                    pool.submit(wayback_snapshot, session, u, limiter, WAYBACK_DOMAIN, timeout): u
                    for u in broken
                }
                for fut in as_completed(wb_futures):
                    url = wb_futures[fut]
                    available, snap, lookup_error = fut.result()
                    results[url].wayback_available = available
                    results[url].wayback_snapshot_url = snap
                    results[url].wayback_lookup_error = lookup_error
                    cache[url] = results[url].__dict__.copy()
                    save_cache(cache)

    return results


# ---------------------------------------------------------------- output
def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "url", "where_found", "status_code", "final_url", "ok", "classification",
        "error", "checked_at_utc", "wayback_available", "wayback_snapshot_url",
        "wayback_lookup_error",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_markdown(rows: list[dict], path: Path, n_files_scanned: int) -> None:
    total = len(rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1

    lines = []
    lines.append("# Link check")
    lines.append("")
    lines.append(f"Generated by `src/check_links.py` at {datetime.now(timezone.utc).isoformat(timespec='seconds')}.")
    lines.append("")
    lines.append(
        f"Scanned {n_files_scanned} source files (docs/, notes/, src/, results/) plus every "
        "source/url/citation column in data/*.csv, data/factors/*.csv and data/regime/*.csv, and found "
        f"**{total} unique URLs**."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| classification | count |")
    lines.append("|---|---|")
    for key in (
        "ok", "not_found", "blocked_by_site", "error", "verified_elsewhere", "listed_in_search",
        "api_endpoint", "skipped_template", "skipped_invalid", "network_down", "not_checked",
    ):
        if key in counts:
            lines.append(f"| {key} | {counts.pop(key)} |")
    for key, n in sorted(counts.items()):
        lines.append(f"| {key} | {n} |")
    lines.append("")

    broken = [r for r in rows if r["classification"] in ("not_found", "blocked_by_site", "error")]
    lines.append(f"## Broken links ({len(broken)})")
    lines.append("")
    if not broken:
        lines.append("None. Every checked URL resolved.")
    else:
        lines.append("| url | status | classification | where found | suggested replacement |")
        lines.append("|---|---|---|---|---|")
        for r in sorted(broken, key=lambda r: (r["classification"], r["url"])):
            where = r["where_found"]
            if len(where) > 120:
                where = where[:117] + "..."
            if r.get("wayback_available"):
                suggestion = f"[Wayback snapshot]({r['wayback_snapshot_url']})"
            elif r.get("wayback_lookup_error"):
                # The Wayback lookup itself failed (e.g. archive.org rate-limited
                # us) -- this is NOT the same as "no snapshot exists" and must not
                # be presented as a reviewed, no-snapshot verdict.
                suggestion = f"Wayback lookup failed ({r['wayback_lookup_error']}) -- retry, not reviewed"
            else:
                suggestion = "no Wayback snapshot found -- needs manual review"
            status = r["status_code"] or r["error"] or "?"
            lines.append(f"| {r['url']} | {status} | {r['classification']} | {where} | {suggestion} |")
    lines.append("")

    elsewhere = [r for r in rows if r["classification"] in ("verified_elsewhere", "listed_in_search")]
    if elsewhere:
        lines.append(f"## Blocked to this script, checked another way ({len(elsewhere)})")
        lines.append("")
        lines.append(
            "These sites answer a script with 401/403 (bot defense) although the page is fine in a "
            "browser, so this script alone cannot say the link works. Each was looked at a second way "
            "on the date given and what was seen is recorded (VERIFIED_ELSEWHERE in `src/check_links.py`). "
            "**verified_elsewhere** = the exact URL was opened by a second fetcher and read; "
            "**listed_in_search** = the exact URL and headline are listed by a web search engine but the "
            "page itself could not be opened by anything available, which is weaker evidence. A genuine "
            "404 on a later run would still be reported as broken."
        )
        lines.append("")
        lines.append("| url | class | live check and second look | where found |")
        lines.append("|---|---|---|---|")
        for r in sorted(elsewhere, key=lambda r: (r["classification"], r["url"])):
            where = r["where_found"]
            if len(where) > 120:
                where = where[:117] + "..."
            note = str(r["error"]).replace("|", "/")
            lines.append(f"| {r['url']} | {r['classification']} | {note} | {where} |")
        lines.append("")

    templated = [r for r in rows if r["classification"] == "skipped_template"]
    if templated:
        lines.append(f"## Skipped placeholder URLs ({len(templated)})")
        lines.append("")
        lines.append(
            "These contain a template placeholder (e.g. `<year>`) and are not real, checkable links "
            "-- they describe a URL pattern used by code that fills in the placeholder at run time."
        )
        lines.append("")
        for r in templated:
            lines.append(f"- `{r['url']}` ({r['where_found']})")
        lines.append("")

    api_endpoints = [r for r in rows if r["classification"] == "api_endpoint"]
    if api_endpoints:
        lines.append(f"## API base/auth endpoints, cited but not loadable on their own ({len(api_endpoints)})")
        lines.append("")
        lines.append(
            "These are an API's base or auth URL, cited as documentation of where the data "
            "comes from. Hit bare, they correctly return a non-2xx by design (not a broken link)."
        )
        lines.append("")
        for r in api_endpoints:
            lines.append(f"- `{r['url']}` -- {r['error']} ({r['where_found']})")
        lines.append("")

    network_down = [r for r in rows if r["classification"] == "network_down"]
    if network_down:
        lines.append(f"## Not checked -- no network at run time ({len(network_down)})")
        lines.append("")
        lines.append(
            "A preflight connectivity probe failed before this run started, so these URLs were "
            "never attempted (not reported as broken). Re-run `python -m src.check_links --force` "
            "once the machine has network access."
        )
        lines.append("")

    invalid = [r for r in rows if r["classification"] == "skipped_invalid"]
    if invalid:
        lines.append(f"## Skipped extraction artifacts ({len(invalid)})")
        lines.append("")
        lines.append(
            "These aren't real URLs -- the regex scooped up a commented-out placeholder or a "
            "URL string that was split across two source lines. Worth a human glance at the "
            "source line to see if the real citation is findable, but nothing to check over HTTP."
        )
        lines.append("")
        for r in invalid:
            lines.append(f"- `{r['url']}` ({r['where_found']})")
        lines.append("")

    lines.append(
        "Re-run with `python -m src.check_links --force` for a fully fresh check (ignores the "
        f"{CACHE_PATH.relative_to(ROOT).as_posix()} cache); this script will be run again at the end."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_terminal_report(rows: list[dict]) -> None:
    """Terminal summary used by --only runs, which never touch the report files:
    a count per classification, then every URL that is not ok/allowlisted with
    where it was found and the Wayback suggestion."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    print("classification counts: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    for row in rows:
        if row["classification"] in ("verified_elsewhere", "listed_in_search"):
            print(f"  {row['classification']:15s} {row['url']}")
            print(f"      {row['error']}")
            continue
        if row["classification"] not in ("not_found", "blocked_by_site", "error", "network_down", "not_checked"):
            continue
        wayback = row["wayback_snapshot_url"] if row.get("wayback_available") else "no Wayback snapshot"
        print(f"  {row['classification']:15s} {row['status_code'] or row['error'] or '?'}  {row['url']}")
        print(f"      found at: {row['where_found']}")
        print(f"      suggestion: {wayback}")


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--max-concurrent", type=int, default=DEFAULT_MAX_CONCURRENT)
    parser.add_argument("--domain-delay", type=float, default=DEFAULT_DOMAIN_DELAY)
    parser.add_argument("--cache-ttl-hours", type=float, default=DEFAULT_CACHE_TTL_HOURS)
    parser.add_argument("--force", action="store_true", help="ignore the cache, recheck every URL")
    parser.add_argument("--offline", action="store_true", help="no network calls; report from cache only")
    parser.add_argument(
        "--only", nargs="+", metavar="FILE",
        help="check only the URLs found in these files (paths from the project root, or absolute), e.g. "
             "--only docs/SOURCES.md docs/THESIS.md. Prints the summary and the broken links to the "
             "terminal and does NOT rewrite results/link_check.md or results/tables/link_check.csv, "
             "so a quick re-check of one document never replaces the whole-project report.",
    )
    args = parser.parse_args(argv)

    if args.only:
        try:
            text_files, csv_files = resolve_only_files(args.only)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    else:
        text_files = find_text_files()
        csv_files = find_csv_files()
    url_map = collect_all_hits(text_files, csv_files)
    urls = list(url_map.keys())

    network_available = True
    if not args.offline and urls:
        network_available = preflight_network_check()
        if not network_available:
            print(
                "WARNING: preflight connectivity probe failed (no response from "
                "www.google.com or archive.org) -- URLs without a fresh cache entry "
                "will be reported as 'network_down' instead of timing out one by one. "
                "Re-run once the network is back."
            )

    cache = load_cache()
    results = run_checks(
        urls,
        max_concurrent=args.max_concurrent,
        timeout=args.timeout,
        retries=args.retries,
        domain_delay=args.domain_delay,
        cache=cache,
        ttl_hours=args.cache_ttl_hours,
        force=args.force,
        offline=args.offline,
        network_available=network_available,
    )
    save_cache(cache)

    rows = []
    for url in urls:
        r = results[url]
        rows.append({
            "url": url,
            "where_found": "; ".join(url_map[url]),
            "status_code": r.status_code if r.status_code is not None else "",
            "final_url": r.final_url,
            "ok": r.ok,
            "classification": r.classification,
            "error": r.error,
            "checked_at_utc": r.checked_at_utc,
            "wayback_available": r.wayback_available,
            "wayback_snapshot_url": r.wayback_snapshot_url,
            "wayback_lookup_error": r.wayback_lookup_error,
        })

    n_ok = sum(1 for r in rows if r["classification"] == "ok")
    n_broken = sum(1 for r in rows if r["classification"] in ("not_found", "blocked_by_site", "error"))
    n_elsewhere = sum(1 for r in rows if r["classification"] in ("verified_elsewhere", "listed_in_search"))
    tally = f"{n_ok} ok, {n_broken} broken" + (f", {n_elsewhere} blocked but checked another way" if n_elsewhere else "")
    if args.only:
        # a partial scan: report to the terminal only, leave the whole-project files alone
        print(f"checked {len(rows)} unique URLs in {len(text_files) + len(csv_files)} file(s): "
              f"{tally} (report files not rewritten).")
        print_terminal_report(rows)
        return 0

    csv_path = TABLES / "link_check.csv"
    md_path = RESULTS / "link_check.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, n_files_scanned=len(text_files) + len(csv_files))

    print(f"checked {len(rows)} unique URLs: {tally}. "
          f"Wrote {csv_path.relative_to(ROOT)} and {md_path.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
