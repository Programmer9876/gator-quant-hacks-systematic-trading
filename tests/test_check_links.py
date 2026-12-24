"""
Independent tester checks for job "links" (src/check_links.py).

Run:  python -m pytest tests/test_check_links.py -q

Everything here is offline and deterministic: HTTP is faked with tiny stand-in
session/response objects (no real network calls), so these tests run fast and
never flake on a slow or blocked site. The one exception is
test_check_url_against_real_site, a smoke test against a well-known URL that
skips (not fails) if the machine has no network, same pattern as
tests/test_factor_library.py.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest
import requests

from src import check_links as cl


# ---------------------------------------------------------------- fakes (no network)
class FakeResponse:
    def __init__(self, status_code=200, url="https://example.com/", json_data=None):
        self.status_code = status_code
        self.url = url
        self._json = json_data

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._json


class ScriptedSession:
    """Fake requests.Session: .head()/.get() consume a script of
    (method, outcome) pairs in order; outcome is a FakeResponse or an
    Exception instance to raise."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def _next(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        assert self.script, f"no more scripted calls, but got {method} {url}"
        expected_method, outcome = self.script.pop(0)
        assert expected_method == method, f"expected {expected_method}, got {method} for {url}"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def head(self, url, **kwargs):
        return self._next("HEAD", url, **kwargs)

    def get(self, url, **kwargs):
        return self._next("GET", url, **kwargs)


ZERO_DELAY_LIMITER = cl.DomainRateLimiter(0.0)


# ---------------------------------------------------------------- normalize_url / regex
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://example.com/page", "https://example.com/page"),
        ("https://example.com/page.", "https://example.com/page"),
        ("https://example.com/page,", "https://example.com/page"),
        ("https://example.com/page).", "https://example.com/page"),  # markdown "](url)."
        ("https://example.com/page/", "https://example.com/page/"),
        # balanced paren inside the URL itself must survive
        ("https://en.wikipedia.org/wiki/Foo_(bar)", "https://en.wikipedia.org/wiki/Foo_(bar)"),
        ("https://en.wikipedia.org/wiki/Foo_(bar).", "https://en.wikipedia.org/wiki/Foo_(bar)"),
    ],
)
def test_normalize_url(raw, expected):
    assert cl.normalize_url(raw) == expected


def test_url_regex_finds_multiple_urls_on_one_line():
    line = "See https://a.example.com/x and also https://b.example.com/y for details."
    urls = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert urls == ["https://a.example.com/x", "https://b.example.com/y"]


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.harryreidairport.com/business/activity/", False),
        ("https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/<year>/report_en.xml", True),
        ("https://example.com/{month}/report.csv", True),
    ],
)
def test_is_template_url(url, expected):
    assert cl.is_template_url(url) is expected


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.harryreidairport.com/business/activity/", True),
        ("https://localhost:8000/x", True),
        ("https://", False),                 # empty host (e.g. stripped "https://..." placeholder)
        ("https://assets", False),           # single-label host, no dot (URL split across lines)
    ],
)
def test_is_checkable_url(url, expected):
    assert cl.is_checkable_url(url) is expected


@pytest.mark.parametrize(
    "line, expected_url",
    [
        # real citations in this repo: a placeholder segment mid-URL must survive
        # extraction whole, not get truncated at the '<' (which used to produce a
        # stub like ".../PressRelease" that then got reported as a dead link).
        (
            "https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf (2021-2026)",
            "https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf",
        ),
        (
            "https://assets.ctfassets.net/2pnrhs9eukyp/<id>/<hash>/<YYYY-MM>_Traffic_Summary.pdf",
            "https://assets.ctfassets.net/2pnrhs9eukyp/<id>/<hash>/<YYYY-MM>_Traffic_Summary.pdf",
        ),
        (
            "FRED_SERIES below | https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE> |",
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE>",
        ),
    ],
)
def test_url_regex_captures_whole_angle_bracket_placeholder(line, expected_url):
    matches = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert matches == [expected_url]
    # and the point of capturing it whole: is_template_url now actually sees it
    assert cl.is_template_url(expected_url) is True


def test_markdown_autolink_angle_brackets_still_excluded():
    # "<https://example.com/page>" (markdown auto-link) must NOT be swallowed as
    # a template placeholder -- there's no '<...>' token *inside* the URL here,
    # just angle brackets wrapping a plain one.
    line = "see <https://example.com/page> for details"
    matches = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert matches == ["https://example.com/page"]
    assert cl.is_template_url("https://example.com/page") is False


def test_normalize_url_strips_markdown_inline_code_backtick():
    # docs cite links as `https://example.com/page` -- the closing backtick must never
    # end up glued onto the URL (it would turn a fine link into a 404).
    line = "see `https://example.com/page` for details"
    urls = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert urls == ["https://example.com/page"]


# ---------------------------------------------------------------- extraction
def test_extract_from_text_finds_urls_with_line_numbers(tmp_path):
    f = tmp_path / "note.py"
    f.write_text(
        "# cite https://example.com/one for the raw numbers\n"
        "x = 1\n"
        '"""\nSee https://example.com/two (official source).\n"""\n',
        encoding="utf-8",
    )
    hits = cl.extract_from_text(f)
    urls_and_lines = [(h.url, h.location.split(":")[-1]) for h in hits]
    assert ("https://example.com/one", "1") in urls_and_lines
    assert ("https://example.com/two", "4") in urls_and_lines


def test_extract_from_csv_only_scans_source_url_citation_columns(tmp_path):
    f = tmp_path / "factor_catalog.csv"
    f.write_text(
        "factor,description,source_url,citation\n"
        "a,has a URL in description https://wrong.example.com/ignored,https://right.example.com/a,see paper\n"
        "b,plain row,https://right.example.com/b,https://cited.example.com/paper\n",
        encoding="utf-8",
    )
    hits = cl.extract_from_csv(f)
    urls = sorted(h.url for h in hits)
    # the URL embedded in "description" must NOT be picked up -- only source_url/citation columns
    assert "https://wrong.example.com/ignored" not in urls
    assert urls == [
        "https://cited.example.com/paper",
        "https://right.example.com/a",
        "https://right.example.com/b",
    ]
    # row numbers count data rows, 1-based
    row_locations = {h.url: h.location for h in hits}
    assert "row1" in row_locations["https://right.example.com/a"]
    assert "row2" in row_locations["https://right.example.com/b"]


def test_find_text_files_excludes_its_own_report(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    own_report = results_dir / "link_check.md"
    own_report.write_text("see http://web.archive.org/web/2020/x\n", encoding="utf-8")
    other = results_dir / "checkpoint.md"
    other.write_text("see https://example.com/real-citation\n", encoding="utf-8")

    monkeypatch.setattr(cl, "ROOT", tmp_path)
    monkeypatch.setattr(cl, "RESULTS", results_dir)
    monkeypatch.setattr(cl, "SELF_OUTPUT_FILES", {own_report.resolve()})
    monkeypatch.setattr(cl, "TEXT_GLOBS", [("results", "*.md")])

    found = cl.find_text_files()
    assert own_report not in found
    assert other in found


def test_collect_all_hits_dedupes_across_files(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("see https://dup.example.com/x here\n", encoding="utf-8")
    (docs / "b.md").write_text("also https://dup.example.com/x and https://only-b.example.com/y\n", encoding="utf-8")

    monkeypatch.setattr(cl, "ROOT", tmp_path)
    monkeypatch.setattr(cl, "TEXT_GLOBS", [("docs", "*.md")])
    monkeypatch.setattr(cl, "CSV_GLOBS", [])

    by_url = cl.collect_all_hits()
    assert set(by_url.keys()) == {"https://dup.example.com/x", "https://only-b.example.com/y"}
    # the duplicated URL should list BOTH files it was found in, not just one
    assert len(by_url["https://dup.example.com/x"]) == 2


# ---------------------------------------------------------------- classify()
@pytest.mark.parametrize(
    "status_code, exc, expected_ok, expected_class",
    [
        (200, None, True, "ok"),
        (301, None, True, "ok"),
        (404, None, False, "not_found"),
        (410, None, False, "not_found"),
        (403, None, False, "blocked_by_site"),
        (429, None, False, "blocked_by_site"),
        (500, None, False, "error"),
        (None, requests.Timeout("timed out"), False, "error"),
    ],
)
def test_classify(status_code, exc, expected_ok, expected_class):
    ok, classification, _error = cl.classify(status_code, exc)
    assert ok is expected_ok
    assert classification == expected_class


# ---------------------------------------------------------------- check_url (faked network)
def test_check_url_skips_template_without_any_request():
    session = ScriptedSession([])  # no calls expected
    result = cl.check_url(session, "https://example.com/<year>/report.xml", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is None
    assert result.classification == "skipped_template"
    assert session.calls == []


def test_check_url_skips_invalid_extraction_artifact_without_any_request():
    session = ScriptedSession([])  # no calls expected
    result = cl.check_url(session, "https://assets", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is None
    assert result.classification == "skipped_invalid"
    assert session.calls == []


def test_check_url_ok_via_head_only():
    session = ScriptedSession([("HEAD", FakeResponse(200, "https://example.com/final"))])
    result = cl.check_url(session, "https://example.com/page", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert result.classification == "ok"
    assert result.status_code == 200
    assert result.final_url == "https://example.com/final"
    assert [c[0] for c in session.calls] == ["HEAD"]  # GET fallback never needed


def test_check_url_falls_back_to_get_when_head_is_blocked():
    session = ScriptedSession([
        ("HEAD", FakeResponse(403, "https://example.com/page")),
        ("GET", FakeResponse(200, "https://example.com/page")),
    ])
    result = cl.check_url(session, "https://example.com/page", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert result.classification == "ok"
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]


FINRA_METADATA_URL = "https://api.finra.org/metadata/group/otcMarket/name/weeklySummary"


def test_check_url_head_404_is_confirmed_by_a_get_before_it_is_called_not_found():
    # A HEAD 404 is no longer believed on its own: the GET must also say 404.
    session = ScriptedSession([
        ("HEAD", FakeResponse(404, "https://example.com/gone")),
        ("GET", FakeResponse(404, "https://example.com/gone")),
    ])
    result = cl.check_url(session, "https://example.com/gone", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "not_found"
    assert result.status_code == 404
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]


def test_check_url_head_404_but_get_200_is_ok_and_the_rescue_is_recorded():
    # The FINRA metadata endpoint (confirmed live 2026-10-03): HEAD 404, GET 200.
    # The old checker called it not_found; it must now be ok, with the rescue
    # written into the error column so link_check.csv shows why.
    session = ScriptedSession([
        ("HEAD", FakeResponse(404, FINRA_METADATA_URL)),
        ("GET", FakeResponse(200, FINRA_METADATA_URL)),
    ])
    result = cl.check_url(session, FINRA_METADATA_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert result.classification == "ok"
    assert result.status_code == 200
    assert "HEAD returned 404 but GET returned 200" in result.error
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]


def test_check_url_plain_head_200_has_no_rescue_note():
    session = ScriptedSession([("HEAD", FakeResponse(200, "https://example.com/page"))])
    result = cl.check_url(session, "https://example.com/page", ZERO_DELAY_LIMITER, retries=0)
    assert result.error == ""


def test_check_url_head_410_gone_is_final_without_a_get():
    # 410 is a deliberate "this is gone", unlike the 404 some APIs give to HEAD only.
    session = ScriptedSession([("HEAD", FakeResponse(410, "https://example.com/gone"))])
    result = cl.check_url(session, "https://example.com/gone", ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "not_found"
    assert [c[0] for c in session.calls] == ["HEAD"]


def test_check_url_head_404_then_get_connection_error_is_error_not_not_found():
    session = ScriptedSession([
        ("HEAD", FakeResponse(404, "https://example.com/x")),
        ("GET", requests.ConnectionError("reset")),
    ])
    result = cl.check_url(session, "https://example.com/x", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "error"
    assert "ConnectionError" in result.error


def test_head_retry_codes_cover_404_but_not_410():
    assert 404 in cl.HEAD_RETRY_CODES
    assert 410 not in cl.HEAD_RETRY_CODES


def test_check_url_retries_transient_connection_error(monkeypatch):
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)  # skip real backoff delay in the test
    session = ScriptedSession([
        ("HEAD", requests.ConnectionError("reset")),
        ("HEAD", FakeResponse(200, "https://example.com/ok")),
    ])
    result = cl.check_url(session, "https://example.com/flaky", ZERO_DELAY_LIMITER, retries=1)
    assert result.ok is True
    assert result.classification == "ok"


def test_check_url_both_methods_fail_then_plain_ua_also_fails_is_blocked_not_error():
    # Neither HEAD nor GET under the browser UA gets through, and the plain-UA
    # retry (added for the FRED case: bot defense, not a dead link) also fails
    # the same way -- that pattern means "blocking us", not "broken link".
    session = ScriptedSession([
        ("HEAD", requests.ConnectionError("down")),
        ("GET", requests.ConnectionError("still down")),
        ("GET", requests.ConnectionError("still blocked")),
    ])
    result = cl.check_url(session, "https://example.com/dead", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "blocked_by_site"
    # the plain-UA retry must be a per-call header, not a mutation of session.headers
    assert session.calls[-1][2]["headers"]["User-Agent"] == cl.PLAIN_USER_AGENT


def test_check_url_connection_reset_recovers_with_plain_user_agent():
    # FRED pattern: browser UA gets reset on both methods, but a plain UA (passed
    # as a per-call header override, never by mutating the shared session) gets
    # a normal 200 straight through.
    session = ScriptedSession([
        ("HEAD", requests.ConnectionError("reset")),
        ("GET", requests.ConnectionError("reset")),
        ("GET", FakeResponse(200, "https://example.com/ok")),
    ])
    result = cl.check_url(session, "https://example.com/flaky-ua", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert result.classification == "ok"
    assert result.status_code == 200
    assert session.calls[-1][2]["headers"]["User-Agent"] == cl.PLAIN_USER_AGENT


def test_plain_ua_first_domain_is_asked_with_the_plain_user_agent_on_the_first_request():
    # FRED stalls every browser-looking UA but answers the plain one at once, so
    # it is asked with the plain UA FIRST (as a per-call header, never by
    # mutating the shared session) instead of burning ~2 minutes of timeouts.
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
    assert "fred.stlouisfed.org" in cl.PLAIN_UA_FIRST_DOMAINS
    session = ScriptedSession([("HEAD", FakeResponse(200, url))])
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert [c[0] for c in session.calls] == ["HEAD"]
    assert session.calls[0][2]["headers"]["User-Agent"] == cl.PLAIN_USER_AGENT


def test_an_ordinary_domain_gets_no_per_call_user_agent_on_the_first_request():
    session = ScriptedSession([("HEAD", FakeResponse(200, "https://example.com/page"))])
    cl.check_url(session, "https://example.com/page", ZERO_DELAY_LIMITER, retries=0)
    assert "headers" not in session.calls[0][2]      # the session's browser UA is used


def test_plain_ua_first_domain_that_resets_both_methods_is_blocked_without_a_third_request():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
    session = ScriptedSession([
        ("HEAD", requests.ConnectionError("reset")),
        ("GET", requests.ConnectionError("reset")),
    ])      # no third (plain-UA) request: the plain UA was already the first one
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "blocked_by_site"
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]


def test_sec_gov_is_asked_with_the_declared_user_agent_on_the_first_request():
    # sec.gov answers browser-looking and plain UAs with 403 and serves a script that declares
    # itself (SEC fair-access policy); confirmed live 2026-10-03. The UA is a per-call header.
    for url in (SEC_URL, "https://data.sec.gov/submissions/CIK0001174922.json", "https://sec.gov/files/x.pdf"):
        session = ScriptedSession([("HEAD", FakeResponse(200, url))])
        result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
        assert result.classification == "ok", url
        assert session.calls[0][2]["headers"]["User-Agent"] == cl.SEC_USER_AGENT, url


def test_the_declared_user_agent_carries_a_placeholder_contact_never_a_personal_address():
    ua = cl.SEC_USER_AGENT
    assert "example.org" in ua                      # reserved documentation domain, same convention as the other scripts
    assert "casino-jets" in ua
    assert not any(free_mail in ua.lower() for free_mail in ("gmail", "outlook", "yahoo", "hotmail", "icloud"))
    assert set(cl.DOMAIN_USER_AGENTS) >= {"fred.stlouisfed.org", "www.sec.gov", "sec.gov", "data.sec.gov"}
    assert cl.DOMAIN_USER_AGENTS["fred.stlouisfed.org"] == cl.PLAIN_USER_AGENT


def test_sec_gov_blocked_even_with_the_declared_user_agent_is_blocked_without_a_third_request():
    session = ScriptedSession([("HEAD", FakeResponse(403, SEC_URL)), ("GET", FakeResponse(403, SEC_URL))])
    result = cl.check_url(session, SEC_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "blocked_by_site"
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]       # no "plain UA" retry: it was asked as declared already


def test_plain_ua_first_domain_with_a_dns_failure_stays_error():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
    dns_exc = requests.ConnectionError("HTTPSConnectionPool: NameResolutionError(\"Failed to resolve\")")
    session = ScriptedSession([("HEAD", dns_exc), ("GET", dns_exc)])
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "error"


def test_check_url_dns_failure_stays_error_not_blocked():
    # A genuine DNS/network failure must NOT be relabeled "blocked_by_site" just
    # because it shares an exception type with a bot-defense reset.
    dns_exc = requests.ConnectionError(
        "HTTPSConnectionPool(host='example.com', port=443): Max retries exceeded "
        "(Caused by NameResolutionError(\"Failed to resolve\"))"
    )
    session = ScriptedSession([("HEAD", dns_exc), ("GET", dns_exc)])
    result = cl.check_url(session, "https://example.com/no-dns", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "error"
    # no plain-UA retry attempted for a DNS failure -- it would fail the same way
    assert [c[0] for c in session.calls] == ["HEAD", "GET"]


def test_check_url_head_blocked_then_get_connection_error_is_blocked_not_error():
    # HEAD already told us the site blocks bots (429); GET then failing to even
    # connect is consistent with that, not a new, unrelated kind of failure.
    session = ScriptedSession([
        ("HEAD", FakeResponse(429, "https://example.com/page")),
        ("GET", requests.ConnectionError("reset after block")),
    ])
    result = cl.check_url(session, "https://example.com/page", ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "blocked_by_site"


def test_check_url_api_endpoint_allowlist_skips_without_any_request():
    session = ScriptedSession([])  # no calls expected
    url = next(iter(cl.API_ENDPOINT_ALLOWLIST))
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is None
    assert result.classification == "api_endpoint"
    assert session.calls == []


@pytest.mark.parametrize(
    "url",
    [
        "https://hist.databento.com/v0/metadata.list_datasets",
        "https://hist.databento.com/v0/metadata.list_schemas?dataset=XNAS.ITCH",
        "https://hist.databento.com/v0/metadata.get_dataset_range",
    ],
)
def test_databento_historical_metadata_endpoint_is_allowlisted_without_any_request(url):
    # The keyed metadata API answers 401 to a keyless GET (and 405 to HEAD) by
    # design; it must be reported as an api_endpoint, never sent over the
    # network and never counted as a broken link.
    session = ScriptedSession([])
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "api_endpoint"
    assert result.ok is None
    assert "401" in result.error and "API key" in result.error
    assert session.calls == []


def test_api_endpoint_note_matches_exact_urls_and_only_the_databento_metadata_prefix():
    for url, note in cl.API_ENDPOINT_ALLOWLIST.items():
        assert cl.api_endpoint_note(url) == note
    assert cl.api_endpoint_note("https://hist.databento.com/v0/metadata.list_datasets") is not None
    # a different path on the same host, and the public site, are NOT allowlisted
    assert cl.api_endpoint_note("https://hist.databento.com/v0/timeseries.get_range") is None
    assert cl.api_endpoint_note("https://databento.com/datasets/XNAS.ITCH") is None
    assert cl.api_endpoint_note("https://example.com/") is None


def test_the_finra_metadata_url_is_not_allowlisted_it_passes_through_the_get_retry():
    # FINRA is handled by the HEAD-404 -> GET retry (a real check that the
    # endpoint still answers), not by an allowlist that would skip the request.
    assert cl.api_endpoint_note(FINRA_METADATA_URL) is None


# ---------------------------------------------------------------- wayback_snapshot
def test_wayback_snapshot_found():
    snap = "http://web.archive.org/web/20200101000000/https://example.com/gone"
    session = ScriptedSession([("GET", FakeResponse(200, cl.WAYBACK_API, json_data={
        "url": "https://example.com/gone",
        "archived_snapshots": {"closest": {"status": "200", "available": True, "url": snap}},
    }))])
    available, snapshot_url, lookup_error = cl.wayback_snapshot(session, "https://example.com/gone", ZERO_DELAY_LIMITER)
    assert available is True
    assert snapshot_url == snap
    assert lookup_error == ""


def test_wayback_snapshot_not_found():
    session = ScriptedSession([("GET", FakeResponse(200, cl.WAYBACK_API, json_data={
        "url": "https://example.com/never-existed", "archived_snapshots": {},
    }))])
    available, snapshot_url, lookup_error = cl.wayback_snapshot(session, "https://example.com/never-existed", ZERO_DELAY_LIMITER)
    assert available is False
    assert snapshot_url == ""
    assert lookup_error == ""  # a completed lookup that found nothing, not a failed lookup


def test_wayback_snapshot_swallows_request_errors():
    session = ScriptedSession([("GET", requests.ConnectionError("archive.org down"))])
    available, snapshot_url, lookup_error = cl.wayback_snapshot(session, "https://example.com/x", ZERO_DELAY_LIMITER)
    assert (available, snapshot_url) == (False, "")
    assert "ConnectionError" in lookup_error


def test_wayback_snapshot_rate_limited_is_a_lookup_error_not_no_snapshot():
    # A 429 from archive.org must be distinguishable from "no snapshot exists" --
    # otherwise the report tells the owner "needs manual review" for something
    # that was never actually checked.
    session = ScriptedSession([("GET", FakeResponse(429, cl.WAYBACK_API))])
    available, snapshot_url, lookup_error = cl.wayback_snapshot(session, "https://example.com/x", ZERO_DELAY_LIMITER)
    assert available is False
    assert snapshot_url == ""
    assert lookup_error != ""


def test_wayback_snapshot_uses_the_rate_limiter_for_its_own_domain():
    calls = []

    class RecordingLimiter:
        def wait(self, domain):
            calls.append(domain)

    session = ScriptedSession([("GET", FakeResponse(200, cl.WAYBACK_API, json_data={"archived_snapshots": {}}))])
    cl.wayback_snapshot(session, "https://example.com/x", RecordingLimiter())
    assert calls == [cl.WAYBACK_DOMAIN]


# ---------------------------------------------------------------- cache freshness
def test_cache_is_fresh_true_for_recent_entry():
    entry = {"checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    assert cl.cache_is_fresh(entry, ttl_hours=1.0) is True


def test_cache_is_fresh_false_for_old_entry():
    old = datetime.now(timezone.utc) - timedelta(hours=5)
    entry = {"checked_at_utc": old.isoformat(timespec="seconds")}
    assert cl.cache_is_fresh(entry, ttl_hours=1.0) is False


def test_cache_is_fresh_false_for_malformed_entry():
    assert cl.cache_is_fresh({}, ttl_hours=1.0) is False
    assert cl.cache_is_fresh({"checked_at_utc": "not a date"}, ttl_hours=1.0) is False


# ---------------------------------------------------------------- run_checks / preflight
def test_run_checks_reports_network_down_for_cache_miss_when_network_unavailable():
    # A fresh cache hit is still served from cache even when the preflight probe
    # says there's no network; only the genuine cache-miss URL is marked
    # network_down (and, crucially, never sent to the network to find that out).
    fresh_entry = {
        "url": "https://cached.example.com/", "status_code": 200, "final_url": "https://cached.example.com/",
        "ok": True, "classification": "ok", "error": "", "wayback_available": False,
        "wayback_snapshot_url": "", "wayback_lookup_error": "",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cache = {"https://cached.example.com/": fresh_entry}
    results = cl.run_checks(
        ["https://cached.example.com/", "https://uncached.example.com/"],
        max_concurrent=4, timeout=1.0, retries=0, domain_delay=0.0,
        cache=cache, ttl_hours=12.0, force=False, offline=False,
        network_available=False,
    )
    assert results["https://cached.example.com/"].classification == "ok"
    assert results["https://uncached.example.com/"].classification == "network_down"
    assert results["https://uncached.example.com/"].ok is not True


def test_preflight_network_check_true_when_a_probe_succeeds(monkeypatch):
    class FakeSession:
        def __init__(self):
            self.headers = {}

        def head(self, url, **kwargs):
            if "google" in url:
                raise requests.ConnectionError("down")
            return FakeResponse(200, url)

    monkeypatch.setattr(cl.requests, "Session", FakeSession)
    assert cl.preflight_network_check() is True


def test_preflight_network_check_false_when_every_probe_fails(monkeypatch):
    class FakeSession:
        def __init__(self):
            self.headers = {}

        def head(self, url, **kwargs):
            raise requests.ConnectionError("down")

    monkeypatch.setattr(cl.requests, "Session", FakeSession)
    assert cl.preflight_network_check() is False


# ---------------------------------------------------------------- output files
def test_write_csv_and_markdown(tmp_path):
    rows = [
        {
            "url": "https://ok.example.com/", "where_found": "docs/a.md:1", "status_code": 200,
            "final_url": "https://ok.example.com/", "ok": True, "classification": "ok", "error": "",
            "checked_at_utc": "2026-10-03T00:00:00+00:00", "wayback_available": False, "wayback_snapshot_url": "",
        },
        {
            "url": "https://broken.example.com/", "where_found": "notes/x.md:2", "status_code": 404,
            "final_url": "https://broken.example.com/", "ok": False, "classification": "not_found",
            "error": "HTTP 404", "checked_at_utc": "2026-10-03T00:00:00+00:00",
            "wayback_available": True, "wayback_snapshot_url": "http://web.archive.org/web/2020/x",
        },
    ]
    csv_path = tmp_path / "link_check.csv"
    md_path = tmp_path / "link_check.md"
    cl.write_csv(rows, csv_path)
    cl.write_markdown(rows, md_path, n_files_scanned=3)

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "url,where_found,status_code" in csv_text.splitlines()[0]
    assert "https://ok.example.com/" in csv_text
    assert "https://broken.example.com/" in csv_text

    md_text = md_path.read_text(encoding="utf-8")
    assert "https://broken.example.com/" in md_text
    assert "web.archive.org" in md_text  # suggested replacement shown
    assert "| ok | 1 |" in md_text
    assert "| not_found | 1 |" in md_text


def test_write_markdown_distinguishes_wayback_lookup_error_from_no_snapshot(tmp_path):
    rows = [{
        "url": "https://broken.example.com/", "where_found": "notes/x.md:2", "status_code": 404,
        "final_url": "https://broken.example.com/", "ok": False, "classification": "not_found",
        "error": "HTTP 404", "checked_at_utc": "2026-10-03T00:00:00+00:00",
        "wayback_available": False, "wayback_snapshot_url": "",
        "wayback_lookup_error": "HTTPError: 429 error",
    }]
    md_path = tmp_path / "link_check.md"
    cl.write_markdown(rows, md_path, n_files_scanned=1)
    md_text = md_path.read_text(encoding="utf-8")
    assert "Wayback lookup failed" in md_text
    assert "needs manual review" not in md_text  # must not look like a reviewed, no-snapshot verdict


def test_write_markdown_lists_api_endpoints_and_network_down_separately(tmp_path):
    rows = [
        {
            "url": "https://opensky-network.org/api", "where_found": "src/step0n_opensky_visits.py:133",
            "status_code": "", "final_url": "", "ok": None, "classification": "api_endpoint",
            "error": "API root, correctly 404", "checked_at_utc": "2026-10-03T00:00:00+00:00",
            "wayback_available": False, "wayback_snapshot_url": "", "wayback_lookup_error": "",
        },
        {
            "url": "https://down.example.com/", "where_found": "docs/a.md:1",
            "status_code": "", "final_url": "", "ok": False, "classification": "network_down",
            "error": "preflight connectivity probe failed", "checked_at_utc": "2026-10-03T00:00:00+00:00",
            "wayback_available": False, "wayback_snapshot_url": "", "wayback_lookup_error": "",
        },
    ]
    md_path = tmp_path / "link_check.md"
    cl.write_markdown(rows, md_path, n_files_scanned=2)
    md_text = md_path.read_text(encoding="utf-8")
    assert "API base/auth endpoints" in md_text
    assert "Not checked -- no network at run time" in md_text
    # neither should be counted among the broken links needing a fix
    assert "## Broken links (0)" in md_text


def test_write_markdown_says_none_broken_when_all_ok(tmp_path):
    rows = [{
        "url": "https://ok.example.com/", "where_found": "docs/a.md:1", "status_code": 200,
        "final_url": "https://ok.example.com/", "ok": True, "classification": "ok", "error": "",
        "checked_at_utc": "2026-10-03T00:00:00+00:00", "wayback_available": False, "wayback_snapshot_url": "",
    }]
    md_path = tmp_path / "link_check.md"
    cl.write_markdown(rows, md_path, n_files_scanned=1)
    assert "None. Every checked URL resolved." in md_path.read_text(encoding="utf-8")


def test_the_regime_tables_are_scanned_for_source_urls():
    assert ("data/regime", "*.csv") in cl.CSV_GLOBS
    assert ("data", "*.csv") in cl.CSV_GLOBS and ("data/factors", "*.csv") in cl.CSV_GLOBS


# ---------------------------------------------------------------- soft 404s (200 after a redirect to the not-found page)
BOYD_URL = "https://www.boydgaming.com/news/boyd-gaming-agrees-sell-its-equity-interest-fanduel-flutter-entertainment"


@pytest.mark.parametrize(
    "final, expected",
    [
        ("https://www.boydgaming.com/404", True),
        ("https://example.com/en/404/", True),
        ("https://example.com/page-not-found", True),
        ("https://example.com/not-found.html", True),
        ("https://example.com/error-404", True),
        ("https://example.com/news/not-found-in-history", False),     # a real slug that merely contains the words
        ("https://example.com/news/2404", False),
        ("https://example.com/new-home", False),
    ],
)
def test_looks_like_soft_404(final, expected):
    assert cl.looks_like_soft_404("https://example.com/old-page", final) is expected


def test_a_page_that_is_itself_called_404_is_not_a_soft_404():
    assert cl.looks_like_soft_404("https://example.com/404", "https://example.com/404") is False
    assert cl.looks_like_soft_404("https://example.com/404", "https://example.com/404/") is False


def test_a_redirect_to_the_not_found_page_is_not_found_even_though_the_status_is_200():
    # Boyd Gaming's old newsroom URL: HTTP 200, but the final URL is https://www.boydgaming.com/404
    session = ScriptedSession([("HEAD", FakeResponse(200, "https://www.boydgaming.com/404"))])
    result = cl.check_url(session, BOYD_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is False
    assert result.classification == "not_found"
    assert "soft 404" in result.error and "https://www.boydgaming.com/404" in result.error


def test_a_redirect_to_a_normal_page_is_still_ok():
    session = ScriptedSession([("HEAD", FakeResponse(200, "https://example.com/new-home"))])
    assert cl.check_url(session, "https://example.com/old-page", ZERO_DELAY_LIMITER, retries=0).classification == "ok"


def test_alfred_is_asked_with_the_plain_user_agent_like_fred():
    url = "https://alfred.stlouisfed.org/"
    session = ScriptedSession([("HEAD", FakeResponse(200, url))])
    assert cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0).classification == "ok"
    assert session.calls[0][2]["headers"]["User-Agent"] == cl.PLAIN_USER_AGENT


# ---------------------------------------------------------------- elided and line-wrapped URLs are not links
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://www.americangaming.org/wp-content/uploads/...", "https://www.americangaming.org/wp-content/uploads/<...>"),
        ("https://www.sec.gov/Archives/edgar/data/…", "https://www.sec.gov/Archives/edgar/data/<...>"),
        ("https://example.com/dir/...)", "https://example.com/dir/<...>"),
        ("https://example.com/page", "https://example.com/page"),
        ("https://example.com/page.", "https://example.com/page"),         # one sentence-ending dot is punctuation
        ("https://en.wikipedia.org/wiki/Foo_(bar)", "https://en.wikipedia.org/wiki/Foo_(bar)"),
        ("https://...", "https://"),                                        # no host: stays an extraction artifact
    ],
)
def test_url_from_match(raw, expected):
    assert cl.url_from_match(raw) == expected


def test_an_elided_url_becomes_a_skipped_placeholder_not_a_broken_link():
    url = cl.url_from_match("https://www.americangaming.org/wp-content/uploads/...")
    assert cl.is_template_url(url) is True
    session = ScriptedSession([])              # no request may be made
    result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "skipped_template"
    assert session.calls == []


def test_extract_from_text_marks_an_elided_url_and_leaves_a_bare_ellipsis_alone(tmp_path):
    f = tmp_path / "note.md"
    f.write_text(
        "one URL per quarter: https://www.americangaming.org/wp-content/uploads/... (see table)\n"
        "a real one: https://example.com/page.\n"
        "commented-out: https://...\n",
        encoding="utf-8",
    )
    urls = [h.url for h in cl.extract_from_text(f)]
    assert urls == [
        "https://www.americangaming.org/wp-content/uploads/<...>",
        "https://example.com/page",
        "https://",
    ]


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.bea.gov/news/2026/personal-income-and-", False),     # cut at a line end after a hyphen
        ("https://www.bea.gov/news/2026/personal-income-and-outlays-december-2025", True),
        ("https://example.com/a-b/", True),
        ("https://www.harryreidairport.com/business/activity/", True),
    ],
)
def test_a_url_cut_off_at_a_hyphen_is_not_checkable(url, expected):
    assert cl.is_checkable_url(url) is expected


def test_the_wrapped_url_is_skipped_invalid_without_a_request():
    session = ScriptedSession([])
    result = cl.check_url(session, "https://www.bea.gov/news/2026/personal-income-and-", ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "skipped_invalid"
    assert session.calls == []


def test_bare_wayback_and_fred_endpoints_are_allowlisted_api_endpoints():
    for url in ("https://archive.org/wayback/available", "https://fred.stlouisfed.org/graph/fredgraph.csv"):
        session = ScriptedSession([])
        result = cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0)
        assert result.classification == "api_endpoint", url
        assert session.calls == []
    # but a real FRED series URL is NOT allowlisted: it is checked over the network
    assert cl.api_endpoint_note("https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE") is None


# ---------------------------------------------------------------- second look: DOI -> Crossref
def test_doi_from_url():
    assert cl.doi_from_url("https://doi.org/10.1103/PhysRevX.1.021006") == "10.1103/PhysRevX.1.021006"
    assert cl.doi_from_url("http://dx.doi.org/10.2307/1913210") == "10.2307/1913210"
    assert cl.doi_from_url("https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2") \
        == "10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2"
    assert cl.doi_from_url("https://example.com/10.1103/x") is None
    assert cl.doi_from_url("https://doi.org/") is None


DOI_URL = "https://doi.org/10.1103/PhysRevX.1.021006"


def test_crossref_title_found_not_found_and_failed_lookup():
    ok = ScriptedSession([("GET", FakeResponse(200, json_data={"message": {"title": ["Anomalous price impact"]}}))])
    assert cl.crossref_title(ok, "10.1103/PhysRevX.1.021006", ZERO_DELAY_LIMITER) == (True, "Anomalous price impact", "")
    assert ok.calls[0][1] == cl.CROSSREF_API + "10.1103/PhysRevX.1.021006"
    missing = ScriptedSession([("GET", FakeResponse(404))])
    assert cl.crossref_title(missing, "10.9999/nope", ZERO_DELAY_LIMITER) == (False, "", "")
    down = ScriptedSession([("GET", requests.ConnectionError("down"))])
    found, title, err = cl.crossref_title(down, "10.1/x", ZERO_DELAY_LIMITER)
    assert (found, title) == (False, "") and "ConnectionError" in err
    limited = ScriptedSession([("GET", FakeResponse(429))])
    found, title, err = cl.crossref_title(limited, "10.1/x", ZERO_DELAY_LIMITER)
    assert found is False and err != ""          # a rate-limited lookup is a failed lookup, not "no such DOI"


def test_blocked_doi_link_is_ok_when_crossref_has_the_doi():
    session = ScriptedSession([
        ("HEAD", FakeResponse(403, DOI_URL)),
        ("GET", FakeResponse(403, DOI_URL)),
        ("GET", FakeResponse(200, json_data={"message": {"title": ["Anomalous price impact and the critical nature of liquidity"]}})),
    ])
    result = cl.check_url(session, DOI_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.ok is True
    assert result.classification == "ok"
    assert "Crossref" in result.error and "Anomalous price impact" in result.error and "403" in result.error
    assert session.calls[-1][1].startswith(cl.CROSSREF_API)


def test_blocked_doi_link_stays_blocked_when_crossref_has_no_record():
    session = ScriptedSession([
        ("HEAD", FakeResponse(403, DOI_URL)),
        ("GET", FakeResponse(403, DOI_URL)),
        ("GET", FakeResponse(404)),
    ])
    result = cl.check_url(session, DOI_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "blocked_by_site"
    assert "no record of this DOI" in result.error


def test_blocked_doi_link_stays_blocked_when_the_crossref_lookup_itself_fails():
    session = ScriptedSession([
        ("HEAD", FakeResponse(403, DOI_URL)),
        ("GET", FakeResponse(403, DOI_URL)),
        ("GET", requests.ConnectionError("crossref down")),
    ])
    result = cl.check_url(session, DOI_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "blocked_by_site"
    assert "no record of this DOI" not in result.error      # a failed lookup says nothing about the DOI


def test_a_doi_link_that_resolves_never_asks_crossref():
    session = ScriptedSession([("HEAD", FakeResponse(200, DOI_URL))])
    result = cl.check_url(session, DOI_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "ok"
    assert [c[0] for c in session.calls] == ["HEAD"]


def test_a_doi_link_that_is_not_found_is_not_rescued_by_crossref():
    # only a BLOCKED verdict gets the second look; a real 404 stays a 404
    session = ScriptedSession([("HEAD", FakeResponse(404, DOI_URL)), ("GET", FakeResponse(404, DOI_URL))])
    result = cl.check_url(session, DOI_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "not_found"


# ---------------------------------------------------------------- second look: the VERIFIED_ELSEWHERE register
SEC_URL = "https://www.sec.gov/files/rules/final/34-51808.pdf"
FINRA_PDF_URL = "https://www.finra.org/sites/default/files/2019-11/OTC-transparency-website-user-guide-v6.pdf"
BLOOMBERG_URL = "https://www.bloomberg.com/news/articles/2026-09-24/mgm-resorts-is-discussing-making-a-bid-for-people-wsj"


def test_register_entries_are_well_formed():
    assert len(cl.VERIFIED_ELSEWHERE) >= 3
    for url, (kind, date, seen) in cl.VERIFIED_ELSEWHERE.items():
        assert url.startswith("https://"), url
        assert kind in cl.VERIFIED_ELSEWHERE_CLASS, url
        assert re.fullmatch(r"20\d\d-\d\d-\d\d", date), url
        assert len(seen) > 20, url                     # says what was seen, not just "ok"
        assert cl.api_endpoint_note(url) is None       # an entry is never also on the API allowlist


def test_a_blocked_url_in_the_register_is_reported_as_verified_elsewhere():
    session = ScriptedSession([("HEAD", FakeResponse(403, FINRA_PDF_URL)), ("GET", FakeResponse(403, FINRA_PDF_URL))])
    result = cl.check_url(session, FINRA_PDF_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "verified_elsewhere"
    assert result.ok is None                           # not machine-verified, and not "broken" either
    assert result.status_code == 403
    assert "HTTP 403" in result.error and "User Guide" in result.error and "2026-10-03" in result.error


def test_a_search_listed_entry_gets_its_own_weaker_class():
    session = ScriptedSession([("HEAD", FakeResponse(403, BLOOMBERG_URL)), ("GET", FakeResponse(403, BLOOMBERG_URL))])
    result = cl.check_url(session, BLOOMBERG_URL, ZERO_DELAY_LIMITER, retries=0)
    assert result.classification == "listed_in_search"
    assert "search" in result.error


def test_the_register_never_overrides_a_real_404_or_a_working_200():
    gone = ScriptedSession([("HEAD", FakeResponse(404, FINRA_PDF_URL)), ("GET", FakeResponse(404, FINRA_PDF_URL))])
    assert cl.check_url(gone, FINRA_PDF_URL, ZERO_DELAY_LIMITER, retries=0).classification == "not_found"
    fine = ScriptedSession([("HEAD", FakeResponse(200, FINRA_PDF_URL))])
    assert cl.check_url(fine, FINRA_PDF_URL, ZERO_DELAY_LIMITER, retries=0).classification == "ok"


def test_an_unregistered_blocked_url_stays_blocked():
    url = "https://www.example-news.com/story"
    session = ScriptedSession([("HEAD", FakeResponse(403, url)), ("GET", FakeResponse(403, url))])
    assert cl.check_url(session, url, ZERO_DELAY_LIMITER, retries=0).classification == "blocked_by_site"


def test_second_look_leaves_other_classifications_alone():
    r = cl.CheckResult(url=SEC_URL, ok=False, classification="error", error="DNS")
    assert cl.second_look(ScriptedSession([]), r, ZERO_DELAY_LIMITER).classification == "error"


def test_write_markdown_lists_the_register_entries_apart_from_the_broken_links(tmp_path):
    rows = [
        {"url": SEC_URL, "where_found": "docs/THESIS.md:1201", "status_code": 403, "final_url": SEC_URL, "ok": None,
         "classification": "verified_elsewhere", "error": "live check: HTTP 403. Checked another way on 2026-10-03 (opened): 523-page PDF",
         "checked_at_utc": "2026-10-03T00:00:00+00:00", "wayback_available": False, "wayback_snapshot_url": ""},
        {"url": BLOOMBERG_URL, "where_found": "docs/THESIS.md:1139", "status_code": 403, "final_url": BLOOMBERG_URL, "ok": None,
         "classification": "listed_in_search", "error": "live check: HTTP 403. Checked another way (search_listed): listed",
         "checked_at_utc": "2026-10-03T00:00:00+00:00", "wayback_available": False, "wayback_snapshot_url": ""},
        {"url": "https://gone.example.com/", "where_found": "docs/a.md:1", "status_code": 404, "final_url": "", "ok": False,
         "classification": "not_found", "error": "HTTP 404", "checked_at_utc": "2026-10-03T00:00:00+00:00",
         "wayback_available": False, "wayback_snapshot_url": ""},
    ]
    md = tmp_path / "link_check.md"
    cl.write_markdown(rows, md, n_files_scanned=2)
    text = md.read_text(encoding="utf-8")
    assert "| verified_elsewhere | 1 |" in text and "| listed_in_search | 1 |" in text
    assert "## Broken links (1)" in text               # only the real 404 is broken
    assert "## Blocked to this script, checked another way (2)" in text
    assert "523-page PDF" in text


def test_main_counts_the_checked_another_way_urls_separately(tmp_path, monkeypatch, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "A.md").write_text(f"{SEC_URL}\nhttps://ok.example.com/a\n", encoding="utf-8")
    _patch_main_environment(monkeypatch, tmp_path, {
        SEC_URL: cl.CheckResult(url=SEC_URL, ok=None, classification="verified_elsewhere", status_code=403,
                                error="live check: HTTP 403. Checked another way"),
        "https://ok.example.com/a": cl.CheckResult(url="https://ok.example.com/a", ok=True, classification="ok", status_code=200),
    })
    assert cl.main([]) == 0
    assert "checked 2 unique URLs: 1 ok, 0 broken, 1 blocked but checked another way. Wrote" in capsys.readouterr().out


# ---------------------------------------------------------------- --only (restrict the scan to given files)
def test_collect_all_hits_scans_only_the_files_it_is_given(tmp_path, monkeypatch):
    a = tmp_path / "a.md"
    a.write_text("see https://only-a.example.com/x\n", encoding="utf-8")
    b = tmp_path / "b.md"
    b.write_text("see https://only-b.example.com/y\n", encoding="utf-8")
    c = tmp_path / "c.csv"
    c.write_text("name,source_url\nr1,https://only-c.example.com/z\n", encoding="utf-8")
    monkeypatch.setattr(cl, "ROOT", tmp_path)
    assert set(cl.collect_all_hits([a], [])) == {"https://only-a.example.com/x"}
    assert set(cl.collect_all_hits([a, b], [c])) == {
        "https://only-a.example.com/x", "https://only-b.example.com/y", "https://only-c.example.com/z",
    }


def test_resolve_only_files_splits_csv_from_text_and_rejects_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    md = tmp_path / "docs" / "t.md"
    md.write_text("x\n", encoding="utf-8")
    table = tmp_path / "d.csv"
    table.write_text("source_url\nhttps://x.example.com/\n", encoding="utf-8")
    text_files, csv_files = cl.resolve_only_files(["docs/t.md", str(table)])   # relative and absolute both work
    assert text_files == [md]
    assert csv_files == [table]
    with pytest.raises(FileNotFoundError):
        cl.resolve_only_files(["docs/missing.md"])      # a typo must be an error, not an empty "clean" report


def _patch_main_environment(monkeypatch, tmp_path, results_by_url):
    """Point main() at a throwaway project: no network, no real cache, report
    files written under tmp_path only."""
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "results" / "tables").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cl, "ROOT", tmp_path)
    monkeypatch.setattr(cl, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(cl, "TABLES", tmp_path / "results" / "tables")
    monkeypatch.setattr(cl, "CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(cl, "TEXT_GLOBS", [("docs", "*.md")])
    monkeypatch.setattr(cl, "CSV_GLOBS", [])
    monkeypatch.setattr(cl, "preflight_network_check", lambda: True)
    monkeypatch.setattr(cl, "load_cache", lambda: {})
    monkeypatch.setattr(cl, "save_cache", lambda cache: None)
    seen = {"urls": None, "force": None}

    def fake_run_checks(urls, **kwargs):
        seen["urls"] = list(urls)
        seen["force"] = kwargs["force"]
        return {u: results_by_url[u] for u in urls}

    monkeypatch.setattr(cl, "run_checks", fake_run_checks)
    return seen


def test_main_only_checks_just_those_files_and_leaves_the_report_files_alone(tmp_path, monkeypatch, capsys):
    ok_url, gone_url, other_url = "https://ok.example.com/a", "https://gone.example.com/b", "https://other.example.com/c"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "SOURCES.md").write_text(f"{ok_url}\n{gone_url}\n", encoding="utf-8")
    (tmp_path / "docs" / "OTHER.md").write_text(f"{other_url}\n", encoding="utf-8")
    seen = _patch_main_environment(monkeypatch, tmp_path, {
        ok_url: cl.CheckResult(url=ok_url, ok=True, classification="ok", status_code=200),
        gone_url: cl.CheckResult(url=gone_url, ok=False, classification="not_found", status_code=404, error="HTTP 404",
                                 wayback_available=True, wayback_snapshot_url="http://web.archive.org/web/2020/x"),
    })
    assert cl.main(["--force", "--only", "docs/SOURCES.md"]) == 0
    assert sorted(seen["urls"]) == sorted([ok_url, gone_url])      # OTHER.md was not scanned
    assert seen["force"] is True
    out = capsys.readouterr().out
    assert "checked 2 unique URLs in 1 file(s): 1 ok, 1 broken (report files not rewritten)." in out
    assert "classification counts: not_found 1, ok 1" in out
    assert gone_url in out and "docs/SOURCES.md:2" in out and "http://web.archive.org/web/2020/x" in out
    # the whole-project report files were NOT written by the partial scan
    assert not (tmp_path / "results" / "tables" / "link_check.csv").exists()
    assert not (tmp_path / "results" / "link_check.md").exists()


def test_main_without_only_still_scans_everything_and_writes_both_report_files(tmp_path, monkeypatch, capsys):
    a_url, b_url = "https://a.example.com/", "https://b.example.com/"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "A.md").write_text(f"{a_url}\n", encoding="utf-8")
    (tmp_path / "docs" / "B.md").write_text(f"{b_url}\n", encoding="utf-8")
    seen = _patch_main_environment(monkeypatch, tmp_path, {
        a_url: cl.CheckResult(url=a_url, ok=True, classification="ok", status_code=200),
        b_url: cl.CheckResult(url=b_url, ok=True, classification="ok", status_code=200),
    })
    assert cl.main([]) == 0
    assert sorted(seen["urls"]) == [a_url, b_url]
    assert (tmp_path / "results" / "tables" / "link_check.csv").exists()
    assert (tmp_path / "results" / "link_check.md").exists()
    assert "checked 2 unique URLs: 2 ok, 0 broken. Wrote" in capsys.readouterr().out


def test_main_only_with_a_missing_file_exits_two_and_checks_nothing(tmp_path, monkeypatch, capsys):
    seen = _patch_main_environment(monkeypatch, tmp_path, {})
    assert cl.main(["--only", "docs/does_not_exist.md"]) == 2
    assert seen["urls"] is None
    assert "does_not_exist.md" in capsys.readouterr().err


# ---------------------------------------------------------------- real-network smoke test
def test_check_url_against_real_site():
    """One real request against a stable, always-up URL, same pattern as the
    other jobs' tests: skip (don't fail) if this machine has no network."""
    session = requests.Session()
    session.headers.update({"User-Agent": cl.USER_AGENT})
    limiter = cl.DomainRateLimiter(0.0)
    try:
        result = cl.check_url(session, "https://www.google.com", limiter, timeout=10, retries=1)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"network unavailable: {e}")
    if result.status_code is None:            # no answer from the site itself: offline, or a proxy refuses the host
        pytest.skip(f"network unavailable: {result.error}")
    assert result.ok is True
    assert result.classification == "ok"
