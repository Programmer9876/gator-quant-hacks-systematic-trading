"""
Independent skeptical review tests for job "links" (src/check_links.py), rounds 1-2.

Run:  python -m pytest tests/test_links_review.py -q

What this checks (on top of the builder's tests/test_check_links.py):
  1. classification logic on a scripted set of known-good / known-bad responses
     (HEAD->GET fallback, 401/403/429 vs 404/410 vs 5xx, retry counts)
  2. where_found accuracy (line numbers, CSV row numbers, de-dup across files)
  3. politeness: per-domain spacing, max-concurrency cap, browser UA, 20 s timeout
  4. no secrets / API keys in anything the checker logs
  5. the Wayback fallback (only for broken links, parsed correctly)
  6. a few real-network checks on known-good / known-bad URLs (skipped offline)

Tests marked xfail document defects found in review (they describe the
behaviour the spec wants; they flip to XPASS once the builder fixes them).
Everything except section 6 is offline -- HTTP is faked.
"""
from __future__ import annotations

import csv
import re
import threading
import time
from pathlib import Path

import pytest
import requests

from src import check_links as cl

ROOT = Path(__file__).resolve().parents[1]
LINK_CSV = ROOT / "results" / "tables" / "link_check.csv"
LINK_MD = ROOT / "results" / "link_check.md"


# ---------------------------------------------------------------- fakes
class Resp:
    def __init__(self, status=200, url="https://x.example.com/", json_data=None):
        self.status_code = status
        self.url = url
        self._json = json_data

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._json


class Scripted:
    """Fake session: each call pops the next (method, outcome) off the script."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def _next(self, method, url, **kw):
        self.calls.append((method, url, kw))
        exp, out = self.script.pop(0)
        assert exp == method, f"expected {exp}, got {method}"
        if isinstance(out, Exception):
            raise out
        return out

    def head(self, url, **kw):
        return self._next("HEAD", url, **kw)

    def get(self, url, **kw):
        return self._next("GET", url, **kw)


NO_WAIT = cl.DomainRateLimiter(0.0)


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)


# ================================================================ 1. classification
@pytest.mark.parametrize(
    "script, want_ok, want_class, want_methods",
    [
        # known-good: plain 200, redirect already followed (final 200)
        ([("HEAD", Resp(200))], True, "ok", ["HEAD"]),
        # HEAD not allowed -> GET works
        ([("HEAD", Resp(405)), ("GET", Resp(200))], True, "ok", ["HEAD", "GET"]),
        # bot block on HEAD and GET -> blocked_by_site
        ([("HEAD", Resp(403)), ("GET", Resp(403))], False, "blocked_by_site", ["HEAD", "GET"]),
        ([("HEAD", Resp(429)), ("GET", Resp(429))], False, "blocked_by_site", ["HEAD", "GET"]),
        ([("HEAD", Resp(401))], False, "blocked_by_site", ["HEAD"]),
        # HEAD blocked but GET reveals the page is really gone -> not_found wins
        ([("HEAD", Resp(403)), ("GET", Resp(404))], False, "not_found", ["HEAD", "GET"]),
        # known-bad: a 404 on HEAD is confirmed with GET (some sites answer HEAD wrongly), a 410 is final
        ([("HEAD", Resp(404)), ("GET", Resp(404))], False, "not_found", ["HEAD", "GET"]),
        ([("HEAD", Resp(404)), ("GET", Resp(200))], True, "ok", ["HEAD", "GET"]),
        ([("HEAD", Resp(410))], False, "not_found", ["HEAD"]),
        # server error after GET fallback -> error (not 'blocked', not 'not_found')
        ([("HEAD", Resp(503)), ("GET", Resp(503))], False, "error", ["HEAD", "GET"]),
    ],
)
def test_classification_matrix(script, want_ok, want_class, want_methods):
    s = Scripted(script)
    r = cl.check_url(s, "https://x.example.com/p", NO_WAIT, retries=0)
    assert r.ok is want_ok
    assert r.classification == want_class
    assert [c[0] for c in s.calls] == want_methods
    assert s.script == []  # every scripted response consumed, nothing extra


def test_default_two_retries_means_three_attempts_per_method(no_sleep):
    # spec: "2 retries" -> HEAD tried 3x, then GET tried 3x. Round 2: a persistent
    # reset (not DNS) then gets ONE extra GET with a plain UA (the FRED fix), and if
    # that also resets the verdict is blocked_by_site (bot defense), not error.
    err = requests.ConnectionError("Connection aborted: ConnectionResetError(10054)")
    s = Scripted([("HEAD", err)] * 3 + [("GET", err)] * 4)
    r = cl.check_url(s, "https://dead.example.com/", NO_WAIT)  # default retries
    assert cl.DEFAULT_RETRIES == 2
    assert [c[0] for c in s.calls] == ["HEAD"] * 3 + ["GET"] * 4
    # only the very last call overrides the UA, and only per call
    assert [("headers" in kw) for _m, _u, kw in s.calls] == [False] * 6 + [True]
    assert s.calls[-1][2]["headers"] == {"User-Agent": cl.PLAIN_USER_AGENT}
    assert r.ok is False and r.classification == "blocked_by_site"


def test_non_transient_error_is_not_retried(no_sleep):
    # TooManyRedirects is not transient: one HEAD, one GET, no retry loop
    s = Scripted([("HEAD", requests.TooManyRedirects("loop")),
                  ("GET", requests.TooManyRedirects("loop"))])
    r = cl.check_url(s, "https://loop.example.com/", NO_WAIT, retries=2)
    assert len(s.calls) == 2
    assert r.classification == "error"


def test_every_request_uses_20s_timeout_and_follows_redirects():
    s = Scripted([("HEAD", Resp(403)), ("GET", Resp(200))])
    cl.check_url(s, "https://x.example.com/", NO_WAIT, retries=0)
    assert cl.DEFAULT_TIMEOUT == 20.0
    for _m, _u, kw in s.calls:
        assert kw["timeout"] == 20.0
        assert kw["allow_redirects"] is True


def test_browser_user_agent():
    assert cl.USER_AGENT.startswith("Mozilla/5.0")


def test_checked_at_utc_is_iso_utc():
    r = cl.check_url(Scripted([("HEAD", Resp(200))]), "https://x.example.com/", NO_WAIT, retries=0)
    assert r.checked_at_utc.endswith("+00:00")


# fixed in round 2 (was a round-1 xfail)
def test_head_429_then_get_reset_should_stay_blocked(no_sleep):
    s = Scripted([("HEAD", Resp(429)), ("GET", requests.ConnectionError("reset"))])
    r = cl.check_url(s, "https://x.example.com/", NO_WAIT, retries=0)
    assert r.classification == "blocked_by_site"


# ================================================================ 2. where_found accuracy
def test_where_found_lines_and_dedup(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(
        "intro\n"
        "see https://dup.example.com/x and https://b.example.com/y.\n"   # line 2, two URLs
        "\n"
        "again https://dup.example.com/x\n",                            # line 4, same URL again
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "events.csv").write_text(
        'name,notes,source\n'
        '"ev1","multi\nline note https://ignored.example.com/n",https://dup.example.com/x\n'
        'ev2,,https://c.example.com/z\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cl, "ROOT", tmp_path)
    monkeypatch.setattr(cl, "TEXT_GLOBS", [("docs", "*.md")])
    monkeypatch.setattr(cl, "CSV_GLOBS", [("data", "*.csv")])

    hits = cl.collect_all_hits()
    assert hits["https://dup.example.com/x"] == [
        "data/events.csv:row1(source)", "docs/a.md:2", "docs/a.md:4"]
    assert hits["https://b.example.com/y"] == ["docs/a.md:2"]     # trailing '.' stripped
    # CSV rows are data rows (a quoted multi-line field does not shift numbering)
    assert hits["https://c.example.com/z"] == ["data/events.csv:row2(source)"]
    # URL in a non source/url/citation column is NOT collected
    assert "https://ignored.example.com/n" not in hits


def test_committed_where_found_points_at_real_lines():
    """Every where_found in results/tables/link_check.csv must point to a line /
    row that actually contains the URL -- for files NOT modified after the run
    (other workflows keep editing docs, which legitimately makes line numbers stale
    until the final re-run)."""
    if not LINK_CSV.exists():
        pytest.skip("link_check.csv not generated yet")
    run_mtime = LINK_CSV.stat().st_mtime
    rows = list(csv.DictReader(LINK_CSV.open(encoding="utf-8")))
    cache, bad, checked = {}, [], 0
    for r in rows:
        # round 2: placeholder URLs are now extracted whole, so they are checked too
        for loc in r["where_found"].split("; "):
            m = re.match(r"(.+):row(\d+)\((.+)\)$", loc)
            path = ROOT / (m.group(1) if m else loc.rsplit(":", 1)[0])
            if not path.exists() or path.stat().st_mtime > run_mtime:
                continue  # file edited after the run -> stale is expected
            checked += 1
            if m:
                key = ("csv", path)
                if key not in cache:
                    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
                        cache[key] = list(csv.DictReader(fh))
                cell = cache[key][int(m.group(2)) - 1].get(m.group(3), "")
                if r["url"] not in cell:
                    bad.append(loc)
            else:
                if path not in cache:
                    cache[path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
                if r["url"] not in cache[path][int(loc.rsplit(":", 1)[1]) - 1]:
                    bad.append(loc)
    assert checked > 0
    assert bad == [], f"where_found points at wrong line/row: {bad[:10]}"


# fixed in round 2 (was a round-1 xfail)
def test_angle_bracket_placeholder_is_treated_as_template(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("# https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf\n",
                 encoding="utf-8")
    hits = cl.extract_from_text(f)
    assert len(hits) == 1
    assert cl.is_template_url(hits[0].url)


def test_markdown_link_and_bold_extraction():
    line = "see [https://a.example.com/x](https://a.example.com/x) and **https://b.example.com/y**"
    urls = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert set(urls) == {"https://a.example.com/x", "https://b.example.com/y"}
    line = "[https://a.example.com/x](https://c.example.com/z_(1)) and https://d.example.com/q[1]"        # two addresses, both kept
    assert [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)] == [
        "https://a.example.com/x", "https://c.example.com/z_(1)", "https://d.example.com/q[1]"]


# ================================================================ 3. politeness
def test_same_domain_spacing_under_threads():
    lim = cl.DomainRateLimiter(0.2)
    stamps = []
    lock = threading.Lock()

    def hit():
        lim.wait("same.example.com")
        with lock:
            stamps.append(time.monotonic())

    ts = [threading.Thread(target=hit) for _ in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stamps.sort()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    # The limiter hands out time slots exactly `delay` apart, but each thread
    # sleeps OUTSIDE the lock, so OS wake-up jitter (Windows ~15-50 ms under
    # load) can make two real sends land a bit closer than `delay`. Check the
    # overall pacing tightly and individual gaps loosely.
    assert stamps[-1] - stamps[0] >= 4 * 0.2 - 0.02, gaps
    assert min(gaps) >= 0.1, gaps


def test_different_domains_not_serialized():
    lim = cl.DomainRateLimiter(1.0)
    t0 = time.monotonic()
    for i in range(5):
        lim.wait(f"d{i}.example.com")
    assert time.monotonic() - t0 < 0.5


class _ConcurrencyProbe:
    """Fake requests.Session for run_checks: tracks how many requests are in
    flight at once and the time of every request per host."""

    def __init__(self, status_by_host, wayback_json=None):
        self.headers = {}
        self.status_by_host = status_by_host
        self.wayback_json = wayback_json or {"archived_snapshots": {}}
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.times = {}
        self.urls = []

    def _req(self, url, **kw):
        host = requests.utils.urlparse(url).netloc
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.times.setdefault(host, []).append(time.monotonic())
            self.urls.append((url, kw.get("params")))
        time.sleep(0.03)
        with self.lock:
            self.in_flight -= 1
        if host == "archive.org":
            return Resp(200, url, json_data=self.wayback_json)
        return Resp(self.status_by_host.get(host, 200), url)

    def head(self, url, **kw):
        return self._req(url, **kw)

    def get(self, url, **kw):
        return self._req(url, **kw)


def _run(monkeypatch, tmp_path, probe, urls, **kw):
    monkeypatch.setattr(cl, "CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(cl.requests, "Session", lambda: probe)
    args = dict(max_concurrent=8, timeout=20.0, retries=2, domain_delay=0.0,
                cache={}, ttl_hours=12.0, force=True, offline=False)
    args.update(kw)
    return cl.run_checks(urls, **args)


def test_max_concurrency_cap(monkeypatch, tmp_path):
    probe = _ConcurrencyProbe({})
    urls = [f"https://h{i}.example.com/p" for i in range(40)]
    _run(monkeypatch, tmp_path, probe, urls, max_concurrent=3)
    assert probe.max_in_flight <= 3
    assert probe.max_in_flight >= 2  # sanity: it is actually concurrent


def test_each_unique_url_checked_once(monkeypatch, tmp_path):
    probe = _ConcurrencyProbe({})
    urls = ["https://a.example.com/1", "https://a.example.com/2", "https://b.example.com/1"]
    _run(monkeypatch, tmp_path, probe, urls)
    checked = [u for u, _p in probe.urls if "archive.org" not in u]
    assert sorted(checked) == sorted(urls)  # one HEAD each, nothing re-requested


def test_cache_prevents_recheck(monkeypatch, tmp_path):
    probe = _ConcurrencyProbe({})
    cache = {}
    _run(monkeypatch, tmp_path, probe, ["https://a.example.com/1"], cache=cache, force=False)
    n = len(probe.urls)
    _run(monkeypatch, tmp_path, probe, ["https://a.example.com/1"], cache=cache, force=False)
    assert len(probe.urls) == n  # second run served from cache


# ================================================================ 5. Wayback fallback
def test_wayback_only_queried_for_broken(monkeypatch, tmp_path):
    snap = "http://web.archive.org/web/2020/https://gone.example.com/x"
    probe = _ConcurrencyProbe(
        {"gone.example.com": 404, "blocked.example.com": 403},
        wayback_json={"archived_snapshots": {"closest": {"available": True, "url": snap}}},
    )
    urls = ["https://ok.example.com/a", "https://gone.example.com/x",
            "https://blocked.example.com/y", "https://t.example.com/{year}/x"]
    res = _run(monkeypatch, tmp_path, probe, urls)
    asked = sorted(p["url"] for u, p in probe.urls if "archive.org" in u)
    assert asked == ["https://blocked.example.com/y", "https://gone.example.com/x"]
    assert all(u.startswith(cl.WAYBACK_API) for u, p in probe.urls if "archive.org" in u)
    assert res["https://gone.example.com/x"].wayback_snapshot_url == snap
    assert res["https://gone.example.com/x"].wayback_available is True
    assert res["https://ok.example.com/a"].wayback_available is False
    assert res["https://t.example.com/{year}/x"].classification == "skipped_template"


def test_wayback_available_false_flag_is_respected():
    s = Scripted([("GET", Resp(200, json_data={"archived_snapshots": {"closest": {
        "available": False, "url": "http://web.archive.org/web/x"}}}))])
    assert cl.wayback_snapshot(s, "https://x.example.com/", NO_WAIT) == (False, "", "")


# fixed in round 2 (was a round-1 xfail)
def test_wayback_requests_respect_domain_spacing(monkeypatch, tmp_path):
    probe = _ConcurrencyProbe({f"g{i}.example.com": 404 for i in range(6)})
    urls = [f"https://g{i}.example.com/x" for i in range(6)]
    _run(monkeypatch, tmp_path, probe, urls, domain_delay=0.5)
    t = sorted(probe.times["archive.org"])
    gaps = [b - a for a, b in zip(t, t[1:])]
    assert min(gaps) >= 0.45, gaps


# ================================================================ 4. secrets
SECRET_RE = re.compile(
    r"(api[_-]?key|apikey|access[_-]?token|client[_-]?secret|password|passwd|"
    r"[?&](key|token|sig|signature|auth)=|bearer\s|AKIA[0-9A-Z]{16})", re.I)


@pytest.mark.parametrize("path", [LINK_CSV, LINK_MD, ROOT / "data/raw/web/link_check_cache.json"])
def test_no_secrets_in_logged_outputs(path):
    if not path.exists():
        pytest.skip(f"{path.name} not generated yet")
    text = path.read_text(encoding="utf-8", errors="replace")
    leaks = [m.group(0) for m in SECRET_RE.finditer(text)]
    assert leaks == [], f"secret-looking strings in {path.name}: {leaks[:5]}"


def test_query_secrets_are_redacted_before_logging(tmp_path):
    f = tmp_path / "x.py"
    f.write_text('URL = "https://api.example.com/series?id=X&api_key=abcd1234deadbeef"\n',
                 encoding="utf-8")
    hits = cl.extract_from_text(f)
    assert hits and "abcd1234deadbeef" not in hits[0].url
    f = tmp_path / "x.csv"
    f.write_text("source_url\nhttps://api.example.com/v?Access_Token=abcd1234deadbeef&id=7\n", encoding="utf-8")
    hits += cl.extract_from_csv(f)
    assert [h.url for h in hits] == ["https://api.example.com/series?id=X&api_key=<redacted>",
                                     "https://api.example.com/v?Access_Token=<redacted>&id=7"]
    s = Scripted([])                                                     # never sent anywhere, not even without the key
    assert {cl.check_url(s, h.url, NO_WAIT, retries=0).classification for h in hits} == {"skipped_template"} and s.calls == []
    assert cl.url_from_match("https://example.com/monkey=1?keyboard=us&page=2") == "https://example.com/monkey=1?keyboard=us&page=2"


# ================================================================ 6. real network (skips offline)
def _net_or_skip():
    try:
        requests.head("https://www.iana.org/", timeout=10)
    except requests.RequestException as e:
        pytest.skip(f"no network: {e}")


@pytest.mark.parametrize("url, want", [
    ("https://www.iana.org/domains/reserved", "ok"),
    ("https://example.com/", "ok"),
    ("https://www.iana.org/this-page-does-not-exist-review-test-404", "not_found"),
    ("https://no-such-host.invalid/", "error"),
])
def test_real_known_good_and_bad(url, want):
    _net_or_skip()
    s = requests.Session()
    s.headers.update({"User-Agent": cl.USER_AGENT})
    r = cl.check_url(s, url, cl.DomainRateLimiter(0.5), timeout=20, retries=0)
    assert r.classification == want, (r.status_code, r.error)


def test_real_wayback_lookup_finds_example_com():
    _net_or_skip()
    s = requests.Session()
    s.headers.update({"User-Agent": cl.USER_AGENT})
    ok, snap, err = cl.wayback_snapshot(s, "https://example.com/", cl.DomainRateLimiter(0.5))
    if not ok:
        pytest.skip("archive.org unreachable / throttled right now")
    assert "web.archive.org" in snap and "example.com" in snap



# ================================================================ ROUND 2 (after builder fixes)
class CountingLimiter(cl.DomainRateLimiter):
    """Rate limiter with no delay that records which domain every wait() was for."""

    def __init__(self):
        super().__init__(0.0)
        self.domains = []

    def wait(self, domain):
        self.domains.append(domain)


# ---- 1. classification: plain-UA fallback (FRED fix) and its edges
def test_fred_pattern_plain_ua_rescues_to_ok(no_sleep):
    # browser UA reset on HEAD and GET, plain UA answers 200 -> ok
    err = requests.ConnectionError("Connection aborted: RemoteDisconnected")
    s = Scripted([("HEAD", err), ("GET", err), ("GET", Resp(200, "https://fred.example.org/s"))])
    r = cl.check_url(s, "https://fred.example.org/s", NO_WAIT, retries=0)
    assert r.classification == "ok" and r.ok is True and r.status_code == 200


def test_plain_ua_404_is_not_found(no_sleep):
    err = requests.Timeout("read timed out")
    s = Scripted([("HEAD", err), ("GET", err), ("GET", Resp(404))])
    r = cl.check_url(s, "https://x.example.com/gone", NO_WAIT, retries=0)
    assert r.classification == "not_found"


@pytest.mark.parametrize("msg", [
    "HTTPSConnectionPool: NameResolutionError: Failed to resolve 'x' ([Errno 11001] getaddrinfo failed)",
    "[Errno -2] Name or service not known",
    "Temporary failure in name resolution",
])
def test_dns_failure_skips_plain_ua_and_stays_error(no_sleep, msg):
    # a DNS failure must never be relabelled 'blocked_by_site', and costs no extra request
    err = requests.ConnectionError(msg)
    s = Scripted([("HEAD", err), ("GET", err)])
    r = cl.check_url(s, "https://x.example.com/", NO_WAIT, retries=0)
    assert len(s.calls) == 2
    assert r.classification == "error"


def test_plain_ua_retry_goes_through_rate_limiter_and_leaves_session_alone(no_sleep):
    err = requests.ConnectionError("reset")
    s = Scripted([("HEAD", err), ("GET", err), ("GET", Resp(200))])
    s.headers = {"User-Agent": cl.USER_AGENT}
    lim = CountingLimiter()
    cl.check_url(s, "https://x.example.com/p", lim, retries=0)
    assert lim.domains == ["x.example.com"] * 3     # one wait per request, incl. the plain-UA one
    assert s.headers == {"User-Agent": cl.USER_AGENT}  # shared session never mutated


@pytest.mark.parametrize("exc", [
    requests.exceptions.SSLError("certificate verify failed: certificate has expired"),
    requests.ConnectionError("[WinError 10061] No connection could be made because the "
                             "target machine actively refused it"),
])
def test_tls_and_refused_are_not_called_bot_defense(no_sleep, exc):
    s = Scripted([("HEAD", exc), ("GET", exc), ("GET", exc)])
    r = cl.check_url(s, "https://x.example.com/", NO_WAIT, retries=0)
    assert r.classification == "error" and type(exc).__name__ in r.error and len(s.calls) == 2      # no third try as another browser


def test_api_allowlist_and_template_and_invalid_never_hit_network():
    lim = CountingLimiter()
    s = Scripted([])  # any request would IndexError
    for url, want in [
        (next(iter(cl.API_ENDPOINT_ALLOWLIST)), "api_endpoint"),
        ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE>", "skipped_template"),
        ("https://", "skipped_invalid"),
        ("https://assets", "skipped_invalid"),
    ]:
        r = cl.check_url(s, url, lim, retries=0)
        assert r.classification == want and r.ok is None
    assert s.calls == [] and lim.domains == []


def test_allowlist_is_exact_match_only():
    # a near-miss (real broken page under the same host) must still be checked
    s = Scripted([("HEAD", Resp(404)), ("GET", Resp(404))])
    r = cl.check_url(s, "https://opensky-network.org/api/does-not-exist", NO_WAIT, retries=0)
    assert r.classification == "not_found"


# ---- 2. extraction edge cases of the new URL_RE / normalize_url
@pytest.mark.parametrize("line, want", [
    ("see <https://a.example.com/x>.", "https://a.example.com/x"),                 # md autolink
    ("[w](https://en.wikipedia.org/wiki/Foo_(bar)).", "https://en.wikipedia.org/wiki/Foo_(bar)"),
    ("url = f'https://h.example.com/q?id=<CODE>'", "https://h.example.com/q?id=<CODE>"),
    ("x https://h.example.com/a/<y>/<m><y>.pdf, then", "https://h.example.com/a/<y>/<m><y>.pdf"),
    ("`https://h.example.com/c`", "https://h.example.com/c"),
])
def test_extraction_edges(line, want):
    urls = [cl.normalize_url(m.group(0)) for m in cl.URL_RE.finditer(line)]
    assert urls == [want]


def test_secret_files_are_never_scanned():
    scanned = {p.resolve() for p in cl.find_text_files() + cl.find_csv_files()}
    for name in (".env", "credentials.json"):
        assert (ROOT / name).resolve() not in scanned


def _local_secret_values():
    """Values from .env / credentials.json (kept in memory only, never printed)."""
    import json
    vals = set()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                v = line.split("=", 1)[1].strip().strip("\"'")
                if len(v) >= 6:
                    vals.add(v)
    cred = ROOT / "credentials.json"
    if cred.exists():
        stack = []
        try:
            stack.append(json.loads(cred.read_text(encoding="utf-8")))
        except ValueError:
            pass
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
            elif isinstance(o, str) and len(o) >= 6:
                vals.add(o)
    return vals


def test_secret_values_never_appear_in_outputs():
    vals = _local_secret_values()
    if not vals:
        pytest.skip("no local secret files")
    for p in (LINK_CSV, LINK_MD, ROOT / "data/raw/web/link_check_cache.json"):
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="replace")
            n = sum(1 for v in vals if v in text)
            assert n == 0, f"{n} secret value(s) found in {p.name}"


# ---- 3/5. Wayback: rate limiting, failure reporting, scope
def test_wayback_lookup_uses_limiter_on_archive_domain():
    lim = CountingLimiter()
    s = Scripted([("GET", Resp(200, json_data={"archived_snapshots": {}}))])
    assert cl.wayback_snapshot(s, "https://x.example.com/", lim) == (False, "", "")
    assert lim.domains == [cl.WAYBACK_DOMAIN] == ["archive.org"]
    assert s.calls[0][1] == cl.WAYBACK_API
    assert s.calls[0][2]["params"] == {"url": "https://x.example.com/"}


class _BadJsonResp(Resp):
    def json(self):
        raise ValueError("bad json")


@pytest.mark.parametrize("outcome", [Resp(429), Resp(503), requests.ConnectionError("down"),
                                     _BadJsonResp(200)])
def test_wayback_failure_is_reported_not_swallowed(outcome):
    s = Scripted([("GET", outcome)])
    ok, snap, err = cl.wayback_snapshot(s, "https://x.example.com/", NO_WAIT)
    assert ok is False and snap == "" and err != ""


def _row(url, line, lookup_error):
    return {"url": url, "where_found": f"docs/a.md:{line}", "status_code": 404,
            "final_url": "", "ok": False, "classification": "not_found", "error": "HTTP 404",
            "checked_at_utc": "", "wayback_available": False, "wayback_snapshot_url": "",
            "wayback_lookup_error": lookup_error}


def test_wayback_lookup_error_rendered_as_retry_in_markdown(tmp_path):
    rows = [_row("https://g.example.com/x", 1, "HTTPError: 429"),
            _row("https://h.example.com/y", 2, "")]
    md = tmp_path / "lc.md"
    cl.write_markdown(rows, md, n_files_scanned=1)
    lines = md.read_text(encoding="utf-8").splitlines()
    g = next(l for l in lines if "g.example.com" in l)
    h = next(l for l in lines if "h.example.com" in l)
    assert "lookup failed" in g and "no Wayback snapshot found" not in g
    assert "no Wayback snapshot found" in h


def test_blocked_rows_also_get_wayback(monkeypatch, tmp_path):
    # spec: "for broken ones query Wayback" - blocked_by_site counts as broken
    probe = _ConcurrencyProbe({"b.example.com": 403})
    _run(monkeypatch, tmp_path, probe, ["https://b.example.com/x"])
    asked = [p["url"] for u, p in probe.urls if "archive.org" in u]
    assert asked == ["https://b.example.com/x"]


def test_network_down_makes_no_requests_and_is_not_broken(monkeypatch, tmp_path):
    probe = _ConcurrencyProbe({})
    cache = {}
    res = _run(monkeypatch, tmp_path, probe, ["https://a.example.com/1"],
               network_available=False, cache=cache)
    assert probe.urls == []
    r = res["https://a.example.com/1"]
    assert r.classification == "network_down" and r.ok is not False  # not reported as broken
    assert "https://a.example.com/1" not in cache                    # not cached as a verdict


def test_committed_csv_counts_match_markdown():
    if not (LINK_CSV.exists() and LINK_MD.exists()):
        pytest.skip("outputs not generated yet")
    rows = list(csv.DictReader(LINK_CSV.open(encoding="utf-8")))
    md = LINK_MD.read_text(encoding="utf-8")
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    for k, n in counts.items():
        assert f"| {k} | {n} |" in md
    n_broken = sum(counts.get(k, 0) for k in ("not_found", "blocked_by_site", "error"))
    assert f"## Broken links ({n_broken})" in md
    assert len({r["url"] for r in rows}) == len(rows)  # one row per unique URL
    for r in rows:
        if r["classification"] in ("not_found", "blocked_by_site", "error"):
            assert r["checked_at_utc"]
            assert r["where_found"]


# ---- 6. real network, small hand-picked set (skips when offline)
@pytest.mark.parametrize("url, want", [
    ("https://www.iana.org/help/example-domains", "ok"),
    ("https://www.rfc-editor.org/rfc/rfc9110", "ok"),
    ("https://www.iana.org/zz-review-round2-missing-page", "not_found"),
    ("https://zz-review-round2.invalid/", "error"),
])
def test_real_small_set_round2(url, want):
    _net_or_skip()
    s = requests.Session()
    s.headers.update({"User-Agent": cl.USER_AGENT})
    r = cl.check_url(s, url, cl.DomainRateLimiter(0.5), timeout=20, retries=0)
    assert r.classification == want, (r.status_code, r.error)


def test_real_expired_cert_not_bot_defense():
    _net_or_skip()
    s = requests.Session()
    s.headers.update({"User-Agent": cl.USER_AGENT})
    r = cl.check_url(s, "https://expired.badssl.com/", cl.DomainRateLimiter(0.5), timeout=15, retries=0)
    if "proxy" in r.error.lower():
        pytest.skip(f"a proxy refuses the host: {r.error[:80]}")
    assert r.classification != "blocked_by_site"


def test_real_wayback_for_a_dead_link():
    _net_or_skip()
    s = requests.Session()
    s.headers.update({"User-Agent": cl.USER_AGENT})
    ok, snap, err = cl.wayback_snapshot(
        s, "https://api.finra.org/metadata/group/otcMarket/name/weeklySummary", cl.DomainRateLimiter(0.5))
    if err:
        pytest.skip(f"archive.org lookup failed right now: {err}")
    assert ok and "web.archive.org" in snap
