"""
check_citations.py   --  JOB "citations" (tooling fixes: job "citation_tooling")

Owns ONLY: this file, tests/test_check_citations.py. Reads whatever markdown
file it is pointed at (docs/THESIS.md, docs/thesis_sections/*.md, ...) but
never writes to it -- this is an auditor, not an editor.

WHAT THIS DOES
A thesis with "cite everything... and I mean everything" (notes/OWNER_DIRECTIVES.md)
is only as good as its citation bookkeeping. This script parses a markdown
document's numbered in-text citation markers (`[7]`, `[21][22]`, `[1,2]`,
`[1-3]`, `[1; 2; 3]`, `[1-3]` written with an en dash, or this project's own
local `[E7]`-style markers used in docs/thesis_sections/*.md before a merge
renumbers them) and its numbered reference-list entries (lines starting with
the same `[N]`/`[En]` form, followed by the actual citation text), and
cross-checks them:

  (a) in-text markers with no matching reference entry        -- "orphan marker"
  (b) reference entries never cited in the body of the document -- "uncited reference"
  (c) the same reference number defined more than once         -- "duplicate reference"
  (d) a reference entry with no URL and no DOI anywhere in it  -- "no URL/DOI" (flag only)

(a)/(b)/(c) are correctness problems (a reader cannot resolve the marker, or
the thesis carries a reference nobody's claim actually depends on, or two
different sources silently share one number) and make this script exit
non-zero. (d) is reported but is not itself an error: an internal project
record (notes/ENGINE_SPEC.md, docs/DECISIONS.md, a project data file) is a
legitimate reference with no URL by design, and this script has no way to
tell that apart from a reference that is missing a citable link by mistake --
a human (or the Opus citation auditor, per notes/ANALYSIS_PLAN.md) makes
that call, this script only flags candidates.

For (b), "cited" means cited OUTSIDE the reference list's own entries. A
marker that appears only inside another reference's entry ("[1] Smith ...,
see also [3]") does not make [3] cited: no claim in the body depends on it.
Such a reference is reported as uncited, with a note saying where the
in-reference mention is. For (a), every marker counts, wherever it appears:
a reference entry that points at an undefined number is just as unresolvable
as a body paragraph that does.

Optionally (--links), every URL found inside a reference-list entry is run
through src/check_links.py's own URL checker, reusing its functions
(check_url, DomainRateLimiter) and its on-disk cache (load_cache/save_cache,
cache_is_fresh) exactly as that script does, so a citation audit doesn't
re-download or re-rate-limit anything check_links.py already checked
recently; it does not write results/tables/link_check.csv (that file is
check_links.py's own output), only a short summary to the terminal.

CITATION GRAMMAR. Inside one pair of square brackets a marker is a list of
tokens. A token is a plain number ("7") or a local pre-merge number ("E7").
Tokens are separated by a comma or a semicolon ("1,2", "1; 2"), and a range is
two tokens joined by a hyphen or any dash character, hyphen-minus, en dash,
em dash, minus sign, non-breaking hyphen ("1-3", "1-3" with an en dash).
A range is expanded only when both ends are plain numbers, or both are "E"
numbers ("E1-E3"), start <= end, and the span is at most MAX_RANGE_SPAN; any
other range (reversed, mixed "1-E3", absurdly large) is kept as one literal
token so it shows up as an orphan marker instead of being silently dropped,
mis-expanded, or expanded into millions of tokens. A range that expands but
none of whose members is defined (a bracketed year span such as "[1990-2020]",
or a "[7-9]" pointing at nothing) is reported as ONE orphan marker, written as
the range, not as one orphan per member.

Three bracket shapes are never citations:
  * a bracket directly followed by "(" is a markdown link, "[7](url)";
  * a bracket whose opening "[" is backslash-escaped ("\\[7]" or "\\[7\\]"),
    which CommonMark renders as literal text; an escaped backslash followed
    by a live bracket ("\\\\[7]") is still a citation;
  * a bracket glued to a preceding word character ("prices[1]", "a[1]",
    "x_1[2]"), which reads as an index expression, not a citation. These are
    not counted but are listed in the output, so a citation written without
    the usual space ("model[1]") is visible rather than silently dropped --
    and, since it is not counted, the reference it meant to cite shows up as
    uncited rather than being hidden. Adjacent citations "[1][2]" are fine:
    "]" is not a word character.

WHAT COUNTS AS A REFERENCE DEFINITION. A line that opens with exactly one
bracketed token followed by text ("[7] Smith, J. ..."), optionally behind a
list bullet ("- [7] Smith ..."). Rules keep citation markers in ordinary prose
from being mistaken for definitions:

  * If the document has a heading that names the reference list ("References",
    "12. References", "Local references", "Bibliography", "Works cited",
    "Sources", "Citations"), only lines AT OR AFTER that heading can be
    definitions. A paragraph in the body that happens to open with a citation
    ("[2] shows that ...") is then correctly read as a citation. When several
    headings qualify (a body section titled "Sources" above the real
    "References" list, or a "References" list with a "Sources" sub-heading),
    the one followed by the most definition-like entries is the reference
    list's heading; the headings before it are included only when each of
    them is itself followed by at least two definition-like entries, so a
    body section holding a single "[2] shows ..." paragraph does not pull the
    reference region forward. The headings not used are named in the output.
    Without any such heading, every line is a candidate.
  * A candidate must open a new paragraph (first line of the file, or the
    previous line is blank, a heading, a horizontal rule or a code line). A
    marker that merely lands at the start of a hard-wrapped line in the middle
    of a sentence is therefore not a definition. Inside the reference region
    three further layouts are accepted without a preceding blank line: a
    bulleted entry ("- [7] ..."); a "tight" list entry whose number is
    larger than the previous definition's and keeps the list increasing
    ("[7] ..." directly after the lines of "[6] ...", or "[4] ..." directly
    after "[2] ..." when the next line-opening bracket, if any, is larger
    than 4); and a line-opening bracket whose number is ALREADY DEFINED
    earlier in the list ("[2] ..." directly after "[2] ...", or "[1] ..."
    directly after "[2] ..." when [1] exists). The last one is how a number
    repeated inside a tight list (no blank lines) is caught: before it was
    added, such a line was glued onto the previous entry as a "wrapped
    citation", the duplicate went unseen, and the check gave a false PASS.
    A wrapped citation that opens a line with a smaller or non-sequential
    number that is NOT defined anywhere, or a number the following entry then
    drops below, still stays part of the previous entry's text (and shows up
    as an orphan marker). The price of the last rule: a wrapped line that
    opens with a citation to an already-defined reference ("[5] Jones ...")
    is read as a second definition of [5] and FAILS loudly, with a note on
    the line, so re-wrap the sentence so the bracket is not the first thing
    on the line. A false FAIL is cheap to fix; a false PASS defeats the gate.

CODE AND COMMENT EXCLUSION. A markdown inline-code span, `` `[1]`-`[55]` ``,
is common in this project's own prose for *describing* citation notation (see
the note at the top of docs/thesis_sections/execution_liquidity.md) rather
than *using* it. Every real reference-list definition and every real in-text
citation in this project's markdown is bare (no surrounding backticks), so
citation markers inside a code span (single or multiple backticks, per
CommonMark's equal-length rule) are never real citations and are always
excluded before scanning, on both sides (definitions and in-text markers
alike). The same applies to anything inside a fenced (``` or ~~~) code block,
inside an indented code block (a line indented by four spaces or a tab that
follows a blank line, a heading or another such line; a four-space-indented
continuation line of a paragraph is prose, as in CommonMark), and inside an
HTML comment (<!-- ... -->, on one line or across several): those are skipped
entirely, so a bracketed token shown as example code, output or a commented-
out draft is never mistaken for a real citation or reference definition.

NOT SUPPORTED (stated so nobody assumes otherwise): markdown reference-link
definitions ("[1]: https://..."), numbered-list references ("1. Smith ..."),
setext (underlined) headings, and code spans that run across lines.

CLI
    python -m src.check_citations docs/THESIS.md            # audit only
    python -m src.check_citations docs/THESIS.md --links     # also check reference URLs
    python -m src.check_citations docs/THESIS.md --links --force   # ignore the link cache
    python -m src.check_citations docs/THESIS.md --sources docs/SOURCES.md   # which references does the bibliography lack?
    python -m src.check_citations docs/THESIS.md --sources docs/SOURCES.md --require-sources   # ... and fail if any

Exit code: 0 if there are no orphan markers, no uncited references and no
duplicate reference numbers; 1 otherwise (or 2 if the file itself can't be
read). The "no URL/DOI" flag and the --links result never affect the exit code;
--sources only reports the references a bibliography file lacks, and changes the
exit code (to 1) only together with --require-sources.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

# A single citation token: a plain reference number ("7", "21") or this
# project's local pre-merge style ("E7", "E21"). TOKEN is reused to build
# both the "one token" (reference definition) and "list of tokens inside one
# bracket" (in-text citation, which may group several) patterns below.
TOKEN = r"E?\d+"
# Every dash-like character accepted as a range separator: hyphen-minus,
# hyphen (U+2010), non-breaking hyphen (U+2011), figure dash (U+2012), en dash
# (U+2013), em dash (U+2014) and the minus sign (U+2212).
DASHES = "-‐‑‒–—−"
_SEP = r"\s*[,;]\s*"
_RANGE = r"\s*[" + DASHES + r"]\s*"
_GROUP_INNER = TOKEN + r"(?:(?:" + _SEP + r"|" + _RANGE + r")" + TOKEN + r")*"
# A real citation bracket: "[7]", "[21,22]", "[1-3]", "[E7]" -- never
# followed immediately by "(" (that would be a markdown link, "[7](url)",
# not a citation marker). Escaped brackets and index-like brackets are
# handled by _strip_escapes and the word-character check in parse_document.
CITATION_GROUP_RE = re.compile(r"\[\s*(" + _GROUP_INNER + r")\s*\](?!\()")
# A reference-list definition: a line that OPENS with exactly one bracketed
# token followed by real text (the citation itself) -- "[7] Smith, J. ...",
# optionally behind a list bullet ("- [7] Smith ..."). A grouped/listed
# bracket ("[1,2]", "[1-3]") never opens a definition: a reference list
# entry is always numbered by exactly one token.
DEF_LINE_RE = re.compile(r"^(\s*)(?:(?P<bullet>[-*+])\s+)?\[(?P<num>" + TOKEN + r")\]\s+(?=\S)")
# The heading that names the reference list. Deliberately strict: the whole
# heading text must be one of these words (optionally numbered, optionally
# "Local"/"Full"/"Complete"), so "### Data sources" or "## Sources of error"
# do not count.
REFS_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,6}\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:local\s+|full\s+|complete\s+)?"
    r"(?:references|reference\s+list|bibliography|works\s+cited|citations|sources)\s*:?\s*#*\s*$",
    re.IGNORECASE,
)
# A backslash followed by any ASCII punctuation character is a CommonMark
# escape (the punctuation is literal text). Matched left to right, so "\\"
# consumes both backslashes and a bracket after it stays live.
ESCAPE_RE = re.compile(r"\\[!-/:-@\[-`{-~]")
URL_RE = re.compile(r"https?://", re.IGNORECASE)
# A real DOI always has the "10.<4-9 digits>/<suffix>" shape. Earlier this also
# matched the bare word "doi" anywhere in the entry, which false-flagged any
# reference whose prose happens to contain that substring (e.g. "Doi Inthanon
# National Park") as having a DOI, silently suppressing the (d) no-URL/DOI
# flag for it. Matching only the actual identifier shape fixes that; every
# genuine "DOI: 10.xxxx/..." citation still matches via the digits, with or
# without the preceding word "DOI".
DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)
HEADING_OR_RULE_RE = re.compile(r"^\s*(#|---+\s*$|\*\*\*+\s*$)")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INDENTED_CODE_RE = re.compile(r"^( {4,}|\t)\S")
# A range wider than this is never expanded: expanding "[1-99999999999]"
# would build a huge token list for nothing, so it is kept as one literal
# token (which then surfaces as one orphan marker). A narrower range that
# resolves to nothing, such as a year span "[1990-2020]", IS expanded (its
# members are looked up) but is likewise reported as one orphan marker.
MAX_RANGE_SPAN = 500
# At least this many definition-like entries must follow a reference-list
# heading for it to pull the reference region forward when a later heading
# holds more entries (see "WHAT COUNTS AS A REFERENCE DEFINITION").
MIN_ENTRIES_TO_EXTEND_REGION = 2
# Hosts that answer a scripted request with a 403 / challenge page even
# though the link is fine in a browser (documented in
# docs/data/liquidity_sources.md section 1). A "blocked_by_site" result on one
# of these gets an explanatory note in the --links output.
BOT_DEFENSE_HOSTS = (
    "sec.gov", "ecfr.gov", "federalregister.gov", "finra.org", "nasdaqtrader.com",
    "aps.org", "jstor.org", "ssrn.com",
)


def _strip_code_spans(line: str) -> str:
    """Blank out inline code spans (same length, so positions/line numbers
    stay meaningful) before any citation-marker scan. Follows CommonMark's
    rule: a code span opens with a run of N backticks and closes at the next
    run of exactly N backticks on the line; an opener with no closer is
    literal text. See the module docstring's "CODE AND COMMENT EXCLUSION"."""
    out = list(line)
    runs = [(m.start(), m.end()) for m in re.finditer(r"`+", line)]
    i = 0
    while i < len(runs):
        start, end = runs[i]
        width = end - start
        j = i + 1
        while j < len(runs) and runs[j][1] - runs[j][0] != width:
            j += 1
        if j < len(runs):
            for k in range(start, runs[j][1]):
                out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _strip_escapes(line: str) -> str:
    """Blank out backslash escapes ("\\[", "\\]", "\\\\", ...) so an escaped
    bracket is literal text, not a citation; same length as the input."""
    return ESCAPE_RE.sub("  ", line)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def expand_token_pieces(raw: str) -> list[tuple[str, list[str]]]:
    """Split the inside of one bracket into its comma/semicolon-separated
    pieces and expand each: '1,3-5' -> [('1', ['1']), ('3-5', ['3','4','5'])].
    The piece text has its dash normalised to '-' and its spaces removed.

    A dash is expanded into a range only when BOTH sides are plain
    non-negative integers, or BOTH sides are 'E'-prefixed integers, with
    start <= end and (end - start) <= MAX_RANGE_SPAN. Anything else (a reversed
    '5-1', a mixed '1-E3', an absurdly wide '1-99999999999') is returned as one
    literal, un-expanded token so it shows up as an orphan marker instead of
    being silently dropped or mis-expanded.
    """
    normalised = raw.translate({ord(c): "-" for c in DASHES[1:]}).replace(";", ",")
    out: list[tuple[str, list[str]]] = []
    for piece in normalised.split(","):
        piece = piece.strip()
        if "-" in piece:
            a, _, b = piece.partition("-")
            a, b = a.strip(), b.strip()
            text = f"{a}-{b}"
            ma, mb = re.fullmatch(r"(E?)(\d+)", a), re.fullmatch(r"(E?)(\d+)", b)
            if ma and mb and ma.group(1) == mb.group(1):
                lo, hi = int(ma.group(2)), int(mb.group(2))
                if lo <= hi and hi - lo <= MAX_RANGE_SPAN:
                    out.append((text, [f"{ma.group(1)}{n}" for n in range(lo, hi + 1)]))
                    continue
            out.append((text, [text]))
            continue
        out.append((piece, [piece]))
    return out


def expand_token_group(raw: str) -> list[str]:
    """'7' -> ['7']; '1,2' -> ['1','2']; '1; 2' -> ['1','2']; '1-3' -> ['1','2','3'];
    'E7' -> ['E7']; '1,3-5' -> ['1','3','4','5']; 'E1-E3' -> ['E1','E2','E3'].
    Any dash character in DASHES counts as the range dash (an en dash from a
    word processor is common). See expand_token_pieces for the range rules."""
    return [tok for _, toks in expand_token_pieces(raw) for tok in toks]


@dataclass
class Reference:
    number: str
    line: int          # 1-indexed line of the "[N] ..." definition
    text: str           # the full entry's raw text (definition line + continuation)
    # True when this entry sits directly under another line (no blank line) and
    # was accepted as a definition only because its number was already defined.
    # Used to tell the reader it may be a wrapped citation, not a second entry.
    glued: bool = False


@dataclass
class CitationReport:
    path: Path
    citations: dict[str, list[int]] = field(default_factory=dict)       # token -> [line, ...], anywhere
    body_citations: dict[str, list[int]] = field(default_factory=dict)  # token -> [line, ...], outside reference entries
    reference_citations: dict[str, list[int]] = field(default_factory=dict)  # token -> [line, ...], inside reference entries
    references: dict[str, list[Reference]] = field(default_factory=dict)  # token -> [Reference, ...]
    orphan_markers: list[tuple[str, int]] = field(default_factory=list)
    uncited_references: list[str] = field(default_factory=list)
    duplicate_numbers: list[str] = field(default_factory=list)
    no_url_references: list[str] = field(default_factory=list)
    ignored_index_like: list[tuple[str, int]] = field(default_factory=list)  # ("prices[1]", line)
    refs_heading_line: int | None = None   # 1-indexed line of the reference-list heading, if any
    other_refs_headings: list[int] = field(default_factory=list)  # 1-indexed lines of qualifying headings not used

    @property
    def ok(self) -> bool:
        """True iff there is nothing that should block publishing: every
        in-text marker resolves, every reference is cited in the body, and no
        reference number is defined twice. A missing URL/DOI never affects this."""
        return not (self.orphan_markers or self.uncited_references or self.duplicate_numbers)

    def distinct_markers(self) -> int:
        """How many different markers the text cites. Each cited number that is
        a defined reference counts once (a range such as [1-3] cites three
        references, so it adds three); each orphan counts once as it is
        reported, so a year span such as [1990-2020] is ONE marker, not the 31
        numbers it expands to. (Counting every expanded member, as an earlier
        version did, made the summary claim more markers than the text holds.)"""
        cited_references = sum(1 for tok in self.citations if tok in self.references)
        orphans = {tok for tok, _ in self.orphan_markers}
        return cited_references + len(orphans)

    def summary_lines(self) -> list[str]:
        n_refs = len(self.references)
        n_markers = self.distinct_markers()
        lines = [
            f"{self.path}: {n_refs} reference(s) defined, {n_markers} distinct marker(s) cited in text.",
        ]
        if self.refs_heading_line is not None:
            line = (
                f"Reference list recognised from the heading at line {self.refs_heading_line}; "
                "definition-like lines above it are read as ordinary citations."
            )
            if self.other_refs_headings:
                at = ", ".join(str(n) for n in self.other_refs_headings)
                line += (
                    f" Other headings that could name a reference list (line(s) {at}) hold fewer "
                    "definition-like entries and were not used."
                )
            lines.append(line)
        else:
            lines.append(
                "No References heading found; reference definitions are recognised by the "
                "paragraph-start rule alone."
            )
        if self.ignored_index_like:
            lines.append(
                f"NOTE: {len(self.ignored_index_like)} bracket(s) glued to a preceding word were not counted "
                "as citations (they read as index expressions; add a space if a citation was meant):"
            )
            for text, ln in self.ignored_index_like:
                lines.append(f"  {text} at line {ln}")
        if self.orphan_markers:
            lines.append(f"ORPHAN MARKERS ({len(self.orphan_markers)}) -- cited but no reference entry exists:")
            for tok, ln in self.orphan_markers:
                note = " (a range none of whose members is defined)" if _is_expanded_range(tok) else ""
                lines.append(f"  [{tok}] at line {ln}{note}")
        else:
            lines.append("No orphan markers.")
        if self.uncited_references:
            lines.append(
                f"UNCITED REFERENCES ({len(self.uncited_references)}) -- defined but never cited in the body:"
            )
            for tok in self.uncited_references:
                ref = self.references[tok][0]
                inside = self.reference_citations.get(tok)
                if inside:
                    at = ", ".join(str(n) for n in inside)
                    lines.append(
                        f"  [{tok}] (defined at line {ref.line}; mentioned only inside other reference "
                        f"entries, at line(s) {at}, which does not count)"
                    )
                else:
                    lines.append(f"  [{tok}] (defined at line {ref.line})")
        else:
            lines.append("No uncited references.")
        if self.duplicate_numbers:
            lines.append(f"DUPLICATE REFERENCE NUMBERS ({len(self.duplicate_numbers)}):")
            for tok in self.duplicate_numbers:
                at = ", ".join(str(r.line) for r in self.references[tok])
                lines.append(f"  [{tok}] defined at lines {at}")
                glued = [r.line for r in self.references[tok] if r.glued]
                if glued:
                    where = ", ".join(str(n) for n in glued)
                    lines.append(
                        f"    (line(s) {where} sit directly under another line with no blank line; if one "
                        f'is really a wrapped citation, re-wrap the text so "[{tok}]" is not the first '
                        "thing on the line)"
                    )
        else:
            lines.append("No duplicate reference numbers.")
        if self.no_url_references:
            lines.append(
                f"FLAG: references with no URL/DOI found anywhere in their entry ({len(self.no_url_references)}) "
                "-- expected for an internal project record, worth a human glance otherwise:"
            )
            for tok in self.no_url_references:
                ref = self.references[tok][0]
                lines.append(f"  [{tok}] (line {ref.line})")
        else:
            lines.append("Every reference has a URL or DOI.")
        lines.append("PASS" if self.ok else "FAIL (see orphan/uncited/duplicate above)")
        return lines


def _is_expanded_range(tok: str) -> bool:
    """True for an orphan entry that stands for a whole expanded range
    ('7-9', 'E2-E4', '1990-2020'), as opposed to a single token or a literal
    un-expanded range."""
    m = re.fullmatch(r"(E?)(\d+)-(E?)(\d+)", tok)
    return bool(m and m.group(1) == m.group(3) and int(m.group(2)) <= int(m.group(4))
                and int(m.group(4)) - int(m.group(2)) <= MAX_RANGE_SPAN)


def _preprocess(raw_lines: list[str]) -> tuple[list[str], list[bool]]:
    """One pass over the raw lines that (1) blanks out HTML comments
    (<!-- ... -->, within a line or across lines; the blanked text keeps its
    length so positions stay meaningful) and (2) builds a skip mask that is
    True for every line inside a fenced code block (including the ```/~~~
    delimiter lines) and every line of an indented code block. A fence
    delimiter inside a comment is literal comment text, not a fence, and a
    "<!--" inside a fenced block is literal code, not a comment, as in
    CommonMark. Skipped lines are never scanned for citation markers or
    reference definitions."""
    lines = list(raw_lines)
    skip = [False] * len(raw_lines)
    in_fence = False
    in_comment = False
    prev_was_code = False
    for idx, raw in enumerate(raw_lines):
        line = raw
        if in_comment:
            end = line.find("-->")
            if end < 0:
                lines[idx] = " " * len(line)
                prev_was_code = False
                continue
            line = " " * (end + 3) + line[end + 3:]
            in_comment = False
        if in_fence:
            skip[idx] = True
            if FENCE_RE.match(raw):
                in_fence = False
            lines[idx] = line
            prev_was_code = True
            continue
        if FENCE_RE.match(line):
            in_fence = True
            skip[idx] = True
            lines[idx] = line
            prev_was_code = True
            continue
        if INDENTED_CODE_RE.match(line) and (
            idx == 0
            or raw_lines[idx - 1].strip() == ""
            or lines[idx - 1].strip() == ""
            or prev_was_code
            or HEADING_OR_RULE_RE.match(lines[idx - 1])
        ):
            skip[idx] = True
            lines[idx] = line
            prev_was_code = True
            continue
        prev_was_code = False
        while True:
            start = line.find("<!--")
            if start < 0:
                break
            end = line.find("-->", start + 4)
            if end < 0:
                line = line[:start] + " " * (len(line) - start)
                in_comment = True
                break
            line = line[:start] + " " * (end + 3 - start) + line[end + 3:]
        lines[idx] = line
    return lines, skip


def _starts_paragraph(lines: list[str], skip: list[bool], idx: int) -> bool:
    """True if line `idx` opens a new paragraph: it is the first line of the
    file, or the previous line is blank, a heading / horizontal rule, or a
    code line. A real reference-list entry always opens a new paragraph this
    way; a citation marker that merely lands at the start of a hard-wrapped
    line in the middle of an ordinary sentence does not (the line before it is
    itself mid-paragraph prose) -- this is what tells "[36] -- deliberately
    simple models..." (a wrapped *citation*, mid-paragraph) apart from
    "[36] Friedman, J. H. (2001)..." (a real *reference definition*, opening
    its own paragraph)."""
    if idx == 0:
        return True
    prev = lines[idx - 1]
    return prev.strip() == "" or bool(HEADING_OR_RULE_RE.match(prev)) or skip[idx - 1]


def _count_definition_like(lines: list[str], skip: list[bool], start: int, end: int) -> int:
    """How many lines in [start, end) look like reference definitions: a
    DEF_LINE_RE line that opens a paragraph, or one inside a run of lines that
    began with such a line (a tight list). Used only to choose between several
    headings that could name the reference list."""
    count = 0
    in_run = False
    for i in range(start, end):
        line = lines[i]
        if skip[i] or line.strip() == "" or HEADING_OR_RULE_RE.match(line):
            in_run = False
            continue
        if DEF_LINE_RE.match(line) and (in_run or _starts_paragraph(lines, skip, i)):
            count += 1
            in_run = True
    return count


def _find_references_start(lines: list[str], skip: list[bool]) -> tuple[int | None, list[int]]:
    """0-indexed line of the heading that starts the reference list (None if
    the document has no heading that names one), plus the 0-indexed lines of
    the other qualifying headings that were not used. See the module
    docstring for the choice rule when several headings qualify."""
    candidates = [idx for idx, line in enumerate(lines) if not skip[idx] and REFS_HEADING_RE.match(line)]
    if not candidates:
        return None, []
    scores = []
    for k, start in enumerate(candidates):
        end = candidates[k + 1] if k + 1 < len(candidates) else len(lines)
        scores.append(_count_definition_like(lines, skip, start + 1, end))
    best = max(range(len(candidates)), key=lambda k: (scores[k], -k))
    chosen = best
    while chosen > 0 and scores[chosen - 1] >= MIN_ENTRIES_TO_EXTEND_REGION:
        chosen -= 1
    return candidates[chosen], [c for k, c in enumerate(candidates) if k != chosen]


def _split_number(tok: str) -> tuple[str, int] | None:
    m = re.fullmatch(r"(E?)(\d+)", tok)
    return (m.group(1), int(m.group(2))) if m else None


def _follows_in_sequence(
    lines: list[str],
    skip: list[bool],
    idx: int,
    prev: str,
    cur: str,
    defined: Collection[str] = (),
) -> bool:
    """Inside a tight reference list (no blank line before line `idx`), is the
    line-opening bracket `cur` the next entry after `prev`? Yes when it is
    exactly prev + 1 with the same 'E' prefix; also yes when it is larger
    than prev and the next line-opening bracket after it (if any) is larger
    still, so the list keeps increasing across a numbering gap ("[2] ...",
    "[4] ..."). A wrapped citation that opens a line with a smaller number, or
    with a number the following entry then drops below ("[7] mentioned mid-
    sentence" followed by "[2] ..."), is not an entry.

    The look-ahead skips line-opening brackets whose number is already in
    `defined`: those are repeats of an earlier entry (see _definition_start),
    not the next entry, so a repeated "[2]" after a gap "[4]" does not make
    the "[4]" look like a number the list then drops below."""
    p, c = _split_number(prev), _split_number(cur)
    if not p or not c or p[0] != c[0] or c[1] <= p[1]:
        return False
    if c[1] == p[1] + 1:
        return True
    for j in range(idx + 1, len(lines)):
        if skip[j]:
            continue
        m = DEF_LINE_RE.match(lines[j])
        if m and m.group("num") not in defined:
            nxt = _split_number(m.group("num"))
            return bool(nxt and nxt[0] == c[0] and nxt[1] > c[1])
    return True


def _definition_start(
    lines: list[str],
    skip: list[bool],
    idx: int,
    refs_start: int | None,
    prev_number: str | None,
    defined: Collection[str] = (),
) -> re.Match | None:
    """A reference definition is a `[N] ...` bracket at the true start of its
    line (not code-span-stripped: a backtick-wrapped term at the start of a
    line, e.g. `` `data/vegas_events.csv` [55] ``, would otherwise be blanked
    to leading spaces and wrongly look like a line-starting bracket) that is
    not inside a code block or comment and passes the placement rules in the
    module docstring ("WHAT COUNTS AS A REFERENCE DEFINITION").

    `defined` holds the reference numbers defined so far, including the entry
    currently being gathered. A line-opening bracket with one of those numbers
    inside the reference region is a repeat of that number, so it is returned as
    a definition even with no blank line before it: the duplicate then shows up
    in `duplicate_numbers` instead of being glued onto the previous entry."""
    if skip[idx]:
        return None
    m = DEF_LINE_RE.match(lines[idx])
    if not m:
        return None
    if refs_start is not None and idx < refs_start:
        return None                      # body prose above the reference list
    if _starts_paragraph(lines, skip, idx):
        return m
    if refs_start is not None:           # inside the reference region only
        if m.group("bullet"):
            return m                     # a bullet always starts a list item
        if m.group("num") in defined:
            return m                     # tight list: a number defined earlier is a repeat (duplicate)
        if prev_number is not None and _follows_in_sequence(
            lines, skip, idx, prev_number, m.group("num"), defined
        ):
            return m                     # tight list: entry directly after the previous one
    return None


def _is_continuation_stop(
    lines: list[str],
    skip: list[bool],
    idx: int,
    refs_start: int | None,
    current_number: str,
    defined: Collection[str] = (),
) -> bool:
    """True if line `idx` ends the reference entry being gathered: a blank
    line, a markdown heading/horizontal rule, a code line, or the start of
    the NEXT reference definition (`defined` as in _definition_start)."""
    line = lines[idx]
    if line.strip() == "":
        return True
    if HEADING_OR_RULE_RE.match(line):
        return True
    if skip[idx]:
        return True
    if _definition_start(lines, skip, idx, refs_start, current_number, defined):
        return True
    return False


def parse_document(path: Path, text: str | None = None) -> CitationReport:
    """Parse one markdown file into a CitationReport. `text` lets tests pass
    content directly without writing a temp file; normal callers just pass a
    real path and leave `text` as None."""
    if text is None:
        text = path.read_text(encoding="utf-8-sig")   # tolerate a UTF-8 byte-order mark
    raw_lines = text.splitlines()
    n = len(raw_lines)
    report = CitationReport(path=path)
    lines, skip = _preprocess(raw_lines)
    refs_start, others = _find_references_start(lines, skip)
    report.refs_heading_line = None if refs_start is None else refs_start + 1
    report.other_refs_headings = [o + 1 for o in others]

    # ---- pass 1: reference-list definitions (and their multi-line text, for
    # the URL/DOI check) -- also remember which line indices OPEN a
    # definition, so pass 2 knows to blank just that leading bracket (not the
    # whole line: the rest of a reference's own text may legitimately cite a
    # different reference inline, e.g. a cross-reference between sources),
    # and which lines belong to any entry at all, so pass 2 can tell a body
    # citation from a mention inside the reference list.
    opens_definition: set[int] = set()
    entry_lines: set[int] = set()
    defined: set[str] = set()      # numbers defined so far, plus the entry being gathered
    prev_number: str | None = None
    i = 0
    while i < n:
        m = _definition_start(lines, skip, i, refs_start, prev_number, defined)
        if m:
            number = m.group("num")
            # "glued": no blank line above, accepted only because the number was already defined
            glued = number in defined and not m.group("bullet") and not _starts_paragraph(lines, skip, i)
            defined.add(number)
            start = i
            parts = [raw_lines[i]]
            j = i + 1
            while j < n and not _is_continuation_stop(lines, skip, j, refs_start, number, defined):
                parts.append(raw_lines[j])
                j += 1
            ref = Reference(number=number, line=start + 1, text="\n".join(parts), glued=glued)
            report.references.setdefault(number, []).append(ref)
            opens_definition.add(start)
            entry_lines.update(range(start, j))
            prev_number = number
            i = j
        else:
            i += 1

    # ---- pass 2: every in-text citation marker, anywhere in the document,
    # with code spans and escapes blanked out everywhere, code blocks and
    # comments skipped entirely, and each definition line's own leading "[N]"
    # blanked out too (so a reference never "cites itself" just by existing).
    range_pieces: list[tuple[str, list[str], int]] = []
    for idx in range(n):
        if skip[idx]:
            continue
        scan_line = _strip_escapes(_strip_code_spans(lines[idx]))
        if idx in opens_definition:
            scan_line = DEF_LINE_RE.sub(lambda m: " " * len(m.group(0)), scan_line, count=1)
        for gm in CITATION_GROUP_RE.finditer(scan_line):
            start = gm.start()
            if start > 0 and _is_word_char(scan_line[start - 1]):
                word_start = start
                while word_start > 0 and _is_word_char(scan_line[word_start - 1]):
                    word_start -= 1
                report.ignored_index_like.append((scan_line[word_start:gm.end()], idx + 1))
                continue
            target = report.reference_citations if idx in entry_lines else report.body_citations
            for piece_text, toks in expand_token_pieces(gm.group(1)):
                for tok in toks:
                    report.citations.setdefault(tok, []).append(idx + 1)
                    target.setdefault(tok, []).append(idx + 1)
                if len(toks) > 1:
                    range_pieces.append((piece_text, toks, idx + 1))

    # ---- derive findings
    covered: set[tuple[str, int]] = set()
    for piece_text, toks, ln in range_pieces:
        if all(tok not in report.references for tok in toks):
            report.orphan_markers.append((piece_text, ln))
            covered.update((tok, ln) for tok in toks)
    for tok, lines_ in report.citations.items():
        if tok not in report.references:
            report.orphan_markers.extend((tok, ln) for ln in lines_ if (tok, ln) not in covered)
    for num, refs in report.references.items():
        if len(refs) > 1:
            report.duplicate_numbers.append(num)
        if num not in report.body_citations:
            report.uncited_references.append(num)
        entry_text = "\n".join(r.text for r in refs)
        if not (URL_RE.search(entry_text) or DOI_RE.search(entry_text)):
            report.no_url_references.append(num)

    report.orphan_markers.sort(key=lambda t: (t[1], t[0]))
    report.duplicate_numbers.sort()
    report.uncited_references.sort()
    report.no_url_references.sort()
    return report


# ---------------------------------------------------------------- --links
def collect_reference_urls(report: CitationReport) -> dict[str, list[str]]:
    """{url: [reference_number, ...]} for every URL found inside any
    reference entry's own text (NOT every URL in the whole document --
    check_links.py already does that broader scan; this is specifically
    "the reference URLs" the task asks for)."""
    from src.check_links import URL_RE as LINK_URL_RE
    from src.check_links import normalize_url

    by_url: dict[str, set[str]] = {}
    for num, refs in report.references.items():
        for ref in refs:
            for m in LINK_URL_RE.finditer(ref.text):
                url = normalize_url(m.group(0))
                if url:
                    by_url.setdefault(url, set()).add(num)
    return {u: sorted(nums) for u, nums in sorted(by_url.items())}


def _is_bot_defense_host(url: str) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return any(host == h or host.endswith("." + h) for h in BOT_DEFENSE_HOSTS)


def _looks_like_api_endpoint(url: str) -> bool:
    """A data/API endpoint ("api.finra.org/...", ".../api/...") often rejects
    HEAD with 404 while answering GET with 200. check_links.py now retries a
    HEAD 404 with GET (the FINRA metadata URL is the case that needed it), so
    a 404 that survives both is more likely a bare URL that needs path/query
    parameters or an API key than a dead page; the note below says so."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().split(":")[0]
    return host.startswith("api.") or "/api/" in parsed.path.lower()


def run_link_check(report: CitationReport, force: bool = False) -> int:
    """Run src.check_links's own URL checker against every URL found inside
    this document's reference list, reusing its functions and its on-disk
    cache (never check_links.py's own CSV/markdown output -- that file is
    check_links.py's, not this script's). Prints a short summary; returns
    the number of broken (not_found/blocked_by_site/error) URLs found."""
    from src import check_links as cl

    url_map = collect_reference_urls(report)
    if not url_map:
        print("No URLs found in any reference entry.")
        return 0

    cache = cl.load_cache()
    network_available = cl.preflight_network_check()
    if not network_available:
        print("WARNING: no network at run time -- uncached reference URLs will be reported as network_down.")
    results = cl.run_checks(
        list(url_map.keys()),
        max_concurrent=cl.DEFAULT_MAX_CONCURRENT,
        timeout=cl.DEFAULT_TIMEOUT,
        retries=cl.DEFAULT_RETRIES,
        domain_delay=cl.DEFAULT_DOMAIN_DELAY,
        cache=cache,
        ttl_hours=cl.DEFAULT_CACHE_TTL_HOURS,
        force=force,
        offline=False,
        network_available=network_available,
    )
    cl.save_cache(cache)

    n_ok = sum(1 for r in results.values() if r.classification == "ok")
    broken = [u for u, r in results.items() if r.classification in ("not_found", "blocked_by_site", "error")]
    print(f"Checked {len(url_map)} reference URL(s): {n_ok} ok, {len(broken)} broken.")
    for u in sorted(broken):
        r = results[u]
        refs = ",".join(f"[{n}]" for n in url_map[u])
        note = ""
        if r.classification == "blocked_by_site" and _is_bot_defense_host(u):
            note = (" -- this host is known to answer scripted default user agents with 403/challenge "
                    "pages (docs/data/liquidity_sources.md section 1); usually bot defense, not a dead "
                    "link, so confirm in a browser")
        elif r.classification == "not_found" and _looks_like_api_endpoint(u):
            note = (" -- looks like an API endpoint; check_links.py already retried the 404 with a GET, so "
                    "the bare URL may need path/query parameters or an API key rather than being dead; "
                    "confirm by hand before treating it as dead")
        print(f"  BROKEN {u} ({r.classification}: {r.error}) -- cited by {refs}{note}")
    return len(broken)


# ---------------------------------------------------------------- --sources
# Is every reference of this document also listed in the project's bibliography
# (docs/SOURCES.md)? A reference counts as listed when ANY of these is found there:
#   * one of its DOIs ("10.1103/PhysRevX.1.021006");
#   * one of its URLs (compared without the scheme, "www." or a trailing slash);
#   * its first author's surname and its year on the SAME line of the file (a table row),
#     for books and reports that have no DOI or URL.
# Entries with no DOI or URL that name a project file or folder in backticks (`data/...`,
# `notes/...`, `_framework/`, `x.zip`) are internal records, not external sources, and are skipped.
SOURCES_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s|`<>\"')\],;]+")
SOURCES_URL_RE = re.compile(r"https?://[^\s|`<>\"']+")
INTERNAL_RECORD_RE = re.compile(r"`[^`\s]*(?:/|\.(?:csv|py|md|zip|txt|json|parquet|xls))[^`]*`")
AUTHOR_YEAR_RE = re.compile(r"([A-Z][A-Za-zÀ-ÿ'’-]+)[^()]{0,80}?\(?((?:19|20)\d\d)")


def _normalize_for_lookup(url: str) -> str:
    url = unquote(url.strip().rstrip("/.,;)`"))
    return re.sub(r"^https?://(?:www\.)?", "", url, flags=re.IGNORECASE).lower()


def find_missing_from_sources(report: CitationReport, sources_text: str) -> list[tuple[str, str]]:
    """[(reference number, first 140 characters of the entry), ...] for every
    reference of `report` that the bibliography text does not list (see the block
    comment above for what counts as listed)."""
    haystack = unquote(sources_text).lower()
    lines = haystack.splitlines()
    missing: list[tuple[str, str]] = []
    for number, refs in report.references.items():
        text = re.sub(r"<!--.*?-->", " ", refs[0].text, flags=re.DOTALL)   # drop evidence comments
        flat = " ".join(text.split())
        flat = re.sub(r"^(?:[-*+]\s+)?\[[^\]]+\]\s*", "", flat)             # drop the entry's own "[N] "
        dois = [d.rstrip(".").lower() for d in SOURCES_DOI_RE.findall(flat)]
        urls = [_normalize_for_lookup(u) for u in SOURCES_URL_RE.findall(flat)]
        if not dois and not urls and INTERNAL_RECORD_RE.search(flat):
            continue                                                       # an internal record, not a source
        if any(d in haystack for d in dois) or any(u and u in haystack for u in urls):
            continue
        m = AUTHOR_YEAR_RE.search(flat)
        if m and any(m.group(1).lower() in ln and m.group(2) in ln for ln in lines):
            continue
        missing.append((number, flat[:140]))
    return missing


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("doc", type=Path, help="markdown file to audit, e.g. docs/THESIS.md")
    parser.add_argument(
        "--sources", type=Path, metavar="FILE",
        help="also report every reference of the document that FILE (the bibliography, docs/SOURCES.md) does not list",
    )
    parser.add_argument(
        "--require-sources", action="store_true",
        help="with --sources, exit 1 when any reference is missing from FILE (default: report only)",
    )
    parser.add_argument(
        "--links", action="store_true",
        help="also check every URL found in the reference list via src.check_links (reuses its cache)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="with --links, ignore the link-check cache and recheck every reference URL",
    )
    args = parser.parse_args(argv)

    if not args.doc.exists():
        print(f"error: {args.doc} not found", file=sys.stderr)
        return 2

    report = parse_document(args.doc)
    print("\n".join(report.summary_lines()))

    link_failures = 0
    if args.links:
        link_failures = run_link_check(report, force=args.force)

    sources_missing: list[tuple[str, str]] = []
    if args.sources is not None:
        if not args.sources.exists():
            print(f"error: {args.sources} not found", file=sys.stderr)
            return 2
        sources_missing = find_missing_from_sources(report, args.sources.read_text(encoding="utf-8-sig"))
        if sources_missing:
            print(f"NOT IN {args.sources} ({len(sources_missing)}) -- no DOI, URL or author+year of these references "
                  "is listed there:")
            for number, snippet in sources_missing:
                print(f"  [{number}] {snippet}")
        else:
            print(f"Every reference is listed in {args.sources}.")

    if not report.ok:
        return 1
    if args.require_sources and sources_missing:
        return 1
    if args.links and link_failures:
        # --links surfaces broken reference URLs but, per spec, only (a)/(b)/(c)
        # are the hard gate; a broken/blocked URL is reported, not fatal here,
        # since check_links.py's own run (with Wayback fallback) is the
        # authoritative pass for deciding what to actually fix.
        print(f"NOTE: {link_failures} reference URL(s) failed the link check above (non-fatal to this exit code).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
