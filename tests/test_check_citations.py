"""
Independent tester checks for job "citations" (src/check_citations.py).

Run:  python -m pytest tests/test_check_citations.py -q

Small, synthetic markdown documents only -- no dependency on the live content
of docs/THESIS.md (which keeps changing while other jobs write it) for the
pass/fail assertions. A couple of smoke tests at the bottom parse the real
project files (docs/THESIS.md, docs/thesis_sections/execution_liquidity.md)
and only assert that parsing doesn't crash and prints a sane summary --
never asserting the real THESIS.md is citation-clean, since that is exactly
the open question this script exists to answer, not something a test should
bake in as an expectation. (The section file is this job's own, fully written
document, so its smoke test does assert it is clean.)
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from src import check_citations as cc


# ---------------------------------------------------------------- expand_token_group
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("7", ["7"]),
        ("E7", ["E7"]),
        ("1,2", ["1", "2"]),
        ("1, 2", ["1", "2"]),
        ("1; 2; 3", ["1", "2", "3"]),
        ("1-3", ["1", "2", "3"]),
        ("1 - 3", ["1", "2", "3"]),
        ("1–3", ["1", "2", "3"]),      # en dash, as a word processor types it
        ("1—3", ["1", "2", "3"]),      # em dash
        ("1−3", ["1", "2", "3"]),      # minus sign
        ("1‑3", ["1", "2", "3"]),      # non-breaking hyphen
        ("1,3-5", ["1", "3", "4", "5"]),
        ("1, 3–5", ["1", "3", "4", "5"]),
        ("1;3-4", ["1", "3", "4"]),
        ("E1-E3", ["E1", "E2", "E3"]),
        ("E1–E3", ["E1", "E2", "E3"]),
        ("5", ["5"]),
    ],
)
def test_expand_token_group(raw, expected):
    assert cc.expand_token_group(raw) == expected


def test_expand_token_group_leaves_malformed_range_as_one_literal_token():
    # A reversed range, a range that mixes plain and 'E' numbers, and an
    # 'E'-range with a bare number on the right are not expanded -- they come
    # back as one literal (almost certainly orphan) token, dash normalised to
    # '-', rather than crashing or silently guessing.
    assert cc.expand_token_group("5-1") == ["5-1"]
    assert cc.expand_token_group("5–1") == ["5-1"]
    assert cc.expand_token_group("1-E3") == ["1-E3"]
    assert cc.expand_token_group("E1-3") == ["E1-3"]


def test_expand_token_group_caps_the_size_of_a_range():
    # exactly MAX_RANGE_SPAN apart still expands; one more does not, and an
    # absurd range returns instantly as a single literal token instead of
    # building a giant list.
    lo = 1
    hi = lo + cc.MAX_RANGE_SPAN
    assert len(cc.expand_token_group(f"{lo}-{hi}")) == cc.MAX_RANGE_SPAN + 1
    assert cc.expand_token_group(f"{lo}-{hi + 1}") == [f"{lo}-{hi + 1}"]
    started = time.time()
    assert cc.expand_token_group("1-99999999999") == ["1-99999999999"]
    assert time.time() - started < 1.0


# ---------------------------------------------------------------- CITATION_GROUP_RE / DEF_LINE_RE
def test_citation_group_regex_does_not_match_markdown_link_syntax():
    line = "See [1](https://example.com/page) for details."
    assert list(cc.CITATION_GROUP_RE.finditer(line)) == []


def test_citation_group_regex_does_not_match_escaped_brackets():
    assert list(cc.CITATION_GROUP_RE.finditer(r"A literal \[1\] is not a citation.")) == []


@pytest.mark.parametrize("marker", ["[1–3]", "[1; 2]", "[1, 2]", "[1-3]", "[E1-E3]", "[ 7 ]"])
def test_citation_group_regex_matches_every_supported_grouping(marker):
    assert len(list(cc.CITATION_GROUP_RE.finditer(f"A claim {marker}."))) == 1


def test_def_line_regex_matches_reference_definition_but_not_inline_pair():
    assert cc.DEF_LINE_RE.match("[7] Smith, J. (2020). A Paper. https://example.com/paper")
    # "[1][2] confirm..." starts with a bracket immediately followed by another
    # bracket (no separating space) -- never a reference definition.
    assert cc.DEF_LINE_RE.match("[1][2] confirm the dataset.") is None
    # a grouped bracket never opens a definition either
    assert cc.DEF_LINE_RE.match("[1,2] confirm the dataset.") is None


def test_def_line_regex_accepts_a_list_bullet():
    assert cc.DEF_LINE_RE.match("- [7] Smith, J. (2020).")
    assert cc.DEF_LINE_RE.match("* [E7] Smith, J. (2020).")


# ---------------------------------------------------------------- parse_document: clean doc
CLEAN_DOC = """\
# A tiny thesis

Jets into Vegas predict gaming volume [1]. The hedge is dollar-neutral [2,3].
Costs follow the usual square-root model [4-5].

## References

[1] Federal Aviation Administration, OPSNET. https://aspm.faa.gov/opsnet/sys/, accessed 2026-10-03.

[2] Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." Econometrica, 53(6), 1315-1335.
DOI: 10.2307/1913210.

[3] Example Exchange, "Rule 611." https://example.com/rule-611.

[4] Toth, B., et al. (2011). "Anomalous price impact..." Physical Review X, 1, 021006.
DOI: 10.1103/PhysRevX.1.021006.

[5] Bouchaud, J.-P., et al. (2018). Trades, Quotes and Prices. Cambridge University Press.
DOI: 10.1017/9781316659335.
"""


def test_clean_doc_passes_with_no_findings():
    report = cc.parse_document(Path("clean.md"), text=CLEAN_DOC)
    assert report.orphan_markers == []
    assert report.uncited_references == []
    assert report.duplicate_numbers == []
    assert report.no_url_references == []
    assert report.ok is True


def test_clean_doc_expands_grouped_and_ranged_markers():
    report = cc.parse_document(Path("clean.md"), text=CLEAN_DOC)
    for tok in ("1", "2", "3", "4", "5"):
        assert tok in report.citations, f"{tok} should have been cited via a group/range marker"


def test_clean_doc_reports_where_the_reference_list_starts():
    report = cc.parse_document(Path("clean.md"), text=CLEAN_DOC)
    assert report.refs_heading_line == 6          # "## References"
    assert any("heading at line 6" in line for line in report.summary_lines())


# ---------------------------------------------------------------- orphan marker
def test_orphan_marker_detected_and_fails():
    doc = """\
Some claim relies on a source [9].

## References

[1] Only reference actually defined. https://example.com/one
"""
    report = cc.parse_document(Path("orphan.md"), text=doc)
    assert ("9", 1) in report.orphan_markers
    assert report.ok is False


# ---------------------------------------------------------------- uncited reference
def test_uncited_reference_detected_and_fails():
    doc = """\
This sentence cites nothing at all.

## References

[1] Never actually cited anywhere above. https://example.com/one
"""
    report = cc.parse_document(Path("uncited.md"), text=doc)
    assert report.uncited_references == ["1"]
    assert report.ok is False


# ---------------------------------------------------------------- duplicate reference number
def test_duplicate_reference_number_detected_and_fails():
    doc = """\
Two different sources end up sharing one number [2].

## References

[2] First source. https://example.com/first

[2] Second, unrelated source re-using the same number. https://example.com/second
"""
    report = cc.parse_document(Path("dup.md"), text=doc)
    assert report.duplicate_numbers == ["2"]
    assert report.ok is False


# ---------------------------------------------------------------- no URL/DOI (flag, not a failure)
def test_reference_without_url_or_doi_is_flagged_but_does_not_fail():
    doc = """\
An internal decision is cited here [1].

## References

[1] An internal project record with no public link at all, by design.
"""
    report = cc.parse_document(Path("internal.md"), text=doc)
    assert report.no_url_references == ["1"]
    assert report.orphan_markers == []
    assert report.uncited_references == []
    assert report.duplicate_numbers == []
    assert report.ok is True  # the (d) flag never fails the gate on its own


def test_reference_with_bare_doi_no_url_is_not_flagged():
    doc = """\
A claim backed by a DOI-only reference [1].

## References

[1] Some Author (2020). A Paper With No Link, Only a DOI: 10.1000/xyz123.
"""
    report = cc.parse_document(Path("doi.md"), text=doc)
    assert report.no_url_references == []


def test_doi_regex_does_not_false_positive_on_the_word_doi_in_prose():
    # DOI_RE must only match an actual "10.xxxx/..." identifier, not the bare
    # substring "doi" -- a reference that happens to mention a place name
    # containing "Doi" must still be flagged as having no real URL/DOI.
    doc = """\
A claim about a park [1].

## References

[1] Some Author (2020). A Report on Doi Inthanon National Park, with no
link and no real DOI anywhere in this entry.
"""
    report = cc.parse_document(Path("doi_word.md"), text=doc)
    assert report.no_url_references == ["1"]


# ---------------------------------------------------------------- code-span exclusion
def test_backticked_bracket_notation_is_never_treated_as_a_real_citation():
    doc = """\
This file's own markers are local, `[E1]`-`[E3]`, renumbered later.
A real claim is cited normally [1].

## References

[1] A real reference. https://example.com/real
"""
    report = cc.parse_document(Path("codespan.md"), text=doc)
    # the backticked "[E1]"/"[E3]" must not show up as orphan markers, and
    # must not be treated as references needing a definition of their own
    assert report.orphan_markers == []
    assert report.ok is True
    assert "E1" not in report.citations
    assert "E3" not in report.citations


def test_backticked_text_never_mistaken_for_a_reference_definition():
    doc = """\
Some line of prose mentions `[9] not a real reference` as an example of
what NOT to write, inside a code span. A real claim is cited normally [1].

## References

[1] A real reference. https://example.com/real
"""
    report = cc.parse_document(Path("codespan2.md"), text=doc)
    assert "9" not in report.references
    assert "9" not in report.citations
    assert report.ok is True


def test_double_backtick_code_span_and_unmatched_backtick():
    # CommonMark: a code span closes at a backtick run of the SAME length; an
    # opener with no closer is literal text and must not swallow the line.
    doc = """\
Notation ``[9]`` is shown in a double-backtick span. A stray ` backtick
does not hide this real citation [1].

## References

[1] Ref. https://example.com/1
"""
    report = cc.parse_document(Path("ticks.md"), text=doc)
    assert "9" not in report.citations
    assert report.ok is True
    assert cc._strip_code_spans("a ``x`` b `y` c") == "a       b     c"
    assert cc._strip_code_spans("a ` b") == "a ` b"
    assert cc._strip_code_spans("`` a ` b ``") == " " * 11


# ---------------------------------------------------------------- fenced code block exclusion
def test_citation_inside_fenced_code_block_is_not_a_real_citation():
    doc = """\
A real claim is cited normally [1].

```
This example output mentions [3] but it is just illustrative text inside
a fenced code block, never an actual citation.
```

## References

[1] A real reference. https://example.com/real
"""
    report = cc.parse_document(Path("fence.md"), text=doc)
    assert "3" not in report.citations
    assert report.ok is True


def test_fenced_citation_cannot_hide_an_uncited_reference():
    # The silent-false-pass case: reference [3] is defined but the ONLY place
    # it is "cited" is inside a fenced code block. It must be reported uncited.
    doc = """\
A real claim is cited normally [1].

```python
print("see [3]")
```

## References

[1] A real reference. https://example.com/one

[3] Defined but never cited in prose. https://example.com/three
"""
    report = cc.parse_document(Path("fence_hide.md"), text=doc)
    assert report.uncited_references == ["3"]
    assert report.ok is False


def test_definition_looking_line_inside_fenced_code_block_is_not_a_real_reference():
    doc = """\
This file shows what NOT to write [1].

```
[9] This looks like a reference definition but it is inside a fenced
code block, so it must not be treated as a real one.
```

## References

[1] A real reference, cited above. https://example.com/real
"""
    report = cc.parse_document(Path("fence2.md"), text=doc)
    assert "9" not in report.references
    assert report.ok is True


def test_tilde_fence_is_also_excluded():
    doc = """\
Claim [1].

~~~
mentions [4] inside a tilde fence
~~~

## References

[1] Ref. https://example.com/one
"""
    report = cc.parse_document(Path("tilde.md"), text=doc)
    assert "4" not in report.citations
    assert report.ok is True


# ---------------------------------------------------------------- dash / semicolon groupings in prose
def test_en_dash_range_marks_every_member_as_cited():
    doc = """\
Three sources agree [1–3].

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2

[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("endash.md"), text=doc)
    assert report.uncited_references == []
    assert report.ok is True


def test_orphan_hidden_inside_an_en_dash_range_is_reported():
    doc = """\
Four sources agree [1–4].

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2

[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("endash_orphan.md"), text=doc)
    assert [tok for tok, _ in report.orphan_markers] == ["4"]
    assert report.ok is False


def test_semicolon_list_marks_every_member_as_cited():
    doc = """\
Two sources agree [1; 3].

## References

[1] First. https://example.com/1

[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("semicolon.md"), text=doc)
    assert report.ok is True
    assert set(report.citations) == {"1", "3"}


def test_huge_bracketed_range_is_a_single_orphan_not_a_million_tokens():
    doc = "A bracketed span [1-99999999999] appears.\n\n## References\n\n[1] Ref. https://example.com/1\n"
    started = time.time()
    report = cc.parse_document(Path("huge.md"), text=doc)
    assert time.time() - started < 2.0
    assert [tok for tok, _ in report.orphan_markers] == ["1-99999999999"]
    assert report.ok is False


# ---------------------------------------------------------------- local [En] markers (pre-merge sections)
def test_local_e_prefixed_markers_supported_end_to_end():
    doc = """\
backtrader fills the whole order at the next bar's open by default [E1].
This is because its default broker ignores volume entirely [E2].

## Local references

[E1] backtrader, "Broker" docs. https://www.backtrader.com/docu/broker/

[E2] backtrader, "Fillers" docs. https://www.backtrader.com/docu/filler/
"""
    report = cc.parse_document(Path("local.md"), text=doc)
    assert report.ok is True
    assert set(report.references.keys()) == {"E1", "E2"}
    assert set(report.citations.keys()) == {"E1", "E2"}


def test_local_e_range_marker_expands():
    doc = """\
Three local sources [E1-E3].

## Local references

[E1] One. https://example.com/1

[E2] Two. https://example.com/2

[E3] Three. https://example.com/3
"""
    report = cc.parse_document(Path("erange.md"), text=doc)
    assert report.ok is True
    assert set(report.citations) == {"E1", "E2", "E3"}


def test_mixed_plain_and_local_markers_in_one_bracket():
    doc = """\
Both kinds at once [1,E1].

## References

[1] Plain. https://example.com/1

[E1] Local. https://example.com/e1
"""
    report = cc.parse_document(Path("mixed.md"), text=doc)
    assert report.ok is True


# ---------------------------------------------------------------- a reference's own text may cite another
def test_reference_entry_may_itself_cite_a_different_reference():
    doc = """\
See the discussion below [1][2].

## References

[1] First source, which also points at the second one [2]. https://example.com/one

[2] Second source. https://example.com/two
"""
    report = cc.parse_document(Path("crossref.md"), text=doc)
    # reference [1]'s own text cites [2] again -- that's fine, not a
    # self-citation issue, and must not create any orphan/duplicate finding
    assert report.ok is True
    # [2] is cited at least twice: once in the body, once inside [1]'s own entry
    assert len(report.citations["2"]) >= 2


# ---------------------------------------------------------------- multi-line reference entries
def test_reference_entry_text_spans_wrapped_lines_until_blank_line():
    doc = """\
A long citation wraps across lines [1].

## References

[1] A Very Long Author Name, et al. (2020). "A Title That Wraps Across Several
Physical Lines In The Source File," Some Journal, 12(3), 45-67.
https://example.com/long-one

[2] A second, unrelated reference that must not be swallowed into [1]'s text.
https://example.com/two
"""
    report = cc.parse_document(Path("wrapped.md"), text=doc)
    assert "example.com/long-one" in report.references["1"][0].text
    assert "example.com/two" not in report.references["1"][0].text
    # [2] exists as its own reference, separate from [1]
    assert "2" in report.references


# ---------------------------------------------------------------- where definitions may appear
def test_marker_at_start_of_a_wrapped_line_is_a_citation_not_a_definition():
    # No References heading here, so only the paragraph-start rule protects
    # the wrapped "[3] at the start..." line from being read as a definition.
    doc = """\
A long sentence that wraps and cites a source, which is why the marker
[3] lands at the start of the next physical line.

[3] The real reference. https://example.com/three
"""
    report = cc.parse_document(Path("wrapmarker.md"), text=doc)
    assert len(report.references["3"]) == 1
    assert report.references["3"][0].line == 4
    assert 2 in report.citations["3"]
    assert report.ok is True
    assert report.refs_heading_line is None
    assert any("No References heading found" in line for line in report.summary_lines())


def test_body_paragraph_opening_with_a_citation_is_not_a_definition_when_a_references_heading_exists():
    doc = """\
The effect is small [1].

[2] shows that the effect is small.

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("bodycite.md"), text=doc)
    assert report.duplicate_numbers == []
    assert len(report.references["2"]) == 1
    assert report.references["2"][0].line == 9
    assert 3 in report.citations["2"]            # the body line is a citation of [2]
    assert report.ok is True


def test_without_a_references_heading_a_paragraph_opening_with_a_citation_is_still_ambiguous():
    # Documented limitation, pinned so a change is deliberate: with no
    # heading to tell the reference list apart from the body, a paragraph that
    # opens "[2] shows ..." cannot be distinguished from a definition of [2].
    doc = """\
The effect is small [1].

[2] shows that the effect is small.

[1] First. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("noheading.md"), text=doc)
    assert report.refs_heading_line is None
    assert report.duplicate_numbers == ["2"]


@pytest.mark.parametrize(
    "heading",
    [
        "## References", "# References", "### References", "## 12. References", "## 12 References",
        "## Local references", "## Bibliography", "## Works cited", "## Reference list",
        "## Sources", "## Citations", "## References:", "## REFERENCES",
    ],
)
def test_reference_list_headings_are_recognised(heading):
    doc = f"Claim [1].\n\n{heading}\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("heading.md"), text=doc)
    assert report.refs_heading_line == 3, heading
    assert report.ok is True


@pytest.mark.parametrize(
    "heading",
    ["### Data sources", "## Sources of error", "## Reference points", "## Notes on references", "## Pending references"],
)
def test_other_headings_are_not_taken_for_the_reference_list(heading):
    doc = f"Claim [1].\n\n{heading}\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("notheading.md"), text=doc)
    assert report.refs_heading_line is None, heading


def test_subheadings_inside_the_reference_list_do_not_end_the_reference_region():
    doc = """\
Claims [1] and [2].

## References

### Data sources

[1] A data source. https://example.com/1

### Software

[2] A package. https://example.com/2
"""
    report = cc.parse_document(Path("subheads.md"), text=doc)
    assert set(report.references) == {"1", "2"}
    assert report.ok is True


def test_a_heading_in_a_fenced_block_is_not_the_reference_heading():
    doc = """\
Claim [1].

```
## References
```

[1] Ref. https://example.com/1
"""
    report = cc.parse_document(Path("fenced_heading.md"), text=doc)
    assert report.refs_heading_line is None
    assert report.ok is True


# ---------------------------------------------------------------- tight and bulleted reference lists
def test_tight_reference_list_without_blank_lines_is_read_entry_by_entry():
    doc = """\
Claims [1][2][3].

## References
[1] First. https://example.com/1
[2] Second. https://example.com/2
[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("tight.md"), text=doc)
    assert set(report.references) == {"1", "2", "3"}
    assert report.orphan_markers == []
    assert report.ok is True
    assert "example.com/2" not in report.references["1"][0].text


def test_tight_local_reference_list_is_read_entry_by_entry():
    doc = """\
Claims [E1][E2].

## Local references
[E1] First. https://example.com/1
[E2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("tight_e.md"), text=doc)
    assert set(report.references) == {"E1", "E2"}
    assert report.ok is True


def test_tight_list_does_not_swallow_a_non_sequential_bracket_in_a_wrapped_line():
    # "[7]" at the start of a wrapped continuation line is NOT entry 2 (the
    # next number would be 2), so it stays part of entry [1]'s text and is
    # read as a citation -- which here is an orphan, visibly.
    doc = """\
Claims [1][2].

## References

[1] First entry whose wrapped text goes on to cite another source, which is
[7] mentioned mid-sentence. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("wrap_in_entry.md"), text=doc)
    assert "7" not in report.references
    assert "mentioned mid-sentence" in report.references["1"][0].text
    assert [tok for tok, _ in report.orphan_markers] == ["7"]


def test_bulleted_reference_list():
    doc = """\
Claims [1] and [2].

## References

- [1] First. https://example.com/1
- [2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("bullets.md"), text=doc)
    assert set(report.references) == {"1", "2"}
    assert report.ok is True


def test_bulleted_citation_in_the_body_is_not_a_definition_when_a_references_heading_exists():
    doc = """\
Points:

- [2] shows the effect is small, as does [1].

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("bullet_body.md"), text=doc)
    assert len(report.references["2"]) == 1
    assert report.duplicate_numbers == []
    assert report.ok is True


# ---------------------------------------------------------------- file-level robustness
def test_utf8_byte_order_mark_does_not_hide_a_definition_on_line_one(tmp_path):
    f = tmp_path / "bom.md"
    f.write_bytes("﻿[1] First, defined on the very first line. https://example.com/1\n\nClaim [1].\n".encode("utf-8"))
    report = cc.parse_document(f)
    assert "1" in report.references
    assert report.ok is True


def test_crlf_line_endings_are_handled(tmp_path):
    f = tmp_path / "crlf.md"
    f.write_bytes(b"Claim [1].\r\n\r\n## References\r\n\r\n[1] Ref. https://example.com/1\r\n")
    report = cc.parse_document(f)
    assert report.ok is True
    assert report.refs_heading_line == 3


def test_empty_document_passes_vacuously():
    report = cc.parse_document(Path("empty.md"), text="")
    assert report.ok is True
    assert report.references == {} and report.citations == {}


# ---------------------------------------------------------------- collect_reference_urls
def test_collect_reference_urls_only_looks_inside_reference_entries():
    doc = """\
A prose sentence mentions https://example.com/not-a-reference in passing [1].

## References

[1] The actual reference. https://example.com/actual-reference
"""
    report = cc.parse_document(Path("urls.md"), text=doc)
    by_url = cc.collect_reference_urls(report)
    assert "https://example.com/actual-reference" in by_url
    assert "https://example.com/not-a-reference" not in by_url
    assert by_url["https://example.com/actual-reference"] == ["1"]


# ---------------------------------------------------------------- CLI
def test_main_exits_zero_on_clean_doc(tmp_path):
    f = tmp_path / "clean.md"
    f.write_text(CLEAN_DOC, encoding="utf-8")
    assert cc.main([str(f)]) == 0


def test_main_exits_nonzero_on_orphan_marker(tmp_path):
    f = tmp_path / "bad.md"
    f.write_text("A claim [9].\n\n## References\n\n[1] Only this one. https://example.com/1\n", encoding="utf-8")
    assert cc.main([str(f)]) == 1


def test_main_exits_nonzero_on_uncited_reference_and_on_duplicate(tmp_path):
    uncited = tmp_path / "uncited.md"
    uncited.write_text("Nothing cited.\n\n## References\n\n[1] Ref. https://example.com/1\n", encoding="utf-8")
    assert cc.main([str(uncited)]) == 1
    dup = tmp_path / "dup.md"
    dup.write_text("Cited [1].\n\n## References\n\n[1] A. https://example.com/a\n\n[1] B. https://example.com/b\n", encoding="utf-8")
    assert cc.main([str(dup)]) == 1


def test_main_exits_two_on_missing_file(tmp_path):
    assert cc.main([str(tmp_path / "does_not_exist.md")]) == 2


def test_main_prints_the_summary(tmp_path, capsys):
    f = tmp_path / "clean.md"
    f.write_text(CLEAN_DOC, encoding="utf-8")
    cc.main([str(f)])
    out = capsys.readouterr().out
    assert "5 reference(s) defined" in out
    assert "PASS" in out


def _fake_link_check(monkeypatch, results_by_url):
    """Replace src.check_links's network machinery with canned results, so --links
    tests never touch the network (same pattern as tests/test_check_links.py)."""
    from src import check_links as cl

    calls = {"run_checks": 0, "urls": None}

    def fake_run_checks(urls, **kwargs):
        calls["run_checks"] += 1
        calls["urls"] = list(urls)
        return {u: results_by_url[u] for u in urls}

    monkeypatch.setattr(cl, "preflight_network_check", lambda: True)
    monkeypatch.setattr(cl, "run_checks", fake_run_checks)
    monkeypatch.setattr(cl, "load_cache", lambda: {})
    monkeypatch.setattr(cl, "save_cache", lambda cache: None)
    return cl, calls


def test_main_links_flag_reuses_check_links_without_hitting_the_network(tmp_path, monkeypatch):
    """--links must call into src.check_links's own cache/check machinery
    (reused, not reimplemented) -- faked here so the test has no network
    dependency."""
    f = tmp_path / "doc.md"
    f.write_text(
        "A claim [1].\n\n## References\n\n[1] A reference. https://example.com/ref\n",
        encoding="utf-8",
    )
    from src import check_links as cl

    url = "https://example.com/ref"
    _, calls = _fake_link_check(monkeypatch, {url: cl.CheckResult(url=url, ok=True, classification="ok")})
    assert cc.main([str(f), "--links"]) == 0
    assert calls["run_checks"] == 1
    assert calls["urls"] == [url]


def test_broken_link_is_reported_but_never_changes_the_exit_code(tmp_path, monkeypatch, capsys):
    f = tmp_path / "doc.md"
    f.write_text("A claim [1].\n\n## References\n\n[1] Gone. https://example.com/gone\n", encoding="utf-8")
    from src import check_links as cl

    url = "https://example.com/gone"
    _fake_link_check(
        monkeypatch,
        {url: cl.CheckResult(url=url, ok=False, classification="not_found", error="HTTP 404", status_code=404)},
    )
    assert cc.main([str(f), "--links"]) == 0
    out = capsys.readouterr().out
    assert "BROKEN https://example.com/gone" in out
    assert "cited by [1]" in out
    assert "non-fatal" in out


def test_blocked_sec_gov_link_gets_the_bot_defense_note_but_an_ordinary_host_does_not(tmp_path, monkeypatch, capsys):
    f = tmp_path / "doc.md"
    f.write_text(
        "Claims [1][2].\n\n## References\n\n"
        "[1] SEC release. https://www.sec.gov/files/rules/final/34-51808.pdf\n\n"
        "[2] Some blog. https://blog.example.com/post\n",
        encoding="utf-8",
    )
    from src import check_links as cl

    sec, blog = "https://www.sec.gov/files/rules/final/34-51808.pdf", "https://blog.example.com/post"
    _fake_link_check(
        monkeypatch,
        {
            sec: cl.CheckResult(url=sec, ok=False, classification="blocked_by_site", error="HTTP 403", status_code=403),
            blog: cl.CheckResult(url=blog, ok=False, classification="blocked_by_site", error="HTTP 403", status_code=403),
        },
    )
    assert cc.main([str(f), "--links"]) == 0
    lines = capsys.readouterr().out.splitlines()
    sec_line = next(line for line in lines if sec in line)
    blog_line = next(line for line in lines if blog in line)
    assert "bot defense" in sec_line
    assert "bot defense" not in blog_line


def test_links_flag_with_no_urls_in_the_reference_list_says_so(tmp_path, monkeypatch, capsys):
    f = tmp_path / "doc.md"
    f.write_text("A claim [1].\n\n## References\n\n[1] Internal record with no link.\n", encoding="utf-8")
    from src import check_links as cl

    def must_not_run(*a, **k):
        raise AssertionError("run_checks must not be called when there are no URLs")

    monkeypatch.setattr(cl, "run_checks", must_not_run)
    assert cc.main([str(f), "--links"]) == 0
    assert "No URLs found in any reference entry." in capsys.readouterr().out


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.sec.gov/x", True), ("https://sec.gov/x", True), ("https://data.sec.gov/x", True),
        ("https://www.ecfr.gov/current/title-17", True), ("https://www.finra.org/x", True),
        ("https://notsec.gov.example.com/x", False), ("https://example.com/sec.gov", False),
    ],
)
def test_bot_defense_host_matching(url, expected):
    assert cc._is_bot_defense_host(url) is expected


# ---------------------------------------------------------------- (b) counts body citations only
def test_reference_cited_only_inside_another_reference_entry_is_uncited():
    # [3] is mentioned only inside [1]'s own entry: no claim in the body
    # depends on it, so it is uncited (and the summary says where the
    # in-reference mention is). Orphan detection is unaffected.
    doc = """\
A claim [1].

## References

[1] First source, see also [3]. https://example.com/one

[3] Third source, never cited in the body. https://example.com/three
"""
    report = cc.parse_document(Path("inref.md"), text=doc)
    assert report.uncited_references == ["3"]
    assert report.ok is False
    assert report.citations["3"] == [5]
    assert "3" not in report.body_citations
    assert report.reference_citations["3"] == [5]
    out = "\n".join(report.summary_lines())
    assert "[3] (defined at line 7; mentioned only inside other reference entries, at line(s) 5" in out


def test_orphan_marker_inside_a_reference_entry_is_still_an_orphan():
    doc = """\
A claim [1].

## References

[1] First source, see also [9]. https://example.com/one
"""
    report = cc.parse_document(Path("inref_orphan.md"), text=doc)
    assert report.orphan_markers == [("9", 5)]
    assert report.ok is False


def test_citation_in_a_note_paragraph_under_the_references_heading_counts_as_body():
    doc = """\
A claim [1].

## References

*The list below also draws on [2].*

[1] First. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("refnote.md"), text=doc)
    assert report.uncited_references == []
    assert report.ok is True


# ---------------------------------------------------------------- escaped brackets
def test_escaped_opening_bracket_alone_is_not_a_citation():
    # "\\[4]" renders as a literal "[4]" in CommonMark: not a citation, and
    # not an orphan. Only an escaped backslash ("\\\\[4]") leaves the bracket live.
    doc = """\
Literal text \\[4] here, and \\[5\\] there, but \\\\[6] is a live citation. Also [1].

## References

[1] Ref. https://example.com/1

[6] Six. https://example.com/6
"""
    report = cc.parse_document(Path("escapes.md"), text=doc)
    assert "4" not in report.citations
    assert "5" not in report.citations
    assert "6" in report.body_citations
    assert report.orphan_markers == []
    assert report.ok is True


def test_strip_escapes_blanks_only_backslash_punctuation_pairs():
    assert cc._strip_escapes(r"a \[1] b") == "a   1] b"
    assert cc._strip_escapes(r"a \\[1] b") == "a   [1] b"
    assert cc._strip_escapes(r"C:\dir [1]") == r"C:\dir [1]"   # backslash + letter is not an escape


# ---------------------------------------------------------------- undefined ranges are one orphan each
def test_year_span_is_reported_as_a_single_orphan_range():
    doc = "Measured over [1990-2020] with [1].\n\n## References\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("years.md"), text=doc)
    assert report.orphan_markers == [("1990-2020", 1)]
    assert report.ok is False
    out = "\n".join(report.summary_lines())
    assert "[1990-2020] at line 1 (a range none of whose members is defined)" in out


def test_wholly_undefined_citation_range_is_one_orphan_and_a_partly_defined_one_is_itemised():
    doc = """\
Nothing here [7-9], and one missing member [1-3], and a mixed list [1, 7–8].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2
"""
    report = cc.parse_document(Path("ranges.md"), text=doc)
    assert report.orphan_markers == [("3", 1), ("7-8", 1), ("7-9", 1)]
    assert report.ok is False


def test_expand_token_pieces_keeps_piece_text():
    assert cc.expand_token_pieces("1, 3–5") == [("1", ["1"]), ("3-5", ["3", "4", "5"])]
    assert cc.expand_token_pieces("E1-E2") == [("E1-E2", ["E1", "E2"])]
    assert cc.expand_token_pieces("5-1") == [("5-1", ["5-1"])]


def test_is_expanded_range_helper():
    assert cc._is_expanded_range("7-9") is True
    assert cc._is_expanded_range("E2-E4") is True
    assert cc._is_expanded_range("7") is False
    assert cc._is_expanded_range("5-1") is False
    assert cc._is_expanded_range("1-E3") is False
    assert cc._is_expanded_range("1-99999999999") is False


# ---------------------------------------------------------------- index-like brackets
def test_bracket_glued_to_a_word_is_not_a_citation_but_is_reported():
    # "prices[1]" is an index expression. It must not count as citing [1]
    # (which would hide an uncited reference), and it must be listed so a
    # citation written without a space is visible rather than silently lost.
    doc = """\
The series prices[1] and x_1[2] are indexed; a real citation follows [2].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2
"""
    report = cc.parse_document(Path("index.md"), text=doc)
    assert report.ignored_index_like == [("prices[1]", 1), ("x_1[2]", 1)]
    assert "1" not in report.citations
    assert report.uncited_references == ["1"]
    assert report.ok is False
    out = "\n".join(report.summary_lines())
    assert "not counted as citations" in out
    assert "prices[1] at line 1" in out


def test_adjacent_and_punctuation_preceded_citations_still_count():
    doc = """\
Adjacent [1][2], after a comma,[3] and after a parenthesis (see above)[4].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2

[3] Three. https://example.com/3

[4] Four. https://example.com/4
"""
    report = cc.parse_document(Path("adjacent.md"), text=doc)
    assert report.ignored_index_like == []
    assert set(report.body_citations) == {"1", "2", "3", "4"}
    assert report.ok is True


# ---------------------------------------------------------------- several headings could name the reference list
def test_body_section_titled_sources_does_not_pull_the_reference_region_forward():
    doc = """\
The effect is small [1].

## Sources

[2] shows that the effect is small, in a body section that happens to be titled "Sources".

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("twoheads.md"), text=doc)
    assert report.refs_heading_line == 7
    assert report.other_refs_headings == [3]
    assert report.duplicate_numbers == []
    assert len(report.references["2"]) == 1
    assert 5 in report.body_citations["2"]
    assert report.ok is True
    out = "\n".join(report.summary_lines())
    assert "line(s) 3) hold fewer definition-like entries and were not used" in out


def test_reference_list_split_under_two_qualifying_headings_is_read_whole():
    # "## References" holds two entries and a "### Sources" sub-heading holds
    # three: the region must start at "## References", not at the sub-heading
    # with more entries.
    doc = """\
Claims [1][2][3][4][5].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2

### Sources

[3] Three. https://example.com/3

[4] Four. https://example.com/4

[5] Five. https://example.com/5
"""
    report = cc.parse_document(Path("split.md"), text=doc)
    assert report.refs_heading_line == 3
    assert report.other_refs_headings == [9]
    assert set(report.references) == {"1", "2", "3", "4", "5"}
    assert report.ok is True


def test_single_entry_under_an_early_heading_does_not_extend_the_region_but_two_do():
    # One definition-like paragraph under an early "## Sources" is treated as
    # body prose; two or more make it part of the reference list.
    one = """\
Claim [1][2][3].

## Sources

[1] One, in a tight paragraph. https://example.com/1

## References

[2] Two. https://example.com/2

[3] Three. https://example.com/3
"""
    report = cc.parse_document(Path("one.md"), text=one)
    assert report.refs_heading_line == 7
    assert "1" not in report.references          # read as a (mis-placed) body citation, loudly
    assert report.orphan_markers == [("1", 1), ("1", 5)]
    two = one.replace("## References", "[4] Four. https://example.com/4\n\n## References").replace("[1][2][3]", "[1][2][3][4]")
    report2 = cc.parse_document(Path("two.md"), text=two)
    assert report2.refs_heading_line == 3
    assert set(report2.references) == {"1", "2", "3", "4"}
    assert report2.ok is True


def test_empty_candidate_headings_do_not_matter():
    doc = "Claim [1].\n\n## Sources\n\nprose only\n\n## Citations\n\n## References\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("empties.md"), text=doc)
    assert report.refs_heading_line == 9
    assert report.other_refs_headings == [3, 7]
    assert report.ok is True


# ---------------------------------------------------------------- tight lists with a numbering gap
def test_tight_reference_list_with_a_numbering_gap_is_read_entry_by_entry():
    doc = """\
Claims [2][4][5].

## References
[2] Two. https://example.com/2
[4] Four. https://example.com/4
[5] Five. https://example.com/5
"""
    report = cc.parse_document(Path("gap.md"), text=doc)
    assert set(report.references) == {"2", "4", "5"}
    assert report.orphan_markers == []
    assert report.ok is True
    assert "example.com/4" not in report.references["2"][0].text


def test_tight_reference_list_gap_at_the_end_of_the_list():
    doc = "Claims [2][4].\n\n## References\n[2] Two. https://example.com/2\n[4] Four. https://example.com/4\n"
    report = cc.parse_document(Path("gap_end.md"), text=doc)
    assert set(report.references) == {"2", "4"}
    assert report.ok is True


def test_tight_list_wrapped_citation_with_a_larger_number_is_not_an_entry_when_the_list_then_drops():
    # "[7] mentioned ..." opens a wrapped line inside entry [1]; the next
    # line-opening bracket is [2] < 7, so [7] stays part of [1]'s text and is
    # reported as the orphan citation it is.
    doc = """\
Claims [1][2].

## References
[1] First entry whose wrapped text goes on to cite another source, which is
[7] mentioned mid-sentence. https://example.com/1
[2] Second. https://example.com/2
"""
    report = cc.parse_document(Path("tight_wrap.md"), text=doc)
    assert set(report.references) == {"1", "2"}
    assert [tok for tok, _ in report.orphan_markers] == ["7"]


def test_tight_list_wrapped_citation_with_a_smaller_number_is_never_an_entry():
    doc = """\
Claims [3][5].

## References
[3] Third entry, which also cites
[1] the first one. https://example.com/3
[5] Fifth. https://example.com/5
"""
    report = cc.parse_document(Path("tight_smaller.md"), text=doc)
    assert set(report.references) == {"3", "5"}
    assert [tok for tok, _ in report.orphan_markers] == ["1"]


def test_tight_list_wrapped_citation_at_the_very_end_is_a_documented_limitation():
    # With nothing after it to show the list dropping again, a wrapped
    # "[7] ..." line that closes a tight list is read as entry [7]. It then
    # fails loudly as an uncited reference, never silently.
    doc = """\
Claims [1].

## References
[1] First entry whose wrapped text ends by citing
[7] another source. https://example.com/1
"""
    report = cc.parse_document(Path("tight_end.md"), text=doc)
    assert "7" in report.references
    assert report.uncited_references == ["7"]
    assert report.ok is False


# ---------------------------------------------------------------- a number repeated inside a tight list
# Regression for the false PASS found by the execution-section citation audit
# (notes/ANALYSIS_PLAN.md, FINAL-THESIS-WAVE TODO item 1): in a tight reference
# list (no blank lines between entries) a repeated number used to be glued onto
# the previous entry as a "wrapped citation", so duplicate_numbers stayed empty
# and the publish gate passed. The same repeat WITH a blank line was always caught.
def test_duplicate_number_directly_after_itself_in_a_tight_list_is_caught():
    doc = """\
Claims [1][2][3].

## References
[1] First. https://example.com/1
[2] Second. https://example.com/2
[2] Second again, a different source under the same number. https://example.com/2b
[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("tight_dup.md"), text=doc)
    assert report.duplicate_numbers == ["2"]
    assert [r.line for r in report.references["2"]] == [5, 6]
    # each copy keeps only its own text; neither swallowed the other
    assert "2b" not in report.references["2"][0].text
    assert "2b" in report.references["2"][1].text
    assert report.orphan_markers == []
    assert report.ok is False


def test_duplicate_number_out_of_order_in_a_tight_list_is_caught():
    # [1] comes back after [2]: it is not the next number, but it IS already
    # defined, so it is a second definition of [1], not a wrapped citation.
    doc = """\
Claims [1][2][3].

## References
[1] First. https://example.com/1
[2] Second. https://example.com/2
[1] First again. https://example.com/1b
[3] Third. https://example.com/3
"""
    report = cc.parse_document(Path("tight_dup_back.md"), text=doc)
    assert report.duplicate_numbers == ["1"]
    assert [r.line for r in report.references["1"]] == [4, 6]
    assert set(report.references) == {"1", "2", "3"}
    assert report.ok is False


def test_duplicate_number_after_a_multi_line_entry_in_a_tight_list_is_caught():
    doc = """\
Claims [1][2].

## References
[1] A long first entry whose text wraps
onto a second physical line. https://example.com/1
[2] Second. https://example.com/2
[2] Second repeated. https://example.com/2b
"""
    report = cc.parse_document(Path("tight_dup_multi.md"), text=doc)
    assert report.duplicate_numbers == ["2"]
    assert "onto a second physical line" in report.references["1"][0].text
    assert report.ok is False


def test_duplicate_local_e_number_inside_a_tight_list_is_caught():
    doc = """\
Claims [E1][E2].

## Local references
[E1] One. https://example.com/1
[E2] Two. https://example.com/2
[E2] Two again. https://example.com/2b
"""
    report = cc.parse_document(Path("tight_dup_e.md"), text=doc)
    assert report.duplicate_numbers == ["E2"]
    assert report.ok is False


def test_duplicate_with_a_gap_in_a_tight_list_is_caught_and_the_entry_after_it_still_parses():
    # [2], [4], then [2] again, then [5]: the repeat must not derail the gap
    # logic for the entry that follows it.
    doc = """\
Claims [2][4][5].

## References
[2] Two. https://example.com/2
[4] Four. https://example.com/4
[2] Two again. https://example.com/2b
[5] Five. https://example.com/5
"""
    report = cc.parse_document(Path("tight_dup_gap.md"), text=doc)
    assert report.duplicate_numbers == ["2"]
    assert set(report.references) == {"2", "4", "5"}
    assert report.orphan_markers == []


def test_tight_duplicate_makes_the_command_line_gate_exit_nonzero(tmp_path, capsys):
    # The publish gate is the exit code of `python -m src.check_citations doc`.
    f = tmp_path / "tight_dup.md"
    f.write_text(
        "Claims [1][2].\n\n## References\n[1] One. https://example.com/1\n[1] One again. https://example.com/1b\n"
        "[2] Two. https://example.com/2\n",
        encoding="utf-8",
    )
    assert cc.main([str(f)]) == 1
    out = capsys.readouterr().out
    assert "DUPLICATE REFERENCE NUMBERS (1):" in out
    assert "[1] defined at lines 4, 5" in out
    assert "FAIL" in out


def test_duplicate_summary_says_when_a_second_entry_has_no_blank_line_above_it(capsys, tmp_path):
    doc = "Claims [1].\n\n## References\n[1] One. https://example.com/1\n[1] Again. https://example.com/1b\n"
    report = cc.parse_document(Path("glue.md"), text=doc)
    assert [r.glued for r in report.references["1"]] == [False, True]
    out = "\n".join(report.summary_lines())
    assert 'line(s) 5 sit directly under another line with no blank line' in out
    assert 're-wrap the text so "[1]" is not the first thing on the line' in out
    # a duplicate separated by a blank line is not "glued" and gets no such hint
    spaced = "Claims [1].\n\n## References\n\n[1] One. https://example.com/1\n\n[1] Again. https://example.com/1b\n"
    report2 = cc.parse_document(Path("spaced.md"), text=spaced)
    assert report2.duplicate_numbers == ["1"]
    assert [r.glued for r in report2.references["1"]] == [False, False]
    assert "sit directly under another line" not in "\n".join(report2.summary_lines())


def test_bulleted_duplicate_is_caught_and_not_called_glued():
    doc = "Claims [1].\n\n## References\n\n- [1] One. https://example.com/1\n- [1] Again. https://example.com/1b\n"
    report = cc.parse_document(Path("bullet_dup.md"), text=doc)
    assert report.duplicate_numbers == ["1"]
    assert [r.glued for r in report.references["1"]] == [False, False]


def test_wrapped_line_opening_with_a_defined_number_is_read_as_a_repeat_a_pinned_limitation():
    # The price of the duplicate rule, pinned so a change is deliberate: inside
    # the reference region a wrapped line that opens "[2] ..." where [2] is
    # already defined is read as a second definition of [2]. It fails LOUDLY,
    # with the re-wrap hint, rather than passing silently.
    doc = """\
Claims [1][2][3].

## References

[1] First. https://example.com/1

[2] Second. https://example.com/2

[3] Third entry, which builds on the method in
[2] Second, quoted at the start of a wrapped line. https://example.com/3
"""
    report = cc.parse_document(Path("wrap_defined.md"), text=doc)
    assert report.duplicate_numbers == ["2"]
    assert report.references["2"][1].glued is True
    assert report.ok is False
    # the same wrapped line mid-sentence is NOT a definition and is fine
    fixed = doc.replace("method in\n[2] Second, quoted at the start of a wrapped line.",
                        "method in [2],\nquoted mid-line.")
    assert cc.parse_document(Path("wrap_fixed.md"), text=fixed).ok is True


def test_wrapped_line_opening_with_an_undefined_number_is_still_an_orphan_not_a_duplicate():
    # The existing behaviour the duplicate rule must not disturb: the smaller
    # number [1] is not defined anywhere, so the wrapped citation stays part of
    # the entry and is reported as an orphan.
    doc = """\
Claims [3][5].

## References
[3] Third entry, which also cites
[1] the first one. https://example.com/3
[5] Fifth. https://example.com/5
"""
    report = cc.parse_document(Path("wrap_undefined.md"), text=doc)
    assert report.duplicate_numbers == []
    assert [tok for tok, _ in report.orphan_markers] == ["1"]
    assert set(report.references) == {"3", "5"}


def test_repeat_above_the_references_heading_is_still_body_prose():
    # The rule applies only inside the reference region: above the heading a
    # line-opening "[1] ..." stays an ordinary citation.
    doc = """\
Claim one [1].
[1] shows this, starting a wrapped line in the body.

## References

[1] First. https://example.com/1
"""
    report = cc.parse_document(Path("body_repeat.md"), text=doc)
    assert report.duplicate_numbers == []
    assert report.ok is True


# ---------------------------------------------------------------- the summary does not over-count range members
def test_year_span_counts_as_one_marker_not_thirty_one():
    # [1990-2020] expands to 31 numbers (<= MAX_RANGE_SPAN) but is ONE orphan
    # marker, so the summary must count it once.
    doc = "Measured over [1990-2020] with [1].\n\n## References\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("span.md"), text=doc)
    assert len(report.citations) == 32          # raw expanded members, kept for the lookups
    assert report.distinct_markers() == 2       # reference 1 + one orphan range
    out = "\n".join(report.summary_lines())
    assert "1 reference(s) defined, 2 distinct marker(s) cited in text." in out


def test_a_defined_range_counts_each_cited_reference_once():
    doc = """\
Three sources agree [1-3], and so do these [2, 3].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2

[3] Three. https://example.com/3
"""
    report = cc.parse_document(Path("range3.md"), text=doc)
    assert report.distinct_markers() == 3       # 1, 2, 3 once each, however often cited
    assert "3 reference(s) defined, 3 distinct marker(s) cited in text." in "\n".join(report.summary_lines())


def test_partly_defined_range_counts_defined_members_plus_each_missing_one():
    doc = "Four sources agree [1-4].\n\n## References\n\n[1] One. https://example.com/1\n\n[2] Two. https://example.com/2\n"
    report = cc.parse_document(Path("partial.md"), text=doc)
    # 1 and 2 are defined and cited; 3 and 4 are two separate orphans
    assert [tok for tok, _ in report.orphan_markers] == ["3", "4"]
    assert report.distinct_markers() == 4


def test_same_orphan_on_several_lines_counts_once():
    doc = "First [9].\n\nSecond [9].\n\nAlso [1].\n\n## References\n\n[1] One. https://example.com/1\n"
    report = cc.parse_document(Path("orphan_twice.md"), text=doc)
    assert [tok for tok, _ in report.orphan_markers] == ["9", "9"]
    assert report.distinct_markers() == 2


def test_wholly_undefined_range_is_one_marker_in_the_summary():
    doc = "Nothing defined at [7-9], but this is fine [1].\n\n## References\n\n[1] One. https://example.com/1\n"
    report = cc.parse_document(Path("undef_range.md"), text=doc)
    assert [tok for tok, _ in report.orphan_markers] == ["7-9"]
    assert len(report.citations) == 4           # 1, 7, 8, 9 as raw expanded members
    assert report.distinct_markers() == 2       # reference 1 + the range written once


# ---------------------------------------------------------------- HTML comments
def test_html_comment_on_one_line_is_not_scanned():
    doc = """\
A claim [1]. <!-- draft note: also cite [3] later -->

## References

[1] Ref. https://example.com/1
"""
    report = cc.parse_document(Path("comment1.md"), text=doc)
    assert "3" not in report.citations
    assert report.ok is True


def test_multi_line_html_comment_hides_definitions_and_citations_inside_it():
    doc = """\
A claim [1].

<!--
[9] A commented-out reference definition. https://example.com/nine
and a commented-out citation [1][2]
-->

## References

[1] Ref. https://example.com/1

[2] Only cited inside the comment. https://example.com/2
"""
    report = cc.parse_document(Path("comment2.md"), text=doc)
    assert "9" not in report.references
    assert report.citations["1"] == [1]
    assert report.uncited_references == ["2"]
    assert report.ok is False


def test_comment_opener_inside_a_fenced_block_does_not_start_a_comment():
    doc = """\
Claim [1].

```
<!-- not a comment, just code
```

Still prose, cited [2].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2
"""
    report = cc.parse_document(Path("comment_fence.md"), text=doc)
    assert set(report.body_citations) == {"1", "2"}
    assert report.ok is True


def test_fence_marker_inside_a_comment_is_comment_text_not_a_fence():
    doc = """\
Claim [1].

<!--
```
-->

Prose after the comment, cited [2].

## References

[1] One. https://example.com/1

[2] Two. https://example.com/2
"""
    report = cc.parse_document(Path("fence_in_comment.md"), text=doc)
    assert set(report.body_citations) == {"1", "2"}
    assert report.ok is True


# ---------------------------------------------------------------- indented code blocks
def test_indented_code_block_is_not_scanned():
    doc = """\
Claim [1].

    [9] looks like a definition but is an indented code block
    that also mentions [3]

## References

[1] Ref. https://example.com/1
"""
    report = cc.parse_document(Path("indent.md"), text=doc)
    assert "9" not in report.references
    assert "3" not in report.citations
    assert report.ok is True


def test_indented_continuation_line_of_a_reference_entry_is_prose():
    # A four-space hanging indent directly under an entry's first line is a
    # paragraph continuation (CommonMark), so its URL belongs to the entry.
    doc = """\
Claim [1].

## References

[1] A reference whose URL sits on an indented continuation line,
    https://example.com/hanging-indent
"""
    report = cc.parse_document(Path("hanging.md"), text=doc)
    assert "hanging-indent" in report.references["1"][0].text
    assert report.no_url_references == []
    assert report.ok is True


def test_indented_line_after_a_heading_is_code():
    doc = "Claim [1].\n\n## References\n    [9] code under a heading\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("indent_head.md"), text=doc)
    assert "9" not in report.references
    assert report.ok is True


def test_tab_indented_code_block_is_not_scanned():
    doc = "Claim [1].\n\n\t[9] tab-indented code\n\n## References\n\n[1] Ref. https://example.com/1\n"
    report = cc.parse_document(Path("tab.md"), text=doc)
    assert "9" not in report.references
    assert "9" not in report.citations
    assert report.ok is True


# ---------------------------------------------------------------- --links: API-endpoint note
@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://api.finra.org/metadata/group/otcMarket/name/weeklySummary", True),
        ("https://www.ecfr.gov/api/versioner/v1/full/2026-10-01/title-17.xml", True),
        ("https://www.example.com/page", False),
        ("https://example.com/apiary/", False),
    ],
)
def test_looks_like_api_endpoint(url, expected):
    assert cc._looks_like_api_endpoint(url) is expected


def test_not_found_api_endpoint_gets_the_head_note_but_an_ordinary_page_does_not(tmp_path, monkeypatch, capsys):
    f = tmp_path / "doc.md"
    f.write_text(
        "Claims [1][2].\n\n## References\n\n"
        "[1] FINRA metadata. https://api.finra.org/metadata/group/otcMarket/name/weeklySummary\n\n"
        "[2] Some page. https://www.example.com/gone\n",
        encoding="utf-8",
    )
    from src import check_links as cl

    api, page = "https://api.finra.org/metadata/group/otcMarket/name/weeklySummary", "https://www.example.com/gone"
    _fake_link_check(
        monkeypatch,
        {
            api: cl.CheckResult(url=api, ok=False, classification="not_found", error="HTTP 404", status_code=404),
            page: cl.CheckResult(url=page, ok=False, classification="not_found", error="HTTP 404", status_code=404),
        },
    )
    assert cc.main([str(f), "--links"]) == 0
    lines = capsys.readouterr().out.splitlines()
    api_line = next(line for line in lines if api in line)
    page_line = next(line for line in lines if page in line)
    # check_links.py now retries a HEAD 404 with GET itself, so the note says the
    # GET was already tried (the old "confirm with a GET" advice would be stale)
    assert "already retried the 404 with a GET" in api_line
    assert "already retried the 404 with a GET" not in page_line
    assert "confirm with a GET" not in api_line


# ---------------------------------------------------------------- --sources: is every reference in the bibliography?
SOURCES_DOC = """\
Claims [1][2][3][4][5][6].

## References

[1] Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." *Econometrica*, 53(6). DOI: 10.2307/1913210.

[2] Some Author (2020). A Paper. `https://www.Example.com/Papers/One/`.

[3] Hasbrouck, J. (2007). *Empirical Market Microstructure.* Oxford University Press. ISBN 978-0-19-530164-9.

[4] Missing, A. (2021). "A paper the bibliography lacks." DOI: 10.9999/not.listed.

[5] Owner's notes, `notes/ANALYSIS_PLAN.md` ("SLIPPAGE / ORDER BOOK"), an internal record with no URL.

[6] Smith, J. (2019). "Lives on its own table row." https://example.org/smith-2019
"""

BIBLIOGRAPHY = """\
| Citation | DOI / URL |
|---|---|
| Kyle, A. S. (1985). Continuous Auctions and Insider Trading | DOI: 10.2307/1913210 |
| Some Author. A Paper | http://example.com/papers/one |
| Hasbrouck, J. (2007). Empirical Market Microstructure. Oxford University Press | ISBN 978-0-19-530164-9 |
Smith is mentioned on this line, and 2018 is another year.
The year 2019 appears on a line of its own.
"""


def test_find_missing_from_sources_matches_by_doi_url_and_author_year_and_skips_internal_records():
    report = cc.parse_document(Path("doc.md"), text=SOURCES_DOC)
    missing = cc.find_missing_from_sources(report, BIBLIOGRAPHY)
    assert [number for number, _ in missing] == ["4", "6"]
    # [1] listed by DOI, [2] by URL (scheme, www, case and trailing slash ignored), [3] by author+year on
    # one row, [5] skipped as an internal record; [4] has a DOI that is not listed; [6]: "Smith" and "2019"
    # are on different lines of the bibliography, so author+year does not match
    assert "A paper the bibliography lacks" in dict(missing)["4"]


def test_author_year_must_share_a_line():
    doc = "Claim [1].\n\n## References\n\n[1] Hasbrouck, J. (2007). *Empirical Market Microstructure.* OUP.\n"
    report = cc.parse_document(Path("d.md"), text=doc)
    apart = "Hasbrouck wrote a book.\nIt appeared in 2007.\n"
    assert [number for number, _ in cc.find_missing_from_sources(report, apart)] == ["1"]
    assert cc.find_missing_from_sources(report, "| Hasbrouck, J. (2007) | book |\n") == []


def test_internal_records_naming_a_project_file_or_folder_are_skipped():
    doc = (
        "Claims [1][2][3].\n\n## References\n\n"
        "[1] Owner's starter framework (`gqh-webull-backtrader-starter.zip`, unpacked to `_framework/`).\n\n"
        "[2] Hand-curated event calendar, `data/vegas_events.csv`.\n\n"
        "[3] An external book with no link, Doe, J. (2001). *A Book*. Press.\n"
    )
    report = cc.parse_document(Path("d.md"), text=doc)
    missing = cc.find_missing_from_sources(report, "nothing relevant here")
    assert [number for number, _ in missing] == ["3"]       # only the external book is a gap
    assert missing[0][1].startswith("An external book")       # and the snippet no longer starts with "[3]"


def test_html_comment_evidence_is_ignored_when_matching():
    doc = (
        "Claim [1].\n\n## References\n\n[1] Real, R. (2020). A Title. DOI: 10.1234/real.\n"
        "<!-- evidence mentions 10.9999/other.doi and https://elsewhere.example/page -->\n"
    )
    report = cc.parse_document(Path("d.md"), text=doc)
    assert cc.find_missing_from_sources(report, "10.9999/other.doi and elsewhere.example/page") != []
    assert cc.find_missing_from_sources(report, "| Real | 10.1234/real |") == []


def test_main_sources_reports_but_does_not_fail_unless_required(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(SOURCES_DOC, encoding="utf-8")
    sources = tmp_path / "SOURCES.md"
    sources.write_text(BIBLIOGRAPHY, encoding="utf-8")
    assert cc.main([str(doc), "--sources", str(sources)]) == 0
    out = capsys.readouterr().out
    assert f"NOT IN {sources} (2)" in out
    assert "[4] Missing, A. (2021)" in out and "[6] Smith, J. (2019)" in out
    assert cc.main([str(doc), "--sources", str(sources), "--require-sources"]) == 1


def test_main_sources_complete_bibliography_passes_even_with_require(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(CLEAN_DOC, encoding="utf-8")
    sources = tmp_path / "SOURCES.md"
    sources.write_text(CLEAN_DOC, encoding="utf-8")        # every reference of the doc is listed in it
    assert cc.main([str(doc), "--sources", str(sources), "--require-sources"]) == 0
    assert "Every reference is listed in" in capsys.readouterr().out


def test_main_sources_missing_file_exits_two(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text(CLEAN_DOC, encoding="utf-8")
    assert cc.main([str(doc), "--sources", str(tmp_path / "nope.md")]) == 2


def test_audit_failures_still_win_over_the_sources_report(tmp_path):
    doc = tmp_path / "bad.md"
    doc.write_text("Claim [9].\n\n## References\n\n[1] Only. DOI: 10.1/x\n", encoding="utf-8")
    sources = tmp_path / "SOURCES.md"
    sources.write_text("10.1/x", encoding="utf-8")
    assert cc.main([str(doc), "--sources", str(sources)]) == 1      # orphan [9] and uncited [1]


# ---------------------------------------------------------------- smoke tests on real project files
def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_parses_real_execution_liquidity_section_and_it_is_clean():
    path = _project_root() / "docs" / "thesis_sections" / "execution_liquidity.md"
    if not path.exists():
        pytest.skip("docs/thesis_sections/execution_liquidity.md not present")
    report = cc.parse_document(path)
    print("\n".join(report.summary_lines()))
    # This is this job's own, fully written section: every one of its local
    # [E..] markers should resolve (defined and cited) -- a real failure here
    # would be a real bug in that file.
    assert report.orphan_markers == []
    assert report.duplicate_numbers == []
    assert report.uncited_references == []
    assert report.refs_heading_line is not None


def test_parses_real_thesis_without_crashing():
    path = _project_root() / "docs" / "THESIS.md"
    if not path.exists():
        pytest.skip("docs/THESIS.md not present")
    report = cc.parse_document(path)
    # THESIS.md is a live document other jobs are still editing; only assert
    # this script can parse it and produces a report, not that it is clean.
    print("\n".join(report.summary_lines()))
    assert isinstance(report.ok, bool)
    assert report.refs_heading_line is not None      # it has a "## References" heading
