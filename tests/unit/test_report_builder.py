"""Report builder: 8 fixed sections, bibliography only from DB rows, citation mapping
claims → evidence → sources, escaping of hostile text (UI-03, FR-04, SEC-02)."""

# Turkish section headings contain the dotless i on purpose.
# ruff: noqa: RUF001

import re
import uuid
from typing import Any

import pytest

from app.agents.report_builder import build_report, md_escape, md_link, neutralize
from app.schemas.claims import Verdict
from app.schemas.evidence import SourceStatus
from app.schemas.report import WriterOutput
from tests.unit._report_fakes import NOW, World, claim, standard_world, supports

SECTIONS = {
    "en": [
        "Executive summary",
        "Research question and scope",
        "Method and source selection",
        "Findings",
        "Conflicts and open questions",
        "Limitations",
        "Bibliography",
        "Cost and run statistics",
    ],
    "tr": [
        "Yönetici özeti",
        "Araştırma sorusu ve kapsam",
        "Yöntem ve kaynak seçimi",
        "Bulgular",
        "Çelişkiler ve açık sorular",
        "Sınırlamalar",
        "Kaynakça",
        "Maliyet ve çalışma istatistikleri",
    ],
}

WRITER = WriterOutput.model_validate(
    {
        "executive_summary": "A runs at 240 MHz [C1]; latency is disputed [C3].",
        "findings": [
            {"statement": "B uses 2 MB of SRAM [C2].", "claims": ["C2"]},
            {"statement": "A runs at 240 MHz [C1].", "claims": ["C1"]},
        ],
        "conflicts": [{"statement": "Latency depends on firmware [C3].", "claims": ["C3"]}],
        "open_questions": ["Is C the fastest?"],
        "limitations": ["Only two fetched sources."],
    }
)


async def _build(make_state: Any, w: World, writer: WriterOutput | None, **kw: Any) -> Any:
    state = w.state(make_state, **kw.pop("state", {}))
    claims = await w.claims.list_claims(w.run_id)
    evidence = list(w.evidence.evidence.values())
    mode = "llm" if writer is not None else "deterministic"
    return build_report(
        state,
        claims,
        evidence,
        w.sources,
        writer,
        mode=kw.pop("mode", mode),
        partial_reason=kw.pop("partial_reason", None),
        model="fake-model",
        provider="fake",
        now=NOW,
    )


def _labels_in(text: str) -> set[str]:
    return set(re.findall(r"\[(S\d+)\]", text))


@pytest.mark.parametrize("lang", ["en", "tr"])
@pytest.mark.parametrize("use_writer", [True, False])
async def test_ui03_report_has_eight_sections_and_bibliography_from_db(
    make_state, lang: str, use_writer: bool
) -> None:
    w = await standard_world(uuid.uuid4())
    doc, md = await _build(make_state, w, WRITER if use_writer else None, state={"language": lang})

    assert re.findall(r"^## (.+)$", md, flags=re.M) == SECTIONS[lang]
    # Every [S#] in the text has a bibliography entry and vice versa.
    bib = {c.label: c for c in doc.bibliography}
    assert [c.label for c in doc.bibliography] == [f"S{i}" for i in range(1, len(bib) + 1)]
    body = md.split(f"## {SECTIONS[lang][6]}")[0]
    assert _labels_in(body) == set(bib)
    for f in [*doc.findings, *doc.conflicts]:
        assert _labels_in(f.text) == set(f.citations) and f.citations
        assert set(f.citations) <= set(bib)
    # Bibliography entries are DB rows: same URL/title/status as the stored source.
    db = {s.id: s for s in w.evidence.sources.values()}
    for c in doc.bibliography:
        src = db[c.source_id]
        assert c.url == (src.final_url or src.url)
        assert c.title == src.title and c.status == src.status and c.kind == src.kind
        assert f"]({c.url})" in md
        # Every evidence id used belongs to this source.
        assert c.evidence_ids
        assert all(w.evidence.evidence[e].source_id == c.source_id for e in c.evidence_ids)
    # Claim ids → evidence → source consistency for findings.
    claims = {c.id: c for c in await w.claims.list_claims(w.run_id)}
    label_of = {c.source_id: c.label for c in doc.bibliography}
    for f in doc.findings:
        expected = {
            label_of[w.evidence.evidence[link.evidence_id].source_id]
            for cid in f.claim_ids
            for link in claims[cid].links
            if link.relation == "supports"
        }
        assert set(f.citations) == expected
    # The snippet-only source is cited only for the unresolved claim; C5 has no source.
    assert {u.verdict for u in doc.unresolved} == {Verdict.INSUFFICIENT, Verdict.UNVERIFIED}
    assert doc.stats.claims_by_verdict == {
        "SUPPORTED": 2,
        "CONTRADICTED": 1,
        "INSUFFICIENT": 1,
        "UNVERIFIED": 1,
    }
    assert doc.complete is use_writer
    assert doc.mode == ("llm" if use_writer else "deterministic")


async def test_labels_follow_first_appearance_findings_conflicts_unresolved(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    doc, _ = await _build(make_state, w, WRITER)
    # First finding cites C2 (source b), the second C1 (source a); snippet c comes last.
    urls = [c.url for c in doc.bibliography]
    assert urls == ["https://b.test/blog/post", "https://a.test/datasheet", "https://c.test/x"]
    assert doc.findings[0].text == "B uses 2 MB of SRAM [S1]."
    assert doc.findings[1].text == "A runs at 240 MHz [S2]."
    assert doc.conflicts[0].text == "Latency depends on firmware [S2][S1]."
    assert doc.executive_summary == "A runs at 240 MHz [S2]; latency is disputed [S2][S1]."
    assert doc.open_questions == ["Is C the fastest?"]
    assert "Only two fetched sources." in doc.limitations


async def test_deterministic_report_lists_conflict_conditions_and_limitations(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    doc, md = await _build(make_state, w, None, partial_reason="time limit reached (300s)")
    assert doc.mode == "deterministic" and not doc.complete
    assert [f.text for f in doc.findings] == ["A runs at 240 MHz [S1]", "B uses 2 MB of SRAM [S2]"]
    [conflict] = doc.conflicts
    assert "supported by [S1] (at 240 MHz)" in conflict.text
    assert "contradicted by [S2] (2023 firmware)" in conflict.text
    assert doc.open_questions == []
    lim = " | ".join(doc.limitations)
    assert "Partial report: time limit reached (300s)" in lim
    assert "1 of 3 cited sources are snippet-only" in lim
    assert "1 have an unknown publication date" in lim
    assert "Research rounds used: 1" in lim
    assert "Deterministic report (no writer model)." in lim
    assert "time limit reached" in doc.executive_summary
    assert "**Partial report:** time limit reached \\(300s\\)" in md


async def test_sec02_supported_claim_with_only_snippet_evidence_is_not_a_finding(
    make_state,
) -> None:
    w = World(uuid.uuid4())
    await w.source("c", "https://c.test/x", status=SourceStatus.SNIPPET_ONLY, passages=1)
    await w.add(claim("C is fast", Verdict.SUPPORTED, supports(w.ev("c"))))
    doc, _ = await _build(make_state, w, None)
    assert doc.findings == []
    [ref] = doc.unresolved
    assert ref.verdict == Verdict.INSUFFICIENT and ref.citations == ["S1"]


async def test_supported_claim_without_resolvable_evidence_is_unverified(make_state) -> None:
    w = World(uuid.uuid4())
    await w.source("a", "https://a.test/")
    await w.add(claim("A is fast", Verdict.SUPPORTED, supports(w.ev("a"))))
    del w.evidence.evidence[w.ev("a")]  # evidence row gone: nothing to cite
    doc, md = await _build(make_state, w, None)
    assert doc.findings == [] and doc.bibliography == []
    assert doc.unresolved[0].verdict == Verdict.UNVERIFIED
    assert "citation\\_unresolved" in md


async def test_sec02_hostile_titles_and_claims_are_escaped(make_state) -> None:
    w = World(uuid.uuid4())
    await w.source(
        "x",
        "https://x.test/a)(b<c>",
        title="Evil](javascript:alert(1)) <script>alert(1)</script> [S9]",
    )
    await w.source("j", "javascript:alert(1)", title="JS link")
    await w.add(
        claim(
            "Fast [S9](javascript:alert(2)) <img src=x onerror=alert(3)>\n# heading",
            Verdict.SUPPORTED,
            supports(w.ev("x")),
            conditions="*bold* `code` | pipe",
        ),
        claim("JS claim [C2]", Verdict.SUPPORTED, supports(w.ev("j"))),
    )
    doc, md = await _build(
        make_state, w, None, state={"topic": "Topic <b>x</b> [link](https://e.test)"}
    )
    assert "<script" not in md and "<img" not in md and "<b>" not in md
    assert "](javascript:" not in md and "(javascript:" not in md.replace("\\(javascript:", "")
    assert "javascript:alert(1)" not in re.sub(r"\\.", "", md.split("## Bibliography")[0])
    assert "\n# heading" not in md
    # Only real labels look like citations; the hostile [S9] became plain text.
    assert _labels_in(md) == {"S1", "S2"} == {c.label for c in doc.bibliography}
    assert "[S9]" not in doc.findings[0].text and "(S9)" in doc.findings[0].text
    assert "[C2]" not in doc.findings[1].text
    # The hostile URL is percent-encoded inside a code-built link; javascript: is never linked.
    assert "](https://x.test/a%29%28b%3Cc%3E)" in md
    assert "JS link (URL not shown)" in md
    # The JSON keeps the DB values verbatim (UIs must escape on render).
    assert doc.bibliography[0].url == "https://x.test/a)(b<c>"


def test_md_helpers() -> None:
    assert md_escape("a*b_c [x](y) <i>") == "a\\*b\\_c \\[x\\]\\(y\\) &lt;i&gt;"
    assert md_escape("see https://a.test and www.b.test") == (
        "see https:\\/\\/a.test and www\\.b.test"
    )
    assert md_link("t", "javascript:alert(1)") == "t (URL not shown)"
    assert md_link("t", "data:text/html,x") == "t (URL not shown)"
    assert md_link("t", "https://a.test/x y") == "[t](https://a.test/x%20y)"
    assert neutralize("x [S3] y [C1, C2] [note]") == "x (S3) y (C1, C2) [note]"


async def test_complete_requires_llm_mode_findings_and_no_partial_reason(make_state) -> None:
    w = await standard_world(uuid.uuid4())
    doc, _ = await _build(make_state, w, WRITER, partial_reason="token limit reached (40000)")
    assert doc.mode == "llm" and not doc.complete
    empty = WRITER.model_copy(update={"findings": []})
    doc2, md2 = await _build(make_state, w, empty)
    assert not doc2.complete
    assert "No supported findings." in md2
