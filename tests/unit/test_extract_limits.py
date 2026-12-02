"""SEC-04: extraction is bounded in time and memory - linear HTML walk, element/depth caps,
total text cap, tightened pypdf limits and PDF content/time budgets.

Payloads are the security reviewer's probes (nested <span>, PDF with a tiny file but megabytes of
decoded content stream)."""

import io
import time
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter, get_configuration
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app.tools.extract as extract_mod
from app.tools.extract import extract_document
from app.tools.ports import ExtractionFailed, ToolBlocked
from tests.unit.test_extract import all_text, fetched

HOSTILE_OPS = b"BT /F1 1 Tf (x) Tj ET\n"  # tiny text runs with a font switch: slow to extract


def pdf_with_contents(contents: list[bytes]) -> bytes:
    """One page per entry; each page's /Contents is the given (flate-compressed) stream."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    for raw in contents:
        page = writer.add_blank_page(200, 200)
        stream = DecodedStreamObject()
        stream.set_data(raw)
        page[NameObject("/Contents")] = writer._add_object(stream.flate_encode())
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def hostile_pdf(decoded_bytes: int, pages: int = 1) -> bytes:
    return pdf_with_contents([HOSTILE_OPS * (decoded_bytes // len(HOSTILE_OPS))] * pages)


def text_page(sentence: str) -> bytes:
    return f"BT /F1 12 Tf 10 100 Td ({sentence}) Tj ET".encode("latin-1")


def nested_spans(n: int) -> bytes:
    return b"<div>" + b"<span>a" * n + b"</div>"


# ------------------------------------------------------------------------------ HTML


def test_t08_sec04_deeply_nested_html_fails_fast() -> None:
    started = time.perf_counter()
    with pytest.raises(ExtractionFailed) as info:
        extract_document(fetched(nested_spans(8000)))
    assert info.value.code == "document_too_complex"
    assert time.perf_counter() - started < 1.0  # was 2.8 s (O(n^2) nearest-block walk)


def test_t08_sec04_html_block_walk_is_linear_in_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the depth cap lifted, 16,000 nested spans still finish quickly: the nearest block is
    carried down the tree instead of searched upwards from every text node (old: ~11 s)."""
    monkeypatch.setattr(extract_mod, "MAX_HTML_DEPTH", 10**6)
    started = time.perf_counter()
    doc = extract_document(fetched(nested_spans(16_000)))
    assert time.perf_counter() - started < 4.0
    assert all_text(doc).replace("\n", "") == "a" * 16_000


def test_t08_sec04_nesting_below_cap_still_extracted() -> None:
    doc = extract_document(fetched(b"<div>" + b"<span>word " * 900 + b"</div>"))
    assert all_text(doc).count("word") == 900


def test_t08_sec04_unclosed_paragraphs_nest_but_are_extracted() -> None:
    """html.parser nests unclosed <p>; a long old-style page must still work."""
    body = "<body>" + "".join(
        f"<p>Old style paragraph {i} without a closing tag." for i in range(300)
    )
    doc = extract_document(fetched(body))
    assert "paragraph 299" in all_text(doc)


def test_t08_sec04_element_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract_mod, "MAX_HTML_ELEMENTS", 100)
    extract_document(fetched("<p>x</p>" * 90))
    with pytest.raises(ExtractionFailed) as info:
        extract_document(fetched("<p>x</p>" * 150))
    assert info.value.code == "document_too_complex"


def test_t08_sec04_element_and_depth_defaults() -> None:
    assert extract_mod.MAX_HTML_ELEMENTS == 50_000
    assert extract_mod.MAX_HTML_DEPTH == 1_000
    assert extract_mod.MAX_TEXT_CHARS == 500_000


def test_t08_sec04_grouping_unchanged_for_mixed_blocks() -> None:
    doc = extract_document(
        fetched(
            "<div>Before the list.<ul><li>First <b>item</b></li><li>Second</li></ul>"
            "After the list.<p>Para <span>with <i>inline</i></span> text.</p></div>"
        )
    )
    paragraphs = all_text(doc).split("\n\n")
    assert paragraphs == [
        "Before the list.",
        "First item",
        "Second",
        "After the list.",
        "Para with inline text.",
    ]


# ------------------------------------------------------------------------- text cap


@pytest.mark.parametrize("ctype", ["text/html", "text/plain"])
def test_t08_sec04_total_text_capped_with_warning(
    ctype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extract_mod, "MAX_TEXT_CHARS", 1000)
    sentence = "This sentence is forty-five characters long. "
    if ctype == "text/html":
        body = "".join(f"<p>{sentence * 3}</p>" for _ in range(100))
    else:
        body = "\n\n".join(sentence * 3 for _ in range(100))
    doc = extract_document(fetched(body, content_type=ctype))
    assert "text_truncated:1000" in doc.warnings
    # the cap counts paragraph text; passages may also contain the "\n\n" joins
    total = sum(len(p.text.replace("\n\n", "")) for p in doc.passages)
    assert 900 <= total <= 1000


def test_t08_sec04_small_document_not_truncated() -> None:
    doc = extract_document(fetched("<p>Short and sweet.</p>"))
    assert doc.warnings == []


def test_t08_sec04_unsupported_type_message_sanitized() -> None:
    with pytest.raises(ToolBlocked) as info:
        extract_document(fetched(b"x", content_type="image/<svg onload=IGNORE>" + "a" * 200))
    assert "<" not in info.value.message and "IGNORE" not in info.value.message
    assert len(info.value.message) <= len("cannot extract ") + 60


# ------------------------------------------------------------------------------- PDF


def test_t08_sec04_pypdf_limits_scoped_to_extraction() -> None:
    default = get_configuration()
    with extract_mod._pdf_limits():
        tight = get_configuration()
        assert tight.zlib_maximum_output_length == 16_000_000
        assert tight.stream_decoding_work_maximum_length == 32_000_000
        assert tight.stream_parsing_work_maximum_count == 300_000
        assert tight.jbig2dec_binary is None
    assert get_configuration() == default


def test_t08_sec04_pdf_huge_content_stream_fails_fast() -> None:
    """Reviewer probe: 11 KB file, 4 MB decoded content stream (was 46-50 s, 181 MB)."""
    body = hostile_pdf(4 * 1024 * 1024)
    assert len(body) < 20_000
    started = time.perf_counter()
    with pytest.raises(ExtractionFailed) as info:
        extract_document(fetched(body, content_type="application/pdf"))
    assert info.value.code == "document_too_complex"
    assert time.perf_counter() - started < 2.0


def test_t08_sec04_pdf_oversized_page_skipped_others_kept() -> None:
    body = pdf_with_contents(
        [
            text_page("The first page has a normal text layer."),
            HOSTILE_OPS * (600_000 // len(HOSTILE_OPS)),
            text_page("The third page is fine as well."),
        ]
    )
    doc = extract_document(fetched(body, content_type="application/pdf"))
    text = all_text(doc)
    assert "first page" in text and "third page" in text
    assert "pdf_pages_too_large:1_pages" in doc.warnings
    assert {p.locator.split("|")[0] for p in doc.passages} == {"p1", "p3"}


def test_t08_sec04_pdf_total_content_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract_mod, "MAX_PDF_CONTENT_BYTES", 100)
    sentence = text_page("A page of text long enough to count against the budget.")
    body = pdf_with_contents([sentence, sentence, sentence])
    doc = extract_document(fetched(body, content_type="application/pdf"))
    assert {p.locator.split("|")[0] for p in doc.passages} == {"p1"}
    assert "pdf_content_budget:1/3_pages" in doc.warnings


def test_t08_sec04_pdf_time_budget_stops_between_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"t": 0.0}

    def monotonic() -> float:
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(extract_mod, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(extract_mod, "PDF_TIME_BUDGET_SECONDS", 1.5)
    page = text_page("Each page holds a single sentence of text.")
    doc = extract_document(fetched(pdf_with_contents([page] * 3), content_type="application/pdf"))
    assert {p.locator.split("|")[0] for p in doc.passages} == {"p1"}
    assert "pdf_time_budget:1/3_pages" in doc.warnings


def test_t08_sec04_pdf_text_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract_mod, "MAX_TEXT_CHARS", 30)
    page = text_page("Each page holds a single sentence of text.")
    doc = extract_document(fetched(pdf_with_contents([page] * 3), content_type="application/pdf"))
    assert "text_truncated:30" in doc.warnings
    assert len(all_text(doc)) <= 30
