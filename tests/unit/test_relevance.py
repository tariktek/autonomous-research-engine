"""Deterministic passage relevance used by the Researcher (no LLM)."""

import uuid

from app.agents.relevance import bm25_scores, query_terms, select_passages, tokenize
from app.schemas.evidence import FetchResult, PassageIn
from app.tools.fake import FakeFetcher
from app.tools.urls import text_hash
from tests.unit._research_fakes import paragraph_extractor, subtask


def P(text: str, loc: str = "p") -> PassageIn:
    return PassageIn(locator=loc, text=text, passage_hash=text_hash(text))


def test_tokenize_lowercases_drops_stopwords_keeps_numbers_and_units() -> None:
    assert tokenize("What is the ESP32-S3 current at 3.3V and 240 MHz?") == [
        "esp32",
        "s3",
        "current",
        "3.3v",
        "240",
        "mhz",
    ]
    assert tokenize("Bu bir ölçüm ve test için") == ["ölçüm", "test"]
    # Query and passage share the same folding, so dotted capitals still match.
    assert tokenize("İSTANBUL") == tokenize("istanbul") == ["istanbul"]
    assert tokenize("a b 5 x") == ["5"]
    assert tokenize("1,200 units.") == ["1,200", "units"]


def test_query_terms_are_unique_and_include_queries() -> None:
    task = subtask("t1", "sensor current", "sensor power")
    terms = query_terms(task)
    assert len(terms) == len(set(terms))
    assert {"sensor", "current", "power", "measurements", "t1"} <= set(terms)


def test_bm25_rare_terms_and_frequency_rank_higher() -> None:
    docs = [["sensor", "power"], ["sensor", "sensor", "power"], ["weather"]]
    scores = bm25_scores(docs, ["sensor"])
    assert scores[1] > scores[0] > 0
    assert scores[2] == 0
    assert bm25_scores([], ["x"]) == []


def test_select_passages_orders_by_score_and_limits_k() -> None:
    task = subtask("t1", "sensor current")
    passages = [
        P("Background on the company history.", "c0"),
        P("Sensor current is 42 mA.", "c1"),
        P("Sensor current sensor current measurements: 42 mA, 50 mA.", "c2"),
        P("The sensor is small.", "c3"),
    ]
    chosen = select_passages(passages, task, 2)
    assert [p.locator for p in chosen] == ["c2", "c1"]
    assert select_passages(passages, task, 10)[-1].locator == "c3"
    assert all(p.locator != "c0" for p in select_passages(passages, task, 10))


def test_select_passages_ties_keep_document_order() -> None:
    task = subtask("t1", "sensor")
    passages = [P("sensor one", "a"), P("sensor two", "b"), P("sensor six", "c")]
    assert [p.locator for p in select_passages(passages, task, 3)] == ["a", "b", "c"]


def test_select_passages_none_relevant_returns_empty() -> None:
    task = subtask("t1", "sensor current")
    assert select_passages([P("weather today is sunny")], task, 3) == []
    assert select_passages([], task, 3) == []
    assert select_passages([P("sensor")], task, 0) == []


async def test_fake_page_weather_paragraph_not_selected() -> None:
    task = subtask("t1", "esp32 benchmark")
    result: FetchResult = await FakeFetcher().fetch(
        "https://fake-source.test/doc/x?q=esp32+benchmark", trace_id=uuid.uuid4()
    )
    doc = paragraph_extractor(result)
    assert len(doc.passages) == 4
    chosen = select_passages(doc.passages, task, 4)
    assert chosen
    assert all("weather" not in p.text for p in chosen)


def test_select_passages_is_deterministic() -> None:
    task = subtask("t1", "sensor current")
    passages = [P(f"sensor current value {i}", f"c{i}") for i in range(5)]
    assert select_passages(passages, task, 3) == select_passages(passages, task, 3)
