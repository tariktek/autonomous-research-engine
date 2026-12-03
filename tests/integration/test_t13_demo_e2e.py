"""T-13 / UI-03: end-to-end fake-provider demo → sourced Markdown/JSON report with consistent ids.

The run is started over the API and executed by the real worker with Postgres stores, the real
extractor and the offline fakes (FakeProvider, FakeSearch, FakeFetcher). Every id the report
mentions must resolve through the public API to the same run: citations → evidence → sources,
findings → claims → evidence links.
"""

import re
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.llm.fake import FakeProvider
from app.main import attach_state, create_app
from app.schemas.claims import ClaimList, Verdict
from app.schemas.common import RunStatus
from app.schemas.evidence import EvidenceOut, EvidencePage
from app.schemas.report import ReportOut
from app.tools.extract import make_extractor
from app.tools.fake import FakeFetcher, FakeSearch
from worker.main import ResearchTools, Worker

pytestmark = pytest.mark.db

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}


@pytest.fixture
async def client(
    test_settings: Settings,
    engine: AsyncEngine,
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(test_settings, manage_engine=False)
    attach_state(app, test_settings, engine)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _all_evidence(client: httpx.AsyncClient, run_id: uuid.UUID) -> list[EvidenceOut]:
    items: list[EvidenceOut] = []
    cursor: str | None = None
    while True:
        params: dict[str, str | int] = {"limit": 100}
        if cursor:
            params["cursor"] = cursor
        resp = await client.get(f"/v1/runs/{run_id}/evidence", params=params, headers=ALICE)
        assert resp.status_code == 200, resp.text
        page = EvidencePage.model_validate(resp.json())
        items.extend(page.items)
        if page.next_cursor is None:
            return items
        cursor = page.next_cursor


async def test_t13_ui03_fake_provider_demo_report_ids_consistent(
    client: httpx.AsyncClient,
    sessionmaker: async_sessionmaker[AsyncSession],
    test_settings: Settings,
) -> None:
    resp = await client.post(
        "/v1/runs", json={"topic": "ESP32-S3 edge AI", "language": "en"}, headers=ALICE
    )
    assert resp.status_code in (200, 201, 202), resp.text
    run_id = uuid.UUID(resp.json()["run_id"])

    worker = Worker(
        sessionmaker=sessionmaker,
        llm=FakeProvider(),
        settings=test_settings,
        worker_id="w-t13",
        tools=ResearchTools(
            search=FakeSearch(), fetcher=FakeFetcher(), extractor=make_extractor(test_settings)
        ),
    )
    assert await worker.run_once()

    run = (await client.get(f"/v1/runs/{run_id}", headers=ALICE)).json()
    assert run["status"] == RunStatus.COMPLETED, run

    # ------------------------------------------------------------------ JSON report
    resp = await client.get(f"/v1/runs/{run_id}/report", headers=ALICE)
    assert resp.status_code == 200, resp.text
    out = ReportOut.model_validate(resp.json())
    doc = out.report
    assert out.run_id == doc.run_id == run_id
    assert doc.complete and doc.partial_reason is None
    assert doc.mode == "llm"
    assert doc.executive_summary.strip()
    assert doc.findings, "the demo must produce at least one sourced finding"
    assert doc.bibliography

    evidence = {e.id: e for e in await _all_evidence(client, run_id)}
    claims_resp = await client.get(f"/v1/runs/{run_id}/claims", headers=ALICE)
    assert claims_resp.status_code == 200, claims_resp.text
    claims = {c.id: c for c in ClaimList.model_validate(claims_resp.json()).items}

    # Bibliography: labels S1..Sn in order; every source and passage belongs to this run.
    labels = [c.label for c in doc.bibliography]
    assert labels == [f"S{i}" for i in range(1, len(labels) + 1)]
    by_label = {c.label: c for c in doc.bibliography}
    assert len({c.source_id for c in doc.bibliography}) == len(labels)
    for cit in doc.bibliography:
        assert cit.evidence_ids
        for ev_id in cit.evidence_ids:
            ev = evidence[ev_id]  # KeyError = evidence of another run or a fabricated id
            assert ev.source.id == cit.source_id
            assert cit.url in (ev.source.url, ev.source.final_url)
            single = await client.get(f"/v1/runs/{run_id}/evidence/{ev_id}", headers=ALICE)
            assert single.status_code == 200

    # Findings: cite only bibliography labels, rest on firm claims, and every cited source is
    # backed by a link of one of those claims.
    cited: set[str] = set()
    for finding in [*doc.findings, *doc.conflicts]:
        assert finding.claim_ids and finding.citations
        assert set(finding.citations) <= set(labels)
        assert set(re.findall(r"\[(S\d+)\]", finding.text)) <= set(labels)
        linked_sources = set()
        for claim_id in finding.claim_ids:
            claim = claims[claim_id]
            assert claim.verdict in (Verdict.SUPPORTED, Verdict.CONTRADICTED)
            for link in claim.links:
                assert evidence[link.evidence_id].source.id == link.source_id
                linked_sources.add(link.source_id)
        for label in finding.citations:
            assert by_label[label].source_id in linked_sources
        cited |= set(finding.citations)
    # Every bibliography entry is cited somewhere (no padding of the bibliography).
    for ref in doc.unresolved:
        assert ref.claim_id in claims
        cited |= set(ref.citations)
    assert cited == set(labels)

    assert doc.stats.sources >= len(doc.bibliography)
    assert doc.stats.evidence == len(evidence)
    assert sum(doc.stats.claims_by_verdict.values()) == len(claims)

    # ------------------------------------------------------------------ Markdown report
    md_resp = await client.get(
        f"/v1/runs/{run_id}/report", params={"format": "markdown"}, headers=ALICE
    )
    assert md_resp.status_code == 200, md_resp.text
    assert md_resp.headers["content-type"].startswith("text/markdown")
    assert md_resp.headers["x-content-type-options"] == "nosniff"
    md = md_resp.text
    assert md == out.markdown
    assert not re.search(r"\b[CE]\d{1,3}\b", md), "internal handles leaked into the report"
    assert set(re.findall(r"\[(S\d+)\]", md)) == set(labels)
    for cit in doc.bibliography:
        assert cit.url in md
    headings = re.findall(r"^## (.+)$", md, flags=re.MULTILINE)
    assert len(headings) == 8, headings

    # ------------------------------------------------------------------ ownership (T-10)
    assert (await client.get(f"/v1/runs/{run_id}/report", headers=BOB)).status_code == 404
