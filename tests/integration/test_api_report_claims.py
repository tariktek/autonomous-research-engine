"""GET /v1/runs/{id}/report, /claims and /evidence/{evidence_id} (SRS §07; FR-04, UI-03, UI-04,
EV-04, EV-05, T-10)."""

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Run
from app.main import attach_state, create_app
from app.schemas.claims import ClaimEvidenceIn, ClaimIn, EvidenceRelation, Verdict
from app.schemas.report import ReportOut
from app.services.claim_store import PgClaimStore
from app.services.evidence_store import PgEvidenceStore
from tests.unit.test_claim_store_contract import make_claim, make_doc
from tests.unit.test_evidence_store_contract import make_passage, make_source

pytestmark = pytest.mark.db

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}
BODY = {"topic": "Edge AI comparison", "language": "en"}
WORKER = "w-api-report"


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


async def _new_run(client: httpx.AsyncClient, sm: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    run_id = uuid.UUID((await client.post("/v1/runs", json=BODY, headers=ALICE)).json()["run_id"])
    async with sm.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(lease_owner=WORKER))
    return run_id


async def _seed_evidence(
    sm: async_sessionmaker[AsyncSession], run_id: uuid.UUID, n: int = 2
) -> tuple[uuid.UUID, list[uuid.UUID]]:
    store = PgEvidenceStore(sm, WORKER)
    src, _ = await store.add_source(
        run_id, make_source(f"https://docs.test/{run_id}", title="Datasheet")
    )
    ids = await store.add_passages(
        run_id, src.id, "t1", [make_passage(f"passage {i} of {run_id}", f"c{i}") for i in range(n)]
    )
    return src.id, ids


def _assert_error(resp: httpx.Response, status: int, code: str) -> dict[str, object]:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["error"]["code"] == code
    assert body["request_id"] and resp.headers["X-Request-ID"] == body["request_id"]
    assert "Traceback" not in resp.text
    error: dict[str, object] = body["error"]
    return error


# --------------------------------------------------------------------------- report


async def test_fr04_report_409_before_report_exists(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    for fmt in ("json", "markdown"):
        resp = await client.get(f"/v1/runs/{run_id}/report", params={"format": fmt}, headers=ALICE)
        err = _assert_error(resp, 409, "report_not_ready")
        assert "status=QUEUED" in str(err["message"])


async def test_fr04_report_409_for_terminal_run_without_report(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    async with sessionmaker.begin() as s:
        await s.execute(update(Run).where(Run.id == run_id).values(status="FAILED"))
    err = _assert_error(
        await client.get(f"/v1/runs/{run_id}/report", headers=ALICE), 409, "report_not_ready"
    )
    assert err["message"] == "run ended with status FAILED without a report"


async def test_fr04_ui03_report_json_and_markdown_after_save(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    store = PgClaimStore(sessionmaker, WORKER)
    await store.save_report(run_id, "# Draft", make_doc(run_id, "draft"))
    saved = await store.save_report(run_id, "# Rapor\n\nÖzet — çğüşıö [S1]\n", make_doc(run_id))

    resp = await client.get(f"/v1/runs/{run_id}/report", headers=ALICE)
    assert resp.status_code == 200
    report = ReportOut.model_validate(resp.json())
    assert report.report_id == saved.id and report.version == 2
    assert report.run_id == run_id
    assert report.markdown == saved.markdown
    assert report.report == saved.doc

    md = await client.get(f"/v1/runs/{run_id}/report", params={"format": "markdown"}, headers=ALICE)
    assert md.status_code == 200
    assert md.headers["content-type"] == "text/markdown; charset=utf-8"
    assert md.content.decode("utf-8") == saved.markdown


async def test_fr04_report_bad_format_is_422(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    resp = await client.get(f"/v1/runs/{run_id}/report", params={"format": "pdf"}, headers=ALICE)
    _assert_error(resp, 422, "validation_error")


# --------------------------------------------------------------------------- claims


async def test_ev04_ev05_claims_listed_with_links_and_sources(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    source_id, (e1, e2) = await _seed_evidence(sessionmaker, run_id)
    store = PgClaimStore(sessionmaker, WORKER)
    old, kept, newer = await store.add_claims(
        run_id,
        [
            make_claim(e1, task="t1", rnd=0, text="old claim"),
            ClaimIn(
                task_key="t2",
                round=0,
                text="X is 1 W",
                conditions="at 240 MHz",
                verdict=Verdict.CONTRADICTED,
                explanation="two sources disagree",
                links=[
                    ClaimEvidenceIn(
                        evidence_id=e2, relation=EvidenceRelation.CONTRADICTS, quote="2 W"
                    ),
                    ClaimEvidenceIn(
                        evidence_id=e1,
                        relation=EvidenceRelation.SUPPORTS,
                        quote="1 W",
                        condition="idle",
                    ),
                ],
            ),
            make_claim(e2, task="t1", rnd=1, text="new claim"),
        ],
    )
    await store.supersede_claims(run_id, ["t1"], before_round=1)

    resp = await client.get(f"/v1/runs/{run_id}/claims", headers=ALICE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == str(run_id)
    assert [c["id"] for c in body["items"]] == [str(kept.id), str(newer.id)]
    contradicted = body["items"][0]
    assert contradicted["verdict"] == "CONTRADICTED"
    assert contradicted["conditions"] == "at 240 MHz"
    assert contradicted["links"] == [
        {
            "evidence_id": str(e2),
            "source_id": str(source_id),
            "relation": "contradicts",
            "quote": "2 W",
            "condition": "",
        },
        {
            "evidence_id": str(e1),
            "source_id": str(source_id),
            "relation": "supports",
            "quote": "1 W",
            "condition": "idle",
        },
    ]

    every = await client.get(
        f"/v1/runs/{run_id}/claims", params={"include_superseded": "true"}, headers=ALICE
    )
    assert [c["id"] for c in every.json()["items"]] == [str(old.id), str(kept.id), str(newer.id)]


async def test_ev04_claims_empty_list(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    resp = await client.get(f"/v1/runs/{run_id}/claims", headers=ALICE)
    assert resp.json() == {"run_id": str(run_id), "items": []}


# ------------------------------------------------------------------ evidence by id


async def test_ui04_evidence_by_id_returns_passage_and_source(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    run_id = await _new_run(client, sessionmaker)
    source_id, (e1, _) = await _seed_evidence(sessionmaker, run_id)
    resp = await client.get(f"/v1/runs/{run_id}/evidence/{e1}", headers=ALICE)
    assert resp.status_code == 200
    item = resp.json()
    assert item["id"] == str(e1)
    assert item["passage"] == f"passage 0 of {run_id}" and item["locator"] == "c0"
    assert item["source"]["id"] == str(source_id)
    assert item["source"]["url"] == f"https://docs.test/{run_id}"
    assert item["source"]["title"] == "Datasheet"


async def test_t10_ui04_evidence_of_other_run_is_404(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    mine = await _new_run(client, sessionmaker)
    other = await _new_run(client, sessionmaker)  # also alice's
    _, (foreign_ev, _) = await _seed_evidence(sessionmaker, other)
    for ev_id in (foreign_ev, uuid.uuid4()):
        resp = await client.get(f"/v1/runs/{mine}/evidence/{ev_id}", headers=ALICE)
        err = _assert_error(resp, 404, "not_found")
        assert err["message"] == "evidence not found"
        assert "passage" not in resp.text


# ------------------------------------------------------------------- ownership (T-10)


@pytest.mark.parametrize(
    "path",
    ["report", "report?format=markdown", "claims", "evidence/{ev}"],
)
async def test_t10_sec03_new_endpoints_foreign_or_unknown_run_is_404(
    client: httpx.AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], path: str
) -> None:
    run_id = await _new_run(client, sessionmaker)
    _, (ev, _) = await _seed_evidence(sessionmaker, run_id)
    await PgClaimStore(sessionmaker, WORKER).save_report(run_id, "# secret", make_doc(run_id))
    suffix = path.format(ev=ev)
    foreign = await client.get(f"/v1/runs/{run_id}/{suffix}", headers=BOB)
    missing = await client.get(f"/v1/runs/{uuid.uuid4()}/{suffix}", headers=ALICE)
    for resp in (foreign, missing):
        err = _assert_error(resp, 404, "not_found")
        assert err["message"] == "run not found"
        assert "secret" not in resp.text and "passage" not in resp.text
    assert (await client.get(f"/v1/runs/{run_id}/{suffix}")).status_code == 401
