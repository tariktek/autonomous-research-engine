# Autonomous Research Engine

A multi-agent research system that plans a research question, gathers evidence from sources,
verifies claims against source passages and writes a cited report — within a bounded budget,
with every step traceable.

> **Status: Sprint 1 (foundation).** API, worker, PostgreSQL state, checkpoints, crash recovery,
> cancellation and the Planner agent work end to end. Research, verification and writing are
> stubs, so runs currently end as `PARTIAL`. See [PLAN.md](PLAN.md).

## Architecture

```
CLI ──► FastAPI ──► PostgreSQL ◄── Worker (LangGraph)
        (runs API)  (runs, tasks,     Supervisor → Planner → Researcher → Verifier → Writer
                     events,          every node: lease + cancel + budget check,
                     checkpoints)     then atomic state + checkpoint + events commit
```

- **Modular monolith + separate worker.** The API only writes jobs; workers claim them with
  `SELECT … FOR UPDATE SKIP LOCKED` and a lease.
- **Deterministic supervisor.** State transitions and budget limits are code, not LLM decisions.
- **Checkpoint per node.** A crashed worker's lease expires, another worker resumes from the last
  committed node, and completed steps are not re-run. Stale workers are fenced by lease owner.
- **Provider adapter.** Agents talk to `LLMAdapter`; `FakeProvider` runs everything offline,
  `AnthropicProvider` uses Claude structured outputs.

## Quick start

```bash
cp .env.example .env              # LLM_PROVIDER=fake works without any API key
docker compose up -d --build      # db (host port 5433) + migrations + api (:8000) + worker
uv sync                           # local tooling / CLI
uv run are run "ESP32-S3 vs STM32H7 for edge AI"   # start a run and follow its events
```

To use Claude, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`
(`LLM_MODEL` defaults to `claude-opus-5-5`).

## API (v1)

All endpoints except health need `X-API-Key`. Errors look like
`{"error": {"code": "...", "message": "..."}, "request_id": "..."}`.

| Method & path | Behaviour |
|---|---|
| `POST /v1/runs` | 202 `{run_id, status}`; optional `Idempotency-Key` (same body → same run, different body → 409); invalid input → 422 |
| `GET /v1/runs/{id}` | 200 status, limits, usage, task progress; other owners get 404 |
| `POST /v1/runs/{id}/cancel` | 202; safe to repeat; terminal runs are unchanged |
| `GET /v1/runs/{id}/events?after=N` | ordered event page; `Last-Event-ID` header resumes after that seq |
| `GET /health/live`, `/health/ready` | liveness; readiness fails when the DB is down |

Example body:

```json
{"topic": "Edge AI comparison", "language": "tr",
 "limits": {"max_tasks": 6, "max_seconds": 300, "max_cost_usd": 1.0}}
```

## Development

```bash
docker compose up -d db                       # tests use the are_test database
uv run ruff check . && uv run ruff format --check .
uv run mypy app worker
uv run pytest -q                              # unit + integration, no API keys needed
uv run pytest -m live                         # real Claude call (needs ANTHROPIC_API_KEY)
```

Test names carry the SRS requirement ids (e.g. `test_t03_or02_killed_worker_resumes_from_checkpoint`).

## Limitations (current)

- Researcher, Verifier and Writer are stubs: no sources, claims or reports yet (Sprints 2–3).
- Event feed is polling; SSE arrives in Sprint 3.
- Rate limiting and SSRF-safe fetching are not implemented yet (Sprints 2 and 4).
