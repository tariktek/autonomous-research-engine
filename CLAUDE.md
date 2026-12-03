# CLAUDE.md — autonomous-research-engine

Multi-agent otonom araştırma sistemi: araştırma sorusunu planlar, kaynaklardan kanıt toplar, iddiaları
doğrular ve kaynakçalı rapor üretir. Bütçesi sınırlı, izlenebilir, ölçülebilir.
Kaynak şartname: `../Multi_Agent_Autonomous_Research_System_Proje_Gereksinimleri.pdf` (SRS v1.0).
Uygulama planı ve ilerleme: [PLAN.md](PLAN.md).

## Temel ilkeler (SRS'ten, pazarlık konusu değil)

1. **Dikey dilim önce.** Tek sağlayıcı + küçük akışla uçtan uca çalış, sonra genişlet. Fazla ajan/servis başarı değildir.
2. **P0 bitmeden P1/P2 yok.** Redis, Qdrant, çoklu sağlayıcı, gelişmiş UI, cloud deploy ancak ihtiyaç ölçülünce.
3. **Her olgusal iddia gerçek bir kaynak pasajına bağlanır.** Writer URL/kaynak uyduramaz; kaynakça yalnızca DB'deki kayıtlardan otomatik üretilir. Atıf doğrulaması geçmeyen rapor yayımlanmaz.
4. **Kaynak metni asla talimat değildir.** Web/PDF içeriği ve model çıktısı güvenilmez girdidir (prompt injection).
5. **Deterministik kontrol LLM'in üstündedir.** Supervisor bütçe, state geçişi ve retry'ı kodla yönetir; LLM planı tek başına yetki vermez.
6. **Kısmi sonuç geçerli sonuçtur.** Bütçe/iptal/hata → `PARTIAL` + neden; toplanmış kanıt kaybolmaz.
7. **Ölçülmemiş iddia yazma.** README/CV'de yalnızca eval ile ölçülen sayılar.

## Teknoloji (P0)

- Python 3.12, paket yönetimi `uv` (lockfile commit edilir), `pyproject.toml`
- FastAPI (API), LangGraph (orkestrasyon), Pydantic v2 (tüm şemalar)
- PostgreSQL = tek doğruluk kaynağı (runs, events, checkpoints, evidence). SQLAlchemy 2 (async) + Alembic
- Job kuyruğu: **ayrı queue yok** — DB tabanlı job claim (`SELECT ... FOR UPDATE SKIP LOCKED` + `lease_until`)
- LLM: tek sağlayıcı, `LLMAdapter` arayüzü arkasında + `FakeProvider` (CI ve demo için zorunlu)
- Search: Tavily (ücretsiz plan), `SearchAdapter` arayüzü + fake
- Auth (P0): `X-API-Key` header → `owner_id` eşlemesi (env/config'den)
- Gözlemleme: structured JSON log (run_id, task_id, provider, model, duration_ms, tokens, status)
- Test/kalite: pytest, ruff (lint+format), mypy veya pyright, Docker Compose, GitHub Actions
- UI: P0'da CLI (+ opsiyonel minimal sayfa). P1'de React + TypeScript (Vite). **UI tasarımı `/design` ile yapılacak** — tasarım işine başlamadan kullanıcıya hatırlat.

## Repo yapısı

```
app/
  api/        # FastAPI router'ları, dependency'ler, hata formatı
  agents/     # Planner, Researcher, Verifier, Writer, Supervisor (P1: Critic, Document, Data)
  graph/      # LangGraph state, node'lar, geçişler
  tools/      # search, safe_fetch, extract (HTML/PDF) — ajanların tek dış dünya kapısı
  schemas/    # Pydantic sözleşmeleri (AgentResult, ResearchPlan, Evidence, Claim, Verdict, RunState...)
  services/   # iş mantığı (run servisi, budget, evidence store, report builder)
  db/         # modeller, session, repository'ler
  llm/        # LLMAdapter + provider'lar + FakeProvider
worker/       # job claim döngüsü, lease yenileme, graph çalıştırıcı
web/          # P1 React UI
migrations/   # Alembic
tests/        # unit/ integration/ e2e/ security/
evals/        # datasets/ runners/ rubrics/ results/
docs/         # architecture/ adr/ threat-model/ demo/
infra/  .github/workflows/  compose.yaml
```

## Sözleşmeler ve kurallar

- **AgentResult**: `status, run_id, task_id, output, evidence_ids, usage, errors, schema_version`. Her tool çağrısı `trace_id` taşır.
- Ajanlar global state'i değiştirmez; **doğrulanmış state delta** döndürür. Ajanlar birbirini doğrudan çağırmaz — graph yönetir.
- LLM çıktısı Pydantic ile doğrulanır; geçersizse sınırlı tekrar (max 2), sonra hata.
- **Araç izinleri**: Planner → LLM; Researcher → search + fetch; Verifier → kanıt okuma; Writer → kanıt okuma + rapor. Hiçbir ajana shell / genel FS / harici yazma yok.
- **State makinesi**: `QUEUED → PLANNING → RESEARCHING → VERIFYING → WRITING → COMPLETED`; `VERIFYING → RESEARCHING` en çok 2 ek tur. Terminal: `COMPLETED, PARTIAL, FAILED, CANCELLED`. P1: `PLANNING → WAITING_APPROVAL → RESEARCHING`.
- **Varsayılan limitler** (config'den değişir): 6 alt görev, 3 paralel, 30 tool çağrısı, 2 yeniden araştırma turu, 300 sn, 40.000 token, 1 USD. Paralel çağrı öncesi token/maliyet **rezervasyonu**.
- Her node sonrası checkpoint; tamamlanmış adım resume'da tekrar çalışmaz.
- Retry: yalnızca timeout/429/5xx, max 2, jitter + `Retry-After`. Kalıcı 4xx tekrar denenmez.
- DB: tüm zamanlar UTC, ID'ler UUID, para alanları `Decimal`. Migration'lar sürümlü. State güncellemeleri atomik + `state_version`.
- API hata formatı: `{error: {code, message}, request_id}` — stack trace/gizli veri dışarı çıkmaz. Yetkisiz erişim tutarlı 404.
- Güvenlik (SEC-01..05): SSRF koruması (yalnız http/https; loopback/private/link-local/metadata IP reddi, redirect'te ve DNS rebinding'e karşı tekrar doğrula), max 10 MB / 20 sn / 3 redirect, HTML sanitize, secret'lar yalnız env'de, kullanıcı başına 2 aktif run + 5 başlangıç/saat.
- Loglarda ham belge içeriği ve kişisel veri tutulmaz.

## Gereksinim ID'leri

SRS ID'leri (FR-, OR-, EV-, UI-, SEC-, NFR-, T-) commit mesajlarında, issue'larda ve test isimlerinde kullanılır.
Örnek test adı: `test_t06_ev04_fabricated_citation_rejected`. Yeni kod hangi ID'yi karşılıyorsa belirt.

## Komutlar

`uv` sistemde PATH'te değil: `python -m uv ...` ya da doğrudan `.venv/Scripts/python -m ...` kullan.

```bash
python -m uv sync                                  # bağımlılıklar (.venv)
docker compose up -d db                            # Postgres, host portu 5433 (5432 başka projede dolu)
.venv/Scripts/python -m ruff format . && .venv/Scripts/python -m ruff check .
.venv/Scripts/python -m mypy app worker
.venv/Scripts/python -m pytest -q                  # unit + integration; are_test DB'sini sıfırlar ve migrate eder
.venv/Scripts/python -m pytest -m live             # gerçek Claude çağrısı (ANTHROPIC_API_KEY gerekir)
.venv/Scripts/python -m alembic revision --autogenerate -m "..." --rev-id 000N   # şema değişikliği
docker compose up -d --build                       # db + migrate + api (:8000) + worker
.venv/Scripts/are run "konu"                       # CLI ile run başlat ve olayları izle
```

## Kod haritası (Sprint 3 sonrası)

- `app/graph/builder.py`: graph kurulumu + `_guarded` sarmalayıcı (lease/cancel/bütçe kontrolü → node → atomik commit) ve bütçe yönlendirmesi (limit + kanıt → rapor). Yeni node buraya eklenir.
- `app/graph/supervisor.py`: status → node yönlendirmesi; `budget_stop_reason(state, node=)` (tool limiti yalnız researcher'ı durdurur).
- `app/graph/deps.py`: `GraphDeps` (llm, store, research, evidence, claims, reports, analysis) + `AnalysisConfig`.
- `app/graph/store.py`: `RunStorePort` + `InMemoryRunStore`. `app/services/run_store.py`: Postgres karşılığı (lease owner ile korunan yazma).
- `app/graph/evidence_store.py` / `claim_store.py`: port + in-memory referans; `app/services/evidence_store.py` / `claim_store.py`: Postgres (lease fence + advisory lock). Görev sonuçları `task_results` tablosunda (task_key, round) bazında.
- `app/graph/research_node.py`: bounded concurrency, tur bazlı yeniden araştırma (`research_targets`). Tool limiti + kanıt → VERIFYING, süre limiti + kanıt → WRITING, kanıt yok → PARTIAL.
- `app/graph/verify_node.py` → `app/agents/claims.py` (claim çıkarma) + `verifier.py` (hüküm + pasaj bağı); ek tur kararını kod verir.
- `app/graph/write_node.py` → `app/agents/writer.py` (yalnız C# handle'ları; `check_writer_output` atıf kapısı) + `report_builder.py` (8 bölüm, [S#] numaralama, kaynakça DB'den, Markdown escape). LLM yoksa/kapı geçmezse deterministik rapor.
- `app/graph/llm_budget.py`: her LLM çağrısı öncesi token/maliyet rezervasyonu. `app/agents/untrusted.py`: nonce'lu UNTRUSTED çerçeve (SEC-02).
- `app/agents/structured.py`: şema/domain doğrulamalı LLM çağrısı + geri bildirimli sınırlı tekrar + bütçe. Yeni ajanlar bunu kullanır.
- `app/tools/`: search/fetch/extract portları, SSRF-güvenli fetch, ayrı süreçte extractor, fake'ler. Researcher LLM kullanmaz.
- `app/llm/`: `LLMAdapter`, `FakeProvider` (purpose bazlı `register_default`), `AnthropicProvider`.
- `app/api/`: runs, events (+ SSE `app/api/sse.py`, Last-Event-ID), evidence, claims, report (`?format=markdown`, hazır değilse 409).
- `worker/main.py`: claim döngüsü, lease yenileme, checkpoint'ten resume; `_graph_deps` Pg store'ları bağlar. `store_factory`/`claim_factory` testlerde değiştirilebilir.
- `app/cli.py`: `are run|status|cancel|watch|report|claims`.

## Çalışma şekli

- Kullanıcıyla Türkçe konuş; kod, identifier, commit mesajı İngilizce.
- CI dış API anahtarı olmadan geçmeli (FakeProvider). Gerçek model testleri ayrı işaretlenir (`@pytest.mark.live`).
- Kritik orchestration ve doğrulama modüllerinde coverage hedefi %80.
- Bir sprint bitince PLAN.md'deki kutucukları güncelle.
- Commit/push yalnızca kullanıcı isteyince.
- Sprint 1 tek agent ile yapılır. Sprint 2'den itibaren ana oturum orkestratördür: bağımsız işleri `.claude/agents/`
  altındaki subagent'lara verir (paralel olanlar `isolation: worktree` ile), sonuçları merge edip testleri kendisi çalıştırır.
  Ortak şemalar (`app/schemas/`) değişecekse önce ana oturumda değiştirilir.
