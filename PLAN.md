# Uygulama Planı — autonomous-research-engine

Kaynak: SRS v1.0 (2 Aralık 2026). Her sprint ≈ 1 haftalık iş; süre taahhüdü değil.
Sprint 1–4 = **P0 (MVP, zorunlu)**. Sprint 5 = P1. Sprint 6 = yayın.

**Başarı tanımı:** Kullanıcı araştırma başlatır, ilerlemeyi izler, gerektiğinde durdurur ve her önemli olgusal
iddiayı gerçek bir kaynak pasajına bağlayan rapor alır. Multi-agent'ın değeri aynı koşullardaki baseline
deneyleriyle gösterilir.

---

## Başlamadan önce karar verilecekler

| # | Karar | Önerim | Durum |
|---|---|---|---|
| D1 | P0 LLM sağlayıcısı | Claude (Anthropic) — adapter arkasında; FakeProvider zorunlu | ✅ |
| D2 | Search API | Tavily (ücretsiz plan, kart gerekmez) — adapter arkasında | ✅ |
| D3 | Type checker | mypy | ✅ |
| D4 | P0 UI | CLI (`are run "..."`) + P1'de React; tasarım `/design` ile | ✅ |
| D5 | Auth (P0) | Basit API key → `owner_id` eşlemesi; SSO kapsam dışı | ✅ |

## Çalışma modeli

- **Sprint 1:** Tek agent (ana oturum), sıralı. Ortak şemalar, DB ve iskelet burada sabitlenir.
- **Sprint 2+:** Ana oturum orkestratör olur; bağımsız işler `.claude/agents/` altındaki subagent'lara
  (`backend-dev`, `agent-dev`, `test-writer`, `security-reviewer`, `eval-engineer`) dağıtılır.
  Paralel işler `isolation: worktree` ile ayrı worktree'lerde yürür, merge ve doğrulama ana oturumda yapılır.
- Sprint sonu: PLAN.md güncellenir, kısa değerlendirme yapılır.

---

## Sprint 1 — Temel (dikey dilim iskeleti)

**Çıkış koşulu:** Bir soru başlatılır, durum takip edilir (fake provider ile).

- [x] Repo iskeleti: `pyproject.toml`, `uv.lock`, ruff/mypy config, `.env.example`, README taslağı (`LICENSE` lisans seçimi bekliyor)
- [x] `compose.yaml`: postgres + migrate + api + worker; Dockerfile
- [x] DB şeması + Alembic ilk migration: `runs, tasks, events, checkpoints, idempotency` (diğerleri Sprint 2–3)
- [x] Pydantic şemaları: `RunCreate`, `RunLimits`, `RunState`, `AgentResult`, `ResearchPlan`, hata formatı
- [x] `LLMAdapter` arayüzü + `FakeProvider` + `AnthropicProvider` (Claude structured outputs)
- [x] API: `POST /v1/runs` (202, Idempotency-Key, 422), `GET /v1/runs/{id}`, `POST /v1/runs/{id}/cancel`, `GET /v1/runs/{id}/events` (polling + Last-Event-ID), `/health/live`, `/health/ready` — FR-01, OR-05, NFR-05
- [x] Worker: DB job claim (`SKIP LOCKED` + lease), lease yenileme, crash sonrası yeniden alma, max claim → FAILED — NFR-02
- [x] LangGraph iskeleti: state makinesi + Planner (≤6 alt görev, done criteria) + Supervisor (deterministik geçiş + bütçe kontrolü) — FR-02, OR-04 (temel)
- [x] Her node sonrası checkpoint; events tablosuna sıralı olay — OR-02, FR-03
- [x] Structured JSON logging — NFR-03
- [x] CI: ruff, mypy, pytest (Postgres service), gitleaks, docker build — GitHub Actions'ta yeşil (repo SHA-1 olmalı: `actions/checkout` SHA-256 desteklemiyor)
- [x] Testler: T-01, T-03, T-10 (kısmi), T-12, UI-02 resume — 57 test, coverage %81
- [x] (Öne alındı) CLI: `are run / status / cancel / watch`

**Sprint 1 notları:** Researcher/Verifier/Writer stub → run'lar `PARTIAL` biter. Uçtan uca `docker compose up` +
CLI ile doğrulandı. DB host portu 5433 (5432 başka bir projede kullanımda).

## Sprint 2 — Research

**Çıkış koşulu:** Gerçek kaynak ve passage kayıtları oluşur.

- [x] `SearchAdapter` + Tavily + fake (Tavily istek/yanıt şekli live testle henüz doğrulanmadı — anahtar yok)
- [x] `safe_fetch`: SSRF koruması, redirect başına IP doğrulama, DNS rebinding (IP pinning + SNI), 10 MB / 20 sn / 3 redirect, içerik tipi allow-list — SEC-01, SEC-04
- [x] HTML/PDF metin çıkarma + passage bölme (passage ID, URL, locator, hash, alıntı); gizli elementler temizlenir — EV-02
- [x] `sources` / `evidence` tabloları (migration 0002); URL normalize + canonical/final URL + content hash dedup — EV-01
- [x] Kaynak kalitesi + tarih uygunluğu (kind, trust_reason, date_reason; eksik tarih "unknown") — EV-03
- [x] Researcher ajanı (search + fetch, LLM yok; BM25 ile pasaj seçimi; snippet-only / blocked kaynaklar işaretli)
- [x] Bounded concurrency (varsayılan 3, depends_on sırası), sonuçları task ID ile merge; task sonucu kalıcı → resume'da tekrar çalışmaz — OR-01, OR-02
- [x] Tool çağrısı bütçesi + araştırma sırasında iptal/süre kontrolü (her çağrı öncesi) — OR-04 (kısmi), FR-05
- [x] Retry politikası (timeout/429/5xx, max 2, jitter, Retry-After) — OR-03
- [x] `GET /v1/runs/{id}/evidence` (keyset sayfalı, sahiplik 404)
- [x] Testler: T-02, T-04, T-08 + evidence store sözleşme testleri + Postgres uçtan uca — 554 test, coverage %91
- [x] Güvenlik incelemesi (security-reviewer) + düzeltmeler: sıkıştırılmış gövde reddi, https→http redirect reddi,
  metin çıkarma ayrı süreçte + zaman/bellek sınırı + pypdf limitleri + doğrusal HTML yürüyüşü, canonical
  zehirlenmesine karşı aynı-site kuralı + içerik hash uyuşmazlığında pasaj eklenmez, PDF tek başına "birincil"
  değil, hata mesajlarında sunucu/sayfa metni yok, int64 cursor sınırı

**Sprint 2 notları:** Uçtan uca `docker compose up` + CLI ile doğrulandı (fake search/fetch: 3 görev, 13 tool çağrısı,
kanıtlar API'de). Researcher LLM kullanmaz (SRS araç izinleri). Pasaj seçimi ~1200 karakterlik pasaj düzeyinde.
Açık: robots.txt kontrolü yok; Tavily live test; Sprint 3 yeniden araştırma turu için görev anahtarı/sonuç geçersiz
kılma gerekir (şu an tamamlanmış görevler atlanır). Bilinen sınırlar: CSS ile gizlenmiş metin (opacity:0, sr-only,
ekran dışı) çıkarmada kalır → Sprint 3'te kanıt "temiz" varsayılmaz; Windows'ta extractor için bellek sınırı yok
(yalnız timeout); public suffix listesi yok (a.github.io ve b.github.io aynı site sayılır, içerik hash kontrolü
yanlış atfı yine engeller); iki fetch arasında içeriği değişen sayfanın ikinci kopyasının pasajları atılır.

## Sprint 3 — Verification & Writing

**Çıkış koşulu:** Kaynaklı rapor ve partial sonuç üretimi.

- [ ] Claim çıkarma; `claims` / `claim_evidence` tabloları
- [ ] Verifier: supported / contradicted / insufficient + pasaj referansı; kaynak ID varlık + pasaj içerik kontrolü — EV-04
- [ ] Çelişen kaynakları ayrı tutma (koşul/tarih ile) — EV-05
- [ ] `VERIFYING → RESEARCHING` döngüsü (max 2 ek tur)
- [ ] Writer: yalnız kayıtlı kanıt; 8 bölümlü rapor formatı; kaynakça DB'den otomatik — FR-04, UI-03
- [ ] Atıf doğrulama kapısı (geçmeyen rapor yayımlanmaz)
- [ ] Budget servisi: token/maliyet/süre/tool sayısı + rezervasyon; aşımda `PARTIAL` + neden — OR-04, FR-05
- [ ] İptal: yeni çağrı yok, kanıt korunur — UI-05
- [ ] `GET /v1/runs/{id}/report` (hazır değilse 409), `GET /v1/runs/{id}/events` (SSE + Last-Event-ID) — UI-02
- [ ] CLI: başlat, olay akışını izle, iptal, raporu indir — UI-01, UI-04
- [ ] Testler: T-05, T-06, T-07, T-11, T-12, T-13
- [ ] SEC-02 (Sprint 2 güvenlik incelemesinden): kanıt pasajları, başlıklar, snippet'ler ve hata/not metinleri
  LLM'e run başına rastgele nonce'lu sınırlayıcılar içinde verilir (içerideki benzer sınırlayıcılar escape edilir);
  sistem prompt'u bunların veri olduğunu söyler. Verifier/Writer yalnız yapılandırılmış çıktı üretir; her atıf aynı
  run'daki evidence id'sine kodla eşlenir. Markdown/HTML'de başlık ve URL'ler escape edilir. Snippet-only kanıt
  sağlayıcı metni sayılır, kesin iddiayı tek başına desteklemez.
- [ ] Yeniden araştırma turu: tamamlanmış görev sonuçlarını geçersiz kılma veya yeni görev anahtarı (şu an resume
  için tamamlanan görevler atlanıyor)

## Sprint 4 — Evaluation & sertleştirme

**Çıkış koşulu:** Eval çalışır; sonuçlar kayıtlı; CI yeşil.

- [ ] Dataset: 30 soru (10 karşılaştırma, 10 çok adımlı, 5 çelişkili, 5 yetersiz kanıt); gold alt sorular, snapshot kaynaklar, rubric. 10 dev / 20 held-out
- [ ] Baseline grupları: **A** tek LLM + sabit kaynak paketi, **B** tek tool-calling agent, **C** multi-agent + verification (B/C aynı bütçe/araç)
- [ ] Metrikler: citation validity, citation support, factual accuracy, unsupported claims, coverage, task success, cost/latency, tool success
- [ ] LLM-as-judge (körleştirilmiş, sabit rubric) + ≥10 soru insan kontrolü
- [ ] Her grup 3 kez; model ID, prompt sürümü, tarih, token, maliyet kaydı. Çıktı: JSONL, CSV, Markdown
- [ ] Ablation: verifier kapalı, tek tur, paralel vs seri
- [ ] Güvenlik: prompt injection testleri, tool allowlist, sahiplik kontrolü, rate limit — SEC-02, SEC-03, SEC-05
- [ ] Testler: T-09, T-10, T-14 (10 eşzamanlı istemci p95)
- [ ] CI: secret scanning, migration smoke test, coverage ≥%80 (kritik modüller)

## Sprint 5 — P1 özellikleri

**Çıkış koşulu:** Kullanılabilir demo; özellikler ayrı testli.

- [ ] **UI tasarımı `/design` ile** (araştırma formu, canlı ilerleme, rapor + kanıt paneli, plan onayı, bütçe görünümü)
- [ ] React + TypeScript UI, SSE ile canlı akış — UI-06, UI-07
- [ ] Plan onayı (`WAITING_APPROVAL`, `POST /approve`) — FR-06, OR-06
- [ ] PDF export, geçmiş ekranı, `DELETE /v1/runs/{id}`, saklama politikası — SEC-06
- [ ] Critic ajanı; belge yükleme + Document Agent + RAG (Qdrant, hybrid, rerank) — EV-06

## Sprint 6 — Yayın

**Çıkış koşulu:** Temiz kurulumla demo tekrar üretilebilir.

- [ ] Tracing (Langfuse veya OpenTelemetry)
- [ ] README: problem, mimari diyagram, kurulum, örnek komutlar, API, demo, sınırlamalar
- [ ] ADR'ler: multi-agent vs single agent; PostgreSQL job state vs ayrı queue
- [ ] Threat model dokümanı
- [ ] Benchmark sonuç tablosu (gerçek ölçümler)
- [ ] Demo videosu + örnek kaynakçalı rapor; bilinen hatalar

---

## Definition of Done (teslim kontrol listesi)

- [ ] Docker Compose ile temiz ortamda API + worker + DB; `.env.example` ve fake provider modu
- [ ] Tüm P0 ID'leri uygulanmış ve testlerle eşleştirilmiş; açık P1/P2 işleri issue olarak kayıtlı
- [ ] Eval dataset, baseline konfigürasyonları, ham sonuçlar ve karşılaştırma tablosu repoda
- [ ] Gizli anahtar, gerçek müşteri verisi veya izin dışı kaynak içeriği yok
- [ ] En az iki ADR
- [ ] Demo videosu ve örnek rapor; bilinen hatalar açıkça belirtilmiş

## Demo senaryosu

1. Teknik karşılaştırma sorusu gir (örn. ESP32-S3 vs STM32H7 Edge AI) 2. Plan + paralel alt görevler
3. Kaynak pasajını aç 4. Çelişkili iddia + yeniden araştırma kararı 5. Nihai rapor, token/maliyet/süre
6. Aynı soru tek ajanla — kıyas 7. Hata veya iptal senaryosu
