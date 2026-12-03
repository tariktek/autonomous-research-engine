"""Report builder (FR-04, UI-03, SEC-02): claims + evidence + sources (+ optional Writer draft)
→ `ReportDoc` and its Markdown rendering. Pure functions, no LLM, no I/O.

Rules enforced here, whatever the Writer model produced:
- Source labels [S1], [S2], ... are assigned by code in order of first appearance across
  findings → conflicts → unresolved claims (→ summary-only citations). A claim's sources come
  from its evidence links → evidence rows → source rows of this run; nothing else is citable.
- The bibliography lists exactly the labelled sources, built from `SourceRecord`s (DB rows).
- Claim text and titles are web/LLM-derived: in the plain-text (JSON) rendering handle-like
  brackets such as "[S9]" are neutralised, and in Markdown every such text is escaped. Links are
  built only here, only for http(s) URLs, with the destination percent-encoded.
- A SUPPORTED claim whose supporting links do not resolve to stored evidence is reported as
  UNVERIFIED, and one supported only by snippet-only evidence as INSUFFICIENT (SEC-02: snippet
  text is search-provider text and never supports a firm claim on its own).
"""

# Turkish report text contains the dotless i on purpose.
# ruff: noqa: RUF001

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import quote, urlsplit
from uuid import UUID

from app.schemas.claims import ClaimRecord, EvidenceRelation, Verdict
from app.schemas.evidence import (
    EvidenceRecord,
    ExtractionMethod,
    SourceKind,
    SourceRecord,
    SourceStatus,
)
from app.schemas.report import (
    Citation,
    ReportClaimRef,
    ReportDoc,
    ReportFinding,
    ReportStats,
    WriterFinding,
    WriterOutput,
)
from app.schemas.state import RunState
from app.textsafe import strip_unsafe

Mode = Literal["llm", "deterministic"]
Lang = Literal["tr", "en"]

# ------------------------------------------------------------------ claim handles in text

# "[C1]", "[C1, C3]" or "[C1; C3]" (the only citation syntax the Writer may use).
CITE_GROUP = re.compile(r"\[\s*(C\d{1,3}(?:\s*[,;]\s*C\d{1,3})*)\s*\]")
_HANDLE = re.compile(r"C\d{1,3}")
# Anything else that looks like a bracketed label: [S1], [E3], [c2], [Source 1], [C-1] ...
HANDLE_LIKE = re.compile(r"\[\s*[A-Za-z]+\s*[-#:]?\s*\d")
_HANDLE_LIKE_GROUP = re.compile(r"\[(\s*[A-Za-z]+\s*[-#:]?\s*\d[^\[\]]*)\]")
_WS = re.compile(r"\s+")

UNRESOLVED_VERDICTS = frozenset({Verdict.INSUFFICIENT, Verdict.UNVERIFIED})


def claim_handles(claims: Sequence[ClaimRecord]) -> dict[str, ClaimRecord]:
    """C1..Cn in list order. The Writer prompt and the builder must use the same list."""
    return {f"C{i}": c for i, c in enumerate(claims, 1)}


def normalize_handle(raw: str) -> str:
    """Accept "C1", " C1 " and "[C1]" in a Writer `claims` list; anything else stays as is
    (and fails the gate)."""
    return raw.strip().strip("[]").strip()


def inline_handles(text: str) -> list[str]:
    """Claim handles cited in `text`, in order of appearance (duplicates kept)."""
    return [h for m in CITE_GROUP.finditer(text) for h in _HANDLE.findall(m.group(1))]


def neutralize(text: str) -> str:
    """Plain-text hygiene for web/LLM-derived text: collapse whitespace and turn handle-like
    brackets ("[S9]", "[C2]") into parentheses so they can never pose as our citations."""
    return _HANDLE_LIKE_GROUP.sub(r"(\1)", _WS.sub(" ", strip_unsafe(text))).strip()


# ------------------------------------------------------------------ claim resolution


@dataclass(frozen=True)
class LinkView:
    evidence_id: UUID
    source_id: UUID
    relation: EvidenceRelation
    condition: str


@dataclass(frozen=True)
class ClaimView:
    """A claim as the report sees it: its handle, the verdict after code checks and the links
    that resolve to evidence + source rows of this run (only those relevant to the verdict)."""

    handle: str
    claim: ClaimRecord
    verdict: Verdict
    reason: str | None
    links: tuple[LinkView, ...]


_RELEVANT: dict[Verdict, frozenset[EvidenceRelation]] = {
    Verdict.SUPPORTED: frozenset({EvidenceRelation.SUPPORTS}),
    Verdict.CONTRADICTED: frozenset({EvidenceRelation.SUPPORTS, EvidenceRelation.CONTRADICTS}),
}


def _is_snippet(ev: EvidenceRecord, src: SourceRecord) -> bool:
    return ev.extraction_method == ExtractionMethod.SNIPPET or src.status != SourceStatus.FETCHED


def resolve_claims(
    claims: Sequence[ClaimRecord],
    evidence: Mapping[UUID, EvidenceRecord],
    sources: Mapping[UUID, SourceRecord],
) -> list[ClaimView]:
    views: list[ClaimView] = []
    for handle, claim in claim_handles(claims).items():
        relevant = _RELEVANT.get(claim.verdict)
        links: list[LinkView] = []
        snippet_only = True
        for link in claim.links:
            if relevant is not None and link.relation not in relevant:
                continue
            ev = evidence.get(link.evidence_id)
            src = sources.get(ev.source_id) if ev is not None else None
            if ev is None or src is None:
                continue
            links.append(LinkView(ev.id, src.id, link.relation, link.condition))
            if link.relation == EvidenceRelation.SUPPORTS and not _is_snippet(ev, src):
                snippet_only = False
        verdict, reason = claim.verdict, claim.reason_code
        if verdict in _RELEVANT and not links:
            verdict, reason = Verdict.UNVERIFIED, "citation_unresolved"
        elif verdict == Verdict.SUPPORTED and snippet_only:
            verdict, reason = Verdict.INSUFFICIENT, "snippet_only"
        views.append(ClaimView(handle, claim, verdict, reason, tuple(links)))
    return views


# ------------------------------------------------------------------ markdown escaping

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#!|~])")
_LINE_START = re.compile(r"^(\d+)([.)])|^([-+=])")
_URL_SAFE = ":/?#@!$&*+,;=%-._~"
_WWW = re.compile(r"(?i)\b(www)\.")
_BS = "\\"


def md_escape(text: str) -> str:
    """Escape untrusted inline text for Markdown: no raw HTML, no link/emphasis/heading syntax,
    no autolinks, no line breaks (so nothing can start a new block)."""
    text = _WS.sub(" ", strip_unsafe(text))
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _MD_SPECIAL.sub(lambda m: _BS + m.group(1), text)
    text = text.replace("://", ":" + _BS + "/" + _BS + "/")  # defuse GFM autolinks
    return _WWW.sub(lambda m: m.group(1) + _BS + ".", text)


def _escape_line_start(md: str) -> str:
    def repl(m: re.Match[str]) -> str:
        if m.group(3):
            return _BS + m.group(3)
        return m.group(1) + _BS + m.group(2)

    return _LINE_START.sub(repl, md, count=1)


def safe_http_url(url: str) -> str | None:
    """Percent-encoded http(s) URL usable as a Markdown link destination, or None."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    return quote(url.strip(), safe=_URL_SAFE)


def md_link(text: str, url: str) -> str:
    """`[text](url)` for http(s) URLs only; other schemes are never linked or shown."""
    safe = safe_http_url(url)
    if safe is None:
        return f"{md_escape(text)} (URL not shown)"
    return f"[{md_escape(text)}]({safe})"


# ------------------------------------------------------------------ texts per language

_T: dict[str, dict[Lang, str]] = {
    "title": {"en": "Research report", "tr": "Araştırma raporu"},
    "h_summary": {"en": "Executive summary", "tr": "Yönetici özeti"},
    "h_scope": {"en": "Research question and scope", "tr": "Araştırma sorusu ve kapsam"},
    "h_method": {"en": "Method and source selection", "tr": "Yöntem ve kaynak seçimi"},
    "h_findings": {"en": "Findings", "tr": "Bulgular"},
    "h_conflicts": {"en": "Conflicts and open questions", "tr": "Çelişkiler ve açık sorular"},
    "h_limitations": {"en": "Limitations", "tr": "Sınırlamalar"},
    "h_bibliography": {"en": "Bibliography", "tr": "Kaynakça"},
    "h_stats": {"en": "Cost and run statistics", "tr": "Maliyet ve çalışma istatistikleri"},
    "partial": {"en": "Partial report", "tr": "Kısmi rapor"},
    "generated": {"en": "Generated", "tr": "Oluşturulma"},
    "mode": {"en": "mode", "tr": "mod"},
    "topic": {"en": "Topic", "tr": "Konu"},
    "scope": {"en": "Scope", "tr": "Kapsam"},
    "scope_none": {"en": "not specified", "tr": "belirtilmedi"},
    "scope_notes": {"en": "Plan notes", "tr": "Plan notları"},
    "subquestions": {"en": "Sub-questions", "tr": "Alt sorular"},
    "none": {"en": "None.", "tr": "Yok."},
    "no_findings": {"en": "No supported findings.", "tr": "Desteklenen bulgu yok."},
    "conflicts": {"en": "Conflicts", "tr": "Çelişkiler"},
    "open_questions": {"en": "Open questions", "tr": "Açık sorular"},
    "unresolved": {"en": "Unverified claims", "tr": "Doğrulanamayan iddialar"},
    "conditions": {"en": "conditions", "tr": "koşullar"},
    "supported_by": {"en": "supported by", "tr": "destekleyen"},
    "contradicted_by": {"en": "contradicted by", "tr": "çelişen"},
    "context": {"en": "context", "tr": "bağlam"},
    "published": {"en": "published", "tr": "yayın"},
    "date_unknown": {"en": "date unknown", "tr": "tarih bilinmiyor"},
    "retrieved": {"en": "retrieved", "tr": "erişim"},
    "evidence_used": {"en": "evidence passages used", "tr": "kullanılan kanıt pasajı"},
    "no_title": {"en": "untitled source", "tr": "başlıksız kaynak"},
}


def _t(key: str, lang: Lang) -> str:
    return _T[key][lang]


def _deterministic_summary(lang: Lang, counts: Mapping[str, int], partial: str | None) -> str:
    if lang == "tr":
        text = (
            "Bu rapor yazar modeli kullanılmadan, kayıtlı kanıtlardan otomatik oluşturuldu. "
            f"Araştırma {counts['sources']} kaynak ve {counts['evidence']} kanıt pasajı topladı; "
            f"doğrulama {counts['SUPPORTED']} desteklenen, {counts['CONTRADICTED']} çelişkili "
            f"ve {counts['unresolved']} doğrulanamayan iddia üretti."
        )
        if partial:
            text += f" Rapor kısmidir: {partial}."
        return text
    text = (
        "This report was generated from the stored evidence without the writer model. "
        f"Research collected {counts['sources']} sources and {counts['evidence']} evidence "
        f"passages; verification produced {counts['SUPPORTED']} supported, "
        f"{counts['CONTRADICTED']} contradicted and {counts['unresolved']} unverified claims."
    )
    if partial:
        text += f" The report is partial: {partial}."
    return text


# ------------------------------------------------------------------ rendering helpers


@dataclass
class _Labels:
    """Assigns S labels to sources in order of first use and records evidence per source."""

    by_source: dict[UUID, str] = field(default_factory=dict)
    used_evidence: dict[UUID, list[UUID]] = field(default_factory=dict)

    def label(self, source_id: UUID) -> str:
        if source_id not in self.by_source:
            self.by_source[source_id] = f"S{len(self.by_source) + 1}"
            self.used_evidence[source_id] = []
        return self.by_source[source_id]

    def for_links(self, links: Iterable[LinkView]) -> list[str]:
        out: list[str] = []
        for link in links:
            lab = self.label(link.source_id)
            if link.evidence_id not in self.used_evidence[link.source_id]:
                self.used_evidence[link.source_id].append(link.evidence_id)
            if lab not in out:
                out.append(lab)
        return out


@dataclass
class _Rendered:
    """One piece of report text in both renderings, built segment by segment."""

    plain: list[str] = field(default_factory=list)
    md: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def text(self, s: str) -> None:
        if s:
            self.plain.append(s)
            self.md.append(md_escape(s))

    def cite(self, labels: Sequence[str]) -> None:
        if not labels:
            return
        token = "".join(f"[{lab}]" for lab in labels)
        self.plain.append(token)
        self.md.append(token)
        for lab in labels:
            if lab not in self.labels:
                self.labels.append(lab)

    @property
    def plain_text(self) -> str:
        return _WS.sub(" ", "".join(self.plain)).strip()

    @property
    def md_text(self) -> str:
        return _escape_line_start(_WS.sub(" ", "".join(self.md)).strip())


def _render_llm_text(
    text: str, views: Mapping[str, ClaimView], labels: _Labels
) -> tuple[_Rendered, list[str]]:
    """Replace [C#] groups with the claims' [S#] labels; returns (rendering, handles used)."""
    out = _Rendered()
    used: list[str] = []
    pos = 0
    for m in CITE_GROUP.finditer(text):
        out.text(neutralize_inline(text[pos : m.start()]))
        group: list[str] = []
        for h in _HANDLE.findall(m.group(1)):
            view = views.get(h)
            if view is None:
                continue
            if h not in used:
                used.append(h)
            for lab in labels.for_links(view.links):
                if lab not in group:
                    group.append(lab)
        out.cite(group)
        pos = m.end()
    out.text(neutralize_inline(text[pos:]))
    return out, used


def neutralize_inline(text: str) -> str:
    """Like `neutralize` but keeps the surrounding spaces of a text segment."""
    return _HANDLE_LIKE_GROUP.sub(r"(\1)", _WS.sub(" ", text))


def _llm_finding(
    wf: WriterFinding, views: Mapping[str, ClaimView], labels: _Labels
) -> tuple[ReportFinding, str]:
    rendered, used = _render_llm_text(wf.statement, views, labels)
    extra: list[str] = []
    for raw in wf.claims:
        h = normalize_handle(raw)
        if h in views and h not in used:
            used.append(h)
            for lab in labels.for_links(views[h].links):
                if lab not in rendered.labels and lab not in extra:
                    extra.append(lab)
    if extra:
        rendered.text(" ")
        rendered.cite(extra)
    finding = ReportFinding(
        text=rendered.plain_text,
        claim_ids=[views[h].claim.id for h in used],
        citations=rendered.labels,
    )
    return finding, rendered.md_text


def _deterministic_finding(
    view: ClaimView, labels: _Labels, lang: Lang
) -> tuple[ReportFinding, str]:
    out = _Rendered()
    out.text(neutralize(view.claim.text))
    if view.claim.conditions.strip():
        out.text(f" ({_t('conditions', lang)}: {neutralize(view.claim.conditions)})")
    out.text(" ")
    out.cite(labels.for_links(view.links))
    finding = ReportFinding(text=out.plain_text, claim_ids=[view.claim.id], citations=out.labels)
    return finding, out.md_text


def _deterministic_conflict(
    view: ClaimView, labels: _Labels, lang: Lang
) -> tuple[ReportFinding, str]:
    out = _Rendered()
    out.text(neutralize(view.claim.text))
    if view.claim.conditions.strip():
        out.text(f" ({_t('conditions', lang)}: {neutralize(view.claim.conditions)})")
    words = {
        EvidenceRelation.SUPPORTS: _t("supported_by", lang),
        EvidenceRelation.CONTRADICTS: _t("contradicted_by", lang),
        EvidenceRelation.CONTEXT: _t("context", lang),
    }
    for i, link in enumerate(view.links):
        out.text("; " if i else " — ")
        out.text(f"{words[link.relation]} ")
        out.cite(labels.for_links([link]))
        if link.condition.strip():
            out.text(f" ({neutralize(link.condition)})")
    finding = ReportFinding(text=out.plain_text, claim_ids=[view.claim.id], citations=out.labels)
    return finding, out.md_text


# ------------------------------------------------------------------ the builder


def _lang(state: RunState) -> Lang:
    return "tr" if state.language == "tr" else "en"


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def build_report(
    state: RunState,
    claims: Sequence[ClaimRecord],
    evidence: Sequence[EvidenceRecord],
    sources: Sequence[SourceRecord],
    writer: WriterOutput | None,
    *,
    mode: Mode,
    partial_reason: str | None,
    model: str | None,
    provider: str | None,
    now: datetime,
) -> tuple[ReportDoc, str]:
    """Build the structured report and its Markdown. `writer` is used only in "llm" mode and
    must already have passed the citation gate (app/agents/writer.py)."""
    lang = _lang(state)
    ev_map = {e.id: e for e in evidence if e.run_id == state.run_id}
    src_map = {s.id: s for s in sources if s.run_id == state.run_id}
    views = resolve_claims(claims, ev_map, src_map)
    by_handle = {v.handle: v for v in views}
    labels = _Labels()
    if mode == "llm" and writer is None:
        mode = "deterministic"

    findings: list[tuple[ReportFinding, str]] = []
    conflicts: list[tuple[ReportFinding, str]] = []
    if mode == "llm" and writer is not None:
        findings = [_llm_finding(f, by_handle, labels) for f in writer.findings]
        conflicts = [_llm_finding(f, by_handle, labels) for f in writer.conflicts]
    else:
        for v in views:
            if v.verdict == Verdict.SUPPORTED:
                findings.append(_deterministic_finding(v, labels, lang))
        for v in views:
            if v.verdict == Verdict.CONTRADICTED:
                conflicts.append(_deterministic_conflict(v, labels, lang))

    unresolved: list[tuple[ReportClaimRef, ClaimView]] = []
    for v in views:
        if v.verdict in UNRESOLVED_VERDICTS:
            ref = ReportClaimRef(
                claim_id=v.claim.id,
                text=neutralize(v.claim.text),
                verdict=v.verdict,
                conditions=neutralize(v.claim.conditions),
                citations=labels.for_links(v.links),
            )
            unresolved.append((ref, v))

    counts = Counter(v.verdict.value for v in views)
    verdict_counts = {vd.value: counts.get(vd.value, 0) for vd in Verdict}
    if mode == "llm" and writer is not None:
        summary_r, _ = _render_llm_text(writer.executive_summary, by_handle, labels)
        summary_plain, summary_md = summary_r.plain_text, summary_r.md_text
        open_questions = [neutralize(q) for q in writer.open_questions if q.strip()]
        writer_limits = [neutralize(x) for x in writer.limitations if x.strip()]
    else:
        summary_plain = _deterministic_summary(
            lang,
            {
                "sources": len(state.source_ids),
                "evidence": len(state.evidence_ids),
                "SUPPORTED": verdict_counts["SUPPORTED"],
                "CONTRADICTED": verdict_counts["CONTRADICTED"],
                "unresolved": verdict_counts["INSUFFICIENT"] + verdict_counts["UNVERIFIED"],
            },
            partial_reason,
        )
        summary_md = _escape_line_start(md_escape(summary_plain))
        open_questions, writer_limits = [], []

    bibliography = _bibliography(labels, src_map)
    run_sources = [src_map[i] for i in state.source_ids if i in src_map]
    method = _method(state, run_sources, verdict_counts, mode, model, lang)
    limitations = _limitations(lang, partial_reason, bibliography, state, mode) + writer_limits
    stats = ReportStats(
        usage=state.usage,
        cost_usd=state.usage.cost_usd,
        duration_seconds=(
            max(0.0, round((now - state.started_at).total_seconds(), 3))
            if state.started_at
            else None
        ),
        research_rounds=state.round + 1 if state.plan is not None else 0,
        tasks=len(state.plan.subtasks) if state.plan is not None else 0,
        sources=len(state.source_ids),
        evidence=len(state.evidence_ids),
        claims_by_verdict=verdict_counts,
        model=model,
        provider=provider,
    )
    finding_docs = [f for f, _ in findings]
    doc = ReportDoc(
        run_id=state.run_id,
        language=lang,
        topic=state.topic,
        scope=state.scope,
        mode=mode,
        complete=(mode == "llm" and partial_reason is None and bool(finding_docs)),
        partial_reason=partial_reason,
        executive_summary=summary_plain,
        question_and_scope=[t.question for t in state.plan.subtasks] if state.plan else [],
        method=method,
        findings=finding_docs,
        conflicts=[c for c, _ in conflicts],
        unresolved=[r for r, _ in unresolved],
        open_questions=open_questions,
        limitations=limitations,
        bibliography=bibliography,
        stats=stats,
        generated_at=now,
    )
    markdown = _markdown(
        doc,
        state,
        lang,
        summary_md=summary_md,
        findings_md=[m for _, m in findings],
        conflicts_md=[m for _, m in conflicts],
        unresolved=unresolved,
    )
    return doc, markdown


def _bibliography(labels: _Labels, sources: Mapping[UUID, SourceRecord]) -> list[Citation]:
    out: list[Citation] = []
    for source_id, label in labels.by_source.items():
        src = sources[source_id]
        out.append(
            Citation(
                label=label,
                source_id=src.id,
                url=src.final_url or src.url,
                title=src.title,
                kind=src.kind,
                status=src.status,
                published_at=src.published_at,
                date_reason=src.date_reason,
                retrieved_at=src.retrieved_at,
                evidence_ids=labels.used_evidence[source_id],
            )
        )
    return out


def _method(
    state: RunState,
    sources: Sequence[SourceRecord],
    verdicts: Mapping[str, int],
    mode: Mode,
    model: str | None,
    lang: Lang,
) -> list[str]:
    providers = sorted({s.provider for s in sources}) or ["-"]
    kinds = Counter(s.kind for s in sources)
    statuses = Counter(s.status for s in sources)
    kind_txt = ", ".join(f"{k.value} {kinds.get(k, 0)}" for k in SourceKind)
    status_txt = ", ".join(f"{s.value} {statuses.get(s, 0)}" for s in SourceStatus)
    verdict_txt = ", ".join(f"{k} {n}" for k, n in verdicts.items())
    rounds = state.round + 1 if state.plan is not None else 0
    max_rounds = state.limits.max_research_rounds
    writer = (model or "-") if mode == "llm" else "deterministic"
    prefs = ", ".join(state.source_preferences) or "-"
    if lang == "tr":
        return [
            f"Arama sağlayıcısı: {', '.join(providers)}",
            f"Araştırma turu: {rounds} (ek tur: {state.round} / en çok {max_rounds})",
            f"Kaynaklar: {len(state.source_ids)} ({kind_txt}; {status_txt})",
            f"Kaynak tercihleri: {prefs}",
            f"Kanıt pasajı: {len(state.evidence_ids)}",
            f"İddia doğrulama: {verdict_txt}",
            f"Rapor yazımı: {writer}",
        ]
    return [
        f"Search provider: {', '.join(providers)}",
        f"Research rounds: {rounds} (follow-up rounds: {state.round} of max {max_rounds})",
        f"Sources: {len(state.source_ids)} ({kind_txt}; {status_txt})",
        f"Source preferences: {prefs}",
        f"Evidence passages: {len(state.evidence_ids)}",
        f"Claim verification: {verdict_txt}",
        f"Report writer: {writer}",
    ]


def _limitations(
    lang: Lang,
    partial_reason: str | None,
    bibliography: Sequence[Citation],
    state: RunState,
    mode: Mode,
) -> list[str]:
    snippet = sum(1 for c in bibliography if c.status == SourceStatus.SNIPPET_ONLY)
    undated = sum(1 for c in bibliography if c.published_at is None)
    total = len(bibliography)
    rounds = state.round + 1 if state.plan is not None else 0
    out: list[str] = []
    if lang == "tr":
        if partial_reason:
            out.append(f"Kısmi rapor: {partial_reason}")
        out.append(
            f"Kaynakçadaki {total} kaynağın {snippet} tanesi yalnızca arama özeti (snippet); "
            f"{undated} tanesinin yayın tarihi bilinmiyor."
        )
        out.append(f"Kullanılan araştırma turu: {rounds} (ek tur: {state.round}).")
        if mode == "deterministic":
            out.append("Deterministik rapor (yazar modeli kullanılmadı).")
        return out
    if partial_reason:
        out.append(f"Partial report: {partial_reason}")
    out.append(
        f"{snippet} of {total} cited sources are snippet-only (search provider text); "
        f"{undated} have an unknown publication date."
    )
    out.append(f"Research rounds used: {rounds} (follow-up rounds: {state.round}).")
    if mode == "deterministic":
        out.append("Deterministic report (no writer model).")
    return out


def _bullets(items: Sequence[str], empty: str) -> list[str]:
    if not items:
        return [f"_{md_escape(empty)}_"]
    return [f"- {item}" for item in items]


def _markdown(
    doc: ReportDoc,
    state: RunState,
    lang: Lang,
    *,
    summary_md: str,
    findings_md: Sequence[str],
    conflicts_md: Sequence[str],
    unresolved: Sequence[tuple[ReportClaimRef, ClaimView]],
) -> str:
    esc = md_escape
    lines: list[str] = [f"# {esc(_t('title', lang))}: {esc(doc.topic)}", ""]
    if doc.partial_reason:
        lines += [f"**{esc(_t('partial', lang))}:** {esc(doc.partial_reason)}", ""]
    lines += [
        f"_{_t('generated', lang)}: {_fmt_dt(doc.generated_at)} · {_t('mode', lang)}: {doc.mode}_",
        "",
    ]

    lines += [f"## {_t('h_summary', lang)}", "", summary_md or esc(_t("none", lang)), ""]

    lines += [f"## {_t('h_scope', lang)}", ""]
    lines.append(f"- **{_t('topic', lang)}:** {esc(doc.topic)}")
    lines.append(f"- **{_t('scope', lang)}:** {esc(doc.scope or _t('scope_none', lang))}")
    if state.plan is not None and state.plan.scope_notes.strip():
        lines.append(f"- **{_t('scope_notes', lang)}:** {esc(state.plan.scope_notes)}")
    lines += ["", f"**{_t('subquestions', lang)}:**", ""]
    lines += _bullets([esc(q) for q in doc.question_and_scope], _t("none", lang))
    lines.append("")

    lines += [f"## {_t('h_method', lang)}", ""]
    lines += _bullets([esc(m) for m in doc.method], _t("none", lang))
    lines.append("")

    lines += [f"## {_t('h_findings', lang)}", ""]
    lines += _bullets(list(findings_md), _t("no_findings", lang))
    lines.append("")

    lines += [f"## {_t('h_conflicts', lang)}", ""]
    lines += [f"### {_t('conflicts', lang)}", ""]
    lines += _bullets(list(conflicts_md), _t("none", lang))
    lines += ["", f"### {_t('open_questions', lang)}", ""]
    lines += _bullets([esc(q) for q in doc.open_questions], _t("none", lang))
    lines += ["", f"### {_t('unresolved', lang)}", ""]
    unresolved_md: list[str] = []
    for ref, view in unresolved:
        tag = ref.verdict.value + (f": {view.reason}" if view.reason else "")
        text = f"_({esc(tag)})_ {esc(ref.text)}"
        if ref.conditions:
            text += f" ({esc(_t('conditions', lang))}: {esc(ref.conditions)})"
        if ref.citations:
            text += " " + "".join(f"[{lab}]" for lab in ref.citations)
        unresolved_md.append(text)
    lines += _bullets(unresolved_md, _t("none", lang))
    lines.append("")

    lines += [f"## {_t('h_limitations', lang)}", ""]
    lines += _bullets([esc(x) for x in doc.limitations], _t("none", lang))
    lines.append("")

    lines += [f"## {_t('h_bibliography', lang)}", ""]
    lines += _bullets([_bib_entry(c, lang) for c in doc.bibliography], _t("none", lang))
    lines.append("")

    lines += [f"## {_t('h_stats', lang)}", ""]
    lines += _bullets([esc(x) for x in _stats_lines(doc, lang)], _t("none", lang))
    lines.append("")
    return "\n".join(lines)


def _bib_entry(c: Citation, lang: Lang) -> str:
    title = c.title.strip() if c.title and c.title.strip() else _t("no_title", lang)
    if c.published_at is not None:
        date = f"{_t('published', lang)} {c.published_at.date().isoformat()}"
    else:
        date = _t("date_unknown", lang)
    meta = (
        f"{c.kind.value} · {c.status.value} · {date} ({c.date_reason}) · "
        f"{_t('retrieved', lang)} {_fmt_dt(c.retrieved_at)} · "
        f"{_t('evidence_used', lang)}: {len(c.evidence_ids)}"
    )
    return f"**[{c.label}]** {md_link(title, c.url)} — {md_escape(meta)}"


def _stats_lines(doc: ReportDoc, lang: Lang) -> list[str]:
    s = doc.stats
    u = s.usage
    duration = f"{s.duration_seconds:.1f} s" if s.duration_seconds is not None else "-"
    verdicts = ", ".join(f"{k} {n}" for k, n in s.claims_by_verdict.items())
    model = f"{s.provider or '-'} / {s.model or '-'}"
    if lang == "tr":
        return [
            f"Maliyet: {s.cost_usd:.4f} USD",
            f"Token: {u.input_tokens} girdi, {u.output_tokens} çıktı ({u.total_tokens} toplam)",
            f"LLM çağrısı: {u.llm_calls}; araç çağrısı: {u.tool_calls}",
            f"Süre: {duration}",
            f"Araştırma turu: {s.research_rounds}; alt görev: {s.tasks}",
            f"Kaynak: {s.sources}; kanıt pasajı: {s.evidence}",
            f"İddialar: {verdicts}",
            f"Model: {model}",
        ]
    return [
        f"Cost: {s.cost_usd:.4f} USD",
        f"Tokens: {u.input_tokens} input, {u.output_tokens} output ({u.total_tokens} total)",
        f"LLM calls: {u.llm_calls}; tool calls: {u.tool_calls}",
        f"Duration: {duration}",
        f"Research rounds: {s.research_rounds}; sub-tasks: {s.tasks}",
        f"Sources: {s.sources}; evidence passages: {s.evidence}",
        f"Claims: {verdicts}",
        f"Model: {model}",
    ]
