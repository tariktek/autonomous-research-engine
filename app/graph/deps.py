"""Dependencies handed to graph nodes. Kept apart from builder.py so node modules can import
the type without an import cycle."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.graph.claim_store import ClaimStorePort, ReportStorePort
from app.graph.evidence_store import EvidenceStorePort
from app.graph.store import RunStorePort
from app.llm.base import LLMAdapter

if TYPE_CHECKING:
    from app.agents.researcher import ResearchDeps
    from app.config import Settings


@dataclass(frozen=True)
class AnalysisConfig:
    """Knobs for the verifier and writer (see Settings for defaults)."""

    claims_max_output_tokens: int = 1500
    verifier_max_output_tokens: int = 1500
    writer_max_output_tokens: int = 3000
    passages_per_task: int = 8
    max_claims_per_task: int = 6

    @classmethod
    def from_settings(cls, settings: "Settings") -> "AnalysisConfig":
        return cls(
            claims_max_output_tokens=settings.claims_max_output_tokens,
            verifier_max_output_tokens=settings.verifier_max_output_tokens,
            writer_max_output_tokens=settings.writer_max_output_tokens,
            passages_per_task=settings.analysis_passages_per_task,
            max_claims_per_task=settings.analysis_max_claims_per_task,
        )


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMAdapter
    store: RunStorePort
    validation_retries: int = 2
    # None keeps the Sprint 1 researcher stub (no search/fetch wired yet).
    research: "ResearchDeps | None" = None
    # Verifier / writer stores. When `evidence` or `claims` is None the Sprint 1 stubs run.
    evidence: EvidenceStorePort | None = None
    claims: ClaimStorePort | None = None
    reports: ReportStorePort | None = None
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
