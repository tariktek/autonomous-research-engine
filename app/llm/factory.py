from app.config import Settings
from app.llm.base import LLMAdapter


def build_llm(settings: Settings) -> LLMAdapter:
    if settings.llm_provider == "fake":
        from app.llm.fake import FakeProvider

        return FakeProvider()
    from app.llm.anthropic_provider import AnthropicProvider

    return AnthropicProvider(
        model=settings.llm_model,
        effort=settings.llm_effort,
        max_output_tokens=settings.llm_max_output_tokens,
    )
