"""Build the Researcher's tools from settings. `search_provider == "fake"` is the offline mode:
fake search *and* fake fetch, so a demo or CI run never touches the network."""

from app.config import Settings
from app.tools.extract import make_extractor
from app.tools.extract_isolated import IsolatedExtractor
from app.tools.fake import FakeFetcher, FakeSearch
from app.tools.fetch import SafeFetcher
from app.tools.ports import Extractor, Fetcher, SearchAdapter
from app.tools.retry import RetryPolicy


def build_search(settings: Settings) -> SearchAdapter:
    if settings.search_provider == "fake":
        return FakeSearch()
    if settings.search_provider == "tavily":
        from app.tools.tavily import TavilySearch

        key = settings.tavily_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("SEARCH_PROVIDER=tavily requires TAVILY_API_KEY to be set")
        return TavilySearch(key, policy=RetryPolicy.from_settings(settings))
    raise ValueError(f"unknown search provider {settings.search_provider!r}")


def build_fetcher(settings: Settings) -> Fetcher:
    if settings.search_provider == "fake":
        return FakeFetcher()
    return SafeFetcher.from_settings(settings)


def build_extractor(settings: Settings) -> Extractor:
    """Isolated (child process, hard timeout, memory limit) unless `EXTRACT_ISOLATION=false`.
    Worker processes start lazily on the first extraction."""
    if settings.extract_isolation:
        return IsolatedExtractor.from_settings(settings)
    return make_extractor(settings)
