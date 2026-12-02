from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api import errors, health, runs
from app.config import Settings, get_settings
from app.db.session import make_engine, make_sessionmaker
from app.logging import configure_logging
from app.services.run_service import RunService


def attach_state(app: FastAPI, settings: Settings, engine: AsyncEngine) -> None:
    app.state.engine = engine
    app.state.run_service = RunService(make_sessionmaker(engine))
    app.state.api_key_owners = settings.api_key_owners()


def create_app(settings: Settings | None = None, *, manage_engine: bool = True) -> FastAPI:
    """Build the API. With `manage_engine=False` the caller attaches state (used by tests)."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)
        if not manage_engine:
            yield
            return
        engine = make_engine(cfg.database_url)
        attach_state(app, cfg, engine)
        yield
        await engine.dispose()

    app = FastAPI(title="Autonomous Research Engine", version="0.1.0", lifespan=lifespan)
    errors.install(app)
    app.include_router(health.router)
    app.include_router(runs.router)
    return app


app = create_app()
