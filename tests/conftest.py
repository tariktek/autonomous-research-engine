import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.session import make_engine, make_sessionmaker
from app.schemas.runs import RunLimits
from app.schemas.state import RunState

ROOT = Path(__file__).resolve().parents[1]
TEST_DB_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://are:are@localhost:5433/are_test"
)


@pytest.fixture
def make_state():
    def _make(**overrides: object) -> RunState:
        base: dict[str, object] = {
            "run_id": uuid.uuid4(),
            "owner_id": "alice",
            "topic": "ESP32-S3 vs STM32H7 for edge AI",
            "language": "en",
            "limits": RunLimits(),
        }
        base.update(overrides)
        return RunState.model_validate(base)

    return _make


# ---------------------------------------------------------------- database fixtures


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    return Settings(
        database_url=TEST_DB_URL,
        api_keys="key-alice:alice,key-bob:bob",  # type: ignore[arg-type]
        llm_provider="fake",
        worker_lease_seconds=30,
        worker_max_claims=3,
    )


@pytest.fixture(scope="session")
def migrated_db(test_settings: Settings) -> str:
    """Reset the test database and apply all migrations (also a migration smoke test)."""
    env = {**os.environ, "DATABASE_URL": test_settings.database_url}
    for args in (["downgrade", "base"], ["upgrade", "head"]):
        proc = subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            if "Connect call failed" in proc.stderr or "connection" in proc.stderr.lower():
                pytest.skip(f"PostgreSQL not reachable at {TEST_DB_URL}")
            raise RuntimeError(f"alembic {' '.join(args)} failed:\n{proc.stderr}")
    return test_settings.database_url


@pytest.fixture(scope="session")
async def engine(migrated_db: str) -> AsyncIterator[AsyncEngine]:
    eng = make_engine(migrated_db)
    yield eng
    await eng.dispose()


@pytest.fixture
async def sessionmaker(engine: AsyncEngine) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE runs, idempotency RESTART IDENTITY CASCADE"))
    yield make_sessionmaker(engine)
