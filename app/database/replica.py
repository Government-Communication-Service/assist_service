import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.database.database_exception import ReplicaNotConfiguredError
from app.database.database_url import async_connect_args, async_database_url

logger = logging.getLogger(__name__)


class ReplicaEngineProvider:
    """Lazily creates one async engine on the read replica."""

    __engine: AsyncEngine | None = None
    __sessionmaker: async_sessionmaker[AsyncSession] | None = None

    @classmethod
    def get(cls) -> AsyncEngine:
        """Returns the replica engine, creating it on first use."""
        if cls.__engine is None:
            cls.__engine = create_async_engine(
                async_database_url(settings.postgres_replica_host),
                connect_args=async_connect_args(),
                hide_parameters=True,
                pool_size=settings.analytics_db_pool_size,
                max_overflow=0,
                pool_timeout=settings.db_pool_timeout_seconds,
                pool_recycle=settings.db_pool_recycle_seconds,
                pool_pre_ping=settings.db_pool_pre_ping,
            )
        return cls.__engine

    @classmethod
    def sessionmaker(cls) -> async_sessionmaker[AsyncSession]:
        """Returns the session factory bound to the replica engine."""
        if cls.__sessionmaker is None:
            cls.__sessionmaker = async_sessionmaker(bind=cls.get(), expire_on_commit=False)
        return cls.__sessionmaker


async def get_replica_db_session() -> AsyncIterator[AsyncSession]:
    """Yields a read-only session on the replica with a statement timeout.

    Don't depend on this function directly: use the `ReplicaDbSession` alias below.

    Raises:
        ReplicaNotConfiguredError: postgres_replica_host isn't set. There's no fallback to the primary.
    """
    if settings.postgres_replica_host is None:
        raise ReplicaNotConfiguredError()
    async with ReplicaEngineProvider.sessionmaker()() as session, session.begin():
        await session.execute(text("SET TRANSACTION READ ONLY"))
        # SET can't take bind parameters; the value is a validated int setting.
        await session.execute(text(f"SET LOCAL statement_timeout = {int(settings.analytics_statement_timeout_ms)}"))
        yield session


ReplicaDbSession = Annotated[AsyncSession, Depends(get_replica_db_session, scope="function")]
