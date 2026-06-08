"""ARQ pool wrapper used by the FastAPI side to enqueue background jobs."""
from __future__ import annotations

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from app.core.config import get_settings

_pool: ArqRedis | None = None


def _redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(get_settings().redis_url)


async def init_arq_pool() -> ArqRedis:
    """Create the ARQ pool. Call from the FastAPI lifespan startup."""
    global _pool
    if _pool is None:
        _pool = await create_pool(_redis_settings())
    return _pool


async def close_arq_pool() -> None:
    """Close the ARQ pool. Call from the FastAPI lifespan shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close(close_connection_pool=True)
        _pool = None


def get_arq_pool() -> ArqRedis:
    """Synchronous accessor used inside request handlers."""
    if _pool is None:
        raise RuntimeError("ARQ pool not initialised — check lifespan setup")
    return _pool
