"""ARQ worker entrypoint. Run with: `arq app.workers.worker.WorkerSettings`."""
from __future__ import annotations

import logging

from arq.connections import RedisSettings

from app.core.config import get_settings
from app.workers.tasks import process_file

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


async def on_startup(ctx: dict) -> None:
    log = logging.getLogger("media-cloud.worker")
    log.info("ARQ worker started, warming up models…")
    try:
        from app.services.clip_service import CLIPService

        CLIPService.instance()
        log.info("CLIP model loaded")
    except Exception as exc:  # noqa: BLE001
        log.warning("CLIP warm-up failed: %s", exc)

    try:
        from app.services.face_service import FaceService

        FaceService.instance()
        log.info("FaceService (buffalo_l) loaded")
    except Exception as exc:  # noqa: BLE001
        log.warning("FaceService warm-up failed: %s", exc)


async def on_shutdown(ctx: dict) -> None:
    logging.getLogger("media-cloud.worker").info("ARQ worker stopped")


class WorkerSettings:
    """Configuration for the ARQ worker process."""

    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    functions = [process_file]
    on_startup = on_startup
    on_shutdown = on_shutdown

    # Retry policy: 3 tries total (1 initial + 2 retries) with exponential backoff.
    max_tries = 3
    job_timeout = 120  # seconds — generous, will be tuned per pipeline stage
    keep_result = 3600
