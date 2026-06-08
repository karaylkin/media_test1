"""Qdrant client + collection bootstrap."""
from __future__ import annotations

import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import get_settings

logger = logging.getLogger("media-cloud.qdrant")

# CLIP ViT-B-32 produces 512-dim vectors.
IMAGE_VECTOR_SIZE = 512
# InsightFace ArcFace embeddings are also 512-dim.
FACE_VECTOR_SIZE = 512

_client: AsyncQdrantClient | None = None


def get_qdrant() -> AsyncQdrantClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncQdrantClient(url=settings.qdrant_url, prefer_grpc=False)
    return _client


async def close_qdrant() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def ensure_image_collection() -> None:
    """Create the image embeddings collection on startup if missing."""
    settings = get_settings()
    client = get_qdrant()
    try:
        await client.get_collection(settings.qdrant_image_collection)
        logger.info("Qdrant collection %s already exists", settings.qdrant_image_collection)
        return
    except (UnexpectedResponse, ValueError):
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qdrant collection check failed: %s", exc)

    try:
        await client.create_collection(
            collection_name=settings.qdrant_image_collection,
            vectors_config=qm.VectorParams(
                size=IMAGE_VECTOR_SIZE,
                distance=qm.Distance.COSINE,
            ),
        )
        # Indexes on payload fields so search filters are fast.
        await client.create_payload_index(
            collection_name=settings.qdrant_image_collection,
            field_name="user_id",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        await client.create_payload_index(
            collection_name=settings.qdrant_image_collection,
            field_name="kind",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        logger.info("Qdrant collection %s created", settings.qdrant_image_collection)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qdrant collection creation failed: %s", exc)


async def ensure_face_collection() -> None:
    """Create the face embeddings collection on startup if missing."""
    settings = get_settings()
    client = get_qdrant()
    try:
        await client.get_collection(settings.qdrant_face_collection)
        logger.info("Qdrant collection %s already exists", settings.qdrant_face_collection)
        return
    except (UnexpectedResponse, ValueError):
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qdrant face collection check failed: %s", exc)

    try:
        await client.create_collection(
            collection_name=settings.qdrant_face_collection,
            vectors_config=qm.VectorParams(
                size=FACE_VECTOR_SIZE,
                distance=qm.Distance.COSINE,
            ),
        )
        for field in ("user_id", "file_id", "person_id"):
            await client.create_payload_index(
                collection_name=settings.qdrant_face_collection,
                field_name=field,
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )
        logger.info("Qdrant collection %s created", settings.qdrant_face_collection)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qdrant face collection creation failed: %s", exc)
