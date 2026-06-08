"""Semantic search backed by Qdrant + CLIP."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
from qdrant_client.http import models as qm
from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.qdrant_client import get_qdrant
from app.models.face import Face
from app.models.file import File
from app.models.tag import Tag


@dataclass
class SearchHit:
    file: File
    score: float
    frame_timestamp: float | None = None  # set for video hits where match was best


async def _files_by_ids(
    session: AsyncSession, *, ids: list[uuid.UUID], user_id: uuid.UUID
) -> dict[uuid.UUID, File]:
    if not ids:
        return {}
    stmt = select(File).where(File.id.in_(ids), File.user_id == user_id)
    rows = (await session.execute(stmt)).scalars().all()
    return {row.id: row for row in rows}


@dataclass
class HybridFilters:
    """Optional filters that narrow the SQL pool before vector search."""

    kind: str | None = None
    type_tag: str | None = None
    location: str | None = None
    year: str | None = None
    person_id: uuid.UUID | None = None


async def _filtered_file_ids(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    filters: HybridFilters,
) -> list[uuid.UUID] | None:
    """Resolve filters to a list of allowed file_ids. Returns None when no
    filters are active (caller can skip the file_id constraint entirely)."""
    has_filter = any(
        [
            filters.kind,
            filters.type_tag,
            filters.location,
            filters.year,
            filters.person_id,
        ]
    )
    if not has_filter:
        return None

    stmt = select(File.id).where(File.user_id == user_id)
    if filters.kind:
        stmt = stmt.where(File.kind == filters.kind)

    # Tag-based filters: join tags table once per kind. We use sub-queries so
    # multiple tag filters AND together correctly.
    if filters.type_tag:
        sub = select(Tag.file_id).where(
            Tag.kind == "type", Tag.value == filters.type_tag
        )
        stmt = stmt.where(File.id.in_(sub))
    if filters.location:
        sub = select(Tag.file_id).where(
            Tag.kind == "location", Tag.value == filters.location.lower()
        )
        stmt = stmt.where(File.id.in_(sub))
    if filters.year:
        sub = select(Tag.file_id).where(Tag.kind == "year", Tag.value == filters.year)
        stmt = stmt.where(File.id.in_(sub))

    # Person filter joins through the faces table.
    if filters.person_id is not None:
        sub = select(Face.file_id).where(Face.person_id == filters.person_id)
        stmt = stmt.where(File.id.in_(sub))

    rows = (await session.execute(stmt)).scalars().all()
    return list(rows)


async def hybrid_search(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    query_embedding: np.ndarray | None,
    filters: HybridFilters,
    limit: int = 50,
    offset: int = 0,
    min_score: float | None = None,
) -> tuple[list[SearchHit], int]:
    if min_score is None:
        min_score = get_settings().semantic_min_score
    """Combine SQL-based filters with optional semantic ranking.

    - If `query_embedding` is None: pure SQL listing ordered by created_at desc
      (with pagination, total count).
    - If `query_embedding` is given: filter pool in SQL, then ask Qdrant for
      best-matching files restricted to that pool. Returns ranked hits with
      score and frame_timestamp.
    """
    allowed = await _filtered_file_ids(session, user_id=user_id, filters=filters)

    # Case A — no semantic query. Plain SQL listing.
    if query_embedding is None:
        stmt = select(File).where(File.user_id == user_id)
        if allowed is not None:
            if not allowed:
                return [], 0
            stmt = stmt.where(File.id.in_(allowed))
        if filters.kind:
            stmt = stmt.where(File.kind == filters.kind)

        total = (
            await session.execute(
                select(func.count()).select_from(stmt.subquery())
            )
        ).scalar_one()
        stmt = stmt.order_by(File.created_at.desc()).limit(limit).offset(offset)
        rows = (await session.execute(stmt)).scalars().all()
        hits = [SearchHit(file=r, score=0.0, frame_timestamp=None) for r in rows]
        return hits, int(total)

    # Case B — semantic. Pull a larger pool from Qdrant, restrict to allowed.
    settings = get_settings()
    client = get_qdrant()

    must = [
        qm.FieldCondition(key="user_id", match=qm.MatchValue(value=str(user_id)))
    ]
    if allowed is not None:
        if not allowed:
            return [], 0
        must.append(
            qm.FieldCondition(
                key="file_id", match=qm.MatchAny(any=[str(fid) for fid in allowed])
            )
        )

    response = await client.query_points(
        collection_name=settings.qdrant_image_collection,
        query=query_embedding.tolist(),
        query_filter=qm.Filter(must=must),
        limit=max((limit + offset) * 3, 100),
        with_payload=True,
    )

    # Dedupe by file_id (videos contribute multiple points).
    ordered_ids: list[uuid.UUID] = []
    scores: dict[uuid.UUID, float] = {}
    timestamps: dict[uuid.UUID, float | None] = {}
    for point in response.points:
        score = float(point.score)
        if score < min_score:
            continue
        try:
            fid = uuid.UUID(str(point.payload.get("file_id")))
        except (TypeError, ValueError):
            continue
        if fid in scores:
            continue
        ordered_ids.append(fid)
        scores[fid] = score
        ts = point.payload.get("frame_timestamp")
        timestamps[fid] = float(ts) if isinstance(ts, (int, float)) else None

    total = len(ordered_ids)
    page_ids = ordered_ids[offset : offset + limit]

    files = await _files_by_ids(session, ids=page_ids, user_id=user_id)
    hits: list[SearchHit] = []
    for fid in page_ids:
        record = files.get(fid)
        if record is None:
            continue
        hits.append(
            SearchHit(
                file=record,
                score=scores[fid],
                frame_timestamp=timestamps.get(fid),
            )
        )
    return hits, total


async def search_by_embedding(
    session: AsyncSession,
    *,
    embedding: np.ndarray,
    user_id: uuid.UUID,
    limit: int = 50,
    min_score: float = 0.20,
) -> list[SearchHit]:
    """Return files for the current user ranked by similarity to `embedding`.

    Results below `min_score` are dropped — CLIP cosine similarities under
    ~0.20 are usually "least dissimilar" garbage, not real matches.
    """
    settings = get_settings()
    client = get_qdrant()
    flt = qm.Filter(
        must=[
            qm.FieldCondition(
                key="user_id",
                match=qm.MatchValue(value=str(user_id)),
            )
        ]
    )
    response = await client.query_points(
        collection_name=settings.qdrant_image_collection,
        query=embedding.tolist(),
        query_filter=flt,
        # Ask Qdrant for a bigger pool so that, after threshold filtering,
        # we still have `limit` results.
        limit=max(limit * 2, 50),
        with_payload=True,
    )

    # Dedupe by file_id: one video produces many frame embeddings, we want
    # one row per file with the best frame's score + its timestamp.
    ids_order: list[uuid.UUID] = []
    scores: dict[uuid.UUID, float] = {}
    timestamps: dict[uuid.UUID, float | None] = {}
    for point in response.points:
        score = float(point.score)
        if score < min_score:
            continue
        try:
            file_id = uuid.UUID(str(point.payload.get("file_id")))
        except (TypeError, ValueError):
            continue
        ts = point.payload.get("frame_timestamp")
        ts_value = float(ts) if isinstance(ts, (int, float)) else None
        if file_id not in scores:
            ids_order.append(file_id)
            scores[file_id] = score
            timestamps[file_id] = ts_value
        # Points come back already ordered by score desc, so the first time
        # we see a file_id we already have the best frame for it.
        if len(ids_order) >= limit:
            break

    files = await _files_by_ids(session, ids=ids_order, user_id=user_id)
    ordered: list[SearchHit] = []
    for fid in ids_order:
        record = files.get(fid)
        if record is None:
            continue
        ordered.append(
            SearchHit(
                file=record,
                score=scores[fid],
                frame_timestamp=timestamps.get(fid),
            )
        )
    return ordered
