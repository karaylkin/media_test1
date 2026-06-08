"""Tag CRUD and aggregation helpers."""
from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.file import File
from app.models.tag import Tag


async def upsert_tag(
    session: AsyncSession,
    *,
    file_id: uuid.UUID,
    kind: str,
    value: str,
    confidence: float | None = None,
) -> None:
    """Insert a tag, or do nothing if (file_id, kind, value) already exists.

    Works on both PostgreSQL (ON CONFLICT) and SQLite (INSERT OR IGNORE) so
    tests on SQLite stay happy.
    """
    dialect = session.bind.dialect.name if session.bind else ""
    if dialect == "postgresql":
        stmt = (
            pg_insert(Tag)
            .values(
                file_id=file_id,
                kind=kind,
                value=value,
                confidence=confidence,
            )
            .on_conflict_do_nothing(index_elements=["file_id", "kind", "value"])
        )
        await session.execute(stmt)
    else:
        from sqlalchemy import insert as sa_insert

        stmt = sa_insert(Tag).prefix_with("OR IGNORE").values(
            file_id=file_id,
            kind=kind,
            value=value,
            confidence=confidence,
        )
        await session.execute(stmt)
    await session.commit()


async def aggregate_for_user(
    session: AsyncSession, *, user_id: uuid.UUID
) -> dict[str, list[dict[str, object]]]:
    """Group all tags belonging to a user by kind, count occurrences."""
    stmt = (
        select(Tag.kind, Tag.value, func.count().label("cnt"))
        .join(File, File.id == Tag.file_id)
        .where(File.user_id == user_id)
        .group_by(Tag.kind, Tag.value)
        .order_by(Tag.kind, func.count().desc())
    )
    rows = (await session.execute(stmt)).all()

    grouped: dict[str, list[dict[str, object]]] = {}
    for kind, value, cnt in rows:
        grouped.setdefault(kind, []).append({"value": value, "count": int(cnt)})
    return grouped
