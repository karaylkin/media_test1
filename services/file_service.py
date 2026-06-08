"""File-related business logic: upload, list, get, delete."""
from __future__ import annotations

import logging
import mimetypes
import uuid
from typing import BinaryIO

from qdrant_client.http import models as qm
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.qdrant_client import get_qdrant
from app.core.storage import get_storage
from app.models.face import Face
from app.models.file import File
from app.models.person import Person

logger = logging.getLogger("media-cloud.files")

settings = get_settings()


class UnsupportedFileType(Exception):
    """Raised when the uploaded MIME type is not in the allow-list."""


class FileTooLargeError(Exception):
    """Raised when an upload exceeds the configured size limit."""


def _kind_from_mime(mime: str) -> str:
    if mime in settings.image_mime_types:
        return "photo"
    if mime in settings.video_mime_types:
        return "video"
    raise UnsupportedFileType(mime)


def _extension_for(mime: str, original_filename: str) -> str:
    # Prefer the original file's extension when present and short — keeps .heic, .mov, etc.
    if "." in original_filename:
        ext = original_filename.rsplit(".", 1)[-1].lower()
        if 1 <= len(ext) <= 5 and ext.isalnum():
            return ext
    guessed = mimetypes.guess_extension(mime) or ""
    return guessed.lstrip(".") or "bin"


async def create_file(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    stream: BinaryIO,
    size_bytes: int,
    mime_type: str,
    original_filename: str,
) -> File:
    if size_bytes > settings.max_upload_size_bytes:
        raise FileTooLargeError(
            f"{size_bytes} bytes exceeds limit {settings.max_upload_size_bytes}"
        )

    kind = _kind_from_mime(mime_type)
    file_id = uuid.uuid4()
    ext = _extension_for(mime_type, original_filename)
    storage_key = f"{user_id}/{file_id}.{ext}"

    storage = get_storage()
    storage.put_object(storage_key, stream, length=size_bytes, content_type=mime_type)

    record = File(
        id=file_id,
        user_id=user_id,
        kind=kind,
        mime_type=mime_type,
        original_filename=original_filename[:512],
        size_bytes=size_bytes,
        storage_key=storage_key,
        processing_status="pending",  # worker will flip to processing → ready
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    return record


async def list_files(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    kind: str | None,
    limit: int,
    offset: int,
) -> tuple[list[File], int]:
    base = select(File).where(File.user_id == user_id)
    if kind:
        base = base.where(File.kind == kind)
    base = base.order_by(File.created_at.desc())

    total_stmt = select(func.count()).select_from(base.subquery())
    total = (await session.execute(total_stmt)).scalar_one()

    items = (
        (await session.execute(base.limit(limit).offset(offset))).scalars().all()
    )
    return list(items), int(total)


async def get_file_for_user(
    session: AsyncSession, *, file_id: uuid.UUID, user_id: uuid.UUID
) -> File | None:
    stmt = select(File).where(File.id == file_id, File.user_id == user_id)
    return (await session.execute(stmt)).scalar_one_or_none()


async def delete_file(
    session: AsyncSession, *, file_id: uuid.UUID, user_id: uuid.UUID
) -> bool:
    """Cascade-delete a file: removes the blob, the thumbnail, every face crop,
    every Qdrant point (image + face), the DB row, and recomputes face_count
    on any persons that lost lifes during the cleanup."""
    record = await get_file_for_user(session, file_id=file_id, user_id=user_id)
    if record is None:
        return False

    settings = get_settings()
    storage = get_storage()

    # 1. Collect face crop keys and affected person ids before we drop rows.
    face_rows = (
        await session.execute(
            select(Face.id, Face.person_id, Face.crop_key).where(Face.file_id == file_id)
        )
    ).all()
    face_ids = [row[0] for row in face_rows]
    affected_persons: set[uuid.UUID] = {
        row[1] for row in face_rows if row[1] is not None
    }
    face_crop_keys = [row[2] for row in face_rows if row[2]]

    # 2. Delete from Qdrant (image embeddings — may be multiple points for a
    # video, all share the same file_id in payload).
    qclient = get_qdrant()
    try:
        await qclient.delete(
            collection_name=settings.qdrant_image_collection,
            points_selector=qm.Filter(
                must=[
                    qm.FieldCondition(
                        key="file_id", match=qm.MatchValue(value=str(file_id))
                    )
                ]
            ),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("qdrant image delete failed for %s: %s", file_id, exc)

    if face_ids:
        try:
            await qclient.delete(
                collection_name=settings.qdrant_face_collection,
                points_selector=qm.PointIdsList(points=[str(fid) for fid in face_ids]),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("qdrant face delete failed for %s: %s", file_id, exc)

    # 3. Delete blobs from MinIO: original, thumbnail, face crops.
    storage.remove_object(record.storage_key)
    if record.thumbnail_key:
        storage.remove_object(record.thumbnail_key)
    for key in face_crop_keys:
        storage.remove_object(key)

    # 4. Drop faces explicitly (FK CASCADE only fires on Postgres, not on
    # SQLite without PRAGMA foreign_keys=ON — kept explicit for portability).
    if face_ids:
        await session.execute(delete(Face).where(Face.id.in_(face_ids)))
    await session.delete(record)
    await session.flush()

    for pid in affected_persons:
        count = (
            await session.execute(
                select(func.count()).select_from(Face).where(Face.person_id == pid)
            )
        ).scalar_one()
        if count == 0:
            await session.execute(
                update(Person).where(Person.id == pid).values(
                    face_count=0, cover_face_id=None
                )
            )
        else:
            # Pick a new cover (highest quality remaining face).
            new_cover = (
                await session.execute(
                    select(Face.id)
                    .where(Face.person_id == pid)
                    .order_by(Face.quality.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            await session.execute(
                update(Person).where(Person.id == pid).values(
                    face_count=int(count), cover_face_id=new_cover
                )
            )
    await session.commit()
    return True


async def delete_files_bulk(
    session: AsyncSession, *, file_ids: list[uuid.UUID], user_id: uuid.UUID
) -> int:
    """Delete a batch of files, each going through the full cascade. Returns
    the number actually deleted (files belonging to someone else are skipped)."""
    deleted = 0
    for fid in file_ids:
        ok = await delete_file(session, file_id=fid, user_id=user_id)
        if ok:
            deleted += 1
    return deleted
