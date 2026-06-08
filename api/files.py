"""File endpoints: upload, list, get, download, delete."""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.queue import get_arq_pool
from app.core.storage import get_storage
from app.models.user import User
from app.schemas.file import (
    BulkDeleteRequest,
    BulkDeleteResponse,
    DownloadUrlResponse,
    FileListResponse,
    FileOut,
    FileSearchHit,
    FileStatusResponse,
    HybridSearchResponse,
)
from app.services.clip_service import CLIPService
from app.services.file_service import (
    FileTooLargeError,
    UnsupportedFileType,
    create_file,
    delete_file,
    delete_files_bulk,
    get_file_for_user,
    list_files,
)
from app.services.search_service import HybridFilters, hybrid_search

router = APIRouter(prefix="/files", tags=["files"])
settings = get_settings()


@router.post("/upload", response_model=FileOut, status_code=status.HTTP_201_CREATED)
async def upload_file(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> FileOut:
    mime = (file.content_type or "").lower()
    if mime not in settings.allowed_mime_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported MIME type: {mime or 'unknown'}",
        )

    data = await file.read()
    size = len(data)
    if size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file",
        )

    import io

    stream = io.BytesIO(data)
    try:
        record = await create_file(
            session,
            user_id=user.id,
            stream=stream,
            size_bytes=size,
            mime_type=mime,
            original_filename=file.filename or "unnamed",
        )
    except FileTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except UnsupportedFileType as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    # Hand the heavy work off to the background worker. The endpoint returns
    # immediately with status='pending'; the worker will flip it to ready/failed.
    try:
        pool = get_arq_pool()
        await pool.enqueue_job("process_file", str(record.id))
    except RuntimeError:
        # ARQ pool wasn't initialised (e.g. in tests). Skip enqueue silently;
        # tests trigger the task explicitly.
        pass

    return FileOut.model_validate(record)


@router.get("", response_model=HybridSearchResponse)
async def list_my_files(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
    q: Optional[str] = Query(None, max_length=512, description="Semantic search query"),
    kind: Optional[str] = Query(None, pattern="^(photo|video)$"),
    type: Optional[str] = Query(  # noqa: A002 — matches the tag name
        None, pattern="^(photo|screenshot|receipt|document|video)$"
    ),
    location: Optional[str] = Query(None, max_length=128),
    year: Optional[str] = Query(None, pattern="^[0-9]{4}$"),
    person: Optional[uuid.UUID] = Query(None, description="Person cluster id"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> HybridSearchResponse:
    """Unified gallery + search endpoint. Any combination of:
       q (text), kind, type, location, year, person.
    """
    filters = HybridFilters(
        kind=kind,
        type_tag=type,
        location=location,
        year=year,
        person_id=person,
    )

    query_embedding = None
    if q and q.strip():
        try:
            clip = CLIPService.instance()
            query_embedding = clip.encode_text(q.strip())
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"CLIP model unavailable: {exc}",
            ) from exc

    hits, total = await hybrid_search(
        session,
        user_id=user.id,
        query_embedding=query_embedding,
        filters=filters,
        limit=limit,
        offset=offset,
    )
    return HybridSearchResponse(
        query=q,
        total=total,
        limit=limit,
        offset=offset,
        items=[
            FileSearchHit(
                id=h.file.id,
                kind=h.file.kind,
                mime_type=h.file.mime_type,
                original_filename=h.file.original_filename,
                size_bytes=h.file.size_bytes,
                processing_status=h.file.processing_status,
                width=h.file.width,
                height=h.file.height,
                duration=h.file.duration,
                taken_at=h.file.taken_at,
                created_at=h.file.created_at,
                score=h.score if query_embedding is not None else None,
                frame_timestamp=h.frame_timestamp,
            )
            for h in hits
        ],
    )


@router.get("/{file_id}", response_model=FileOut)
async def get_file(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> FileOut:
    record = await get_file_for_user(session, file_id=file_id, user_id=user.id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    return FileOut.model_validate(record)


@router.get("/{file_id}/status", response_model=FileStatusResponse)
async def get_file_status(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> FileStatusResponse:
    record = await get_file_for_user(session, file_id=file_id, user_id=user.id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    return FileStatusResponse(
        id=record.id,
        status=record.processing_status,
        error=record.processing_error,
        width=record.width,
        height=record.height,
    )


@router.get("/{file_id}/thumbnail", response_model=DownloadUrlResponse)
async def get_thumbnail_url(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> DownloadUrlResponse:
    """Presigned URL to a small preview: for videos — generated thumbnail,
    for photos — the original (until stage with size-derived previews)."""
    record = await get_file_for_user(session, file_id=file_id, user_id=user.id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    storage = get_storage()
    key = record.thumbnail_key if record.thumbnail_key else record.storage_key
    url = storage.presign_get(key, expires_seconds=3600)
    return DownloadUrlResponse(url=url, expires_in=3600)


@router.get("/{file_id}/download", response_model=DownloadUrlResponse)
async def get_download_url(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> DownloadUrlResponse:
    record = await get_file_for_user(session, file_id=file_id, user_id=user.id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    storage = get_storage()
    url = storage.presign_get(record.storage_key, expires_seconds=3600)
    return DownloadUrlResponse(url=url, expires_in=3600)


@router.delete("/{file_id}")
async def delete_my_file(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> Response:
    deleted = await delete_file(session, file_id=file_id, user_id=user.id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/delete", response_model=BulkDeleteResponse)
async def delete_my_files_bulk(
    payload: BulkDeleteRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> BulkDeleteResponse:
    deleted = await delete_files_bulk(
        session, file_ids=payload.ids, user_id=user.id
    )
    return BulkDeleteResponse(deleted=deleted, requested=len(payload.ids))
