"""Server-rendered HTML pages: gallery, upload, file view, people, auth.

All these routes are HTML-only — JSON API stays under /files, /people, etc.
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, Response
from sqlalchemy import distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.storage import get_storage
from app.core.templates import templates
from app.models.face import Face
from app.models.file import File as FileModel
from app.models.person import Person
from app.models.user import User
from app.services.clip_service import CLIPService
from app.services.file_service import (
    FileTooLargeError,
    UnsupportedFileType,
    create_file,
    delete_file,
)
from app.services.person_service import recluster_user_faces
from app.services.search_service import HybridFilters, hybrid_search
from app.services.tag_service import aggregate_for_user
from app.services.user_service import (
    InvalidCredentialsError,
    UserAlreadyExistsError,
    authenticate,
    create_user,
    get_user_by_id,
)

router = APIRouter(tags=["web"], include_in_schema=False)
settings = get_settings()


# --------------------------------------------------------------------- helpers
async def _current_user_or_none(
    request: Request, session: AsyncSession
) -> User | None:
    raw = request.session.get("user_id")
    if not raw:
        return None
    try:
        user = await get_user_by_id(session, uuid.UUID(raw))
    except (TypeError, ValueError):
        request.session.clear()
        return None
    if user is None:
        # Stale session pointing at a user that no longer exists (e.g. after
        # a DB reset). Drop the cookie so login isn't a redirect loop.
        request.session.clear()
    return user


async def _require_user(
    request: Request, session: AsyncSession
) -> User | RedirectResponse:
    user = await _current_user_or_none(request, session)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    return user


async def _persons_with_file_counts(
    session: AsyncSession, *, user_id: uuid.UUID, limit: int | None = None
) -> list[Person]:
    """Return the user's personas, each annotated with `.file_count` = number
    of DISTINCT files the person appears in (not the number of detected faces —
    a video contributes one face per keyframe, which would inflate the count).

    Personas are filtered/ordered by distinct file count, and the INNER JOIN
    on faces also excludes any ghost persona that has no real faces.
    """
    file_count_col = func.count(distinct(Face.file_id))
    stmt = (
        select(Person, file_count_col.label("file_count"))
        .join(Face, Face.person_id == Person.id)
        .where(Person.user_id == user_id)
        .group_by(Person.id)
        .having(file_count_col >= settings.min_sources_for_person)
        .order_by(file_count_col.desc())
    )
    if limit:
        stmt = stmt.limit(limit)
    rows = (await session.execute(stmt)).all()
    result: list[Person] = []
    for person, fc in rows:
        person.file_count = int(fc)  # transient attribute for templates
        result.append(person)
    return result


async def _sidebar_context(
    session: AsyncSession, *, user: User
) -> dict[str, object]:
    """Build the data the sidebar partial needs (tags, people, counters)."""
    grouped = await aggregate_for_user(session, user_id=user.id)

    # Counts per content type (receipt/document/screenshot tabs) and per kind
    # (photo = everything that is not video; video).
    type_counts = {item["value"]: item["count"] for item in grouped.get("type", [])}

    kind_rows = (
        await session.execute(
            select(FileModel.kind, func.count())
            .where(FileModel.user_id == user.id)
            .group_by(FileModel.kind)
        )
    ).all()
    kind_counts = {k: int(c) for k, c in kind_rows}
    library_total = sum(kind_counts.values())

    sidebar_persons = await _persons_with_file_counts(
        session, user_id=user.id, limit=5
    )

    # Defaults so sidebar template never blows up on undefined vars when the
    # page is not the gallery (no active filters there).
    return {
        "tags_by_kind": grouped,
        "type_counts": type_counts,
        "kind_counts": kind_counts,
        "library_total": library_total,
        "sidebar_persons": sidebar_persons,
        "active": {
            "kind": None,
            "type": None,
            "location": None,
            "year": None,
            "person": None,
        },
        "query": "",
    }


def _file_view_dict(record: FileModel) -> dict[str, object]:
    return {
        "id": str(record.id),
        "kind": record.kind,
        "mime_type": record.mime_type,
        "original_filename": record.original_filename,
        "size_bytes": record.size_bytes,
        "processing_status": record.processing_status,
        "width": record.width,
        "height": record.height,
        "duration": record.duration,
        "taken_at": record.taken_at,
        "created_at": record.created_at,
        "month_key": (record.taken_at or record.created_at).strftime("%Y-%m"),
    }


# ----------------------------------------------------------------- auth pages
@router.get("/login", response_class=HTMLResponse)
async def page_login(
    request: Request, session: AsyncSession = Depends(get_db)
) -> HTMLResponse:
    user = await _current_user_or_none(request, session)
    if user is not None:
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(
        request, "auth.html", {"mode": "login", "error": None}
    )


@router.post("/login")
async def submit_login(
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    form = await request.form()
    email = (form.get("email") or "").strip()
    password = form.get("password") or ""
    try:
        user = await authenticate(session, email, password)
    except InvalidCredentialsError:
        return templates.TemplateResponse(
            request,
            "auth.html",
            {"mode": "login", "error": "Неверная почта или пароль", "email": email},
            status_code=400,
        )
    request.session["user_id"] = str(user.id)
    return RedirectResponse("/", status_code=302)


@router.get("/register", response_class=HTMLResponse)
async def page_register(
    request: Request, session: AsyncSession = Depends(get_db)
) -> HTMLResponse:
    user = await _current_user_or_none(request, session)
    if user is not None:
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(
        request, "auth.html", {"mode": "register", "error": None}
    )


@router.post("/register")
async def submit_register(
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    form = await request.form()
    email = (form.get("email") or "").strip()
    password = form.get("password") or ""
    if len(password) < 8:
        return templates.TemplateResponse(
            request,
            "auth.html",
            {
                "mode": "register",
                "error": "Пароль должен быть не короче 8 символов",
                "email": email,
            },
            status_code=400,
        )
    try:
        user = await create_user(session, email, password)
    except UserAlreadyExistsError:
        return templates.TemplateResponse(
            request,
            "auth.html",
            {
                "mode": "register",
                "error": "Такой email уже зарегистрирован",
                "email": email,
            },
            status_code=400,
        )
    request.session["user_id"] = str(user.id)
    return RedirectResponse("/", status_code=302)


@router.post("/logout")
async def submit_logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=302)


# -------------------------- image proxy for <img> tags
# Instead of redirecting to MinIO's host-mapped port (which is fragile in
# different network configurations), we proxy the bytes through the backend.
# Higher backend load, but guaranteed to work as long as the backend itself
# can reach MinIO over the docker network.

def _serve_minio_object(key: str, content_type: str | None = None) -> Response:
    """Read an object straight from MinIO and stream it to the browser."""
    storage = get_storage()
    try:
        raw = storage.get_object_bytes(key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=404, detail=f"object not found: {exc}"
        ) from exc
    # 1 hour browser cache — keys are immutable in our model.
    return Response(
        content=raw,
        media_type=content_type or "application/octet-stream",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/img/file/{file_id}/thumb")
async def img_file_thumb(
    file_id: uuid.UUID,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    record = (
        await session.execute(
            select(FileModel).where(
                FileModel.id == file_id, FileModel.user_id == user.id
            )
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404)
    key = record.thumbnail_key or record.storage_key
    # Thumbs are always JPEG; originals fall back to the file's mime.
    ct = "image/jpeg" if record.thumbnail_key else record.mime_type
    return _serve_minio_object(key, content_type=ct)


@router.get("/img/file/{file_id}")
async def img_file_full(
    file_id: uuid.UUID,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    record = (
        await session.execute(
            select(FileModel).where(
                FileModel.id == file_id, FileModel.user_id == user.id
            )
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404)
    return _serve_minio_object(record.storage_key, content_type=record.mime_type)


@router.get("/img/face/{face_id}")
async def img_face_crop(
    face_id: uuid.UUID,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    face = (
        await session.execute(
            select(Face).where(Face.id == face_id, Face.user_id == user.id)
        )
    ).scalar_one_or_none()
    if face is None:
        raise HTTPException(status_code=404)
    return _serve_minio_object(face.crop_key, content_type="image/jpeg")


# ----------------------------------------------------------------- gallery
@router.get("/", response_class=HTMLResponse)
async def page_gallery(
    request: Request,
    session: AsyncSession = Depends(get_db),
    q: Optional[str] = Query(None, max_length=512),
    kind: Optional[str] = Query(None, pattern="^(photo|video)$"),
    type: Optional[str] = Query(  # noqa: A002
        None, pattern="^(photo|screenshot|receipt|document|video)$"
    ),
    location: Optional[str] = Query(None, max_length=128),
    year: Optional[str] = Query(None, pattern="^[0-9]{4}$"),
    person: Optional[uuid.UUID] = Query(None),
):
    user = await _require_user(request, session)
    if isinstance(user, RedirectResponse):
        return user

    has_query = bool(q and q.strip())
    # Default view = the "Галерея" tab: nothing selected -> show everything.
    no_selection = not (has_query or kind or type or location or year or person)

    filters = HybridFilters(
        kind=kind, type_tag=type, location=location, year=year, person_id=person,
    )
    embedding = None
    if q and q.strip():
        try:
            embedding = CLIPService.instance().encode_text(q.strip())
        except Exception:  # noqa: BLE001
            embedding = None

    hits, total = await hybrid_search(
        session,
        user_id=user.id,
        query_embedding=embedding,
        filters=filters,
        limit=200,
        offset=0,
    )

    # Group results by month (YYYY-MM) — but only when not in semantic mode,
    # because semantic ordering should be by score, not chronological.
    grouped_by_month: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        d = _file_view_dict(hit.file)
        grouped_by_month[d["month_key"]].append(d)

    month_keys = sorted(grouped_by_month.keys(), reverse=True)
    months = []
    for key in month_keys:
        y, m = key.split("-")
        sample = datetime(int(y), int(m), 1)
        months.append({"key": key, "label_dt": sample, "files": grouped_by_month[key]})

    # For the person filter, fetch the named person (for the breadcrumb).
    active_person = None
    if person is not None:
        active_person = (
            await session.execute(
                select(Person).where(Person.id == person, Person.user_id == user.id)
            )
        ).scalar_one_or_none()

    sidebar = await _sidebar_context(session, user=user)

    return templates.TemplateResponse(
        request,
        "gallery.html",
        {
            # Sidebar defaults first so the explicit gallery values below
            # (query, active filters) override them — otherwise the spread
            # would reset the search box and active-tab highlight.
            **sidebar,
            "user": user,
            "months": months,
            "total": total,
            "query": q or "",
            "active": {
                "kind": kind,
                "type": type,
                "location": location,
                "year": year,
                "person": str(person) if person else None,
            },
            "active_person": active_person,
            "is_semantic": embedding is not None,
            "is_default": no_selection,
        },
    )


# ----------------------------------------------------------------- upload page
@router.get("/upload", response_class=HTMLResponse)
async def page_upload(request: Request, session: AsyncSession = Depends(get_db)):
    user = await _require_user(request, session)
    if isinstance(user, RedirectResponse):
        return user
    sidebar = await _sidebar_context(session, user=user)
    return templates.TemplateResponse(
        request, "upload.html", {"user": user, **sidebar}
    )


@router.post("/upload", response_class=HTMLResponse)
async def submit_upload(
    request: Request,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")

    mime = (file.content_type or "").lower()
    if mime not in settings.allowed_mime_types:
        return templates.TemplateResponse(
            request,
            "_upload_result.html",
            {"error": f"Неподдерживаемый формат: {mime}"},
            status_code=415,
        )
    data = await file.read()
    if not data:
        return templates.TemplateResponse(
            request, "_upload_result.html", {"error": "Пустой файл"}, status_code=400
        )

    import io
    stream = io.BytesIO(data)
    try:
        record = await create_file(
            session,
            user_id=user.id,
            stream=stream,
            size_bytes=len(data),
            mime_type=mime,
            original_filename=file.filename or "unnamed",
        )
    except FileTooLargeError as exc:
        return templates.TemplateResponse(
            request,
            "_upload_result.html",
            {"error": f"Файл слишком большой: {exc}"},
            status_code=413,
        )
    except UnsupportedFileType as exc:
        return templates.TemplateResponse(
            request,
            "_upload_result.html",
            {"error": f"Неподдерживаемый тип: {exc}"},
            status_code=415,
        )

    # Trigger background processing — enqueue if possible, skip silently otherwise.
    try:
        from app.core.queue import get_arq_pool
        pool = get_arq_pool()
        await pool.enqueue_job("process_file", str(record.id))
    except Exception:  # noqa: BLE001
        pass

    return templates.TemplateResponse(
        request,
        "_upload_result.html",
        {"file_id": str(record.id), "original_filename": record.original_filename},
    )


# ---------------------------------------- HTMX polling: file status fragment
@router.get("/_status/{file_id}", response_class=HTMLResponse)
async def file_status_fragment(
    request: Request,
    file_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    record = (
        await session.execute(
            select(FileModel).where(
                FileModel.id == file_id, FileModel.user_id == user.id
            )
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404)
    return templates.TemplateResponse(
        request,
        "_status_pill.html",
        {
            "file_id": str(record.id),
            "status": record.processing_status,
            "error": record.processing_error,
        },
    )


# ----------------------------------------------------------------- file view
@router.get("/photo/{file_id}", response_class=HTMLResponse)
async def page_file(
    request: Request,
    file_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
):
    user = await _require_user(request, session)
    if isinstance(user, RedirectResponse):
        return user
    record = (
        await session.execute(
            select(FileModel).where(
                FileModel.id == file_id, FileModel.user_id == user.id
            )
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404, detail="File not found")

    # Tags for this file
    from app.models.tag import Tag
    tags = (
        await session.execute(select(Tag).where(Tag.file_id == record.id))
    ).scalars().all()
    tags_by_kind: dict[str, list[str]] = defaultdict(list)
    for t in tags:
        tags_by_kind[t.kind].append(t.value)

    # People on this file (with name lookup)
    people_links = []
    face_rows = (
        await session.execute(
            select(Face.person_id).where(
                Face.file_id == record.id, Face.person_id.is_not(None)
            )
        )
    ).scalars().all()
    seen: set[uuid.UUID] = set()
    for pid in face_rows:
        if pid in seen:
            continue
        seen.add(pid)
        person = (
            await session.execute(select(Person).where(Person.id == pid))
        ).scalar_one_or_none()
        if person is not None and person.face_count >= settings.min_sources_for_person:
            people_links.append(person)

    storage = get_storage()
    main_url = storage.presign_get(record.storage_key, expires_seconds=3600)

    sidebar = await _sidebar_context(session, user=user)
    return templates.TemplateResponse(
        request,
        "file.html",
        {
            "user": user,
            "file": record,
            "main_url": main_url,
            "tags_by_kind": dict(tags_by_kind),
            "people_links": people_links,
            **sidebar,
        },
    )


@router.post("/photo/{file_id}/delete")
async def submit_file_delete(
    file_id: uuid.UUID,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    await delete_file(session, file_id=file_id, user_id=user.id)
    return RedirectResponse("/", status_code=302)


# ----------------------------------------------------------------- people
@router.get("/persons", response_class=HTMLResponse)
async def page_persons(request: Request, session: AsyncSession = Depends(get_db)):
    user = await _require_user(request, session)
    if isinstance(user, RedirectResponse):
        return user

    persons = await _persons_with_file_counts(session, user_id=user.id)

    sidebar = await _sidebar_context(session, user=user)
    return templates.TemplateResponse(
        request,
        "persons.html",
        {**sidebar, "user": user, "persons": persons},
    )


@router.post("/persons/recluster")
async def submit_recluster(request: Request, session: AsyncSession = Depends(get_db)):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    await recluster_user_faces(session, user_id=user.id)
    return RedirectResponse("/persons", status_code=302)


@router.get("/persons/{person_id}", response_class=HTMLResponse)
async def page_person(
    request: Request,
    person_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
):
    user = await _require_user(request, session)
    if isinstance(user, RedirectResponse):
        return user

    person = (
        await session.execute(
            select(Person).where(Person.id == person_id, Person.user_id == user.id)
        )
    ).scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=404)

    file_ids = (
        await session.execute(
            select(Face.file_id)
            .where(Face.person_id == person.id, Face.user_id == user.id)
            .distinct()
        )
    ).scalars().all()
    files: list[dict] = []
    if file_ids:
        rows = (
            await session.execute(
                select(FileModel)
                .where(FileModel.id.in_(file_ids), FileModel.user_id == user.id)
                .order_by(FileModel.created_at.desc())
            )
        ).scalars().all()
        files = [_file_view_dict(r) for r in rows]

    sidebar = await _sidebar_context(session, user=user)
    return templates.TemplateResponse(
        request,
        "person.html",
        {"user": user, "person": person, "files": files, **sidebar},
    )


@router.post("/persons/{person_id}/rename", response_class=HTMLResponse)
async def submit_person_rename(
    request: Request,
    person_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
):
    user = await _current_user_or_none(request, session)
    if user is None:
        raise HTTPException(status_code=401)
    form = await request.form()
    name = (form.get("name") or "").strip() or None

    person = (
        await session.execute(
            select(Person).where(Person.id == person_id, Person.user_id == user.id)
        )
    ).scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=404)
    person.name = name
    await session.commit()
    await session.refresh(person)
    return templates.TemplateResponse(
        request,
        "_person_name.html",
        {"person": person},
    )
