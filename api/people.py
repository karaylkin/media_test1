"""People (face cluster) endpoints."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.storage import get_storage
from app.models.face import Face
from app.models.person import Person
from app.models.user import User
from app.schemas.person import (
    PersonDetailResponse,
    PersonListResponse,
    PersonOut,
    PersonUpdateRequest,
)
from app.schemas.file import DownloadUrlResponse
from app.services.person_service import recluster_user_faces

router = APIRouter(tags=["people"])


@router.get("/people", response_model=PersonListResponse)
async def list_people(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> PersonListResponse:
    settings = get_settings()
    stmt = (
        select(Person)
        .where(
            Person.user_id == user.id,
            Person.face_count >= settings.min_sources_for_person,
        )
        .order_by(Person.face_count.desc(), Person.created_at.asc())
    )
    items = (await session.execute(stmt)).scalars().all()
    return PersonListResponse(
        items=[PersonOut.model_validate(p) for p in items],
        total=len(items),
    )


@router.post("/people/recluster")
async def recluster(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> dict[str, int]:
    """Rebuild all person clusters from scratch using batch agglomerative
    clustering. Fixes situations where one person was split into several
    clusters by the incremental assignment."""
    count = await recluster_user_faces(session, user_id=user.id)
    return {"clusters": count}


@router.get("/people/{person_id}", response_model=PersonDetailResponse)
async def get_person(
    person_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> PersonDetailResponse:
    person = (
        await session.execute(
            select(Person).where(Person.id == person_id, Person.user_id == user.id)
        )
    ).scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    file_ids = (
        await session.execute(
            select(Face.file_id)
            .where(Face.person_id == person.id, Face.user_id == user.id)
            .distinct()
        )
    ).scalars().all()
    return PersonDetailResponse(
        id=person.id,
        name=person.name,
        face_count=person.face_count,
        cover_face_id=person.cover_face_id,
        file_ids=list(file_ids),
    )


@router.patch("/people/{person_id}", response_model=PersonOut)
async def update_person(
    person_id: uuid.UUID,
    payload: PersonUpdateRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> PersonOut:
    person = (
        await session.execute(
            select(Person).where(Person.id == person_id, Person.user_id == user.id)
        )
    ).scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    if payload.name is not None:
        person.name = payload.name.strip() or None
    await session.commit()
    await session.refresh(person)
    return PersonOut.model_validate(person)


@router.get("/faces/{face_id}/crop", response_model=DownloadUrlResponse, tags=["faces"])
async def get_face_crop(
    face_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> DownloadUrlResponse:
    face = (
        await session.execute(
            select(Face).where(Face.id == face_id, Face.user_id == user.id)
        )
    ).scalar_one_or_none()
    if face is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Face not found")
    storage = get_storage()
    url = storage.presign_get(face.crop_key, expires_seconds=3600)
    return DownloadUrlResponse(url=url, expires_in=3600)
