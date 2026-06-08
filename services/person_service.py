"""Person clustering with the 3+ sources quarantine rule.

The rule (chosen on the design stage):
1. New face searches Qdrant for similar faces of the same user above
   FACE_MATCH_THRESHOLD cosine similarity.
2. If the closest match already has a person_id → new face joins it.
3. Otherwise we look at the orphans (person_id IS NULL) that are similar.
   If those orphans, together with the new face, cover ≥ MIN_SOURCES_FOR_PERSON
   distinct files → a new person is created and all of them get attached.
4. If we don't reach the source threshold → the new face stays an orphan
   (person_id stays NULL).

This prevents spawning a "person" for a single random face on a group photo
while still grouping recurring people correctly.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
from qdrant_client.http import models as qm
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.qdrant_client import get_qdrant
from app.models.face import Face
from app.models.person import Person


@dataclass
class FaceAssignment:
    person_id: uuid.UUID | None
    matched_existing_person: bool


async def _search_similar_faces(
    *,
    embedding: np.ndarray,
    user_id: uuid.UUID,
    limit: int = 20,
) -> list[dict]:
    """Return Qdrant hits above FACE_MATCH_THRESHOLD for the user."""
    settings = get_settings()
    client = get_qdrant()
    response = await client.query_points(
        collection_name=settings.qdrant_face_collection,
        query=embedding.tolist(),
        query_filter=qm.Filter(
            must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=str(user_id)))]
        ),
        limit=limit,
        with_payload=True,
        score_threshold=settings.face_match_threshold,
    )
    hits: list[dict] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            {
                "face_id": payload.get("face_id"),
                "file_id": payload.get("file_id"),
                "person_id": payload.get("person_id"),
                "score": float(point.score),
            }
        )
    return hits


async def assign_or_quarantine(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    file_id: uuid.UUID,
    new_face_id: uuid.UUID,
    embedding: np.ndarray,
) -> FaceAssignment:
    """Decide what person_id (if any) to attach to a freshly detected face.

    The new face has already been inserted into Qdrant + Postgres (with
    person_id=NULL). Here we either link it to an existing person, create a
    new person, or leave it as orphan.
    """
    settings = get_settings()
    neighbours = await _search_similar_faces(
        embedding=embedding, user_id=user_id, limit=20
    )
    # Candidate neighbour face ids (excluding the just-inserted face itself).
    neighbour_ids: list[uuid.UUID] = []
    for hit in neighbours:
        face_id_str = hit.get("face_id")
        if not face_id_str or face_id_str == str(new_face_id):
            continue
        try:
            neighbour_ids.append(uuid.UUID(face_id_str))
        except (TypeError, ValueError):
            continue

    # Authoritative lookup from the DB (Qdrant payload person_id can be stale).
    rows = []
    if neighbour_ids:
        rows = (
            await session.execute(
                select(Face.id, Face.person_id, Face.file_id).where(
                    Face.id.in_(neighbour_ids)
                )
            )
        ).all()

    assigned_person_ids: list[uuid.UUID] = []
    orphan_face_ids: list[uuid.UUID] = []
    distinct_files: set[str] = {str(file_id)}
    for fid, pid, file_of in rows:
        if pid is not None:
            if pid not in assigned_person_ids:
                assigned_person_ids.append(pid)
        else:
            orphan_face_ids.append(fid)
        if file_of is not None:
            distinct_files.add(str(file_of))

    # 1. New face is similar to faces already belonging to person(s).
    if assigned_person_ids:
        # Pick the target person: prefer named, then the largest, then oldest.
        target_id = await _choose_target_person(session, assigned_person_ids)
        # If the new face bridges several distinct persons → they are the same
        # human split into clusters; merge them all into the target.
        for other_id in assigned_person_ids:
            if other_id != target_id:
                await _merge_persons(session, src_id=other_id, dst_id=target_id)
        await _attach_faces_to_person(
            session, face_ids=[new_face_id], person_id=target_id
        )
        return FaceAssignment(person_id=target_id, matched_existing_person=True)

    # 2. Only orphan neighbours: create a person once enough distinct files.
    if len(distinct_files) >= settings.min_sources_for_person:
        person = Person(user_id=user_id, face_count=0)
        session.add(person)
        await session.flush()
        await _attach_faces_to_person(
            session, face_ids=[new_face_id, *orphan_face_ids], person_id=person.id
        )
        return FaceAssignment(person_id=person.id, matched_existing_person=False)

    # 3. Not enough sources yet → leave as orphan.
    await session.commit()
    return FaceAssignment(person_id=None, matched_existing_person=False)


async def _choose_target_person(
    session: AsyncSession, person_ids: list[uuid.UUID]
) -> uuid.UUID:
    """When several clusters must merge, pick the one to keep: a named cluster
    wins (preserves the user's label), then the larger one, then the oldest."""
    persons = (
        await session.execute(select(Person).where(Person.id.in_(person_ids)))
    ).scalars().all()
    if not persons:
        return person_ids[0]
    persons.sort(
        key=lambda p: (p.name is not None, p.face_count, ),
        reverse=True,
    )
    return persons[0].id


async def _merge_persons(
    session: AsyncSession, *, src_id: uuid.UUID, dst_id: uuid.UUID
) -> None:
    """Move all faces from src person into dst, carry the name if dst has none,
    then delete the empty src person. Keeps face_count / cover consistent."""
    from sqlalchemy import delete as _delete

    src = (
        await session.execute(select(Person).where(Person.id == src_id))
    ).scalar_one_or_none()
    dst = (
        await session.execute(select(Person).where(Person.id == dst_id))
    ).scalar_one_or_none()
    if src is None or dst is None:
        return

    moved_ids = (
        await session.execute(select(Face.id).where(Face.person_id == src_id))
    ).scalars().all()

    await session.execute(
        update(Face).where(Face.person_id == src_id).values(person_id=dst_id)
    )
    # Carry the name if the destination is still unnamed.
    if dst.name is None and src.name is not None:
        dst.name = src.name

    await session.execute(_delete(Person).where(Person.id == src_id))

    count = (
        await session.execute(
            select(func.count()).select_from(Face).where(Face.person_id == dst_id)
        )
    ).scalar_one()
    cover = (
        await session.execute(
            select(Face.id)
            .where(Face.person_id == dst_id)
            .order_by(Face.quality.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    await session.execute(
        update(Person).where(Person.id == dst_id).values(
            face_count=int(count), cover_face_id=cover, updated_at=func.now()
        )
    )
    await session.commit()

    # Mirror new person_id into Qdrant payloads for the moved faces.
    if moved_ids:
        settings = get_settings()
        client = get_qdrant()
        try:
            await client.set_payload(
                collection_name=settings.qdrant_face_collection,
                payload={"person_id": str(dst_id)},
                points=[str(fid) for fid in moved_ids],
            )
        except Exception:  # noqa: BLE001
            pass


async def _attach_face_to_person(
    session: AsyncSession,
    *,
    face_id: uuid.UUID,
    person_id: uuid.UUID,
) -> None:
    await _attach_faces_to_person(
        session, face_ids=[face_id], person_id=person_id
    )


async def _attach_faces_to_person(
    session: AsyncSession,
    *,
    face_ids: list[uuid.UUID],
    person_id: uuid.UUID,
) -> None:
    if not face_ids:
        return

    # 1. Update Postgres
    await session.execute(
        update(Face).where(Face.id.in_(face_ids)).values(person_id=person_id)
    )

    # 2. Refresh person stats
    count = (
        await session.execute(
            select(func.count()).select_from(Face).where(Face.person_id == person_id)
        )
    ).scalar_one()
    # Pick the highest-quality face as the cover.
    cover = (
        await session.execute(
            select(Face.id)
            .where(Face.person_id == person_id)
            .order_by(Face.quality.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    await session.execute(
        update(Person)
        .where(Person.id == person_id)
        .values(face_count=int(count), cover_face_id=cover, updated_at=func.now())
    )
    await session.commit()

    # 3. Mirror person_id into Qdrant payload for fast neighbour lookup later.
    settings = get_settings()
    client = get_qdrant()
    try:
        await client.set_payload(
            collection_name=settings.qdrant_face_collection,
            payload={"person_id": str(person_id)},
            points=[str(fid) for fid in face_ids],
        )
    except Exception:  # noqa: BLE001
        # Non-fatal: payload sync can drift, the next worker pass will fix it
        # because we always re-search via Qdrant anyway.
        pass


async def recluster_user_faces(session: AsyncSession, *, user_id: uuid.UUID) -> int:
    """Rebuild all person clusters for a user from scratch.

    Unlike the incremental assignment (which only links a new face to the
    DIRECT neighbours of one seed), this performs a batch agglomerative
    clustering over the full set of the user's faces using a union-find over
    the pairwise cosine-similarity graph. Transitively connected faces
    (A~B, B~C but A not~ C) end up in the same cluster, which is exactly what
    fixes the "one person split into several clusters" situation.

    Returns the number of person clusters produced.
    """
    settings = get_settings()
    client = get_qdrant()
    threshold = settings.face_match_threshold

    from sqlalchemy import delete as _delete  # local import to avoid top churn

    # 1. SOURCE OF TRUTH = the faces table. Load the user's real faces first;
    # the DB is authoritative, Qdrant is only a vector index that can drift.
    db_rows = (
        await session.execute(
            select(Face.id, Face.file_id).where(Face.user_id == user_id)
        )
    ).all()
    db_face_ids = {row[0] for row in db_rows}
    db_file_of: dict[uuid.UUID, str] = {row[0]: str(row[1]) for row in db_rows}

    # 2. Pull vectors from Qdrant, but keep ONLY those that correspond to a
    # real DB face. Vectors for faces that no longer exist in the DB are
    # collected for cleanup so they can never spawn a ghost person again.
    vec_of: dict[uuid.UUID, list[float]] = {}
    orphan_qdrant_ids: list[str] = []

    offset = None
    while True:
        points, offset = await client.scroll(
            collection_name=settings.qdrant_face_collection,
            scroll_filter=qm.Filter(
                must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=str(user_id)))]
            ),
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for p in points:
            payload = p.payload or {}
            try:
                fid = uuid.UUID(str(payload.get("face_id") or p.id))
            except (TypeError, ValueError):
                continue
            if fid not in db_face_ids:
                orphan_qdrant_ids.append(str(p.id))  # stale point — schedule cleanup
                continue
            if p.vector is None:
                continue
            vec_of[fid] = list(p.vector)
        if offset is None:
            break

    # 3. Reset existing clustering for the user.
    await session.execute(
        update(Face).where(Face.user_id == user_id).values(person_id=None)
    )
    await session.execute(_delete(Person).where(Person.user_id == user_id))
    await session.commit()

    # 4. Prune stale Qdrant points that have no DB face behind them.
    if orphan_qdrant_ids:
        try:
            await client.delete(
                collection_name=settings.qdrant_face_collection,
                points_selector=qm.PointIdsList(points=orphan_qdrant_ids),
            )
        except Exception:  # noqa: BLE001
            pass

    # Build the working set: only DB faces that actually have a vector.
    face_ids: list[uuid.UUID] = [fid for fid in db_face_ids if fid in vec_of]
    file_ids: list[str] = [db_file_of[fid] for fid in face_ids]
    vectors: list[list[float]] = [vec_of[fid] for fid in face_ids]
    n = len(face_ids)

    if n == 0:
        return 0

    # 3. Union-find over the cosine-similarity graph.
    mat = np.asarray(vectors, dtype=np.float32)
    # Vectors are already L2-normalised; cosine sim = dot product.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sims = mat @ mat.T  # (n, n)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= threshold:
                union(i, j)

    # 4. Group faces by component.
    components: dict[int, list[int]] = {}
    for idx in range(n):
        components.setdefault(find(idx), []).append(idx)

    # 5. Materialise clusters that meet the source threshold.
    clusters_created = 0
    qdrant_payload_updates: list[tuple[str, str | None]] = []

    for members in components.values():
        distinct_files = {file_ids[i] for i in members if file_ids[i] not in (None, "None")}
        if len(distinct_files) < settings.min_sources_for_person:
            # Stays a set of orphans.
            for i in members:
                qdrant_payload_updates.append((str(face_ids[i]), None))
            continue

        person = Person(user_id=user_id, face_count=len(members))
        session.add(person)
        await session.flush()

        member_face_ids = [face_ids[i] for i in members]
        await session.execute(
            update(Face).where(Face.id.in_(member_face_ids)).values(person_id=person.id)
        )
        # Cover = highest-quality face in the cluster.
        cover = (
            await session.execute(
                select(Face.id)
                .where(Face.person_id == person.id)
                .order_by(Face.quality.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        await session.execute(
            update(Person).where(Person.id == person.id).values(cover_face_id=cover)
        )
        clusters_created += 1
        for fid in member_face_ids:
            qdrant_payload_updates.append((str(fid), str(person.id)))

    await session.commit()

    # 6. Sync person_id back into Qdrant payloads.
    for fid_str, pid_str in qdrant_payload_updates:
        try:
            await client.set_payload(
                collection_name=settings.qdrant_face_collection,
                payload={"person_id": pid_str},
                points=[fid_str],
            )
        except Exception:  # noqa: BLE001
            pass

    return clusters_created
