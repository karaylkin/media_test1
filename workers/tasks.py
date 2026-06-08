"""Background tasks executed by the ARQ worker."""
from __future__ import annotations

import io
import logging
import uuid

from PIL import Image, UnidentifiedImageError
from sqlalchemy import update

import io
import os
import tempfile
from pathlib import Path

from PIL import Image as PILImage

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.core.qdrant_client import get_qdrant
from app.core.storage import get_storage
from app.models.face import Face
from app.models.file import File
from app.services.clip_service import CLIPService
from app.services.exif_service import extract_exif
from app.services.face_service import FaceService, crop_face
from app.services.geocoding_service import GeocodingService
from app.services.person_service import assign_or_quarantine
from app.services.tag_service import upsert_tag
from app.services import video_service

from qdrant_client.http import models as qm

logger = logging.getLogger("media-cloud.worker")


async def _patch_file(file_id: uuid.UUID, **values) -> None:
    async with SessionLocal() as session:
        await session.execute(update(File).where(File.id == file_id).values(**values))
        await session.commit()


async def _set_status(
    file_id: uuid.UUID,
    *,
    status: str,
    error: str | None = None,
) -> None:
    values: dict[str, object] = {"processing_status": status}
    if error is not None:
        values["processing_error"] = error
    await _patch_file(file_id, **values)


def _downscale_for_ml(pil: "Image.Image") -> "Image.Image":
    """Return an RGB copy no larger than worker_image_max_side on the long edge.

    The ML models resize internally anyway, so feeding a 12 MP image gains
    nothing but costs decode/resize/memory. Capping the long edge keeps faces
    detectable while trimming per-step overhead. Set the setting to 0 to skip.
    """
    img = pil.convert("RGB") if pil.mode != "RGB" else pil
    max_side = get_settings().worker_image_max_side
    if max_side and max(img.size) > max_side:
        ratio = max_side / float(max(img.size))
        new_size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
        img = img.resize(new_size, Image.LANCZOS)
    return img


async def process_file(ctx: dict, file_id: str) -> str:
    """Pipeline for a single uploaded file.

    Stage 2  — extract image dimensions.
    Stage 3  — extract EXIF (date, GPS) and reverse-geocode the location.
    Later stages: CLIP embedding, face detection, video pipeline.
    """
    fid = uuid.UUID(file_id)
    logger.info("process_file start id=%s", fid)
    await _set_status(fid, status="processing")

    async with SessionLocal() as session:
        record = await session.get(File, fid)
    if record is None:
        logger.warning("process_file: file %s gone before worker picked it up", fid)
        return "missing"

    if record.kind == "video":
        return await _process_video(record)

    # 1. Download bytes from MinIO.
    storage = get_storage()
    try:
        raw = storage.get_object_bytes(record.storage_key)
    except Exception as exc:  # noqa: BLE001
        logger.exception("process_file: storage error for %s", fid)
        await _set_status(fid, status="processing", error=f"storage: {exc}")
        raise

    # 2. Decode ONCE. Keep original dimensions for metadata, but build a
    # downscaled RGB copy reused by both CLIP and the face detector — this
    # avoids decoding the JPEG three times and shrinks per-step overhead.
    try:
        pil_orig = Image.open(io.BytesIO(raw))
        pil_orig.load()
        width, height = pil_orig.size
    except UnidentifiedImageError as exc:
        await _set_status(fid, status="failed", error=f"unrecognised image: {exc}")
        logger.warning("process_file: cannot decode image %s", fid)
        return "failed"
    except Exception as exc:  # noqa: BLE001
        logger.exception("process_file: PIL error for %s", fid)
        await _set_status(fid, status="processing", error=f"pillow: {exc}")
        raise

    pil_proc = _downscale_for_ml(pil_orig)
    await _patch_file(fid, width=width, height=height)

    # 3. EXIF — date and GPS. Best-effort, never blocks the pipeline.
    exif = extract_exif(raw)
    file_patch: dict[str, object] = {}
    if exif.taken_at is not None:
        file_patch["taken_at"] = exif.taken_at
    if exif.has_gps:
        file_patch["geo_lat"] = exif.lat
        file_patch["geo_lng"] = exif.lng
    if file_patch:
        await _patch_file(fid, **file_patch)

    # 4. Year tag from taken_at.
    if exif.taken_at is not None:
        async with SessionLocal() as session:
            await upsert_tag(
                session,
                file_id=fid,
                kind="year",
                value=str(exif.taken_at.year),
            )

    # 5. Location tag via Yandex (cached). Disabled if no API key configured.
    if exif.has_gps:
        service = GeocodingService()
        try:
            geo = await service.reverse_geocode(exif.lat, exif.lng)
        except Exception as exc:  # noqa: BLE001
            logger.warning("process_file: geocoding error for %s: %s", fid, exc)
            geo = None
        finally:
            await service.close()

        if geo and geo.city:
            async with SessionLocal() as session:
                await upsert_tag(
                    session,
                    file_id=fid,
                    kind="location",
                    value=geo.city,
                )

    # 6. CLIP — image embedding + zero-shot type classification.
    type_label: str | None = None
    try:
        clip = CLIPService.instance()
        image_embedding = clip.encode_image(pil_proc)

        # Upsert into Qdrant. Failure here is non-fatal.
        settings = get_settings()
        try:
            qclient = get_qdrant()
            await qclient.upsert(
                collection_name=settings.qdrant_image_collection,
                points=[
                    qm.PointStruct(
                        id=str(fid),
                        vector=image_embedding.tolist(),
                        payload={
                            "file_id": str(fid),
                            "user_id": str(record.user_id),
                            "kind": "photo",
                        },
                    )
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qdrant upsert failed for %s: %s", fid, exc)

        classification = clip.classify_type(image_embedding)
        if classification is not None:
            type_label = classification.label
            async with SessionLocal() as session:
                await upsert_tag(
                    session,
                    file_id=fid,
                    kind="type",
                    value=type_label,
                    confidence=classification.confidence,
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning("CLIP step failed for %s: %s", fid, exc)

    # 7. Face detection + embedding + person quarantine logic.
    try:
        face_service = FaceService.instance()
        detected = face_service.detect_and_embed(pil_proc)
        if detected:
            logger.info("process_file %s: %d quality face(s) detected", fid, len(detected))
        await _process_faces(
            file_id=fid,
            user_id=record.user_id,
            pil_image=pil_proc,
            detected=detected,
        )
    except Exception as exc:  # noqa: BLE001 — face step is non-fatal
        logger.warning("Face step failed for %s: %s", fid, exc)

    await _set_status(fid, status="ready", error=None)
    logger.info(
        "process_file ready id=%s w=%d h=%d gps=%s taken=%s type=%s",
        fid,
        width,
        height,
        exif.has_gps,
        exif.taken_at,
        type_label,
    )
    return "ready"


async def _process_faces(
    *,
    file_id: uuid.UUID,
    user_id: uuid.UUID,
    pil_image,
    detected,
    frame_timestamp: float | None = None,
) -> None:
    """For each quality face: store crop, persist row, upsert into Qdrant,
    then run the quarantine assignment. `frame_timestamp` is only set for
    faces extracted from a video keyframe."""
    if not detected:
        return
    settings = get_settings()
    storage = get_storage()
    qclient = get_qdrant()

    for face in detected:
        face_id = uuid.uuid4()
        # 1. Crop & upload to MinIO
        try:
            crop_bytes = crop_face(pil_image, face.bbox)
            crop_key = f"{user_id}/faces/{face_id}.jpg"
            storage.put_bytes(crop_key, crop_bytes, content_type="image/jpeg")
        except Exception as exc:  # noqa: BLE001
            logger.warning("crop upload failed for %s: %s", face_id, exc)
            continue

        # 2. Insert Face row (person_id=NULL for now)
        x, y, w, h = face.bbox
        async with SessionLocal() as session:
            session.add(
                Face(
                    id=face_id,
                    file_id=file_id,
                    user_id=user_id,
                    person_id=None,
                    bbox={"x": x, "y": y, "w": w, "h": h},
                    quality=face.quality,
                    crop_key=crop_key,
                    frame_timestamp=frame_timestamp,
                )
            )
            await session.commit()

        # 3. Upsert embedding into Qdrant
        try:
            await qclient.upsert(
                collection_name=settings.qdrant_face_collection,
                points=[
                    qm.PointStruct(
                        id=str(face_id),
                        vector=face.embedding.tolist(),
                        payload={
                            "face_id": str(face_id),
                            "file_id": str(file_id),
                            "user_id": str(user_id),
                            "person_id": None,
                        },
                    )
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qdrant face upsert failed for %s: %s", face_id, exc)
            continue

        # 4. Assign to a person or quarantine
        async with SessionLocal() as session:
            await assign_or_quarantine(
                session,
                user_id=user_id,
                file_id=file_id,
                new_face_id=face_id,
                embedding=face.embedding,
            )


async def _process_video(record: File) -> str:
    """Video pipeline: ffprobe metadata, faststart-optimised copy, thumbnail,
    keyframes through CLIP + face detector. All ML failures are non-fatal —
    a video that we can't analyse still goes ready with at least metadata."""
    fid = record.id
    storage = get_storage()
    settings = get_settings()

    type_tag_value = "video"
    tmp_dir = Path(tempfile.mkdtemp(prefix="mc_video_"))
    local_path = tmp_dir / f"{fid}.bin"
    faststart_path = tmp_dir / f"{fid}_fs.mp4"
    thumb_path = tmp_dir / f"{fid}_thumb.jpg"

    try:
        # 1. Download original to a temp file (videos are too big for RAM).
        try:
            storage.download_to_path(record.storage_key, str(local_path))
        except Exception as exc:  # noqa: BLE001
            logger.exception("video download failed for %s", fid)
            await _set_status(fid, status="failed", error=f"storage: {exc}")
            return "failed"

        # 2. Metadata.
        metadata = await video_service.extract_metadata(local_path)
        patch: dict[str, object] = {}
        if metadata.duration is not None:
            patch["duration"] = metadata.duration
        if metadata.width is not None:
            patch["width"] = metadata.width
        if metadata.height is not None:
            patch["height"] = metadata.height
        if metadata.taken_at is not None:
            patch["taken_at"] = metadata.taken_at
        if metadata.geo_lat is not None and metadata.geo_lng is not None:
            patch["geo_lat"] = metadata.geo_lat
            patch["geo_lng"] = metadata.geo_lng
        if patch:
            await _patch_file(fid, **patch)

        # 3. Faststart — rewrite MP4 so playback starts instantly in browsers.
        # Replace the original blob in MinIO. If we can't, keep the original.
        if record.mime_type in ("video/mp4", "video/quicktime"):
            ok = await video_service.apply_faststart(local_path, faststart_path)
            if ok:
                try:
                    storage.upload_file(
                        record.storage_key,
                        str(faststart_path),
                        content_type=record.mime_type,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("faststart re-upload failed for %s: %s", fid, exc)

        # 4. Thumbnail.
        ok_thumb = await video_service.generate_thumbnail(local_path, thumb_path)
        thumbnail_key = None
        if ok_thumb:
            thumbnail_key = f"{record.user_id}/{fid}_thumb.jpg"
            try:
                storage.upload_file(thumbnail_key, str(thumb_path), content_type="image/jpeg")
                await _patch_file(fid, thumbnail_key=thumbnail_key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("thumbnail upload failed for %s: %s", fid, exc)

        # 5. Year tag from taken_at.
        if metadata.taken_at is not None:
            async with SessionLocal() as session:
                await upsert_tag(
                    session, file_id=fid, kind="year", value=str(metadata.taken_at.year)
                )

        # 6. Location via 2GIS (same path as photos).
        if metadata.geo_lat is not None and metadata.geo_lng is not None:
            svc = GeocodingService()
            try:
                geo = await svc.reverse_geocode(metadata.geo_lat, metadata.geo_lng)
            except Exception as exc:  # noqa: BLE001
                logger.warning("video geocoding failed for %s: %s", fid, exc)
                geo = None
            finally:
                await svc.close()
            if geo and geo.city:
                async with SessionLocal() as session:
                    await upsert_tag(
                        session, file_id=fid, kind="location", value=geo.city
                    )

        # 7. Type tag — videos are always 'video', no zero-shot needed.
        async with SessionLocal() as session:
            await upsert_tag(session, file_id=fid, kind="type", value=type_tag_value)

        # 8. Keyframes → CLIP + faces. Non-fatal: if it crashes, video still
        # reaches "ready" with metadata.
        try:
            frames = await video_service.extract_keyframes(
                local_path, duration=metadata.duration
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("keyframe extraction failed for %s: %s", fid, exc)
            frames = []

        if frames:
            await _process_video_keyframes(record=record, frames=frames)

        await _set_status(fid, status="ready", error=None)
        logger.info(
            "process_file ready id=%s VIDEO duration=%.1f frames=%d gps=%s taken=%s",
            fid,
            metadata.duration or 0.0,
            len(frames),
            metadata.geo_lat is not None,
            metadata.taken_at,
        )
        return "ready"
    finally:
        # Always clean up temp files.
        try:
            for p in (local_path, faststart_path, thumb_path):
                if p.exists():
                    p.unlink()
            if tmp_dir.exists():
                tmp_dir.rmdir()
        except OSError:
            pass


async def _process_video_keyframes(
    *,
    record: File,
    frames: list,
) -> None:
    """For each keyframe: CLIP embedding into image_embeddings (with
    frame_timestamp payload), face detection into faces table + Qdrant."""
    settings = get_settings()
    qclient = get_qdrant()

    clip = None
    face_service = None
    try:
        clip = CLIPService.instance()
    except Exception as exc:  # noqa: BLE001
        logger.warning("CLIP unavailable for video %s: %s", record.id, exc)
    try:
        face_service = FaceService.instance()
    except Exception as exc:  # noqa: BLE001
        logger.warning("FaceService unavailable for video %s: %s", record.id, exc)

    for frame in frames:
        ts = float(frame.timestamp)
        pil_frame = frame.image

        # CLIP embedding for this frame
        if clip is not None:
            try:
                emb = clip.encode_image(pil_frame)
                # Use a deterministic point id derived from file_id + ts.
                # Qdrant accepts UUIDs and integers; uuid5 keeps it stable.
                import uuid as _uuid

                point_id = str(
                    _uuid.uuid5(_uuid.NAMESPACE_OID, f"{record.id}:{ts:.3f}")
                )
                await qclient.upsert(
                    collection_name=settings.qdrant_image_collection,
                    points=[
                        qm.PointStruct(
                            id=point_id,
                            vector=emb.tolist(),
                            payload={
                                "file_id": str(record.id),
                                "user_id": str(record.user_id),
                                "kind": "video",
                                "frame_timestamp": ts,
                            },
                        )
                    ],
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "CLIP upsert failed for video %s frame %.2f: %s",
                    record.id, ts, exc,
                )

        # Faces for this frame
        if face_service is not None:
            try:
                detected = face_service.detect_and_embed(pil_frame)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Face detect failed for video %s frame %.2f: %s",
                    record.id, ts, exc,
                )
                detected = []
            if detected:
                await _process_faces(
                    file_id=record.id,
                    user_id=record.user_id,
                    pil_image=pil_frame,
                    detected=detected,
                    frame_timestamp=ts,
                )


async def on_job_fail(ctx: dict, exc: BaseException) -> None:
    """Called by ARQ when a job exhausts retries — mark file as failed."""
    args = ctx.get("args") or ()
    if not args:
        return
    try:
        fid = uuid.UUID(args[0])
    except (ValueError, TypeError):
        return
    logger.error("Job permanently failed for file %s: %s", fid, exc)
    await _set_status(fid, status="failed", error=str(exc)[:1000])
