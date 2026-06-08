"""InsightFace wrapper: detect faces, compute ArcFace embeddings, cut crops.

Loads the `buffalo_l` pack on first use (cached in /root/.insightface). Runs
entirely on CPU through ONNX Runtime — no GPU required.
"""
from __future__ import annotations

import io
import logging
import math
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger("media-cloud.face")


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]   # (x, y, w, h) — top-left + size
    embedding: np.ndarray              # L2-normalised, length 512
    det_score: float                   # detector confidence 0..1
    quality: float                     # composite score for "best face" selection


def _l2_normalise(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return (vec / norm).astype(np.float32)


def _compute_quality(
    *,
    bbox_w: int,
    bbox_h: int,
    image_w: int,
    image_h: int,
    det_score: float,
) -> float:
    """Bigger, sharper, more confident face → higher quality.

    quality = sqrt(face_area / image_area) * det_score
    """
    if image_w <= 0 or image_h <= 0:
        return 0.0
    ratio = math.sqrt((bbox_w * bbox_h) / (image_w * image_h))
    return float(min(1.0, ratio) * det_score)


class FaceService:
    """Singleton wrapper around insightface.app.FaceAnalysis."""

    _instance: "FaceService | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        # Lazy import — insightface pulls in onnxruntime + opencv which is
        # heavy and we don't want to require it in unit tests that mock the
        # service away.
        from insightface.app import FaceAnalysis

        settings = get_settings()
        logger.info("Loading InsightFace pack %s", settings.face_model_pack)
        self.app = FaceAnalysis(
            name=settings.face_model_pack,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],  # skip gender/age
        )
        # det_size — input resolution for detector. Higher = better recall on
        # small faces but slower. 640 is the standard; 480/320 are faster.
        det = int(settings.face_det_size)
        self.app.prepare(ctx_id=-1, det_size=(det, det))

        self.min_bbox_size = settings.face_min_bbox_size
        self.min_det_score = settings.face_min_det_score
        logger.info(
            "FaceService ready (min_bbox=%d, min_det_score=%.2f)",
            self.min_bbox_size,
            self.min_det_score,
        )

    @classmethod
    def instance(cls) -> "FaceService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def detect_and_embed(self, image: Image.Image | bytes) -> list[DetectedFace]:
        """Return a list of usable faces from the given image.

        Faces below the quality thresholds are filtered out — they would
        only pollute the person index.
        """
        if isinstance(image, bytes):
            pil = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            pil = image.convert("RGB") if image.mode != "RGB" else image

        # InsightFace expects BGR uint8 numpy array (OpenCV convention).
        rgb = np.asarray(pil, dtype=np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        h, w = bgr.shape[:2]

        try:
            raw_faces = self.app.get(bgr)
        except Exception as exc:  # noqa: BLE001
            logger.warning("InsightFace inference failed: %s", exc)
            return []

        results: list[DetectedFace] = []
        for face in raw_faces:
            det_score = float(getattr(face, "det_score", 0.0))
            if det_score < self.min_det_score:
                continue

            # bbox is [x1, y1, x2, y2]
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            bw = max(0, x2 - x1)
            bh = max(0, y2 - y1)
            if bw < self.min_bbox_size or bh < self.min_bbox_size:
                continue

            emb = np.asarray(face.normed_embedding, dtype=np.float32)
            if emb.size != 512:
                emb = _l2_normalise(np.asarray(face.embedding, dtype=np.float32))

            quality = _compute_quality(
                bbox_w=bw, bbox_h=bh, image_w=w, image_h=h, det_score=det_score
            )
            results.append(
                DetectedFace(
                    bbox=(x1, y1, bw, bh),
                    embedding=emb,
                    det_score=det_score,
                    quality=quality,
                )
            )
        return results


def crop_face(
    image: Image.Image | bytes,
    bbox: tuple[int, int, int, int],
    *,
    pad_ratio: float = 0.2,
    output_size: tuple[int, int] = (200, 200),
) -> bytes:
    """Crop a face by bbox with padding, resize, return JPEG bytes."""
    if isinstance(image, bytes):
        pil = Image.open(io.BytesIO(image)).convert("RGB")
    else:
        pil = image.convert("RGB") if image.mode != "RGB" else image

    x, y, w, h = bbox
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(pil.width, x + w + pad_x)
    bottom = min(pil.height, y + h + pad_y)

    crop = pil.crop((left, top, right, bottom))
    crop = crop.resize(output_size, Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    return buf.getvalue()
