"""CLIP wrapper used by the ARQ worker and by search endpoints.

We rely on the sentence-transformers project for two reasons:
1. Their `clip-ViT-B-32-multilingual-v1` aligns a multilingual text encoder with
   the OpenAI image encoder — so Russian queries land in the same space as
   image embeddings without translating anything.
2. The library handles model caching to disk automatically (mounted as
   /root/.cache/huggingface volume in docker-compose).

The classifier is "zero-shot": no training, just cosine similarity between an
image embedding and a small set of textual class anchors.
"""
from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger("media-cloud.clip")


TYPE_ETALONS: dict[str, str] = {
    "обычная фотография людей, природы или предметов": "photo",
    "скриншот экрана компьютера или мобильного телефона": "screenshot",
    "фотография чека, квитанции или счёта": "receipt",
    "скан или фотография документа, паспорта или страницы текста": "document",
}


@dataclass
class TypeClassification:
    label: str
    confidence: float


def decide_type(
    sims: dict[str, float], *, threshold: float, margin: float
) -> TypeClassification:
    """Decide the image type from per-class cosine similarities.

    Key idea: `photo` is the DEFAULT. A special class (receipt / document /
    screenshot) is assigned only if it both clears the absolute `threshold`
    AND beats `photo` by at least `margin`. Otherwise the image is a photo.

    This stops ordinary photos that merely contain text or a rectangular
    object (a person holding a sign, a framed portrait) from being mislabelled
    as a receipt/document — they only barely beat the generic `photo` anchor,
    not by a clear margin, so they stay photos. A real receipt, being visually
    very distinctive, clears the margin easily.
    """
    photo_sim = sims.get("photo", 0.0)
    specials = {label: s for label, s in sims.items() if label != "photo"}
    if specials:
        best_label, best_sim = max(specials.items(), key=lambda kv: kv[1])
        if best_sim >= threshold and best_sim >= photo_sim + margin:
            return TypeClassification(label=best_label, confidence=best_sim)
    return TypeClassification(label="photo", confidence=photo_sim)


def _l2_normalise(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


class CLIPService:
    """Loads CLIP once and exposes encode + classification helpers."""

    _instance: "CLIPService | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        # Lazy import — sentence_transformers pulls in torch (~600 MB), so we
        # only load it on real model construction, not when the module is
        # imported by tests that mock CLIPService away.
        from sentence_transformers import SentenceTransformer

        settings = get_settings()
        logger.info("Loading CLIP text model %s", settings.clip_model_name)
        self.text_model = SentenceTransformer(settings.clip_model_name)
        logger.info("Loading CLIP image model %s", settings.clip_image_model_name)
        self.image_model = SentenceTransformer(settings.clip_image_model_name)
        self.threshold = settings.clip_type_threshold
        self.type_margin = settings.clip_type_margin
        self.type_etalons = self._compute_type_etalons()
        logger.info("CLIP service ready (%d type anchors)", len(self.type_etalons))

    @classmethod
    def instance(cls) -> "CLIPService":
        """Process-wide singleton, thread-safe."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------ encode
    def encode_image(self, image: Image.Image | bytes) -> np.ndarray:
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        elif image.mode != "RGB":
            image = image.convert("RGB")
        vec = self.image_model.encode(image, convert_to_numpy=True, show_progress_bar=False)
        return _l2_normalise(np.asarray(vec, dtype=np.float32))

    def encode_text(self, text: str) -> np.ndarray:
        vec = self.text_model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return _l2_normalise(np.asarray(vec, dtype=np.float32))

    # ---------------------------------------------------------------- classify
    def _compute_type_etalons(self) -> dict[str, np.ndarray]:
        return {label: self.encode_text(prompt) for prompt, label in TYPE_ETALONS.items()}

    def classify_type(self, image_embedding: np.ndarray) -> TypeClassification:
        """Classify the image type. `photo` is the default; a special class wins
        only with a clear margin over photo (see decide_type). Always returns a
        result (never None) — every image gets at least a `photo` tag."""
        sims = {
            label: float(np.dot(image_embedding, anchor))
            for label, anchor in self.type_etalons.items()
        }
        return decide_type(sims, threshold=self.threshold, margin=self.type_margin)
