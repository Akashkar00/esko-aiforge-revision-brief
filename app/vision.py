"""Optional LLM vision labelling of logo / mark elements (additive; {} when unavailable)."""
from __future__ import annotations

import logging
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from app.llm import call_structured
from app.models_artwork import ArtworkModel

log = logging.getLogger(__name__)

MIN_LABEL_CONFIDENCE = 0.6  # labels below this are ignored (the logo stays "unlabelled")

SYSTEM = (
    "You label small graphic marks cropped from a food-packaging carton proof. Identify what the mark is "
    "(e.g. 'Dancing Fish brand logo', 'Certified Vegan (vegan.org) mark', 'USDA Organic seal', "
    "'How2Recycle / recyclable paperboard mark', 'Packaging powered by Esko'). If you cannot tell, say "
    "'unidentified mark'. Say whether it is a regulatory or certification mark (organic, vegan, recycling, "
    "nutrition or safety marks). Never invent text you cannot see."
)


class LogoLabel(BaseModel):
    label: str
    is_regulatory_or_certification_mark: bool
    confidence: float


def _crop_png(pdf_path: str | Path, bbox, dpi: int = 200) -> bytes | None:
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            clip = pymupdf.Rect(bbox) + (-2, -2, 2, 2)
            clip &= doc[0].rect
            if clip.is_empty:
                return None
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=clip)
            return pix.tobytes("png")
    except Exception as e:  # pragma: no cover - defensive
        log.warning("logo crop failed: %s", e)
        return None


def label_logos_full(pdf_path: str | Path, artwork: ArtworkModel,
                     min_confidence: float = MIN_LABEL_CONFIDENCE) -> dict[str, LogoLabel]:
    """element_id -> LogoLabel, only labels with confidence >= min_confidence."""
    out: dict[str, LogoLabel] = {}
    for el in artwork.elements:
        if el.kind != "logo":
            continue
        png = _crop_png(pdf_path, el.bbox)
        if png is None:
            continue
        res = call_structured(SYSTEM, "Label this mark.", LogoLabel, images=[png],
                              cache_key_extra=f"logo:{el.id}:{[round(v) for v in el.bbox]}")
        if res is not None and res.confidence >= min_confidence:
            out[el.id] = res
    return out


def label_logos(pdf_path: str | Path, artwork: ArtworkModel) -> dict[str, str]:
    """element_id -> label; {} when the LLM is unavailable."""
    return {k: v.label for k, v in label_logos_full(pdf_path, artwork).items()}
