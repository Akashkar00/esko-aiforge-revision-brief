"""Pydantic models for the parsed artwork (Phase 1a)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points (top-left origin)


class ArtworkLine(BaseModel):
    """One printed line of an element: text plus its own bbox (for sub-element locating)."""

    text: str
    bbox: BBox


class ArtworkElement(BaseModel):
    id: str  # stable within one parse, e.g. "el_017" (occluded: "oc_001")
    text: str  # normalized single-spaced text of the whole block
    kind: Literal["text", "barcode", "logo", "image"]
    # ingredients|allergen|dietary|net_quantity|marketing_copy|nutrition_facts|
    # nutrition_facts_hidden|fop_icons|claim_badge|storage|brand|product_name|tagline|
    # certification|barcode|producer|net_quantity_candidate|other
    role: str
    panel: str  # human panel name, e.g. "Back panel"
    bbox: BBox
    font: str | None = None
    size: float | None = None
    layer: str | None = None
    visible: bool = True  # False if covered by a later-painted opaque fill
    lines: list[ArtworkLine] = Field(default_factory=list)


class Panel(BaseModel):
    name: str
    bbox: BBox
    is_pdp: bool = False


class ArtworkModel(BaseModel):
    source: str
    page_size: tuple[float, float]
    panels: list[Panel]
    elements: list[ArtworkElement]
    occluded_text: list[ArtworkElement] = Field(default_factory=list)
    # parser fallbacks / ambiguities (no DESIGN layer, unlabelled panels, several net-qty candidates...)
    warnings: list[str] = Field(default_factory=list)
