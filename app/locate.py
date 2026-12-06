"""Locate text on the artwork: rects + a human location string. Never guesses."""
from __future__ import annotations

import os

from app.artwork import find_text_ex
from app.models_artwork import ArtworkElement, ArtworkModel, BBox

NOT_FOUND = "Not found on artwork"

ROLE_LABEL = {
    "ingredients": "ingredient list",
    "allergen": "allergen statement",
    "dietary": "dietary statement",
    "net_quantity": "net quantity",
    "marketing_copy": "marketing copy",
    "nutrition_facts": "Nutrition Facts panel",
    "nutrition_facts_hidden": "hidden (occluded) nutrition table",
    "fop_icons": "front-of-pack %RI icons",
    "claim_badge": "claim badge",
    "storage": "storage instructions",
    "brand": "brand name",
    "product_name": "product name",
    "tagline": "tagline",
    "certification": "certification statement",
    "barcode": "barcode",
    "producer": "producer lockup",
    "other": "text",
}


def role_label(el: ArtworkElement) -> str:
    if el.kind == "logo":
        return "logo / mark"
    if el.kind == "image":
        return "image"
    return ROLE_LABEL.get(el.role, el.role.replace("_", " "))


def _overlap_frac(a: BBox, b: BBox) -> float:
    """Fraction of rect a covered by rect b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return ix * iy / area


def _lines_hit(el: ArtworkElement, rects: list[BBox]) -> list[int]:
    """1-based line numbers of `el` touched by any rect."""
    hit = set()
    for r in rects:
        for i, ln in enumerate(el.lines, 1):
            if _overlap_frac(tuple(r), tuple(ln.bbox)) >= 0.4:
                hit.add(i)
    return sorted(hit)


def _fmt_lines(nums: list[int], total: int) -> str:
    if not nums or total <= 1:
        return ""
    if len(nums) == total and total > 1:
        return f"lines 1–{total}"
    if len(nums) == 1:
        return f"line {nums[0]}"
    if nums == list(range(nums[0], nums[-1] + 1)):
        return f"lines {nums[0]}–{nums[-1]}"
    return "lines " + ", ".join(str(n) for n in nums)


def element_location(el: ArtworkElement, rects: list[BBox] | None = None) -> str:
    where = role_label(el)
    if rects and el.lines:
        ln = _fmt_lines(_lines_hit(el, rects), len(el.lines))
        if ln:
            where += f", {ln}"
    return f"{el.panel} — {where}"


def locate_element(el: ArtworkElement) -> tuple[list[BBox], str]:
    """Whole-element rect + location (used for barcodes, logos, whole blocks)."""
    return [tuple(el.bbox)], element_location(el)


_CACHE: dict[int, tuple[ArtworkModel, dict[str, dict]]] = {}
_BY_FP: dict[int, dict[str, dict]] = {}


def _fingerprint(artwork: ArtworkModel) -> int:
    try:
        mtime = os.path.getmtime(artwork.source)
    except OSError:
        mtime = 0.0
    return hash((artwork.source, mtime, tuple((e.id, e.text, tuple(e.bbox), e.role, e.panel, e.visible)
                                              for e in artwork.elements)))


def locate_ex(artwork: ArtworkModel, text: str) -> dict:
    """Richer locate (see _locate_ex), memoised per artwork CONTENT: find_text_ex re-reads the PDF on
    every call, which is slow, and the same sample artwork is analysed many times per session."""
    ent = _CACHE.get(id(artwork))
    if ent is None or ent[0] is not artwork:
        if len(_CACHE) >= 8:
            _CACHE.pop(next(iter(_CACHE)))
        if len(_BY_FP) >= 16:
            _BY_FP.pop(next(iter(_BY_FP)))
        ent = _CACHE[id(artwork)] = (artwork, _BY_FP.setdefault(_fingerprint(artwork), {}))
    key = text or ""
    if key not in ent[1]:
        ent[1][key] = _locate_ex(artwork, text)
    return ent[1][key]


def _locate_ex(artwork: ArtworkModel, text: str) -> dict:
    """Richer locate: {rects, loc, el, span, exact, score, hits}. `span` is the text the matcher
    actually found on the artwork (the located piece, joined across lines), NOT the whole element
    text. Empty/unknown -> rects [] , loc NOT_FOUND, el None, span ''."""
    miss = {"rects": [], "loc": NOT_FOUND, "el": None, "span": "", "exact": False, "score": 0.0,
            "hits": []}
    if not text or not text.strip():
        return miss
    hits = find_text_ex(artwork, text)
    if not hits:
        return miss
    rects = [tuple(h["bbox"]) for h in hits]
    els = {e.id: e for e in artwork.elements}
    by_el: dict[str, list[dict]] = {}
    for h in hits:
        if h["element_id"] in els:
            by_el.setdefault(h["element_id"], []).append(h)
    if not by_el:
        return {**miss, "rects": rects, "loc": NOT_FOUND + " (rects without element attribution)",
                "hits": hits}
    main_id = max(by_el, key=lambda k: len(by_el[k]))
    parts = [element_location(els[i], [tuple(h["bbox"]) for h in hs]) for i, hs in by_el.items()]
    main = by_el[main_id]
    span = " ".join(h["matched_text"] for h in main).strip()
    return {"rects": rects, "loc": "; ".join(dict.fromkeys(parts)), "el": els[main_id], "span": span,
            "exact": all(h["exact"] for h in hits), "score": min(h["score"] for h in hits),
            "hits": hits}


def locate_all(artwork: ArtworkModel, text: str) -> list[tuple[list[BBox], str, ArtworkElement, str]]:
    """Every printed occurrence of `text`, one entry per element (panel order): (rects, location,
    element, located span). [] if absent. Use it when a change applies to each copy on the pack."""
    r = locate_ex(artwork, text)
    els = {e.id: e for e in artwork.elements}
    by_el: dict[str, list[dict]] = {}
    for h in r["hits"]:
        if h["element_id"] in els and els[h["element_id"]].visible:
            by_el.setdefault(h["element_id"], []).append(h)
    order = {e.id: i for i, e in enumerate(artwork.elements)}
    out = []
    for eid in sorted(by_el, key=lambda k: order[k]):
        hs = by_el[eid]
        rects = [tuple(h["bbox"]) for h in hs]
        out.append((rects, element_location(els[eid], rects), els[eid],
                    " ".join(h["matched_text"] for h in hs).strip()))
    return out


def locate(artwork: ArtworkModel, text: str) -> tuple[list[BBox], str, ArtworkElement | None]:
    """(rects, location_str, element|None). ([], "Not found on artwork", None) if absent."""
    r = locate_ex(artwork, text)
    return r["rects"], r["loc"], r["el"]


def position_hint(bbox: BBox, panel_bbox: BBox | None) -> str:
    """'lower-centre', 'upper-left' ... of a bbox inside its panel ('' if the panel is unknown)."""
    if not panel_bbox:
        return ""
    pw, ph = panel_bbox[2] - panel_bbox[0], panel_bbox[3] - panel_bbox[1]
    if pw <= 0 or ph <= 0:
        return ""
    cx = ((bbox[0] + bbox[2]) / 2 - panel_bbox[0]) / pw
    cy = ((bbox[1] + bbox[3]) / 2 - panel_bbox[1]) / ph
    v = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
    h = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "centre")
    return f"{v}-{h}" if (v, h) != ("middle", "centre") else "centre"


def union_rect(rects: list[BBox]) -> BBox | None:
    if not rects:
        return None
    return (min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects))
