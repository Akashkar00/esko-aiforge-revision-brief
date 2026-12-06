"""Artwork parser: Esko DeskPack PDF -> ArtworkModel (Phase 1a).

Geometry is deterministic (PyMuPDF text trace + vector drawings); nothing here calls an LLM.

Pipeline
  1. page.get_texttrace() -> spans. Non-print layers ("Dimensions and text") are kept only as
     panel-name guide labels. Duplicate glyph/stroke copies are dropped.
  2. Spans with the same content-stream seqno are one "text unit" (a text object).
     Curved text (one glyph per span) becomes one unit / one line.
  3. Units are grouped into semantic elements (US Nutrition Facts panel, FOP icon pills,
     everything else one element per text object). Roles are keyword heuristics.
  4. Occlusion: a unit fully inside a later-painted opaque rectangular fill is occluded.
  5. Panels come from the 'Artwork panel' layer (connected line segments) and are named from the
     guide labels / position.
  6. Barcode (layer 'UPC A'), logos (clusters of DESIGN vector drawings) and image placements.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from rapidfuzz import fuzz

from app.models_artwork import ArtworkElement, ArtworkLine, ArtworkModel, BBox, Panel

# Tight glyph boxes (font-size high) instead of full ascender/descender height: search_for / span
# boxes no longer bleed into the neighbouring line.
try:
    pymupdf.TOOLS.set_small_glyph_heights(True)
except Exception:  # pragma: no cover - older PyMuPDF
    pass

DESIGN_LAYER = "DESIGN"
PANEL_LAYER = "Artwork panel"
BARCODE_LAYER = "UPC A"
GUIDE_LAYER = "Dimensions and text"

# Layers that never print (dieline / guide / structural). Used only when the PDF has no layer
# named exactly "DESIGN": then every span NOT on one of these (or with no layer at all) is treated
# as printable. Matched case-insensitively as whole words / exact names.
_NON_PRINT_RE = re.compile(
    r"\b(guides?|dimensions?( and text)?|cut|crease|glue|3d assist|bleed|coating|artwork panel|"
    r"dieline|die line|fold|varnish)\b|^other$", re.I)


def _non_print(layer: str | None) -> bool:
    return bool(_NON_PRINT_RE.search((layer or "").strip()))


def _is_guide(layer: str | None) -> bool:
    return (layer or "").strip().lower() == GUIDE_LAYER.lower() or "guide" in (layer or "").lower()


# SAMPLE-SPECIFIC product strings used by the role heuristics (Dancing Fish "Granola Berry Crunch").
# Everything else in _role is generic; extend/replace this dict for another product.
PRODUCT_CONFIG = {
    "tagline_contains": ["packed with goodness"],
    "tagline_exact": ["high-grain"],
    "brand_prefix": "granola",  # prefix of brand / product-name wordmark (big -> product_name)
    "product_name_exact": ["berry crunch"],
}


# --------------------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _bb(r: pymupdf.Rect | tuple) -> BBox:
    r = pymupdf.Rect(r)
    return (round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2))


def _union(rects) -> pymupdf.Rect:
    """Bounding box of rects, including degenerate (zero-width/height) ones, which Rect.__or__ drops."""
    rs = [pymupdf.Rect(r) for r in rects]
    if not rs:
        return pymupdf.Rect()
    return pymupdf.Rect(min(r.x0 for r in rs), min(r.y0 for r in rs),
                        max(r.x1 for r in rs), max(r.y1 for r in rs))


def _center(r) -> tuple[float, float]:
    r = pymupdf.Rect(r)
    return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


# --------------------------------------------------------------------------- text units
@dataclass
class _Glyph:
    ch: str
    bbox: pymupdf.Rect
    oy: float  # origin y (baseline)


@dataclass
class _Span:
    text: str
    font: str
    size: float
    bbox: pymupdf.Rect
    seqno: int
    layer: str
    horizontal: bool
    glyphs: list[_Glyph]


@dataclass
class _Unit:
    """All spans painted by one text object (same seqno)."""

    seqno: int
    spans: list[_Span] = field(default_factory=list)
    lines: list[tuple[str, pymupdf.Rect]] = field(default_factory=list)  # (text, bbox)

    @property
    def bbox(self) -> pymupdf.Rect:
        return _union(s.bbox for s in self.spans)

    @property
    def text(self) -> str:
        return _norm(" ".join(t for t, _ in self.lines))

    @property
    def main(self) -> _Span:  # dominant span (most characters) -> font/size of the unit
        return max(self.spans, key=lambda s: len(s.text))


def _read_spans(page: pymupdf.Page) -> list[_Span]:
    """Spans from the text trace with exact duplicates (fill + stroke copies) removed."""
    seen: set[tuple] = set()
    spans: list[_Span] = []
    for t in page.get_texttrace():
        if t.get("type") == 3 or t.get("opacity") == 0:  # invisible text render mode / zero opacity
            continue
        glyphs = [
            _Glyph(chr(c[0]), pymupdf.Rect(c[3]), c[2][1]) for c in t["chars"]
        ]
        text = "".join(g.ch for g in glyphs)
        key = (t["layer"], text, tuple(round(v) for v in t["bbox"]))
        if key in seen:
            continue
        seen.add(key)
        d = t.get("dir", (1, 0))
        spans.append(
            _Span(
                text=text, font=t["font"], size=float(t["size"]), bbox=pymupdf.Rect(t["bbox"]),
                seqno=int(t["seqno"]), layer=t["layer"] or "", horizontal=abs(d[1]) < 0.05,
                glyphs=glyphs,
            )
        )
    return spans


def _build_units(spans: list[_Span]) -> list[_Unit]:
    units: dict[int, _Unit] = {}
    for s in spans:
        units.setdefault(s.seqno, _Unit(s.seqno)).spans.append(s)
    out = []
    for u in units.values():
        u.lines = _unit_lines(u)
        if u.text:
            out.append(u)
    return out


def _unit_lines(u: _Unit) -> list[tuple[str, pymupdf.Rect]]:
    """Split a unit into printed lines.

    Curved / rotated text (one glyph per span, or non-horizontal) is a single line, because its
    glyph baselines drift. Otherwise a new line starts when the baseline jumps by > 0.5 * size.
    """
    glyphs = [g for s in u.spans for g in s.glyphs]
    curved = all(len(s.glyphs) == 1 for s in u.spans) or not all(s.horizontal for s in u.spans)
    if curved:
        txt = _norm("".join(g.ch for g in glyphs))
        return [(txt, _union(g.bbox for g in glyphs))] if txt else []
    size = u.main.size
    groups: list[list[_Glyph]] = []
    for g in glyphs:
        if groups and abs(g.oy - groups[-1][-1].oy) <= 0.5 * size:
            groups[-1].append(g)
        else:
            groups.append([g])
    lines = []
    for grp in groups:
        txt = _norm("".join(g.ch for g in grp))
        if txt:
            vis = [g.bbox for g in grp if g.ch.strip()] or [g.bbox for g in grp]
            lines.append((txt, _union(vis)))
    return lines


def _join_pieces(pieces: list[tuple[str, pymupdf.Rect, float]]) -> str:
    """Join text fragments on one row; insert a space only where there is a visual gap."""
    out = ""
    prev: pymupdf.Rect | None = None
    for text, bb, size in pieces:
        if prev is not None and bb.x0 - prev.x1 > 0.15 * size and not out.endswith(" "):
            out += " "
        out += text
        prev = bb
    return _norm(out)


# --------------------------------------------------------------------------- drawings / occlusion
@dataclass
class _Opaque:
    seqno: int
    rect: pymupdf.Rect


def _is_rect_like(d: dict) -> bool:
    """True if the drawing is an axis-aligned rectangle (so its bbox is fully painted)."""
    items = d["items"]
    if len(items) == 1 and items[0][0] in ("re", "qu"):
        return True
    if not items or any(i[0] != "l" for i in items) or len(items) < 4:
        return False
    return all(
        abs(i[1].x - i[2].x) < 0.05 or abs(i[1].y - i[2].y) < 0.05 for i in items
    )


def _opaque_fills(drawings: list[dict]) -> list[_Opaque]:
    out = []
    for d in drawings:
        if d.get("fill") is None:  # caller passes printable-layer drawings only
            continue
        fo = d.get("fill_opacity")
        if fo is not None and fo < 0.99:
            continue
        if d["rect"].width < 2 or d["rect"].height < 2 or not _is_rect_like(d):
            continue
        out.append(_Opaque(int(d["seqno"]), pymupdf.Rect(d["rect"])))
    return out


def _occluder(u: _Unit, opaques: list[_Opaque]) -> _Opaque | None:
    bb = u.bbox
    # tiny tolerance for float noise in glyph boxes
    for o in sorted(opaques, key=lambda o: o.rect.get_area()):
        if o.seqno > u.seqno and (o.rect + (-0.5, -0.5, 0.5, 0.5)).contains(bb):
            return o
    return None


# --------------------------------------------------------------------------- panels
def _derive_panels(page: pymupdf.Page, drawings: list[dict], guides: list[_Unit],
                   warnings: list[str] | None = None) -> list[Panel]:
    """Panels = connected components of 'Artwork panel' line segments, named from guide labels.

    Fallbacks (recorded in `warnings`): no 'Artwork panel' layer -> one whole-page panel "Page";
    no reference (labelled main) panel -> "Panel {i} (unlabelled)", none flagged PDP.
    """
    warnings = warnings if warnings is not None else []

    def whole_page(reason: str) -> list[Panel]:
        warnings.append(f"{reason}: using the whole page as a single panel \"Page\"")
        return [Panel(name="Page", bbox=_bb(page.rect), is_pdp=False)]

    segs = [d for d in drawings if d.get("layer") == PANEL_LAYER and d.get("items")]
    if not segs:
        return whole_page(f"No '{PANEL_LAYER}' layer found")
    pts: list[list[pymupdf.Point]] = []  # endpoints per segment
    nonrect = []
    for d in segs:
        ep = []
        flag = False
        for it in d["items"]:
            ep += [it[1], it[-1] if it[0] != "c" else it[4]]
            if it[0] == "c":
                flag = True
            elif it[0] == "l" and abs(it[1].x - it[2].x) > 0.5 and abs(it[1].y - it[2].y) > 0.5:
                flag = True
        pts.append(ep)
        nonrect.append(flag)
    par = list(range(len(segs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if any(abs(a.x - b.x) < 1.5 and abs(a.y - b.y) < 1.5 for a in pts[i] for b in pts[j]):
                par[find(i)] = find(j)
    comps: dict[int, list[int]] = {}
    for i in range(len(segs)):
        comps.setdefault(find(i), []).append(i)

    raw = []  # (bbox, irregular)
    for idx in comps.values():
        r = _union(segs[i]["rect"] for i in idx)
        if r.width < 40 or r.height < 40:  # ignore slivers
            continue
        raw.append((r, any(nonrect[i] for i in idx), any(segs[i]["items"][0][0] == "c" for i in idx)))
    if not raw:
        return whole_page(f"'{PANEL_LAYER}' layer has no panel-sized outlines")

    labels = [(u.text, _center(u.bbox)) for u in guides]
    pdp_lbl = next((c for t, c in labels if "principal display" in t.lower()), None)
    pdp_rect = next((r for r, _, _ in raw if pdp_lbl and r.contains(pymupdf.Point(pdp_lbl))), None)
    main_cy = _center(pdp_rect)[1] if pdp_rect else None
    names = {"back": "Back panel", "right": "Right side panel", "left": "Left side panel",
             "front": "Front panel (PDP)"}

    main: list[tuple[pymupdf.Rect, str, str]] = []  # rect, name, short
    for r, _, _ in raw:
        if main_cy is None or abs(_center(r)[1] - main_cy) > 20 or r.height < 100:
            continue
        for t, c in labels:
            m = re.fullmatch(r"(back|right|left|front) panel", t.strip().lower())
            if m and r.contains(pymupdf.Point(c)):
                k = m.group(1)
                main.append((r, names[k], {"right": "right side", "left": "left side"}.get(k, k)))
                break
    main_rects = {id(m[0]) for m in main}

    if not main:  # no guide labels to anchor names -> positional, honest names, no PDP guess
        raw.sort(key=lambda t: (round(t[0].y0 / 20), t[0].x0))
        warnings.append("No labelled reference panel (e.g. 'Principal Display Panel' / 'Back panel' "
                        "guide text) found: panels are unlabelled and none is marked as the PDP")
        return [Panel(name=f"Panel {i} (unlabelled)", bbox=_bb(r), is_pdp=False)
                for i, (r, _, _) in enumerate(raw, 1)]

    panels: list[Panel] = []
    for r, m_name, _ in main:
        panels.append(Panel(name=m_name, bbox=_bb(r), is_pdp="PDP" in m_name))
    for r, irregular, curved in raw:
        if id(r) in main_rects or any(r == m[0] for m in main):
            continue
        # which main panel does it sit above/below? (largest x-overlap)
        best = max(main, key=lambda m: max(0.0, min(r.x1, m[0].x1) - max(r.x0, m[0].x0)))
        short = best[2]
        above = main_cy is not None and _center(r)[1] < main_cy
        if above:
            kind = "Top tuck flap" if curved else ("Top flap" if irregular else "Top panel")
        else:
            kind = "Bottom panel"
        panels.append(Panel(name=f"{kind} {'above' if above else 'below'} {short}", bbox=_bb(r)))
    panels.sort(key=lambda p: (round(p.bbox[1] / 20), p.bbox[0]))
    return panels


_NF_START = re.compile(r"^\s*nutrition facts", re.I)
_ING_START = re.compile(r"^\s*ingredients\b", re.I)


def _panels_from_shapes(page_rect: pymupdf.Rect, drawings: list[dict], units: list["_Unit"],
                        warnings: list[str]) -> list[Panel] | None:
    """Panels for artwork with no 'Artwork panel' layer: the large painted or outlined rectangles that
    together hold the text (a pouch front/back, the faces of a flat carton). Named from content: the
    face with the net quantity and the largest type is the PDP, the face with the Nutrition Facts or
    ingredients is the back, the rest are side panels. None if the page has no such structure."""
    page_area = page_rect.get_area()
    cands = []
    for d in drawings:
        if not _is_rect_like(d) or (d.get("fill") is None and d.get("color") is None):
            continue
        r = pymupdf.Rect(d["rect"])
        if r.width < 100 or r.height < 100 or not 0.08 * page_area <= r.get_area() <= 0.97 * page_area:
            continue
        cands.append(r)
    outer: list[pymupdf.Rect] = []
    for r in sorted(cands, key=lambda r: -r.get_area()):
        if not any((o + (-2, -2, 2, 2)).contains(r) for o in outer):
            outer.append(r)
    if len(outer) < 2 or not units:
        return None
    if any((a & b).get_area() > 0.1 * min(a.get_area(), b.get_area())
           for i, a in enumerate(outer) for b in outer[i + 1:]):
        return None
    inside = [[u for u in units if r.contains(pymupdf.Point(_center(u.bbox)))] for r in outer]
    if sum(len(x) for x in inside) < 0.8 * len(units):
        return None

    def score(us: list[_Unit]) -> float:
        big = max((u.main.size for u in us), default=0.0)
        net = any(_QTY_RE.match(u.text.strip()) and len(u.text.strip()) <= _QTY_MAX_LEN for u in us)
        nf = any(_NF_START.match(u.text) for u in us)
        return big + (25 if net else 0) - (40 if nf else 0)

    order = sorted(range(len(outer)), key=lambda i: -score(inside[i]))
    names: dict[int, str] = {order[0]: "Front panel (PDP)"}
    back = next((i for i in order[1:] if any(_NF_START.match(u.text) or _ING_START.match(u.text)
                                              for u in inside[i])), None)
    if back is not None:
        names[back] = "Back panel"
    rest = [i for i in sorted(range(len(outer)), key=lambda i: outer[i].x0) if i not in names]
    for n, i in enumerate(rest, 1):
        names[i] = "Side panel" if len(rest) == 1 else f"Side panel {n}"
    warnings.append("No 'Artwork panel' layer: panels taken from the large painted rectangles; the "
                    "PDP is the one with the net quantity and the largest type (verify)")
    panels = [Panel(name=names[i], bbox=_bb(outer[i]), is_pdp=i == order[0]) for i in range(len(outer))]
    panels.sort(key=lambda p: (not p.is_pdp, p.bbox[0]))
    return panels


# dieline annotations, not artwork: panel captions and proof notes
_PANEL_LABEL_RE = re.compile(r"^(?:(front|back|rear|side|left|right|top|bottom|end|base)(?:\s+(?:side|end))?\s+panel"
                             r"(?:\s*\d+)?|principal display panel|information panel)$", re.I)
_NOT_FOR_PRINT_RE = re.compile(r"\b(not for print(?:ing)?|do not print|for position only|fpo|non[- ]printing)\b", re.I)


def _annotation_units(units: list["_Unit"], panels: list[Panel]) -> tuple[list["_Unit"], list["_Unit"]]:
    """(panel-caption units, all non-printing annotation units). An annotation is a panel caption
    ('FRONT PANEL'), a proof note ('… NOT FOR PRINT') or text outside every detected panel."""
    labels, notes = [], []
    for u in units:
        t = u.text.strip()
        cx, cy = _center(u.bbox)
        inside = any(p.bbox[0] <= cx <= p.bbox[2] and p.bbox[1] <= cy <= p.bbox[3] for p in panels)
        if _PANEL_LABEL_RE.match(t):
            labels.append(u)
        elif _NOT_FOR_PRINT_RE.search(t) or not inside:
            notes.append(u)
    return labels, labels + notes


def _apply_panel_labels(panels: list[Panel], labels: list["_Unit"], warnings: list[str]) -> None:
    """Name each panel after the caption printed on or just above it; a 'front' caption makes that
    panel the PDP (the caption is the designer's statement, the type-size score only a guess)."""
    named = {}
    for u in labels:
        cx, cy = _center(u.bbox)
        p = next((p for p in panels if p.bbox[0] <= cx <= p.bbox[2] and p.bbox[1] - 60 <= cy <= p.bbox[3]), None)
        if p is not None and id(p) not in named:
            named[id(p)] = u.text.strip()
    if not named:
        return
    front = [p for p in panels if re.match(r"(front|principal)", named.get(id(p), ""), re.I)]
    if front:
        for p in panels:
            p.is_pdp = p is front[0]
    for p in panels:
        cap = named.get(id(p))
        if cap:
            base = re.sub(r"\s+", " ", cap).strip().capitalize()
            p.name = base + (" (PDP)" if p.is_pdp and "(PDP)" not in base else "")
    warnings.append("Panel names taken from the panel captions printed on the dieline")


def _single_label_panel(page_rect: pymupdf.Rect, units: list["_Unit"], warnings: list[str]) -> list[Panel]:
    """A one-face label: the whole page is the label, and it is the PDP when it carries the net quantity."""
    net = any(_QTY_RE.match(u.text.strip()) and len(u.text.strip()) <= _QTY_MAX_LEN for u in units)
    warnings.append("No panel structure found: the page is treated as one label"
                    + (" (it carries the net quantity, so it is the PDP)" if net else ""))
    return [Panel(name="Label (single panel)", bbox=_bb(page_rect), is_pdp=net)]


def _barcode_rects(drawings: list[dict]) -> list[pymupdf.Rect]:
    """Barcodes drawn as plain vector art: runs of >= 10 thin, tall bars (filled rects or stroked
    lines) that share a baseline band."""
    bars = []
    for d in drawings:
        r = pymupdf.Rect(d["rect"])
        if r.height < 15:
            continue
        items = d.get("items") or []
        if d.get("fill") is not None and _is_rect_like(d) and 0.2 <= r.width <= 5 and r.height >= 4 * r.width:
            bars.append(r)
        elif d.get("color") is not None and items and all(i[0] == "l" for i in items) and r.width <= 0.5:
            w = float(d.get("width") or 1.0)
            bars.append(pymupdf.Rect(r.x0 - w / 2, r.y0, r.x1 + w / 2, r.y1))
    groups: list[list[pymupdf.Rect]] = []
    for r in sorted(bars, key=lambda r: r.x0):
        for g in groups:
            last = g[-1]
            ov = min(r.y1, last.y1) - max(r.y0, last.y0)
            if r.x0 - last.x1 <= 6 and ov >= 0.6 * min(r.height, last.height):
                g.append(r)
                break
        else:
            groups.append([r])
    return [_union(g) for g in groups if len(g) >= 10]


# headings that introduce the block printed right under them
_HEADING_RE = re.compile(
    r"^(ingredients|allergens?|allergen information|allergy (?:advice|information)|contains|"
    r"packed (?:for|by)|manufactured (?:for|by)|distributed (?:for|by)|produced (?:for|by)|made by|"
    r"storage|directions|nutrition information)\s*:?$", re.I)


def _single_line(u: "_Unit") -> bool:
    return len(u.lines) == 1 and all(s.horizontal for s in u.spans) and \
        not all(len(s.glyphs) == 1 for s in u.spans)


_CONNECTOR_START = re.compile(r"^\(|^(?:per|of|for|and|&|with|in|from)\b", re.I)


def _bold(font: str) -> bool:
    return bool(re.search(r"bold|black|heavy|semibold|demi", font or "", re.I))


def _is_heading(u: "_Unit", nxt: "_Unit | None" = None) -> bool:
    """A section heading: a known heading word ('INGREDIENTS', 'Packed for') or a short bold all-caps
    line ('OUR STORY', 'STORAGE') whose next line is body text in a lighter weight."""
    t = u.text.strip()
    if _HEADING_RE.match(t):
        return True
    if not (t.isupper() and len(t.split()) <= 3 and _bold(u.main.font) and not re.search(r"\d", t)):
        return False
    return nxt is not None and not _bold(nxt.main.font) and not nxt.text.strip().isupper()


def _continues(a: "_Unit", b: "_Unit", block: list["_Unit"]) -> bool:
    """True if single-line text object `b` is the next printed line of the block ending in `a`."""
    sa, sb = a.main.size, b.main.size
    if b.bbox.y0 < a.bbox.y0 + 0.5 * sa:  # not below
        return False
    gap = b.bbox.y0 - a.bbox.y1
    bt = b.text.strip()
    if _HEADING_RE.match(bt) or _ALLERGEN_RE.match(bt) or _NF_START.match(bt):
        return False  # a new section never continues the previous one
    left = abs(a.bbox.x0 - b.bbox.x0) <= 2
    centred = abs(_center(a.bbox)[0] - _center(b.bbox)[0]) <= (0.3 * max(sa, sb) if max(sa, sb) >= 18 else 3)
    if len(block) == 1 and _is_heading(a, b):
        return gap <= 0.9 * max(sa, sb) and abs(a.bbox.x0 - b.bbox.x0) <= 3 and abs(sa - sb) <= 3
    in_section = len(block) >= 2 and _is_heading(block[0], block[1])
    # a line that only continues the one above: '(10.58 OZ)' under 'NET WT 300 g', 'PER PACK' under
    # '10 SERVINGS'; type size may step down
    if (_CONNECTOR_START.match(bt) and (left or centred) and abs(sa - sb) <= 0.35 * max(sa, sb)
            and gap <= 0.8 * max(sa, sb) and a.text.rstrip()[-1:] not in ".!?"):
        return True
    # a display name stacked on two lines in bold capitals ('SEA SALT' / 'OAT CRACKERS')
    at = a.text.strip()
    if (at.isupper() and bt.isupper() and _bold(a.main.font) and _bold(b.main.font) and centred
            and min(sa, sb) >= 0.8 * max(sa, sb) and gap <= 0.35 * min(sa, sb)
            and len(at.split()) <= 4 and len(bt.split()) <= 4 and not re.search(r"[\d.!?:]", at + bt)
            and len(block) == 1):
        return True
    if abs(sa - sb) > 0.6 or a.main.font != b.main.font or gap > 0.7 * sa:
        return False
    # inside a headed section ('STORAGE' + sentences) a full stop does not end the block
    return (left or centred) and (in_section or a.text.rstrip()[-1:] not in ".!?")


def _merge_blocks(units: list["_Unit"]) -> list["_Unit"]:
    """Join text objects that are lines of one block (artwork exported one line per text object):
    paragraph continuation lines with the same font, a heading with the block under it, a headline
    set on two lines. Multi-line text objects are left as they are."""
    blocks: list[list[_Unit]] = []
    for u in sorted(units, key=lambda u: (round(u.bbox.y0, 1), u.bbox.x0)):
        if _single_line(u):
            blk = next((b for b in blocks if _single_line(b[-1]) and _continues(b[-1], u, b)), None)
            if blk is not None:
                blk.append(u)
                continue
        blocks.append([u])
    out = []
    for blk in blocks:
        if len(blk) == 1:
            out.append(blk[0])
            continue
        m = _Unit(seqno=blk[0].seqno, spans=[s for u in blk for s in u.spans])
        m.lines = [ln for u in blk for ln in u.lines]
        out.append(m)
    return out


def panel_of(bbox: BBox | pymupdf.Rect, panels: list[Panel]) -> str:
    """Name of the panel containing the bbox centre (smallest wins); nearest panel otherwise."""
    cx, cy = _center(bbox)
    hits = [p for p in panels if p.bbox[0] <= cx <= p.bbox[2] and p.bbox[1] <= cy <= p.bbox[3]]
    if hits:
        return min(hits, key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1])).name

    def dist(p: Panel) -> float:
        dx = max(p.bbox[0] - cx, 0, cx - p.bbox[2])
        dy = max(p.bbox[1] - cy, 0, cy - p.bbox[3])
        return (dx * dx + dy * dy) ** 0.5

    if not panels:
        return "Unknown"
    near = min(panels, key=dist)
    return near.name if dist(near) <= 40 else "Off-panel (bleed/slug)"


# --------------------------------------------------------------------------- roles
_BADGE_RE = re.compile(r"^(no added sugar|oven baked|gmo free|non[- ]?gmo|gluten[- ]free|"
                       r"vegan|organic|kosher|high[- ]protein|low sugar)$", re.I)
# net quantity: only for short standalone units ("480g", "Net Wt. 16 oz")
_QTY_RE = re.compile(r"(?i)^(net\s*(wt|weight|contents?|vol)\.?\s*:?\s*)?[\d.]+\s?(fl\.?\s?oz|ml|cl|l|g|kg|oz|lb)s?\b"
                     r"(?!\s+(?:of\s+)?(?:protein|fib|sugar|fat|carb|sodium|salt|whole))")
_QTY_MAX_LEN = 24


# product claims: short statements about the recipe or its nutrition (generic, any product)
_CLAIM_RE = re.compile(
    r"^(made with|with real|real \w+|no artificial|no added|free from|contains no|"
    r"\d+(?:\.\d+)?\s?g\s+(?:of\s+)?(?:protein|fib(?:re|er))|high[- ](?:in[- ])?(?:fib(?:re|er)|protein)|"
    r"(?:good|excellent) source|source of|low[- ](?:fat|sugar|sodium|calorie)|reduced|lightly sweetened|"
    r"all[- ]natural|natural|100\s?%|whole ?grain|gluten[- ]free|non[- ]?gmo|vegan|vegetarian|keto|"
    r"sugar[- ]free|organic)\b", re.I)
_ALLERGEN_RE = re.compile(r"^(allergen|allergy|contains\b|may contain)", re.I)
_PRODUCER_RE = re.compile(r"^((produced|packed|manufactured|distributed) (for|by)|made by)\b", re.I)


def _qty_amount(text: str) -> float | None:
    """Grams in a net-quantity statement (metric part first, else ounces converted), for comparing
    the copies printed on different panels."""
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(kg|g|ml|cl|l)\b", text, re.I)
    if m:
        v = float(m.group(1).replace(",", "."))
        return round(v * {"kg": 1000, "l": 1000, "cl": 10}.get(m.group(2).lower(), 1), 1)
    m = re.search(r"(\d+(?:\.\d+)?)\s*oz\b", text, re.I)
    return round(float(m.group(1)) * 28.3495, 0) if m else None


def _italic(font: str) -> bool:
    return bool(re.search(r"italic|oblique", font or "", re.I))


def _role(u_text: str, font: str, size: float) -> str:
    t, low = u_text.strip(), u_text.strip().lower()
    cfg = PRODUCT_CONFIG
    words = len(t.split())
    if low.startswith("ingredients"):
        return "ingredients"
    if _ALLERGEN_RE.match(low):
        return "allergen"
    if low.startswith("dietary information"):
        return "dietary"
    if _QTY_RE.match(t) and len(t) <= _QTY_MAX_LEN:
        return "net_quantity"
    if _BADGE_RE.match(t.replace("  ", " ")) and size < 14:
        return "claim_badge"
    if any(k in low for k in cfg["tagline_contains"]) or low in cfg["tagline_exact"]:
        return "tagline"
    if cfg["brand_prefix"] and low.startswith(cfg["brand_prefix"]):
        return "product_name" if size >= 30 else "brand"
    if low in cfg["product_name_exact"]:
        return "product_name"
    if low.startswith("produced by") or _PRODUCER_RE.match(low):
        return "producer"
    if any(k in low for k in ("store in", "keep pack", "best before", "refrigerate", "once opened")):
        return "storage"
    if "certified organic" in low or "certified vegan" in low:
        return "certification"
    if _CLAIM_RE.match(low) and words <= 8:
        return "claim"
    if _italic(font) and words <= 10 and not re.search(r"\d", t):
        return "tagline"  # a slogan set in italics (with or without a full stop)
    if size >= 12 and words >= 3 and t[-1] in "!.":
        return "marketing_copy"
    if t.isupper() and words <= 4 and size <= 12 and not re.search(r"[\d:]", t):
        return "tagline"  # a short all-caps strapline
    return "other"


def _context_roles(drafts: list[ArtworkElement], panels: list[Panel]) -> None:
    """Roles that need the whole layout: the brand is large text repeated across the pack (or the
    second-largest headline), the product name is the largest headline on the PDP."""
    texts = [e for e in drafts if e.kind == "text"]
    key = lambda e: re.sub(r"\W+", " ", e.text).strip().casefold()  # noqa: E731
    counts: dict[str, int] = {}
    for e in texts:
        counts[key(e)] = counts.get(key(e), 0) + 1
    # the brand is the name the producer line repeats ('Distributed by Brightwater Beverage Co.'),
    # whatever its size; decided before the product name so a brand set biggest is not mistaken
    producer = " ".join(key(e) for e in texts if e.role == "producer")
    if producer:
        for e in texts:
            k = key(e)
            if (e.role in ("other", "product_name") and (e.size or 0) >= 14 and 1 <= len(k.split()) <= 3
                    and not re.search(r"\d", k) and re.search(rf"\b{re.escape(k)}\b", producer)):
                e.role = "brand"
    if not any(e.role == "product_name" for e in texts):
        pdp = next((p.name for p in panels if p.is_pdp), None)
        big = [e for e in texts if e.role == "other" and (e.size or 0) >= 18
               and (pdp is None or e.panel == pdp) and not re.search(r"\d", e.text)]
        if big:
            top = max(big, key=lambda e: (e.size or 0, len(e.text)))
            for e in texts:  # the same name repeated elsewhere (e.g. on the back) is the product name too
                if e.role == "other" and key(e) == key(top):
                    e.role = "product_name"
            for e in big:
                if e.role == "other" and len(e.text.split()) <= 4:
                    e.role = "brand"
    for e in texts:
        if e.role == "other" and counts[key(e)] >= 2 and (e.size or 0) >= 12 and len(e.text.split()) <= 4:
            e.role = "brand"


# --------------------------------------------------------------------------- core parse
def _fop_rows(units: list[_Unit]) -> list[tuple[str, pymupdf.Rect]]:
    """Front-of-pack %RI icon rows: tokens -> one line per icon pill (gap-based row split)."""
    units = sorted(units, key=lambda u: (u.bbox.y0, u.bbox.x0))
    rows: list[list[_Unit]] = []
    for u in units:
        if rows and u.bbox.y0 - max(x.bbox.y1 for x in rows[-1]) <= 5:
            rows[-1].append(u)
        else:
            rows.append([u])
    out = []
    for row in rows:
        # value tokens in paint order, then the %RI figure(s)
        row.sort(key=lambda u: (u.text.strip().endswith("%"), u.seqno))
        txt = _join_row_tokens(row)
        out.append((txt, _union(u.bbox for u in row)))
    return out


def _join_row_tokens(row: list[_Unit]) -> str:
    out, prev = "", None
    for u in row:
        pct = u.text.strip().endswith("%")
        t = u.text
        touching = abs(u.bbox.y0 - prev.y0) <= 1.5 and u.bbox.x0 - prev.x1 <= 0.15 * u.main.size \
            if prev is not None else False
        if prev is not None and (pct or not touching):
            if not out.endswith(" "):
                out += " "
        out += t
        prev = u.bbox
    return _norm(out)


_FOP_TOKEN = re.compile(
    r"^(calories|fat|saturates|sugars|salt|kj|kcal|g|[\d.]+\s?(g|kj|kcal)?|\d+%|%)$", re.I)


def _nf_lines(units: list[_Unit]) -> list[tuple[str, pymupdf.Rect]]:
    """US Nutrition Facts panel: text fragments -> visual rows (cluster by line centre y)."""
    frags = []  # (text, bbox, size)
    for u in units:
        for t, bb in u.lines:
            frags.append((t, bb, u.main.size))
    frags.sort(key=lambda f: _center(f[1])[1])
    rows: list[list[tuple]] = []
    for f in frags:
        if rows and abs(_center(f[1])[1] - sum(_center(x[1])[1] for x in rows[-1]) / len(rows[-1])) <= 2.0:
            rows[-1].append(f)
        else:
            rows.append([f])
    out = []
    for row in rows:
        row.sort(key=lambda f: f[1].x0)
        txt = _join_pieces(row)
        if txt:
            out.append((txt, _union(f[1] for f in row)))
    return out


def _mk_element(eid: str, text: str, kind: str, role: str, bbox, panels, font=None, size=None,
                layer=None, visible=True, lines=None) -> ArtworkElement:
    return ArtworkElement(
        id=eid, text=text, kind=kind, role=role, panel=panel_of(bbox, panels), bbox=_bb(bbox),
        font=font, size=None if size is None else round(size, 2), layer=layer, visible=visible,
        lines=[ArtworkLine(text=t, bbox=_bb(b)) for t, b in (lines or [])],
    )


def _badge_rect(u: _Unit, fills: list[pymupdf.Rect]) -> pymupdf.Rect:
    """Badge roundel behind a claim text, if one clearly encloses it (smallest enclosing fill)."""
    bb = u.bbox
    cand = [f for f in fills if f.contains(bb) and f.width <= 100 and f.height <= 100]
    return min(cand, key=lambda f: f.get_area()) if cand else bb


def _font_label(fonts: list[str]) -> str | None:
    """One label for a cluster's fonts: the font itself, or 'Arial (Black/MT)' for a shared family."""
    uniq = sorted(set(fonts))
    if not uniq:
        return None
    if len(uniq) == 1:
        return uniq[0]
    prefix = os.path.commonprefix(uniq).rstrip("-")
    if len(prefix) >= 3:
        return f"{prefix} ({'/'.join(f[len(prefix):].lstrip('-') or f for f in uniq)})"
    return max(set(fonts), key=fonts.count)


def _enclosing_box(anchor: pymupdf.Rect, drawings: list[dict], is_print) -> pymupdf.Rect | None:
    """Smallest rectangular printed box that encloses `anchor` and is panel-sized-ish
    (the Nutrition Facts box); None if there is none."""
    best = None
    for d in drawings:
        if not is_print(d.get("layer") or "") or not _is_rect_like(d):
            continue
        r = pymupdf.Rect(d["rect"])
        if not (60 <= r.width <= 450 and 120 <= r.height <= 700):
            continue
        if (r + (1, 1, 1, 1)).contains(anchor) and r.get_area() > 3 * anchor.get_area():
            if best is None or r.get_area() < best.get_area():
                best = r
    return best


def _proximity_cluster(seed: _Unit, units: list[_Unit], gap: float = 8.0) -> list[_Unit]:
    """Fallback grouping: grow from `seed` by adding units within `gap` pt of the cluster bbox."""
    cluster = [seed]
    box = pymupdf.Rect(seed.bbox)
    rest = [u for u in units if u is not seed]
    grew = True
    while grew:
        grew = False
        for u in list(rest):
            if (box + (-gap, -gap, gap, gap)).intersects(u.bbox):
                cluster.append(u)
                rest.remove(u)
                box = _union([box, u.bbox])
                grew = True
    return cluster


def _clusters_by_gap(units: list[_Unit], gap: float = 8.0) -> list[list[_Unit]]:
    out: list[list[_Unit]] = []
    left = list(units)
    while left:
        grp = _proximity_cluster(left[0], left, gap)
        ids = {id(u) for u in grp}
        left = [u for u in left if id(u) not in ids]
        out.append(grp)
    return out


def parse_artwork(pdf_path: str | Path) -> ArtworkModel:
    pdf_path = str(Path(pdf_path).resolve())
    warnings: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        page = doc[0]
        drawings = page.get_drawings()
        spans = _read_spans(page)
        # print layer: exactly "DESIGN" if it has text, else every layer that is not known non-print
        if any(s.layer == DESIGN_LAYER for s in spans):
            def is_print(layer: str) -> bool:
                return layer == DESIGN_LAYER
        else:
            def is_print(layer: str) -> bool:
                return not _non_print(layer)
            printable = any(is_print(s.layer) and not _is_guide(s.layer) for s in spans)
            if printable and not any(s.layer for s in spans):
                pass  # a PDF without optional-content layers: all text is art, nothing to warn about
            elif printable:
                warnings.append(f"No text on a layer named '{DESIGN_LAYER}': treating all text not on a "
                                "known non-print layer (guides, cut, crease, glue, ...) as printable art")
            else:
                warnings.append(f"No printable text found (no '{DESIGN_LAYER}' layer and every text span "
                                "is on a non-print layer); the model is empty")
        design = _build_units([s for s in spans if is_print(s.layer) and not _is_guide(s.layer)])
        guides = _build_units([s for s in spans if _is_guide(s.layer)])
        pr_drawings = [d for d in drawings if is_print(d.get("layer") or "")]
        panel_warn: list[str] = []
        panels = _derive_panels(page, drawings, guides, panel_warn)
        if len(panels) == 1 and panels[0].name == "Page":  # no panel layer: read the layout instead
            shaped = _panels_from_shapes(page.rect, pr_drawings, design, panel_warn)
            panels = shaped or _single_label_panel(page.rect, design, panel_warn)
            panel_warn = [w for w in panel_warn if "whole page as a single panel" not in w]
            # captions / proof notes / text outside every panel are dieline annotations, not art
            labels, notes = _annotation_units(design, panels if shaped else [])
            if not shaped:
                notes = [u for u in notes if u in labels or _NOT_FOR_PRINT_RE.search(u.text)]
            if shaped:
                _apply_panel_labels(panels, labels, panel_warn)
            if notes:
                drop = {id(u) for u in notes}
                design = [u for u in design if id(u) not in drop]
                panel_warn.append("Ignored as non-printing annotation: " + "; ".join(
                    repr(_norm(u.text)[:50]) for u in notes))
        warnings += panel_warn
        opaques = _opaque_fills(pr_drawings)
        design_fills = [pymupdf.Rect(d["rect"]) for d in pr_drawings
                        if d.get("fill") is not None
                        and 20 < d["rect"].width < 120 and 20 < d["rect"].height < 120]
        images = page.get_image_info()
        page_rect = page.rect

    # ---- split visible / occluded
    visible_units, occluded_by = [], {}
    for u in design:
        o = _occluder(u, opaques)
        if o is None:
            visible_units.append(u)
        else:
            occluded_by.setdefault(o.seqno, []).append(u)

    drafts: list[ArtworkElement] = []  # ids assigned after sorting

    def add(text, kind, role, bbox, font=None, size=None, layer=None, lines=None):
        drafts.append(_mk_element("", text, kind, role, bbox, panels, font, size, layer, True, lines))

    # ---- US Nutrition Facts panel(s): anchor on the unit starting "Nutrition Facts", then take
    #      every visible unit inside its enclosing box (or, lacking a box, its proximity cluster)
    nf_units: list[_Unit] = []
    for anchor in [u for u in visible_units if u.text.lower().startswith("nutrition facts")]:
        if any(anchor is x for x in nf_units):
            continue
        box = _enclosing_box(anchor.bbox, pr_drawings, is_print)
        if box is not None:
            cluster = [u for u in visible_units if u not in nf_units
                       and (box + (1, 1, 1, 1)).contains(pymupdf.Point(_center(u.bbox)))]
        else:
            warnings.append("Nutrition Facts box not found; grouped its text by proximity")
            cluster = _proximity_cluster(anchor, [u for u in visible_units if u not in nf_units])
        if anchor not in cluster:
            cluster.append(anchor)
        nf_units += cluster
        lines = _nf_lines(cluster)
        text = _norm(" ".join(t for t, _ in lines))
        add(text, "text", "nutrition_facts", _union(u.bbox for u in cluster),
            _font_label([u.main.font for u in cluster]), None, anchor.main.layer or None, lines)
    # ---- FOP icon pills (small numeric/nutrient tokens in compact clusters of >= 5)
    fop_units = [u for u in visible_units
                 if not any(u is x for x in nf_units) and u.main.size <= 10
                 and u.bbox.width < 40 and _FOP_TOKEN.match(u.text.strip())]
    fop_all: list[_Unit] = []
    for grp in _clusters_by_gap(fop_units, gap=14.0):
        if len(grp) >= 5:
            lines = _fop_rows(grp)
            add(_norm(" ".join(t for t, _ in lines)), "text", "fop_icons",
                _union(u.bbox for u in grp), max((u.main.font for u in grp), key=[x.main.font for x in grp].count), None,
                grp[0].main.layer or None, lines)
            fop_all += grp
    # ---- barcode: the 'UPC A' layer, else bars drawn as plain vector art (+ their digits)
    upc_rects = [pymupdf.Rect(d["rect"]) for d in drawings if d.get("layer") == BARCODE_LAYER]
    for r in upc_rects:
        add("UPC-A barcode", "barcode", "barcode", r, None, None, BARCODE_LAYER)
    used = {id(u) for u in nf_units} | {id(u) for u in fop_all}
    if not upc_rects:
        for r in _barcode_rects(pr_drawings):
            zone = r + (-20, -4, 20, 16)
            digits = [u for u in visible_units if id(u) not in used and re.fullmatch(r"[\d\s]+", u.text)
                      and zone.contains(pymupdf.Point(_center(u.bbox)))]
            used |= {id(u) for u in digits}
            digits.sort(key=lambda u: u.bbox.x0)
            box = _union([r] + [u.bbox for u in digits])
            label = "Barcode" + (f" {' '.join(u.text.strip() for u in digits)}" if digits else "")
            add(label, "barcode", "barcode", box, None, None, None)
            upc_rects.append(box)
    # ---- everything else: one element per text block
    for u in _merge_blocks([u for u in visible_units if id(u) not in used]):
        m = u.main
        role = _role(u.text, m.font, m.size)
        bbox = _badge_rect(u, design_fills) if role == "claim_badge" else u.bbox
        add(u.text, "text", role, bbox, m.font, m.size, m.layer or None, u.lines)

    qty = [e for e in drafts if e.role == "net_quantity"]
    # the same declaration printed on several panels: every one is a real occurrence
    amounts = {_qty_amount(e.text) for e in qty}
    if len(qty) > 1 and (None in amounts or len(amounts) > 1):
        for e in qty:
            e.role = "net_quantity_candidate"
        warnings.append(f"{len(qty)} net-quantity candidates ({', '.join(repr(e.text) for e in qty)}): "
                        "cannot tell which is the pack net quantity")

    _context_roles(drafts, panels)

    logo_layer = next((d["layer"] for d in pr_drawings if d.get("layer")), None)
    # ---- logos: clusters of DESIGN vector drawings (excluding backgrounds / barcode artwork)
    for r, n in _drawing_clusters([d for d in pr_drawings if d.get("layer") != BARCODE_LAYER
                                   and not any(pymupdf.Rect(d["rect"]).intersects(b) for b in upc_rects)]):
        if n >= 10 and 25 <= r.width <= 220 and 25 <= r.height <= 220 \
                and not any(r.intersects(b) for b in upc_rects):
            add("logo/mark (unlabelled)", "logo", "other", r, None, None, logo_layer)

    # ---- image placements (identical bboxes = same art on several separation plates)
    seen_img: set[tuple] = set()
    for im in images:
        r = pymupdf.Rect(im["bbox"]) & page_rect
        key = tuple(round(v) for v in r)
        if r.is_empty or key in seen_img:
            continue
        seen_img.add(key)
        add(f"image {im['width']}x{im['height']} ({im.get('cs-name', '?')})", "image", "other", r)

    # ---- stable ids: reading order within panel order
    order = {p.name: i for i, p in enumerate(panels)}
    drafts.sort(key=lambda e: (order.get(e.panel, 99), round(e.bbox[1] / 4), e.bbox[0], e.text))
    for i, e in enumerate(drafts, 1):
        e.id = f"el_{i:03d}"

    # ---- occluded text: one element per occluding fill
    occluded: list[ArtworkElement] = []
    for i, (_, us) in enumerate(sorted(occluded_by.items()), 1):
        rows = _nf_lines(us)
        text = _norm(" ".join(t for t, _ in rows))
        role = ("nutrition_facts_hidden"
                if re.search(r"nutrition facts|typical values|per 100\s?g", text, re.I) else "other")
        e = _mk_element(f"oc_{i:03d}", text, "text", role, _union(u.bbox for u in us), panels,
                        us[0].main.font, us[0].main.size, us[0].main.layer or None, False, rows)
        occluded.append(e)

    return ArtworkModel(source=pdf_path, page_size=(round(page_rect.width, 2), round(page_rect.height, 2)),
                        panels=panels, elements=drafts, occluded_text=occluded, warnings=warnings)


def _drawing_clusters(drawings: list[dict]) -> list[tuple[pymupdf.Rect, int]]:
    """Union-find clusters of touching drawing bboxes -> (union bbox, member count)."""
    rects = [pymupdf.Rect(d["rect"]) for d in drawings if not pymupdf.Rect(d["rect"]).is_empty]
    par = list(range(len(rects)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i, a in enumerate(rects):
        ea = a + (-1, -1, 1, 1)
        for j in range(i + 1, len(rects)):
            if ea.intersects(rects[j]):
                par[find(i)] = find(j)
    groups: dict[int, list[pymupdf.Rect]] = {}
    for i, r in enumerate(rects):
        groups.setdefault(find(i), []).append(r)
    return [(_union(g), len(g)) for g in groups.values()]


# --------------------------------------------------------------------------- find_text
def _as_model(model_or_pdf: ArtworkModel | str | Path) -> ArtworkModel:
    return model_or_pdf if isinstance(model_or_pdf, ArtworkModel) else parse_artwork(model_or_pdf)


_QMAP = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"',
         "–": "-", "—": "-", "−": "-", "\u00a0": " "}
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
# whitespace between a number and its unit ("480 g" == "480g") is not significant
_NUM_UNIT_GAP = re.compile(r"(?<=\d)\s+(?=(?:kg|mg|mcg|g|oz|lbs?|ml|cl|l|kj|kcal)\b|%)", re.I)


def _canon(text: str) -> tuple[str, list[int]]:
    """Canonical lower-case form (single spaces, straight quotes, no number-unit gap) and a map
    from each canonical char back to its index in `text`."""
    drop: set[int] = set()
    for m in _NUM_UNIT_GAP.finditer(text):
        drop.update(range(m.start(), m.end()))
    out: list[str] = []
    idx: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        if i in drop:
            continue
        ch = _QMAP.get(ch, ch)
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
                prev_space = True
        else:
            lo = ch.lower()
            out.append(lo if len(lo) == 1 else ch)
            idx.append(i)
            prev_space = False
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def _nums(s: str) -> list[str]:
    return sorted(n.replace(",", ".") for n in _NUM_RE.findall(s))


def _numeric_boundary_ok(low: str, s: int, e: int) -> bool:
    """A query starting/ending with a digit must not be a fragment of a longer number."""
    if low[s:s + 1].isdigit() and s > 0 and (low[s - 1].isdigit() or (low[s - 1] in ".," and s > 1
                                                                      and low[s - 2].isdigit())):
        return False
    if low[e - 1:e].isdigit() and e < len(low) and (low[e].isdigit() or (
            low[e] in ".," and e + 1 < len(low) and low[e + 1].isdigit())):
        return False
    return True


def _squash(text: str) -> str:
    """Canonical text with ALL whitespace removed (for char-level matching on justified lines)."""
    return re.sub(r"\s+", "", _canon(text)[0])


def _line_chars(page: pymupdf.Page, line_bbox) -> list[tuple[str, pymupdf.Rect]]:
    """Characters (in reading order) of the printed line(s) that coincide with `line_bbox`."""
    lb = pymupdf.Rect(line_bbox)
    area = max(lb.get_area(), 1e-6)
    chars: list[tuple[str, pymupdf.Rect]] = []
    try:
        raw = page.get_text("rawdict", clip=lb + (-2, -2, 2, 2))
    except Exception:
        return chars
    for blk in raw.get("blocks", []):
        for pl in blk.get("lines", []):
            inter = pymupdf.Rect(pl["bbox"]) & lb
            if inter.is_empty or inter.get_area() < 0.5 * min(area, max(pymupdf.Rect(pl["bbox"]).get_area(), 1e-6)):
                continue
            for sp in pl.get("spans", []):
                for ch in sp.get("chars", []):
                    c = ch.get("c", "")
                    if c and not c.isspace():
                        chars.append((c, pymupdf.Rect(ch["bbox"])))
    return chars


def _segment_bbox(page: pymupdf.Page | None, ln: ArtworkLine, seg: str, offset: int,
                  size: float | None) -> BBox:
    """Tight bbox of `seg` (which starts `offset` chars into the printed line `ln`).

    1. segment covers >= ~90% of the line -> the line's own bbox;
    2. else x-extent from the line's raw characters (robust on justified text, unlike
       search_for which returns single words there);
    3. else a search_for hit accepted only if it is >= 0.8x the expected text width;
    4. else proportional position inside the line.
    y is always clamped to the line bbox.
    """
    lb = pymupdf.Rect(ln.bbox)
    full = " ".join(ln.text.split())
    if len(seg) >= 0.9 * max(len(full), 1) or page is None:
        return _bb(lb)
    horiz = lb.width >= lb.height

    def clamp(r: pymupdf.Rect) -> BBox:
        if horiz:
            return _bb(pymupdf.Rect(max(r.x0, lb.x0), lb.y0, min(r.x1, lb.x1), lb.y1))
        return _bb(pymupdf.Rect(lb.x0, max(r.y0, lb.y0), lb.x1, min(r.y1, lb.y1)))

    # 2) raw characters of this line
    target = _squash(seg)
    if target:
        chars = _line_chars(page, lb)
        flat = "".join(_squash(c) or c.lower() for c, _ in chars)
        # map flat index -> char index (a char may squash to several / zero chars)
        idx_map: list[int] = []
        for i, (c, _) in enumerate(chars):
            idx_map += [i] * len(_squash(c) or c.lower())
        if len(idx_map) == len(flat):
            pos = [m for m in range(len(flat)) if flat.startswith(target, m)]
            if pos:
                lead = len(_squash(" ".join(ln.text.split())[:max(offset, 0)]))
                m = min(pos, key=lambda p: abs(p - lead))
                sel = chars[idx_map[m]: idx_map[m + len(target) - 1] + 1]
                rect = pymupdf.Rect(sel[0][1])
                for _, r in sel[1:]:
                    rect |= r
                return clamp(rect)
    # 3) search_for with a width sanity check
    fs = size or (lb.height if horiz else lb.width) * 0.85
    try:
        want_w = pymupdf.get_text_length(seg, fontname="helv", fontsize=fs)
        hits = page.search_for(seg, clip=lb + (-1.5, -1.5, 1.5, 1.5))
    except Exception:
        hits, want_w = [], 0.0
    ok = [h for h in hits if (h.width if horiz else h.height) >= 0.8 * want_w * 0.85]
    if ok:
        frac = (offset + len(seg) / 2) / max(len(full), 1)
        want = (lb.x0 + frac * lb.width) if horiz else (lb.y0 + frac * lb.height)
        best = min(ok, key=lambda h: abs((_center(h)[0] if horiz else _center(h)[1]) - want))
        return clamp(best)
    # 4) proportional
    a, b = offset / max(len(full), 1), (offset + len(seg)) / max(len(full), 1)
    if horiz:
        return _bb(pymupdf.Rect(lb.x0 + a * lb.width, lb.y0, lb.x0 + b * lb.width, lb.y1))
    return _bb(pymupdf.Rect(lb.x0, lb.y0 + a * lb.height, lb.x1, lb.y0 + b * lb.height))


def find_text_ex(model_or_pdf: ArtworkModel | str | Path, query: str) -> list[dict]:
    """Locate text in VISIBLE print text. Returns dicts
    {bbox, element_id, matched_text, exact, score}, one per matched line piece; [] if not found.

    Two passes. (1) EXACT: normalized (case, whitespace, curly quotes, "480 g" == "480g")
    substring match in EVERY element; if anything matches exactly anywhere, only exact hits are
    returned. (2) FUZZY (only if no exact hit anywhere; queries of 8+ chars): rapidfuzz
    partial match >= 90, snapped to word boundaries, and REJECTED unless its number tokens equal
    the query's (so "Honey (9%)" never lands on printed "Honey (1%)").
    Each line piece is tightened with page.search_for (nearest hit to the expected offset); if
    that is unavailable the printed line's bbox is returned.
    """
    model = _as_model(model_or_pdf)
    q, _ = _canon(query)
    if not q:
        return []

    prepared = []  # (element, joined text, [(start, end, line)], canonical text, canon->joined map)
    for el in model.elements:
        if not el.lines:
            continue
        joined, spans, pos = "", [], 0
        for ln in el.lines:
            if joined:
                joined += " "
                pos += 1
            spans.append((pos, pos + len(ln.text), ln))
            joined += ln.text
            pos += len(ln.text)
        low, cmap = _canon(joined)
        if low:
            prepared.append((el, joined, spans, low, cmap))

    # (element, joined, spans, canonical start, canonical end, exact, score)
    found: list[tuple] = []
    for el, joined, spans, low, cmap in prepared:
        start = low.find(q)
        while start != -1:
            if _numeric_boundary_ok(low, start, start + len(q)):
                found.append((el, joined, spans, cmap, start, start + len(q), True, 100.0))
            start = low.find(q, start + 1)
    if not found and len(q) >= 8:
        qn = _nums(q)
        for el, joined, spans, low, cmap in prepared:
            if len(q) > len(low):
                continue
            al = fuzz.partial_ratio_alignment(q, low, score_cutoff=90)
            if al is None or al.dest_end <= al.dest_start:
                continue
            s, e = al.dest_start, al.dest_end
            while s > 0 and low[s - 1] != " ":
                s -= 1
            while e < len(low) and low[e] != " ":
                e += 1
            if _nums(low[s:e]) != qn:
                continue
            found.append((el, joined, spans, cmap, s, e, False, float(al.score)))

    doc = None
    try:
        doc = pymupdf.open(model.source)
        page = doc[0]
    except Exception:
        page = None
    out: list[dict] = []
    seen: set[tuple] = set()
    try:
        for el, joined, spans, cmap, cs, ce, exact, score in found:
            s, e = cmap[cs], cmap[ce - 1] + 1  # range in joined text
            for ls, le, ln in spans:
                if not (s < le and e > ls):
                    continue
                seg = joined[max(s, ls):min(e, le)].strip()
                if not seg:
                    continue
                bbox = _segment_bbox(page, ln, seg, max(s, ls) - ls, el.size)
                key = tuple(round(v, 1) for v in bbox)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"bbox": bbox, "element_id": el.id, "matched_text": seg,
                            "exact": exact, "score": score})
    finally:
        if doc is not None:
            doc.close()
    return out


def find_text(model_or_pdf: ArtworkModel | str | Path, query: str) -> list[BBox]:
    """Rects (one per matched line piece, callers can union them) of `query` in visible print
    text; [] if not found. See find_text_ex for the matching rules and richer results."""
    return [h["bbox"] for h in find_text_ex(model_or_pdf, query)]


# --------------------------------------------------------------------------- render
def hide_guide_layers(doc: pymupdf.Document) -> int:
    """Switch off every top-level layer group except DESIGN (the dieline / guide text lives in the
    top-level "FOLDING CARTON_DYNAMIC.ARD" group; child layers are not honoured by viewers).
    Uses the layer UI config, so it affects rendering of this open document. No-op without a
    DESIGN layer or without layers. Returns the number of groups switched off."""
    try:
        cfg = doc.layer_ui_configs()
    except Exception:
        return 0
    if not any((c.get("text") or "").strip().upper() == DESIGN_LAYER for c in cfg):
        return 0
    n = 0
    for c in cfg:
        name = (c.get("text") or "").strip()
        if c.get("depth", 0) == 0 and name.upper() != DESIGN_LAYER and c.get("on"):
            try:
                doc.set_layer_ui_config(c["number"], 2)
                n += 1
            except Exception:
                pass
    return n


def guide_ocg_xrefs(doc: pymupdf.Document) -> list[int]:
    """xrefs of all optional-content groups that are not the DESIGN layer (for the proof file)."""
    try:
        ocgs = doc.get_ocgs()
    except Exception:
        return []
    if not any((o.get("name") or "").strip().upper() == DESIGN_LAYER for o in ocgs.values()):
        return []
    return [x for x, o in ocgs.items() if (o.get("name") or "").strip().upper() != DESIGN_LAYER]


def render_png(pdf_path: str | Path, out_path: str | Path, dpi: int = 110,
               highlights: list[tuple[BBox, str]] | None = None) -> float:
    """Render page 1 to PNG with numbered highlight boxes. Returns scale (pixels per PDF point)."""
    scale = dpi / 72
    with pymupdf.open(str(pdf_path)) as doc:
        hide_guide_layers(doc)
        page = doc[0]
        palette = [(0.9, 0.1, 0.1), (0.0, 0.45, 0.9), (0.0, 0.6, 0.2), (0.85, 0.45, 0.0),
                   (0.6, 0.1, 0.7), (0.0, 0.6, 0.6)]
        for i, (bbox, label) in enumerate(highlights or [], 1):
            col = palette[(i - 1) % len(palette)]
            r = pymupdf.Rect(bbox) + (-2, -2, 2, 2)
            page.draw_rect(r, color=col, width=2.0, fill=col, fill_opacity=0.12, stroke_opacity=1)
            tag = f"{i}" + (f" {label[:26]}" if label else "")
            tw = pymupdf.get_text_length(tag, fontname="helv", fontsize=9) + 6
            tag_r = pymupdf.Rect(r.x0, r.y0 - 12, r.x0 + tw, r.y0)
            if tag_r.y0 < 0:
                tag_r.move(0, r.height + 12)
            page.draw_rect(tag_r, color=col, fill=col)
            page.insert_text((tag_r.x0 + 3, tag_r.y1 - 3), tag, fontname="helv", fontsize=9,
                             color=(1, 1, 1))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(str(out_path))
    return scale


# --------------------------------------------------------------------------- CLI
def _main(argv: list[str]) -> int:
    pdf = argv[1] if len(argv) > 1 else "inputs/artwork.pdf"
    model = parse_artwork(pdf)
    out = Path("outputs/artwork_model.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(model.model_dump_json(indent=2))
    print(f"{'id':7} {'role':22} {'kind':8} {'panel':26} {'vis':4} text")
    for e in model.elements + model.occluded_text:
        print(f"{e.id:7} {e.role:22} {e.kind:8} {e.panel:26} {str(e.visible):4} {e.text[:70]}")
    for w in model.warnings:
        print(f"WARNING: {w}")
    print(f"\npanels: {[(p.name, p.bbox, p.is_pdp) for p in model.panels]}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
