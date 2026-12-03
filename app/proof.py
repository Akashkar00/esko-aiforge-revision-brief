"""Annotated proof PDF: the original artwork plus numbered boxes for every brief row, and a legend page.

Boxes are real PDF annotations (rect + filled free-text label) so a reviewer can select/hover/delete
them in any PDF viewer; the row's change is in the annotation popup text.

This module also holds the geometry shared with the UI overlays (merged line boxes, dashed target
zones, panel outlines), so the proof and the screen always draw the same shapes.
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from app.export import (included_rows, normalize_keys, pdf_safe, status_text,
                        summary_line)
from app.models_brief import Brief, BriefRow

RED = (0.85, 0.10, 0.10)       # change
AMBER = (0.93, 0.58, 0.00)     # needs input
PURPLE = (0.50, 0.20, 0.72)    # hold
GREEN = (0.36, 0.66, 0.16)     # do-not-change (faint)
GREY = (0.45, 0.45, 0.45)
WHITE = (1, 1, 1)

_COLOR = {"Accept": RED, "Edit": RED, "Needs input": AMBER, "Hold": PURPLE}

PanelT = tuple[str, tuple, bool]   # (name, bbox, is_pdp)


# ============================================================================ shared geometry
def panels_from_model(model) -> list[PanelT]:
    return [(p.name, tuple(p.bbox), bool(p.is_pdp)) for p in model.panels]


def merge_rects(rects: list, pad_h: float = 1.5, pad_v: float = 0.75) -> list[pymupdf.Rect]:
    """Merge rects that sit on consecutive lines of the same text block into one padded box.

    Two rects merge when the second starts on the next line (just below the first, small gap) and
    they overlap horizontally; side-by-side pieces on one line stay separate. Result is padded by
    `pad_h` / `pad_v` points and sorted top-left first."""
    rs = sorted((pymupdf.Rect(r) for r in rects), key=lambda r: (round(r.y0, 1), r.x0))
    groups: list[dict] = []
    for r in rs:
        for g in groups:
            last = g["last"]
            h = min(last.height, r.height) or 1.0
            below = r.y0 - last.y0 > 0.5 * h
            gap = r.y0 - last.y1
            xov = min(last.x1, r.x1) - max(last.x0, r.x0)
            if below and gap <= 0.6 * h and xov > 0:
                g["box"] |= r
                g["last"] = r
                break
        else:
            groups.append({"box": pymupdf.Rect(r), "last": r})
    boxes = [g["box"] + (-pad_h, -pad_v, pad_h, pad_v) for g in groups]
    return sorted(boxes, key=lambda b: (b.y0, b.x0))


def _union(bbs) -> pymupdf.Rect:
    it = iter(bbs)
    u = pymupdf.Rect(next(it))
    for b in it:
        u |= pymupdf.Rect(b)
    return u


def target_zone(row: BriefRow, panels: list[PanelT]) -> pymupdf.Rect | None:
    """Dashed target zone for a row that has no printed text to box: the bottom 30% of the PDP for
    the PDP-placement row, the named panel otherwise, the whole dieline for a carton row. None
    when the row is not on the artwork at all (e.g. the content sheet)."""
    if not panels:
        return None
    loc = row.location or ""
    low = loc.lower()
    head = re.split(r"\s+[—–-]\s+", loc, maxsplit=1)[0].strip().lower()
    if "non-artwork" in low or "content sheet" in head:
        return None
    if "whole carton" in low or "dieline" in head:
        return _union(p[1] for p in panels)
    panel = next((p for p in panels if p[0].lower() == head), None)
    if panel is None and ("pdp" in low or "principal display" in low):
        panel = next((p for p in panels if p[2]), None)
    if panel is None:
        return None
    x0, y0, x1, y1 = panel[1]
    if re.search(r"bottom\s*30", low):
        return pymupdf.Rect(x0, y1 - 0.30 * (y1 - y0), x1, y1)
    return pymupdf.Rect(x0, y0, x1, y1)


def row_shapes(row: BriefRow, panels: list[PanelT]) -> list[tuple[str, pymupdf.Rect]]:
    """[(kind, rect)] to draw for a row: merged padded line boxes ("rect"), or one dashed target
    zone ("zone") when the row has no rects; [] if it is not on the artwork."""
    if row.rects:
        return [("rect", b) for b in merge_rects(row.rects)]
    z = target_zone(row, panels)
    return [("zone", z)] if z is not None else []


def not_on_artwork(brief_rows: list[BriefRow], panels: list[PanelT]) -> list[BriefRow]:
    return [r for r in brief_rows if not row_shapes(r, panels)]


# ============================================================================ text helpers
def _flat(s: str) -> str:
    """Latin-1-ish text for the base-14 Helvetica used in annotations and the legend."""
    s = pdf_safe(s)
    for a, b in (("—", "-"), ("–", "-"), ("…", "..."), ("‘", "'"), ("’", "'"),
                 ("“", '"'), ("”", '"')):
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def _clip(s: str, n: int) -> str:
    s = " ".join(_flat(s).split())
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def _wrap(text: str, width: float, fontsize: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if pymupdf.get_text_length(trial, fontname="helv", fontsize=fontsize) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


# ============================================================================ page drawing
def _keep_outlines(page: pymupdf.Page, brief: Brief, pdf_path: str,
                   change_boxes: list[pymupdf.Rect]) -> int:
    """Faint dashed green outlines for do-not-change items that are plain text on the artwork.
    Skipped when they would sit on a change box or span more than 3 lines."""
    try:
        from app.artwork import find_text, parse_artwork
        model = parse_artwork(pdf_path)
    except Exception:
        return 0
    n = 0
    for k in brief.do_not_change:
        cv = (k.current_value or "").strip()
        if len(cv) < 6 or cv in ("—", "-"):
            continue
        try:
            rects = find_text(model, cv)
        except Exception:
            continue
        if not rects or len(rects) > 3:
            continue
        for bb in rects:
            r = pymupdf.Rect(bb) + (-1.5, -1.0, 1.5, 1.0)
            if min(r.width, r.height) > 30:   # curved / rotated display text: a box would mislead
                continue
            if any(r.intersects(c) for c in change_boxes):
                continue
            a = page.add_rect_annot(r)
            a.set_colors(stroke=GREEN)
            a.set_border(width=0.8, dashes=[2, 2])
            a.set_opacity(0.7)
            a.set_info(title="Do not change", content=_clip(f"{k.element}: {k.reason}", 200))
            a.update()
            n += 1
    return n


def _panel_outlines(page: pymupdf.Page, panels: list[PanelT]) -> None:
    """Thin grey dashed panel outlines (the dieline fold lines are switched off in the proof)."""
    for _, bb, _ in panels:
        page.draw_rect(pymupdf.Rect(bb), color=GREY, width=0.6, dashes="[3 3] 0", overlay=True)


def _place_label(r: pymupdf.Rect, tw: float, lh: float, placed: list[pymupdf.Rect],
                 page_rect: pymupdf.Rect, words: list[pymupdf.Rect] | None = None,
                 boxes: list[pymupdf.Rect] | None = None) -> pymupdf.Rect:
    """Pick the label rect next to box `r` that covers the least text / other boxes / other labels
    (never overlapping an earlier label if avoidable) and stays on the page."""
    cands: list[pymupdf.Rect] = []
    step = tw + 2
    cands.append(pymupdf.Rect(r.x0 - tw - 1, r.y0, r.x0 - 1, r.y0 + lh))            # left margin
    for k in range(0, 3):                                                            # above
        x = r.x0 + k * step
        cands.append(pymupdf.Rect(x, r.y0 - lh, x + tw, r.y0))
    cands.append(pymupdf.Rect(r.x1 + 1, r.y0, r.x1 + 1 + tw, r.y0 + lh))            # right
    for k in range(0, 3):                                                            # below
        x = r.x0 + k * step
        cands.append(pymupdf.Rect(x, r.y1, x + tw, r.y1 + lh))
    best, best_score = None, None
    for i, c in enumerate(cands):
        if c.x0 < page_rect.x0 or c.y0 < page_rect.y0 or c.x1 > page_rect.x1 or c.y1 > page_rect.y1:
            continue
        score = 1000.0 * sum((c & p).get_area() for p in placed)
        score += 3.0 * sum((c & b).get_area() for b in (boxes or []) if b != r)
        score += sum((c & w).get_area() for w in (words or []))
        gap = max(r.x0 - c.x1, c.x0 - r.x1, r.y0 - c.y1, c.y0 - r.y1, 0.0)
        score += 6.0 * gap + i * 0.01
        if best_score is None or score < best_score:
            best, best_score = c, score
    if best is not None:
        return best
    c = cands[1]    # crowded: stack upwards until free
    for _ in range(40):
        if not any(p.intersects(c) for p in placed):
            break
        c = pymupdf.Rect(c.x0, c.y0 - lh - 1, c.x1, c.y1 - lh - 1)
    return c


def annotated_proof(pdf_path: str | Path, brief: Brief, decisions: dict | None = None,
                    show_keep: bool = False) -> bytes:
    from app.artwork import guide_ocg_xrefs, parse_artwork

    normalize_keys(brief)
    doc = pymupdf.open(str(pdf_path))
    n_orig = doc.page_count
    page = doc[0]
    try:
        panels = panels_from_model(parse_artwork(str(pdf_path)))
    except Exception:
        panels = []

    # dieline guide text covers the art: keep only the DESIGN layer on (a viewer can re-enable)
    guides = guide_ocg_xrefs(doc)
    if guides:
        try:
            doc.set_layer(-1, off=guides)
            _panel_outlines(page, panels)
        except Exception:
            pass

    pw = page.rect.width
    fs = max(7.5, min(12.0, pw / 150))   # label font size scales with the artboard
    lh = fs + 3
    words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
    placed: list[pymupdf.Rect] = []
    inc = included_rows(brief, decisions)

    shapes_by_row = [(row, dec, nv, row_shapes(row, panels)) for row, dec, nv in inc]
    change_boxes = [r for _, _, _, sh in shapes_by_row for kind, r in sh if kind == "rect"]
    all_boxes = change_boxes
    if show_keep:
        _keep_outlines(page, brief, str(pdf_path), change_boxes)

    for row, dec, nv, shapes in shapes_by_row:
        col = _COLOR.get(dec, RED)
        note = _clip(f"{row.element}: {row.current_value} -> {nv}", 400)
        title = f"{row.id} [{status_text(row, decisions)}]"
        for i, (kind, r) in enumerate(shapes):
            a = page.add_rect_annot(r)
            a.set_colors(stroke=col)
            if kind == "zone":
                a.set_border(width=1.4, dashes=[5, 3])
                note_z = note + " (target zone, not printed text)"
                a.set_info(title=title, content=_clip(note_z, 400))
            else:
                a.set_border(width=1.6)
                a.set_info(title=title, content=note)
            a.update()
            if i:   # one label per row
                continue
            tag = _flat(row.id)
            tw = pymupdf.get_text_length(tag, fontname="helv", fontsize=fs) + 8
            lab = _place_label(r, tw, lh, placed, page.rect, words, change_boxes)
            placed.append(lab)
            lab = lab & page.rect if (lab & page.rect).get_area() > 0 else lab
            ft = page.add_freetext_annot(lab, tag, fontsize=fs, fontname="helv", text_color=WHITE,
                                         fill_color=col, align=1)
            ft.set_info(title=title)   # keep /Contents = the label text
            ft.update()

    _legend_pages(doc, brief, inc, decisions, show_keep, panels)
    out = doc.tobytes(deflate=True)
    assert doc.page_count >= n_orig + 1
    doc.close()
    return out


def _legend_pages(doc: pymupdf.Document, brief: Brief, inc: list, decisions: dict | None,
                  show_keep: bool, panels: list[PanelT]) -> None:
    W, H = 842, 595
    M = 36
    fs, lh = 8.5, 10.5
    cols = {"num": M, "el": M + 34, "st": M + 190, "loc": M + 290, "chg": M + 440}
    cw = W - M - cols["chg"]
    page = None
    y = 0.0

    key = [("Change (proposed / accepted / edited)", RED, "solid"), ("Needs input (TBC)", AMBER, "solid"),
           ("Hold", PURPLE, "solid"), ("Dashed box = target zone (no printed text yet)", GREY, "dash")]
    if show_keep:
        key.append(("Do not change (dashed outline)", GREEN, "dash"))

    def new_page(first: bool) -> None:
        nonlocal page, y
        page = doc.new_page(width=W, height=H)
        y = M
        page.insert_text((M, y + 8), "Annotated proof - legend" if first else "Annotated proof - legend (cont.)",
                         fontname="hebo", fontsize=15, color=(0.1, 0.16, 0.07))
        y += 26
        if first:
            x = M
            for label, c, sty in key:
                rr = pymupdf.Rect(x, y, x + 10, y + 10)
                page.draw_rect(rr, color=c, fill=c if sty == "solid" else None, width=1.5,
                               dashes="[2 2] 0" if sty == "dash" else None)
                page.insert_text((x + 14, y + 8.5), label, fontname="helv", fontsize=8.5, color=(0.2, 0.2, 0.2))
                x += 14 + pymupdf.get_text_length(label, fontname="helv", fontsize=8.5) + 16
            y += 18
            page.insert_text((M, y + 6), _clip(summary_line(brief, decisions), 170),
                             fontname="helv", fontsize=8.5, color=(0.2, 0.2, 0.2))
            y += 14
            page.insert_text((M, y + 6), _clip("Each numbered box on page 1 matches a row here and in the brief. "
                                              "Hover a box in a PDF viewer to read the change. Dieline guide "
                                              "layers are switched off; grey dashed lines are the panel edges.", 200),
                             fontname="helv", fontsize=8, color=(0.4, 0.4, 0.4))
            y += 18
        page.draw_rect(pymupdf.Rect(M, y, W - M, y + 15), color=None, fill=(0.357, 0.659, 0.161))
        for k, label in (("num", "#"), ("el", "Element"), ("st", "Status"), ("loc", "Location"),
                         ("chg", "Change (new value)")):
            page.insert_text((cols[k] + 3, y + 10.5), label, fontname="hebo", fontsize=8.5, color=WHITE)
        y += 18

    new_page(True)
    if not inc:
        page.insert_text((M, y + 10), "No rows in the final brief.", fontname="helv", fontsize=9)
    for row, dec, nv in inc:
        el_lines = _wrap(_flat(row.element), cols["st"] - cols["el"] - 6, fs)
        loc_lines = _wrap(_clip(row.location, 90), cols["chg"] - cols["loc"] - 6, 7.5)
        chg_lines = _wrap(_clip(nv, 260), cw - 4, fs)
        n = max(len(el_lines), len(chg_lines), len(loc_lines), 1)
        h = n * lh + 5
        if y + h > H - M:
            new_page(False)
        col = _COLOR.get(dec, RED)
        page.draw_rect(pymupdf.Rect(cols["num"], y, cols["num"] + 30, y + lh + 2), color=col, fill=col)
        page.insert_text((cols["num"] + 4, y + lh - 1), _flat(row.id), fontname="hebo", fontsize=fs, color=WHITE)
        for i, ln in enumerate(el_lines):
            page.insert_text((cols["el"] + 3, y + lh - 1 + i * lh), ln, fontname="helv", fontsize=fs)
        page.insert_text((cols["st"] + 3, y + lh - 1), _flat(status_text(row, decisions)), fontname="hebo",
                         fontsize=7, color=col)
        for i, ln in enumerate(loc_lines):
            page.insert_text((cols["loc"] + 3, y + lh - 1 + i * lh), ln, fontname="helv", fontsize=7.5,
                             color=(0.3, 0.3, 0.3))
        for i, ln in enumerate(chg_lines):
            page.insert_text((cols["chg"] + 3, y + lh - 1 + i * lh), ln, fontname="helv", fontsize=fs)
        y += h
        page.draw_line((M, y - 2), (W - M, y - 2), color=(0.88, 0.88, 0.88), width=0.5)

    missing = [r for r, _, _ in inc if not row_shapes(r, panels)]
    if missing:
        if y + 40 > H - M:
            new_page(False)
        y += 8
        page.insert_text((M, y + 8), f"Not on the artwork ({len(missing)}): tracked in the brief, nothing to box on page 1",
                         fontname="hebo", fontsize=9, color=(0.1, 0.16, 0.07))
        y += 16
        for r in missing:
            if y + 12 > H - M:
                new_page(False)
            page.insert_text((M, y + 8), _clip(f"{r.id}  {r.element}  -  {r.location}", 170), fontname="helv",
                             fontsize=8.5)
            y += 12
    if show_keep and brief.do_not_change and y + 30 < H - M:
        y += 8
        page.insert_text((M, y + 8), f"{len(brief.do_not_change)} elements are listed as do-not-change in the brief; "
                                     "those found as live text are marked with faint green dashed outlines.",
                         fontname="helv", fontsize=8, color=(0.4, 0.4, 0.4))
