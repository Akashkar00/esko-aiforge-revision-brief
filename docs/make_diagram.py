"""Render docs/architecture.png (left-to-right pipeline diagram) with Pillow.

Run:  uv run python docs/make_diagram.py
Pillow is already a project dependency; no graphviz or matplotlib needed.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).with_name("architecture.png")
W, H, S = 1700, 860, 2  # design size; drawn at S x then downscaled for anti-aliasing

DET = {"line": (38, 99, 168), "fill": (227, 238, 250), "head": (38, 99, 168)}
AI = {"line": (196, 87, 26), "fill": (252, 233, 220), "head": (196, 87, 26)}
IO = {"line": (110, 110, 110), "fill": (243, 243, 243), "head": (90, 90, 90)}
INK = (30, 36, 44)
MUTED = (90, 98, 108)

FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
BOLD_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in (BOLD_CANDIDATES if bold else []) + FONT_CANDIDATES:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size * S)
                if bold and p in FONT_CANDIDATES:
                    pass
                return f
            except OSError:
                continue
    return ImageFont.load_default(size=size * S)


img = Image.new("RGB", (W * S, H * S), "white")
d = ImageDraw.Draw(img)
F_T, F_B, F_S, F_H = font(17, True), font(14), font(13), font(26, True)


def sc(v):
    return v * S


def wrap(text: str, f, max_w: float) -> list[str]:
    out, line = [], ""
    for word in text.split():
        t = (line + " " + word).strip()
        if f.getlength(t) <= max_w * S:
            line = t
        else:
            out.append(line)
            line = word
    if line:
        out.append(line)
    return out


def box(x, y, w, h, title, body, pal, tag=None):
    d.rounded_rectangle([sc(x), sc(y), sc(x + w), sc(y + h)], radius=sc(9), fill=pal["fill"],
                        outline=pal["line"], width=sc(2))
    ty = y + 9
    for ln in wrap(title, F_T, w - 20):
        d.text((sc(x + 10), sc(ty)), ln, font=F_T, fill=pal["head"])
        ty += 21
    ty += 2
    for para in body:
        for ln in wrap(para, F_B, w - 20):
            d.text((sc(x + 10), sc(ty)), ln, font=F_B, fill=INK)
            ty += 18
        ty += 2
    if tag:
        tw = F_S.getlength(tag) / S + 12
        d.rounded_rectangle([sc(x + w - tw - 6), sc(y - 9), sc(x + w - 6), sc(y + 11)], radius=sc(6),
                            fill=pal["line"])
        d.text((sc(x + w - tw), sc(y - 7)), tag, font=F_S, fill="white")


def arrow(pts, color=(70, 78, 90), both=False, dash=False, width=2):
    pts = [(sc(x), sc(y)) for x, y in pts]
    for a, b in zip(pts, pts[1:]):
        if dash:
            L = math.dist(a, b)
            n = int(L // (14 * S))
            for i in range(0, n, 2):
                t0, t1 = i / n, min((i + 1) / n, 1)
                d.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                        (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=color, width=sc(width))
        else:
            d.line([a, b], fill=color, width=sc(width))

    def head(p, q):
        ang = math.atan2(p[1] - q[1], p[0] - q[0])
        L = 11 * S
        d.polygon([p, (p[0] - L * math.cos(ang - 0.45), p[1] - L * math.sin(ang - 0.45)),
                   (p[0] - L * math.cos(ang + 0.45), p[1] - L * math.sin(ang + 0.45))], fill=color)

    head(pts[-1], pts[-2])
    if both:
        head(pts[0], pts[1])


def label(x, y, text, f=None, fill=MUTED, anchor="la"):
    d.text((sc(x), sc(y)), text, font=f or F_S, fill=fill, anchor=anchor)


# ---- title and column headers
d.text((sc(20), sc(14)), "Artwork change request  ->  verified revision brief", font=F_H, fill=INK)
for x, t in [(20, "INPUTS"), (250, "PARSERS"), (570, "STRUCTURED DATA"), (820, "IMPACT ENGINE"),
             (1170, "BRIEF AND QUESTIONS"), (1440, "REVIEW AND EXPORT")]:
    label(x, 58, t, font(13, True), MUTED)
    d.line([sc(x), sc(78), sc(x + 40), sc(78)], fill=(190, 196, 204), width=sc(2))

# ---- column 1: inputs
box(20, 130, 190, 130, "Artwork PDF", ["Esko DeskPack carton, live vector text, optional content layers"], IO)
box(20, 420, 190, 110, "Change-request email", ["Free text from the brand or marketing team"], IO)
box(20, 610, 190, 100, "Content sheet", ["XLSX spec (optional): label ID, ingredients, nutrition"], IO)

# ---- column 2: parsers
box(250, 118, 280, 165, "Artwork parser",
    ["PyMuPDF text trace and OCG layers; panels derived from the artwork-panel layer; occlusion by paint order; "
     "barcode and logo clusters. Exact bounding boxes."], DET, "deterministic")
box(250, 300, 280, 84, "Logo and mark labelling",
    ["Gemini vision names each cropped mark. Optional."], AI, "AI")
box(250, 410, 280, 84, "Email extraction",
    ["Gemini structured output: changes with verbatim quotes."], AI, "AI")
box(250, 508, 280, 100, "Fallback and verification",
    ["Regex extractor when no AI. Quotes checked against the email as a normalised word sequence (numbers must match)."],
    DET, "deterministic")
box(250, 630, 280, 84, "Spec parser", ["openpyxl: fields, nutrition by basis."], DET, "deterministic")

# ---- column 3: structured data
box(570, 118, 200, 250, "Artwork element graph",
    ["Elements: text, kind, role, panel, bbox, font, layer, visible.",
     "Panels with PDP flag. Occluded (hidden) text listed separately."], DET)
box(570, 420, 200, 200, "Verified changes and spec fields",
    ["Each change: action, current and new value, quote, grounded flag, confidence."], DET)

# ---- column 4: impact engine (container)
d.rounded_rectangle([sc(820), sc(100), sc(1110), sc(740)], radius=sc(12), outline=(150, 156, 166),
                    width=sc(2), fill=(250, 250, 251))
box(832, 118, 266, 135, "YAML rulebook",
    ["Triggers, effects, questions and citations (21 CFR 101.x, GS1, 7 CFR 205). Editable without Python."],
    DET, "deterministic")
box(832, 268, 266, 105, "Computations",
    ["oz and lb-oz, servings, minimum type height from PDP area, %DV checks, number-aware matching."],
    DET, "deterministic")
box(832, 388, 266, 115, "Conflict detectors",
    ["Spec vs artwork, claim vs recipe, hidden text, placement of net quantity."], DET, "deterministic")
box(832, 520, 266, 150, "LLM ripple pass",
    ["Gemini proposes extra impacts. Element ids are validated; rows are tagged AI-suggested, "
     "confidence capped at 0.6, start as needs-input."], AI, "AI")
label(965, 686, "Locations always come from parsed geometry,", F_S, MUTED, "ma")
label(965, 704, "never from the model.", F_S, MUTED, "ma")

# ---- column 5: brief and questions
box(1170, 118, 220, 195, "Revision brief",
    ["Rows with element, current value, new value, location, reason, source, evidence, confidence, "
     "status: proposed, needs input, hold."], DET, "deterministic")
box(1170, 400, 220, 140, "Clarifying questions",
    ["Options plus the citation that explains why it is being asked."], DET)
box(1170, 600, 220, 70, "User", ["Answers, or leaves TBC"], IO)

# ---- column 6: review + export
box(1440, 118, 240, 195, "Review UI (Streamlit)",
    ["Click a row to highlight it on the artwork. Accept, edit or reject each row. Export gate for "
     "TBC and HOLD items."], DET)
for i, (t, b) in enumerate([("Brief XLSX", "7 sheets"), ("Brief PDF", "table, conflicts, questions"),
                            ("Annotated proof PDF", "numbered boxes on the artwork"),
                            ("Audit JSON", "decisions, hashes, AI status")]):
    box(1440, 400 + i * 80, 240, 68, t, [b], DET)

# ---- arrows
arrow([(210, 195), (250, 195)])                      # artwork -> parser
arrow([(210, 195), (230, 195), (230, 342), (250, 342)])  # artwork -> logo labelling
arrow([(210, 475), (230, 475), (230, 452), (250, 452)])  # email -> extraction
arrow([(210, 475), (230, 475), (230, 558), (250, 558)])  # email -> fallback
arrow([(210, 660), (250, 660)])                      # content sheet -> spec parser
arrow([(530, 200), (570, 200)])                      # parser -> graph
arrow([(530, 342), (550, 342), (550, 300), (570, 300)])  # labels -> graph
arrow([(530, 452), (550, 452), (550, 500), (570, 500)])  # AI extract -> verified
arrow([(530, 558), (570, 558)])                      # fallback -> verified
arrow([(530, 672), (550, 672), (550, 590), (570, 590)])  # spec -> verified
arrow([(770, 243), (800, 243), (800, 185), (832, 185)])  # graph -> engine
arrow([(770, 520), (800, 520), (800, 330), (832, 330)])  # changes -> engine
arrow([(1110, 215), (1170, 215)])                    # engine -> brief
arrow([(1110, 470), (1170, 470)])                    # engine -> questions
arrow([(1280, 540), (1280, 600)], both=True)         # questions <-> user
arrow([(1280, 670), (1280, 790), (965, 790), (965, 740)], dash=True)  # answers -> re-run
label(985, 768, "answers re-run the analysis", F_S, MUTED, "la")
arrow([(1390, 215), (1440, 215)])                    # brief -> review
arrow([(1560, 313), (1560, 400)])                    # review -> exports

# ---- legend
lx, ly = 20, 800
d.rounded_rectangle([sc(lx), sc(ly), sc(lx + 22), sc(ly + 22)], radius=sc(4), fill=DET["fill"], outline=DET["line"], width=sc(2))
label(lx + 32, ly + 3, "Deterministic: reproducible, no model involved", F_B, INK)
d.rounded_rectangle([sc(lx + 360), sc(ly), sc(lx + 382), sc(ly + 22)], radius=sc(4), fill=AI["fill"], outline=AI["line"], width=sc(2))
label(lx + 392, ly + 3, "AI (Gemini): optional, cached, validated", F_B, INK)
d.rounded_rectangle([sc(lx + 690), sc(ly), sc(lx + 712), sc(ly + 22)], radius=sc(4), fill=IO["fill"], outline=IO["line"], width=sc(2))
label(lx + 722, ly + 3, "Input / human", F_B, INK)
label(20, 832, "Without credentials the AI boxes are skipped and the app runs in rules-only mode.", F_S, MUTED)

img = img.resize((W, H), Image.LANCZOS)
img.save(OUT, optimize=True)
print("wrote", OUT, img.size)
