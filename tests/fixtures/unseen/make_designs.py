"""Generate the synthetic unseen packaging designs used by the generalisation tests.

Each design differs from the Dancing Fish sample on purpose: no named layers, different panel
construction, different brand, wording, units and barcode drawing. Run from the repo root:

    uv run python tests/fixtures/unseen/make_designs.py

golden_grain.pdf is not generated here: it is an externally supplied test artwork.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
INK = (0.15, 0.2, 0.3)
BG = (0.96, 0.97, 0.93)


def _barcode(page: pymupdf.Page, x: float, y: float, h: float, digits: list[str], stroked: bool) -> None:
    """Bars as many thin shapes (filled rects or stroked lines) plus the human-readable digits."""
    widths = [1, 2, 1, 3, 1, 1, 2, 1, 3, 2, 1, 1, 2, 3, 1, 2, 1, 1, 3, 1, 2, 1, 2, 1, 1, 3, 1, 2]
    cx = x
    for i, w in enumerate(widths):
        if i % 2 == 0:
            if stroked:
                page.draw_line((cx + w / 2, y), (cx + w / 2, y + h), color=(0, 0, 0), width=w)
            else:
                page.draw_rect(pymupdf.Rect(cx, y, cx + w, y + h), color=None, fill=(0, 0, 0))
        cx += w + 1
    tx = x
    for d in digits:
        page.insert_text((tx, y + h + 9), d, fontsize=7, fontname="helv")
        tx += 6 * len(d) + 6


def trail_bar() -> None:
    """3-panel carton (back | front | side), outlined panels, oz-first net quantity."""
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=420)
    panels = [pymupdf.Rect(20, 20, 300, 400), pymupdf.Rect(310, 20, 590, 400), pymupdf.Rect(600, 20, 880, 400)]
    for r in panels:
        page.draw_rect(r, color=INK, width=1.2, fill=BG)
    # back panel
    page.insert_text((35, 50), "SUNNY TRAILS", fontsize=16, fontname="hebo", color=INK)
    page.insert_text((35, 80), "Ingredients: Peanuts, dates, brown rice syrup,", fontsize=9, fontname="helv")
    page.insert_text((35, 92), "whey protein isolate, cocoa butter, sea salt.", fontsize=9, fontname="helv")
    page.insert_text((35, 110), "Contains: Peanuts, Milk.", fontsize=9, fontname="hebo")
    page.draw_rect(pymupdf.Rect(35, 125, 200, 300), color=(0, 0, 0), width=1)
    y = 145
    for t, fs, fn in [("Nutrition Facts", 14, "hebo"), ("1 serving per container", 8, "helv"),
                      ("Serving size 1 bar (50 g)", 9, "hebo"), ("Calories 210", 12, "hebo"),
                      ("Total Fat 9 g", 8, "helv"), ("Sodium 120 mg", 8, "helv"),
                      ("Total Carbohydrate 22 g", 8, "helv"), ("Total Sugars 14 g", 8, "helv"),
                      ("Includes 8 g Added Sugars", 8, "helv"), ("Protein 10 g", 8, "helv")]:
        page.insert_text((40, y), t, fontsize=fs, fontname=fn)
        y += fs + 6
    page.insert_text((35, 330), "Distributed by Sunny Trails Snacks, Boise, ID", fontsize=8, fontname="helv")
    # front panel (PDP)
    page.insert_text((360, 70), "SUNNY TRAILS", fontsize=22, fontname="hebo", color=INK)
    page.insert_text((345, 130), "Peanut Butter", fontsize=28, fontname="hebo", color=INK)
    page.insert_text((360, 165), "Protein Bar", fontsize=28, fontname="hebo", color=INK)
    page.draw_rect(pymupdf.Rect(360, 185, 460, 215), color=None, fill=(0.85, 0.65, 0.2))
    page.insert_text((370, 205), "GLUTEN FREE", fontsize=11, fontname="hebo")
    page.insert_text((480, 205), "10g Protein", fontsize=11, fontname="hebo")
    page.insert_text((370, 300), "Fuel the trail ahead", fontsize=16, fontname="hebi", color=INK)
    page.insert_text((385, 380), "NET WT 1.76 OZ (50 g)", fontsize=12, fontname="hebo")
    # side panel
    page.insert_text((615, 60), "Real peanuts in every bite.", fontsize=11, fontname="helv")
    page.insert_text((615, 90), "Best before: see end flap.", fontsize=9, fontname="helv")
    _barcode(page, 640, 300, 50, ["8", "12345", "67890", "5"], stroked=True)
    doc.save(HERE / "trail_bar.pdf")


def oat_bites() -> None:
    """Single-panel label: no background panels, multi-line text objects, metric-only quantity."""
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=560)
    page.insert_text((40, 60), "Maple Lane", fontsize=26, fontname="tibo", color=(0.4, 0.2, 0.1))
    page.insert_text((40, 100), "OAT BITES", fontsize=30, fontname="hebo", color=(0.4, 0.2, 0.1))
    page.insert_text((40, 125), "Little bites, big mornings", fontsize=13, fontname="heit")
    page.draw_rect(pymupdf.Rect(40, 140, 230, 165), color=None, fill=(0.95, 0.8, 0.5))
    page.insert_text((48, 157), "Made with real maple syrup", fontsize=11, fontname="hebo")
    page.insert_text((260, 157), "No artificial flavours", fontsize=10, fontname="helv")
    page.insert_textbox(pymupdf.Rect(40, 190, 380, 250),
                        "INGREDIENTS: Whole grain oats (62%), maple syrup (12%), sunflower oil, "
                        "rice flour, cinnamon, sea salt.", fontsize=9, fontname="helv")
    page.insert_text((40, 262), "Allergy advice: produced in a facility that handles nuts.",
                     fontsize=8, fontname="helv")
    page.draw_rect(pymupdf.Rect(40, 280, 220, 430), color=(0, 0, 0), width=1)
    y = 300
    for t, fs, fn in [("Nutrition Facts", 13, "hebo"), ("about 7 servings per container", 8, "helv"),
                      ("Serving size 3/4 cup (30 g)", 9, "hebo"), ("Calories 120", 11, "hebo"),
                      ("Total Fat 3 g", 8, "helv"), ("Total Carbohydrate 21 g", 8, "helv"),
                      ("Total Sugars 5 g", 8, "helv"), ("Includes 4 g Added Sugars", 8, "helv"),
                      ("Protein 3 g", 8, "helv")]:
        page.insert_text((45, y), t, fontsize=fs, fontname=fn)
        y += fs + 5
    page.insert_text((260, 520), "200 g", fontsize=18, fontname="hebo")
    _barcode(page, 260, 330, 45, ["5", "012345", "678900"], stroked=False)
    doc.save(HERE / "oat_bites.pdf")


def brightwater() -> None:
    """Wrap-around bottle label: one background, volume (fl oz + mL), serving in mL, 'Serves 2' callout."""
    doc = pymupdf.open()
    page = doc.new_page(width=720, height=260)
    page.draw_rect(pymupdf.Rect(10, 10, 710, 250), color=None, fill=(0.93, 0.97, 0.9))
    # left: Nutrition Facts + ingredients
    page.draw_rect(pymupdf.Rect(25, 25, 185, 235), color=(0, 0, 0), width=1)
    y = 42
    for t, fs, fn in [("Nutrition Facts", 13, "hebo"), ("about 2 servings per container", 7.5, "helv"),
                      ("Serving size 1 cup (240 mL)", 8.5, "hebo"), ("Calories 100", 11, "hebo"),
                      ("Total Fat 0 g", 7.5, "helv"), ("Sodium 15 mg", 7.5, "helv"),
                      ("Total Carbohydrate 26 g", 7.5, "helv"), ("Total Sugars 25 g", 7.5, "helv"),
                      ("Includes 24 g Added Sugars", 7.5, "helv"), ("Protein 0 g", 7.5, "helv")]:
        page.insert_text((30, y), t, fontsize=fs, fontname=fn)
        y += fs + 6
    page.insert_textbox(pymupdf.Rect(200, 150, 330, 235),
                        "INGREDIENTS: Carbonated water, cane sugar, lemon juice concentrate, citric acid, "
                        "natural flavor.", fontsize=7.5, fontname="helv")
    # centre: brand block
    page.insert_text((360, 70), "BRIGHTWATER", fontsize=26, fontname="hebo", color=(0.1, 0.3, 0.5))
    page.insert_text((370, 105), "Sparkling Lemon", fontsize=20, fontname="hebo", color=(0.1, 0.3, 0.5))
    page.insert_text((375, 130), "Light, bright and bubbly", fontsize=12, fontname="hebi")
    page.draw_rect(pymupdf.Rect(370, 145, 540, 165), color=None, fill=(1, 0.9, 0.3))
    page.insert_text((378, 159), "Made with real lemon juice", fontsize=10, fontname="hebo")
    page.insert_text((395, 225), "16.9 FL OZ (500 mL)", fontsize=14, fontname="hebo")
    # right: callout, distributor, barcode
    page.insert_text((580, 60), "Serves 2", fontsize=12, fontname="hebo")
    page.insert_text((560, 90), "Distributed by Brightwater", fontsize=7, fontname="helv")
    page.insert_text((560, 100), "Beverage Co., Austin, TX", fontsize=7, fontname="helv")
    _barcode(page, 580, 150, 45, ["0", "98765", "43210", "7"], stroked=True)
    doc.save(HERE / "brightwater.pdf")


if __name__ == "__main__":
    trail_bar()
    oat_bites()
    brightwater()
    print("wrote", HERE / "trail_bar.pdf", HERE / "oat_bites.pdf", HERE / "brightwater.pdf")
