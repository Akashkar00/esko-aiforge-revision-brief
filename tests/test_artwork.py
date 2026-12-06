"""Phase 1a tests for the artwork parser (runs against inputs/artwork.pdf)."""
import re
from pathlib import Path

import pytest

from app.artwork import find_text, find_text_ex, panel_of, parse_artwork

PDF = Path(__file__).resolve().parent.parent / "inputs" / "artwork.pdf"


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.fixture(scope="module")
def model():
    return parse_artwork(PDF)


def panel_bbox(model, name):
    return next(p.bbox for p in model.panels if p.name == name)


def inside(r, box, tol=2.0):
    return r[0] >= box[0] - tol and r[1] >= box[1] - tol and r[2] <= box[2] + tol and r[3] <= box[3] + tol


def test_net_quantity_on_back(model):
    els = [e for e in model.elements if e.text == "480g"]
    assert len(els) == 1
    assert els[0].role == "net_quantity" and "Back" in els[0].panel


def test_ingredients(model):
    ing = [e for e in model.elements if e.role == "ingredients"]
    assert len(ing) == 1
    t = ws(ing[0].text)
    assert "Honey (1%)" in t and "Rapeseed" in t
    assert "Back" in ing[0].panel
    assert len(ing[0].lines) >= 8  # per-line boxes available for sub-element locating


def test_marketing_copy(model):
    mc = [e for e in model.elements if e.role == "marketing_copy"]
    assert len(mc) == 1
    assert mc[0].text == "Start tapping, swishing & shaking your tail fins!"
    assert "Back" in mc[0].panel


def test_badge_on_top_panel(model):
    b = [e for e in model.elements if "NO ADDED SUGAR" in e.text]
    assert len(b) == 1 and b[0].role == "claim_badge"
    assert b[0].panel.startswith("Top")


def test_us_nutrition_facts_on_left(model):
    nf = [e for e in model.elements if e.role == "nutrition_facts"]
    assert len(nf) == 1
    assert "Nutrition Facts" in nf[0].text and "Left" in nf[0].panel
    assert "Serving size 85" in nf[0].text
    assert "Incl. 0g Added Sugars 0%" in nf[0].text
    assert "Typical Values" not in nf[0].text


def test_granola_wordmark_on_pdp(model):
    big = [e for e in model.elements if e.text == "GRANOLA" and (e.size or 0) > 50]
    assert len(big) == 1
    assert next(p for p in model.panels if p.name == big[0].panel).is_pdp


def test_non_print_guides_filtered(model):
    for e in model.elements + model.occluded_text:
        assert "Principal Display Panel" not in e.text
        assert "Art orientation" not in e.text
        assert e.layer != "Dimensions and text"


def test_occluded_uk_table(model):
    assert any("Typical Values" in e.text and not e.visible for e in model.occluded_text)
    assert not any("Typical Values" in e.text for e in model.elements)
    assert all(e.visible for e in model.elements)


def test_find_text(model):
    back = panel_bbox(model, "Back panel")
    for q in ["Honey (1%)", "Vegetable Oil (Rapeseed and Sunflower in varying proportions)"]:
        rects = find_text(model, q)
        assert rects, q
        assert all(inside(r, back) for r in rects), (q, rects)
    assert len(find_text(model, "Vegetable Oil (Rapeseed and Sunflower in varying proportions)")) >= 2
    assert find_text(model, "nonexistent phrase xyz") == []
    # accepts a path too, and does not return occluded (invisible) text
    assert find_text(PDF, "Honey (1%)")
    assert find_text(model, "Typical Values per 100g") == []


def test_barcode_on_back(model):
    bc = [e for e in model.elements if e.kind == "barcode"]
    assert len(bc) == 1 and "Back" in bc[0].panel
    assert bc[0].text == "UPC-A barcode"  # digits are outlines; we do not invent them


def test_panels_and_fop(model):
    names = {p.name for p in model.panels}
    assert {"Back panel", "Right side panel", "Front panel (PDP)", "Left side panel"} <= names
    assert sum(p.is_pdp for p in model.panels) == 1
    fop = [e for e in model.elements if e.role == "fop_icons"]
    assert len(fop) == 1 and len(fop[0].lines) == 5 and "Back" in fop[0].panel
    assert panel_of((100, 500, 120, 520), model.panels) == "Back panel"
    assert model.elements and any(e.kind == "logo" for e in model.elements)


def test_find_text_never_returns_different_numbers(model):
    assert find_text(model, "Honey (9%)") == []  # printed is Honey (1%)
    assert find_text(model, "Total Carbohydrate 15g") == []  # printed row is 66g
    rects = find_text(model, "Calories 166")
    assert rects
    left = panel_bbox(model, "Left side panel")
    assert all(inside(r, left) for r in rects), rects  # not the FOP "Calories 197kJ" pill
    assert find_text(model, "Total Carbohydrate 66g")


def test_find_text_ex_fields(model):
    hits = find_text_ex(model, "Honey (1%)")
    assert hits and all(h["exact"] and h["score"] == 100 and h["element_id"] for h in hits)
    assert find_text(model, "Honey (1%)") == [h["bbox"] for h in hits]


def test_find_text_number_unit_spacing(model):
    assert find_text(model, "480 g")  # printed "480g"
    assert find_text(model, "480g") == find_text(model, "480 g")
    assert find_text(model, "48 g") == []  # not a fragment of another number


def test_exact_panel_name(model):
    assert "Top panel above back" in {p.name for p in model.panels}


def test_no_warnings_on_sample(model):
    assert model.warnings == []
    assert sum(e.role == "net_quantity" for e in model.elements) == 1


def _synthetic_pdf(tmp_path, layer_name):
    """Tiny PDF with optional-content layer `layer_name` holding some text (or no layer if None)."""
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    kw = {}
    if layer_name:
        kw["oc"] = doc.add_ocg(layer_name)
    page.insert_text((50, 100), "Net Wt. 12 oz", fontsize=14, **kw)
    page.insert_text((50, 150), "Honey (5%)", fontsize=12, **kw)
    out = tmp_path / f"syn_{layer_name or 'nolayer'}.pdf"
    doc.save(out)
    return out


@pytest.mark.parametrize("layer", ["Artwork", None])
def test_pdf_without_design_layer_falls_back(tmp_path, layer):
    m = parse_artwork(_synthetic_pdf(tmp_path, layer))
    assert any("Net Wt. 12 oz" in e.text for e in m.elements), m.elements
    assert any(e.role == "net_quantity" for e in m.elements)
    # the DESIGN-layer warning only makes sense for a PDF that has layers at all
    assert any("DESIGN" in w for w in m.warnings) == bool(layer)
    # no 'Artwork panel' layer and no panel shapes -> the page is one label; it carries the net
    # quantity, so it is the PDP (with a warning to verify)
    assert [p.name for p in m.panels] == ["Label (single panel)"]
    assert m.panels[0].is_pdp
    assert any("one label" in w for w in m.warnings)
    assert find_text(m, "Honey (5%)")
    assert find_text(m, "Honey (6%)") == []


def test_non_print_layer_text_is_not_art(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((20, 50), "Cut line here", fontsize=12, oc=doc.add_ocg("Cut"))
    page.insert_text((20, 100), "Real copy", fontsize=12, oc=doc.add_ocg("Art"))
    out = tmp_path / "np.pdf"
    doc.save(out)
    texts = [e.text for e in parse_artwork(out).elements]
    assert "Real copy" in texts and not any("Cut line" in t for t in texts)


def test_unlabelled_panels_get_honest_names(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=300)
    oc = doc.add_ocg("Artwork panel")
    for x0 in (20, 320):  # two panel outlines drawn as 4 separate line segments each
        r = pymupdf.Rect(x0, 20, x0 + 260, 260)
        for a, b in ((r.tl, r.tr), (r.tr, r.br), (r.br, r.bl), (r.bl, r.tl)):
            page.draw_line(a, b, oc=oc)
    page.insert_text((60, 100), "Some copy", fontsize=12, oc=doc.add_ocg("Art"))
    out = tmp_path / "unlabelled.pdf"
    doc.save(out)
    m = parse_artwork(out)
    assert [p.name for p in m.panels] == ["Panel 1 (unlabelled)", "Panel 2 (unlabelled)"]
    assert not any(p.is_pdp for p in m.panels)
    assert any("unlabelled" in w for w in m.warnings)
    assert [e.panel for e in m.elements if e.text == "Some copy"] == ["Panel 1 (unlabelled)"]
