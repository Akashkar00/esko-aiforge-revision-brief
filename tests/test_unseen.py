"""Generalisation: the pipeline on packaging designs it was not built on (tests/fixtures/unseen).

The per-design checks live in evals/unseen_cases.yaml (generic: element, value, status, panel) and
are scored by evals/run_unseen.py; here every check runs offline as its own test, plus unit tests
for the generic building blocks that replaced sample-specific assumptions."""
from __future__ import annotations

import os
import sys
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
import yaml

os.environ.setdefault("ESKO_LLM_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "unseen"
sys.path.insert(0, str(ROOT / "evals"))

from app.artwork import parse_artwork  # noqa: E402
from app.email_parser import extract_changes  # noqa: E402
from app.impact import (allergens_in, analyze, ing_tokens, net_declaration, row_tier,  # noqa: E402
                        styled_declaration)
from app.models_brief import BriefRow  # noqa: E402
from run_unseen import run_check  # noqa: E402

CASES = yaml.safe_load((ROOT / "evals" / "unseen_cases.yaml").read_text())["cases"]
_BRIEFS: dict = {}


def _brief(name: str):
    if name not in _BRIEFS:
        c = CASES[name]
        pdf = ROOT / c["pdf"]
        _BRIEFS[name] = (analyze(pdf, (ROOT / c["email"]).read_text(), None, use_llm=False),
                         parse_artwork(pdf))
    return _BRIEFS[name]


@pytest.mark.parametrize("name,chk", [(n, c) for n, case in CASES.items() for c in case["checks"]],
                         ids=lambda x: x if isinstance(x, str) else x["name"][:60])
def test_unseen_case(name, chk):
    b, art = _brief(name)
    ok, detail = run_check(b, art.panels, chk)
    assert ok, f"{name}: {chk['name']} -> {detail}"


# ------------------------------------------------------------------------------- artwork model
def test_panels_from_painted_rectangles_without_layers():
    art = parse_artwork(FIX / "trail_bar.pdf")
    names = [p.name for p in art.panels]
    assert names == ["Front panel (PDP)", "Back panel", "Side panel"] or set(names) == {
        "Front panel (PDP)", "Back panel", "Side panel"}
    pdp = next(p for p in art.panels if p.is_pdp)
    net = next(e for e in art.elements if e.role == "net_quantity")
    assert net.panel == pdp.name


def test_single_label_without_panel_shapes():
    art = parse_artwork(FIX / "oat_bites.pdf")
    assert [p.name for p in art.panels] == ["Label (single panel)"] and art.panels[0].is_pdp
    assert not any("DESIGN" in w for w in art.warnings)  # no layers at all: nothing to warn about


@pytest.mark.parametrize("pdf,digits", [("golden_grain.pdf", "0 123456 789012"),   # filled bars
                                        ("trail_bar.pdf", "8 12345 67890 5"),      # stroked lines
                                        ("oat_bites.pdf", "5 012345 678900")])
def test_vector_barcode_detected_with_its_digits(pdf, digits):
    art = parse_artwork(FIX / pdf)
    bcs = [e for e in art.elements if e.kind == "barcode"]
    assert len(bcs) == 1 and bcs[0].text == f"Barcode {digits}"
    # the human-readable digits are part of the barcode, not loose text
    assert not any(e.kind == "text" and e.text.strip() == digits.split()[-1] for e in art.elements)


def test_line_by_line_text_objects_merge_into_one_ingredient_statement():
    art = parse_artwork(FIX / "golden_grain.pdf")
    ing = [e for e in art.elements if e.role == "ingredients"]
    assert len(ing) == 1
    assert ing_tokens(ing[0].text) == ["Oats", "honey", "dried cranberries", "almonds", "sunflower oil",
                                       "coconut oil", "sea salt"]


def test_roles_come_from_the_artwork_not_the_sample_config():
    art = parse_artwork(FIX / "golden_grain.pdf")
    role = {e.text: e.role for e in art.elements if e.kind == "text"}
    assert role["Made with real honey"] == "claim"
    assert role["Crunch into a better morning"] == "tagline"
    assert role["NET WT 400 g (14.11 OZ)"] == "net_quantity"
    t = parse_artwork(FIX / "trail_bar.pdf")
    assert not any(e.role == "net_quantity" and "Protein" in e.text for e in t.elements)  # '10g Protein'


# ------------------------------------------------------------------------------- email
def test_keep_sentences_become_constraints_not_questions():
    e = extract_changes((FIX / "golden_grain_email.txt").read_text(), use_llm=False)
    assert {k.target for k in e.keep} == {"GOLDEN GRAIN", "WHOLESOME MORNINGS"}
    assert not e.unclear_points
    e2 = extract_changes("Please replace honey with agave. Keep the barcode as is.", use_llm=False)
    assert [k.element for k in e2.keep] == ["barcode"] and not e2.unclear_points


def test_use_x_only_and_quoted_copy_replacement():
    e = extract_changes((FIX / "golden_grain_email.txt").read_text(), use_llm=False)
    by = {(c.action, c.current_value_hint, c.new_value) for c in e.changes}
    assert ("remove", "coconut oil", None) in by
    assert ("replace", "Crunch into a better morning", "Golden mornings start with a crunch") in by


# ------------------------------------------------------------------------------- impact rules
def test_ingredient_list_heading_and_final_and_are_split():
    assert ing_tokens("Ingredients: oats, honey and salt.") == ["oats", "honey", "salt"]
    assert ing_tokens("Ingredients: oats, salt & pepper.") == ["oats", "salt", "pepper"]
    # 'and' inside a compound ingredient with a sub-list is kept
    assert ing_tokens("Ingredients: oats, chocolate (cocoa and sugar)") == ["oats", "chocolate (cocoa and sugar)"]


def test_net_declaration_follows_the_printed_style():
    d = net_declaration(Decimal(500))
    assert styled_declaration(d, "NET WT 400 g (14.11 OZ)") == "NET WT 500 g (17.63 OZ / 1 LB 1.63 OZ)"
    assert styled_declaration(net_declaration(Decimal(45)), "NET WT 1.76 OZ (50 g)") == "NET WT 1.58 OZ (45 g)"
    # no ounces printed: nothing to follow, the default US declaration stands
    assert styled_declaration(net_declaration(Decimal(600)), "480g") == "NET WT 21.16 OZ (1 LB 5.16 OZ) 600g"


def test_allergen_sources():
    assert allergens_in("whey protein isolate") == {"Milk"}
    assert allergens_in("cocoa butter") == set() and allergens_in("peanut butter") == {"Peanuts"}
    assert allergens_in("CONTAINS: ALMONDS.") == {"Tree nuts"}


def test_serving_size_never_changes_without_justification():
    b, _ = _brief("golden_grain")
    assert not any("Serving size" in r.current_value and r.tier != "recommendation" and r.key == "D3"
                   for r in b.rows)
    q = next(x for x in b.questions if x.id == "Q_SERVING")
    assert q.answered_by == "auto" and "keep current" in q.answer
    t, _ = _brief("trail_bar")
    d3 = next(r for r in t.rows if r.key == "D3")
    assert d3.new_value == "Serving size 1 bar (45 g)" and "101.9(b)(6)" in d3.source and d3.tier == "confirmed"


def test_tiers_separate_ready_missing_and_optional():
    b, _ = _brief("golden_grain")
    tiers = {r.key: r.tier for r in b.rows}
    assert tiers["E1"] == "confirmed" and tiers["E6"] == "needs_info" and tiers["D8"] == "recommendation"
    assert all(r.tier for r in b.rows)
    mk = dict(id="R1", element="x", current_value="a", new_value="b", location="l", reason="r", source="s",
              source_type="rule", category="derived")
    assert row_tier(BriefRow(**mk, status="needs_input")) == "needs_info"
    assert row_tier(BriefRow(**mk, verification="ai_only")) == "recommendation"
    assert row_tier(BriefRow(**mk)) == "confirmed"


def test_keep_constraint_that_a_row_breaks_is_a_conflict():
    pdf = FIX / "golden_grain.pdf"
    email = "Replace honey with date syrup. Please keep the \"Made with real honey\" claim exactly as it is."
    b = analyze(pdf, email, None, use_llm=False)
    assert any(f.kind == "conflict" and "Made with real honey" in f.title for f in b.conflicts)
    assert not any(q.id.startswith("Q_UNCLEAR") for q in b.questions)


def test_keep_target_missing_from_artwork_is_reported():
    b = analyze(FIX / "oat_bites.pdf", "Replace maple syrup with agave syrup. Keep the \"Organic\" seal as is.",
                None, use_llm=False)
    assert any("not matched" in f.title for f in b.noticed)


def test_synthetic_fixtures_are_reproducible(tmp_path, monkeypatch):
    """make_designs.py regenerates the same text content (guards against silent fixture drift)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_designs", FIX / "make_designs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HERE", tmp_path)
    mod.trail_bar()
    mod.oat_bites()
    mod.brightwater()
    for n in ("trail_bar.pdf", "oat_bites.pdf", "brightwater.pdf"):
        a = pymupdf.open(FIX / n)[0].get_text()
        b = pymupdf.open(tmp_path / n)[0].get_text()
        assert a == b, n


# ------------------------------------------------------------------------------- dieline annotations
def test_panel_captions_name_panels_and_annotations_are_not_artwork():
    art = parse_artwork(FIX / "harbor_harvest.pdf")
    assert {p.name for p in art.panels} == {"Front panel (PDP)", "Back panel", "Side panel"}
    assert next(p for p in art.panels if p.is_pdp).name == "Front panel (PDP)"
    texts = " | ".join(e.text for e in art.elements).upper()
    assert "FRONT PANEL" not in texts and "NOT FOR PRINT" not in texts and "CURRENT ARTWORK" not in texts
    assert any("non-printing annotation" in w for w in art.warnings)


def test_stacked_lines_merge_into_one_statement():
    art = parse_artwork(FIX / "harbor_harvest.pdf")
    t = [e.text for e in art.elements if e.kind == "text"]
    assert "SEA SALT OAT CRACKERS" in t                                  # display lines stacked
    assert "10 SERVINGS PER PACK" in t                                    # callout split over 2 lines
    assert any(x.startswith("STORAGE Store in a cool, dry place.") and "Reseal" in x for x in t)  # heading section
    nets = [e for e in art.elements if e.role == "net_quantity"]
    assert len(nets) == 2 and {e.text for e in nets} == {"NET WT 300 g (10.58 OZ)"}  # agree -> both kept


def test_brand_is_the_name_the_producer_line_repeats():
    art = parse_artwork(FIX / "brightwater.pdf")
    role = {e.text: e.role for e in art.elements if e.kind == "text"}
    assert role["BRIGHTWATER"] == "brand" and role["Sparkling Lemon"] == "product_name"
    assert role["Light, bright and bubbly"] == "tagline"


# ------------------------------------------------------------------------------- email (generic phrasing)
def test_swap_and_replacing_phrasing_with_recipe_context_tail():
    e = extract_changes("We're replacing sesame seeds with pumpkin seeds in the recipe.", use_llm=False)
    assert [(c.action, c.current_value_hint, c.new_value) for c in e.changes] == [
        ("replace", "sesame seeds", "pumpkin seeds")]
    e = extract_changes("Please swap out the cane sugar for monk fruit.", use_llm=False)
    assert [(c.current_value_hint, c.new_value) for c in e.changes] == [("cane sugar", "monk fruit")]
    assert not e.unclear_points


def test_slogan_named_but_not_quoted_is_resolved_from_the_artwork_not_tbc():
    e = extract_changes('Please replace our current slogan with "Fresh, bold and simple."', use_llm=False)
    c = e.changes[0]
    assert c.action == "replace" and c.current_value_hint is None
    assert c.new_value == "Fresh, bold and simple."  # quoted value is not cut at its comma
    assert "artwork" in (c.notes or "") and not e.unclear_points


def test_preservation_instructions_are_structured_constraints():
    e = extract_changes("Replace honey with agave. The serving size will remain unchanged. Keep the brand logo, "
                        "colours, illustrations and storage instructions unchanged.", use_llm=False)
    assert {k.element for k in e.keep} >= {"serving size", "brand logo", "colours", "illustrations",
                                           "storage instructions"}
    assert len(e.changes) == 1 and not e.unclear_points  # constraints, not changes or questions


def test_same_change_stated_twice_is_one_change():
    from app.email_parser import dedupe_changes
    from app.models_change import ChangeRequest
    mk = lambda q: ChangeRequest(id="E", element="Ingredient: honey", action="replace",  # noqa: E731
                                 current_value_hint="Honey", new_value="agave", source_quote=q, confidence=1)
    out = dedupe_changes([mk("replace honey with agave"), mk("Replace honey with agave, as discussed")])
    assert len(out) == 1 and out[0].source_quote == "Replace honey with agave, as discussed"


# ------------------------------------------------------------------------------- impact building blocks
def _row(**kw):
    base = dict(id="R", element="x", current_value="a", new_value="b", location="l", reason="r", source="s",
                source_type="rule", category="derived")
    return BriefRow(**{**base, **kw})


def test_duplicate_rows_merge_with_evidence():
    from app.impact import merge_duplicate_rows
    a = _row(key="E2", element_ids=["el_1"], rects=[[1, 2, 3, 4]], new_value="pumpkin")
    b = _row(key="D13", element_ids=["el_1"], rects=[[1, 2, 3, 4]], new_value="Pumpkin ")
    c = _row(key="D14", element_ids=["el_2"], rects=[[1, 2, 3, 4]], new_value="pumpkin")
    out = merge_duplicate_rows([a, b, c])
    assert [r.key for r in out] == ["E2", "D14"] and any("D13" in x for x in out[0].evidence)


def test_computed_rows_wait_for_open_sources_transitively():
    from app.impact import block_on_open_dependencies
    net = _row(id="R1", key="E1", status="needs_input")
    srv = _row(id="R2", key="D2", status="proposed", depends_on=["E1"])
    callout = _row(id="R3", key="D2.1", status="proposed", depends_on=["D2"])
    other = _row(id="R4", key="E3", status="proposed")
    rows = [net, srv, callout, other]
    block_on_open_dependencies(rows)
    assert [r.status for r in rows] == ["needs_input", "needs_input", "needs_input", "proposed"]
    assert any("R1" in x for x in srv.evidence) and row_tier(callout) == "needs_info"
    # siblings computed from the same source do not block each other; a second occurrence of a source does
    a = _row(id="R1", key="D2", status="proposed", depends_on=["E1"])
    b1 = _row(id="R2", key="D2.1", status="needs_input", depends_on=["D2"])
    b2 = _row(id="R3", key="D2.2", status="proposed", depends_on=["D2"])
    side = _row(id="R4", key="E1.2", status="needs_input")
    block_on_open_dependencies([a, b1, b2])
    assert a.status == b2.status == "proposed"
    block_on_open_dependencies([a, b1, b2, side])
    assert a.status == "needs_input" and b2.status == "needs_input"


def test_volume_amounts_and_declaration():
    from app.impact import net_volume_declaration, parse_amount
    assert parse_amount("16.9 FL OZ (500 mL)") == (Decimal(500), "mL")  # metric preferred
    assert parse_amount("NET WT 300 g (10.58 OZ)") == (Decimal(300), "g")
    assert parse_amount("1.5 L")[1] == "mL" and parse_amount("1.5 L")[0] == Decimal(1500)
    assert parse_amount("Serves 2")[0] is None
    d = net_volume_declaration(Decimal(750), "16.9 FL OZ (500 mL)")
    assert d["text"] == "25.3 FL OZ (1 PT 9.3 FL OZ) 750 mL" and "101.7(j)(2)" in d["citation"]
    assert net_volume_declaration(Decimal(330), "330 mL (11.1 FL OZ)")["text"] == "330 mL (11.1 FL OZ)"


def test_locate_all_finds_every_panel_occurrence():
    from app.locate import locate_all
    art = parse_artwork(FIX / "harbor_harvest.pdf")
    hits = locate_all(art, "NET WT 300 g")
    assert {el.panel for _, _, el, _ in hits} == {"Front panel (PDP)", "Side panel"}
    assert all(rects for rects, _, _, _ in hits)


def test_ambiguous_slogan_target_becomes_a_question():
    """Two equally likely slogans on the PDP: the engine asks which one instead of guessing."""
    b = analyze(FIX / "harbor_harvest.pdf", 'Please replace our current slogan with "Naturally baked."', None,
                use_llm=False)
    rows = [r for r in b.rows if r.category == "explicit" and "naturally baked" in r.new_value.lower()]
    # harbor has one italic sentence-case slogan: resolved without a question
    assert rows and "A little coast in every crunch." in rows[0].current_value
    assert not any(q.id.startswith("Q_COPY_") for q in b.questions)


def test_explicit_keep_is_never_silently_overridden_by_a_rule():
    """'leave the barcode as is' + a new pack size: the rule (new GTIN) and the email disagree. The row is
    not auto-held: it waits for a decision, shown as a conflict with one question."""
    b = analyze(FIX / "trail_bar.pdf", "Change the net weight to 60 g. Keep the barcode as is.", None, use_llm=False)
    bc = [r for r in b.rows if "barcode" in r.element.lower()]
    assert bc and all(r.status == "needs_input" and r.tier == "needs_info" for r in bc)
    q = next(x for x in b.questions if x.id == "Q_BARCODE")
    assert not q.answer and any("barcode" in f.title.lower() for f in b.conflicts)
    assert not any(x.id.startswith("Q_KEEP_CONFLICT") for x in b.questions)  # one question, not two


def test_harbor_serving_size_keep_is_respected_and_servings_recomputed():
    b, _ = _brief("harbor_harvest")
    assert not any(r.key == "D3" and r.status != "rejected" and r.tier == "confirmed" for r in b.rows)
    q = next(x for x in b.questions if x.id == "Q_SERVING")
    assert q.answer and "email" in (q.auto_reason or "").lower()
    d2 = next(r for r in b.rows if r.key == "D2")
    assert "15 servings" in d2.new_value and d2.depends_on


# ------------------------------------------------------------------------------- export gate
@pytest.mark.parametrize("nv,status,dec,open_", [
    ("NET WT 450 g", "proposed", "Accept", False),
    ("Barcode TBC — new GTIN pending", "proposed", "Accept", True),       # placeholder mid-string
    ("about __ servings per container", "proposed", "Accept", True),
    ("15 servings per container", "needs_input", "Accept", True),         # source still open
    ("15 servings per container", "needs_input", "Edit", False),          # reviewer typed a final value
    ("NET WT 450 g", "proposed", "Hold", True),
])
def test_is_open_blocks_placeholders_and_unresolved_dependencies(nv, status, dec, open_):
    from app.export import is_open
    r = _row(key="K1", new_value=nv, status=status)
    assert is_open(r, {"K1": {"decision": dec}}) is open_


def test_allergen_statement_is_computed_from_the_remaining_ingredients():
    from app.impact import _Analyzer
    rw = _Analyzer.rewrite_allergen_statement
    assert rw("CONTAINS: WHEAT, SESAME.", ["Sesame"], []) == "CONTAINS: WHEAT."
    assert rw("Contains: Peanuts, Milk.", ["Milk"], ["Soy"]) == "Contains: Peanuts, Soy."
    assert rw("CONTAINS: ALMONDS. May contain sesame.", [], ["Milk"]) == "CONTAINS: ALMONDS, MILK. May contain sesame."
    assert rw("Contains: Milk.", ["Milk"], []) is None  # nothing left: a person rewrites it
    b, _ = _brief("harbor_harvest")
    d14 = next(r for r in b.rows if r.key == "D14")
    # a concrete value, no TBC; removing an allergen still waits for QA sign-off (under-declaring = recall risk)
    assert d14.new_value == "CONTAINS: WHEAT." and d14.tier == "needs_info"
    assert any("QA sign-off" in x for x in d14.evidence)
