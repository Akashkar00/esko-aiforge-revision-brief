"""Phase 2 tests: impact engine (rules-only, offline) against the sample files."""
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from app import impact
from app.artwork import find_text, parse_artwork
from app.impact import analyze, net_declaration, servings_label, servings_rounded
from app.locate import locate

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "inputs" / "artwork.pdf"
SPEC = ROOT / "inputs" / "content_sheet.xlsx"
EMAIL = (ROOT / "inputs" / "email.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setenv("ESKO_LLM_OFFLINE", "1")
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path / "llm"))


@pytest.fixture(scope="module")
def art():
    return parse_artwork(PDF)


@pytest.fixture(scope="module")
def brief():
    return analyze(PDF, EMAIL, SPEC, use_llm=False)


def row(brief, key):
    return next(r for r in brief.rows if r.key == key)


def test_explicit_rows_use_artwork_text_and_have_rects(brief, art):
    expect = {
        "E1": "480g",
        "E2": "Vegetable Oil (Rapeseed and Sunflower in varying proportions)",
        "E3": "Honey (1%)",
        "E4": "Start tapping, swishing & shaking your tail fins!",
    }
    for k, text in expect.items():
        r = row(brief, k)
        assert r.category == "explicit" and r.current_value == text
        assert r.rects, k
        assert find_text(art, r.current_value), k  # artwork really contains it
        assert r.source_type == "email" and r.evidence
    e5 = row(brief, "E5")
    assert e5.status == "hold" and e5.rects and "Back" in e5.location
    assert "Back" in row(brief, "E1").location
    assert "Sunflower Oil" in row(brief, "E2").new_value
    assert "Date Syrup (TBC%)" in row(brief, "E3").new_value


def test_locate_not_found_does_not_guess(art):
    rects, loc, el = locate(art, "this text is not printed anywhere")
    assert rects == [] and loc == "Not found on artwork" and el is None


def test_net_quantity_oz_computation(brief):
    assert net_declaration(Decimal(600))["text"] == "NET WT 21.16 OZ (1 LB 5.16 OZ) 600g"
    assert net_declaration(Decimal(750))["text"] == "NET WT 26.45 OZ (1 LB 10.45 OZ) 750g"
    assert not any(r.key == "D1" for r in brief.rows)  # merged into the explicit net quantity row
    e1 = row(brief, "E1")  # ONE explicit row: new value = the full declaration
    assert e1.category == "explicit" and e1.new_value == "NET WT 21.16 OZ (1 LB 5.16 OZ) 600g"
    assert e1.source_type == "email" and e1.source.startswith("from 480 g")
    assert "101.7(j)(1)" in e1.reason and "rounded down to 2 decimals" in e1.reason
    assert any("21.1643" in e or "21.1643 oz" in e for e in e1.evidence) or "21.1643" in e1.reason
    assert not any(r.element == "Net quantity" and r.key != "E1" for r in brief.rows)
    d1b = row(brief, "D1b")  # PDP placement + min type height
    assert '"NET WT 21.16 OZ (1 LB 5.16 OZ) 600g"' in d1b.new_value  # declaration in quotes, no nested parens
    assert "lowercase 'o' height" in d1b.new_value and "3/16 in" in d1b.new_value
    assert "back-panel" in d1b.new_value.lower() or "Back panel instance is kept" in d1b.new_value
    assert "(13.5 pt) high" not in d1b.new_value and "Front" in d1b.location
    assert "101.7" in d1b.source and any("31.8 sq in" in e for e in d1b.evidence)


def test_type_size_never_declares_compliance_from_font_size():
    an = impact._Analyzer.__new__(impact._Analyzer)
    an.consts = impact.load_rules()["constants"]
    from app.models_artwork import ArtworkElement
    el = lambda size: ArtworkElement(id="e", text="x", kind="text", role="net_quantity", panel="p",
                                     bbox=(0, 0, 1, 1), size=size)
    assert an.type_assess(el(12.4), 13.5)[0] == "too_small"
    assert an.type_assess(el(16), 13.5)[0] == "likely_small"       # 16 * 0.75 = 12 < 13.5
    for size in (20, 26, 60, None):                                  # never "compliant"
        assert an.type_assess(el(size), 13.5)[0] == "unverified"


def test_noticed_netqty_does_not_blame_back_panel(brief):
    n7 = next(f for f in brief.noticed if f.title.startswith("Net quantity missing from the PDP"))
    assert "below minimum type size" not in n7.title and "type size governs the PDP statement" in n7.detail
    assert "3/16" in n7.detail


def test_servings_computation(brief):
    assert servings_rounded(600 / 85)[0] == "7"
    assert servings_label(600 / 85) == "about 7" and servings_label(600 / 60) == "10"
    d2 = row(brief, "D2")
    assert d2.status == "needs_input" and "about 7" in d2.new_value and "10" in d2.new_value
    assert any("600/85" in e and "7.06" in e for e in d2.evidence)
    q = next(q for q in brief.questions if q.id == "Q_SERVING")
    assert "household measure closest to the 60 g RACC" in q.options[0] and "about 7" in q.options[0]


def test_answers_flip_status_and_source():
    b0 = analyze(PDF, EMAIL, SPEC, use_llm=False)
    assert row(b0, "D6").status == "needs_input"
    answers = {"Q_NAS": "Remove badge [recommended]",
               "Q_SERVING": "60 g (RACC for RTE cereal) -> 10 servings per container"}
    b1 = analyze(PDF, EMAIL, SPEC, answers=answers, use_llm=False)
    d6 = row(b1, "D6")
    assert d6.status == "proposed" and d6.new_value == "Remove badge"
    assert d6.source == "User answer: Remove badge" and "[recommended]" not in d6.source
    assert any("101.60(c)(2)" in e for e in d6.evidence)  # original citation kept as evidence
    d2 = row(b1, "D2")
    assert d2.new_value == "10 servings per container" and d2.source_type == "user"
    assert next(q for q in b1.questions if q.id == "Q_NAS").answer.startswith("Remove")
    assert row(b1, "E5").status == "hold"  # hold is never auto-flipped


def test_conflicts_and_noticed_present(brief):
    titles = " | ".join(f.title for f in brief.conflicts)
    assert "9%" in titles and "vegetarians" in titles and "NO ADDED SUGAR" in titles
    assert any("HOLD" in f.title for f in brief.conflicts)
    assert all(f.evidence for f in brief.conflicts + brief.noticed)
    assert any("680" in f.title for f in brief.noticed)
    assert any("Cholesterol" in f.title for f in brief.noticed)
    assert any("Hidden" in f.title for f in brief.noticed)


def test_every_row_claims_only_located_rects(brief, art):
    for r in brief.rows:
        assert r.evidence, r.id
        if r.rects:
            assert not r.location.startswith("Not found")


def test_do_not_change_dedupes_and_excludes_changed(brief):
    names = " | ".join(f"{k.element} {k.location}" for k in brief.do_not_change)
    assert "GRANOLA" in names and "Back panel, Front panel (PDP)" in names
    assert not any("tail fins" in k.current_value for k in brief.do_not_change)
    assert not any(k.current_value == "NO ADDED SUGAR" for k in brief.do_not_change)


def test_llm_ripple_drops_bad_and_duplicate_elements(monkeypatch, art):
    storage = next(e for e in art.elements if e.role == "storage")
    net = next(e for e in art.elements if e.role == "net_quantity")

    def fake_call(system, user, output_model, **kw):
        if output_model is impact._RippleOut:
            return impact._RippleOut(additional_impacts=[
                impact._Impact(element_id=storage.id, title="Storage wording", reason="Heavier pack", confidence=0.95),
                impact._Impact(element_id="el_999", title="Ghost", reason="does not exist"),
                impact._Impact(element_id=net.id, title="Dup net qty", reason="already a row"),
            ])
        return None

    monkeypatch.setattr(impact, "call_structured", fake_call)
    b = analyze(PDF, EMAIL, SPEC, use_llm=True)
    ai = [r for r in b.rows if r.ai_suggested]
    assert len(ai) == 1
    r = ai[0]
    assert r.source_type == "ai" and r.confidence <= 0.6 and r.status == "needs_input"
    assert r.element_ids == [storage.id] and r.rects
    assert not any(x.element == "Ghost" or x.element == "Dup net qty" for x in b.rows)
    # storage moves out of Do-not-change because a row now references it
    assert not any("Store in a cool" in k.element for k in b.do_not_change)


def test_rules_only_works_without_spec():
    b = analyze(PDF, EMAIL, None, use_llm=False)
    assert b.meta["llm_mode"] == "rules-only"
    assert len(b.rows) >= 15 and not any(f.title.startswith("Honey %") for f in b.conflicts)


def test_eval_script_runs():
    p = subprocess.run([sys.executable, "evals/run_eval.py"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    assert "explicit | 5/5" in p.stdout


def test_vision_labels_offline_empty_and_used_when_present(monkeypatch, art):
    from app import vision

    assert vision.label_logos(PDF, art) == {}  # offline, empty cache -> {}
    logos = [e for e in art.elements if e.kind == "logo"]
    assert logos
    first = logos[0].id

    def fake(system, user, model, **kw):
        if model is vision.LogoLabel:
            lab = "USDA Organic seal" if f"logo:{first}:" in kw.get("cache_key_extra", "") else "Dancing Fish brand logo"
            return vision.LogoLabel(label=lab, is_regulatory_or_certification_mark="seal" in lab, confidence=0.9)
        return None

    monkeypatch.setattr(vision, "call_structured", fake)
    labels = vision.label_logos(PDF, art)
    assert labels[first] == "USDA Organic seal" and len(labels) == len(logos)
    b = analyze(PDF, EMAIL, SPEC, use_llm=True)
    names = [k.element for k in b.do_not_change]
    assert any("Dancing Fish brand logo" in n for n in names)
    assert not any("unlabelled" in n for n in names)
    d9 = row(b, "D9")
    assert first in d9.element_ids and any("USDA Organic seal" in e for e in d9.evidence)
    assert b.meta["llm_mode"] == "llm"


# ---- new (non-sample) emails: partial coverage must be visible, never silent ---------------
def test_new_email_pack_size_row_and_unclear_points():
    e = ("Hi team, the new pack is 1 kg. Please add 'Now with more almonds!' to the front "
         "and remove the GMO FREE badge. Thanks")
    b = analyze(PDF, e, SPEC, use_llm=False)
    net = next(r for r in b.rows if r.element == "Net quantity")
    assert "1000" in net.new_value
    unclear = [q for q in b.questions if q.id.startswith("Q_UNCLEAR")]
    assert unclear and any("GMO FREE" in q.text for q in unclear)


def test_new_email_swap_and_says_surface_as_unclear():
    e = "Swap cranberries for goji berries. The allergen box should say Contains: Tree Nuts."
    b = analyze(PDF, e, SPEC, use_llm=False)
    txt = " ".join(q.text for q in b.questions if q.id.startswith("Q_UNCLEAR")).lower()
    assert "goji" in txt and "allergen" in txt
    assert b.meta["no_change_recognised"] is True
    # the generic "nothing recognised" note is a warning flag, not a question
    assert not any("recognised no change" in q.text for q in b.questions)


def test_sample_email_net_quantity_extraction_unchanged():
    from app.email_parser import extract_changes
    res = extract_changes(EMAIL, use_llm=False)
    assert sum(c.element == "Net quantity" for c in res.changes) == 1
    assert res.unclear_points == []
