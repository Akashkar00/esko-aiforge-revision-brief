"""Auto-resolved questions and AI-first indirect changes verified by the rules (offline)."""
from pathlib import Path

import pytest

from app import impact
from app.artwork import parse_artwork
from app.impact import analyze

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
def auto_brief():
    return analyze(PDF, EMAIL, SPEC, use_llm=False)


def row(b, key):
    return next(r for r in b.rows if r.key == key)


def q(b, qid):
    return next(x for x in b.questions if x.id == qid)


# ---------------------------------------------------------------- auto-resolve
def test_only_business_questions_stay_open(auto_brief):
    open_ess = [x.id for x in auto_brief.questions if x.essential and not x.answer]
    # Q_SERVING is genuine missing information on this artwork: 'Serving size 85' prints no unit and
    # 8 x 85 = 680 does not match the 480 g pack, so no serving size can be verified (never guessed)
    assert open_ess == ["Q_DATE_SYRUP", "Q_CARTON", "Q_SERVING"]
    # essential questions are listed first
    assert [x.id for x in auto_brief.questions[:3]] == open_ess
    for x in auto_brief.questions:
        if x.answered_by == "auto":
            assert not x.essential and x.auto_reason and "{" not in x.auto_reason
    assert auto_brief.meta["auto_answers"]["Q_NAS"] == "Remove badge"


def test_defaults_follow_law_email_and_status_quo(auto_brief):
    assert row(auto_brief, "D6").new_value == "Remove badge"                  # law: claim would be false
    assert "Front" in row(auto_brief, "D1b").location and row(auto_brief, "D1b").status == "proposed"
    assert row(auto_brief, "E5").status == "hold"                              # email: barcode comes later
    d2 = row(auto_brief, "D2")                                                 # serving unverifiable: asked
    assert d2.status == "needs_input" and "about 7 if 85 g, 10 if 60 g RACC" in d2.new_value
    d9 = row(auto_brief, "D9")                                                 # status quo: not marked organic
    assert "without 'Organic'" in d9.new_value and "Vegetable Oil and Honey" in d9.new_value
    assert "Organic Sunflower Oil" not in row(auto_brief, "E2").new_value
    assert row(auto_brief, "E2").status == "proposed"                         # the clear oil change is ready
    assert row(auto_brief, "D12").new_value.startswith("No change")           # honey gone: vegan claim holds
    assert not any(r.compliance_risk for r in auto_brief.rows)


def test_auto_answers_are_labelled_not_passed_off_as_user(auto_brief):
    d6 = row(auto_brief, "D6")
    assert d6.source == "Auto-resolved: Remove badge" and d6.source_type == "auto"
    assert "101.60" in d6.citation
    assert not any(r.source.startswith("User answer") for r in auto_brief.rows)


def test_user_answer_overrides_default():
    raw = analyze(PDF, EMAIL, SPEC, use_llm=False, auto_resolve=False)
    keep85 = next(o for o in q(raw, "Q_SERVING").options if "keep current" in o)
    b = analyze(PDF, EMAIL, SPEC, use_llm=False, answers={"Q_SERVING": keep85, "Q_NAS": "Keep and accept risk"})
    assert q(b, "Q_SERVING").answered_by == "user" and "about 7" in row(b, "D2").new_value
    assert row(b, "D6").compliance_risk                                        # the user's call, flagged
    assert q(b, "Q_FOP").answered_by == "auto"                                 # the rest still defaulted


def test_auto_off_reproduces_the_raw_state():
    b = analyze(PDF, EMAIL, SPEC, use_llm=False, auto_resolve=False)
    assert all(x.answer is None for x in b.questions) and len(b.questions) == 11
    assert b.meta["auto_answers"] == {}


def test_every_row_has_a_plain_reason(auto_brief):
    for r in auto_brief.rows:
        assert r.plain_reason and "{" not in r.plain_reason, r.key
    assert row(auto_brief, "D10").plain_reason.startswith("25 %")


def test_vegan_stays_essential_when_honey_remains():
    b = analyze(PDF, "Please switch the pack to 750g and drop the coconut sugar.", SPEC, use_llm=False)
    assert q(b, "Q_VEGAN").essential and not q(b, "Q_VEGAN").answer


def test_plural_ingredient_is_found_on_the_list_not_the_allergen_line():
    # "oats" must hit 'Organic Wholegrain Oat Flakes' in the ingredient list, not 'Oats' in the
    # allergen statement
    b = analyze(PDF, "We are replacing the oats with spelt flakes.", SPEC, use_llm=False)
    e1 = row(b, "E1")
    assert e1.element.startswith("Ingredient")
    assert e1.current_value.startswith("Organic Wholegrain Oat Flakes")
    assert "ingredient list" in e1.location and "allergen" not in e1.location


def test_organic_is_never_assumed_only_taken_from_the_email():
    plain = analyze(PDF, "We are replacing the oats with spelt flakes.", SPEC, use_llm=False)
    assert q(plain, "Q_ORGANIC").essential and not q(plain, "Q_ORGANIC").answer
    org = analyze(PDF, "We are replacing the oats with organic spelt flakes.", SPEC, use_llm=False)
    qo = q(org, "Q_ORGANIC")
    assert qo.answered_by == "auto" and qo.answer.startswith("Organic")


def test_plural_patterns_and_fallback_ingredient_words():
    import re
    from app.email_parser import _ingredient_element
    for word, text in [("oats", "oat flakes"), ("berries", "berry"), ("berry", "berries"),
                       ("molasses", "molasses"), ("seeds", "sunflower seed")]:
        assert re.search(r"(?<![a-z])" + impact._plural_pat(word) + r"(?![a-z])", text), (word, text)
    assert not re.search(r"(?<![a-z])" + impact._plural_pat("oil") + r"(?![a-z])", "foil")
    assert _ingredient_element("oats").startswith("Ingredient")
    assert _ingredient_element("nuts").startswith("Ingredient")
    assert _ingredient_element("deadline") == "Deadline"


# ---------------------------------------------------------------- AI proposes, rules verify
def _fake_impacts(art, monkeypatch, impacts):
    def fake_call(system, user, output_model, **kw):
        if output_model is impact._ImpactsOut:
            assert "existing_rows" not in user and "D6" not in user      # AI never sees the rule answers
            return impact._ImpactsOut(impacts=impacts)
        return None
    monkeypatch.setattr(impact, "call_structured", fake_call)


def test_ai_impacts_verified_rule_only_ai_only_and_rejected(monkeypatch, art):
    nf = next(e for e in art.elements if e.role == "nutrition_facts")
    badge = next(e for e in art.elements if e.role == "claim_badge" and "NO ADDED SUGAR" in e.text)
    storage = next(e for e in art.elements if e.role == "storage")
    net = next(e for e in art.elements if e.role == "net_quantity")
    I = impact._Impact
    _fake_impacts(art, monkeypatch, [
        I(title="Recalculate Nutrition Facts", element_ids=[nf.id], why="New recipe, new values.", confidence=0.9),
        I(title="Remove NO ADDED SUGAR badge", element_ids=[badge.id], why="Date syrup is an added sugar."),
        I(title="Check the carton capacity", scope="carton", why="25 % more product."),
        I(title="Storage wording", element_ids=[storage.id], why="Bigger pack stays open longer.", confidence=0.95),
        I(title="Ghost", element_ids=["el_999"], why="does not exist"),
        I(title="Back label weight text", element_ids=[net.id], why="already requested"),
    ])
    b = analyze(PDF, EMAIL, SPEC, use_llm=True)
    st = b.meta["ai_impacts"]
    assert st["mode"] == "ai" and st["proposed"] == 6 and st["rejected_invented"] == 1 and st["restated"] == 1
    assert row(b, "D4").verification == "verified" and "New recipe" in row(b, "D4").ai_note
    assert row(b, "D6").verification == "verified" and row(b, "D10").verification == "verified"
    assert row(b, "D7").verification == "rule_only"                           # rules caught what the AI missed
    assert any("AI did not flag" in e for e in row(b, "D7").evidence)
    ai = [r for r in b.rows if r.verification == "ai_only"]
    assert len(ai) == 1 and ai[0].element_ids == [storage.id]
    assert ai[0].status == "needs_input" and ai[0].confidence <= 0.6 and ai[0].source_type == "ai"
    assert not any(r.element == "Ghost" for r in b.rows)
    assert all(r.verification is None for r in b.rows if r.category == "explicit")
    assert [r.id for r in b.rows] == [f"R{i}" for i in range(1, len(b.rows) + 1)]


def test_shared_element_needs_matching_words(monkeypatch, art):
    """One AI note on the Nutrition Facts panel must not verify every row that shares the panel."""
    nf = next(e for e in art.elements if e.role == "nutrition_facts")
    _fake_impacts(art, monkeypatch, [impact._Impact(title="Update calories", element_ids=[nf.id],
                                                    why="The recipe changes the nutrient values.")])
    b = analyze(PDF, EMAIL, SPEC, use_llm=True)
    assert row(b, "D4").verification == "verified"
    assert row(b, "D2").verification == "rule_only" and row(b, "D3").verification == "rule_only"


def test_ai_unavailable_marks_rules_mode():
    b = analyze(PDF, EMAIL, SPEC, use_llm=False)
    assert b.meta["ai_impacts"] == {"mode": "rules-only"}
    assert all(r.verification == "rules_mode" for r in b.rows if r.category == "derived")
