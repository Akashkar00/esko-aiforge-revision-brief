"""Phase 3 tests: XLSX / PDF / proof exports and a Streamlit AppTest smoke run."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pymupdf
import pytest
from openpyxl import load_workbook

from app.export import (audit_json, brief_to_pdf, brief_to_xlsx, build_exports, included_rows, make_entry,
                        normalize_keys, open_rows, source_text)
from app.impact import analyze
from app.proof import annotated_proof

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "inputs" / "artwork.pdf"
EMAIL = (ROOT / "inputs" / "email.txt").read_text(encoding="utf-8")
SPEC = ROOT / "inputs" / "content_sheet.xlsx"

SHEETS = ["Revision brief", "Questions & answers", "Conflicts", "Noticed", "Do not change",
          "Related documents", "Audit"]


@pytest.fixture(scope="module")
def brief():
    return analyze(PDF, EMAIL, SPEC, use_llm=False)


@pytest.fixture
def decisions(brief):
    normalize_keys(brief)
    r0, r3 = brief.rows[0], brief.rows[3]
    return {r3.key: make_entry(r3, "Reject"), r0.key: make_entry(r0, "Edit", "600 g (edited)")}


def test_xlsx_sheets_and_rows(brief, decisions):
    wb = load_workbook(io.BytesIO(brief_to_xlsx(brief, decisions)))
    assert wb.sheetnames == SHEETS
    ws = wb["Revision brief"]
    assert [c.value for c in ws[1]][:7] == ["#", "Element", "Current value on artwork", "New value",
                                             "Location on artwork", "Reason for change", "Source"]
    assert ws.max_row - 1 == len(brief.rows) - 1          # the rejected row is excluded
    assert wb["Audit"].max_row - 1 == len(brief.rows)     # ...but kept in the audit
    assert "600 g (edited)" in [c.value for c in ws["D"]]
    assert wb["Questions & answers"].max_row - 1 == len(brief.questions)


def test_pdf_brief(brief, decisions):
    data = brief_to_pdf(brief, decisions)
    assert data.startswith(b"%PDF")
    doc = pymupdf.open(stream=data)
    text = "".join(p.get_text() for p in doc)
    assert "Artwork Change Brief" in text and "Do not change" in text and "RELEASED WITH OPEN ITEMS" in text
    assert brief.rows[0].element in text


def test_empty_decisions_default_from_status(brief):
    assert len(included_rows(brief, {})) == len(brief.rows)
    assert {r.id for r in open_rows(brief, {})} >= {r.id for r in brief.rows if r.status in ("hold", "needs_input")}
    assert brief_to_xlsx(brief, {}).startswith(b"PK")


def test_proof_pdf(brief, decisions):
    data = annotated_proof(PDF, brief, decisions)
    assert data.startswith(b"%PDF")
    orig = pymupdf.open(str(PDF))
    out = pymupdf.open(stream=data)
    assert out.page_count == orig.page_count + 1
    n_annots = len(list(out[0].annots()))
    n_with_rects = sum(1 for r, d, _ in included_rows(brief, decisions) if r.rects)
    assert n_annots >= n_with_rects > 0
    assert "legend" in out[-1].get_text().lower()
    assert brief.rows[0].id in out[-1].get_text()


def test_audit_json(brief, decisions):
    doc = json.loads(audit_json(brief, decisions, answers={"Q_NAS": "x"}, llm_status={"mode": "off"},
                                input_files={"artwork_pdf": PDF, "content_sheet": SPEC}, email_text=EMAIL))
    assert len(doc["input_files"]["artwork_pdf"]["sha256"]) == 64
    assert doc["answers"] == {"Q_NAS": "x"} and doc["decisions"][brief.rows[3].key]["decision"] == "Reject"
    assert doc["decisions"][brief.rows[3].key]["reviewed"] is True
    assert doc["decisions"][brief.rows[1].key]["reviewed"] is False       # proposed / untouched
    assert doc["brief"]["rows"] and doc["exported_at"] and doc["open_items"]
    f = doc["input_files"]["artwork_pdf"]
    assert Path(f["path"]).is_absolute() and len(f["sha256"]) == 64
    assert len(doc["input_files"]["email"]["sha256"]) == 64


def test_decisions_keyed_by_stable_key_with_fallback(brief):
    import copy
    b = copy.deepcopy(brief)
    b.rows[1].key = ""
    b.rows[2].key = b.rows[0].key       # duplicate
    normalize_keys(b)
    keys = [r.key for r in b.rows]
    assert len(set(keys)) == len(keys) and all(keys)
    assert normalize_keys(b) is b and [r.key for r in b.rows] == keys     # idempotent


def test_source_prefix_and_status_confidence(brief):
    assert source_text(next(r for r in brief.rows if r.source_type == "rule")).startswith("Rule: ")
    assert source_text(next(r for r in brief.rows if r.source_type == "email" and not r.ai_suggested)
                       ).startswith("Email: ")
    text = " ".join("".join(p.get_text() for p in pymupdf.open(stream=brief_to_pdf(brief, {}))).split())
    assert "Rule: " in text and "Email: " in text and "conf " in text and "CHANGE (proposed)" in text


def test_build_exports_one_path(brief, decisions):
    ex = build_exports(brief, decisions, PDF, email_text=EMAIL, input_files={"content_sheet": SPEC})
    assert set(ex) == {"xlsx", "pdf", "proof", "audit"}
    doc = json.loads(ex["audit"])
    assert doc["counts"]["rejected"] == 1 and "1 rejected" in doc["summary"]
    wb = load_workbook(io.BytesIO(ex["xlsx"]))
    assert wb["Revision brief"].max_row - 1 == doc["counts"]["in_final_brief"]


def test_proof_hides_guide_layers_and_marks_targets(brief):
    data = annotated_proof(PDF, brief, {}, show_keep=True)
    d = pymupdf.open(stream=data)
    cfg = {c["text"]: c["on"] for c in d.layer_ui_configs() if c["depth"] == 0}
    assert cfg["DESIGN"] and not cfg["FOLDING CARTON_DYNAMIC.ARD"]
    legend = " ".join(pg.get_text() for pg in list(d)[1:])
    assert "not on the artwork" in legend.lower() and "target zone" in legend.lower()


# ------------------------------------------------------------------ Streamlit AppTest
@pytest.fixture
def app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("ESKO_LLM_OFFLINE", "1")
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path / "llm"))
    return AppTest.from_file(str(ROOT / "app" / "ui.py"), default_timeout=120)


def _goto(at, tab):
    at.session_state["main_tab"] = tab
    return at.run()


def test_ui_smoke(app):
    at = app.run()
    assert not at.exception
    assert any("Analyze" in b.label for b in at.sidebar.button)


def test_ui_analyze_shows_chips_and_fixed_tab_labels(app):
    at = app.run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    chips = " ".join(m.value for m in at.markdown)
    assert "Ready for the agency" in chips and "Decisions needed from you" in chips
    assert "The email asks for" in chips and "the email never mentioned" in chips
    assert [t.label for t in at.tabs] == ["1 · What the email asks", "2 · Your decisions",
                                          "3 · Brief for the agency", "4 · Send"]
    assert at.session_state["brief"] is not None and len(at.session_state["brief"].rows) >= 5


def test_ui_essential_answers_land_on_brief_and_decisions_persist(app):
    at = app.run()
    at.sidebar.button[0].click().run()
    _goto(at, "2 · Your decisions")
    assert not at.exception
    brief = at.session_state["brief"]
    essential = [q for q in brief.questions if q.essential and not q.answer]
    assert [q.id for q in essential] == ["Q_DATE_SYRUP", "Q_CARTON"]
    run_id = at.session_state["run_id"]
    # answer the carton question only; defaults must NOT be sent back as user answers
    carton = next(q for q in essential if q.id == "Q_CARTON")
    at.radio(key=f"qa_{run_id}_Q_CARTON").set_value(carton.options[0]).run()
    next(b for b in at.button if b.label == "Apply and update the brief").click().run()
    assert not at.exception
    assert at.session_state["main_tab"] == "3 · Brief for the agency"
    assert at.session_state["answers"] == {"Q_CARTON": carton.options[0]}
    nb = at.session_state["brief"]
    assert next(r for r in nb.rows if r.key == "D10").status == "proposed"
    run_id = at.session_state["run_id"]
    # only the active tab renders: the Apply button of the decisions tab is gone
    assert not any(b.label == "Apply and update the brief" for b in at.button)

    # reject a row (selected through the multiselect fallback)
    brief = at.session_state["brief"]
    key = brief.rows[3].key
    at.multiselect(key=f"pick_{run_id}").set_value([key]).run()
    next(b for b in at.button if b.label.startswith("Reject (")).click().run()
    assert at.session_state["overrides"][key]["decision"] == "Reject"

    # apply answers again from the decisions tab: decision persists, run_id bumped, back on the brief
    _goto(at, "2 · Your decisions")
    next(b for b in at.button if b.label == "Apply and update the brief").click().run()
    assert not at.exception
    assert at.session_state["overrides"][key]["decision"] == "Reject"
    assert at.session_state["run_id"] > run_id
    assert at.session_state["main_tab"] == "3 · Brief for the agency"

    # export tab: downloads exist (rejected row excluded, audit keeps it)
    _goto(at, "4 · Send")
    assert not at.exception
    boxes = [c for c in at.checkbox if c.key and c.key.startswith("release_ok_")]
    if boxes:
        boxes[0].check().run()
    dls = at.get("download_button")
    assert len(dls) == 4


def test_ui_select_row_edit_and_accept_all(app):
    at = app.run()
    at.sidebar.button[0].click().run()
    _goto(at, "3 · Brief for the agency")
    assert not at.exception
    run_id = at.session_state["run_id"]
    brief = at.session_state["brief"]
    n_prop = len([r for r in brief.rows if r.status == "proposed"])
    labels = [b.label for b in at.button]
    assert f"Accept all ready rows ({n_prop})" in labels
    keys = [r.key for r in brief.rows]
    off = next(r for r in brief.rows if not r.rects)                     # a row without rects
    at.multiselect(key=f"pick_{run_id}").set_value([keys[0], off.key]).run()
    assert not at.exception
    assert any("not on the artwork" in i.value for i in at.info) or off.location.startswith(("Front panel", "Whole"))
    at.multiselect(key=f"pick_{run_id}").set_value([keys[0]]).run()
    at.selectbox(key=f"dec_{keys[0]}_{at.session_state['ver']}").set_value("Reject")
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception
    ent = at.session_state["overrides"][keys[0]]
    assert ent["decision"] == "Reject" and ent["base"]["status"] == brief.rows[0].status
    next(b for b in at.button if b.label.startswith("Accept all ready rows")).click().run()
    assert at.session_state["overrides"][keys[0]]["decision"] == "Reject"   # untouched
    assert any(v["decision"] == "Accept" for v in at.session_state["overrides"].values())


def test_ui_change_an_auto_answer(app):
    at = app.run()
    at.sidebar.button[0].click().run()
    _goto(at, "2 · Your decisions")
    brief = at.session_state["brief"]
    q = next(x for x in brief.questions if x.id == "Q_SERVING")
    assert q.answered_by == "auto" and not q.essential
    keep85 = next(o for o in q.options if "keep current" in o)
    run_id = at.session_state["run_id"]
    at.radio(key=f"qa_{run_id}_Q_SERVING").set_value(keep85).run()
    next(b for b in at.button if b.label == "Apply and update the brief").click().run()
    assert not at.exception
    assert at.session_state["answers"] == {"Q_SERVING": keep85}
    nb = at.session_state["brief"]
    assert "about 7" in next(r for r in nb.rows if r.key == "D2").new_value
    assert next(x for x in nb.questions if x.id == "Q_SERVING").answered_by == "user"
    assert next(x for x in nb.questions if x.id == "Q_FOP").answered_by == "auto"
