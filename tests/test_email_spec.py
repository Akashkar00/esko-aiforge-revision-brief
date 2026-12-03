import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm  # noqa: E402
from app.email_parser import extract_changes, verify_changes, verify_quote  # noqa: E402
from app.models_change import ChangeRequest  # noqa: E402
from app.spec import parse_spec  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMAIL = (ROOT / "inputs" / "email.txt").read_text(encoding="utf-8")


def test_rules_extractor_five_changes():
    res = extract_changes(EMAIL, use_llm=False)
    assert res.extractor == "rules"
    by = {c.element: c for c in res.changes}
    assert [c.id for c in res.changes] == ["E1", "E2", "E3", "E4", "E5"]
    assert set(by) == {"Net quantity", "Ingredient: oil", "Ingredient: sweetener",
                       "Marketing copy", "Barcode"}
    assert (by["Net quantity"].current_value_hint, by["Net quantity"].new_value) == ("480 g", "600 g")
    assert by["Ingredient: oil"].new_value.lower() == "sunflower oil"
    assert by["Ingredient: sweetener"].current_value_hint == "honey"
    assert by["Ingredient: sweetener"].new_value == "date syrup"
    assert by["Marketing copy"].current_value_hint == "Start tapping, swishing & shaking your tail fins!"
    assert by["Marketing copy"].new_value == "Berry good mornings start with a splash of crunch"
    assert by["Barcode"].action == "hold" and by["Barcode"].new_value is None
    for c in res.changes:
        assert c.quote_verified and c.source_quote in EMAIL


def test_quote_verifier_fixes_curly_variant():
    # straight quotes + odd whitespace/case vs the curly-quoted email text
    q = 'with new copy "berry good mornings  start with a splash of crunch"'
    exact, ok = verify_quote(EMAIL, q)
    assert ok and exact in EMAIL and "“" in exact


def test_quote_verifier_rejects_fabricated():
    exact, ok = verify_quote(EMAIL, "Please also change the carton colour to blue")
    assert not ok and exact == "Please also change the carton colour to blue"


def test_spec_parser_facts():
    s = parse_spec(ROOT / "inputs" / "content_sheet.xlsx")
    assert "Honey (9%)" in s.fields["Ingredient List"]
    assert s.nutrition["Total Carbohydrate"]["amount"] == "15g"
    assert s.nutrition["Sodium"]["amount"] == "25mg"
    assert s.nutrition["Total Fat"]["dv"] == "2.2%*"
    assert s.fields["UPC / Barcode"] == "1 20000 00003 6"
    assert s.fields["Nutritive Sweetener"] == "Honey, Coconut Sugar"
    assert s.fields["Dietary Information"].startswith("Suitable for vegetarians")


class _Out(BaseModel):
    x: int


def test_llm_offline_empty_cache_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("ESKO_LLM_OFFLINE", "1")
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path))
    assert llm.call_structured("sys", "user", _Out) is None
    assert llm.llm_status()["mode"] == "cache-only"


def test_llm_cache_hit_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("ESKO_LLM_OFFLINE", "1")
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path))
    path = llm._cache_path(llm._model(), "sys", "user", _Out, "", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"x": 7}')
    assert llm.call_structured("sys", "user", _Out) == _Out(x=7)


def test_extract_changes_falls_back_when_llm_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("ESKO_LLM_OFFLINE", "1")
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path))
    assert extract_changes(EMAIL, use_llm=True).extractor == "rules"


@pytest.mark.parametrize("quote", [
    "moving Berry Crunch from 480 g to 650 g",
    "from 480 g to 6000 g",
    "replacing the honey with date sugar",
    "new copy “Berry good mornings start with a splash of crumb”",
    "from 480 g to 600 kg",
])
def test_quote_verifier_rejects_altered_values(quote):
    exact, ok = verify_quote(EMAIL, quote)
    assert not ok and exact == quote


def test_quote_verifier_snaps_to_whole_words():
    exact, ok = verify_quote(EMAIL, "Start tapping swishing shaking your tail fins")
    assert ok and exact in EMAIL and exact.startswith("Start") and exact.endswith("fins")
    exact, ok = verify_quote(EMAIL, "from 480g to 600g")  # spacing differs only
    assert ok and exact == "from 480 g to 600 g"
    assert not verify_quote(EMAIL, "splash of cru")[1]  # mid-word cut


def test_value_grounding_catches_new_value_not_in_email():
    c = ChangeRequest(id="E1", element="Net quantity", action="replace", current_value_hint="480g",
                      new_value="650 g", source_quote="from 480 g to 600 g", confidence=0.9)
    out = verify_changes(EMAIL, [c])[0]
    assert out.quote_verified and out.value_grounded is False and out.confidence <= 0.3
    ok = verify_changes(EMAIL, [c.model_copy(update={"new_value": "600g"})])[0]
    assert ok.value_grounded and ok.confidence == 0.9  # "600g" == "600 g"


def test_rules_sample_has_no_unclear_points():
    res = extract_changes(EMAIL, use_llm=False)
    assert res.unclear_points == [] and all(c.value_grounded for c in res.changes)


def test_rules_switch_pack_drop_ingredient_keep_barcode():
    res = extract_changes("Please switch the pack to 750g and drop the coconut sugar; "
                          "keep the barcode as is.", use_llm=False)
    by = {c.element: c for c in res.changes}
    assert by["Net quantity"].new_value == "750g" and by["Net quantity"].action == "replace"
    sug = by["Ingredient: sweetener"]
    assert sug.action == "remove" and sug.current_value_hint == "coconut sugar"
    assert not any(c.action == "hold" or c.element == "Barcode" for c in res.changes)
    assert len(res.changes) == 2 and all(c.quote_verified for c in res.changes)


def test_rules_negation_is_not_a_change():
    for t in ["Please do not replace the honey with date syrup.",
              "We are not moving Berry Crunch from 480 g to 600 g.",
              "Don't leave the barcode empty."]:
        res = extract_changes(t, use_llm=False)
        assert res.changes == [], t
        assert any("manual review" in u for u in res.unclear_points)
        assert any("Negated" in u for u in res.unclear_points), t


def test_rules_deadline_is_not_a_change():
    res = extract_changes("Heads up, the deadline is now Friday.", use_llm=False)
    assert res.changes == []
    assert "Rules fallback recognised no change; manual review required" in res.unclear_points


def test_rules_unconsumed_change_verb_is_flagged():
    res = extract_changes("Please update the nutrition table and switch the pack to 750g.",
                          use_llm=False)
    assert [c.element for c in res.changes] == ["Net quantity"]
    assert any("nutrition table" in u for u in res.unclear_points)


def test_rules_quote_regex_requires_paired_quotes():
    res = extract_changes("Please remove the line 'Start tapping' now, it's old.", use_llm=False)
    assert res.changes == []  # straight single quotes are not quote marks


# ------------------------------------------------------------------ llm.call_structured robustness
class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Resp:
    def __init__(self, stop_reason, text="", rid="req_1"):
        self.stop_reason = stop_reason
        self.content = [_Block(text)]
        self._request_id = rid


class _StubClient:
    api_key = "x"

    def __init__(self, resp):
        self.calls = []
        outer = self

        class _Messages:
            def create(self, **kw):
                outer.calls.append(kw)
                return resp

        self.messages = _Messages()


def _stub(monkeypatch, tmp_path, resp):
    monkeypatch.delenv("ESKO_LLM_OFFLINE", raising=False)
    monkeypatch.setenv("ESKO_LLM_CACHE_DIR", str(tmp_path))
    client = _StubClient(resp)
    monkeypatch.setattr(llm, "_make_client", lambda: client)
    return client


@pytest.mark.parametrize("resp", [
    _Resp("refusal", '{"x": 1}'),
    _Resp("max_tokens", '{"x": 1'),
    _Resp("end_turn", "not json at all"),
    _Resp("end_turn", '{"x": "NaN-not-int"}'),
    _Resp("end_turn", ""),
])
def test_call_structured_returns_none_on_bad_output(monkeypatch, tmp_path, resp):
    client = _stub(monkeypatch, tmp_path, resp)
    assert llm.call_structured("sys", "user", _Out) is None
    assert client.calls and not list(tmp_path.iterdir())  # nothing cached for a failure


def test_call_structured_success_uses_json_schema_and_caches(monkeypatch, tmp_path):
    client = _stub(monkeypatch, tmp_path, _Resp("end_turn", '{"x": 3}'))
    assert llm.call_structured("sys", "user", _Out, effort="low") == _Out(x=3)
    fmt = client.calls[0]["output_config"]
    assert fmt["effort"] == "low" and fmt["format"]["type"] == "json_schema"
    assert fmt["format"]["schema"].get("additionalProperties") is False
    # cached now: no second API call; effort / max_tokens are part of the key
    assert llm.call_structured("sys", "user", _Out, effort="low") == _Out(x=3)
    assert len(client.calls) == 1
    assert llm._cache_path("m", "s", "u", _Out, "", None, "low", 100) != \
        llm._cache_path("m", "s", "u", _Out, "", None, "high", 100) != \
        llm._cache_path("m", "s", "u", _Out, "", None, "high", 200)


def test_media_type_sniffing():
    assert llm._media_type(b"\x89PNG\r\n\x1a\nxxxx") == "image/png"
    assert llm._media_type(b"\xff\xd8\xff\xe0xxxx") == "image/jpeg"


def test_llm_keep_action_dropped_and_unexpected_not_coerced(monkeypatch):
    from app import email_parser as ep
    res = ep._LLMExtraction(changes=[
        ep._LLMChange(element="Net quantity", action="replace", current_value_hint="480 g",
                      new_value="600 g", source_quote="from 480 g to 600 g", confidence=0.9, notes=None),
        ep._LLMChange(element="Barcode", action="keep", current_value_hint=None, new_value=None,
                      source_quote="leave that empty", confidence=0.9, notes=None),
    ], unclear_points=[])
    monkeypatch.setattr(ep.llm, "call_structured", lambda *a, **k: res)
    out = extract_changes(EMAIL, use_llm=True)
    assert out.extractor == "llm" and [c.element for c in out.changes] == ["Net quantity"]
    assert any("Barcode" in u for u in out.unclear_points)
    with pytest.raises(ValueError):  # unexpected action is rejected by the schema, not coerced
        ep._LLMChange(element="x", action="delete", current_value_hint=None, new_value=None,
                      source_quote="q", confidence=1, notes=None)


def test_spec_nutrition_by_basis():
    s = parse_spec(ROOT / "inputs" / "content_sheet.xlsx")
    assert s.nutrition_primary_basis == "250g" and s.portions_selected == "480g"
    assert s.nutrition["Total Fat"] == {"amount": "15g", "dv": "2.2%*"}  # unchanged: col B as printed
    assert s.nutrition_by_basis["Total Fat"]["250g"] == s.nutrition["Total Fat"]
    assert s.nutrition_by_basis["Total Fat"]["480g"]["amount"] == "28.8g"
    assert s.nutrition_by_basis["Calories"]["480g"]["amount"] == "319"
    assert s.nutrition_by_basis["Total Fat"]["1000g"]["amount"] == "60g"
