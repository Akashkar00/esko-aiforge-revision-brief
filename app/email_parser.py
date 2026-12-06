"""Extract structured change requests from a packaging change-request email.

Two paths:
  * LLM (default): Gemini extracts every requested change; output is validated.
  * Rules fallback: regexes tuned on common phrasing ("from X to Y", "the X is
    now Y", "replacing the X with Y", `remove the line "..."`, "leave that
    empty").  It is a FALLBACK tuned on the sample email's style, not a general
    NLU system; novel phrasing will be missed (the LLM path is the real one).

Either way, quotes are verified deterministically against the email text.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Literal

from pydantic import BaseModel

from app import llm
from app.models_change import ChangeRequest, EmailExtraction

# ---------------------------------------------------------------- quote checks

_CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "−": "-", " ": " ",
}


# whitespace between a number and its unit ("480 g" == "480g") is not significant
_NUM_UNIT_GAP = re.compile(r"(?<=\d)\s+(?=(?:kg|mg|mcg|g|oz|lbs?|ml|cl|l|kj|kcal)\b|%)", re.I)
_WORD_RE = re.compile(r"[^\W_]+")


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize (quotes, dashes, whitespace, case, number-unit spacing); return string + index
    map from each normalized char back to its index in the original text."""
    drop: set[int] = set()
    for m in _NUM_UNIT_GAP.finditer(text):
        drop.update(range(m.start(), m.end()))
    out: list[str] = []
    idx: list[int] = []
    prev_space = True  # also strips leading whitespace
    for i, ch in enumerate(text):
        if i in drop:
            continue
        ch = _CHAR_MAP.get(ch, ch)
        if ch.isspace():
            if prev_space:
                continue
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


def _words(text: str) -> list[str]:
    """Normalized word tokens (punctuation, case, quote style, '480 g' vs '480g' ignored)."""
    return _WORD_RE.findall(_normalize_with_map(text)[0])


def _find_words(hay: list[str], needle: list[str]) -> int:
    n = len(needle)
    if n == 0:
        return -1
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return -1


def verify_quote(email_text: str, quote: str) -> tuple[str, bool]:
    """Return (exact_quote, verified). Verified only if the quote's words appear in the email
    in the same order with identical words and numbers: cosmetic differences (curly vs straight
    quotes, whitespace, case, punctuation, "480 g" vs "480g") are fixed by returning the exact
    email substring, snapped to whole words. Altered words/numbers ("650 g", "date sugar") are
    NOT verified and the quote is returned unchanged."""
    nq, _ = _normalize_with_map(quote)
    if not nq:
        return quote, False
    ne, emap = _normalize_with_map(email_text)

    def exact(start: int, end: int) -> str:  # end exclusive, in normalized coords
        return email_text[emap[start]: emap[end - 1] + 1]

    hit = ne.find(nq)
    while hit >= 0:
        pos, end = hit, hit + len(nq)
        # snap outward to word boundaries so a slice never starts/ends mid-word
        while pos > 0 and ne[pos - 1].isalnum() and ne[pos].isalnum():
            pos -= 1
        while end < len(ne) and ne[end].isalnum() and ne[end - 1].isalnum():
            end += 1
        if _words(exact(pos, end)) == _words(quote):
            return exact(pos, end), True
        hit = ne.find(nq, hit + 1)

    qw = _words(quote)
    if len(qw) >= 2:  # punctuation-only differences: same word sequence, different punctuation
        spans = [(m.start(), m.end()) for m in _WORD_RE.finditer(ne)]
        hay = [ne[a:b] for a, b in spans]
        k = _find_words(hay, qw)
        if k >= 0:
            return exact(spans[k][0], spans[k + len(qw) - 1][1]), True
    return quote, False


def _value_grounded(email_words: list[str], value: str | None) -> bool:
    """True if the value (or, if it ends in a number-free parenthetical annotation, the value
    without it) occurs in the email as a contiguous word sequence."""
    if value is None or not value.strip():
        return True
    cands = [value, re.sub(r"\s*\([^)\d]*\)\s*$", "", value)]
    for v in cands:
        w = _words(v)
        if not w:
            return True
        if _find_words(email_words, w) >= 0:
            return True
    return False


def verify_changes_ex(email_text: str, changes: list[ChangeRequest]
                      ) -> tuple[list[ChangeRequest], list[str]]:
    """Verify quotes AND value grounding. Returns (changes, extra unclear points).
    A change whose new_value / current_value_hint is not in the email gets
    value_grounded=False, confidence <= 0.3 and an unclear point."""
    ew = _words(email_text)
    out, unclear = [], []
    for c in changes:
        q, ok = verify_quote(email_text, c.source_quote)
        bad = [f"{lbl} {v!r}" for lbl, v in (("new value", c.new_value),
                                              ("current value", c.current_value_hint))
               if not _value_grounded(ew, v)]
        conf = c.confidence if ok else min(c.confidence, 0.3)
        upd: dict = {"source_quote": q, "quote_verified": ok}
        if bad:
            conf = min(conf, 0.3)
            upd["value_grounded"] = False
            unclear.append(f"{c.id} ({c.element}): {' and '.join(bad)} not found in the email "
                           "text; confirm with the requester")
        upd["confidence"] = conf
        out.append(c.model_copy(update=upd))
    return out, unclear


def verify_changes(email_text: str, changes: list[ChangeRequest]) -> list[ChangeRequest]:
    return verify_changes_ex(email_text, changes)[0]


# ------------------------------------------------------------------ LLM path

_VALID_ACTIONS = ("replace", "remove", "add", "hold")


class _LLMChange(BaseModel):
    element: str
    action: Literal["replace", "remove", "add", "hold", "keep"]
    current_value_hint: str | None
    new_value: str | None
    source_quote: str
    confidence: float
    notes: str | None


class _LLMExtraction(BaseModel):
    changes: list[_LLMChange]
    unclear_points: list[str]


_SYSTEM = """You are a packaging change-request analyst at a consumer-goods company. \
You read an email asking for changes to a product's packaging artwork and list every \
change that is explicitly requested.

Rules:
- Extract EVERY requested change, including holds (e.g. "leave the barcode empty for now" \
-> action "hold").
- Split compound sentences into separate changes. A change of oil and a swap of honey for \
date syrup are two changes even if in one sentence.
- action is one of: replace, remove, add, hold, keep. If copy is removed and replaced with new \
copy, that is ONE "replace" change. "keep" = the email explicitly says to leave something \
unchanged ("keep the barcode as is", "do not change the oil"); it is recorded but is NOT a change.
- Respect negation: never turn "do not change X" / "don't remove X" into a replace/remove.
- element: a short label such as "Net quantity", "Ingredient: oil", "Ingredient: sweetener", \
"Marketing copy", "Barcode".
- current_value_hint: what the email says the item is today (e.g. "480 g", "honey"); null \
if the email does not say. new_value: the requested new value; null for hold or removal \
without replacement. Both must use words that appear in the email; never invent values. \
new_value is only the value to print: drop qualifiers such as "only", "now", "instead" \
("the oil is now sunflower oil only" -> "sunflower oil").
- source_quote: copy the shortest exact clause from the email that supports the change, \
character for character. Never paraphrase.
- Do NOT infer unrequested or knock-on changes (regulatory or derived consequences are \
handled elsewhere). Only what the email asks for.
- confidence is 0 to 1. Put anything ambiguous in unclear_points rather than guessing."""


_QUALIFIER = re.compile(r"^(?:only|just|now)\s+|\s+(?:only|now|instead)$", re.I)


def _strip_qualifiers(element: str, value: str | None) -> str | None:
    """'sunflower oil only' -> 'sunflower oil'. Copy/text values are left verbatim."""
    if not value or any(w in element.lower() for w in ("copy", "text", "claim", "line")):
        return value
    prev = None
    while prev != value:
        prev, value = value, _QUALIFIER.sub("", value).strip()
    return value or prev


def _llm_extract(email_text: str) -> EmailExtraction | None:
    res = llm.call_structured(_SYSTEM, f"EMAIL:\n\n{email_text}", _LLMExtraction,
                              effort="medium", cache_key_extra="email_extract_v3")
    if res is None or not res.changes:
        return None
    changes: list[ChangeRequest] = []
    unclear = list(res.unclear_points)
    for c in res.changes:
        if c.action == "keep":
            unclear.append(f"Explicitly kept unchanged (no change): {c.element} - "
                           f"\"{c.source_quote}\"" + (f" ({c.notes})" if c.notes else ""))
            continue
        if c.action not in _VALID_ACTIONS:  # defensive (e.g. stale cache): never coerce to replace
            unclear.append(f"Unrecognised action {c.action!r} for {c.element}: \"{c.source_quote}\"")
            continue
        changes.append(ChangeRequest(
            id=f"E{len(changes) + 1}", element=c.element, action=c.action,
            current_value_hint=c.current_value_hint, new_value=_strip_qualifiers(c.element, c.new_value),
            source_quote=c.source_quote,
            confidence=max(0.0, min(1.0, c.confidence)), notes=c.notes))
    verified, extra = verify_changes_ex(email_text, changes)
    return EmailExtraction(changes=verified, unclear_points=unclear + extra, extractor="llm")


# ---------------------------------------------------------------- rules path

# Paired quotes only: “…”, "…", ‘…’ (a bare ' is an apostrophe, not a quote mark).
_QUOTED = r"(?:“([^”]+)”|\"([^\"]+)\"|‘([^’]+)’)"
_AMT = r"\d+(?:[.,]\d+)?\s?(?:kg|g|oz|lbs?|ml|l|cl|fl\.?\s?oz)\b"
_SWEETENER_WORDS = {"honey", "sugar", "syrup", "sweetener", "stevia", "molasses", "agave"}
_INGREDIENT_WORDS = _SWEETENER_WORDS | {
    "oil", "flour", "salt", "flavouring", "flavoring", "spice", "fat", "starch", "nut",
    # common cereal / snack ingredients (singular; plurals are matched by _singular)
    "oat", "flake", "seed", "grain", "wheat", "spelt", "barley", "rye", "rice", "corn", "almond",
    "pecan", "walnut", "hazelnut", "cashew", "peanut", "raisin", "berry", "cranberry", "fruit",
    "chocolate", "cocoa", "coconut", "cinnamon", "ginger", "vanilla", "milk", "butter"}
# "the X is now Y" only counts when X is a product attribute / ingredient-like noun
# (so "the deadline is now Friday" is NOT a change).
_ATTRIBUTE_WORDS = _INGREDIENT_WORDS | {
    "weight", "size", "copy", "barcode", "ingredient", "ingredients", "recipe", "quantity",
    "pack", "text", "tagline", "claim", "blend"}
_QTY_SUBJECT = {"weight", "size", "quantity", "pack"}
_NEGATION = re.compile(r"\b(?:do\s+not|don'?t|never|not|no\s+longer|shouldn'?t|should\s+not)\b", re.I)
_CHANGE_VERB = re.compile(
    r"\b(?:switch(?:es|ed|ing)?|chang(?:e|es|ed|ing)|drop(?:s|ped|ping)?|remov(?:e|es|ed|ing)|"
    r"add(?:s|ed|ing)?|keep(?:s|ing)?|updat(?:e|es|ed|ing)|replac(?:e|es|ed|ing)|"
    r"mov(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|"
    r"swap(?:s|ped|ping)?|says?)\b", re.I)


def _cap(s: str) -> str:
    s = s.strip()
    return s[:1].upper() + s[1:]


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _wordset(text: str) -> set[str]:
    """Lower-case words of `text` plus their singular forms ('oats' -> {'oats', 'oat'})."""
    ws = re.findall(r"[a-z]+", text.lower())
    return set(ws) | {_singular(w) for w in ws}


def _ingredient_element(thing: str) -> str:
    t = thing.strip().lower()
    words = _wordset(t)
    if words & _SWEETENER_WORDS:
        return "Ingredient: sweetener"
    if words & _INGREDIENT_WORDS:
        return f"Ingredient: {t}"
    return _cap(t)


def _quoted(m: re.Match, first: int = 1) -> str:
    return next(g for g in m.groups()[first - 1:first + 2] if g).strip()


def _clause_start(text: str, pos: int) -> int:
    k = max(text.rfind(c, 0, pos) for c in ".;!?\n,:")
    for m in re.finditer(r"\s(?:and|but|then|also)\s", text[:pos], re.I):
        k = max(k, m.end() - 1)
    return k + 1


def _mask_quotes(text: str) -> str:
    return re.sub(_QUOTED, lambda m: " " * len(m.group(0)), text)


def _rules_extract(email_text: str) -> EmailExtraction:
    found: list[tuple[int, ChangeRequest]] = []
    unclear: list[str] = []
    consumed: list[tuple[int, int]] = []  # text ranges explained by a rule (incl. negated/kept)
    masked = _mask_quotes(email_text)

    def take(start: int, end: int, verb_pos: int | None = None) -> bool:
        """Register a rule match. Returns False (and records an unclear point) if negated."""
        cs = _clause_start(email_text, start)
        consumed.append((cs, end))
        prefix = masked[cs:start if verb_pos is None else verb_pos]
        if _NEGATION.search(prefix):
            unclear.append(f"Negated instruction ignored (not a change): "
                           f"\"{email_text[cs:end].strip()}\"")
            return False
        return True

    def add(pos: int, **kw):
        found.append((pos, ChangeRequest(id="", **kw)))

    # 1. "from X to Y" quantity
    for m in re.finditer(rf"\bfrom\s+({_AMT})\s+to\s+({_AMT})", email_text, re.I):
        if not take(m.start(), m.end()):
            continue
        add(m.start(), element="Net quantity", action="replace",
            current_value_hint=m.group(1).strip(), new_value=m.group(2).strip(),
            source_quote=m.group(0), confidence=0.85,
            notes="Pack size change; derived consequences handled later.")

    # 1b. "switch/change the pack to 750g" (net quantity)
    for m in re.finditer(
            rf"\b(?:switch|change|move|update|increase|decrease)\s+(?:the\s+)?"
            rf"(?:pack(?:\s+size)?|(?:net\s+)?(?:weight|quantity|size))\s+to\s+({_AMT})",
            email_text, re.I):
        if not take(m.start(), m.end()):
            continue
        add(m.start(), element="Net quantity", action="replace", current_value_hint=None,
            new_value=m.group(1).strip(), source_quote=m.group(0), confidence=0.8,
            notes="Pack size change; current value not in the email, resolve from artwork.")

    # 1c. "the new pack is 1 kg" / "net weight will be 750g" (net quantity; "is now" is rule 2)
    for m in re.finditer(
            rf"\b(?:new\s+)?(?:pack(?:\s+size)?|net\s+(?:weight|quantity|contents?)|weight)\s+"
            rf"(?:is|will\s+be|becomes)\s+(?!now\b)({_AMT})", email_text, re.I):
        if any(a <= m.start() < b for a, b in consumed):
            continue
        if not take(m.start(), m.end()):
            continue
        add(m.start(), element="Net quantity", action="replace", current_value_hint=None,
            new_value=m.group(1).strip(), source_quote=m.group(0), confidence=0.75,
            notes="Pack size change; current value not in the email, resolve from artwork.")

    # 2. "the X is now Y [only]"  (X must be an attribute / ingredient-like noun)
    for m in re.finditer(
            r"\bthe\s+([a-z][a-z ]{1,30}?)\s+is\s+now\s+([^.,;:!?\n]+?)(?:\s+only)?(?=[.,;:!?\n]|$)",
            email_text, re.I):
        thing, new = m.group(1), m.group(2)
        words = _wordset(thing)
        if not words & _ATTRIBUTE_WORDS:
            continue
        if not take(m.start(), m.end(), masked.lower().find(" is now", m.start())):
            continue
        if words & _QTY_SUBJECT and re.fullmatch(_AMT, new.strip(), re.I):
            add(m.start(), element="Net quantity", action="replace", current_value_hint=None,
                new_value=new.strip(), source_quote=m.group(0), confidence=0.75,
                notes="Pack size change; current value not in the email, resolve from artwork.")
            continue
        elem = _ingredient_element(thing)
        hint = thing.strip().lower()
        add(m.start(), element=elem, action="replace", current_value_hint=hint,
            new_value=_cap(new), source_quote=m.group(0), confidence=0.75,
            notes="Current exact wording is not in the email; resolve from artwork.")

    # 3. "replacing the X with Y"
    for m in re.finditer(r"\breplac(?:e|ing)\s+the\s+([a-z][a-z ]{1,30}?)\s+with\s+([^.,;:!?\n]+)",
                         email_text, re.I):
        thing, new = m.group(1).strip(), m.group(2).strip()
        if not take(m.start(), m.end()):
            continue
        add(m.start(), element=_ingredient_element(thing), action="replace",
            current_value_hint=thing.lower(), new_value=new,
            source_quote=m.group(0).rstrip(), confidence=0.8)

    # 3b. "drop / remove the X" (ingredient removal; "remove the line “…”" is rule 4)
    for m in re.finditer(
            r"\b(?:drop|remove|delete|take\s+out)\s+(?:the\s+)?([a-z][a-z ]{1,40}?)"
            r"(?=\s+(?:from|and|as|since|because)\b|[.,;:!?\n]|$)", email_text, re.I):
        thing = m.group(1).strip()
        if not _wordset(thing) & _INGREDIENT_WORDS:
            continue
        if not take(m.start(), m.end()):
            continue
        add(m.start(), element=_ingredient_element(thing), action="remove",
            current_value_hint=thing.lower(), new_value=None, source_quote=m.group(0),
            confidence=0.75, notes="Ingredient removal; exact printed wording to be resolved from artwork.")

    # 4. remove the line "..." (+ optional replacement copy in the same / next sentence)
    for m in re.finditer(rf"\bremove\s+the\s+line\s+{_QUOTED}", email_text, re.I):
        old = _quoted(m)
        rep = re.search(rf"\breplac(?:e|ing)\s+it\s+with\s+(?:new\s+copy\s+)?{_QUOTED}",
                        email_text[m.end():], re.I)
        if rep:
            between = masked[m.end(): m.end() + rep.start()]
            if len(re.findall(r"[.!?](?:\s|$)", between)) > 1:  # farther than the next sentence
                rep = None
        end = m.end() + rep.end() if rep else m.end()
        if not take(m.start(), end):
            continue
        if rep:
            add(m.start(), element="Marketing copy", action="replace",
                current_value_hint=old, new_value=_quoted(rep),
                source_quote=email_text[m.start():end], confidence=0.85)
        else:
            add(m.start(), element="Copy line", action="remove", current_value_hint=old,
                new_value=None, source_quote=m.group(0), confidence=0.7)

    # 5. "keep X as is / unchanged": explicit NO change (never a hold)
    for m in re.finditer(r"\bkeep\s+(?:the\s+)?([a-z][a-z ]{1,30}?)\s+(?:as\s+is|unchanged|the\s+same|"
                         r"as\s+it\s+is)", email_text, re.I):
        take(m.start(), m.end())
        if not _NEGATION.search(masked[_clause_start(email_text, m.start()):m.start()]):
            unclear.append(f"Explicitly kept unchanged (no change): {m.group(1).strip()} - "
                           f"\"{m.group(0)}\"")

    # 6. barcode hold
    for m in re.finditer(r"[^.!?\n]*\b(?:barcode|gs1|gtin|upc)\b[^.!?\n]*[.!?]?", email_text, re.I):
        sent = m.group(0)
        lv = re.search(r"\bleave\b[^.!?]*\b(?:empty|blank)\b", sent, re.I)
        if lv:
            quote = sent.strip()
            start = m.start() + (len(sent) - len(sent.lstrip()))
            if not take(m.start() + lv.start(), m.start() + lv.end()):
                continue
            add(start, element="Barcode", action="hold",
                current_value_hint=None, new_value=None, source_quote=quote, confidence=0.85,
                notes="New GTIN pending from GS1; keep placeholder and quiet zone, status HOLD.")

    # change-verb sentences no rule explained -> flag instead of silently dropping them
    flagged: set[str] = set()
    for m in _CHANGE_VERB.finditer(masked):
        if any(a <= m.start() < b for a, b in consumed):
            continue
        lo = max(masked.rfind(c, 0, m.start()) for c in ".!?\n") + 1
        hi_m = re.search(r"[.!?](?:\s|$)|\n", masked[m.end():])
        hi = m.end() + hi_m.end() if hi_m else len(email_text)
        sent = " ".join(email_text[lo:hi].split())
        if sent and sent not in flagged:
            flagged.add(sent)
            if _NEGATION.search(masked[_clause_start(email_text, m.start()):m.start()]):
                unclear.append(f"Negated instruction ignored (not a change): \"{sent}\"")
                continue
            unclear.append(f"Possible change not recognised by the rules fallback "
                           f"(manual review): \"{sent}\"")

    found.sort(key=lambda t: t[0])
    changes = [c.model_copy(update={"id": f"E{i}"}) for i, (_, c) in enumerate(found, 1)]
    if not changes:
        unclear.insert(0, "Rules fallback recognised no change; manual review required")
    verified, extra = verify_changes_ex(email_text, changes)
    return EmailExtraction(changes=verified, unclear_points=unclear + extra, extractor="rules")


# --------------------------------------------------------------------- API

def extract_changes(email_text: str, use_llm: bool = True) -> EmailExtraction:
    """LLM extraction (if enabled and available) else rules fallback; quotes are
    always verified against the email."""
    if use_llm:
        res = _llm_extract(email_text)
        if res is not None:
            return res
    return _rules_extract(email_text)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    paths = [a for a in argv if not a.startswith("--")]
    if not paths:
        sys.exit("usage: python -m app.email_parser <email.txt> [--no-llm]")
    text = open(paths[0], encoding="utf-8").read()
    res = extract_changes(text, use_llm="--no-llm" not in argv)
    print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
