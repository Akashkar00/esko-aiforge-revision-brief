"""Impact engine: email change requests + artwork (+ content sheet) -> revision Brief.

Deterministic core (geometry from PyMuPDF, rules/citations from app/rules/impact_rules.yaml,
arithmetic in Python). With AI on, the model proposes the knock-on changes on its own and the rules
verify each one (verify_ai_impacts); rulebook defaults answer every question that is not essential. Works fully offline (use_llm=False or no
credentials). Every row/finding carries machine-checkable evidence; locations only ever come from
app.artwork.find_text_ex / element geometry. No sample value is hard-coded in any text: every
number, ingredient and panel name in a question, reason or finding is computed from the inputs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from functools import lru_cache
from pathlib import Path

import pymupdf
import yaml
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app import vision
from app.artwork import parse_artwork
from app.email_parser import extract_changes
from app.llm import call_structured, llm_status
from app.locate import (NOT_FOUND, element_location, locate, locate_element, locate_ex,
                        position_hint, role_label)
from app.models_artwork import ArtworkElement, ArtworkModel, BBox
from app.models_brief import Brief, BriefRow, Finding, KeepItem, Question
from app.models_change import ChangeRequest, EmailExtraction, SpecSheet
from app.spec import parse_spec

RULES_PATH = Path(__file__).parent / "rules" / "impact_rules.yaml"
ROOT = Path(__file__).resolve().parent.parent
MIN_AI_CONFIDENCE_CAP = 0.6


# ----------------------------------------------------------------------------- rules / helpers
@lru_cache(maxsize=1)
def load_rules() -> dict:
    return yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))


class _Safe(dict):
    def __missing__(self, key):  # leave unknown placeholders visible
        return "{" + key + "}"


def fmt(template: str, ctx: dict) -> str:
    return str(template).format_map(_Safe(ctx))


def num(x, nd: int = 2) -> str:
    """Compact number: no trailing zeros."""
    d = Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), ROUND_DOWN) if nd is not None else Decimal(str(x))
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def parse_grams(s: str | None) -> Decimal | None:
    if not s:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(kg|g|oz|lbs?)\b", s, re.I)
    if not m:
        return None
    v = Decimal(m.group(1).replace(",", "."))
    u = m.group(2).lower()
    if u == "kg":
        return v * 1000
    if u == "oz":
        return v * Decimal(load_rules()["constants"]["grams_per_oz"])
    if u.startswith("lb"):
        return v * Decimal("453.59237")
    return v


def title_case(s: str) -> str:
    return " ".join(w[:1].upper() + w[1:].lower() if w.islower() or w.isupper() else w
                    for w in s.split())


NO_CHANGE_FLAG = "Rules fallback recognised no change; manual review required"


def _clean_answer(a):
    """Answer text for display: drop the '[recommended]' marker carried by the option label."""
    return re.sub(r"\s*\[recommended\]", "", a, flags=re.I).strip() if isinstance(a, str) else a


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _simple(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (s or "").lower())).strip()


def net_declaration(grams: Decimal) -> dict:
    """US customary net-weight declaration computed from grams (2-decimal floor)."""
    gpo = Decimal(load_rules()["constants"]["grams_per_oz"])
    oz_exact = grams / gpo
    q = Decimal("0.01")
    oz = oz_exact.quantize(q, ROUND_DOWN)
    lb = int(oz_exact // 16)
    rem = (oz_exact - 16 * lb).quantize(q, ROUND_DOWN)
    g = num(grams, 2)
    if oz_exact >= 64:  # 4 lb or more: pounds + oz only (101.7(k))
        text = f"NET WT {lb} LB {num(rem)} OZ ({g}g)"
        clause = ("the pack is 4 lb or more, so it is declared in pounds with any remainder in ounces "
                  "(101.7(k)).")
        cite = "21 CFR 101.7(k)"
    elif oz_exact >= 16:
        text = f"NET WT {num(oz)} OZ ({lb} LB {num(rem)} OZ) {g}g"
        clause = ("the pack is 1 lb or more and under 4 lb, so ounces come first, followed by "
                  f"(lb + oz) in parentheses ({lb} lb {num(rem)} oz).")
        cite = "21 CFR 101.7(j)(1)"
    else:
        text = f"NET WT {num(oz)} OZ ({g}g)"
        clause = "the pack is under 1 lb, so the declaration is in ounces only."
        cite = "21 CFR 101.7(j)(1)"
    return {"text": text, "oz": num(oz), "oz_exact": num(oz_exact, 4), "lb": lb, "rem": num(rem),
            "grams": g, "lb_clause": clause, "citation": cite}


def servings_rounded(raw: float) -> tuple[str, float]:
    """21 CFR 101.9(b)(8)(i): <2 'about 1'; 2-5 nearest 0.5 ('about'); >5 nearest whole."""
    if raw < 2:
        return "about 1", 1.0
    if raw <= 5:
        v = round(raw * 2) / 2
        return f"about {num(v, 1)}", v
    v = float(int(raw + 0.5))
    return str(int(v)), v


def servings_label(raw: float) -> str:
    """Servings wording: rounding is indicated with 'about' (101.9(b)(8)(i)); exact values stay bare."""
    lab, v = servings_rounded(raw)
    if lab.startswith("about"):
        return lab
    return lab if abs(raw - v) < 1e-9 else f"about {lab}"


def min_height_for(area_sq_in: float) -> tuple[float, str]:
    for ub, inches, label in load_rules()["constants"]["min_type_height_bands"]:
        if area_sq_in <= ub:
            return float(inches), label
    return 0.5, "1/2 in"


def split_top(text: str) -> list[str]:
    """Split an ingredient statement at top-level commas / sentence periods."""
    out, depth, cur = [], 0, ""
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if depth == 0 and (ch == "," or (ch == "." and (i + 1 == len(text) or text[i + 1] == " "))):
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out


def ing_tokens(text: str) -> list[str]:
    t = re.sub(r"^\s*ingredients\s*:\s*", "", text, flags=re.I)
    return split_top(t)


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def ing_name(tok: str) -> str:
    name = re.sub(r"\(.*?\)", "", tok).lower()
    name = re.sub(r"[^a-z ]", " ", name)
    words = [w for w in name.split() if w not in ("organic", "dried")]
    return " ".join(_stem(w) for w in words)


def _paren(tok: str) -> str:
    m = re.search(r"\((.*?)\)", tok)
    return _norm(m.group(1)).lower() if m else ""


def _base_name(tok: str) -> str:
    """Printed name without any parenthetical ('Honey (1%)' -> 'Honey')."""
    return _norm(re.sub(r"\s*\([^)]*\)", "", tok))


def _plural_pat(word: str) -> str:
    """Regex for a word in singular or plural ('oats' also matches 'Oat Flakes', 'berry' 'Berries')."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        stem = w[:-3]
        return re.escape(stem) + r"(?:y|ies)"
    if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        stem = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        stem = w[:-1]
    else:
        stem = w
    if stem.endswith("y") and len(stem) > 3:
        return re.escape(stem[:-1]) + r"(?:y|ies)"
    return re.escape(stem) + r"(?:s|es)?"


def _no_pct(tok: str) -> str:
    return _norm(re.sub(r"\s*\(\s*\d+(?:\.\d+)?\s*%\s*\)", "", tok))


def has_word(text: str, words) -> list[str]:
    low = text.lower()
    return [w for w in words if re.search(r"(?<![a-z])" + re.escape(w), low)]


def _join(items: list[str], conj: str = "and") -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


_TBC_RE = re.compile(r"\bTBC\b|__")
_BAD_NAME_WORDS = {"change", "changed", "move", "moved", "pack", "switch", "replace", "replacing",
                   "remove", "drop", "add", "update", "increase", "decrease", "reduce", "make", "use",
                   "leave", "keep", "please", "send", "confirm", "check", "swap", "swapping"}


def plausible_ingredient_name(s: str) -> tuple[bool, str]:
    """An ingredient name is a short noun phrase: reject empties, sentences, verbs, quantities."""
    s = _norm(s)
    if not s:
        return False, "empty"
    bare = re.sub(r"\([^)]*\)", " ", s)
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", bare)
    if not words:
        return False, "no words"
    if len(words) > 4:
        return False, f"{len(words)} words (an ingredient name is at most about 4)"
    if re.search(r"\d\s*(?:g|kg|mg|oz|lbs?|ml|l|%)\b", bare, re.I):
        return False, "contains a quantity"
    bad = [w for w in words if w.lower() in _BAD_NAME_WORDS]
    if bad:
        return False, f"contains the verb '{bad[0]}'"
    return True, ""


def remove_token(full: str, tok: str) -> str:
    """Delete one ingredient token (and its separating comma) from a statement."""
    out = re.sub(re.escape(tok) + r",\s*", "", full, count=1)
    if out == full:
        out = re.sub(r",\s*" + re.escape(tok), "", full, count=1)
    if out == full:
        out = full.replace(tok, "", 1)
    return out


def insert_near(full: str, new: str, anchor: str, mode: str) -> str:
    if mode == "before":
        return full.replace(anchor, new + ", " + anchor, 1)
    return full.replace(anchor, anchor + ", " + new, 1)


def find_anchor(phrase: str, tokens: list[str]) -> str | None:
    pn = ing_name(phrase)
    if not pn:
        return None
    for t in tokens:
        if ing_name(t) == pn:
            return t
    for t in tokens:
        tn = ing_name(t)
        if tn and (pn in tn or tn in pn):
            return t
    return None


def parse_position(text: str, tokens: list[str]) -> tuple[str | None, str]:
    """Free-text position ('after sunflower seeds', 'at the end', 'first') -> (anchor token, mode)."""
    low = (text or "").lower()
    m = re.search(r"\b(after|before|behind|following|ahead of)\s+(?:the\s+)?([a-z][a-z \-]*?)"
                  r"(?=\s*(?:[,;.(]|$|\band\b|\bat\b|\bwith\b))", low)
    if m:
        anchor = find_anchor(m.group(2), tokens)
        if anchor:
            return anchor, "before" if m.group(1) in ("before", "ahead of") else "after"
    if tokens:
        if re.search(r"\b(at the end|last)\b", low):
            return tokens[-1], "after"
        if re.search(r"\b(first|at the start|at the beginning)\b", low):
            return tokens[0], "before"
    return None, ""


def match_option(options: list[str], answer: str | None) -> tuple[int | None, bool]:
    """(index of the matched option, answer-is-exactly-that-option)."""
    if not options or not answer:
        return None, False
    a = answer.strip().lower()
    for i, o in enumerate(options):
        if a == o.lower():
            return i, True
    for i, o in enumerate(options):
        if len(a) >= 6 and o.lower().startswith(a[:14]):
            return i, False
    return None, False


def new_tokens_index(old_tokens: list[str], new_tokens: list[str], removed: str | None) -> int | None:
    """Index in the new list of the token that followed the removed one (the gap position)."""
    if removed is None or removed not in old_tokens:
        return None
    i = old_tokens.index(removed)
    return min(i, len(new_tokens) - 1) if new_tokens else None


# ----------------------------------------------------------------------------- AI impact schema
class _Impact(BaseModel):
    title: str
    element_ids: list[str] = Field(default_factory=list)
    scope: str = "artwork"  # artwork | carton | documents
    what_to_do: str = ""
    why: str
    confidence: float = 0.5


class _ImpactsOut(BaseModel):
    impacts: list[_Impact] = Field(default_factory=list)


IMPACT_SYSTEM = (
    "You are a senior packaging-artwork and US food-labelling specialist. A brand manager sent a short change "
    "request for a US food carton. You get the carton's printed elements (id, role, panel, full text) and the "
    "changes the email asks for, each with the element ids it edits. Work out the KNOCK-ON changes the email "
    "does NOT mention but that follow from it: anything a designer or regulatory reviewer would otherwise miss.\n"
    "Method: go through EVERY printed element one by one and ask 'does any requested change make this text, "
    "number, claim or mark wrong, incomplete or misplaced?'. Claims, badges, dietary and certification "
    "statements often become false when a recipe changes; every number derived from weight or recipe "
    "(servings, nutrition values, percentages, unit conversions) moves with it; legal statements have placement "
    "and format rules. Also consider things not printed: the physical carton, and internal records such as the "
    "product specification / content sheet and item codes.\n"
    "For each impact give: title (name the affected thing first, e.g. 'Servings per container: ...'); "
    "element_ids (ids from the list; empty only when it is not printed on the carton); scope ('artwork', "
    "'carton' for the physical box or dieline, 'documents' for records); what_to_do (the concrete edit, exact "
    "copy only when certain); why (one plain sentence a brand manager understands); confidence 0-1.\n"
    "Split impacts: one per line, field, claim or mark that changes; never bundle several fields of one panel "
    "into a single impact. Do NOT list the requested edits themselves. Do not invent element ids."
)


# ----------------------------------------------------------------------------- analyzer
@dataclass
class IngOp:
    """One requested ingredient edit, resolved against the printed list(s)."""
    ch: ChangeRequest
    op: str                      # replace | add | remove
    sweet: bool
    new_name: str = ""           # title-cased name without % / organic prefix
    new_tok: str = ""            # token as it will print (organic prefix + name + pct)
    finds: list = field(default_factory=list)   # [(state, old_token|None, how)]
    status: str = "ok"           # ok | not_found | dup | merge | cancelled | implausible
    why: str = ""
    dup_existing: str = ""
    anchor: str | None = None
    mode: str = ""
    pos_unresolved: bool = False
    qids: list = field(default_factory=list)
    pos_q: str | None = None

    @property
    def old(self) -> str | None:
        return self.finds[0][1] if self.finds else None


@dataclass
class _Ctx:
    art: ArtworkModel
    pdf: str
    ext: EmailExtraction
    spec: SpecSheet | None
    answers: dict[str, str]
    rules: dict
    labels: dict[str, vision.LogoLabel]
    rows: list[BriefRow] = field(default_factory=list)
    questions: dict[str, Question] = field(default_factory=dict)
    q_rows: dict[str, list[str]] = field(default_factory=dict)  # qid -> row keys
    finding_elements: dict[str, str] = field(default_factory=dict)  # element id -> finding id
    vals: dict = field(default_factory=dict)  # computed values shared across builders
    extra_conflicts: list[Finding] = field(default_factory=list)
    consumed_unclear: set = field(default_factory=set)
    auto: dict = field(default_factory=dict)  # qid -> answer applied from a rulebook default


class _Analyzer:
    def __init__(self, ctx: _Ctx):
        self.c = ctx
        self.art = ctx.art
        self.rules = ctx.rules
        self.consts = ctx.rules["constants"]
        self.els = {e.id: e for e in ctx.art.elements}
        self._omap: dict[str, list[int]] = {}

    # -- answers / questions ----------------------------------------------------------------
    def ask(self, qid: str, key: str, tmpl: str | None = None, **ctx) -> str:
        if qid not in self.c.questions:
            spec = self.rules["questions"][tmpl or qid]
            full = {**self.c.vals, **ctx}
            opts, omap = [], []
            for i, o in enumerate(spec.get("options", [])):
                if isinstance(o, dict):
                    need = o.get("needs")
                    if need and not full.get(need):
                        continue
                    txt = o["text"]
                else:
                    txt = o
                opts.append(fmt(txt, full))
                omap.append(i)
            self._omap[qid] = omap
            self.c.questions[qid] = Question(
                id=qid, text=fmt(spec["text"], full), why=fmt(spec["why"], full), options=opts,
                allow_free_text=bool(spec.get("allow_free_text", True)),
                answer=self.c.answers.get(qid))
        self.c.q_rows.setdefault(qid, [])
        if key and key not in self.c.q_rows[qid]:
            self.c.q_rows[qid].append(key)
        return qid

    def ans(self, qid: str) -> tuple[str | None, int | None]:
        """(answer, ORIGINAL option index in the rulebook | None)."""
        a, idx, _ = self.ans_ex(qid)
        return a, idx

    def ans_ex(self, qid: str) -> tuple[str | None, int | None, bool]:
        """(answer, original option index, answer-is-exactly-an-option)."""
        a = self.c.answers.get(qid)
        q = self.c.questions.get(qid)
        if not a or q is None:
            return _clean_answer(a), None, False
        i, exact = match_option(q.options, a)
        if i is None:
            return _clean_answer(a), None, False
        return _clean_answer(a), self._omap[qid][i], exact

    def default_answer(self, qid: str) -> tuple[str, str] | None:
        """(option text, plain why) of the rulebook default for an asked question, or None (= essential).

        The default names an ORIGINAL option index; it applies only if that option was rendered (its
        `needs` var is set) and its `when` var, if any, is truthy in the computed values."""
        q = self.c.questions.get(qid)
        if q is None:
            return None
        spec = self.rules["questions"].get(qid) or self.rules["questions"].get(re.sub(r"_\d+$", "", qid)) or {}
        cands = spec.get("default") or []
        if isinstance(cands, dict):
            cands = [cands]
        omap = self._omap.get(qid) or []
        for d in cands:
            if d.get("when") and not self.c.vals.get(d["when"]):
                continue
            if d.get("option") not in omap:
                continue
            return q.options[omap.index(d["option"])], fmt(d.get("why", ""), self.c.vals)
        return None

    def free_text(self, qid: str) -> str:
        """The part of an answer that is the user's own words (empty when an option was picked as is)."""
        a, _, exact = self.ans_ex(qid)
        return "" if (not a or exact) else a

    # -- row factory ------------------------------------------------------------------------
    def add_row(self, key: str, element: str, current: str, new: str, location: str, rects,
                reason: str, source: str, source_type: str, category: str, confidence: float,
                qids: list[str], evidence: list[str], element_ids: list[str],
                status: str | None = None, primary_q: str | None = None,
                ch: ChangeRequest | None = None, compliance_risk: str | None = None) -> BriefRow:
        evidence = list(evidence)
        qids = [self.ask(q, key) for q in qids]
        if status is None:
            unanswered = [q for q in qids if not self.c.answers.get(q)]
            status = "needs_input" if unanswered else "proposed"
        if status == "proposed" and _TBC_RE.search(new):
            status = "needs_input"  # an answer cannot clear a placeholder that is still in the value
        if ch is not None and not ch.value_grounded:
            evidence.append("value_grounded = False: the new/current value does not appear in the email "
                            "text (parser guess); confirm with the requester before accepting")
            confidence = min(confidence, 0.3)
            if status == "proposed":
                status = "needs_input"
        citation = source if source_type == "rule" else ""
        if primary_q and self.c.answers.get(primary_q) and category == "derived":
            evidence.append(f"Rule citation retained: {source}")
            source = f"User answer: {_clean_answer(self.c.answers[primary_q])}"
            source_type = "user"
        row = BriefRow(id=key, key=key, element=element, current_value=current, new_value=new,
                       location=location, rects=[tuple(r) for r in rects], reason=reason,
                       source=source, source_type=source_type, category=category, status=status,
                       confidence=round(float(confidence), 2), question_ids=qids,
                       evidence=evidence, element_ids=element_ids, compliance_risk=compliance_risk,
                       citation=citation)
        self.c.rows.append(row)
        return row

    def rule_fx(self, trigger: str, eid: str) -> dict:
        return self.rules["triggers"][trigger]["effects"][eid]

    @staticmethod
    def ev_find(query: str, rects, location: str) -> str:
        q = query if len(query) <= 60 else query[:57] + "…"
        panel = location.split(" — ")[0] if rects else ""
        return f"find_text('{q}') → {len(rects)} rect{'s' if len(rects) != 1 else ''}" + \
               (f" on {panel}" if rects else "")

    def el_rects(self, el: ArtworkElement, text: str | None = None) -> tuple[list[BBox], str]:
        """Rects of `text` INSIDE this element (all instances elsewhere are ignored); else the element box."""
        r = locate_ex(self.art, text or el.text)
        rects = [tuple(h["bbox"]) for h in r["hits"] if h["element_id"] == el.id]
        if not rects:
            return locate_element(el)
        return rects, element_location(el, rects)

    # -- fact extraction from the artwork ---------------------------------------------------
    def role_els(self, role: str) -> list[ArtworkElement]:
        return [e for e in self.art.elements if e.role == role and e.visible]

    def nf_el(self) -> ArtworkElement | None:
        els = self.role_els("nutrition_facts")
        return els[0] if els else None

    def parse_nf(self, text: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        labels = ["Calories", "Total Fat", "Saturated Fat", "Trans Fat", "Cholesterol", "Sodium",
                  "Total Carbohydrate", "Dietary Fiber", "Total Sugars", "Protein", "Vitamin D",
                  "Calcium", "Iron", "Potassium"]
        for lab in labels:
            m = re.search(re.escape(lab) + r"\s+(\d+(?:\.\d+)?)\s*(kcal|mcg|mg|g)?(?:\s+(\d+(?:\.\d+)?)\s*%)?",
                          text)
            if m:
                out[lab] = {"amt": float(m.group(1)), "unit": m.group(2) or "",
                            "dv": float(m.group(3)) if m.group(3) else None, "text": m.group(0)}
        m = re.search(r"Incl\.?\s*(\d+(?:\.\d+)?)\s*(g)\s*Added Sugars\s*(\d+(?:\.\d+)?)\s*%", text)
        if m:
            out["Incl. Added Sugars"] = {"amt": float(m.group(1)), "unit": "g", "dv": float(m.group(3)),
                                         "text": m.group(0)}
        return out

    def pdp_min_height(self, pdp) -> tuple[float, str, float, float]:
        w, h = (pdp.bbox[2] - pdp.bbox[0]) / 72, (pdp.bbox[3] - pdp.bbox[1]) / 72
        area = w * h
        min_in, label = min_height_for(area)
        return min_in, label, area, min_in * 72

    def type_assess(self, e: ArtworkElement, min_pt: float) -> tuple[str, str]:
        """101.7(h)(2)/(i): the minimum applies to the lowercase 'o' height. Font size is only an upper
        bound on that height, so it can show a statement is too small but never that it is compliant."""
        s = e.size
        if not s:
            return "unverified", "font size unknown; measure the lowercase 'o' on the proof"
        mx = float(self.consts["x_height_max_ratio"])
        if s < min_pt:
            return "too_small", (f"font size {s:g} pt is below the {num(min_pt, 1)} pt minimum and the 'o' is always "
                                 f"shorter than the font size, so it is too small")
        if s * mx < min_pt:
            return "likely_small", (f"font size {s:g} pt gives an 'o' height of at most about {num(s * mx, 1)} pt "
                                    f"(< {num(min_pt, 1)} pt), so it is likely too small")
        return "unverified", (f"font size {s:g} pt does not prove the 'o' height reaches {num(min_pt, 1)} pt; "
                              f"verify on the proof")

    # -- explicit rows ----------------------------------------------------------------------
    @staticmethod
    def kind_of(ch: ChangeRequest) -> str:
        e = ch.element.lower()
        if "ingredient" in e:
            return "ingredient"
        if re.search(r"barcode|gtin|upc", e):
            return "barcode"
        if re.search(r"marketing|copy|tagline", e):
            return "marketing"
        if re.search(r"net|quantity|weight|pack size", e):
            return "net"
        return "other"

    def hint_in_ingredients(self, ch: ChangeRequest) -> bool:
        """True if the change's current-value hint is located inside an ingredients element."""
        if ch.action not in ("replace", "add", "remove"):
            return False
        hint = (ch.current_value_hint or "").strip()
        if not hint:
            return False
        r = locate_ex(self.art, hint)
        if r["el"] is not None and r["el"].role == "ingredients":
            return True
        hn = ing_name(hint)
        return bool(hn) and any(ing_name(t) == hn for e in self.role_els("ingredients")
                                for t in ing_tokens(e.text))

    def init_ing_states(self) -> None:
        v = self.c.vals
        states = [{"el": e, "tokens": ing_tokens(e.text), "full": e.text, "new_tokens": ing_tokens(e.text)}
                  for e in self.role_els("ingredients")]
        first = states[0] if states else None
        v["ing_states"] = states
        v["ing_el"] = first["el"] if first else None
        v["ing_tokens"] = list(first["tokens"]) if first else []
        v["ing_new_text"] = first["full"] if first else ""
        v["ing_ops"], v["sweet_ops"], v["sweet_changes"] = [], [], []
        v["replaced_sugar_tokens"], v["removed_sugar_tokens"], v["sweet_pairs"] = [], [], []
        organic = self.organic_claims()
        v["organic_claims"] = _join(organic) or "none found"
        v["organic_present"] = bool(organic)

    def build_explicit(self) -> None:
        v = self.c.vals
        self.init_ing_states()
        v["ingredient_changes"] = []
        ext = self.c.ext
        # the email keeps the barcode as is?  (remembered: a net-content change still needs a new GTIN)
        v["barcode_kept"] = any(re.search(r"kept unchanged.*\b(barcode|gtin|upc)\b", p, re.I)
                                for p in ext.unclear_points)
        has_barcode_change = any(self.kind_of(c) == "barcode" for c in ext.changes)
        for ch in ext.changes:
            kind = self.kind_of(ch)
            if kind == "other" and self.hint_in_ingredients(ch):
                kind = "ingredient"
            if kind == "net":
                self.row_net(ch)
            elif kind == "ingredient":
                v["ingredient_changes"].append(ch)
            elif kind == "marketing":
                self.row_marketing(ch)
            elif kind == "barcode":
                self.row_barcode(ch)
            else:
                self.row_other(ch)
        v["has_barcode_change"] = has_barcode_change
        if v["ingredient_changes"]:
            self.rows_ingredients(v["ingredient_changes"])
        # keep explicit rows in email order
        order = {c.id: i for i, c in enumerate(ext.changes)}
        self.c.rows.sort(key=lambda r: order.get(r.key.split(".")[0], 10_000))

    def build_unclear(self) -> None:
        """Every unclear point from the parser becomes a free-text question (nothing disappears)."""
        n = 0
        for p in self.c.ext.unclear_points:
            if p in self.c.consumed_unclear or p == NO_CHANGE_FLAG:
                continue  # the generic "nothing recognised" note is a warning flag (meta), not a question
            n += 1
            self.ask(f"Q_UNCLEAR_{n}", "", tmpl="Q_UNCLEAR", unclear_point=f"\"{_norm(p)}\"")

    def src_conf(self, ch: ChangeRequest, located: bool) -> tuple[float, list[str]]:
        ev = [f"email quote {'verified' if ch.quote_verified else 'NOT verified'} verbatim in email"]
        conf = ch.confidence if ch.quote_verified else min(ch.confidence, 0.5)
        if not located:
            conf = min(conf, 0.5)
        return conf, ev

    # -- net quantity -----------------------------------------------------------------------
    def prepare_net(self, ch: ChangeRequest, els: list[ArtworkElement]) -> None:
        v = self.c.vals
        new_g = parse_grams(ch.new_value)
        hint_g = parse_grams(ch.current_value_hint)
        old_g = None
        for e in els:
            g = parse_grams(e.text)
            if g is not None and (hint_g is None or abs(g - hint_g) < 1):
                old_g = g
                break
        if old_g is None:
            old_g = hint_g or next((parse_grams(e.text) for e in els if parse_grams(e.text)), None)
        v.update(new_g=new_g, old_g=old_g, net_change=ch, net_els=els, net_el=els[0] if els else None,
                 old_grams=num(old_g) if old_g else "?", racc=self.consts["racc_rte_cereal_g"],
                 racc_density=self.consts["racc_density_g_per_cup"])
        if new_g is not None:
            d = net_declaration(new_g)
            v.update(declaration=d["text"], grams=d["grams"], new_grams=num(new_g), oz=d["oz"],
                     oz_exact=d["oz_exact"], lb_clause=d["lb_clause"], net_citation=d["citation"],
                     net_decl=d)
            v["change_phrase"] = (f"Pack size changes from {num(old_g)} g to {num(new_g)} g" if old_g
                                  else f"Pack size changes to {num(new_g)} g")
            v["net_change_arrow"] = f"{num(old_g)} g -> {num(new_g)} g" if old_g else f"to {num(new_g)} g"
        if new_g is not None and old_g:
            ratio = new_g / old_g
            v.update(ratio=num(ratio, 2), pct_increase=num(abs(ratio - 1) * 100, 0), grew=ratio > 1)

    def row_net(self, ch: ChangeRequest) -> None:
        """ONE merged explicit row per printed net-quantity instance: new value = the full US declaration."""
        v = self.c.vals
        els = self.role_els("net_quantity")
        self.prepare_net(ch, els)
        new_g = v["new_g"]
        fx = self.rule_fx("net_quantity_change", "E1")
        conf, e2 = self.src_conf(ch, bool(els))
        pdps = {p.name: p for p in self.art.panels if p.is_pdp}
        hint_g = parse_grams(ch.current_value_hint)
        if new_g is not None:
            new_txt = v["declaration"]
            reason = fmt(fx["reason"], v)
            cite = fmt(fx["citation"], v)
            arith = [f"{v['grams']}/{self.consts['grams_per_oz']} = {v['oz_exact']} oz → floor to 2 dp = {v['oz']} oz",
                     f"{v['net_decl']['lb']} lb + {v['net_decl']['rem']} oz; declaration = {new_txt}",
                     f"{cite}; {fx['extra_citation']}"]
        else:
            new_txt = (ch.new_value or "TBC").replace(" g", "g")
            reason = "Pack size changes; the new quantity could not be converted to a US declaration."
            arith = ["new quantity unparsed → no oz declaration computed"]
        if not els:
            self.add_row(ch.id, "Net quantity", "—", new_txt, NOT_FOUND, [], reason, ch.source_quote,
                         "email", "explicit", min(conf, 0.5), [],
                         ["no net_quantity element found on artwork"] + arith + e2, [], ch=ch)
            return
        for i, el in enumerate(els):
            rects, loc = self.el_rects(el)
            evid = [self.ev_find(el.text, rects, loc)] + arith + e2
            g_el = parse_grams(el.text)
            if hint_g is not None and g_el is not None and abs(g_el - hint_g) >= 1:
                evid.append(f"email says the current quantity is {num(hint_g)} g but this instance prints "
                            f"'{el.text}'")
            if el.panel in pdps:
                min_in, label, area, min_pt = self.pdp_min_height(pdps[el.panel])
                zone_top = pdps[el.panel].bbox[3] - self.consts["pdp_net_qty_zone_fraction"] * (
                    pdps[el.panel].bbox[3] - pdps[el.panel].bbox[1])
                cy = (el.bbox[1] + el.bbox[3]) / 2
                evid.append(f"instance is on the PDP, {'inside' if cy >= zone_top else 'OUTSIDE'} the bottom 30 % zone")
                evid.append(self.type_assess(el, min_pt)[1] + " (101.7(h)(2),(i))")
            key = ch.id if i == 0 else f"{ch.id}.{i + 1}"
            self.add_row(key, "Net quantity", el.text, new_txt, loc, rects, reason, ch.source_quote,
                         "email", "explicit", conf, [], evid, [el.id], ch=ch)

    # -- marketing / barcode / other --------------------------------------------------------
    def row_marketing(self, ch: ChangeRequest) -> None:
        hint = ch.current_value_hint or ""
        r = locate_ex(self.art, hint)
        rects, loc, el = r["rects"], r["loc"], r["el"]
        cur = "—"
        eids: list[str] = []
        evid = [self.ev_find(hint, rects, loc)]
        reason = "Marketing replaces the copy."
        if el is not None:
            cur = _norm(r["span"]) or _norm(hint)  # the located span, never the whole element text
            eids = [el.id]
            fit = self.fit_check(el, ch.new_value or "")
            if fit:
                evid.append(fit[0])
                if fit[1]:
                    reason += " " + fit[1]
        conf, e2 = self.src_conf(ch, el is not None)
        self.add_row(ch.id, "Marketing copy", cur, ch.new_value or "TBC", loc, rects, reason,
                     ch.source_quote, "email", "explicit", conf, [], evid + e2, eids, ch=ch)

    def fit_check(self, el: ArtworkElement, new_text: str) -> tuple[str, str] | None:
        if not el.lines or not new_text or not el.size:
            return None
        size = el.size
        try:
            est = [pymupdf.get_text_length(l.text, fontname="helv", fontsize=size) for l in el.lines]
            act = [l.bbox[2] - l.bbox[0] for l in el.lines]
            k = sum(act) / max(sum(est), 1e-6)
            max_w = max(act)
            lines, cur = 1, ""
            for w in new_text.split():
                t = (cur + " " + w).strip()
                if pymupdf.get_text_length(t, fontname="helv", fontsize=size) * k <= max_w or not cur:
                    cur = t
                else:
                    lines, cur = lines + 1, w
        except Exception:
            return None
        s = (f"fit check: new copy wraps to ~{lines} lines at {max_w:.0f} pt width vs "
             f"{len(el.lines)} lines today ({size:g} pt, Helvetica metrics calibrated to the printed text)")
        warn = ""
        if lines > len(el.lines):
            warn = (f"Fit warning: the new copy needs about {lines} lines in the current text box "
                    f"({len(el.lines)} today); designer must resize or re-flow.")
        return s, warn

    def barcode_els(self) -> list[ArtworkElement]:
        return [e for e in self.art.elements if (e.kind == "barcode" or e.role == "barcode") and e.visible]

    def barcode_rows(self, ch: ChangeRequest | None) -> None:
        """Explicit (email asked to leave it empty) or derived (net content changed, so a new GTIN)."""
        v = self.c.vals
        fx = self.rule_fx("net_quantity_change", "barcode")
        els = self.barcode_els()
        if not els and ch is None:
            return
        kept = bool(v.get("barcode_kept"))
        if ch is not None:
            lead = "The barcode is left empty until GS1 issues the new GTIN."
            tail = ("The email leaves the barcode empty until GS1 issues it: keep the symbol's size and quiet "
                    "zone as an empty placeholder and HOLD this carton for press.")
        elif kept:
            lead = ("The email says to keep the barcode as is, but a change in declared net content requires "
                    "a new GTIN.")
            tail = ("The email says to keep the barcode as is; that cannot be followed silently. Keep the "
                    "symbol's size and quiet zone as an empty placeholder and HOLD this carton for press "
                    "until GS1 issues the new GTIN.")
        else:
            lead = "The declared net content changes, so a new GTIN is required."
            tail = ("The email does not mention the barcode. Keep the symbol's size and quiet zone as an "
                    "empty placeholder and HOLD this carton for press until GS1 issues the new GTIN.")
        v["barcode_q_lead"], v["barcode_reason_tail"] = lead, tail
        key0 = ch.id if ch is not None else "D1c"
        qid = self.ask("Q_BARCODE", key0)
        a, idx = self.ans(qid)
        reason = fmt(fx["reason"], v)
        new_hold = ("[EMPTY PLACEHOLDER — keep symbol size and quiet zone] — HOLD: new GTIN pending from GS1")
        for i, el in enumerate(els or [None]):
            rects, loc, eids, cur, evid = [], NOT_FOUND, [], "—", []
            if el is not None:
                rects, loc = locate_element(el)
                eids, cur = [el.id], el.text
                evid.append(f"barcode element {el.id} bbox on {el.panel}")
            if self.c.spec and self.c.spec.fields.get("UPC / Barcode"):
                evid.append(f"content sheet UPC / Barcode = {self.c.spec.fields['UPC / Barcode']}")
            evid.append("GS1 rule 'Declared Net Content': net content change → new GTIN")
            status, new = "hold", new_hold
            if a:
                digits = re.sub(r"\D", "", a)
                if idx == 1 or len(digits) >= 11:
                    new = f"UPC-A {digits}" if len(digits) >= 11 else "UPC-A — GTIN digits to be supplied"
                    status = "proposed" if len(digits) >= 11 else "hold"
            key = key0 if i == 0 else f"{key0}.{i + 1}"
            if ch is not None:
                conf, e2 = self.src_conf(ch, el is not None)
                self.add_row(key, "Barcode", cur, new, loc, rects, reason, ch.source_quote, "email",
                             "explicit", conf, [qid], evid + e2, eids, status=status, ch=ch)
            else:
                evid.append("derived: the email does not provide a new barcode"
                            + (" and says to keep the existing one" if kept else ""))
                self.add_row(key, "Barcode / GTIN", cur, new, loc, rects, reason, fx["citation"], "rule",
                             "derived", fx["confidence"], [qid], evid, eids, status=status)
        if kept:
            self.c.consumed_unclear.update(p for p in self.c.ext.unclear_points
                                           if re.search(r"kept unchanged.*\b(barcode|gtin|upc)\b", p, re.I))

    def row_barcode(self, ch: ChangeRequest) -> None:
        self.barcode_rows(ch)

    def row_other(self, ch: ChangeRequest) -> None:
        hint = ch.current_value_hint or ""
        r = locate_ex(self.art, hint) if hint else locate_ex(self.art, "")
        rects, loc, el = r["rects"], r["loc"], r["el"]
        conf, e2 = self.src_conf(ch, el is not None)
        new = ch.new_value or {"remove": "(remove)", "hold": "HOLD", "add": "TBC"}.get(ch.action, "TBC")
        self.add_row(ch.id, ch.element, _norm(r["span"]) if el else "—", new, loc, rects,
                     ch.notes or "Requested in the email.", ch.source_quote, "email", "explicit",
                     conf, [], [self.ev_find(hint, rects, loc)] + e2, [el.id] if el else [], ch=ch)

    # -- ingredients ------------------------------------------------------------------------
    def organic_claims(self) -> list[str]:
        """Organic claims present on the artwork (text, labelled logos, 'Organic …' ingredients)."""
        out: list[str] = []
        for e in self.art.elements:
            if e.visible and e.kind == "text" and e.role != "ingredients" and \
                    re.search(r"certified organic|usda organic", e.text, re.I):
                m = re.search(r"[^.]*(?:certified organic|usda organic)[^.]*", e.text, re.I)
                snip = _norm(m.group(0)) if m else _norm(e.text)
                out.append("'" + (snip if len(snip) <= 70 else snip[:69].rstrip() + "…") + "'")
        for e in self.art.elements:
            if e.kind == "logo" and e.id in self.c.labels and re.search("organic", self.c.labels[e.id].label, re.I):
                out.append(f"the {self.c.labels[e.id].label}")
        for e in self.role_els("ingredients"):
            org = [t for t in ing_tokens(e.text) if re.search(r"\borganic\b", t, re.I)]
            if org:
                out.append("'" + _no_pct(org[0]) + "' in the ingredient list")
        return out

    def is_sweetener(self, ch: ChangeRequest) -> bool:
        sw = self.consts["sugar_words"]
        txt = f"{ch.new_value or ''} {ch.current_value_hint or ''}"
        return bool(has_word(txt, sw)) or "sweetener" in ch.element.lower()

    def find_old(self, ch: ChangeRequest, state: dict) -> tuple[str | None, str]:
        """Printed token the change refers to: exact name, then the LOCATED span, then keywords."""
        tokens = state["tokens"]
        hint = (ch.current_value_hint or "").strip()
        sweet = self.is_sweetener(ch)
        if hint:
            hn = ing_name(hint)
            if hn:
                for t in tokens:
                    if ing_name(t) == hn:
                        return t, f"name match for '{hint}'"
            r = locate_ex(self.art, hint)
            if r["el"] is not None and r["el"].id == state["el"].id and r["span"]:
                sn = _simple(r["span"])
                for t in tokens:
                    tn = _simple(t)
                    if tn and len(sn) >= 4 and (tn in sn or sn in tn):
                        return t, f"located span '{_norm(r['span'])}'"
        stop = {"current", "blend", "the", "a", "an", "of", "and", "in", "with", "now", "is", "are"}
        thing = ch.element.split(":", 1)[-1].strip().lower()
        hint_kw = [w for w in re.findall(r"[a-z]+", hint.lower()) if w not in stop]
        thing_kw = list(self.consts["sugar_words"]) if sweet else [w for w in re.findall(r"[a-z]+", thing)
                                                                    if w not in stop]
        for kw in hint_kw + thing_kw:
            pat = r"(?<![a-z])" + _plural_pat(kw) + r"(?![a-z])"
            for t in tokens:
                if re.search(pat, ing_name(t) + " " + t.lower().split("(")[0]):
                    return t, f"keyword '{kw}'"
        return None, ""

    def sugar_tokens(self, tokens: list[str]) -> list[str]:
        sw = self.consts["sugar_words"]
        return [t for t in tokens if has_word(t, sw)]

    def rows_ingredients(self, changes: list[ChangeRequest]) -> None:
        v = self.c.vals
        states = v["ing_states"]
        first = states[0] if states else None

        # 1. classify, check plausibility, resolve what each change points at ---------------------
        ops: list[IngOp] = []
        for ch in changes:
            op = IngOp(ch=ch, op=ch.action if ch.action in ("replace", "add", "remove") else "replace",
                       sweet=self.is_sweetener(ch))
            new_raw = _norm(ch.new_value or "")
            if op.op != "remove":
                ok, why = plausible_ingredient_name(new_raw)
                if not ok:
                    op.status, op.why = "implausible", why
                    self.ask(f"Q_ING_UNCLEAR_{ch.id}", "", tmpl="Q_ING_UNCLEAR",
                             quote=_norm(ch.source_quote), bad_value=new_raw or "(empty)")
                    ops.append(op)
                    continue
                op.new_name = title_case(new_raw)
            if op.op == "add":
                op.finds = [(first, None, "")] if first else []
            else:
                for st in states:
                    old, how = self.find_old(ch, st)
                    if old:
                        op.finds.append((st, old, how))
                if not op.finds:
                    op.status = "not_found"
            ops.append(op)
        live = [o for o in ops if o.status != "implausible"]
        v["ing_ops"] = ops

        # 2. shared vals used by question texts --------------------------------------------------
        new_ops = [o for o in live if o.op != "remove"]
        names = [o.new_name for o in new_ops]
        v["new_names"] = _join(names)
        v["organic_names"] = _join([f"'{n if n.lower().startswith('organic') else 'Organic ' + n}'"
                                    for n in names])
        # organic default: a new ingredient inherits the printed organic status of the one it replaces
        repl_olds = [o.old for o in new_ops if o.op == "replace" and o.old]
        all_replace = bool(new_ops) and len(repl_olds) == len(new_ops)
        org_flags = [bool(re.search(r"\borganic\b", t, re.I)) for t in repl_olds]
        v["inherit_names"] = _join([_base_name(t) for t in repl_olds])
        v["organic_inherit_plain"] = all_replace and not any(org_flags)
        # never assume certification: "Organic" is defaulted only when the email itself says so
        stated_org = [bool(re.search(r"\borganic\b", f"{o.new_name} {o.ch.new_value or ''}", re.I))
                      for o in new_ops]
        v["organic_inherit_organic"] = all_replace and all(org_flags) and all(stated_org)
        sw_new = [o for o in new_ops if o.sweet]
        v["new_sweet"] = _join([o.new_name for o in sw_new])
        v["new_sweet_token"] = _join([f"{o.new_name} (TBC%)" for o in sw_new])
        olds = [_no_pct(o.old) for o in sw_new if o.old]
        v["old_sweet"] = _join(olds)
        v["position_clause"] = (f"should it keep {v['old_sweet']}'s position in the ingredient list or be "
                                f"re-ordered by weight?" if olds else
                                "where in the ingredient list should it go (by weight)?")

        # 3. organic + position + duplicate questions --------------------------------------------
        org_idx = None
        if new_ops and v["organic_present"]:
            self.ask("Q_ORGANIC", "")
            _, org_idx = self.ans("Q_ORGANIC")
        v["organic_idx"] = org_idx
        if sw_new:
            self.ask("Q_DATE_SYRUP", "")
        dq_a, dq_idx = self.ans("Q_DATE_SYRUP") if sw_new else (None, None)
        dq_free = self.free_text("Q_DATE_SYRUP") if sw_new else ""
        removed_tokens = {o.old for o in live if o.op == "remove" and o.old}
        for op in new_ops:
            for st, old, how in op.finds or [(None, None, "")]:
                tokens = st["tokens"] if st else []
                dup = next((t for t in tokens if ing_name(t) == ing_name(op.new_name) and t != old
                            and t not in removed_tokens), None)
                if dup:
                    op.dup_existing = dup
                    qid = f"Q_ING_DUP_{op.ch.id}"
                    action = (f"Replacing '{_base_name(old)}' with '{op.new_name}'" if old
                              else f"Adding '{op.new_name}'")
                    self.ask(qid, "", tmpl="Q_ING_DUP", dup_existing=_base_name(dup),
                             dup_old=_base_name(old) if old else "", dup_action=action)
                    op.qids.append(qid)
                    _, di = self.ans(qid)
                    op.status = "merge" if (di == 0 and old) else ("cancelled" if di == 1 else "dup")
                    break
            if op.status in ("ok",) and op.op == "add" and not op.sweet:
                op.pos_q = f"Q_ING_POS_{op.ch.id}"
                self.ask(op.pos_q, "", tmpl="Q_ING_POS", pos_new=op.new_name)
            elif op.sweet and sw_new:
                op.pos_q = "Q_DATE_SYRUP"

        # 4. build the printed token for each live new ingredient --------------------------------
        org_prefix = "Organic " if org_idx == 0 and self.c.answers.get("Q_ORGANIC") else ""
        for op in new_ops:
            if op.status not in ("ok",):
                continue
            name = op.new_name
            if org_prefix and not name.lower().startswith("organic"):
                name = org_prefix + name
            own_pct = re.search(r"\(\s*\d+(?:\.\d+)?\s*%\s*\)", (op.ch.new_value or ""))
            pct = ""
            old = op.old
            if not own_pct and ((old and re.search(r"\(\s*[\d.]+\s*%\s*\)", old)) or op.sweet):
                free = dq_free if op.sweet else self.free_text(op.pos_q) if op.pos_q else ""
                m = re.search(r"(\d+(?:\.\d+)?)\s*%", free or "")
                pct = f" ({m.group(1)}%)" if m else " (TBC%)"
            op.new_tok = f"{name}{pct}".strip()
            # position
            free_pos = dq_free if op.sweet else (self.free_text(op.pos_q) if op.pos_q else "")
            want_move = op.sweet and dq_idx == 1
            tokens0 = first["tokens"] if first else []
            anchor, mode = parse_position(free_pos, tokens0) if free_pos else (None, "")
            if anchor and anchor != old:
                op.anchor, op.mode = anchor, mode
            elif op.op == "add" or want_move:
                op.pos_unresolved = True
        for op in live:
            if op.status == "merge":
                op.new_tok = ""

        # 5. apply every op to every printed list ------------------------------------------------
        for op in live:
            if op.status not in ("ok", "merge"):
                continue
            for st, old, how in op.finds:
                full = st["full"]
                if op.op == "remove" or op.status == "merge":
                    if old:
                        full = remove_token(full, old)
                elif op.op == "replace" and old:
                    if op.anchor:
                        full = insert_near(remove_token(full, old), op.new_tok, op.anchor, op.mode)
                    else:
                        full = full.replace(old, op.new_tok, 1)
                elif op.op == "add":
                    if op.anchor:
                        full = insert_near(full, op.new_tok, op.anchor, op.mode)
                    elif st["tokens"]:
                        full = insert_near(full, op.new_tok, st["tokens"][-1], "after")
                st["full"] = full
        for st in states:
            st["new_tokens"] = ing_tokens(st["full"])
        v["ing_new_text"] = first["full"] if first else ""

        # 6. vals other builders rely on ---------------------------------------------------------
        eff = [o for o in ops if o.status not in ("implausible", "cancelled")]
        v["sweet_ops"] = [o for o in eff if o.sweet]
        v["sweet_changes"] = [o.ch for o in v["sweet_ops"]]
        v["replaced_sugar_tokens"] = [o.old for o in v["sweet_ops"] if o.old and o.op == "replace"
                                      and o.status == "ok"]
        v["removed_sugar_tokens"] = [o.old for o in v["sweet_ops"] if o.old and
                                     (o.op == "remove" or o.status == "merge")]
        v["sweet_pairs"] = [(o.old, o.new_tok) for o in v["sweet_ops"] if o.op == "replace" and o.old
                            and o.new_tok]
        sp = next((o for o in v["sweet_ops"] if o.old and first and o.old in first["tokens"]), None)
        v["sweetener_pos"] = first["tokens"].index(sp.old) + 1 if sp and first else None
        v["new_ingredients"] = " / ".join(o.new_tok for o in eff if o.new_tok)
        self.emit_ingredient_rows(ops, org_idx)

    def emit_ingredient_rows(self, ops: list[IngOp], org_idx) -> None:
        v = self.c.vals
        for op in ops:
            ch = op.ch
            if op.status == "implausible":
                continue
            label = ("sweetener" if op.sweet else
                     "oil" if re.search(r"\boil\b", f"{ch.element} {ch.new_value} {op.old or ''}", re.I)
                     else (_base_name(op.old) if op.old else op.new_name or ch.element.split(":")[-1].strip()))
            element = f"Ingredient — {label}"
            qids = list(op.qids)
            if op.op != "remove" and op.status != "cancelled":
                if v.get("organic_present"):
                    qids.append("Q_ORGANIC")
                if op.pos_q:
                    qids.append(op.pos_q)
            if not op.finds:
                # nothing printed to point at: say so, never invent a value
                evid = [f"no ingredient matching '{ch.current_value_hint or op.new_name}' in the ingredient list"
                        if v.get("ing_states") else "no ingredients element found on the artwork"]
                conf, e2 = self.src_conf(ch, False)
                new = "TBC — the ingredient to change is not on the printed list" if op.op != "add" else op.new_name
                self.add_row(ch.id, element, "—", new, NOT_FOUND, [],
                             f"The email asks to {op.op} '{ch.current_value_hint or op.new_name}', but no matching "
                             f"ingredient is printed; confirm what is meant.", ch.source_quote, "email",
                             "explicit", conf, [q for q in qids if q not in ("Q_ORGANIC",)], evid + e2, [],
                             status="needs_input", ch=ch)
                continue
            for i, (st, old, how) in enumerate(op.finds):
                el = st["el"]
                tokens, new_tokens = st["tokens"], st["new_tokens"]
                evid: list[str] = []
                rects, loc = ([], NOT_FOUND)
                if old:
                    rects, loc = self.el_rects(el, old)
                    evid.append(self.ev_find(old, rects, loc))
                    evid.append(f"matched by {how}")
                    pos = tokens.index(old) + 1
                    evid.append(f"'{old}' is ingredient {pos} of {len(tokens)} in the printed list")
                else:
                    rects, loc = locate_element(el)
                    evid.append(f"new ingredient; ingredient list element {el.id} on {el.panel}")
                evid.append(f"full new ingredient statement (all ingredient edits applied): {st['full']}")
                conf, e2 = self.src_conf(ch, old is not None or op.op == "add")
                if how.startswith("keyword"):
                    conf = min(conf, 0.65)
                    evid.append("old ingredient resolved by keyword only (not named exactly in the email)")
                status = None
                compl = None
                # --- value / reason by outcome
                if op.status == "dup":
                    new = (f"TBC — the list already contains '{_base_name(op.dup_existing)}'; "
                           f"decide how to merge (Q_ING_DUP)")
                    reason = (f"The request would introduce '{op.new_name}', which the ingredient list already "
                              f"contains ('{op.dup_existing}'). The list is left unchanged until you decide.")
                    status = "needs_input"
                elif op.status == "cancelled":
                    new = "No change — request cancelled by the user"
                    reason = f"The user cancelled the change that would have duplicated '{op.dup_existing}'."
                elif op.op == "remove" or op.status == "merge":
                    idx = new_tokens_index(tokens, new_tokens, old)
                    snip = self.window(new_tokens, idx, gap=True)
                    lead = "Remove" if op.op == "remove" else f"Merge into the existing '{op.dup_existing}': remove"
                    new = f"{lead} '{old}' — the list then reads {snip}"
                    reason = (f"Recipe change: '{old}' is removed from the ingredient list. The remaining list is "
                              f"shown in context; the complete statement is in the ingredient order row.")
                    if op.status == "merge":
                        reason = (f"Duplicate resolved by merging: '{old}' is removed and the single '{op.dup_existing}' "
                                  f"stays; its position by combined weight still needs checking (21 CFR 101.4(a)).")
                else:
                    new_tok = op.new_tok
                    idx = new_tokens.index(new_tok) if new_tok in new_tokens else None
                    snip = self.window(new_tokens, idx) if idx is not None else new_tok
                    new = snip
                    if op.pos_unresolved:
                        new += " — position by weight TBC"
                    reason = (f"Recipe change: '{old}' becomes '{new_tok}'." if old
                              else f"Recipe change: '{new_tok}' is added to the ingredient list.")
                    reason += " New copy is shown in context; the complete statement is proposed in the ingredient order row."
                    if op.sweet:
                        reason += " Percentage and list position by weight are to be confirmed (21 CFR 101.4(a))."
                    elif v.get("organic_present"):
                        reason += " Organic wording is confirmed via Q_ORGANIC."
                    if org_idx == 1:
                        reason += " The ingredient is not organic, so it is listed without 'Organic' (see the organic row)."
                key = ch.id if (i == 0) else f"{ch.id}.{i + 1}"
                self.add_row(key, element, old or "—", new, loc, rects, reason, ch.source_quote, "email",
                             "explicit", conf, qids, evid + e2, [el.id] if el else [], status=status, ch=ch,
                             compliance_risk=compl)

    @staticmethod
    def window(tokens: list[str], idx: int | None, gap: bool = False) -> str:
        if idx is None or not tokens:
            return ", ".join(tokens)
        lo = max(0, idx - 1)
        hi = min(len(tokens), idx + (1 if gap else 2))
        if gap:  # removal: tokens either side of the gap
            lo, hi = max(0, idx - 1), min(len(tokens), idx + 1)
        return ("…" if lo > 0 else "") + ", ".join(tokens[lo:hi]) + ("…" if hi < len(tokens) else "")


    # -- derived rows -----------------------------------------------------------------------
    def build_derived(self) -> None:
        v = self.c.vals
        ch_net = v.get("net_change")
        new_g, old_g = v.get("new_g"), v.get("old_g")
        ops = v.get("ing_ops") or []
        eff = [o for o in ops if o.status not in ("implausible", "cancelled")]
        v["eff_ops"] = eff
        nf = self.nf_el()
        v["nf"] = self.parse_nf(nf.text) if nf else {}
        v.setdefault("racc", self.consts["racc_rte_cereal_g"])
        v.setdefault("racc_density", self.consts["racc_density_g_per_cup"])
        spec = self.c.spec
        v["spec_present"] = "yes" if spec else ""
        v["spec_nf_note"] = " (note: it disagrees with the artwork)" if any(
            d["kind"] == "nutrient" for d in self.spec_diffs()) else ""
        v["nutrition_sugar_paren"] = " (including Added Sugars)" if v.get("sweet_ops") else ""
        if nf:
            self.prepare_serving()
        self.prepare_vegan()
        net_ok = ch_net is not None and new_g is not None
        if net_ok:
            self.d_net_pdp()
        if net_ok and not v.get("has_barcode_change") and self.barcode_els():
            self.barcode_rows(None)
        if net_ok and nf:
            self.d_servings()
        if nf and (net_ok or eff):
            self.d_serving_size()
        if eff:
            self.d_nutrition()
        if v.get("sweet_ops"):
            self.d_added_sugars()
            self.d_nas_badge()
        if eff:
            self.d_fop()
            self.d_ingredient_order()
        if v.get("organic_present") and any(o.op != "remove" and o.status != "cancelled" for o in ops
                                            if o.status != "implausible"):
            self.d_organic()
        if net_ok and old_g and v.get("grew"):
            self.d_carton()
        self.d_related_docs()
        self.d_vegan_row()
        self.d_spec_rows()

    # D1b: PDP placement + type size ----------------------------------------------------------
    def d_net_pdp(self) -> None:
        v = self.c.vals
        fx = self.rule_fx("net_quantity_change", "D1b")
        pdps = [p for p in self.art.panels if p.is_pdp]
        nets = v.get("net_els") or []
        ratio = float(self.consts["x_height_ratio"])
        for pi, pdp in enumerate(pdps):
            min_in, label, area, min_pt = self.pdp_min_height(pdp)
            v.update(pdp_area=num(area, 1), min_height_label=label, min_height_pt=num(min_pt, 1),
                     min_height_in=num(min_in, 4), min_font_pt=num(round(min_pt / ratio), 0), pdp_name=pdp.name)
            zone_top = pdp.bbox[3] - self.consts["pdp_net_qty_zone_fraction"] * (pdp.bbox[3] - pdp.bbox[1])
            on_pdp = [e for e in nets if e.panel == pdp.name]
            others = [e for e in nets if e.panel != pdp.name]
            other_panels = _join(sorted({e.panel for e in others}))
            w, h = (pdp.bbox[2] - pdp.bbox[0]) / 72, (pdp.bbox[3] - pdp.bbox[1]) / 72
            evid = [f"PDP '{pdp.name}' = {w:.2f} × {h:.2f} in = {area:.1f} sq in → 21 CFR 101.7(i) band "
                    f"→ min height {label} ({min_in * 72:.1f} pt) of the lowercase 'o' (101.7(h)(2))",
                    f"a Helvetica-like face has an 'o' about {ratio:g} × the font size, so {min_in * 72:.1f} pt of "
                    f"'o' height needs roughly a {round(min_pt / ratio)} pt font",
                    f"target zone: bottom 30 % of PDP = y {zone_top:.0f}–{pdp.bbox[3]:.0f} pt, "
                    f"x {pdp.bbox[0]:.0f}–{pdp.bbox[2]:.0f} pt"]
            problems: list[str] = []
            target = None
            for e in on_pdp:
                cy = (e.bbox[1] + e.bbox[3]) / 2
                in_zone = cy >= zone_top
                tier, text = self.type_assess(e, min_pt)
                evid.append(f"net_quantity element {e.id} is on the PDP; centre y={cy:.0f} "
                            f"({'in' if in_zone else 'NOT in'} bottom-30 % zone); {text}")
                if not in_zone:
                    problems.append("outside the bottom 30 % of the panel")
                if tier in ("too_small", "likely_small"):
                    problems.append(text)
                if (not in_zone or tier != "unverified") and target is None:
                    target = e
            if on_pdp and not problems:
                continue  # placed in the zone; type size can only be verified on the proof (see the Net quantity row)
            if on_pdp:
                e = target or on_pdp[0]
                rects, loc = locate_element(e)
                eids, cur = [e.id], e.text
                v["pdp_state"] = f"on the PDP but {'; '.join(problems)}"
                v["netq_lead"] = f"The net quantity on the PDP is {'; '.join(problems)}."
                v["pdp_verb"], v["pdp_prep"] = "Re-set", "on"
            else:
                rects, loc, eids, cur = [], f"{pdp.name} — bottom 30 % (net quantity not present)", [], "—"
                if others:
                    v["pdp_state"] = f"printed only on the {other_panels}"
                    v["netq_lead"] = f"Net quantity is printed only on the {other_panels}."
                    evid.append(f"no net_quantity element on '{pdp.name}' (found on: {other_panels})")
                else:
                    v["pdp_state"] = "absent from the artwork"
                    v["netq_lead"] = "No net quantity is printed on the artwork."
                    evid.append("no net_quantity element found on the artwork")
                v["pdp_verb"], v["pdp_prep"] = "Add", "to"
            v["back_clause"] = (f"The existing {other_panels} instance is kept as well (updated in the Net quantity "
                                f"row), so both agree; instances on other panels may be metric-only or the full "
                                f"wording (101.7(o),(p))." if others else "")
            v["size_note"] = ("The PDP statement must be set at that size; font size alone cannot prove the 'o' height, "
                              "so measure it on the proof.")
            key = "D1b" if pi == 0 else f"D1b.{pi + 1}"
            qid = "Q_NETQTY_PDP"
            self.ask(qid, key)
            a, idx = self.ans(qid)
            new = fmt(fx["new"], v)
            reason = fmt(fx["reason"], v)
            conf = fx["confidence"]
            risk = None
            if a and idx == 1:
                risk = ("Net quantity not on the principal display panel / not in the bottom 30 %: does not meet "
                        "21 CFR 101.7(e),(f); regulatory sign-off required")
                new = "No change — keep off the PDP (NOT compliant with 21 CFR 101.7(e),(f); regulatory sign-off required)"
                reason += " WARNING: " + risk + "."
                evid.append("COMPLIANCE RISK: user chose to keep the net quantity off the PDP")
                conf = 0.4
            self.add_row(key, fx["element"], cur, new, loc, rects, reason, fx["citation"], "rule", "derived",
                         conf, [qid], evid, eids, primary_q=qid, compliance_risk=risk)

    # D2 / D3 ----------------------------------------------------------------------------------
    def prepare_serving(self) -> None:
        v, nf = self.c.vals, self.nf_el()
        txt = nf.text
        s = re.search(r"Serving size\s+(.*?)(?=\s+Amount per serving|\s+Calories|$)", txt)
        serving_txt = _norm(s.group(1)) if s else ""
        gm = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|grams?)\b", serving_txt) or \
            re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", serving_txt)
        serving_g = float(gm.group(1)) if gm else None
        has_unit = bool(re.search(r"\d\s*(g|ml|oz)\b", serving_txt, re.I))
        has_household = bool(re.search(r"cup|tbsp|tsp|piece|slice|biscuit|bar|\bfl\b", serving_txt, re.I))
        defect = ("no unit and no household measure" if not has_unit and not has_household else
                  "no gram unit" if not has_unit else "no household measure" if not has_household else "")
        racc = float(self.consts["racc_rte_cereal_g"])
        new_g = float(v["new_g"]) if v.get("new_g") is not None else None
        v.update(serving_txt=serving_txt, serving_g_current=serving_g,
                 serving_g=num(serving_g) if serving_g else "?", serving_current=f"Serving size {serving_txt}".strip(),
                 serving_has_unit=has_unit, serving_has_household=has_household, serving_defect=defect,
                 serving_defect_paren=f" ({defect})" if defect else "")
        v["serving_q_lead"] = (f"Which serving size should the {num(new_g)} g Nutrition Facts panel use?" if new_g
                               else "Which serving size should the Nutrition Facts panel use?")
        lab85 = lab60 = "?"
        if new_g:
            lab60 = servings_label(new_g / racc)
            v["servings_60"] = lab60
            if serving_g:
                lab85 = servings_label(new_g / serving_g)
                v["servings_85"] = lab85
        opt_cur = ""
        if serving_g:
            opt_cur = f"{num(serving_g)} g (keep current)" + (f" -> {lab85} servings per container" if new_g else "")
            opt_cur += (f" — note: the serving size must be the household measure closest to the {num(racc)} g RACC "
                        f"(21 CFR 101.9(b)), so {num(serving_g)} g may not be compliant")
        v["serving_opt_current"] = opt_cur
        v["serving_opt_racc"] = f"{num(racc)} g (RACC for RTE cereal)" + \
            (f" -> {lab60} servings per container" if new_g else "")

    def chosen_serving(self, a, idx, cur_g, racc) -> float | None:
        if not a:
            return None
        if idx == 0:
            return cur_g
        if idx == 1:
            return racc
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|grams?)\b", a) or re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", a)
        return float(m.group(1)) if m else None

    def d_servings(self) -> None:
        v, nf = self.c.vals, self.nf_el()
        fx = self.rule_fx("net_quantity_change", "D2")
        m = re.search(r"(\d+)\s+servings?\s+per\s+container", nf.text, re.I)
        if not m:
            return
        cur_n = int(m.group(1))
        cur_phrase = m.group(0)
        serving_g = v.get("serving_g_current")
        rects, loc, el = locate(self.art, cur_phrase)
        evid = [self.ev_find(cur_phrase, rects, loc)]
        new_g = float(v["new_g"])
        racc = float(self.consts["racc_rte_cereal_g"])
        if serving_g:
            raw85 = new_g / serving_g
            lab85 = v["servings_85"]
            evid.append(f"{num(new_g)}/{num(serving_g)} = {raw85:.2f} → {lab85} (101.9(b)(8)(i): nearest whole number, "
                        f"'about' when rounded)")
        else:
            raw85, lab85 = None, "?"
        raw60 = new_g / racc
        lab60 = v["servings_60"]
        evid.append(f"{num(new_g)}/{num(racc)} (RACC) = {raw60:.2f} → {lab60}")
        old_g = v.get("old_g")
        v.update(servings_raw=f"{raw85:.2f}" if raw85 else "?", servings_85=lab85, servings_60=lab60,
                 servings_count=cur_n,
                 servings_current=f"{cur_n} servings per container (= {cur_n} × {num(serving_g) if serving_g else '?'} g = "
                                  f"{num(cur_n * serving_g) if serving_g else '?'} g, vs {num(old_g) if old_g else '?'} g declared)")
        qid = "Q_SERVING"
        self.ask(qid, "D2")
        a, idx = self.ans(qid)
        chosen = self.chosen_serving(a, idx, serving_g, racc)
        v["chosen_serving_g"] = chosen
        if chosen:
            lab = servings_label(new_g / chosen)
            new = f"{lab} servings per container"
            evid.append(f"answer → serving {num(chosen)} g → {num(new_g)}/{num(chosen)} = {new_g / chosen:.2f} → {lab}")
        else:
            new = (f"TBC — {lab85} if {num(serving_g) if serving_g else '?'} g, {lab60} if {num(racc)} g RACC "
                   f"(awaiting Q_SERVING)")
        v["servings_new"] = new
        self.add_row("D2", fx["element"], cur_phrase, new, loc, rects, fmt(fx["reason"], v), fx["citation"],
                     "rule", "derived", fx["confidence"], [qid], evid, [el.id] if el else [], primary_q=qid)

    def d_serving_size(self) -> None:
        v, nf = self.c.vals, self.nf_el()
        fx = self.rule_fx("serving_size_present", "D3")
        if not v.get("serving_txt") and "Serving size" not in nf.text:
            return
        if v["serving_has_unit"] and v["serving_has_household"]:
            return
        cur = v["serving_current"]
        rects, loc, el = locate(self.art, cur)
        evid = [self.ev_find(cur, rects, loc),
                f"serving size text '{v['serving_txt']}': unit {'present' if v['serving_has_unit'] else 'MISSING'}, "
                f"household measure {'present' if v['serving_has_household'] else 'MISSING'}"]
        qid = "Q_SERVING"
        self.ask(qid, "D3")
        a, idx = self.ans(qid)
        cur_g = v.get("serving_g_current")
        chosen = v.get("chosen_serving_g")
        math = ""
        if cur_g and v.get("old_g"):
            n = re.search(r"(\d+)\s+servings", nf.text)
            if n:
                prod = int(n.group(1)) * cur_g
                if abs(prod - float(v["old_g"])) / float(v["old_g"]) > 0.05:
                    math = (f"Also {n.group(1)} × {num(cur_g)} g = {num(prod)} g does not equal the "
                            f"{num(v['old_g'])} g net weight.")
        v["serving_math"] = math
        if a and chosen:
            hh = re.search(r"\d+(?:/\d+)?\s*(?:\d+/\d+)?\s*cups?", a, re.I)
            hh_txt = hh.group(0) if hh else "__ cup"
            new = f"Serving size {hh_txt} ({num(chosen)} g)"
            if not hh:
                evid.append("household measure still to be supplied by the product team ('__ cup')")
        else:
            new = "TBC — Serving size __ cup(s) (__ g) — household measure and unit awaited (Q_SERVING)"
        v["serving_new"] = new
        self.add_row("D3", fx["element"], cur, new, loc, rects, fmt(fx["reason"], v), fx["citation"],
                     "rule", "derived", fx["confidence"], [qid], evid, [el.id] if el else [], primary_q=qid)

    # D4 ---------------------------------------------------------------------------------------
    def op_phrase(self, o: IngOp) -> str:
        if o.status == "merge":
            return f"merging '{_base_name(o.old or '')}' into '{_base_name(o.dup_existing)}'"
        if o.op == "remove":
            return f"removing {_base_name(o.old or o.ch.current_value_hint or '')}"
        if o.op == "add":
            return f"adding {o.new_name}"
        return f"replacing {_base_name(o.old or o.ch.current_value_hint or '')} with {o.new_name}"

    def d_nutrition(self) -> None:
        v, nf = self.c.vals, self.nf_el()
        if not nf:
            return
        fx = self.rule_fx("ingredient_replace", "D4")
        rects, loc = locate_element(nf)
        calories = v["nf"].get("Calories")
        cur = f"Nutrition Facts panel (Calories {num(calories['amt'], 0)}, per serving)" if calories \
            else "Nutrition Facts panel"
        qid = "Q_NUTRITION"
        self.ask(qid, "D4")
        a, idx = self.ans(qid)
        v["recipe_changes"] = "The recipe changes (" + "; ".join(self.op_phrase(o) for o in v["eff_ops"]) + ")"
        new, status = fx["new"], None
        if a:
            if idx == 2:
                new, status = "HOLD — Nutrition Facts panel held until lab data arrives", "hold"
            elif idx == 0:
                new = "TBC — recalculated values to be supplied by the product team / lab"
            elif idx == 1:
                new = ("TBC — values to be re-derived from the content-sheet nutrition table and checked against "
                       "the new recipe")
            else:
                new = f"TBC — per answer: {a}"
        evid = [f"nutrition_facts element {nf.id} on {nf.panel}",
                f"parsed {len(v['nf'])} nutrient lines from the printed panel",
                f"recipe changes: {'; '.join(self.op_phrase(o) for o in v['eff_ops'])}"]
        self.add_row("D4", fx["element"], cur, new, loc, rects, fmt(fx["reason"], v), fx["citation"],
                     "rule", "derived", fx["confidence"], [qid], evid, [nf.id], status=status, primary_q=qid)

    # D5 / D6 ----------------------------------------------------------------------------------
    def sugar_state(self) -> tuple[list[str], list[str], list[str]]:
        """(sugar tokens printed today, those remaining after the change, new sugar tokens)."""
        v = self.c.vals
        sugars = self.sugar_tokens(v.get("ing_tokens") or [])
        gone = set(v.get("replaced_sugar_tokens") or []) | set(v.get("removed_sugar_tokens") or [])
        remaining = [t for t in sugars if t not in gone]
        new_sw = [o.new_tok for o in v.get("sweet_ops") or [] if o.new_tok]
        return sugars, remaining, new_sw

    def d_added_sugars(self) -> None:
        v = self.c.vals
        nf = self.nf_el()
        if not nf:
            return
        fx = self.rule_fx("sweetener_added_or_changed", "D5")
        m = re.search(r"Incl\.?\s*[\d.]+\s*g\s*Added Sugars\s*[\d.]+\s*%", nf.text)
        if not m:
            return
        cur = m.group(0)
        rects, loc, el = locate(self.art, cur)
        ops = v["sweet_ops"]
        sugars, remaining, new_sw = self.sugar_state()
        removed = set(v.get("removed_sugar_tokens") or [])
        parts = [f"'{o.new_name}' is a sugar-type ingredient, so it counts as added sugar" for o in ops if o.new_tok]
        parts += [f"removing '{_base_name(o.old)}' changes the added-sugars amount" for o in ops
                  if o.old and (o.op == "remove" or o.status == "merge")]
        v["d5_lead"] = "; ".join(parts) or "the sugar-type ingredients change"
        amt = re.search(r"Incl\.?\s*([\d.]+)\s*g", cur)
        names = [_no_pct(t) for t in sugars if t not in removed]
        if amt and float(amt.group(1)) == 0 and names:
            v["d5_current_clause"] = (f"The panel reads '{cur}' although {_join(names)} "
                                      f"{'is' if len(names) == 1 else 'are'} already added sugar in the formula.")
        else:
            v["d5_current_clause"] = f"The panel currently reads '{cur}'; it must be recomputed for the new formula."
        evid = [self.ev_find(cur, rects, loc)]
        for o in ops:
            w = has_word(f"{o.new_name} {o.old or ''}", self.consts["sugar_words"])
            evid.append(f"'{o.new_name or o.old}' contains sugar-type word '{w[0] if w else '?'}' → counts as added sugar "
                        f"(101.9(c)(6)(iii): sugars from syrups and honey)")
        qid = "Q_NUTRITION"
        self.ask(qid, "D5")
        a, idx = self.ans(qid)
        new, status = fx["new"], None
        if a:
            if idx == 2:
                new, status = "HOLD — Added Sugars value held until lab data arrives", "hold"
            else:
                new = f"TBC — Incl. __g Added Sugars __% (value to be computed; per answer: {a})"
        self.add_row("D5", fx["element"], cur, new, loc, rects, fmt(fx["reason"], v), fx["citation"], "rule",
                     "derived", fx["confidence"], [qid], evid, [el.id] if el else [], status=status, primary_q=qid)

    def nas_badges(self) -> list[ArtworkElement]:
        words = self.consts["nas_claim_words"]
        return [e for e in self.art.elements if e.role == "claim_badge" and e.visible and
                has_word(e.text, words)]

    def d_nas_badge(self) -> None:
        v = self.c.vals
        fx = self.rule_fx("sweetener_added_or_changed", "D6")
        badges = self.nas_badges()
        if not badges:
            return
        sugars, remaining, new_sw = self.sugar_state()
        if not remaining and not new_sw:
            return
        gone = set(v.get("replaced_sugar_tokens") or [])
        gone_rm = set(v.get("removed_sugar_tokens") or [])
        v["sugar_list"] = ", ".join(remaining + [f"{n} [new]" for n in new_sw])
        tagged = ", ".join([f"{t} [being replaced]" if t in gone else f"{t} [being removed]" if t in gone_rm else t
                            for t in sugars] + [f"{n} [new]" for n in new_sw])
        v["badge_text"], v["badge_panel"] = badges[0].text, badges[0].panel
        qid = "Q_NAS"
        self.ask(qid, "D6")
        a, idx = self.ans(qid)
        for i, b in enumerate(badges):
            rects, loc = self.el_rects(b)
            new, conf, risk = fx["new"], fx["confidence"], None
            if a and idx == 1:
                risk = ("NO ADDED SUGAR claim kept although the formula contains sugar-type ingredients; does not "
                        "meet 21 CFR 101.60(c)(2)")
                new = "Keep badge unchanged — user accepted regulatory risk (21 CFR 101.60(c)(2))"
                conf = 0.4
            elif a and idx == 0:
                new = "Remove badge"
            evid = [self.ev_find(b.text, rects, loc), f"sugar-type ingredients on artwork today: {tagged}",
                    f"after the change: {v['sugar_list']}"]
            if risk:
                evid.append("COMPLIANCE RISK: " + risk)
            self.add_row("D6" if i == 0 else f"D6.{i + 1}", fx["element"], b.text, new, loc, rects,
                         fmt(fx["reason"], v) + (f" WARNING: {risk}." if risk else ""), fx["citation"], "rule",
                         "derived", conf, [qid], evid, [b.id], primary_q=qid, compliance_risk=risk)

    # D7 ---------------------------------------------------------------------------------------
    def d_fop(self) -> None:
        v = self.c.vals
        els = self.role_els("fop_icons")
        if not els:
            return
        fx = self.rule_fx("ingredient_replace", "D7")
        el = els[0]
        rects, loc = self.el_rects(el)
        nf = v["nf"]
        fop_cal = re.search(r"Calories\s+[\d.]+\s*kJ\s+[\d.]+\s*kcal", el.text)
        fop_sug = re.search(r"Sugars\s+([\d.]+)\s*g", el.text)
        nf_cal = nf.get("Calories", {}).get("amt")
        nf_sug = nf.get("Total Sugars", {}).get("amt")
        v.update(fop_cal=fop_cal.group(0).replace("Calories ", "") if fop_cal else "?",
                 fop_sugar=f"{fop_sug.group(1)}g" if fop_sug else "?", fop_panel=el.panel)
        v["fop_vs_nf"] = (f"cannot be reconciled with the US panel (basis not stated; the panel shows "
                          f"{num(nf_cal, 0)} kcal"
                          f"{', Total Sugars ' + num(nf_sug) + 'g' if nf_sug else ''} per serving)"
                          if nf_cal else "there is no US Nutrition Facts panel to compare with")
        evid = [self.ev_find(el.text[:40], rects, loc),
                f"icon values: {el.text}",
                (f"US panel: Calories {num(nf_cal, 0)}"
                 f"{', Total Sugars ' + num(nf_sug) + 'g' if nf_sug else ''} per serving; icon basis not stated, "
                 f"values cannot be reconciled" if nf_cal else "no US Nutrition Facts panel parsed"),
                "'%RI' / kJ-kcal icon style is UK; US panel uses %DV"]
        qid = "Q_FOP"
        self.ask(qid, "D7")
        a, idx = self.ans(qid)
        new = fx["new"]
        if a and idx == 0:
            new = "Remove the UK-style %RI icon block"
        elif a and idx == 1:
            new = "Recalculate %RI icons from the new nutrition values (TBC)"
        self.add_row("D7", fx["element"], el.text, new, loc, rects, fmt(fx["reason"], v), fx["citation"],
                     "rule", "derived", fx["confidence"], [qid], evid, [el.id], primary_q=qid)

    # D8 ---------------------------------------------------------------------------------------
    def d_ingredient_order(self) -> None:
        v = self.c.vals
        ing = v.get("ing_el")
        toks = v.get("ing_tokens") or []
        if not ing or not toks:
            return
        fx = self.rule_fx("ingredient_replace", "D8")
        quant = next((t for t in toks if re.search(r"\(\s*\d+(?:\.\d+)?\s*%\s*\)", t)), toks[0])
        rects, loc = self.el_rects(ing, quant)
        evid = [self.ev_find(quant, rects, loc),
                f"quantified ingredient '{quant}' is first of {len(toks)} → heaviest by weight (descending order, 101.4(a))"]
        pcts = [(t, re.search(r"(\d+(?:\.\d+)?)\s*%", t)) for t in toks]
        pcts = [(t, float(m.group(1))) for t, m in pcts if m]
        evid.append("declared percentages: " + ", ".join(f"{ing_name(t)} {num(p)}%" for t, p in pcts))
        parts, changed = [], []
        for o in v["eff_ops"]:
            old_name = _base_name(o.old or o.ch.current_value_hint or "")
            pos = toks.index(o.old) + 1 if o.old in toks else None
            where = f" (position {pos} of {len(toks)})" if pos else ""
            if o.status == "merge":
                parts.append(f"the combined weight of '{_base_name(o.dup_existing)}' decides its position")
            elif o.op == "remove":
                parts.append(f"removing '{old_name}'{where} shifts the weight share of the remaining ingredients")
                changed.append("the remaining ingredients")
            elif o.op == "add":
                parts.append(f"'{o.new_name}' needs a position by weight")
                changed.append(o.new_name)
            else:
                parts.append(f"'{o.new_name}' may weigh differently from the '{old_name}' it replaces"
                             f"{(' ' + where.strip()) if where else ''}")
                changed.append(o.new_name)
        v["order_clause"] = "; ".join(parts)
        v["oat_pct"] = quant
        v["d8_new"] = (f"confirm the percentage declarations (e.g. {quant}) and the position by weight of "
                       f"{_join(dict.fromkeys(changed)) or 'the changed ingredients'}")
        sweet_q = any(o.sweet and o.op != "remove" for o in v["eff_ops"])
        qid = "Q_DATE_SYRUP" if sweet_q else None
        new = fmt(fx["new"], v)
        status = None
        if qid:
            self.ask(qid, "D8")
            a, idx = self.ans(qid)
            if a:
                how = "kept in the replaced ingredient's position" if idx == 0 else f"per your answer: {a}"
                pct_part = (f"TBC — confirm '{quant}' still holds for the new recipe" if quant and quant != "—"
                            else "percentages TBC")
                new = f"Order {how}; {pct_part}. Proposed full statement: {v['ing_new_text']}"
            else:
                new = f"{new}. Proposed full statement for the designer: {v['ing_new_text']}"
        else:
            new = f"{new}. Proposed full statement for the designer: {v['ing_new_text']}"
        self.add_row("D8", fx["element"], quant, new, loc, rects, fmt(fx["reason"], v), fx["citation"],
                     "rule", "derived", fx["confidence"], [qid] if qid else [], evid, [ing.id],
                     status=status, primary_q=qid)

    # D9 ---------------------------------------------------------------------------------------
    def d_organic(self) -> None:
        v = self.c.vals
        cands = [e for e in self.art.elements if e.visible and e.kind == "text" and e.role != "ingredients" and
                 re.search(r"certified organic|usda organic", e.text, re.I)]
        logo_org = [e for e in self.art.elements if e.kind == "logo" and e.id in self.c.labels and
                    re.search(r"organic", self.c.labels[e.id].label, re.I)]
        fx = self.rule_fx("organic_status", "D9")
        rects: list[BBox] = []
        loc, cur, eids, evid = NOT_FOUND, "—", [], []
        if cands:
            el = cands[0]
            sentence = re.search(r"[^.]*(?:certified organic|usda organic)[^.]*\.?", el.text, re.I)
            cur = _norm(sentence.group(0)) if sentence else el.text
            rects, loc = self.el_rects(el, cur)
            eids = [el.id]
            evid.append(self.ev_find(cur, rects, loc))
        for lg in logo_org:
            r, _ = locate_element(lg)
            rects += r
            eids.append(lg.id)
            evid.append(f"logo {lg.id} labelled '{self.c.labels[lg.id].label}'")
        ing = v.get("ing_el")
        if ing:
            org_toks = [t for t in v.get("ing_tokens") or [] if re.search(r"\borganic\b", t, re.I)]
            if org_toks:
                evid.append(f"ingredient list names '{_no_pct(org_toks[0])}' → organic claims present")
        qid = "Q_ORGANIC"
        self.ask(qid, "D9")
        a, idx = self.ans(qid)
        new = fmt(fx["new"], v)
        if a:
            new = {0: f"Keep organic claims; list the new ingredients as {v['organic_names']} (7 CFR 205.303(b)(1))",
                   1: ("Remove the 'organic' claims and the USDA seal ('made with organic…' at most, 7 CFR 205.301(b)) "
                       "unless the ingredient is on the National List (7 CFR 205.606)"),
                   2: (f"No change to the organic claims; the new ingredients are listed without 'Organic', like "
                       f"{v.get('inherit_names') or 'the ingredients they replace'} today")}.get(idx, f"Per answer — {a}")
        if not rects and not eids:
            loc = "Not on artwork as a stand-alone claim (organic wording is in the ingredient list)"
        self.add_row("D9", fx["element"], cur, new, loc, rects, fmt(fx["reason"], v), fx["citation"], "rule",
                     "derived", fx["confidence"], [qid], evid or ["organic claim found only in the ingredient list"],
                     eids, primary_q=qid)

    # D10 --------------------------------------------------------------------------------------
    def d_carton(self) -> None:
        v = self.c.vals
        fx = self.rule_fx("net_quantity_change", "D10")
        qid = "Q_CARTON"
        self.ask(qid, "D10")
        a, idx = self.ans(qid)
        new = fmt(fx["new"], v)
        if a:
            new = {0: "No change — same carton (fill volume confirmed)",
                   1: "New dieline — artwork must be re-flowed to the new carton"}.get(idx, f"Per answer — {a}")
        evid = [f"{v['new_grams']}/{v['old_grams']} = {v['ratio']} → +{v['pct_increase']} % product in the same carton",
                f"dieline: {len(self.art.panels)} panels detected, carton structure unchanged by the email"]
        self.add_row("D10", fx["element"], "Existing carton / dieline", new, "Whole carton (dieline)", [],
                     fmt(fx["reason"], v), fx["citation"], "rule", "derived", fx["confidence"], [qid], evid, [],
                     primary_q=qid)

    # D11 + related documents ------------------------------------------------------------------
    def d_related_docs(self) -> None:
        v = self.c.vals
        fx = self.rules["triggers"]["related_documents"]["effects"]["D11"]
        changes = self.c.ext.changes
        if not changes:
            return
        spec = self.c.spec
        docs: list[str] = []
        cur_parts: list[str] = []
        new_parts: list[str] = []
        evid: list[str] = []
        f = spec.fields if spec else {}
        headline = ("Package Size / Net Weight", "Nutritive Sweetener", "BPN", "Label Identifier")

        def clip(t: str, n: int = 90) -> str:
            t = _norm(t)
            return t if len(t) <= n else t[:n - 1].rstrip() + "…"

        others: list[tuple[str, str]] = []

        def add(field_name: str, what: str, new_hint: str):
            val = f.get(field_name)
            if spec and val is None:
                return
            docs.append(f"Content sheet — {field_name}" + (f": '{clip(val)}'" if val else "") + f" → {what}")
            if val:
                evid.append(f"content sheet field '{field_name}' = '{clip(val, 60)}'")
                if field_name in headline:
                    cur_parts.append(f"{field_name}: {clip(val, 60)}")
                    new_parts.append(f"{field_name}: {clip(new_hint, 60)}")
                else:
                    others.append((f"{field_name}: {clip(val, 60)}", f"{field_name}: {clip(new_hint, 60)}"))

        if v.get("net_change"):
            ng = num(v["new_g"]) if v.get("new_g") else "new"
            add("Package Size / Net Weight", f"update to {ng}g", f"{ng}g")
            add("Portions Selected", f"update to {ng}g", f"{ng}g")
            bpn = f.get("BPN", "")
            old_n = num(v["old_g"]) if v.get("old_g") else None
            add("BPN", "update the pack-size part of the BPN (new article number)",
                re.sub(re.escape(old_n), ng, bpn) if old_n and re.search(re.escape(old_n), bpn) and v.get("new_g")
                else "new BPN (TBC)")
            add("Number of Servings per Package", "recalculate (see servings row)", "TBC")
            add("UPC / Barcode", "new GTIN pending from GS1", "TBC (GS1)")
            add("Label Identifier", "confirm whether a new label version ID is needed", "TBC")
        sweet_ops = v.get("sweet_ops") or []
        if sweet_ops:
            val = f.get("Nutritive Sweetener")
            newv = val
            if val:
                items = [x.strip() for x in val.split(",") if x.strip()]
                for o in sweet_ops:
                    if o.old and ing_name(o.old):
                        idx = next((i for i, x in enumerate(items) if ing_name(x) == ing_name(o.old)), None)
                        if idx is not None:
                            if o.op == "remove" or o.status == "merge":
                                items.pop(idx)
                            elif o.new_name:
                                items[idx] = o.new_name
                    elif o.op == "add" and o.new_name:
                        items.append(o.new_name)
                newv = ", ".join(items)
            kinds = {("remove" if (o.op == "remove" or o.status == "merge") else o.op) for o in sweet_ops}
            what = "update the listed sweeteners (" + _join(sorted(kinds)) + ")"
            add("Nutritive Sweetener", what, newv or "updated sweetener")
        if v.get("eff_ops"):
            add("Ingredient List", "apply the new ingredient statement (and fix the existing spec/artwork "
                "differences)", "see ingredient rows")
            for k in ("Front/Back Panel Claims & Certifications", "Notes"):
                if k in f and re.search("no added sugar", f[k], re.I) and sweet_ops:
                    add(k, "revisit the 'No Added Sugar' claim", "per Q_NAS")
        if any(self.kind_of(c) == "marketing" for c in changes):
            m = next(c for c in changes if self.kind_of(c) == "marketing")
            add("Marketing Copy", "replace with the new copy", m.new_value or "new copy")
        if v.get("eff_ops"):
            add("Nutrition Panel Format", "check nutrition table values against the recalculation", "TBC")
        if not cur_parts and others:
            cur_parts = [o[0] for o in others[:3]]
            new_parts = [o[1] for o in others[:3]]
        if not spec:
            docs = ["Content sheet / specification — fields affected by the change (sheet not supplied; fields "
                    "unverified)"]
            cur_parts, new_parts = ["—"], ["Update the related fields listed under related documents"]
        v["related_docs"] = docs
        self.c.vals["related_documents"] = docs
        src_field = next((k for k in ("Nutritive Sweetener", "Package Size / Net Weight", "BPN") if k in f), None)
        source = f"Content sheet: {src_field}" if src_field else "Impact rule: related_documents (content sheet not supplied)"
        qs = []
        diffs = [d for d in self.spec_diffs() if d["kind"] != "dietary"]
        if spec and diffs:
            evid.append(f"{len(diffs)} content sheet vs artwork differences found (see conflicts)")
            qs.append(self.ask("Q_SPEC_SOURCE", "D11", n_spec_mismatches=len(diffs)))
            _, sidx = self.ans("Q_SPEC_SOURCE")
            if sidx == 2:
                for n, d in enumerate(diffs, 1):
                    qs.append(self.ask(f"Q_SPEC_FIELD_{n}", "D11", tmpl="Q_SPEC_FIELD",
                                       spec_field_text=self.describe_diff(d)))
        a, _ = self.ans("Q_SPEC_SOURCE")
        note = f" Source-of-truth decision: {a}." if a else ""
        self.add_row("D11", fx["element"], "; ".join(cur_parts) or "—",
                     "; ".join(new_parts) or "—",
                     "Content sheet (non-artwork)", [], fmt(fx["reason"], v) + note,
                     source, "spec" if spec else "rule", "derived", fx["confidence"], qs,
                     evid or ["no content sheet supplied"], [])

    # vegan ------------------------------------------------------------------------------------
    def prepare_vegan(self) -> None:
        v, art = self.c.vals, self.art
        vegan_els = [e for e in art.elements if e.visible and e.kind == "text" and
                     re.search(r"\bvegans?\b", e.text, re.I) and e.role in ("dietary", "certification")]
        vegan_logo = [e for e in art.elements if e.id in self.c.labels and re.search("vegan", self.c.labels[e.id].label, re.I)]
        toks = v.get("ing_tokens") or []
        animal = [t for t in toks if has_word(t, self.consts["animal_words"])]
        gone_rep = set(v.get("replaced_sugar_tokens") or [])
        gone_rm = set(v.get("removed_sugar_tokens") or [])
        for o in v.get("ing_ops") or []:
            if o.old and o.status in ("ok", "merge"):
                (gone_rep if o.op == "replace" and o.status == "ok" else gone_rm).add(o.old)
        remaining = [t for t in animal if t not in gone_rep and t not in gone_rm]
        diet_el = (self.role_els("dietary") or [None])[0]
        dd = next((d for d in self.spec_diffs() if d["kind"] == "dietary"), None)
        active = bool((vegan_els or vegan_logo) and (animal or dd))
        v.update(vegan_active=active, vegan_els=vegan_els, vegan_logo=vegan_logo, animal_tokens=animal,
                 animal_remaining=remaining, diet_el=diet_el)
        if diet_el is not None:
            art_diet = re.sub(r"^DIETARY INFORMATION:\s*", "", diet_el.text, flags=re.I).rstrip(". ")
        elif vegan_els:
            art_diet = _norm(vegan_els[0].text)[:60]
        else:
            art_diet = "vegan"
        v["art_diet"] = v["art_diet_short"] = art_diet
        if vegan_logo:
            lab = self.c.labels[vegan_logo[0].id].label
            v["cert_clause"] = f" plus the {lab}"
            v["cert_title"] = f" / {lab}"
            cert_keep = f" and the {lab}"
        else:
            v["cert_clause"] = " and a vegan certification mark (if present)"
            v["cert_title"] = " / vegan certification mark (if present)"
            cert_keep = " and any vegan certification mark (if present)"
        names = [_base_name(t) for t in animal]
        v["animal_names"] = _join(names)
        parts = []
        for t in animal:
            nm = _base_name(t)
            if t in gone_rep:
                new = next((n for o_, n in v.get("sweet_pairs", []) if o_ == t), None)
                parts.append(f"{nm} is replaced" + (f" by {_no_pct(new)}" if new else ""))
            elif t in gone_rm:
                parts.append(f"{nm} is removed")
            else:
                parts.append(f"{nm} remains in the recipe")
        v["vegan_lead"] = ("; ".join(parts) + ".") if parts else ""
        v["spec_diet"] = dd["spec"].replace("suitable for ", "Suitable for ") if dd else ""
        v["spec_clause"] = f"; the content sheet says '{v['spec_diet']}'" if dd else ""
        resolved = bool(animal) and not remaining
        v["vegan_resolved"] = resolved
        v["vegan_state"] = "resolved by this change" if resolved else "NOT resolved by this change"
        gone_names = _join([_base_name(t) for t in animal if t in gone_rep or t in gone_rm])
        v["keep_cert_clause"] = cert_keep + (f" — {gone_names} removed" if resolved else "")
        v["vegan_why"] = (f"Animal-derived ingredients ({v['animal_names']}) are not vegan under vegan.org "
                          f"certification; the claim, the recipe and the content sheet must agree." if animal else
                          "The claim and the content sheet must agree.")
        if resolved:
            pairs = v.get("sweet_pairs") or []
            if pairs and all(o in gone_rep for o, _ in pairs) and set(animal) <= {o for o, _ in pairs}:
                v["vegan_resolution"] = (f"The email replaces {_join([_base_name(o) for o, _ in pairs])} with "
                                         f"{_join([n for _, n in pairs])}, which resolves it; confirm the claim stays.")
            else:
                v["vegan_resolution"] = (f"The change removes {v['animal_names']}, which resolves it; confirm the "
                                         f"claim stays.")
        else:
            v["vegan_resolution"] = f"Animal-derived ingredient(s) remain: {_join([_base_name(t) for t in remaining])}."
        if active:
            self.ask("Q_VEGAN", "")

    def d_vegan_row(self) -> None:
        v = self.c.vals
        el = v.get("diet_el")
        if not v.get("vegan_active") or el is None:
            return
        qid = "Q_VEGAN"
        self.ask(qid, "D12")
        a, idx = self.ans(qid)
        rects, loc = locate_element(el)
        eids: list[str] = []
        status = None
        keep_txt = el.text
        if not a:
            new = (f"TBC — keep '{v['art_diet']}' or change to 'Suitable for vegetarians' (Q_VEGAN)"
                   if v.get("spec_diet") else f"TBC — confirm that '{v['art_diet']}' stays (Q_VEGAN)")
            status = "needs_input"
        elif idx == 0:
            new = f"No change — the claim stays ('{v['art_diet']}')"
        elif idx == 1:
            new = "DIETARY INFORMATION: Suitable for vegetarians."
            eids = [el.id]
        elif idx == 2:
            new = "TBC — hold the claim until the vegan.org certification status is confirmed"
        else:
            new = f"Per answer — {a}"
            eids = [el.id]
        reason = ("A vegan claim must agree with the recipe and the content sheet. " + v.get("vegan_lead", "")
                  + (" The content sheet says '" + v["spec_diet"] + "'." if v.get("spec_diet") else "")
                  + (" If the claim changes, the vegan certification mark must be reviewed too." if idx == 1 else ""))
        self.add_row("D12", "Dietary statement", keep_txt, new, loc, rects, _norm(reason),
                     f"User answer: {a}" if a else "vegan.org certification; content sheet: Dietary Information",
                     "user" if a else "rule", "derived", 0.7, [qid],
                     [f"dietary element {el.id}"] + ([f"animal-derived ingredients: {v['animal_names']}"]
                                                     if v.get("animal_names") else []), eids, status=status)

    # -- spec vs artwork --------------------------------------------------------------------
    def spec_diffs(self) -> list[dict]:
        if hasattr(self, "_spec_diffs"):
            return self._spec_diffs
        diffs: list[dict] = []
        spec = self.c.spec
        self._spec_diffs = diffs
        if not spec:
            return diffs
        f = spec.fields
        ing = (self.role_els("ingredients") or [None])[0]
        if ing and f.get("Ingredient List"):
            a_toks, s_toks = ing_tokens(ing.text), ing_tokens(f["Ingredient List"])
            a_map = {ing_name(t): t for t in a_toks}
            s_map = {ing_name(t): t for t in s_toks}
            for n in a_map.keys() & s_map.keys():
                pa = re.search(r"(\d+(?:\.\d+)?)\s*%", a_map[n])
                ps = re.search(r"(\d+(?:\.\d+)?)\s*%", s_map[n])
                if pa and ps and pa.group(1) != ps.group(1):
                    diffs.append({"kind": "pct", "name": n, "art": a_map[n], "spec": s_map[n],
                                  "art_pct": pa.group(1), "spec_pct": ps.group(1)})
            missing = [a_map[n] for n in a_map if n not in s_map]
            extra = [s_map[n] for n in s_map if n not in a_map]
            qual = [(a_map[n], s_map[n]) for n in a_map.keys() & s_map.keys()
                    if _paren(a_map[n]) != _paren(s_map[n]) and not
                    (re.search(r"%", a_map[n]) and re.search(r"%", s_map[n]))]
            if missing or extra or qual:
                diffs.append({"kind": "ingredients", "missing_in_spec": missing, "extra_in_spec": extra,
                              "qualifier": qual, "spec_list": f["Ingredient List"]})
        nf = self.nf_el()
        if nf:
            art_nf = self.parse_nf(nf.text)
            for lab, d in spec.nutrition.items():
                a = art_nf.get(lab)
                m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(kcal|mcg|mg|g)?", d.get("amount", ""))
                if not a or not m:
                    continue
                sv, su = float(m.group(1)), m.group(2) or ""
                if abs(sv - a["amt"]) > 1e-9 and (not su or not a["unit"] or su == a["unit"]):
                    diffs.append({"kind": "nutrient", "name": lab, "spec": d["amount"],
                                  "art": f"{num(a['amt'])}{a['unit']}", "art_text": a["text"]})
        diet = (self.role_els("dietary") or [None])[0]
        if diet and f.get("Dietary Information"):
            first = re.split(r"(?<=\.)\s", f["Dietary Information"])[0].lower()
            art_t = diet.text.lower()
            for claim, other in (("vegan", "vegetarian"),):
                if claim in art_t and claim not in first and other in first:
                    diffs.append({"kind": "dietary", "spec": first.strip(" ."), "art": diet.text,
                                  "el": diet.id})
        return diffs

    def count_spec_mismatches(self) -> int:
        return len(self.spec_diffs())

    def describe_diff(self, d: dict) -> str:
        if d["kind"] == "pct":
            return (f"{title_case(d['name'])}: the artwork prints '{d['art']}' but the content sheet says "
                    f"'{d['spec']}'. Which is correct?")
        if d["kind"] == "nutrient":
            return (f"{d['name']}: the artwork prints {d['art']} but the content sheet says {d['spec']}. "
                    f"Which is correct?")
        parts = []
        if d.get("missing_in_spec"):
            parts.append("only on the artwork: " + ", ".join(_base_name(t) for t in d["missing_in_spec"]))
        if d.get("extra_in_spec"):
            parts.append("only on the content sheet: " + ", ".join(_base_name(t) for t in d["extra_in_spec"]))
        if d.get("qualifier"):
            parts.append("different wording: " + "; ".join(f"'{a}' vs '{s}'" for a, s in d["qualifier"]))
        return "Ingredient list differs (" + " | ".join(parts) + "). Which is correct?"

    def apply_ops_to_text(self, text: str) -> str:
        """Apply the email's ingredient edits to another statement (e.g. the content sheet's list)."""
        toks = ing_tokens(text)
        for o in self.c.vals.get("eff_ops") or []:
            if o.status not in ("ok", "merge") or not o.old:
                continue
            tgt = next((t for t in toks if ing_name(t) == ing_name(o.old)), None)
            if not tgt:
                continue
            if o.op == "remove" or o.status == "merge":
                text = remove_token(text, tgt)
            elif o.new_tok:
                text = text.replace(tgt, o.new_tok, 1)
            toks = ing_tokens(text)
        return text

    def d_spec_rows(self) -> None:
        """'Content sheet is correct': create artwork rows for each differing field (spec value = new value)."""
        spec = self.c.spec
        if not spec:
            return
        diffs = [d for d in self.spec_diffs() if d["kind"] != "dietary"]
        if not diffs:
            return
        _, sidx = self.ans("Q_SPEC_SOURCE")
        if sidx not in (1, 2):
            return
        v = self.c.vals
        changed = {ing_name(o.old) for o in v.get("eff_ops") or [] if o.old and o.status in ("ok", "merge")}
        ing = v.get("ing_el")
        nf = self.nf_el()
        for n, d in enumerate(diffs, 1):
            qid = "Q_SPEC_SOURCE" if sidx == 1 else f"Q_SPEC_FIELD_{n}"
            if sidx == 2 and self.ans(qid)[1] != 1:
                continue
            key = f"S{n}"
            if d["kind"] == "pct" and ing is not None:
                if d["name"] in changed:
                    continue  # that ingredient is already being changed by the email
                rects, loc = self.el_rects(ing, d["art"])
                self.add_row(key, f"Ingredient — {title_case(d['name'])} percentage", d["art"], d["spec"], loc, rects,
                             f"The content sheet (source of truth per the answer) lists '{d['spec']}' where the "
                             f"artwork prints '{d['art']}'.", "Content sheet: Ingredient List", "spec", "derived",
                             0.7, [qid], [self.ev_find(d["art"], rects, loc),
                                         f"content sheet Ingredient List: '{d['spec']}'",
                                         f"{d['spec_pct']}% ≠ {d['art_pct']}%"], [ing.id])
            elif d["kind"] == "ingredients" and ing is not None:
                new = self.apply_ops_to_text(d["spec_list"])
                rects, loc = locate_element(ing)
                self.add_row(key, "Ingredient list — align to content sheet", ing.text, new, loc, rects,
                             "The content sheet (source of truth per the answer) lists a different ingredient "
                             "statement; the email's ingredient edits are re-applied to it where the ingredient exists. "
                             + self.describe_diff(d).rsplit(". Which", 1)[0] + ".",
                             "Content sheet: Ingredient List", "spec", "derived", 0.6, [qid],
                             [f"content sheet Ingredient List: '{d['spec_list'][:100]}…'",
                              "token diff of the artwork vs content sheet lists"], [ing.id])
            elif d["kind"] == "nutrient" and nf is not None:
                rects, loc = self.el_rects(nf, d.get("art_text") or f"{d['name']} {d['art']}")
                recipe = (" The recipe also changes, so this value is recalculated anyway (Nutrition Facts row)."
                          if v.get("eff_ops") else "")
                self.add_row(key, f"Nutrition Facts — {d['name']}", d.get("art_text") or f"{d['name']} {d['art']}",
                             f"{d['name']} {d['spec']}", loc, rects,
                             f"The content sheet (source of truth per the answer) lists {d['spec']} where the artwork "
                             f"prints {d['art']}; the %DV must be recomputed.{recipe}",
                             f"Content sheet: Nutrition — {d['name']}", "spec", "derived", 0.7, [qid],
                             [f"content sheet nutrition['{d['name']}'] = {d['spec']}",
                              f"artwork Nutrition Facts line = {d['art']}"], [nf.id])


# ----------------------------------------------------------------------------- findings
def _row_by_key(rows: list[BriefRow], key: str) -> BriefRow | None:
    return next((r for r in rows if r.key == key), None)


TREE_NUT_WORDS = ("almond", "pecan", "walnut", "cashew", "pistachio", "hazelnut", "brazil", "macadamia",
                  "pine nut", "tree nut")


def build_findings(an: _Analyzer) -> tuple[list[Finding], list[Finding]]:
    c, v, rules = an.c, an.c.vals, an.rules
    art = an.art
    conflicts: list[Finding] = []
    noticed: list[Finding] = []

    def cid() -> str:
        return f"C{len(conflicts) + 1}"

    def nid() -> str:
        return f"N{len(noticed) + 1}"

    def rid(key: str) -> str:
        r = _row_by_key(c.rows, key)
        return r.id if r else key

    # C: barcode vs print readiness (explicit "leave empty" or derived "new GTIN needed")
    bc = next((r for r in c.rows if r.element.startswith("Barcode") and
               (r.status == "hold" or "HOLD" in r.new_value)), None)
    if bc is not None:
        explicit = bc.category == "explicit"
        fx = rules["findings"]["barcode_blank" if explicit else "barcode_new_gtin"]
        kept = bool(v.get("barcode_kept"))
        ctx = {**v, "barcode_kept_title": " (the email says to keep the barcode)" if kept else "",
               "barcode_kept_detail": "The email says to keep the barcode as is. " if kept else ""}
        an.ask("Q_BARCODE", bc.key)
        conflicts.append(Finding(
            id=cid(), kind="conflict", title=fmt(fx["title"], ctx), detail=_norm(fmt(fx["detail"], ctx)) + f" (row {bc.id})",
            evidence=bc.evidence[:3] + [f"row {bc.id} status = {bc.status}"], citation=fx["citation"],
            question_id="Q_BARCODE"))
        for r in c.rows:
            if r.element.startswith("Barcode"):
                for e in r.element_ids:
                    c.finding_elements[e] = conflicts[-1].id

    # C: spec vs artwork
    diffs = an.spec_diffs()
    sfx = rules["findings"]["spec_mismatch"]
    n_spec = len([d for d in diffs if d["kind"] != "dietary"])
    if n_spec:
        an.ask("Q_SPEC_SOURCE", "D11", n_spec_mismatches=n_spec)
    for d in diffs:
        if d["kind"] == "pct":
            r, l, _ = locate(art, d["art"])
            name = title_case(d["name"])
            op = next((o for o in v.get("eff_ops") or [] if o.old and ing_name(o.old) == d["name"]), None)
            note = ""
            if op is not None:
                if op.op == "remove" or op.status == "merge":
                    note = " That ingredient is being removed by this change."
                elif op.new_name:
                    note = (f" That ingredient is being replaced by {op.new_name}, so the right percentage also "
                            f"drives the {op.new_name} % (Q_DATE_SYRUP)." if op.sweet else
                            f" That ingredient is being replaced by {op.new_name}.")
            conflicts.append(Finding(
                id=cid(), kind="conflict",
                title=f"{name} % differs: content sheet {d['spec_pct']}% vs artwork {d['art_pct']}%",
                detail=f"The content sheet lists '{d['spec']}' but the artwork prints '{d['art']}'." + note
                       + sfx["detail_suffix"],
                evidence=[an.ev_find(d["art"], r, l), f"content sheet Ingredient List: '{d['spec']}'",
                          f"{d['spec_pct']}% ≠ {d['art_pct']}%"],
                citation=sfx["citation"], question_id="Q_SPEC_SOURCE"))
        elif d["kind"] == "ingredients":
            parts = []
            if d["missing_in_spec"]:
                parts.append("in artwork but missing from the content sheet: " + ", ".join(d["missing_in_spec"]))
            if d["extra_in_spec"]:
                parts.append("in the content sheet but not on the artwork: " + ", ".join(d["extra_in_spec"]))
            if d["qualifier"]:
                parts.append("qualifier differs: " + "; ".join(f"artwork '{a}' vs sheet '{s}'"
                                                               for a, s in d["qualifier"]))
            conflicts.append(Finding(
                id=cid(), kind="conflict", title="Ingredient list differs between content sheet and artwork",
                detail="Token diff of the two ingredient lists — " + " | ".join(parts) + "." + sfx["detail_suffix"],
                evidence=["ingredient token diff (normalised: case, plurals, 'organic'/'dried' ignored)"] + parts,
                citation=sfx["citation"], question_id="Q_SPEC_SOURCE"))
        elif d["kind"] == "nutrient":
            conflicts.append(Finding(
                id=cid(), kind="conflict",
                title=f"{d['name']} differs: content sheet {d['spec']} vs artwork {d['art']}",
                detail=f"Nutrition Facts '{d['name']}' is {d['art']} on the artwork and {d['spec']} on the content "
                       f"sheet." + sfx["detail_suffix"],
                evidence=[f"content sheet nutrition['{d['name']}'] = {d['spec']}",
                          f"artwork Nutrition Facts line = {d['art']}"],
                citation=sfx["citation"], question_id="Q_SPEC_SOURCE"))
        elif d["kind"] == "dietary":
            fx = rules["findings"]["spec_vegetarian"]
            an.ask("Q_VEGAN", "")
            conflicts.append(Finding(
                id=cid(), kind="conflict",
                title=fmt(fx["title"], {"spec_diet": d["spec"].replace("suitable for ", "Suitable for "),
                                        "art_diet": re.sub(r"^DIETARY INFORMATION:\s*", "", d["art"]).rstrip(".")}),
                detail=fx["detail"],
                evidence=[f"content sheet Dietary Information (first sentence): '{d['spec']}'",
                          f"artwork dietary element {d['el']}: '{d['art']}'"],
                citation=fx["citation"], question_id="Q_VEGAN"))
            c.finding_elements[d["el"]] = conflicts[-1].id

    # C: ingredient already listed (duplicate)
    for o in v.get("ing_ops") or []:
        if o.dup_existing:
            fx = rules["findings"]["ingredient_duplicate"]
            qid = f"Q_ING_DUP_{o.ch.id}"
            ctx = {"dup_existing": _base_name(o.dup_existing), "quote": _norm(o.ch.source_quote)}
            conflicts.append(Finding(
                id=cid(), kind="conflict", title=fmt(fx["title"], ctx), detail=_norm(fmt(fx["detail"], ctx)),
                evidence=[f"ingredient list already contains '{o.dup_existing}'",
                          f"change {o.ch.id}: {o.op} '{o.old or ''}' → '{o.new_name}'"],
                citation=fx["citation"], question_id=qid))
            for st, _, _ in o.finds:
                c.finding_elements.setdefault(st["el"].id, conflicts[-1].id)

    # C: NAS vs sugar ingredients
    badges = an.nas_badges()
    sugars, remaining, new_sw = an.sugar_state()
    if badges and (remaining or new_sw):
        fx = rules["findings"]["nas_vs_sugars"]
        v["sugar_list"] = ", ".join(remaining + [f"{n} [new]" for n in new_sw])
        v["badge_text"], v["badge_panel"] = badges[0].text, badges[0].panel
        r, l, _ = locate(art, badges[0].text)
        ev_nas = [an.ev_find(badges[0].text, r, l), f"sugar-type ingredients: {sugars}",
                  f"new sweetener: {new_sw or 'none'}"]
        if v.get("sweet_ops"):
            an.ask("Q_NAS", "D6")
            d6 = _row_by_key(c.rows, "D6")
            conflicts.append(Finding(
                id=cid(), kind="conflict", title=fx["title"],
                detail=_norm(fmt(fx["detail"], v)) + (f" (row {d6.id})" if d6 else ""),
                evidence=ev_nas, citation=fx["citation"], question_id="Q_NAS"))
        else:  # pre-existing, not touched by the email: flag only (no row for an answer to act on)
            noticed.append(Finding(
                id=nid(), kind="noticed", title=fx["title"] + " (pre-existing)",
                detail=_norm(fmt(fx["detail"], v)) + " The email does not change a sugar ingredient, so this is "
                       "flagged only.", evidence=ev_nas, citation=fx["citation"]))

    # C: vegan vs animal-derived ingredient
    animal = v.get("animal_tokens") or []
    if v.get("vegan_active") and animal:
        fx = rules["findings"]["vegan_vs_honey"]
        conflicts.append(Finding(
            id=cid(), kind="conflict", title=_norm(fmt(fx["title"], v)),
            detail=_norm(fmt(fx["detail"], v)),
            evidence=[f"vegan claim elements: {[e.id for e in v['vegan_els']] + [e.id for e in v['vegan_logo']]}",
                      f"animal-derived ingredient tokens on artwork: {animal}",
                      f"replaced/removed by change request: "
                      f"{sorted(set(v.get('replaced_sugar_tokens') or []) | set(v.get('removed_sugar_tokens') or []))}"],
            citation=fx["citation"], question_id="Q_VEGAN"))
        for e in v["vegan_els"]:
            c.finding_elements.setdefault(e.id, conflicts[-1].id)

    # ---- noticed ------------------------------------------------------------------------
    nf = an.nf_el()
    nfv = v.get("nf") or (an.parse_nf(nf.text) if nf else {})
    toks = v.get("ing_tokens") or []
    vegan_claim = bool(v.get("vegan_els") or v.get("vegan_logo"))
    # servings x serving size vs net
    if nf:
        m = re.search(r"(\d+)\s+servings?\s+per\s+container", nf.text, re.I)
        sg = v.get("serving_g_current")
        if sg is None:
            s = re.search(r"Serving size\s+(\d+(?:\.\d+)?)", nf.text)
            sg = float(s.group(1)) if s else None
        old_g = v.get("old_g")
        if old_g is None:
            ne = an.role_els("net_quantity")
            old_g = parse_grams(ne[0].text) if ne else None
        if m and sg and old_g:
            n, prod = int(m.group(1)), int(m.group(1)) * sg
            if abs(prod - float(old_g)) / float(old_g) > 0.05:
                fx = rules["noticed"]["servings_vs_net"]
                r, l, _ = locate(art, m.group(0))
                d2 = _row_by_key(c.rows, "D2")
                tail = f"; it is also why servings are re-derived (row {d2.id})" if d2 else ""
                noticed.append(Finding(
                    id=nid(), kind="noticed",
                    title=fmt(fx["title"], {"servings": n, "serving_g": num(sg), "product": num(prod),
                                            "net_g": num(old_g)}),
                    detail=f"The printed panel says {n} servings per container and a serving size of {num(sg)} "
                           f"(unit not stated), but the pack is {num(old_g)} g. Pre-existing, outside the email's "
                           f"scope{tail}.",
                    evidence=[f"{n} × {num(sg)} = {num(prod)} ≠ {num(old_g)}", an.ev_find(m.group(0), r, l)],
                    citation=fx["citation"]))
                c.finding_elements[nf.id] = noticed[-1].id
    # cholesterol in vegan product
    chol = nfv.get("Cholesterol")
    if chol and chol["amt"] > 0 and vegan_claim:
        fx = rules["noticed"]["cholesterol_vegan"]
        noticed.append(Finding(
            id=nid(), kind="noticed",
            title=fmt(fx["title"], {"chol": f"{num(chol['amt'])}{chol['unit']}"}),
            detail="A plant-only recipe cannot contain cholesterol; either the nutrition values or the vegan "
                   "claim is wrong. Pre-existing; flagged only.",
            evidence=[f"Nutrition Facts Cholesterol = {num(chol['amt'])}{chol['unit']}",
                      f"vegan claim elements: {[e.id for e in v.get('vegan_els') or []]}"], citation=fx["citation"]))
    # %DV inconsistencies
    dvs = an.consts["daily_values"]
    bad, ev = [], []
    for lab, (ref, unit) in dvs.items():
        a = nfv.get(lab)
        if not a or a["dv"] is None:
            continue
        calc = a["amt"] / ref * 100
        if abs(calc - a["dv"]) > 2.0:
            bad.append((lab, a, calc))
            ev.append(f"{lab} {num(a['amt'])}{a['unit']}/{ref}{unit} = {calc:.0f}% vs printed {num(a['dv'])}%")
    if bad:
        fx = rules["noticed"]["dv_mismatch"]
        first = next((b for b in bad if b[0] == "Total Fat"), bad[0])
        d4 = _row_by_key(c.rows, "D4")
        tail = f"; values are re-derived anyway (row {d4.id})" if d4 else ""
        noticed.append(Finding(
            id=nid(), kind="noticed",
            title=fmt(fx["title"], {"fat_amt": f"{num(first[1]['amt'])}{first[1]['unit']}" if first[0] == "Total Fat" else first[0],
                                    "fat_dv": f"{num(first[1]['dv'])}%", "fat_calc": f"{first[2]:.0f}%"})
            if first[0] == "Total Fat" else
            f"Printed %DV disagree with amounts ({first[0]} {num(first[1]['amt'])}{first[1]['unit']} shown {num(first[1]['dv'])}%, computes to {first[2]:.0f}%)",
            detail=f"{len(bad)} of {sum(1 for l in dvs if nfv.get(l) and nfv[l]['dv'] is not None)} printed %DV values "
                   f"are more than 2 points away from the amount ÷ Daily Value. Pre-existing{tail}.",
            evidence=ev, citation=fx["citation"]))
    # calories vs macros
    cal, fat, carb, prot = (nfv.get(k) for k in ("Calories", "Total Fat", "Total Carbohydrate", "Protein"))
    if cal and fat and carb and prot:
        at = fat["amt"] * 9 + carb["amt"] * 4 + prot["amt"] * 4
        if abs(at - cal["amt"]) / at > 0.2:
            fx = rules["noticed"]["calories_mismatch"]
            hidden = None
            for oc in art.occluded_text:
                mm = re.search(r"(\d+(?:\.\d+)?)\s*kcal", oc.text)
                if mm:
                    hidden = mm.group(1)
            tail = (f" (the hidden per-100 g table under the US panel shows {hidden} kcal/100 g)" if hidden else "")
            noticed.append(Finding(
                id=nid(), kind="noticed",
                title=fmt(fx["title"], {"cal": num(cal["amt"], 0), "atwater": f"{at:.0f}"}),
                detail="Fat, carbohydrate and protein printed on the panel imply far more calories than declared"
                       f"{tail}. Pre-existing; flagged only.",
                evidence=[f"{num(fat['amt'])}×9 + {num(carb['amt'])}×4 + {num(prot['amt'])}×4 = {at:.0f} kcal "
                          f"vs printed {num(cal['amt'], 0)}"], citation=fx["citation"]))
    # "May contain X" where X is a US major allergen that is an actual ingredient
    al = (an.role_els("allergen") or [None])[0]
    if al and toks:
        body = re.sub(r"^.*?:\s*", "", al.text)
        items = [i.strip(" .") for i in re.split(r"May Contain", body, flags=re.I) if i.strip(" .")]
        flat: list[str] = []
        for it in items:
            flat += [p.strip(" .") for p in re.split(r"\s+or\s+|,", it, flags=re.I) if p.strip(" .")]
        names = [ing_name(t) for t in toks]
        hit = []
        for it in flat:
            if not has_word(it, an.consts["major_allergen_words"]):
                continue  # oats / gluten etc. are not US major allergens (FALCPA)
            words = [_stem(w) for w in re.findall(r"[a-z]+", it.lower()) if w not in ("nuts", "nut")]
            if words and any(all(w in n.split() or any(w == _stem(x) for x in n.split()) for w in words) for n in names):
                hit.append(it)
        if hit:
            fx = rules["noticed"]["may_contain_ingredient"]
            tree = [h for h in hit if has_word(h, TREE_NUT_WORDS)]
            parts = []
            if tree:
                parts.append("Tree Nuts (" + ", ".join(title_case(h) for h in tree) + ")")
            parts += [title_case(h) for h in hit if h not in tree]
            noticed.append(Finding(
                id=nid(), kind="noticed",
                title=fmt(fx["title"], {"items": ", ".join(title_case(h) for h in hit)}),
                detail=_norm(fmt(fx["detail"], {"contains_group": ", ".join(parts)})),
                evidence=[f"allergen element {al.id}: {al.text[:100]}…", f"ingredient names: {hit} found in list"],
                citation=fx["citation"]))
            c.finding_elements[al.id] = noticed[-1].id
    # occluded text
    for oc in art.occluded_text:
        fx = rules["noticed"]["occluded"]
        noticed.append(Finding(
            id=nid(), kind="noticed", title=fmt(fx["title"], {"panel": oc.panel}),
            detail=f"Live text exists in the PDF under the {oc.panel} but is covered by later artwork "
                   f"(hidden). It remains in the file and can surface in preflight, in text extraction, or if "
                   f"layers change; remove it. Flagged only.",
            evidence=[f"occluded_text {oc.id} on {oc.panel}, bbox {[round(x) for x in oc.bbox]}",
                      f"hidden text: {oc.text[:140]}"], citation=fx["citation"]))
    # net quantity missing from the PDP (the back-panel instance is NOT held to the PDP type size)
    pdps = [p for p in art.panels if p.is_pdp]
    nets = an.role_els("net_quantity")
    if pdps and nets and not [e for e in nets if e.panel == pdps[0].name]:
        pdp = pdps[0]
        min_in, label, area, min_pt = an.pdp_min_height(pdp)
        e = nets[0]
        panels = _join(sorted({n.panel for n in nets}))
        fx = rules["noticed"]["netqty_pdp_missing"]
        refs = " / ".join(r.id for r in c.rows if r.key.startswith("D1b")) or "the net quantity rows"
        noticed.append(Finding(
            id=nid(), kind="noticed", title=fmt(fx["title"], {"net_panels": panels}),
            detail=f"The only net quantity ('{e.text}') is printed on the {panels}; none is on the PDP. The PDP "
                   f"({area:.1f} sq in) needs it in the bottom 30 %, with the lowercase 'o' at least {label} high "
                   f"(21 CFR 101.7(e),(f),(i)); that type size governs the PDP statement, not the {panels} instance. "
                   f"Addressed by {refs}.",
            evidence=[f"net_quantity element(s) on: {panels} ({', '.join(n.id for n in nets)})",
                      f"PDP '{pdp.name}' = {area:.1f} sq in → min height {label} = {min_pt:.1f} pt of 'o' height",
                      f"no net_quantity element on '{pdp.name}'"], citation=fx["citation"]))
    # parser warnings from the artwork model
    for w in art.warnings:
        fx = rules["noticed"]["artwork_warning"]
        noticed.append(Finding(id=nid(), kind="noticed", title=fx["title"], detail=_norm(w),
                               evidence=[f"ArtworkModel.warnings: {w}"], citation=fx["citation"]))
    return conflicts, noticed


# ----------------------------------------------------------------------------- keep list
_GENERIC_REASON = "Not affected by this change request — do not alter."


def build_keep(an: _Analyzer, conflicts: list[Finding], noticed: list[Finding]) -> list[KeepItem]:
    c, art = an.c, an.art
    refs = {e for r in c.rows for e in r.element_ids}
    panels = {p.name: p.bbox for p in art.panels}
    groups: dict[tuple, dict] = {}
    for el in art.elements:
        if not el.visible or el.id in refs:
            continue
        where = el.panel
        if el.kind == "logo":
            hint = position_hint(el.bbox, panels.get(el.panel))
            where = f"{el.panel}, {hint}" if hint else el.panel
            lab = c.labels.get(el.id)
            if lab:
                key = ("logo", lab.label.lower())
                name = f"Logo/mark: {lab.label}"
                cur = lab.label
                reason = ("Regulatory / certification mark — must not change." if
                          lab.is_regulatory_or_certification_mark else "Brand asset — not affected.")
            else:
                key = ("logo", el.id)
                name = "Logo/mark (unlabelled)"
                w, h = el.bbox[2] - el.bbox[0], el.bbox[3] - el.bbox[1]
                cur = f"graphic mark {w:.0f}×{h:.0f} pt (no vision label available)"
                reason = "Brand / certification graphic — not touched by any change request."
        elif el.kind == "image":
            key = ("image", el.text)
            name = "Product photography / background image"
            cur = el.text
            reason = "Artwork image — not affected."
        elif el.kind == "barcode":
            key = ("barcode", el.id)
            name, cur, reason = "Barcode", el.text, _GENERIC_REASON
        else:
            key = ("text", _norm(el.text).lower())
            name = f"{role_label(el).capitalize()} — \"{_norm(el.text)[:70]}\""
            cur = _norm(el.text)
            reason = _GENERIC_REASON
        fid = c.finding_elements.get(el.id)
        if fid:
            reason = (f"Referenced by finding {fid} (see Conflicts / Noticed) but not changed by this brief — "
                      f"leave as is unless a question answer says otherwise.")
        g = groups.setdefault(key, {"name": name, "cur": cur, "reason": reason, "panels": [], "ids": []})
        if where not in g["panels"]:
            g["panels"].append(where)
        g["ids"].append(el.id)
    items = [KeepItem(element=g["name"], current_value=g["cur"], location=", ".join(g["panels"]),
                      reason=g["reason"]) for g in groups.values()]
    items.append(KeepItem(element="Dieline / carton structure", current_value="Existing carton dieline",
                          location="Whole carton",
                          reason="Unchanged unless the carton-capacity question (Q_CARTON) is answered 'new dieline'."
                          if "Q_CARTON" in c.questions else "Not touched by any change request."))
    return items


# ----------------------------------------------------------------------------- AI-first indirect changes
def ai_propose_impacts(an: _Analyzer) -> list[_Impact] | None:
    """Ask the model, independently of the rulebook, which knock-on changes the email implies.

    The model sees the printed elements and the requested edits only: never the rule-derived rows, so
    that agreement between the two is real evidence. None = AI unavailable."""
    c, art = an.c, an.art
    # built from the email only (never from answers), so re-running with answers reuses the same AI call
    by_change: dict[str, list[str]] = {}
    for r in c.rows:
        if r.category == "explicit":
            by_change.setdefault(r.key.split(".")[0], []).extend(r.element_ids)
    payload = {
        "elements": [{"id": e.id, "role": e.role, "panel": e.panel, "text": e.text}
                     for e in art.elements if e.visible and (e.text or e.kind == "logo")],
        "requested_changes": [{"element": ch.element, "action": ch.action, "current": ch.current_value_hint,
                               "new": ch.new_value, "email_quote": ch.source_quote,
                               "element_ids": sorted(set(by_change.get(ch.id, [])))} for ch in c.ext.changes],
    }
    res = call_structured(IMPACT_SYSTEM, json.dumps(payload, ensure_ascii=False), _ImpactsOut, effort="medium",
                          max_tokens=32000)
    return None if res is None else list(res.impacts)


def _words_hit(text: str, words: list[str]) -> bool:
    t = text.lower()
    return any(w.lower() in t for w in words)


def _first_hit(text: str, words: list[str]) -> int | None:
    """Position of the earliest keyword in `text` (None = no keyword): the earlier, the more it is the subject."""
    t = text.lower()
    pos = [t.find(w.lower()) for w in words if w.lower() in t]
    return min(pos) if pos else None


def _match_rows(imp: "_Impact", valid: list[str], derived: list[BriefRow], kw: dict) -> list[BriefRow]:
    """Rule rows an AI impact verifies. Per artwork element the AI names: every owning rule row the title
    names, else the ONE row whose keywords lead the title (else its what_to_do); rows not printed on the artwork
    (carton, records, a statement still to be added) only when their keyword is in the title."""
    words = lambda r: kw.get(r.key.split(".")[0], [])  # noqa: E731
    out: list[BriefRow] = []
    for e in valid:
        owners = [r for r in derived if e in r.element_ids and words(r)]
        named = [r for r in owners if _first_hit(imp.title, words(r)) is not None]
        if len(named) > 1:       # the title explicitly names several rows of this element: credit each
            out += [r for r in named if r not in out]
            continue
        ranked = []
        for r in owners:
            p = _first_hit(imp.title, words(r))
            if p is not None:
                ranked.append(((0, p), r))
            else:
                p = _first_hit(imp.what_to_do, words(r))
                if p is not None:
                    ranked.append(((1, p), r))
        if ranked:
            best = min(ranked, key=lambda x: x[0])[1]
            if best not in out:
                out.append(best)
    for r in derived:
        if not r.element_ids and r not in out and words(r) and _first_hit(imp.title, words(r)) is not None:
            out.append(r)
    return out


def verify_ai_impacts(an: _Analyzer, impacts: list[_Impact] | None, conflicts: list[Finding]) -> tuple[list[BriefRow], dict]:
    """Check every AI-proposed impact against the rules.

    - matches a rule-derived row  -> that row is `verified` (AI and rule agree) and carries the AI's words
    - matches a conflict finding  -> counted as verified (the rule raised it as a question)
    - restates a requested edit   -> ignored
    - invented element ids only   -> rejected
    - anything else               -> a new `ai_only` row: needs human review, confidence capped
    Rule-derived rows no AI impact matched are `rule_only` (the safety net caught what the AI missed)."""
    c = an.c
    derived = [r for r in c.rows if r.category == "derived"]
    if impacts is None:
        for r in derived:
            r.verification = "rules_mode"
        return [], {"mode": "rules-only"}
    kw = an.rules.get("ai_match", {})
    explicit_ids = {e for r in c.rows if r.category == "explicit" for e in r.element_ids}
    finding_el = c.finding_elements
    stats = {"mode": "ai", "proposed": len(impacts), "verified": 0, "matched_conflict": 0, "restated": 0,
             "rejected_invented": 0, "ai_only": 0}
    hits: dict[str, list[_Impact]] = {}
    ai_rows: list[BriefRow] = []
    covered_new: set[str] = set()
    for imp in impacts:
        if not imp.why.strip():
            continue
        given = list(imp.element_ids)
        valid = [e for e in given if e in an.els]
        if given and not valid and imp.scope == "artwork":
            stats["rejected_invented"] += 1
            continue
        matched = _match_rows(imp, valid, derived, kw)
        if matched:
            stats["verified"] += 1
            for r in matched:
                hits.setdefault(r.key, []).append(imp)
            continue
        if any(e in finding_el for e in valid):
            stats["matched_conflict"] += 1
            continue
        rest = [e for e in valid if e not in explicit_ids]
        if valid and not rest:
            stats["restated"] += 1
            continue
        target = [e for e in rest if e not in covered_new]
        if not target:
            stats["restated"] += 1
            continue
        el = an.els[target[0]]
        rects, loc = locate_element(el)
        if el.text and el.kind == "text":
            rects, loc = an.el_rects(el)
        n = len(ai_rows) + 1
        model = llm_status().get("model", "llm")
        ai_rows.append(BriefRow(
            id=f"AI{n}", key=f"AI{n}", element=imp.title or role_label(el),
            current_value=_norm(el.text) or role_label(el),
            new_value=imp.what_to_do.strip() or "TBC — review (AI-suggested)",
            location=loc, rects=[tuple(r) for r in rects], reason=imp.why.strip(),
            source=f"AI ({model}): no rule backs this suggestion", source_type="ai", category="derived",
            status="needs_input", confidence=min(float(imp.confidence), MIN_AI_CONFIDENCE_CAP),
            evidence=[f"AI referenced element {el.id} ({el.role}, {el.panel}), which exists on the artwork",
                      "No rule in the rulebook confirms it: a person must accept it before it enters the brief"],
            ai_suggested=True, element_ids=[el.id], verification="ai_only",
            plain_reason=an.rules.get("plain", {}).get("AI", ""), ai_note=imp.why.strip()))
        covered_new.update(target)
        stats["ai_only"] += 1
    for r in derived:
        found = hits.get(r.key)
        if found:
            r.verification = "verified"
            r.ai_note = found[0].why.strip()
            r.evidence.append(f"AI found this independently: “{found[0].title}: {found[0].why.strip()}”")
        else:
            r.verification = "rule_only"
            r.evidence.append("The AI did not flag this one; the rulebook caught it")
    stats["rows_verified"] = sum(1 for r in derived if r.verification == "verified")
    stats["rows_rule_only"] = sum(1 for r in derived if r.verification == "rule_only")
    return ai_rows, stats


# ----------------------------------------------------------------------------- entry point
_ROW_ORDER = ["D1b", "D1c", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D11", "D12"]
ORDER_Q = ["Q_DATE_SYRUP", "Q_CARTON", "Q_ORGANIC", "Q_SERVING", "Q_NAS", "Q_NUTRITION", "Q_FOP", "Q_NETQTY_PDP",
           "Q_VEGAN", "Q_BARCODE", "Q_SPEC_SOURCE"]
MAX_AUTO_PASSES = 4


def _row_rank(r: BriefRow) -> tuple[int, str]:
    base = r.key.split(".")[0]
    if base in _ROW_ORDER:
        return _ROW_ORDER.index(base), r.key
    return 50 + (int(base[1:]) if base[:1] == "S" and base[1:].isdigit() else 0), r.key


def _plain_for(an: _Analyzer, r: BriefRow) -> str:
    plain = an.rules.get("plain", {})
    if r.category == "explicit":
        return plain.get("explicit", "")
    base = r.key.split(".")[0]
    tmpl = plain.get(base) or plain.get(re.sub(r"\d+$", "", base)) or ""
    if tmpl:
        return fmt(tmpl, an.c.vals)
    first = re.split(r"(?<=[.!?])\s", r.reason.strip(), maxsplit=1)[0]
    return first[:200]


def _build(art, ext, spec, labels, rules, pdf_path: str, answers: dict[str, str], auto: dict[str, str]):
    """One deterministic pass with the given answers (user answers override auto ones)."""
    merged = {**auto, **answers}
    ctx = _Ctx(art=art, pdf=pdf_path, ext=ext, spec=spec, answers=merged, rules=rules, labels=labels,
               auto={k: v for k, v in auto.items() if k not in answers})
    an = _Analyzer(ctx)
    an.build_explicit()
    an.build_derived()
    an.build_unclear()
    ex = [r for r in ctx.rows if r.category == "explicit"]
    de = sorted([r for r in ctx.rows if r.category == "derived"], key=_row_rank)
    ctx.rows = ex + de
    conflicts, noticed = build_findings(an)
    return ctx, an, conflicts, noticed


def analyze(pdf_path: str | Path, email_text: str, spec_path: str | Path | None = None,
            answers: dict[str, str] | None = None, use_llm: bool = True, auto_resolve: bool = True) -> Brief:
    """Brief for an email + artwork (+ content sheet).

    auto_resolve: questions the rulebook can decide (legal requirements, the email's own words, the
    status quo) are answered with their default, so the person only sees ESSENTIAL questions. Every
    default is marked answered_by="auto" with a plain reason, and any user answer overrides it."""
    pdf_path = str(pdf_path)
    rules = load_rules()
    art = parse_artwork(pdf_path)
    ext = extract_changes(email_text, use_llm=use_llm)
    spec = parse_spec(spec_path) if spec_path else None
    labels: dict[str, vision.LogoLabel] = {}
    if use_llm:
        try:
            labels = {k: lab for k, lab in vision.label_logos_full(pdf_path, art).items()
                      if lab.confidence >= vision.MIN_LABEL_CONFIDENCE}
        except Exception:  # pragma: no cover - vision is strictly additive
            labels = {}
    user = {k: v for k, v in (answers or {}).items() if v}

    # apply rulebook defaults until they are stable (a default can make another question appear)
    auto: dict[str, str] = {}
    auto_why: dict[str, str] = {}
    for _ in range(MAX_AUTO_PASSES):
        ctx, an, conflicts, noticed = _build(art, ext, spec, labels, rules, pdf_path, user, auto)
        if not auto_resolve:
            break
        nxt, why = {}, {}
        for qid in ctx.questions:
            if qid in user:
                continue
            d = an.default_answer(qid)
            if d:
                nxt[qid], why[qid] = d
        auto_why = why
        if nxt == auto:
            break
        auto = nxt
    auto = {k: v for k, v in auto.items() if k in ctx.questions}

    rows = ctx.rows
    for r in rows:
        r.plain_reason = r.plain_reason or _plain_for(an, r)
        # an answer that came from a default is labelled as such, never as the user's
        for q in r.question_ids:
            if q in auto and r.source == f"User answer: {_clean_answer(auto[q])}":
                r.source = f"Auto-resolved: {_clean_answer(auto[q])}"
                r.source_type = "auto"

    # AI proposes the indirect changes on its own; the rules verify each one
    ai_stats: dict = {"mode": "rules-only"}
    ai_rows: list[BriefRow] = []
    impacts = ai_propose_impacts(an) if use_llm else None
    ai_rows, ai_stats = verify_ai_impacts(an, impacts, conflicts)
    rows = rows + ai_rows
    for i, r in enumerate(rows, 1):
        r.id = f"R{i}"
    ctx.rows = rows

    questions = list(ctx.questions.values())
    questions.sort(key=lambda q: ORDER_Q.index(q.id) if q.id in ORDER_Q else 99)
    qids = {q.id for q in questions}
    for f in conflicts + noticed:
        if f.question_id and f.question_id not in qids:
            an.ask(f.question_id, "")
            questions.append(ctx.questions[f.question_id])
            qids.add(f.question_id)
    for q in questions:
        q.affects = [r.id for r in rows if q.id in r.question_ids]
        if q.id in user:
            q.answer, q.answered_by = user[q.id], "user"
        elif q.id in auto:
            q.answer, q.answered_by = auto[q.id], "auto"
            q.auto_reason = auto_why.get(q.id, "")
        else:
            q.answer, q.answered_by = None, None
        q.essential = an.default_answer(q.id) is None
    # essential questions first, then the rest in rulebook order
    questions.sort(key=lambda q: (not q.essential, ORDER_Q.index(q.id) if q.id in ORDER_Q else 99))

    keep = build_keep(an, conflicts, noticed)
    try:
        st = llm_status() if use_llm else {"mode": "off", "model": None}
    except Exception:  # pragma: no cover
        st = {"mode": "unavailable", "model": None}
    llm_used = impacts is not None or bool(labels) or ext.extractor == "llm"
    brief = Brief(
        rows=rows, questions=questions, conflicts=conflicts, noticed=noticed, do_not_change=keep,
        related_documents=list(ctx.vals.get("related_documents", [])),
        meta={"llm_mode": "llm" if llm_used else "rules-only", "llm_status": st.get("mode"),
              "model": st.get("model") if llm_used else None, "extractor": ext.extractor,
              "inputs": {"artwork": pdf_path, "content_sheet": str(spec_path) if spec_path else None,
                         "email_chars": len(email_text)},
              "unclear_points": ext.unclear_points, "answers": dict(user),
              "auto_answers": {k: _clean_answer(v) for k, v in auto.items()},
              "auto_resolve": auto_resolve, "ai_impacts": ai_stats,
              "no_change_recognised": NO_CHANGE_FLAG in ext.unclear_points,
              "artwork_warnings": list(art.warnings),
              "ungrounded_changes": [c_.id for c_ in ext.changes if not c_.value_grounded],
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return brief


# ----------------------------------------------------------------------------- CLI
def _cell(s: str) -> str:
    return _norm(str(s)).replace("|", "\\|")


def render_markdown(b: Brief) -> str:
    out: list[str] = []
    out.append(f"## Questions ({len(b.questions)})")
    for q in b.questions:
        out.append(f"- **{q.id}** {q.text}\n  - why: {q.why}\n  - options: {q.options}"
                   f"{' (+ free text)' if q.allow_free_text else ''}\n  - affects: {q.affects}"
                   f"{'  | ANSWER (' + (q.answered_by or '?') + '): ' + q.answer if q.answer else ''}"
                   f"{'' if q.essential else '  | default available'}")
    out.append(f"\n## Rows ({len(b.rows)})\n")
    out.append("| # | Element | Current value on artwork | New value | Location on artwork | Reason for change | Source |")
    out.append("|---|---|---|---|---|---|---|")
    for r in b.rows:
        flag = "" if r.status == "proposed" else f" **[{r.status.upper()}]**"
        if r.compliance_risk:
            flag += " **[COMPLIANCE RISK]**"
        out.append(f"| {r.id} | {_cell(r.element)}{flag} | {_cell(r.current_value)} | {_cell(r.new_value)} | "
                   f"{_cell(r.location)} | {_cell(r.reason)} | {_cell(r.source)} |")
    out.append(f"\n## Conflicts ({len(b.conflicts)})")
    for f in b.conflicts:
        out.append(f"- **{f.id}** {f.title} — {f.detail}  [{f.citation}] (question: {f.question_id})")
    out.append(f"\n## Noticed — out of scope ({len(b.noticed)})")
    for f in b.noticed:
        out.append(f"- **{f.id}** {f.title} — {f.detail}  [{f.citation}]")
    out.append(f"\n## Do not change ({len(b.do_not_change)})")
    for k in b.do_not_change:
        out.append(f"- {k.element} — {k.location}: {k.reason}")
    out.append(f"\n## Related documents ({len(b.related_documents)})")
    out += [f"- {d}" for d in b.related_documents]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Artwork change request -> revision brief")
    ap.add_argument("--pdf", default=str(ROOT / "inputs" / "artwork.pdf"))
    ap.add_argument("--email", default=str(ROOT / "inputs" / "email.txt"))
    ap.add_argument("--spec", default=str(ROOT / "inputs" / "content_sheet.xlsx"))
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-auto", action="store_true", help="do not apply rulebook defaults to questions")
    ap.add_argument("--answers", help="JSON file: {question_id: answer}")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "brief.json"))
    a = ap.parse_args(argv)
    answers = json.loads(Path(a.answers).read_text()) if a.answers else None
    spec = None if a.no_spec or not Path(a.spec).exists() else a.spec
    brief = analyze(a.pdf, Path(a.email).read_text(encoding="utf-8"), spec, answers, use_llm=not a.no_llm,
                    auto_resolve=not a.no_auto)
    print(render_markdown(brief))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    ess = [q.id for q in brief.questions if q.essential and not q.answer]
    print(f"\nwrote {a.out}  (llm: {brief.meta['llm_mode']}; essential open: {ess}; "
          f"auto-resolved: {sorted(brief.meta.get('auto_answers', {}))}; AI: {brief.meta.get('ai_impacts')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
