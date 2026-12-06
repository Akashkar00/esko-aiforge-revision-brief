"""Score the produced brief against evals/expected_brief.yaml (the independent answer key).

Matching (stricter than the YAML header's original description):
  * explicit / derived keys match a row on keywords found in the row's ELEMENT or CURRENT VALUE
    (separately; reason / source text is never searched, so keyword dumps in prose do not count);
    `panel` must be in the row's location, `new_contains_any` in its new value, `cite_any` in its
    source / reason / evidence, and the REFERENCE VALUES must hold (net quantity declaration, servings
    7 and 10, PDP row on the Front panel, barcode HOLD, 3/16 in minimum height).
  * a row only counts when it is GROUNDED in the artwork: its element ids exist and its rects lie
    inside those elements, or its current value is found on the artwork at its rects. Rows about
    non-artwork things (D1 PDP placement that adds a new statement, D10 carton, D11 content sheet)
    need no rects.
  * conflicts / noticed must cite real artwork evidence (an element id or a find_text query that
    really finds something) and conflicts must carry a question_id; keep items must show text that
    is really on the artwork (logos: a real panel that has a logo).
  * one-to-one: a produced item satisfies at most one key.
  * any produced row that touches a do-not-change element is an ERROR.
  * a junk keyword-dump brief is scored with the same rules and must stay below 40 %.
  * alt-case emails (evals/alt_cases.py) must come out clean.
  * detection is scored with auto_resolve=False (every question open), so a default cannot hide a miss;
    a second run checks what the person actually sees with the rulebook defaults on (auto_checks).

Usage: uv run python evals/run_eval.py [--llm]      exit 1 on any failed requirement
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import yaml

os.environ.setdefault("ESKO_LLM_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from app.artwork import find_text_ex, parse_artwork  # noqa: E402
from app.impact import analyze  # noqa: E402
from app.models_artwork import ArtworkModel  # noqa: E402
from app.models_brief import Brief, BriefRow, Finding, KeepItem, Question  # noqa: E402

TARGETS = {"explicit": 5, "derived": 10, "conflicts": 3, "keep": 10, "noticed": 3}
CATS = ("explicit", "derived", "conflicts", "keep", "noticed")
JUNK_MAX = 0.40
NON_ARTWORK_DERIVED = {"D1", "D10", "D11"}  # PDP add-row, carton, content sheet: no rects required
STRICT_KEEP_ROLES = {"allergen", "storage", "producer", "brand", "product_name", "tagline"}


# ----------------------------------------------------------------------------- artwork grounding
class ArtIndex:
    def __init__(self, art: ArtworkModel):
        self.art = art
        self.els = {e.id: e for e in art.elements}
        self.els.update({e.id: e for e in art.occluded_text})
        self.panels = {p.name for p in art.panels}
        self._cache: dict[str, list] = {}

    def hits(self, text: str) -> list[tuple]:
        text = (text or "").strip().rstrip("…").strip()
        if len(text) < 2:
            return []
        if text not in self._cache:
            self._cache[text] = [tuple(h["bbox"]) for h in find_text_ex(self.art, text)]
        return self._cache[text]


def _overlap(a, b) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0


def _inside(r, box, tol: float = 3.0) -> bool:
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    return box[0] - tol <= cx <= box[2] + tol and box[1] - tol <= cy <= box[3] + tol


def row_grounded(r: BriefRow, idx: ArtIndex, nonart_ok: bool = False) -> bool:
    if r.element_ids:
        if not all(i in idx.els for i in r.element_ids):
            return False
        boxes = [idx.els[i].bbox for i in r.element_ids]
        return all(any(_inside(rc, b) for b in boxes) for rc in r.rects)
    if r.rects and r.current_value and r.current_value != "—":
        hs = idx.hits(r.current_value)
        return any(_overlap(rc, h) for rc in r.rects for h in hs)
    return nonart_ok


def finding_grounded(f: Finding, idx: ArtIndex) -> bool:
    for ev in f.evidence:
        for m in re.finditer(r"\b(?:el|oc)_\d+\b", ev):
            if m.group(0) in idx.els:
                return True
        for m in re.finditer(r"find_text\('(.+?)'\)", ev):
            if idx.hits(m.group(1)):
                return True
    return False


def keep_grounded(k: KeepItem, key: dict, idx: ArtIndex) -> bool:
    if idx.hits(k.current_value):
        return True
    if "logo" in " ".join(key.get("match_any", [])).lower():  # graphic marks have no text to find
        panels = {p for p in idx.panels if p in k.location}
        return bool(panels) and any(e.kind == "logo" and e.panel in panels for e in idx.art.elements)
    return False


# ----------------------------------------------------------------------------- matching
def _any(text: str, kws: list[str]) -> list[str]:
    low = text.lower()
    return [k for k in kws if k.lower() in low]


def _match(keys: list[dict], items: list[dict]) -> dict[str, str | None]:
    """One-to-one bipartite matching (Kuhn). items: [{'name', 'ok': fn(key)->bool}]."""
    cand = {i: [j for j, it in enumerate(items) if it["ok"](k)] for i, k in enumerate(keys)}
    owner: dict[int, int] = {}

    def try_k(i: int, seen: set[int]) -> bool:
        for j in cand[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or try_k(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(keys)):
        try_k(i, set())
    res: dict[int, str | None] = {i: None for i in range(len(keys))}
    for j, i in owner.items():
        res[i] = items[j]["name"]
    return {str(keys[i].get("id", f"#{i + 1}")): v for i, v in res.items()}


def _ref_checks(ref: dict) -> dict:
    """Values to verify, derived from the YAML `reference:` block."""
    out: dict = {}
    m = re.search(r"NET WT\s+(\d+(?:\.\d+)?\s*OZ)\s*\((\d+\s*LB\s+\d+(?:\.\d+)?\s*OZ)\)", ref.get("net_qty_proposal", ""), re.I)
    out["net_tokens"] = [m.group(1), m.group(2)] if m else []
    out["servings"] = [str(ref["servings_if_85g"]), str(ref["servings_if_racc_60g"])] if "servings_if_85g" in ref else []
    out["pdp_area"] = float(ref["pdp_area_sq_in"]) if "pdp_area_sq_in" in ref else None
    h = ref.get("net_qty_min_height_in")
    out["min_height"] = ["3/16", str(h)] if h else []
    return out


def row_value_ok(key_id: str, r: BriefRow, ref: dict) -> bool:
    if key_id == "E1":
        return all(t.lower() in r.new_value.lower() for t in ref["net_tokens"])
    if key_id == "E5":
        return r.status == "hold"
    if key_id == "D1":
        ok = "front" in r.location.lower()
        if ref["min_height"]:
            ok = ok and any(t in r.new_value for t in ref["min_height"])
        return ok
    if key_id == "D2":
        return all(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", r.new_value) for n in ref["servings"])
    return True


def evaluate(brief: Brief, key: dict, art: ArtworkModel | ArtIndex) -> dict[str, dict]:
    idx = art if isinstance(art, ArtIndex) else ArtIndex(art)
    ref = _ref_checks(key.get("reference", {}))
    out: dict[str, dict] = {}
    q_ids = {q.id for q in brief.questions}

    def row_items(cat: str) -> list[dict]:
        items = []
        for r in brief.rows:
            if r.category != cat:
                continue

            def ok(k, r=r):
                kid = str(k.get("id", ""))
                if not (_any(r.element, k.get("match_any", [])) or _any(r.current_value, k.get("match_any", []))):
                    return False
                if k.get("panel") and k["panel"].lower() not in r.location.lower():
                    return False
                if k.get("new_contains_any") and not _any(r.new_value, k["new_contains_any"]):
                    return False
                if k.get("cite_any") and not _any(" ".join([r.source, r.reason, *r.evidence]), k["cite_any"]):
                    return False
                if not row_grounded(r, idx, nonart_ok=(cat == "derived" and kid in NON_ARTWORK_DERIVED)):
                    return False
                return row_value_ok(kid, r, ref)
            items.append({"name": f"{r.id} {r.element}", "ok": ok, "row": r})
        return items

    for cat in ("explicit", "derived"):
        items = row_items(cat)
        out[cat] = {"keys": key[cat], "match": _match(key[cat], items), "items": items}

    items = []
    for f in brief.conflicts:
        text = " ".join([f.title, f.detail])
        items.append({"name": f"{f.id} {f.title}", "f": f, "ok": lambda k, text=text, f=f: bool(
            _any(text, k["match_any"])) and bool(f.question_id) and f.question_id in q_ids and finding_grounded(f, idx)})
    out["conflicts"] = {"keys": key["conflicts"], "match": _match(key["conflicts"], items), "items": items}

    items = []
    keep_keys = [{"id": f"K{i + 1}", **k} for i, k in enumerate(key["keep"])]
    for k_ in brief.do_not_change:
        text = " ".join([k_.element, k_.current_value])
        items.append({"name": k_.element, "ok": lambda k, text=text, k_=k_: bool(_any(text, k["match_any"])) and
                      keep_grounded(k_, k, idx)})
    out["keep"] = {"keys": keep_keys, "match": _match(keep_keys, items), "items": items}

    items = []
    n_keys = [{"id": f"N{i + 1}", **k} for i, k in enumerate(key["noticed"])]
    for f in brief.noticed:
        text = " ".join([f.title, f.detail, *f.evidence])
        items.append({"name": f"{f.id} {f.title}", "ok": lambda k, text=text, f=f: bool(_any(text, k["match_any"])) and
                      finding_grounded(f, idx)})
    out["noticed"] = {"keys": n_keys, "match": _match(n_keys, items), "items": items}
    out["_ref"] = ref
    out["_idx"] = idx
    return out


# ----------------------------------------------------------------------------- extra checks
def value_checks(brief: Brief, res: dict) -> list[tuple[str, bool, str]]:
    """Reference-value checks on the rows that satisfied the keys (each must pass)."""
    ref = res["_ref"]
    by_name = {it["name"]: it["row"] for cat in ("explicit", "derived") for it in res[cat]["items"]}

    def row_for(cat: str, kid: str) -> BriefRow | None:
        name = res[cat]["match"].get(kid)
        return by_name.get(name) if name else None

    out: list[tuple[str, bool, str]] = []
    e1, e5, d1, d2 = row_for("explicit", "E1"), row_for("explicit", "E5"), row_for("derived", "D1"), \
        row_for("derived", "D2")
    out.append((f"net qty row new value contains {ref['net_tokens']}",
                bool(e1 and all(t.lower() in e1.new_value.lower() for t in ref["net_tokens"])),
                e1.new_value if e1 else "no E1 row"))
    out.append(("servings row mentions " + " and ".join(ref["servings"]),
                bool(d2 and all(re.search(rf"(?<![\d.]){n}(?![\d])", d2.new_value) for n in ref["servings"])),
                d2.new_value[:80] if d2 else "no D2 row"))
    out.append(("PDP row location contains 'Front'", bool(d1 and "front" in d1.location.lower()),
                d1.location if d1 else "no D1 row"))
    out.append(("barcode row status == hold", bool(e5 and e5.status == "hold"), e5.status if e5 else "no E5 row"))
    areas = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*sq in", " ".join(d1.evidence + [d1.reason])) ] if d1 else []
    out.append((f"PDP area ~ {ref['pdp_area']} sq in (±0.5)", bool(ref["pdp_area"] and any(abs(a - ref["pdp_area"]) <= 0.5 for a in areas)),
                str(areas)))
    out.append(("PDP row states the 3/16 in minimum height", bool(d1 and any(t in d1.new_value for t in ref["min_height"])),
                ""))
    bad_conf = [m for m, it in ((m, next((i for i in res["conflicts"]["items"] if i["name"] == m), None))
                                for m in res["conflicts"]["match"].values() if m) if it is None or not it["f"].question_id]
    out.append(("every matched conflict carries a question_id", not bad_conf, str(bad_conf)))
    return out


def keep_violations(brief: Brief, key: dict, idx: ArtIndex) -> list[str]:
    """Rows whose element ids touch a do-not-change element."""
    errs = []
    for r in brief.rows:
        for eid in r.element_ids:
            el = idx.els.get(eid)
            if el is None or el.kind != "text":
                continue
            low = el.text.lower()
            for k in key["keep"]:
                for kw in k["match_any"]:
                    if kw.lower() in low and (el.role in STRICT_KEEP_ROLES or len(kw) / max(len(low), 1) >= 0.3):
                        errs.append(f"{r.id} {r.element} touches do-not-change element {eid} ('{el.text[:40]}', "
                                    f"key '{kw}')")
                        break
    return errs


def junk_brief(key: dict) -> Brief:
    """What the old matcher rewarded: rows stuffed with every keyword, plausible rects and locations."""
    kws: list[str] = []
    for cat in ("explicit", "derived", "conflicts", "keep", "noticed"):
        for k in key[cat]:
            for f in ("match_any", "new_contains_any", "cite_any"):
                kws += k.get(f, [])
            if k.get("panel"):
                kws.append(k["panel"])
    ref = key.get("reference", {})
    dump = " ".join(dict.fromkeys(kws + [str(ref.get("net_qty_proposal", "")), "7", "10", "3/16", "Front"]))
    rows = []
    for i in range(16):
        rows.append(BriefRow(
            id=f"R{i + 1}", key=f"J{i + 1}", element=dump, current_value=dump, new_value=dump + " 600",
            location="Back panel — Front panel (PDP)", rects=[(100.0, 500.0, 150.0, 520.0)], reason=dump,
            source=dump, source_type="rule", category="explicit" if i < 5 else "derived", status="hold",
            confidence=0.9, question_ids=["Q_J"], evidence=[dump], element_ids=[]))
    confl = [Finding(id=f"C{i + 1}", kind="conflict", title=dump, detail=dump, evidence=[dump, "find_text('x') → 1 rect"],
                     question_id="Q_J") for i in range(8)]
    noticed = [Finding(id=f"N{i + 1}", kind="noticed", title=dump, detail=dump, evidence=[dump]) for i in range(8)]
    keep = [KeepItem(element=dump, current_value=dump, location="Back panel", reason=dump) for _ in range(14)]
    return Brief(rows=rows, questions=[Question(id="Q_J", text="?", why="?")], conflicts=confl, noticed=noticed,
                 do_not_change=keep)


def auto_checks(argv: list[str]) -> list[tuple[str, bool, str]]:
    """The default product behaviour: rulebook defaults answer every non-essential question."""
    import alt_cases

    pdf, spec = ROOT / "inputs" / "artwork.pdf", ROOT / "inputs" / "content_sheet.xlsx"
    email = (ROOT / "inputs" / "email.txt").read_text(encoding="utf-8")
    b = analyze(pdf, email, spec, use_llm="--llm" in argv)
    raw = analyze(pdf, email, spec, use_llm=False, auto_resolve=False)
    ess = [q for q in b.questions if q.essential and not q.answer]
    auto = [q for q in b.questions if q.answered_by == "auto"]
    rows = {r.key: r for r in b.rows}
    ready = [r for r in b.rows if r.status == "proposed"]
    out: list[tuple[str, bool, str]] = []
    out.append((f"essential open questions <= 3 (raw state asks {len(raw.questions)})", len(ess) <= 3,
                str([q.id for q in ess])))
    out.append(("every essential question has no rulebook default and every auto answer has a reason",
                all(q.essential for q in ess) and all(q.auto_reason.strip() for q in auto),
                str([q.id for q in auto if not q.auto_reason.strip()])))
    out.append(("no default keeps a non-compliant state (no row carries a compliance risk)",
                not any(r.compliance_risk for r in b.rows), str([r.id for r in b.rows if r.compliance_risk])))
    out.append(("the barcode stays HOLD under the defaults", bool(rows.get("E5") and rows["E5"].status == "hold"), ""))
    auto_ids = {q.id for q in auto}
    lab = [r.id for r in b.rows if r.source_type == "auto" and not (set(r.question_ids) & auto_ids)]
    out.append(("rows sourced 'Auto-resolved' map to an auto-answered question; none claims 'User answer'",
                not lab and not any(r.source.startswith("User answer") for r in b.rows), str(lab)))
    out.append((f"more rows ready to send than in the raw state ({len(ready)} vs "
                f"{sum(1 for r in raw.rows if r.status == 'proposed')})",
                len(ready) > sum(1 for r in raw.rows if r.status == "proposed"), ""))
    over = analyze(pdf, email, spec, use_llm=False,
                   answers={"Q_SERVING": next(o for o in next(q for q in raw.questions if q.id == "Q_SERVING").options
                                              if "keep current" in o)})
    q_s = next(q for q in over.questions if q.id == "Q_SERVING")
    d2 = next(r for r in over.rows if r.key == "D2")
    out.append(("a user answer overrides the default (serving 85 g -> 'about 7')",
                q_s.answered_by == "user" and "about 7" in d2.new_value, d2.new_value))
    leak = re.compile(r"\{[a-z_]+\}")
    bad = [f"{r.id}:{r.plain_reason}" for r in b.rows if not r.plain_reason or leak.search(r.plain_reason)]
    bad += [q.id for q in b.questions if leak.search(q.auto_reason)]
    for em in (alt_cases.EMAIL_A, alt_cases.EMAIL_B):
        ba = analyze(pdf, em, spec, use_llm=False)
        bad += [f"alt:{r.id}" for r in ba.rows if not r.plain_reason or leak.search(r.plain_reason)]
        bad += [f"alt:{q.id}" for q in ba.questions if leak.search(q.auto_reason)]
        bad += [f"alt:{q.id}:{q.auto_reason[:50]}" for q in ba.questions
                if re.search(r"date syrup|(?<![\d.])600(?![\d])", q.auto_reason, re.I)]
    out.append(("plain reasons and default reasons are filled, with no {placeholder} or sample-value leaks "
                "(sample + both alt emails)", not bad, str(bad[:6])))
    return out


def score(res: dict) -> tuple[int, int]:
    hit = sum(1 for c in CATS for v in res[c]["match"].values() if v)
    tot = sum(len(res[c]["keys"]) for c in CATS)
    return hit, tot


# ----------------------------------------------------------------------------- report
def report(res: dict, brief: Brief, extras: dict) -> tuple[str, bool]:
    lines = ["# Eval report: produced brief vs expected_brief.yaml (strict matcher)", "",
             f"Mode: {brief.meta.get('llm_mode')} | rows: {len(brief.rows)} | conflicts: {len(brief.conflicts)} | "
             f"noticed: {len(brief.noticed)} | keep: {len(brief.do_not_change)} | questions: {len(brief.questions)} "
             "(detection run: defaults off)",
             "", "| Category | Recall | Target | Missed |", "|---|---|---|---|"]
    ok = True
    for cat in CATS:
        keys, m = res[cat]["keys"], res[cat]["match"]
        hit = sum(1 for v in m.values() if v)
        missed = [k for k, v in m.items() if not v]
        tgt = TARGETS[cat]
        flag = "" if hit >= tgt else " (BELOW TARGET)"
        lines.append(f"| {cat} | {hit}/{len(keys)}{flag} | {tgt}/{len(keys)} | {', '.join(missed) or '—'} |")
        if hit < tgt:
            ok = False
    hit, tot = score(res)
    lines += ["", f"Overall: {hit}/{tot} keys = {hit / tot:.0%}", "", "## Reference value checks"]
    for desc, passed, detail in extras["values"]:
        lines.append(f"- [{'x' if passed else ' '}] {desc}" + (f"  ({detail})" if not passed and detail else ""))
        ok &= passed
    lines += ["", "## Do-not-change violations (rows touching a keep element)"]
    lines += [f"- ERROR: {e}" for e in extras["violations"]] or ["- none"]
    ok &= not extras["violations"]
    jh, jt = extras["junk"]
    lines += ["", "## Junk-brief self-test (16 keyword-dump rows, same matcher)",
              f"- junk scores {jh}/{jt} = {jh / jt:.0%} (must be < {JUNK_MAX:.0%}) -> "
              f"{'ok' if jh / jt < JUNK_MAX else 'FAIL: matcher is gameable'}"]
    ok &= jh / jt < JUNK_MAX
    lines += ["", "## Defaults on: what the person sees (auto_resolve=True)"]
    for desc, passed, detail in extras["auto"]:
        lines.append(f"- [{'x' if passed else ' '}] {desc}" + (f"  ({detail})" if not passed and detail else ""))
        ok &= passed
    lines += ["", extras["alt_text"]]
    ok &= extras["alt_ok"]
    lines += ["", "## Matches (key -> produced item)"]
    for cat in CATS:
        lines.append(f"\n### {cat}")
        for k, v in res[cat]["match"].items():
            lines.append(f"- {k}: {v or '**MISSED**'}")
    return "\n".join(lines), ok


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    import alt_cases

    key = yaml.safe_load((ROOT / "evals" / "expected_brief.yaml").read_text(encoding="utf-8"))
    brief = analyze(ROOT / "inputs" / "artwork.pdf", (ROOT / "inputs" / "email.txt").read_text(encoding="utf-8"),
                    ROOT / "inputs" / "content_sheet.xlsx", use_llm="--llm" in argv, auto_resolve=False)
    idx = ArtIndex(parse_artwork(ROOT / "inputs" / "artwork.pdf"))
    res = evaluate(brief, key, idx)
    junk_res = evaluate(junk_brief(key), key, idx)
    alt = alt_cases.run_alt_cases()
    extras = {"values": value_checks(brief, res), "violations": keep_violations(brief, key, idx),
              "junk": score(junk_res), "alt_text": alt_cases.format_results(alt),
              "alt_ok": all(a["ok"] for a in alt), "auto": auto_checks(argv)}
    text, ok = report(res, brief, extras)
    print(text)
    out = ROOT / "outputs" / "eval_report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
