"""Alternative-email robustness cases for the impact engine (rules-only, offline).

The sample pipeline must not leak sample values (600 g, date syrup, sunflower oil, honey) into a brief
built from a DIFFERENT email, must treat removals as removals, must not trust the parser's
current value blindly, and must raise (not obey) a "keep the barcode" instruction that contradicts
the GS1 net-content rule.

Run: uv run python evals/alt_cases.py      (exit 1 on any failed check)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("ESKO_LLM_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.impact import analyze  # noqa: E402
from app.models_brief import Brief  # noqa: E402

PDF = ROOT / "inputs" / "artwork.pdf"
SPEC = ROOT / "inputs" / "content_sheet.xlsx"

EMAIL_A = "Please switch the pack to 750g and drop the coconut sugar; keep the barcode as is."
EMAIL_B = "We are replacing the sunflower seeds with pumpkin seeds."


def brief_texts(b: Brief) -> list[str]:
    """Every human-readable string of a brief (what a reader could see)."""
    out: list[str] = []
    for r in b.rows:
        out += [r.element, r.current_value, r.new_value, r.location, r.reason, r.source, *r.evidence]
        if r.compliance_risk:
            out.append(r.compliance_risk)
    for q in b.questions:
        out += [q.text, q.why, *q.options]
    for f in b.conflicts + b.noticed:
        out += [f.title, f.detail, *f.evidence, f.citation or ""]
    for k in b.do_not_change:
        out += [k.element, k.current_value, k.location, k.reason]
    out += b.related_documents
    return out


def leaks(b: Brief, patterns: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for t in brief_texts(b):
        for p in patterns:
            if re.search(p, t, re.I):
                found.setdefault(p, []).append(t[:120])
    return found


def case_a(b: Brief) -> list[tuple[str, bool, str]]:
    rows = {r.key: r for r in b.rows}
    net = next((r for r in b.rows if r.element == "Net quantity"), None)
    coco = next((r for r in b.rows if r.current_value == "Coconut Sugar"), None)
    gtin = next((r for r in b.rows if r.element.startswith("Barcode")), None)
    lk = leaks(b, [r"(?<![\d.])600(?![\d])", r"date syrup", r"honey is replaced", r"sunflower oil",
                   r"(?-i:\bNone\b)", r"\(TBC%\)", r"\{[a-z_]+\}"])
    d6 = next((r for r in b.rows if r.key == "D6"), None)
    d5 = next((r for r in b.rows if r.key == "D5"), None)
    qids = {q.id for q in b.questions}
    full = next((e for e in (coco.evidence if coco else []) if e.startswith("full new ingredient statement")), "")
    return [
        ("no sample-value leaks (600 / date syrup / honey is replaced / sunflower oil / None / (TBC%) / {placeholder})",
         not lk, str({k: v[:2] for k, v in lk.items()}) if lk else ""),
        ("net qty row shows 750g + '26.45 OZ (1 LB 10.45 OZ)'",
         bool(net and "750g" in net.new_value and "26.45 OZ (1 LB 10.45 OZ)" in net.new_value),
         net.new_value if net else "no net row"),
        ("coconut sugar is a removal row (not a replacement) and gone from the new list",
         bool(coco and coco.new_value.startswith("Remove") and full and "Coconut Sugar" not in full),
         (coco.new_value if coco else "no row")[:100]),
        # the email says keep the barcode, the GS1 rule needs a new GTIN: the rule must not silently win
        # (it used to be auto-HOLD); the row waits for an essential decision and is never 'ready'
        ("net content change vs 'keep the barcode' => derived GTIN row waits on Q_BARCODE (no silent HOLD)",
         bool(gtin and gtin.category == "derived" and gtin.status == "needs_input" and "GTIN" in gtin.new_value
              and "Q_BARCODE" in gtin.question_ids
              and any(q.id == "Q_BARCODE" and q.essential and not q.answer for q in b.questions)),
         gtin.new_value[:80] if gtin else "no barcode row"),
        ("conflict raised about keeping the barcode (with question)",
         any("keep the barcode" in (f.title + f.detail) and f.question_id == "Q_BARCODE" for f in b.conflicts), ""),
        ("no 'new sugar' logic for a removal (D5 does not claim an added sugar)",
         bool(d5 and "counts as added sugar" not in d5.reason), d5.reason[:100] if d5 else "no D5"),
        ("NAS still judged on the REMAINING sugars (honey / ginger sugar, not coconut)",
         bool(d6 and "Honey" in d6.reason and "Coconut" not in d6.reason), d6.reason[:140] if d6 else "no D6"),
        ("no organic / date-syrup-position questions without an added ingredient",
         not ({"Q_ORGANIC", "Q_DATE_SYRUP"} & qids), str(sorted(qids))),
        ("PDP row carries the 750 g declaration",
         bool(rows.get("D1b") and "26.45 OZ (1 LB 10.45 OZ) 750g" in rows["D1b"].new_value), ""),
        ("D4 still fires for the removal", "D4" in rows, ""),
    ]


def case_b(b: Brief) -> list[tuple[str, bool, str]]:
    r1 = b.rows[0] if b.rows else None
    ing_text = ""
    if r1 and r1.element_ids:
        from app.artwork import parse_artwork
        art = parse_artwork(PDF)
        ing_text = next((e.text for e in art.elements if e.id == r1.element_ids[0]), "")
    lk = leaks(b, [r"date syrup", r"(?<![\d.])600(?![\d])", r"\{[a-z_]+\}"])
    return [
        ("current value is the located span 'Sunflower Seeds', not the whole ingredient list",
         bool(r1 and r1.current_value == "Sunflower Seeds" and r1.current_value != ing_text), r1.current_value[:80] if r1 else ""),
        ("duplicate-ingredient question raised", any(q.id.startswith("Q_ING_DUP") for q in b.questions), ""),
        ("the row waits for the answer (needs_input) and does not edit the list",
         bool(r1 and r1.status == "needs_input" and r1.new_value.startswith("TBC")), r1.new_value[:100] if r1 else ""),
        ("duplicate conflict recorded with its question",
         any("twice" in f.title and (f.question_id or "").startswith("Q_ING_DUP") for f in b.conflicts), ""),
        ("no sample-value leaks", not lk, str(lk)),
    ]


def run_alt_cases() -> list[dict]:
    res = []
    for name, email, fn in (("a: switch pack to 750g + drop coconut sugar + keep barcode", EMAIL_A, case_a),
                            ("b: replace sunflower seeds with pumpkin seeds", EMAIL_B, case_b)):
        b = analyze(PDF, email, SPEC, use_llm=False, auto_resolve=False)  # raw state: nothing answered
        checks = fn(b)
        res.append({"name": name, "email": email, "checks": checks, "ok": all(c[1] for c in checks), "brief": b})
    return res


def format_results(res: list[dict]) -> str:
    lines = ["## Alt cases"]
    for r in res:
        lines.append(f"\n### {r['name']}  ->  {'PASS' if r['ok'] else 'FAIL'}\nemail: \"{r['email']}\"")
        for desc, ok, detail in r["checks"]:
            lines.append(f"- [{'x' if ok else ' '}] {desc}" + (f"  ({detail})" if (detail and not ok) else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_alt_cases()
    print(format_results(results))
    sys.exit(0 if all(r["ok"] for r in results) else 1)
