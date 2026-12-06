"""Score the pipeline on unseen packaging designs (evals/unseen_cases.yaml).

    uv run python evals/run_unseen.py            # rules-only (deterministic, offline)
    uv run python evals/run_unseen.py --llm      # with Gemini (live or cached)
    uv run python evals/run_unseen.py --json out.json

Imports `app` from the current working directory, so running it from another checkout (for a
before/after comparison) scores that checkout's code against the same cases.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, os.getcwd())
from app.impact import analyze  # noqa: E402

CASES = Path(__file__).resolve().parent / "unseen_cases.yaml"
ROOT = Path(__file__).resolve().parent.parent


def _lc(s) -> str:
    return (s or "").lower()


def _panel(loc: str) -> str:
    return loc.split(" — ")[0]


def row_matches(r, m: dict) -> bool:
    if "category" in m and r.category != m["category"]:
        return False
    if "current_has" in m and _lc(m["current_has"]) not in _lc(r.current_value) + " " + _lc(r.element):
        return False
    if "new_has" in m and _lc(m["new_has"]) not in _lc(r.new_value):
        return False
    if "new_lacks" in m and _lc(m["new_lacks"]) in _lc(r.new_value):
        return False
    if "status_in" in m and r.status not in m["status_in"]:
        return False
    if m.get("located") and not r.rects:
        return False
    if "panel_has" in m and _lc(m["panel_has"]) not in _lc(_panel(r.location)):
        return False
    if "tier_in" in m and getattr(r, "tier", None) not in m["tier_in"]:
        return False
    return True


def run_check(b, art_panels, chk: dict) -> tuple[bool, str]:
    rows = b.rows
    if "row" in chk:
        hit = [r for r in rows if row_matches(r, chk["row"])]
        return bool(hit), (f"{hit[0].id}: {hit[0].current_value[:50]!r} -> {hit[0].new_value[:60]!r}"
                           if hit else "no matching row")
    if "no_row" in chk:
        hit = [r for r in rows if row_matches(r, chk["no_row"])]
        return not hit, (f"{hit[0].id}: {hit[0].location[:40]!r} {hit[0].new_value[:60]!r}" if hit else "none")
    if "keep" in chk:
        k = chk["keep"]
        hit = [x for x in b.do_not_change if _lc(k["current_has"]) in _lc(x.current_value) + _lc(x.element)
               and _lc(k.get("reason_has", "")) in _lc(x.reason)]
        return bool(hit), (hit[0].reason[:80] if hit else "not a constraint")
    if "no_keep" in chk:
        bad = [s for s in chk["no_keep"] for x in b.do_not_change
               if _lc(s) in _lc(x.current_value) + " " + _lc(x.element)]
        return not bad, ("listed: " + ", ".join(sorted(set(bad))) if bad else "ok")
    if "max_essential" in chk:
        ess = [q.id for q in b.questions if getattr(q, "essential", True) and not q.answer]
        return len(ess) <= chk["max_essential"], f"essential: {ess}"
    if chk.get("no_unclear"):
        un = [q.id for q in b.questions if q.id.startswith("Q_UNCLEAR")]
        return not un, f"{un}" if un else "none"
    if chk.get("pdp"):
        pdp = [p.name for p in art_panels if p.is_pdp]
        return bool(pdp), f"panels: {[p.name for p in art_panels]}"
    if "q" in chk:  # a question, if asked, must satisfy these (absent = never asked = fine unless must_exist)
        m = chk["q"]
        q = next((x for x in b.questions if x.id == m["id"]), None)
        if q is None:
            return not m.get("must_exist"), "not asked"
        bad = []
        if "essential" in m and bool(getattr(q, "essential", True) and not q.answer) != m["essential"]:
            bad.append(f"essential={getattr(q, 'essential', None)} answer={q.answer!r}")
        if "answered_by_in" in m and q.answered_by not in m["answered_by_in"]:
            bad.append(f"answered_by={q.answered_by}")
        if "reason_has" in m and _lc(m["reason_has"]) not in _lc(getattr(q, "auto_reason", "") or ""):
            bad.append(f"reason={getattr(q, 'auto_reason', '')[:80]!r}")
        return not bad, "; ".join(bad) or f"ok ({q.answered_by}: {(q.answer or '')[:50]})"
    if chk.get("no_duplicates"):
        seen, dup = {}, []
        for r in rows:
            k = (tuple(sorted(r.element_ids)), tuple(sorted(tuple(round(v) for v in x) for x in r.rects)),
                 _lc(r.new_value).strip())
            if r.element_ids and k in seen:
                dup.append(f"{seen[k]}={r.id}")
            seen.setdefault(k, r.id)
        return not dup, ("duplicates: " + ", ".join(dup)) if dup else "none"
    if "forbid" in chk:
        blob = " ".join(_lc(" ".join([r.element, r.current_value, r.new_value, r.reason, r.location]))
                        for r in rows) + " " + " ".join(_lc(q.text) for q in b.questions)
        bad = [s for s in chk["forbid"] if _lc(s) in blob]
        return not bad, ("leaked: " + ", ".join(bad) if bad else "clean")
    return False, f"unknown check {chk}"


def main(argv: list[str]) -> int:
    use_llm = "--llm" in argv
    if not use_llm:
        os.environ.setdefault("ESKO_LLM_OFFLINE", "1")
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    from app.artwork import parse_artwork
    cases = yaml.safe_load(CASES.read_text())["cases"]
    report, total, passed = {}, 0, 0
    for name, case in cases.items():
        pdf, email = ROOT / case["pdf"], (ROOT / case["email"]).read_text()
        b = analyze(pdf, email, None, use_llm=use_llm)
        panels = parse_artwork(pdf).panels
        res = []
        for chk in case["checks"]:
            ok, detail = run_check(b, panels, chk)
            res.append({"name": chk["name"], "ok": ok, "detail": detail})
        n_ok = sum(x["ok"] for x in res)
        total, passed = total + len(res), passed + n_ok
        report[name] = {"passed": n_ok, "total": len(res), "checks": res}
        print(f"\n## {name}: {n_ok}/{len(res)}")
        for x in res:
            print(f"- [{'x' if x['ok'] else ' '}] {x['name']}  ({x['detail']})")
    print(f"\nOverall: {passed}/{total}")
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
