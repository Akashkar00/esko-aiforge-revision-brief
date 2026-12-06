"""Exports for the revision brief: XLSX, PDF and audit JSON (pure functions, no Streamlit).

`decisions` is dict[row_id, {"decision": str, "new_value": str}]. Rows missing from it get the
default decision derived from their status (hold -> Hold, needs_input -> Needs input, else Accept),
so every function also works with decisions={}.
"""
from __future__ import annotations

import hashlib
import re
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.models_brief import Brief, BriefRow

ACCENT = "5BA829"
DECISIONS = ["Accept", "Edit", "Reject", "Hold", "Needs input"]
OPEN_DECISIONS = ("Hold", "Needs input")

SOURCE_LABEL = {"email": "Email", "rule": "Rule", "user": "User answer", "spec": "Content sheet",
                "ai": "AI-suggested", "auto": "Auto-resolved"}
FOUND_BY = {"verified": "AI + rule (verified)", "rule_only": "Rule (AI missed it)",
            "ai_only": "AI only (review)", "rules_mode": "Rule"}


def found_by(row: BriefRow) -> str:
    """Who found the row: the email, or for indirect changes the AI and / or the rulebook."""
    if row.category == "explicit":
        return "Email"
    return FOUND_BY.get(row.verification or "", "Rule")


def answer_text(q) -> str:
    if not q.answer:
        return "(open)"
    return (f"{q.answer} (auto-resolved: {q.auto_reason})" if q.answered_by == "auto" else q.answer)

# what kind of row it is: ready instruction, genuinely missing information, or optional advice
TIER_LABEL = {"confirmed": "Confirmed", "needs_info": "Needs information", "recommendation": "Optional recommendation"}


def tier_text(row: BriefRow) -> str:
    return TIER_LABEL.get(getattr(row, "tier", None) or "", "")


BRIEF_COLUMNS = ["#", "Element", "Current value on artwork", "New value", "Location on artwork",
                 "Reason for change", "Source"]


# ----------------------------------------------------------------------------- decision helpers
def normalize_keys(brief: Brief) -> Brief:
    """Make every BriefRow.key non-empty and unique (idempotent; mutates and returns `brief`).

    Reviewer decisions are keyed by BriefRow.key, so it must be stable across re-analysis: an empty
    key falls back to a hash of element + location, duplicates get a "~n" suffix."""
    used: set[str] = set()
    counts: dict[str, int] = {}
    for r in brief.rows:
        base = (r.key or "").strip() or "H" + hashlib.sha1(f"{r.element}|{r.location}".encode()).hexdigest()[:6]
        n = counts.get(base, 0) + 1
        counts[base] = n
        k = base if n == 1 else f"{base}~{n}"
        while k in used:
            n += 1
            counts[base] = n
            k = f"{base}~{n}"
        used.add(k)
        r.key = k
    return brief


def default_decision(row: BriefRow) -> str:
    if row.status == "hold":
        return "Hold"
    if row.status == "needs_input":
        return "Needs input"
    if row.status == "rejected":
        return "Reject"
    if row.status == "edited":
        return "Edit"
    return "Accept"


def row_entry(row: BriefRow, decisions: dict | None) -> dict:
    """The stored reviewer decision for a row (looked up by stable key, then legacy row id)."""
    d = decisions or {}
    return d.get(row.key) or d.get(row.id) or {}


def is_reviewed(row: BriefRow, decisions: dict | None) -> bool:
    """True only if a human acted on this row (an entry exists in the decisions set)."""
    return bool(row_entry(row, decisions).get("decision"))


def changed_since_decision(row: BriefRow, decisions: dict | None) -> bool:
    """The reviewer decided on an earlier version of the row; its status / proposed value changed."""
    base = row_entry(row, decisions).get("base")
    if not base:
        return False
    return base.get("status") != row.status or (base.get("new_value") or "").strip() != row.new_value.strip()


def make_entry(row: BriefRow, decision: str, new_value: str | None = None) -> dict:
    """A decision entry carrying a snapshot of the row it was made on."""
    return {"decision": decision, "new_value": new_value if new_value is not None else row.new_value,
            "base": {"status": row.status, "new_value": row.new_value}}


def resolve(row: BriefRow, decisions: dict | None) -> tuple[str, str]:
    """(decision, final new value) for a row."""
    d = row_entry(row, decisions)
    decision = d.get("decision") or default_decision(row)
    if decision not in DECISIONS:
        decision = default_decision(row)
    new_value = d.get("new_value")
    if new_value is None or not str(new_value).strip():
        new_value = row.new_value
    return decision, str(new_value)


def status_label(decision: str) -> str:
    return {"Accept": "CHANGE", "Edit": "CHANGE (edited)", "Reject": "REJECTED", "Hold": "HOLD",
            "Needs input": "NEEDS INPUT"}.get(decision, decision.upper())


def status_text(row: BriefRow, decisions: dict | None) -> str:
    """status_label, but an unreviewed accepted row reads CHANGE (proposed)."""
    dec, _ = resolve(row, decisions)
    if dec == "Accept" and not is_reviewed(row, decisions):
        return "CHANGE (proposed)"
    return status_label(dec)


def display_state(row: BriefRow, decisions: dict | None) -> str:
    """Human label: Proposed (no human action yet) / Accepted / Edited / Rejected / Hold / Needs input."""
    dec, _ = resolve(row, decisions)
    if dec == "Accept" and not is_reviewed(row, decisions):
        return "Proposed"
    return {"Accept": "Accepted", "Edit": "Edited", "Reject": "Rejected", "Hold": "Hold",
            "Needs input": "Needs input"}[dec]


def source_label(row: BriefRow) -> str:
    return SOURCE_LABEL["ai"] if row.ai_suggested else SOURCE_LABEL.get(row.source_type, row.source_type)


def source_text(row: BriefRow) -> str:
    """Source cell, prefixed by its type: Email: "..." / Rule: ... / User answer: ... / ..."""
    prefix = source_label(row)
    src = (row.source or "").strip()
    if src.lower().startswith(prefix.lower() + ":"):
        return src
    if row.source_type == "email" and not row.ai_suggested and src and not src.startswith(("\u201c", '"')):
        src = f"\u201c{src}\u201d"
    return f"{prefix}: {src}" if src else prefix


def included_rows(brief: Brief, decisions: dict | None) -> list[tuple[BriefRow, str, str]]:
    """Rows that go into the final brief (everything but Reject), as (row, decision, new_value)."""
    out = []
    for r in brief.rows:
        dec, nv = resolve(r, decisions)
        if dec != "Reject":
            out.append((r, dec, nv))
    return out


_PLACEHOLDER_RE = re.compile(r"\bTBC\b|__|\[EMPTY PLACEHOLDER", re.I)


def is_open(row: BriefRow, decisions: dict | None) -> bool:
    """Not final: decided Hold / Needs input; or accepted while the value still holds a placeholder
    anywhere (TBC, '__', an empty barcode); or accepted as is while the engine still waits for an
    input it is computed from (only an edit with a final value settles such a row)."""
    dec, nv = resolve(row, decisions)
    if dec in OPEN_DECISIONS:
        return True
    if dec in ("Accept", "Edit") and _PLACEHOLDER_RE.search(nv):
        return True
    return dec == "Accept" and row.status == "needs_input"


def open_rows(brief: Brief, decisions: dict | None) -> list[BriefRow]:
    return [r for r in brief.rows if is_open(r, decisions)]


def row_number(row: BriefRow) -> str:
    return row.id


def brief_counts(brief: Brief, decisions: dict | None) -> dict[str, int]:
    """ONE set of counts used by the UI, XLSX, PDF, proof legend and audit."""
    res = [(r, resolve(r, decisions)[0]) for r in brief.rows]
    return {
        "rows": len(brief.rows),
        "requested": sum(1 for r, _ in res if r.category == "explicit"),
        "derived": sum(1 for r, _ in res if r.category == "derived"),
        "rejected": sum(1 for _, d in res if d == "Reject"),
        "in_final_brief": sum(1 for _, d in res if d != "Reject"),
        "open": len(open_rows(brief, decisions)),
        "awaiting_review": sum(1 for r, d in res if d != "Reject" and not is_reviewed(r, decisions)
                               and d == "Accept"),
        "reviewed": sum(1 for r, _ in res if is_reviewed(r, decisions)),
        "questions_open": sum(1 for q in brief.questions if not q.answer),
        "questions_auto": sum(1 for q in brief.questions if q.answered_by == "auto"),
        "conflicts": len(brief.conflicts),
        # ready for the agency: kept, decided and with a final value (no TBC / HOLD)
        "ready": sum(1 for r, d in res if d in ("Accept", "Edit") and not is_open(r, decisions)),
        "awaiting_data": sum(1 for r, d in res if awaiting_data(r, brief, decisions)),
        "ai_verified": sum(1 for r, _ in res if r.verification == "verified"),
        "rule_only": sum(1 for r, _ in res if r.verification == "rule_only"),
        "ai_only": sum(1 for r, _ in res if r.verification == "ai_only"),
        "legal": sum(1 for r, _ in res if r.category == "derived" and "CFR" in (r.citation or r.source)),
        "tier_confirmed": sum(1 for r, d in res if d != "Reject" and r.tier == "confirmed"),
        "tier_needs_info": sum(1 for r, d in res if d != "Reject" and r.tier == "needs_info"),
        "tier_recommendation": sum(1 for r, d in res if d != "Reject" and r.tier == "recommendation"),
    }


def awaiting_data(row: BriefRow, brief: Brief, decisions: dict | None) -> bool:
    """Open only because a number / document is still to come: every question it depends on is answered."""
    if not is_open(row, decisions) or resolve(row, decisions)[0] == "Hold":
        return False
    answered = {q.id for q in brief.questions if q.answer}
    return bool(row.question_ids) and set(row.question_ids) <= answered


def summary_line(brief: Brief, decisions: dict | None) -> str:
    c = brief_counts(brief, decisions)
    parts = [f"{c['requested']} requested", f"{c['derived']} beyond the email"]
    if c["rejected"]:
        parts.append(f"{c['rejected']} rejected")
    if c["open"]:
        parts.append(f"{c['open']} open (TBC / HOLD)")
    if c["awaiting_review"]:
        parts.append(f"{c['awaiting_review']} proposed, not yet reviewed")
    return " \u00b7 ".join(parts)


def opt_text(o: Any) -> str:
    """Question option as text: tolerates plain strings, dicts and objects with .text."""
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        return str(o.get("text") or o.get("label") or o)
    return str(getattr(o, "text", None) or o)


def affects_text(brief: Brief, affects: list[str]) -> str:
    """Element names for a question's affected rows (ids or keys); unknown ids are shown as-is."""
    by = {}
    for r in brief.rows:
        by[r.id] = r
        by[r.key] = r
    out = []
    for a in affects:
        r = by.get(a)
        name = f"{r.element} ({r.id})" if r else a
        if name not in out:
            out.append(name)
    return "; ".join(out)


# ----------------------------------------------------------------------------- XLSX
def brief_to_xlsx(brief: Brief, decisions: dict | None = None) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    normalize_keys(brief)
    decisions = decisions or {}
    wb = Workbook()
    head_font = Font(bold=True, color="FFFFFF", name="Calibri", size=10)
    head_fill = PatternFill("solid", fgColor=ACCENT)
    wrap = Alignment(wrap_text=True, vertical="top")
    fills = {"HOLD": "E9D8FD", "NEEDS INPUT": "FFE8B3", "REJECTED": "E5E5E5"}

    def sheet(title: str, header: list[str], rows: list[list[Any]], widths: list[int],
              status_col: int | None = None):
        ws = wb.active if wb.sheetnames == ["Sheet"] else wb.create_sheet()
        ws.title = title
        ws.append(header)
        for c in ws[1]:
            c.font, c.fill = head_font, head_fill
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for r in rows:
            ws.append(r)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = wrap
                c.font = Font(name="Calibri", size=10)
            if status_col is not None:
                label = str(row[status_col].value or "")
                if label in fills:
                    for c in row:
                        c.fill = PatternFill("solid", fgColor=fills[label])
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "A2"
        if rows:
            ws.auto_filter.ref = ws.dimensions
        return ws

    inc = included_rows(brief, decisions)
    risk = any(getattr(r, "compliance_risk", None) for r, _, _ in inc)
    sheet("Revision brief", BRIEF_COLUMNS + ["Status", "Confidence", "Found by", "In short", "Type"]
          + (["Compliance risk"] if risk else []),
          [[r.id, r.element, r.current_value, nv, r.location, r.reason, source_text(r),
            status_text(r, decisions), round(r.confidence, 2), found_by(r), r.plain_reason, tier_text(r)]
           + ([getattr(r, "compliance_risk", None) or ""] if risk else []) for r, dec, nv in inc],
          [6, 28, 34, 44, 28, 60, 44, 18, 11, 22, 50, 22] + ([40] if risk else []), status_col=7)

    sheet("Questions & answers", ["ID", "Question", "Why we ask", "Options", "Answer", "Answered by", "Affects"],
          [[q.id, q.text, q.why, "\n".join(f"- {opt_text(o)}" for o in q.options),
            answer_text(q), q.answered_by or ("open: essential" if q.essential else "open"),
            affects_text(brief, q.affects)] for q in brief.questions],
          [14, 60, 60, 60, 50, 16, 16])

    def findings(items):
        return [[f.id, f.title, f.detail, "\n".join(f"- {e}" for e in f.evidence), f.citation or "",
                 f.question_id or ""] for f in items]

    fh = ["ID", "Title", "Detail", "Evidence", "Citation", "Question"]
    fw = [7, 44, 70, 50, 36, 16]
    sheet("Conflicts", fh, findings(brief.conflicts), fw)
    sheet("Noticed", fh, findings(brief.noticed), fw)
    sheet("Do not change", ["Element", "Current value", "Location", "Reason"],
          [[k.element, k.current_value, k.location, k.reason] for k in brief.do_not_change],
          [40, 40, 30, 50])
    sheet("Related documents", ["Document / field to update"], [[d] for d in brief.related_documents], [120])

    audit_rows = []
    for r in brief.rows:
        dec, nv = resolve(r, decisions)
        audit_rows.append([r.id, r.key, r.element, r.status, r.category, source_label(r),
                           round(r.confidence, 2), r.new_value, dec,
                           "yes" if is_reviewed(r, decisions) else "no (proposed only)",
                           nv, "yes" if nv.strip() != r.new_value.strip() else "no",
                           "yes" if dec != "Reject" else "no (rejected)",
                           "yes" if changed_since_decision(r, decisions) else "no",
                           "\n".join(r.evidence)])
    sheet("Audit", ["#", "Key", "Element", "Engine status", "Category", "Source type", "Confidence",
                    "Proposed new value", "Decision", "Reviewed by a human", "Final new value", "Edited",
                    "In final brief", "Changed since decision", "Evidence"], audit_rows,
          [6, 8, 28, 14, 10, 14, 11, 44, 14, 16, 44, 8, 14, 14, 60])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------- PDF (reportlab)
_PDF_SUBS = {"→": "->", "←": "<-", "≥": ">=", "≤": "<=", "≠": "!=",
             "✓": "ok", "✅": "", "⚠": "!", "≈": "~", "−": "-",
             "‑": "-", " ": " ", "→": "->", "•": "-", " ": " "}


def pdf_safe(s: Any) -> str:
    """Make text safe for the built-in Helvetica (cp1252)."""
    s = str(s)
    for k, v in _PDF_SUBS.items():
        s = s.replace(k, v)
    return s.encode("cp1252", "replace").decode("cp1252")


def brief_to_pdf(brief: Brief, decisions: dict | None = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)
    from xml.sax.saxutils import escape

    normalize_keys(brief)
    decisions = decisions or {}
    accent = colors.HexColor("#" + ACCENT)
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=7.4,
                          leading=9, spaceAfter=0)
    cell = ParagraphStyle("cell", parent=body, fontSize=7, leading=8.6)
    head = ParagraphStyle("head", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")
    h1 = ParagraphStyle("h1", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17,
                        alignment=0, textColor=colors.HexColor("#1B2A12"), spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                        textColor=accent, spaceBefore=10, spaceAfter=4)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10,
                           textColor=colors.HexColor("#555555"))

    def P(text, style=cell):
        return Paragraph(escape(pdf_safe(text)).replace("\n", "<br/>"), style)

    inc = included_rows(brief, decisions)
    opened = open_rows(brief, decisions)
    cnt = brief_counts(brief, decisions)
    open_q = [q for q in brief.questions if not q.answer]

    page = landscape(A4)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=page, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm,
                            title="Artwork Change Brief", author="Artwork Change Brief Assistant")
    width = page[0] - 24 * mm

    def footer(canv, d):
        canv.saveState()
        canv.setFont("Helvetica", 7)
        canv.setFillColor(colors.HexColor("#888888"))
        canv.drawString(12 * mm, 7 * mm, "Artwork Change Brief - generated by an assistant; "
                                         "every row is for human review before release")
        canv.drawRightString(page[0] - 12 * mm, 7 * mm, f"Page {d.page}")
        canv.restoreState()

    el: list = [Paragraph("Artwork Change Brief", h1)]
    ts = brief.meta.get("generated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    src = (brief.meta.get("inputs") or {}).get("artwork", "")
    el.append(Paragraph(pdf_safe(f"Artwork: {Path(src).name if src else '-'}  |  Generated: {ts}  |  "
                                 f"AI mode: {brief.meta.get('llm_mode', '-')}"), small))
    el.append(Paragraph(pdf_safe(summary_line(brief, decisions)), small))
    el.append(Spacer(1, 4))

    if opened:
        banner = Table([[P(f"RELEASED WITH OPEN ITEMS: {len(opened)} row(s) are marked HOLD or TBC "
                           f"({', '.join(r.id for r in opened)}). Do not send to press until resolved.",
                           ParagraphStyle("b", parent=cell, fontSize=8.5, leading=10.5,
                                          fontName="Helvetica-Bold",
                                          textColor=colors.HexColor("#7A4B00")))]],
                       colWidths=[width])
        banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF1CC")),
                                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#E0A800")),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        el += [banner, Spacer(1, 6)]

    # summary chips
    stats = [(str(cnt["requested"]), "Changes requested"), (str(cnt["derived"]), "Found beyond the email"),
             (str(len(open_q)), "Questions open"), (str(len(brief.conflicts)), "Conflicts"),
             (str(cnt["rejected"]), "Rows rejected"), (str(cnt["awaiting_review"]), "Proposed, not reviewed")]
    chip = Table([[Paragraph(f'<font size="15" color="#{ACCENT}"><b>{n}</b></font><br/>'
                             f'<font size="7.5" color="#555555">{pdf_safe(lbl)}</font>', body)
                   for n, lbl in stats]], colWidths=[width / len(stats)] * len(stats))
    chip.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFE5BD")),
                              ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFE5BD")),
                              ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6FBF1")),
                              ("TOPPADDING", (0, 0), (-1, -1), 5),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    el += [chip, Paragraph("Revision brief", h2)]

    cols = [8 * mm, 24 * mm, 36 * mm, 48 * mm, 30 * mm, 54 * mm, 40 * mm, 24 * mm]
    scale = width / sum(cols)
    cols = [c * scale for c in cols]
    data = [[Paragraph(pdf_safe(h), head) for h in BRIEF_COLUMNS + ["Status"]]]
    style = [("BACKGROUND", (0, 0), (-1, 0), accent), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for i, (r, dec, nv) in enumerate(inc, 1):
        reason = r.reason
        risk = getattr(r, "compliance_risk", None)
        if risk:
            reason += f"\nCOMPLIANCE RISK: {risk}"
        data.append([P(r.id), P(r.element), P(r.current_value), P(nv), P(r.location), P(reason),
                     P(source_text(r)), P(f"{status_text(r, decisions)}\n{tier_text(r)}\nconf {r.confidence:.0%}")])
        if dec == "Hold":
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F1E8FB")))
        elif dec == "Needs input":
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FFF5DB")))
    if len(data) == 1:
        data.append([P("-")] * 8)
    t = Table(data, colWidths=cols, repeatRows=1)
    t.setStyle(TableStyle(style))
    el.append(t)

    el.append(Paragraph(f"Do not change ({len(brief.do_not_change)})", h2))
    keep = [[Paragraph(h, head) for h in ("Element", "Current value", "Location", "Reason")]]
    for k in brief.do_not_change:
        keep.append([P(k.element), P(k.current_value), P(k.location), P(k.reason)])
    kt = Table(keep, colWidths=[width * f for f in (0.28, 0.27, 0.2, 0.25)], repeatRows=1)
    kt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), accent), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
                            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    el.append(kt)

    el.append(Paragraph(f"Conflicts ({len(brief.conflicts)})", h2))
    for f in brief.conflicts:
        cite = f" [{f.citation}]" if f.citation else ""
        el.append(KeepTogether([Paragraph(f"<b>{escape(pdf_safe(f.id))}</b> {escape(pdf_safe(f.title))}", body),
                                Paragraph(escape(pdf_safe(f.detail + cite)),
                                          ParagraphStyle("d", parent=body, leftIndent=10,
                                                         textColor=colors.HexColor("#444444"))),
                                Spacer(1, 3)]))
    if not brief.conflicts:
        el.append(Paragraph("None.", body))

    el.append(Paragraph(f"Open questions ({len(open_q)} of {len(brief.questions)})", h2))
    for q in brief.questions:
        mark = "OPEN" if not q.answer else ("AUTO-RESOLVED" if q.answered_by == "auto" else "ANSWERED")
        ans = f" <b>Answer:</b> {escape(pdf_safe(answer_text(q)))}" if q.answer else ""
        el.append(KeepTogether([Paragraph(f"<b>{escape(pdf_safe(q.id))}</b> [{mark}] "
                                          f"{escape(pdf_safe(q.text))}{ans}", body),
                                Paragraph(escape(pdf_safe("Why: " + q.why +
                                                          (f"  Affects: {affects_text(brief, q.affects)}" if q.affects else ""))),
                                          ParagraphStyle("w", parent=body, leftIndent=10,
                                                         textColor=colors.HexColor("#555555"))),
                                Spacer(1, 3)]))
    if brief.related_documents:
        el.append(Paragraph(f"Related documents ({len(brief.related_documents)})", h2))
        for d in brief.related_documents:
            el.append(Paragraph("- " + escape(pdf_safe(d)), body))
    doc.build(el, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------------------- audit JSON
def sha256_file(path: str | Path | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_json(brief: Brief, decisions: dict | None = None, answers: dict | None = None,
               llm_status: dict | None = None, input_files: dict[str, str | Path | None] | None = None,
               email_text: str | None = None, released_with_open_items: bool | None = None) -> bytes:
    normalize_keys(brief)
    decisions = decisions or {}
    full = {}
    for r in brief.rows:
        dec, nv = resolve(r, decisions)
        full[r.key] = {"id": r.id, "element": r.element, "decision": dec, "new_value": nv,
                       "reviewed": is_reviewed(r, decisions),
                       "edited": nv.strip() != r.new_value.strip(),
                       "in_final_brief": dec != "Reject",
                       "changed_since_decision": changed_since_decision(r, decisions)}
    files = {}
    for name, p in (input_files or {}).items():
        if p and Path(p).is_file():
            files[name] = {"path": str(Path(p).resolve()), "name": Path(p).name, "sha256": sha256_file(p)}
        else:
            files[name] = {"path": None, "name": None, "sha256": None}
    if email_text is not None:
        em = files.get("email") or {}
        files["email"] = {"path": em.get("path"), "name": em.get("name"),
                          "sha256": hashlib.sha256(email_text.encode()).hexdigest(),
                          "chars": len(email_text)}
    opened = [r.id for r in open_rows(brief, decisions)]
    doc = {
        "tool": "Artwork Change Brief Assistant",
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm_status": llm_status or {"mode": brief.meta.get("llm_status"), "model": brief.meta.get("model")},
        "input_files": files,
        "answers": answers if answers is not None else dict(brief.meta.get("answers") or {}),
        "counts": brief_counts(brief, decisions),
        "summary": summary_line(brief, decisions),
        "decisions": full,
        "open_items": opened,
        "released_with_open_items": bool(opened) if released_with_open_items is None else released_with_open_items,
        "brief": brief.model_dump(mode="json"),
    }
    return json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")


# ----------------------------------------------------------------------------- one export path
def build_exports(brief: Brief, decisions: dict | None, pdf_path: str | Path, *,
                  email_text: str | None = None, answers: dict | None = None,
                  llm_status: dict | None = None, input_files: dict[str, str | Path | None] | None = None,
                  show_keep: bool = False, released_with_open_items: bool | None = None) -> dict[str, bytes]:
    """All four exports from ONE decisions set, so XLSX / PDF / proof / audit always agree.

    `decisions` = {row.key: {"decision", "new_value", "base"}} (rows without an entry are
    "proposed"). Keys are normalized first. Returns {"xlsx", "pdf", "proof", "audit"} bytes."""
    from app.proof import annotated_proof

    normalize_keys(brief)
    decisions = dict(decisions or {})
    files = {"artwork_pdf": pdf_path, **(input_files or {})}
    return {
        "xlsx": brief_to_xlsx(brief, decisions),
        "pdf": brief_to_pdf(brief, decisions),
        "proof": annotated_proof(pdf_path, brief, decisions, show_keep=show_keep),
        "audit": audit_json(brief, decisions, answers=answers, llm_status=llm_status, input_files=files,
                            email_text=email_text, released_with_open_items=released_with_open_items),
    }
