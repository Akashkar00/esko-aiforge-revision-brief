"""Artwork Change Brief Assistant: single-page Streamlit UI.

Run:  uv run streamlit run app/ui.py
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pymupdf  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.artwork import hide_guide_layers, parse_artwork, render_png  # noqa: E402,F401
from app.email_parser import extract_changes  # noqa: E402
from app.export import (BRIEF_COLUMNS, DECISIONS, OPEN_DECISIONS, affects_text,  # noqa: E402
                        awaiting_data, brief_counts, found_by, build_exports, changed_since_decision, display_state,
                        is_open, is_reviewed, make_entry, normalize_keys, open_rows, opt_text, resolve, sha256_file,
                        source_text, status_text, summary_line, tier_text)
from app.impact import analyze  # noqa: E402
from app.llm import llm_status  # noqa: E402
from app.models_brief import Brief, BriefRow  # noqa: E402
from app.models_change import EmailExtraction  # noqa: E402
from app.proof import not_on_artwork, panels_from_model, row_shapes  # noqa: E402

st.set_page_config(page_title="Artwork Change Brief", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")


def _secrets_to_env() -> None:
    """Streamlit Cloud: copy the API key / model from st.secrets into the environment app.llm reads."""
    try:
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ESKO_LLM_MODEL"):
            if not os.environ.get(k) and k in st.secrets:
                os.environ[k] = str(st.secrets[k])
    except Exception:  # no secrets file locally
        pass


_secrets_to_env()

SAMPLE_PDF = ROOT / "inputs" / "artwork.pdf"
SAMPLE_EMAIL = ROOT / "inputs" / "email.txt"
SAMPLE_SPEC = ROOT / "inputs" / "content_sheet.xlsx"
PREVIEW_PNG = ROOT / "inputs" / "artwork_preview.png"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "abrief_uploads"

# fixed tab labels (a changing label would reset the selected tab); counts live inside the tabs
TAB_EMAIL, TAB_QUESTIONS, TAB_BRIEF, TAB_EXPORT = ("1 · What the email asks", "2 · Your decisions",
                                                   "3 · Brief for the agency", "4 · Send")
TAB_LABELS = [TAB_EMAIL, TAB_QUESTIONS, TAB_BRIEF, TAB_EXPORT]

STATE_ICON = {"Proposed": "•", "Accepted": "✅", "Edited": "✏️", "Rejected": "🚫", "Hold": "⏸",
              "Needs input": "❓", "Awaiting data": "⏳"}
STATE_PILL = {"Proposed": "mute", "Accepted": "ok", "Edited": "ok", "Rejected": "bad", "Hold": "warn",
              "Needs input": "warn", "Awaiting data": "mute"}
STATE_SHOW = {"Proposed": "Ready", "Needs input": "Decide", "Awaiting data": "Waiting"}   # short business wording
SRC_BADGE = {"email": "📧 email", "rule": "📘 rule", "user": "👤 your answer", "spec": "📄 content sheet",
             "ai": "🤖 AI-suggested", "auto": "⚙️ auto-resolved"}
FOUND_ICON = {"Email": "Email", "AI + rule (verified)": "AI + rule ✔", "Rule (AI missed it)": "Rule (AI missed)",
              "AI only (review)": "AI only · check", "Rule": "Rule"}
DEC_RGB = {"Accept": (217, 38, 38), "Edit": (217, 38, 38), "Needs input": (237, 148, 0),
           "Hold": (128, 51, 184), "Reject": (130, 130, 130)}
DEC_HEX = {"Accept": "#D92626", "Edit": "#D92626", "Needs input": "#ED9400", "Hold": "#8033B8",
           "Reject": "#828282"}

_css = Path(__file__).with_name("ui_style.css")
if _css.exists():
    st.markdown(f"<style>{_css.read_text()}</style>", unsafe_allow_html=True)

ss = st.session_state
for _k, _v in {"brief": None, "inp": None, "overrides": {}, "answers": {}, "draft": {}, "run_id": 0,
               "ver": 0}.items():
    ss.setdefault(_k, _v)


# ============================================================================ cached heavy work
@st.cache_data(show_spinner=False, max_entries=64)
def _sha(path: str, mtime: float) -> str:
    return sha256_file(path) or ""


def file_hash(path: str | Path | None) -> str:
    if not path:
        return ""
    p = Path(path)
    return _sha(str(p), p.stat().st_mtime) if p.is_file() else ""


@st.cache_data(show_spinner=False, max_entries=16)
def run_analysis(pdf: str, pdf_hash: str, email: str, spec: str | None, spec_hash: str,
                 answers_json: str, use_llm: bool, mode: str) -> dict:
    """Cached on file hashes + email + answers. Returns a plain dict (pickle-safe)."""
    b = analyze(pdf, email, spec or None, json.loads(answers_json) or None, use_llm=use_llm)
    return b.model_dump(mode="json")


@st.cache_data(show_spinner=False, max_entries=16)
def cached_extract(email: str, use_llm: bool) -> dict:
    return extract_changes(email, use_llm=use_llm).model_dump(mode="json")


@st.cache_data(show_spinner=False, max_entries=8)
def panels_of(pdf: str, pdf_hash: str) -> tuple[list[tuple], tuple]:
    m = parse_artwork(pdf)
    return panels_from_model(m), (0.0, 0.0, m.page_size[0], m.page_size[1])


@st.cache_data(show_spinner="Rendering artwork...", max_entries=4)
def render_full(pdf: str, pdf_hash: str, dpi: int = 110) -> tuple[bytes, float]:
    scale = dpi / 72
    with pymupdf.open(pdf) as doc:
        hide_guide_layers(doc)    # dieline guide text covers the art
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
        return pix.tobytes("png"), scale


@st.cache_data(show_spinner="Zooming...", max_entries=24)
def render_clip(pdf: str, pdf_hash: str, clip: tuple, target_px: int = 1150) -> tuple[bytes, float, int, int]:
    """Sharp render of a clip rect. Returns (png, scale, x0_px, y0_px) with px = pt*scale - origin."""
    r = pymupdf.Rect(clip)
    dpi = max(72.0, min(300.0, target_px / max(r.width, 1) * 72))
    s = dpi / 72
    with pymupdf.open(pdf) as doc:
        hide_guide_layers(doc)
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(s, s), clip=r)
        return pix.tobytes("png"), s, pix.x, pix.y


@st.cache_data(show_spinner="Building export files...", max_entries=6)
def cached_exports(brief_json: str, decisions_json: str, pdf: str, pdf_hash: str, outline_keep: bool,
                   answers_json: str, llm_json: str, files_json: str, email: str,
                   released: bool) -> dict[str, bytes]:
    """The ONE export path: every file is built from the same brief + decisions set."""
    return build_exports(Brief.model_validate_json(brief_json), json.loads(decisions_json), pdf,
                         email_text=email, answers=json.loads(answers_json),
                         llm_status=json.loads(llm_json), input_files=json.loads(files_json),
                         show_keep=outline_keep, released_with_open_items=released)


# ============================================================================ helpers
def load_brief(d: dict) -> Brief:
    return normalize_keys(Brief.model_validate(d))


def bump() -> None:
    ss.ver += 1


def set_decision(row: BriefRow, decision: str | None, new_value: str | None = None) -> None:
    """Store (or, for None, clear) a reviewer decision keyed by the row's stable key."""
    if decision is None:
        ss.overrides.pop(row.key, None)
    else:
        ss.overrides[row.key] = make_entry(row, decision, new_value)


def bulk(keys: list[str], decision: str | None) -> None:
    rows = {r.key: r for r in ss.brief.rows}
    for k in keys:
        if k in rows:
            keep_nv = (ss.overrides.get(k) or {}).get("new_value")
            set_decision(rows[k], decision, keep_nv if decision not in (None, "Reject") else None)
    bump()


def accept_all_proposed() -> None:
    """Accept every ready row: confirmed, final value, nothing it depends on still open. Optional
    recommendations and rows that need information are left for a person to decide one by one."""
    for r in ss.brief.rows:
        dec, _ = resolve(r, ss.overrides)
        if (dec == "Accept" and not is_reviewed(r, ss.overrides) and r.tier in (None, "confirmed")
                and not is_open(r, ss.overrides)):
            set_decision(r, "Accept")
    bump()


def save_upload(up, hint: str) -> str | None:
    """Uploads are stored once, named by content hash (no per-rerun rewrites)."""
    if up is None:
        return None
    data = up.getvalue()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    p = UPLOAD_DIR / f"{hint}_{hashlib.sha256(data).hexdigest()[:16]}_{re.sub(r'[^A-Za-z0-9_.-]', '_', up.name)}"
    if not p.exists():
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(p)
    return str(p.resolve())


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {kind}">{html.escape(text)}</span>'


def src_badge(r: BriefRow) -> str:
    return SRC_BADGE["ai"] if r.ai_suggested else SRC_BADGE.get(r.source_type, r.source_type)


def state_of(r: BriefRow) -> str:
    st_ = display_state(r, ss.overrides)
    if st_ == "Needs input" and awaiting_data(r, ss.brief, ss.overrides):
        return "Awaiting data"      # nothing to decide: a number / document is still to come
    return st_


def state_label(r: BriefRow) -> str:
    st_ = state_of(r)
    return (f"{STATE_ICON[st_]} {STATE_SHOW.get(st_, st_)}"
            + (" ⚑ changed" if changed_since_decision(r, ss.overrides) else ""))


# ============================================================================ sidebar
status = llm_status()
mode = status.get("mode", "unavailable")
model = status.get("model") or ""

with st.sidebar:
    st.markdown("### Inputs")
    use_sample = st.toggle("Use sample (Dancing Fish Berry Crunch)", value=True, key="use_sample")
    pdf_path = spec_path = email_path = None
    if use_sample:
        pdf_path, spec_path = str(SAMPLE_PDF), (str(SAMPLE_SPEC) if SAMPLE_SPEC.exists() else None)
        default_email = SAMPLE_EMAIL.read_text(encoding="utf-8") if SAMPLE_EMAIL.exists() else ""
        email_text = st.text_area("Change-request email", value=default_email, height=210, key="email_sample")
        if email_text == default_email and SAMPLE_EMAIL.exists():
            email_path = str(SAMPLE_EMAIL)
        st.caption("Artwork PDF + content sheet loaded from `inputs/`. Edit the email to try other requests.")
    else:
        up_pdf = st.file_uploader("Artwork PDF", type=["pdf"], key="up_pdf")
        email_text = st.text_area("Change-request email (paste text)", height=210, key="email_upload")
        up_xlsx = st.file_uploader("Content sheet (optional, .xlsx)", type=["xlsx"], key="up_xlsx")
        pdf_path = save_upload(up_pdf, "artwork")
        spec_path = save_upload(up_xlsx, "spec")

    label = {"live": f"AI: live · {model}", "cache-only": f"AI: cache-only · {model}",
             "unavailable": "AI: unavailable — rules-only mode"}.get(mode, f"AI: {mode}")
    st.markdown(pill(label, {"live": "ok", "cache-only": "warn"}.get(mode, "bad")), unsafe_allow_html=True)
    ai_on = st.checkbox("Use AI reasoning", value=(mode != "unavailable"), disabled=(mode == "unavailable"),
                        help="Off = deterministic rules only (fastest, fully reproducible).")
    use_llm = bool(ai_on and mode != "unavailable")

    can_run = bool(pdf_path and email_text.strip())
    go = st.button("Analyze", type="primary", width="stretch", disabled=not can_run)
    if not can_run:
        st.caption("Provide an artwork PDF and the email text.")
    cur_sig = (file_hash(pdf_path), email_text, file_hash(spec_path), use_llm)
    if ss.inp and ss.brief is not None and cur_sig != ss.inp["sig"]:
        st.warning("Inputs changed since the last analysis. Click Analyze to refresh.", icon="⚠️")

if go:
    inp = {"pdf": pdf_path, "pdf_hash": file_hash(pdf_path), "email": email_text, "spec": spec_path,
           "spec_hash": file_hash(spec_path), "use_llm": use_llm, "sig": cur_sig, "email_path": email_path,
           "llm": {"mode": mode, "model": model}}
    try:
        with st.spinner("Reading artwork, checking quotes, applying rules" + (" + AI reasoning..." if use_llm else "...")):
            d = run_analysis(inp["pdf"], inp["pdf_hash"], inp["email"], inp["spec"], inp["spec_hash"],
                             "{}", use_llm, mode)
        same_art = bool(ss.inp) and ss.inp.get("pdf_hash") == inp["pdf_hash"]
        ss.brief, ss.inp = load_brief(d), inp
        ss.answers, ss.draft = {}, {}
        if not same_art:           # decisions are keyed by stable row key; keep them for the same artwork
            ss.overrides = {}
        ss.run_id += 1
        ss.goto_tab = TAB_EMAIL
        bump()
    except Exception as e:  # surface, don't crash the page
        st.sidebar.error(f"Analysis failed: {type(e).__name__}: {e}")


# ============================================================================ landing
st.markdown("# Artwork Change Brief")
st.markdown('<div class="subtitle">Paste the product team\'s email. Get the brief your design agency can '
            "work from: every change the pack needs, including the ones the email forgot, marked on the "
            "artwork.</div>", unsafe_allow_html=True)

brief: Brief | None = ss.brief
if brief is None:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("**How it works**")
        st.markdown("1. **Reads the email**: AI pulls out each requested change and ties it to the exact words.\n"
                    "2. **Finds what the email forgot**: AI works out the knock-on changes (labels, claims, "
                    "nutrition, barcode, carton); a rulebook of US labelling rules checks every one and "
                    "catches what the AI misses.\n"
                    "3. **Asks only what it cannot know**: obvious answers are filled in for you (and can be "
                    "changed); you answer the few business questions.\n"
                    "4. **Sends the brief**: a table for the agency, the artwork with numbered boxes, and an "
                    "audit trail.")
        st.caption("Why it matters: a missed knock-on change means a second proof round or a non-compliant "
                   "pack on shelf.")
        st.info("Click **Analyze** in the sidebar to start" + (" with the sample files." if use_sample else "."),
                icon="👈")
    with c2:
        if use_sample and PREVIEW_PNG.exists():
            st.image(str(PREVIEW_PNG), caption="Sample artwork: Dancing Fish Berry Crunch carton", width="stretch")
    st.stop()

inp = ss.inp
pdf_for_view, pdf_hash = inp["pdf"], inp["pdf_hash"]
by_key = {r.key: r for r in brief.rows}
cnt = brief_counts(brief, ss.overrides)

if getattr(ss, "toast", None):
    st.toast(ss.pop("toast"), icon="✅")

# ----------------------------------------------------------------------------- header: the business picture
meta = brief.meta or {}
ai_meta = meta.get("ai_impacts") or {}
n_rows = cnt["rows"] - cnt["rejected"]
st.markdown(
    f'<div class="impact">The email asks for <b>{cnt["requested"]} change{"s" if cnt["requested"] != 1 else ""}</b>. '
    f'The pack needs <b>{n_rows}</b>: <b>{cnt["derived"]} more</b> the email never mentioned'
    + (f', {cnt["legal"]} of them US labelling requirements' if cnt["legal"] else "")
    + ". Missing one means another proof round or a non-compliant pack.</div>", unsafe_allow_html=True)
dec_sub = (f'<div class="s">{cnt["questions_auto"]} more answered for you</div>' if cnt["questions_auto"] else "")
ai_sub = ""
if ai_meta.get("mode") == "ai":
    ai_sub = (f'<div class="s">AI found {cnt["ai_verified"]}, rules confirmed them · rules caught '
              f'{cnt["rule_only"]} more' + (f' · {cnt["ai_only"]} AI-only to check' if cnt["ai_only"] else "")
              + "</div>")
elif meta.get("llm_mode") is not None:
    ai_sub = '<div class="s">found by the rulebook (AI off)</div>'
st.markdown(
    '<div class="chips">'
    f'<div class="chip ok"><div class="n">{cnt["ready"]}</div><div class="l">Ready for the agency</div></div>'
    f'<div class="chip warn"><div class="n">{cnt["questions_open"]}</div><div class="l">Decisions needed from you</div>{dec_sub}</div>'
    f'<div class="chip"><div class="n">{cnt["awaiting_data"]}</div><div class="l">Waiting on numbers</div>'
    '<div class="s">nutrition / % from the product team</div></div>'
    f'<div class="chip"><div class="n">{cnt["derived"]}</div><div class="l">Found beyond the email</div>{ai_sub}</div>'
    "</div>", unsafe_allow_html=True)
st.markdown(
    f'<div class="tiers"><b>{cnt["tier_confirmed"]}</b> confirmed instructions · '
    f'<b>{cnt["tier_needs_info"]}</b> need information · '
    f'<b>{cnt["tier_recommendation"]}</b> optional recommendations</div>', unsafe_allow_html=True)
if meta.get("llm_mode") == "llm" and ai_meta.get("mode") != "ai":
    st.caption("⚠️ The AI did not answer for the knock-on changes this run; the rulebook found them alone.")
st.caption(f"This brief: **{meta.get('llm_mode', '?')}** · extractor: {meta.get('extractor', '?')}"
           + (f" · model: {meta['model']}" if meta.get("model") else "")
           + f" · generated {str(meta.get('generated_at', ''))[:19].replace('T', ' ')} UTC")
if meta.get("no_change_recognised") or any(q.id.startswith("Q_UNCLEAR") for q in brief.questions):
    st.warning("Part of this email was not understood by the rules extractor and is NOT in this brief — "
               "see Questions. The do-not-change list is provisional.", icon="⚠️")

# programmatic navigation (set BEFORE the tabs widget is created)
if ss.get("goto_tab"):
    ss["main_tab"] = ss.pop("goto_tab")
tabs = st.tabs(TAB_LABELS, key="main_tab", on_change="rerun")
_active = ss.get("main_tab") or TAB_LABELS[0]


def is_active(i: int) -> bool:
    o = tabs[i].open
    return bool(o) if o is not None else TAB_LABELS[i] == _active


# ============================================================================ tab 1: email -> changes
def email_html(email: str, items: list[tuple[int, int, str, bool]]) -> str:
    cuts = sorted({0, len(email)} | {s for s, _, _, _ in items} | {e for _, e, _, _ in items})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        seg = html.escape(email[a:b]).replace("\n", "<br>")
        cover = [it for it in items if it[0] <= a and b <= it[1]]
        if cover:
            cls = "" if all(c[3] for c in cover) else ' class="unv"'
            seg = f"<mark{cls}>{seg}</mark>"
        seg += "".join(f"<sup>{html.escape(it[2])}</sup>" for it in items if it[1] == b)
        out.append(seg)
    return "".join(out)


def find_quote(email: str, quote: str) -> tuple[int, int] | None:
    if not quote:
        return None
    i = email.find(quote)
    if i >= 0:
        return i, i + len(quote)
    words = quote.split()
    if words:
        m = re.search(r"\s+".join(re.escape(w) for w in words), email, re.I)
        if m:
            return m.start(), m.end()
    return None


def tab_email() -> None:
    ext = EmailExtraction.model_validate(cached_extract(inp["email"], inp["use_llm"]))
    items = []
    for c in ext.changes:
        pos = find_quote(inp["email"], c.source_quote)
        if pos:
            items.append((pos[0], pos[1], c.id, c.quote_verified))
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("**Original email** · highlighted = the exact words each change was taken from")
        st.markdown(f'<div class="mailbox">{email_html(inp["email"], items)}</div>', unsafe_allow_html=True)
        n_ok = sum(1 for c in ext.changes if c.quote_verified)
        st.caption(f"{n_ok} of {len(ext.changes)} quotes verified verbatim · extractor: {ext.extractor}")
        for u in ext.unclear_points:
            st.warning(u, icon="⚠️")
    with right:
        st.markdown(f"**{len(ext.changes)} changes extracted**")
        for c in ext.changes:
            ok = c.quote_verified and bool(find_quote(inp["email"], c.source_quote))
            badge = pill("✅ quote verified", "ok") if ok else pill("⚠️ quote not found verbatim", "warn")
            ground = "" if c.value_grounded else " " + pill("⚠️ value not in email", "warn")
            cur = (f'<span class="cur">{html.escape(c.current_value_hint)}</span> → '
                   if c.current_value_hint else "")
            new = html.escape(c.new_value) if c.new_value else ("<i>(hold / remove)</i>")
            st.markdown(
                f'<div class="chg"><div class="t">{html.escape(c.id)} · {html.escape(c.element)} '
                f'<span class="pill mute">{html.escape(c.action)}</span> {badge}{ground} '
                f'<span class="pill">conf {c.confidence:.0%}</span></div>'
                f'<div class="v">{cur}<b>{new}</b></div>'
                f'<div class="q">“{html.escape(c.source_quote)}”</div></div>', unsafe_allow_html=True)


# ============================================================================ tab 2: questions
def apply_answers(answers: dict[str, str], goto: bool = True) -> bool:
    """Re-run the analysis with the answers. Reviewer decisions are NEVER dropped: they are keyed by
    the stable row key and shown with a "changed since your decision" badge if the row moved."""
    old = {r.key: r.status for r in ss.brief.rows}
    try:
        with st.spinner("Re-running analysis with your answers..."):
            d = run_analysis(inp["pdf"], inp["pdf_hash"], inp["email"], inp["spec"], inp["spec_hash"],
                             json.dumps(answers, sort_keys=True), inp["use_llm"], inp["llm"]["mode"])
        nb = load_brief(d)
    except Exception as e:
        st.error(f"Could not apply the answers: {type(e).__name__}: {e}")
        return False
    changed = sum(1 for r in nb.rows if r.key in old and old[r.key] != r.status)
    added = sum(1 for r in nb.rows if r.key not in old)
    ss.brief, ss.answers, ss.draft = nb, answers, {}
    ss.run_id += 1                  # fresh widget keys: stale table selections / form values are cleared
    bump()
    ss.toast = (f"Brief updated: {len(answers)} answer(s) applied, {changed} row(s) changed status"
                + (f", {added} new" if added else "") + ".")
    if goto:
        ss.goto_tab = TAB_BRIEF
    return True


def _on_choice(qid: str, wkey: str) -> None:
    v = ss.get(wkey)
    ss.draft.setdefault(qid, {})["choice"] = None if v is None else opt_text(v)


def _on_free(qid: str, wkey: str) -> None:
    ss.draft.setdefault(qid, {})["free"] = ss.get(wkey) or ""


def cur_vals(q) -> tuple[str | None, str]:
    """Current (choice, free text) of a question: unsaved draft, else your applied answer, else the
    auto-resolved default."""
    opts = [opt_text(o) for o in q.options]
    d = ss.draft.get(q.id)
    if d is not None:
        return d.get("choice"), d.get("free", "")
    a = ss.answers.get(q.id)
    if a is None and q.answered_by == "auto":
        a = q.answer
    if a is None:
        return None, ""
    return (a, "") if a in opts else (None, a)


def cur_answer(q) -> str | None:
    choice, free = cur_vals(q)
    return (free or "").strip() or choice or None


def collect_answers(qs) -> dict[str, str]:
    """Your answers only: an auto-resolved default is sent back only if you changed it."""
    out = {}
    for q in qs:
        a = cur_answer(q)
        if not a:
            continue
        if q.answered_by == "auto" and q.id not in ss.answers and a == q.answer:
            continue
        out[q.id] = a
    return out


def question_widgets(q) -> None:
    choice, free = cur_vals(q)
    if q.options:
        texts = [opt_text(o) for o in q.options]
        wkey = f"qa_{ss.run_id}_{q.id}"
        st.radio("Answer", q.options, index=texts.index(choice) if choice in texts else None,
                 key=wkey, format_func=lambda o: re.sub(r"\s*\[recommended\]", "", opt_text(o)),
                 label_visibility="collapsed", on_change=_on_choice, args=(q.id, wkey))
    if q.allow_free_text or not q.options:
        wkey = f"qt_{ss.run_id}_{q.id}"
        st.text_input("Or type your own answer", value=free, key=wkey,
                      placeholder="optional: type your own answer (overrides the option above)",
                      on_change=_on_free, args=(q.id, wkey))


def tab_questions() -> None:
    qs = list(brief.questions)
    if not qs:
        st.success("Nothing to decide: the email, the artwork and the rules agree.")
        return
    essential = [q for q in qs if q.essential]
    handled = [q for q in qs if not q.essential]
    n_open = sum(1 for q in essential if not q.answer)
    if essential:
        st.markdown(f"**{n_open} decision{'s' if n_open != 1 else ''} only you can make**"
                    + (f" (of {len(essential)})" if n_open != len(essential) else "")
                    + " — the brief marks the affected rows TBC until you answer.")
    for q in essential:
        with st.container(border=True):
            badge = f"  {pill('answered', 'ok')}" if ss.answers.get(q.id) else ""
            st.markdown(f"**{q.text}**{badge}", unsafe_allow_html=True)
            aff = affects_text(brief, q.affects)
            st.caption(f"Why: {q.why}" + (f"  ·  Affects {aff}" if aff else ""))
            question_widgets(q)
    if handled:
        n_auto = sum(1 for q in handled if q.answered_by == "auto")
        with st.expander(f"Answered for you ({n_auto}) — the law, the email or today's pack decides these. "
                         "Open to review or change any of them.", expanded=not essential):
            for q in handled:
                who = "your answer" if q.answered_by == "user" else "auto-resolved"
                st.markdown(f'<div class="autoq"><div>{html.escape(q.text)}</div>'
                            f'<div class="a">→ {html.escape(re.sub(r"\s*\[recommended\]", "", q.answer or "(open)"))} '
                            f'{pill(who, "ok" if q.answered_by == "user" else "mute")}</div>'
                            + (f'<div class="w">{html.escape(q.auto_reason)}</div>' if q.answered_by == "auto" else "")
                            + "</div>", unsafe_allow_html=True)
                with st.popover("Change"):
                    st.caption(f"Why we ask: {q.why}")
                    question_widgets(q)
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Apply and update the brief", type="primary"):
        if apply_answers(collect_answers(qs), goto=True):
            st.rerun()
    if ss.answers and c2.button("Reset to defaults"):
        if apply_answers({}, goto=False):
            st.rerun()


# ============================================================================ tab 3: revision brief
def _dashed_rect(d: ImageDraw.ImageDraw, box, rgb, width: int, dash: int = 9, gap: int = 6) -> None:
    x0, y0, x1, y1 = box
    col = rgb + (255,)
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = max(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5, 1e-6)
        ux, uy = (bx - ax) / length, (by - ay) / length
        t = 0.0
        while t < length:
            e = min(t + dash, length)
            d.line([(ax + ux * t, ay + uy * t), (ax + ux * e, ay + uy * e)], fill=col, width=width)
            t += dash + gap


def draw_overlay(img: Image.Image, shapes: list[tuple[str, tuple, str | None, tuple]], scale: float,
                 ox: float, oy: float, width: int, panel_boxes: list[tuple] | None = None,
                 label_div: int = 40) -> Image.Image:
    """shapes: [(kind "rect"|"zone", bbox_pt, label or None, rgb)]; px = pt*scale - origin.
    Panel outlines are thin grey dashes (the dieline guides are switched off)."""
    img = img.convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    try:
        font = ImageFont.load_default(size=max(14, int(img.width / label_div)))   # readable once the image is shrunk to fit
    except Exception:
        font = ImageFont.load_default()

    def px(bb):
        return (bb[0] * scale - ox, bb[1] * scale - oy, bb[2] * scale - ox, bb[3] * scale - oy)

    for pb in panel_boxes or []:
        _dashed_rect(d, px(pb), (130, 130, 130), 1, dash=6, gap=5)
    tags = []
    for kind, bb, label, rgb in shapes:
        x0, y0, x1, y1 = px(bb)
        if kind == "zone":
            _dashed_rect(d, (x0, y0, x1, y1), rgb, max(2, width))
        else:
            d.rectangle([x0, y0, x1, y1], outline=rgb + (255,), width=width, fill=rgb + (38,))
        if label:
            tags.append((x0, y0, x1, y1, label, rgb))
    placed: list[tuple[float, float, float, float]] = []
    W, H = img.size

    def hits(c):
        return sum(max(0.0, min(c[2], p[2]) - max(c[0], p[0])) * max(0.0, min(c[3], p[3]) - max(c[1], p[1]))
                   for p in placed)

    for x0, y0, x1, y1, label, rgb in tags:
        l, t, r, b = d.textbbox((0, 0), label, font=font)
        w, h = r - l + 8, b - t + 6
        cands = [(x0, y0 - h), (x0 - w - 1, y0), (x1 + 1, y0), (x0, y1), (x0 + w + 2, y0 - h), (x0 + 2 * w + 4, y0 - h)]
        cands = [c for c in cands if c[0] >= 0 and c[1] >= 0 and c[0] + w <= W and c[1] + h <= H] or [(max(x0, 0), max(y0 - h, 0))]
        tx, ty = min(cands, key=lambda c: (hits((c[0], c[1], c[0] + w, c[1] + h)), cands.index(c)))
        placed.append((tx, ty, tx + w, ty + h))
        d.rectangle([tx, ty, tx + w, ty + h], fill=rgb + (255,))
        d.text((tx + 4, ty + 2 - t), label, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(img, layer).convert("RGB")


def artwork_view(sel: list[BriefRow], zoom: bool) -> None:
    panels, page_bb = panels_of(pdf_for_view, pdf_hash)
    shown = sel if sel else list(brief.rows)
    shapes, rect_pts = [], []
    for r in shown:
        rgb = DEC_RGB.get(resolve(r, ss.overrides)[0], (217, 38, 38))
        for i, (kind, rr) in enumerate(row_shapes(r, panels)):
            shapes.append((kind, tuple(rr), r.id if i == 0 else None, rgb))
            rect_pts.append(tuple(rr))
    clip = None
    if sel and zoom and rect_pts:
        u = pymupdf.Rect(rect_pts[0])
        for x in rect_pts[1:]:
            u |= pymupdf.Rect(x)
        cx, cy = (u.x0 + u.x1) / 2, (u.y0 + u.y1) / 2
        inside = [pymupdf.Rect(p[1]) for p in panels if p[1][0] <= cx <= p[1][2] and p[1][1] <= cy <= p[1][3]]
        base = inside[0] if inside and u.width < 0.9 * page_bb[2] else u
        if inside and u.width < 0.9 * page_bb[2]:
            base = base | u
        x0, y0, x1, y1 = base.x0 - 8, base.y0 - 14, base.x1 + 8, base.y1 + 8
        clip = (max(0, x0), max(0, y0), min(page_bb[2], x1), min(page_bb[3], y1))
    pbs = [p[1] for p in panels]
    if clip:
        png, s, ox, oy = render_clip(pdf_for_view, pdf_hash, clip)
        out = draw_overlay(Image.open(io.BytesIO(png)), shapes, s, ox, oy, width=3, panel_boxes=pbs,
                           label_div=36)
    else:
        png, s = render_full(pdf_for_view, pdf_hash)
        out = draw_overlay(Image.open(io.BytesIO(png)), shapes, s, 0, 0, width=2 if not sel else 3,
                           panel_boxes=pbs, label_div=46)
    st.image(out, width="stretch")
    for r in (not_on_artwork(sel, panels) if sel else []):
        st.info(f"**{r.id}** is not on the artwork: {r.location}.", icon="🗂️")
    leg = "".join(f'<span><i class="dot" style="background:{DEC_HEX[k]}"></i>{lbl}</span>'
                  for k, lbl in (("Accept", "Change"), ("Needs input", "Needs input"), ("Hold", "Hold"),
                                 ("Reject", "Rejected")))
    st.markdown(f'<div class="legend">{leg}<span>- - dashed box = target zone (nothing printed there yet)</span></div>',
                unsafe_allow_html=True)
    off = not_on_artwork(list(brief.rows), panels)
    if off:
        st.caption("Not on the artwork: " + ", ".join(f"{r.id} ({r.element})" for r in off))


def finding_block(f) -> None:
    st.markdown(f"**{f.id} · {f.title}**")
    st.write(f.detail)
    for e in f.evidence:
        st.markdown(f"- {e}")
    bits = []
    if f.citation:
        bits.append(f"📎 {f.citation}")
    if f.question_id:
        bits.append(f"question {f.question_id} (Your decisions tab)")
    if bits:
        st.caption(" · ".join(bits))
    st.divider()


def detail_card(r: BriefRow) -> None:
    d_now, nv_now = resolve(r, ss.overrides)
    stt = state_of(r)
    ev = "".join(f"<li>{html.escape(e)}</li>" for e in r.evidence)
    qs = ", ".join(r.question_ids)
    risk = getattr(r, "compliance_risk", None)
    chg = (" " + pill("⚑ changed since your decision", "warn")) if changed_since_decision(r, ss.overrides) else ""
    open_q = [q for q in brief.questions if q.id in r.question_ids and not q.answer]
    st.markdown(
        f'<div class="detail"><b>{html.escape(r.id)} · {html.escape(r.element)}</b> '
        f'{pill(STATE_ICON[stt] + " " + STATE_SHOW.get(stt, stt), STATE_PILL[stt])} '
        f'{pill(FOUND_ICON.get(found_by(r), found_by(r)))}{chg}'
        + (f'<div class="plain">{html.escape(r.plain_reason)}</div>' if r.plain_reason else "")
        + (f'<div class="k">What the AI said</div>{html.escape(r.ai_note)}' if r.ai_note else "")
        + (f'<div class="k">Compliance risk</div><b style="color:#9B2A1F">{html.escape(risk)}</b>' if risk else "")
        + f'<div class="k">Where</div>{html.escape(r.location)}'
        + (f'<div class="k">Waiting on your decision</div>{html.escape("; ".join(q.text for q in open_q))}'
           if open_q else "")
        + "</div>", unsafe_allow_html=True)
    with st.expander("Full reason, rule citation and evidence"):
        st.markdown(f"**Reason for change:** {r.reason}")
        st.markdown(f"**Source:** {source_text(r)}  ·  {src_badge(r)}  ·  confidence {r.confidence:.0%}")
        if r.citation and r.citation not in source_text(r):
            st.markdown(f"**Rule:** {r.citation}")
        if r.evidence:
            st.markdown("**Evidence**\n" + "\n".join(f"- {e}" for e in r.evidence))
    with st.form(f"edit_{r.key}_{ss.ver}", border=False):
        c1, c2 = st.columns([1, 3])
        dec = c1.selectbox("Decision", DECISIONS, index=DECISIONS.index(d_now), key=f"dec_{r.key}_{ss.ver}")
        nv = c2.text_area("New value (editable)", value=nv_now, height=100, key=f"nv_{r.key}_{ss.ver}")
        saved = st.form_submit_button("Save", type="primary")
    if saved:
        if dec == "Accept" and nv.strip() != r.new_value.strip():
            dec = "Edit"
        set_decision(r, dec, nv)
        bump()
        st.rerun()


def tab_brief() -> None:
    if not brief.rows:
        st.info("No changes were extracted from this email.")
        return
    n_prop = sum(1 for r in brief.rows if resolve(r, ss.overrides)[0] == "Accept"
                 and not is_reviewed(r, ss.overrides) and r.tier in (None, "confirmed")
                 and not is_open(r, ss.overrides))
    t1, t2 = st.columns([1.2, 4])
    t1.button(f"Accept all ready rows ({n_prop})", on_click=accept_all_proposed, disabled=n_prop == 0,
              type="primary", key=f"acc_all_{ss.ver}",
              help="Marks every row shown as '• Ready' as accepted by you.")
    t2.caption(f"{len(brief.rows)} rows · {summary_line(brief, ss.overrides)} · "
               f"{cnt['reviewed']} of {len(brief.rows)} reviewed by you")
    orphans = [k for k in ss.overrides if k not in by_key]
    if orphans:
        st.caption(f"{len(orphans)} earlier decision(s) refer to rows that no longer exist ({', '.join(orphans)}); "
                   "they are kept in your session but not exported.")

    left, right = st.columns([36, 64], gap="large")
    df = pd.DataFrame([{
        "#": f"{STATE_ICON[state_of(r)]} {r.id}", "What": r.element, "Now on the pack": r.current_value,
        "Change to": resolve(r, ss.overrides)[1], "Why": r.plain_reason, "Found by": FOUND_ICON.get(found_by(r)),
        "Status": state_label(r), "Type": tier_text(r)} for r in brief.rows])
    sel_rows: list[BriefRow] = []
    with right:
        st.markdown("**Brief for the agency** · click a row (or several) to see it on the artwork")
        cfg = {
            "#": st.column_config.TextColumn("#", width=58, pinned=True),
            "What": st.column_config.TextColumn("What", width=110),
            "Now on the pack": st.column_config.TextColumn("Now on the pack", width=100),
            "Change to": st.column_config.TextColumn("Change to", width=135),
            "Why": st.column_config.TextColumn("Why", width=140),
            "Found by": st.column_config.TextColumn("Found by", width=112),
            "Status": st.column_config.TextColumn("Status", width=104),
            "Type": st.column_config.TextColumn("Type", width=120),
        }
        event = st.dataframe(df, key=f"rows_tbl_{ss.run_id}", on_select="rerun", selection_mode="multi-row",
                             hide_index=True, width="stretch", height="content",
                             column_config=cfg)
        sel_rows = [brief.rows[i] for i in event.selection.rows if i < len(brief.rows)]
        with st.expander("Select by row number (alternative to clicking)"):
            pick = st.multiselect("Rows", [r.key for r in brief.rows], key=f"pick_{ss.run_id}",
                                  label_visibility="collapsed",
                                  format_func=lambda k: f"{by_key[k].id} · {by_key[k].element}" if k in by_key else k)
        if not sel_rows:
            sel_rows = [by_key[k] for k in pick if k in by_key]

        # ---- selected-row panel
        if not sel_rows:
            st.caption("Nothing selected: the artwork shows every row. "
                       "Click a row to zoom to it and accept, edit or reject it.")
        else:
            keys = [r.key for r in sel_rows]
            b1, b2, b3, _ = st.columns([1, 1, 1, 2])
            b1.button(f"Accept ({len(keys)})", on_click=bulk, args=(keys, "Accept"), width="stretch",
                      key=f"acc_{ss.ver}")
            b2.button(f"Reject ({len(keys)})", on_click=bulk, args=(keys, "Reject"), width="stretch",
                      key=f"rej_{ss.ver}")
            b3.button("Reset", on_click=bulk, args=(keys, None), width="stretch", key=f"rst_{ss.ver}")
        if len(sel_rows) == 1:
            detail_card(sel_rows[0])

        # the 6 required columns, all together, plus status: what a reviewer expects to see
        with st.expander("Full brief table (as sent: element, current value, new value, location, reason, source)"):
            full = pd.DataFrame([{
                "#": r.id, "Element": r.element, "Current value on artwork": r.current_value,
                "New value": resolve(r, ss.overrides)[1], "Location on artwork": r.location,
                "Reason for change": r.reason, "Source": source_text(r), "Status": status_text(r, ss.overrides)}
                for r in brief.rows])
            assert list(full.columns[:7]) == BRIEF_COLUMNS
            st.dataframe(full, hide_index=True, width="stretch", height="content",
                         column_config={"#": st.column_config.TextColumn(width=50),
                                        "Reason for change": st.column_config.TextColumn(width=320),
                                        "Source": st.column_config.TextColumn(width=260),
                                        "New value": st.column_config.TextColumn(width=240)})

    with left:
        vm = st.radio("View", ["Zoom to panel", "Full artwork"], horizontal=True, label_visibility="collapsed",
                      key="view_mode")
        artwork_view(sel_rows, vm == "Zoom to panel")

    st.markdown("&nbsp;")
    with st.expander(f"Conflicts ({len(brief.conflicts)})"):
        for f in brief.conflicts:
            finding_block(f)
        if not brief.conflicts:
            st.write("None.")
    with st.expander(f"Noticed — pre-existing, out of scope ({len(brief.noticed)})"):
        st.caption("Found on the artwork but not part of this request, so they are NOT changed here.")
        for f in brief.noticed:
            finding_block(f)
        if not brief.noticed:
            st.write("None.")
    with st.expander(f"Do not change ({len(brief.do_not_change)})"):
        for k in brief.do_not_change:
            st.markdown(f"- **{k.element}** · {k.location} — {k.reason}")
    with st.expander(f"Related documents ({len(brief.related_documents)})"):
        for dlabel in brief.related_documents:
            st.markdown(f"- {dlabel}")


# ============================================================================ tab 4: export
def tab_export() -> None:
    opened = [r for r in open_rows(brief, ss.overrides) if resolve(r, ss.overrides)[0] != "Reject"]
    st.markdown(f"**{cnt['in_final_brief']} rows** will be in the final brief · {summary_line(brief, ss.overrides)}"
                + (f" · the {cnt['rejected']} rejected row(s) are excluded but kept in the audit." if cnt["rejected"] else "."))
    ready = True
    if opened:
        what = {"Awaiting data": "waiting on numbers from the product team / lab",
                "Needs input": "needs your decision", "Hold": "on hold"}
        lines = "\n".join(f"- **{r.id}** {r.element} — {what.get(state_of(r), state_of(r).lower())}"
                           for r in opened)
        st.warning(f"{len(opened)} row(s) are not final yet (marked TBC / HOLD):\n\n{lines}", icon="⚠️")
        ready = st.checkbox("Release with TBC/HOLD items clearly marked", key=f"release_ok_{ss.run_id}",
                            help="They stay in the brief marked TBC / HOLD; the PDF shows a banner and the "
                                 "proof colours them amber / purple.")
    else:
        st.success("All rows are decided. Nothing is marked TBC or HOLD.", icon="✅")
    if cnt["awaiting_review"]:
        st.caption(f"{cnt['awaiting_review']} proposed row(s) have not been reviewed by you; they are exported "
                   "as 'CHANGE (proposed)' and recorded reviewed=false in the audit. "
                   "Use 'Accept all ready rows' on the brief tab to confirm them.")
    if cnt["questions_open"]:
        st.caption(f"{cnt['questions_open']} question(s) are still unanswered; the related rows stay marked TBC.")
    outline_keep = st.checkbox("Outline do-not-change text on the proof (best effort)", value=False)

    if not ready:
        st.info("Tick the box above to enable the downloads.")
        return
    em_ok = bool(inp.get("email_path"))
    files = {"artwork_pdf": inp["pdf"], "content_sheet": inp["spec"],
             "email": inp["email_path"] if em_ok else None}
    pkg = cached_exports(brief.model_dump_json(), json.dumps(ss.overrides, sort_keys=True), inp["pdf"],
                         inp["pdf_hash"] + inp["spec_hash"], outline_keep, json.dumps(ss.answers, sort_keys=True),
                         json.dumps(inp["llm"]), json.dumps(files), inp["email"], bool(opened))
    cols = st.columns(4)
    specs = [("xlsx", "Brief (XLSX)", "revision_brief.xlsx",
              "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
              "7 sheets incl. Questions & answers and Audit"),
             ("pdf", "Brief (PDF)", "revision_brief.pdf", "application/pdf",
              "Landscape: table, do-not-change, conflicts, open questions"),
             ("proof", "Annotated proof (PDF)", "annotated_proof.pdf", "application/pdf",
              "Original artwork + numbered boxes + legend page"),
             ("audit", "Audit (JSON)", "brief_audit.json", "application/json",
              "Brief, decisions, answers, AI status, input hashes")]
    for col, (k, lab, fn, mime, hint) in zip(cols, specs):
        with col:
            with st.container(border=True):
                st.markdown(f"**{lab}**")
                st.caption(f"{hint} · {len(pkg[k]) / 1024:,.0f} KB")
                st.download_button("Download", pkg[k], file_name=fn, mime=mime, key=f"dl_{k}",
                                   width="stretch", on_click="ignore",
                                   type="primary" if k == "proof" else "secondary")


# ============================================================================ render ONLY the active tab
for _i, _fn in enumerate((tab_email, tab_questions, tab_brief, tab_export)):
    with tabs[_i]:
        if is_active(_i):
            _fn()
