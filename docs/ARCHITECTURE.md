# Architecture

![Architecture](architecture.png)

Principle: geometry and arithmetic are deterministic; the model only reads language and suggests extras. Nothing the model returns is trusted without a check, and every stage works without it.

## Pipeline

### 1. Artwork parser (`app/artwork.py`)
Deterministic. No model.

- Reads `page.get_texttrace()` from PyMuPDF: spans with exact text, bounding box, font, size and the optional-content group (layer) each was drawn on. Duplicate glyph and stroke copies are dropped.
- Non-printing layers (`Dimensions and text`, cut, crease, glue, bleed and similar) are not treated as artwork. The `Dimensions and text` layer is kept only for its guide labels ("Front panel / Principal Display Panel"), which name the panels. If a PDF has no layer called `DESIGN`, every span not on a non-print layer is treated as printable.
- Panel derivation: panel rectangles come from connected line segments on the `Artwork panel` layer and are named from the nearest guide label or position. The front panel is flagged `is_pdp`.
- Spans from one content-stream text object become one unit, and units become elements: the US Nutrition Facts panel, the front-of-pack icon pills, and one element per text object otherwise. Roles (`ingredients`, `net_quantity`, `claim_badge`, ...) are keyword heuristics; the sample's product strings are in `PRODUCT_CONFIG`.
- Occlusion by paint order: a text unit fully inside a later-painted opaque rectangular fill is marked `visible=False` and listed in `occluded_text`. On the sample this finds a UK-style nutrition table hidden under the US panel.
- Barcode (layer `UPC A`), logos (clusters of vector drawings) and image placements become elements too.
- `find_text_ex` locates a string on the artwork with number-aware matching: a query that starts or ends with a digit may not be a fragment of a longer number.

### 2. Email extraction (`app/email_parser.py`)
- LLM path (when a Gemini API key exists): Gemini with a JSON schema returns changes, each with action (replace, remove, add, hold, keep), current and new value, a source quote and a confidence. "Keep" (explicit "leave X as is") is recorded as an unclear point, not as a change. The prompt forbids inferring knock-on changes.
- Rules fallback: a regex extractor for quoted replacements, pack-size changes, ingredient and sweetener swaps, and "leave the barcode empty". It respects negation ("do not change X").
- Verification, applied to both paths: the quote must appear in the email (words and numbers in order; curly quotes, spacing, case and `480 g` vs `480g` normalised). The new and current values must be found in the email (value grounding). A failure sets `quote_verified` or `value_grounded` to false and caps confidence at 0.3.

### 3. Spec parser (`app/spec.py`)
openpyxl reads the content sheet into `SpecSheet`: labelled fields plus the nutrition table by basis (250 g, 480 g, ...). Optional.

### 4. Impact engine (`app/impact.py`, `app/rules/impact_rules.yaml`)
- Declarative rulebook. `triggers` name a kind of change (net quantity change, serving size present, ingredient replace, sweetener added or changed, organic status, related documents). Each has `effects`: the row's element, new-value template, reason, citation, the question it raises and a base confidence. `questions`, `findings` (conflicts) and `noticed` (pre-existing issues) are in the same file. An expert can change wording or citations without touching Python. Placeholders such as `{grams}` are filled from computed values; unknown placeholders stay visible, and the alt-case eval checks that no placeholder or sample value leaks into another brief.
- Computations in Python: grams to oz and lb-oz (decimals at most 2, rounded down), servings rounding, PDP area and the minimum type height band from 21 CFR 101.7(i), percent-DV checks, sugar and animal-ingredient word lists, ingredient list edits (replace, remove, insert near an anchor).
- Conflict detectors: spec vs artwork field comparison, claim vs recipe (NO ADDED SUGAR vs sugar ingredients, vegan claim vs honey), barcode vs print readiness, net quantity missing from the PDP, hidden text, "may contain" listing an actual ingredient, implausible nutrition values.
- Locations come only from `app/locate.py` and the element geometry.
- LLM ripple pass (optional): Gemini receives the visible elements not already covered, the changes and the existing rows, and returns additional impacts. Each must name an existing `element_id`; others are dropped. Resulting rows are tagged `ai_suggested`, source `ai`, confidence capped at 0.6, status `needs_input`.
- Logo labelling (`app/vision.py`, optional): Gemini vision names cropped marks (brand logo, certification marks) so the do-not-change list is readable. Labels under 0.6 confidence are ignored.

### 5. Questions and answers
Anything undecidable becomes a `Question` with options, a one-sentence reason with citation, and the rows it affects. Answers are applied by re-running `analyze(..., answers=...)`: rows change status (needs input to proposed), new values are filled in (for example a chosen serving size gives the servings count), and a decision already made by the reviewer is kept by stable row key and flagged "changed since your decision" if the row moved.

### 6. Brief model (`app/models_brief.py`)
See data contracts below. Statuses: `proposed`, `needs_input`, `hold`, `accepted`, `edited`, `rejected`.

### 7. Review UI (`app/ui.py`, Streamlit)
Four tabs: Email to changes (email with highlighted quotes and verified badges), Questions, Revision brief (table plus artwork with row highlight; accept, edit, reject; conflicts, noticed, do-not-change, related documents), Export. The sidebar shows whether AI is live, cache-only or unavailable.

### 8. Exports (`app/export.py`, `app/proof.py`)
One decision set feeds all four outputs, so they agree: XLSX (7 sheets incl. questions and audit), PDF brief, annotated proof PDF (original artwork with numbered boxes, amber for needs-input, purple for hold, dashed target zones, legend page) and audit JSON (brief, decisions, answers, AI status, SHA-256 of inputs). Rejected rows are excluded from the final brief but kept in the audit. Export asks for acknowledgement when TBC or HOLD rows remain.

## Data contracts

| Model | File | Key fields |
|---|---|---|
| `ArtworkModel` | `models_artwork.py` | `panels[]` (name, bbox, is_pdp), `elements[]`, `occluded_text[]`, `warnings[]` |
| `ArtworkElement` | same | id, text, kind (text, barcode, logo, image), role, panel, bbox (PDF points), font, size, layer, visible, lines[] |
| `ChangeRequest` | `models_change.py` | id, element, action, current_value_hint, new_value, source_quote, quote_verified, value_grounded, confidence |
| `EmailExtraction` | same | changes[], unclear_points[], extractor (llm or rules) |
| `SpecSheet` | same | fields, nutrition, nutrition_by_basis |
| `BriefRow` | `models_brief.py` | id, key, element, current_value, new_value, location, rects[], reason, source, source_type (email, rule, user, spec, ai), category (explicit, derived), status, confidence, question_ids, evidence[], ai_suggested, compliance_risk |
| `Question` | same | id, text, why, options[], affects[], answer |
| `Finding` | same | id, kind (conflict, noticed), title, detail, evidence, citation, question_id |
| `Brief` | same | rows, questions, conflicts, noticed, do_not_change, related_documents, meta (llm_mode, model, extractor, inputs, generated_at) |

## Trust mechanisms

| Mechanism | Where | Failure it prevents |
|---|---|---|
| Verbatim quote check | `email_parser.verify_quote` | invented or paraphrased requests |
| Value grounding | `email_parser.verify_changes_ex` | model inventing a "new value" |
| Geometry from PDF only | `artwork.py`, `locate.py` | hallucinated locations |
| Number-aware text match | `artwork.find_text_ex` | `480g` matched inside `4800g` |
| Layer filtering and occlusion by paint order | `artwork.py` | guide text or covered text treated as printed copy |
| Cited rulebook | `impact_rules.yaml` | uncited or untraceable regulatory claims |
| Arithmetic in Python | `impact.py` | model rounding errors in oz, servings |
| Element-id validation of AI rows | `impact.llm_ripple` | model referencing things not on the artwork |
| Confidence cap 0.6 and needs-input for AI rows | `impact.py` | AI suggestions entering the brief unreviewed |
| `needs_input` and `hold` gating | `export.py`, UI | releasing a brief with unresolved items unnoticed |
| Do-not-change list, eval check for violations | `impact.build_keep`, `run_eval.py` | rows touching protected elements |
| Independent answer key and junk-brief self-test | `evals/` | an eval that cannot fail |
| Alt cases | `evals/alt_cases.py` | rules overfitted to the sample values |
| Graceful LLM fallback and cache | `llm.py` | a demo that breaks without network or credentials |

## Extending the rulebook

1. Add a trigger under `triggers:` in `app/rules/impact_rules.yaml` with a `when` description and `effects`. Each effect needs `element`, `new`, `reason`, `citation` and optionally `question` and `confidence`.
2. If it needs a question, add an entry under `questions:` (text, why, options; an option may be `{text: ..., needs: <var>}` to drop it when a value is missing).
3. Add any new placeholder value to the context in `app/impact.py` (the analyzer computes values and fills templates). Unknown placeholders stay visible, and `evals/alt_cases.py` fails if a placeholder or sample value leaks.
4. Add a conflict under `findings:` or a pre-existing issue under `noticed:` if the trigger implies one.
5. Add a key to `evals/expected_brief.yaml` and run `uv run python evals/run_eval.py`.

A trigger is activated from Python today (the analyzer decides which triggers a change fires); a purely YAML change can edit wording, citations and questions of existing triggers but a new kind of trigger needs a small code hook.
