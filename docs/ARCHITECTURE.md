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
Without optional-content layers (most real files), the parser falls back to generic geometry: panels from large painted rectangles (`_panels_from_shapes`; PDP = the panel with the net quantity and the largest type), else the page as one label; barcodes from groups of thin vector bars or stroked lines with their digits absorbed (`_barcode_rects`); single-line text objects merged into blocks, a heading such as "INGREDIENTS" absorbing its lines (`_merge_blocks`); and roles from wording, typography and position (`_role`, `_context_roles`). `PRODUCT_CONFIG` is only an override for the sample.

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
- AI proposes, rules verify (optional): Gemini receives the printed elements and the email's changes, never the rulebook rows, and lists every knock-on change it expects (`ai_propose_impacts`). `verify_ai_impacts` then compares the two independent lists. An AI impact that names a real element and matches a rule row (by element id plus `ai_match` keywords in `impact_rules.yaml`) marks that row `verified` ("AI + rule") and adds the AI's own words as `ai_note`. A rule row the AI missed is `rule_only`. An AI impact on a real element that no rule covers becomes an `ai_only` row (source `ai`, confidence capped at 0.6, `needs_input`, for human review). Ids not on the artwork are dropped and counted (`rejected_invented`), and impacts that only restate the email are ignored. The prompt is built from the email's changes, not from answers, so the AI call is cached and stable while the person answers questions. If the AI is off or fails, rows are marked `rules_mode` and the brief is unchanged.
- Logo labelling (`app/vision.py`, optional): Gemini vision names cropped marks (brand logo, certification marks) so the do-not-change list is readable. Labels under 0.6 confidence are ignored.

### 5. Questions, auto-resolve and answers
Anything the engine cannot compute becomes a `Question` with options, a one-sentence reason with citation, and the rows it affects. A question whose answer follows from the law, the email or today's pack carries a `default` in the rulebook (option, optional `when` condition, plain-language `why`): for example keeping a serving size printed with its unit (a pack-size change never changes the serving by itself; a serving printed without a unit is essential), merging a replacement into an ingredient already on the list, removing a NO ADDED SUGAR badge the new recipe makes false, or listing a replacement ingredient the way the one it replaces is listed today. `analyze(..., auto_resolve=True)` applies those defaults in passes until they are stable, labels them `answered_by="auto"` with the reason, and sets `essential=False`; rows they settle get source type `auto` ("Auto-resolved: …"). Only questions with no safe default stay essential (on the sample: the date-syrup percentage and position, the carton, and the serving size, which prints no unit and does not add up to the net weight). Defaults never assume a fact nobody stated: organic status is defaulted to "Organic" only when the email says organic and the replaced ingredient is organic today, and the barcode stays HOLD. A person's answer always overrides a default. Answers are applied by re-running `analyze(..., answers=...)`: rows change status (needs input to proposed), new values are filled in (for example a chosen serving size gives the servings count), and a decision already made by the reviewer is kept by stable row key and flagged "changed since your decision" if the row moved.

### 6. Brief model (`app/models_brief.py`)
Every row gets a `tier` at the end of `analyze`: `confirmed` (an email instruction or a rule-verified consequence), `needs_info` (needs_input or hold: genuinely missing information) or `recommendation` (a builder marked it `optional`, or an AI-only finding). Keep instructions from the email (`EmailExtraction.keep`) are resolved to elements by `_Analyzer.resolve_keeps` (printed text first, then the noun mapped to a role) and become do-not-change constraints quoting the email; a row touching one is a conflict.
See data contracts below. Statuses: `proposed`, `needs_input`, `hold`, `accepted`, `edited`, `rejected`.

### 7. Review UI (`app/ui.py`, Streamlit)
Four tabs in business language: What the email asks (email with highlighted quotes and verified badges), Your decisions (only the essential questions, then a collapsed "Answered for you" list where each default can be changed), Brief for the agency (table with What / Now on the pack / Change to / Why / Found by / Status, plus the artwork with row highlight; a detail card leads with the plain reason and what the AI said, with the full reason, rule citation and evidence one click away; accept all ready rows, accept, edit, reject), Send. Header chips count rows Ready for the agency, Decisions needed from you, Waiting on numbers (every question answered, a value from the product team still pending) and Found beyond the email (AI found / rules caught). The sidebar shows whether AI is live, cache-only or unavailable.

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
| `BriefRow` | `models_brief.py` | id, key, element, current_value, new_value, location, rects[], reason, plain_reason, source, source_type (email, rule, user, spec, ai, auto), citation, category (explicit, derived), status, confidence, question_ids, evidence[], ai_suggested, verification (verified, rule_only, ai_only, rules_mode), ai_note, compliance_risk |
| `Question` | same | id, text, why, options[], affects[], answer, answered_by (user, auto), essential, auto_reason |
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
| Element-id validation and rule cross-check of AI impacts | `impact.verify_ai_impacts` | model referencing things not on the artwork; unchecked AI claims passed off as rules |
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
