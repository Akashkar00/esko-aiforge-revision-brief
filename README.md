# Artwork Change Brief

Turns a packaging change-request email and the carton's artwork PDF into a verified, cited revision brief and an annotated proof. It lists what the email asked for and what it did not mention but still forces someone to change. It settles the obvious decisions itself (from the law, the email and today's pack) and asks only the questions a person has to answer: 2 instead of 11 on the sample.

Built for the Esko AIForge hackathon, Problem 1. Sample: Dancing Fish "Berry Crunch" granola, 480 g to 600 g.

**Live demo:** https://esko-artwork-change-brief.streamlit.app (Streamlit Community Cloud, live Gemini). Leave "Use sample" on and click **Analyze**. Demo video (1:49): [docs/demo.mp4](docs/demo.mp4). The app may take about 30 s to wake if it has been idle.

![Architecture](docs/architecture.png)

| Email to changes | Revision brief with artwork highlight | Annotated proof |
|---|---|---|
| ![email](docs/screenshot_email.png) | ![brief](docs/screenshot_brief.png) | ![proof](docs/screenshot_proof.png) |

## What it finds

On the sample (rules-only run): 5 changes requested, 12 more derived, 8 conflicts, 7 pre-existing issues noticed, 19 elements on a do-not-change list. Of the 11 questions, 9 are answered automatically with a stated reason (and can be changed); 2 are left for you: the date syrup percentage and position, and whether the 25 % larger fill fits the carton. Before your answers 9 of 17 rows are ready for the agency; after them, 0 decisions remain and the open rows wait only on numbers from the product team (new nutrition values, percentages).

**Requested in the email (5)**

1. Net quantity `480g` to `600g`, written as `NET WT 21.16 OZ (1 LB 5.16 OZ) 600g` (21 CFR 101.7(d), (j)(1)).
2. Oil: `Vegetable Oil (Rapeseed and Sunflower...)` to Sunflower Oil.
3. Honey (1%) to Date Syrup.
4. Marketing copy replaced. Fit check: the new line needs about 4 lines where 3 exist.
5. Barcode left empty: kept as a placeholder with its quiet zone, status HOLD.

**Not in the email, derived from it (12)**

| Row | Finding | Basis |
|---|---|---|
| R6 | Net quantity is only on the back panel. It belongs on the PDP, bottom 30 %, at least 3/16 in (PDP area 31.8 sq in). | 21 CFR 101.7(e),(f),(i)(3) |
| R7, R8 | Servings: about 7 at 85 g or 10 at the 60 g RACC. The current serving size line has no unit or household measure. | 101.9(b)(8)(i), 101.12 Table 2 |
| R9 | Every Nutrition Facts value must be recalculated for the new recipe. | 101.9 |
| R10 | `Incl. 0g Added Sugars` is wrong once syrup is in the formula. | 101.9(c)(6)(iii) |
| R11 | The NO ADDED SUGAR badge on the top panel must go (date syrup, plus coconut sugar already present). | 101.60(c)(2) |
| R12 | UK-style %RI icons on the back disagree with the US panel and change with the recipe. | 101.9 |
| R13 | Ingredient order by weight and the 79 % oat figure need re-checking. | 101.4(a) |
| R14 | USDA Organic claim: are the new oil and syrup organic? | 7 CFR 205.301(b), 205.303(b)(1), 205.606 |
| R15 | Does the 25 % larger fill fit the existing carton, or is there a new dieline? | Packaging engineering check |
| R16 | Content sheet fields to update (12 listed), including the BPN. | Content sheet |
| R17 | Dietary statement: honey is gone, so "Suitable for Vegans" can stay, but the content sheet says "vegetarians". | vegan.org, content sheet |

The barcode row's reason and conflict C1 cite the GS1 "Declared Net Content" rule: a net content change needs a new GTIN.

**Conflicts raised as questions, not decided silently:** barcode empty vs print-ready (HOLD); honey 9 % in the content sheet vs 1 % on the artwork; content sheet and artwork disagree on the ingredient list, sodium and total carbohydrate; "vegetarians" vs "Vegans"; NO ADDED SUGAR vs sugar ingredients.

**Noticed, out of scope, not changed:** 8 servings x 85 g is 680 g, not 480 g; 45 mg cholesterol on a vegan product; printed %DV disagree with the amounts; calories do not match the macros; "may contain almonds, pecans, walnuts" while they are ingredients; a hidden UK nutrition table under the US panel (text that exists in the PDF but is covered); net quantity missing from the PDP.

## Why you can trust it

- **Quotes are verified.** Every extracted change carries a quote whose words and numbers must appear in the email in order. Cosmetic differences (curly quotes, spacing, `480 g` vs `480g`) are normalised; altered words or numbers fail. A failed quote, or a value that is not in the email, caps confidence at 0.3 and the UI flags it.
- **Geometry is deterministic.** Text, bounding boxes, panels, layers and hidden text come from the PDF itself (PyMuPDF text trace, optional-content layers, paint order). The model never decides where something is.
- **Number-aware matching.** `480g` will not match inside `4800g` or `1.480`, and a current value is located on a real artwork span or the row says so.
- **Rulebook with citations.** Derived rows come from a YAML rulebook (`app/rules/impact_rules.yaml`) that cites the CFR, GS1 or USDA section. Arithmetic (oz, servings, type height) is Python, not model output.
- **It asks only what it must.** A question whose answer follows from the law, the email or the current pack is answered automatically, labelled "auto-resolved" with the reason, and can be changed in one click. Defaults never assume an unstated fact (organic status is only defaulted when the email says so; the barcode stays HOLD). What is left becomes a question with options and the reason it is asked. Export warns about every TBC and HOLD row.
- **AI proposes, rules verify.** Gemini lists the knock-on changes from the artwork and the email without seeing the rulebook. Each AI impact is checked against the rule rows: a match marks the row "AI + rule ✔", a rule row the AI missed shows "Rule (AI missed)", and an AI impact no rule backs becomes a separate row capped at 0.6 confidence for human review. Impacts on elements that are not on the artwork are dropped. The UI shows how each row was found.
- **Rows are tiered.** Each row is a *confirmed* instruction (from the email, or a rule-verified consequence), *needs information* (an open question, a TBC value or a press hold) or an *optional recommendation* (advice the designer may skip, or an AI finding no rule backs). The UI header, the brief table and the XLSX/PDF exports show the tier.
- **"Keep X as is" is a constraint.** Keep instructions resolve to artwork elements (by their printed text, else by role: logo, barcode, net weight, badge…) and go on the do-not-change list with the email quote. A row that would change a kept element is raised as a conflict; a keep that matches nothing is reported, never turned into a question.
- **Serving sizes are never guessed.** A pack-size change keeps the printed serving size (servings per container are recomputed). Only a single-serving pack's serving follows the pack (21 CFR 101.9(b)(6)); a serving printed without a unit is an essential question.
- **Human in control.** Accept, edit or reject each row. The audit JSON records decisions, answers, input hashes and AI status.
- **Evaluated.** `evals/expected_brief.yaml` was written from the plan and eCFR text, before the code. Results below.

| Check | Result |
|---|---|
| Sample answer key (explicit 5, derived 11, conflicts 4, keep 11, noticed 5) | 36/36 |
| Junk-brief self-test (16 keyword-dump rows through the same matcher) | 1/36 (3 %, must stay under 40 %) |
| Alt case a: 750 g, drop coconut sugar, "keep the barcode" | pass (10 checks) |
| Alt case b: replace sunflower seeds with pumpkin seeds | pass (5 checks) |
| Do-not-change violations | 0 |
| Auto-resolve checks (essential questions ≤ 3, reasons present, no compliance risk, user override) | pass (8 checks) |
| Unseen designs (`evals/run_unseen.py`: Golden Grain, Harbor Harvest + 3 synthetic packs incl. a mL/fl oz bottle, 86 generic checks) | 86/86 rules-only and with Gemini (was 62/86 and 69/86; see `docs/UNSEEN_BEFORE_AFTER.md`) |
| Unit tests | 221 passed |

Alt case a shows the rules never silently override the email: "keep the barcode" plus a new net content (which needs a new GTIN) is surfaced as a conflict with one question, and the barcode row waits for that decision. No sample value (600, date syrup, honey) leaks into the 750 g brief.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
# put artwork.pdf and content_sheet.xlsx in inputs/ (see inputs/README.md); inputs/email.txt is included
uv run streamlit run app/ui.py                 # web UI
uv run python -m app.impact --no-llm           # CLI, prints the brief, writes outputs/brief.json
uv run pytest -q                               # tests (about 90 s)
uv run python evals/run_eval.py                # eval vs answer key (+ junk self-test, alt cases)
uv run python evals/run_unseen.py [--llm]      # generalisation: 5 packaging designs the code was not built on
uv run python evals/alt_cases.py               # alt cases only
uv run python docs/make_diagram.py             # regenerate docs/architecture.png
uv run --with playwright python scripts/record_demo.py   # re-record docs/demo.mp4 (app on :8502, macOS say, ffmpeg)
```

In the UI: leave "Use sample" on, click **Analyze**, then work through the tabs 1 What the email asks, 2 Your decisions, 3 Brief for the agency, 4 Send.

## Optional AI setup

By default, with no credentials, the app runs in deterministic rules-only mode and the sidebar says so. With a Gemini API key it uses Google Gemini for three things: email extraction, an independent list of knock-on changes that the rulebook then verifies, and labelling cropped logos and marks.

```bash
export GEMINI_API_KEY=...                # from Google AI Studio (GOOGLE_API_KEY also works)
export ESKO_LLM_MODEL=gemini-3.8-flash   # optional; this is the default
```

Calls use structured JSON output and are cached under `.cache/llm`, so a demo can be replayed offline (`ESKO_LLM_OFFLINE=1` serves the cache only). Any API failure falls back to the rules path. Live run on the sample with `gemini-3.8-flash`: the 5 changes are extracted with every quote verified, the brief matches the rules-only brief row for row (17 rows, 11 questions, 8 conflicts) and the eval stays at 36/36. The AI impact pass proposes 6 to 7 knock-on changes; about half of the 12 rule rows are confirmed by it (servings, nutrition, NO ADDED SUGAR, %RI icons, carton, content sheet) and the rules catch the rest (PDP placement, serving size line, added sugars, ingredient order, organic, dietary statement). It has not invented an element on the sample. That recall is why the rules stay in charge. Vision labels the marks (Dancing Fish logo, Certified Vegan mark, USDA Organic seal), so the do-not-change list groups them into 16 named items instead of 19 with unlabelled logos. Run the eval live with `ESKO_LLM_OFFLINE=0 uv run python evals/run_eval.py --llm`.

## Project layout

```
app/
  artwork.py         PDF -> element graph: layers, panels, roles, occlusion, text search
  email_parser.py    LLM extraction + regex fallback, quote and value verification
  spec.py            content sheet (xlsx) parser
  impact.py          rulebook engine, computations, conflict detectors, auto-resolve, AI impacts + rule verification, CLI
  rules/impact_rules.yaml   triggers, effects, questions, findings, citations
  locate.py          current value -> artwork element and bbox
  llm.py, vision.py  Gemini client (structured output, cache, fallback), logo labelling
  models_*.py        pydantic data contracts
  export.py, proof.py   XLSX / PDF / audit JSON, annotated proof
  ui.py              Streamlit review UI
evals/               answer key, eval runner, alt cases
tests/               pytest suite
research/            eCFR extracts and regulatory notes
docs/                ARCHITECTURE.md, SUBMISSION.md, DEMO_SCRIPT.md, diagram + screenshots
```

## Limitations

- Built on one carton, then checked on five unseen designs (`tests/fixtures/unseen/`: two externally supplied artworks (a two-panel pouch and a three-panel carton with printed panel captions and a not-for-print note), a three-panel carton, a single label and a wrap-around bottle label in mL / fl oz, none with layers). Panel captions name the panels and non-printing annotations are ignored. Without layers, panels come from the painted panel rectangles (else the page is one label), barcodes from vector bars, and line-by-line text objects are merged into blocks; element roles come from generic heuristics, with `PRODUCT_CONFIG` only as an optional override for the sample. Raster-only (scanned) artwork is not supported. The three synthetic designs and four of the five emails were written by us (Harbor Harvest’s artwork and email were supplied), so 86/86 is still a self-built eval.
- The rulebook covers net quantity, ingredient and sweetener changes, copy replacement and barcode holds. Other change types are extracted and located but get few derived rows.
- US (FDA, USDA, GS1) rules only. The citations were read from eCFR text as of 2026-12-01 and encoded by us; some interpretations (rounding oz down, 85 g vs the 60 g RACC) are flagged "confirm with regulatory".
- The brief proposes edits; it does not change the artwork file. The annotated proof marks locations only.
- Mixed-case type height is computed from font size with an estimated x-height ratio; verify on the proof.
- The AI finds about half of the knock-on changes on its own; the rulebook is what makes the brief complete. Cached replay depends on a prior live run, and live results vary a little between runs.
- The rules-only email extractor is regex based. It handles the common phrasings ("replace [the] X with Y", "use X only (remove Y)", "replace the slogan "A" with "B"", "keep X as is", "the X is now Y", "from 480 g to 600 g", "drop the X") but not every one (for example "the pack goes to 400 g"); the Gemini extractor handles those.

## Regulatory disclaimer

This is a working tool for preparing a brief, not legal advice. Every regulatory rule, wording and number it proposes must be confirmed by your regulatory team before artwork is released.
