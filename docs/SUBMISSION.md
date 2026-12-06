# Submission text (paste into HackerEarth)

## Title
Artwork Change Brief: from a change-request email to a verified, cited revision brief and annotated proof

## Problem
A packaging change request usually arrives as a short email: "480 g to 600 g, sunflower oil only, honey to date syrup, new copy, barcode later". The email never says what else that forces. A new net weight changes servings, the oz declaration, where the net quantity must sit on the front panel and the barcode. A new sweetener changes added sugars, the NO ADDED SUGAR claim and vegan wording. Designers and regulatory teams find these by hand, and a miss means a re-proof or a non-compliant pack. We turn the email and the artwork PDF into a brief the design agency can work from: the requested changes and the hidden consequences, each with its source. The tool settles the obvious decisions itself and asks the brand owner only what a business has to decide (2 questions on the sample instead of 11).

## Approach
- Parse the artwork PDF deterministically: live text with exact bounding boxes, panels derived from the artwork-panel layer, non-printing layers filtered, covered text found by paint order.
- Extract the requested changes from the email (Gemini with structured output when an API key is set, a rules extractor otherwise). Every change must carry a quote that appears in the email, and its values must be in the email.
- Run an impact engine: a YAML rulebook with 21 CFR, GS1 and USDA citations, Python arithmetic (oz and lb-oz, servings, minimum type height from PDP area), and conflict detectors (content sheet vs artwork, claim vs recipe, hidden text). Gemini independently lists the knock-on changes it expects from the artwork and the email, without seeing the rulebook; each AI impact is checked against the rules ("AI + rule", "Rule, AI missed", or "AI only" for human review), and impacts on elements that do not exist are dropped.
- Auto-resolve: questions whose answer follows from the law, the email or today's pack are answered automatically with a plain reason and can be changed; only the business questions stay open. Answers re-run the analysis.
- Review in a business-language Streamlit UI (What the email asks, Your decisions, Brief for the agency, Send): click a row to see it on the artwork, accept all ready rows, or accept, edit or reject one by one. Export XLSX, PDF brief, an annotated proof PDF with numbered boxes, and an audit JSON.

## AI models and technologies
- Google Gemini (default `gemini-3.8-flash`, configurable with `ESKO_LLM_MODEL`) through the Google GenAI Python SDK with JSON-schema structured outputs, for email extraction, an independent list of knock-on changes that the rulebook verifies, and logo or mark labelling (vision). Responses are cached on disk for reproducible demos.
- Without an API key the app runs in deterministic rules-only mode. With `GEMINI_API_KEY` set, Gemini is used. Both paths were run on the sample: the live Gemini brief matches the rules-only brief row for row and scores the same 36/36; vision names the logos and marks on the do-not-change list, and the AI impact pass confirms about half of the 12 derived rows on its own (the rules catch the rest; no invented elements).
- PyMuPDF (text trace, layers, drawings, rendering, annotations), rapidfuzz (fuzzy matching), pydantic (data contracts), Streamlit (UI), openpyxl (content sheet in, XLSX out), reportlab (PDF brief), Pillow, PyYAML, uv.

## Results on the sample (Dancing Fish Berry Crunch, 480 g to 600 g)
- 5 requested changes found; 12 more derived, for example: net quantity belongs on the front panel bottom 30 % at 3/16 in minimum (21 CFR 101.7), servings 7 or 10 depending on serving size (101.9, 101.12), added sugars and the NO ADDED SUGAR badge (101.9(c)(6)(iii), 101.60(c)(2)), organic status of the new ingredients (7 CFR 205), carton capacity, and 12 content-sheet fields to update.
- 8 conflicts raised as questions (barcode HOLD, honey 9 % vs 1 %, vegetarian vs vegan, NO ADDED SUGAR vs sugar ingredients and others); 7 pre-existing issues noted but not changed (for example 8 x 85 g = 680 g not 480 g, cholesterol in a vegan product, a hidden nutrition table under the US panel); 11 questions, of which 9 are auto-resolved with a reason and 2 are left for the brand owner (date syrup % and position, carton fit); 9 of 17 rows are ready for the agency before any answer; 19 elements on a do-not-change list.
- Eval against an answer key written before the code: 36/36 (explicit 5/5, derived 11/11, conflicts 4/4, keep 11/11, noticed 5/5). A junk keyword-dump brief scores 1/36 (3 %) under the same matcher. Two alternative change requests (750 g with coconut sugar removed and "keep the barcode"; sunflower seeds to pumpkin seeds) pass all checks with no sample values leaking. 8 auto-resolve checks pass (at most 3 essential questions, every default has a reason, no default keeps a non-compliant state, a user answer overrides a default). 97 unit tests pass.

## What makes it trustworthy
- Verified quotes and value grounding against the email.
- Locations from PDF geometry only; the model never decides where something is.
- Rule-derived rows cite the regulation; arithmetic is code, not model output.
- AI proposes, rules verify: every derived row shows whether the AI and a rule both found it; AI-only rows are capped at 0.6 confidence and start as needs-input.
- Defaults are labelled "auto-resolved" with the reason and never assume an unstated fact (organic status, barcode). It asks rather than guesses about the rest; TBC and HOLD rows are flagged at export; the audit JSON records decisions, answers, input hashes and AI status.
- A do-not-change list protects logos, claims and legal text; the eval checks that no row touches it.

## Limitations and next steps
- Tested on one carton; element roles use keyword heuristics tuned to it. Next: more cartons, and a generic role classifier.
- US rules only; wording and rounding choices are flagged for regulatory confirmation. Not legal advice.
- Proposes edits and marks the proof; it does not edit the artwork file. Next: apply approved text changes to the PDF.
- Run the live Gemini path on more varied emails, where the regex fallback is weakest; add a second sample from another category.

## Links
- Live demo: https://esko-artwork-change-brief.streamlit.app
- Repository: https://github.com/Akashkar00/esko-aiforge-revision-brief
- Architecture: `docs/ARCHITECTURE.md`, `docs/architecture.png`
- Demo recording (1:49, narrated, captioned): https://github.com/Akashkar00/esko-aiforge-revision-brief/blob/main/docs/demo.mp4
