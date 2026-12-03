# Esko AIForge — Problem 1: Artwork Change Request → Revision Brief

> Planning/research notes from day 1; some figures were refined later (e.g. 21.16 OZ, PDP 31.8 sq in). README.md and the code are authoritative.

> **Deadline: TODAY, 3 Dec 2026, 11:59 PM IST** (virtual round). Results 4 Dec, campus round (10-min demo + 5-min Q&A) on 7 Dec.
> Plan written at 11:26 IST, which leaves about 12.5 h. Everything below is time-boxed against that.

---

## 0. What we are judged on (from the rubric image on the hackathon page)

| Criterion | Pts | What it means for our build |
|---|---|---|
| Technical execution | 20 | It must run end-to-end on the sample files. |
| Problem understanding | 15 | Find the **hidden** consequences, not just the 4 explicit asks. |
| Innovation | 15 | Deterministic PDF geometry + regulatory impact graph + LLM, plus an annotated proof PDF. |
| Meaningful AI usage | 15 | AI does the reasoning (email parsing, ripple effects, questions); it is not a chatbot bolted on. |
| Trust / evidence / reliability | 15 | Every row cites its source (email quote, CFR §, user answer) and carries a confidence. Quotes are verified, and the bot asks instead of guessing. |
| User experience | 10 | One screen with the artwork on the left and the brief on the right; click a row to highlight it on the artwork. |
| Demo quality | 10 | Under 2 minutes, scripted, using the sample files. |

Esko context: Esko announced an AI **Packaging Artwork Suite** that "reads supplied information, builds a consolidated brief, and applies updates to your artwork" ([esko.com](https://www.esko.com/en/products/packaging-artwork-suite)), so this problem mirrors a real product direction. Their "About" blurb names *reasoning, knowledge graphs, agentic systems, computer vision, human expertise*, and our architecture should visibly use those words honestly.

---

## 1. What the inputs actually contain (verified, not assumed)

### 1a. Artwork PDF (`inputs/artwork.pdf`)
- Created by **Esko DeskPack**, single page, 1292×1081 pt, carton dieline + art.
- **Text is live vector text**, so PyMuPDF gives exact strings, bboxes and font sizes. OCR is only needed for logos and the barcode digits.
- **33 Optional Content Groups (layers)**: `DESIGN`, `Main Design`, `Cut`, `Crease`, `Glue`, `Dimensions and text`, `3D Assist`, `UPC A`, `Bleed`, `Coating`… Non-print guide text ("Front panel / Principal Display Panel", "Art orientation", "Copy free") must be filtered out, and the panel-label positions double as our **panel map**.
- Panels: Back (x≈70–670), Right side (≈680–1020), **Front/PDP** (≈1025–1625), Left side (≈1630–1970 in the render; it holds the US Nutrition Facts), top flaps, bottom flaps.

**Elements the email touches, as printed:**

| Element | Current text | Panel |
|---|---|---|
| Net qty | `480g` (12.4 pt) | **Back panel only**, bottom, next to the barcode |
| Ingredients | `…Vegetable Oil (Rapeseed and Sunflower in varying proportions)… Honey (1%), Coconut Sugar, Crystallized Ginger (cane sugar)…` | Back |
| Marketing copy | `Start tapping, / swishing & shaking / your tail fins!` (13.7 pt, 3 lines) | Back, under "BERRY CRUNCH" |
| Barcode | UPC-A `1 20000 00003 6` (layer `UPC A`) | Back, bottom-left |
| Servings | `8 servings per container`, `Serving size 85` (**no unit**) | Left side panel (Nutrition Facts) |
| Added sugars | `Incl. 0g Added Sugars 0%` | Nutrition Facts |
| Claim badge | `NO ADDED SUGAR` (also `OVEN BAKED`, `GMO FREE`) | Top flap |
| FOP icons | Calories 197 kJ/46 kcal 4%, Fat 3.8 g 4%, Saturates 1.1 g 6%, Sugars 2.4 g 3%, Salt 0.4 g 10% (UK "%RI" style) | Back |
| Vegan | `DIETARY INFORMATION: Suitable for Vegans.` + Certified Vegan (vegan.org) mark | Back + front |
| Hidden text | A UK-style "NUTRITION FACTS / Typical Values per 100g" table (1868 kJ/445 kcal…) **extracts from the PDF but is not visible**, because it sits under the US panel | Left side |

### 1b. Content sheet (`inputs/content_sheet.xlsx`, "spec")
Label ID `DF-GRAN-BERRY-US-001`, BPN `DF-BERRY-480G-US`, UPC `1 20000 00003 6`, Nutritive Sweetener `Honey, Coconut Sugar`, plus a full nutrition table with scaling formulas for 250 g / 480 g / 1000 g.

**The spec disagrees with the artwork** (deliberate traps, good material for conflict detection):

| Field | Spec | Artwork |
|---|---|---|
| Honey % | **9%** | **1%** |
| Total carbohydrate | **15 g** | **66 g** |
| Sodium | 25 mg | 23 mg |
| Ingredient list | missing Walnuts, Flax, Strawberries, Pumpkin Seeds; says "Vegetable Oils" | full list, "Rapeseed and Sunflower" |
| Dietary info | "Suitable for **vegetarians**" | "Suitable for **Vegans**" |

### 1c. Pre-existing problems in the artwork (we flag them, we don't fix them unasked)
- Vegan claim + Certified Vegan logo **while the recipe contains honey**. The honey→date syrup swap *resolves* this, which is a nice insight for the demo.
- "No Added Sugar" badge **while the recipe contains honey, coconut sugar and cane sugar**, which fails 21 CFR 101.60(c)(2).
- 8 servings × 85 = 680 ≠ 480 g. Serving size has no unit or household measure.
- Nutrition Facts are internally implausible: Total Fat 15 g = 2.2 % DV, Trans Fat 8 g, **Cholesterol 45 mg in a vegan product**, Protein 34 g, and 166 kcal per 85 g vs 445 kcal/100 g.
- Net quantity is **missing from the PDP** and is metric only. FDA needs it on the PDP's bottom 30 % with an oz declaration (see §2).
- Allergen box says "May contain almonds / pecans / walnuts" while they are **actual ingredients**.

---

## 2. Regulatory grounding (primary sources, pulled from eCFR as of 2026-12-01 → `research/cfr/`)

| Rule | What it says | Why it matters for the brief |
|---|---|---|
| **21 CFR 101.7(f)** (was 101.105) | Net quantity on the **PDP, bottom 30 %**, parallel to base | A 600 g change must also fix *where* it appears. |
| **21 CFR 101.7(j)** | Packages < 4 lb: declare in **ounces**, and if ≥ 1 lb also **pounds + oz in parentheses**; metric allowed alongside | 600 g = 21.16 oz → proposed `NET WT 21.1 OZ (1 LB 5.1 OZ) 600g` (rounded down; **ask regulatory to confirm**). |
| **21 CFR 101.12 Table 2** | RTE breakfast cereal ≥ 43 g/cup: RACC **60 g**, label as `__ cup(s) (__ g)` | Serving size line is wrong; 600 g / 60 g = **10 servings** (if they adopt the RACC). |
| **21 CFR 101.9(b)(8)** | Servings rounded to the nearest whole number | 600/85 = 7.06 → "7 servings" if they keep 85 g. |
| **21 CFR 101.9(c)(6)(iii)** | Added sugars include "sugars from **syrups and honey**" | Date syrup = added sugar, so `0g Added Sugars` becomes wrong. |
| **21 CFR 101.60(c)(2)** | "No added sugar" allowed only if no sugars or sugar-containing ingredients are added | Date syrup (and existing coconut sugar) **kills the NO ADDED SUGAR badge**. |
| **21 CFR 101.4(a)** | Ingredients in descending order by weight | Where does date syrup go in the list? **Ask.** |
| **GS1 GTIN Mgmt Std, "Declared Net Content" rule** | Any change in declared net content → **new GTIN** | Confirms the email; barcode stays a held placeholder. |

Still to verify in the research phase (§7): FDA's single-ingredient-sugar guidance as it applies to date syrup; vegan.org honey policy; USDA Organic 95 % rule (7 CFR 205.301) for the new oil and syrup; whether UK-style %RI FOP icons are acceptable on a US pack.

---

## 3. The answer key: the brief we expect our system to produce

This doubles as our **eval set**. We'll score recall against it.

### Explicit changes (from the email)
| # | Element | Current | New | Location | Reason | Source |
|---|---|---|---|---|---|---|
| E1 | Net quantity | `480g` | `600g` + oz declaration (see D1) | Back panel, bottom, right of barcode | Pack size change | Email L1 "480 g to 600 g" |
| E2 | Ingredient: oil | `Vegetable Oil (Rapeseed and Sunflower in varying proportions)` | `Sunflower Oil` (Organic? **ask**) | Back, ingredient list lines 3–5 | Recipe simplification | Email L2 |
| E3 | Ingredient: sweetener | `Honey (1%)` | `Date Syrup (?%)`, position by weight **ask** | Back, ingredient list lines 7–8 | Recipe change | Email L2 |
| E4 | Marketing copy | `Start tapping, swishing & shaking your tail fins!` | `Berry good mornings start with a splash of crunch` | Back, under "BERRY CRUNCH" pill, 3 lines 13.7 pt | Marketing refresh | Email L3 |
| E5 | Barcode | UPC-A `1 20000 00003 6` | **Empty placeholder, keep size + quiet zone, status HOLD** | Back, bottom-left | New GTIN pending from GS1 | Email L4 |

### Derived changes (the email does not mention them)
| # | Element | Why it must change | Needs user input? |
|---|---|---|---|
| D1 | Net qty format + position | 101.7(f)(j): needs oz and lb/oz, and must be on the PDP bottom 30 % | Confirm wording; confirm adding to front |
| D2 | Servings per container | 8 → 7 (85 g) or 10 (60 g RACC) | Which serving size? |
| D3 | Serving size line | Missing unit / household measure; 8×85 ≠ 480 | Provide `x cup (y g)` |
| D4 | Nutrition Facts values | Recipe changed (oil, sweetener), so every value needs recalculation | New lab / database values |
| D5 | `Incl. 0g Added Sugars 0%` | Date syrup is an added sugar (101.9(c)(6)(iii)) | Value from product team |
| D6 | `NO ADDED SUGAR` badge (top flap) | Fails 101.60(c)(2) with date syrup | **Conflict:** remove badge? (recommend yes) |
| D7 | FOP %RI icons (back) | Values change with recipe; also disagree with the US panel | New values / remove UK-style icons? |
| D8 | Ingredient % (Oats 79 %) | Recipe change may shift percentages | Confirm |
| D9 | Barcode/GTIN | GS1: net content change → new GTIN | — (confirms email) |
| D10 | USDA Organic seal | New oil and syrup must be organic for the seal | Are they organic? |
| D11 | Carton size / dieline | 25 % more product → same carton? | **Big question**: if the dieline changes, the whole layout re-flows |
| D12 | Spec / content sheet (non-artwork) | `Nutritive Sweetener`, `Package Size`, BPN `…480G…` | Listed as "related documents to update" |

### Conflicts to raise (the bot must ask, not decide)
1. Email says "leave barcode empty". A carton can't go to press without one, so the row gets status **HOLD**, not "done".
2. Spec says honey 9 %, artwork says 1 %. Which is the source of truth?
3. "No Added Sugar" claim vs the new date syrup (and the existing coconut sugar).
4. Spec "vegetarians" vs artwork "Vegans" (resolved in favour of vegan once the honey is gone, but confirm).
5. Pre-existing nutrition implausibility (cholesterol in a vegan product, etc.), listed under "Noticed, out of scope".

### Do-NOT-change list
Dancing Fish logo (×3), GRANOLA wordmark, "PACKED WITH GOODNESS", "BERRY CRUNCH" pills (×2) and title, HIGH-GRAIN, product photography, colour palette/purple panels, Certified Vegan mark, OVEN BAKED and GMO FREE badges, Allergen statement, Storage instructions, "All our products are certified organic…" text, "Produced by Dancing Fish Granola Co." lockup, Recyclable paperboard mark, "Packaging powered by Esko", Nutrition Facts footnote, dieline/structure (unless D11 says otherwise).

---

## 4. Architecture

```
               ┌──────────────── inputs ────────────────┐
               │ artwork.pdf   email.txt   spec.xlsx(opt)│
               └──────┬───────────┬──────────┬──────────┘
                      │           │          │
   (1) Artwork Parser │  (2) Email│  (3) Spec│ Parser
   PyMuPDF: spans,    │  Extractor│  openpyxl│
   bbox, font, OCG    │  LLM →    │          │
   layer, panel map   │  JSON +   │          │
   + vision-LLM for   │  verbatim │          │
   logos/badges       │  quotes   │          │
                      ▼           ▼          ▼
            ┌───────────────────────────────────────┐
            │  (4) Artwork Element Graph            │
            │  nodes: elements (text, bbox, panel)  │
            │  edges: depends_on (impact rulebook)  │
            └───────────────────┬───────────────────┘
                                ▼
   (5) Impact Engine = deterministic rulebook (YAML, cites CFR/GS1)
                     + LLM ripple-effect reasoning (proposes extras)
                                ▼
   (6) Locator: fuzzy match each "current value" → element bbox
                                ▼
   (7) Conflict & gap detector → Clarifying questions (with options)
                                ▼   ◄── user answers
   (8) Brief builder: rows + confidence + evidence + Do-not-change
                                ▼
   (9) Review UI: Accept / Edit / Reject per row, click-to-highlight
                                ▼
   (10) Export: Brief (XLSX + PDF) + ANNOTATED PROOF PDF (numbered
        callouts on the artwork, matching row numbers) + audit JSON
```

### Design decisions (and why)
- **Geometry is deterministic, reasoning is LLM.** We never ask the LLM *where* something is. PyMuPDF gives exact bboxes, so locations can't be hallucinated, and that covers the "Trust" criterion.
- **Quote verification.** Every "Source (email line)" must be an exact substring of the email; a row whose quote fails gets dropped or flagged. The same check applies to "Current value": it must fuzzy-match a real artwork span (≥ 90).
- **Rulebook plus LLM, not LLM alone.** A small YAML `impact_rules` (net_weight → servings, oz declaration, GTIN, PDP placement; sweetener → added sugars, NAS claim, vegan, organic, nutrition; copy → fit check) guarantees coverage of the known ripples. The LLM proposes extras, which show up tagged `AI-suggested` with lower confidence. This is the "knowledge graph + reasoning" story Esko wants to hear.
- **Ask, don't guess.** Unknowns become `status: NEEDS INPUT` rows with a question; the brief can't be finalized while any remain (it's allowed only with explicit "TBC" acknowledgement).
- **Fit check for copy** (cheap and impressive): measure the old text width at 13.7 pt in its font vs the new string, and warn if it overflows the 3-line box.
- **Hidden/occluded text detector**: flag text that exists in the PDF but is covered (the UK table). Designers care about this because it's a classic pre-press defect.

### Stack (uv-managed Python)
- `pymupdf` (PDF text, bbox, OCG, render, **annotations for the proof**), `openpyxl`, `rapidfuzz`, `pydantic` (structured schemas)
- LLM: Claude (`claude-sonnet-5-5` for extraction/reasoning, `claude-opus-5-5` optional for hard reasoning; vision for logo/badge labelling) with structured JSON output. Load the `claude-api` skill before writing the client code. Keep a provider shim so a teammate's key or another model can be swapped in.
- UI: **Streamlit** (`st.data_editor` gives accept/edit/reject per row for free; artwork image with highlight overlay). FastAPI + React only if we finish early (we won't).
- Exports: XLSX (openpyxl), PDF brief (reportlab or HTML→PDF), annotated proof (PyMuPDF `add_rect_annot` + numbered free-text).

### Repo layout
```
esko-aiforge/
  inputs/            artwork.pdf, content_sheet.xlsx, email.txt
  research/          cfr/*.txt, site_imgs/, notes.md
  app/
    parse_artwork.py  # spans→elements, panel map, OCG filter, occlusion check
    parse_email.py    # LLM extraction + quote verification
    parse_spec.py
    rules/impact_rules.yaml
    impact.py         # rulebook + LLM ripple
    locate.py
    questions.py
    brief.py          # schema, do-not-change, export xlsx/pdf
    proof.py          # annotated PDF
    ui.py             # Streamlit
  evals/expected_brief.yaml + run_eval.py   # recall/precision vs §3
  README.md  ARCHITECTURE.png  demo.mp4
```

---

## 5. Timeline for today (IST), deadline 23:59

| Time | Block | Done when |
|---|---|---|
| 11:30–12:30 | **Research pass** (§7) and lock the answer key `evals/expected_brief.yaml` | Key reviewed by the team |
| 12:30–14:30 | `parse_artwork` (panels, elements, OCG filter, logos via vision) + `parse_email` with quote check | JSON of elements with correct panel for all §1a rows |
| 14:30–16:30 | `impact_rules.yaml` + `impact.py` + `locate.py` + `questions.py` | Pipeline prints every E/D row and the 5 conflicts |
| 16:30–18:30 | Streamlit UI: upload → questions → brief table (accept/edit/reject) → artwork highlight | Click-through works on the sample |
| 18:30–19:30 | Exports: XLSX/PDF brief + annotated proof PDF | Files open cleanly |
| 19:30–20:30 | Eval run + fix misses; robustness (2nd fabricated email to show it generalises) | Recall ≥ 90 % on the key |
| 20:30–21:30 | Architecture diagram, README (problem, approach, models), record a < 2 min demo | Video < 2:00 |
| 21:30–23:00 | **Buffer** + submit by 23:00 at the latest (HackerEarth is slow near deadlines) | Submission confirmed |

**Team split (3–5 people):** A: artwork parser + proof PDF · B: LLM email/impact/questions · C: Streamlit UI + exports · D: answer key, eval, README, diagram, demo video · E: float/QA.

**Cut-line if we fall behind (in order):** drop the vision logo labelling (hard-code the logo list from the layer/image positions), then the occlusion detector, then the PDF brief (keep XLSX), then the fit check. **Never cut** quote verification, questions, the do-not-change list, or the annotated proof.

---

## 6. Demo script (< 2:00)
1. 0:00 Problem in one line; upload the artwork and paste the email.
2. 0:15 "The email asks for 5 things. We found **12 more**." Show the derived rows with CFR citations.
3. 0:40 The bot asks: *"Date syrup is an added sugar. The NO ADDED SUGAR badge on the top flap would violate 21 CFR 101.60(c)(2). Remove it?"* → user clicks Remove. Also the serving-size question.
4. 1:05 Click a row and the artwork highlights the exact spot. Reject one AI-suggested row to show human control.
5. 1:25 Export → annotated proof PDF with numbered callouts matching the brief, plus the Do-not-change list.
6. 1:45 Trust slide: every row has a source, quotes are verified, the eval recall number, and "it asks instead of guessing".

---

## 7. Research still to do (next step, before coding)
1. FDA guidance on single-ingredient sugars and syrups → confirm date syrup counts as added sugar (expected yes, per 101.9(c)(6)(iii)).
2. 101.7(m) examples, the exact rounding convention for 21.16 oz, and the minimum type height for the PDP area (101.7(i)).
3. vegan.org certification and honey; USDA NOP 7 CFR 205.301 (95 % organic) for the new ingredients.
4. US FOP: are UK-style %RI icons misleading on a US pack? (FDA's proposed "Nutrition Info box" rule, Jan 2025.)
5. Esko Packaging Artwork Suite / WebCenter "Comply": borrow their vocabulary (brief, approved copy, content sheet) for the pitch.
6. Quick test that PyMuPDF can attribute each span to its OCG layer; otherwise use the panel-label geometry plus the font filter (guide text uses a different font than the art's Acorn family).
