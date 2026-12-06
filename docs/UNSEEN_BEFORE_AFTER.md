# Unseen-design generalisation: before / after

## Round 2: Harbor Harvest root-cause analysis (2026-12-06)

The same 86 checks (`evals/unseen_cases.yaml`) were scored on two versions of the code. **Before** is the code at the start of this round. **After** is the current working tree. There are 5 designs. Harbor Harvest is the second externally supplied artwork. Brightwater is a new synthetic case, a liquid bottle label with mL / fl oz.

| Case | Checks | Before, rules only | Before, Gemini | After, rules only | After, Gemini |
|---|---|---|---|---|---|
| golden_grain | 20 | 20/20 | 20/20 | 20/20 | 20/20 |
| trail_bar | 15 | 14/15 | 14/15 | 15/15 | 15/15 |
| oat_bites | 9 | 9/9 | 9/9 | 9/9 | 9/9 |
| harbor_harvest | 28 | 12/28 | 16/28 | 28/28 | 28/28 |
| brightwater | 14 | 7/14 | 10/14 | 14/14 | 14/14 |
| **Total** | 86 | **62/86** | **69/86** | **86/86** | **86/86** |

### Checks that failed before (rules-only)

- trail_bar: email keeps the barcode but the new net content needs a new GTIN: a decision, not a silent HOLD — before: essential=False answer='Keep empty placeholder, HOLD for press [recommended]'
- harbor_harvest: net quantity on the front panel 300 g -> 450 g in the artwork's own style, ready — before: no matching row
- harbor_harvest: net quantity on the side panel (set on two lines) is found and changed too — before: no matching row
- harbor_harvest: nothing is reported 'not found' on the artwork — before: R1: 'Not found on artwork' 'NET WT 15.87 OZ (450g)'
- harbor_harvest: sesame seeds located in the ingredient list and replaced by pumpkin seeds, no TBC — before: no matching row
- harbor_harvest: 'our current slogan' resolved to the printed slogan and replaced (full quoted copy) — before: no matching row
- harbor_harvest: the '10 SERVINGS PER PACK' callout on the side panel changes too — before: no matching row
- harbor_harvest: serving size kept as an email constraint — before: not a constraint
- harbor_harvest: allergen statement flagged: sesame leaves the recipe — before: no matching row
- harbor_harvest: front claim naming sesame flagged — before: no matching row
- harbor_harvest: side copy naming sesame flagged — before: no matching row
- harbor_harvest: back story copy naming sesame flagged — before: no matching row
- harbor_harvest: keep: storage instructions — before: not a constraint
- harbor_harvest: keep: colours and illustrations — before: not a constraint
- harbor_harvest: at most 1 essential question (the pack capacity) — before: essential: ['Q_CARTON', 'Q_ING_UNCLEAR_E2']
- harbor_harvest: changed elements are not on the do-not-change list — before: listed: 10 SERVINGS, A little coast, CONTAINS: WHEAT, Made with toasted sesame, NET WT 300
- harbor_harvest: panel labels and the not-for-print note are not treated as artwork — before: listed: BACK PANEL, FRONT PANEL, NOT FOR PRINT, SIDE PANEL
- brightwater: the label is the PDP — before: panels: ['Label (single panel)']
- brightwater: net contents 500 mL -> 750 mL as a US fluid declaration (fl oz, pints, mL) — before: no matching row
- brightwater: servings per container recomputed from the printed 240 mL serving — before: no matching row
- brightwater: the 'Serves 2' callout follows — before: no matching row
- brightwater: 'swap the cane sugar for …' located and replaced, no TBC — before: no matching row
- brightwater: added sugars line flagged (cane sugar leaves) — before: no matching row
- brightwater: keep instructions are not turned into questions — before: ['Q_UNCLEAR_1']

### Root causes and fixes (generic, none keyed to a sample)

| # | Symptom on Harbor Harvest | Root cause | Fix |
|---|---|---|---|
| 1 | The serving size was a guessed default, even though the email said "will remain unchanged" | Keep clauses about *fields* (serving size) were not recognised. `Q_SERVING` had one hard-coded default | Keep requests now resolve to element keeps, field keeps (`serving_size`) or design keeps (colours, illustrations). `Q_SERVING` is settled from the email first, citing the email. Servings are recomputed from the printed serving size (10 → 15) |
| 2 | Preservation instructions became questions | The keep-noun list was missing storage, colours, illustrations and serving size | Every keep becomes a structured `KeepRequest` and goes straight to *Do not change*, with the reason "Constraint from the email" |
| 3 | Net weight "Not found" and proposed as an *addition*; the slogan, the "10 SERVINGS PER PACK" callout and two sesame mentions were missed | Panel captions and the "NOT FOR PRINT" footer were treated as artwork. Lines set one per text object were not merged. Two agreeing net weights were treated as ambiguous. An oblique font was read as marketing copy, not a tagline. Only the first occurrence of a value was located | Captions now name the panels and are then dropped, and non-printing notes are dropped. Heading sections, connector lines and display stacks are merged. Agreeing net quantities on every panel are all kept. `locate_all` gives one row per occurrence. "sesame seeds" also matches "sesame" in copy |
| 4 | Sesame → pumpkin and the slogan were marked TBC | "pumpkin seeds *in the recipe*" was taken as the ingredient name. "replace our current slogan with …" was not resolved. The quoted value was cut at its comma | Rules handle replace/replacing/swap…for. Context tails are stripped. A named-but-unquoted slogan is resolved from the artwork by scoring PDP, italics and length. If two candidates are close, it asks `Q_COPY_*` instead of guessing |
| 5 | Dependencies were implicit | — | Rows declare `depends_on`. Rules recompute and validate (net declaration with 101.7 citation, servings with 101.9(b), FALCPA allergen statement now computed as `CONTAINS: WHEAT.` from the remaining printed ingredients). The AI suggests; rules decide |
| 6 | "Leave the barcode as is" plus a new pack size was silently turned into a HOLD | The rule overrode the email's keep | A keep that a row would break becomes a conflict with one question (`Q_BARCODE` option "keep as the email says", or `Q_KEEP_CONFLICT_n`). The row waits as needs-input |
| 7 | Duplicate changes and rows | The same request was stated twice in the email, or reached by two rules | `dedupe_changes` and `merge_duplicate_rows` merge them, keeping the evidence. Rows are tiered confirmed / needs info / recommendation |
| 8 | Servings were "Ready" while the net weight was still open; Accept with a TBC in mid-string was exportable | Dependent rows had no gating. `is_open` only checked for a *leading* TBC | `block_on_open_dependencies` holds computed rows, transitively, until their source is resolved. `is_open` also catches TBC, `__` or an empty placeholder anywhere, and Accept on a row the engine still holds. "Accept all" only takes confirmed, non-open rows |
| 9 | No regression coverage | — | Harbor Harvest (28 checks) and Brightwater (14 checks, volume) were added to the eval, plus 37 new unit tests |

Brightwater exercises volume end to end: `750 mL → 25.3 FL OZ (1 PT 9.3 FL OZ) 750 mL` (21 CFR 101.7(j)(2)), servings in mL, and the "Serves 2" callout following them. Earlier there were grams on a liquid and the brand and product name were swapped.

### Other results (after)

- `pytest`: 221 passed. Two older tests were updated on purpose: `test_net_quantity_oz_computation` keeps its wording through `{round_note}`, and the goji test now expects "Swap cranberries for goji berries" to be a recognised change instead of an unclear point.
- `evals/run_eval.py` (Dancing Fish sample): 36/36 rules-only and with Gemini. `evals/alt_cases.py`: both pass. Alt case a now expects the barcode *decision* (point 6) instead of the old silent HOLD.

### Known limits

- The three synthetic designs and four of the five emails were written by us (Harbor Harvest’s artwork and email were supplied), so this is still largely a self-built eval. The two real artworks are single pages with vector text. Raster or scanned artwork is not supported.
- Removing an allergen from "Contains" is computed, but it stays *needs info* until QA signs it off. The artwork cannot rule out other sources such as flavourings or a shared line.
- "Remove or reword" rows for claims that name a removed ingredient are *confirmed* that they must change, but their final copy is a suggestion for the brand team.

## Round 1 (Golden Grain + 2 synthetic designs)

Same 40 checks (evals/unseen_cases.yaml) scored on commit 7daaa23 (before) and the working tree (after).

| Case | Before rules-only | Before Gemini | After rules-only | After Gemini |
|---|---|---|---|---|
| golden_grain | 2/19 | 3/19 | 19/19 | 19/19 |
| trail_bar | 2/12 | 4/12 | 12/12 | 12/12 |
| oat_bites | 5/9 | 7/9 | 9/9 | 9/9 |
| **Total** | 9/40 | 14/40 | 40/40 | 40/40 |

## Checks that failed before (rules-only)

- golden_grain: front panel identified as PDP — before: panels: ['Page']
- golden_grain: net quantity 400 g -> 500 g on the PDP, ready — before: no matching row
- golden_grain: honey located in the ingredient list and replaced by date syrup, no TBC — before: no matching row
- golden_grain: coconut oil removed from the list, sunflower oil kept, no TBC — before: no matching row
- golden_grain: 'use sunflower oil only' is not left as an unlocated TBC — before: R2: 'Not found on artwork' 'TBC — the ingredient to change is not on the printed list'
- golden_grain: slogan replaced with the email's new copy, on the front panel — before: no matching row
- golden_grain: barcode found on the artwork and held — before: no matching row
- golden_grain: 'Made with real honey' claim flagged (honey is removed) — before: no matching row
- golden_grain: serving size 50 g kept: servings become 10 — before: no matching row
- golden_grain: serving size not changed without justification (untiered rows) — before: R6: 'Page — Nutrition Facts panel, line 3' 'Serving size __ cup (60 g)'
- golden_grain: keep: GOLDEN GRAIN logo is a constraint — before: not a constraint
- golden_grain: keep: WHOLESOME MORNINGS tagline is a constraint — before: not a constraint
- golden_grain: keep instructions are not turned into questions — before: ['Q_UNCLEAR_1', 'Q_UNCLEAR_2', 'Q_UNCLEAR_3']
- golden_grain: changed elements are not on the do-not-change list — before: listed: Made with real honey, coconut oil
- golden_grain: at most 2 essential questions — before: essential: ['Q_DATE_SYRUP', 'Q_CARTON', 'Q_UNCLEAR_1', 'Q_UNCLEAR_2', 'Q_UNCLEAR_3']
- golden_grain: every row has a real panel (no whole-page fallback) — before: R1: 'Page — net quantity' 'NET WT 17.63 OZ (1 LB 1.63 OZ) 500g'
- golden_grain: rows are tiered (confirmed / needs info / recommendation) — before: no matching row
- trail_bar: front panel identified as PDP — before: panels: ['Page']
- trail_bar: net quantity 50 g -> 45 g, ready — before: no matching row
- trail_bar: slogan replaced on the front panel — before: no matching row
- trail_bar: allergen statement flagged: milk came from whey — before: no matching row
- trail_bar: '10g Protein' claim flagged for re-verification — before: no matching row
- trail_bar: single-serving pack: serving size follows the pack (45 g) — before: no matching row
- trail_bar: barcode found on the artwork — before: no matching row
- trail_bar: keep: GLUTEN FREE badge is a constraint — before: not a constraint
- trail_bar: keep instructions are not turned into questions — before: ['Q_UNCLEAR_1', 'Q_UNCLEAR_2', 'Q_UNCLEAR_3']
- trail_bar: every row has a real panel (no whole-page fallback) — before: R2: 'Page — text' 'pea protein'
- oat_bites: tagline replaced — before: no matching row
- oat_bites: 'Made with real maple syrup' claim flagged — before: no matching row
- oat_bites: keep: net weight is a constraint — before: not a constraint
- oat_bites: keep instructions are not turned into questions — before: ['Q_UNCLEAR_1', 'Q_UNCLEAR_2']
