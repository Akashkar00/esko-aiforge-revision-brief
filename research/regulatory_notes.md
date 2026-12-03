# Regulatory notes (verified against eCFR text as of 2026-12-01, files in research/cfr/)

> Planning/research notes from day 1; some figures were refined later (e.g. 21.16 OZ, PDP 31.8 sq in). README.md and the code are authoritative.

Each rule below is (a) what the text says, (b) how it fires on this change request.

| Ref | Text (short) | Fires when | Effect on brief |
|---|---|---|---|
| 21 CFR 101.7(d) | Common fractions in halves…32nds; **decimals max 2 places** | net qty changes | `21.16 oz`, not `21.164 oz` |
| 21 CFR 101.7(e),(f) | Net qty **on the PDP**, distinct item, **bottom 30 %** of the panel, parallel to base; spacing ≥ letter height above/below, ≥ 2× "N" width left/right | net qty changes | Add/move net qty to the front panel bottom 30 % (today only on back) |
| 21 CFR 101.7(i)(3) | PDP area > 25 and ≤ 100 sq in → min height **3/16 in** (lower-case "o" height if mixed case) | net qty changes | PDP 31.8 sq in (front crease box 378.85 × 435.55 pt) → ≥ 3/16 in (≈ 13.5 pt cap-height); current 12.4 pt "480g" is too small |
| 21 CFR 101.7(j)(1) | < 4 lb: declare in **ounces**, and if ≥ 1 lb also **(lb + oz)** in parentheses; "Net Wt" term (j)(3) | net qty changes | `NET WT 21.16 OZ (1 LB 5.16 OZ) 600g`; confirm with regulatory |
| 21 CFR 101.7(m)(1) | Example: "Net Wt. 24 oz (1 lb 8 oz)" | — | format template |
| 21 CFR 101.9(b)(8)(i) | Servings rounded to **nearest whole number** (2–5 → nearest 0.5, "about") | net qty or serving size changes | 600/85 = 7.06 → 7; 600/60 → 10 |
| 21 CFR 101.12 Table 2 | RTE breakfast cereals ≥ 43 g/cup: **RACC 60 g**, label "__ cup(s) (__ g)" | serving size present | "Serving size 85" lacks household measure + unit; ask |
| 21 CFR 101.9(c)(6)(iii) | Added sugars include "sugars from **syrups and honey**, and sugars from concentrated fruit or vegetable juices…" | sweetener ingredient changes | Date syrup = added sugar → "Incl. 0g Added Sugars" wrong (was already wrong with honey/coconut sugar) |
| 21 CFR 101.60(c)(2) | "No added sugar" only if no sugars or sugar-containing ingredients added (i)–(v), plus a "not low calorie" disclosure | any sugar-type ingredient present | NO ADDED SUGAR badge must go (conflict → ask) |
| 21 CFR 101.4(a) | Ingredients in **descending order of predominance by weight** | ingredient replaced | Date syrup position may differ from honey's; ask |
| GS1 GTIN Mgmt Std, rule "Declared Net Content" | Any change to the declared net content → **new GTIN** | net qty changes | Barcode = HOLD placeholder until GS1 issues the GTIN; keep size + quiet zone |
| USDA NOP 7 CFR 205.301(b) | "Organic" (USDA seal) needs ≥ 95 % organic ingredients | ingredient replaced | Ask: are sunflower oil and date syrup organic? |
| vegan.org certification | Honey is not vegan | sweetener changes | Swap *resolves* an existing conflict (honey + Certified Vegan mark) |

Esko context: Esko AI "Packaging Artwork Suite" (announced at Esko World 2026) "reads supplied information, builds a consolidated brief, and applies updates to your artwork"; WebCenter "Comply" does AI artwork checks. Problem 1 mirrors their roadmap.
