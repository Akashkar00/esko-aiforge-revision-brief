# Demo script (target 1:50, limit 2:00; narration is about 210 words, roughly 1:45 at 120 wpm)

The story is business first: what the email forgot, how few decisions are left for the brand owner, and how fast the agency gets a brief it can trust. Labels below match `app/ui.py` as checked in the browser on 6 Dec. If the UI changes, re-check them before recording. Record in your own voice.

## Before recording

- Window: browser at 1920x1080, Streamlit page at 100 % zoom. Hide bookmarks bar and other tabs.
- Start Streamlit from a shell where `GEMINI_API_KEY` is set; the sidebar badge should read "AI: live · gemini-3.8-flash" with "Use AI reasoning" ticked. Click **Analyze** once, answer the two decisions and click **Apply and update the brief** once, so every Gemini call is cached under `.cache/llm`. Then reload so the landing page is shown first.
- If the badge reads "AI: unavailable - rules-only mode", use the rules-mode lines below. Do not claim live AI output that did not run.
- Pre-generate the annotated proof once and open it in a PDF viewer at the page with the numbered boxes, so the last cut is instant.
- Do one dry run with a timer. If over 1:55, drop the detail-card beat first.

## Beats

| Time | Screen and clicks | Narration |
|---|---|---|
| 0:00 | Landing page (title, How it works, sample carton). | "A packaging change arrives as a short email. It asks for five things. What costs money is what it forgets." |
| 0:10 | Click **Analyze**. Point at the green banner: "The email asks for 5 changes. The pack needs 17: 12 more the email never mentioned, 9 of them US labelling requirements." | "Berry Crunch goes from 480 to 600 grams, with a new oil and sweetener. The pack actually needs seventeen changes; nine are legal requirements. Missing one means another proof round, or a non-compliant pack on shelf." |
| 0:30 | Point at the four chips: Ready for the agency 9, Decisions needed from you 2 (9 more answered for you), Waiting on numbers, Found beyond the email 12 (AI found 6, rules confirmed them, rules caught 6 more). | "Nine rows are ready to send now. Only two decisions need me. The AI found half of the hidden changes on its own; the rulebook confirmed them and caught the rest." (Rules mode: "The rulebook finds all twelve; with Gemini on, the AI proposes them first and the rules check it.") |
| 0:48 | Tab **2 · Your decisions**. Pick **Replace in place (Honey's position)** and **Same carton — fill volume confirmed**. Open **Answered for you (9)** and point at one reason (serving size 60 g). | "These are real business calls: the recipe percentage and the carton. Everything the law or the email already decides is answered for me, with the reason, and I can change any of it." |
| 1:05 | Click **Apply and update the brief**. The brief tab opens; chips now read 0 decisions. | "Two clicks, and nothing is left to decide." |
| 1:12 | Click the row **R11** (NO ADDED SUGAR claim) in the table. The artwork zooms to the badge; the card shows the plain reason, "AI + rule ✔", and "What the AI said". | "Each row says what to change, where, and why in plain words. This badge would be false with date syrup; the AI and the regulation both flagged it." |
| 1:27 | Click **Accept all ready rows**. | "I approve the ready rows in one go." |
| 1:32 | Tab **4 · Send**. Point at the list: rows waiting on numbers from the product team, barcode on hold. Tick **Release with TBC/HOLD items clearly marked**; click **Download** on "Annotated proof (PDF)"; cut to the open PDF with numbered boxes. | "What is still open is marked, not hidden: nutrition numbers from the lab, and the barcode until GS1 issues it. The agency gets a brief and a numbered proof." |
| 1:47 | Hold on the brief. | "Fewer questions, nothing forgotten, and a brief the agency can act on today." |

## If something goes wrong on the take

- Rows R1-R5 are the requested changes and R6-R17 are derived; row numbers are stable. Select by name if a number moved.
- Selection does not zoom: use "Select by row number (alternative to clicking)" under the table.
- After **Apply and update the brief** the page takes a few seconds; wait for the chips to change before clicking.
- A "Change" popover that is still open swallows the next click: click outside it first.
- The AI counts on the chip can differ by one between live runs; read what is on screen.
