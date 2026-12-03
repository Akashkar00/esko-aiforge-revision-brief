# Demo script (target 1:55, limit 2:00; narration is about 225 words, roughly 1:50 at 120 wpm)

Labels below match `app/ui.py` as of this writing. If the UI changes, re-check them before recording. Row numbers (R6, R11, R12) are the same in the rules-only run and the live Gemini run on the sample (both checked 3 Dec).

## Before recording

- Window: browser at 1920x1080, Streamlit page at 100 % zoom (use 110 % if text is small in the capture). Hide bookmarks bar and other tabs.
- Run `uv run streamlit run app/ui.py`, open the page, click **Analyze** once to warm the caches, then reload so the landing page is shown first.
- Sidebar: keep it open on the landing page (the **Analyze** button is in it). After clicking Analyze, collapse it with the chevron so the brief gets full width.
- Start Streamlit from a shell where `GEMINI_API_KEY` is set; the sidebar badge should read "AI: live · gemini-3.8-flash" with "Use AI reasoning" ticked. The first Analyze makes several Gemini calls (extraction, ripple, one per logo), so do it before recording; after that the answers come from `.cache/llm` and Analyze is instant. If the badge reads "AI: unavailable - rules-only mode", use the rules-mode narration at 0:10 instead. Do not claim live AI output that did not run.
- Pre-generate the annotated proof once and open `annotated_proof.pdf` in a PDF viewer at the page with the numbered boxes, so the last cut is instant.
- Close notifications. Use a quiet room. Record at 1080p, 30 fps, mic check first.
- Do one full dry run first with a timer so the caches (analysis, proof PDF) are warm. If over 1:55, drop the Reject click first, then the XLSX mention.
- Questions are sorted by rows affected, so Q_NAS (1 row) may need a scroll; Q_SERVING is near the top. The **Use recommended answers (N)** count only includes unanswered questions with a [recommended] option.

## Beats

| Time | Screen and clicks | Narration |
|---|---|---|
| 0:00 | Landing page ("Artwork Change Brief", How it works, sample carton image). | "A change request is an email. It says five things. The real work is everything it does not say." |
| 0:10 | Point at sidebar AI badge. Click **Analyze** in the sidebar. Tab "1 - Email to changes" opens. | "Berry Crunch going from 480 to 600 grams. Gemini reads the email and names the logos; the rules and the arithmetic do the regulation." (Rules mode: "This is rules mode; with a Gemini key, Gemini adds extraction, ripple suggestions and logo labelling.") |
| 0:22 | Tab 1: hover the highlighted email text and the green "quote verified" badges; point at "5 of 5 quotes verified verbatim". | "Each change is tied to the exact words in the email. If a quote or value is not there, it is flagged." |
| 0:35 | Point at the chips: 5 changes requested, 12 found beyond the email, conflicts. Click tab **3 - Revision brief**. Click the row **R6** (Net quantity - placement). Artwork zooms to the front panel, dashed zone. | "Five requested, twelve found beyond the email. Net quantity is only on the back; FDA rules want it on the front, bottom thirty percent, at least three-sixteenths of an inch. The dashed box is that zone." |
| 0:55 | In the detail card, point at Reason, Source and Evidence. | "Every row has a reason, a cited source, evidence and a confidence." |
| 1:03 | Click tab **2 - Questions**. Select the **60 g** option under Q_SERVING yourself (it has no recommended option). Click **Use recommended answers (4)**: it fills only the questions that have an option marked [recommended] (Q_NAS, Q_FOP, Q_NETQTY_PDP, Q_BARCODE) and opens the brief. Q_ORGANIC, Q_DATE_SYRUP and the other 4 stay open (6 open; toast: "5 answer(s) applied"). | "It does not guess. Date syrup is an added sugar, which breaks the NO ADDED SUGAR badge under 21 CFR 101.60. I pick the 60 gram reference amount myself; the button applies only recommended answers, like removing the badge. The rest stay open." |
| 1:20 | Tab 3: click **R11** (NO ADDED SUGAR). Artwork zooms to the top panel badge; "New value: Remove badge", source "User answer". Click **R5** (Barcode): purple HOLD. | "The badge row cites my answer. The barcode stays on hold: new net content needs a new GTIN." |
| 1:32 | Click **R12**, click **Reject (1)**. | "I can reject any row; the audit keeps it." |
| 1:38 | Click tab **4 - Export**. Tick "Release with TBC/HOLD items clearly marked". Click **Download** on "Annotated proof (PDF)". Cut to the open PDF showing numbered boxes. | "Export warns about open items. The annotated proof numbers boxes on the original artwork, matching the brief rows." |
| 1:48 | Cut to README "Why you can trust it" table (or the eval line in the terminal). | "Checked against an answer key written before the code: thirty-six of thirty-six; a junk brief scores three percent." |
| 1:55 | Hold on the Revision brief page. | "Verified quotes, cited rules, and it asks instead of guessing." |

## If something goes wrong on the take

- Brief row order or numbers differ: the rows are sorted explicitly, so R1-R5 are the requested ones and R6-R17 are derived. Select by the element name if a number moved.
- Selection does not zoom: use "Select by row number (alternative to clicking)" under the table.
- The proof download is slow: it is cached after the first build; keep the pre-opened PDF as the cut.
