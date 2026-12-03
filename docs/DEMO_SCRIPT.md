# Demo script (target 1:55, limit 2:00)

Labels below match `app/ui.py` as of this writing. If the UI changes, re-check them before recording. Row numbers (R6, R11, R12) come from the rules-only run on the sample.

## Before recording

- Window: browser at 1920x1080, Streamlit page at 100 % zoom (use 110 % if text is small in the capture). Hide bookmarks bar and other tabs.
- Run `uv run streamlit run app/ui.py`, open the page, click **Analyze** once to warm the caches, then reload so the landing page is shown first.
- Sidebar: keep it open on the landing page (the **Analyze** button is in it). After clicking Analyze, collapse it with the chevron so the brief gets full width.
- Check the sidebar AI badge. If it reads "AI: unavailable - rules-only mode", say so in the narration (line at 0:10). If you have credentials and a populated cache, it reads "AI: live" or "AI: cache-only"; change the line accordingly. Do not claim live AI output that did not run.
- Pre-generate the annotated proof once and open `annotated_proof.pdf` in a PDF viewer at the page with the numbered boxes, so the last cut is instant.
- Close notifications. Use a quiet room. Record at 1080p, 30 fps, mic check first.
- Do one full dry run with a timer. If over 1:55, drop the Reject click first, then the XLSX mention.

## Beats

| Time | Screen and clicks | Narration |
|---|---|---|
| 0:00 | Landing page ("Artwork Change Brief", How it works, sample carton image). | "A packaging change request is an email. The email says five things. The real work is everything it does not say." |
| 0:10 | Point at sidebar AI badge. Click **Analyze** in the sidebar. Tab "1 - Email to changes" opens. | "This is the sample: Berry Crunch going from 480 to 600 grams. It runs here in deterministic rules mode; with credentials, Claude does the email extraction, ripple suggestions and logo labelling." |
| 0:22 | Tab 1: hover the highlighted email text and the green "quote verified" badges; point at "5 of 5 quotes verified verbatim". | "Each change is tied to the exact words in the email. If a quote or a value is not really in the email, it is flagged and its confidence drops." |
| 0:35 | Point at the chips: 5 changes requested, 12 found beyond the email, conflicts. Click tab **3 - Revision brief**. Click the row **R6** (Net quantity - placement). Artwork zooms to the front panel, dashed zone. | "Five requested, twelve found beyond the email. Here: net quantity is only on the back. FDA rules put it on the front panel, bottom thirty percent, at least three-sixteenths of an inch. The dashed box is where nothing is printed yet." |
| 0:55 | In the detail card, point at Reason, Source and Evidence. | "Every row has a reason, a source with a CFR citation, evidence, and a confidence." |
| 1:03 | Click tab **2 - Questions**. Select the **Remove badge [recommended]** option under Q_NAS and the **60 g** option under Q_SERVING. Click **Use recommended answers**; the app opens the brief. | "It does not guess. Date syrup is an added sugar, so the NO ADDED SUGAR badge would break 21 CFR 101.60. It asks. I remove the badge and pick the 60 gram reference amount; the rest take the recommended answers." |
| 1:20 | Tab 3: click **R11** (NO ADDED SUGAR). Artwork zooms to the top panel badge; "New value: Remove badge", source "User answer". Click **R5** (Barcode): purple HOLD. | "The badge row now cites my answer. The barcode stays an empty placeholder and is marked hold, because a new net content needs a new GTIN." |
| 1:32 | Click **R12**, click **Reject (1)**. | "I can reject any row. The audit keeps the decision." |
| 1:38 | Click tab **4 - Export**. Tick "Release with TBC/HOLD items clearly marked". Click **Download** on "Annotated proof (PDF)". Cut to the open PDF showing numbered boxes. | "Export warns about open items. The annotated proof puts numbered boxes on the original artwork, matching the brief rows, plus XLSX, PDF and an audit file." |
| 1:48 | Cut to README "Why you can trust it" table (or the eval line in the terminal). | "Checked against an answer key written before the code: thirty-six of thirty-six; a junk brief scores three percent; two alternative change requests pass." |
| 1:55 | Hold on the Revision brief page. | "Verified quotes, cited rules, and it asks instead of guessing." |

## If something goes wrong on the take

- Brief row order or numbers differ: the rows are sorted explicitly, so R1-R5 are the requested ones and R6-R17 are derived. Select by the element name if a number moved.
- Selection does not zoom: use "Select by row number (alternative to clicking)" under the table.
- The proof download is slow: it is cached after the first build; keep the pre-opened PDF as the cut.
