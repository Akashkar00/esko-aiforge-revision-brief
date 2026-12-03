"""Record the < 2 min demo video of the Streamlit app (scripted, narrated, captioned).

Usage:
  uv run streamlit run app/ui.py --server.port 8502 --server.headless true   # in another shell
  uv run --with playwright python scripts/record_demo.py [--url http://localhost:8502] [--voice]
  (--voice: use your own narration from scripts/record_narration.py)
Needs: macOS `say` (narration), ffmpeg. Writes outputs/demo/demo.mp4.

Frames come from Chrome's screencast (JPEG q=92) with their own timestamps; each beat's
narration clip is placed at the beat's start time, so audio and clicks stay in sync.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import time
from pathlib import Path

import pymupdf
from playwright.async_api import Page, async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "demo"
FRAMES = OUT / "frames"
AUDIO = OUT / "audio"
W, H = 1920, 1080
GAP = 0.3  # silence after each narration clip
N_ROWS = 17  # rows in the sample brief

CSS = """
#demo-cursor{position:fixed;z-index:2147483646;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;
 background:rgba(217,38,38,.85);box-shadow:0 0 0 6px rgba(217,38,38,.25);pointer-events:none;
 transition:left .55s cubic-bezier(.4,0,.2,1),top .55s cubic-bezier(.4,0,.2,1),transform .12s;left:960px;top:1200px}
#demo-cursor.down{transform:scale(.7)}
.demo-spot{position:fixed;z-index:2147483645;border:3px solid #F2A900;border-radius:10px;pointer-events:none;
 box-shadow:0 0 0 4000px rgba(0,0,0,.10);transition:opacity .3s}
#demo-cap{position:fixed;z-index:2147483647;left:50%;bottom:22px;transform:translateX(-50%);max-width:1500px;
 background:rgba(20,24,18,.86);color:#fff;font:500 22px/1.35 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;
 padding:10px 22px;border-radius:10px;text-align:center;pointer-events:none;transition:opacity .25s}
#demo-overlay{position:fixed;inset:0;z-index:2147483640;background:#fff;display:flex;align-items:center;
 justify-content:center;flex-direction:column;opacity:0;transition:opacity .45s;pointer-events:none}
#demo-overlay.on{opacity:1}
"""


NARRATION = OUT / "narration.json"


def clip(key: str) -> Path:
    """The narration clip for a beat: <key>.wav (own voice) or <key>.aiff (macOS say)."""
    for ext in ("wav", "aiff"):
        if (AUDIO / f"{key}.{ext}").exists():
            return AUDIO / f"{key}.{ext}"
    raise FileNotFoundError(f"no narration clip for {key} in {AUDIO}")


def say_len(key: str) -> float:
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(clip(key))]))


class Rec:
    def __init__(self, page: Page, narration: dict[str, str]):
        self.page, self.narr = page, narration
        self.beats: list[tuple[str, float]] = []
        self._t_end = 0.0

    async def inject(self):
        await self.page.evaluate("""css => { if (document.getElementById('demo-cursor')) return;
            const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s);
            for (const id of ['demo-cursor','demo-cap','demo-overlay']) { const d = document.createElement('div');
              d.id = id; document.body.appendChild(d); }
            document.getElementById('demo-cap').style.opacity = 0; }""", CSS)

    async def beat(self, key: str):
        """Start a beat: caption on, remember the start; returns the time it should end."""
        await self.end_wait()
        t = time.time()
        self.beats.append((key, t))
        await self.page.evaluate("t => { const c = document.getElementById('demo-cap'); c.textContent = t;"
                                 " c.style.opacity = 1; }", self.narr[key])
        self._t_end = t + say_len(key) + GAP

    async def end_wait(self):
        rest = self._t_end - time.time()
        if rest > 0:
            await asyncio.sleep(rest)

    async def cursor_to(self, x: float, y: float):
        await self.page.evaluate("([x,y]) => { const c = document.getElementById('demo-cursor');"
                                 " c.style.left = x+'px'; c.style.top = y+'px'; }", [x, y])
        await asyncio.sleep(0.6)

    async def click_xy(self, x: float, y: float):
        await self.cursor_to(x, y)
        await self.page.evaluate("() => document.getElementById('demo-cursor').classList.add('down')")
        await self.page.mouse.click(x, y)
        await asyncio.sleep(0.12)
        await self.page.evaluate("() => document.getElementById('demo-cursor').classList.remove('down')")

    async def click(self, locator):
        await locator.scroll_into_view_if_needed()
        b = await locator.bounding_box()
        await self.click_xy(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)

    async def spot(self, locator_or_box, hold: float = 1.6, pad: int = 6):
        if isinstance(locator_or_box, dict):
            b = locator_or_box
        else:
            await locator_or_box.scroll_into_view_if_needed()
            b = await locator_or_box.bounding_box()
        await self.page.evaluate("""([x,y,w,h,hold]) => { const d = document.createElement('div');
            d.className = 'demo-spot'; Object.assign(d.style, {left:x+'px', top:y+'px', width:w+'px', height:h+'px'});
            document.body.appendChild(d); setTimeout(() => { d.style.opacity = 0; setTimeout(() => d.remove(), 350); },
            hold*1000); }""", [b["x"] - pad, b["y"] - pad, b["width"] + 2 * pad, b["height"] + 2 * pad, hold])
        await self.cursor_to(b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.5)

    async def reveal_bottom(self, locator, margin: int = 150):
        """Scroll the nearest scrollable ancestor so the element's bottom sits `margin` px above the viewport bottom."""
        await locator.evaluate("""(el, m) => { let p = el.parentElement;
            while (p && !(p.scrollHeight > p.clientHeight + 2 && /(auto|scroll)/.test(getComputedStyle(p).overflowY)))
              p = p.parentElement;
            const dy = el.getBoundingClientRect().bottom - (innerHeight - m);
            if (dy > 0) (p || document.scrollingElement).scrollBy({top: dy, behavior: 'smooth'}); }""", margin)
        await asyncio.sleep(0.8)

    # ---------------------------------------------------------------- app helpers
    async def scroll_top(self):
        await self.page.evaluate("() => { for (const s of document.querySelectorAll('[data-testid=stMain], section.main,"
                                 " [data-testid=stAppViewContainer]')) s.scrollTo({top:0, behavior:'smooth'});"
                                 " window.scrollTo({top:0, behavior:'smooth'}); }")
        await asyncio.sleep(0.5)

    async def tab(self, label: str):
        await self.scroll_top()
        await self.click(self.page.locator("[data-testid=stTab]", has_text=label).first)
        await asyncio.sleep(1.2)

    async def grid_row_box(self, i: int) -> dict:
        grid = self.page.locator("[data-testid=stDataFrame]").first
        await grid.scroll_into_view_if_needed()
        g = await grid.bounding_box()
        rh = g["height"] / (N_ROWS + 1)  # header + rows, height="content"
        return {"x": g["x"], "y": g["y"] + rh * (i + 1), "width": g["width"], "height": rh, "cx": g["x"] + 18}

    async def toggle_row(self, i: int, expect: bool = True):
        b = await self.grid_row_box(i)
        await self.click_xy(b["cx"], b["y"] + b["height"] / 2)
        await asyncio.sleep(1.9)
        got = await self.selected_ids()
        want = f"R{i + 1}"
        if expect and want not in got:
            print(f"WARN: expected {want} selected, detail shows {got}")

    async def selected_ids(self) -> list[str]:
        txt = await self.page.locator(".detail b").all_inner_texts()
        return [t.split(" ·")[0].strip() for t in txt]


async def run(url: str):
    narration = dict(json.load(open(NARRATION)))
    FRAMES.mkdir(parents=True, exist_ok=True)
    for f in FRAMES.glob("*.jpg"):
        f.unlink()
    frames: list[tuple[float, str]] = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        ctx = await browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1,
                                        accept_downloads=True)
        page = await ctx.new_page()
        await page.goto(url)
        await page.get_by_role("button", name="Analyze").wait_for(timeout=60000)
        await asyncio.sleep(2.5)
        r = Rec(page, narration)
        await r.inject()

        cdp = await ctx.new_cdp_session(page)

        def on_frame(ev):
            n = len(frames)
            p = FRAMES / f"f{n:06d}.jpg"
            p.write_bytes(base64.b64decode(ev["data"]))
            frames.append((ev["metadata"]["timestamp"], p.name))
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]}))

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H,
                                                 "everyNthFrame": 1})
        await asyncio.sleep(1.0)

        # 0:00 landing
        await r.beat("s0")
        await asyncio.sleep(2.0)
        await r.spot(page.locator("textarea").first, hold=3.5)

        # 0:10 analyze
        await r.beat("s1")
        await r.spot(page.locator("span.pill").first, hold=2.2)
        await r.click(page.get_by_role("button", name="Analyze"))
        await page.get_by_text("quotes verified verbatim").wait_for(timeout=90000)
        await asyncio.sleep(1.0)

        # 0:22 email -> changes
        await r.beat("s2")
        await r.spot(page.locator("mark").first, hold=1.8)
        await r.spot(page.get_by_text("quote verified").first, hold=1.6)
        await r.spot(page.get_by_text("quotes verified verbatim"), hold=2.0)

        # 0:35 chips, brief, R6
        await r.beat("s3")
        await r.spot(page.locator("div.chip").nth(0), hold=1.4)
        await r.spot(page.locator("div.chip").nth(1), hold=1.4)
        await r.tab("Revision brief")
        await page.locator("[data-testid=stDataFrame]").first.wait_for()
        await asyncio.sleep(0.8)
        await r.toggle_row(5)  # R6
        await asyncio.sleep(0.6)
        img = page.locator("[data-testid=stImage] img, [data-testid=stImage]").first
        if await img.count():
            await r.reveal_bottom(img)
            b = await img.bounding_box()
            await r.spot(b, hold=1.2)
            zone = {"x": b["x"], "y": b["y"] + b["height"] * 0.66, "width": b["width"], "height": b["height"] * 0.34}
            await r.spot(zone, hold=2.6)

        # 0:55 detail card
        await r.beat("s4")
        await r.spot(page.locator(".detail").first, hold=3.5)

        # 1:03 questions
        await r.beat("s5")
        await r.tab("Questions")
        await asyncio.sleep(0.6)
        await r.click(page.get_by_text("60 g (RACC for RTE cereal)", exact=False).first)
        await asyncio.sleep(2.2)
        btn = page.get_by_role("button", name="Use recommended answers")
        await r.spot(btn, hold=1.4)
        await r.click(btn)
        await page.get_by_text("answer(s) applied").wait_for(timeout=60000)
        await asyncio.sleep(1.0)

        # 1:20 R11 then R5
        await r.beat("s6a")
        await r.tab("Revision brief")
        await page.locator("[data-testid=stDataFrame]").first.wait_for()
        await asyncio.sleep(0.6)
        for rid in await r.selected_ids():
            await r.toggle_row(int(rid[1:]) - 1, expect=False)
        await r.toggle_row(10)  # R11
        await r.spot(page.locator("[data-testid=stImage] img, [data-testid=stImage]").first, hold=1.4)
        await r.spot(page.locator(".detail").first, hold=2.0)
        await r.beat("s6b")
        await r.toggle_row(10, expect=False)
        await r.toggle_row(4)  # R5
        await r.spot(page.locator(".detail").first, hold=1.6)

        # 1:32 reject R12
        await r.beat("s7")
        await r.toggle_row(4, expect=False)
        await r.toggle_row(11)  # R12
        await r.click(page.get_by_role("button", name="Reject (1)"))
        await asyncio.sleep(1.2)

        # 1:38 export + proof
        await r.beat("s8")
        await r.tab("Export")
        await r.click(page.get_by_text("Release with TBC/HOLD items clearly marked"))
        await asyncio.sleep(2.0)
        dl_btn = page.locator("[data-testid=stDownloadButton] button").nth(2)
        await dl_btn.wait_for(timeout=60000)
        async with page.expect_download() as dl_info:
            await r.click(dl_btn)
        dl = await dl_info.value
        proof = OUT / "annotated_proof.pdf"
        await dl.save_as(proof)
        doc = pymupdf.open(proof)
        png = doc[0].get_pixmap(dpi=110).tobytes("png")
        await page.evaluate("""src => { const o = document.getElementById('demo-overlay');
            o.innerHTML = '<div style="font:600 26px -apple-system,Helvetica,Arial;color:#1E2A16;margin-bottom:14px">'
              + 'annotated_proof.pdf: numbered boxes match the brief rows</div>'
              + '<img src="' + src + '" style="max-width:1820px;max-height:900px;box-shadow:0 4px 24px rgba(0,0,0,.18)">';
            o.classList.add('on'); }""", "data:image/png;base64," + base64.b64encode(png).decode())
        await asyncio.sleep(2.0)

        # 1:48 trust card
        await r.beat("s9")
        await page.evaluate("""() => { const o = document.getElementById('demo-overlay');
            o.innerHTML = `<div style="font:700 44px -apple-system,Helvetica,Arial;color:#1E2A16;margin-bottom:26px">
              Evaluated against an answer key written before the code</div>
              <div style="font:500 30px/1.7 -apple-system,Helvetica,Arial;color:#1E2A16;text-align:left">
              Strict matcher: <b>36 / 36</b> &nbsp;(explicit 5/5 · derived 11/11 · conflicts 4/4 · keep 11/11 · noticed 5/5)<br>
              Junk keyword-dump brief, same matcher: <b>1 / 36 = 3 %</b><br>
              Two unseen change-request emails: <b>pass</b> &nbsp;·&nbsp; 84 unit tests pass<br>
              Same 36 / 36 with live Gemini and in rules-only mode</div>`; }""")

        # 1:55 close on the brief
        await r.beat("s10")
        await r.tab("Revision brief")
        await page.evaluate("() => document.getElementById('demo-overlay').classList.remove('on')")
        await asyncio.sleep(1.0)
        await r.end_wait()
        await asyncio.sleep(0.8)
        t_end = time.time()
        await cdp.send("Page.stopScreencast")
        await asyncio.sleep(0.5)
        await browser.close()

    json.dump({"beats": r.beats, "t_end": t_end, "frames": frames}, open(OUT / "timeline.json", "w"))
    assemble()


def assemble():
    tl = json.load(open(OUT / "timeline.json"))
    beats, t_end, frames = tl["beats"], tl["t_end"], sorted(tl["frames"])
    t0 = beats[0][1] - 0.3
    # frames: hold each until the next; start with the last frame at or before t0
    start_idx = max([i for i, (ts, _) in enumerate(frames) if ts <= t0] or [0])
    sel = frames[start_idx:]
    lines = ["ffconcat version 1.0"]
    for i, (ts, name) in enumerate(sel):
        a = max(ts, t0)
        b = sel[i + 1][0] if i + 1 < len(sel) else t_end
        if b <= a:
            continue
        lines += [f"file frames/{name}", f"duration {b - a:.4f}"]
    lines.append(f"file frames/{sel[-1][1]}")
    (OUT / "frames.ffconcat").write_text("\n".join(lines) + "\n")

    inputs, filt = [], []
    for n, (key, ts) in enumerate(beats):
        inputs += ["-i", str(clip(key))]
        ms = int((ts - t0) * 1000)
        filt.append(f"[{n + 1}:a]aresample=48000,adelay={ms}|{ms}[a{n}]")
    mix = "".join(f"[a{n}]" for n in range(len(beats)))
    filt.append(f"{mix}amix=inputs={len(beats)}:normalize=0,apad[aout]")
    total = t_end - t0
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(OUT / "frames.ffconcat"), *inputs, "-filter_complex", ";".join(filt),
           "-map", "0:v", "-map", "[aout]", "-vf", f"fps=30,scale={W}:{H}:flags=lanczos,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-c:a", "aac", "-b:a", "160k",
           "-t", f"{total:.2f}", "-movflags", "+faststart", str(OUT / "demo.mp4")]
    subprocess.run(cmd, check=True)
    print(f"wrote {OUT / 'demo.mp4'}  ({total:.1f} s)")
    for key, ts in beats:
        print(f"  {key:4s} at {ts - t0:6.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8502")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--voice", action="store_true",
                    help="use your own takes (outputs/demo/audio_voice, narration_voice.json) instead of macOS say")
    ap.add_argument("--audio-dir", help="folder with <beat>.wav/.aiff clips (overrides --voice)")
    ap.add_argument("--narration", help="captions JSON [[beat, text], ...] (overrides --voice)")
    a = ap.parse_args()
    if a.voice:
        AUDIO, NARRATION = OUT / "audio_voice", OUT / "narration_voice.json"
    if a.audio_dir:
        AUDIO = Path(a.audio_dir)
    if a.narration:
        NARRATION = Path(a.narration)
    if a.assemble_only:
        assemble()
    else:
        asyncio.run(run(a.url))
