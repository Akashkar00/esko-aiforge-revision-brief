"""Record your own narration for the demo video, one line at a time.

Run in a normal terminal (it needs the keyboard and the microphone):
  cd ~/Desktop/esko-aiforge && uv run python scripts/record_narration.py
  uv run python scripts/record_narration.py s5 s8      # redo only these lines

For each line: Enter = start, Enter = stop, then it plays the take back:
  Enter = keep · r = redo · q = quit (kept takes are saved).
Takes are trimmed (silence at both ends) and loudness-normalised into outputs/demo/audio_voice/.
The first run makes macOS ask whether your terminal may use the microphone: allow it.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "outputs" / "demo"
LINES = DEMO / "narration_voice.json"
OUT = DEMO / "audio_voice"
TTS = DEMO / "audio"
ACTION_OVERHEAD = 3.0  # seconds of clicks between lines that speech does not cover (measured on the TTS take)
LIMIT = 120.0

BOLD, DIM, GRN, YEL, RED, RST = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def dur(p: Path) -> float:
    try:
        return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", str(p)]))
    except Exception:
        return 0.0


def pick_device(name_hint: str | None) -> str:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    audio = out.split("audio devices:")[-1]
    devs = re.findall(r"\[(\d+)\] (.+)", audio)
    hint = (name_hint or "MacBook").lower()
    for idx, name in devs:
        if hint in name.lower():
            return idx
    print(f"{YEL}No input matching '{hint}'; available:{RST}", *[f"  [{i}] {n}" for i, n in devs], sep="\n")
    return devs[0][0] if devs else "0"


def record(dev: str, raw: Path) -> None:
    input(f"{DIM}  Enter = start recording{RST}")
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
                             "-i", f":{dev}", "-ac", "1", "-ar", "48000", str(raw)], stdin=subprocess.PIPE)
    input(f"{RED}  ● recording… Enter = stop{RST}")
    proc.communicate(b"q")


def clean(raw: Path, out: Path) -> None:
    # trim leading/trailing silence, gentle high-pass, then loudness-normalise to -16 LUFS
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15,"
            "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.25,areverse")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-af",
                    f"highpass=f=80,{trim},loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", str(out)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", help="only (re)record these lines, e.g. s5 s8")
    ap.add_argument("--device", help="part of the microphone name (default: MacBook)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found"); return 1
    lines = json.load(open(LINES))
    todo = [(k, t) for k, t in lines if not a.keys or k in a.keys]
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pick_device(a.device)
    print(f"\n{BOLD}Demo narration · {len(todo)} line(s) · mic [{dev}]{RST}")
    print(f"{DIM}Speak at a calm, clear pace. Pause half a second before you start talking.{RST}\n")

    for n, (key, text) in enumerate(todo, 1):
        guide = dur(TTS / f"{key}.aiff")
        while True:
            print(f"{BOLD}[{n}/{len(todo)}] {key}{RST}  {DIM}(about {guide:.0f} s){RST}\n\n    {text}\n")
            raw = OUT / f"{key}.raw.wav"
            record(dev, raw)
            final = OUT / f"{key}.wav"
            clean(raw, final)
            raw.unlink(missing_ok=True)
            d = dur(final)
            flag = f"{YEL} (much longer than {guide:.0f} s){RST}" if guide and d > guide * 1.35 else ""
            print(f"  {GRN}take: {d:.1f} s{RST}{flag}  {DIM}playing back…{RST}")
            subprocess.run(["afplay", str(final)])
            ans = input(f"  Enter = keep · r = redo · q = quit: ").strip().lower()
            if ans == "r":
                continue
            if ans == "q":
                print("Stopped; kept takes are saved."); return 0
            break
        print()

    have = {k: dur(OUT / f"{k}.wav") for k, _ in lines if (OUT / f"{k}.wav").exists()}
    missing = [k for k, _ in lines if k not in have]
    speech = sum(have.values())
    est = speech + ACTION_OVERHEAD + 0.45 * len(lines)
    print(f"{BOLD}Recorded {len(have)}/{len(lines)} lines · speech {speech:.0f} s · estimated video {est:.0f} s{RST}")
    if missing:
        print(f"{YEL}Missing: {' '.join(missing)}  (run again with those keys){RST}")
    if est > LIMIT - 5:
        print(f"{YEL}Estimated length is close to or over 2:00; re-record the longest lines a little faster.{RST}")
    else:
        print(f"{GRN}Done. Tell Claude the narration is recorded.{RST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
