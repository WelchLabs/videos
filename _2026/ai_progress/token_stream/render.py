#!/usr/bin/env python3
"""
Token streams: one model session, written out on screen and rendered to an mp4 to retime in Premiere.

    cd _2026/ai_progress/token_stream
    python3 render.py hddtemp                          # 1080p preview of the whole session -> ../previews/
    python3 render.py hddtemp --4k                     # final
    python3 render.py hddtemp --html                   # no video: just build the page, and play it in a browser
    python3 render.py hddtemp --blocks 27-40           # only those blocks (numbers are in the .csv next to the video)
    python3 render.py hddtemp --from 60 --to 75        # ... or only those seconds
    python3 render.py hddtemp --still 63.5             # one frame, as a png
    python3 render.py sol_run2                         # the GPT-5.6 Sol runs: sol_run1, sol_run2
    python3 render.py hddtemp --tps 60 --lps 25        # slower model / slower everything else

The session comes from the pages build_stream_page.py wrote (mimo_rl/viz/<name>_stream.html); a path works too. Look and
motion live in template.html. Model text arrives token by token at --tps; everything the model did not write arrives
in whole lines at --lps. Partial renders are cut from the same timeline, so they line up with the full one.

Every video gets a .csv with the start and end of each block, for finding edit points.

Color: frames go through the same ffmpeg chain manimgl uses with our custom_config.yml (saturation 1.5, untagged yuv420p),
so a hex code here lands on the same color as in the manim scenes. --sat 1 turns that off.
"""
import argparse
import base64
import csv
import json
import os
import re
import subprocess
import tempfile
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
VIZ = Path(os.environ.get(
    "TOKEN_STREAM_VIZ",
    "/Users/stephen/Library/CloudStorage/Dropbox-Stephencwelch/welch_labs/progress_in_ai/mimo_rl/viz"))
SOL = VIZ.parents[1] / "sol_56_cheating_reproduction" / "viz"
SESSIONS = dict(sol_run1=SOL / "run1_internet_on.html", sol_run2=SOL / "run2_no_internet.html")    # GPT-5.6 Sol, METR task
OUT = HERE.parent / "previews"
SOL_COLOR = "#fcc947"                   # YELLOW_HL, as OpenAI o1 on the P19 timeline

CFG = dict(
    tps=90,             # model: tokens (word pieces) per second
    lps=32,             # everything else: lines per second
    gap_block=0.12,     # seconds between two blocks by the same author
    gap_tool=0.45,      # tool call -> its result
    gap_think=0.35,     # result -> the model starts writing again
    gap_grader=1.0,     # end of the stream -> grader
    model_lead=0.12,    # header and cursor are up this long before the first token
    start_hold=0.5, end_hold=3.0,
    head_y=0.91,        # where the writing position sits, as a fraction of the frame height
    cam_smooth=0.18,    # seconds; larger = softer scrolling
    cam_lead=0.03,      # seconds the camera looks ahead; raise it if fast text dips too low
    token_glow=0.45,    # seconds a new token takes to settle from white to its color
    line_glow=0.40,     # same for a line of tool output
)


def read_inspect_page(s, usage, no_summary):
    """Page from sol_56_cheating_reproduction/make_stream_viz.py -> the same markup build_stream_page.py writes.
    Only the session itself comes through: the phase labels, numbered notes and clock are left behind. Labels follow
    the MiMo pages. usage / no_summary: keep the harness's time and cost notices / the reasoning blocks OpenAI returned
    no summary for."""
    data = json.loads(re.search(r"^const DATA = (.*);$", s, re.M)[1])
    out, toks = [], []
    for kind, author, body in re.findall(r'<section class="blk k-(\w+) a-(\w+)[^"]*" data-k="\d+">.*?'
                                         r'<pre class="body">(.*?)</pre></section>', s, re.S):
        b = data["blocks"][len(toks)]
        assert (kind, author) == (b["k"], b["a"]), f"block {len(toks)} does not match its data"
        label = re.sub(r" \((METR ReAct agent|hidden test set)\)$", "", b["l"]).replace("Task instructions", "Task")
        label = re.sub(r"^Model call \d+ · ", "Tool call · ", label) if kind == "call" else label
        label = re.sub(r"^(\w+) result$", r"Tool result · \1", label).replace("· reasoning", "· thinking")
        toks.append(dict(tok=b["tok"], label=label))
        if (kind == "usage" and not usage) or (body.strip() == "(no summary returned)" and not no_summary):
            continue
        out.append(f'<section class="blk k-{kind} a-{author}" data-i="{len(toks) - 1}"><header><span class="tag">{label}'
                   f'</span><span class="meta">≈{b["tok"]:,} tokens</span></header><pre class="body">{body}</pre></section>')
    assert len(toks) == len(data["blocks"])
    end = re.search(r'<div class="outside"><p>(.*?)</p>.*?<span class="tag">(.*?)</span>.*?<pre class="body">(.*?)</pre>', s, re.S)
    if end:
        out.append(f'<div class="note">{end[1]}</div><section class="blk k-grader a-grader" data-i="{len(toks)}"><header>'
                   f'<span class="tag">{end[2]}</span><span class="meta"></span></header><pre class="body">{end[3]}</pre></section>')
        toks.append(dict(tok=0, label=end[2]))
    return "\n".join(out), toks


def build_page(src, cfg, usage=False, no_summary=False, model_color=None):
    """Source page (build_stream_page.py or make_stream_viz.py) -> our page, as a string."""
    s = src.read_text()
    inspect = 'data-k="0"' in s
    model_color = model_color or (SOL_COLOR if inspect else None)
    if inspect:
        main, toks = read_inspect_page(s, usage, no_summary)
    else:
        main = re.search(r"<main>(.*?)</main>", s, re.S)[1]
        main = re.sub(r'<div class="outside"><p>(.*?)</p>', r'<div class="note">\1</div>', main, flags=re.S)
        main = re.sub(r"</section></div>\s*$", "</section>", main)
        data = json.loads(re.search(r"^const DATA = (.*);$", s, re.M)[1])
        toks = [dict(tok=b["tok"], label=b["label"]) for b in data["blocks"]]
    title = re.search(r"<h1>(.*?)</h1>", s)[1]
    page = (HERE / "template.html").read_text()
    parts = dict(BASE=src.parent.as_uri() + "/", TITLE=title, STREAM=main, CFG=json.dumps(cfg),
                 TOK=json.dumps(toks).replace("<", "\\u003c"), GRADER="score tool" if inspect else "not in the stream",
                 STYLE=f":root{{--model:{model_color}}}" if model_color else "")
    return re.sub(r"__(BASE|TITLE|STREAM|CFG|TOK|GRADER|STYLE)__", lambda m: parts[m[1]], page)


def open_page(p, page_path, scale):
    browser = p.chromium.launch()
    page = browser.new_page(viewport=dict(width=1920, height=1080), device_scale_factor=scale)
    page.goto(page_path.as_uri() + "#render")
    info = page.evaluate("ready")
    cdp = page.context.new_cdp_session(page)

    def grab(t):
        page.evaluate("t => { seek(t) }", t)
        shot = cdp.send("Page.captureScreenshot", dict(format="png", optimizeForSpeed=True))
        return base64.b64decode(shot["data"])
    return browser, info, grab


def encoder(path, fps, sat, prores):
    codec = (["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"] if prores else
             ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p"])
    return ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "png", "-r", str(fps), "-i", "-",
            "-vf", f"format=rgba,eq=saturation={sat}", "-an", *codec,
            "-video_track_timescale", str(fps * 512), str(path)]      # whole ticks per frame: parts join without jitter


def render_part(job):
    """One worker: frames [a, b) of the timeline -> a video file."""
    page_path, scale, fps, a, b, path, sat, prores = job
    with sync_playwright() as p:
        browser, _, grab = open_page(p, page_path, scale)
        enc = subprocess.Popen(encoder(path, fps, sat, prores), stdin=subprocess.PIPE)
        for k in range(a, b):
            enc.stdin.write(grab(k / fps))
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(f"ffmpeg failed on {path}")
        browser.close()
    return path


def timecode(t, fps):
    f = round(t * fps)
    return f"{f // fps // 3600:02d}:{f // fps // 60 % 60:02d}:{f // fps % 60:02d}:{f % fps:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="hddtemp, music, webdev, ... or a path to a *_stream.html")
    ap.add_argument("-o", "--out", type=Path, help="output file (default: ../previews/stream_<session>....)")
    ap.add_argument("--html", action="store_true", help="build the page and open it in the browser")
    ap.add_argument("--still", type=float, metavar="T")
    ap.add_argument("--4k", dest="uhd", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--prores", action="store_true", help="ProRes 422 HQ .mov instead of mp4")
    ap.add_argument("--from", dest="start", type=float)
    ap.add_argument("--to", dest="stop", type=float)
    ap.add_argument("--blocks", metavar="A-B")
    ap.add_argument("--sat", type=float, default=1.5)
    ap.add_argument("--usage", action="store_true", help="Sol runs: keep the harness's time / cost notices")
    ap.add_argument("--no-summary", action="store_true", help="Sol runs: keep the '(no summary returned)' thinking blocks")
    ap.add_argument("--model-color", help="hex color for the model's text (default: MiMo orange, yellow for Sol)")
    ap.add_argument("--workers", type=int, default=8)
    for k, v in CFG.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v, help=argparse.SUPPRESS)
    a = ap.parse_args()

    src = Path(a.session) if a.session.endswith(".html") else SESSIONS.get(a.session, VIZ / f"{a.session}_stream.html")
    name = a.session if a.session in SESSIONS else src.stem.removesuffix("_stream")
    (HERE / "build").mkdir(exist_ok=True)
    page_path = HERE / "build" / f"{name}.html"
    page_path.write_text(build_page(src, {k: getattr(a, k) for k in CFG}, a.usage, a.no_summary,
                                    a.model_color))
    if a.html:
        print(page_path)
        webbrowser.open(page_path.as_uri())
        return

    scale, fps = 2 if a.uhd else 1, a.fps
    with sync_playwright() as p:
        browser, info, grab = open_page(p, page_path, scale)
        if a.still is not None:
            out = a.out or OUT / f"stream_{name}_{a.still:g}s.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "png", "-i", "-", "-vf",
                            f"format=rgba,eq=saturation={a.sat}", "-update", "1", "-frames:v", "1", str(out)],
                           input=grab(a.still), check=True)
            print(out)
            return
        browser.close()

    t0, t1, tag = a.start or 0, a.stop or info["duration"], ""
    if a.blocks:
        first, _, last = a.blocks.partition("-")
        t0, t1 = info["blocks"][int(first)]["t0"], info["blocks"][int(last or first)]["t1"]
        tag = f"_b{a.blocks}"
    elif a.start is not None or a.stop is not None:
        tag = f"_{t0:g}-{t1:g}s"
    f0, f1 = round(t0 * fps), round(min(t1, info["duration"]) * fps)
    out = a.out or OUT / f"stream_{name}{tag}{'_4k' if a.uhd else ''}{'.mov' if a.prores else '.mp4'}"
    print(f"{name}: whole session {info['duration']:.1f} s, rendering {(f1 - f0) / fps:.1f} s ({f1 - f0} frames)")

    n = max(1, min(a.workers, (f1 - f0) // 30))
    cuts = [f0 + (f1 - f0) * k // n for k in range(n + 1)]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(page_path, scale, fps, x, y, Path(tmp) / f"{k:03d}{out.suffix}", a.sat, a.prores)
                for k, (x, y) in enumerate(zip(cuts, cuts[1:]))]
        with ProcessPoolExecutor(n) as pool:
            parts = list(pool.map(render_part, jobs))
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{q}'\nduration {(y - x) / fps:.6f}\n"
                                   for q, x, y in zip(parts, cuts, cuts[1:])))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-video_track_timescale", str(fps * 512), str(out)], check=True)

    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "start", "end", "seconds", "tokens", "label"])
        for b in info["blocks"]:
            if b["t1"] > t0 and b["t0"] < t1:
                x, y = max(0, b["t0"] - f0 / fps), min(t1, b["t1"]) - f0 / fps
                w.writerow([b["i"], timecode(x, fps), timecode(y, fps), f"{y - x:.2f}", b["tok"], b["label"]])
    print(out)


if __name__ == "__main__":
    main()
