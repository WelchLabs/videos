#!/usr/bin/env python3
"""
Replay of the MiMo-V2.6 RL runs in Xiaomi's own dashboard UI (mimo.xiaomi.com/rl), rendered to an mp4.

    cd _2026/ai_progress/mimo_dashboard
    python3 render_dashboard.py                  # 1080p -> ../previews/mimo_dashboard.mp4
    python3 render_dashboard.py --4k             # final
    python3 render_dashboard.py --html           # no video: build the page and play it in a browser
    python3 render_dashboard.py --still 21       # one frame, as a png
    python3 render_dashboard.py --replay 90      # slower (seconds for the whole run; default 60)
    python3 render_dashboard.py --light          # their light theme

site/ holds their stylesheet, chart code, number formatting and font, unchanged apart from the font's path.
template.html picks the panels, lays them out in one 16:9 frame and shows them as of any moment. The numbers come from
../data/mimo_rl/replay.json through ../mimo_timeline.py.

Differences from the live page: the chart axes are those of the finished run (theirs rescaled as data came in), one UTC
clock replaces the four city clocks, and one feed holds both runs, without the sampler reports (only a few windows of
them survive). The accepted count in the progress bar is interpolated between the reports we have.

Frames are captured with ../token_stream/render.py. Colors are left as they are on the site; --sat 1.5 gives them the
same boost custom_config.yml gives the manim scenes.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "token_stream")]
from mimo_timeline import DATA, Run                           # noqa: E402
from render import open_page, render_part, sync_playwright    # noqa: E402

OUT = HERE.parent / "previews"
GROUPS = ("code", "general", "cyber", "visual", "chat")       # their order, which sets the colors
CFG = dict(
    zoom=1.4,           # how much larger than on the site
    hold=1.0, replay=60.0, end_hold=5.0,
    draw=0.3,           # seconds a new point / bar takes to come in
    slide=0.3,          # ... and a new row in the feed or notices
    quiet=900,          # seconds (of the run) after a relaunch before the first sampler report
    batch="pro",        # whose batch composition to show
    theme="dark",
)


def composition(raw):
    """Trained prompts per step and category, computed the way their page does it."""
    S, n = raw["series"], len(raw["steps"])
    names = [t.split("/num_accepted/")[0] for t in S if t.endswith("/num_accepted/held")]
    get = lambda d, kind, i: S[f"{d}/num_accepted/{kind}"][i] or 0          # noqa: E731
    out = {g: [] for g in GROUPS}
    for i in range(n):
        used = {d: max(0, get(d, "held", i - 1) + get(d, "step", i) - get(d, "held", i)) if i else 0 for d in names}
        if not i or abs(sum(used.values()) - 1568) > 0.05 * 1568:           # right after a relaunch
            carry = {d: get(d, "carryover", i) for d in names}
            fresh, total = max(0, 1568 - sum(carry.values())), sum(get(d, "step", i) for d in names) or 1
            used = {d: carry[d] + get(d, "step", i) * fresh / total for d in names}
        for g in GROUPS:
            out[g].append(sum(v for d, v in used.items() if d.split("/")[1] == g))
    return out


def page_data():
    raw = json.loads(DATA.read_text())
    scores = next(b for b in raw["benchmarks"] if b["key"] == "deepswe")["results"]
    never = 1e12
    cap = lambda t: never if math.isinf(t) else t                           # noqa: E731
    runs = {}
    for key in ("pro", "flash"):
        r, src = Run(key, raw["runs"][key], scores), raw["runs"][key]
        runs[key] = dict(
            label=src["label"], start=r.start, end=r.end, cost_per_s=r.cost_per_s, events=src["events"],
            relaunches=r.relaunches, steps=src["steps"], walls=src["walls"], composition=composition(src),
            done=[dict(step=c["step"], t=c["t"], rate=c["rate"] / 100, tokens=c["tokens"], dropped=cap(c["dropped"]))
                  for c in r.done],
            deepswe=[dict(step=int(s), t=src["walls"][int(s) - 1], v=v, dropped=never)
                     for s, v in sorted(scores[key].items(), key=lambda kv: int(kv[0]))],
            attempts=[dict(step=a.step, t0=a.t0, curve=a.curve.tolist()) for a in r.attempts])
    return dict(runs=runs, notices=raw["notices"])


def build_page(cfg):
    page = (HERE / "template.html").read_text()
    for name, value in dict(BASE=HERE.as_uri() + "/", CFG=json.dumps(cfg),
                            DATA=json.dumps(page_data()).replace("<", "\\u003c")).items():
        page = page.replace(f"__{name}__", value, 1)
    (HERE / "build").mkdir(exist_ok=True)
    path = HERE / "build" / "dashboard.html"
    path.write_text(page)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--html", action="store_true")
    ap.add_argument("--still", type=float, nargs="+", metavar="T", help="seconds into the video")
    ap.add_argument("--4k", dest="uhd", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--prores", action="store_true", help="ProRes 422 HQ .mov instead of mp4")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--replay", type=float, default=CFG["replay"])
    ap.add_argument("--batch", choices=("pro", "flash"), default=CFG["batch"])
    ap.add_argument("--sat", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    page_path = build_page({**CFG, "replay": a.replay, "batch": a.batch, "theme": "light" if a.light else "dark"})
    if a.html:
        print(page_path)
        webbrowser.open(page_path.as_uri())
        return
    scale, name = 2 if a.uhd else 1, f"mimo_dashboard{'_light' if a.light else ''}"
    with sync_playwright() as p:
        browser, info, grab = open_page(p, page_path, scale)
        for t in a.still or []:
            out = a.out or OUT / f"{name}_{t:g}s.png"
            out.write_bytes(grab(t))
            print(out)
        browser.close()
    if a.still:
        return

    out = a.out or OUT / f"{name}{'_4k' if a.uhd else ''}{'.mov' if a.prores else '.mp4'}"
    frames = round(info["duration"] * a.fps)
    print(f"rendering {info['duration']:.1f} s ({frames} frames)")
    cuts = [frames * k // a.workers for k in range(a.workers + 1)]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(page_path, scale, a.fps, x, y, Path(tmp) / f"{k:03d}{out.suffix}", a.sat, a.prores)
                for k, (x, y) in enumerate(zip(cuts, cuts[1:]))]
        with ProcessPoolExecutor(a.workers) as pool:
            parts = list(pool.map(render_part, jobs))
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{q}'\nduration {(y - x) / a.fps:.6f}\n"
                                   for q, x, y in zip(parts, cuts, cuts[1:])))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                        "-video_track_timescale", str(a.fps * 512), str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
