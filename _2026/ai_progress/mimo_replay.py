"""
Replay of Xiaomi's MiMo-V2.6 RL runs (the public stream at mimo.xiaomi.com/rl)  (ManimGL)

    manimgl _2026/ai_progress/mimo_replay.py MimoReplay

Pro and Flash together on one wall clock: 5.3 days in REPLAY seconds. Data: data/mimo_rl/replay.json (rebuild it with
data/mimo_rl/build_replay.py).

  left    DeepSWE score and training pass rate against wall-clock time; small marks on the axis are relaunches
  right   one card per run: step, cost, tokens, and the batch filling up (1 dot = 1 prompt, 1,568 per step, grouped
          by dataset and colored by category); under them the event log

What is measured and what is filled in
  measured      step completions, scores, relaunch times, notices, cost (a flat $/s, as on the dashboard), tokens,
                when each successful step started, stopped collecting and finished, and its final prompt counts
  interpolated  prompt counts inside a step: exact where we have sampler reports, otherwise along FILL_SHAPE (the
                shape of Pro step 30, the one step with reports over most of its length)
  assumed       work lost before a relaunch: we know when the job came back, not when it died. It is shown collecting
                and training at the previous step's pace, then as "down" once a normal step's time is up
  DeepSWE scores are plotted when their checkpoint finished training; Xiaomi posted them later.

Flash steps 16-17 were rolled back and redone: the step counter goes back to 15 and the discarded points turn dim.

MimoReplay is the animation, MimoReplayStill one frame of it (STILL_AT, hours into the run). Positions are storyboard
pixels (1920x1080). Times are unix seconds, UTC.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, ...)
from mimo_timeline import DATA, Run      # noqa: E402

# ----------------------------------------------------------------------------- look
BACKGROUND = "#1d1d1d"
RUNS = {"pro": ("MiMo-V2.6-Pro", "#ff6900"), "flash": ("MiMo-V2.6-Flash", "#65c8d0")}
CATEGORIES = {"code": "#cdbfa8", "visual": "#a58be0", "general": "#fcc947", "cyber": "#e0473a", "chat": "#6fb56c"}
DOWN_RED = "#e0473a"
HOUR = 3600.0

# charts (pixels): x0, x1 shared; per chart the plot's bottom and top, and the value range
X0, X1 = 150, 1040
CHARTS = {
    "deepswe": dict(y0=545, y1=265, lo=45, hi=75, ticks=(50, 60, 70), title="DEEPSWE SCORE", fmt="{:.1f}"),
    "pass": dict(y0=925, y1=665, lo=48, hi=68, ticks=(50, 55, 60, 65), title="PASS RATE ON TRAINING TASKS",
                 fmt="{:.1f}%"),
}
LINE_PX, DOT_R = 3.0, 4.5
GHOST = 0.28                            # opacity of rolled-back points

# run cards
CARD_X, CARD_W = 1130, 706
CARD_Y = {"pro": 215, "flash": 478}     # baseline of the run's name
COLS, ROWS = 98, 16                     # 1 dot = 1 prompt: 98 x 16 = 1568
BATCH = COLS * ROWS
PITCH = CARD_W / COLS
PROMPT_R = 2.7
EMPTY = 0.13                            # opacity of a prompt that isn't in yet

# event log
LOG_Y, LOG_LEAD, LOG_LINES, LOG_SIZE = 815, 33, 6, 18

# notices, shortened; key = start of the original text
NOTICE_TEXT = {
    "we have updated the latest deepswe": "New DeepSWE results posted",
    "the mimo-v2.6-pro run is restarting": "Out of GPU memory on one node",
    "we restarted the flash run from step 15": "Undetected infra error: back to step 15",
    "there was a network connectivity": "Lost network to graders. Cyber tasks removed",
    "the pro run restarted at step 17": "Out of GPU memory: uneven expert load",
    "we filtered out tasks": "Easier tasks filtered out",
}
NOTICE_RUN = {"we restarted the flash run from step 15": "flash", "we have updated the latest deepswe": None}


# ----------------------------------------------------------------------------- data
def load():
    raw = json.loads(DATA.read_text())
    scores = next(b for b in raw["benchmarks"] if b["key"] == "deepswe")["results"]
    runs = {k: Run(k, raw["runs"][k], scores) for k in RUNS}
    log = []
    for k, run in runs.items():
        log += [(r, k, "Relaunched") for r in run.relaunches] + [(run.end, k, "Run stopped")]
    for n in raw["notices"]:
        key = next(s for s in NOTICE_TEXT if n["text"].lower().startswith(s))
        log.append((n["t"], NOTICE_RUN.get(key, "pro"), NOTICE_TEXT[key]))
    return runs, sorted(log, key=lambda e: e[0])


def allot(target):
    """{dataset: target} -> {dataset: dots}, adding up to BATCH."""
    total = sum(target.values())
    exact = {d: v * BATCH / total for d, v in target.items()}
    dots = {d: int(v) for d, v in exact.items()}
    for d in sorted(exact, key=lambda d: dots[d] - exact[d])[:BATCH - sum(dots.values())]:
        dots[d] += 1
    return dots


def ramp(x):
    return float(smooth(float(np.clip(x, 0, 1))))


# ----------------------------------------------------------------------------- pieces
class Ticker(VGroup):
    """Text that can change every frame: glyphs are made once and laid out with the font's own advances (Open Sans
    digits are all the same width, so numbers don't jitter). x is the left or right edge."""
    _fonts, _glyphs = {}, {}

    def __init__(self, x, y, size_px, color=FRESH_TAN, weight="SEMIBOLD", anchor="left"):
        super().__init__()
        self.at, self.size_px, self.ink, self.weight, self.anchor = (x, y), size_px, color, weight, anchor
        self.string = None

    def _advance(self, c):
        if self.weight not in self._fonts:
            file = Path.home() / "Library/Fonts" / f"OpenSans-{'SemiBold' if self.weight != 'MEDIUM' else 'Medium'}.ttf"
            self._fonts[self.weight] = ImageFont.truetype(str(file), 1000)
        return self._fonts[self.weight].getlength(c) / 1000 * self.size_px

    def _glyph(self, c):
        key = (c, self.size_px, self.weight)
        if key not in self._glyphs:
            self._glyphs[key] = px_text(c, self.size_px, 960, 540, weight=self.weight)
        return self._glyphs[key].copy()

    def show(self, string, opacity=1.0):
        if (string, opacity) == self.string:
            return self
        self.string = (string, opacity)
        x, y = self.at
        if self.anchor == "right":
            x -= sum(self._advance(c) for c in string)
        glyphs = []
        for c in string:
            if c != " ":
                glyphs += list(self._glyph(c).shift(P(x, y) - P(960, 540)).set_fill(self.ink, opacity))
            x += self._advance(c)
        self.set_submobjects(glyphs)
        return self


def right_text(string, size, x, y, **kw):
    t = px_text(string, size, x, y, **kw)
    return t.shift((P(x, 0)[0] - t.get_right()[0]) * RIGHT)


def mid_text(string, size, x, y, **kw):
    return px_text(string, size, x, y, **kw).set_x(P(x, 0)[0])


class Panels:
    """Everything on screen. `fixed` just sits there; `moving` is set by show(t, appear)."""

    def __init__(self, seconds_per_hour):
        self.runs, self.log = load()
        self.t0, self.t1 = min(r.start for r in self.runs.values()), max(r.end for r in self.runs.values())
        self.hour = seconds_per_hour                     # screen seconds per hour of the run
        self.fixed, self.moving = VGroup(), Group()
        self._header()
        self._charts()
        self._cards()
        self._log()

    def X(self, t):
        return X0 + (X1 - X0) * (t - self.t0) / (self.t1 - self.t0)

    def since(self, t, when, seconds):
        """0 -> 1 over `seconds` of screen time after `when`."""
        return ramp((t - when) / HOUR * self.hour / seconds)

    # ------------------------------------------------------------------ build
    def _header(self):
        self.fixed.add(px_text("MIMO-V2.6 REINFORCEMENT LEARNING", 42, 90, 105, weight="BOLD", color=CHILL_BROWN),
                       px_text("Two runs, streamed live by Xiaomi", 22, 91, 146, color=CHILL_BROWN),
                       px_text("Data: mimo.xiaomi.com/rl. Prompt counts within a step are interpolated. Short marks on the time axis are relaunches.", 15, 90, 1030,
                               weight="NORMAL", color=CHILL_BROWN))
        right = CARD_X + CARD_W
        self.clock = Ticker(right, 105, 42, anchor="right")
        self.elapsed = Ticker(right, 146, 22, color=CHILL_BROWN, weight="MEDIUM", anchor="right")
        self.moving.add(self.clock, self.elapsed)

    def _charts(self):
        days = [datetime(2026, 9, d, tzinfo=timezone.utc).timestamp() for d in range(16, 21)]
        self.lines, self.ghosts, self.dots, self.values = {}, {}, {}, {}
        self.relaunch_marks = []
        for name, c in CHARTS.items():
            self.fixed.add(px_text(c["title"], 20, X0, c["y1"] - 32, weight="BOLD", color=CHILL_BROWN))
            for v in c["ticks"]:
                y = self.Y(name, v)
                self.fixed.add(Line(P(X0, y), P(X1, y)).set_stroke(CHILL_BROWN, STROKE_PER_PX, 0.22))
                self.fixed.add(right_text(f"{v}%" if name == "pass" else str(v), 16, X0 - 14, y + 6, color=CHILL_BROWN))
            self.fixed.add(Line(P(X0, c["y0"]), P(X1, c["y0"])).set_stroke(CHILL_BROWN, 1.75 * STROKE_PER_PX, 0.9))
            for d in days:
                x = self.X(d)
                self.fixed.add(Line(P(x, c["y0"]), P(x, c["y0"] + 8)).set_stroke(CHILL_BROWN, 1.75 * STROKE_PER_PX, 0.9))
                label = datetime.fromtimestamp(d, timezone.utc).strftime("Sep %-d")
                self.fixed.add(mid_text(label, 16, x, c["y0"] + 30, color=CHILL_BROWN))
            for k, (key, run) in enumerate(self.runs.items()):
                color = RUNS[key][1]
                line = VMobject().set_stroke(color, LINE_PX * STROKE_PER_PX, 1).set_fill(opacity=0)
                ghost = VMobject().set_stroke(color, LINE_PX * STROKE_PER_PX, GHOST).set_fill(opacity=0)
                dots = VGroup(*[Circle(radius=DOT_R * PX).set_fill(color, 0).set_stroke(width=0)
                                .move_to(P(self.X(t), self.Y(name, v))) for t, v, _ in run.marks[name]])
                x = X1 - 265 + 145 * k                                   # current values double as the legend
                label = px_text(key.capitalize(), 20, x, c["y1"] - 32, weight="SEMIBOLD", color=color)
                value = Ticker(x + (40 if key == "pro" else 55), c["y1"] - 32, 20, color=color)
                self.fixed.add(label)
                self.moving.add(ghost, line, dots, value)
                self.lines[name, key], self.ghosts[name, key] = line, ghost
                self.dots[name, key], self.values[name, key] = dots, value
                for r in run.relaunches:
                    m = Line(P(self.X(r), c["y0"] - 2), P(self.X(r), c["y0"] - 15)).set_stroke(color, 2.5 * STROKE_PER_PX, 0)
                    self.relaunch_marks.append((r, m))
                    self.moving.add(m)
        self.cursors = VGroup(*[Line(P(X0, c["y0"]), P(X0, c["y1"] - 12)).set_stroke(FRESH_TAN, STROKE_PER_PX, 0)
                                for c in CHARTS.values()])
        self.moving.add(self.cursors)

    def Y(self, name, v):
        c = CHARTS[name]
        return c["y0"] + (c["y1"] - c["y0"]) * (v - c["lo"]) / (c["hi"] - c["lo"])

    def _cards(self):
        self.cards = {}
        for key, (label, color) in RUNS.items():
            y = CARD_Y[key]
            self.fixed.add(px_text(label, 28, CARD_X, y, weight="BOLD", color=color))
            columns = dict(step=0, cost=150, tokens=350, prompts=500)
            for s, dx in columns.items():
                title = "PROMPTS THIS STEP" if s == "prompts" else s.upper()
                self.fixed.add(px_text(title, 13, CARD_X + dx, y + 32, weight="SEMIBOLD", color=CHILL_BROWN))
            card = {s: Ticker(CARD_X + dx, y + 63, 27) for s, dx in columns.items()}
            card["states"] = {s: right_text(text, 18, CARD_X + CARD_W, y, weight="SEMIBOLD", color=c)
                              .set_fill(opacity=0) for s, text, c in (
                ("waiting", "Not started", CHILL_BROWN), ("collecting", "Collecting rollouts", FRESH_TAN),
                ("training", "Training", YELLOW_HL), ("down", "Down", DOWN_RED), ("stopped", "Stopped", CHILL_BROWN))}
            points = [P(CARD_X + (i // ROWS + 0.5) * PITCH, y + 82 + (i % ROWS + 0.5) * PITCH) for i in range(BATCH)]
            card["cloud"] = DotCloud(points, radius=PROMPT_R * PX, anti_alias_width=1.0)
            card["allot"] = {}
            self.cards[key] = card
            self.moving.add(*[card[s] for s in columns], *card["states"].values(), card["cloud"])
        x, y = CARD_X, 727
        for c, color in CATEGORIES.items():
            dot = Circle(radius=5 * PX).set_fill(color, 1).set_stroke(width=0).move_to(P(x + 5, y - 6))
            name = px_text(c.capitalize(), 16, x + 17, y, color=CHILL_BROWN)
            self.fixed.add(dot, name)
            x += 17 + name.get_width() / PX + 28
        self.fixed.add(right_text("1 dot = 1 prompt, 16 attempts each", 16, CARD_X + CARD_W, y, color=CHILL_BROWN))

    def _log(self):
        self.fixed.add(px_text("EVENT LOG", 20, CARD_X, LOG_Y - 34, weight="BOLD", color=CHILL_BROWN))
        self.entries = []
        for t, key, text in self.log:
            when = datetime.fromtimestamp(t, timezone.utc).strftime("Sep %-d  %H:%M")
            row = VGroup(*px_text(when, LOG_SIZE, CARD_X, LOG_Y, color=CHILL_BROWN))
            if key:
                row.add(*px_text(key.capitalize(), LOG_SIZE, CARD_X + 140, LOG_Y, weight="SEMIBOLD", color=RUNS[key][1]))
            quiet = text == "Relaunched"
            row.add(*px_text(text, LOG_SIZE, CARD_X + 205, LOG_Y, color=CHILL_BROWN if quiet else FRESH_TAN))
            row.set_fill(opacity=0)
            self.entries.append((t, row, row.get_center().copy()))
            self.moving.add(row)

    # ------------------------------------------------------------------ show
    def show(self, t, appear=1.0):
        """Set everything to time t. appear: 0 -> 1 while the panels fade in."""
        clock = min(t, self.t1)                          # t may run on a little so the last pieces finish coming in
        when = datetime.fromtimestamp(clock, timezone.utc)
        self.clock.show(when.strftime("Sep %-d  %H:%M UTC"), appear)
        days, hours = divmod(int((clock - self.t0) / HOUR), 24)
        self.elapsed.show(f"{days} day{'s' * (days != 1)} {hours} hour{'s' * (hours != 1)} in", appear)
        for (name, key) in self.lines:
            self._show_line(name, key, t, appear)
        for r, m in self.relaunch_marks:
            m.set_stroke(opacity=0.9 * self.since(t, r, 0.3))
        for c, line in zip(CHARTS.values(), self.cursors):
            line.set_x(P(self.X(clock), 0)[0]).set_stroke(opacity=0.35 * appear)
        for key in RUNS:
            self._show_card(key, t, appear)
        # log: newest on top, older ones slide down and the last one fades out
        slot = 0.0
        for e, row, home in reversed(self.entries):
            f = self.since(t, e, 0.3)
            if f <= 0:
                row.set_fill(opacity=0)
                continue
            row.move_to(home + slot * LOG_LEAD * PX * DOWN)
            row.set_fill(opacity=f * float(np.clip(LOG_LINES - slot, 0, 1)))
            slot += f

    def _show_line(self, name, key, t, appear):
        marks = self.runs[key].marks[name]
        point = lambda m: P(self.X(m[0]), self.Y(name, m[1]))             # noqa: E731
        path, dead, latest = [], [], None
        for dot, m in zip(self.dots[name, key], marks):
            f = self.since(t, m[0], 0.3)
            if f <= 0:
                dot.set_fill(opacity=0)
                continue
            if t >= m[2]:                                                 # rolled back
                if not dead and path:
                    dead.append(path[-1])
                dead.append(point(m))
                dot.set_fill(opacity=GHOST)
                continue
            dot.set_fill(opacity=f)
            path.append(point(m) if not path else path[-1] + f * (point(m) - path[-1]))
            latest = m[1]
        self.lines[name, key].set_points_as_corners(path if len(path) > 1 else [P(0, 0)] * 2)
        self.lines[name, key].set_stroke(opacity=1 if len(path) > 1 else 0)
        self.ghosts[name, key].set_points_as_corners(dead if len(dead) > 1 else [P(0, 0)] * 2)
        self.ghosts[name, key].set_stroke(opacity=GHOST if len(dead) > 1 else 0)
        self.values[name, key].show("" if latest is None else CHARTS[name]["fmt"].format(latest), appear)

    def _show_card(self, key, t, appear):
        run, card = self.runs[key], self.cards[key]
        attempt, state = run.now(t)
        kept = run.kept(t)
        card["step"].show(f"{kept[-1]['step'] if kept else 0} / 30", appear)
        card["cost"].show(f"${run.cost(t):,.0f}", appear)
        card["tokens"].show(f"{sum(c['tokens'] for c in kept) / 1e9:.1f}B", appear)
        for s, mob in card["states"].items():
            mob.set_fill(opacity=appear if s == state else 0)

        rgba = np.zeros((BATCH, 4))
        rgba[:, :3] = color_to_rgb(CHILL_BROWN)
        rgba[:, 3] = EMPTY
        count = 0
        if attempt is not None and state != "down":
            count = attempt.count(t)
            have = attempt.per_dataset(t)
            if id(attempt) not in card["allot"]:
                card["allot"][id(attempt)] = allot(attempt.target)
            i = 0
            for d, n in card["allot"][id(attempt)].items():
                full = n if state == "training" else n * min(1.0, have[d] / max(1, attempt.target[d]))
                rgba[i:i + n, :3] = color_to_rgb(CATEGORIES[d.split("/")[0]])
                rgba[i:i + n, 3] = EMPTY + (1 - EMPTY) * np.clip(full - np.arange(n), 0, 1)
                i += n
        rgba[:, 3] *= appear
        card["cloud"].set_rgba_array(rgba)
        card["prompts"].show(f"{count:,.0f}", appear)


# ----------------------------------------------------------------------------- scenes
class MimoReplay(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    PANELS_IN = 1.5
    HOLD_START = 1.0
    REPLAY = 60.0             # both runs, start to finish
    END_HOLD = 5.0

    def construct(self):
        raw = json.loads(DATA.read_text())["runs"].values()
        hours = (max(r["end"] for r in raw) - min(r["start"] for r in raw)) / HOUR
        panels = Panels(self.REPLAY / hours)
        now, appear = ValueTracker(0), ValueTracker(0)              # hours since the first run started; 0 -> 1
        moving = panels.moving
        # one updater on a driver mobject sets all the moving parts
        driver = Mobject()
        driver.add_updater(lambda _: panels.show(panels.t0 + now.get_value() * HOUR, appear.get_value()))
        self.add(driver, moving)
        self.play(FadeIn(panels.fixed), appear.animate.set_value(1), run_time=self.PANELS_IN)
        self.wait(self.HOLD_START)
        # run on for a moment so the last log line etc. finish coming in
        self.play(now.animate.set_value(hours), run_time=self.REPLAY, rate_func=linear)
        self.play(now.animate.set_value(hours + 0.5 / panels.hour), run_time=0.5, rate_func=linear)
        driver.clear_updaters()
        self.wait(self.END_HOLD)


class MimoReplayStill(Scene):
    """One frame, STILL_AT hours into the replay (or MIMO_STILL=62.5 in the environment)."""
    default_camera_config = dict(background_color=BACKGROUND)
    STILL_AT = float(os.environ.get("MIMO_STILL", 62.5))

    def construct(self):
        panels = Panels(60 / 127.5)
        panels.show(panels.t0 + self.STILL_AT * HOUR)
        self.add(panels.fixed, panels.moving)
        self.wait(0.1)
