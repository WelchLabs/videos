"""
P17-22 - Xiaomi MiMo-V2-Pro  (ManimGL)

    manimgl _2026/ai_progress/p17_22.py P17

P17: our version of the Artificial Analysis Intelligence Index chart from Xiaomi's MiMo-V2-Pro announcement
(mimo.xiaomi.com/mimo-v2-pro, March 18th 2026). Storyboard: p17_22-01 in the graphics folder.

  beat 1  title + date, then the axis, and all the bars grow up from it: everything CHILL_BROWN except MiMo-V2-Pro,
          which is MiMo orange
  beat 2  pause, then Claude Opus 4.6 and Claude Sonnet 4.6 turn red
  beat 3  the quote writes on underneath

P19 (class P19): two parts. Storyboards p17_22-03 and -04.
  part 1  a timeline 2018 -> 2025 with year marks draws on, then GPT-1 .. GPT-4 land on their release dates with
          their parameter counts; pause; OpenAI o1 comes in (yellow). Then everything clears.
  part 2  supervised learning vs reinforcement learning, the whole panel coming in at once

P21 (class P21): picks the timeline back up. Storyboards p17_22-05 and -06.
  beat 1  DeepSeek-R1 lands on the timeline (blue), with the DeepSeek logo above its name
  beat 2  the timeline drops down, the logo and name shrink up into a blue box, and the example training problem
          writes on in the box
  beat 3  pause, then the answer writes on

The scores are read off the chart in the announcement (values printed in the bars). Positions are storyboard pixels
(1920x1080). Timings are class attributes on P17.
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, squash, ...)

# ----------------------------------------------------------------------------- look
BACKGROUND = "#1d1d1d"
MIMO_ORANGE = "#ff6900"         # the MiMo bars in the original chart
CLAUDE_RED = "#d73b2f"          # same red as Anthropic in the P11-12 light plot
BAR_COLOR = CHILL_BROWN
NUMBER_COLOR = FRESH_TAN      # the score printed in each bar

TITLE = ("XIAOMI MIMO-V2-PRO", 42, 94.31)       # centered: string, size, baseline
DATE = ("March 18th, 2026", 24, 131.44)
CHART_NAME = "ARTIFICIAL ANALYSIS INTELLIGENCE INDEX"

# model (label lines as in the original chart), score
MODELS = [
    (("Gemini 3.1", "Pro Preview"), 57), (("GPT-5.4", "(xhigh)"), 57), (("GPT-5.3", "Codex", "(xhigh)"), 54),
    (("Claude Opus", "4.6 (max)"), 53), (("Claude", "Sonnet 4.6", "(max)"), 52), (("GPT-5.2", "(xhigh)"), 51),
    (("GLM-5",), 50), (("MiMo-V2-Pro",), 49), (("Grok 4.20", "Beta 0309"), 48), (("Kimi K2.5",), 47),
    (("Gemini 3", "Flash"), 46), (("Qwen3.5 397B", "A17B"), 45), (("MiniMax-M2.5",), 42),
    (("DeepSeek", "V3.2"), 42), (("MiMo-V2-Flash", "(Feb 2026)"), 41), (("Grok 4.1", "Fast"), 39),
    (("Claude 4.5", "Haiku"), 37), (("NVIDIA", "Nemotron 3", "Super"), 36),
    (("Nova 2.0 Pro", "Preview", "(medium)"), 36), (("Gemini 3.1", "Flash-Lite", "Preview"), 34),
    (("gpt-oss-120B", "(high)"), 33), (("K-EXAONE",), 32), (("gpt-oss-20B", "(high)"), 24),
    (("NVIDIA", "Nemotron 3", "Nano"), 24), (("K2 Think V2",), 24), (("Mi:dm K 2.5", "Pro"), 23),
    (("Mistral Large 3",), 23), (("Llama 4 Maverick",), 18),
]
MIMO = "MiMo-V2-Pro"
CLAUDES = ("Claude Opus", "Claude")             # first label line of the two bars that turn red

# chart geometry (pixels)
FIRST_X, PITCH = 164.5, 59.85                   # center of the first bar, bar to bar (as in the storyboard)
BAR_W, BAR_R = 38, 4
BASE_Y, PX_PER_POINT = 640, 5.4                 # y of the axis; bar height per index point
GRID = (10, 20, 30, 40, 50, 60)
NUMBER_SIZE, LABEL_SIZE, LABEL_LEAD, LABEL_ANGLE = 18, 16.5, 17, 66 * DEGREES
LABEL_DROP = 16                                 # axis -> the top end of a label

# quote: lines as in the storyboard, each centered. Text between [ ] is bright.
QUOTE = [
    "“MiMo-V2-Pro performs strongly across major agent benchmarks. Its coding ability",
    "surpasses Claude 4.6 Sonnet, [with general agent performance (ClawEval) approaching",
    "Opus 4.6]. Tool-call stability and accuracy are significantly improved.”",
]
QUOTE_SIZE, QUOTE_LEAD, QUOTE_Y = 32, 38.4, 901.91
QUOTE_FONT, QUOTE_CAP = "STIX Two Text", 0.656


# ----------------------------------------------------------------------------- pieces
def centered(string, size, y, x=960, **kw):
    t = px_text(string, size, 0, y, **kw)
    return t.set_x(P(x, 0)[0])


def serif_line(string, size, y, x=960):
    """One centered line of the quote in STIX medium italic (baseline at y). [ ] in the string mark the bright part;
    a line can open or close a bright stretch that runs over from / into its neighbours (see quote())."""
    full = Text("H" + string.replace("[", "").replace("]", ""), font=QUOTE_FONT, slant=ITALIC, weight="MEDIUM",
                font_size=48)
    full.scale(QUOTE_CAP * size * PX / full[0].get_height())
    t = VGroup(*full[1:])
    t.shift(np.array([P(x, 0)[0] - t.get_center()[0], P(0, y)[1] - full[0].get_bottom()[1], 0.0]))
    return t.set_stroke(width=0)


def quote():
    """-> VGroup of lines (each a VGroup of glyphs), colored: CHILL_BROWN, with the [ ] stretch in FRESH_TAN."""
    lines, bright = VGroup(), False
    for k, string in enumerate(QUOTE):
        line = serif_line(string, QUOTE_SIZE, QUOTE_Y + k * QUOTE_LEAD)
        marks = [c for c in squash(string)]
        plain = [c for c in marks if c not in "[]"]
        if len(line) != len(plain):                      # a ligature merged two letters: can't color by letter
            raise ValueError(f"glyph count mismatch in quote line: {string!r}")
        i = 0
        for c in marks:
            if c == "[":
                bright = True
            elif c == "]":
                bright = False
            else:
                line[i].set_fill(FRESH_TAN if bright else CHILL_BROWN, 1)
                i += 1
        lines.add(line)
    return lines


def bar_label(lines, x, color=CHILL_BROWN):
    """A model's name, tilted, ending just under the axis at x (like the original chart)."""
    block = VGroup()
    for k, s in enumerate(lines):
        t = px_text(s, LABEL_SIZE, 0, k * LABEL_LEAD, color=color)
        block.add(t.shift((P(0, 0)[0] - t.get_right()[0]) * RIGHT))          # right-align the lines
    top, bottom = -CAP * LABEL_SIZE, (len(lines) - 1) * LABEL_LEAD
    anchor = P(0, (top + bottom) / 2)                                        # right end, middle of the block
    block.rotate(LABEL_ANGLE, about_point=anchor)
    return block.shift(P(x + 4, BASE_Y + LABEL_DROP) - anchor)


def build_chart():
    """-> dict: axis, grid, name, and per-model lists bars / numbers / labels (same order as MODELS)."""
    left, right = FIRST_X - PITCH / 2 - 12, FIRST_X + (len(MODELS) - 1) * PITCH + PITCH / 2 + 12
    grid = VGroup(*[Line(P(left, BASE_Y - v * PX_PER_POINT), P(right, BASE_Y - v * PX_PER_POINT))
                    .set_stroke(CHILL_BROWN, 1.0 * STROKE_PER_PX, 0.18) for v in GRID])
    axis = Line(P(left, BASE_Y), P(right, BASE_Y)).set_stroke(CHILL_BROWN, 1.75 * STROKE_PER_PX, 0.9)
    name = px_text(CHART_NAME, 18, left, BASE_Y - 60 * PX_PER_POINT - 22, weight="BOLD", color=CHILL_BROWN)
    bars, numbers, labels = VGroup(), VGroup(), VGroup()
    for i, (lines, score) in enumerate(MODELS):
        x, h = FIRST_X + i * PITCH, score * PX_PER_POINT
        color = MIMO_ORANGE if lines[0] == MIMO else BAR_COLOR
        bar = RoundedRectangle(width=BAR_W * PX, height=h * PX, corner_radius=BAR_R * PX)
        bar.set_fill(color, 1).set_stroke(width=0).move_to(P(x, BASE_Y - h / 2))
        bars.add(bar)
        numbers.add(centered(str(score), NUMBER_SIZE, BASE_Y - h / 2 + 0.36 * NUMBER_SIZE, x=x, weight="SEMIBOLD",
                             color=NUMBER_COLOR))
        labels.add(bar_label(lines, x, FRESH_TAN if lines[0] == MIMO else CHILL_BROWN))
    return dict(grid=grid, axis=axis, name=name, bars=bars, numbers=numbers, labels=labels)


# ----------------------------------------------------------------------------- scene
class P17(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    TITLE_IN = 1.0
    AXIS_IN = 3.0
    BARS_IN = 2.4             # all the bars, left to right
    BAR_RISE = 0.9            # how long one bar takes
    HOLD_BARS = 3.0
    TO_RED = 0.8
    HOLD_RED = 2.5
    QUOTE_IN = 3.5
    END_HOLD = 20.0

    def construct(self):
        chart = build_chart()
        bars, numbers, labels = chart["bars"], chart["numbers"], chart["labels"]
        title = centered(TITLE[0], TITLE[1], TITLE[2], weight="BOLD", color=CHILL_BROWN)
        when = centered(DATE[0], DATE[1], DATE[2], weight="NORMAL", color=CHILL_BROWN)

        # ---------------------------------------------------------------- title, axis
        self.wait()
        self.play(FadeIn(title, shift=10 * PX * UP), FadeIn(when, shift=10 * PX * UP), run_time=self.TITLE_IN)
        self.play(ShowCreation(chart["axis"]), FadeIn(chart["grid"]), FadeIn(chart["name"]),
                  LaggedStart(*[FadeIn(lab) for lab in labels], lag_ratio=0.03), run_time=self.AXIS_IN)

        # ---------------------------------------------------------------- bars grow up from the axis
        # each bar starts flattened onto the axis and is restored; its number rides up with it and fades in
        total = self.BARS_IN + self.BAR_RISE
        grow = []
        for i, (bar, num) in enumerate(zip(bars, numbers)):
            t0 = self.BARS_IN * i / (len(bars) - 1)
            bar.save_state()
            bar.stretch(1e-3, 1, about_edge=DOWN)
            num.save_state()
            num.move_to(bar).set_fill(opacity=0)
            grow += [at(Restore(bar), t0, t0 + self.BAR_RISE, total, rate_func=ease_out),
                     at(Restore(num), t0, t0 + self.BAR_RISE, total, rate_func=ease_out)]
        self.wait()
        self.play(*grow, run_time=total)
        self.wait(self.HOLD_BARS)

        # ---------------------------------------------------------------- Opus + Sonnet turn red
        red = [i for i, (lines, _) in enumerate(MODELS) if lines[0] in CLAUDES]
        self.play(*[bars[i].animate.set_fill(CLAUDE_RED) for i in red],
                  *[labels[i].animate.set_fill(FRESH_TAN) for i in red], run_time=self.TO_RED)
        self.wait(self.HOLD_RED)

        # ---------------------------------------------------------------- quote
        lines = quote()
        self.play(LaggedStart(*[Write(line, stroke_width=1.0, lag_ratio=0.08) for line in lines], lag_ratio=0.9),
                  run_time=self.QUOTE_IN)
        self.wait(self.END_HOLD)


# ============================================================================= P19
WHITE_INK = "#ffffff"
YELLOW_HL = "#fcc947"
GREEN_OK = "#419c52"
RED_NO = "#d73b2f"


def serif_at(string, size, x, y, color=FRESH_TAN):
    """STIX medium italic with its left edge at x and its baseline at y (pixels)."""
    full = Text("H" + string, font=QUOTE_FONT, slant=ITALIC, weight="MEDIUM", font_size=48)
    full.scale(QUOTE_CAP * size * PX / full[0].get_height())
    t = VGroup(*full[1:])
    t.shift(np.array([P(x, 0)[0] - t.get_left()[0], P(0, y)[1] - full[0].get_bottom()[1], 0.0]))
    return t.set_fill(color, 1).set_stroke(width=0)


def stroke(mob, color, px, opacity=1.0):
    return mob.set_fill(opacity=0).set_stroke(color, px * STROKE_PER_PX, opacity)


def arrow_head(tip, direction, length, half_width, notch, color):
    """Notched arrowhead as in the storyboards. tip in pixels; direction a pixel-space unit vector (y down);
    notch = distance from the tip to the notch at the back."""
    tip, u = np.array(tip, float), np.array(direction, float)
    n = np.array([-u[1], u[0]])
    pts = [tip, tip - length * u + half_width * n, tip - notch * u, tip - length * u - half_width * n]
    return Polygon(*[P(*q) for q in pts]).set_fill(color, 1).set_stroke(width=0)


def elbow(points, radius):
    """Open path through pixel points with rounded corners."""
    pts = [np.array(q, float) for q in points]
    path = VMobject()
    path.start_new_path(P(*pts[0]))
    for a, corner, b in zip(pts, pts[1:], pts[2:]):
        u_in = (corner - a) / np.linalg.norm(corner - a)
        u_out = (b - corner) / np.linalg.norm(b - corner)
        path.add_line_to(P(*(corner - radius * u_in)))
        path.add_quadratic_bezier_curve_to(P(*corner), P(*(corner + radius * u_out)))
    path.add_line_to(P(*pts[-1]))
    return path


# ----------------------------------------------------------------------------- part 1: timeline
LINE_Y, LINE_X0, LINE_X1 = 549.66, 154.24, 1742.57
YEARS = range(2018, 2026)
YEAR_X0, YEAR_PITCH = 215.0, 210.0              # x of Jan 1 2018, pixels per year
NAME_SIZE_19, SUB_SIZE_19 = 40, 26
NAME_WEIGHT_19 = "SEMIBOLD"                     # MEDIUM / SEMIBOLD / ULTRABOLD are the installed Open Sans weights
AXIS_PX, STEM_PX = 2.75, 2.25                   # stroke of the line + ticks, and of the stems
TICK_DOWN, YEAR_SIZE = 10, 22                   # ticks hang below the line; size of the year numbers
ABOVE = (469.3, 503.94)                         # baselines of name, second line when the label is above the line
BELOW = (635.27, 669.91)                        # ... and below
FOOTNOTE = ("*GPT-4 parameter count reports have not been confirmed by OpenAI", 17, 1890, 1042.55)   # right edge, baseline

# name, release date, second line, side, name color
TIMELINE_MODELS = [
    ("GPT-1", date(2018, 6, 11), "117M Parameters", "below", WHITE_INK),
    ("GPT-2", date(2019, 2, 14), "1.5B Parameters", "above", WHITE_INK),
    ("GPT-3", date(2020, 5, 28), "175B Parameters", "below", WHITE_INK),
    ("GPT-4", date(2023, 3, 14), "1T+ Parameters*", "above", WHITE_INK),
    ("OpenAI o1", date(2024, 9, 12), "Reasoning Model", "below", YELLOW_HL),
]


def date_x(d):
    year_start, next_year = date(d.year, 1, 1), date(d.year + 1, 1, 1)
    return YEAR_X0 + YEAR_PITCH * (d.year - YEARS[0] + (d - year_start).days / (next_year - year_start).days)


def build_timeline():
    """-> dict: line, tip, ticks, years (labels), models: list of dict(dot, stem, name, sub), footnote."""
    line = stroke(Line(P(LINE_X0, LINE_Y), P(LINE_X1, LINE_Y)), CHILL_BROWN, AXIS_PX)
    tip = arrow_head((1756, LINE_Y), (1, 0), 18, 7.4, 13.7, CHILL_BROWN)
    ticks, years = VGroup(), VGroup()
    for k, year in enumerate(YEARS):
        x = YEAR_X0 + k * YEAR_PITCH
        ticks.add(stroke(Line(P(x, LINE_Y), P(x, LINE_Y + TICK_DOWN)), CHILL_BROWN, AXIS_PX))     # down only
        years.add(centered(str(year), YEAR_SIZE, LINE_Y + TICK_DOWN + 9 + CAP * YEAR_SIZE, x=x, weight="MEDIUM",
                           color=CHILL_BROWN))
    models = []
    for name, when, sub, side, color in TIMELINE_MODELS:
        x = date_x(when)
        name_y, sub_y = ABOVE if side == "above" else BELOW
        dot = Circle(radius=8 * PX).set_fill(color, 1).set_stroke(width=0).move_to(P(x, LINE_Y))
        if side == "above":
            stem = Line(P(x, LINE_Y - 8), P(x, sub_y + 14))
        else:
            stem = Line(P(x, LINE_Y + 8), P(x, name_y - CAP * NAME_SIZE_19 - 10))
        models.append(dict(                          # name and second line share a left edge, at the stem
            dot=dot, stem=stroke(stem, CHILL_BROWN, STEM_PX, 0.8),
            name=px_text(name, NAME_SIZE_19, x - 2, name_y, weight=NAME_WEIGHT_19, color=color),
            sub=px_text(sub, SUB_SIZE_19, x - 1, sub_y, weight="NORMAL", color=CHILL_BROWN)))
    note = px_text(FOOTNOTE[0], FOOTNOTE[1], 0, FOOTNOTE[3], weight="NORMAL", color=CHILL_BROWN)
    note.shift((P(FOOTNOTE[2], 0)[0] - note.get_right()[0]) * RIGHT)        # right edge at FOOTNOTE[2]
    return dict(line=line, tip=tip, ticks=ticks, years=years, models=models, footnote=note)


def model_in(m):
    """A model lands on the timeline: dot pops, stem draws out to the label, label fades in. -> list of animations
    (time them individually with at(); a nested group doesn't pass its timing down)."""
    side = np.sign(m["name"].get_center()[1] - m["dot"].get_center()[1])
    return [GrowFromCenter(m["dot"]), ShowCreation(m["stem"]),
            FadeIn(m["name"], shift=10 * PX * side * UP), FadeIn(m["sub"], shift=10 * PX * side * UP)]


# ----------------------------------------------------------------------------- part 2: supervised vs RL
def llm_box(x, y):
    """The LLM box with its top-left corner at (x, y). -> (rect, label)"""
    rect = RoundedRectangle(width=164.5 * PX, height=135.34 * PX, corner_radius=17.27 * PX)
    stroke(rect, CHILL_BROWN, 4).move_to(P(x + 82.25, y + 67.67))
    return rect, px_text("LLM", 50, x + 30.43, y + 86.01, weight="BOLD", color=CHILL_BROWN)


def build_learning_panel():
    """-> (strokes, fills): everything in p17_22-04, split into things to draw (lines, boxes, brackets) and things
    to fade (text, arrowheads)."""
    draw, fade = VGroup(), VGroup()
    draw.add(stroke(Line(P(960, 130.75), P(960, 974.1)), CHILL_BROWN, 1.5))
    fade.add(px_text("SUPERVISED LEARNING", 38, 263.35, 130.75, weight="BOLD", color=FRESH_TAN),
             px_text("REINFORCEMENT LEARNING", 38, 1168.6, 130.75, weight="BOLD", color=YELLOW_HL))

    # --- supervised: fixed text -> LLM -> predicts the next token
    fade.add(px_text("FIXED TRAINING TEXT", 28, 351.6, 416.54, weight="BOLD", color=CHILL_BROWN))
    draw.add(stroke(elbow([(673.09, 408.38), (756.4, 408.38), (756.4, 430.01)], 7.62), CHILL_BROWN, 2),
             stroke(elbow([(237.96, 428.05), (237.96, 406.42), (335.57, 406.42)], 7.62), CHILL_BROWN, 2))
    sentence = serif_at("The capital of France is Paris", 42, 234.77, 485.38)
    sentence[-5:].set_fill(GREEN_OK)
    fade.add(sentence)
    draw.add(stroke(Line(P(448.14, 508.39), P(448.14, 544.79)), FRESH_TAN, 3))
    fade.add(arrow_head((448.14, 558.55), (0, 1), 19.4, 7.93, 14.79, FRESH_TAN))
    rect, label = llm_box(368.71, 582.04)
    draw.add(rect, stroke(elbow([(546.22, 646.71), (714.74, 646.71), (714.74, 516.94)], 15), GREEN_OK, 2))
    fade.add(label, arrow_head((714.74, 507.77), (0, -1), 12.93, 5.29, 9.86, GREEN_OK),
             px_text("NEXT TOKEN", 23, 559.55, 678.11, weight="BOLD", color=GREEN_OK),
             px_text("PREDICTION", 23, 562.03, 705.71, weight="BOLD", color=GREEN_OK))

    # --- reinforcement: the LLM generates, outputs get graded
    fade.add(px_text("GENERATED OUTPUTS", 28, 1383.57, 346.03, weight="BOLD", color=CHILL_BROWN))
    draw.add(stroke(elbow([(1706.43, 337.88), (1789.74, 337.88), (1789.74, 359.51)], 7.62), CHILL_BROWN, 2),
             stroke(elbow([(1271.3, 357.54), (1271.3, 335.91), (1368.91, 335.91)], 7.62), CHILL_BROWN, 2))
    for box_y, arrow_y, text_y, answer in ((398.13, 465.8, 477.72, "Berlin"), (617.25, 684.92, 694.9, "Paris")):
        rect, label = llm_box(1049.03, box_y)
        draw.add(rect, stroke(Line(P(1234.58, arrow_y), P(1266.4, arrow_y)), CHILL_BROWN, 4))
        fade.add(label, arrow_head((1284.75, arrow_y), (1, 0), 25.87, 10.57, 19.73, CHILL_BROWN),
                 serif_at(f"The capital of France is {answer}", 36, 1305.8, text_y))
    cross = VGroup(Line(P(1793.81, 457.07), P(1817.02, 480.28)), Line(P(1793.81, 480.28), P(1817.02, 457.07)))
    check = VMobject().set_points_as_corners([P(1786.29, 682.88), P(1801.32, 697.91), P(1831.66, 667.56)])
    draw.add(stroke(cross, RED_NO, 5), stroke(check, GREEN_OK, 5))
    return draw, fade


class P19(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    LINE_IN = 1.4             # the line draws, year marks follow it
    MODEL_GAP = 0.7           # between GPT-1, 2, 3, 4 arriving
    MODEL_IN = 0.9
    HOLD_GPTS = 3.0           # the pause before o1
    O1_IN = 1.0
    HOLD_TIMELINE = 3.0
    CLEAR = 0.8
    PANEL_IN = 1.6            # part 2, everything at once
    END_HOLD = 5.0

    def construct(self):
        # ---------------------------------------------------------------- part 1: timeline + GPT-1 .. GPT-4
        t = build_timeline()
        gpts, o1 = t["models"][:-1], t["models"][-1]
        marks = [VGroup(tick, year) for tick, year in zip(t["ticks"], t["years"])]
        self.play(ShowCreation(t["line"]), FadeIn(t["tip"], rate_func=squish_rate_func(smooth, 0.8, 1)),
                  LaggedStart(*[FadeIn(m, shift=6 * PX * UP) for m in marks], lag_ratio=0.5),
                  run_time=self.LINE_IN)
        total = self.MODEL_GAP * (len(gpts) - 1) + self.MODEL_IN
        self.play(*[at(anim, k * self.MODEL_GAP, k * self.MODEL_GAP + self.MODEL_IN, total)
                    for k, m in enumerate(gpts) for anim in model_in(m)],
                  at(FadeIn(t["footnote"]), total - self.MODEL_IN, total, total), run_time=total)
        self.wait(self.HOLD_GPTS)

        # ---------------------------------------------------------------- o1
        self.play(*model_in(o1), run_time=self.O1_IN)
        self.wait(self.HOLD_TIMELINE)

        # ---------------------------------------------------------------- clear, part 2: everything at once
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=self.CLEAR)
        draw, fade = build_learning_panel()
        self.play(*[ShowCreation(m) for m in draw], *[FadeIn(m) for m in fade], run_time=self.PANEL_IN)
        self.wait(self.END_HOLD)


# ============================================================================= P21
DEEPSEEK_BLUE = "#4d6bfe"
DEEPSEEK = ("DeepSeek-R1", date(2025, 1, 20))
# On the storyboards GPT-4 sits further left than its real date. At its real date it is right under where DeepSeek's
# label and the box go, so both are raised to clear it: the label by 75 px, the box by BOX_UP.
DS_NAME_Y = 416.0                               # baseline of the name while it sits on the timeline
DS_LOGO_1 = (314.0, 91.38)                      # logo above the name: center y, height (-05)
BOX_UP = 55
DROP = 66.06                                    # how far the timeline moves down for -06

# the box (-06)
BOX = (1296.13, 201.59 - BOX_UP, 490.81, 338.98, 20.91)  # x, y, w, h, corner radius
BOX_OPACITY = 0.2
DS_LOGO_2 = (1432.24, 266.77 - BOX_UP, 63.82)   # center x, center y, height
DS_NAME_2 = (27.94, 1340.15, 338.02 - BOX_UP)   # size, x, baseline
PROBLEM = ["Use 3, 3, 5, 5 and the four basic", "math operations to make 24."]
PROBLEM_SIZE, PROBLEM_X, PROBLEM_Y, PROBLEM_LEAD = 28, 1339.24, 388.11 - BOX_UP, 33.6
ANSWER_TEX = R"(5 \times 5) - (3/3) = 25 - 1 = 24"
ANSWER_X, ANSWER_Y = 1342.97, 473.7 - BOX_UP    # left edge, vertical center
TEX_CAP = 0.683                                 # Computer Modern cap height / em


def tex_scale(size):
    """Scale that makes TeX output `size` storyboard pixels (so text and math match Illustrator's point size)."""
    return TEX_CAP * size * PX / TexText("H").get_height()


def tex_line(string, size, x, y, color=WHITE_INK):
    """A line of text set by TeX (Computer Modern), left edge at x, baseline at y."""
    full = TexText("H" + string)
    full.scale(TEX_CAP * size * PX / full[0].get_height())
    t = VGroup(*full[1:])
    t.shift(np.array([P(x, 0)[0] - t.get_left()[0], P(0, y)[1] - full[0].get_bottom()[1], 0.0]))
    return t.set_fill(color, 1).set_stroke(width=0)


def deepseek_logo(cx, cy, height):
    logo = SVGMobject(str(HERE / "icons" / "deepseek.svg"))
    logo.set_fill(DEEPSEEK_BLUE, 1).set_stroke(width=0)
    return logo.set_height(height * PX).move_to(P(cx, cy))


class P21(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    GPT_NAME_COLOR = CHILL_BROWN
    START_HOLD = 1.0
    DEEPSEEK_IN = 1.2
    HOLD_DEEPSEEK = 3.0
    TO_BOX = 1.6              # timeline drops, logo + name shrink into the box
    PROBLEM_IN = 1.8
    HOLD_PROBLEM = 3.0        # the pause before the answer
    ANSWER_IN = 1.6
    END_HOLD = 5.0

    def construct(self):
        # ---------------------------------------------------------------- the timeline as P19 left it
        t = build_timeline()
        timeline = VGroup(t["line"], t["tip"], t["ticks"], t["years"],
                          *[VGroup(m["stem"], m["dot"], m["name"], m["sub"]) for m in t["models"]])
        for m, spec in zip(t["models"], TIMELINE_MODELS):       # here the GPT names + dots step back; o1 keeps its yellow
            if spec[4] == WHITE_INK:
                m["name"].set_fill(self.GPT_NAME_COLOR)
                m["dot"].set_fill(self.GPT_NAME_COLOR)
        self.add(timeline, t["footnote"])
        self.wait(self.START_HOLD)

        # ---------------------------------------------------------------- beat 1: DeepSeek-R1 on the timeline
        x = date_x(DEEPSEEK[1])
        dot = Circle(radius=8 * PX).set_fill(DEEPSEEK_BLUE, 1).set_stroke(width=0).move_to(P(x, LINE_Y))
        stem = stroke(Line(P(x, LINE_Y - 8), P(x, DS_NAME_Y + 14)), CHILL_BROWN, STEM_PX, 0.8)
        name = px_text(DEEPSEEK[0], NAME_SIZE_19, 0, DS_NAME_Y, weight=NAME_WEIGHT_19, color=DEEPSEEK_BLUE)
        name.shift((P(x + 2, 0)[0] - name.get_right()[0]) * RIGHT)      # right edge at the stem: no room to its right
        logo = deepseek_logo(name.get_center()[0] / PX + 960, *DS_LOGO_1)
        self.play(GrowFromCenter(dot), ShowCreation(stem), FadeIn(name, shift=10 * PX * UP),
                  FadeIn(logo, shift=10 * PX * UP), run_time=self.DEEPSEEK_IN)
        self.wait(self.HOLD_DEEPSEEK)

        # ---------------------------------------------------------------- beat 2: into the box
        bx, by, bw, bh, br = BOX
        box = RoundedRectangle(width=bw * PX, height=bh * PX, corner_radius=br * PX)
        box.set_fill(DEEPSEEK_BLUE, BOX_OPACITY).set_stroke(width=0).move_to(P(bx + bw / 2, by + bh / 2))
        box.save_state()
        box.scale(0.9).set_fill(opacity=0)
        down = DROP * PX * DOWN
        size, nx, ny = DS_NAME_2
        asterisk = t["models"][3]["sub"][-1]                            # the * goes with the footnote
        self.add(box, logo, name)
        self.play(
            timeline.animate.shift(down), dot.animate.shift(down),
            FadeOut(t["footnote"], shift=down), FadeOut(asterisk, shift=down),
            Transform(stem, stroke(Line(P(x, LINE_Y + DROP - 8), P(x, by + bh)), CHILL_BROWN, STEM_PX, 0.8)),
            Restore(box),
            logo.animate.set_height(DS_LOGO_2[2] * PX).move_to(P(DS_LOGO_2[0], DS_LOGO_2[1])),
            Transform(name, px_text(DEEPSEEK[0], size, nx, ny, weight=NAME_WEIGHT_19, color=DEEPSEEK_BLUE)),
            run_time=self.TO_BOX,
        )
        problem = VGroup(*[tex_line(line, PROBLEM_SIZE, PROBLEM_X, PROBLEM_Y + k * PROBLEM_LEAD)
                           for k, line in enumerate(PROBLEM)])
        self.play(LaggedStart(*[Write(line, stroke_width=1.0, lag_ratio=0.08) for line in problem], lag_ratio=0.9),
                  run_time=self.PROBLEM_IN)
        self.wait(self.HOLD_PROBLEM)

        # ---------------------------------------------------------------- beat 3: the answer
        answer = Tex(ANSWER_TEX).set_fill(WHITE_INK, 1).scale(tex_scale(PROBLEM_SIZE))
        answer.move_to(P(ANSWER_X, ANSWER_Y), aligned_edge=LEFT)
        self.play(Write(answer, stroke_color=WHITE_INK, stroke_width=1.0), run_time=self.ANSWER_IN)
        self.wait(self.END_HOLD)
