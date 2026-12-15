"""
P17-22 - Xiaomi MiMo-V2-Pro  (ManimGL)

    manimgl _2026/ai_progress/p17_22.py P17

P17: our version of the Artificial Analysis Intelligence Index chart from Xiaomi's MiMo-V2-Pro announcement
(mimo.xiaomi.com/mimo-v2-pro, March 18th 2026). Storyboard: p17_22-01 in the graphics folder.

  beat 1  title + date, then the axis, and all the bars grow up from it: everything CHILL_BROWN except MiMo-V2-Pro,
          which is MiMo orange
  beat 2  pause, then Claude Opus 4.6 and Claude Sonnet 4.6 turn red
  beat 3  the quote writes on underneath

The scores are read off the chart in the announcement (values printed in the bars). Positions are storyboard pixels
(1920x1080). Timings are class attributes on P17.
"""
import sys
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
