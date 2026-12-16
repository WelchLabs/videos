"""
P26-29 - Fuli Luo on MiMo-V2.6, and its release  (ManimGL)

    manimgl _2026/ai_progress/p26_29.py P26
    manimgl _2026/ai_progress/p26_29.py P27_28

P26: the Fuli Luo quote, same card and same moves as P5. The first paragraph is bright from the start.
Storyboard: p26_29-01 in the graphics folder. Timings are class attributes.

P27_28: the MiMo-V2.6 release on the Artificial Analysis Intelligence Index. Storyboards p26_29-02 and -03.
  beat 1  title + date, then the v4.3 chart: bars grow up, all CHILL_BROWN except MiMo-V2.6-Pro (orange)
          The chart starts tall and centered
  beat 2  it shrinks up into the top half and the v5.0 chart builds underneath: every model that's in both charts copies itself, slides down to its new
          place and shrinks / grows to its new score; then the models that are new in v5.0 grow up in the gaps
  beat 3  pause, Gemini 4 Argon turns light blue (it's only in v5.0)
  beat 4  pause, DeepSeek V4.1 Flash turns DeepSeek blue in both charts
Scores are the values printed in the bars of the two Artificial Analysis charts in the graphics folder
(aaindex-trim.png, 44b792b3...avif). Once both charts are up they're drawn to the same scale.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, ICONS, px_text, P, PX, palette, ...)

from p17_22 import (BAR_R, BAR_W, BASE_Y, DEEPSEEK_BLUE, LABEL_DROP, MIMO_ORANGE, NUMBER_COLOR,      # noqa: E402
                    NUMBER_SIZE, bar_label, centered)

BACKGROUND = "#1d1d1d"

LUO = dict(name="Fuli Luo", role="Head of Xiaomi MiMo", avatar=ICONS / "fuli_luo.png")

QUOTE_LUO = dict(
    text="""Nearly half a year of silence. We spent it studying one problem: how far RL can scale.

MiMo-V2.6 is in the middle of its RL run right now. Three things we scaled: compute (~2B tokens per step, 1568 prompts × 16 rollouts, fully async), environments and harnesses (multi-task agentic RL, mixed across multiple harnesses in one run), and grader compute (agentic in-group credit assignment, with test-case and rubric-based rewards). We’ll open-source the details piece by piece over the coming weeks.

Streaming the run: https://mimo.xiaomi.com/rl/""",
    source="x.com/_LuoFuli/status/2100296686719610932", date="Sep 16, 2026",
    stats=dict(replies=423, reposts=1500, likes=9800, bookmarks=4600, views=3_100_000), size=38, **LUO)


class P26(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HOLD = 20.0
    NAME_NUDGE = 28           # pixels the name and role move right, to sit under the avatar as in the storyboard

    def construct(self):
        card = QuoteCard(**QUOTE_LUO).lit(paragraph=0)
        VGroup(card.name, card.role).shift(self.NAME_NUDGE * PX * RIGHT)
        self.play(card.intro(run_time=self.INTRO))
        self.wait(self.HOLD)
        self.play(card.outro())


# ============================================================================= P27_28
GEMINI_BLUE = "#45a9e0"         # lighter than DEEPSEEK_BLUE so the two read as different

TITLE = ("XIAOMI MIMO-V2.6", 42, 91.54)         # centered: string, size, baseline
DATE = ("September 22nd, 2026", 24, 128.68)

# model (label lines as in the original charts), score
V43 = [
    (("Claude Fable", "5.1 (max", "with fallback)"), 53), (("GPT-6", "Astra (max)"), 53),
    (("Claude Opus", "5 (max)"), 51), (("Muse Spark", "1.3 (max)"), 48), (("GPT-5.6", "Sol (max)"), 47),
    (("MiMo-V2.6-Pro",), 46), (("Qwen3.8", "Max (0902)"), 45), (("GLM-5.3 (max)",), 45), (("Grok 4.6 (high)",), 44),
    (("Step 5 Preview",), 44), (("Kimi K3 (max)",), 44), (("GPT-5.6", "Terra (max)"), 42), (("GLM-5.3-Flash",), 42),
    (("Gemini 3.8", "Flash (high)"), 41), (("DeepSeek", "V4.1", "Flash (max)"), 39), (("GPT-5.6", "Luna (max)"), 37),
    (("DeepSeek V4", "Pro 0813 (max)"), 36), (("Qwen3.8", "27B (xhigh)"), 34), (("K2 Horizon", "375B A23B"), 31),
    (("MiniMax-M3",), 29), (("MiMo-V2.5-Pro",), 26), (("Inkling",), 25), (("Nemotron", "3 Ultra"), 23),
    (("Gemini 3.5", "Flash-Lite"), 22), (("Muse Glimmer", "(high)"), 17), (("Mistral", "Medium 3.5"), 14),
    (("gpt-oss-", "120b (high)"), 12),
]
V50 = [
    (("Claude Opus", "5.5 (max", "with fallback)"), 58), (("GPT-6", "Astra (max)"), 57), (("GPT-6.1", "Sol (max)"), 55),
    (("Claude Sonnet", "5.5 (max", "with fallback)"), 54), (("GPT-6.1", "Terra (max)"), 51),
    (("Gemini 4", "Argon (high)"), 50), (("Muse Wonder", "Full (max)"), 50),
    (("Claude Fable", "5.1 (max", "with fallback)"), 49), (("Kimi K3.1 Pro",), 46), (("Muse", "Wonder (max)"), 43),
    (("Claude Haiku", "5.5 (max)"), 36), (("Grok 4.7", "(xhigh)"), 34), (("Qwen3.8", "Max (0902)"), 34),
    (("DeepSeek", "V4.1 Flash", "1017 (max)"), 32), (("GLM-5.3 (max)",), 32), (("Gemini 3.8", "Flash (high)"), 31),
    (("MiMo-V2.6-Pro",), 30), (("Ling 3.1", "Flash 1019"), 29), (("MiniMax-", "M3.1-Flash"), 29),
    (("Step 5 Preview",), 29), (("GPT-6", "Luna (max)"), 28), (("Mistral Large", "4 Preview"), 25),
    (("Muse Spark", "Open (xhigh)"), 25), (("Qwen3.8", "27B (xhigh)"), 20), (("K2 Horizon", "375B A23B"), 18),
    (("Beam 1.0",), 18), (("Nemotron", "3.5 Super VL"), 14), (("Inkling (xhigh)",), 12), (("Muse Glimmer", "(high)"), 6),
]
MIMO = ("MiMo-V2.6-Pro",)
ARGON = ("Gemini 4", "Argon (high)")
DEEPSEEK_OLD, DEEPSEEK_NEW = ("DeepSeek", "V4.1", "Flash (max)"), ("DeepSeek", "V4.1 Flash", "1017 (max)")
RENAMED = {DEEPSEEK_NEW: DEEPSEEK_OLD, ("Inkling (xhigh)",): ("Inkling",)}     # same model, labelled differently in v5.0


class Bars:
    """One bar chart: axis, grid, name, and bars / numbers / labels in the order of models. y is the axis."""
    LEFT, RIGHT = 130, 1790             # both charts span the same width, whatever their number of bars
    GRID = (10, 20, 30, 40, 50, 60)

    def __init__(self, models, y, name, px_per_point=4.3):
        self.models, self.y, self.px_per_point = models, y, px_per_point
        self.pitch = (self.RIGHT - self.LEFT) / len(models)
        self.grid = VGroup(*[
            Line(P(self.LEFT, y - v * self.px_per_point), P(self.RIGHT, y - v * self.px_per_point))
            .set_stroke(CHILL_BROWN, 1.0 * STROKE_PER_PX, 0.18) for v in self.GRID])
        self.axis = Line(P(self.LEFT, y), P(self.RIGHT, y)).set_stroke(CHILL_BROWN, 1.75 * STROKE_PER_PX, 0.9)
        self.name = px_text(name, 18, self.LEFT, y - 60 * self.px_per_point - 14, weight="BOLD", color=CHILL_BROWN)
        self.bars, self.numbers, self.labels = VGroup(), VGroup(), VGroup()
        for i, (lines, score) in enumerate(models):
            self.bars.add(self.bar(self.x(i), y, score, MIMO_ORANGE if lines == MIMO else CHILL_BROWN))
            self.numbers.add(self.number(self.x(i), y, score))
            label = bar_label(lines, self.x(i), FRESH_TAN if lines == MIMO else CHILL_BROWN)
            self.labels.add(label.shift((BASE_Y - y) * PX * UP))        # bar_label puts it under P17's axis

    def x(self, i):
        return self.LEFT + (i + 0.5) * self.pitch

    def index(self, lines):
        return [m[0] for m in self.models].index(lines)

    def bar(self, x, y, score, color):
        h = score * self.px_per_point
        bar = RoundedRectangle(width=BAR_W * PX, height=h * PX, corner_radius=BAR_R * PX)
        return bar.set_fill(color, 1).set_stroke(width=0).move_to(P(x, y - h / 2))

    def number(self, x, y, score):
        return centered(str(int(round(score))), NUMBER_SIZE, y - score * self.px_per_point / 2 + 0.36 * NUMBER_SIZE,
                        x=x, weight="SEMIBOLD", color=NUMBER_COLOR)

    def grow(self, which, spread, rise):
        """Animations for the bars in which (indices), left to right over spread seconds, rise seconds each."""
        anims, total = [], spread + rise
        for k, i in enumerate(which):
            bar, num = self.bars[i], self.numbers[i]
            t0 = spread * k / max(len(which) - 1, 1)
            for m in (bar, num):
                m.save_state()
            bar.stretch(1e-3, 1, about_edge=DOWN)
            num.move_to(bar).set_fill(opacity=0)
            anims += [at(Restore(m), t0, t0 + rise, total, rate_func=ease_out) for m in (bar, num)]
        return anims

    def color(self, lines, color):
        i = self.index(lines)
        return [self.bars[i].animate.set_fill(color), self.labels[i].animate.set_fill(FRESH_TAN)]


class P27_28(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    TITLE_IN = 1.0
    AXIS_IN = 3.0
    BARS_IN, BAR_RISE = 2.4, 0.9        # all the bars left to right; one bar
    HOLD_V43 = 3.0
    TALL_Y, TALL_SCALE = 809, 8.5       # opening layout of the v4.3 chart: y of its axis, pixels per index point
    SHRINK = 1.6                        # tall -> top half
    V50_AXIS_IN = 1.0                   # overlaps the end of the shrink
    SHUFFLE_SPREAD, SHUFFLE_ONE = 2.0, 1.6      # first to last copy setting off; one copy's trip
    NEW_IN, NEW_RISE = 1.6, 0.9         # the models that are new in v5.0
    HOLD_V50 = 3.0
    COLOR_IN = 0.8
    HOLD_GEMINI = 3.0
    END_HOLD = 20.0

    def construct(self):
        name = "ARTIFICIAL ANALYSIS INTELLIGENCE INDEX V4.3"
        old = Bars(V43, self.TALL_Y, name, self.TALL_SCALE)     # what's on screen
        small = Bars(V43, 452, name)                            # where it ends up
        new = Bars(V50, 924, "ARTIFICIAL ANALYSIS INTELLIGENCE INDEX V5.0")
        title = centered(TITLE[0], TITLE[1], TITLE[2], weight="BOLD", color=CHILL_BROWN)
        when = centered(DATE[0], DATE[1], DATE[2], weight="NORMAL", color=CHILL_BROWN)

        # ---------------------------------------------------------------- beat 1: the v4.3 chart
        self.wait()
        self.play(FadeIn(title, shift=10 * PX * UP), FadeIn(when, shift=10 * PX * UP), run_time=self.TITLE_IN)
        self.play(ShowCreation(old.axis), FadeIn(old.grid), FadeIn(old.name),
                  LaggedStart(*[FadeIn(lab) for lab in old.labels], lag_ratio=0.03), run_time=self.AXIS_IN)
        self.wait()
        self.play(*old.grow(range(len(V43)), self.BARS_IN, self.BAR_RISE), run_time=self.BARS_IN + self.BAR_RISE)
        self.wait(self.HOLD_V43)

        # ---------------------------------------------------------------- beat 2: copies shuffle down into v5.0
        total, t0 = self.SHRINK + 0.5 * self.V50_AXIS_IN, self.SHRINK - 0.5 * self.V50_AXIS_IN
        pairs = [(old.axis, small.axis), (old.name, small.name), *zip(old.grid, small.grid), *zip(old.bars, small.bars),
                 *zip(old.numbers, small.numbers), *zip(old.labels, small.labels)]
        self.play(*[at(Transform(a, b), 0, self.SHRINK, total) for a, b in pairs],
                  *[at(anim, t0, total, total) for anim in (ShowCreation(new.axis), FadeIn(new.grid), FadeIn(new.name))],
                  run_time=total)
        old_names = [m[0] for m in V43]
        trips = [(j, old_names.index(RENAMED.get(lines, lines))) for j, (lines, _) in enumerate(V50)
                 if RENAMED.get(lines, lines) in old_names]
        total = self.SHUFFLE_SPREAD + self.SHUFFLE_ONE
        moves = []
        for k, (j, i) in enumerate(trips):
            t0 = self.SHUFFLE_SPREAD * k / (len(trips) - 1)
            moves += self.trip(small, i, new, j, squish_rate_func(smooth, t0 / total, (t0 + self.SHUFFLE_ONE) / total))
        self.play(*moves, run_time=total)

        fresh = [j for j in range(len(V50)) if j not in dict(trips)]
        total = self.NEW_IN + self.NEW_RISE
        labels = [at(FadeIn(new.labels[j]), t0, t0 + self.NEW_RISE, total)
                  for j, t0 in zip(fresh, np.linspace(0, self.NEW_IN, len(fresh)))]
        self.play(*new.grow(fresh, self.NEW_IN, self.NEW_RISE), *labels, run_time=total)
        self.wait(self.HOLD_V50)

        # ---------------------------------------------------------------- beats 3, 4: Gemini, then DeepSeek
        self.play(*new.color(ARGON, GEMINI_BLUE), run_time=self.COLOR_IN)
        self.wait(self.HOLD_GEMINI)
        self.play(*old.color(DEEPSEEK_OLD, DEEPSEEK_BLUE), *new.color(DEEPSEEK_NEW, DEEPSEEK_BLUE),
                  run_time=self.COLOR_IN)
        self.wait(self.END_HOLD)

    def trip(self, old, i, new, j, rate):
        """new's bar j, number and label start exactly on top of old's i (so it looks like a copy peeling off) and
        travel to their own place, the bar changing height and the number ticking along with it. rate: alpha of the whole play() -> alpha of
        this trip (applied here because UpdateFromAlphaFunc ignores rate_func). Bar, number and label are animated
        separately: grouped with its bar, a number renders thinner than the ones in the other bars."""
        bar, num, label = new.bars[j], new.numbers[j], new.labels[j]
        x0, x1, s0, s1 = old.x(i), new.x(j), V43[i][1], V50[j][1]
        color, label_end = bar.get_fill_color(), label.copy()
        back = P(x0, old.y) - P(x1, new.y)
        renamed = V43[i][0] != V50[j][0]            # then the new label fades in on the way

        def where(alpha):
            a = float(rate(alpha))
            return a, x0 + a * (x1 - x0), old.y + a * (new.y - old.y), s0 + a * (s1 - s0)

        def move_bar(m, alpha):
            _, x, y, s = where(alpha)
            m.become(new.bar(x, y, s, color))

        def move_number(m, alpha):
            _, x, y, s = where(alpha)
            m.set_submobjects(list(new.number(x, y, s)))

        def move_label(m, alpha):
            a = where(alpha)[0]
            m.become(label_end.copy().shift((1 - a) * back))
            if renamed:
                m.set_fill(opacity=a)
        return [UpdateFromAlphaFunc(bar, move_bar), UpdateFromAlphaFunc(num, move_number),
                UpdateFromAlphaFunc(label, move_label)]
