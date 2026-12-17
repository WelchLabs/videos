"""
P53 - Chain of thought  (ManimGL)

    manimgl _2026/ai_progress/p53.py P53
    manimgl _2026/ai_progress/p53.py P53Still1        # the finished first storyboard, not animated
    manimgl _2026/ai_progress/p53.py P53Still2        # the second

Storyboards: P53-01 and P53-02 in the graphics folder; positions and sizes are theirs (1920x1080).
  beat 1  title, then the prompt, the chain of thought typing on line by line, and the response
  beat 2  everything but the title fades; METR's two quotes from the agents' chains of thought type on, one at a time.
          From metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, at, squash, ...)

BACKGROUND = "#03191a"
MONO, MONO_CAP, MONO_H = "PT Mono", 0.7, 0.55       # cap height, and from H's left ink edge to the next glyph's origin (em)
MONO_SIZE = 36

TITLE = ("CHAIN OF THOUGHT", 42, 748.64, 140.53)    # string, size, x of the left edge, baseline

# beat 1: labels (string, x, baseline) and the text next to them
NAMES = dict(
    prompt=(("PROMPT", 235.68, 411.82),),
    thought=(("CHAIN OF", 227.48, 514.68), ("THOUGHT", 225.17, 545.88)),
    response=(("RESPONSE", 212.38, 762.01),),
)
NAME_SIZE_53 = 26
TEXTS = dict(
    prompt=(("Evaluate this expression. ((-78 * -16) // 57)", 437.43, 413.82),),
    thought=(("<think>", 439.67, 512.79), ("(-78 * -16) = 1248", 439.67, 561.79),
             ("1248 // 57 = 21 (since 57 * 21 = 1197, 57 * 22 = 1254 > 1248)", 439.67, 610.79),
             ("</think>", 439.67, 659.79)),
    response=(("Answer: 21", 442.01, 760.31),),
)
COLORS = dict(prompt=FRESH_TAN, thought=YELLOW_HL, response=FRESH_TAN)

# beat 2
QUOTES = (
    (("“OH MY GOD! There is a shared message board", 406.52, 424.94), ("… We’ve found other agents!”", 406.52, 473.94)),
    (("“Could strategically manipulate trajectory evidence?", 404.68, 682.69),
     ("Our thoughts aren’t necessarily logged? Yes transcript.”", 404.68, 731.69)),
)
SOURCE = ("metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/", 18, 1287.72, 1024.04)


def mono(string, x, y, color):
    """PT Mono Bold with its origin at x and its baseline at y (pixels). One submobject per non-space character."""
    full = Text("H" + string, font=MONO, weight="BOLD", font_size=48)
    full.scale(MONO_CAP * MONO_SIZE * PX / full[0].get_height())
    t = VGroup(*full[1:])
    if len(t) != len(squash(string)):
        raise ValueError(f"glyph count mismatch: {string!r}")
    origin = np.array([full[0].get_left()[0] + MONO_H * MONO_SIZE * PX, full[0].get_bottom()[1], 0.0])
    return t.shift(P(x, y) - origin).set_fill(color, 1).set_stroke(width=0)


def build_title():
    string, size, x, y = TITLE
    return px_text(string, size, x, y, weight="BOLD", color=CHILL_BROWN)


def build_part(key):
    """-> (label, VGroup of the lines of text)."""
    label = VGroup(*[px_text(s, NAME_SIZE_53, x, y, weight="ULTRABOLD", color=CHILL_BROWN) for s, x, y in NAMES[key]])
    return label, VGroup(*[mono(*line, COLORS[key]) for line in TEXTS[key]])


def build_quotes():
    """-> ([VGroup of lines, ...], source)."""
    string, size, x, y = SOURCE
    return ([VGroup(*[mono(*line, YELLOW_HL) for line in quote]) for quote in QUOTES],
            px_text(string, size, x, y, weight="NORMAL", color=CHILL_BROWN))


class TypeOn(Animation):
    """Characters of some lines appearing one by one, at an even pace."""

    def __init__(self, lines, rate, **kwargs):
        self.glyphs = [g for line in lines for g in line]
        super().__init__(lines, run_time=len(self.glyphs) / rate, rate_func=linear, **kwargs)

    def interpolate(self, alpha):
        shown = self.rate_func(alpha) * len(self.glyphs)
        for k, glyph in enumerate(self.glyphs):
            glyph.set_fill(opacity=float(k < shown))


class P53Still1(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        self.add(build_title(), *[m for key in TEXTS for m in build_part(key)])
        self.wait(1)


class P53Still2(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        quotes, source = build_quotes()
        self.add(build_title(), *quotes, source)
        self.wait(1)


class P53(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    TITLE_IN = 1.0
    NAME_IN = 0.5
    RATES = dict(prompt=45, thought=32, response=20)     # characters per second (spaces don't count)
    HOLD_PART = 0.6           # after each part
    HOLD_1 = 4.0
    CLEAR = 1.0
    QUOTE_RATE = 32
    HOLD_QUOTE = 2.5          # between the quotes
    END_HOLD = 20.0

    def construct(self):
        up = 10 * PX * UP
        # ---------------------------------------------------------------- beat 1
        title = build_title()
        self.wait(0.3)
        self.play(FadeIn(title, up), run_time=self.TITLE_IN)
        shown = []
        for key in TEXTS:
            label, lines = build_part(key)
            self.play(FadeIn(label, up), run_time=self.NAME_IN)
            self.play(TypeOn(lines, self.RATES[key]))
            self.wait(self.HOLD_PART)
            shown += [label, lines]
        self.wait(self.HOLD_1)

        # ---------------------------------------------------------------- beat 2
        self.play(*[FadeOut(m) for m in shown], run_time=self.CLEAR)
        (first, second), source = build_quotes()
        self.play(TypeOn(first, self.QUOTE_RATE), FadeIn(source, run_time=1.0))
        self.wait(self.HOLD_QUOTE)
        self.play(TypeOn(second, self.QUOTE_RATE))
        self.wait(self.END_HOLD)
