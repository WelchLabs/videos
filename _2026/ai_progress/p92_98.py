"""
P92-98 - Levent Alpöge's remark on the proof  (ManimGL)

    manimgl _2026/ai_progress/p92_98.py P92
    manimgl _2026/ai_progress/p92_98.py P93
    manimgl _2026/ai_progress/p92_98.py P98

Quotes from alpo.ge/remark.pdf, on the same card and with the same moves as P55 and P77.
  P92  the quote comes in; after a pause one phrase brightens, after another pause a second one. Both stay bright.
  P93  a second quote, all of it bright from the start
  P98  the last quote, bright from the start; at the end it fades slowly to the bare background, which holds
The formula is as in the pdf: q N = M^k + R, the k raised.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, ALPOGE, ...)

BACKGROUND = "#03191a"          # as P55 and P77
SOURCE = "alpo.ge/remark.pdf"

QUOTE_92 = dict(
    text="“…I immediately recognized it as Stepanov without multiplicity, though it was only clear to me during this "
         "rather harebrained tornado through the whole of number theory that this problem would fall given enough "
         "all-nighters and physical toll when I had the qN = Mᵏ + R sign-only proof of Weil and Deligne.”",
    source=SOURCE, size=38, **ALPOGE)
PHRASES_92 = ("harebrained tornado through the whole of number theory", "given enough all-nighters and physical toll")


class P92(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HOLD_INTRO = 3.0
    HIGHLIGHT = 1.2
    BETWEEN = 3.0             # the pause between the two phrases
    HOLD = 20.0

    def construct(self):
        card = QuoteCard(**QUOTE_92)
        first, second = PHRASES_92
        self.play(card.intro(run_time=self.INTRO))
        self.wait(self.HOLD_INTRO)
        self.play(card.highlight(first, run_time=self.HIGHLIGHT))
        self.wait(self.BETWEEN)
        self.play(card.highlight(second, run_time=self.HIGHLIGHT))
        self.wait(self.HOLD)
        self.play(card.outro())


QUOTE_93 = dict(
    text="“It was my secret in my student days that my plans were for this problem in decades, which meant then that I "
         "tried to become familiar with all tools that I could possibly recognize in the problem when it was time. Claude "
         "and I have had a great time together with such breadth in recent months, but this time Claude far outpaced me "
         "near the finish line. No, Claude flew, and danced, and sparkled near that finish line.”",
    source=SOURCE, size=38, text_color=FRESH_TAN, **ALPOGE)


class P93(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HOLD = 20.0

    def construct(self):
        card = QuoteCard(**QUOTE_93)
        self.play(card.intro(run_time=self.INTRO))
        self.wait(self.HOLD)
        self.play(card.outro())


QUOTE_98 = dict(
    text="“It is natural to feel that this is an end, in my case a loss of a principal guiding light, but what I saw "
         "during the course of progress so amazed me that I believe it is one dawn across science of something far "
         "greater.”",
    source=SOURCE, size=38, text_color=FRESH_TAN, **ALPOGE)


class P98(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HOLD = 12.0
    FADE = 3.5                # the slow fade to the background
    AFTER = 4.0               # the bare background

    def construct(self):
        card = QuoteCard(**QUOTE_98)
        self.play(card.intro(run_time=self.INTRO))
        self.wait(self.HOLD)
        self.play(card.outro(run_time=self.FADE), rate_func=smooth)
        self.wait(self.AFTER)
