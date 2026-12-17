"""
P52 - OpenAI on slowing down  (ManimGL)

    manimgl _2026/ai_progress/p52.py P52

Same card and same moves as P5 and P26. Nothing is bright at first; as soon as the quote is in, three phrases brighten in one
rolling move and stay bright. Timings are class attributes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, ICONS, PX, ...)

BACKGROUND = "#1d1d1d"          # as P26

QUOTE_OPENAI = dict(
    text="“We wanted to take the time necessary to meet those standards, so we temporarily slowed the pace of scaling. "
         "This included a two-week pause in reinforcement learning (RL) training on our latest models intended for "
         "deployment while we further hardened and red-teamed our research environments and expanded the coverage of our "
         "monitoring systems. Our largest planned frontier RL run remains on hold while we conduct smaller-scale training "
         "and evaluations to assess model behavior, validate our safeguards, and establish more evidence of alignment "
         "before proceeding.”",
    name="OpenAI", avatar=ICONS / "openai.png",
    source="openai.com/index/pacing-model-development-cyber-capabilities/", size=38)

PHRASES = (
    "two-week pause in reinforcement learning",
    "expanded the coverage of our monitoring systems",
    "more evidence of alignment before proceeding.”",
)


class P52(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HIGHLIGHT, LAG = 1.2, 0.5      # seconds one phrase takes, and the next one's delay as a share of that
    HOLD = 20.0

    def construct(self):
        card = QuoteCard(**QUOTE_OPENAI)
        card.name.set_x(card.avatar.get_x())                    # centered under the logo
        self.play(card.intro(run_time=self.INTRO))
        self.play(LaggedStart(*[card.highlight(phrase, run_time=self.HIGHLIGHT) for phrase in PHRASES], lag_ratio=self.LAG))
        self.wait(self.HOLD)
        self.play(card.outro())
