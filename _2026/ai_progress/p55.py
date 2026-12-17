"""
P55 - Neel Nanda on chain of thought  (ManimGL)

    manimgl _2026/ai_progress/p55.py P55

Same card and same moves as P5, P26 and P52. Nothing is bright at first; as soon as the quote is in, the last sentence
brightens. Timings are class attributes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, ICONS, PX, ...)

BACKGROUND = "#03191a"          # as P53

QUOTE_NANDA = dict(
    text="""A concerningly common take seems to be that keeping Chain of Thought monitorable doesn’t matter because interpretability will save us, or it’s already useless

This is total bullshit.

CoT is our best current tool for safety & interpretability, losing it would be a major tragedy""",
    name="Neel Nanda", role="Interpretability Lead", avatar=ICONS / "nanda.png",
    source="x.com/NeelNanda5/status/2095533397297045716", date="Sep 3, 2026",
    stats=dict(replies=41, reposts=149, likes=1400, bookmarks=190, views=63_600), size=38)

ROLE_2, ROLE_LEAD = "at Google DeepMind", 22        # second line of the role (too wide for one), and the line spacing

PHRASE = "CoT is our best current tool for safety & interpretability, losing it would be a major tragedy"


class P55(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.5
    HIGHLIGHT = 1.5
    HOLD = 20.0

    def construct(self):
        card = QuoteCard(**QUOTE_NANDA)
        second = px_text(ROLE_2, ROLE_SIZE, 0, 0, weight="NORMAL", color=CHILL_BROWN)
        second.shift((card.role[0].get_bottom()[1] - P(0, 0)[1] - ROLE_LEAD * PX) * UP)
        for m in (card.name, card.role, second):
            m.set_x(card.avatar.get_x())                        # centered under the picture
        card.role.add(*second)
        self.play(card.intro(run_time=self.INTRO))
        self.play(card.highlight(PHRASE, run_time=self.HIGHLIGHT))
        self.wait(self.HOLD)
        self.play(card.outro())
