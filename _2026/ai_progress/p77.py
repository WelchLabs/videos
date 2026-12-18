"""
P77 - Kevin Buzzard on Lean  (ManimGL)

    manimgl _2026/ai_progress/p77.py P77

Same card and same moves as P55. As soon as the quote is in, the last sentence brightens. Timings are class attributes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, ICONS, PX, ...)

BACKGROUND = "#03191a"          # as P55

QUOTE_BUZZARD = dict(
    text="You cannot fool Lean; one learns this very early on. Lean will not accept proof by authority or proof by "
         "intimidation; it doesn’t work like that. I feel safe with Lean.",
    name="Kevin Buzzard", role="Mathematician and", avatar=ICONS / "buzzard.png",
    source="xenaproject.wordpress.com/2026/10/01/to-grieve-or-not-to-grieve/", date="Oct 1, 2026", size=38)

ROLE_2, ROLE_LEAD = "Lean Evangelist", 22           # second line of the role, and the line spacing

PHRASE = "I feel safe with Lean."


class P77(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    INTRO = 3.0
    HIGHLIGHT = 1.0
    HOLD = 20.0
    QUOTE_NUDGE = 27          # pixels the quote and its source move down, to be level with the middle of the picture

    def construct(self):
        card = QuoteCard(**QUOTE_BUZZARD)
        second = px_text(ROLE_2, ROLE_SIZE, 0, 0, weight="NORMAL", color=CHILL_BROWN)
        second.shift((card.role[0].get_bottom()[1] - P(0, 0)[1] - ROLE_LEAD * PX) * UP)
        for m in (card.name, card.role, second):
            m.set_x(card.avatar.get_x())                        # centered under the picture
        card.role.add(*second)
        card.shift(card.get_center()[1] * DOWN)                 # the quote is shorter than the picture and name
        VGroup(card.lines, card.source).shift(self.QUOTE_NUDGE * PX * DOWN)
        self.play(card.intro(run_time=self.INTRO))
        self.play(card.highlight(PHRASE, run_time=self.HIGHLIGHT))
        self.wait(self.HOLD)
        self.play(card.outro())
