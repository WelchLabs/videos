"""
P73 - Areas of mathematics  (ManimGL)

    manimgl _2026/ai_progress/p73.py P73

All the areas on one screen, in the order of the script (down the first column, then the second, then the third): the name
of each area, and under it the topics the script puts in parentheses. They come in in the same order.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, at, ...)

BACKGROUND = "#03191a"

# one list per column: (name, one string per line), topics
COLUMNS = (
    ((("Algebraic geometry",), ("schemes", "motives", "stacks", "moduli spaces", "sheaves")),
     (("Measure theory and", "functional analysis"), ()),
     (("Algebra",), ("rings", "modules", "Galois theory", "homological algebra", "derived categories"))),
    ((("Category theory",), ()),
     (("Complex analysis",), ("L-functions", "modular forms")),
     (("Class field theory",), ("local and global",)),
     (("Lie theory and linear", "algebraic groups"), ("Cartan classification", "structure theory")),
     (("Representation theory",), ("infinite dimensional", "spectral theory"))),
    ((("Shimura varieties",), ()),
     (("Locally symmetric spaces",), ()),
     (("Hecke operators",), ()),
     (("Cohomology",), ("singular", "de Rham", "intersection homology", "ℓ-adic")),
     (("Rigid geometry",), ()),
     (("Perfectoid spaces",), ())),
)
COLUMN_X = (255, 775, 1295)             # left edges
NAME_SIZE_73, NAME_LEAD = 36, 45
TOPIC_SIZE, TOPIC_LEAD, TOPIC_DROP = 25, 35, 39         # TOPIC_DROP: from the name's last baseline to the first topic's
AREA_GAP = 72                           # from the last baseline of one area to the first of the next


def build_areas():
    """-> [(name, [topic, ...]), ...] in the order of the script, centered on the screen."""
    areas = []
    for x, column in zip(COLUMN_X, COLUMNS):
        y = 0
        for names, topics in column:
            name = VGroup()
            for k, string in enumerate(names):
                y += NAME_LEAD if k else 0
                name.add(px_text(string, NAME_SIZE_73, x, y, weight="SEMIBOLD"))
            lines = []
            for k, string in enumerate(topics):
                y += TOPIC_LEAD if k else TOPIC_DROP
                lines.append(px_text(string, TOPIC_SIZE, x, y, color=CHILL_BROWN))
            areas.append((name, lines))
            y += AREA_GAP
    everything = VGroup(*[m for name, lines in areas for m in (name, *lines)])
    shift = -everything.get_center()
    for m in everything:
        m.shift(shift)
    return areas


class P73(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    RUN = 10.0                # everything coming in
    AREA, TOPIC = 1.0, 0.4    # how long the wait is after a name / after a topic, relative to each other
    FADE = 0.6                # seconds one line takes
    END_HOLD = 20.0

    def construct(self):
        up, areas = 12 * PX * UP, build_areas()
        starts, t = [], 0.0
        for name, topics in areas:
            for m, step in [(name, self.AREA), *[(m, self.TOPIC) for m in topics]]:
                starts.append((m, t))
                t += step
        stretch = (self.RUN - self.FADE) / starts[-1][1]
        self.wait(0.3)
        self.play(*[at(FadeIn(m, up), t0 * stretch, t0 * stretch + self.FADE, self.RUN) for m, t0 in starts])
        self.wait(self.END_HOLD)
