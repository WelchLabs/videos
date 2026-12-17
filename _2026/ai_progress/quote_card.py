"""
Quote cards for the AI progress video: one layout + one set of moves for every quote (X posts, blog posts, ...).

    manimgl _2026/ai_progress/quote_card.py P5

    card = QuoteCard(
        text="First paragraph.\n\nSecond paragraph.",       # blank line = paragraph break; wrapping is automatic
        name="Levent Alpöge", role="Mathematician at Anthropic", avatar=ICONS / "alpoge.png",
        source="x.com/__alpoge__/status/2107616859595981117", date="Oct 6, 2026",
        stats=dict(replies=47, reposts=189, likes=2700, bookmarks=474, views=245_300),   # leave out for a blog post
    )
    card.lit("the key phrase")                       # optional: this phrase is bright from the start
    self.play(card.intro(run_time=3.5))              # avatar, name, quote (dim), footer; the counts tick up
    self.play(card.highlight("the key phrase"))      # dim -> bright. style="marker" / "underline" also work
    self.play(card.outro())

To write part of the quote on later, hide it first:

    card.hide(paragraph=2)                           # or phrase="...", or lines=(6, 8)
    self.play(card.intro())
    self.play(card.type_on(paragraph=2))

Layout numbers are storyboard pixels (1920x1080, from quotes.ai) mapped onto manim's 8-unit-tall frame, same as the
world models scenes. Everything is vector except the avatar.
"""
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from manimlib import *

# ----------------------------------------------------------------------------- config
GRAPHICS = Path(os.environ.get(
    "AI_PROGRESS_GRAPHICS",
    "/Users/stephen/Library/CloudStorage/Dropbox-Stephencwelch/welch_labs/progress_in_ai/graphics"))
HERE = Path(__file__).resolve().parent
ICONS = HERE / "charecters"         # prepared cut-out icons for everyone in the story
CACHE = HERE / "_quote_card_cache"

FRESH_TAN = "#f4ebd9"       # highlighted text, name
CHILL_BROWN = "#948678"     # resting quote text, role, footer
YELLOW_HL = "#fcc947"       # marker / underline highlights

FONT = "Open Sans"
CAP = 0.714                 # Open Sans cap height / em, to match Illustrator's point sizes
WRAP_FONT_FILE = Path.home() / "Library/Fonts/OpenSans-Medium.ttf"     # only used to measure words when wrapping

PX = FRAME_HEIGHT / 1080            # manim units per storyboard pixel
STROKE_PER_PX = 1 / 2.03            # manim stroke_width that renders 1 storyboard pixel wide

# layout (pixels)
AVATAR_X = 242              # left edge of the avatar, name and role
AVATAR_D = 215              # avatar diameter
NAME_SIZE, ROLE_SIZE = 34.56, 16.2
TEXT_X = 531                # left edge of the quote
TEXT_W = 1225               # wrap width
TEXT_SIZES = (32, 29, 26, 23, 20)   # the largest one whose block fits in MAX_H is used (or pass size=)
LEADING = 1.2
MAX_H = 760                 # tallest the quote + footer may be
STATS_SIZE, SOURCE_SIZE = 20, 18
STATS_GAP = 64              # last baseline of the quote -> baseline of the counts
STATS_PITCH = 150           # icon to icon
SOURCE_GAP = 44             # counts baseline -> source baseline (also quote -> source when there are no counts)
STAT_ORDER = ("replies", "reposts", "likes", "bookmarks", "views")


def P(x, y):
    """Storyboard pixel (1920x1080, y down) -> manim point."""
    return np.array([(x - 960) * PX, (540 - y) * PX, 0.0])


_text_cache = {}
_FONT_FILES = {"MEDIUM": "OpenSans-Medium.ttf", "SEMIBOLD": "OpenSans-SemiBold.ttf", "BOLD": "OpenSans-SemiBold.ttf",
               "ULTRABOLD": "OpenSans-ExtraBold.ttf"}
_h_metrics = {}


def _h_advance(weight):
    """(advance - left bearing) of "H" in ems: distance from H's left ink edge to the next glyph's origin."""
    if weight not in _h_metrics:
        try:
            f = ImageFont.truetype(str(Path.home() / "Library/Fonts" / _FONT_FILES.get(weight, _FONT_FILES["MEDIUM"])), 1000)
            _h_metrics[weight] = (f.getlength("H") - f.getbbox("H")[0]) / 1000
        except OSError:
            _h_metrics[weight] = 0.66
    return _h_metrics[weight]


def px_text(string, size_px, x, y, weight="MEDIUM", color=FRESH_TAN, font=FONT):
    """Text at storyboard size with its origin at x and its baseline at y (pixels), like a point-text object in
    Illustrator. Returns a VGroup with one submobject per non-space character. (A throwaway "H" in front fixes the
    scale, the baseline and the origin, so lines stack flush whatever letter they start with.)"""
    key = (string, weight, font)
    if key not in _text_cache:
        _text_cache[key] = Text("H" + string, font=font, weight=weight, font_size=48)
    full = _text_cache[key].copy()
    full.scale(CAP * size_px * PX / full[0].get_height())
    h = full[0]
    origin = np.array([h.get_left()[0] + _h_advance(weight) * size_px * PX, h.get_bottom()[1], 0.0])
    t = VGroup(*full[1:])
    t.shift(P(x, y) - origin)
    return t.set_fill(color, 1).set_stroke(width=0)


# ----------------------------------------------------------------------------- wrapping
def _measurer(size_px):
    try:
        font = ImageFont.truetype(str(WRAP_FONT_FILE), 256)
        return lambda s: font.getlength(s) * size_px / 256
    except OSError:
        return lambda s: 0.55 * size_px * len(s)        # rough, if the font file isn't where we expect


def wrap(text, size_px, width_px):
    """-> list of lines; '' marks a paragraph break."""
    measure = _measurer(size_px)
    lines = []
    for i, para in enumerate(re.split(r"\n\s*\n", text.strip())):
        if i:
            lines.append("")
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and measure(trial) > width_px:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def squash(s):
    return "".join(s.split())


# ----------------------------------------------------------------------------- pieces
def canvas_scale(path):
    """How much bigger the padded canvas is than the cutout inside it."""
    with Image.open(path) as im:
        box = im.getchannel("A").point(lambda v: 255 * (v > 8)).getbbox()
        return im.height / (box[3] - box[1])


def circle_avatar(path, d_px):
    """ImageMobject d_px across. An image that's already cut out (transparent corners, like the icons prepared in
    charecters/) is used as it is; anything else is cropped to a circle (cached next to this file)."""
    path = Path(path)
    out = CACHE / f"{path.stem}_circle.png"
    prepared = False
    if path.exists():
        with Image.open(path) as src:
            prepared = src.mode == "RGBA" and src.getpixel((0, 0))[3] == 0
    if prepared:
        # trimmed to the cutout so it fills d_px, with a clear border so the edge doesn't wrap around when sampled
        out = CACHE / f"{path.stem}_trim.png"
        if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
            CACHE.mkdir(exist_ok=True)
            with Image.open(path) as src:
                im = src.convert("RGBA")
            im = im.crop(im.getchannel("A").point(lambda v: 255 * (v > 8)).getbbox())
            pad = max(2, round(0.02 * max(im.size)))
            canvas = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
            canvas.paste(im, (pad, pad))
            canvas.save(out)
        d_px *= canvas_scale(out)
    elif path.exists() and (not out.exists() or out.stat().st_mtime < path.stat().st_mtime):
        CACHE.mkdir(exist_ok=True)
        with Image.open(path) as src:
            im = src.convert("RGBA")
        s = min(im.size)
        left, top = (im.width - s) // 2, (im.height - s) // 4          # faces sit above center in portraits
        im = im.crop((left, top, left + s, top + s)).resize((512, 512), Image.LANCZOS)
        mask = Image.new("L", (2048, 2048), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, 2047, 2047), fill=255)
        mask = mask.resize((512, 512), Image.LANCZOS)
        im.putalpha(Image.composite(im.getchannel("A"), Image.new("L", (512, 512), 0), mask))
        im.save(out)
    if not out.exists():
        return Circle(radius=d_px * PX / 2).set_fill(CHILL_BROWN, 0.4).set_stroke(width=0)
    im = ImageMobject(str(out))
    im.set_height(d_px * PX)
    return im


def compact(v, settle=True):
    """47 -> '47', 2700 -> '2.7K', 1_700_000 -> '1.7M'. While counting (settle=False) the decimal stays put so the
    number doesn't jitter in width."""
    for div, suffix in ((1e6, "M"), (1e3, "K")):
        if v >= div:
            s = f"{v / div:.1f}"
            if settle and s.endswith(".0"):
                s = s[:-2]
            return s + suffix
    return str(int(round(v)))


class Counter(VGroup):
    """A number that can be set_value()'d; its left edge and baseline stay put."""

    def __init__(self, value, x, y, size_px=STATS_SIZE, color=CHILL_BROWN, suffix=""):
        super().__init__()
        self.final, self.at, self.size_px, self.color, self.suffix = value, (x, y), size_px, color, suffix
        self.set_value(value)

    def set_value(self, v):
        settle = abs(v - self.final) < 0.5
        s = compact(self.final if settle else v, settle) + self.suffix
        self.set_submobjects(list(px_text(s, self.size_px, *self.at, color=self.color)))
        return self


def stat_icon(name, x, y, size_px=22, color=CHILL_BROWN):
    """Outline icon with its left edge at x, sitting on the baseline y."""
    icon = SVGMobject(str(HERE / "icons" / f"{name}.svg"))
    icon.set_fill(opacity=0).set_stroke(color, 1.7 * STROKE_PER_PX)
    icon.set_height(size_px * PX)
    icon.move_to(P(x, y - 0.33 * size_px), aligned_edge=LEFT)
    return icon


def ease_out(t):
    return 1 - (1 - t) ** 3


def at(anim, start, end, total, rate_func=smooth):
    """Run anim during [start, end] of a total-second AnimationGroup."""
    anim.run_time = total
    anim.rate_func = squish_rate_func(rate_func, start / total, end / total)
    return anim


# ----------------------------------------------------------------------------- the card
class QuoteCard(Group):
    def __init__(self, text, name, role="", avatar=None, source="", date="", stats=None, size=None,
                 text_color=CHILL_BROWN, y_center=540, center=True):
        super().__init__()
        # --- pick the size, wrap
        footer_h = (STATS_GAP if stats else 0) + (SOURCE_GAP if (source or date) else 0)
        for s in ([size] if size else TEXT_SIZES):
            lines = wrap(text, s, TEXT_W)
            if CAP * s + (len(lines) - 1) * LEADING * s + footer_h <= MAX_H:
                break
        self.size_px, lead = s, LEADING * s
        self.string = "\n".join(lines)
        top = y_center - (CAP * s + (len(lines) - 1) * lead + footer_h) / 2      # cap top of line 1
        base0 = top + CAP * s

        # --- quote: one VGroup per line, plus flat bookkeeping per glyph
        self.lines, self.glyphs, self.glyph_line, self.line_base, self.paragraph_of_line = VGroup(), [], [], [], []
        para = 0
        for i, line in enumerate(lines):
            if not line:
                para += 1
                continue
            t = px_text(line, s, TEXT_X, base0 + i * lead, color=text_color)
            if len(t) != len(squash(line)):
                raise ValueError(f"glyph count mismatch (ligature?) in line: {line!r}")
            self.lines.add(t)
            self.glyphs += list(t)
            self.glyph_line += [len(self.lines) - 1] * len(t)
            self.line_base.append(base0 + i * lead)
            self.paragraph_of_line.append(para)
        self.squashed = squash(self.string)
        self.text_color = text_color
        last_base = self.line_base[-1]

        # --- who
        self.avatar = circle_avatar(avatar, AVATAR_D) if avatar else None
        y = top
        if self.avatar is not None:
            self.avatar.move_to(P(AVATAR_X + AVATAR_D / 2, y + AVATAR_D / 2))
            y += AVATAR_D + 50
        else:
            y += NAME_SIZE * CAP
        self.name = px_text(name, NAME_SIZE, AVATAR_X - 3, y, weight="SEMIBOLD")
        self.role = px_text(role, ROLE_SIZE, AVATAR_X - 3, y + 29, weight="NORMAL", color=CHILL_BROWN)

        # --- footer
        self.icons, self.counters = VGroup(), VGroup()
        y = last_base
        if stats:
            y += STATS_GAP
            for k, key in enumerate(n for n in STAT_ORDER if n in stats):
                x = TEXT_X + k * STATS_PITCH
                self.icons.add(stat_icon(key, x, y))
                self.counters.add(Counter(stats[key], x + 33, y, suffix=" views" if key == "views" else ""))
        y += SOURCE_GAP
        self.source = px_text("  ·  ".join(p for p in (source, date) if p), SOURCE_SIZE, TEXT_X, y,
                              weight="NORMAL", color=CHILL_BROWN)

        self.add(*([] if self.avatar is None else [self.avatar]), self.name, self.role, self.lines, self.icons,
                 self.counters, self.source)
        # --- center horizontally: equal margins left of the name / avatar and right of the longest line
        if center:
            dx = -self.get_center()[0]
            self.shift(dx * RIGHT)
            for c in self.counters:
                c.at = (c.at[0] + dx / PX, c.at[1])

        self.marks = VGroup()           # marker / underline highlights, kept behind the text
        self.marks.set_z_index(-1)

    # ------------------------------------------------------------------ selecting
    def part(self, phrase=None, paragraph=None, lines=None, occurrence=0):
        """-> list of glyph indices. phrase: text as it appears in the quote (may span lines); paragraph: 0-based;
        lines: an index or (first, last) inclusive, counting only non-blank lines."""
        if phrase is not None:
            want, start = squash(phrase), -1
            for _ in range(occurrence + 1):
                start = self.squashed.find(want, start + 1)
                if start < 0:
                    raise ValueError(f"phrase not in quote: {phrase!r}")
            return list(range(start, start + len(want)))
        if paragraph is not None:
            keep = {i for i, p in enumerate(self.paragraph_of_line) if p == paragraph}
        elif lines is not None:
            a, b = (lines, lines) if isinstance(lines, int) else lines
            keep = set(range(a, b + 1))
        else:
            keep = set(range(len(self.lines)))
        return [i for i, ln in enumerate(self.glyph_line) if ln in keep]

    def _runs(self, idx):
        """Glyph indices grouped per line: [(line, [glyphs...]), ...]."""
        runs = []
        for i in idx:
            if runs and runs[-1][0] == self.glyph_line[i]:
                runs[-1][1].append(self.glyphs[i])
            else:
                runs.append((self.glyph_line[i], [self.glyphs[i]]))
        return runs

    # ------------------------------------------------------------------ moves
    def hide(self, **sel):
        """Make part of the quote invisible (before intro), to type_on() later."""
        for i in self.part(**sel):
            self.glyphs[i].set_fill(opacity=0)
        return self

    def lit(self, phrase=None, color=FRESH_TAN, **sel):
        """Start with part of the quote already in the bright color (before intro)."""
        for i in self.part(phrase=phrase, **sel):
            self.glyphs[i].set_fill(color, 1)
        return self

    def type_on(self, run_time=None, color=None, **sel):
        """Hidden text appears left to right, about 60 characters a second unless run_time is given."""
        idx = self.part(**sel)
        run_time = run_time or max(0.6, len(idx) / 60)
        color = color or self.text_color
        return LaggedStart(*[self.glyphs[i].animate.set_fill(color, 1) for i in idx],
                           lag_ratio=0.12, run_time=run_time, rate_func=linear)

    def highlight(self, phrase=None, style="bright", color=None, run_time=1.0, **sel):
        """style: 'bright' (text goes to tan), 'marker' (yellow swipe behind bright text), 'underline'."""
        idx = self.part(phrase=phrase, **sel)
        brighten = LaggedStart(*[self.glyphs[i].animate.set_fill(color or FRESH_TAN, 1) for i in idx],
                               lag_ratio=1.5 / len(idx), run_time=run_time)
        if style == "bright":
            return brighten
        s, new = self.size_px, VGroup()
        for line, glyphs in self._runs(idx):
            x0 = (VGroup(*glyphs).get_left()[0]) / PX + 960
            x1 = (VGroup(*glyphs).get_right()[0]) / PX + 960
            b = self.line_base[line]
            if style == "marker":
                r = Rectangle(width=(x1 - x0 + 0.3 * s) * PX, height=1.16 * s * PX)
                r.set_fill(YELLOW_HL, 0.22).set_stroke(width=0)
                r.move_to(P((x0 + x1) / 2, b - 0.33 * s))
            else:
                r = Line(P(x0, b + 0.2 * s), P(x1, b + 0.2 * s)).set_stroke(YELLOW_HL, 2.5 * STROKE_PER_PX)
            new.add(r.set_z_index(-1))
        self.marks.add(*new)
        self.add_to_back(self.marks)
        grow = (lambda r: GrowFromEdge(r, LEFT)) if style == "marker" else ShowCreation
        return AnimationGroup(LaggedStart(*[grow(r) for r in new], lag_ratio=0.7, run_time=run_time), brighten)

    def unhighlight(self, run_time=0.8):
        """Everything back to the resting color, marks fade."""
        shown = [g for g in self.glyphs if g.get_fill_opacity() > 0]
        return AnimationGroup(*[g.animate.set_fill(self.text_color, 1) for g in shown],
                              self.marks.animate.set_opacity(0), run_time=run_time)

    def count_up(self, run_time=1.6):
        def update(group, alpha):
            alpha = anim.rate_func(alpha)               # UpdateFromAlphaFunc leaves this to us; at() delays it this way
            for c in group:
                c.set_value(c.final * alpha)
                c.set_fill(opacity=float(np.clip(4 * alpha, 0, 1)))        # set_value makes new digits, so fade here
        anim = UpdateFromAlphaFunc(self.counters, update, run_time=run_time, rate_func=ease_out)
        return anim

    def intro(self, run_time=2.6, who=True):
        """Avatar and name, then the quote line by line, then the footer while the counts tick up. All the beats
        stretch with run_time (they're written for 2.6 s). who=False leaves the avatar, name and role alone, for
        when they're already on screen."""
        T, up = run_time, 10 * PX * UP
        k = T / 2.6

        def beat(anim, start, end, rate_func=smooth):
            return at(anim, start * k, end * k, T, rate_func)

        for c in self.counters:
            c.set_value(0)
        anims = []
        if who and self.avatar is not None:
            self.avatar.scale(0.92).set_opacity(0)
            anims.append(beat(self.avatar.animate.scale(1 / 0.92).set_opacity(1), 0, 0.7))
        if who:
            anims += [beat(FadeIn(self.name, shift=up), 0.15, 0.8), beat(FadeIn(self.role, shift=up), 0.3, 0.95)]
        n = len(self.lines)
        for i, line in enumerate(self.lines):
            t0 = 0.3 + 1.7 * i / max(n - 1, 1)        # last line lands at 2.6, with the counts
            anims.append(beat(FadeIn(line, shift=up), t0, t0 + 0.6))
        anims += [beat(FadeIn(self.icons, lag_ratio=0.3), 1.3, 2.1), beat(FadeIn(self.source), 1.5, 2.2)]
        if len(self.counters):
            anims += [beat(FadeIn(self.counters), 1.3, 1.7), beat(self.count_up(), 1.3, 2.6, rate_func=ease_out)]
        return AnimationGroup(*anims, run_time=T)

    def rest(self):
        """Everything but the avatar, name and role."""
        return Group(self.marks, self.lines, self.icons, self.counters, self.source)

    def outro(self, run_time=0.8):
        return FadeOut(self, run_time=run_time)


# ----------------------------------------------------------------------------- the quotes
ALPOGE = dict(name="Levent Alpöge", role="Mathematician at Anthropic", avatar=ICONS / "alpoge.png")

QUOTE_01 = dict(
    text="""Big, big, big, big props for quasiriemann and no Siegel zeroes (with many other beauties in there), I’m kicking myself for talking all over about it being within reach but not actually having pushed.

There are some sad stories related to their users getting scooped / conflicts of interest (kakeya maximal comes to mind), and obviously we had some of the problems (without commenting on precise rumours).

We should put that aside for today though. It’s obviously the most significant moment in mathematical history.""",
    source="x.com/__alpoge__/status/2107616859595981117", date="Oct 6, 2026",
    stats=dict(replies=47, reposts=189, likes=2700, bookmarks=474, views=245_300), **ALPOGE)

QUOTE_02 = dict(
    text="""“we cannot rule out that de-identified data derived from their usage of our products helped improve our models.”

i mean props to them for straight coming clean.

(so far the proof looks more along the lines of another euler blowup proof we had, off of whose ansatz naming we were making really stupid puns like “smooth criminale”, unlike the much better “ideal fluids explode”, Tristan)

so i’ll now give a bit on my thinking here. i actually woulda been pumped to collaborate on this, there are a lot of people at oai i like (ok, clearly some were indirectly dicks to me because of being part of the whole situation, but im a big boy, i still like them), idgaf about authorship on that step anyway, coulda been me Tristan and every fte at oai for all i care (on that Tristan would disagree:p). but on hearing the loud convo in the hallway, especially the part where a millennium prize was offered if i’d just be removed from the paper, it was kinda clear the die had been cast and things were locked. pretty wacky, unstrategic, and unnecessary, since on my side things were mostly me and claude having a good time yoloing random stuff in the corner rather than anything institutional. i also like the idea of the labs cooperating, and even better on scientific progress. it’s a shame!""",
    source="x.com/__alpoge__/status/2097383870773748190", date="Sep 8, 2026",
    stats=dict(replies=232, reposts=1200, likes=12_000, bookmarks=2100, views=1_700_000), **ALPOGE)


# ----------------------------------------------------------------------------- scenes
class P5(Scene):
    """Whole quote comes in with the last sentence already bright (quotes-01)."""
    INTRO = 3.5

    def construct(self):
        card = QuoteCard(**QUOTE_01).lit("It’s obviously the most significant moment in mathematical history.")
        self.play(card.intro(run_time=self.INTRO))
        self.wait(3.0)
        self.play(card.outro())


class Quote01WriteOn(Scene):
    """Same quote, but the last paragraph is held back and typed on, then marked."""

    def construct(self):
        card = QuoteCard(**QUOTE_01).hide(paragraph=2)
        self.play(card.intro())
        self.wait(0.8)
        self.play(card.type_on(paragraph=2))
        self.wait(0.6)
        self.play(card.highlight("the most significant moment in mathematical history", style="marker"))
        self.wait(2.0)
        self.play(card.outro())


class Quote02(Scene):
    """Long quote: two phrases brighten one after the other (quotes-02)."""

    def construct(self):
        card = QuoteCard(**QUOTE_02)
        self.play(card.intro())
        self.wait(1.0)
        self.play(card.highlight("unstrategic, and unnecessary", run_time=0.8))
        self.wait(1.0)
        self.play(card.highlight("it’s a shame!", style="underline", run_time=0.8))
        self.wait(2.0)
        self.play(card.outro())
