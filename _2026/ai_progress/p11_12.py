"""
P11-12 - FrontierMath Tier 4: OpenAI vs Anthropic over time  (ManimGL)

    manimgl _2026/ai_progress/p11_12.py P11_12

Our version of Epoch AI's plot (epoch.ai/frontiermath/tiers-1-4, Tier 4 (v2), by release date). Data:
data/frontiermath_tier4_v2.csv, filtered from Epoch's benchmarks.csv (CC-BY). Only OpenAI and Anthropic are shown.

Only the models that set a new best for their lab are shown: a dot, a label in the lab's color, and a stepped line
(flat until the next record, then straight up). SHOW_MINOR / SHOW_BARS / STEPS bring back the other models, the
+-1 standard error bars and the diagonal line.

build_plot() makes the finished plot as a dict of named parts (grid, axis labels, per-lab dots / labels / frontier
line). P11_12 draws it on with a date cursor (Trace, GrowingAxis); P11_12_light is the same on a light background
(the DARK / LIGHT theme dicts hold everything that differs); P11_12Still / P11_12StillLight are the finished plots.
Positions are storyboard pixels (1920x1080).
"""
import csv
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, ...)

DATA = HERE / "data" / "frontiermath_tier4_v2.csv"

# ----------------------------------------------------------------------------- look
LABS = {"Anthropic": "#e58f5e", "OpenAI": "#65c8d0"}       # legend order; Anthropic is on screen first
TITLE = "FRONTIERMATH TIER 4"
SUBTITLE = "Research-level math problems solved, by model release date"
CREDIT = "Data: Epoch AI, FrontierMath Tier 4 (v2)"

# plot area (pixels) and data ranges
X0, X1 = 250, 1700
Y0, Y1 = 905, 235                    # y pixel of 0% and of 100%
D0, D1 = date(2025, 1, 1), date(2027, 1, 1)
Y_TICKS = (0, 25, 50, 75, 100)
X_TICKS = [(date(2025, 1, 1), "Jan 2025"), (date(2025, 4, 1), "Apr"), (date(2025, 7, 1), "Jul"),
           (date(2025, 10, 1), "Oct"), (date(2026, 1, 1), "Jan 2026"), (date(2026, 4, 1), "Apr"),
           (date(2026, 7, 1), "Jul"), (date(2026, 10, 1), "Oct"), (date(2027, 1, 1), "Jan 2027")]

SHOW_BARS = False                    # +-1 standard error bars (they read as glitches on the stepped line)
SHOW_MINOR = False                   # also show the models that didn't set a record (small, dim)
STEPS = True                         # frontier line: flat until the next record, then straight up (False = diagonal)
DOT_R, DOT_R_MINOR = 8.5, 5.0        # frontier models / the rest
MINOR_OPACITY = 0.55
BAR_PX, BAR_OPACITY = 1.5, 0.45      # error bars
LINE_PX, LINE_OPACITY = 4.0, 0.8     # frontier line
GRID_PX = 1.0
LABEL_SIZE, TICK_SIZE = 19, 18
RISE_PX = 22                         # how far the date cursor travels while a vertical jump draws
POP_PX = 30                          # ... and while a dot / label / tick label comes in

# Everything that differs between the dark and light versions. build_plot(theme) reads these.
DARK = dict(
    background=None,                 # None = whatever custom_config.yml says
    labs=LABS,
    ink=CHILL_BROWN,                 # title, subtitle, axis labels, credit
    grid=CHILL_BROWN,
    legend_text=FRESH_TAN,           # None = each name in its lab's color
    line_px=LINE_PX, line_opacity=LINE_OPACITY, grid_px=GRID_PX, grid_opacity=0.3, dot_r=DOT_R,
    label_size=LABEL_SIZE, tick_size=TICK_SIZE, legend_size=22,
)
LIGHT = dict(
    background="#FFFFFF", #f4ebd9",
    labs={"Anthropic": "#d73b2f", "OpenAI": "#236c94"},
    ink="#4d443b",
    grid="#948678",
    legend_text=None,
    line_px=5.5, line_opacity=1.0, grid_px=1.75, grid_opacity=0.45, dot_r=10,
    label_size=22, tick_size=20, legend_size=24,
)

# names for rows Epoch leaves blank, and shorter names for labels
NAMES = {"claude-opus-4-1-20250805_32K": "Claude Opus 4.1"}

# label placement for the frontier models: (dx, dy, anchor) in pixels from the dot, anchor = which side of the
# text sits at that point. Anything not listed uses the lab's default.
DEFAULT_LABEL = {"OpenAI": (-13, -13, "right"), "Anthropic": (14, 27, "left")}
LABEL_AT = {
    "o3-mini": (0, -22, "center"),
    "GPT-5.6 Sol": (14, 27, "left"),
    "GPT-6 Astra": (-13, 7, "right"),
    "GPT-6.1 Sol": (0, -20, "center"),
    "Claude Opus 4.1": (-14, 7, "right"),
    "Claude Opus 4.5": (-13, -13, "right"),
    "Claude Fable 5": (-13, -13, "right"),
    "Claude Fable 5.2": (0, -20, "left"),
}


# ----------------------------------------------------------------------------- data
def short(name):
    """'GPT-5.4 Pro (xhigh)' -> 'GPT-5.4 Pro'."""
    return name.split(" (")[0].strip()


def load():
    """-> {lab: [dict(name, date, score, se, frontier), ...] sorted by date}. frontier = set a new best for the lab
    (the best model of a day counts once; ties with an earlier model don't)."""
    out = {lab: [] for lab in LABS}
    with open(DATA, newline="") as f:
        for r in csv.DictReader(f):
            if r["organization"] in out:
                out[r["organization"]].append(dict(
                    name=short(r["display_name"] or NAMES.get(r["model"], r["model"])),
                    date=date.fromisoformat(r["release_date"]), score=100 * float(r["score"]),
                    se=100 * float(r["stderr"]), frontier=False))
    for rows in out.values():
        rows.sort(key=lambda m: (m["date"], m["score"]))
        best = -1.0
        for i, m in enumerate(rows):
            last_of_day = i == len(rows) - 1 or rows[i + 1]["date"] != m["date"]
            if last_of_day and m["score"] > best:
                m["frontier"], best = True, m["score"]
    return out


# ----------------------------------------------------------------------------- drawing
def X(d):
    return X0 + (X1 - X0) * (d - D0).days / (D1 - D0).days


def Y(score):
    return Y0 + (Y1 - Y0) * score / 100


def text_at(string, size, x, y, anchor="left", **kw):
    """px_text with its left / center / right at x (baseline at y)."""
    t = px_text(string, size, x, y, **kw)
    if anchor != "left":
        t.shift((t.get_width() + 0.0) * LEFT * (1 if anchor == "right" else 0.5))
    return t


def build_plot(theme=DARK):
    """-> dict of the plot's parts, in the theme's colors and weights."""
    T = theme
    ink, tick_size, grid_w = T["ink"], T["tick_size"], T["grid_px"] * STROKE_PER_PX
    parts = {}
    grid, y_labels = VGroup(), VGroup()
    for v in Y_TICKS:
        line = Line(P(X0, Y(v)), P(X1, Y(v))).set_stroke(T["grid"], grid_w, 0.9 if v == 0 else T["grid_opacity"])
        grid.add(line)
        y_labels.add(text_at(f"{v}%", tick_size, X0 - 16, Y(v) + 0.36 * tick_size, "right", color=ink))
    x_ticks, x_labels = VGroup(), VGroup()
    for d, s in X_TICKS:
        x_ticks.add(Line(P(X(d), Y0), P(X(d), Y0 + 8)).set_stroke(T["grid"], grid_w, 0.9))
        x_labels.add(text_at(s, tick_size, X(d), Y0 + 18 + tick_size, "center", color=ink))
    parts.update(grid=grid, y_labels=y_labels, x_ticks=x_ticks, x_labels=x_labels)

    parts["title"] = px_text(TITLE, 42, X0, 108, weight="BOLD", color=ink)
    parts["subtitle"] = px_text(SUBTITLE, 22, X0, 150, color=ink)
    parts["credit"] = text_at(CREDIT, 16, X1, 1010, "right", weight="NORMAL", color=ink)

    legend = VGroup()
    for k, (lab, color) in enumerate(T["labs"].items()):
        y = Y(100) + 34 + (T["legend_size"] + 12) * k
        dot = Circle(radius=T["dot_r"] * PX).set_fill(color, 1).set_stroke(width=0)
        dot.move_to(P(X0 + 34, y - 0.33 * T["legend_size"]))
        name = px_text(lab, T["legend_size"], X0 + 54, y, weight="SEMIBOLD", color=T["legend_text"] or color)
        legend.add(VGroup(dot, name))
    parts["legend"] = legend

    data = load()
    with open(DATA, newline="") as f:                 # the lines run flat out to the newest model Epoch has run
        end = max(date.fromisoformat(r["release_date"]) for r in csv.DictReader(f))
    for lab, rows in data.items():
        color = T["labs"][lab]
        minor, bars, dots, labels, pts, verts = VGroup(), VGroup(), VGroup(), VGroup(), [], []
        for m in rows:
            c = (X(m["date"]), Y(m["score"]))
            if not (m["frontier"] or SHOW_MINOR):
                continue
            if SHOW_BARS and m["se"] > 0:
                top, bottom = Y(min(m["score"] + m["se"], 100)), Y(max(m["score"] - m["se"], 0))
                bar = Line(P(c[0], top), P(c[0], bottom))
                bar.set_stroke(color, BAR_PX * STROKE_PER_PX, BAR_OPACITY * (1 if m["frontier"] else 0.5))
                bars.add(bar)
            if not m["frontier"]:
                minor.add(Circle(radius=DOT_R_MINOR * PX).set_fill(color, MINOR_OPACITY).set_stroke(width=0)
                          .move_to(P(*c)))
                continue
            dots.add(Circle(radius=T["dot_r"] * PX).set_fill(color, 1).set_stroke(width=0).move_to(P(*c)))
            dx, dy, anchor = LABEL_AT.get(m["name"], DEFAULT_LABEL[lab])
            k = T["label_size"] / LABEL_SIZE                    # bigger labels sit a little further from the dot
            dx, dy = k * dx + np.sign(dx) * (T["dot_r"] - DOT_R), k * dy
            labels.add(text_at(m["name"], T["label_size"], c[0] + dx, c[1] + dy, anchor, color=color))
            day = (m["date"] - D0).days
            if STEPS and pts:
                pts.append(np.array([P(*c)[0], pts[-1][1], 0.0]))       # flat, then up
                verts.append((day, verts[-1][1]))
            pts.append(P(*c))
            verts.append((day, m["score"]))
        if STEPS:
            pts.append(np.array([P(X(end), 0)[0], pts[-1][1], 0.0]))
            verts.append(((end - D0).days, verts[-1][1]))
        line = VMobject().set_points_as_corners(pts).set_stroke(color, T["line_px"] * STROKE_PER_PX, T["line_opacity"])
        parts[lab] = dict(line=line, bars=bars, minor=minor, dots=dots, labels=labels, verts=verts)
    return parts


def everything(parts):
    """All the parts, back to front."""
    g = VGroup(parts["grid"], parts["x_ticks"], parts["y_labels"], parts["x_labels"], parts["title"],
               parts["subtitle"], parts["credit"], parts["legend"])
    for key in ("bars", "minor", "line", "dots", "labels"):
        g.add(*[parts[lab][key] for lab in LABS])
    return g


# ----------------------------------------------------------------------------- drawing it on
# The animated plot works in days since D0. Two things can change: the date at the right edge of the plot (`right`,
# so the x scale can compress as more time comes into view) and a "date cursor" per piece: everything up to the
# cursor is on screen. build_plot()'s layout is the plot with right = D1.
FULL = (D1 - D0).days


def days(d):
    return (d - D0).days


def x_of(day, right):
    return X0 + (X1 - X0) * day / right


def ramp(cursor, start, length):
    return float(smooth(float(np.clip((cursor - start) / length, 0, 1))))


class Trace:
    """One lab's frontier (line + dots + labels), shown up to a date cursor at a given x scale with
    show(cursor, right). The line follows the cursor along the flats; each vertical jump draws over the next RISE_PX
    of cursor travel and the flat after it catches up, so nothing pops. A dot and its label come in when the line
    reaches them. Labels keep their pixel offset from their dot at every scale."""

    def __init__(self, part):
        self.line, self.dots, self.labels = part["line"], part["dots"], part["labels"]
        self.verts = part["verts"]                                   # (day, score) corners of the line
        self.dot_bases = [d.copy() for d in self.dots]
        self.offsets = [lab.get_center() - d.get_center() for lab, d in zip(self.labels, self.dots)]
        self.dot_verts = [self.verts[0]] + [b for a, b in zip(self.verts, self.verts[1:])
                                            if (a[0] == b[0]) == STEPS]

    def show(self, cursor, right=FULL):
        per_px = right / (X1 - X0)                                   # days per pixel
        rise, pop = RISE_PX * per_px, POP_PX * per_px
        point = lambda v: P(x_of(v[0], right), Y(v[1]))             # noqa: E731
        corners, appear, lead = [point(self.verts[0])], [self.verts[0][0]], 0.0
        drawing = True
        for i, (a, b) in enumerate(zip(self.verts, self.verts[1:])):
            if a[0] == b[0]:                                         # a jump: takes `lead` days of cursor travel
                run = self.verts[i + 2][0] - b[0] if i + 2 < len(self.verts) else 0.0
                lead = min(rise, 0.5 * run)
                c0, c1 = a[0], a[0] + lead
                appear.append(c1)
            else:
                c0, c1 = a[0] + lead, b[0]
                if not STEPS:
                    appear.append(c1)
                lead = 0.0
            if drawing and cursor > c0:
                f = 1.0 if c1 <= c0 else min(1.0, (cursor - c0) / (c1 - c0))
                corners.append(point(a) + f * (point(b) - point(a)))
                drawing = f >= 1
            else:
                drawing = False
        if len(corners) == 1:
            corners.append(corners[0])
        self.line.set_points_as_corners(corners)
        for dot, base, label, offset, v, c0 in zip(self.dots, self.dot_bases, self.labels, self.offsets,
                                                   self.dot_verts, appear):
            f = ramp(cursor, c0, pop)
            dot.become(base.copy().scale(max(f, 1e-3)).set_fill(opacity=1 if f > 0 else 0).move_to(point(v)))
            label.move_to(point(v) + offset).set_fill(opacity=f)
        return self

    def group(self):
        return VGroup(self.line, self.dots, self.labels)


class GrowingAxis:
    """Gridlines, x ticks and x tick labels, shown up to a date cursor at a given x scale with show(cursor, right)."""

    def __init__(self, parts):
        self.grid, self.ticks, self.labels = parts["grid"], parts["x_ticks"], parts["x_labels"]
        self.tick_days = [days(d) for d, _ in X_TICKS]
        self.tick_opacity = [float(t.get_stroke_opacity()) for t in self.ticks]

    def show(self, cursor, right=FULL):
        pop = POP_PX * right / (X1 - X0)
        edge = x_of(float(np.clip(cursor, 0.01, right)), right)
        for line, v in zip(self.grid, Y_TICKS):
            line.put_start_and_end_on(P(X0, Y(v)), P(edge, Y(v)))
        for tick, label, day, op in zip(self.ticks, self.labels, self.tick_days, self.tick_opacity):
            f = ramp(cursor, day - pop, pop)
            x = x_of(day, right)
            tick.put_start_and_end_on(P(x, Y0), P(x, Y0 + 8)).set_stroke(opacity=op * f)
            label.set_x(P(x, 0)[0]).set_fill(opacity=f)
        return self

    def group(self):
        return VGroup(self.grid, self.ticks, self.labels)


# ----------------------------------------------------------------------------- scenes
class P11_12Still(Scene):
    """The finished plot, not animated."""

    def construct(self):
        self.add(everything(build_plot()))
        self.wait(3)


class P11_12(Scene):
    """P11: the plot draws on. First only Claude models, through SPLIT, with that stretch of time filling the full
    width. Pause. Then the x axis runs on to the end of the data: the plot compresses to make room, Claude's line
    continues at the right edge, and OpenAI's line draws on from the start."""
    THEME = DARK
    SPLIT = date(2026, 1, 1)
    FRAME_IN = 1.0            # title, y labels, legend entry
    CLAUDE_TO_SPLIT = 4.0
    HOLD_AT_SPLIT = 3.0
    EXPAND = 9.0              # axis SPLIT -> the end, the rest of Claude, all of OpenAI
    END_HOLD = 5.0

    def construct(self):
        parts = build_plot(self.THEME)
        axis = GrowingAxis(parts)
        claude, openai = Trace(parts["Anthropic"]), Trace(parts["OpenAI"])
        legend_claude, legend_openai = parts["legend"]
        split = days(self.SPLIT)
        openai_end = openai.verts[-1][0]

        # first: the date cursor, 0 -> split (starting a little early so Jan 2025 fades in instead of popping)
        # then: how far the plot has expanded, 0 -> 1
        first = ValueTracker(-POP_PX * split / (X1 - X0))
        expand = ValueTracker(0)

        def show(_):
            e = expand.get_value()
            right = split + e * (FULL - split)
            cursor = first.get_value() + (right - split)        # the newest date on screen
            axis.show(cursor, right)
            claude.show(cursor, right)
            openai.show(e * openai_end, right)                  # OpenAI sweeps its whole history while e goes 0 -> 1

        plot = VGroup(axis.group(), openai.group(), claude.group())
        plot.add_updater(show)
        self.add(plot)

        # ---------------------------------------------------------------- frame
        self.play(
            FadeIn(parts["title"]), FadeIn(parts["subtitle"]), FadeIn(parts["credit"]),
            LaggedStart(*[FadeIn(lab) for lab in parts["y_labels"]], lag_ratio=0.15),
            FadeIn(legend_claude), run_time=self.FRAME_IN,
        )

        # ---------------------------------------------------------------- Claude through SPLIT, full width
        self.play(first.animate.set_value(split), run_time=self.CLAUDE_TO_SPLIT)
        self.wait(self.HOLD_AT_SPLIT)

        # ---------------------------------------------------------------- expand: the rest of Claude + all of OpenAI
        self.play(FadeIn(legend_openai, rate_func=squish_rate_func(smooth, 0, 0.1)),
                  expand.animate.set_value(1), run_time=self.EXPAND)
        self.wait(self.END_HOLD)


class P11_12_light(P11_12):
    """The same animation on a light background: LIGHT theme (bolder lines, bigger labels, legend names in the
    labs' colors)."""
    THEME = LIGHT
    default_camera_config = dict(background_color=LIGHT["background"])


class P11_12StillLight(Scene):
    """The finished light plot, not animated (for checking label placement)."""
    default_camera_config = dict(background_color=LIGHT["background"])

    def construct(self):
        self.add(everything(build_plot(LIGHT)))
        self.wait(1)
