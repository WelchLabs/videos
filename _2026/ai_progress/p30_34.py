"""
P30-34 - benchmark results over time: SQuAD to HLE-Diamond  (ManimGL)

    manimgl _2026/ai_progress/p30_34.py P30_34
    manimgl _2026/ai_progress/p30_34.py P30_34Still     # the finished plot, not animated

Our version of Figure 1 in AI_benchmarks_over_time_report.pdf: the best score to date on each benchmark, as step
lines. Only the models that set a new best are shown. Data: data/benchmarks_over_time.csv (every row of the Results
sheet of AI_benchmark_results_over_time.xlsx; frontier = its sets_new_best column).

  beat 1  axes fade in, then time sweeps slowly from 2016 to the end of 2026 and every curve draws itself on as the
          sweep reaches it, its name coming in with its first point
  beat 2  everything but GLUE dims, and a callout hanging off the GLUE curve writes out an example question
  beat 3  the highlight moves to MMLU, with a multiple-choice question (Figure 16 of the MMLU paper); pause, then the
          right answer lights up
  beat 4  the highlight moves to HLE, with a question about an inscription (picture + text, no answer shown)
  beat 5  all the curves come back and the score axis stretches until 85-100% fills the plot (HLE and HLE-Diamond drop
          out of the bottom); names move to the right edge
  beat 6  a dotted line runs on from where each levelled-off curve ends (PLATEAUS), with its best score. GPQA Diamond
          and FrontierMath were still setting records in Nov 2026, so they dim instead
  beat 7  the dotted lines clear and the axis zooms back out to the original plot

To add a benchmark: add its rows to the csv and a line to BENCHMARKS. Positions are storyboard pixels (1920x1080).
"""
import csv
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, ...)

DATA = HERE / "data" / "benchmarks_over_time.csv"
BACKGROUND = "#03191b"

# name: color, label = (dx, dy, anchor): the name's left / right end and baseline, in pixels from the curve's first
# point. It comes in with that point. label_at="end": measured from, and comes in with, the last point instead.
BENCHMARKS = {                                                  # back to front
    "SQuAD 1.1": dict(color="#b7a5f0", label=(-12, 41, "left")),
    "SQuAD 2.0": dict(color="#8468dc", label=(-16, 12, "right")),
    "GLUE": dict(color="#5b9be0", label=(-16, 9, "right")),
    "SuperGLUE": dict(color="#a3d5f2", label=(-12, 42, "left")),
    "MMLU": dict(color="#5fc492", label=(-16, 9, "right")),
    "GPQA Diamond": dict(color="#e4505c", label=(-12, 41, "left")),
    "MMLU-Pro": dict(color=YELLOW_HL, label=(-17, 9, "right")),
    "FrontierMath": dict(color=FRESH_TAN, label=(-28, 10, "right")),
    "HLE": dict(color="#ee7d45", label=(-17, -2, "right")),
    "HLE-Diamond": dict(color="#dd94cc", label=(18, 10, "left"), label_at="end"),
}

# plot area (pixels) and data ranges
X0, X1 = 175, 1685                  # room on the right for HLE-Diamond's name
Y0, Y1 = 945, 105                    # y pixel of 0% and of 100%
D0, D1 = date(2016, 1, 1), date(2027, 1, 1)
Y_TICKS = (0, 20, 40, 60, 80, 100)
YEARS = range(2016, 2028)
X_TITLE, Y_TITLE = "Model release date", "Benchmark score"

LINE_PX, DOT_R = 5.0, 7.0
GRID_PX, GRID_OPACITY = 1.25, 0.28
LABEL_SIZE, TICK_SIZE, AXIS_TITLE_SIZE = 27, 21, 21


# the zoomed view (beats 5, 6): the plot shows ZOOM_LO% to 100%
ZOOM_LO = 85
ZOOM_TICKS = (85, 90, 95)
PLATEAUS = ("SQuAD 1.1", "SQuAD 2.0", "GLUE", "SuperGLUE", "MMLU", "MMLU-Pro")     # the order they're drawn in
END_SIZE, END_X, END_VALUE_X = 22, X1 + 14, X1 + 148     # names and best scores at the right edge
END_Y = {"GPQA Diamond": 284, "SQuAD 1.1": 346, "FrontierMath": 379, "SQuAD 2.0": 486,          # middle of each name;
         "MMLU": 543, "GLUE": 575, "SuperGLUE": 607, "MMLU-Pro": 639}                          # the last four are spread
DASH, DASH_PERIOD = 8, 14


# ----------------------------------------------------------------------------- data
def load():
    """-> {benchmark: [(date, score, model), ...]}, the record-setting results in order."""
    out = {name: [] for name in BENCHMARKS}
    with open(DATA, newline="") as f:
        for r in csv.DictReader(f):
            if r["benchmark"] in out and r["frontier"] == "True":
                out[r["benchmark"]].append((date.fromisoformat(r["date"]), float(r["score"]), r["model"]))
    return {name: sorted(rows) for name, rows in out.items()}


def X(d):
    return X0 + (X1 - X0) * (d - D0).days / (D1 - D0).days


def Y(score, lo=0.0):
    """lo: the score at the bottom of the plot (100% is always at the top)."""
    return Y0 + (Y1 - Y0) * (score - lo) / (100 - lo)


# ----------------------------------------------------------------------------- pieces
def text_at(string, size, x, y, anchor="left", **kw):
    """px_text with its left / center / right at x (baseline at y)."""
    t = px_text(string, size, x, y, **kw)
    if anchor != "left":
        t.shift(t.get_width() * LEFT * (1 if anchor == "right" else 0.5))
    return t


def build_axes():
    """-> dict of VGroups: grid (first line is the x axis), ticks, y_labels, x_labels, titles."""
    w = GRID_PX * STROKE_PER_PX
    grid, ticks, y_labels, x_labels = VGroup(), VGroup(), VGroup(), VGroup()
    for v in Y_TICKS:
        grid.add(Line(P(X0, Y(v)), P(X1, Y(v))).set_stroke(CHILL_BROWN, w, 0.9 if v == 0 else GRID_OPACITY))
        y_labels.add(text_at(f"{v}%", TICK_SIZE, X0 - 18, Y(v) + 0.36 * TICK_SIZE, "right", color=CHILL_BROWN))
    for year in YEARS:
        x = X(date(year, 1, 1))
        ticks.add(Line(P(x, Y0), P(x, Y0 + 9)).set_stroke(CHILL_BROWN, w, 0.9))
        x_labels.add(text_at(str(year), TICK_SIZE, x, Y0 + 20 + TICK_SIZE, "center", color=CHILL_BROWN))
    y_title = text_at(Y_TITLE, AXIS_TITLE_SIZE, 0, 0, "center", color=CHILL_BROWN)
    y_title.rotate(90 * DEGREES).move_to(P(80, (Y0 + Y1) / 2))
    titles = VGroup(text_at(X_TITLE, AXIS_TITLE_SIZE, (X0 + X1) / 2, 1034, "center", color=CHILL_BROWN), y_title)
    return dict(grid=grid, ticks=ticks, y_labels=y_labels, x_labels=x_labels, titles=titles)


class Curve:
    """One benchmark: .line (flat until the next record, then straight up), .dots, .label. They start out finished;
    show(cursor) draws them as far as the sweep has got. cursor is the x pixel the sweep has reached.

    The pen keeps up with the sweep along the flats but climbs at a limited speed (CLIMB pixels up for each pixel of
    sweep), so jumps that are days apart in the data still read as a climb. It lags the sweep while it climbs and
    makes that up on the next flat (at up to CATCH_UP times the sweep's speed). .done is the cursor at which the pen
    reaches the last point."""
    CLIMB, CATCH_UP = 3.2, 4.0
    POP = 14                                  # pixels of sweep over which a dot comes in
    LABEL_IN = 45                             # ... and the name

    def __init__(self, name, rows):
        self.name, self.rows = name, rows
        spec = BENCHMARKS[name]
        pts = [(X(d), Y(s)) for d, s, _ in rows]
        # corners of the line, and the cursor at which the pen gets to each
        self.corners, self.when, self.dot_when = [pts[0]], [pts[0][0]], [pts[0][0]]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            t = self.when[-1]
            if xb > xa:
                t = max(xb, t + (xb - xa) / self.CATCH_UP)
                self.corners.append((xb, ya))
                self.when.append(t)
            t += (ya - yb) / self.CLIMB
            self.corners.append((xb, yb))
            self.when.append(t)
            self.dot_when.append(t)
        self.label_when = self.dot_when[-1] if spec.get("label_at") == "end" else self.dot_when[0]
        self.done = max(self.when[-1] + self.POP, self.label_when + self.LABEL_IN)
        self.line = VMobject().set_points_as_corners([P(*c) for c in self.corners])
        self.line.set_fill(opacity=0).set_stroke(spec["color"], LINE_PX * STROKE_PER_PX)
        self.dots = VGroup(*[Circle(radius=DOT_R * PX).set_fill(spec["color"], 1).set_stroke(width=0).move_to(P(*p))
                             for p in pts])
        self.dot_bases = [d.copy() for d in self.dots]
        dx, dy, anchor = spec["label"]
        x, y = pts[-1] if spec.get("label_at") == "end" else pts[0]
        self.label = text_at(name, LABEL_SIZE, x + dx, y + dy, anchor, weight="SEMIBOLD", color=spec["color"])

    def show(self, cursor):
        drawn = [P(*self.corners[0])]
        for a, b, t0, t1 in zip(self.corners, self.corners[1:], self.when, self.when[1:]):
            if cursor <= t0:
                break
            f = min(1.0, (cursor - t0) / (t1 - t0))
            drawn.append(P(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        started = len(drawn) > 1
        self.line.set_points_as_corners(drawn if started else drawn * 2).set_stroke(opacity=float(started))
        for dot, base, t in zip(self.dots, self.dot_bases, self.dot_when):
            f = float(np.clip((cursor - t) / self.POP, 0, 1))
            dot.become(base.copy().scale(max(ease_out(f), 1e-3)).set_fill(opacity=float(f > 0)))
        self.label.set_fill(opacity=float(smooth(np.clip((cursor - self.label_when) / self.LABEL_IN, 0, 1))))
        return self


class Zoom:
    """Stretches the score axis: show(e) for e = 0 (0-100%) to 1 (ZOOM_LO-100%). Whatever falls below the bottom of
    the plot is cut off there. Line weights, dots and text keep their size. The x axis stays where it is."""

    def __init__(self, axes, curves):
        self.axes, self.curves = axes, curves
        self.label_homes = {name: c.label.copy() for name, c in curves.items()}
        self.old_labels = [m.copy() for m in axes["y_labels"]]
        w = GRID_PX * STROKE_PER_PX
        self.new_grid = VGroup(*[Line(P(X0, Y0), P(X1, Y0)).set_stroke(CHILL_BROWN, w, 0) for _ in ZOOM_TICKS])
        self.new_homes = [text_at(f"{v}%", TICK_SIZE, X0 - 18, Y0 + 0.36 * TICK_SIZE, "right", color=CHILL_BROWN)
                          for v in ZOOM_TICKS]
        self.new_labels = VGroup(*[m.copy().set_fill(opacity=0) for m in self.new_homes])

    def show(self, e):
        lo = 100 - 100 * ((100 - ZOOM_LO) / 100) ** e           # constant zoom speed: the span shrinks geometrically
        # --- gridlines and their labels. The first gridline is the x axis and doesn't move.
        for k, v in enumerate(Y_TICKS):
            y = Y(v, lo)
            f = float(np.clip((Y0 - y) / 60, 0, 1)) if k else float(np.clip(1 - e / 0.1, 0, 1))
            if k:
                self.axes["grid"][k].move_to(P((X0 + X1) / 2, min(y, Y0))).set_stroke(opacity=GRID_OPACITY * f)
            home = self.old_labels[k]
            self.axes["y_labels"][k].move_to(home.get_center() + (Y(v) - min(y, Y0)) * PX * UP).set_fill(opacity=f)
        f = float(smooth(np.clip((e - 0.6) / 0.4, 0, 1)))
        for v, line, label, home in zip(ZOOM_TICKS, self.new_grid, self.new_labels, self.new_homes):
            y = Y(v, lo)
            line.move_to(P((X0 + X1) / 2, y)).set_stroke(opacity=GRID_OPACITY * f * (y < Y0 - 1))
            label.move_to(home.get_center() + (Y0 - y) * PX * UP).set_fill(opacity=f)
        # --- curves
        for name, c in self.curves.items():
            corners = [(x, Y(100 * (Y0 - y) / (Y0 - Y1), lo)) for x, y in c.corners]
            inside = [q for q in corners if q[1] <= Y0]
            if inside and len(inside) < len(corners):           # cut the climb that crosses the bottom edge
                inside.insert(0, (inside[0][0], Y0))
            visible = len(inside) > 1
            c.line.set_points_as_corners([P(*q) for q in inside] if visible else [P(X0, Y0)] * 2)
            c.line.set_stroke(opacity=float(visible))
            for dot, base, (_, score, _) in zip(c.dots, c.dot_bases, c.rows):
                y = Y(score, lo)
                dot.become(base.copy().set_y(P(0, y)[1]).set_fill(opacity=float(np.clip((Y0 - y) / 10, 0, 1))))
            score = c.rows[-1 if BENCHMARKS[name].get("label_at") == "end" else 0][1]
            room, y = Y0 - Y(score), Y(score, lo)               # the name leaves with the point it's attached to
            c.label.move_to(self.label_homes[name].get_center() + (Y(score) - y) * PX * UP)
            c.label.set_fill(opacity=float(np.clip((Y0 - y) / min(80, 0.95 * room), 0, 1)))


def end_name(name):
    """The benchmark's name at the right edge, for the zoomed view."""
    return px_text(name, END_SIZE, END_X, END_Y[name] + 0.36 * END_SIZE, weight="SEMIBOLD", color=BENCHMARKS[name]["color"])


def plateau(curve):
    """-> (dashes, value): the dotted line from the curve's last point to the right edge of the zoomed plot, and the
    best score at the end of it. GLUE and SuperGLUE stop at the same score, so they take turns along one line."""
    color, (x, _) = BENCHMARKS[curve.name]["color"], curve.corners[-1]
    score = curve.rows[-1][1]
    y = Y(score, ZOOM_LO)
    period, phase = {"GLUE": (2, 0), "SuperGLUE": (2, 1)}.get(curve.name, (1, 0))
    dashes = VGroup()
    for k in range(int(X1 // DASH_PERIOD) + 1):
        a = k * DASH_PERIOD
        if k % period == phase and a > x + DOT_R + 3 and a + DASH <= X1:
            dashes.add(Line(P(a, y), P(a + DASH, y)).set_stroke(color, 3.5 * STROKE_PER_PX))
    value = px_text(f"{score:.1f}%", END_SIZE, END_VALUE_X, END_Y[curve.name] + 0.36 * END_SIZE, weight="SEMIBOLD",
                    color=color)
    return dashes, value


def build_plot():
    """-> (axes dict, {benchmark: Curve})."""
    return build_axes(), {name: Curve(name, rows) for name, rows in load().items()}


def layers(curves):
    """All lines, then all dots, then all names, so no line covers another curve's dots."""
    return [getattr(c, part) for part in ("line", "dots", "label") for c in curves.values()]


def fix_translit(line, string):
    """Open Sans has no glyphs for the half rings and H-with-dot of Semitic transliteration. string is the line as
    typed, with c = left half ring, ) = right half ring, H = H with a dot below; this turns the line's glyphs into
    them: raised small c's, and H's with a period under them."""
    for glyph, ch in zip(line, squash(string)):
        if ch in "c)":
            ring = px_text("c", 100, 0, 0).set_fill(glyph.get_fill_color(), 1)[0]
            ring.set_height(0.48 * line[0].get_height())
            if ch == ")":
                ring.flip(UP)
            ring.move_to([glyph.get_center()[0], line[0].get_top()[1], 0], aligned_edge=UP)
            glyph.become(ring)
        elif ch == "H":
            h = glyph.get_height()
            dot = Circle(radius=0.085 * h).set_fill(glyph.get_fill_color(), 1).set_stroke(width=0)
            glyph.append_vectorized_mobject(dot.move_to(glyph.get_bottom() + 0.2 * h * DOWN))
    return line


class Callout:
    """A box with a few lines of text, tied to a curve's first point by a thin line in the curve's color.
    x, y: the box's top left corner (pixels). The connector drops straight from the point to the top of the box.
    A line is a string, or (string, indent, extra space above) in pixels. w: box width (default: fits the text).
    picture: an image that fills the box's width, above the text. stem="label": the connector runs level from the left
    end of the curve's name to the right side of the box instead."""
    PAD_X, PAD_Y = 34, 32
    BOX_FILL = "#0b2a2c"

    def __init__(self, curve, lines, x, y, size=30, leading=46, w=None, picture=None, stem="point"):
        self.color = color = BENCHMARKS[curve.name]["color"]
        top = y + self.PAD_Y
        self.picture = None
        if picture:
            self.picture = ImageMobject(str(picture)).set_width((w - 2 * self.PAD_X) * PX)
            self.picture.move_to(P(x + w / 2, top), aligned_edge=UP)
            top += self.picture.get_height() / PX + 23
        base = top + CAP * size
        self.lines = VGroup()
        for k, line in enumerate(lines):
            string, indent, space = (line, 0, 0) if isinstance(line, str) else line
            base += (leading if k else 0) + space
            self.lines.add(px_text(string, size, x + self.PAD_X + indent, base))
        w = w or self.lines.get_width() / PX + 2 * self.PAD_X
        h = base + self.PAD_Y - y
        self.box = RoundedRectangle(width=w * PX, height=h * PX, corner_radius=12 * PX).move_to(P(x + w / 2, y + h / 2))
        self.box.set_fill(self.BOX_FILL, 1).set_stroke(color, 2.5 * STROKE_PER_PX)
        px, py = curve.corners[0]
        ends = P(px, py + DOT_R), P(px, y)
        if stem == "label":
            start = curve.label.get_left() + 12 * PX * LEFT
            ends = start, np.array([P(x + w, 0)[0], start[1], 0.0])
        self.stem = Line(*ends).set_stroke(color, 2.5 * STROKE_PER_PX)

    def intro(self, box_in, write):
        """The connector drops and the box fades in over box_in seconds, then the text writes on over write seconds."""
        total = box_in + write
        glyphs = [g for line in self.lines for g in line]
        step = (write - 0.25) / len(glyphs)
        return [at(ShowCreation(self.stem), 0, 0.5 * box_in, total),
                at(FadeIn(self.box, shift=8 * PX * DOWN), 0.35 * box_in, box_in, total),
                *([at(FadeIn(self.picture), 0.8 * box_in, box_in + 0.6, total)] if self.picture is not None else []),
                *[at(FadeIn(g), box_in + k * step, box_in + k * step + 0.25, total) for k, g in enumerate(glyphs)]]

    def answer(self, which):
        """The lines in which (indices) go to the curve's color, the rest step back; the first line (the question)
        stays as it is."""
        return [line.animate.set_fill(self.color if k in which else CHILL_BROWN)
                for k, line in enumerate(self.lines) if k]

    def group(self):
        return Group(self.stem, self.box, *([] if self.picture is None else [self.picture]), self.lines)


# ----------------------------------------------------------------------------- scenes
class P30_34Still(Scene):
    """The finished main plot, not animated."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        axes, curves = build_plot()
        self.add(*axes.values(), *layers(curves))
        self.wait(1)


class P30_34(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    AXES_IN = 2.5
    SWEEP = 26.0              # the whole plot drawing on, 2016 -> the last point
    HOLD_PLOT = 3.0
    DIM, DIM_OPACITY = 1.0, 0.16        # the other curves stepping back
    BOX_IN, WRITE = 0.9, 2.6            # a callout: connector + box, then its text
    HOLD_GLUE = 5.0
    WRITE_MMLU = 6.0
    HOLD_QUESTION = 4.0                 # MMLU question and options up, before the answer
    ANSWER_IN = 0.8
    HOLD_ANSWER = 4.0
    BOX_IN_HLE, WRITE_HLE = 1.4, 5.0
    HOLD_HLE = 5.0
    ALL_BACK = 1.0                      # callout out, every curve back to full brightness
    HOLD_ALL = 1.5
    ZOOM = 4.0
    HOLD_ZOOM = 2.0
    PLATEAU_ONE, PLATEAU_STEP = 1.2, 0.8        # one dotted line drawing; from one starting to the next
    STILL_CLIMBING = 0.3                # opacity of GPQA Diamond and FrontierMath once the dotted lines draw
    HOLD_PLATEAUS = 6.0
    CLEAR = 0.9                         # dotted lines out, the dimmed curves back
    ZOOM_OUT = 4.0
    END_HOLD = 20.0

    def construct(self):
        axes, curves = build_plot()

        # ---------------------------------------------------------------- beat 1: axes, then the sweep
        self.wait(0.5)
        self.play(
            LaggedStart(*[ShowCreation(g) for g in axes["grid"]], lag_ratio=0.12),
            LaggedStart(*[FadeIn(t) for t in axes["y_labels"]], lag_ratio=0.12),
            LaggedStart(*[FadeIn(VGroup(a, b)) for a, b in zip(axes["ticks"], axes["x_labels"])], lag_ratio=0.1),
            FadeIn(axes["titles"]), run_time=self.AXES_IN,
        )
        cursor = ValueTracker(X0)
        for c in curves.values():
            c.show(X0)
            c.line.add_updater(lambda m, c=c: c.show(cursor.get_value()))       # moves the dots and name as well
        self.add(*layers(curves))
        end = max(c.done for c in curves.values())
        self.play(cursor.animate.set_value(end), run_time=self.SWEEP, rate_func=linear)
        for c in curves.values():
            c.line.clear_updaters()
            c.show(end)
        self.wait(self.HOLD_PLOT)

        # ---------------------------------------------------------------- beat 2: GLUE
        self.focus(curves, "GLUE")
        glue = Callout(curves["GLUE"], ["Steve Jobs co-founded Apple in 1976.",
                                        "Does it follow that Apple was started in the 1970s?"], 300, 620)
        self.play(*glue.intro(self.BOX_IN, self.WRITE), run_time=self.BOX_IN + self.WRITE)
        self.wait(self.HOLD_GLUE)

        # ---------------------------------------------------------------- beat 3: MMLU
        self.focus(curves, "MMLU", FadeOut(glue.group(), rate_func=squish_rate_func(smooth, 0, 0.6)))
        indent = 40                                             # continues a line under its text, past the "(C) "
        mmlu = Callout(curves["MMLU"], [
            "Why isn’t there a planet where the asteroid belt is located?",
            ("(A) A planet once formed here but it was broken apart by a catastrophic collision.", 0, 10),
            "(B) There was not enough material in this part of the solar nebula to form a planet.",
            "(C) There was too much rocky material to form a terrestrial planet but not enough",
            ("gaseous material to form a jovian planet.", indent, 0),
            "(D) Resonance with Jupiter prevented material from collecting together to form a planet.",
        ], 200, 628, size=26.5, leading=37.5, w=1162)
        self.play(*mmlu.intro(self.BOX_IN, self.WRITE_MMLU), run_time=self.BOX_IN + self.WRITE_MMLU)
        self.wait(self.HOLD_QUESTION)
        self.play(*mmlu.answer([5]), run_time=self.ANSWER_IN)
        self.wait(self.HOLD_ANSWER)

        # ---------------------------------------------------------------- beat 4: HLE
        self.focus(curves, "HLE", FadeOut(mmlu.group(), rate_func=squish_rate_func(smooth, 0, 0.6)))
        translit = "RGYN) BT HRY BR cT) HBL"                    # see fix_translit for c ) H
        hle = Callout(curves["HLE"], [
            "Here is a representation of a Roman inscription, originally found",
            "on a tombstone. Provide a translation for the Palmyrene script.",
            ("A transliteration of the text is provided:", 0, 10), translit,
        ], 190, 449, size=26.5, leading=37.5, w=945, picture=HERE / "images" / "hle_palmyrene.png", stem="label")
        fix_translit(hle.lines[3], translit)
        self.play(*hle.intro(self.BOX_IN_HLE, self.WRITE_HLE), run_time=self.BOX_IN_HLE + self.WRITE_HLE)
        self.wait(self.HOLD_HLE)

        # ---------------------------------------------------------------- beat 5: everything back, then zoom in
        self.play(FadeOut(hle.group(), rate_func=squish_rate_func(smooth, 0, 0.6)),
                  *[c.line.animate.set_stroke(opacity=1) for c in curves.values()],
                  *[c.dots.animate.set_fill(opacity=1) for c in curves.values()],
                  *[c.label.animate.set_fill(opacity=1) for c in curves.values()], run_time=self.ALL_BACK)
        self.wait(self.HOLD_ALL)
        zoom, amount = Zoom(axes, curves), ValueTracker(0)
        self.add(zoom.new_grid, zoom.new_labels, *layers(curves))
        zoom.new_grid.add_updater(lambda m: zoom.show(amount.get_value()))         # moves everything else as well
        names = {name: end_name(name) for name in END_Y}
        self.play(amount.animate.set_value(1),
                  *[FadeIn(m, rate_func=squish_rate_func(smooth, 0.8, 1)) for m in names.values()], run_time=self.ZOOM)
        zoom.new_grid.clear_updaters()
        zoom.show(1)
        self.wait(self.HOLD_ZOOM)

        # ---------------------------------------------------------------- beat 6: where they levelled off
        total = self.PLATEAU_STEP * (len(PLATEAUS) - 1) + self.PLATEAU_ONE
        anims, extras = [], []
        for name in (n for n in END_Y if n not in PLATEAUS):
            c = curves[name]
            anims += [at(a, 0, 0.8, total) for a in (
                c.line.animate.set_stroke(opacity=self.STILL_CLIMBING).build(),
                *[d.animate.set_fill(opacity=self.STILL_CLIMBING).build()
                  for d, (_, score, _) in zip(c.dots, c.rows) if score > ZOOM_LO],
                names[name].animate.set_fill(opacity=self.STILL_CLIMBING).build())]
        anims.append(at(axes["grid"][-1].animate.set_stroke(FRESH_TAN, opacity=0.9).build(), 0, 0.8, total))
        anims.append(at(axes["y_labels"][-1].animate.set_fill(FRESH_TAN).build(), 0, 0.8, total))
        for k, name in enumerate(PLATEAUS):
            dashes, value = plateau(curves[name])
            extras += [dashes, value]
            t0 = k * self.PLATEAU_STEP
            anims += [at(ShowCreation(dashes), t0, t0 + self.PLATEAU_ONE, total),
                      at(FadeIn(value), t0 + 0.6 * self.PLATEAU_ONE, t0 + self.PLATEAU_ONE, total)]
        self.play(*anims, run_time=total)
        self.wait(self.HOLD_PLATEAUS)

        # ---------------------------------------------------------------- beat 7: back out to the original plot
        back = []
        for name in (n for n in END_Y if n not in PLATEAUS):
            c = curves[name]
            back += [c.line.animate.set_stroke(opacity=1), names[name].animate.set_fill(opacity=1),
                     *[d.animate.set_fill(opacity=1) for d, (_, score, _) in zip(c.dots, c.rows) if score > ZOOM_LO]]
        self.play(*[FadeOut(m) for m in extras], *back,
                  axes["grid"][-1].animate.set_stroke(CHILL_BROWN, opacity=GRID_OPACITY),
                  axes["y_labels"][-1].animate.set_fill(CHILL_BROWN), run_time=self.CLEAR)
        zoom.new_grid.add_updater(lambda m: zoom.show(amount.get_value()))
        self.play(amount.animate.set_value(0),
                  *[FadeOut(m, rate_func=squish_rate_func(smooth, 0, 0.2)) for m in names.values()],
                  run_time=self.ZOOM_OUT)
        zoom.new_grid.clear_updaters()
        zoom.show(0)
        self.wait(self.END_HOLD)

    def focus(self, curves, name, *others):
        """Dim every curve but this one, which also comes to the front (a copy fades in on top while the rest dim,
        so it doesn't pop over the lines that were covering it). others: animations to play at the same time."""
        c = curves[name]
        front = [c.line.copy().set_stroke(opacity=1), c.dots.copy().set_fill(opacity=1),
                 c.label.copy().set_fill(opacity=1)]
        anims = [*others, *[FadeIn(m) for m in front]]
        for other in curves.values():
            f = 1.0 if other is c else self.DIM_OPACITY
            anims += [other.line.animate.set_stroke(opacity=f), other.dots.animate.set_fill(opacity=f),
                      other.label.animate.set_fill(opacity=f)]
        self.play(*anims, run_time=self.DIM)
        self.remove(*front)
        self.bring_to_front(c.line, c.dots, c.label)
