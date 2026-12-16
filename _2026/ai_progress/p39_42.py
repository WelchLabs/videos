"""
P39-42 - METR runs passed over time  (ManimGL)

    manimgl _2026/ai_progress/p39_42.py P39_42
    manimgl _2026/ai_progress/p39_42.py P39_42Still     # the finished first plot, not animated
    manimgl _2026/ai_progress/p39_42.py RunsStill       # the finished scatter plot, not animated

Same look as P30_34. Data: metr_th1_0_first14_models.csv, 14 models, GPT-2 to Claude 3.7 Sonnet. The score is
runs_passed / TOTAL_RUNS for every model, not runs_passed / runs_total: the models weren't all run the same number of
times (runs_total goes from 747 for GPT-2 to 1483 for GPT-3), so runs that never happened count as not passed. The
footnote points to this.

  beat 1  axes fade in, then time sweeps from 2019 to early 2025: the stepped line follows the best score so far, each
          model's dot and name coming in as it passes. Models that didn't set a new best sit below the line, dimmer.
  beat 2  everything but the "Claude 3.7 Sonnet" label clears, and the label moves down to become the caption of a
          scatter plot: one dot per run (1353), human time for the task on x, success / fail on y. Short tasks first.
          Data: data/metr_th1_0/runs.jsonl, METR's public run-level file (github.com/METR/eval-analysis-public,
          reports/time-horizon-1-0). A dot's height within its band, and up to X_JITTER px left / right, only spread the dots out.
  beat 3  three areas of the scatter plot are shaded one at a time: up to 4 min, 15 min to 1 hr, over an hour.
  beat 4  METR's logistic fit draws on (Fail = 0%, Success = 100%), then its value at 1 min, 1 hr and 16 hrs is called
          out, one after another, each staying. Same fit as their code (src/horizon/wrangle/logistic.py, "headline"):
          success against log2(human minutes), each run weighted by invsqrt_task_weight so big task families don't
          dominate. So the curve is not a plain average of the dots.

Positions are storyboard pixels (1920x1080).
"""
import csv
import json
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *                        # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, at, ...)
from p30_34 import BACKGROUND, text_at          # noqa: E402

DATA = HERE / "metr_th1_0_first14_models.csv"
TOTAL_RUNS = 1360

COLOR = "#f2a65a"
X0, X1 = 175, 1735
Y0, Y1 = 945, 105                    # y pixel of 0% and of 100%
D0, D1 = date(2019, 1, 1), date(2025, 7, 1)
Y_TICKS = (0, 20, 40, 60, 80, 100)
YEARS = range(2019, 2026)
X_TITLE, Y_TITLE = "Model release date", "METR runs passed (out of 1,360)"
FOOTNOTE = ("Note that all models could not be evaluated on all tasks, see methodology note in description",
            17, 1890, 1062)          # string, size, right edge, baseline

LINE_PX, DOT_R = 5.0, 8.0
MINOR_R, MINOR_OPACITY = 6.5, 0.5    # models below the line
GRID_PX, GRID_OPACITY = 1.25, 0.28
LABEL_SIZE, MINOR_SIZE, TICK_SIZE = 23, 20, 21

# name in the csv: (name on screen, (dx, dy, anchor)): the text's left / center / right end and baseline, from the dot
LABELS = {
    "GPT-2": ("GPT-2", (0, 38, "center")),
    "davinci-002 (GPT-3)": ("GPT-3", (-13, -13, "right")),
    "gpt-3.5-turbo-instruct": ("GPT-3.5 Turbo Instruct", (-18, -2, "right")),
    "GPT-4 0314": ("GPT-4 0314", (-13, -13, "right")),
    "GPT-4 1106": ("GPT-4 1106", (-13, -13, "right")),
    "GPT-4 0125": ("GPT-4 0125", (-6, 33, "right")),
    "Claude 3 Opus": ("Claude 3 Opus", (0, 90, "center")),
    "GPT-4 Turbo": ("GPT-4 Turbo", (14, 18, "left")),
    "GPT-4o": ("GPT-4o", (-12, -13, "right")),
    "Claude 3.5 Sonnet (Old)": ("Claude 3.5 Sonnet (Old)", (-13, -13, "right")),
    "o1-preview": ("o1-preview", (-13, -22, "right")),
    "Claude 3.5 Sonnet (New)": ("Claude 3.5 Sonnet (New)", (12, 38, "left")),
    "o1": ("o1", (-13, -8, "right")),
    "Claude 3.7 Sonnet": ("Claude 3.7 Sonnet", (-8, -20, "left")),
}
LEADERS = ("Claude 3 Opus",)         # a thin line from the dot down to a name that had to move away

# --- beat 2: the runs of one model
RUNS = HERE / "data/metr_th1_0/runs.jsonl"
MODEL = "Claude 3.7 Sonnet"
RX0, RX1 = 235, 1735                 # x axis, from T0 to T1 seconds of human time, log scale
T0, T1 = 0.8, 30 * 3600
Y_SUCCESS, Y_FAIL, Y_AXIS = 215, 655, 775
BAND = 0                            # dots are spread this far above and below the success / fail line
X_JITTER = 0                         # and this far left / right of their exact time (8 px is about 6%); 0 = exact
RUN_R, RUN_OPACITY = 4.6, 0.75
T_TICKS = ((1, "1 sec"), (4, "4 sec"), (15, "15 sec"), (60, "1 min"), (240, "4 min"), (900, "15 min"),
           (3600, "1 hr"), (4 * 3600, "4 hrs"), (16 * 3600, "16 hrs"))
RUNS_X_TITLE = "Human task duration"
NAME_SIZE, NAME_BASE = 38, 968       # the model's name under the plot
# the shaded areas, called out one at a time: (from, to) in seconds, None = the end of the axis. A run at exactly the
# upper limit belongs to the area
REGIONS = ((None, 240), (900, 3600), (3600, None))
REGION_TOP = 110                     # y pixel; they reach down to the x axis
REGION_COLOR, REGION_OPACITY = FRESH_TAN, 0.13
# the logistic fit and the values called out on it: seconds, (dx, dy, anchor) of the value from its point on the curve
REGULARIZATION = 1e-5                # METR's published setting
CURVE_COLOR, CURVE_PX = FRESH_TAN, 5.0
CALLOUTS = ((60, (20, 62, "left")), (3600, (24, -12, "left")), (16 * 3600, (0, -34, "center")))
VALUE_SIZE, POINT_R = 36, 9.0


# ----------------------------------------------------------------------------- data
def load():
    """-> [dict(name, date, score, record), ...] by date. record = a new best."""
    with open(DATA, newline="") as f:
        rows = [dict(name=r["model"], date=datetime.strptime(r["released"], "%m/%d/%y").date(), score=100 * int(r["runs_passed"]) / TOTAL_RUNS)
                for r in csv.DictReader(f)]
    rows.sort(key=lambda m: m["date"])
    best = -1.0
    for m in rows:
        m["record"] = m["score"] > best
        best = max(best, m["score"])
    return rows


def X(d):
    return X0 + (X1 - X0) * (d - D0).days / (D1 - D0).days


def Y(score):
    return Y0 + (Y1 - Y0) * score / 100


# ----------------------------------------------------------------------------- pieces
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
    y_title = text_at(Y_TITLE, TICK_SIZE, 0, 0, "center", color=CHILL_BROWN)
    y_title.rotate(90 * DEGREES).move_to(P(80, (Y0 + Y1) / 2))
    titles = VGroup(text_at(X_TITLE, TICK_SIZE, (X0 + X1) / 2, 1034, "center", color=CHILL_BROWN), y_title,
                    text_at(*FOOTNOTE[:2], FOOTNOTE[2], FOOTNOTE[3], "right", weight="NORMAL", color=CHILL_BROWN))
    return dict(grid=grid, ticks=ticks, y_labels=y_labels, x_labels=x_labels, titles=titles)


class Trace:
    """The stepped record line plus a dot and a name for every model. Starts out finished; show(cursor) draws it as
    far as the sweep has got (cursor = the x pixel it has reached). As in P30_34 the pen climbs at a limited speed
    (CLIMB pixels up per pixel of sweep) and catches up on the next flat."""
    CLIMB, CATCH_UP = 2.2, 4.0
    POP, LABEL_IN = 14, 40                    # pixels of sweep over which a dot / a name comes in

    def __init__(self, rows):
        self.rows = rows
        self.corners, self.when, reached = [], [], {}
        for m in (m for m in rows if m["record"]):
            x, y = X(m["date"]), Y(m["score"])
            if self.corners:
                (xa, ya), t = self.corners[-1], self.when[-1]
                t = max(x, t + (x - xa) / self.CATCH_UP)
                self.corners.append((x, ya))
                self.when.append(t)
                y_from = ya
            else:
                t = y_from = None
            self.corners.append((x, y))
            self.when.append(x if t is None else t + (y_from - y) / self.CLIMB)
            reached[m["name"]] = self.when[-1]
        self.line = VMobject().set_points_as_corners([P(*c) for c in self.corners])
        self.line.set_fill(opacity=0).set_stroke(COLOR, LINE_PX * STROKE_PER_PX)

        self.dots, self.labels, self.leaders, self.starts, self.opacity = VGroup(), VGroup(), VGroup(), [], []
        for m in rows:
            x, y = X(m["date"]), Y(m["score"])
            op = 1.0 if m["record"] else MINOR_OPACITY
            self.dots.add(Circle(radius=(DOT_R if m["record"] else MINOR_R) * PX).set_fill(COLOR, op)
                          .set_stroke(width=0).move_to(P(x, y)))
            name, (dx, dy, anchor) = LABELS[m["name"]]
            size = LABEL_SIZE if m["record"] else MINOR_SIZE
            self.labels.add(text_at(name, size, x + dx, y + dy, anchor, color=FRESH_TAN if m["record"] else CHILL_BROWN))
            leader = Line(P(x, y + MINOR_R + 4), P(x, y + dy - CAP * size - 7))
            self.leaders.add(leader.set_stroke(CHILL_BROWN, 1.5 * STROKE_PER_PX, float(m["name"] in LEADERS)))
            # a model off the line comes in when the pen passes over it
            self.starts.append(reached.get(m["name"]) or float(np.interp(x, [c[0] for c in self.corners], self.when)))
            self.opacity.append(op)
        self.bases = [d.copy() for d in self.dots]
        self.done = max(self.starts) + self.LABEL_IN

    def show(self, cursor):
        drawn = [P(*self.corners[0])]
        for a, b, t0, t1 in zip(self.corners, self.corners[1:], self.when, self.when[1:]):
            if cursor <= t0:
                break
            f = min(1.0, (cursor - t0) / (t1 - t0))
            drawn.append(P(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        started = len(drawn) > 1
        self.line.set_points_as_corners(drawn if started else drawn * 2).set_stroke(opacity=float(started))
        for m, dot, base, label, leader, t, op in zip(self.rows, self.dots, self.bases, self.labels, self.leaders,
                                                      self.starts, self.opacity):
            f = float(np.clip((cursor - t) / self.POP, 0, 1))
            dot.become(base.copy().scale(max(ease_out(f), 1e-3)).set_fill(opacity=op * (f > 0)))
            g = float(smooth(np.clip((cursor - t) / self.LABEL_IN, 0, 1)))
            label.set_fill(opacity=g)
            leader.set_stroke(opacity=g * (m["name"] in LEADERS))
        return self

    def layers(self):
        return [self.line, self.leaders, self.dots, self.labels]


# ----------------------------------------------------------------------------- beat 2: the runs
def load_runs(model=MODEL):
    """-> [(seconds a human takes, passed), ...], one per run, shortest task first."""
    with open(RUNS) as f:
        runs = [r for r in map(json.loads, f) if r["alias"] == model]
    return sorted((60 * r["human_minutes"], bool(r["score_binarized"])) for r in runs)


def XT(seconds):
    return RX0 + (RX1 - RX0) * np.log(seconds / T0) / np.log(T1 / T0)


def build_runs_axes():
    """-> dict of VGroups: levels (success line, fail line), names, axis, ticks, x_labels, title."""
    w = GRID_PX * STROKE_PER_PX
    levels = VGroup(*[Line(P(RX0, y), P(RX1, y)).set_stroke(CHILL_BROWN, w, GRID_OPACITY) for y in (Y_SUCCESS, Y_FAIL)])
    names = VGroup(*[text_at(s, LABEL_SIZE, RX0 - 22, y + 0.36 * LABEL_SIZE, "right")
                     for s, y in (("Success", Y_SUCCESS), ("Fail", Y_FAIL))])
    axis = VGroup(Line(P(RX0, Y_AXIS), P(RX1, Y_AXIS)).set_stroke(CHILL_BROWN, w, 0.9))
    ticks, x_labels = VGroup(), VGroup()
    for t, s in T_TICKS:
        ticks.add(Line(P(XT(t), Y_AXIS), P(XT(t), Y_AXIS + 9)).set_stroke(CHILL_BROWN, w, 0.9))
        x_labels.add(text_at(s, TICK_SIZE, XT(t), Y_AXIS + 20 + TICK_SIZE, "center", color=CHILL_BROWN))
    title = text_at(RUNS_X_TITLE, TICK_SIZE, (RX0 + RX1) / 2, Y_AXIS + 89, "center", color=CHILL_BROWN)
    return dict(levels=levels, names=names, axis=axis, ticks=ticks, x_labels=x_labels, title=title)


def build_regions():
    """One rectangle per area, invisible until its opacity is raised."""
    regions = VGroup()
    for a, b in REGIONS:
        xa, xb = RX0 if a is None else XT(a), RX1 if b is None else XT(b)
        regions.add(Rectangle((xb - xa) * PX, (Y_AXIS - REGION_TOP) * PX).set_stroke(width=0)
                    .set_fill(REGION_COLOR, 0).move_to(P((xa + xb) / 2, (Y_AXIS + REGION_TOP) / 2)))
    return regions


def fit_logistic(model=MODEL):
    """-> success(seconds), METR's fitted probability of success."""
    from sklearn.linear_model import LogisticRegression
    with open(RUNS) as f:
        runs = [r for r in map(json.loads, f) if r["alias"] == model]
    x = np.log2([[r["human_minutes"]] for r in runs])
    fit = LogisticRegression(C=1 / REGULARIZATION)
    fit.fit(x, [r["score_binarized"] for r in runs], sample_weight=[r["invsqrt_task_weight"] for r in runs])
    slope, intercept = fit.coef_[0][0], fit.intercept_[0]
    return lambda seconds: 1 / (1 + np.exp(-(slope * np.log2(np.asarray(seconds) / 60) + intercept)))


def YP(p):
    """y pixel of a success probability: Fail line = 0, Success line = 1."""
    return Y_FAIL + (Y_SUCCESS - Y_FAIL) * p


def build_curve(success):
    t = np.geomspace(T0, T1, 400)
    curve = VMobject().set_points_as_corners([P(x, y) for x, y in zip(XT(t), YP(success(t)))])
    return curve.set_fill(opacity=0).set_stroke(CURVE_COLOR, CURVE_PX * STROKE_PER_PX)


def build_callout(success, seconds, offset):
    """-> (dashed line up from the time axis, point on the curve, value)."""
    x, y, (dx, dy, anchor) = XT(seconds), YP(success(seconds)), offset
    stem = DashedLine(P(x, Y_AXIS), P(x, y), dash_length=8 * PX).set_stroke(FRESH_TAN, 2.2 * STROKE_PER_PX, 0.8)
    point = Circle(radius=POINT_R * PX).set_fill(FRESH_TAN, 1).set_stroke(BACKGROUND, 3 * STROKE_PER_PX).move_to(P(x, y))
    return stem, point, text_at(f"{100 * success(seconds):.1f}%", VALUE_SIZE, x + dx, y + dy, anchor)


def name_below():
    """The model's name as the caption under the scatter plot."""
    return text_at(MODEL, NAME_SIZE, (RX0 + RX1) / 2, NAME_BASE, "center")


class Runs(DotCloud):
    """One dot per run. Starts out finished; show(cursor) pops the dots in from left to right (cursor = x pixel)."""
    POP, SCATTER = 22, 60            # pixels of sweep a dot takes to come in, and how raggedly the dots start

    def __init__(self, runs, seed=3):
        rng = np.random.default_rng(seed)
        xy = np.zeros((len(runs), 2))
        edges = sorted({t for region in REGIONS for t in region if t})
        for i, (seconds, passed) in enumerate(runs):
            # of 60 random spots around its place, take the one farthest from the dots already there
            # (the sideways nudge never takes a dot over the edge of a shaded area)
            x = XT(seconds)
            left = max([x - X_JITTER] + [min(x, XT(t) + RUN_R) for t in edges if t < seconds])
            right = min([x + X_JITTER] + [max(x, XT(t) - RUN_R) for t in edges if t >= seconds])
            spots = np.stack([rng.uniform(left, right, 60),
                              (Y_SUCCESS if passed else Y_FAIL) + rng.uniform(-BAND, BAND, 60)], axis=1)
            gap = np.linalg.norm(spots[:, None] - xy[None, :i], axis=2).min(axis=1) if i else np.zeros(60)
            xy[i] = spots[gap.argmax()]
        super().__init__([P(*p) for p in xy], color=COLOR, opacity=RUN_OPACITY, radius=RUN_R * PX)
        self.starts = xy[:, 0] + rng.uniform(0, self.SCATTER, len(runs))
        self.done = self.starts.max() + self.POP

    def show(self, cursor):
        f = np.clip((cursor - self.starts) / self.POP, 0, 1)
        self.set_radii(RUN_R * PX * np.maximum(1 - (1 - f) ** 3, 1e-4))
        return self


# ----------------------------------------------------------------------------- scenes
class P39_42Still(Scene):
    """The finished plot, not animated."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        self.add(*build_axes().values(), *Trace(load()).layers())
        self.wait(1)


class RunsStill(Scene):
    """The finished scatter plot, not animated."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        self.add(*build_runs_axes().values(), Runs(load_runs()), name_below())
        self.wait(1)


class P39_42(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    AXES_IN = 2.5
    SWEEP = 16.0              # the whole plot drawing on, 2019 -> the last model
    HOLD_TRACE = 3.0
    CLEAR = 2.0               # the first plot fades while the name travels down
    RUNS_AXES_IN = 2.5
    RUNS_SWEEP = 12.0         # the runs coming in, shortest tasks first
    HOLD_RUNS = 2.0
    REGION_IN = 0.8           # one shaded area fading in (and the one before it out)
    HOLD_REGION = 3.0
    HOLD_CLEAR = 0.5
    DRAW_CURVE = 4.0
    HOLD_CURVE = 2.0
    CALLOUT_IN = 1.4
    HOLD_CALLOUT = 2.5
    END_HOLD = 20.0

    def construct(self):
        axes, trace = build_axes(), Trace(load())

        # ---------------------------------------------------------------- beat 1: axes, then the sweep
        self.wait(0.5)
        self.play(
            LaggedStart(*[ShowCreation(g) for g in axes["grid"]], lag_ratio=0.12),
            LaggedStart(*[FadeIn(t) for t in axes["y_labels"]], lag_ratio=0.12),
            LaggedStart(*[FadeIn(VGroup(a, b)) for a, b in zip(axes["ticks"], axes["x_labels"])], lag_ratio=0.1),
            FadeIn(axes["titles"]), run_time=self.AXES_IN,
        )
        cursor = ValueTracker(X0)
        trace.show(X0)
        trace.line.add_updater(lambda m: trace.show(cursor.get_value()))        # moves the dots and names as well
        self.add(*trace.layers())
        self.play(cursor.animate.set_value(trace.done), run_time=self.SWEEP, rate_func=linear)
        trace.line.clear_updaters()
        trace.show(trace.done)
        self.wait(self.HOLD_TRACE)

        # ---------------------------------------------------------------- beat 2: the runs behind the last score
        name = trace.labels[[m["name"] for m in trace.rows].index(MODEL)]
        rest = [*axes.values(), trace.line, trace.leaders, trace.dots, VGroup(*[t for t in trace.labels if t is not name])]
        self.remove(trace.labels)
        self.add(rest[-1], name)
        T = self.CLEAR
        self.play(*[at(FadeOut(m), 0, 0.5 * T, T) for m in rest], at(Transform(name, name_below()), 0.15 * T, T, T))

        plot, runs = build_runs_axes(), Runs(load_runs())
        T = self.RUNS_AXES_IN
        self.play(
            at(ShowCreation(plot["axis"][0]), 0, 0.5 * T, T),
            at(LaggedStart(*[FadeIn(VGroup(a, b)) for a, b in zip(plot["ticks"], plot["x_labels"])], lag_ratio=0.1),
               0.1 * T, 0.8 * T, T, linear),
            at(FadeIn(plot["title"]), 0.3 * T, 0.7 * T, T),
            *[at(ShowCreation(m), 0.4 * T, 0.9 * T, T) for m in plot["levels"]],
            *[at(FadeIn(m), 0.5 * T, T, T) for m in plot["names"]],
        )
        cursor = ValueTracker(runs.starts.min())
        runs.show(cursor.get_value())
        runs.add_updater(lambda m: m.show(cursor.get_value()))
        self.add(runs)
        self.play(cursor.animate.set_value(runs.done), run_time=self.RUNS_SWEEP, rate_func=linear)
        runs.clear_updaters()
        runs.show(runs.done)
        self.wait(self.HOLD_RUNS)

        # ---------------------------------------------------------------- beat 3: three areas, one at a time
        regions = build_regions()
        self.add(*regions, *plot.values(), runs, name)                          # behind everything
        previous = None
        for region in regions:
            fades = [region.animate.set_fill(opacity=REGION_OPACITY)]
            if previous is not None:
                fades.append(previous.animate.set_fill(opacity=0))
            self.play(*fades, run_time=self.REGION_IN)
            self.wait(self.HOLD_REGION)
            previous = region
        self.play(previous.animate.set_fill(opacity=0), run_time=self.REGION_IN)
        self.remove(*regions)
        self.wait(self.HOLD_CLEAR)

        # ---------------------------------------------------------------- beat 4: the fit, then three values on it
        success = fit_logistic()
        curve = build_curve(success)
        self.add(*plot.values(), curve, runs, name)                             # the curve goes behind the dots
        self.play(ShowCreation(curve), run_time=self.DRAW_CURVE, rate_func=smooth)
        self.wait(self.HOLD_CURVE)
        T = self.CALLOUT_IN
        for seconds, offset in CALLOUTS:
            stem, point, value = build_callout(success, seconds, offset)
            tick_label = plot["x_labels"][[t for t, _ in T_TICKS].index(seconds)]
            self.play(
                at(tick_label.animate.set_fill(FRESH_TAN).build(), 0, 0.4 * T, T),
                at(ShowCreation(stem), 0, 0.6 * T, T),
                at(GrowFromCenter(point), 0.5 * T, 0.8 * T, T),
                at(FadeIn(value, 10 * PX * UP), 0.6 * T, T, T),
            )
            self.wait(self.HOLD_CALLOUT)
        self.wait(self.END_HOLD)
