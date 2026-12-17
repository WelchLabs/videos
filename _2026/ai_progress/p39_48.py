"""
P39-48 - METR runs passed over time, then METR's tests of Claude 4.6 Opus  (ManimGL)

    manimgl _2026/ai_progress/p39_48.py P39_42
    manimgl _2026/ai_progress/p39_48.py P39_42Still     # the finished first plot, not animated
    manimgl _2026/ai_progress/p39_48.py RunsStill       # the finished scatter plot, not animated
    manimgl _2026/ai_progress/p39_48.py GridStill       # the finished 3x5 grid, not animated
    manimgl _2026/ai_progress/p39_48.py FinalStill      # the finished METR plot, not animated
    manimgl _2026/ai_progress/p39_48.py P45_49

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
  beat 5  the Sonnet plot shrinks into the top left of a 3x5 grid, and the other 14 models' runs and fits draw in.
  beat 6  each curve's 50% point: a dotted line up from the time axis, a dot, and the time horizon. The value is
          what METR published at the time (PUBLISHED, read off their figure). The dot sits on the curve's own 50% point,
          from data/metr_th1_0/horizons.csv: METR's current numbers (metr.org/assets/benchmark_results_1_0.yaml, with
          95% intervals), which equal these fits and differ a little from the figure.
  beat 7  the METR plot: each panel's dot and name travel to their place on time horizon against release date, then the
          error bars, and the trend with its band. data/metr_th1_0/published_horizons.csv is measured
          off METR's published figure (in_figure = 1). Claude 3 Opus, GPT-4 Turbo and o4-mini aren't in that figure
          (it only has the best model so far); they're drawn dimmer, with the horizon from PUBLISHED and the interval
          from METR's results file as of July 2025 (web.archive.org). The trend is METR's, fitted to the other 12.

P45_49, METR's Time Horizon 1.1 (TH1.1). Data: data/metr_th1_1/runs.jsonl, same repository, reports/time-horizon-1-1.
  beat 1  on a blank canvas, "Claude 4.6 Opus" and its release date, then its scatter plot: 1391 runs on 228 tasks,
          227 of them failed. Then the fit, and the 50% line at 14.5 hrs.
          14.5 hrs is what METR published at the time. On March 3, 2026 they corrected a regularization mistake, which
          moved it to 12 hrs (718.8 min). REGULARIZATION_11 = 0.1 reproduces the first number (870.0 min), 1e-5 the
          corrected one (METR doesn't say that it was 0.1; that is inferred from the match).
          The 50% point and its line are red, and so is everything that belongs to it from here on.
  beat 2  everything but the title and the dot clears. The METR plot comes back with the TH1.1 numbers; while its axes
          draw, the title and the dot travel to Claude 4.6 Opus's place on it. Then the other models and the trend. Its
          error bar runs off the top; the time axis zooms out until all of it shows, "6 to 98 hours". The plot shrinks a
          little to make room for METR's quote (x.com/METR_Evals/status/2024923422867030027) at the bottom.
          data/metr_th1_1/published_horizons.csv: METR's results file as of February 21, 2026 (web.archive.org), the day
          after they published Opus 4.6, only the models that were the best so far. GPT-2, GPT-3 and GPT-3.5 in it are
          TH1.0. One change: the interval of Opus 4.6 is the announced 6 to 98 hrs (the file has 5.8 to 89.6).
          The trend is the same fit as METR's chart, to the 16 models before Opus 4.6: it doubles every 188.7 days, as in
          their file before Opus. The band is the 95% interval of that fit, the formula in their chart's code.
  beat 3  GPT-5.6 Sol (metr.org/blog/2026-06-26-gpt-5-6-sol). The Opus quote and interval go, Opus takes the colors of the
          others, the plot is full size again. Then METR's three estimates one at a time, depending on what they did with
          the runs where the model cheated: 11.3 hrs (counted as failures, their standard), beyond 270 hrs (counted as
          successes; zoom out), and 71 hrs with its 95% interval of 13 to 11,400 hrs (left out; zoom out again).
          The labels of the first two go when the third comes in; the name moves over to it.
          All three belong to the same date; the third is drawn SOL_DODGE px to the left, so that its error bar doesn't
          run through the other two. METR also gives an interval for the first, 5 to 40 hrs, which isn't drawn.

Positions are storyboard pixels (1920x1080).
"""
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *                        # noqa: E402  (px_text, P, PX, palette, STROKE_PER_PX, at, ...)
from p30_34 import BACKGROUND, text_at          # noqa: E402
from p17_22 import QUOTE_CAP, serif_at          # noqa: E402  (STIX medium italic)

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
T0, T1 = 0.8, 30 * 3600              # the time axis, in seconds of human time, log scale


@dataclass(frozen=True)
class Box:
    """Where one scatter plot sits and how big its parts are (pixels). Everything in beats 2-6 is built in a Box, so the
    same plot can be built big or in the grid, and one morphs into the other."""
    x0: float = 235                  # x axis, T0 to T1
    x1: float = 1735
    success: float = 215             # y of the success line (= 100%), of the fail line (= 0%) and of the time axis
    fail: float = 655
    axis: float = 775
    level_name: float = 23           # text sizes: Success / Fail, ticks, the model's name
    tick: float = 21
    name: float = 38
    tick_len: float = 9
    tick_base: float = 41            # baselines of the tick labels and of the name, below the axis
    name_base: float = 193
    run_r: float = 4.6               # radius of a run, width of the curve
    curve_px: float = 5.0

    def x(self, seconds):
        return self.x0 + (self.x1 - self.x0) * np.log(seconds / T0) / np.log(T1 / T0)

    def y(self, p):
        """y of a success probability."""
        return self.fail + (self.success - self.fail) * p


BIG = Box()
BAND = 0                            # dots are spread this far above and below the success / fail line
X_JITTER = 0                         # and this far left / right of their exact time (8 px is about 6%); 0 = exact
RUN_OPACITY = 0.75
T_TICKS = ((1, "1 sec"), (4, "4 sec"), (15, "15 sec"), (60, "1 min"), (240, "4 min"), (900, "15 min"),
           (3600, "1 hr"), (4 * 3600, "4 hrs"), (16 * 3600, "16 hrs"))
RUNS_X_TITLE = "Human task duration"
# the shaded areas, called out one at a time: (from, to) in seconds, None = the end of the axis. A run at exactly the
# upper limit belongs to the area
REGIONS = ((None, 240), (900, 3600), (3600, None))
REGION_TOP = 110                     # y pixel; they reach down to the x axis
REGION_COLOR, REGION_OPACITY = FRESH_TAN, 0.13
# the logistic fit and the values called out on it: seconds, (dx, dy, anchor) of the value from its point on the curve
REGULARIZATION = 1e-5                # METR's published setting
CURVE_COLOR = FRESH_TAN
CALLOUTS = ((60, (20, 62, "left")), (3600, (24, -12, "left")), (16 * 3600, (0, -34, "center")))
VALUE_SIZE, POINT_R = 36, 9.0

# --- beats 5 and 6: every model. In grid order, row by row; name in the data: name on screen
HORIZONS = HERE / "data/metr_th1_0/horizons.csv"
GRID = {
    "Claude 3.7 Sonnet": "Claude 3.7 Sonnet", "Claude 3.5 Sonnet (New)": "Claude 3.5 Sonnet (New)",
    "Claude 3.5 Sonnet (Old)": "Claude 3.5 Sonnet (Old)", "Claude 3 Opus": "Claude 3 Opus", "o3": "o3",
    "o4-mini": "o4-mini", "o1": "o1", "o1-preview": "o1-preview", "GPT-4o": "GPT-4o", "GPT-4 Turbo": "GPT-4 Turbo",
    "GPT-4 1106": "GPT-4 1106", "GPT-4 0314": "GPT-4 0314", "gpt-3.5-turbo-instruct": "GPT-3.5 Turbo Instruct",
    "davinci-002 (GPT-3)": "GPT-3", "GPT-2": "GPT-2",
}
# the time horizons in METR's figure "Length of tasks AI agents have been able to complete autonomously"
# (o3 and o4-mini are written there as 1 hr 50 min and 1 hr 18 min)
PUBLISHED = {
    "Claude 3.7 Sonnet": "54 min", "Claude 3.5 Sonnet (New)": "28 min", "Claude 3.5 Sonnet (Old)": "18 min",
    "Claude 3 Opus": "6 min", "o3": "110 min", "o4-mini": "78 min", "o1": "39 min", "o1-preview": "22 min",
    "GPT-4o": "9 min", "GPT-4 Turbo": "6 min", "GPT-4 1106": "8 min", "GPT-4 0314": "5 min",
    "gpt-3.5-turbo-instruct": "36 sec", "davinci-002 (GPT-3)": "9 sec", "GPT-2": "2 sec",
}
COLS = 5
COL0, COL_STEP, PLOT_W = 120, 358, 310            # x of the first plot, from plot to plot, width
ROW0, ROW_STEP, PLOT_H = 62, 328, 172             # y of the first success line, from row to row, success to fail
GRID_TICKS = (1, 60, 3600, 16 * 3600)             # the only time labels there is room for
GRID_TITLE = (19, 1032)                           # size and baseline of the one "Human task duration" left
HALF_R, HALF_SIZE = 6.5, 22                       # the 50% points: dot, value


# --- beat 7: the METR plot
FINAL = HERE / "data/metr_th1_0/published_horizons.csv"
FX0, FX1, FD0, FD1 = 215, 1790, date(2018, 9, 3), date(2027, 1, 1)
FY0, FY1, FT0, FT1 = 925, 125, 0.5, 355 * 60     # y of the bottom and the top, and the seconds they stand for (log)
F_TICKS = ((1, "1 sec"), (2, "2 sec"), (4, "4 sec"), (8, "8 sec"), (15, "15 sec"), (30, "30 sec"), (60, "1 min"),
           (120, "2 min"), (240, "4 min"), (480, "8 min"), (900, "15 min"), (1800, "30 min"), (3600, "1 hr"),
           (7200, "2 hrs"), (14400, "4 hrs"))
F_TITLE = ("Task completion time horizon", 38, 78)                 # string, size, baseline
F_X_TITLE = "Model release date"
F_Y_TITLE = "Task time (for humans) that model completes with 50% success rate"
DOUBLING_DAYS, TREND_2019 = 207, 1.487           # METR's trend: doubling time, and its height (seconds) on 2019-01-01
# the shaded band around the trend: date, low, high in seconds (measured off the figure)
BAND_SHAPE = (
    ("2018-09-03", 0.17, 1.9), ("2019-03-01", 0.35, 3.25), ("2019-06-15", 0.55, 4.52), ("2019-09-30", 0.87, 6.2),
    ("2020-01-14", 1.36, 8.5), ("2020-04-30", 2.1, 11.83), ("2020-08-14", 3.3, 16.47), ("2020-11-29", 5.1, 22.92),
    ("2021-03-15", 8.25, 31.89), ("2021-06-29", 12.19, 44.38), ("2021-10-14", 19.14, 61), ("2022-01-28", 30.95, 90),
    ("2022-05-15", 47.13, 129), ("2022-08-29", 70.8, 185), ("2022-12-13", 104, 264), ("2023-03-30", 154, 376),
    ("2023-07-14", 225, 537), ("2023-10-29", 317, 818), ("2024-02-12", 442, 1190), ("2024-05-28", 663, 1760),
    ("2024-09-12", 875, 2600), ("2024-12-27", 1156, 3814), ("2025-04-13", 1584, 5690), ("2025-07-28", 2171, 8519),
    ("2025-11-12", 2932, 12973), ("2026-02-26", 4081, 20054), ("2026-06-12", 5510, 31000), ("2026-09-27", 7554, 47500),
    ("2027-01-01", 10000, 71000),
)
TREND_COLOR, BAND_COLOR, BAND_OPACITY = COLOR, FRESH_TAN, 0.09
F_DOT_R, F_NAME, F_MINOR_NAME, F_MINOR_OPACITY = 9.0, 20, 18, 0.5
# where each name goes: ("side", dx, dy, anchor) from the dot, or ("above" / "below", seconds): at that height, joined to
# the error bar by a thin line. Above, names end at the line; below, they start at it, so that they stack like stairs
F_LABELS = {
    "GPT-2": ("side", 20, 37, "left"), "davinci-002 (GPT-3)": ("side", 16, 30, "left"),
    "gpt-3.5-turbo-instruct": ("side", 18, 20, "left"), "GPT-4 0314": ("side", -17, -4, "right"),
    "GPT-4 1106": ("side", -12, -17, "right"), "Claude 3 Opus": ("below", 84), "GPT-4 Turbo": ("below", 123),
    "GPT-4o": ("below", 180), "Claude 3.5 Sonnet (Old)": ("above", 50 * 60), "o1-preview": ("below", 8 * 60),
    "Claude 3.5 Sonnet (New)": ("above", 85 * 60), "o1": ("above", 125 * 60), "Claude 3.7 Sonnet": ("above", 185 * 60),
    "o4-mini": ("below", 20 * 60), "o3": ("side", 18, 4, "left"),
}


def grid_box(i):
    x, y = COL0 + COL_STEP * (i % COLS), ROW0 + ROW_STEP * (i // COLS)
    return Box(x0=x, x1=x + PLOT_W, success=y, fail=y + PLOT_H, axis=y + PLOT_H + 22, level_name=17, tick=14.5, name=21,
               tick_len=5, tick_base=21, name_base=56, run_r=2.3, curve_px=3.2)

# --- P45_49: METR's tests of Claude 4.6 Opus
RUNS_11 = HERE / "data/metr_th1_1/runs.jsonl"
OPUS = "Claude Opus 4.6 (Inspect)"                 # name in the data
OPUS_TITLE = ("Claude 4.6 Opus", 46, 92)           # string, size, baseline
OPUS_SUBTITLE = ("February 5, 2026", 25, 140)
OPUS_BOX = Box(success=310, fail=750, axis=870)
REGULARIZATION_11 = 0.1                            # as first published: 14.5 hrs. METR's corrected 1e-5: 12 hrs

# beat 2: the METR plot with TH1.1. Dates as in beat 7 above; the time axis is Z.y, which zooms
FINAL_11 = HERE / "data/metr_th1_1/published_horizons.csv"
OPUS_ON_PLOT = "Claude 4.6 Opus"
G_BOTTOM, G_TOP, G_TOP_OUT = 2, 16 * 3600, 160 * 3600      # seconds at the bottom, at the top, at the top zoomed out
G_TICKS = F_TICKS[1:] + tuple((n * 3600, f"{n} hrs") for n in (8, 16, 32, 64, 128)) + tuple(
    (n * 3600, f"{n:,} hrs") for n in (256, 512, 1024, 2048, 4096, 8192, 16384))
G_OPUS_NAME = 20
INTERVAL = ("6 to 98 hours", 22, 40 * 3600)                # string, size, height of its baseline
OPUS_COLOR = "#d73b2f"                             # the 50% point and its line, the error bar, the interval
QUOTE = (
    "We estimate that Claude Opus 4.6 has a 50%-time-horizon of around 14.5 hours (95% CI of 6 hrs to 98 hrs)",
    "on software tasks. While this is the highest point estimate we’ve reported, this measurement",
    "is extremely noisy because our current task suite is nearly saturated.",
)
QUOTE_WHITE = ("extremely noisy", "saturated")
QUOTE_SIZE, QUOTE_BASE, QUOTE_LEAD = 26, 937, 36   # first baseline, line spacing
QUOTE_ICON = (ICONS / "metr.png", 88, 905, 36)     # file, diameter, y of the top, gap to the quote
QUOTE_NAME = ("METR", 18, 1017)                    # under the icon: string, size, baseline
# beat 3: GPT-5.6 Sol
SOL_DATE, SOL_COLOR = date(2026, 6, 26), "#5badb6"         # announced, and METR's post
SOL_TOPS = (640 * 3600, 20000 * 3600)                       # top of the time axis after the first and the second zoom out
SOL = (                                                     # hours, lines of the label: (string, size)
    (11.3, (("GPT-5.6 Sol", 23), ("11.3 hrs", 21), ("cheating = failure", 16))),
    (270, ((">270 hrs", 21), ("cheating = success", 16))),
    (71, (("GPT-5.6 Sol", 23), ("71 hrs", 21), ("cheating removed", 16))),
)
SOL_INTERVAL = (13, 11400, (("95% CI:", 18), ("13 to 11,400 hrs", 18)), 2600)      # hours; the label, and its height
SOL_LABEL_X, SOL_DODGE = 17, 17
SOL_LIFT_LAST = -23                                         # the last one is level with its dot, away from the 270 hrs dot
SOL_LIFT = 12                                               # the first label sits this much higher, clear of the trend
SHRINK_11, SHRINK_TOP = 0.84, 34                   # the plot's size next to the quote, and the y pixel that stays put
G_LABELS = {                                               # as F_LABELS
    "GPT-2": ("side", 18, -6, "left"), "GPT-3": ("side", -15, -4, "right"),
    "GPT-3.5 Turbo Instruct": ("side", 18, 20, "left"), "GPT-4 0314": ("side", -17, -4, "right"),
    "GPT-4 1106": ("below", 66), "GPT-4o": ("below", 100),
    "Claude 3.5 Sonnet (Old)": ("above", 50 * 60), "o1-preview": ("below", 300),
    "Claude 3.5 Sonnet (New)": ("above", 80 * 60), "o1": ("above", 125 * 60), "Claude 3.7 Sonnet": ("above", 195 * 60),
    "o3": ("above", 330 * 60), "GPT-5": ("above", 570 * 60), "Gemini 3 Pro": ("below", 39 * 60),
    "Claude 4.5 Opus": ("below", 61 * 60), "GPT-5.2": ("below", 95 * 60), "Claude 4.6 Opus": ("side", -11, -22, "right"),
}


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
@lru_cache(maxsize=None)
def all_runs(path=RUNS):
    """-> {model: [run, ...]}, the rows of METR's file."""
    runs = defaultdict(list)
    with open(path) as f:
        for r in map(json.loads, f):
            runs[r["alias"]].append(r)
    return runs


def load_runs(model=MODEL, path=RUNS):
    """-> [(seconds a human takes, passed), ...], one per run, shortest task first."""
    return sorted((60 * r["human_minutes"], bool(r["score_binarized"])) for r in all_runs(path)[model])


def load_horizons():
    """-> {model: seconds}, METR's current 50% time horizons = the 50% points of the curves."""
    with open(HORIZONS, newline="") as f:
        return {r["model"]: 60 * float(r["p50_minutes"]) for r in csv.DictReader(f)}


def build_runs_axes(box=BIG):
    """-> dict of VGroups: levels (success line, fail line), names, axis, ticks, x_labels, title."""
    w = GRID_PX * STROKE_PER_PX
    levels = VGroup(*[Line(P(box.x0, y), P(box.x1, y)).set_stroke(CHILL_BROWN, w, GRID_OPACITY)
                      for y in (box.success, box.fail)])
    names = VGroup(*[text_at(s, box.level_name, box.x0 - 0.96 * box.level_name, y + 0.36 * box.level_name, "right")
                     for s, y in (("Success", box.success), ("Fail", box.fail))])
    axis = VGroup(Line(P(box.x0, box.axis), P(box.x1, box.axis)).set_stroke(CHILL_BROWN, w, 0.9))
    ticks, x_labels = VGroup(), VGroup()
    for t, s in T_TICKS:
        x = box.x(t)
        ticks.add(Line(P(x, box.axis), P(x, box.axis + box.tick_len)).set_stroke(CHILL_BROWN, w, 0.9))
        x_labels.add(text_at(s, box.tick, x, box.axis + box.tick_base, "center", color=CHILL_BROWN))
    title = text_at(RUNS_X_TITLE, TICK_SIZE, (box.x0 + box.x1) / 2, box.axis + 89, "center", color=CHILL_BROWN)
    return dict(levels=levels, names=names, axis=axis, ticks=ticks, x_labels=x_labels, title=title)


def build_regions():
    """One rectangle per area, invisible until its opacity is raised."""
    regions = VGroup()
    for a, b in REGIONS:
        xa, xb = BIG.x0 if a is None else BIG.x(a), BIG.x1 if b is None else BIG.x(b)
        regions.add(Rectangle((xb - xa) * PX, (BIG.axis - REGION_TOP) * PX).set_stroke(width=0)
                    .set_fill(REGION_COLOR, 0).move_to(P((xa + xb) / 2, (BIG.axis + REGION_TOP) / 2)))
    return regions


def fit_logistic(model=MODEL, path=RUNS, regularization=REGULARIZATION):
    """-> success(seconds), METR's fitted probability of success. success.half = the seconds where it is 50%."""
    from sklearn.linear_model import LogisticRegression
    runs = all_runs(path)[model]
    x = np.log2([[r["human_minutes"]] for r in runs])
    fit = LogisticRegression(C=1 / regularization)
    fit.fit(x, [r["score_binarized"] for r in runs], sample_weight=[r["invsqrt_task_weight"] for r in runs])
    slope, intercept = fit.coef_[0][0], fit.intercept_[0]

    def success(seconds):
        return 1 / (1 + np.exp(-(slope * np.log2(np.asarray(seconds) / 60) + intercept)))
    success.half = 60 * 2 ** (-intercept / slope)
    return success


def build_curve(success, box=BIG):
    t = np.geomspace(T0, T1, 400)
    curve = VMobject().set_points_as_corners([P(x, y) for x, y in zip(box.x(t), box.y(success(t)))])
    return curve.set_fill(opacity=0).set_stroke(CURVE_COLOR, box.curve_px * STROKE_PER_PX)


def build_callout(success, seconds, offset, box=BIG, label=None, color=FRESH_TAN, stem_px=2.2, stem_opacity=0.8):
    """-> (dashed line up from the time axis, point on the curve, value). The value is the success rate, or label."""
    x, y, (dx, dy, anchor) = box.x(seconds), box.y(success(seconds)), offset
    stem = DashedLine(P(x, box.axis), P(x, y), dash_length=8 * PX)
    stem.set_stroke(color, stem_px * STROKE_PER_PX, stem_opacity)
    point = Circle(radius=POINT_R * PX).set_fill(color, 1).set_stroke(BACKGROUND, 3 * STROKE_PER_PX).move_to(P(x, y))
    return stem, point, text_at(label or f"{100 * success(seconds):.1f}%", VALUE_SIZE, x + dx, y + dy, anchor)


def name_below(box=BIG, name=MODEL):
    """The model's name as the caption under its scatter plot."""
    return text_at(name, box.name, (box.x0 + box.x1) / 2, box.axis + box.name_base, "center")


def build_half(box, seconds, label):
    """-> (dotted line up from the time axis, dot, value) for the 50% point at this many seconds."""
    x, y = box.x(seconds), box.y(0.5)
    stem = DashedLine(P(x, box.axis), P(x, y), dash_length=5 * PX, positive_space_ratio=0.5)
    stem.set_stroke(FRESH_TAN, 2.2 * STROKE_PER_PX, 0.9)
    dot = Circle(radius=HALF_R * PX).set_fill(FRESH_TAN, 1).set_stroke(BACKGROUND, 2.5 * STROKE_PER_PX).move_to(P(x, y))
    return stem, dot, text_at(label, HALF_SIZE, x + 15, y - 1, "left")


def grid_title():
    size, base = GRID_TITLE
    return text_at(RUNS_X_TITLE, size, COL0 + (COL_STEP * (COLS - 1) + PLOT_W) / 2, base, "center", color=CHILL_BROWN)


# ----------------------------------------------------------------------------- beat 7: the METR plot
def FX(d):
    return FX0 + (FX1 - FX0) * (d - FD0).days / (FD1 - FD0).days


def FY(seconds):
    return FY0 + (FY1 - FY0) * np.log(seconds / FT0) / np.log(FT1 / FT0)


def trend(d):
    """METR's trend line, in seconds."""
    return TREND_2019 * 2 ** ((d - date(2019, 1, 1)).days / DOUBLING_DAYS)


def build_final_axes():
    """-> dict of VGroups: grid (first line is the x axis), ticks, y_labels, x_labels, titles, title."""
    w = GRID_PX * STROKE_PER_PX
    grid = VGroup(Line(P(FX0, FY0), P(FX1, FY0)).set_stroke(CHILL_BROWN, w, 0.9))
    ticks, y_labels, x_labels = VGroup(), VGroup(), VGroup()
    for t, s in F_TICKS:
        grid.add(Line(P(FX0, FY(t)), P(FX1, FY(t))).set_stroke(CHILL_BROWN, w, GRID_OPACITY))
        y_labels.add(text_at(s, TICK_SIZE, FX0 - 18, FY(t) + 0.36 * TICK_SIZE, "right", color=CHILL_BROWN))
    for year in range(2019, 2028):
        x = FX(date(year, 1, 1))
        ticks.add(Line(P(x, FY0), P(x, FY0 + 9)).set_stroke(CHILL_BROWN, w, 0.9))
        x_labels.add(text_at(str(year), TICK_SIZE, x, FY0 + 20 + TICK_SIZE, "center", color=CHILL_BROWN))
    y_title = text_at(F_Y_TITLE, TICK_SIZE, 0, 0, "center", color=CHILL_BROWN)
    y_title.rotate(90 * DEGREES).move_to(P(72, (FY0 + FY1) / 2))
    titles = VGroup(text_at(F_X_TITLE, TICK_SIZE, (FX0 + FX1) / 2, FY0 + 92, "center", color=CHILL_BROWN), y_title)
    string, size, base = F_TITLE
    title = text_at(string, size, (FX0 + FX1) / 2, base, "center")
    return dict(grid=grid, ticks=ticks, y_labels=y_labels, x_labels=x_labels, titles=titles, title=title)


def build_trend(first, last):
    """-> (band, dashed line up to the first model, solid line, dashed line from the last model on)."""
    days = [date.fromisoformat(d) for d, _, _ in BAND_SHAPE]
    x = np.linspace(FX0, FX1, 500)                                  # fine steps, so that the cut at the edges is clean
    low, high = [np.interp(x, [FX(d) for d in days], [FY(b[k]) for b in BAND_SHAPE]).clip(FY1, FY0) for k in (1, 2)]
    band = VMobject().set_points_as_corners([P(*q) for q in [*zip(x, high), *zip(x[::-1], low[::-1]), (x[0], high[0])]])
    band.set_stroke(width=0).set_fill(BAND_COLOR, BAND_OPACITY)
    end = date(2019, 1, 1) + timedelta(days=DOUBLING_DAYS * float(np.log2(FT1 / TREND_2019)))       # leaves at the top
    ends = [P(FX(d), FY(trend(d))) for d in (FD0, first, last, min(end, FD1))]
    w = 4.0 * STROKE_PER_PX
    before = DashedLine(ends[0], ends[1], dash_length=14 * PX, positive_space_ratio=0.6).set_stroke(TREND_COLOR, w, 0.7)
    after = DashedLine(ends[2], ends[3], dash_length=14 * PX, positive_space_ratio=0.6).set_stroke(TREND_COLOR, w, 0.7)
    return band, before, Line(ends[1], ends[2]).set_stroke(TREND_COLOR, w), after


class Horizon:
    """One model on the METR plot: dot, name, error bar, and the thin line to the name if it had to move away."""

    def __init__(self, row):
        self.model, self.date = row["model"], date.fromisoformat(row["released"])
        p50, low, high = [60 * float(row[k]) for k in ("p50_minutes", "ci_low", "ci_high")]
        self.main = row["in_figure"] == "1"
        op, x, y = 1.0 if self.main else F_MINOR_OPACITY, FX(self.date), FY(p50)
        self.center = P(x, y)
        self.dot = Circle(radius=(F_DOT_R if self.main else 0.8 * F_DOT_R) * PX).move_to(self.center)
        self.dot.set_fill(FRESH_TAN if self.main else CHILL_BROWN, 1).set_stroke(BACKGROUND, 2.5 * STROKE_PER_PX)

        y_low, y_high = FY(max(low, FT0)), FY(high)
        self.bar = VGroup(Line(P(x, y_low), P(x, y_high)), Line(P(x - 5, y_high), P(x + 5, y_high)))
        if low > FT0:                                               # GPT-2's goes off the plot
            self.bar.add(Line(P(x - 5, y_low), P(x + 5, y_low)))
        self.bar.set_stroke(CHILL_BROWN, 2.4 * STROKE_PER_PX, op)

        size, color = (F_NAME, FRESH_TAN) if self.main else (F_MINOR_NAME, CHILL_BROWN)
        kind, *where = F_LABELS[self.model]
        self.leader = VGroup()
        if kind == "side":
            dx, dy, anchor = where
            self.name = text_at(GRID[self.model], size, x + dx, y + dy, anchor, color=color)
        else:
            base = FY(where[0])
            side = -1 if kind == "above" else 1
            self.name = text_at(GRID[self.model], size, x + side * 7, base, "right" if kind == "above" else "left", color=color)
            a, b = (y_high - 3, base - CAP * size) if kind == "above" else (y_low + 3, base)
            self.leader.add(Line(P(x, a), P(x, b)).set_stroke(CHILL_BROWN, 1.2 * STROKE_PER_PX, 0.55))


def load_final():
    """-> [Horizon, ...] by release date."""
    with open(FINAL, newline="") as f:
        return [Horizon(r) for r in csv.DictReader(f)]


# ----------------------------------------------------------------------------- P45_49: the METR plot, with a zoom
def GY(seconds):
    """y pixel on the TH1.1 plot, not zoomed."""
    return FY0 + (FY1 - FY0) * np.log(seconds / G_BOTTOM) / np.log(G_TOP / G_BOTTOM)


class Zoom:
    """Zooms the time axis of the TH1.1 plot: the bottom stays put, and everything above moves towards it by the factor k.
    Lines stretch; dots and text (added with the y pixel they belong to) move but keep their size, and are hidden while
    they're above the plot."""

    @staticmethod
    def k(top):
        """The factor that brings this many seconds to the top of the plot."""
        return float(np.log(G_TOP / G_BOTTOM) / np.log(top / G_BOTTOM))

    def __init__(self):
        self.parts = []

    def add(self, mobject, y=None, hide=False):
        subs = [(m, m.get_points().copy(), m.get_fill_opacity(), m.get_stroke_opacity())
                for m in mobject.get_family() if m.has_points()]
        self.parts.append((subs, y, hide))
        return mobject

    def set(self, k):
        bottom = P(0, FY0)[1]
        for subs, y, hide in self.parts:
            f = 1.0
            if hide:                                                # y: where it is now, in pixels
                f = float(np.clip((FY0 + (y - FY0) * k - 100) / 18, 0, 1))
            for m, points, fill, stroke in subs:
                new = points.copy()
                if y is None:
                    new[:, 1] = bottom + k * (points[:, 1] - bottom)
                else:
                    new[:, 1] += (k - 1) * (P(0, y)[1] - bottom)
                m.set_points(new)
                if hide:
                    m.set_fill(opacity=float(fill * f)).set_stroke(opacity=float(stroke * f))
        return self


def build_axes_11(zoom):
    """-> dict of VGroups: grid (first line is the x axis), ticks, y_labels, x_labels, titles, title."""
    axes = build_final_axes()
    w = GRID_PX * STROKE_PER_PX
    axes["grid"], axes["y_labels"] = VGroup(axes["grid"][0]), VGroup()
    for t, s in G_TICKS:
        y = GY(t)
        line = Line(P(FX0, y), P(FX1, y)).set_stroke(CHILL_BROWN, w, GRID_OPACITY if t > G_BOTTOM else 0)
        label = text_at(s, TICK_SIZE, FX0 - 18, y + 0.36 * TICK_SIZE, "right", color=CHILL_BROWN)
        axes["grid"].add(zoom.add(line, y, hide=True))
        axes["y_labels"].add(zoom.add(label, y, hide=True))
    return axes


class Horizon11:
    """One model on the TH1.1 plot: dot, name, error bar, leader (the thin line to a name that had to move away)."""

    def __init__(self, row, zoom):
        self.model, self.date = row["model"], date.fromisoformat(row["released"])
        self.p50, low, high = [60 * float(row[k]) for k in ("p50_minutes", "ci_low", "ci_high")]
        opus = self.model == OPUS_ON_PLOT
        x, y = FX(self.date), GY(self.p50)
        self.center = P(x, y)
        self.dot = Circle(radius=F_DOT_R * PX).set_fill(OPUS_COLOR if opus else FRESH_TAN, 1)
        self.dot.set_stroke(BACKGROUND, 2.5 * STROKE_PER_PX)
        zoom.add(self.dot.move_to(self.center), y)

        y_low, y_high = GY(max(low, G_BOTTOM)), GY(high)
        self.bar = VGroup(Line(P(x, y_low), P(x, y_high)), Line(P(x - 5, y_high), P(x + 5, y_high)))
        if low > G_BOTTOM:                                          # GPT-2's goes off the plot
            self.bar.add(Line(P(x - 5, y_low), P(x + 5, y_low)))
        zoom.add(self.bar.set_stroke(OPUS_COLOR if opus else CHILL_BROWN, (3.2 if opus else 2.4) * STROKE_PER_PX, 1))

        size = G_OPUS_NAME if opus else F_NAME
        kind, *where = G_LABELS[self.model]
        self.leader = VGroup()
        if kind == "side":
            dx, dy, anchor = where
            self.name = zoom.add(text_at(self.model, size, x + dx, y + dy, anchor, color=OPUS_COLOR if opus else FRESH_TAN), y)
        else:
            base, side = GY(where[0]), -1 if kind == "above" else 1
            self.name = zoom.add(text_at(self.model, size, x + side * 7, base, "right" if side < 0 else "left"), base)
            a, b = (y_high - 3, base - CAP * size) if side < 0 else (y_low + 3, base)
            self.leader.add(Line(P(x, a), P(x, b)).set_stroke(CHILL_BROWN, 1.2 * STROKE_PER_PX, 0.55))
            zoom.add(self.leader)


def load_11(zoom):
    """-> [Horizon11, ...] by release date; Claude 4.6 Opus is the last."""
    with open(FINAL_11, newline="") as f:
        return [Horizon11(r, zoom) for r in csv.DictReader(f)]


def build_trend_11(models, zoom):
    """METR's fit to these models: log2(time horizon) against release date, with the 95% interval of the fit.
    -> (band, line up to the last of them, dashed line from there on)."""
    days, logs = np.array([m.date.toordinal() for m in models], float), np.log2([m.p50 for m in models])
    slope, intercept = np.polyfit(days, logs, 1)
    n, mean = len(days), days.mean()
    error = np.sqrt(((logs - slope * days - intercept) ** 2).sum() / (n - 2))

    d = np.linspace(FD0.toordinal(), FD1.toordinal(), 500)
    margin = 1.96 * error * np.sqrt(1 / n + (d - mean) ** 2 / ((days - mean) ** 2).sum())
    x = np.interp(d, (d[0], d[-1]), (FX0, FX1))
    low, high = [np.minimum(GY(2 ** (slope * d + intercept + m)), FY0) for m in (-margin, margin)]
    band = VMobject().set_points_as_corners([P(*q) for q in [*zip(x, high), *zip(x[::-1], low[::-1]), (x[0], high[0])]])
    band.set_stroke(width=0).set_fill(BAND_COLOR, BAND_OPACITY)

    start = (np.log2(G_BOTTOM) - intercept) / slope                 # where it comes up through the x axis
    a, b, c = [P(np.interp(q, (d[0], d[-1]), (FX0, FX1)), GY(2 ** (slope * q + intercept))) for q in (start, days[-1], d[-1])]
    w = 4.0 * STROKE_PER_PX
    line = Line(a, b).set_stroke(TREND_COLOR, w)
    after = DashedLine(b, c, dash_length=14 * PX, positive_space_ratio=0.6).set_stroke(TREND_COLOR, w, 0.7)
    return [zoom.add(m) for m in (band, line, after)]


def stacked(lines, x, base):
    """Lines of text (string, size) with their left edge at x, the last one's baseline at base."""
    block = VGroup()
    for k, (string, size) in reversed(list(enumerate(lines))):
        block.add(text_at(string, size, x, base, "left", color=SOL_COLOR))
        base -= CAP * size + 8
    return block


class SolPoint:
    """One of METR's estimates for GPT-5.6 Sol: dot, label."""

    def __init__(self, hours, lines, zoom, dodge=0, lift=0):
        x, y = FX(SOL_DATE), GY(hours * 3600)
        self.x, self.center = x - dodge, P(x - dodge, y)
        self.dot = Circle(radius=F_DOT_R * PX).set_fill(SOL_COLOR, 1).set_stroke(BACKGROUND, 2.5 * STROKE_PER_PX)
        zoom.add(self.dot.move_to(self.center), y)
        self.label = zoom.add(stacked(lines, x + SOL_LABEL_X, y + 3 - lift), y)


def build_quote():
    """-> (METR's icon, its name, VGroup of the quote's lines), centered on the screen as one block."""
    path, d, top, gap = QUOTE_ICON
    icon = circle_avatar(path, d).move_to(P(d / 2, top + d / 2))
    name, size, base = QUOTE_NAME
    name = text_at(name, size, d / 2, base, "center", weight="SEMIBOLD")
    lines = VGroup(*[serif_at(q, QUOTE_SIZE, d + gap, QUOTE_BASE + k * QUOTE_LEAD, CHILL_BROWN) for k, q in enumerate(QUOTE)])
    glyphs, whole = [g for line in lines for g in line], squash("".join(QUOTE))
    if len(glyphs) != len(whole):                       # a ligature merged two letters: can't color by letter
        raise ValueError("glyph count mismatch in the quote")
    for phrase in QUOTE_WHITE:
        a = whole.index(squash(phrase))
        VGroup(*glyphs[a:a + len(squash(phrase))]).set_fill(WHITE, 1)
    block = Group(icon, name, lines)
    block.shift(block.get_center()[0] * LEFT)
    return icon, name, lines


class Panel:
    """One model's plot in the grid: axes, curve, runs, name."""

    def __init__(self, i, model):
        self.box, self.success = grid_box(i), fit_logistic(model)
        self.axes = build_runs_axes(self.box)
        del self.axes["title"]
        kept = [k for k, (t, _) in enumerate(T_TICKS) if t in GRID_TICKS]
        for part in ("ticks", "x_labels"):
            self.axes[part] = VGroup(*[self.axes[part][k] for k in kept])
        if i % COLS:
            del self.axes["names"]                  # Success / Fail only in front of each row
        self.curve = build_curve(self.success, self.box)
        self.runs = Runs(load_runs(model), self.box)
        self.name = name_below(self.box, GRID[model])


class Runs(DotCloud):
    """One dot per run. Starts out finished; show(cursor) pops the dots in from left to right (cursor = x pixel)."""
    POP, SCATTER = 22, 60            # pixels of sweep a dot takes to come in, and how raggedly the dots start

    def __init__(self, runs, box=BIG, seed=3):
        # placed in the big plot first, then moved to the box: the same dots, so one can morph into the other
        self.r = box.run_r * PX
        rng = np.random.default_rng(seed)
        xy = np.zeros((len(runs), 2))
        edges = sorted({t for region in REGIONS for t in region if t})
        for i, (seconds, passed) in enumerate(runs):
            # of 60 random spots around its place, take the one farthest from the dots already there
            # (the sideways nudge never takes a dot over the edge of a shaded area)
            x = BIG.x(seconds)
            left = max([x - X_JITTER] + [min(x, BIG.x(t) + BIG.run_r) for t in edges if t < seconds])
            right = min([x + X_JITTER] + [max(x, BIG.x(t) - BIG.run_r) for t in edges if t >= seconds])
            spots = np.stack([rng.uniform(left, right, 60),
                              BIG.y(passed) + rng.uniform(-BAND, BAND, 60)], axis=1)
            gap = np.linalg.norm(spots[:, None] - xy[None, :i], axis=2).min(axis=1) if i else np.zeros(60)
            xy[i] = spots[gap.argmax()]
        placed = zip(np.interp(xy[:, 0], (BIG.x0, BIG.x1), (box.x0, box.x1)), box.y((xy[:, 1] - BIG.fail) / (BIG.success - BIG.fail)))
        super().__init__([P(*p) for p in placed], color=COLOR, opacity=RUN_OPACITY, radius=self.r)
        self.starts = xy[:, 0] + rng.uniform(0, self.SCATTER, len(runs))
        self.done = self.starts.max() + self.POP

    def show(self, cursor):
        f = np.clip((cursor - self.starts) / self.POP, 0, 1)
        self.set_radii(self.r * np.maximum(1 - (1 - f) ** 3, 1e-4))
        return self


class Sweep(Animation):
    """Runs popping in from left to right."""

    def interpolate(self, alpha):
        runs = self.mobject
        runs.show(interpolate(runs.starts.min(), runs.done, self.rate_func(alpha)))


class FadeRuns(Animation):
    """Fades a cloud of runs out: where dots are stacked, plain transparency hardly shows until the very end, so they
    shrink as well."""

    def __init__(self, runs, **kwargs):
        super().__init__(runs, remover=True, **kwargs)

    def interpolate(self, alpha):
        f = 1 - self.rate_func(alpha)
        self.mobject.set_radii(np.full(self.mobject.get_num_points(), max(self.mobject_r * f, 1e-5)))
        self.mobject.set_opacity(float(RUN_OPACITY * f ** 3))

    def begin(self):
        self.mobject_r = float(self.mobject.get_radii().max())
        super().begin()


class DrawDashes(Animation):
    """A dashed line drawing on dash by dash (ShowCreation applies at()'s window to each dash, not to the line)."""

    def interpolate(self, alpha):
        done = self.rate_func(alpha) * len(self.mobject)
        for k, (dash, full) in enumerate(zip(self.mobject, self.starting_mobject)):
            dash.set_stroke(opacity=float(full.get_stroke_opacity() * np.clip(done - k, 0, 1)))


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


class GridStill(Scene):
    """The finished grid, not animated."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        horizons = load_horizons()
        for i, model in enumerate(GRID):
            p = Panel(i, model)
            self.add(*p.axes.values(), p.curve, p.runs, p.name, *build_half(p.box, horizons[model], PUBLISHED[model]))
        self.add(grid_title())
        self.wait(1)


class FinalStill(Scene):
    """The finished METR plot, not animated."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        models = load_final()
        minor_first = sorted(models, key=lambda m: m.main)
        self.add(*build_final_axes().values(), *build_trend(models[0].date, models[-1].date))
        for part in ("leader", "bar", "dot", "name"):
            self.add(*[getattr(m, part) for m in minor_first])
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
    HOLD_VALUES = 1.0
    VALUES_OUT = 0.8
    SHRINK = 2.5              # the Sonnet plot into the corner
    HOLD_SHRUNK = 0.5
    PANEL, PANEL_LAG = 3.0, 0.22        # seconds one panel takes to draw, and the next one's delay as a share of that
    HOLD_GRID = 2.0
    HALF, HALF_LAG = 1.2, 0.3           # the same for the 50% points
    HOLD_HALVES = 3.0
    GRID_OUT = 1.4            # the grid fading, the METR plot's axes coming in
    TRAVEL, TRAVEL_LAG = 1.8, 0.11      # one model's trip, and the next one's delay as a share of that
    HOLD_LANDED = 1.0
    BARS = 1.2
    HOLD_BARS = 1.0
    DRAW_TREND = 4.0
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
        T, called = self.CALLOUT_IN, []
        for seconds, offset in CALLOUTS:
            stem, point, value = build_callout(success, seconds, offset)
            tick_label = plot["x_labels"][[t for t, _ in T_TICKS].index(seconds)]
            self.play(
                at(tick_label.animate.set_fill(FRESH_TAN).build(), 0, 0.4 * T, T),
                at(DrawDashes(stem), 0, 0.6 * T, T),
                at(GrowFromCenter(point), 0.5 * T, 0.8 * T, T),
                at(FadeIn(value, 10 * PX * UP), 0.6 * T, T, T),
            )
            called += [stem, point, value]
            self.wait(self.HOLD_CALLOUT)
        self.wait(self.HOLD_VALUES)

        # ---------------------------------------------------------------- beat 5: into the grid, then the other models
        panels = [Panel(i, model) for i, model in enumerate(GRID)]
        first, T = panels[0], self.VALUES_OUT
        self.play(*[FadeOut(m) for m in called],
                  *[t.animate.set_fill(CHILL_BROWN) for t in plot["x_labels"]], run_time=T)

        # the labels there's no room for in the grid fade on the way
        kept = [k for k, (t, _) in enumerate(T_TICKS) if t in GRID_TICKS]
        small = build_runs_axes(first.box)
        moves = [Transform(plot[part], small[part]) for part in ("levels", "names", "axis")]
        for part in ("ticks", "x_labels"):
            items = list(plot[part])
            self.remove(plot[part])
            self.add(*items)
            for k, item in enumerate(items):
                if k not in kept:
                    small[part][k].set_opacity(0)
                moves.append(Transform(item, small[part][k]))
        self.add(runs, name)
        moves += [Transform(plot["title"], grid_title()), Transform(curve, first.curve), Transform(runs, first.runs),
                  Transform(name, first.name)]
        self.play(*moves, run_time=self.SHRINK, rate_func=smooth)
        self.wait(self.HOLD_SHRUNK)

        # each panel: axes and name, then its runs sweep in with the curve following
        T = self.PANEL * (1 + self.PANEL_LAG * (len(panels) - 2))
        anims = []
        for k, p in enumerate(panels[1:]):
            t0, d = k * self.PANEL_LAG * self.PANEL, self.PANEL
            self.add(p.curve, p.runs)                                           # the curve behind the dots
            p.runs.show(0)
            anims += [at(FadeIn(VGroup(*p.axes.values(), p.name)), t0, t0 + 0.3 * d, T),
                      at(Sweep(p.runs), t0 + 0.15 * d, t0 + 0.75 * d, T, linear),
                      at(ShowCreation(p.curve), t0 + 0.4 * d, t0 + d, T)]
        self.play(*anims)
        self.wait(self.HOLD_GRID)

        # ---------------------------------------------------------------- beat 6: the 50% points
        horizons = load_horizons()
        T = self.HALF * (1 + self.HALF_LAG * (len(panels) - 1))
        anims, dots = [], {}
        for k, (model, p) in enumerate(zip(GRID, panels)):
            t0, d = k * self.HALF_LAG * self.HALF, self.HALF
            stem, dot, value = build_half(p.box, horizons[model], PUBLISHED[model])
            dots[model] = dot
            anims += [at(DrawDashes(stem), t0, t0 + 0.5 * d, T), at(GrowFromCenter(dot), t0 + 0.4 * d, t0 + 0.75 * d, T),
                      at(FadeIn(value, 6 * PX * UP), t0 + 0.55 * d, t0 + d, T)]
        self.play(*anims)
        self.wait(self.HOLD_HALVES)

        # ---------------------------------------------------------------- beat 7: the dots and names onto the METR plot
        names = {model: p.name for model, p in zip(GRID, panels)}
        names[MODEL] = name                                         # the one that has been there since beat 1
        travelers = [*dots.values(), *names.values()]
        self.remove(*travelers)                                     # (takes the names out of the groups they came in with)
        rest = [m for m in self.mobjects if m is not self.camera.frame]
        self.add(*travelers)
        final, models = build_final_axes(), load_final()
        T = self.GRID_OUT + self.TRAVEL * (1 + self.TRAVEL_LAG * (len(models) - 1))
        g, w = self.GRID_OUT, T - self.GRID_OUT
        anims = [at(FadeRuns(m) if isinstance(m, Runs) else FadeOut(m), 0, 0.7 * g, T) for m in rest]
        anims += [at(FadeIn(final[part]), 0.5 * g, 1.5 * g, T) for part in ("grid", "titles", "title")]
        # the axis labels come in along with the models, bottom to top and left to right, when the names that start out
        # on top of them have left
        x_labels = [VGroup(*pair) for pair in zip(final["ticks"], final["x_labels"])]
        for labels, a, b in ((final["y_labels"], 0.0, 0.75), (x_labels, 0.2, 0.75)):
            for k, label in enumerate(labels):
                t0 = g + w * (a + (b - a) * k / (len(labels) - 1))
                anims.append(at(FadeIn(label), t0, t0 + 0.5, T))
        for k, m in enumerate(models):                              # oldest model first
            t0 = g + k * self.TRAVEL_LAG * self.TRAVEL
            anims += [at(Transform(dots[m.model], m.dot), t0, t0 + self.TRAVEL, T),
                      at(Transform(names[m.model], m.name), t0, t0 + self.TRAVEL, T)]
        self.play(*anims)
        self.wait(self.HOLD_LANDED)

        # error bars, growing out of the dots; the dimmer models behind the others
        minor_first = sorted(models, key=lambda m: m.main)
        band, before, line, after = build_trend(models[0].date, models[-1].date)
        bars = [m.bar for m in minor_first]
        self.remove(*travelers)
        self.add(*[m.leader for m in minor_first], *bars, *[dots[m.model] for m in minor_first], *names.values())
        self.play(*[GrowFromPoint(m.bar, m.center) for m in models],
                  *[FadeIn(m.leader) for m in models if len(m.leader)], run_time=self.BARS)
        self.wait(self.HOLD_BARS)

        # the trend, left to right, then its band
        self.remove(*bars, *[m.leader for m in models], *travelers)
        self.add(band, before, line, after, *[m.leader for m in minor_first], *bars,
                 *[dots[m.model] for m in minor_first], *names.values())
        T = self.DRAW_TREND
        self.play(at(DrawDashes(before), 0, 0.1 * T, T, linear), at(ShowCreation(line), 0.1 * T, 0.7 * T, T, linear),
                  at(DrawDashes(after), 0.7 * T, 0.9 * T, T, linear), at(FadeIn(band), 0.6 * T, T, T))
        self.wait(self.END_HOLD)


class P45_49(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    TITLE_IN = 1.5
    HOLD_TITLE = 1.5
    RUNS_AXES_IN = 2.5
    RUNS_SWEEP = 8.0          # the runs coming in, shortest tasks first
    HOLD_RUNS = 2.0
    DRAW_CURVE = 4.0
    HOLD_CURVE = 2.0
    HALF_IN = 1.4
    HOLD_HALF = 3.0
    CLEAR = 1.2               # everything but the title and the dot
    AXES_IN = 2.8             # the title and the dot travel to their place meanwhile
    MODELS_IN = 5.0           # the 16 models before, left to right
    HOLD_MODELS = 0.5
    DRAW_TREND = 2.5
    HOLD_PLOT = 2.0
    BAR = 1.5
    HOLD_BAR = 1.5
    ZOOM = 3.0
    HOLD_OUT = 3.0
    QUOTE_IN = 3.0
    HOLD_QUOTE = 6.0
    QUOTE_OUT = 2.0           # the plot back to full size, Opus in the colors of the others
    HOLD_FULL = 0.5
    SOL_IN = 1.2              # one estimate: dot, then label
    HOLD_SOL = 4.0
    SOL_ZOOM = 2.5, 3.5       # the two zoom outs
    SOL_BAR = 2.0
    END_HOLD = 20.0

    def construct(self):
        # ---------------------------------------------------------------- beat 1: Claude 4.6 Opus, its runs and its fit
        box = OPUS_BOX
        center = (box.x0 + box.x1) / 2
        title = text_at(*OPUS_TITLE[:2], center, OPUS_TITLE[2], "center")
        subtitle = text_at(*OPUS_SUBTITLE[:2], center, OPUS_SUBTITLE[2], "center", color=CHILL_BROWN)
        self.wait(0.5)
        T = self.TITLE_IN
        self.play(at(FadeIn(title, 12 * PX * UP), 0, 0.65 * T, T), at(FadeIn(subtitle, 12 * PX * UP), 0.35 * T, T, T))
        self.wait(self.HOLD_TITLE)

        plot, runs = build_runs_axes(box), Runs(load_runs(OPUS, RUNS_11), box)
        T = self.RUNS_AXES_IN
        self.play(
            at(ShowCreation(plot["axis"][0]), 0, 0.5 * T, T),
            at(LaggedStart(*[FadeIn(VGroup(a, b)) for a, b in zip(plot["ticks"], plot["x_labels"])], lag_ratio=0.1),
               0.1 * T, 0.8 * T, T, linear),
            at(FadeIn(plot["title"]), 0.3 * T, 0.7 * T, T),
            *[at(ShowCreation(m), 0.4 * T, 0.9 * T, T) for m in plot["levels"]],
            *[at(FadeIn(m), 0.5 * T, T, T) for m in plot["names"]],
        )
        runs.show(runs.starts.min())
        self.add(runs)
        self.play(Sweep(runs), run_time=self.RUNS_SWEEP, rate_func=linear)
        self.wait(self.HOLD_RUNS)

        success = fit_logistic(OPUS, RUNS_11, REGULARIZATION_11)
        curve = build_curve(success, box)
        self.add(*plot.values(), curve, runs)                                   # the curve goes behind the dots
        self.play(ShowCreation(curve), run_time=self.DRAW_CURVE, rate_func=smooth)
        self.wait(self.HOLD_CURVE)

        stem, point, value = build_callout(success, success.half, (24, -12, "left"), box,
                                           f"{success.half / 3600:.1f} hrs", OPUS_COLOR, 4.0, 1.0)
        T = self.HALF_IN
        self.play(at(DrawDashes(stem), 0, 0.6 * T, T), at(GrowFromCenter(point), 0.5 * T, 0.8 * T, T),
                  at(FadeIn(value, 10 * PX * UP), 0.6 * T, T, T))
        self.wait(self.HOLD_HALF)

        # ---------------------------------------------------------------- beat 2: onto the METR plot
        zoom = Zoom()
        axes, (*models, opus) = build_axes_11(zoom), load_11(zoom)
        band, line, after = build_trend_11(models, zoom)
        zoom.set(1)                                                             # hides what's above the plot
        text, size, t = INTERVAL
        interval = zoom.add(text_at(text, size, FX(opus.date) + 18, GY(t), "left", color=OPUS_COLOR), GY(t))

        self.play(*[FadeOut(m) for m in (subtitle, curve, stem, value, *plot.values())], FadeRuns(runs), run_time=self.CLEAR)
        T = self.AXES_IN
        self.play(
            at(LaggedStart(*[FadeIn(m) for m in axes["grid"]], lag_ratio=0.08), 0, 0.8 * T, T, linear),
            at(LaggedStart(*[FadeIn(m) for m in axes["y_labels"]], lag_ratio=0.08), 0.1 * T, 0.9 * T, T, linear),
            at(LaggedStart(*[FadeIn(VGroup(a, b)) for a, b in zip(axes["ticks"], axes["x_labels"])], lag_ratio=0.1),
               0.1 * T, 0.9 * T, T, linear),
            at(FadeIn(axes["titles"]), 0.4 * T, T, T),
            at(Transform(point, opus.dot.copy()), 0.1 * T, 0.85 * T, T),
            at(Transform(title, opus.name.copy()), 0.1 * T, 0.85 * T, T),
            at(FadeIn(axes["title"]), 0.6 * T, T, T),
        )
        self.remove(title, point)
        self.add(opus.dot, opus.name)
        T, each = self.MODELS_IN, 1.0
        anims = []
        for k, m in enumerate(models):
            t0 = k * (T - each) / (len(models) - 1)
            anims += [at(GrowFromPoint(m.bar, m.center), t0 + 0.2 * each, t0 + 0.8 * each, T),
                      at(GrowFromCenter(m.dot), t0, t0 + 0.4 * each, T),
                      at(FadeIn(VGroup(m.name, m.leader) if len(m.leader) else m.name), t0 + 0.4 * each, t0 + each, T)]
        self.play(*anims)
        self.wait(self.HOLD_MODELS)

        def stack(*front):
            """Everything on the plot back in order, the trend behind the models."""
            for m in models:
                self.remove(m.bar, m.dot, m.name, m.leader)
            self.add(band, line, after, *[m.leader for m in models], *[m.bar for m in models],
                     *[m.dot for m in models], *[m.name for m in models], *front)
        stack(opus.dot, opus.name)
        T = self.DRAW_TREND
        self.play(at(ShowCreation(line), 0, 0.75 * T, T, linear), at(DrawDashes(after), 0.75 * T, T, T, linear),
                  at(FadeIn(band), 0.5 * T, T, T))
        self.wait(self.HOLD_PLOT)

        self.add(opus.bar, opus.dot)
        self.play(GrowFromPoint(opus.bar, opus.center), run_time=self.BAR)
        self.add(opus.bar, opus.dot, opus.name)
        self.wait(self.HOLD_BAR)

        # out until the whole error bar shows
        k = ValueTracker(1.0)
        line.add_updater(lambda m: zoom.set(k.get_value()))                     # moves everything else as well
        T = self.ZOOM
        self.play(at(k.animate.set_value(Zoom.k(G_TOP_OUT)).build(), 0, T, T), at(FadeIn(interval), 0.75 * T, T, T))
        self.wait(self.HOLD_OUT)
        line.clear_updaters()
        zoom.set(Zoom.k(G_TOP_OUT))

        # ---------------------------------------------------------------- METR's quote, under the plot
        icon, who, quote = build_quote()
        plot = Group(*[m for m in self.mobjects if m is not self.camera.frame])
        icon.set_opacity(0)
        T, up = self.QUOTE_IN, 10 * PX * UP
        self.play(
            at(plot.animate.scale(SHRINK_11, about_point=P(960, SHRINK_TOP)).build(), 0, 0.5 * T, T),
            at(icon.animate.set_opacity(1).build(), 0.35 * T, 0.6 * T, T),
            at(FadeIn(who, up), 0.4 * T, 0.65 * T, T),
            *[at(FadeIn(q, up), (0.4 + 0.15 * i) * T, (0.7 + 0.15 * i) * T, T) for i, q in enumerate(quote)],
        )
        self.wait(self.HOLD_QUOTE)

        # ---------------------------------------------------------------- beat 3: GPT-5.6 Sol
        T = self.QUOTE_OUT
        self.remove(*plot.get_family())
        self.add(*[m for m in plot if m is not interval], interval)
        rest = Group(*[m for m in plot if m not in (interval, opus.dot, opus.bar, opus.name)])
        back = dict(scale_factor=1 / SHRINK_11, about_point=P(960, SHRINK_TOP))
        recolored = [(opus.bar, lambda m: m.set_stroke(CHILL_BROWN, 2.4 * STROKE_PER_PX)),
                     (opus.dot, lambda m: m.set_fill(FRESH_TAN)), (opus.name, lambda m: m.set_fill(FRESH_TAN))]
        self.play(
            *[at(FadeOut(m), 0, 0.35 * T, T) for m in (interval, icon, who, quote)],
            at(rest.animate.scale(**back).build(), 0.25 * T, T, T),
            *[at(ApplyFunction(lambda m, f=f: f(m).scale(**back), m), 0.25 * T, T, T) for m, f in recolored],
        )
        zoom.set(Zoom.k(G_TOP_OUT))
        self.wait(self.HOLD_FULL)

        def arrive(point, *others, label=None):
            """The dot, then its label."""
            zoom.set(k.get_value())
            T = self.SOL_IN
            self.play(at(GrowFromCenter(point.dot), 0, 0.5 * T, T),
                      at(FadeIn(label or point.label, 8 * PX * UP), 0.4 * T, T, T), *[at(a, 0, b * T, T) for a, b in others])

        def zoom_out(top, run_time):
            line.add_updater(lambda m: zoom.set(k.get_value()))
            self.play(k.animate.set_value(Zoom.k(top)), run_time=run_time)
            line.clear_updaters()
            zoom.set(k.get_value())

        failure, success, removed = [SolPoint(h, text, zoom, dodge, lift) for (h, text), dodge, lift
                                     in zip(SOL, (0, 0, SOL_DODGE), (SOL_LIFT, 0, SOL_LIFT_LAST))]
        arrive(failure)
        self.wait(self.HOLD_SOL)

        zoom_out(SOL_TOPS[0], self.SOL_ZOOM[0])
        arrive(success)
        self.wait(self.HOLD_SOL)

        low, high, text, height = SOL_INTERVAL
        low, high, x = GY(low * 3600), GY(high * 3600), removed.x
        bar = VGroup(Line(P(x, low), P(x, high)), *[Line(P(x - 6, y), P(x + 6, y)) for y in (low, high)])
        zoom.add(bar.set_stroke(SOL_COLOR, 3.2 * STROKE_PER_PX))
        label = zoom.add(stacked(text, FX(SOL_DATE) + SOL_LABEL_X, GY(height * 3600)), GY(height * 3600))
        zoom_out(SOL_TOPS[1], self.SOL_ZOOM[1])
        # the first two labels go, the name moves over to the third
        zoom.set(k.get_value())
        name, gone = failure.label[-1], [*failure.label[:-1], success.label]
        self.remove(failure.label)
        self.add(*gone, name)
        arrive(removed, *[(FadeOut(m), 0.5) for m in gone], (Transform(name, removed.label[-1].copy()), 1.0),
               label=VGroup(*removed.label[:-1]))
        self.wait(0.5)
        self.add(bar, removed.dot)
        T = self.SOL_BAR
        self.play(at(GrowFromPoint(bar, removed.dot.get_center()), 0, 0.75 * T, T), at(FadeIn(label), 0.65 * T, T, T))
        self.wait(self.END_HOLD)
