"""
P78-81 - Euclid's proof in Lean  (ManimGL)

    manimgl _2026/ai_progress/p78_81.py P78_81
    manimgl _2026/ai_progress/p78_81.py P78_81Still     # the finished code, not animated
    manimgl _2026/ai_progress/p78_81.py CalloutStill    # the finished callout, not animated
    manimgl _2026/ai_progress/p78_81.py FootnoteStill   # the end of beat 4, not animated
    manimgl _2026/ai_progress/p78_81.py ElaboratorStill # the last frame, not animated

  beat 1  the proof comes in line by line
  beat 2  a box behind the statement, then one behind the proof; both fade
  beat 3  the code shrinks to the left and dims; the contradiction at the heart of the proof in ordinary math, one statement
          at a time, each connected to the line of code that says it, which brightens
  beat 4  the statement comes back to full brightness, and a footnote in the bottom right corner: p > n is true too
  beat 5  the callout and the footnote fade; the code moves back to the middle, at full brightness and the size it has
  beat 6  the code shrinks to the left; an arrow into a block, "elaborator", and an arrow out of it to the beginning of
          what the elaborator makes of the proof. Then one thing it worked out: "let p :=" has become "let p : Nat :="
Mathlib's proof that there are infinitely many primes (Nat.exists_infinite_primes), with syntax highlighting. What counts as
a keyword, a variable or a field is what Lean's language server says (as in VS Code): ℕ and _ are keywords, and names from
the library, like minFac, are not colored. The theorem's name and the numbers are colored as in most editors.
PT Mono like the other code in the video; it has no ℕ ∃ ∧ ⟨ ⟩, so those are Menlo, which is just as wide.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (P, PX, palette, at, ...)
from p17_22 import RED_NO, tex_line         # noqa: E402

BACKGROUND = "#03191a"          # as P77

PROOF = """\
theorem exists_infinite_primes (n : ℕ) : ∃ p, n ≤ p ∧ Nat.Prime p :=
  let p := minFac (n ! + 1)
  have f1 : n ! + 1 ≠ 1 := ne_of_gt <| succ_lt_succ <| factorial_pos _
  have pp : Nat.Prime p := minFac_prime f1
  have np : n ≤ p :=
    le_of_not_ge fun h =>
      have h₁ : p ∣ n ! := dvd_factorial (minFac_pos _) h
      have h₂ : p ∣ 1 := (Nat.dvd_add_iff_right h₁).2 (minFac_dvd _)
      pp.not_dvd_one h₂
  ⟨p, np, pp⟩"""

CODE_SIZE, CODE_LEAD = 28, 52           # pixels
CODE_COLORS = dict(
    keyword="#ee7d45",                  # orange from P30-34
    name=YELLOW_HL,                     # of the theorem
    variable="#65c8d0",                 # blue from P11-12
    field="#b7a5f0",                    # purple from P30-34
    number="#5fc492",                   # green from P30-34
    plain=FRESH_TAN,
)
KEYWORDS = {"theorem", "let", "have", "fun", "ℕ", "_"}
VARIABLES = {"n", "p", "f1", "pp", "np", "h", "h₁", "h₂"}

MONO, MONO_ADVANCE = "PT Mono", 0.6     # character width, em
FALLBACK, FALLBACK_CHARS = "Menlo", "ℕ∃∀∧⟨⟩"
STAND_INS = {"∣": "|"}                  # the "divides" sign is in neither font

# beat 2: (first line, last line, color); solid, behind the code
BOXES = ((0, 0, "#4a4323"), (1, 9, "#12424a"))
BOX_PAD, BOX_PAD_Y, BOX_RADIUS = 34, 5, 14          # left and right of the code, above and below its lines, corners (pixels)
BOX_LIFT = 18                                       # the statement and its box move up this much, to make room between the boxes

# beat 3
SMALL_SIZE, SMALL_LEAD, SMALL_LEFT = 26, 46, 70
DIM = 0.3
MATH_SIZE, MATH_LEAD = 40, 84
WORD_X, MATH_X = 1325, 1496             # left edges of the two columns
# word, math, and what it is in the code: line, the part that brightens (None: all of it)
ARGUMENT = (
    ("Suppose", R"$p \leq n$", 5, None),
    ("then", R"$p \mid n!$", 6, None),
    ("but also", R"$p \mid n! + 1$", 7, "(minFac_dvd _)"),
    ("so", R"$p \mid 1$", 7, None),
    ("but", R"$p$ is prime: $p \nmid 1$", 8, None),
)
CLASH = (3, 4)                          # the two statements that contradict each other
WIRE_PX, WIRE_GAP = 2, 16               # stroke, and its distance from the code and from the math
WIRE_BEND = 1195                        # the wires run straight up to here, then curve to their statement

# beat 4
FOOTNOTE = R"$^*$technically we could also say that $p > n$."
FOOTNOTE_SIZE, FOOTNOTE_RIGHT, FOOTNOTE_Y = 22, 1850, 1020       # its right end and its baseline


# ----------------------------------------------------------------------------- pieces
def highlight(code):
    """-> [(row, column, string, kind), ...], kind being one of CODE_COLORS."""
    tokens = []
    for row, line in enumerate(code.split("\n")):
        previous = ""
        for m in re.finditer(r"[^\W\d][\w₁₂]*|\d+|\S", line):
            word, before = m.group(), line[:m.start()]
            if before.endswith(".") and re.search(r"(\)|\b(%s))\.$" % "|".join(VARIABLES), before):
                kind = "field"          # pp.not_dvd_one, (...).2, but not Nat.Prime
            elif previous == "theorem":
                kind = "name"
            elif word in KEYWORDS:
                kind = "keyword"
            elif word in VARIABLES:
                kind = "variable"
            else:
                kind = "number" if word.isdigit() else "plain"
            tokens.append((row, m.start(), word, kind))
            previous = word
    return tokens


_glyphs = {}


def code_glyph(char, size, x, y):
    """One bold character in the cell whose left edge is at x, with its baseline at y (pixels). The H on either side fixes
    the scale and the position, whatever the font."""
    if char not in _glyphs:
        _glyphs[char] = Text(f"H{STAND_INS.get(char, char)}H", font=FALLBACK if char in FALLBACK_CHARS else MONO,
                             weight="BOLD", font_size=48)
        if len(_glyphs[char]) != 3:
            raise ValueError(f"glyph count mismatch: {char!r}")
    full = _glyphs[char].copy()
    advance = MONO_ADVANCE * size * PX
    full.scale(2 * advance / (full[2].get_x() - full[0].get_x()))
    full.shift(P(x, y) - 0.5 * advance * RIGHT - np.array([full[0].get_x(), full[0].get_bottom()[1], 0.0]))
    return full[1]


class LeanCode(VGroup):
    """Highlighted code, centered on the screen (or with its left edge at left): one submobject per line, with one submobject
    per non-space character."""

    def __init__(self, code, size=CODE_SIZE, lead=CODE_LEAD, left=None):
        self.rows = code.split("\n")
        self.glyphs = {}                # (row, column) -> character
        advance = MONO_ADVANCE * size
        width = advance * max(map(len, self.rows))
        left = 960 - width / 2 if left is None else left
        first = 540 - lead * (len(self.rows) - 1) / 2 + 0.35 * size         # baseline of the first line
        self.left, self.right, self.advance, self.lead = left, left + width, advance, lead
        self.middle = first - 0.28 * size                                   # height of the middle of the first line
        lines = [VGroup() for _ in self.rows]
        for row, column, string, kind in highlight(code):
            for k, char in enumerate(string, column):
                glyph = code_glyph(char, size, left + k * advance, first + row * lead)
                glyph.set_fill(CODE_COLORS[kind], 1).set_stroke(width=0)
                self.glyphs[row, k] = glyph
                lines[row].add(glyph)
        super().__init__(*lines)

    def part(self, row, string, nth=0):
        """The characters of the nth occurrence of a string in a line, e.g. part(8, "pp.not_dvd_one")."""
        start = [m.start() for m in re.finditer(re.escape(string), self.rows[row])][nth]
        return VGroup(*[self.glyphs[row, k] for k in range(start, start + len(string)) if (row, k) in self.glyphs])

    def end(self, row):
        """Right end of a line, at the middle of its height (pixels)."""
        return self.left + self.advance * len(self.rows[row]), self.middle + row * self.lead


def build_box(code, first, last, color):
    top, bottom = (code.middle + (k - 0.5) * code.lead for k in (first, last + 1))
    left, right = code.left - BOX_PAD, code.right + BOX_PAD
    box = RoundedRectangle(width=(right - left) * PX, height=(bottom - top + 2 * BOX_PAD_Y) * PX, corner_radius=BOX_RADIUS * PX)
    return box.move_to(P((left + right) / 2, (top + bottom) / 2)).set_fill(color, 1).set_stroke(width=0)


def build_small():
    code = LeanCode(PROOF, SMALL_SIZE, SMALL_LEAD, SMALL_LEFT)
    return code.set_fill(opacity=DIM)


def build_argument(code):
    """-> [(word, math, wire, the part of the code), ...]"""
    steps = []
    middle = code.middle + (ARGUMENT[0][2] + ARGUMENT[-1][2]) / 2 * code.lead       # level with the lines it is about
    for k, (word, math, row, part) in enumerate(ARGUMENT):
        y = middle + (k - (len(ARGUMENT) - 1) / 2) * MATH_LEAD
        baseline = y + 0.25 * MATH_SIZE
        (x0, y0), x1 = code.end(row), WORD_X - WIRE_GAP
        wire = VMobject().start_new_path(P(x0 + WIRE_GAP, y0))
        wire.add_line_to(P(WIRE_BEND, y0))
        bend = (WIRE_BEND + x1) / 2
        wire.add_cubic_bezier_curve_to(P(bend, y0), P(bend, y), P(x1, y))
        wire.set_fill(opacity=0).set_stroke(CHILL_BROWN, WIRE_PX * STROKE_PER_PX)
        steps.append((tex_line(word, MATH_SIZE, WORD_X, baseline, CHILL_BROWN),
                      tex_line(math, MATH_SIZE, MATH_X, baseline, FRESH_TAN),
                      wire, code.part(row, part or code.rows[row].strip())))
    return steps


# beat 6
# The beginning of the elaborated proof, as Lean prints it with nothing hidden (EuclidPrimes/ElabShow.lean in the Lean
# project: pp.explicit, no field notation, binder and let types shown, 72 columns).
ELABORATED = """\
fun (n : Nat) =>
  let p : Nat :=
    Nat.minFac
      (@HAdd.hAdd Nat Nat Nat (@instHAdd Nat instAddNat) (Nat.factorial n)
        (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1))));
  have f1 :
    @Ne Nat
      (@HAdd.hAdd Nat Nat Nat (@instHAdd Nat instAddNat) (Nat.factorial n)
        (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1))))
      (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1))) :=
    @ne_of_gt Nat Nat.instPreorder
      (@HAdd.hAdd Nat Nat Nat (@instHAdd Nat instAddNat) (Nat.factorial n)
        (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1))))
      (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1)))"""
TINY_SIZE, TINY_LEAD, TINY_LEFT = 16, 30, 40                    # the proof
ELAB_SIZE, ELAB_LEAD, ELAB_LEFT = 17, 31, 1026                  # what the elaborator makes of it
ELAB_FADE = 4                                                   # this many of its last lines fade out: it goes on
BLOCK = (784, 954, 76)                                          # left, right, height; level with the middle of the code
BLOCK_LABEL, LABEL_SIZE = "elaborator", 24
ARROW_GAP, ARROW_TIP = 12, 12                                   # between an arrow and what it joins; length of its tip
LINE_PX = 2
# the callout: line of the proof, line of the elaborated proof, and what is new in it
TYPED = (1, 1, ": Nat")
MARK_PAD = 5


def build_arrow(x0, x1, y=540):
    line = Line(P(x0, y), P(x1 - ARROW_TIP, y)).set_stroke(FRESH_TAN, LINE_PX * STROKE_PER_PX)
    tip = Polygon(P(x1, y), P(x1 - ARROW_TIP, y - 0.5 * ARROW_TIP), P(x1 - ARROW_TIP, y + 0.5 * ARROW_TIP))
    return VGroup(line, tip.set_fill(FRESH_TAN, 1).set_stroke(width=0))


def build_elaborator():
    """-> the proof, arrow in, block (box, label), arrow out, the elaborated proof, the opacity of each of its lines"""
    tiny = LeanCode(PROOF, TINY_SIZE, TINY_LEAD, TINY_LEFT)
    elaborated = LeanCode(ELABORATED, ELAB_SIZE, ELAB_LEAD, ELAB_LEFT)
    count = len(elaborated)
    opacity = [min(1, (count - k) / (ELAB_FADE + 1)) for k in range(count)]
    for line, a in zip(elaborated, opacity):
        line.set_fill(opacity=a)
    left, right, height = BLOCK
    box = RoundedRectangle(width=(right - left) * PX, height=height * PX, corner_radius=BOX_RADIUS * PX)
    box.move_to(P((left + right) / 2, 540)).set_fill(opacity=0).set_stroke(FRESH_TAN, LINE_PX * STROKE_PER_PX)
    label = px_text(BLOCK_LABEL, LABEL_SIZE, 0, 0)
    label.move_to(box)
    arrows = (build_arrow(tiny.right + ARROW_GAP, left - ARROW_GAP), build_arrow(right + ARROW_GAP, ELAB_LEFT - ARROW_GAP))
    return tiny, arrows[0], VGroup(box, label), arrows[1], elaborated, opacity


def build_mark(code, row, string):
    """A yellow outline around part of a line."""
    part = code.part(row, string)
    width, height = part.get_width() / PX + 2 * MARK_PAD, 0.7 * code.lead + 2 * MARK_PAD
    mark = RoundedRectangle(width=width * PX, height=height * PX, corner_radius=6 * PX)
    mark.move_to(np.array([part.get_x(), P(0, code.middle + row * code.lead)[1], 0.0]))
    return mark.set_fill(opacity=0).set_stroke(YELLOW_HL, LINE_PX * STROKE_PER_PX)


def typed(tiny, elaborated, opacity):
    """The callout: (line, its opacity) for every line that dims, and the outline around what is new."""
    row0, row1, new = TYPED
    dims = [(line, DIM) for k, line in enumerate(tiny) if k != row0]
    dims += [(line, min(DIM, a)) for k, (line, a) in enumerate(zip(elaborated, opacity)) if k != row1]
    return dims, build_mark(elaborated, row1, new)


def build_footnote():
    note = tex_line(FOOTNOTE, FOOTNOTE_SIZE, 0, FOOTNOTE_Y, CHILL_BROWN)
    return note.shift((P(FOOTNOTE_RIGHT, 0)[0] - note.get_right()[0]) * RIGHT)


# ----------------------------------------------------------------------------- scenes
class P78_81Still(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        self.add(LeanCode(PROOF))
        self.wait(1)


class CalloutStill(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        self.code = code = build_small()
        steps = build_argument(code)
        for *_, part in steps:
            part.set_fill(opacity=1)
        for k in CLASH:
            steps[k][1].set_fill(RED_NO)
        self.add(code, *[m for word, math, wire, _ in steps for m in (word, math, wire)])
        self.wait(1)


class FootnoteStill(CalloutStill):
    def construct(self):
        super().construct()
        self.code[0].set_fill(opacity=1)
        self.add(build_footnote())
        self.wait(1)


class ElaboratorStill(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        tiny, arrow_in, block, arrow_out, elaborated, opacity = build_elaborator()
        dims, mark = typed(tiny, elaborated, opacity)
        for line, a in dims:
            line.set_fill(opacity=a)
        self.add(tiny, arrow_in, block, arrow_out, elaborated, mark)
        self.wait(1)


class P78_81(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    RUN = 3.0                 # the whole proof coming in, line by line
    FADE = 0.6                # seconds one line takes
    HOLD_CODE = 3.0
    BOX_IN = 0.8
    HOLD_BOX = 3.0            # after each box
    BOX_OUT = 0.8
    TO_SMALL = 1.5
    STEP_IN = 1.4             # one statement: its line brightens, the wire draws, the math fades in
    HOLD_STEP = 1.5
    CLASH_IN = 0.8
    HOLD_CLASH = 3.0
    FOOTNOTE_IN = 1.0         # the statement brightens, the footnote fades in
    HOLD_FOOTNOTE = 4.0
    TO_MIDDLE = 3.0           # the callout fades, the code moves back to the middle and brightens
    HOLD_MIDDLE = 3.0
    TO_LEFT = 1.5             # the code shrinks to the left
    FLOW_IN = 1.6             # arrow, block, arrow
    ELAB_RUN = 2.5            # the elaborated proof coming in, line by line
    HOLD_ELAB = 4.0
    TYPED_IN = 1.0            # everything dims but the two "let p" lines, and ": Nat" gets its outline
    END_HOLD = 20.0

    def construct(self):
        # ---------------------------------------------------------------- beat 1
        up, code = 12 * PX * UP, LeanCode(PROOF)
        step = (self.RUN - self.FADE) / (len(code) - 1)
        self.wait(0.3)
        self.play(*[at(FadeIn(line, up), k * step, k * step + self.FADE, self.RUN) for k, line in enumerate(code)])
        self.wait(self.HOLD_CODE)

        # ---------------------------------------------------------------- beat 2
        boxes = VGroup(*[build_box(code, *b) for b in BOXES]).set_fill(opacity=0)
        boxes[0].shift(BOX_LIFT * PX * UP)
        self.clear()
        self.add(boxes, code)                                   # the boxes are behind the code
        for box, lift in zip(boxes, (BOX_LIFT, 0)):
            self.play(box.animate.set_fill(opacity=1), code[0].animate.shift(lift * PX * UP), run_time=self.BOX_IN)
            self.wait(self.HOLD_BOX)
        self.play(boxes.animate.set_fill(opacity=0), code[0].animate.shift(BOX_LIFT * PX * DOWN), run_time=self.BOX_OUT)
        self.remove(boxes)

        # ---------------------------------------------------------------- beat 3
        small = build_small()
        self.play(ReplacementTransform(code, small), run_time=self.TO_SMALL)
        steps, T = build_argument(small), self.STEP_IN
        for word, math, wire, part in steps:
            self.play(at(part.animate.set_fill(opacity=1).build(), 0, 0.4 * T, T),
                      at(ShowCreation(wire), 0.15 * T, 0.75 * T, T),
                      at(FadeIn(VGroup(word, math), 10 * PX * UP), 0.6 * T, T, T))
            self.wait(self.HOLD_STEP)
        self.play(*[steps[k][1].animate.set_fill(RED_NO) for k in CLASH], run_time=self.CLASH_IN)
        self.wait(self.HOLD_CLASH)

        # ---------------------------------------------------------------- beat 4
        note = build_footnote()
        self.play(small[0].animate.set_fill(opacity=1), FadeIn(note, 10 * PX * UP), run_time=self.FOOTNOTE_IN)
        self.wait(self.HOLD_FOOTNOTE)

        # ---------------------------------------------------------------- beat 5
        callout, T = VGroup(note, *[m for word, math, wire, _ in steps for m in (word, math, wire)]), self.TO_MIDDLE
        middle = (960 - (small.left + small.right) / 2) * PX * RIGHT
        self.play(at(FadeOut(callout), 0, 0.5 * T, T), at(small.animate.shift(middle).set_fill(opacity=1).build(), 0.2 * T, T, T))
        self.wait(self.HOLD_MIDDLE)

        # ---------------------------------------------------------------- beat 6
        tiny, arrow_in, block, arrow_out, elaborated, opacity = build_elaborator()
        self.play(ReplacementTransform(small, tiny), run_time=self.TO_LEFT)
        T = self.FLOW_IN
        self.play(at(ShowCreation(arrow_in[0]), 0, 0.3 * T, T), at(FadeIn(arrow_in[1]), 0.25 * T, 0.35 * T, T),
                  at(FadeIn(block), 0.3 * T, 0.7 * T, T),
                  at(ShowCreation(arrow_out[0]), 0.65 * T, 0.95 * T, T), at(FadeIn(arrow_out[1]), 0.9 * T, T, T))
        step = (self.ELAB_RUN - self.FADE) / (len(elaborated) - 1)
        self.play(*[at(FadeIn(line, up), k * step, k * step + self.FADE, self.ELAB_RUN) for k, line in enumerate(elaborated)])
        self.wait(self.HOLD_ELAB)
        dims, mark = typed(tiny, elaborated, opacity)
        self.play(*[line.animate.set_fill(opacity=a) for line, a in dims], ShowCreation(mark), run_time=self.TYPED_IN)
        self.wait(self.END_HOLD)
