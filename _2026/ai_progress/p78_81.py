"""
P78-81 - Euclid's proof in Lean  (ManimGL)

    manimgl _2026/ai_progress/p78_81.py P78_81
    manimgl _2026/ai_progress/p78_81.py P78_81Still     # the finished code, not animated
    manimgl _2026/ai_progress/p78_81.py CalloutStill    # the finished callout, not animated
    manimgl _2026/ai_progress/p78_81.py FootnoteStill   # the end of beat 4, not animated
    manimgl _2026/ai_progress/p78_81.py ElaboratorStill # the end of beat 6, not animated
    manimgl _2026/ai_progress/p78_81.py TreeBeat        # beat 7 alone, from the end of beat 6
    manimgl _2026/ai_progress/p78_81.py TreeStill       # the whole tree, not animated
    manimgl _2026/ai_progress/p78_81.py KernelBeat      # beat 8 alone, from the whole tree
    manimgl _2026/ai_progress/p78_81.py KernelStill     # the end of beat 8, not animated
    manimgl _2026/ai_progress/p78_81.py SweepBeat       # beat 9 alone (after beat 8 in a hurry)

  beat 1  the proof comes in line by line
  beat 2  a box behind the statement, then one behind the proof; both fade
  beat 3  the code shrinks to the left and dims; the contradiction at the heart of the proof in ordinary math, one statement
          at a time, each connected to the line of code that says it, which brightens
  beat 4  the statement comes back to full brightness, and a footnote in the bottom right corner: p > n is true too
  beat 5  the callout and the footnote fade; the code moves back to the middle, at full brightness and the size it has
  beat 6  the code shrinks to the left; an arrow into a block, "elaborator", and an arrow out of it to the beginning of
          what the elaborator makes of the proof, with three dots under it: it goes on. Then one thing it worked out: "let p :=" has become "let p : Nat :="
  beat 7  everything but the elaborated proof fades; it shrinks until all of it is on the screen, and then every piece of
          it flies to its node in the proof tree, which fills the screen. Under a let or a have, what it claims is on
          the left, its proof on the right, and the rest of the proof in the middle
  beat 8  the tree grows around the corner where the contradiction is (not_dvd_one p pp h₂) while the rest dims; the
          rest fades and the corner opens up on the right, beside the proof, which is dim but for the line the corner
          is; a dashed line joins that line to a bracket around the corner. Then what the kernel does with it, from the
          bottom: the lemma's type appears; for each argument, the line of the proof that defines it brightens, a
          dashed arrow runs round from it to the leaf, the leaf's type appears, what has to agree turns green, and what
          is left of the type moves up to the node above. At the top, "p does not divide 1" meets "p divides 1": False
  beat 9  what is beside the corner fades and the corner goes back into the tree, which comes back whole. Then the kernel
          goes through all of it: a dot visits the nodes in the order the kernel is done with them (everything under a
          node, then the node), and each turns green. The types of a few show as they are found: what each "have"
          claims, the False of the corner, and last the type of the root. Then in on the root and its type; the tree
          fades and moves right, out a little, and the whole proof comes back on the left, its statement level with the
          root's type; a box behind each part the two share, as behind the statement in beat 2
The types are Lean's (p78_81_types.json, written by EuclidPrimes/ElabTypes.lean); the order is the kernel's algorithm
replayed on this tree, not a recording of the kernel, and it visits every node, where the kernel skips repeats it has cached.
The tree is the proof term itself, all 437 nodes of it, and which piece of the printed proof belongs to which node is what
Lean says (p78_81_tree.json, written by EuclidPrimes/ElabTree.lean in the Lean project).
Mathlib's proof that there are infinitely many primes (Nat.exists_infinite_primes), with syntax highlighting. What counts as
a keyword, a variable or a field is what Lean's language server says (as in VS Code): ℕ and _ are keywords, and names from
the library, like minFac, are not colored. The theorem's name and the numbers are colored as in most editors.
PT Mono like the other code in the video; it has no ℕ ∃ ∧ ⟨ ⟩, so those are Menlo, which is just as wide.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (P, PX, palette, at, ...)
from p17_22 import GREEN_OK, RED_NO, tex_line         # noqa: E402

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
                glyph.size_px, glyph.kind = size, kind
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
# project: pp.explicit, no field notation, binder and let types shown, wrapped at 80 columns).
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
      (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1)))
      (@Nat.succ_lt_succ
        (@OfNat.ofNat Nat (nat_lit 0) (instOfNatNat (nat_lit 0)))
        (Nat.factorial n) (Nat.factorial_pos n));
  have pp : Nat.Prime p :=
    @Nat.minFac_prime
      (@HAdd.hAdd Nat Nat Nat (@instHAdd Nat instAddNat) (Nat.factorial n)
        (@OfNat.ofNat Nat (nat_lit 1) (instOfNatNat (nat_lit 1))))
      f1;
  have np : @LE.le Nat instLENat n p :=
    @le_of_not_ge Nat Nat.instLinearOrder p n"""
TINY_SIZE, TINY_LEAD, TINY_LEFT = 16, 30, 40                    # the proof
ELAB_SIZE, ELAB_LEAD, ELAB_LEFT = 17, 31, 1026                  # what the elaborator makes of it
ELAB_FADE = 4                                                   # this many of its last lines fade out
DOTS, DOT_PX, DOT_STEP = 3, 4, 11                               # under its middle: how many, diameter, spacing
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
    """-> the proof, arrow in, block (box, label), arrow out, the elaborated proof, the opacity of each of its lines, dots"""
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
    x, y = (elaborated.left + elaborated.right) / 2, elaborated.middle + count * elaborated.lead
    dots = VGroup(*[Dot(P(x, y + k * DOT_STEP), radius=0.5 * DOT_PX * PX) for k in range(DOTS)])
    dots.set_fill(CHILL_BROWN, 1).set_stroke(width=0)
    return tiny, arrows[0], VGroup(box, label), arrows[1], elaborated, opacity, dots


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


# beat 7
TREE_FILE = Path(__file__).resolve().parent / "p78_81_tree.json"
FULL_SIZE, FULL_LEAD = 11, 17.5                                 # all of the elaborated proof, in the middle of the screen
# The tree is as wide as its leaves need, side by side with their labels reading downwards, and is centered on the screen:
# at 10.5 it just fits. A level and a column are as small as they can be without the labels touching.
TREE_SIZE, TREE_LEVEL, TREE_COLUMN = 10.5, 42, 0.92             # its labels; between levels; width of a leaf (x size)
LET_ORDER = (0, 2, 1)                                           # under a let or have: what it claims, the rest, its proof
LABEL_GAP = 5                                                   # between a node and its label
LABEL_COLOR, LABEL_SMALLER = CHILL_BROWN, 0.85                  # what was plain in the code: its color, and its size
                                                                # (x TREE_SIZE); the rest keeps its color and is full size
EDGE_PX, EDGE_RADIUS, EDGE_COLOR = 1.5, 6, CHILL_BROWN          # stroke, corners
NODE_PX, NODE_STROKE = 7, 1.5                                   # diameter of a node's circle, its stroke
KEYWORD = dict(lam="fun", let="let", have="have")               # the nodes that bind a name, and how the code says so


def load_tree():
    """-> the elaborated proof (text), {position: node}, [(row, column, position of its node, is it part of the label), ...]
    for every character of the text, in reading order. A node is a dict: pos, kind, label, children (how many), up (the
    position of its parent), depth. Positions are paths from the root: "/" is the root, "/1/0" child 0 of child 1.
    Lean tags a piece of the text with the node it printed it for, with two exceptions that are put right here: the
    name of a function is tagged with the whole application, and the name a let, have or fun binds is not tagged."""
    data = json.loads(TREE_FILE.read_text())
    nodes = {n["pos"]: n for n in data["nodes"]}
    child = lambda pos, k: f"{pos.rstrip('/')}/{k}"             # noqa: E731
    for n in nodes.values():
        n["up"] = None if n["pos"] == "/" else n["pos"].rsplit("/", 1)[0] or "/"
        n["depth"] = n["pos"].count("/") if n["pos"] != "/" else 0
    chars, row, column, previous = [], 0, 0, (None, "")
    for piece in data["text"]:
        pos, text = piece["pos"], piece["text"]
        word = text.strip()
        name = word.lstrip("(").lstrip("@")
        owner = {}                                              # index in text -> (position, label?)
        binder = nodes.get(previous[0], {})
        if binder.get("kind") in KEYWORD and previous[1].endswith((KEYWORD[binder["kind"]], "(")) and word == binder["label"]:
            pos, label = previous[0], True                      # the name it binds
        elif nodes[pos]["kind"] == "app" and name and name[0] not in ")":
            head = pos
            while nodes[head]["kind"] == "app":
                head = child(head, 0)
            if nodes[head]["label"] != name:
                raise ValueError(f"{name!r} is not the head of {pos}")
            start = text.index(name)
            owner = {k: (head, True) for k in range(start, start + len(name))}
            label = False
        else:
            kind = nodes[pos]["kind"]
            label = kind in ("const", "var")
            if kind == "lit":
                owner = {k: (pos, True) for k, c in enumerate(text) if c.isdigit()}
            elif kind in KEYWORD:
                start = text.find(KEYWORD[kind])
                owner = {k: (pos, True) for k in range(start, start + len(KEYWORD[kind]))} if start >= 0 else {}
        for k, c in enumerate(text):
            if c == "\n":
                row, column = row + 1, 0
                continue
            if c != " ":
                chars.append((row, column, *owner.get(k, (pos, label))))
            column += 1
        if word:
            previous = (piece["pos"], word)
    return "".join(piece["text"] for piece in data["text"]), nodes, chars


def tree_layout(nodes):
    """Sets x, y (pixels) and under (the positions of its children, left to right) for every node. Each node is centered
    over its first and last child, and the children are as close to each other as they can be without anything of
    theirs overlapping: the outline of each subtree, labels included, is kept row of pixels by row of pixels."""
    advance, column, step, far = MONO_ADVANCE * TREE_SIZE, TREE_COLUMN * TREE_SIZE, 2.0, 1e9
    rows = int((max(n["depth"] for n in nodes.values()) * TREE_LEVEL + advance * 40) / step)

    def cover(left, right, y0, y1, a, b):
        k0, k1 = max(0, int(y0 / step)), int(np.ceil(y1 / step)) + 1
        left[k0:k1], right[k0:k1] = np.minimum(left[k0:k1], a), np.maximum(right[k0:k1], b)

    def place(pos):
        """-> the outline of the subtree, left and right, around the node itself."""
        n = nodes[pos]
        y = (n["depth"] + 1) * TREE_LEVEL
        left, right = np.full(rows, far), np.full(rows, -far)
        kids = [f"{pos.rstrip('/')}/{k}" for k in range(n["children"])]
        n["under"] = kids = [kids[k] for k in LET_ORDER] if len(kids) == 3 else kids
        if not kids:
            cover(left, right, y - 2, y + LABEL_GAP + advance * len(n["label"]), -column / 2, column / 2)
            return left, right
        for kid in kids:
            a, b = place(kid)
            cover(a, b, y, y + TREE_LEVEL, -EDGE_PX - 2, EDGE_PX + 2)                # the edge down to it
            both = (right > -far / 2) & (a < far / 2)
            nodes[kid]["dx"] = (right[both] - a[both]).max() if both.any() else 0.0
            left, right = np.minimum(left, a + nodes[kid]["dx"]), np.maximum(right, b + nodes[kid]["dx"])
        x = (nodes[kids[0]]["dx"] + nodes[kids[-1]]["dx"]) / 2
        if n["kind"] in KEYWORD:                                                    # "have f1", above and to the left
            width = advance * (len(KEYWORD[n["kind"]]) + 1 + len(n["label"]))
            cover(left, right, y - TREE_SIZE - 2 * LABEL_GAP, y, x - NODE_PX - width, x + NODE_PX)
        for kid in kids:
            nodes[kid]["dx"] -= x
        return left - x, right - x

    left, right = place("/")
    inside = left < far / 2
    width, height = right[inside].max() - left[inside].min(), (np.nonzero(inside)[0].max() + 1) * step - TREE_LEVEL
    x0, y0 = 960 - width / 2 - left[inside].min(), 540 - height / 2 - TREE_LEVEL + 0.5 * TREE_SIZE
    for n in sorted(nodes.values(), key=lambda n: n["depth"]):
        n["x"] = nodes[n["up"]]["x"] + n["dx"] if n["up"] else x0
        n["y"] = y0 + (n["depth"] + 1) * TREE_LEVEL
    if width > 1900 or height > 1060:
        print(f"the tree does not fit: {width:.0f} x {height:.0f}")
    return width, height


def build_edge(x0, y0, x1, y1, radius=EDGE_RADIUS, px=EDGE_PX):
    """From a node across to above its child, round the corner, and down to it."""
    edge, r = VMobject().start_new_path(P(x0, y0)), min(radius, abs(x1 - x0), y1 - y0)
    if r > 0.01:
        s, k = np.sign(x1 - x0), 0.5523                                             # k: a quarter circle as a Bezier curve
        edge.add_line_to(P(x1 - s * r, y0))
        edge.add_cubic_bezier_curve_to(P(x1 - s * r * (1 - k), y0), P(x1, y0 + r * (1 - k)), P(x1, y0 + r))
    edge.add_line_to(P(x1, y1))
    return edge.set_fill(opacity=0).set_stroke(EDGE_COLOR, px * STROKE_PER_PX)


def build_tree(code):
    """Where everything in the code (all of the elaborated proof, a LeanCode) goes to make the tree.
    -> flights [(characters, where they end up, when), ...], parts [(edge or circle, when), ...], nodes; when is 0 to 1, in
    reading order, and each node has its labels (the characters, word by word), its circle and the edge down to it. The characters of a label end up as the label; the others (brackets and so on) shrink into their node."""
    text, nodes, chars = load_tree()
    if text != "\n".join(code.rows):
        raise ValueError("the code is not the elaborated proof")
    tree_layout(nodes)
    advance = MONO_ADVANCE * TREE_SIZE

    # the characters of each node, in reading order: its label word by word, and the rest
    words, rest, first = {}, {}, {}
    for k, (row, column, pos, label) in enumerate(chars):
        first.setdefault(pos, k / len(chars))
        if not label:
            rest.setdefault(pos, []).append((row, column))
            continue
        word = words.setdefault(pos, [[]])
        if word[-1] and word[-1][-1] != (row, column - 1):
            word.append([])
        word[-1].append((row, column))
    for n in sorted(nodes.values(), key=lambda n: -n["depth"]):             # a node nothing was printed for: with its first child
        n["when"] = first[n["pos"]] if n["pos"] in first else nodes[f"{n['pos'].rstrip('/')}/0"]["when"]

    def moved(cells, x, y, turn):
        """The characters of a run of cells, as they are when the left end of the run is at x, y: at the size of the
        tree's labels, and reading downwards if turn."""
        (row, column), group = cells[0], VGroup(*[code.glyphs[c] for c in cells])
        target = group.copy().shift(-P(code.left + column * code.advance, code.middle + row * code.lead))
        if turn:
            target.rotate(-PI / 2, about_point=ORIGIN)
        plain = code.glyphs[row, column].kind == "plain"
        if plain:
            target.set_fill(LABEL_COLOR)
        size = TREE_SIZE * (LABEL_SMALLER if plain else 1)
        return group, target.scale(size / code.glyphs[row, column].size_px, about_point=ORIGIN).shift(P(x, y))

    flights, edges, circles = [], [], []
    for pos, n in nodes.items():
        n["labels"] = []
        if n["children"]:                   # "fun n", above the node and to its left
            x = n["x"] - NODE_PX - advance * (sum(map(len, words.get(pos, []))) + len(words.get(pos, [])) - 1)
            for word in words.get(pos, []):
                flights.append((*moved(word, x, n["y"] - LABEL_GAP - 0.5 * TREE_SIZE, False), n["when"]))
                n["labels"].append(flights[-1][0])
                x += advance * (len(word) + 1)
            circle = Circle(radius=0.5 * NODE_PX * PX).move_to(P(n["x"], n["y"]))
            circles.append((circle.set_fill(BACKGROUND, 1).set_stroke(EDGE_COLOR, NODE_STROKE * STROKE_PER_PX), n["when"]))
            n["circle"] = circle
        else:                               # under the node, reading downwards
            (word,) = words[pos]
            flights.append((*moved(word, n["x"], n["y"] + LABEL_GAP, True), n["when"]))
            n["labels"].append(flights[-1][0])
        if n["up"]:
            edges.append((build_edge(nodes[n["up"]]["x"], nodes[n["up"]]["y"], n["x"], n["y"]), n["when"]))
            n["edge"] = edges[-1][0]
        if pos in rest:
            group = VGroup(*[code.glyphs[c] for c in rest[pos]])
            target = group.copy().scale(0.2).move_to(P(n["x"], n["y"])).set_fill(opacity=0)
            flights.append((group, target, n["when"]))
    return flights, edges + circles, nodes          # the circles are on top of the edges


# beat 8
CORNER_LEAF = "Nat.Prime.not_dvd_one"                           # the corner: this, and the three applications above it
ZOOM, ZOOM_TO, FAR = 3.0, (960, 470), 0.15                      # how much the tree grows, where the corner ends up, the rest
# the corner, opened up: where its nodes go (pixels). f, p, pp, h2 are its leaves; a1 = f p, a2 = a1 pp, a3 = a2 h2
CORNER = dict(f=(1134, 627), p=(1390, 627), a1=(1262, 517), pp=(1580, 517), a2=(1421, 407), h2=(1777, 407), a3=(1599, 298))
BIG_SIZE, BIG_NODE, BIG_EDGE, BIG_RADIUS = 18, 10, 2, 9         # its labels, circles, edges
BIG_LABEL = 31                                                  # a leaf's label is this far under it (its middle)
TYPE_SIZE, TYPE_COLOR = 21, YELLOW_HL                           # the types the kernel works out, set by TeX
TYPE_UNDER, TYPE_BESIDE = 73, (14, -14)                         # a leaf's type: its baseline under the leaf; an
                                                                # application's: its left end and baseline from the node
TYPES = dict(                                                   # in pieces: what the next argument has to be, then the rest
    f=(R"$\forall\, p : \mathbb{N},$", R"$\mathrm{Prime}\ p$", R"$\to$", R"$p \nmid 1$"),
    p=(R"$\mathbb{N}$",),
    a1=(R"$\mathrm{Prime}\ p$", R"$\to$", R"$p \nmid 1$"),
    pp=(R"$\mathrm{Prime}\ p$",),
    a2=(R"$p \nmid 1$",),
    h2=(R"$p \mid 1$",),
    a3=(R"False",),
)

# the proof beside the corner, and what connects them (dashed)
SIDE_CODE = (17.5, 32, 130, -44)                                # the proof: size, leading, left edge, and how far it moves down
SIDE_LINE = 8                                                   # the line that is the corner: bright from the start
SIDE_COLOR, SIDE_PX, SIDE_DASH, SIDE_RADIUS = "#5badb6", 2, 6, 11
BRACKET = (977, 1005, 226, 760)                                 # around the corner's left side: its back, its ends, top, bottom
# leaf: (the line that defines it, where its arrow runs down, where it runs across)
SOURCES = dict(p=(1, 80, 782), pp=(3, 97, 818), h2=(7, 114, 861))
SIDE_TIP, SIDE_UNDER = (16, 20, 15), 20                         # an arrow's tip: width, length, notch; and how far under the type
MATHLIB = ("from Mathlib", 16, 32)                              # under the lemma's type: text, size, how far under its baseline

# beat 9
TYPES_FILE = Path(__file__).resolve().parent / "p78_81_types.json"      # the type of every node, as Lean infers it
CHECKED = GREEN_OK                                              # a node the kernel is done with: its circle, its edge, a leaf's label
CURSOR_PX = 11                                                  # the node it is at
# the types that show: (the node it is written at, the node it is the type of - it appears when that one is done, TeX)
LANDMARKS = (
    ("/1", "/1/1", R"$\mathbb{N}$"),
    ("/1/2", "/1/2/1", R"$n! + 1 \neq 1$"),
    ("/1/2/2", "/1/2/2/1", R"$\mathrm{Prime}\ p$"),
    ("/1/2/2/2/1/1/1", "/1/2/2/2/1/1/1/1", R"$p \mid n!$"),
    ("/1/2/2/2/1/1/1/2", "/1/2/2/2/1/1/1/2/1", R"$p \mid 1$"),
    ("/1/2/2/2/1/1/1/2/2", "/1/2/2/2/1/1/1/2/2", R"False"),
    ("/1/2/2/2", "/1/2/2/2/1", R"$n \leq p$"),
)
LANDMARK_SIZE, LANDMARK_AT, LANDMARK_FADE = 17, (11, -9), 12     # TeX size; left end and baseline from the node; fades in
                                                                # while the kernel does this many more nodes
ROOT_SIZE, ROOT_AT = 15, (16, -11)                              # the root's type, as code: its left end and middle, from the root
ROOT_ZOOM, ROOT_TO = 3.0, (960, 420)                           # the zoom on the root's type: how much, where its middle goes
FADED = 0.12                                                    # the tree, once the proof is back
END_CODE = (24, 44, 60)                                         # the proof again, on the left: size, leading, left edge
END_TYPE = (28, 1866)                                           # the root's type beside its first line: size, right end
# what the statement and the root's type share, and the box behind each (colors of beat 2)
MATCH_PARTS = (("∃ p, n ≤ p ∧ Nat.Prime p", "#4a4323"), ("(n : ℕ)", "#12424a"))
MATCH_PAD, MATCH_TALL, MATCH_RADIUS = 9, 1.55, 8                # a box: beyond the text, its height (x size), corners


def tex_row(parts, size, x, y, color, centered=False):
    """Pieces of TeX in a row, a space apart, starting at x (or centered on it), baseline at y."""
    row = VGroup(*[tex_line(part, size, 0, y, color) for part in parts])
    for a, b in zip(row, row[1:]):
        b.shift((a.get_right()[0] + 0.3 * size * PX - b.get_left()[0]) * RIGHT)
    start = P(x, 0)[0] - (row.get_width() / 2 if centered else 0)
    return row.shift((start - row.get_left()[0]) * RIGHT)


def find_corner(nodes):
    """-> {name: node} for the seven nodes of the corner, named as in CORNER."""
    up = lambda n: nodes[n["up"]]                               # noqa: E731
    arg = lambda n: nodes[f"{n['pos']}/1"]                      # noqa: E731
    (f,) = [n for n in nodes.values() if n["label"] == CORNER_LEAF]
    a1 = up(f)
    a2 = up(a1)
    a3 = up(a2)
    return dict(f=f, p=arg(a1), a1=a1, pp=arg(a2), a2=a2, h2=arg(a3), a3=a3)


def tree_mobjects(nodes):
    """-> {id of mobject: mobject} for every label, circle and edge of the tree."""
    found = [m for n in nodes.values() for m in (*n["labels"], n.get("circle"), n.get("edge")) if m is not None]
    return {id(m): m for m in found}


def build_big(corner):
    """The corner opened up. -> moves [(mobject of the tree, what it becomes), ...], {name: its type, in pieces}"""
    moves, types = [], {}
    for name, n in corner.items():
        x, y = CORNER[name]
        if n["children"]:
            circle = Circle(radius=0.5 * BIG_NODE * PX).move_to(P(x, y))
            moves.append((n["circle"], circle.set_fill(BACKGROUND, 1).set_stroke(EDGE_COLOR, BIG_EDGE * STROKE_PER_PX)))
            types[name] = tex_row(TYPES[name], TYPE_SIZE, x + TYPE_BESIDE[0], y + TYPE_BESIDE[1], TYPE_COLOR)
        else:
            (label,) = n["labels"]
            big = label.copy().rotate(PI / 2).set_fill(opacity=1)       # it reads downwards in the tree
            big.scale(BIG_SIZE * PX * MONO_ADVANCE * len(n["label"]) / big.get_width()).move_to(P(x, y + BIG_LABEL))
            if label[0].kind == "plain":
                big.set_fill(FRESH_TAN)
            moves.append((label, big))
            types[name] = tex_row(TYPES[name], TYPE_SIZE, x, y + TYPE_UNDER, TYPE_COLOR, centered=True)
        if name != "a3":
            (above,) = [k for k, m in corner.items() if m["pos"] == n["up"]]
            moves.append((n["edge"], build_edge(*CORNER[above], x, y, BIG_RADIUS, BIG_EDGE)))
    return moves, types


def dashed(corners, radius=SIDE_RADIUS):
    """A dashed line through these points (pixels), with rounded corners. -> its dashes, in order"""
    pts = [np.array(c, float) for c in corners]
    path = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        r = min(radius, np.linalg.norm(b - a) / 2, np.linalg.norm(c - b) / 2)
        middle = b - r * u + r * v
        path += [middle + r * (np.sin(t) * u - np.cos(t) * v) for t in np.linspace(0, PI / 2, 9)]
    path = np.array(path + [pts[-1]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    steps = np.arange(0, along[-1] + 0.5)
    fine = np.stack([np.interp(steps, along, path[:, 0]), np.interp(steps, along, path[:, 1])], axis=1)
    dashes = VGroup()
    for k in range(0, len(fine) - 1, 2 * SIDE_DASH):
        piece = fine[k:k + SIDE_DASH + 1]
        dashes.add(VMobject().set_points_as_corners([P(x, y) for x, y in piece]))
    return dashes.set_fill(opacity=0).set_stroke(SIDE_COLOR, SIDE_PX * STROKE_PER_PX)


def build_side():
    """What is beside the corner. -> the proof, the line from it to the bracket, the two halves of the bracket,
    {leaf: (its line of the proof, its arrow's dashes, its tip)}, the tag under the lemma"""
    size, lead, left, down = SIDE_CODE
    code = LeanCode(PROOF, size, lead, left)
    code.shift(P(0, down) - P(0, 0)).set_fill(opacity=DIM)
    code.middle += down
    code[SIDE_LINE].set_fill(opacity=1)
    start = lambda row: left + code.advance * (len(code.rows[row]) - len(code.rows[row].lstrip())) - WIRE_GAP     # noqa: E731
    height = lambda row: code.middle + row * lead                                                                   # noqa: E731

    back, ends, top, bottom = BRACKET
    y = height(SIDE_LINE)
    line = dashed([(code.end(SIDE_LINE)[0] + WIRE_GAP, y), (back, y)])
    bracket = [dashed([(back, y), (back, edge), (ends, edge)]) for edge in (top, bottom)]

    arrows = {}
    width, length, notch = SIDE_TIP
    for name, (row, x_down, y_across) in SOURCES.items():
        x, tip_y = CORNER[name][0], CORNER[name][1] + TYPE_UNDER + SIDE_UNDER
        dashes = dashed([(start(row), height(row)), (x_down, height(row)), (x_down, y_across), (x, y_across), (x, tip_y + notch)])
        tip = Polygon(P(x, tip_y), P(x + width / 2, tip_y + length), P(x, tip_y + notch), P(x - width / 2, tip_y + length))
        arrows[name] = (code[row], dashes, tip.set_fill(SIDE_COLOR, 1).set_stroke(width=0))

    text, text_size, under = MATHLIB
    x, y = CORNER["f"][0], CORNER["f"][1] + TYPE_UNDER + under
    tag = px_text(text, text_size, x, y, color=CHILL_BROWN)
    tag.shift((P(x, 0)[0] - tag.get_center()[0]) * RIGHT)
    return code, line, bracket, arrows, tag


def kernel_beat(scene, nodes):
    """Beat 8, from the whole tree."""
    corner = find_corner(nodes)
    everything = tree_mobjects(nodes)
    mine = tree_mobjects({n["pos"]: n for n in corner.values()})
    mine.pop(id(corner["a3"]["edge"]))                          # the edge down to the corner is not part of it
    rest = [m for k, m in everything.items() if k not in mine]
    middle = P(np.mean([n["x"] for n in corner.values()]), corner["a2"]["y"])
    shift = P(*ZOOM_TO) - middle
    original = {k: m.copy() for k, m in everything.items()}     # the tree as it is now: beat 9 puts it back

    def dimmed(m):
        big = m.generate_target().scale(ZOOM, about_point=middle).shift(shift)
        if id(m) not in mine:
            big.set_fill(opacity=FAR) if type(m) is VGroup else big.set_stroke(opacity=FAR)      # a label, or a line
        return MoveToTarget(m)

    scene.play(*[dimmed(m) for m in everything.values()], run_time=scene.ZOOM_IN)
    scene.wait(scene.HOLD_ZOOM)

    moves, types = build_big(corner)
    code, line, bracket, arrows, tag = build_side()
    T = scene.OPEN_UP
    scene.play(*[at(FadeOut(m), 0, 0.5 * T, T) for m in rest], *[at(Transform(m, big), 0.2 * T, T, T) for m, big in moves],
               at(FadeIn(code), 0.5 * T, T, T))
    scene.remove(*rest)
    T = scene.BRACKET_IN
    scene.play(at(ShowCreation(line, rate_func=linear), 0, 0.55 * T, T),
               *[at(ShowCreation(half, rate_func=linear), 0.55 * T, T, T) for half in bracket])
    scene.wait(scene.HOLD_OPEN)

    def check(function, argument, above, color=GREEN_OK, hold=scene.HOLD_CHECK):
        """The line that defines the argument brightens and its arrow runs round to it; its type appears; it and what the
        function asks for turn green; the rest of the function's type moves up to the node above."""
        asks, left = types[function][0], types[function][1:]
        row, dashes, tip = arrows[argument]
        scene.play(row.animate.set_fill(opacity=1), run_time=scene.LINE_IN)
        scene.play(ShowCreation(dashes, rate_func=linear), run_time=scene.ARROW_IN)
        scene.play(FadeIn(tip), FadeIn(types[argument], 10 * PX * UP), run_time=scene.TYPE_IN)
        scene.wait(scene.HOLD_TYPE)
        scene.play(asks.animate.set_fill(color), types[argument].animate.set_fill(color), run_time=scene.AGREE)
        if left:                            # (without the arrow, if what is left is all there is above)
            scene.play(*[TransformFromCopy(a, b) for a, b in zip(left[-len(types[above]):], types[above])],
                       run_time=scene.TYPE_UP)
        else:
            scene.play(FadeIn(types[above].set_fill(color), 10 * PX * UP), run_time=scene.TYPE_IN)
        scene.wait(hold)

    scene.play(FadeIn(types["f"], 10 * PX * UP), FadeIn(tag), run_time=scene.TYPE_IN)
    scene.wait(scene.HOLD_LEMMA)
    check("f", "p", "a1")
    check("a1", "pp", "a2")
    check("a2", "h2", "a3", RED_NO, 0)
    beside = [code, line, *bracket, tag, *types.values(), *[m for _, dashes, tip in arrows.values() for m in (dashes, tip)]]
    return everything, original, rest, beside


def code_line(string, size, left, middle):
    """One line of highlighted code with its left end at left and its middle at this height (pixels)."""
    code = LeanCode(string, size, size, left)
    code.shift(P(0, middle) - P(0, code.middle))
    code.left_px, code.middle_px = left, middle
    return code


def kernel_order(nodes):
    """The nodes in the order the kernel is done with them: everything under a node, then the node (a let or a have:
    its type, its value, then the rest)."""
    order = []

    def visit(pos):
        for k in range(nodes[pos]["children"]):
            visit(f"{pos.rstrip('/')}/{k}")
        order.append(pos)

    visit("/")
    return order


def sweep_beat(scene, nodes, everything, original, rest, beside):
    """Beat 9, from the end of beat 8."""
    T = scene.TO_TREE
    for m in rest:
        m.become(original[id(m)])
    back = [at(Transform(m, original[k]), 0.2 * T, T, T) for k, m in everything.items() if m not in rest]
    scene.play(*[at(FadeOut(m), 0, 0.4 * T, T) for m in beside], *back, *[at(FadeIn(m), 0.4 * T, T, T) for m in rest])
    tree = sorted(everything.values(), key=lambda m: (VGroup, VMobject, Circle).index(type(m)))
    scene.remove(*tree)                 # labels, edges, circles, as the tree was built: manim draws neighbors of one kind
    scene.add(*tree)                    # together, which is 30 times faster than one by one
    scene.wait(scene.HOLD_BACK)

    order = kernel_order(nodes)
    when = {pos: k + 1 for k, pos in enumerate(order)}          # how many nodes are done when this one is
    types = json.loads(TYPES_FILE.read_text())
    marks = []
    for at_pos, of_pos, tex in LANDMARKS:
        n = nodes[at_pos]
        mark = tex_line(tex, LANDMARK_SIZE, n["x"] + LANDMARK_AT[0], n["y"] + LANDMARK_AT[1], TYPE_COLOR)
        marks.append((mark.set_fill(opacity=0), when[of_pos]))
    root = nodes["/"]
    small = code_line(types["/"], ROOT_SIZE, root["x"] + ROOT_AT[0], root["y"] + ROOT_AT[1])
    marks.append((small.set_fill(opacity=0), len(order)))
    cursor = Dot(radius=0.5 * CURSOR_PX * PX).set_fill(YELLOW_HL, 1).set_stroke(width=0).move_to(P(nodes[order[0]]["x"], nodes[order[0]]["y"]))
    done = [0]

    def sweep(cursor, alpha):
        count = alpha * len(order)
        while done[0] < min(int(count), len(order)):
            n = nodes[order[done[0]]]
            for line in (n.get("circle"), n.get("edge")):
                if line is not None:
                    line.set_stroke(CHECKED)
            if not n["children"]:
                for label in n["labels"]:
                    label.set_fill(CHECKED)
            done[0] += 1
        n = nodes[order[min(int(count), len(order) - 1)]]
        cursor.move_to(P(n["x"], n["y"]))
        for mark, k in marks:
            mark.set_fill(opacity=float(np.clip((count - k) / LANDMARK_FADE, 0, 1)))

    scene.add(*[mark for mark, _ in marks])
    scene.play(FadeIn(cursor), run_time=0.4)
    scene.play(UpdateFromAlphaFunc(cursor, sweep), run_time=scene.SWEEP, rate_func=linear)
    for mark, _ in marks:
        mark.set_fill(opacity=1)
    scene.wait(scene.HOLD_SWEEP)

    # in on the root's type
    width = MONO_ADVANCE * ROOT_SIZE * len(types["/"])
    middle = np.array([small.left_px + width / 2, small.middle_px])
    kept = [id(m) for m in (root["circle"], *root["labels"])]   # the root itself stays bright
    behind = [*everything.values(), *[mark for mark, _ in marks[:-1]]]

    def moved(m, factor, before, after, fade=False):
        """Everything grows by this factor around the middle of the root's type, which goes from before to after."""
        target = m.generate_target().scale(factor, about_point=P(*before)).shift(P(*after) - P(*before))
        if fade and id(m) not in kept:
            target.set_stroke(opacity=FADED) if type(m) in (VMobject, Circle) else target.set_fill(opacity=FADED)
        return MoveToTarget(m)

    T = scene.TO_ROOT
    scene.play(at(FadeOut(cursor), 0, 0.2 * T, T), *[moved(m, ROOT_ZOOM, middle, ROOT_TO) for m in (*behind, small)], run_time=T)
    scene.wait(scene.HOLD_ROOT)

    # the tree fades and moves over; the proof comes back on the left, its statement level with the root's type
    size, lead, left = END_CODE
    proof = LeanCode(PROOF, size, lead, left)
    type_size, right = END_TYPE
    factor = type_size / (ROOT_SIZE * ROOT_ZOOM)
    beside = (right - MONO_ADVANCE * type_size * len(types["/"]) / 2, proof.middle)
    boxes = []
    for string, color in MATCH_PARTS:
        pair = VGroup()
        for code, code_size, y, start in ((proof, size, proof.middle, left + proof.advance * PROOF.index(string)),
                                          (small, type_size, proof.middle, right - MONO_ADVANCE * type_size * (len(types["/"]) - types["/"].index(string)))):
            wide = MONO_ADVANCE * code_size * len(string)
            box = RoundedRectangle(width=(wide + 2 * MATCH_PAD) * PX, height=MATCH_TALL * code_size * PX, corner_radius=MATCH_RADIUS * PX)
            pair.add(box.move_to(P(start + wide / 2, y)).set_fill(color, 0).set_stroke(width=0))
        boxes.append(pair)
    T = scene.TO_SIDE
    scene.add(*boxes)                                           # behind the proof and the type
    scene.play(*[moved(m, factor, ROOT_TO, beside, fade=True) for m in behind], moved(small, factor, ROOT_TO, beside),
               *[at(FadeIn(line), 0.5 * T, T, T) for line in proof], run_time=T)
    scene.bring_to_front(small)
    scene.wait(scene.HOLD_SIDE)
    for pair in boxes:
        scene.play(pair.animate.set_fill(opacity=1), run_time=scene.MATCH)
        scene.wait(scene.HOLD_PART)


def build_full():
    return LeanCode(load_tree()[0], FULL_SIZE, FULL_LEAD)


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
        tiny, arrow_in, block, arrow_out, elaborated, opacity, dots = build_elaborator()
        dims, mark = typed(tiny, elaborated, opacity)
        for line, a in dims:
            line.set_fill(opacity=a)
        self.add(tiny, arrow_in, block, arrow_out, elaborated, dots, mark)
        self.wait(1)


def tree_beat(scene, tiny, arrow_in, block, arrow_out, elaborated, dots, mark):
    """Beat 7, from the end of beat 6."""
    full = build_full()
    count, T = len(elaborated), scene.TO_FULL
    rest = VGroup(*[line.copy() for line in full[count:]]).set_fill(opacity=0)      # the lines not shown yet, where they
    for row, line in enumerate(rest, count):                                        # would be under the ones that are
        at_full, at_big = (P(c.left, c.middle + row * c.lead) for c in (full, elaborated))
        line.scale(ELAB_SIZE / FULL_SIZE, about_point=at_full).shift(at_big - at_full)
    scene.play(at(FadeOut(VGroup(tiny, arrow_in, block, arrow_out, dots, mark)), 0, 0.4 * T, T),
               *[at(ReplacementTransform(a, b), 0.15 * T, T, T) for a, b in zip([*elaborated, *rest], full)])
    scene.wait(scene.HOLD_FULL)
    flights, parts, nodes = build_tree(full)
    scene.remove(full)
    scene.add(*[group for group, _, _ in flights])
    T, fly = scene.TREE_RUN, scene.FLIGHT
    start = lambda when: when * (T - fly)                       # noqa: E731
    scene.play(*[at(FadeIn(part), start(when) + 0.6 * fly, start(when) + fly, T) for part, when in parts],
               *[at(Transform(group, target), start(when), start(when) + fly, T) for group, target, when in flights])
    scene.remove(*[group for group, target, _ in flights if target[0].get_fill_opacity() == 0])     # brackets and so on
    return nodes


def add_tree(scene=None):
    """The whole tree, as it is at the end of beat 7. -> its nodes"""
    flights, parts, nodes = build_tree(build_full())
    labels = [group.become(target) for group, target, _ in flights if target[0].get_fill_opacity() > 0]
    if scene is not None:
        scene.add(*labels, *[part for part, _ in parts])
    return nodes


class TreeStill(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        add_tree(self)
        self.wait(1)


class KernelStill(Scene):
    """The end of beat 8: the proof, the corner, and everything that connects them."""
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        moves, types = build_big(find_corner(add_tree()))
        code, line, bracket, arrows, tag = build_side()
        for (name, k), color in {("f", 0): GREEN_OK, ("p", 0): GREEN_OK, ("a1", 0): GREEN_OK, ("pp", 0): GREEN_OK,
                                 ("a2", 0): RED_NO, ("h2", 0): RED_NO, ("a3", 0): RED_NO}.items():
            types[name][k].set_fill(color)
        for row, dashes, tip in arrows.values():
            self.add(row.set_fill(opacity=1), dashes, tip)
        self.add(code, line, *bracket, tag, *[big for _, big in moves], *types.values())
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
    DOTS_IN = 0.5
    HOLD_ELAB = 4.0
    TYPED_IN = 1.0            # everything dims but the two "let p" lines, and ": Nat" gets its outline
    HOLD_TYPED = 4.0
    TO_FULL = 2.0             # the rest fades, the elaborated proof shrinks until all of it shows
    HOLD_FULL = 2.5
    TREE_RUN = 10.0           # the tree, built in reading order
    FLIGHT = 1.6              # seconds one piece of the code takes to get to its node
    HOLD_TREE = 4.0
    ZOOM_IN = 3.0             # the tree grows around the corner, the rest dims
    HOLD_ZOOM = 3.0
    OPEN_UP = 2.0             # the rest fades, the corner opens up
    BRACKET_IN = 1.5          # the line from the proof to the corner, and the bracket around it
    HOLD_OPEN = 2.0
    TYPE_IN = 0.8             # a type appears
    HOLD_LEMMA = 6.0          # on what not_dvd_one says
    LINE_IN = 0.6             # the line of the proof that defines an argument brightens
    ARROW_IN = 1.5            # the arrow from it runs round to the argument
    HOLD_TYPE = 1.0           # on the type of an argument, before it is checked
    AGREE = 0.6               # the two that have to agree change color
    TYPE_UP = 1.2             # the rest of the type moves up
    HOLD_CHECK = 3.0          # after each check
    HOLD_FALSE = 3.0
    TO_TREE = 3.0             # everything beside the corner fades, the corner goes back into the tree, the tree comes back
    HOLD_BACK = 2.0
    SWEEP = 12.0              # the kernel goes through the whole tree
    HOLD_SWEEP = 2.5
    TO_ROOT = 3.0             # in on the root and its type
    HOLD_ROOT = 3.0
    TO_SIDE = 2.5             # the tree fades and moves right; the proof comes back on the left
    HOLD_SIDE = 2.0
    MATCH = 0.8               # a box behind a part the statement and the root's type share
    HOLD_PART = 1.5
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
        tiny, arrow_in, block, arrow_out, elaborated, opacity, dots = build_elaborator()
        self.play(ReplacementTransform(small, tiny), run_time=self.TO_LEFT)
        T = self.FLOW_IN
        self.play(at(ShowCreation(arrow_in[0]), 0, 0.3 * T, T), at(FadeIn(arrow_in[1]), 0.25 * T, 0.35 * T, T),
                  at(FadeIn(block), 0.3 * T, 0.7 * T, T),
                  at(ShowCreation(arrow_out[0]), 0.65 * T, 0.95 * T, T), at(FadeIn(arrow_out[1]), 0.9 * T, T, T))
        step = (self.ELAB_RUN - self.FADE) / (len(elaborated) - 1)
        self.play(*[at(FadeIn(line, up), k * step, k * step + self.FADE, self.ELAB_RUN) for k, line in enumerate(elaborated)])
        self.play(FadeIn(dots), run_time=self.DOTS_IN)
        self.wait(self.HOLD_ELAB)
        dims, mark = typed(tiny, elaborated, opacity)
        self.play(*[line.animate.set_fill(opacity=a) for line, a in dims], ShowCreation(mark), run_time=self.TYPED_IN)
        self.wait(self.HOLD_TYPED)

        # ---------------------------------------------------------------- beat 7
        nodes = tree_beat(self, tiny, arrow_in, block, arrow_out, elaborated, dots, mark)
        self.wait(self.HOLD_TREE)

        # ---------------------------------------------------------------- beat 8
        state = kernel_beat(self, nodes)
        self.wait(self.HOLD_FALSE)

        # ---------------------------------------------------------------- beat 9
        sweep_beat(self, nodes, *state)
        self.wait(self.END_HOLD)


class TreeBeat(P78_81):
    def construct(self):
        tiny, arrow_in, block, arrow_out, elaborated, opacity, dots = build_elaborator()
        dims, mark = typed(tiny, elaborated, opacity)
        for line, a in dims:
            line.set_fill(opacity=a)
        self.add(tiny, arrow_in, block, arrow_out, elaborated, dots, mark)
        self.wait(1)
        tree_beat(self, tiny, arrow_in, block, arrow_out, elaborated, dots, mark)
        self.wait(3)


class KernelBeat(P78_81):
    def construct(self):
        nodes = add_tree(self)
        self.wait(1)
        kernel_beat(self, nodes)
        self.wait(3)


class SweepBeat(P78_81):
    ZOOM_IN = HOLD_ZOOM = OPEN_UP = BRACKET_IN = HOLD_OPEN = TYPE_IN = HOLD_LEMMA = LINE_IN = ARROW_IN = 0.1     # beat 8, in a hurry
    HOLD_TYPE = AGREE = TYPE_UP = HOLD_CHECK = 0.1

    def construct(self):
        nodes = add_tree(self)
        state = kernel_beat(self, nodes)
        self.wait(1)
        sweep_beat(self, nodes, *state)
        self.wait(3)
