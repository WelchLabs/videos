"""
P85 - Scrolling through the proof of Fermat's Last Theorem  (ManimGL)

    manimgl _2026/ai_progress/p85.py P85
    manimgl _2026/ai_progress/p85.py P85Comparator      # the second half: how comparator checks the proof

The statement comes in alone. Then the proof scrolls up from under it: the first four levels at reading speed (the
statement, the reduction to primes p >= 5, the Frey package, and "no Frey package": Mazur + Wiles + Ribet), then faster and
faster through the files those cite, until it is a blur.

Code: data/flt (see its README): proof files of github.com/anthropics/fermats-last-theorem with the machine-generated
boilerplate removed and each `theorem solution` given the name of the theorem it proves. ORDER is the order they pass.
Lines longer than the column are wrapped. Nothing else is changed.

P85Comparator (storyboard: p85.svg in the graphics folder), so far: the title, then two blocks, then the statement is
marked in both: the same two lines. Then an arrow from the proof into a third block, BUILD IN SANDBOX, where the top of
the proof's term tree grows from the root down: comparator builds the solution in a sandbox and takes the terms Lean made.
  The tree is real: data/flt/flt_top.json, the proof terms of FLT_for_comparator, fermat_last_theorem and
  FLT.fermatLastTheorem as Lean elaborates them (see data/flt/FltTop.lean and the README), every node of them, laid out
  as in P78-81. Where a term cites the next theorem, that theorem's term hangs in the place of the citation, with its
  name beside it; this is a picture of how they depend on each other, not how the kernel stores them. The third term is
  much bigger than the block, and runs out of it at the bottom and the right.
Last, an arrow down from that block to CHECK WITH KERNEL. The tree stays as it is: nothing is checked in the sandbox.
  TRUSTED FILE  verification/comparator/Challenge.lean: the statement, written with Mathlib only, its proof `sorry`
  PROOF         verification/comparator/Solution.lean: the same statement, proved by citing fermat_last_theorem; under it
                the files of the scroll above, cut off at the bottom of the block
Both without their doc comments and their second theorem (Mathlib's formulation). A statement that the files break over
several lines is joined and broken again at WRAP characters, with no extra indent, as on the repository's web pages.

The text is drawn with PIL into tiles (cached in _p85_cache), not as vector text: there are too many lines. Tiles that pass
fast are blurred along the motion by SHUTTER of a frame. Timings are class attributes.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (P, PX, palette, HERE, ...)

BACKGROUND = "#03191a"
FLT = HERE / "data/flt"
TILES = HERE / "_p85_cache"

# the files, in the order they pass. The first READ of them are read; the rest go by faster and faster
READ = 4
ORDER = (
    "fermat_last_theorem", "FLT_fermatLastTheorem", "FreyPackage_fermatLastTheoremFor_of_five_le",
    "FreyPackage_no_frey_package",
    "FreyPackage_Mazur_Frey", "FreyPackage_frey_isModular", "WeierstrassCurve_modularity_of_semistableModel",
    "FreyPackage_level_lowering_to_two", "FreyPackage_level_lowering_to_two_of_conductorLevel",
    "ModularForm_S2_Gamma0_2_eq_zero",
    "WeierstrassCurve_isResiduallyModular_three_and_noInertiaFixedTorsion_and_not_cube_dvd_of_isSemistableModel",
    "WeierstrassCurve_modularityLiftingAtConductor_threeFive_of_level_of_inertia_moves_torsion_of_eq_three_of_not_cube_dvd",
    "FreyPackage_level_lowering_odd_prime_of_conductorLevel", "FreyPackage_level_lowering_at_p_of_conductorLevel",
    "WeierstrassCurve_modularityLiftingAtConductor_threeFive_of_level_of_not_sq_dvd_of_not_cube_dvd",
    "FreyPackage_of_counterexample", "FreyPackage_frey_reducible_hasCofixedLine", "FreyPackage_frey_no_cofixed_large",
    "fermatLastTheoremFive",
)

# layout (pixels)
X0, COLUMN_W = 150, 1620                # left edge and width of the column
SIZE, LEAD = 26, 37                     # text size, line spacing
ADVANCE = 0.6                           # PT Mono: every character is this many ems wide
Y0 = 432                                # top of the first line before the scroll starts
GAP = 3                                 # blank lines between files
EDGE = 150                              # height of the fade at the top and the bottom of the screen

# colors
# text; paths and imports; declaration keywords and attributes; tactics; the name a theorem is declared with, and the names
# of the theorems further down wherever they're cited (a clearly different hue from the keywords)
TEXT, DIM, DECL, TACTIC, LINK = FRESH_TAN, CHILL_BROWN, YELLOW_HL, "#5badb6", "#f57a1f"
DECLS = set("theorem lemma def instance structure class namespace end open section variable private noncomputable "
            "set_option in local notation abbrev import scoped".split())
TACTICS = set(
    "by exact intro intros apply have obtain rw rwa erw simp simpa simp_rw dsimp refine rcases rintro by_cases by_contra "
    "interval_cases fin_cases haveI letI show fun let from at with using only decide rfl exfalso left right first revert "
    "calc constructor use exact_mod_cast omega norm_num norm_cast push_cast linarith nlinarith positivity ring ring_nf "
    "field_simp unfold cases induction specialize ext funext congr subst change set classical split_ifs split refine' "
    "contradiction trivial tauto aesop infer_instance exists replace suffices conv symm rename_i all_goals any_goals "
    "repeat try swap native_decide zify qify lift choose filter_upwards apply_fun gcongr abel group generalizing "
    "if then else match do exacts".split())

FONTS = (("/System/Library/Fonts/Supplemental/PTMono.ttc", 0), ("/System/Library/Fonts/Menlo.ttc", 1),
         ("/System/Library/Fonts/Supplemental/STIXTwoMath.otf", 0), ("/System/Library/Fonts/Apple Symbols.ttf", 0))
SHUTTER = 0.5                           # motion blur: this share of a frame
BLUR_FROM = 2.5                         # pixels of blur below which a tile is left sharp (and drawn at twice the size)


# ----------------------------------------------------------------------------- the lines
def load_lines():
    """-> ([(string, [color per character]), ...], number of lines of the statement block, of the part that's read)."""
    index = {d["key"]: d for d in json.loads((FLT / "index.json").read_text())}
    links = {index[k]["name"].split(".")[-1] for k in ORDER[:READ + 6]} - {"fermat_last_theorem"}
    width = int(COLUMN_W / (ADVANCE * SIZE))
    lines, marks = [], []
    for n, key in enumerate(ORDER):
        if n:
            lines += [("", [])] * GAP
        path = index[key]["path"]
        lines += [(path, [DIM] * len(path)), ("", [])]
        for string in (FLT / f"S_{key}.lean").read_text().rstrip("\n").split("\n"):
            lines += wrap(string, color(string, links), width)
            if n == 0 and string.startswith("theorem") and not marks:
                marks.append(len(lines) - (0 if ":=" not in string else 0))
        if n == READ - 1:
            marks.append(len(lines))
    return lines, marks[0], marks[1]


def color(string, links):
    colors = [TEXT] * len(string)
    if string.startswith("import "):
        return [DECL] * 6 + [DIM] * (len(string) - 6)
    declared = False
    attributes = [m.span() for m in re.finditer(r"@\[[^\]]*\]", string)]
    for a, b in attributes:
        colors[a:b] = [DECL] * (b - a)
    for m in re.finditer(r"[^\W\d][\w.'!?]*", string):
        word = m.group().rstrip(".")
        c = None
        if any(a <= m.start() < b for a, b in attributes):
            continue
        if word in DECLS:
            c = DECL
            declared = word in ("theorem", "lemma") or (declared and word == "private")
        elif declared or word.split(".")[-1] in links:
            c, declared = LINK, False
        elif word in TACTICS:
            c = TACTIC
        if c:
            colors[m.start():m.start() + len(word)] = [c] * len(word)
    return colors


def wrap(string, colors, width, hang=4):
    """Breaks a line that's too long: after a `:` or `:=` outside brackets if it can, else at a space outside brackets,
    else at any space, else anywhere. What's carried over is indented `hang` more."""
    out, indent = [], len(string) - len(string.lstrip())
    while len(string) > width:
        depth, best, outside, good = 0, None, None, None
        for i, ch in enumerate(string[:width + 1]):
            depth += ch in "([{⟨" 
            depth -= ch in ")]}⟩"
            if ch == " " and i > indent + 8:
                best = i
                outside = i if depth == 0 else outside
                if depth == 0 and string[:i].endswith((" :", ":=", ",")) and i > 0.5 * width:
                    good = i
        cut = good or outside or best or width
        out.append((string[:cut], colors[:cut]))
        pad = min(indent + hang, width // 2)
        rest = string[cut:].lstrip() if cut != width or string[cut:cut + 1] == " " else string[cut:]
        colors = [TEXT] * pad + colors[len(string) - len(rest):]
        string = " " * pad + rest
    return out + [(string, colors)]


# ----------------------------------------------------------------------------- drawing
class Typesetter:
    """Draws lines on a fixed grid, each character from the first font that has it."""

    def __init__(self, scale, size=None, lead=None, width=None):
        from fontTools.ttLib import TTFont
        self.scale, self.fonts, self.maps, self.where = scale, [], [], {}
        self.size, self.lead, self.width = size or SIZE, lead or LEAD, width or COLUMN_W
        for path, number in FONTS:
            if Path(path).exists():
                self.fonts.append(ImageFont.truetype(path, round(self.size * scale), index=number))
                self.maps.append(set(TTFont(path, fontNumber=number, lazy=True).getBestCmap()))

    def font(self, ch):
        if ch not in self.where:
            self.where[ch] = next((k for k, m in enumerate(self.maps) if ord(ch) in m), 0)
        return self.where[ch]

    def draw(self, lines):
        s = self.scale
        cell, lead = ADVANCE * self.size * s, self.lead * s
        image = Image.new("RGB", (round(self.width * s), round(len(lines) * lead)), BACKGROUND)
        pen = ImageDraw.Draw(image)
        for row, (string, colors) in enumerate(lines):
            base = (row + 0.72) * lead
            for col, (ch, c) in enumerate(zip(string, colors)):
                if ch == " ":
                    continue
                k = self.font(ch)
                if k == 0:
                    pen.text((col * cell, base), ch, font=self.fonts[0], fill=c, anchor="ls")
                else:                                       # a borrowed glyph: centered in its cell
                    pen.text(((col + 0.5) * cell, base), ch, font=self.fonts[k], fill=c, anchor="ms")
        return image


def tile(typesetters, lines, a, b, blur):
    """Lines a..b-1 as a png (cached). blur = pixels of vertical motion blur; sharp tiles are drawn at twice the size."""
    scale = 1 if blur else 2
    margin = int(np.ceil(blur / LEAD)) + 1 if blur else 0
    lo, hi = max(a - margin, 0), min(b + margin, len(lines))
    key = hashlib.md5(repr((lines[lo:hi], a - lo, b - lo, round(blur, 1), scale, SIZE, LEAD, COLUMN_W, BACKGROUND, FONTS)).encode()).hexdigest()
    path = TILES / f"{key}.png"
    if not path.exists():
        TILES.mkdir(exist_ok=True)
        image = typesetters[scale].draw(lines[lo:hi])
        if blur:
            from scipy.ndimage import uniform_filter1d
            pixels = uniform_filter1d(np.asarray(image, dtype=np.float32), size=max(int(round(blur)), 1), axis=0, mode="nearest")
            image = Image.fromarray(pixels.round().astype(np.uint8))
        image.crop((0, round((a - lo) * LEAD * scale), image.width, round((b - lo) * LEAD * scale))).save(path)
    return path


def fade_edge(top):
    """The background color, opaque at the edge of the screen and clear EDGE pixels in."""
    path = TILES / f"edge_{int(top)}_{EDGE}_{BACKGROUND[1:]}.png"
    if not path.exists():
        TILES.mkdir(exist_ok=True)
        ramp = np.linspace(1, 0, EDGE) ** 1.5
        rgba = np.zeros((EDGE, 8, 4), np.uint8)
        rgba[..., :3] = [int(BACKGROUND[i:i + 2], 16) for i in (1, 3, 5)]
        rgba[..., 3] = (255 * (ramp if top else ramp[::-1]))[:, None]
        Image.fromarray(rgba).save(path)
    m = ImageMobject(str(path))
    m.set_height(EDGE * PX).set_width(1924 * PX, stretch=True)
    return m.move_to(P(960, EDGE / 2 if top else 1080 - EDGE / 2))


# ----------------------------------------------------------------------------- comparator: pieces
COMPARATOR = FLT / "comparator"
TITLE = ("COMPARATOR", 48, 99)                  # string, size, baseline; centered
WRAP = 66                                       # characters a line of code may have
BLOCK_PAD = (18, 20)                            # from a block's outline to its code: sideways, above
BLOCK_PX, BLOCK_R = 1.6, 14                     # outline: stroke, corner radius
LABEL_SIZE_85 = 15
MATCH = "theorem FLT_for_comparator"            # the statement both files have: this line and the rest of it
MATCH_COLOR, MATCH_OPACITY = YELLOW_HL, 0.16
SORRY = "#d73b2f"
# left, top, right, bottom of the outline. The trusted file's bottom is set by its code
TRUSTED_BOX = [70, 180.4, 624.4, None]
PROOF_BOX = [674.2, 180.4, 1227.6, 981.2]
CODE_LEAD = 1.45                                # line spacing, in text sizes
PROOF_FADE = 34                                 # pixels over which the proof fades out at the bottom of its block


def code_size(box):
    """The text size at which WRAP characters fill the block."""
    return (box[2] - box[0] - 2 * BLOCK_PAD[0]) / (WRAP * ADVANCE)


def join_statements(strings):
    """A declaration that a file breaks over several lines, as one line (to be broken again at WRAP)."""
    out = []
    for string in strings:
        if out and re.match(r"(private )?(theorem|lemma)\b", out[-1]) and not out[-1].rstrip().endswith((":=", ":= by")) \
                and string.startswith(" "):
            out[-1] = out[-1].rstrip() + " " + string.strip()
        else:
            out.append(string)
    return out


def first_theorem(path):
    """A comparator file without its doc comments, up to the end of its first theorem."""
    text = re.sub(r"/--.*?-/\n", "", path.read_text(), flags=re.S)
    return text.split("\n\ntheorem FLT_mathlib")[0].rstrip("\n").split("\n")


def code_lines(path, strings, links):
    lines = [(path, [DIM] * len(path)), ("", [])]
    for string in join_statements(strings):
        colors = color(string, links)
        for m in re.finditer(r"\bsorry\b", string):
            colors[m.start():m.end()] = [SORRY] * 5
        lines += wrap(string, colors, WRAP, hang=0)
    return lines


def trusted_lines():
    return code_lines("verification/comparator/Challenge.lean", first_theorem(COMPARATOR / "Challenge.lean"), set())


def proof_lines(count):
    """Solution.lean, then the files it rests on, in the order of the scroll: the first `count` lines."""
    index = {d["key"]: d for d in json.loads((FLT / "index.json").read_text())}
    links = {index[k]["name"].split(".")[-1] for k in ORDER[:READ + 6]}
    lines = code_lines("verification/comparator/Solution.lean", first_theorem(COMPARATOR / "Solution.lean"), links)
    for key in ORDER:
        if len(lines) >= count:
            break
        strings = (FLT / f"S_{key}.lean").read_text().rstrip("\n").split("\n")
        lines += [("", [])] + code_lines(index[key]["path"], strings, links)
    return lines[:count]


def code_image(lines, size, width, fade=0):
    """The lines as an ImageMobject `width` pixels wide (drawn three times that size; cached)."""
    scale, lead = 3, CODE_LEAD * size
    key = hashlib.md5(repr((lines, size, width, fade, lead, BACKGROUND, FONTS)).encode()).hexdigest()
    path = TILES / f"code_{key}.png"
    if not path.exists():
        TILES.mkdir(exist_ok=True)
        image = Typesetter(scale, size, lead, width).draw(lines)
        if fade:
            pixels = np.asarray(image, dtype=np.float32)
            n = round(fade * scale)
            ramp = np.ones(len(pixels))
            ramp[-n:] = np.linspace(1, 0, n) ** 1.5
            back = np.array([int(BACKGROUND[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
            image = Image.fromarray((back + (pixels - back) * ramp[:, None, None]).round().astype(np.uint8))
        image.save(path)
    m = ImageMobject(str(path))
    m.set_height(len(lines) * lead * PX).set_width(width * PX, stretch=True)
    return m


class Block:
    """One labelled block of code: outline, label (a patch of background on the outline's bottom edge, and the text),
    code."""

    def __init__(self, box, label, lines, fade=0):
        left, top, right, bottom = box
        size = code_size(box)
        self.code = code_image(lines, size, right - left - 2 * BLOCK_PAD[0], fade) if lines else None
        if bottom is None:
            bottom = top + BLOCK_PAD[1] + len(lines) * CODE_LEAD * size + 26
        self.box = left, top, right, bottom
        if lines:
            self.code.move_to(P(left + BLOCK_PAD[0], top + BLOCK_PAD[1]), aligned_edge=UL)
        self.outline = RoundedRectangle(width=(right - left) * PX, height=(bottom - top) * PX, corner_radius=BLOCK_R * PX)
        self.outline.move_to(P((left + right) / 2, (top + bottom) / 2))
        self.outline.set_fill(opacity=0).set_stroke(CHILL_BROWN, BLOCK_PX * STROKE_PER_PX)
        text = px_text(label, LABEL_SIZE_85, 0, bottom + 0.36 * LABEL_SIZE_85, weight="BOLD", color=CHILL_BROWN)
        text.set_x(P((left + right) / 2, 0)[0])
        patch = Rectangle(width=text.get_width() + 1.3 * LABEL_SIZE_85 * PX, height=1.4 * LABEL_SIZE_85 * PX).set_fill(BACKGROUND, 1).set_stroke(width=0)
        self.label = VGroup(patch.move_to(P(0, bottom)).set_x(text.get_x()), text)

        if not lines:
            return
        # a marker over the statement: from the line that starts with MATCH to the one that ends with :=
        first = next(k for k, (string, _) in enumerate(lines) if string.startswith(MATCH))
        last = next(k for k in range(first, len(lines)) if lines[k][0].rstrip().endswith(":="))
        lead, cell = CODE_LEAD * size, ADVANCE * size
        width = max(len(lines[k][0]) for k in range(first, last + 1)) * cell + 14
        self.match = RoundedRectangle(width=width * PX, height=((last - first + 1) * lead + 4) * PX, corner_radius=5 * PX)
        self.match.set_fill(MATCH_COLOR, MATCH_OPACITY).set_stroke(MATCH_COLOR, 1.2 * STROKE_PER_PX, 0.9)
        self.match.move_to(P(left + BLOCK_PAD[0] - 7, top + BLOCK_PAD[1] + first * lead - 1), aligned_edge=UL)

    def parts(self):
        return [self.outline, self.label, self.code]


# --- the term tree
TERMS = FLT / "flt_top.json"
SANDBOX_BOX = [1309.1, 180.4, 1862.5, 617.6]
ARROW_PX, ARROW_TIP_85, ARROW_GAP_85 = 2, (15, 8), 4           # stroke; the tip's length and half width; gap at both ends
TREE_UNIT, TREE_LEVEL = 8.6, 9.6                # pixels between two neighbours, and from a level to the next
TREE_TOP, TREE_SHOWN = 30, 33                   # the root's distance from the top of the block; the levels that are centered
TREE_EDGE_PX, TREE_EDGE_R, TREE_EDGE_OPACITY = 1.0, 2.5, 0.75
TREE_DOT = 4.2                                  # a node's diameter
TREE_COLORS = dict(app=CHILL_BROWN, lam="#ee7d45", forall="#ee7d45", have="#ee7d45", let="#ee7d45", const=FRESH_TAN,
                   var="#65c8d0", lit="#5fc492", sort=FRESH_TAN, proj="#b7a5f0", other=CHILL_BROWN)   # as the code in P78-81
TREE_NAME = 12.5                                # size of the names beside the cited theorems
TREE_FADE = (70, 46)                            # the tree fades out this far from the block's bottom, and from its right


def load_terms():
    """-> the root of the three terms as one tree. A node is a dict: kind, label, kids, and name where a theorem's term
    starts."""
    def tree(entry):
        nodes = {n["pos"]: dict(n, kids=[]) for n in entry["nodes"]}
        for pos, n in nodes.items():
            n["kids"] = [nodes[f"{pos.rstrip('/')}/{k}"] for k in range(n["children"])]
        nodes["/"]["name"] = entry["name"]
        return nodes["/"]

    def graft(root, sub):
        stack = [root]
        while stack:
            n = stack.pop()
            for i, kid in enumerate(n["kids"]):
                if kid["kind"] == "const" and kid["label"] == sub["name"]:
                    n["kids"][i] = sub
                    return
                stack.append(kid)
        raise ValueError(f"nothing cites {sub['name']}")
    trees = [tree(entry) for entry in json.loads(TERMS.read_text())]
    for above, below in zip(trees, trees[1:]):
        graft(above, below)
    return trees[0]


def tree_positions(root):
    """Sets depth and x (in neighbours; the root is at 0) for every node: a node is centered over its first and last
    child, and subtrees are as close as they can be. -> [node, ...]"""
    sys.setrecursionlimit(10000)

    def place(n, depth):
        n["depth"] = depth
        if not n["kids"]:
            return [0.0], [0.0]
        left, right, offsets = [], [], []
        for kid in n["kids"]:
            a, b = place(kid, depth + 1)
            off = max(right[i] - a[i] for i in range(min(len(right), len(a)))) + 1 if right else 0.0
            offsets.append(off)
            for i in range(len(a)):
                if i < len(left):
                    left[i], right[i] = min(left[i], a[i] + off), max(right[i], b[i] + off)
                else:
                    left.append(a[i] + off), right.append(b[i] + off)
        x = (offsets[0] + offsets[-1]) / 2
        for kid, off in zip(n["kids"], offsets):
            kid["dx"] = off - x
        return [0.0] + [v - x for v in left], [0.0] + [v - x for v in right]
    place(root, 0)
    root["x"], out, stack = 0.0, [], [root]
    while stack:
        n = stack.pop()
        out.append(n)
        for kid in n["kids"]:
            kid["x"] = n["x"] + kid["dx"]
            stack.append(kid)
    return out


def fade_image(width, height, direction):
    """A patch of the background that is clear on one side and opaque on the other (direction: DOWN or RIGHT)."""
    path = TILES / f"fade_{width}_{height}_{'d' if direction is DOWN else 'r'}_{BACKGROUND[1:]}.png"
    if not path.exists():
        TILES.mkdir(exist_ok=True)
        down = direction is DOWN
        ramp = np.linspace(0, 1, height if down else width) ** 1.3
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[..., :3] = [int(BACKGROUND[i:i + 2], 16) for i in (1, 3, 5)]
        rgba[..., 3] = 255 * (ramp[:, None] if down else ramp[None, :])
        Image.fromarray(rgba).save(path)
    m = ImageMobject(str(path))
    return m.set_height(height * PX).set_width(width * PX, stretch=True)


class TermTree:
    """The part of the tree that is inside the sandbox block. levels: [[edges and dots of one level], ...] from the root
    down; names: [(level, text), ...]; fades: what hides its bottom and right ends."""

    def __init__(self, box):
        left, top, right, bottom = box
        nodes = tree_positions(load_terms())
        shown = [n["x"] for n in nodes if n["depth"] <= TREE_SHOWN]
        x0 = (left + right) / 2 - TREE_UNIT * (min(shown) + max(shown)) / 2
        # further right if a name would stick out of the block on the left
        for n in nodes:
            if "name" in n and n["depth"] <= TREE_SHOWN:
                wide = px_text(n["name"], TREE_NAME, 0, 0, weight="SEMIBOLD").get_width() / PX
                x0 = max(x0, left + 16 + wide + 11 - TREE_UNIT * n["x"])
        for n in nodes:
            n["px"], n["py"] = x0 + TREE_UNIT * n["x"], top + TREE_TOP + TREE_LEVEL * n["depth"]
            n["in"] = left + 8 < n["px"] < right - 6 and n["py"] < bottom - 5
        depth = max(n["depth"] for n in nodes if n["in"])
        self.levels, self.names = [[] for _ in range(depth + 1)], []
        dots = [[] for _ in range(depth + 1)]
        for n in nodes:
            if not n["in"]:
                continue
            for kid in n["kids"]:
                if kid["in"]:
                    self.levels[kid["depth"]].append(self.edge(n, kid))
            dot = Circle(radius=0.5 * TREE_DOT * PX * (1.7 if "name" in n else 1)).move_to(P(n["px"], n["py"]))
            color = LINK if "name" in n else TREE_COLORS[n["kind"]]
            if n["kids"] and "name" not in n:
                dot.set_fill(BACKGROUND, 1).set_stroke(color, 1.0 * STROKE_PER_PX)
            else:
                dot.set_fill(color, 1).set_stroke(width=0)
            dots[n["depth"]].append(dot)
            if "name" in n:
                text = px_text(n["name"], TREE_NAME, 0, n["py"] + 0.36 * TREE_NAME, weight="SEMIBOLD", color=LINK)
                text.shift((P(n["px"] - 11, 0)[0] - text.get_right()[0]) * RIGHT)
                self.names.append((n["depth"], text))
        for level, group in zip(self.levels, dots):
            level += group                                      # the dots on top of the edges
        down, side = TREE_FADE
        self.fades = [fade_image(round(right - left - 6), down, DOWN).move_to(P((left + right) / 2, bottom - 3 - down / 2)),
                      fade_image(side, round(bottom - top - 6), RIGHT).move_to(P(right - 3 - side / 2, (top + bottom) / 2))]

    @staticmethod
    def edge(a, b):
        """From a node across to above its child, round the corner, and down to it."""
        x0, y0, x1, y1 = a["px"], a["py"], b["px"], b["py"]
        edge, r = VMobject().start_new_path(P(x0, y0)), min(TREE_EDGE_R, abs(x1 - x0), y1 - y0)
        if r > 0.01:
            s, k = np.sign(x1 - x0), 0.5523
            edge.add_line_to(P(x1 - s * r, y0))
            edge.add_cubic_bezier_curve_to(P(x1 - s * r * (1 - k), y0), P(x1, y0 + r * (1 - k)), P(x1, y0 + r))
        edge.add_line_to(P(x1, y1))
        return edge.set_fill(opacity=0).set_stroke(CHILL_BROWN, TREE_EDGE_PX * STROKE_PER_PX, TREE_EDGE_OPACITY)

    def parts(self):
        return [*[m for level in self.levels for m in level], *self.fades, *[text for _, text in self.names]]


def build_sandbox(proof):
    """-> (arrow from the proof, the sandbox block without code, its tree)."""
    left, top, right, bottom = SANDBOX_BOX
    block = Block(SANDBOX_BOX, "BUILD IN SANDBOX", None)
    y, x0, x1 = (top + bottom) / 2, proof.box[2] + ARROW_GAP_85, left - ARROW_GAP_85
    length, half = ARROW_TIP_85
    line = Line(P(x0, y), P(x1 - length + 2, y)).set_stroke(FRESH_TAN, ARROW_PX * STROKE_PER_PX)
    tip = Polygon(P(x1, y), P(x1 - length, y - half), P(x1 - length + 4, y), P(x1 - length, y + half))
    return VGroup(line, tip.set_fill(FRESH_TAN, 1).set_stroke(width=0)), block, TermTree(SANDBOX_BOX)


KERNEL = ("CHECK WITH KERNEL", 30, 158)         # string, size, its baseline below the sandbox block
KERNEL_ARROW = (33, 108)                        # the arrow down to it: from and to, below the block


def build_kernel():
    """-> (arrow down from the sandbox block, the text)."""
    left, top, right, bottom = SANDBOX_BOX
    x, (y0, y1), (length, half) = (left + right) / 2, KERNEL_ARROW, ARROW_TIP_85
    line = Line(P(x, bottom + y0), P(x, bottom + y1 - length + 2)).set_stroke(FRESH_TAN, ARROW_PX * STROKE_PER_PX)
    tip = Polygon(P(x, bottom + y1), P(x - half, bottom + y1 - length), P(x, bottom + y1 - length + 4), P(x + half, bottom + y1 - length))
    string, size, base = KERNEL
    text = px_text(string, size, 0, bottom + base, weight="BOLD")
    text.set_x(P(x, 0)[0])
    return VGroup(line, tip.set_fill(FRESH_TAN, 1).set_stroke(width=0)), text


def build_comparator():
    """-> (title, trusted file, proof)."""
    string, size, base = TITLE
    title = px_text(string, size, 0, base, weight="BOLD", color=CHILL_BROWN)
    title.set_x(0)
    trusted = Block(TRUSTED_BOX, "TRUSTED FILE", trusted_lines())
    lead = CODE_LEAD * code_size(PROOF_BOX)
    count = int((PROOF_BOX[3] - PROOF_BOX[1] - BLOCK_PAD[1] - 8) / lead)
    proof = Block(PROOF_BOX, "PROOF", proof_lines(count), fade=PROOF_FADE)
    return title, trusted, proof


# ----------------------------------------------------------------------------- scenes
class ComparatorStill(Scene):
    default_camera_config = dict(background_color=BACKGROUND)

    def construct(self):
        title, trusted, proof = build_comparator()
        arrow, sandbox, tree = build_sandbox(proof)
        self.add(title, *trusted.parts(), *proof.parts(), trusted.match, proof.match, arrow, sandbox.outline, *tree.parts(),
                 sandbox.label, *build_kernel())
        self.wait(1)


class P85Comparator(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    TITLE_IN = 1.0
    BLOCK_IN = 1.6            # one block: outline, label, code
    BETWEEN = 1.0
    MATCH_IN, HOLD_BLOCKS = 2.0, 2.0     # the statement marked in both blocks, and the wait before that
    HOLD_MATCH = 3.0
    SANDBOX_IN = 1.6          # the arrow and the block
    TREE_IN, TREE_LEVEL_IN = 5.0, 0.5    # the tree, root to bottom; and one level of it
    HOLD_TREE = 3.0
    KERNEL_IN = 1.4           # the arrow down and the text
    END_HOLD = 20.0

    def construct(self):
        title, trusted, proof = build_comparator()
        self.wait(0.3)
        self.play(FadeIn(title, 10 * PX * UP), run_time=self.TITLE_IN)
        for block in (trusted, proof):
            T = self.BLOCK_IN
            self.add(block.outline, block.label)
            block.label.set_opacity(0)
            self.play(at(ShowCreation(block.outline), 0, 0.7 * T, T), at(block.label.animate.set_opacity(1).build(), 0.3 * T, 0.8 * T, T),
                      at(FadeIn(block.code), 0.4 * T, T, T))
            self.wait(self.BETWEEN)
        self.wait(self.HOLD_BLOCKS)
        self.play(*[GrowFromEdge(block.match, LEFT) for block in (trusted, proof)], run_time=self.MATCH_IN)
        self.wait(self.HOLD_MATCH)

        # into the sandbox: the arrow, the block, then the tree from the root down
        arrow, sandbox, tree = build_sandbox(proof)
        T = self.SANDBOX_IN
        self.add(sandbox.outline, sandbox.label)
        sandbox.label.set_opacity(0)
        self.play(at(GrowFromPoint(arrow, arrow.get_left()), 0, 0.4 * T, T), at(ShowCreation(sandbox.outline), 0.3 * T, T, T),
                  at(sandbox.label.animate.set_opacity(1).build(), 0.6 * T, T, T))
        T, each = self.TREE_IN, self.TREE_LEVEL_IN
        step = (T - each) / (len(tree.levels) - 1)
        anims = [at(FadeIn(m), k * step, k * step + each, T) if isinstance(m, Circle) else at(ShowCreation(m), k * step, k * step + each, T)
                 for k, level in enumerate(tree.levels) for m in level]
        anims += [at(FadeIn(text), k * step, k * step + 0.6, T) for k, text in tree.names]
        # everything in place first (nothing of the tree shows before its turn), so that the fades stay on top of it
        self.add(*[m for level in tree.levels for m in level], *tree.fades, sandbox.outline, sandbox.label,
                 *[text for _, text in tree.names])
        self.play(*anims)
        self.wait(self.HOLD_TREE)

        # the kernel: the arrow down and the text
        down, text = build_kernel()
        T = self.KERNEL_IN
        self.play(at(GrowFromPoint(down, down.get_top()), 0, 0.6 * T, T), at(FadeIn(text, 10 * PX * DOWN), 0.4 * T, T, T))
        self.wait(self.END_HOLD)


class P85(Scene):
    default_camera_config = dict(background_color=BACKGROUND)
    STATEMENT_IN = 1.2
    HOLD_STATEMENT = 3.0
    REST_IN = 0.8             # the lines under the statement
    READ_SPEED = 3.0          # lines per second
    EASE = 1.5                # seconds to get up to it
    ACCEL = 10.0              # seconds from reading speed to top speed
    TOP_SPEED = 80.0          # lines per second
    CRUISE = 8.0              # seconds at top speed; the scene ends in motion
    READ_UNTIL = 14           # the speeding up starts when the last line that's read is this many lines up the screen

    def motion(self, read_lines):
        """-> (times, lines scrolled, lines per second), sampled finely."""
        dt, t, p, t_a = 1 / 240, 0.0, 0.0, None
        ts, ps, vs = [], [], []
        while t_a is None or t - t_a < self.ACCEL + self.CRUISE:
            if t_a is None and p >= read_lines - (1080 - Y0) / LEAD + self.READ_UNTIL:
                t_a = t
            if t_a is None:
                v = self.READ_SPEED * smooth(min(t / self.EASE, 1))
            else:
                v = self.READ_SPEED * (self.TOP_SPEED / self.READ_SPEED) ** smooth(min((t - t_a) / self.ACCEL, 1))
            ts.append(t), ps.append(p), vs.append(v)
            p += v * dt
            t += dt
        return np.array(ts), np.array(ps), np.array(vs)

    def construct(self):
        lines, statement, read_lines = load_lines()
        ts, ps, vs = self.motion(read_lines)
        lines = lines[:int(ps[-1] + (1080 - Y0) / LEAD) + 2]
        fps = self.camera.fps

        # tiles: (first line, one past the last, blur)
        def blur_of(a, b):
            at_center = np.interp((a + b) / 2 - (540 - Y0) / LEAD, ps, vs, left=0)
            px = at_center * LEAD / fps * SHUTTER
            return px if px >= BLUR_FROM else 0
        spans, a = [(0, statement)], statement
        while a < len(lines):
            b = min(a + 12, len(lines))
            spans.append((a, b))
            a = b
        typesetters = {1: Typesetter(1), 2: Typesetter(2)}
        tiles = []
        for a, b in spans:
            m = ImageMobject(str(tile(typesetters, lines, a, b, blur_of(a, b))))
            m.set_height((b - a) * LEAD * PX).set_width(COLUMN_W * PX, stretch=True)
            m.top = Y0 + a * LEAD
            m.move_to(P(X0 + COLUMN_W / 2, m.top + (b - a) * LEAD / 2))
            tiles.append(m)

        first, rest = tiles[0], tiles[1:]
        self.wait(0.3)
        self.play(FadeIn(first), run_time=self.STATEMENT_IN)
        self.wait(self.HOLD_STATEMENT)
        edges = [fade_edge(True), fade_edge(False)]
        on_screen = [m for m in rest if m.top < 1080]
        self.add(*rest, *edges)
        for m in rest:
            m.set_opacity(0 if m in on_screen else 1)
        self.play(*[m.animate.set_opacity(1) for m in on_screen], run_time=self.REST_IN)

        clock = ValueTracker(0.0)

        def scroll(m):
            p = float(np.interp(clock.get_value(), ts, ps))
            for t in tiles:
                t.set_y(P(0, t.top - p * LEAD)[1] - t.get_height() / 2)
        first.add_updater(scroll)
        self.play(clock.animate.set_value(ts[-1]), run_time=float(ts[-1]), rate_func=linear)
        first.clear_updaters()
