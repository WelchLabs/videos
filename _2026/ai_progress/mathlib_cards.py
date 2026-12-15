"""
Mathlib paper-cutout cards -> print-ready SVG sheets for Illustrator.

    python3 _2026/ai_progress/mathlib_cards.py

Reads data/mathlib/cards.csv and writes US Letter sheets (COLS x ROWS cards each) to mathlib_cards/, one set per
layer (buzzard_01.svg, ..., library_01.svg, ...) so the two layers can go on different paper. Each card is the
equation (LaTeX, Computer Modern) over the title (all caps, Open Sans). Everything is typeset by xelatex and turned
into plain outlines by dvisvgm, so the SVGs need no fonts and open in Illustrator as ordinary paths.

Each card is a group named after its title; the grey cut ticks at the cell corners are in their own "cut_guides"
group (delete or hide it if you don't want them printed). To change a card, edit cards.csv and run this again.
"""
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
CARDS = HERE / "data" / "mathlib" / "cards.csv"
OUT = HERE / "mathlib_cards"

# ----------------------------------------------------------------------------- look (all lengths in points, 72/in)
PAGE_W, PAGE_H = 612, 792            # US Letter, portrait
COLS, ROWS = 2, 6                    # 12 cards a sheet
MARGIN_X, MARGIN_Y = 36, 36          # printer margin; the grid fills the rest
PAD_X = 16                           # room kept clear at the left / right of a card

TITLE_FONT = Path.home() / "Library/Fonts/OpenSans-SemiBold.ttf"   # no OpenSans-Bold on this machine; swap if added
TITLE_PT = 12.5
TITLE_TRACK = 4                      # letterspacing, percent of the font size
TITLE_LEADING = 1.32                 # line pitch / font size
MATH_PT = 17                         # size the equation is set at (shrunk to fit if it is too wide or tall)
MATH_MAX_H = 46
GAP = 13                             # equation to title
INK = "#000000"
SHOW_CUT_GUIDES = True
GUIDE_LEN, GUIDE_PX, GUIDE_COLOR = 5, 0.4, "#9a9a9a"

CELL_W = (PAGE_W - 2 * MARGIN_X) / COLS
CELL_H = (PAGE_H - 2 * MARGIN_Y) / ROWS


# ----------------------------------------------------------------------------- titles: wrap to the card width
def make_measure():
    font = TTFont(str(TITLE_FONT))
    cmap, hmtx, upm = font.getBestCmap(), font["hmtx"], font["head"].unitsPerEm

    def width(s):
        adv = sum(hmtx[cmap.get(ord(c), ".notdef")][0] for c in s) / upm
        return (adv + len(s) * TITLE_TRACK / 100) * TITLE_PT
    return width


def wrap(title, width, max_w):
    """Split a title into the fewest lines that fit, balanced so the lines are about the same length."""
    words = title.split()
    if width(title) <= max_w or len(words) == 1:
        return [title]
    best = None
    for i in range(1, len(words)):                       # two lines: the most even split that fits
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if max(width(a), width(b)) <= max_w:
            score = abs(width(a) - width(b))
            if best is None or score < best[0]:
                best = (score, [a, b])
    if best:
        return best[1]
    lines, cur = [], ""                                  # greedy, for anything longer
    for w in words:
        if cur and width(cur + " " + w) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


# ----------------------------------------------------------------------------- typesetting: xelatex -> outlines
PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage{amsmath,amssymb}
\usepackage{fontspec}
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{0pt}
\newfontface\titlefont[Path=%s/,LetterSpace=%s]{%s}
\begin{document}
"""


def tex_escape(s):
    return re.sub(r"([&%$#_{}])", r"\\\1", s).replace("'", "’")      # typographic apostrophe


def typeset(items):
    """items: list of ("math" | "title", string) -> list of (width, height, svg fragment drawn from 0,0)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        body = []
        for kind, s in items:
            if kind == "raw":
                body.append(r"\begin{preview}%s\end{preview}" % s)
            elif kind == "math":
                body.append(r"\begin{preview}$\displaystyle %s$\end{preview}" % s)
            else:
                body.append(r"\begin{preview}{\titlefont\fontsize{10}{12}\selectfont %s}\end{preview}" % tex_escape(s))
        tex = PREAMBLE % (TITLE_FONT.parent, TITLE_TRACK, TITLE_FONT.name) + "\n".join(body) + "\n\\end{document}\n"
        (tmp / "cards.tex").write_text(tex)
        r = subprocess.run(["xelatex", "-no-pdf", "-interaction=nonstopmode", "-halt-on-error", "cards.tex"],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            sys.exit("xelatex failed:\n" + r.stdout[-3000:])
        r = subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "-p1-", "-o", "p-%p.svg", "cards.xdv"],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            sys.exit("dvisvgm failed:\n" + r.stderr[-3000:])
        pages = sorted(tmp.glob("p-*.svg"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
        if len(pages) != len(items):
            sys.exit(f"expected {len(items)} pages from dvisvgm, got {len(pages)}")
        return [flatten(p.read_text()) for p in pages]


def flatten(svg):
    """One dvisvgm page -> (w, h, fragment): glyph <use>s replaced by their paths, origin moved to the top left."""
    x0, y0, w, h = map(float, re.search(r"viewBox='([^']+)'", svg).group(1).split())
    glyphs = {}
    for tag in re.findall(r"<path[^>]*\bid='[^>]*>", svg):
        a = dict(re.findall(r"([\w:]+)='([^']*)'", tag))
        glyphs[a["id"]] = a.get("d", "")
    body = svg.split("</defs>")[-1] if "</defs>" in svg else svg.split(">", 2)[-1]
    body = re.sub(r"</?g[^>]*>|</svg>|<\?xml[^>]*>|<!DOCTYPE[^>]*>|<svg[^>]*>", "", body)

    def use(m):
        a = dict(re.findall(r"([\w:]+)='([^']*)'", m.group(0)))
        return "<path d='%s' transform='translate(%s,%s)'/>" % (glyphs[a["xlink:href"][1:]], a.get("x", 0), a.get("y", 0))
    body = re.sub(r"<use[^>]*/>", use, body)
    parts = [p.strip() for p in body.split("\n") if p.strip()]
    return w, h, "<g transform='translate(%s,%s)'>%s</g>" % (-x0, -y0, "".join(parts))


# ----------------------------------------------------------------------------- layout
def card_svg(card, parts, x, y):
    """One card, centered in the cell whose top left is (x, y)."""
    title_scale = TITLE_PT / 10
    pitch = TITLE_PT * TITLE_LEADING
    cap_h = max(h for _, h, _ in parts["lines"][:1]) * title_scale
    title_h = pitch * (len(parts["lines"]) - 1) + cap_h
    out = []
    if parts["math"]:
        mw, mh, frag = parts["math"]
        s = min(MATH_PT / 10, (CELL_W - 2 * PAD_X) / mw, MATH_MAX_H / mh)
        mw, mh = mw * s, mh * s
        top = y + (CELL_H - (mh + GAP + title_h)) / 2
        out.append("<g transform='translate(%.2f,%.2f) scale(%.4f)'>%s</g>" % (x + (CELL_W - mw) / 2, top, s, frag))
        top += mh + GAP
    else:
        top = y + (CELL_H - title_h) / 2
    for i, (lw, lh, frag) in enumerate(parts["lines"]):
        out.append("<g transform='translate(%.2f,%.2f) scale(%.4f)'>%s</g>"
                   % (x + (CELL_W - lw * title_scale) / 2, top + i * pitch, title_scale, frag))
    name = escape(re.sub(r"[^A-Za-z0-9]+", "_", card["title"]).strip("_").lower(), {"'": ""})
    return "<g id='%s_%s' fill='%s'>%s</g>" % (card["date"].replace("-", "_"), name, INK, "".join(out))


def guides():
    out = []
    for c in range(COLS + 1):
        for r in range(ROWS + 1):
            x, y = MARGIN_X + c * CELL_W, MARGIN_Y + r * CELL_H
            out.append("<path d='M%.2f %.2fH%.2fM%.2f %.2fV%.2f'/>"
                       % (x - GUIDE_LEN, y, x + GUIDE_LEN, x, y - GUIDE_LEN, y + GUIDE_LEN))
    return "<g id='cut_guides' fill='none' stroke='%s' stroke-width='%s'>%s</g>" % (GUIDE_COLOR, GUIDE_PX, "".join(out))


# ----------------------------------------------------------------------------- the centre piece
WORDMARK = "mathlib"
WORDMARK_W = 400                     # printed width of each version, points
WORDMARKS = [                        # (name, TeX that sets the word); all on one sheet, cut out the one you like
    ("open_sans_semibold", r"{\titlefont\fontsize{10}{12}\selectfont %s}"),
    ("open_sans_extrabold", r"{\fontspec[Path=%s/]{OpenSans-ExtraBold.ttf}\fontsize{10}{12}\selectfont %%s}"
     % TITLE_FONT.parent),
    ("computer_modern", r"{\rmfamily %s}"),
    ("computer_modern_typewriter", r"{\ttfamily %s}"),
]


def wordmark_sheet():
    set_ = typeset([("raw", tex % WORDMARK) for _, tex in WORDMARKS])
    slot = (PAGE_H - 2 * MARGIN_Y) / len(WORDMARKS)
    body = []
    for i, ((name, _), (w, h, frag)) in enumerate(zip(WORDMARKS, set_)):
        s = WORDMARK_W / w
        body.append("<g id='%s' fill='%s' transform='translate(%.2f,%.2f) scale(%.4f)'>%s</g>"
                    % (name, INK, (PAGE_W - WORDMARK_W) / 2, MARGIN_Y + i * slot + (slot - h * s) / 2, s, frag))
    path = OUT / "mathlib_wordmark.svg"
    path.write_text("<?xml version='1.0' encoding='UTF-8'?>\n"
                    "<svg xmlns='http://www.w3.org/2000/svg' width='%dpt' height='%dpt' viewBox='0 0 %d %d'>\n"
                    % (PAGE_W, PAGE_H, PAGE_W, PAGE_H) + "\n".join(body) + "\n</svg>\n")
    print(path.relative_to(HERE))


def main():
    cards = list(csv.DictReader(open(CARDS)))
    width = make_measure()
    items, index = [], []
    for c in cards:
        lines = wrap(c["title"], width, CELL_W - 2 * PAD_X)
        c["_math"] = len(items) if c["latex"].strip() else None
        if c["latex"].strip():
            items.append(("math", c["latex"]))
        c["_lines"] = list(range(len(items), len(items) + len(lines)))
        items += [("title", ln) for ln in lines]
    set_ = typeset(items)
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.svg"):
        old.unlink()
    per = COLS * ROWS
    for layer in sorted({c["layer"] for c in cards}):
        group = [c for c in cards if c["layer"] == layer]
        for s in range(0, len(group), per):
            body = []
            for i, c in enumerate(group[s:s + per]):
                parts = dict(math=set_[c["_math"]] if c["_math"] is not None else None,
                             lines=[set_[j] for j in c["_lines"]])
                body.append(card_svg(c, parts, MARGIN_X + (i % COLS) * CELL_W, MARGIN_Y + (i // COLS) * CELL_H))
            path = OUT / f"{layer}_{s // per + 1:02d}.svg"
            path.write_text(
                "<?xml version='1.0' encoding='UTF-8'?>\n"
                "<svg xmlns='http://www.w3.org/2000/svg' width='%dpt' height='%dpt' viewBox='0 0 %d %d'>\n"
                % (PAGE_W, PAGE_H, PAGE_W, PAGE_H)
                + (guides() + "\n" if SHOW_CUT_GUIDES else "")
                + "<g id='cards'>\n" + "\n".join(body) + "\n</g>\n</svg>\n")
            print(path.relative_to(HERE), len(group[s:s + per]), "cards")
    wordmark_sheet()


if __name__ == "__main__":
    main()
