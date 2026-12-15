"""
P5-9 - Alpöge quote -> Navier-Stokes: who did what -> timeline -> second Alpöge quote  (ManimGL)

    manimgl _2026/ai_progress/p5_9.py P5_9

One continuous take. Storyboards: quotes.ai (quotes-01, -02) and p6_7.ai (p6_7-01..03) in the graphics folder.

  P5        quote 1 comes in (same as quote_card.P5)
  P6 beat 1 everything fades except Alpöge, who moves down-left while the NAVIER-STOKES title draws on   (p6_7-01)
     beat 2 Buckmaster + the Euler equations
     beat 3 the three shrink to the left half, the divider draws, OpenAI + the Navier-Stokes equations   (p6_7-02)
  P7        both sides shrink outward and the timeline box opens on the divider; the 4 entries come in   (p6_7-03)
  P8        everything fades except Alpöge, who moves up into quote 2; the quote comes in around him, key phrases already bright

Positions are storyboard pixels (1920x1080). The left side (Alpöge, Buckmaster, Euler) and the right side (OpenAI,
Navier-Stokes) are each one group that scales and slides between storyboards. Timings are class attributes on P5_9.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quote_card import *       # noqa: E402  (QuoteCard, px_text, P, PX, palette, QUOTE_01, QUOTE_02, ...)

# ----------------------------------------------------------------------------- storyboard numbers
TITLE = ("NAVIER–STOKES EXISTENCE AND SMOOTHNESS", 42, 475.11, 92.64)

# left side, as laid out in p6_7-01. Avatar = (center x, center y, diameter) of the visible circle.
ALP_AVATAR = (705.98, 697.91, 230.9)
ALP_NAME = (597.15, 858.14)
BUCK_AVATAR = (1190.89, 692.06, 221.7)
BUCK_NAME = (1054.27, 858.14)
NAME_SIZE_1, ROLE_SIZE_1, ROLE_DROP = 31.98, 14.99, 26.95
EULER_LEFT, EULER_Y, EULER_W = 599.32, 360.5, 731.0         # left edge, vertical center, width of the equation
EULER_LABEL = ("EULER EQUATIONS", 31.36, 836.69, 461.06)

# where Alpöge's avatar center goes, and how big the left side is relative to -01
LEFT_2 = ((280.17, 646.18), 1.19 / 1.56)      # p6_7-02
LEFT_3 = ((188.07, 618.63), 1.05 / 1.56)      # p6_7-03

# right side, as laid out in p6_7-02
OPENAI_AVATAR = (1434.6, 658.34, 154.26)
OPENAI_NAME = ("OpenAI Team", 24.48, 1354.38, 770.92)
NS_LEFT = 1120.7
NS_LABEL = ("NAVIER-STOKES", 24, 1348.89, 466.03)
RIGHT_3 = ((1521.51, 628.88), 68.21 / 77.13)  # p6_7-03: OpenAI circle center, scale relative to -02

DIVIDER_X, DIVIDER_TOP, DIVIDER_BOTTOM = 958.39, 160.63, 1006.04

# timeline box (wider than the storyboard's 456 to make room for the number badges; height fits the text)
BOX_W, BOX_CY, BOX_R = 500, 580.8, 19.45
BOX_PAD_X, BOX_PAD_Y = 30, 40
TL_SIZE, TL_LEAD, TL_GAP = 21.5, 28, 26          # text size, leading, extra space between entries
BADGE, BADGE_R, BADGE_GAP, BADGE_NUM = 36, 8, 14, 23
BADGE_WEIGHT = "SEMIBOLD"                        # MEDIUM / SEMIBOLD / ULTRABOLD are the installed Open Sans weights
LINE_PX, BADGE_LINE_PX = 1.75, 2.0               # stroke of the divider + box, and of the number badges

TIMELINE = [
    "OpenAI hears a rumor that two Millennium Prize Problems have been solved. Launches agent swarm.",
    "Buckmaster hears about OpenAI’s effort and contacts the company.",
    "Two calls occur between OpenAI team members and Buckmaster. Buckmaster reports that OpenAI wants to publish "
    "with Buckmaster, but not Alpöge.",
    "Buckmaster publicly raises the question of whether his Codex sessions were used in OpenAI’s solution. "
    "OpenAI denies this.",
]

EULER_TEX = R"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} \enspace=\enspace -\nabla p \,+\, \mathbf{f}, \quad\; \nabla\cdot\mathbf{u} = 0"
NS_TEX = R"\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} \enspace=\enspace -\nabla p \,+\, \nu\,\Delta\mathbf{u} \,+\, \mathbf{f}, \quad\; \nabla\cdot\mathbf{u} = 0"


# ----------------------------------------------------------------------------- pieces
def avatar_at(path, cx, cy, d):
    return circle_avatar(path, d).move_to(P(cx, cy))


def label(spec, weight="BOLD", color=CHILL_BROWN):
    string, size, x, y = spec
    return px_text(string, size, x, y, weight=weight, color=color)


def resized(group, ref, to, scale):
    """Target for group.animate: scaled, with the point `ref` (a mobject's center) landing on storyboard pixel `to`."""
    return group.animate.scale(scale, about_point=ref.get_center()).shift(P(*to) - ref.get_center())


def timeline():
    """-> (entries, box width, box height). Each entry is VGroup(badge, number, text lines), laid out in pixels
    with the box's top-left corner at its final place."""
    x0 = DIVIDER_X - BOX_W / 2 + BOX_PAD_X
    text_x = x0 + BADGE + BADGE_GAP
    text_w = BOX_W - 2 * BOX_PAD_X - BADGE - BADGE_GAP
    wrapped = [wrap(t, TL_SIZE, text_w) for t in TIMELINE]
    n_lines = sum(len(w) for w in wrapped)
    content_h = CAP * TL_SIZE + (n_lines - 1) * TL_LEAD + (len(TIMELINE) - 1) * TL_GAP
    box_h = content_h + 2 * BOX_PAD_Y
    base = BOX_CY - content_h / 2 + CAP * TL_SIZE
    entries = VGroup()
    for i, lines in enumerate(wrapped):
        cy = base - CAP * TL_SIZE + BADGE / 2  # top of the badge level with the top of the entry's first line
        badge = RoundedRectangle(width=BADGE * PX, height=BADGE * PX, corner_radius=BADGE_R * PX)
        badge.set_fill(FRESH_TAN, 0.08).set_stroke(CHILL_BROWN, BADGE_LINE_PX * STROKE_PER_PX)
        badge.move_to(P(x0 + BADGE / 2, cy))
        num = px_text(str(i + 1), BADGE_NUM, 0, 0, weight=BADGE_WEIGHT).move_to(badge)
        text = VGroup(*[px_text(line, TL_SIZE, text_x, base + k * TL_LEAD) for k, line in enumerate(lines)])
        entries.add(VGroup(badge, num, text))
        base += len(lines) * TL_LEAD + TL_GAP
    return entries, BOX_W, box_h


# ----------------------------------------------------------------------------- scene
class P5_9(Scene):
    # P5
    QUOTE_1_IN = 3.5
    QUOTE_1_HOLD = 3.0
    # P6
    TO_TITLE = 2.4           # quote fades, Alpöge moves, title draws
    BUCK_IN = 1.4
    HOLD_EULER = 3.0
    SPLIT = 1.5               # left side shrinks over, divider draws
    OPENAI_IN = 2.4
    HOLD_SPLIT = 3.0
    # P7
    BOX_OPEN = 1.5
    ENTRY_IN = 0.9
    ENTRY_HOLD = (2.5, 2.0, 3.5, 3.5)      # after each of the 4 entries
    # P8
    TO_QUOTE_2 = 1.6
    QUOTE_2_IN = 3.5
    END_HOLD = 20.0

    def construct(self):
        # ---------------------------------------------------------------- P5: quote 1
        self.wait(1)
        card = QuoteCard(**QUOTE_01).lit("It’s obviously the most significant moment in mathematical history.")
        self.play(card.intro(run_time=self.QUOTE_1_IN))
        self.wait(self.QUOTE_1_HOLD)

        # ---------------------------------------------------------------- P6 beat 1: Alpöge + title
        alp_avatar, alp_name, alp_role = card.avatar, card.name, card.role
        self.remove(card)
        self.add(card.rest(), alp_avatar, alp_name, alp_role)
        title = label(TITLE)
        cx, cy, d = ALP_AVATAR
        self.play(
            FadeOut(card.rest(), rate_func=squish_rate_func(smooth, 0, 0.5)),      # gone by halfway
            alp_avatar.animate.set_height(alp_avatar.get_height() * d / AVATAR_D).move_to(P(cx, cy)),
            Transform(alp_name, px_text("Levent Alpöge", NAME_SIZE_1, *ALP_NAME, weight="SEMIBOLD")),
            Transform(alp_role, px_text("Mathematician at Anthropic", ROLE_SIZE_1, ALP_NAME[0],
                                        ALP_NAME[1] + ROLE_DROP, weight="NORMAL", color=CHILL_BROWN)),
            Write(title, stroke_color=CHILL_BROWN, stroke_width=1.5),
            run_time=self.TO_TITLE,
        )

        # ---------------------------------------------------------------- P6 beat 2: Buckmaster + Euler
        buck_avatar = avatar_at(ICONS / "tristan-buckmaster.png", *BUCK_AVATAR)
        buck_name = px_text("Tristan Buckmaster", NAME_SIZE_1, *BUCK_NAME, weight="SEMIBOLD")
        buck_role = px_text("Mathematician at NYU", ROLE_SIZE_1, BUCK_NAME[0], BUCK_NAME[1] + ROLE_DROP,
                            weight="NORMAL", color=CHILL_BROWN)
        euler = Tex(EULER_TEX).set_fill(FRESH_TAN, 1)
        tex_scale = EULER_W * PX / euler.get_width()
        euler.scale(tex_scale).move_to(P(EULER_LEFT, EULER_Y), aligned_edge=LEFT)
        euler_label = label(EULER_LABEL)
        up = 12 * PX * UP
        self.play(
            FadeIn(buck_avatar, scale=0.92), FadeIn(buck_name, shift=up), FadeIn(buck_role, shift=up),
            Write(euler, stroke_color=FRESH_TAN, stroke_width=1.5), FadeIn(euler_label, shift=up),
            run_time=self.BUCK_IN,
        )
        self.wait(self.HOLD_EULER)

        # ---------------------------------------------------------------- P6 beat 3: split, OpenAI + Navier-Stokes
        left = Group(alp_avatar, alp_name, alp_role, buck_avatar, buck_name, buck_role, euler, euler_label)
        mid = P(DIVIDER_X, BOX_CY)
        div_top = Line(mid, P(DIVIDER_X, DIVIDER_TOP)).set_stroke(CHILL_BROWN, LINE_PX * STROKE_PER_PX)
        div_bottom = Line(mid, P(DIVIDER_X, DIVIDER_BOTTOM)).set_stroke(CHILL_BROWN, LINE_PX * STROKE_PER_PX)
        late = squish_rate_func(smooth, 0.45, 1)        # the divider waits for the left side to clear it
        self.play(resized(left, alp_avatar, *LEFT_2), ShowCreation(div_top, rate_func=late),
                  ShowCreation(div_bottom, rate_func=late), run_time=self.SPLIT)

        openai_avatar = avatar_at(ICONS / "openai.png", *OPENAI_AVATAR)
        openai_name = label(OPENAI_NAME, weight="SEMIBOLD", color=FRESH_TAN)
        ns = Tex(NS_TEX).set_fill(FRESH_TAN, 1).scale(tex_scale * LEFT_2[1])
        ns.move_to(np.array([P(NS_LEFT, 0)[0], euler.get_center()[1], 0]), aligned_edge=LEFT)
        ns_label = label(NS_LABEL)
        self.play(
            FadeIn(openai_avatar, scale=0.92), FadeIn(openai_name, shift=up),
            Write(ns, stroke_color=FRESH_TAN, stroke_width=1.5), FadeIn(ns_label, shift=up),
            run_time=self.OPENAI_IN,
        )
        self.wait(self.HOLD_SPLIT)

        # ---------------------------------------------------------------- P7: timeline box
        right = Group(openai_avatar, openai_name, ns, ns_label)
        entries, box_w, box_h = timeline()
        box = VGroup()

        def open_box(group, alpha):
            w, h = max(box_w * alpha, 1e-3), max(box_h * alpha, 1e-3)
            rect = RoundedRectangle(width=w * PX, height=h * PX, corner_radius=min(BOX_R, w / 2, h / 2) * PX)
            rect.set_fill(opacity=0).set_stroke(CHILL_BROWN, LINE_PX * STROKE_PER_PX).move_to(mid)
            box.set_submobjects([rect])
            div_top.put_start_and_end_on(P(DIVIDER_X, BOX_CY - h / 2), P(DIVIDER_X, DIVIDER_TOP))
            div_bottom.put_start_and_end_on(P(DIVIDER_X, BOX_CY + h / 2), P(DIVIDER_X, DIVIDER_BOTTOM))

        self.add(box)
        self.play(
            resized(left, alp_avatar, LEFT_3[0], LEFT_3[1] / LEFT_2[1]),
            resized(right, openai_avatar, *RIGHT_3),
            UpdateFromAlphaFunc(Group(box, div_top, div_bottom), open_box),
            run_time=self.BOX_OPEN,
        )
        for entry, hold in zip(entries, self.ENTRY_HOLD):
            badge, num, text = entry
            self.play(
                FadeIn(badge, scale=0.8), FadeIn(num, scale=0.8),
                LaggedStart(*[FadeIn(line, shift=8 * PX * UP) for line in text], lag_ratio=0.25),
                run_time=self.ENTRY_IN,
            )
            self.wait(hold)

        # ---------------------------------------------------------------- P8: quote 2
        card2 = QuoteCard(**QUOTE_02).lit("unstrategic, and unnecessary").lit("it’s a shame!")
        others = Group(title, buck_avatar, buck_name, buck_role, euler, euler_label, right, box, div_top,
                       div_bottom, entries)
        self.wait()
        self.play(
            FadeOut(others, rate_func=squish_rate_func(smooth, 0, 0.5)),
            alp_avatar.animate.set_height(card2.avatar.get_height()).move_to(card2.avatar),
            Transform(alp_name, card2.name.copy()),
            Transform(alp_role, card2.role.copy()),
            run_time=self.TO_QUOTE_2,
        )
        self.remove(alp_avatar, alp_name, alp_role)
        self.add(card2.avatar, card2.name, card2.role)
        self.play(card2.intro(run_time=self.QUOTE_2_IN, who=False))
        self.add(card2)
        self.wait(self.END_HOLD)
