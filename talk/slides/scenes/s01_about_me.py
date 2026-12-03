from manim import *
from manim_slides import Slide
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

ICON = 1.05        # side of the icon tile
X_ICON = -6.13     # centre of the icon column (0.45 from the frame edge)
GAP = 0.38         # icon tile -> text column
CITE = 0.28        # citation scale (shrunk to fit if a one-line citation is too long)
RIGHT_EDGE = 6.75  # citations end before this x


def tile(color):
    return RoundedRectangle(width=ICON, height=ICON, corner_radius=0.18, stroke_color=color,
                            stroke_width=1.8, stroke_opacity=0.55, fill_color=color, fill_opacity=0.08)


STROKE = 2.2      # one stroke width for every icon line
FINE = 1.3        # inner detail lines


def icon_predict(color):
    """Measured points (filled) on a fitted curve; predicted points (hollow) further out,
    inside an uncertainty band that widens away from the data."""
    f = lambda x: 0.12 + 0.62 * (1 - np.exp(-2.4 * x))
    xs = np.linspace(0.06, 0.94, 40)
    w = lambda x: 0.035 + 0.13 * max(x - 0.42, 0) ** 1.2
    band = Polygon(*[[x, f(x) + w(x), 0] for x in xs], *[[x, f(x) - w(x), 0] for x in xs[::-1]],
                   stroke_width=0, fill_color=color, fill_opacity=0.22)
    fit = VMobject(stroke_color=color, stroke_width=STROKE).set_points_smoothly([[x, f(x), 0] for x in xs])
    jit = [0.03, -0.035, 0.025]
    dots = VGroup(*[Dot([x, f(x) + j, 0], radius=0.05, color=color) for x, j in zip((0.14, 0.26, 0.38), jit)])
    preds = VGroup(*[Circle(radius=0.048, stroke_color=color, stroke_width=STROKE, fill_color=BG, fill_opacity=1)
                     .move_to([x, f(x), 0]) for x in (0.62, 0.84)])
    axes = VMobject(stroke_color=DIM_GRAY, stroke_width=FINE).set_points_as_corners(
        [[0, 0.86, 0], [0, 0, 0], [1.0, 0, 0]])
    return VGroup(axes, band, fit, dots, preds)


def icon_globe(color):
    """A line globe (meridians + parallels) with a map pin cut out of it."""
    r = 0.4
    g = VGroup(Circle(radius=r, stroke_color=color, stroke_width=STROKE))
    for k in (0.42, 0.85):
        g.add(Ellipse(width=2 * r * k, height=2 * r, stroke_color=color, stroke_width=FINE, stroke_opacity=0.8))
    for y in (-0.2, 0.0, 0.2):
        w = 2 * np.sqrt(r ** 2 - y ** 2)
        g.add(Line([-w / 2, y, 0], [w / 2, y, 0], stroke_color=color, stroke_width=FINE, stroke_opacity=0.8))
    # pin: an off-white teardrop on a black halo, so it reads on top of the globe lines
    def drop(r, d, color):
        x, y = r * np.sqrt(1 - (r / d) ** 2), -r * r / d
        return VGroup(Polygon([-x, y, 0], [x, y, 0], [0, -d, 0], stroke_width=0, fill_color=color, fill_opacity=1),
                      Circle(radius=r, stroke_width=0, fill_color=color, fill_opacity=1))
    halo = drop(0.19, 0.39, BG).shift(DOWN * 0.005)
    hole = Circle(radius=0.055, stroke_width=0, fill_color=BG, fill_opacity=1)
    pin = VGroup(halo, drop(0.14, 0.33, WHITE_TEXT), hole).shift([0.2, 0.2, 0])
    return VGroup(g, pin)


def cite(authors, title, venue):
    """One line: authors in grey, the title in soft white, the venue at the end
    (Text, not MarkupText: MarkupText wraps long lines)."""
    return Text(f"{authors}  {title}  ·  {venue}", color=GRAY_TEXT, t2c={title: "#DADADA"}).scale(CITE)


def row(tag, color, topic, refs, icon):
    t = tile(color).move_to([X_ICON, 0, 0])
    icon.scale_to_fit_width(ICON * 0.62).move_to(t)
    head = Text(tag, color=color, weight=SEMIBOLD).scale(0.38)
    q = Text(topic, color=WHITE_TEXT, weight=MEDIUM).scale(0.58)
    cs = VGroup(*refs).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
    txt = VGroup(head, q, cs).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    txt[2].shift(DOWN * 0.08)
    txt.next_to(t, RIGHT, buff=GAP).align_to(t, UP).shift(DOWN * 0.04)
    return VGroup(VGroup(t, icon), txt)


class S01AboutMe(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = slide_title("Motivation")

        meth_refs = [cite(*r) for r in REFS["methodological"]]
        appl_refs = [cite(*r) for r in REFS["applied"]]
        # every citation on one line: shrink them all by the same factor if the longest does not fit
        x_text = X_ICON + ICON / 2 + GAP
        widest = max(c.width for c in meth_refs + appl_refs)
        if x_text + widest > RIGHT_EDGE:
            for c in meth_refs + appl_refs:
                c.scale((RIGHT_EDGE - x_text) / widest)
        # + the ongoing collaboration: the text runs straight into the UNICEF logo
        note = Text(REFS["applied_note"], color=REAL).scale(CITE + 0.02)
        unicef = logo_png("logo_unicef.png", 0.34)
        collab = Group(note, unicef).arrange(RIGHT, buff=0.2)
        unicef.align_to(note, DOWN).shift(DOWN * 0.03)

        meth = row("METHODOLOGICAL", STRUCT, "Can predictions replace real-world measurements?", meth_refs,
                   icon_predict(STRUCT))
        appl = row("APPLIED", REAL, "Development economics & public health", appl_refs, icon_globe(REAL))
        rows = VGroup(meth, appl).arrange(DOWN, buff=1.0, aligned_edge=LEFT)
        collab.next_to(appl[1], DOWN, buff=0.17, aligned_edge=LEFT)
        everything = Group(rows, collab)
        everything.shift([X_ICON - ICON / 2 - rows.get_left()[0], -0.35 - everything.get_y(), 0])

        self.play(Write(title), run_time=0.7)
        for k, r in enumerate(rows):
            extra = [FadeIn(collab, shift=RIGHT * 0.15)] if k == 1 else []
            self.play(FadeIn(r[0], scale=0.9), FadeIn(r[1], shift=RIGHT * 0.15), *extra, run_time=0.7)
            self.wait(0.6)
            self.next_slide()
