from manim import *
from manim_slides import Slide
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

CARD_W, CARD_H = 3.9, 1.12
X_L, X_R = -3.75, 3.75
YS = [1.72, 0.42, -0.88]
Y_DIV = -1.95                 # divider between model selection and the validity test
Y_SIM = -2.95                 # simulator row


def checkmark(color=GOOD, s=0.13, stroke=5):
    return VMobject(stroke_color=color, stroke_width=stroke).set_points_as_corners(
        [[-s, 0, 0], [-s * 0.3, -s * 0.7, 0], [s, s * 0.85, 0]])


def cross(color=BAD, s=0.11, stroke=5):
    return VGroup(Line([-s, -s, 0], [s, s, 0], color=color, stroke_width=stroke),
                  Line([-s, s, 0], [s, -s, 0], color=color, stroke_width=stroke))


def stopwatch(color=WHITE_TEXT, r=0.13):
    face = Circle(radius=r, color=color, stroke_width=2.5)
    hand = Line(ORIGIN, [r * 0.45, r * 0.55, 0], color=color, stroke_width=2.5)
    stem = Line([0, r, 0], [0, r + 0.05, 0], color=color, stroke_width=2.5)
    button = RoundedRectangle(width=0.1, height=0.045, corner_radius=0.015, stroke_width=0,
                              fill_color=color, fill_opacity=1).move_to([0, r + 0.07, 0])
    return VGroup(face, hand, stem, button)


def k_people(n):
    return f"{n / 1000:.0f}k people"


def info_card(name, sub, n, J, box, bold=True):
    """Card with three centred lines: name, topic, size (same layout both columns)."""
    t_name = Text(name, color=WHITE_TEXT, weight=BOLD if bold else NORMAL).scale(0.38)
    if t_name.width > CARD_W - 0.5:
        t_name.scale_to_fit_width(CARD_W - 0.5)
    t_sub = label(sub, scale=0.28)
    t_size = label(f"{k_people(n)}  ·  {J} questions", color=GRAY_TEXT, scale=0.26)
    txt = VGroup(t_name, t_sub, t_size).arrange(DOWN, buff=0.09).move_to(box)
    return VGroup(box, txt)


def survey_card(s, highlight=False):
    box = card(CARD_W, CARD_H, color=WHITE_TEXT if highlight else DIM_GRAY,
               fill="#2E2E2E" if highlight else FAINT, stroke=2.2 if highlight else 1.5)
    return info_card(s["name"], s["topic"], s["n"], s["J"], box)


def twin_card(s):
    box = card(CARD_W, CARD_H, color=REAL, fill=REAL, opacity=0.12, stroke=2.0)
    return info_card(s["twin"], s["twin_topic"], s["twin_n"], s["twin_J"], box)


class S03Validation(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = slide_title("Validate on real twins")

        surveys = VGroup(*[survey_card(s, s["name"] == "UNICEF").move_to([X_L, y, 0])
                           for s, y in zip(SURVEYS, YS)])
        twins = VGroup(*[twin_card(s).move_to([X_R, y, 0]) for s, y in zip(SURVEYS, YS)])
        h_left = label("competition · hidden answers").next_to(surveys, UP, buff=0.25)
        h_right = label("public twin · real answers", color=REAL).next_to(twins, UP, buff=0.25)

        links = VGroup()
        for a, b in zip(surveys, twins):
            p, q = a.get_right() + RIGHT * 0.12, b.get_left() + LEFT * 0.12
            links.add(VGroup(Line(p, q, color=REAL, stroke_width=2),
                             Dot(p, radius=0.05, color=REAL), Dot(q, radius=0.05, color=REAL)))

        # ── Click 1: the three competition surveys ─────────────────────────
        self.play(Write(title), run_time=0.6)
        self.play(FadeIn(h_left),
                  LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in surveys], lag_ratio=0.2),
                  run_time=0.9)
        self.wait(0.6)
        self.next_slide()

        # ── Click 2: their public twins ────────────────────────────────────
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.4) for c in twins], lag_ratio=0.2),
                  FadeIn(h_right), run_time=0.9)
        self.play(LaggedStart(*[Create(l) for l in links], lag_ratio=0.2), run_time=0.7)
        self.wait(0.6)
        self.next_slide()

        # ── Click 3: the organizers' simulator is a validity test only ─────
        x_a, x_b = X_L - CARD_W / 2, X_R + CARD_W / 2
        div_lab = label("validity test only", scale=0.28).move_to([0, Y_DIV, 0])
        gap = div_lab.width / 2 + 0.25
        divider = VGroup(Line([x_a, Y_DIV, 0], [-gap, Y_DIV, 0], color=DIM_GRAY, stroke_width=1.2),
                         Line([gap, Y_DIV, 0], [x_b, Y_DIV, 0], color=DIM_GRAY, stroke_width=1.2))

        sim_box = card(CARD_W, 1.0, color=BASE, fill=FAINT, stroke=1.5)
        sim_txt = VGroup(Text("organizers' simulator", color=WHITE_TEXT).scale(0.36),
                         label("invented answers", scale=0.28)).arrange(DOWN, buff=0.1)
        sim = VGroup(sim_box, sim_txt.move_to(sim_box)).move_to([X_L, Y_SIM, 0])

        def check_row(icon, text, mark, dim=False):
            t = label(text, color=GRAY_TEXT if dim else WHITE_TEXT, scale=0.32)
            return [icon, t, mark]

        rows_spec = [
            check_row(stopwatch(), f"runs in {TIME_BUDGET_S} s", checkmark()),
            check_row(mini_bars([0.5, 0.3, 0.2], width=0.3, height=0.24, color=WHITE_TEXT),
                      "valid output format", checkmark()),
            check_row(VMobject(), "model selection", cross(), dim=True),
        ]
        row_ys = [Y_SIM + 0.42, Y_SIM, Y_SIM - 0.42]
        x_icon, x_text = X_R - 1.25, X_R - 0.95
        checks = VGroup()
        for (icon, t, mark), y in zip(rows_spec, row_ys):
            icon.move_to([x_icon, y, 0])
            t.move_to([x_text, y, 0], aligned_edge=LEFT)
            checks.add(VGroup(icon, t, mark))
        x_mark = x_text + max(r[1].width for r in checks) + 0.35
        for r, y in zip(checks, row_ys):
            r[2].move_to([x_mark, y, 0])
        strike_line = strike(checks[2][1], color=BAD, stroke=2.5)

        sim_arrow = arrow(sim_box.get_right() + RIGHT * 0.12, [x_icon - 0.35, Y_SIM, 0],
                          color=BASE, stroke=2)

        self.play(Create(divider), FadeIn(div_lab), run_time=0.5)
        self.play(FadeIn(sim, shift=UP * 0.15), run_time=0.5)
        self.play(GrowArrow(sim_arrow),
                  LaggedStart(*[FadeIn(VGroup(r[0], r[1]), shift=RIGHT * 0.08) for r in checks[:2]],
                              lag_ratio=0.25), run_time=0.7)
        self.play(Create(checks[0][2]), Create(checks[1][2]), run_time=0.4)
        self.play(FadeIn(checks[2][1], shift=RIGHT * 0.08), run_time=0.4)
        self.play(Create(strike_line), Create(checks[2][2]), run_time=0.4)
        self.wait(0.6)
        self.next_slide()
