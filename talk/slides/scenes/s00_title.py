from manim import *
from manim_slides import Slide
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *


def trophy(color=YELLOW_LIGHT, h=1.0):
    """A simple geometric trophy: cup, two handles, stem, base."""
    cup = Polygon([-0.5, 0.5, 0], [0.5, 0.5, 0], [0.32, -0.1, 0], [-0.32, -0.1, 0],
                  stroke_width=0, fill_color=color, fill_opacity=1)
    rim = Line([-0.5, 0.5, 0], [0.5, 0.5, 0], color=color, stroke_width=3)
    hl = Arc(radius=0.17, start_angle=PI / 2, angle=PI, color=color, stroke_width=5).move_to([-0.52, 0.27, 0])
    hr = Arc(radius=0.17, start_angle=-PI / 2, angle=PI, color=color, stroke_width=5).move_to([0.52, 0.27, 0])
    stem = Rectangle(width=0.1, height=0.3, stroke_width=0, fill_color=color, fill_opacity=1).move_to([0, -0.25, 0])
    base = RoundedRectangle(width=0.55, height=0.12, corner_radius=0.03, stroke_width=0,
                            fill_color=color, fill_opacity=1).move_to([0, -0.44, 0])
    return VGroup(cup, rim, hl, hr, stem, base).scale_to_fit_height(h)


class S00Title(Slide):
    def construct(self):
        self.camera.background_color = BG

        line1 = Text("Structural Priors", color=STRUCT, weight=SEMIBOLD).scale(1.0)
        line2 = Text("Are All You Need", color=WHITE_TEXT, weight=SEMIBOLD).scale(1.0)
        title = VGroup(line1, line2).arrange(DOWN, buff=0.28).move_to(UP * 1.05)

        rule = Line(LEFT * 0.45, RIGHT * 0.45, color=DIM_GRAY, stroke_width=2)
        rule.next_to(title, DOWN, buff=0.62)
        name = Text("Riccardo Cadei", color=WHITE_TEXT, weight=MEDIUM).scale(0.46)
        affil = Text("Institute of Science and Technology Austria", color=GRAY_TEXT,
                     weight=LIGHT).scale(0.30)
        who = VGroup(name, affil).arrange(DOWN, buff=0.16).next_to(rule, DOWN, buff=0.45)

        # the event (bottom): competition lockup · the prize
        sb = sb_lockup(h=0.42)
        cup = trophy(h=0.36)
        prize = Text("UNICEF Track Prize", color=YELLOW_LIGHT, weight=MEDIUM).scale(0.32)
        div = Line(UP * 0.2, DOWN * 0.2, color=DIM_GRAY, stroke_width=1.5)
        badge = VGroup(sb, div, VGroup(cup, prize).arrange(RIGHT, buff=0.18)) \
            .arrange(RIGHT, buff=0.45).to_edge(DOWN, buff=0.6)

        # venue (top left) and affiliation (top right)
        ista = SVGMobject(os.path.join(ASSETS, "ista.svg")).set_color(WHITE_TEXT)
        ista.scale_to_fit_height(1.05).to_corner(UR, buff=0.5)
        neurips = logo_svg("neurips.svg", 0.9).to_corner(UL, buff=0.5).match_y(ista)

        self.play(Write(line1), run_time=0.9)
        self.play(FadeIn(line2, shift=UP * 0.1), run_time=0.6)
        self.play(Create(rule), FadeIn(who, shift=UP * 0.1), FadeIn(ista), FadeIn(neurips), run_time=0.6)
        self.play(FadeIn(sb, shift=UP * 0.1), Create(div), GrowFromCenter(cup), FadeIn(prize, shift=LEFT * 0.1),
                  run_time=0.7)
        self.wait(0.6)
        self.next_slide()
