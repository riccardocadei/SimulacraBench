from manim import *
from manim_slides import Slide
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from data import *
from s00_title import trophy

# ── Layout of the bar chart (same bar style as the structural-prior slide) ──
X0 = -3.0            # skill 0 (crowd marginal)
X_MAX = 0.9          # right end of the skill axis
UNIT = 7.2 / X_MAX   # scene units per unit of skill
BAR_H = 0.62
ROW_Y = [0.85, -0.6, -2.05]
TEST_X = 5.35        # centre of the test-score column
RULES_FILL = interpolate_color(ManimColor(BASE), ManimColor(BG), 0.35)


def seg(x_from, x_to, y, color, opacity=1.0):
    w = max((x_to - x_from) * UNIT, 1e-3)
    return Rectangle(width=w, height=BAR_H, stroke_width=0, fill_color=color,
                     fill_opacity=opacity).move_to([X0 + x_from * UNIT, y, 0], aligned_edge=LEFT)


class S07Results(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = slide_title("Results")

        # legend (top): swatch + text, one entry per click
        def entry(text, color):
            sw = Square(0.22, stroke_width=0, fill_color=color, fill_opacity=1)
            return VGroup(sw, label(text, color=WHITE_TEXT)).arrange(RIGHT, buff=0.14)
        leg = VGroup(entry("crowd marginal + skip rules", RULES_FILL), entry("our model", STRUCT)) \
            .arrange(RIGHT, buff=0.7).move_to([X0 + 0.45 * UNIT, 1.85, 0])

        # the score (organizers' definition): share of the crowd's log loss that the model removes
        def frac(num, den):
            n = MarkupText(num, color=WHITE_TEXT).scale(0.34)
            d = MarkupText(den, color=WHITE_TEXT).scale(0.34)
            bar = Line(LEFT, RIGHT, color=GRAY_TEXT, stroke_width=1.5).set_width(max(n.width, d.width) + 0.15)
            return VGroup(n, bar, d).arrange(DOWN, buff=0.1)
        lhs = Text("skill  =  1  −", color=WHITE_TEXT).scale(0.36)
        fr = frac(f'log loss of <span foreground="{STRUCT}">our model</span>',
                  f'log loss of the <span foreground="{GRAY_TEXT}">crowd marginal</span>')
        formula = VGroup(lhs, fr).arrange(RIGHT, buff=0.2).move_to([0, 2.62, 0])
        lhs.match_y(fr[1])

        # survey labels (left)
        row_lbls = VGroup()
        for r, y in zip(RESULTS, ROW_Y):
            l = Text(r["name"], color=WHITE_TEXT).scale(0.42)
            l.move_to([X0 - 0.3, y, 0], aligned_edge=RIGHT)
            row_lbls.add(l)

        # axis
        ax_y = ROW_Y[-1] - BAR_H / 2 - 0.3
        zero = Line([X0, ROW_Y[0] + BAR_H / 2 + 0.2, 0], [X0, ax_y, 0], color=DIM_GRAY, stroke_width=1.5)
        base_ln = Line([X0, ax_y, 0], [X0 + (X_MAX + 0.05) * UNIT, ax_y, 0], color=DIM_GRAY, stroke_width=1.5)
        ticks = VGroup()
        for v in (0.0, 0.3, 0.6, 0.9):
            x = X0 + v * UNIT
            ticks.add(Line([x, ax_y, 0], [x, ax_y - 0.08, 0], color=DIM_GRAY, stroke_width=1.5))
            ticks.add(label("0" if v == 0 else f"{v:.1f}").next_to([x, ax_y - 0.08, 0], DOWN, buff=0.1))
        ax_name = label("skill").next_to(base_ln, RIGHT, buff=0.15)
        crowd = label("crowd marginal", color=GRAY_TEXT).next_to(ticks[1], DOWN, buff=0.1)
        axis = VGroup(zero, base_ln, ticks, ax_name, crowd)

        # ── Click 1: axis + survey names ─────────────────────────────────────
        self.play(Write(title), run_time=0.6)
        self.play(FadeIn(formula, shift=UP * 0.1), run_time=0.6)
        self.play(FadeIn(row_lbls, shift=RIGHT * 0.1), Create(axis), run_time=0.7)
        self.wait(0.6)
        self.next_slide()

        # ── Click 2: what the skip rules on shown facts give alone ───────────
        grey = VGroup(*[seg(0, r["rules"], y, RULES_FILL) for r, y in zip(RESULTS, ROW_Y)
                        if r["rules"] is not None])
        unhcr_i = next(i for i, r in enumerate(RESULTS) if r["rules"] is None)
        gate_note = label("(gates depend on hidden answers)", scale=0.27)
        gate_note.next_to(row_lbls[unhcr_i], DOWN, buff=0.1, aligned_edge=RIGHT)
        self.play(FadeIn(leg[0], shift=LEFT * 0.1), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in grey], lag_ratio=0.15),
                  FadeIn(gate_note, shift=UP * 0.05), run_time=0.8)
        self.wait(0.6)
        self.next_slide()

        # ── Click 3: our model on top, the test scores, the trophy ───────────
        blue = VGroup(*[seg(r["rules"] or 0.0, r["dev"], y, STRUCT) for r, y in zip(RESULTS, ROW_Y)])
        head = label("test").move_to([TEST_X, ROW_Y[0] + BAR_H / 2 + 0.3, 0])
        scores = VGroup(*[Text(f"{r['test']:.2f}", color=WHITE_TEXT, weight=BOLD).scale(0.48)
                          .move_to([TEST_X, y, 0]) for r, y in zip(RESULTS, ROW_Y)])
        win_i = next(i for i, r in enumerate(RESULTS) if r["won"])
        cup = trophy(h=0.42).next_to(scores[win_i], RIGHT, buff=0.22)
        # subtle highlight of the winning row, from its name to the trophy
        hl = RoundedRectangle(width=cup.get_right()[0] - row_lbls[win_i].get_left()[0] + 0.5,
                              height=BAR_H + 0.36, corner_radius=0.12, stroke_color=YELLOW_LIGHT,
                              stroke_width=1.2, stroke_opacity=0.45, fill_color=YELLOW_LIGHT,
                              fill_opacity=0.06)
        hl.move_to([(row_lbls[win_i].get_left()[0] + cup.get_right()[0]) / 2, ROW_Y[win_i], 0])

        self.play(FadeIn(leg[1], shift=LEFT * 0.1), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in blue], lag_ratio=0.15), run_time=0.9)
        self.play(FadeIn(head),
                  LaggedStart(*[FadeIn(s, shift=LEFT * 0.15) for s in scores], lag_ratio=0.15),
                  run_time=0.7)
        self.play(FadeIn(hl), GrowFromCenter(cup), run_time=0.6)
        self.bring_to_back(hl)
        self.wait(0.6)
        self.next_slide()
