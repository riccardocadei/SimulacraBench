from manim import *
from manim_slides import Slide
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

# ── Layout of the bar chart ─────────────────────────────────────────────────
X0 = -2.2            # skill 0 (crowd marginal)
UNIT = 46.0          # scene units per unit of skill (0.13 -> 6.0)
BAR_H = 0.62
ROW_Y = [1.3, -0.1, -1.5]
DIM_STRUCT = interpolate_color(ManimColor(STRUCT), ManimColor(BG), 0.45)


def tiny_table(rng, rows, cols, cell=0.11):
    """A small synthetic table: grey cells, a few tinted ones."""
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            u = rng.random()
            col, op = (STRUCT, 0.75) if u < 0.18 else (GRAY_TEXT, 0.18 + 0.35 * rng.random())
            g.add(Square(cell, stroke_width=0, fill_color=col, fill_opacity=op)
                  .move_to([c * cell * 1.15, -r * cell * 1.15, 0]))
    return g


def seg(x_from, x_to, y, color, opacity=1.0):
    w = max((x_to - x_from) * UNIT, 1e-3)
    return Rectangle(width=w, height=BAR_H, stroke_width=0, fill_color=color,
                     fill_opacity=opacity).move_to([X0 + x_from * UNIT, y, 0], aligned_edge=LEFT)


def val(x, color=WHITE_TEXT):
    return Text(f"{x + 1e-9:.3f}", color=color).scale(LABEL_SCALE)  # round half up


class S04Structural(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = MarkupText(f'<span foreground="{STRUCT}">Structural</span> prior', color=WHITE_TEXT) \
            .scale(TITLE_SCALE).to_edge(UP, buff=0.4)

        # ── Click 1: synthetic tables flow into TabPFN ───────────────────────
        block = tinted_box("TabPFN", 2.8, 1.3, STRUCT, scale=0.62).move_to(RIGHT * 3.0 + DOWN * 0.2)
        rng = np.random.default_rng(3)
        tables = VGroup()
        for i in range(4):          # a loose 4 x 5 cloud of small tables
            for j in range(5):
                t = tiny_table(rng, int(rng.integers(3, 6)), int(rng.integers(3, 6)))
                t.move_to([-5.9 + 1.05 * j + 0.25 * rng.random(), 1.3 - 1.0 * i + 0.25 * rng.random(), 0])
                tables.add(t)
        dots = Text("...", color=DIM_GRAY).scale(0.6).next_to(tables, RIGHT, buff=0.25)
        dots.set_y(block.get_y())
        fy = block.get_y()     # the flow arrow is exactly horizontal, at the block's height
        flow = arrow([tables.get_right()[0] + 0.8, fy, 0], [block.get_left()[0], fy, 0],
                     color=DIM_GRAY, stroke=3)
        cap = label("pretrained on millions of synthetic tables").next_to(block, DOWN, buff=0.3)

        self.play(Write(title), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(t, scale=0.6) for t in tables], lag_ratio=0.04),
                  FadeIn(dots), run_time=1.0)
        self.play(GrowArrow(flow), FadeIn(block, shift=LEFT * 0.2), run_time=0.6)
        fly = tables.copy()
        self.play(LaggedStart(*[t.animate.move_to(block.get_center()).scale(0.15).set_opacity(0)
                                for t in fly], lag_ratio=0.05), run_time=1.6)
        self.remove(fly)
        self.play(FadeIn(cap, shift=UP * 0.1), Indicate(block[0], color=STRUCT, scale_factor=1.06),
                  run_time=0.7)
        self.wait(0.6)
        self.next_slide()

        # ── Click 2: bars, TabPFN as published ────────────────────────────────
        names = list(PROXY_SKILL.keys())
        vals = list(PROXY_SKILL.values())

        # legend (top): swatch + text, one entry per click
        def entry(text, color, opacity=1.0):
            sw = Square(0.22, stroke_width=0, fill_color=color, fill_opacity=opacity)
            return VGroup(sw, label(text, color=WHITE_TEXT)).arrange(RIGHT, buff=0.14)
        leg = VGroup(entry("TabPFN-3.5 (84M params)", DIM_STRUCT),
                     entry("+ fine-tuning", STRUCT),
                     entry("+ the rest", GOOD)).arrange(RIGHT, buff=0.6)
        leg.move_to([X0 + 0.06 * UNIT, 2.5, 0])
        # honest first bar: published weights, but already our table encoding + post-processing
        foot = label("(with our pre/post-processing)", color=GRAY_TEXT, scale=0.26)
        foot.next_to(leg[0][1], DOWN, buff=0.1, aligned_edge=LEFT)

        # survey labels (left)
        row_lbls = VGroup()
        for name, y in zip(names, ROW_Y):
            twin, comp = name.split("\n")
            # run on the public twin (real answers), not on the competition survey itself
            l = VGroup(Text(twin, color=REAL).scale(0.36), label(f"twin of {comp.strip('()')}", color=GRAY_TEXT))
            l.arrange(DOWN, aligned_edge=RIGHT, buff=0.08).move_to([X0 - 0.3, y, 0], aligned_edge=RIGHT)
            row_lbls.add(l)

        # axis
        ax_y = ROW_Y[-1] - BAR_H / 2 - 0.25
        zero = Line([X0, ROW_Y[0] + BAR_H / 2 + 0.15, 0], [X0, ax_y, 0], color=DIM_GRAY, stroke_width=1.5)
        base_ln = Line([X0, ax_y, 0], [X0 + 0.135 * UNIT, ax_y, 0], color=DIM_GRAY, stroke_width=1.5)
        ticks = VGroup()
        for v in (0.0, 0.05, 0.10):
            x = X0 + v * UNIT
            ticks.add(Line([x, ax_y, 0], [x, ax_y - 0.08, 0], color=DIM_GRAY, stroke_width=1.5))
            ticks.add(label("0" if v == 0 else f"{v:.2f}").next_to([x, ax_y - 0.08, 0], DOWN, buff=0.1))
        ax_name = label("skill").next_to(base_ln, RIGHT, buff=0.15)
        crowd = label("crowd marginal", color=BASE).scale(0.9).next_to(ticks[1], DOWN, buff=0.08)
        axis = VGroup(zero, base_ln, ticks, ax_name, crowd)

        b1 = VGroup(*[seg(0, v[0], y, DIM_STRUCT) for v, y in zip(vals, ROW_Y)])
        lbl1 = VGroup(*[val(v[0]).next_to(b, RIGHT, buff=0.15) for v, b in zip(vals, b1)])

        self.play(FadeOut(VGroup(cap, tables, dots, flow)), ReplacementTransform(block, leg[0][0]), FadeIn(leg[0][1]), FadeIn(foot),
                  run_time=0.8)
        self.play(FadeIn(row_lbls, shift=RIGHT * 0.1), Create(axis), run_time=0.6)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in b1], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(l, shift=RIGHT * 0.2) for l in lbl1], lag_ratio=0.15),
                  run_time=1.0)
        self.wait(0.6)
        self.next_slide()

        # ── Click 3: + fine-tuning (a sliver) ─────────────────────────────────
        b2 = VGroup(*[seg(v[0], v[1], y, STRUCT) for v, y in zip(vals, ROW_Y)])
        lbl2 = VGroup(*[val(v[1]).next_to(b, RIGHT, buff=0.15) for v, b in zip(vals, b2)])
        gain2 = VGroup(*[Text(f"+{v[1] - v[0]:.4f}", color=STRUCT).scale(LABEL_SCALE)
                         .next_to(l, RIGHT, buff=0.18) for v, l in zip(vals, lbl2)])
        self.play(FadeIn(leg[1], shift=LEFT * 0.1), run_time=0.4)
        self.play(*[GrowFromEdge(b, LEFT) for b in b2],
                  *[Transform(a, b) for a, b in zip(lbl1, lbl2)],
                  LaggedStart(*[FadeIn(g, shift=RIGHT * 0.1) for g in gain2], lag_ratio=0.15),
                  run_time=0.8)
        self.wait(0.6)
        self.next_slide()

        # ── Click 4: + the rest (a thinner sliver), then 96–99% ──────────────
        b3 = VGroup(*[seg(v[1], v[2], y, GOOD) for v, y in zip(vals, ROW_Y)])
        lbl3 = VGroup(*[val(v[2]).next_to(b, RIGHT, buff=0.15) for v, b in zip(vals, b3)])
        gain3 = VGroup()
        for v, l3 in zip(vals, lbl3):
            g2 = Text(f"+{v[1] - v[0]:.4f}", color=STRUCT).scale(LABEL_SCALE) \
                .next_to(l3, RIGHT, buff=0.18)
            g3 = Text(f"+{v[2] - v[1]:.4f}", color=GOOD).scale(LABEL_SCALE) \
                .next_to(g2, RIGHT, buff=0.15)
            gain3.add(VGroup(g2, g3))
        self.play(FadeIn(leg[2], shift=LEFT * 0.1), run_time=0.4)
        self.play(*[GrowFromEdge(b, LEFT) for b in b3],
                  *[Transform(a, b) for a, b in zip(lbl1, lbl3)],
                  *[Transform(a, b[0]) for a, b in zip(gain2, gain3)],
                  LaggedStart(*[FadeIn(g[1], shift=RIGHT * 0.1) for g in gain3], lag_ratio=0.15),
                  run_time=0.8)
        self.wait(0.3)

        big = Text(SHARE_OFF_THE_SHELF, color=STRUCT, weight=BOLD).scale(1.1)
        sub = label("of the final skill, off the shelf", color=GRAY_TEXT).scale(1.1)
        punch = VGroup(big, sub).arrange(RIGHT, buff=0.35, aligned_edge=DOWN)
        punch.move_to([0, -3.15, 0])
        # the off-the-shelf bars light up as the share appears
        self.play(FadeIn(punch, shift=UP * 0.15),
                  *[b.animate.set_fill(STRUCT, opacity=0.85) for b in b1],
                  run_time=0.8)
        self.play(*[b.animate.set_fill(DIM_STRUCT, opacity=1.0) for b in b1], run_time=0.5)
        self.wait(0.5)
        self.next_slide()
