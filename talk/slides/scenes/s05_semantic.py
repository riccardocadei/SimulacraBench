from manim import *
from manim_slides import Slide
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

# ── Axes: log10(n) on x, skill on y ─────────────────────────────────────────
LX_MIN, LX_MAX = 2.0, np.log10(20_000)
Y_MAX = 0.09


def pchip(x, y, xs):
    """Monotone cubic (Fritsch–Carlson) interpolation: smooth, no overshoot."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    for k in range(1, len(y) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0], m[-1] = d[0], d[-1]
    out = np.empty_like(xs)
    for i, t in enumerate(xs):
        k = min(max(np.searchsorted(x, t) - 1, 0), len(x) - 2)
        s = (t - x[k]) / h[k]
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        out[i] = h00 * y[k] + h10 * h[k] * m[k] + h01 * y[k + 1] + h11 * h[k] * m[k + 1]
    return out


class S05Semantic(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = MarkupText(f'<span foreground="{SEMANTIC}">Semantic priors</span> add nothing', color=WHITE_TEXT) \
            .scale(TITLE_SCALE).to_edge(UP, buff=0.4)

        ax = Axes(x_range=[LX_MIN, LX_MAX, 1], y_range=[0, Y_MAX, 0.04],
                  x_length=10.0, y_length=4.9, tips=False,
                  axis_config=dict(color=DIM_GRAY, stroke_width=1.5, include_ticks=False))
        ax.move_to(DOWN * 0.35 + RIGHT * 0.3)

        ticks = VGroup()
        for lx, txt in ((2, "100"), (3, "1k"), (4, "10k")):
            p = ax.c2p(lx, 0)
            ticks.add(Line(p, p + DOWN * 0.08, color=DIM_GRAY, stroke_width=1.5))
            ticks.add(label(txt).next_to(p + DOWN * 0.08, DOWN, buff=0.1))
        for yv in (0.04, 0.08):
            p = ax.c2p(LX_MIN, yv)
            ticks.add(Line(p, p + LEFT * 0.08, color=DIM_GRAY, stroke_width=1.5))
            ticks.add(label(f"{yv:.2f}").next_to(p + LEFT * 0.08, LEFT, buff=0.1))
        xname = label("people with answers").next_to(ax.x_axis, DOWN, buff=0.55)
        yname = label("skill  (0 = crowd marginal)").next_to(ax.c2p(LX_MIN, Y_MAX), UP, buff=0.15)
        yname.align_to(ticks[-1], LEFT)
        # where this was measured: UNICEF's public twin (the dashed UNICEF line only marks its size)
        where = MarkupText(f'on <span foreground="{REAL}">Wellcome Global Monitor</span>, UNICEF\'s public twin',
                           color=GRAY_TEXT).scale(LABEL_SCALE)
        where.move_to(ax.c2p(3.15, 0), aligned_edge=DOWN).match_y(yname)
        ticks.add(label("0").next_to(ax.c2p(LX_MIN, 0) + LEFT * 0.08, LEFT, buff=0.1))

        lx = np.log10(WGM_CURVE["n"])
        base = np.array(WGM_CURVE["base"])
        orac = base + np.array(WGM_CURVE["oracle"])
        clau = base + np.array(WGM_CURVE["claude"])
        xs = np.linspace(lx[0], lx[-1], 160)
        yb, yo, yc = pchip(lx, base, xs), pchip(lx, orac, xs), pchip(lx, clau, xs)

        def curve(ys, color, width=4.0):
            return VMobject(stroke_color=color, stroke_width=width) \
                .set_points_smoothly([ax.c2p(a, b) for a, b in zip(xs[::4], ys[::4])] + [ax.c2p(xs[-1], ys[-1])])

        c_base = curve(yb, STRUCT)
        c_cl = DashedVMobject(curve(yc, SEMANTIC, width=3.0), num_dashes=70)
        c_orac = curve(yo, SEMANTIC)
        dots_b = VGroup(*[Dot(ax.c2p(a, b), radius=0.045, color=STRUCT) for a, b in zip(lx, base)])
        dots_o = VGroup(*[Dot(ax.c2p(a, b), radius=0.045, color=SEMANTIC) for a, b in zip(lx, orac)])
        gap = Polygon(*([ax.c2p(a, b) for a, b in zip(xs, yo)] + [ax.c2p(a, b) for a, b in zip(xs[::-1], yb[::-1])]),
                      stroke_width=0, fill_color=SEMANTIC, fill_opacity=0.2)

        def gain_tag(top, text, scale=LABEL_SCALE):
            """A vertical bracket at the smallest size, from the vanilla curve up to `top`, labelled."""
            ln = Line(ax.c2p(lx[0], base[0]), ax.c2p(lx[0], top), color=SEMANTIC, stroke_width=2)
            t = Text(text, color=SEMANTIC).scale(scale).next_to(ln, LEFT, buff=0.15)
            return VGroup(ln, t)

        lab_b = Text("TabPFN (vanilla)", color=STRUCT).scale(SMALL_SCALE) \
            .next_to(ax.c2p(3.3, pchip(lx, base, np.array([3.3]))[0]), DOWN + RIGHT, buff=0.15)
        lab_c = VGroup(Text("+ semantic prior (Claude Opus 5.5)", color=SEMANTIC).scale(SMALL_SCALE),
                       label(f"a table per country, worth {SEMANTIC_WORTH}", scale=0.27)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(ax.c2p(2.3, 0.011), aligned_edge=LEFT)
        lab_o = VGroup(Text("+ semantic prior (oracle)", color=SEMANTIC).scale(SMALL_SCALE),
                       label("true answer shares of each country × gender × age group,", scale=0.27),
                       label("measured on the whole survey, test people included", scale=0.27)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to(ax.c2p(2.15, 0.0835), aligned_edge=UL)
        tag_c = gain_tag(clau[0], f"+{WGM_CURVE['claude'][0]:.3f}")
        tag_o = gain_tag(orac[0], f"+{WGM_CURVE['oracle'][0]:.3f}")
        tag_o[1].next_to(ax.c2p(lx[0], (clau[0] + orac[0]) / 2), LEFT, buff=0.15)

        # ── Click 1: axes + vanilla TabPFN ───────────────────────────────────
        self.play(Write(title), run_time=0.7)
        self.play(Create(ax), FadeIn(ticks), FadeIn(xname), FadeIn(yname), FadeIn(where), run_time=0.7)
        self.play(Create(c_base), LaggedStart(*[FadeIn(d, scale=0.5) for d in dots_b], lag_ratio=0.12),
                  run_time=1.4)
        self.play(FadeIn(lab_b, shift=UP * 0.1), run_time=0.4)
        self.wait(0.6)
        self.next_slide()

        # ── Click 2: a real semantic prior (Claude) hugs the vanilla curve ───
        self.play(Create(c_cl), run_time=1.2)
        self.play(FadeIn(lab_c, shift=UP * 0.1), FadeIn(tag_c), run_time=0.5)
        self.wait(0.6)
        self.next_slide()

        # ── Click 3: the best any group-level prior could do (oracle) ────────
        self.play(Create(c_orac), LaggedStart(*[FadeIn(d, scale=0.5) for d in dots_o], lag_ratio=0.12),
                  run_time=1.4)
        self.play(FadeIn(gap), FadeIn(lab_o, shift=UP * 0.1), FadeIn(tag_o), run_time=0.7)
        self.wait(0.6)
        self.next_slide()

        # ── Click 4: at the competition's size, even the oracle adds nothing ─
        lxu = np.log10(UNICEF_N)
        mk = DashedLine(ax.c2p(lxu, 0), ax.c2p(lxu, Y_MAX * 0.97), color=GRAY_TEXT,
                        stroke_width=2, dash_length=0.08)
        mk_lbl = VGroup(Text("UNICEF size", color=WHITE_TEXT).scale(SMALL_SCALE),
                        label("16k people")).arrange(DOWN, buff=0.08).next_to(mk, UP, buff=0.12)
        end = ax.c2p(lx[-1], orac[-1])
        lead = DashedLine(end + RIGHT * 0.1, ax.c2p(lxu, orac[-1]), color=SEMANTIC,
                          stroke_width=2, dash_length=0.06)
        g1 = Text(f"+{ORACLE_AT_FULL:.4f}", color=SEMANTIC, weight=BOLD).scale(BODY_SCALE) \
            .next_to(ax.c2p(lxu, orac[-1]), DOWN + RIGHT, buff=0.12)
        self.play(Create(mk), FadeIn(mk_lbl, shift=DOWN * 0.1), run_time=0.6)
        self.play(Create(lead), FadeIn(g1, shift=LEFT * 0.1), run_time=0.6)
        self.wait(0.6)
        self.next_slide()
