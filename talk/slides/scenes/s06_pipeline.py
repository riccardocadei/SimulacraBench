from manim import *
from manim_slides import Slide
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

# ── Layout: four stage columns between the input x and the output distribution ──
TOP, BOT = 2.75, -2.95          # stage backgrounds (y)
FLOW_Y = -0.10                  # height of the arrows between stages (= centre of the stages)
COLS = dict(inp=(-6.75, -6.25), pre=(-5.95, -3.35), mem=(-3.05, 0.1),
            pool=(0.4, 2.7), post=(3.0, 5.6), out=(5.85, 6.75))
NOTE = 0.29                     # smallest text on the slide
BOX_TXT = 0.34


def cx(col):
    a, b = COLS[col]
    return (a + b) / 2


def stage_bg(col, title):
    a, b = COLS[col]
    bg = RoundedRectangle(width=b - a, height=TOP - BOT, corner_radius=0.14, stroke_width=0,
                          fill_color=FAINT, fill_opacity=0.55).move_to([(a + b) / 2, (TOP + BOT) / 2, 0])
    t = Text(title, color=GRAY_TEXT, weight=BOLD).scale(0.30)
    t.next_to(bg.get_corner(UL), DR, buff=0.14)
    return VGroup(bg, t)


def box(lines, width, height, color, center, emph=False, sub_color=GRAY_TEXT):
    """Tinted block; first line white (bold if emph), further lines small grey."""
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.09,
                            stroke_color=color, stroke_width=3.0 if emph else 1.8,
                            fill_color=color, fill_opacity=0.30 if emph else 0.13)
    if isinstance(lines, str):
        lines = [lines]
    txt = VGroup(Text(lines[0], color=WHITE_TEXT, weight=BOLD if emph else NORMAL)
                 .scale(0.36 if emph else BOX_TXT))
    for l in lines[1:]:
        txt.add(Text(l, color=sub_color).scale(NOTE))
    txt.arrange(DOWN, buff=0.07)
    return VGroup(rect, txt.move_to(rect)).move_to(center)


def link(start, end, color=GRAY_TEXT):
    return Arrow(start, end, buff=0, color=color, stroke_width=2.0,
                 tip_length=0.13, max_tip_length_to_length_ratio=0.4)


def cell(s="", stroke=DIM_GRAY, color=WHITE_TEXT, w=0.34, h=0.30, dashed=False):
    t = Text(s, color=color).scale(NOTE) if s else VMobject()
    w = max(w, t.width + 0.12) if s else w
    r = RoundedRectangle(width=w, height=h, corner_radius=0.05, stroke_color=stroke,
                         stroke_width=1.6, fill_color=FAINT, fill_opacity=0.9)
    if dashed:
        r = DashedVMobject(r.set_fill(opacity=0), num_dashes=14)
    return VGroup(r, t.move_to(r)) if s else VGroup(r)


def cells(*ss, **kw):
    return VGroup(*[cell(s, **kw) for s in ss]).arrange(RIGHT, buff=0.04)


def mini_arrow():
    return Arrow(LEFT * 0.17, RIGHT * 0.17, buff=0, color=GRAY_TEXT, stroke_width=1.6,
                 tip_length=0.09, max_tip_length_to_length_ratio=0.5)


def checkbox(ticked):
    sq = RoundedRectangle(width=0.24, height=0.24, corner_radius=0.04, stroke_color=GRAY_TEXT,
                          stroke_width=1.6)
    if not ticked:
        return VGroup(sq)
    tick = VMobject(stroke_color=WHITE_TEXT, stroke_width=2.2).set_points_as_corners(
        [[-0.07, 0.0, 0], [-0.02, -0.06, 0], [0.08, 0.07, 0]])
    return VGroup(sq, tick.move_to(sq))


def stairs():
    bars = VGroup(*[Rectangle(width=0.12, height=h, stroke_width=0, fill_color=GRAY_TEXT,
                              fill_opacity=0.9) for h in (0.10, 0.19, 0.28)])
    return bars.arrange(RIGHT, buff=0.04, aligned_edge=DOWN)


def prep_row(left, right, text):
    pict = VGroup(left, mini_arrow(), right).arrange(RIGHT, buff=0.1)
    return VGroup(pict, label(text, scale=NOTE)).arrange(DOWN, buff=0.08)


class S06Pipeline(Slide):
    def construct(self):
        self.camera.background_color = BG

        title = slide_title("Pipeline")

        # ── input: one respondent's facts x ──
        fx = VGroup(*[Square(0.14, stroke_width=0, fill_color=GRAY_TEXT, fill_opacity=0.8)
                      for _ in range(3)]).arrange(RIGHT, buff=0.04)
        fx_x = Text("x", color=WHITE_TEXT, slant=ITALIC).scale(0.42)
        fx_l = label("facts", scale=NOTE)
        inp = VGroup(fx_x, fx, fx_l).arrange(DOWN, buff=0.12).move_to([cx("inp"), FLOW_Y, 0])
        fx_x.set_x(fx.get_x())

        self.play(Write(title), run_time=0.6)
        self.play(FadeIn(inp, shift=RIGHT * 0.1), run_time=0.5)
        self.wait(0.6)
        self.next_slide()

        # ── 0 Preprocessing ──
        pre_bg = stage_bg("pre", "0  Preprocessing")
        rows = VGroup(
            prep_row(cells("Yes", "No"), cells("0", "1", stroke=GRAY_TEXT), "answers → indices"),
            prep_row(cell(dashed=True, stroke=GRAY_TEXT), cell("2", stroke=GRAY_TEXT),
                     "not asked = extra option"),
            prep_row(stairs(), cells("1", "2", "3", stroke=GRAY_TEXT), "facts → codes, ranks"),
            prep_row(VGroup(checkbox(True), checkbox(False), checkbox(True)).arrange(RIGHT, buff=0.06),
                     cells("1", "0", "1", stroke=GRAY_TEXT), "tick-all → yes / no"),
        ).arrange(DOWN, buff=0.62)
        rows.move_to([cx("pre"), (TOP - 0.42 + BOT) / 2, 0])
        a_in = link([COLS["inp"][1], FLOW_Y, 0], [COLS["pre"][0], FLOW_Y, 0])

        self.play(GrowArrow(a_in), FadeIn(pre_bg), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(r, shift=DOWN * 0.08) for r in rows], lag_ratio=0.2),
                  run_time=1.0)
        self.wait(0.6)
        self.next_slide()

        # ── 1 Members ──
        mem_bg = stage_bg("mem", "1  Members")
        mx, mw, sw_ = cx("mem"), 2.85, 2.45
        teacher = box("fine-tuned TabPFN-3.5", mw, 0.72, STRUCT, [mx, 1.88, 0], emph=True)
        students = box(["students", "networks + regressions"], sw_, 0.84, STRUCT,
                       [mx + (mw - sw_) / 2, 0.70, 0])
        lat = box("latent classes", mw, 0.62, STRUCT, [mx, -0.42, 0])
        pooled = box("pooled TabPFN / TabFM", mw, 0.62, STRUCT, [mx, -1.32, 0])
        crowd = box("crowd marginal", mw, 0.62, BASE, [mx, -2.22, 0])
        x0 = teacher.get_left()[0] + 0.2
        d_line = Line([x0, teacher.get_bottom()[1], 0], [x0, students.get_center()[1], 0],
                      color=STRUCT, stroke_width=2)
        d_arr = link(d_line.get_end(), students.get_left(), color=STRUCT)
        distill = VGroup(d_line, d_arr)
        d_lab = Text("distills", color=STRUCT, slant=ITALIC).scale(NOTE)
        d_lab.next_to(teacher, DOWN, buff=0.04).align_to(students, LEFT).shift(RIGHT * 0.05)
        d_lab.set_y((teacher.get_bottom()[1] + students.get_top()[1]) / 2)
        a_pre = link([COLS["pre"][1], FLOW_Y, 0], [COLS["mem"][0], FLOW_Y, 0])

        self.play(GrowArrow(a_pre), FadeIn(mem_bg), run_time=0.5)
        self.play(FadeIn(teacher, shift=DOWN * 0.08), run_time=0.5)
        self.play(Create(d_line), GrowArrow(d_arr), FadeIn(d_lab), run_time=0.5)
        self.play(FadeIn(students, shift=DOWN * 0.08), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(b, shift=DOWN * 0.08) for b in (lat, pooled, crowd)],
                              lag_ratio=0.25), run_time=0.8)
        self.wait(0.6)
        self.next_slide()

        # ── 2 Pooling ──
        pool_bg = stage_bg("pool", "2  Pooling")
        pw = 1.3
        px = COLS["pool"][0] + 0.12 + pw / 2
        lin = box(["linear", "pool"], pw, 1.1, GOOD, [px, FLOW_Y + 0.95, 0])
        geo = box(["geometric", "pool"], pw, 1.1, GOOD, [px, FLOW_Y - 0.95, 0])
        for b in (lin, geo):   # both lines white, same size
            b[1][1].set_color(WHITE_TEXT).scale(BOX_TXT / NOTE)
            b[1].arrange(DOWN, buff=0.07).move_to(b[0])
        mix_w = 0.62
        mix = box("mix", mix_w, lin.get_top()[1] - geo.get_bottom()[1], GOOD,
                  [COLS["pool"][1] - 0.1 - mix_w / 2, (lin.get_top()[1] + geo.get_bottom()[1]) / 2, 0])
        src = [COLS["mem"][1] - 0.02, FLOW_Y, 0]
        a_lin = link(src, lin.get_left())
        a_geo = link(src, geo.get_left())
        a_lm = link(lin.get_right(), [mix.get_left()[0], lin.get_y(), 0])
        a_gm = link(geo.get_right(), [mix.get_left()[0], geo.get_y(), 0])

        self.play(FadeIn(pool_bg), GrowArrow(a_lin), GrowArrow(a_geo), run_time=0.5)
        self.play(FadeIn(lin, shift=DOWN * 0.08), FadeIn(geo, shift=DOWN * 0.08), run_time=0.5)
        self.play(GrowArrow(a_lm), GrowArrow(a_gm), FadeIn(mix, shift=LEFT * 0.08), run_time=0.6)
        self.wait(0.6)
        self.next_slide()

        # ── 3 Post-processing, then the output distribution ──
        post_bg = stage_bg("post", "3  Post-processing")
        sw = 2.4
        skip = box(["skip rules", "not asked ← shown fact", "(never 0%)"], sw, 1.1, GOOD,
                   [cx("post"), lin.get_y(), 0])
        floor = box(["ε-floor fix", "grader adds ε,", "we subtract it"], sw, 1.1, GOOD,
                    [cx("post"), geo.get_y(), 0])
        for b in (skip, floor):    # smaller sub-lines, a little air under the box title
            for t in b[1][1:]:
                t.scale(0.27 / NOTE)
            b[1].arrange(DOWN, buff=0.07).move_to(b[0])
            b[1][1:].shift(DOWN * 0.04)
        a_ms = link([mix.get_right()[0], skip.get_y(), 0], skip.get_left())
        a_sf = link(skip.get_bottom(), floor.get_top())

        q = mini_bars([0.08, 0.52, 0.27, 0.13], width=0.95, height=0.95, color=STRUCT)
        q.move_to([cx("out"), floor.get_y(), 0])
        q_l = Text("q( · | x)", color=WHITE_TEXT).scale(0.32).next_to(q, DOWN, buff=0.14)
        a_out = link(floor.get_right(), [q.get_left()[0] - 0.05, floor.get_y(), 0])

        self.play(FadeIn(post_bg), GrowArrow(a_ms), run_time=0.5)
        self.play(FadeIn(skip, shift=DOWN * 0.08), run_time=0.4)
        self.play(GrowArrow(a_sf), FadeIn(floor, shift=DOWN * 0.08), run_time=0.5)
        self.play(GrowArrow(a_out), run_time=0.3)
        self.play(GrowFromEdge(q, DOWN), FadeIn(q_l), run_time=0.6)
        self.wait(0.6)
        self.next_slide()
