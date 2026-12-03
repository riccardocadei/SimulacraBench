from manim import *
from manim_slides import Slide
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from data import *

# ── Table geometry ──────────────────────────────────────────────────────────
FW, AW, DW, CH, GAP = 0.74, 0.48, 0.34, 0.42, 0.06   # fact / answer / "…" column widths, height, gap
FACT_GAP, TEST_GAP = 0.22, 0.26             # extra gap after the facts / before Test
DOTS_H = 0.34                               # height of a "⋮" row (many more people)
# columns: three facts, "…" (a few more facts), then questions q1 q2 q3 … qJ
COLS = [("fact", "country"), ("fact", "age"), ("fact", "gender"), ("fdots", None),
        ("q", "q1"), ("q", "q2"), ("q", "q3"), ("qdots", None), ("q", "qJ")]
N_TRAIN, N_TEST = 5, 3
OPT_SHADES = ["#3E4348", "#6B7178", "#A3A8AE", "#D2D5D8"]   # answer options: neutral, muted
N_OPT = [3, 4, 3, 2]                        # options per question column (qJ: yes / no)
FACTS = [                                   # country, age, gender (one row per person)
    ["ML", "KE", "BR", "NP", "EG", "PK", "ZM", "IQ"],
    ["34", "52", "19", "27", "41", "63", "22", "38"],
    ["F", "M", "F", "M", "M", "F", "F", "M"],
]
PICK = (0, 3)                               # (test row, question index) that expands at click 2
P_TRUE = 0.3                                # that answer is a yes / no question: true chance of Yes 30%
FORECAST = [P_TRUE, 1 - P_TRUE]             # its honest forecast

# ── Right-hand panel: the hidden answer as a distribution ───────────────────
RX = 3.6                                    # centre of the right half


def cell(w, color=DIM_GRAY, fill=FAINT, opacity=1.0, stroke=1.0):
    return RoundedRectangle(width=w, height=CH, corner_radius=0.06, stroke_color=color,
                            stroke_width=stroke, fill_color=fill, fill_opacity=opacity)


def dots(direction, color=DIM_GRAY, r=0.026, step=0.085):
    """Three small dots: RIGHT for "…", DOWN for "⋮" (drawn, so no font fallback)."""
    return VGroup(*[Dot(radius=r, color=color) for _ in range(3)]).arrange(direction, buff=step - 2 * r)


def bar_glyph(probs, w=0.34, h=0.26):
    return mini_bars(probs, width=w, height=h, color=STRUCT)


class S02Task(Slide):
    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(3)

        title = slide_title("The task")

        # ── Table ───────────────────────────────────────────────────────────
        widths = {"fact": FW, "fdots": DW, "q": AW, "qdots": DW}
        xs, x = [], 0.0
        for c, (kind, _) in enumerate(COLS):
            w = widths[kind]
            if c > 0:
                x += GAP + (FACT_GAP if kind == "q" and COLS[c - 1][0] == "fdots" else 0)
            xs.append(x + w / 2); x += w

        # row layout: Train people, ⋮, gap, Test people, ⋮
        row_kinds = ["train"] * N_TRAIN + ["dots"] + ["test"] * N_TEST + ["dots"]
        ys, y = [], 0.0
        for r, kind in enumerate(row_kinds):
            h = DOTS_H if kind == "dots" else CH
            if r > 0:
                y -= GAP + (TEST_GAP if kind == "test" and row_kinds[r - 1] == "dots" else 0)
            ys.append(y - h / 2); y -= h

        table = VGroup()
        train_rows, test_rows = VGroup(), VGroup()   # for the build animation and the brackets
        answers, qmarks, qcells = VGroup(), VGroup(), VGroup()
        marg = [rng.dirichlet(np.ones(k) * 2.0) for k in N_OPT]
        person = 0
        for r, kind in enumerate(row_kinds):
            row = VGroup()
            q = 0
            for c, (ckind, _) in enumerate(COLS):
                pos = [xs[c], ys[r], 0]
                if kind == "dots":
                    if ckind in ("fact", "q"):
                        row.add(dots(DOWN).move_to(pos))
                    continue
                if ckind in ("fdots", "qdots"):
                    row.add(dots(RIGHT).move_to(pos))
                elif ckind == "fact":
                    box = cell(FW, fill="#1C1C1C").move_to(pos)
                    txt = label(FACTS[c][person], color=GRAY_TEXT, scale=0.26).move_to(pos)
                    row.add(VGroup(box, txt))
                elif kind == "train":
                    k = rng.choice(N_OPT[q], p=marg[q])
                    g = cell(AW, color=BG, fill=OPT_SHADES[k], opacity=0.9, stroke=0).move_to(pos)
                    answers.add(g); row.add(g)
                else:
                    box = cell(AW, color=DIM_GRAY, fill="#0B0B0B").move_to(pos)
                    qm = label("?", color=GRAY_TEXT, scale=0.34).move_to(pos)
                    qcells.add(box); qmarks.add(qm); row.add(VGroup(box, qm))
                if ckind == "q":
                    q += 1
            if kind != "dots":
                person += 1
            (train_rows if r <= N_TRAIN else test_rows).add(row)
            table.add(row)
        table.move_to([-3.05, -0.55, 0])

        # column names, group headers, "per survey" tag and row-group labels
        top_y = table.get_top()[1]
        col_names = VGroup()
        for c, (ckind, name) in enumerate(COLS):
            x_c = table.get_left()[0] + xs[c] - xs[0] + FW / 2
            if name is None:
                m = dots(RIGHT, color=GRAY_TEXT, r=0.02, step=0.07)
            else:
                m = label(name, scale=0.26)
            col_names.add(m.move_to([x_c, top_y + 0.2, 0]))
        fact_names = VGroup(*[col_names[c] for c in range(4)])
        q_names = VGroup(*[col_names[c] for c in range(4, len(COLS))])
        h_facts = label("facts", color=WHITE_TEXT).next_to(fact_names, UP, buff=0.2)
        h_ans = label("answers", color=WHITE_TEXT).next_to(q_names, UP, buff=0.2).match_y(h_facts)
        rule_f = Line(fact_names.get_left(), fact_names.get_right(), color=DIM_GRAY,
                      stroke_width=1.2).next_to(fact_names, UP, buff=0.09)
        rule_q = Line(q_names.get_left(), q_names.get_right(), color=DIM_GRAY,
                      stroke_width=1.2).next_to(q_names, UP, buff=0.09).match_y(rule_f)
        per_survey = label("one table per survey", scale=0.28).next_to(table, DOWN, buff=0.3)

        def side_bracket(group):
            x = table.get_left()[0] - 0.16
            return Line([x, group.get_top()[1], 0], [x, group.get_bottom()[1], 0],
                        color=DIM_GRAY, stroke_width=2)

        br_train, br_test = side_bracket(train_rows), side_bracket(test_rows)
        l_train = label("Train", color=WHITE_TEXT, scale=0.32).next_to(br_train, LEFT, buff=0.16)
        l_test = label("Test", color=WHITE_TEXT, scale=0.32).next_to(br_test, LEFT, buff=0.16)

        # ── Click 1: the table builds ──────────────────────────────────────
        self.play(Write(title), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.08) for r in table], lag_ratio=0.1),
                  run_time=1.4)
        self.play(FadeIn(col_names), FadeIn(h_facts), FadeIn(h_ans), Create(rule_f), Create(rule_q),
                  FadeIn(per_survey), Create(br_train), Create(br_test),
                  FadeIn(l_train, shift=RIGHT * 0.05), FadeIn(l_test, shift=RIGHT * 0.05),
                  run_time=0.6)
        self.wait(0.6)
        self.next_slide()

        # ── Click 2: every "?" becomes a distribution ──────────────────────────
        n_q = sum(1 for k, _ in COLS if k == "q")
        pick_idx = PICK[0] * n_q + PICK[1]
        pick_cell = qcells[pick_idx]
        big_card = card(2.3, 1.75, color=STRUCT, fill=STRUCT, opacity=0.08).move_to([RX, -1.0, 0])
        big = mini_bars(FORECAST, width=1.2, height=1.0, color=STRUCT).move_to(big_card).shift(UP * 0.05)
        big_lbl = VGroup()
        for b, name, p in zip(big[0], ("Yes", "No"), FORECAST):
            big_lbl.add(label(name, color=GRAY_TEXT, scale=0.28).next_to(b, DOWN, buff=0.12).set_y(big[1].get_y() - 0.17))
            big_lbl.add(label(f"{p:.0%}", color=WHITE_TEXT, scale=0.28).next_to(b, UP, buff=0.08))
        conn = DashedLine(pick_cell.get_right(), big_card.get_left(), color=STRUCT,
                          stroke_width=1.5, dash_length=0.06)

        glyphs = VGroup()
        for i, qm in enumerate(qmarks):
            q = i % n_q
            p = FORECAST if i == pick_idx else rng.dirichlet(marg[q] * 6 + 0.3)
            glyphs.add(bar_glyph(p).move_to(qm))
        self.play(LaggedStart(*[FadeTransform(qm, gl) for qm, gl in zip(qmarks, glyphs)],
                              lag_ratio=0.05),
                  qcells.animate.set_stroke(STRUCT, width=1.2, opacity=0.6), run_time=1.0)
        self.play(pick_cell.animate.set_stroke(STRUCT, width=3, opacity=1), run_time=0.3)
        self.wait(0.6)
        self.next_slide()

        # ── Click 3: one forecast up close, the goal above it, with the loss that defines it ─
        motto = MarkupText(f'Predict <span foreground="{STRUCT}">calibrated probabilities</span>',
                           color=WHITE_TEXT).scale(0.52).next_to(big_card, UP, buff=0.45)
        loss = MarkupText('loss  =  − log ( probability of the <span foreground="#F2F2F2">actual</span> answer )',
                          color=GRAY_TEXT).scale(0.34).next_to(motto, UP, buff=0.35)
        self.play(Create(conn), TransformFromCopy(pick_cell, big_card),
                  FadeIn(motto, shift=DOWN * 0.1), FadeIn(loss, shift=DOWN * 0.1), run_time=0.7)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in big[0]], lag_ratio=0.15),
                  Create(big[1]), FadeIn(big_lbl), run_time=0.6)
        self.wait(0.6)
        self.next_slide()
