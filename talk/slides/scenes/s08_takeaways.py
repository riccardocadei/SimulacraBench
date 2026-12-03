from manim import *
from manim_slides import Slide
import os, sys
import segno
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from data import *

TEXT_SCALE = 0.58  # sentence
NOTE_SCALE = 0.40  # its grey footnote
ACCENTS = [STRUCT, REAL, GOOD]   # one accent bar per takeaway (role colours), in TAKEAWAYS order
HIGHLIGHTS = [
    {"structural priors": STRUCT},
    {"Validate robustly": REAL},
    {"prediction-powered causal inference": GOOD},
]


def sentence(text, hl, note=None):
    """The sentence (line breaks as written in data.py) with role-coloured phrases, then an optional grey note."""
    for phrase, c in hl.items():
        text = text.replace(phrase, f'<span foreground="{c}">{phrase}</span>')
    out = VGroup(MarkupText(text, color=WHITE_TEXT, line_spacing=0.9).scale(TEXT_SCALE))
    if note:
        out.add(Text(note, color=GRAY_TEXT).scale(NOTE_SCALE))
        out.arrange(DOWN, buff=0.16, aligned_edge=LEFT)
    return out


def qr_code(data, size=2.3, dark="#000000"):
    """QR built from segno's module matrix: one rectangle per horizontal run of dark modules."""
    m = [list(r) for r in segno.make(data, error="m").matrix]
    n = len(m)
    u = size / n
    runs = VGroup()
    for i, row in enumerate(m):
        j = 0
        while j < n:
            if row[j]:
                k = j
                while k < n and row[k]:
                    k += 1
                runs.add(Rectangle(width=(k - j) * u + 0.002, height=u + 0.002, stroke_width=0,
                                   fill_color=dark, fill_opacity=1)
                         .move_to([(j + k) / 2 * u, -(i + 0.5) * u, 0]))
                j = k
            else:
                j += 1
    return runs.move_to(ORIGIN)


class S08Takeaways(Slide):
    def construct(self):
        self.camera.background_color = BG

        rows = VGroup()
        for (txt, note), c, hl in zip(TAKEAWAYS, ACCENTS, HIGHLIGHTS):
            body = sentence(txt, hl, note)
            bar = Line(UP, DOWN, color=c, stroke_width=6).set_height(body.height + 0.1)
            bar.next_to(body, LEFT, buff=0.35)
            rows.add(VGroup(bar, body))
        rows.arrange(DOWN, buff=0.75, aligned_edge=LEFT)
        # the outlook sits apart, under a thin rule tagged NEXT
        rows[2].shift(DOWN * 0.55)
        rule = Line(LEFT, RIGHT, color=DIM_GRAY, stroke_width=1.5).set_width(rows.width)
        rule.move_to([rows.get_x(), (rows[1].get_bottom()[1] + rows[2].get_top()[1]) / 2, 0])
        tag = Text("NEXT", color=GOOD, weight=SEMIBOLD).scale(0.34)
        tag.next_to(rows[2], UP, buff=0.2, aligned_edge=LEFT)
        rule.set_y(tag.get_top()[1] + 0.3)
        title = slide_title("Takeaways")
        everything = VGroup(rows, rule, tag).move_to(DOWN * 0.35)
        everything = VGroup(title, everything)
        self.play(Write(title), run_time=0.6)

        for k, r in enumerate(rows):
            anims = [GrowFromEdge(r[0], UP), FadeIn(r[1], shift=RIGHT * 0.15)]
            if k == 2:
                anims += [Create(rule), FadeIn(tag)]
            self.play(*anims, run_time=0.7)
            self.wait(0.6)
            self.next_slide()

        # thank you: the competition's partners and data providers (high-resolution logos on a white card)
        thanks = Text("Thank you", color=WHITE_TEXT, weight=SEMIBOLD).scale(1.1)
        partners = Group(logo_png("logo_hai.png", 0.46), logo_png("logo_unbesci.png", 0.36)).arrange(RIGHT, buff=0.5)
        providers = Group(logo_png("logo_unicef.png", 0.36), logo_png("logo_unhcr.png", 0.46),
                          logo_png("logo_worldbank.png", 0.46)).arrange(RIGHT, buff=0.5)
        strips = Group(partners, providers).arrange(RIGHT, buff=1.1)
        sep = Line(UP * 0.28, DOWN * 0.28, color="#CCCCCC", stroke_width=1.2) \
            .move_to([(partners.get_right()[0] + providers.get_left()[0]) / 2, strips.get_y(), 0])
        strip_card = RoundedRectangle(width=strips.width + 0.9, height=1.0, corner_radius=0.14, stroke_width=0,
                                      fill_color="#FFFFFF", fill_opacity=1).move_to(strips)
        caps = VGroup(label("in partnership with", scale=0.27).next_to(partners, UP, buff=0.42),
                      label("data providers", scale=0.27).next_to(providers, UP, buff=0.42))
        caps[1].match_y(caps[0])
        partners = Group(strip_card, strips, sep, caps)

        qr = qr_code(REPO_URL, size=1.75)
        qr_card = RoundedRectangle(width=2.1, height=2.1, corner_radius=0.14, stroke_width=0,
                                   fill_color="#FFFFFF", fill_opacity=1)
        qr.move_to(qr_card)
        links = VGroup(Text(REPO_URL.replace("https://", ""), color=WHITE_TEXT).scale(0.34),
                       Text(X_HANDLE, color=GRAY_TEXT).scale(0.34)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        contact = Group(VGroup(qr_card, qr), links).arrange(RIGHT, buff=0.5)

        end = Group(thanks, partners, contact).arrange(DOWN, buff=0.75).move_to(DOWN * 0.1)

        self.play(FadeOut(everything, shift=UP * 0.2), run_time=0.5)
        self.play(Write(thanks), run_time=0.8)
        self.play(FadeIn(partners, shift=UP * 0.1), run_time=0.6)
        self.play(FadeIn(contact, shift=UP * 0.1), run_time=0.6)
        self.wait(0.6)
        self.next_slide()
