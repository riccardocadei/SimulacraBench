"""Shared style for the winner talk: dark background, ICLR-NES (manim-eci) palette.

Every scene does `from config import *`. Colours carry meaning across the whole talk
(and the poster): use the role names below, not raw hex codes.
"""
from manim import *

# ── Background and text ─────────────────────────────────────────────────────
BG = ManimColor("#000000")   # must be a ManimColor (manim-slides reads .to_hex())
WHITE_TEXT = "#F2F2F2"
GRAY_TEXT = "#AAAAAA"
DIM_GRAY = "#555555"
FAINT = "#262626"          # card fills, table cells, grid lines

# ── Palette (manim-eci) ─────────────────────────────────────────────────────
BLUE_LIGHT = "#5BC4F5"
GREEN_LIGHT = "#6FD18A"
RED_LIGHT = "#F47C7C"
YELLOW_LIGHT = "#F5C842"
PURPLE_LIGHT = "#C39BD3"

# ── Roles (one meaning per colour, the whole talk) ──────────────────────────
STRUCT = BLUE_LIGHT        # structural prior: TabPFN, how tables behave, our method
SEMANTIC = YELLOW_LIGHT    # semantic prior: LLMs, country tables, the "true shares" oracle
GOOD = GREEN_LIGHT         # what we added on top / pass / checks
BAD = RED_LIGHT            # failure, overconfidence, hard gates, struck-out ideas
REAL = PURPLE_LIGHT        # real public data (the twin surveys)
BASE = GRAY_TEXT           # baselines (crowd marginal), the organizers' generator

# ── Typography ──────────────────────────────────────────────────────────────
FONT = "Inter"             # installed in ~/.local/share/fonts (compute nodes only have DejaVu); also the organizers' poster font
Text.set_default(font=FONT)
MarkupText.set_default(font=FONT)
TITLE_SCALE = 0.72
BODY_SCALE = 0.48
SMALL_SCALE = 0.38
LABEL_SCALE = 0.32

ASSETS = __import__("os").path.join(__import__("os").path.dirname(__file__), "assets")


def slide_title(text, color=WHITE_TEXT):
    return Text(text, color=color).scale(TITLE_SCALE).to_edge(UP, buff=0.4)


def label(text, color=GRAY_TEXT, scale=LABEL_SCALE):
    return Text(text, color=color).scale(scale)


def card(width, height, color=DIM_GRAY, fill=FAINT, opacity=1.0, corner=0.12, stroke=1.5):
    """Rounded card used for every box in the talk."""
    return RoundedRectangle(width=width, height=height, corner_radius=corner,
                            stroke_color=color, stroke_width=stroke,
                            fill_color=fill, fill_opacity=opacity)


def tinted_box(text_lines, width, height, color, scale=SMALL_SCALE):
    """Box with a soft tint of `color` and centred white text (pipeline blocks)."""
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.10,
                            stroke_color=color, stroke_width=2.0,
                            fill_color=color, fill_opacity=0.14)
    if isinstance(text_lines, str):
        text_lines = [text_lines]
    txt = VGroup(*[Text(l, color=WHITE_TEXT).scale(scale) for l in text_lines]).arrange(DOWN, buff=0.07)
    txt.move_to(rect)
    return VGroup(rect, txt)


def arrow(start, end, color=GRAY_TEXT, stroke=2.0, tip=0.16):
    return Arrow(start, end, buff=0.1, color=color, stroke_width=stroke,
                 tip_length=tip, max_tip_length_to_length_ratio=0.25)


def mini_bars(probs, colors=None, width=0.9, height=0.7, color=STRUCT):
    """A small categorical distribution (the visual unit of 'a prediction')."""
    n = len(probs)
    bw = width / n
    bars = VGroup()
    for i, p in enumerate(probs):
        c = colors[i] if colors else color
        b = Rectangle(width=bw * 0.78, height=max(p * height, 0.02), stroke_width=0,
                      fill_color=c, fill_opacity=0.9)
        b.move_to([i * bw, 0, 0], aligned_edge=DOWN)
        bars.add(b)
    base = Line([-bw / 2, 0, 0], [width - bw / 2, 0, 0], color=DIM_GRAY, stroke_width=1.2)
    return VGroup(bars, base).move_to(ORIGIN)


def strike(mob, color=BAD, stroke=4):
    """A line through a mobject (for ideas that did not work)."""
    return Line(mob.get_left() + LEFT * 0.08, mob.get_right() + RIGHT * 0.08,
                color=color, stroke_width=stroke)


# ── Logos (assets/; sources in ../README.md) ────────────────────────────────
SB_CORAL, SB_BONE = "#FF7B68", "#F4EDE4"   # SimulacraBench brand, reversed for dark backgrounds (site footer)


def sb_mark(h=0.5):
    """SimulacraBench's paired-arch mark (simulacrabench.org), drawn: coral arch + taller bone arch."""
    def arch(x0, w, straight, color):
        r = w / 2
        pts = [[x0, 0, 0], [x0, straight, 0]]
        pts += [[x0 + r - r * np.cos(t), straight + r * np.sin(t), 0] for t in np.linspace(0, PI, 40)]
        pts += [[x0 + w, 0, 0]]
        return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=1)
    m = VGroup(arch(0, 24, 22, SB_CORAL), arch(25.8, 20.2, 35.9, SB_BONE))
    return m.scale_to_fit_height(h)


def sb_lockup(h=0.42):
    """Mark + wordmark ('Simulacra' bone, 'Bench' coral), as on the site's dark footer."""
    word = MarkupText(f'<span foreground="{SB_BONE}">Simulacra</span><span foreground="{SB_CORAL}">Bench</span>',
                      weight=BOLD).scale_to_fit_height(h * 0.62)
    mark = sb_mark(h)
    word.next_to(mark, RIGHT, buff=h * 0.3).align_to(mark, DOWN)
    return VGroup(mark, word)


def logo_png(name, h):
    """A raster logo from assets/ at height h (scene units)."""
    return ImageMobject(__import__("os").path.join(ASSETS, name)).scale_to_fit_height(h)


def logo_svg(name, h, color=WHITE_TEXT):
    return SVGMobject(__import__("os").path.join(ASSETS, name)).set_color(color).scale_to_fit_height(h)
