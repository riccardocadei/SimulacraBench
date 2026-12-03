"""Poster plots (vector PDFs, drawn at their printed size) from the talk's numbers.

Every number comes from ../slides/data.py; colours keep the talk's roles, darkened for white paper.
Run: python figures.py   (writes figs/*.pdf; seconds, fine on the login node)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slides"))
from data import WGM_CURVE, UNICEF_N, PROXY_SKILL, RESULTS  # noqa: E402

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

# ── Palette: the talk's roles (slides/config.py), for white paper ────────────
INK, GRAY, LIGHT, FAINT = "#1A1A1A", "#6B6B6B", "#BDBDBD", "#EFEFEF"
STRUCT, STRUCT_DARK = "#1F8FD1", "#0F5A87"
SEMANTIC, GOOD, BAD, REAL = "#D19A00", "#2E9E57", "#D64545", "#8E5BB0"
CLAUDE = "#B5651D"   # one real semantic prior (Claude), a darker shade of SEMANTIC

# ── Type: Inter, sizes in printed points (match poster.tex) ──────────────────
for f in os.listdir(os.path.expanduser("~/.local/share/fonts/Inter")):
    if f.endswith(".ttf"):
        font_manager.fontManager.addfont(os.path.expanduser(f"~/.local/share/fonts/Inter/{f}"))
LABEL, SMALL, BIG = 26, 22, 40
plt.rcParams.update({
    "font.family": "Inter", "font.size": LABEL, "pdf.fonttype": 42,
    "text.color": INK, "axes.edgecolor": LIGHT, "axes.linewidth": 2,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.width": 2, "ytick.major.width": 2,
    "xtick.major.size": 8, "ytick.major.size": 8, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
    "axes.spines.top": False, "axes.spines.right": False,
})
MM = 1 / 25.4
ROW_B = (265, 125)   # the structural and semantic plots sit side by side


def fig(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def save(f, name):
    f.savefig(os.path.join(OUT, f"{name}.pdf"), transparent=True)
    plt.close(f)


# ── Structural prior: skill on each public twin ──────────────────────────────
def structural():
    f = fig(*ROW_B)
    ax = f.add_axes([0.03, 0.2, 0.80, 0.6])
    for i, (k, (pub, ft, full)) in enumerate(PROXY_SKILL.items()):
        y = len(PROXY_SKILL) - 1 - i
        ax.barh(y, pub, color=STRUCT_DARK, height=0.36)
        ax.barh(y, ft - pub, left=pub, color=STRUCT, height=0.36)
        ax.barh(y, full - ft, left=ft, color=GOOD, height=0.36)
        twin, survey = k.split("\n")
        t = ax.text(0, y + 0.27, twin, color=REAL, va="bottom", fontsize=LABEL)
        ax.annotate(f"   {survey.strip('()')} twin", xy=(1, 0), xycoords=t, va="bottom",
                    color=GRAY, fontsize=SMALL)
        ax.text(full + 0.002, y, f"{full:.3f}", ha="left", va="center", fontsize=LABEL, weight="semibold")
    ax.set(xlim=(0, 0.14), ylim=(-0.3, 2.9), yticks=[], xticks=[0, 0.05, 0.10],
           xticklabels=["0", "0.05", "0.10"])
    ax.set_xlabel("skill", fontsize=SMALL, color=GRAY, labelpad=2)
    for x, c, t in ((0.06, STRUCT_DARK, "TabPFN (84–219M)"), (0.40, STRUCT, "+ fine-tuning"),
                    (0.68, GOOD, "+ the rest")):
        f.patches.append(Rectangle((x - 0.03, 0.915), 0.022, 0.05, color=c, transform=f.transFigure))
        f.text(x, 0.94, t, fontsize=SMALL, va="center", color=INK)
    save(f, "structural")


# ── Semantic priors fade to zero (WGM, UNICEF's twin) ───────────────────────
def semantic():
    from matplotlib.lines import Line2D
    n = np.log10(WGM_CURVE["n"])
    base = np.array(WGM_CURVE["base"])
    g_orc, g_cla = np.array(WGM_CURVE["oracle"]), np.array(WGM_CURVE["claude"])
    orc, cla = base + g_orc, base + g_cla
    xs = np.linspace(n[0], n[-1], 400)
    cb, co, cc = (PchipInterpolator(n, y)(xs) for y in (base, orc, cla))

    f = fig(*ROW_B)
    ax = f.add_axes([0.12, 0.2, 0.84, 0.68])
    t = f.text(0.12, 0.93, "Wellcome Global Monitor", color=REAL, fontsize=SMALL, va="center")
    ax.annotate("   UNICEF twin", xy=(1, 0.5), xycoords=t, va="center", color=GRAY, fontsize=19)
    ax.fill_between(xs, cb, co, color=SEMANTIC, alpha=0.14, lw=0)
    ax.plot(xs, co, color=SEMANTIC, lw=4.5)
    ax.plot(xs, cc, color=CLAUDE, lw=3.5, ls=(0, (2.5, 2)))
    ax.plot(xs, cb, color=STRUCT, lw=5)
    ax.plot(n, orc, "o", color=SEMANTIC, ms=9)
    ax.plot(n, base, "o", color=STRUCT, ms=9)
    xu = np.log10(UNICEF_N)
    ax.axvline(xu, color=GRAY, lw=2, ls=(0, (4, 4)))
    ax.set(xlim=(2.0, np.log10(25_000)), ylim=(0, 0.09), xticks=[2, 3, xu], xticklabels=["100", "1k", "UNICEF"],
           yticks=[0, 0.04, 0.08], yticklabels=["0", "0.04", "0.08"])
    ax.set_xlabel("people with answers", fontsize=SMALL, color=GRAY, labelpad=2)
    ax.set_ylabel("skill", fontsize=SMALL, color=GRAY, labelpad=4)
    # labels on the curves
    ax.text(2.1, 0.077, "+ semantic prior (oracle)", color=SEMANTIC, fontsize=SMALL, weight="semibold")
    ax.text(3.05, 0.040, "TabPFN (vanilla)", color=STRUCT, fontsize=SMALL, weight="semibold")
    xa = 2.32
    ax.annotate("+ semantic prior (Claude Opus 5.5)", xy=(xa, float(PchipInterpolator(n, cla)(xa)) + 0.001),
                xytext=(2.42, 0.010), color=CLAUDE, fontsize=SMALL, weight="semibold", va="center",
                arrowprops=dict(arrowstyle="-", color=CLAUDE, lw=2, shrinkA=4, shrinkB=2))
    save(f, "semantic")


# ── Results: skip rules alone vs our model, test score ──────────────────────
def trophy(ax, x, y, h, color=SEMANTIC):
    s = h
    ax.add_patch(Polygon([[x - .5 * s, y + .5 * s], [x + .5 * s, y + .5 * s], [x + .32 * s, y - .1 * s],
                          [x - .32 * s, y - .1 * s]], closed=True, color=color, lw=0, clip_on=False))
    ax.add_patch(Rectangle((x - .05 * s, y - .4 * s), .1 * s, .3 * s, color=color, lw=0, clip_on=False))
    ax.add_patch(Rectangle((x - .27 * s, y - .5 * s), .54 * s, .12 * s, color=color, lw=0, clip_on=False))


def results():
    f = fig(265, 86)
    ax = f.add_axes([0.22, 0.27, 0.50, 0.62])
    for i, r in enumerate(RESULTS):
        y = len(RESULTS) - 1 - i
        if r["won"]:
            ax.add_patch(FancyBboxPatch((-0.36, y - 0.44), 1.80, 0.88, boxstyle="round,pad=0,rounding_size=0.05",
                                        color=SEMANTIC, alpha=0.12, lw=0, clip_on=False))
        rules = r["rules"] or 0
        ax.barh(y, rules, color=LIGHT, height=0.52)
        ax.barh(y, r["dev"] - rules, left=rules, color=STRUCT, height=0.52)
        ax.text(-0.03, y, r["name"], ha="right", va="center",
                fontsize=LABEL, weight="semibold" if r["won"] else "normal")
        ax.text(1.13, y, f"{r['test']:.2f}", ha="right", va="center", fontsize=BIG * 0.85, weight="bold")
        if r["won"]:
            tax = f.add_axes([0.875, 0.27 + 0.62 * (y + 0.5) / 3 - 0.08, 0.09, 0.16])
            tax.set(xlim=(-0.6, 0.6), ylim=(-0.6, 0.6), aspect="equal"); tax.axis("off")
            trophy(tax, 0, 0, 1.0)
    ax.text(1.13, 2.52, "test", ha="right", fontsize=SMALL, color=GRAY)
    ax.set(xlim=(0, 0.92), ylim=(-0.5, 2.5), yticks=[], xticks=[0, 0.3, 0.6, 0.9],
           xticklabels=["0", "0.3", "0.6", "0.9"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("skill", fontsize=SMALL, color=GRAY, labelpad=2)
    save(f, "results")


if __name__ == "__main__":
    structural(); semantic(); results()
    print("wrote", sorted(os.listdir(OUT)))
