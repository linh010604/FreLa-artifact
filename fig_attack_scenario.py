"""
Attack-scenario (threat model) figure for the audio watermarking paper.
Sized for a two-column paper: full text width (figure*), 7.16 in wide,
so the font sizes below are the printed sizes (pt). Outline-only style.
Run: python fig_attack_scenario.py  ->  fig_attack_scenario.pdf / .png
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import rcParams

rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,           # embed TrueType fonts (IEEE/ACM friendly)
})

# ── Palette ─────────────────────────────────────────────────────────────────
BLUE, RED, ORANGE = "#3f74b8", "#c0392b", "#e06c12"
GREEN, PURPLE, DARK = "#3f9a37", "#7b5aa6", "#2b2b2b"

# ── Font sizes (printed pt) and line widths ─────────────────────────────────
FS_TITLE, FS_BOX, FS_SUB, FS_NOTE = 9.5, 8, 7, 7
LW_PANEL, LW_BOX, LW_ARR, MS = 1.2, 1.1, 1.1, 9

W, H = 100, 34                    # data units; 1 unit = 0.0716 in on both axes
fig = plt.figure(figsize=(7.16, 7.16 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def panel(x0, x1, color, title):
    ax.add_patch(FancyBboxPatch((x0, 0.4), x1 - x0, H - 0.8,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                fc="none", ec="black", lw=LW_PANEL, zorder=0))
    ax.text(x0 + 1.0, H - 2.4, title, color=color, fontsize=FS_TITLE,
            fontweight="bold", style="italic", va="center")


def box(xc, yc, w, h, color, text="", fs=FS_BOX, sub=None, dy=1.05):
    """Outline-only block: black border + black bold text, optional sub-line."""
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.7",
                                fc="none", ec="black", lw=LW_BOX, zorder=2))
    ty = yc if sub is None else yc + dy
    ax.text(xc, ty, text, ha="center", va="center", color="black", fontsize=fs,
            fontweight="bold", zorder=3, linespacing=1.15)
    if sub is not None:
        ax.text(xc, yc - dy, sub, ha="center", va="center", color="black",
                fontsize=FS_SUB, zorder=3)


def arrow(p0, p1, color, rad=0.0, lw=LW_ARR):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=MS,
                                 color="black", lw=lw, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


# ── Panels ──────────────────────────────────────────────────────────────────
OWN, ADV, VER = (0.4, 17.0), (18.0, 66.6), (67.6, 99.6)
panel(*OWN, BLUE, "Content Owner")
panel(*ADV, RED, "Adversary")
panel(*VER, ORANGE, "Verification")

# ── Owner: x -> embedder -> x_w ─────────────────────────────────────────────
ox = (OWN[0] + OWN[1]) / 2
box(ox, 25.7, 14, 4.0, DARK, "Clean audio $x$")
box(ox, 16.6, 14, 7.8, BLUE, "Watermark\nembedder", sub="(FreLa / baseline)", dy=1.5)
box(ox, 7.8, 14, 4.6, DARK, "Watermarked\naudio $x_w$")
arrow((ox, 23.7), (ox, 20.5), BLUE)
arrow((ox, 12.7), (ox, 10.1), BLUE)
ax.text(ox, 3.3, "release / distribute", ha="center", va="center",
        color="black", fontsize=FS_NOTE, style="italic")

# ── Adversary ───────────────────────────────────────────────────────────────
ax.text(ADV[1] - 1.0, H - 2.4, "no weights, gradients or key",
        ha="right", va="center", color="black", fontsize=FS_NOTE, style="italic")

XW = (21.4, 17.0)                               # x_w box centre
box(*XW, 4.6, 4.2, DARK, "$x_w$", fs=9)
arrow((ox + 7, 7.8), (XW[0] - 2.3, XW[1]), DARK, rad=0.3)

# Attack suite of eval_tables_v2.py (A1-A3 need no detector access;
# A4 uses detector scores + FreLa's band grid; A5 uses hard labels only).
AC, AW, AH = 39.4, 27.0, 4.4
attacks = [
    (27.0, "(A1) Signal processing",        "noise, filters, echo, mask, crop, resample"),
    (22.0, "(A2) Codec & time-scale",       "EnCodec, speed 0.8/1.2$\\times$, pitch shift"),
    (17.0, "(A3) AI-based distortion",      "Demucs, FreeVC voice conversion"),
    (12.0, "(A4) Band-removal attack",      "fixed or score-adaptive removal of $k$ bands"),
    (7.0,  "(A5) HopSkipJump query attack", "label-only queries, minimal $\\delta$"),
]
XT, XT_W = (60.9, 17.0), 8.4                    # attacked-audio box
for y, t, d in attacks:
    box(AC, y, AW, AH, RED, t, sub=d, dy=0.95)
    arrow((XW[0] + 2.3, XW[1]), (AC - AW / 2, y), RED, lw=0.9)
    arrow((AC + AW / 2, y), (XT[0] - XT_W / 2, XT[1]), RED, lw=0.9)

# dashed group around the two attacks that query the detector (A4, A5)
GP = 0.55
G_LO, G_HI = 7.0 - AH / 2 - GP, 12.0 + AH / 2 + GP
ax.add_patch(FancyBboxPatch((AC - AW / 2 - GP, G_LO), AW + 2 * GP, G_HI - G_LO,
                            boxstyle="round,pad=0,rounding_size=0.9", fc="none",
                            ec="black", lw=0.9, ls=(0, (3, 2)), zorder=1))

box(*XT, XT_W, 5.0, DARK, "Attacked\naudio $\\tilde{x}$")
ax.text(XT[0], 13.6, "s.t. $\\tilde{x}\\approx x_w$\n(high SNR,\nsmall $\\ell_\\infty$)",
        ha="center", va="top", color="black", fontsize=FS_NOTE, style="italic",
        linespacing=1.15)

# ── Verification ────────────────────────────────────────────────────────────
DT = (74.6, 17.0)
box(*DT, 10.2, 8.0, ORANGE, "Watermark\ndetector\n$s(\\tilde{x})$")
arrow((XT[0] + XT_W / 2, 17.0), (DT[0] - 5.1, 17.0), DARK)

OK_, NO_ = (92.6, 23.2), (92.6, 9.6)
box(*OK_, 12.4, 6.6, GREEN, "$s\\geq\\tau$\nWatermark\ndetected")
box(*NO_, 12.4, 6.6, RED, "$s<\\tau$\nWatermark\nremoved")
arrow((DT[0] + 5.1, 19.0), (OK_[0] - 6.2, OK_[1]), GREEN, rad=-0.25)
arrow((DT[0] + 5.1, 15.0), (NO_[0] - 6.2, NO_[1]), RED, rad=0.25)
ax.text(OK_[0], 28.1, "defense holds", ha="center", va="center",
        color="black", fontsize=FS_NOTE, style="italic")
ax.text(NO_[0], 4.6, "attack succeeds", ha="center", va="center",
        color="black", fontsize=FS_NOTE, style="italic")

# ── Query loop: detector used as an oracle by A4 (score) and A5 (label) ────
LOOP_Y = 1.6
ax.plot([DT[0], DT[0], AC, AC], [13.0, LOOP_Y, LOOP_Y, G_LO - 1.0],
        color="black", lw=1.0, ls=(0, (3, 2)), zorder=1)
ax.add_patch(FancyArrowPatch((AC, G_LO - 1.0), (AC, G_LO), arrowstyle="-|>",
                             mutation_scale=MS, color="black", lw=1.0, zorder=1))
ax.text(52.6, LOOP_Y + 0.35, "queries → score (A4) / hard label (A5)",
        ha="center", va="bottom", color="black", fontsize=FS_NOTE, style="italic")

fig.savefig("fig_attack_scenario.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_attack_scenario.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
print("Saved fig_attack_scenario.pdf / .png")
