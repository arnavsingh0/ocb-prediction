"""Procedural asset generator.

We don't ship any imagery extracted from cinema.pptx (that deck is unpublished
mission IP). Instead, every conceptual diagram the talk needs — terrella,
magnetosphere, Dungey cycle, OCB topology, three-paradigm grid, residual-XGB
schematic, Dungey-fingerprint polar diagram, LaTeX equation — is rendered
from scratch by matplotlib in the cinema 'Black' palette.

Run `python -m defense.build.assets` to regenerate everything into
defense/assets/generated/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Circle, Wedge, Ellipse, FancyBboxPatch
from matplotlib.path import Path as MplPath
import numpy as np


# Palette ----------------------------------------------------------------
BG = "#000000"
BODY = "#FFFFFF"
SECONDARY = "#A7A7A7"
BLUE = "#0065C1"
TEAL = "#00A6AC"
GREEN = "#308B16"
AMBER = "#BC8027"
RED = "#971817"
PURPLE = "#5747C1"
MARQUEE = "#C1AFCE"

FONT = "DejaVu Sans"  # Helvetica is not on the cluster; DejaVu reads similarly

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "generated"
ASSETS.mkdir(parents=True, exist_ok=True)


def _cinema_axes(figsize=(16, 9), dpi=200):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _save(fig, name, *, facecolor=None):
    path = ASSETS / name
    fc = facecolor or fig.get_facecolor()
    fig.savefig(path, facecolor=fc, edgecolor=fc, bbox_inches="tight",
                pad_inches=0.05)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# S0 terrella  — Birkeland's "little Earth" experiment, abstracted
# ---------------------------------------------------------------------------
def terrella():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-0.8, 0.8)

    # vacuum chamber (rounded rectangle)
    chamber = FancyBboxPatch((-1.05, -0.62), 2.1, 1.24,
                             boxstyle="round,pad=0.04,rounding_size=0.12",
                             facecolor=BG, edgecolor=SECONDARY, linewidth=1.2)
    ax.add_patch(chamber)

    # central sphere (terrella)
    sphere = Circle((0, 0), 0.18, facecolor="#1a1a1a", edgecolor=MARQUEE,
                    linewidth=1.5)
    ax.add_patch(sphere)

    # auroral ovals on the sphere (two thin arcs)
    for sign in (-1, 1):
        oval = Wedge((0, 0), 0.18, 50 if sign > 0 else 230,
                     130 if sign > 0 else 310,
                     width=0.025, facecolor=GREEN, edgecolor="none",
                     alpha=0.85)
        ax.add_patch(oval)

    # dipole field lines (a few stylized arcs)
    for r in (0.32, 0.42, 0.55):
        theta = np.linspace(np.pi/2 + 0.2, 3*np.pi/2 - 0.2, 200)
        x = r * np.cos(theta) * 0.9
        y = r * np.sin(theta) * 1.0 - 0.0
        # left lobe
        ax.plot(x, y, color=BLUE, linewidth=0.6, alpha=0.55)
        ax.plot(-x, y, color=BLUE, linewidth=0.6, alpha=0.55)

    # cathode and anode pins
    for x in (-1.0, 1.0):
        ax.plot([x, x*0.45], [0, 0], color=SECONDARY, linewidth=0.8)
        ax.add_patch(Circle((x, 0), 0.025, facecolor=AMBER, edgecolor="none"))

    # caption
    ax.text(0, -0.72, "TERRELLA · KRISTIAN BIRKELAND · 1896",
            ha="center", va="center",
            color=SECONDARY, fontsize=7, family=FONT, weight="light")
    return _save(fig, "s0_terrella.png")


# ---------------------------------------------------------------------------
# S3 magnetosphere — stylized side view
# ---------------------------------------------------------------------------
def magnetosphere():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(-30, 12)
    ax.set_ylim(-9, 9)

    # bow shock — a parabola opening upstream (right) of Earth
    y = np.linspace(-9, 9, 400)
    bow_x = 9 - 0.13 * y**2
    ax.plot(bow_x, y, color=BLUE, linewidth=1.4, alpha=0.95)
    ax.text(9.5, 7.6, "bow shock", color=BLUE, fontsize=10, family=FONT,
            ha="left", va="center")

    # magnetopause — a tighter parabola inside the bow shock
    mp_x = 7 - 0.16 * y**2
    ax.plot(mp_x, y, color=TEAL, linewidth=1.4, alpha=0.95)
    ax.text(6.6, 6.2, "magnetopause", color=TEAL, fontsize=10, family=FONT,
            ha="left", va="center")

    # magnetotail — two near-parallel lobes that flare upstream of Earth
    tail_top_y = np.array([3.0, 3.2, 3.6, 4.0, 4.4, 4.6, 4.8, 5.0])
    tail_x = np.array([0, -3, -8, -13, -18, -22, -26, -30])
    ax.plot(tail_x, tail_top_y, color=PURPLE, linewidth=1.2)
    ax.plot(tail_x, -tail_top_y, color=PURPLE, linewidth=1.2)
    ax.text(-22, 6.2, "magnetotail · lobes", color=PURPLE, fontsize=10,
            family=FONT, ha="center", va="center")

    # solar wind arrows on the right
    for ay in np.linspace(-7, 7, 9):
        ax.annotate("", xy=(10.5, ay), xytext=(11.6, ay),
                    arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.8,
                                    alpha=0.85))
    ax.text(11.8, 8.2, "solar wind", color=AMBER, fontsize=10, family=FONT,
            ha="left")

    # earth
    earth = Circle((0, 0), 0.7, facecolor="#1a3050", edgecolor=MARQUEE,
                   linewidth=1.0)
    ax.add_patch(earth)
    # polar cap caps (open field region) — small green caps over the poles
    cap_n = Wedge((0, 0), 0.78, 75, 105, width=0.08, facecolor=GREEN,
                  edgecolor="none", alpha=0.95)
    cap_s = Wedge((0, 0), 0.78, 255, 285, width=0.08, facecolor=GREEN,
                  edgecolor="none", alpha=0.95)
    ax.add_patch(cap_n); ax.add_patch(cap_s)
    ax.text(0, -1.45, "EARTH", color=MARQUEE, fontsize=9, family=FONT,
            ha="center", weight="bold")

    # auroral oval annotation
    ax.annotate("polar cap\n(open field)",
                xy=(0.0, 0.78), xytext=(-7, 7.5),
                color=GREEN, fontsize=9, family=FONT, ha="center",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8,
                                alpha=0.7))
    return _save(fig, "s3_magnetosphere.png")


# ---------------------------------------------------------------------------
# S4 Dungey cycle
# ---------------------------------------------------------------------------
def dungey_cycle():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(-30, 14)
    ax.set_ylim(-9, 9)

    # earth
    earth = Circle((0, 0), 0.7, facecolor="#1a3050", edgecolor=MARQUEE,
                   linewidth=1.0)
    ax.add_patch(earth)

    # IMF arrow coming in from upstream, southward-pointing
    ax.annotate("", xy=(10, -1.2), xytext=(13, 5.2),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax.text(13.3, 5.5, "southward IMF", color=RED, fontsize=11, family=FONT,
            ha="left")

    # dayside reconnection point
    ax.add_patch(Circle((6.5, 0), 0.18, facecolor=AMBER, edgecolor="none"))
    ax.annotate("dayside\nreconnection",
                xy=(6.5, 0), xytext=(8.5, -3.5),
                color=AMBER, fontsize=10, family=FONT, ha="center",
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8,
                                alpha=0.7))

    # convection flow — over the polar cap (top) and back (bottom)
    # upper convection arc (anti-sunward over polar cap)
    t = np.linspace(0, 1, 100)
    upper_x = 6.5 + (-25 - 6.5) * t
    upper_y = 3.5 - 0.5 * np.sin(np.pi * t)
    ax.plot(upper_x, upper_y, color=BLUE, lw=1.2)
    for tx in np.linspace(0.05, 0.95, 8):
        i = int(tx * 99)
        dx = upper_x[i+1] - upper_x[i]
        dy = upper_y[i+1] - upper_y[i]
        ax.annotate("", xy=(upper_x[i+1], upper_y[i+1]),
                    xytext=(upper_x[i], upper_y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0))

    # nightside reconnection
    ax.add_patch(Circle((-22, 0), 0.22, facecolor=GREEN, edgecolor="none"))
    ax.annotate("nightside\nreconnection",
                xy=(-22, 0), xytext=(-22, -4),
                color=GREEN, fontsize=10, family=FONT, ha="center",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8,
                                alpha=0.7))

    # return flow at low latitudes
    lower_x = np.linspace(-22, 6.5, 100)
    lower_y = -2.6 + 0.4 * np.sin(np.pi * (lower_x + 22) / 28.5)
    ax.plot(lower_x, lower_y, color=PURPLE, lw=1.2)
    for tx in np.linspace(0.05, 0.95, 8):
        i = int(tx * 99)
        ax.annotate("", xy=(lower_x[i+1], lower_y[i+1]),
                    xytext=(lower_x[i], lower_y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.0))

    # labels
    ax.text(-9, 4.4, "anti-sunward flow over the polar cap", color=BLUE,
            fontsize=10, family=FONT, ha="center", style="italic")
    ax.text(-9, -3.2, "return flow at lower latitudes", color=PURPLE,
            fontsize=10, family=FONT, ha="center", style="italic")

    # title strip at bottom
    ax.text(-8, -7.5, "THE DUNGEY CYCLE", color=MARQUEE, fontsize=11,
            family=FONT, ha="center", weight="bold")
    ax.text(-8, -8.1, "magnetic flux opens on the day side and closes on the night side",
            color=SECONDARY, fontsize=9, family=FONT, ha="center", style="italic")
    return _save(fig, "s4_dungey.png")


# ---------------------------------------------------------------------------
# S5 OCB topology — closed vs open field lines, with the seam called out
# ---------------------------------------------------------------------------
def ocb_topology():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(-7, 7)
    ax.set_ylim(-3.8, 3.8)

    # Earth (half visible)
    earth = Circle((0, 0), 1.3, facecolor="#1a3050", edgecolor=MARQUEE,
                   linewidth=1.5)
    ax.add_patch(earth)

    # closed field lines (loops)
    for r in (1.7, 2.2, 2.7):
        for sign in (1, -1):
            t = np.linspace(0, np.pi, 200)
            x = r * np.cos(t)
            y = r * np.sin(t) * sign
            ax.plot(x, y, color=BLUE, lw=1.0, alpha=0.7)

    # open field lines (escaping into the lobes)
    for x0 in (-1.0, -0.6, 0.6, 1.0):
        ax.plot([x0, x0 * 4], [1.05 if x0 > 0 else 1.05, 3.5],
                color=GREEN, lw=1.0, alpha=0.85)
        ax.plot([x0, x0 * 4], [-1.05, -3.5],
                color=GREEN, lw=1.0, alpha=0.85)

    # OCB ring (the seam) — annotate as a glowing arc
    for ang in (75, 105, 255, 285):
        wedge = Wedge((0, 0), 1.45, ang - 4, ang + 4, width=0.08,
                      facecolor=AMBER, edgecolor="none")
        ax.add_patch(wedge)

    # OCB label arrows
    ax.annotate("Open–Closed Boundary",
                xy=(0.9, 1.42), xytext=(5.4, 2.5),
                color=AMBER, fontsize=12, family=FONT, ha="center",
                weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.2))

    # legend
    ax.text(-5.4, 2.6, "closed field", color=BLUE, fontsize=11, family=FONT,
            ha="left")
    ax.text(-5.4, 2.0, "open field", color=GREEN, fontsize=11, family=FONT,
            ha="left")
    ax.text(-5.4, 1.4, "the seam", color=AMBER, fontsize=11, family=FONT,
            ha="left", weight="bold")

    return _save(fig, "s5_ocb_topology.png")


# ---------------------------------------------------------------------------
# S11 three paradigms — tile grid
# ---------------------------------------------------------------------------
def three_paradigms():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)

    tiles = [
        ("REGRESSION", "predict MLat\nas a real number", BLUE,
         "Ridge · RandomForest · XGBoost · Stack"),
        ("CLASSIFICATION", "predict a bin\nof MLat", AMBER,
         "binary · 4-bin · 10-bin (equal-frequency)"),
        ("CALIBRATED\nQUANTILE", "predict an 80%\nconfidence ring", GREEN,
         "multi-q XGB · split-conformal · \u03B5 shift"),
    ]
    margin = 0.6
    gap = 0.5
    tile_w = (16 - 2 * margin - 2 * gap) / 3
    tile_h = 6.8
    bottom = (9 - tile_h) / 2 - 0.4

    for i, (head, sub, color, footer) in enumerate(tiles):
        left = margin + i * (tile_w + gap)
        box = FancyBboxPatch((left, bottom), tile_w, tile_h,
                             boxstyle="round,pad=0.03,rounding_size=0.18",
                             facecolor="#0b0b0b", edgecolor=color, linewidth=1.6)
        ax.add_patch(box)
        # accent rule at top
        ax.plot([left + 0.4, left + tile_w - 0.4],
                [bottom + tile_h - 0.55, bottom + tile_h - 0.55],
                color=color, lw=3)
        ax.text(left + tile_w / 2, bottom + tile_h - 1.15, head,
                ha="center", va="top", color=color, family=FONT,
                fontsize=22, weight="bold")
        ax.text(left + tile_w / 2, bottom + tile_h - 2.6, sub,
                ha="center", va="top", color=BODY, family=FONT,
                fontsize=15, style="italic")
        ax.text(left + tile_w / 2, bottom + 0.5, footer,
                ha="center", va="bottom", color=SECONDARY, family=FONT,
                fontsize=11)
    return _save(fig, "s11_three_paradigms.png")


# ---------------------------------------------------------------------------
# S19 residual-XGB schematic
# ---------------------------------------------------------------------------
def residual_schematic():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)

    def box(x, y, w, h, color, label, sub=""):
        b = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.04,rounding_size=0.15",
                           facecolor="#0b0b0b", edgecolor=color, linewidth=1.5)
        ax.add_patch(b)
        ax.text(x + w/2, y + h - 0.55, label, ha="center", va="top",
                color=color, family=FONT, fontsize=18, weight="bold")
        if sub:
            ax.text(x + w/2, y + 0.4, sub, ha="center", va="bottom",
                    color=BODY, family=FONT, fontsize=12)

    box(0.6, 3.6, 3.6, 1.8, BLUE, "Newell coupling",
        "frozen linear baseline")
    box(5.0, 5.4, 3.6, 1.8, AMBER, "OBSERVED OCB",
        "from DMSP precipitation boundary")
    box(5.0, 2.0, 3.6, 1.8, MARQUEE, "RESIDUAL = obs − baseline",
        "what Newell coupling missed")
    box(9.6, 3.6, 3.6, 1.8, PURPLE, "XGBoost",
        "learns only residual\nfrom 79 SW features + UT/DOY")
    box(13.6, 3.6, 1.9, 1.8, GREEN, "PREDICT",
        "Newell + XGB resid.")

    # arrows
    arrows = [(4.2, 4.5, 5.0, 4.5),
              (6.8, 5.4, 6.8, 3.8),
              (6.8, 3.8, 6.8, 3.4),
              (8.6, 2.9, 9.6, 4.0),
              (8.6, 6.3, 13.6, 4.8),
              (13.2, 4.5, 13.6, 4.5)]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.2))

    ax.text(8, 8.3, "RESIDUAL-XGB", color=MARQUEE, fontsize=22, family=FONT,
            ha="center", weight="bold")
    ax.text(8, 7.7, "physics + machine learning, in series",
            color=SECONDARY, fontsize=13, family=FONT, ha="center", style="italic")
    ax.text(8, 0.9, "wins 5 of 6 sectors · −0.10° on dayside_south",
            color=GREEN, fontsize=14, family=FONT, ha="center", weight="bold")

    return _save(fig, "s19_residual_schematic.png")


# ---------------------------------------------------------------------------
# S20 equation — ECPC flux balance
# ---------------------------------------------------------------------------
def ecpc_equation():
    bg = "#0A0A0F"
    body = "#F2F0EC"
    secondary = "#9B9BA8"
    fig = plt.figure(figsize=(18, 6), dpi=200)
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(bg)
    ax.axis("off")
    ax.text(0.5, 0.62,
            r"$\mathcal{L}\;=\;\mathrm{Huber}(y,\hat{y}) \;+\; "
            r"\lambda\cdot\| \dot{\Phi}_{PC}\;-\;(\alpha\,\Phi_{MP}-\beta\,\Phi_{RX})\|^2$",
            ha="center", va="center", fontsize=42, color=body, family=FONT)
    ax.text(0.5, 0.18,
            "ECPC flux-balance loss term  ·  rediscovers Cowley–Lockwood, not assumed",
            ha="center", va="center", fontsize=20, color=secondary, family=FONT,
            style="italic")
    fig.tight_layout()
    return _save(fig, "s20_ecpc_equation.png", facecolor=bg)


def newell_coupling_equation():
    """Newell solar-wind coupling formula for slide 12, cream background."""
    bg = "#F7F4EE"
    ink = "#10101D"
    muted = "#55586D"
    fig = plt.figure(figsize=(18, 6), dpi=200)
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(bg)
    ax.axis("off")
    ax.text(0.5, 0.62,
            r"$\dfrac{d\Phi_{MP}}{dt}\;=\;v^{4/3}\cdot B_T^{2/3}\cdot \sin^{8/3}\!\left(\dfrac{\theta_c}{2}\right)$",
            ha="center", va="center", fontsize=58, color=ink, family=FONT)
    ax.text(0.5, 0.18,
            "Newell coupling  ·  empirical dayside reconnection rate",
            ha="center", va="center", fontsize=20, color=muted, family=FONT,
            style="italic")
    fig.tight_layout()
    return _save(fig, "s12_newell_equation.png", facecolor=bg)


# ---------------------------------------------------------------------------
# S23 Dungey fingerprint — polar dial showing SHAP attribution
# ---------------------------------------------------------------------------
def dungey_fingerprint():
    fig, ax = _cinema_axes(figsize=(14, 9))
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.0, 1.0)

    # polar dial
    outer = Circle((0, 0), 0.9, facecolor="none", edgecolor=SECONDARY, lw=1.0)
    ax.add_patch(outer)

    # dayside (right half) — driven mostly by SW + AE
    day = Wedge((0, 0), 0.88, -90, 90, width=0.15, facecolor=AMBER,
                edgecolor="none", alpha=0.85)
    ax.add_patch(day)
    # nightside (left half) — SW + UT cyclical
    night = Wedge((0, 0), 0.88, 90, 270, width=0.15, facecolor=PURPLE,
                  edgecolor="none", alpha=0.85)
    ax.add_patch(night)

    # earth
    ax.add_patch(Circle((0, 0), 0.18, facecolor="#1a3050", edgecolor=MARQUEE, lw=1.0))

    # MLT clock labels
    for hour, ang in [("12 MLT", 90), ("18 MLT", 180), ("00 MLT", 270), ("06 MLT", 0)]:
        rad = np.radians(ang)
        x, y = 1.05 * np.cos(rad), 1.05 * np.sin(rad)
        ax.text(x, y, hour, color=SECONDARY, fontsize=10, family=FONT,
                ha="center", va="center")

    # dayside annotations
    ax.annotate("DAYSIDE  ·  86–89%\nsolar-wind + AE",
                xy=(0.75, 0), xytext=(1.25, 0.45),
                color=AMBER, fontsize=13, family=FONT, ha="left",
                weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.2))
    ax.annotate("NIGHTSIDE  ·  36–38%\ncyclical UT (Dungey closure)",
                xy=(-0.75, -0.3), xytext=(-1.35, -0.7),
                color=PURPLE, fontsize=13, family=FONT, ha="left",
                weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.2))

    ax.text(0, 0.97, "THE DUNGEY FINGERPRINT", color=MARQUEE, fontsize=14,
            family=FONT, ha="center", weight="bold")
    return _save(fig, "s23_dungey_fingerprint.png")


# ---------------------------------------------------------------------------
# S26 CINEMA placeholder — a stylized constellation diagram
# ---------------------------------------------------------------------------
def cinema_constellation():
    fig, ax = _cinema_axes(figsize=(16, 9))
    ax.set_xlim(-7, 7)
    ax.set_ylim(-4, 4)

    # earth
    earth = Circle((0, 0), 0.7, facecolor="#1a3050", edgecolor=MARQUEE, lw=1.0)
    ax.add_patch(earth)

    # nine CubeSats on three orbital planes
    rng = np.random.default_rng(7)
    plane_angles = [0.0, np.pi/3, -np.pi/3]
    colors = [BLUE, AMBER, GREEN]
    for i, (theta_off, color) in enumerate(zip(plane_angles, colors)):
        t = np.linspace(0, 2*np.pi, 200)
        rx, ry = 3.0 + i*0.4, 1.8 + i*0.2
        x = rx * np.cos(t) * np.cos(theta_off) - ry * np.sin(t) * np.sin(theta_off)
        y = rx * np.cos(t) * np.sin(theta_off) + ry * np.sin(t) * np.cos(theta_off)
        ax.plot(x, y, color=color, lw=0.6, alpha=0.6)
        # three satellites per plane
        for s in (0.2, 0.55, 0.85):
            xs = rx * np.cos(2*np.pi*s) * np.cos(theta_off) - ry * np.sin(2*np.pi*s) * np.sin(theta_off)
            ys = rx * np.cos(2*np.pi*s) * np.sin(theta_off) + ry * np.sin(2*np.pi*s) * np.cos(theta_off)
            ax.scatter([xs], [ys], s=180, color=color, edgecolor=BODY,
                       linewidth=1.0, zorder=5)

    ax.text(0, 3.5, "A NINE-CUBESAT CONSTELLATION",
            color=MARQUEE, fontsize=15, family=FONT, ha="center", weight="bold")
    ax.text(0, -3.5,
            "future work · the same CINEMA my advisor is building",
            color=SECONDARY, fontsize=12, family=FONT, ha="center", style="italic")
    return _save(fig, "s26_cinema_constellation.png")


# ---------------------------------------------------------------------------
# S17 conformal epsilon table (rendered as an image so we can morph it cleanly)
# ---------------------------------------------------------------------------
def conformal_table():
    fig, ax = _cinema_axes(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)

    rows = [
        ("dayside_north", "2.57", "0.752", "0.186", "0.785"),
        ("dayside_south", "3.36", "0.729", "0.376", "0.786"),
        ("global_north",  "3.59", "0.764", "0.229", "0.790"),
        ("global_south",  "4.33", "0.761", "0.169", "0.783"),
        ("nightside_north","4.83", "0.732", "0.850", "0.809"),
        ("nightside_south","4.72", "0.769", "0.369", "0.817"),
    ]
    headers = ["SECTOR", "RMSE °", "RAW 80%", "ε  (°)", "CAL 80%"]
    col_x = [0.4, 5.6, 7.6, 9.6, 11.6]
    col_w = [5.0, 1.8, 1.8, 1.8, 1.8]

    # header row
    y_top = 7.0
    for i, (h, x, w) in enumerate(zip(headers, col_x, col_w)):
        ax.text(x + w/2, y_top, h, ha="center", va="center", color=MARQUEE,
                fontsize=14, family=FONT, weight="bold")
    ax.plot([0.3, 13.7], [y_top - 0.35, y_top - 0.35], color=SECONDARY,
            lw=0.6, alpha=0.5)

    for r, row in enumerate(rows):
        y = y_top - 0.9 - r * 0.85
        for i, (val, x, w) in enumerate(zip(row, col_x, col_w)):
            color = BODY
            if i == 0:
                color = MARQUEE
            elif i == 4:
                color = GREEN
            ax.text(x + w/2, y, val, ha="center", va="center", color=color,
                    fontsize=16, family=FONT,
                    weight="bold" if i == 4 else "normal")

    ax.text(7, 0.3, "EMPIRICAL 80 % COVERAGE  ·  ±0.02 IN EVERY SECTOR",
            color=GREEN, fontsize=14, family=FONT, ha="center", weight="bold")
    return _save(fig, "s17_conformal_table.png")


# ---------------------------------------------------------------------------
# Generate everything
# ---------------------------------------------------------------------------
def generate_all():
    paths = {
        "terrella": terrella(),
        "magnetosphere": magnetosphere(),
        "dungey": dungey_cycle(),
        "ocb_topology": ocb_topology(),
        "three_paradigms": three_paradigms(),
        "residual_schematic": residual_schematic(),
        "ecpc_equation": ecpc_equation(),
        "newell_equation": newell_coupling_equation(),
        "dungey_fingerprint": dungey_fingerprint(),
        "cinema": cinema_constellation(),
        "conformal_table": conformal_table(),
    }
    for k, p in paths.items():
        print(f"  ✓ {k:24s}  →  {p.relative_to(ASSETS.parent.parent)}")
    return paths


if __name__ == "__main__":
    generate_all()
