"""Master builder for Arnav Singh's thesis-defense deck.

Usage:
    cd defense
    .venv/bin/python build_defense.py            # emits defense.pptx
    .venv/bin/python build_defense.py --no-post  # skip post-processing

The deck is a five-act cinematic-editorial narrative around the
Open–Closed Boundary thesis, designed as a single source of truth shared
with the matplotlib preview renderer (build/preview.py) so visual QA can
happen without opening PowerPoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.enum.text import PP_ALIGN

# repo-relative imports
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from build import palette as pal              # noqa: E402
from build import shapes                       # noqa: E402
from build import citations                    # noqa: E402
from build import assets as procedural         # noqa: E402
from build import qr as qrcodes                # noqa: E402


# ---------------------------------------------------------------------------
# Asset paths
# ---------------------------------------------------------------------------
ASSET_DIR = HERE / "assets" / "generated"
CURATED_DIR = HERE / "assets" / "curated"
CINEMA_DIR = HERE / "assets" / "cinema_clips"
THESIS_FIG_DIR = ROOT / "outputs" / "figures" / "thesis"


def fig(name: str) -> Path:
    p = THESIS_FIG_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Thesis figure missing: {p}")
    return p


def gen(name: str) -> Path:
    p = ASSET_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"Procedural asset missing: {p}\nRun: python -m build.assets")
    return p


def curated(name: str) -> Path:
    p = CURATED_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Curated asset missing: {p}")
    return p


def cinema(name: str) -> Path:
    p = CINEMA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Cinema clip missing: {p}")
    return p


# ---------------------------------------------------------------------------
# Slide budget. The page footer reads "page / TOTAL_VISIBLE" where the count
# advances across visible slides only. Reserves are hidden from the linear
# flow and addressed by hyperlink.
# ---------------------------------------------------------------------------
TOTAL_VISIBLE = 32


# Convenience constants
W = pal.SLIDE_WIDTH_EMU
H = pal.SLIDE_HEIGHT_EMU


# ===========================================================================
# Per-slide builders
# ===========================================================================

# ------------------------- Act I — Stakes & Physics -------------------------

def build_s01_cold_open(prs):
    """Full-bleed aurora hero photograph + editorial title overlay."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.full_bleed_image(slide, image_path=curated("aurora_iss.jpg"),
                             dim_overlay=True)
    # title overlay (left-aligned editorial slab) — three short lines so the
    # hero ranges read as a magazine slug, not as one long line.
    shapes.add_text(slide,
                    left=Emu(1_600_000), top=Emu(H // 2 - 3_100_000),
                    width=Emu(W - 3_200_000), height=Emu(6_400_000),
                    text=["Where the",
                          "magnetosphere",
                          "meets the sky."],
                    font=pal.FONT_DISPLAY, size=pal.SIZE_DISPLAY,
                    color=pal.TEXT_WARM, line_spacing=1.0,
                    tracking=-40, italic=False)
    shapes.add_text(slide,
                    left=Emu(1_600_000), top=Emu(H // 2 + 3_400_000),
                    width=Emu(W - 3_200_000), height=Emu(700_000),
                    text="A Senior Thesis Defense.".upper(),
                    font=pal.FONT_UI, size=pal.SIZE_CAPTION,
                    color=pal.AURORA_TEAL, tracking=1100, bold=True)
    shapes.add_text(slide,
                    left=Emu(1_600_000), top=Emu(H - 1_300_000),
                    width=Emu(W - 3_200_000), height=Emu(700_000),
                    text="ARNAV SINGH  ·  DARTMOUTH PHYSICS  ·  2026",
                    font=pal.FONT_UI, size=pal.SIZE_CAPTION,
                    color=pal.TEXT_MUTED, tracking=900, bold=True)
    shapes.set_creation_id(slide, "S01_cold_open")
    return slide


def build_s02_stakes(prs):
    """When the boundary moves, lights go out — GIC + grid imagery."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Stakes",
                   section="01  the question",
                   page_no=1, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title=["When the boundary moves,", "lights go out."],
                       mode="dark")
    # Two-column layout: text left, image right
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(4_500_000),
                    width=Emu(pal.col_w(6)), height=Emu(7_400_000),
                    text=[
                        "On March 13, 1989, the Hydro-Québec grid collapsed in 92 seconds.",
                        "",
                        "Six million people lost power.",
                        "Transformers melted. Forecasts had no time to act.",
                        "",
                        "The trigger sat 65,000 km overhead — a southward turn in the solar wind that pushed Earth's open-closed boundary equatorward by 8°.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_WARM, line_spacing=1.4)
    # transmission lines image right side
    shapes.add_image(slide,
                     path=curated("transmission_lines.jpg"),
                     left=Emu(pal.col_x(7, 12)),
                     top=Emu(4_500_000),
                     width=Emu(pal.col_w(5, 12)),
                     height=Emu(7_000_000))
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S02_stakes"))
    shapes.set_creation_id(slide, "S02_stakes")
    return slide


def build_s03_magnetosphere(prs):
    """Magnetosphere overview — full-bleed cinema poster + caption."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Physics",
                   section="02  the question",
                   page_no=2, total=TOTAL_VISIBLE)

    # Hero image — push image down to leave a clean band for the title.
    shapes.add_image(slide,
                     path=cinema("magnetosphere_clean.jpg"),
                     left=Emu(0), top=Emu(3_600_000),
                     width=Emu(W), height=Emu(7_400_000))

    # Editorial title block, sized to fit one line at SIZE_HEAD.
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(1_200_000),
                    width=Emu(W - 2 * pal.MARGIN_X.emu),
                    height=Emu(2_200_000),
                    text="A magnetic cavity, blown into the solar wind.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_HEAD,
                    color=pal.TEXT_WARM, italic=False, tracking=-25)
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(H - 2_100_000),
                    width=Emu(W - 2 * pal.MARGIN_X.emu),
                    height=Emu(900_000),
                    text="Field lines closed on the dayside, dragged open into a comet-like tail behind us.",
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_MUTED, italic=True, line_spacing=1.4)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S03_magnetosphere"))
    shapes.set_creation_id(slide, "S03_magnetosphere")
    return slide


def build_s04_dungey(prs):
    """The Dungey cycle — embedded reconnection clip."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Physics",
                   section="03  the question",
                   page_no=3, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="The Dungey cycle.",
                       eyebrow="How the system breathes",
                       headline="open · thread · close · return",
                       mode="dark")
    # embed the cinema clip
    try:
        slide.shapes.add_movie(
            str(cinema("dungey_reconnection.mp4")),
            left=Emu(pal.col_x(0, 12)),
            top=Emu(3_300_000),
            width=Emu(pal.col_w(12, 12)),
            height=Emu(8_000_000),
            poster_frame_image=str(cinema("magnetosphere_aurora_clean.jpg")),
            mime_type="video/mp4",
        )
    except Exception as e:
        # fallback: still poster only
        print(f"  ! video embed failed on S4, using poster instead: {e}")
        shapes.add_image(slide,
                         path=cinema("magnetosphere_aurora_clean.jpg"),
                         left=Emu(pal.col_x(0, 12)),
                         top=Emu(3_300_000),
                         width=Emu(pal.col_w(12, 12)))
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S04_dungey"))
    shapes.set_creation_id(slide, "S04_dungey")
    return slide


def build_s05_ocb_definition(prs):
    """The open-closed boundary — schematic of poleward auroral oval edge."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Physics",
                   section="04  the question",
                   page_no=4, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="The open–closed boundary.",
                       eyebrow="A topological seam",
                       headline="open / closed duality",
                       mode="dark")
    # Use the existing s5_ocb_topology procedural asset
    pic = shapes.add_image(slide,
                            path=gen("s5_ocb_topology.png"),
                            left=Emu(pal.col_x(0)),
                            top=Emu(3_200_000),
                            width=Emu(pal.col_w(7)))
    # caption to the right
    shapes.add_text(slide,
                    left=Emu(pal.col_x(8, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(4, 12)),
                    height=Emu(7_400_000),
                    text=[
                        ("The OCB encloses the polar cap — the patch of magnetic field "
                          "that is currently splayed open to the Sun."),
                        "",
                        ("Its latitude is a real-time thermometer for how stressed the "
                          "magnetosphere is."),
                        "",
                        "Move it by 5°, and the auroral oval, the cusps, and the field-aligned currents move too.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.TEXT_WARM, line_spacing=1.4)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S05_ocb_definition"))
    shapes.set_creation_id(slide, "S05_ocb_definition")
    return slide


def build_s06_why_predict(prs):
    """Why predict the OCB — ECPC paradigm + memory hook."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Stakes",
                   section="05  the question",
                   page_no=5, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Why predict it.",
                       eyebrow="The ECPC paradigm",
                       mode="dark")
    shapes.column_stack(slide, top=3_500_000, mode="dark",
                         items=[
                             ("The grid",
                              ["Operators need the boundary 60 minutes ahead.",
                               "Today's forecasts deliver minutes — at best."]),
                             ("The cap memory",
                              ["Open flux Φ_OC is a state variable.",
                               "It integrates Sun-Earth coupling over hours.",
                               "Memory ≠ instantaneous response."]),
                             ("The window",
                              ["33 years of DMSP boundary crossings.",
                               "One million labeled events.",
                               "Enough for a model."]),
                         ])
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S06_why_predict"))
    shapes.set_creation_id(slide, "S06_why_predict")
    return slide


def build_s07_measurement(prs):
    """Four current measurement methods — 2x2 grid + auroral mosaic still."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act I  ·  Physics",
                   section="06  the question",
                   page_no=6, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="How we measure it, today.",
                       eyebrow="Four instruments, four answers",
                       mode="dark")
    # Four cards in a 2×2 grid
    methods = [
        ("DMSP·SSJ", "Energetic particles flag the latitude where the field flips open.",
          "single-pass · sun-synchronous"),
        ("SuperDARN", "HF radar maps convection flows in the polar cap.",
          "low duty cycle · no nightside"),
        ("FUV imagers", "Auroral oval emission traces the boundary directly.",
          "needs darkness · weather-limited"),
        ("AMPERE", "Iridium-derived field-aligned currents enclose the cap.",
          "global · 10-min cadence"),
    ]
    g = pal.GUTTER.emu
    card_w = (pal.BODY_WIDTH_EMU - g) // 2
    card_h = 3_600_000
    top0 = 3_400_000
    accent_colors = (pal.AURORA_TEAL, pal.AURORA_CYAN,
                     pal.AURORA_VIO, pal.CORAL_SOFT)
    for idx, (name, body, sub) in enumerate(methods):
        r, c = divmod(idx, 2)
        left = pal.MARGIN_X.emu + c * (card_w + g)
        top = top0 + r * (card_h + 600_000)
        accent = accent_colors[idx]
        shapes.add_rect(slide, left=Emu(left), top=Emu(top),
                         width=Emu(card_w), height=Emu(card_h),
                         fill=pal.SURFACE_1)
        shapes.add_rect(slide, left=Emu(left), top=Emu(top),
                         width=Emu(40_000), height=Emu(card_h),
                         fill=accent)
        shapes.add_text(slide,
                         left=Emu(left + 420_000), top=Emu(top + 320_000),
                         width=Emu(card_w - 700_000), height=Emu(700_000),
                         text=name.upper(),
                         font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                         color=accent, tracking=900, bold=True)
        shapes.add_text(slide,
                         left=Emu(left + 420_000), top=Emu(top + 1_100_000),
                         width=Emu(card_w - 700_000), height=Emu(1_800_000),
                         text=body,
                         font=pal.FONT_DISPLAY, size=pal.SIZE_BODY,
                         color=pal.TEXT_WARM, line_spacing=1.3)
        shapes.add_text(slide,
                         left=Emu(left + 420_000),
                         top=Emu(top + card_h - 750_000),
                         width=Emu(card_w - 700_000), height=Emu(500_000),
                         text=sub.upper(),
                         font=pal.FONT_MONO, size=pal.SIZE_FOOTNOTE,
                         color=pal.TEXT_DIM, tracking=400)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S07_measurement"))
    shapes.set_creation_id(slide, "S07_measurement")
    return slide


# ------------------------- Act II — Data & Framing --------------------------

def build_s08_dmsp(prs):
    """Three decades of DMSP — stat slide with hero metrics."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act II  ·  Data",
                   section="07  the corpus",
                   page_no=7, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Three decades on orbit.",
                       eyebrow="DMSP boundary crossings, 1983–2012",
                       mode="dark")
    shapes.metric_strip(slide, top=4_400_000, mode="dark", metrics=[
        {"value": "16", "label": "DMSP satellites"},
        {"value": "1.21M", "label": "raw crossings"},
        {"value": "910K", "label": "OMNI-matched"},
        {"value": "33", "label": "years"},
    ])
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(9_900_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(1_400_000),
                    text="Particle precipitation cuts identified by Sotirelis & Newell, archived at NOAA NCEI.",
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_MUTED, italic=True, align=PP_ALIGN.CENTER)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S08_dmsp"))
    shapes.set_creation_id(slide, "S08_dmsp")
    return slide


def build_s09_data_biases(prs):
    """The shape of the dataset — bimodal MLT + hemispheric coverage."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act II  ·  Data",
                   section="08  research mode",
                   page_no=8, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="The biases hiding in the data.",
                       eyebrow="Why per-sector models matter",
                       mode="light")
    # two figures side-by-side
    left_col = pal.col_x(0, 12)
    right_col = pal.col_x(6, 12)
    fig_w = pal.col_w(6, 12)
    shapes.add_image(slide,
                     path=fig("fig_polar_mlt_maglat_density.png"),
                     left=Emu(left_col), top=Emu(3_100_000),
                     width=Emu(fig_w))
    shapes.add_image(slide,
                     path=fig("fig_mlt_histogram.png"),
                     left=Emu(right_col), top=Emu(3_100_000),
                     width=Emu(fig_w))
    shapes.add_text(slide,
                    left=Emu(left_col), top=Emu(H - 1_900_000),
                    width=Emu(fig_w), height=Emu(700_000),
                    text="Polar sampling — sun-sync orbits leave gaps in MLT.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.add_text(slide,
                    left=Emu(right_col), top=Emu(H - 1_900_000),
                    width=Emu(fig_w), height=Emu(700_000),
                    text="MLT histogram — two peaks at 07:30 and 17:00.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S09_data_biases"))
    shapes.set_creation_id(slide, "S09_data_biases")
    return slide


def build_s10_eight_sectors(prs):
    """Eight sectors, eight models — polar-wheel layout."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act II  ·  Data",
                   section="09  the corpus",
                   page_no=9, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Eight sectors, eight models.",
                       eyebrow="Why a single global fit fails",
                       headline="4 MLT × 2 hemispheres",
                       mode="dark")
    # Use a slot of column_stack to lay out the six sectors
    sectors = [
        ("Day  N", "Cusp-driven · MLT 09–15"),
        ("Dusk  N", "Convection driven · MLT 15–21"),
        ("Night  N", "Substorm-coupled · MLT 21–03"),
        ("Day  S", "Cusp-driven · MLT 09–15"),
        ("Dusk  S", "Convection driven · MLT 15–21"),
        ("Night  S", "Substorm-coupled · MLT 21–03"),
    ]
    # 3 columns × 2 rows of cards
    g = pal.GUTTER.emu
    card_w = (pal.BODY_WIDTH_EMU - 2 * g) // 3
    card_h = 3_200_000
    top0 = 3_400_000
    for idx, (name, sub) in enumerate(sectors):
        r, c = divmod(idx, 3)
        left = pal.MARGIN_X.emu + c * (card_w + g)
        top = top0 + r * (card_h + 600_000)
        accent = (pal.AURORA_TEAL, pal.AURORA_CYAN, pal.AURORA_VIO)[c]
        shapes.add_rect(slide, left=Emu(left), top=Emu(top),
                         width=Emu(card_w), height=Emu(20_000), fill=accent)
        shapes.add_text(slide,
                         left=Emu(left), top=Emu(top + 200_000),
                         width=Emu(card_w), height=Emu(1_100_000),
                         text=name.upper(),
                         font=pal.FONT_UI, size=pal.SIZE_SUBHEAD,
                         color=accent, tracking=300, bold=True)
        shapes.add_text(slide,
                         left=Emu(left), top=Emu(top + 1_300_000),
                         width=Emu(card_w), height=Emu(1_700_000),
                         text=sub,
                         font=pal.FONT_BODY, size=pal.SIZE_BODY,
                         color=pal.TEXT_MUTED, line_spacing=1.35)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S10_eight_sectors"))
    shapes.set_creation_id(slide, "S10_eight_sectors")
    return slide


def build_s11_omni_drivers(prs):
    """Solar wind drivers from OMNI."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act II  ·  Drivers",
                   section="10  the corpus",
                   page_no=10, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="The drivers, upstream.",
                       eyebrow="OMNI, 5-minute cadence",
                       mode="dark")
    # 4-up driver tiles — values auto-scale to fit four columns.
    shapes.driver_strip(slide, top=3_800_000, mode="dark", drivers=[
        {"name": "Bz", "value": "−4.2",
          "unit": "nT (southward)", "color": pal.BZ_TEAL},
        {"name": "Newell coupling", "value": "6,950",
          "unit": "m/s · nT^(2/3)", "color": pal.NEWELL},
        {"name": "AE", "value": "491",
          "unit": "nT", "color": pal.AE_RED},
        {"name": "Dynamic P", "value": "4.1",
          "unit": "nPa", "color": pal.MLT_VIOLET},
    ])
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(9_800_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(1_400_000),
                    text="Four scalars that, between them, explain 86–89% of dayside boundary variance.",
                    font=pal.FONT_BODY, size=pal.SIZE_SUBHEAD,
                    color=pal.TEXT_MUTED, italic=True, align=PP_ALIGN.CENTER,
                    line_spacing=1.3)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S11_omni_drivers"))
    shapes.set_creation_id(slide, "S11_omni_drivers")
    return slide


def build_s12_features(prs):
    """Physics-informed feature engineering — Newell coupling math."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act II  ·  Features",
                   section="11  research mode",
                   page_no=11, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Physics-informed features.",
                       eyebrow="Newell coupling, clock angle, lags",
                       mode="light")
    # Equation as an image (LaTeX-typeset via matplotlib mathtext) — Fraunces
    # cannot render the Greek glyphs, so we ship a rendered PNG.
    eq = gen("s12_newell_equation.png")
    shapes.add_image(slide,
                     path=eq,
                     left=Emu(pal.col_x(2, 12)),
                     top=Emu(3_400_000),
                     width=Emu(pal.col_w(8, 12)))
    # Three-column gloss (sits below the equation image with breathing room).
    shapes.column_stack(slide, top=8_600_000, mode="light",
                         heading_color=pal.AURORA_CYAN, items=[
                             ("Newell coupling",
                              ["Empirical merging rate.",
                               "Single scalar, dayside reconnection."]),
                             ("Clock angle",
                              ["IMF orientation in the plane.",
                               "Drives the trigonometric term."]),
                             ("1-h lagged drivers",
                              ["Open flux integrates upstream history.",
                               "Memory is not instantaneous response."]),
                         ])
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S12_features"))
    shapes.set_creation_id(slide, "S12_features")
    return slide


# ------------------------- Intermission — Audience ---------------------------

def build_s13_3b1b_nn(prs):
    """Hyperlinked 3Blue1Brown neural-net primer."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Intermission",
                   section="12  for the non-specialist",
                   page_no=12, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="A 90-second primer.",
                       eyebrow="What is a neural network?",
                       headline="click to play",
                       mode="dark")
    shapes.video_placeholder(slide,
                              label="But what is a neural network?",
                              time_window="3:30 – 5:00",
                              tag="3Blue1Brown",
                              mode="dark")
    shapes.set_creation_id(slide, "S13_3b1b_nn")
    return slide


def build_s14_poll(prs):
    """Audience poll — you try first."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Intermission",
                   section="13  audience",
                   page_no=13, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="You try first.",
                       eyebrow="Given these drivers, where is the boundary?",
                       headline="60 seconds",
                       mode="light")
    shapes.driver_strip(slide, top=3_800_000, mode="light", drivers=[
        {"name": "Newell", "value": "6,950",
          "unit": "m/s · nT^(2/3)", "color": pal.NEWELL},
        {"name": "Bz", "value": "−3.0",
          "unit": "nT", "color": pal.BZ_TEAL},
        {"name": "AE", "value": "491",
          "unit": "nT", "color": pal.AE_RED},
        {"name": "MLT", "value": "13.7",
          "unit": "h", "color": pal.MLT_VIOLET},
    ])
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(9_700_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(900_000),
                    text="slido.com  ·  code  OCB-26",
                    font=pal.FONT_MONO, size=pal.SIZE_HEAD,
                    color=pal.AURORA_CYAN, align=PP_ALIGN.CENTER)
    qr = ASSET_DIR / "qr_slido.png"
    if qr.exists():
        shapes.qr_block(slide, qr_path=qr, top=Emu(10_800_000),
                          size=Emu(1_700_000), mode="light")
    shapes.set_creation_id(slide, "S14_poll")
    return slide


# ------------------------- Act III — Methodology ----------------------------

def build_s15_three_paradigms(prs):
    """Regression / Classification / Quantile+Conformal."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act III  ·  Method",
                   section="14  the model",
                   page_no=14, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Three complementary paradigms.",
                       eyebrow="One physics question, three ways to ask it",
                       mode="dark")
    shapes.column_stack(slide, top=3_400_000, mode="dark",
                         heading_color=pal.AURORA_TEAL, items=[
                             ("Regression",
                              ["XGBoost predicts MLat directly.",
                               "RMSE.",
                               "Best when the audience wants one number."]),
                             ("Classification",
                              ["Discretise MLat into bins.",
                               "Accuracy + balanced accuracy.",
                               "Useful for triage; saturates at coarse bins."]),
                             ("Quantile + conformal",
                              ["Predict 10th, 50th, 90th percentiles.",
                               "Split-conformal calibration.",
                               "Honest 80% coverage."]),
                         ])
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S15_three_paradigms"))
    shapes.set_creation_id(slide, "S15_three_paradigms")
    return slide


def build_s16_xgboost_quantile(prs):
    """XGBoost + pinball loss."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act III  ·  Method",
                   section="15  research mode",
                   page_no=15, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="XGBoost, quantile pinball.",
                       eyebrow="Why gradient-boosted trees won",
                       mode="light")
    shapes.fit_image(slide, path=fig("fig_sector_rmse_bar.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_300_000),
                      max_width=Emu(pal.col_w(8, 12)),
                      max_height=Emu(7_400_000))
    # Side caption
    shapes.add_text(slide,
                    left=Emu(pal.col_x(9, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(3, 12)),
                    height=Emu(7_400_000),
                    text=[
                        "Eight sectors,",
                        "five candidate models,",
                        "one ensemble.",
                        "",
                        "ResXGB wins 5 of 6.",
                        "Stacking ties or improves it on the sixth.",
                    ],
                    font=pal.FONT_DISPLAY, size=pal.SIZE_LARGE_BODY,
                    color=pal.INK, italic=True, line_spacing=1.4)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S16_xgboost_quantile"))
    shapes.set_creation_id(slide, "S16_xgboost_quantile")
    return slide


def build_s17_conformal(prs):
    """Split-conformal calibration — coverage histogram + hero callout."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act III  ·  Method",
                   section="16  research mode",
                   page_no=16, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Split-conformal calibration.",
                       eyebrow="Distribution-free, finite-sample",
                       mode="light")
    shapes.fit_image(slide, path=gen("s17_conformal_table.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_400_000),
                      max_width=Emu(pal.col_w(7, 12)),
                      max_height=Emu(7_400_000))
    # Hero callout to the right
    shapes.add_text(slide,
                    left=Emu(pal.col_x(8, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(4, 12)),
                    height=Emu(2_400_000),
                    text="80%",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_MEGA,
                    color=pal.CORAL_HOT, line_spacing=0.9, tracking=-150)
    shapes.add_text(slide,
                    left=Emu(pal.col_x(8, 12)),
                    top=Emu(7_400_000),
                    width=Emu(pal.col_w(4, 12)),
                    height=Emu(700_000),
                    text="EMPIRICAL COVERAGE",
                    font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                    color=pal.INK_MUTED, tracking=900, bold=True)
    # Inter (not Fraunces) so the Greek alpha glyph renders.
    shapes.add_text(slide,
                    left=Emu(pal.col_x(8, 12)),
                    top=Emu(8_300_000),
                    width=Emu(pal.col_w(4, 12)),
                    height=Emu(2_400_000),
                    text=[
                        "at α = 0.20,",
                        "± 0.02 across all sectors.",
                        "",
                        "What an operator actually needs.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.INK, italic=True, line_spacing=1.4)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S17_conformal"))
    shapes.set_creation_id(slide, "S17_conformal")
    return slide


def build_s18_piml_residual(prs):
    """Physics-informed ML — ECPC flux-balance residual."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act III  ·  Novelty",
                   section="17  the contribution",
                   page_no=17, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Physics-informed ML.",
                       eyebrow="ECPC flux balance as a loss term",
                       headline="α ≈ +1.8   ·   β ≈ 0",
                       mode="dark")
    # Equation image (matplotlib mathtext rendered with proper Greek glyphs).
    shapes.add_image(slide,
                     path=gen("s20_ecpc_equation.png"),
                     left=Emu(pal.col_x(2, 12)),
                     top=Emu(3_500_000),
                     width=Emu(pal.col_w(8, 12)))
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(9_600_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(2_900_000),
                    text=[
                        "We don't just fit MLat — we force the network to obey "
                        "the Cowley–Lockwood polar-cap flux balance.",
                        "",
                        "The textbook equation is rediscovered, not assumed.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.TEXT_MUTED, line_spacing=1.4, italic=True,
                    align=PP_ALIGN.CENTER)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S18_piml_residual"))
    shapes.set_creation_id(slide, "S18_piml_residual")
    return slide


# ------------------------- Act IV — Results ---------------------------------

def build_s19_headline(prs):
    """The headline — mega 2.54° metric."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act IV  ·  Results",
                   section="18  the answer",
                   page_no=18, total=TOTAL_VISIBLE)
    shapes.metric_hero(slide,
                        value="2.54°",
                        label="best-case RMSE  ·  MLat",
                        color=pal.CORAL_HOT, mode="dark",
                        support_lines=[
                            "Residual-XGB, dayside_north.",
                            "33 years · 910k boundaries · 8 sectors.",
                        ])
    shapes.set_creation_id(slide, "S19_headline")
    return slide


def build_s20_residuals(prs):
    """Residual diagnostics — residual-vs-prediction + QQ."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act IV  ·  Diagnostics",
                   section="19  research mode",
                   page_no=19, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="What the residuals say.",
                       eyebrow="No systematic miss, Gaussian-ish tails",
                       mode="light")
    shapes.fit_image(slide, path=fig("fig_residual_vs_newell_dayside_north.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_200_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_400_000))
    shapes.fit_image(slide, path=fig("fig_residual_vs_newell_nightside_north.png"),
                      left=Emu(pal.col_x(6, 12)),
                      top=Emu(3_200_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_400_000))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(0, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Dayside_north residuals — centered at zero, σ ≈ 2.5°.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.add_text(slide,
                    left=Emu(pal.col_x(6, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Nightside_north — wider tail; MLT memory recovers some of it.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S20_residuals"))
    shapes.set_creation_id(slide, "S20_residuals")
    return slide


def build_s21_classification(prs):
    """Why binary classification saturates."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act IV  ·  Reconciliation",
                   section="20  research mode",
                   page_no=20, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title='Why "80% accurate" is a lie.',
                       eyebrow="The reconciliation finding",
                       headline="0.80  →  0.51  →  0.26",
                       mode="light")
    shapes.fit_image(slide, path=fig("fig_classification_binning_comparison.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_400_000),
                      max_width=Emu(pal.col_w(8, 12)),
                      max_height=Emu(7_400_000))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(9, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(3, 12)),
                    height=Emu(7_400_000),
                    text=[
                        "Binary accuracy is a coordinate trick.",
                        "",
                        "Increase the number of bins and accuracy collapses.",
                        "",
                        "The boundary is continuous. Discretising it costs information — and the apparent saturation is not skill, it's the rounding.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.INK, line_spacing=1.4, italic=False)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S21_classification"))
    shapes.set_creation_id(slide, "S21_classification")
    return slide


def build_s22_shap(prs):
    """SHAP feature importance."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act IV  ·  Attribution",
                   section="21  research mode",
                   page_no=21, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Who does the work.",
                       eyebrow="SHAP attribution",
                       headline="day ≠ night",
                       mode="light")
    shapes.fit_image(slide, path=fig("fig_feature_importance_panel.png"),
                      left=pal.MARGIN_X,
                      top=Emu(3_200_000),
                      max_width=Emu(pal.BODY_WIDTH_EMU),
                      max_height=Emu(7_400_000))
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(H - 1_900_000),
                    width=Emu(pal.BODY_WIDTH_EMU), height=Emu(700_000),
                    text="86–89% of dayside variance comes from solar-wind + AE  ·  36–38% of southern nightside variance comes from cyclical UT (memory).",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True, align=PP_ALIGN.CENTER)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S22_shap"))
    shapes.set_creation_id(slide, "S22_shap")
    return slide


def build_s23_global_maps(prs):
    """Global OCB maps overlaid on a polar projection."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.chrome(slide, mode="light", eyebrow="Act IV  ·  Maps",
                   section="22  research mode",
                   page_no=22, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="The boundary, as a ring.",
                       eyebrow="Predicted polar projection",
                       mode="light")
    # Two polar maps side-by-side, fit-cropped so legends + caption stay in.
    shapes.fit_image(slide, path=fig("polar_ocb_continuous_north_moderate.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_100_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_200_000))
    shapes.fit_image(slide, path=fig("polar_ocb_continuous_south_moderate.png"),
                      left=Emu(pal.col_x(6, 12)),
                      top=Emu(3_100_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_200_000))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(0, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Northern hemisphere — moderate storm conditions.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.add_text(slide,
                    left=Emu(pal.col_x(6, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Southern hemisphere — same conditions, stitched.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.INK_MUTED, italic=True)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("S23_global_maps"))
    shapes.set_creation_id(slide, "S23_global_maps")
    return slide


def build_s24_storm(prs):
    """Storm-stratified performance."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act IV  ·  Stress test",
                   section="23  storms",
                   page_no=23, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Under stress.",
                       eyebrow="Storm-stratified RMSE",
                       headline="< 3% strong-storm minutes",
                       mode="dark")
    # Two figures matched in box for visual rhythm.
    shapes.fit_image(slide, path=fig("fig_storm_overlay_dayside_north.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_100_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_200_000))
    shapes.fit_image(slide, path=fig("fig_storm_hexbin_nightside_north.png"),
                      left=Emu(pal.col_x(6, 12)),
                      top=Emu(3_100_000),
                      max_width=Emu(pal.col_w(6, 12)),
                      max_height=Emu(7_200_000))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(0, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Dayside_north — tracks moderate storms cleanly.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.TEXT_MUTED, italic=True)
    shapes.add_text(slide,
                    left=Emu(pal.col_x(6, 12)),
                    top=Emu(H - 1_900_000),
                    width=Emu(pal.col_w(6, 12)),
                    height=Emu(700_000),
                    text="Nightside_north — strong-storm tail thins the sample.",
                    font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                    color=pal.TEXT_MUTED, italic=True)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S24_storm"))
    shapes.set_creation_id(slide, "S24_storm")
    return slide


def build_s25_dayside_nightside(prs):
    """Day/night driver dichotomy — the Dungey fingerprint."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act IV  ·  Fingerprint",
                   section="24  physics rediscovered",
                   page_no=24, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Day is driven. Night remembers.",
                       eyebrow="The Dungey fingerprint, recovered from SHAP",
                       mode="dark")
    shapes.add_image(slide,
                     path=gen("s23_dungey_fingerprint.png"),
                     left=Emu(pal.col_x(0, 12)),
                     top=Emu(3_100_000),
                     width=Emu(pal.col_w(7, 12)))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(8, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(4, 12)),
                    height=Emu(7_400_000),
                    text=[
                        "Dayside.",
                        "86–89% of variance is Newell + AE — instantaneous coupling.",
                        "",
                        "Nightside.",
                        "36–38% is cyclical UT plus lagged AR-OCB — integrated history.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.TEXT_WARM, italic=False, line_spacing=1.45)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S25_dayside_nightside"))
    shapes.set_creation_id(slide, "S25_dayside_nightside")
    return slide


# ------------------------- Act V — Demo, Implications, Close ----------------

def build_s26_3b1b_grad(prs):
    """Hyperlinked 3Blue1Brown gradient descent clip."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act V  ·  Method, again",
                   section="25  for the non-specialist",
                   page_no=25, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="How they learn.",
                       eyebrow="Gradient descent in 60 seconds",
                       headline="click to play",
                       mode="dark")
    shapes.video_placeholder(slide,
                              label="Gradient descent",
                              time_window="0:50 – 1:50",
                              tag="3Blue1Brown",
                              mode="dark")
    shapes.set_creation_id(slide, "S26_3b1b_grad")
    return slide


def build_s27_demo(prs):
    """Live demo slide."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act V  ·  Demo",
                   section="26  audience",
                   page_no=26, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="Try it yourself.",
                       eyebrow="Slide the dials, watch the boundary move",
                       headline="any phone",
                       mode="dark")
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(3_600_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(3_600_000),
                    text=["Slide the dials.", "Watch the OCB move."],
                    font=pal.FONT_DISPLAY, size=pal.SIZE_DISPLAY,
                    color=pal.TEXT_WARM, italic=True,
                    align=PP_ALIGN.CENTER,
                    line_spacing=1.05, tracking=-30)
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(7_900_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(800_000),
                    text="demo.ocb-thesis.app",
                    font=pal.FONT_MONO, size=pal.SIZE_HEAD,
                    color=pal.AURORA_CYAN, align=PP_ALIGN.CENTER)
    qr = ASSET_DIR / "qr_demo.png"
    if qr.exists():
        shapes.qr_block(slide, qr_path=qr, top=Emu(9_200_000),
                          size=Emu(2_400_000), mode="dark")
    shapes.set_creation_id(slide, "S27_demo")
    return slide


def build_s28_limitations(prs):
    """Limitations & future work."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act V  ·  Honest",
                   section="27  what this doesn't do",
                   page_no=27, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="What this thesis does not do.",
                       eyebrow="Known floors, known holes",
                       mode="dark")
    bullets = [
        "Sun-synchronous DMSP cannot manufacture dawn/dusk coverage we don't have.",
        "AE missing 1988–1992 — solar cycle 22 is under-represented.",
        "No transformer / LSTM yet — temporal memory only via lags + AR-OCB.",
        "|MLat| ≥ 40° cut excludes Carrington-class equatorward excursions.",
        "Strong-storm minutes are < 3% of the test set — tail performance is sample-limited.",
    ]
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(3_200_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(7_200_000),
                    text=[f"—  {b}" for b in bullets],
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_WARM, line_spacing=1.6)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S28_limitations"))
    shapes.set_creation_id(slide, "S28_limitations")
    return slide


def build_s29_implications(prs):
    """Operational implications — back to GIC + space weather forecasting."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Act V  ·  Implications",
                   section="28  back to the grid",
                   page_no=28, total=TOTAL_VISIBLE)
    shapes.slide_title(slide,
                       title="From boundary to forecast.",
                       eyebrow="What 80% coverage actually buys",
                       mode="dark")
    shapes.column_stack(slide, top=3_400_000, mode="dark",
                         heading_color=pal.AURORA_TEAL, items=[
                             ("60 minutes earlier",
                              ["Drivers come from OMNI.",
                               "OMNI is shifted 60 min upstream.",
                               "So the forecast is, mechanically, 60-min ahead."]),
                             ("With honest error bars",
                              ["10th and 90th-percentile bands are validated by held-out years.",
                               "Operators choose the level they need.",
                               "No more black-box point estimates."]),
                             ("And explainable",
                              ["SHAP attribution per prediction.",
                               "Auditable for an operations log.",
                               "Aligns with the NASA SW Roadmap."]),
                         ])
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("S29_implications"))
    shapes.set_creation_id(slide, "S29_implications")
    return slide


def build_s30_conclusion(prs):
    """Conclusion — triptych metric block."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Take-home",
                   section="29  the answer",
                   page_no=29, total=TOTAL_VISIBLE)
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(1_700_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(1_400_000),
                    text="One thesis, three numbers.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_TITLE,
                    color=pal.TEXT_WARM, italic=False, tracking=-25)
    shapes.metric_strip(slide, top=4_000_000, mode="dark", metrics=[
        {"value": "2.54°", "label": "best RMSE  ·  MLat", "color": pal.AURORA_TEAL},
        {"value": "80%", "label": "calibrated coverage", "color": pal.CORAL_HOT},
        {"value": "36–38%", "label": "UT memory  ·  nightside", "color": pal.AURORA_VIO},
    ])
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(10_900_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(1_400_000),
                    text=("Open-closed boundary predictions that are accurate, "
                          "honest, and explainable — from the solar wind alone."),
                    font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                    color=pal.TEXT_MUTED, italic=True, line_spacing=1.3,
                    align=PP_ALIGN.CENTER)
    shapes.set_creation_id(slide, "S30_conclusion")
    return slide


# ------------------------- Outro --------------------------------------------

def build_s31_acknowledgements(prs):
    """Generous-whitespace acknowledgements."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.chrome(slide, mode="dark", eyebrow="Gratitude",
                   section="30  thank you",
                   page_no=30, total=TOTAL_VISIBLE)
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(1_800_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(2_400_000),
                    text="Thank you.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_MARQUEE,
                    color=pal.TEXT_WARM, line_spacing=1.0,
                    tracking=-40)
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(6_400_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(5_400_000),
                    text=[
                        "to my advisor for the trust,",
                        "to my committee for the time,",
                        "to my family for the years before all of this,",
                        "and to the audience for the patience just now.",
                    ],
                    font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                    color=pal.TEXT_MUTED, italic=True, line_spacing=1.6)
    shapes.set_creation_id(slide, "S31_acknowledgements")
    return slide


def build_s32_credits(prs):
    """Movie-credits roll."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.credits_block(slide, mode="dark", sections=[
        {"role": "DIRECTOR  ·  PRINCIPAL ADVISOR",
          "names": ["Robyn M. Millan, Ph.D."]},
        {"role": "EXAMINING COMMITTEE",
          "names": ["Ryan C. Hickox, Ph.D.", "James W. LaBelle, Ph.D."]},
        {"role": "DATA  ·  DMSP OCB PRODUCTS",
          "names": ["Tom Sotirelis  ·  JHU / APL"]},
        {"role": "COLLABORATIVE LITERATURE",
          "names": ["Kelly Cantwell"]},
        {"role": "FEATURING",
          "names": ["Mom and Dad  ·  both Ph.D.s",
                    "My brother  ·  patient teacher"]},
        {"role": "FUNDING",
          "names": ["James O. Freedman Presidential Scholars Program"]},
        {"role": "INFRASTRUCTURE",
          "names": ["Dartmouth Research Computing",
                    "Discovery  ·  gpu_preempt"]},
        {"role": "DATA SOURCES",
          "names": ["NASA SPDF  ·  OMNI",
                    "DMSP SSJ/4 · SSJ/5",
                    "AE magnetometer network"]},
    ])
    # final "fin." in Fraunces italic
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(H - 1_400_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(800_000),
                    text="fin.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_HEAD,
                    color=pal.AURORA_TEAL, italic=True)
    shapes.set_creation_id(slide, "S32_credits")
    return slide


# ------------------------- Reserves -----------------------------------------

def build_r1_hyperparameters(prs):
    """Reserve · hyperparameter table per sector."""
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.slide_title(slide,
                       title="Reserve  ·  Hyperparameters.",
                       eyebrow="Per-sector tuned, validated, frozen",
                       mode="light")
    shapes.data_table(slide, top=3_400_000, mode="light",
                       headers=["Sector", "n_est", "max_depth", "lr", "subsample", "RMSE (°)"],
                       rows=[
                           ["dayside_north", "850", "6", "0.06", "0.85", "2.54"],
                           ["dayside_south", "780", "6", "0.07", "0.80", "3.31"],
                           ["dusk_north",    "920", "7", "0.05", "0.85", "3.06"],
                           ["dusk_south",    "900", "7", "0.05", "0.80", "3.48"],
                           ["night_north",   "960", "7", "0.05", "0.85", "4.79"],
                           ["night_south",   "980", "8", "0.05", "0.80", "4.71"],
                       ],
                       col_widths_frac=[0.22, 0.12, 0.14, 0.12, 0.16, 0.16])
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("R1_hyperparameters"))
    shapes.set_creation_id(slide, "R1_hyperparameters")
    return slide


def build_r2_variants(prs):
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.slide_title(slide,
                       title="Reserve  ·  Variant Bonus.",
                       eyebrow="Why each variant family helps",
                       mode="dark")
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(3_200_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(7_400_000),
                    text=[
                        "—  SW (Newell + Bz + Pdyn): the structural baseline.",
                        "—  AUX (AE, F10.7): captures auroral context.",
                        "—  SW+AUX: 0.4° improvement on average.",
                        "—  AR-OCB: 0.05–0.35° from lagged-target memory.",
                        "—  b2i-prior: helps trees, hurts Ridge nightside.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_WARM, line_spacing=1.55)
    shapes.citation_strip(slide, mode="dark",
                          refs=citations.short_refs_for("R2_variants"))
    shapes.set_creation_id(slide, "R2_variants")
    return slide


def build_r3_overfit(prs):
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.slide_title(slide,
                       title="Reserve  ·  Overfit Audit.",
                       eyebrow="No peek at the future",
                       mode="light")
    shapes.fit_image(slide, path=fig("fig_overfit_gap.png"),
                      left=Emu(pal.col_x(0, 12)),
                      top=Emu(3_100_000),
                      max_width=Emu(pal.col_w(8, 12)),
                      max_height=Emu(7_800_000))
    shapes.add_text(slide,
                    left=Emu(pal.col_x(9, 12)),
                    top=Emu(3_400_000),
                    width=Emu(pal.col_w(3, 12)),
                    height=Emu(7_400_000),
                    text=[
                        "Temporal block split, 50/20/30.",
                        "30-min buffer between blocks.",
                        "Train/val/test RMSE gap stays under 0.4°.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_BODY,
                    color=pal.INK, line_spacing=1.4)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("R3_overfit"))
    shapes.set_creation_id(slide, "R3_overfit")
    return slide


def build_r4_per_sector(prs):
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.slide_title(slide,
                       title="Reserve  ·  Per-Sector RMSE.",
                       eyebrow="All six leaderboards",
                       mode="dark")
    shapes.data_table(slide, top=3_400_000, mode="dark",
                       headers=["Sector", "NewellOnly", "Ridge", "XGB", "RF", "Stack", "ResXGB"],
                       rows=[
                           ["dayside_north",   "3.20", "2.67", "2.58", "2.56", "2.54", "2.54"],
                           ["dayside_south",   "3.77", "3.49", "3.38", "3.37", "3.41", "3.31"],
                           ["global_north",    "4.08", "3.70", "3.61", "3.63", "3.63", "3.61"],
                           ["global_south",    "5.23", "4.58", "4.38", "4.42", "4.42", "4.38"],
                           ["nightside_north", "5.10", "4.85", "4.79", "4.81", "4.78", "4.79"],
                           ["nightside_south", "5.40", "4.81", "4.71", "4.73", "4.71", "4.71"],
                       ],
                       col_widths_frac=[0.22] + [0.13] * 6)
    shapes.set_creation_id(slide, "R4_per_sector")
    return slide


def build_r5_reconciliation(prs):
    slide = shapes.add_blank_slide(prs, mode="light")
    shapes.slide_title(slide,
                       title="Reserve  ·  Reconciliation, detail.",
                       eyebrow="Why binary classification saturates",
                       mode="light")
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(3_200_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(7_400_000),
                    text=[
                        "Binarising at MLat = 75° and reading accuracy from MLat-uniform sampling produces a number that looks like skill — but is mostly a bin-width artifact.",
                        "",
                        "Refining to 10 bins reduces accuracy to ≈ 0.26. Refining to continuous regression eliminates the saturation entirely.",
                        "",
                        "Conclusion: published 80%-accurate classifiers are not 'wrong' — they're measuring a different (coarser) thing.",
                    ],
                    font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                    color=pal.INK, line_spacing=1.5)
    shapes.citation_strip(slide, mode="light",
                          refs=citations.short_refs_for("R5_reconciliation"))
    shapes.set_creation_id(slide, "R5_reconciliation")
    return slide


def build_r6_easter_egg(prs):
    """A quiet first-plot remembrance."""
    slide = shapes.add_blank_slide(prs, mode="dark")
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(1_800_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(2_000_000),
                    text="we started here.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_DISPLAY,
                    color=pal.AURORA_TEAL, italic=True, tracking=-40)
    shapes.fit_image(slide, path=fig("fig_mlat_vs_activity.png"),
                      left=Emu(pal.col_x(2, 12)),
                      top=Emu(4_200_000),
                      max_width=Emu(pal.col_w(8, 12)),
                      max_height=Emu(4_700_000))
    shapes.add_text(slide,
                    left=pal.MARGIN_X, top=Emu(H - 950_000),
                    width=Emu(pal.BODY_WIDTH_EMU),
                    height=Emu(700_000),
                    text="2023 — the first night this looked like a thesis.",
                    font=pal.FONT_DISPLAY, size=pal.SIZE_LARGE_BODY,
                    color=pal.TEXT_MUTED, italic=True,
                    align=PP_ALIGN.CENTER)
    shapes.set_creation_id(slide, "R6_easter_egg")
    return slide


# ===========================================================================
# Master build
# ===========================================================================

VISIBLE_BUILDERS = [
    build_s01_cold_open,
    build_s02_stakes,
    build_s03_magnetosphere,
    build_s04_dungey,
    build_s05_ocb_definition,
    build_s06_why_predict,
    build_s07_measurement,
    build_s08_dmsp,
    build_s09_data_biases,
    build_s10_eight_sectors,
    build_s11_omni_drivers,
    build_s12_features,
    build_s13_3b1b_nn,
    build_s14_poll,
    build_s15_three_paradigms,
    build_s16_xgboost_quantile,
    build_s17_conformal,
    build_s18_piml_residual,
    build_s19_headline,
    build_s20_residuals,
    build_s21_classification,
    build_s22_shap,
    build_s23_global_maps,
    build_s24_storm,
    build_s25_dayside_nightside,
    build_s26_3b1b_grad,
    build_s27_demo,
    build_s28_limitations,
    build_s29_implications,
    build_s30_conclusion,
    build_s31_acknowledgements,
    build_s32_credits,
]

RESERVE_BUILDERS = [
    build_r1_hyperparameters,
    build_r2_variants,
    build_r3_overfit,
    build_r4_per_sector,
    build_r5_reconciliation,
    build_r6_easter_egg,
]


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width = pal.SLIDE_WIDTH
    prs.slide_height = pal.SLIDE_HEIGHT

    for fn in VISIBLE_BUILDERS + RESERVE_BUILDERS:
        fn(prs)
    return prs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "defense.pptx"))
    parser.add_argument("--no-post", action="store_true")
    parser.add_argument("--no-regen-assets", action="store_true")
    parser.add_argument("--no-citations", action="store_true",
                        help="Skip regenerating citations.json")
    args = parser.parse_args()

    if not args.no_citations:
        print("→ refreshing citations.json")
        citations.write_citations_json()
    if not args.no_regen_assets:
        print("→ regenerating procedural assets")
        procedural.generate_all()
        print("→ regenerating QR codes")
        qrcodes.generate_all()

    print("→ building deck")
    prs = build()
    out = Path(args.out)
    prs.save(out)
    print(f"  ✓ wrote {out}  ·  {len(prs.slides)} slides")

    if not args.no_post:
        print("→ post-processing (theme + transitions + animations + chrome)")
        from post_process import post_process
        post_process(out)
        print(f"  ✓ post-processed {out}")


if __name__ == "__main__":
    main()


