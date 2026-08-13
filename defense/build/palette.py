"""Design tokens for the defense deck.

A single editorial system: deep cinematic dark by default, with a deliberate
``research mode`` light variant for slides whose plots/SHAP graphs need crisp
contrast. Typography is Fraunces (display serif) + Inter (UI/body) + JetBrains
Mono (data/numbers) — all SIL OFL, shipped in defense/assets/fonts/ and
installed on the presentation machine before the talk.
"""

from pptx.dml.color import RGBColor
from pptx.util import Pt, Emu, Inches


# ---------------------------------------------------------------------------
# Canvas geometry — kept identical to cinema.pptx (26.67" x 15", 16:9).
# ---------------------------------------------------------------------------
SLIDE_WIDTH_EMU = 24_384_000   # 26.67"
SLIDE_HEIGHT_EMU = 13_716_000  # 15"
SLIDE_WIDTH = Emu(SLIDE_WIDTH_EMU)
SLIDE_HEIGHT = Emu(SLIDE_HEIGHT_EMU)


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
# Cinematic dark mode
BG_DEEP     = RGBColor(0x0A, 0x0A, 0x0F)   # warm-cold abyss (default page)
SURFACE_1   = RGBColor(0x15, 0x15, 0x1D)   # elevated surface, dividers
SURFACE_2   = RGBColor(0x1F, 0x1F, 0x2A)   # cards on top of surface_1

# Research mode (light) — used for figure/results slides where dense plots
# need a calm cream rather than blacking-out the figure
CREAM       = RGBColor(0xF7, 0xF4, 0xEE)   # primary light bg
CREAM_DEEP  = RGBColor(0xEC, 0xE7, 0xDE)   # subtle elevation on cream

# Text colors
TEXT_WARM   = RGBColor(0xF2, 0xF0, 0xEC)   # primary on dark
TEXT_MUTED  = RGBColor(0x9B, 0x9B, 0xA8)   # secondary on dark
TEXT_DIM    = RGBColor(0x53, 0x55, 0x60)   # tertiary, footers
INK         = RGBColor(0x10, 0x10, 0x18)   # primary on cream
INK_MUTED   = RGBColor(0x55, 0x58, 0x66)   # secondary on cream
INK_DIM     = RGBColor(0x8E, 0x93, 0x9F)   # captions / page numbers on cream

# Aurora accent gradient (used for hero strokes, dividers, accent rules)
AURORA_TEAL = RGBColor(0x7A, 0xE7, 0xC7)
AURORA_CYAN = RGBColor(0x22, 0xD3, 0xEE)
AURORA_VIO  = RGBColor(0xA7, 0x8B, 0xFA)

# Editorial accent — a saturated coral used sparingly for emphasis / hero
# numerals (mirrors editorial design tradition of one warm pop on a cool
# canvas).
CORAL_HOT   = RGBColor(0xFF, 0x7E, 0x5F)
CORAL_SOFT  = RGBColor(0xFE, 0xB4, 0x7B)

# Driver palette (harmonised but distinct, for the poll/demo strips)
NEWELL      = RGBColor(0xFF, 0xB6, 0x27)   # amber
BZ_TEAL     = RGBColor(0x5E, 0xEA, 0xD4)
AE_RED      = RGBColor(0xF8, 0x71, 0x71)
MLT_VIOLET  = RGBColor(0xA7, 0x8B, 0xFA)


# Back-compat aliases (some legacy modules import these by their old names).
BG = BG_DEEP
BODY = TEXT_WARM
SECONDARY = TEXT_MUTED
DIVIDER = TEXT_DIM
MARQUEE = AURORA_VIO
BLUE = AURORA_CYAN
TEAL = AURORA_TEAL
GREEN = BZ_TEAL
AMBER = NEWELL
RED = AE_RED
PURPLE = AURORA_VIO


# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
FONT_DISPLAY = "Fraunces"          # editorial display serif (hero, section titles)
FONT_DISPLAY_IT = "Fraunces"       # italic via run.italic = True
FONT_BODY = "Inter"                 # body, captions, footnotes
FONT_UI = "Inter"                   # axis labels, callouts, eyebrows
FONT_MONO = "JetBrains Mono"        # numbers, data labels, slide numbers

# Back-compat shims
FONT_TITLE = FONT_DISPLAY
FONT_LIGHT = FONT_DISPLAY


# Type scale (points) — tight scale based on a 1.333 ratio (perfect fourth)
# anchored at 18pt body, scaled up to 200pt for hero numerals.
SIZE_FOOTNOTE  = Pt(13)
SIZE_FOOTER    = Pt(13)
SIZE_CAPTION   = Pt(18)
SIZE_BODY      = Pt(24)
SIZE_LARGE_BODY = Pt(30)
SIZE_SUBHEAD   = Pt(36)
SIZE_HEAD      = Pt(48)
SIZE_TITLE     = Pt(64)
SIZE_DISPLAY   = Pt(96)
SIZE_HERO      = Pt(140)
SIZE_MEGA      = Pt(220)
SIZE_QUOTE     = Pt(56)
SIZE_MARQUEE   = Pt(120)
SIZE_SUBTITLE  = SIZE_SUBHEAD  # back-compat


# ---------------------------------------------------------------------------
# Layout grid (margins in EMU)
# 12-column grid, 24-px baseline. Generous gutters favour breath over density.
# ---------------------------------------------------------------------------
MARGIN_X = Emu(1_400_000)
MARGIN_Y = Emu(1_000_000)
GUTTER = Emu(450_000)

# Body grid: from MARGIN_X to (SLIDE - MARGIN_X)
BODY_LEFT = MARGIN_X
BODY_TOP = MARGIN_Y
BODY_WIDTH_EMU = SLIDE_WIDTH_EMU - 2 * MARGIN_X.emu
BODY_HEIGHT_EMU = SLIDE_HEIGHT_EMU - 2 * MARGIN_Y.emu


def col_x(col: int, of: int = 12) -> int:
    """Return the EMU x-coordinate at column ``col`` of a ``of``-column grid."""
    col_w = (BODY_WIDTH_EMU - (of - 1) * GUTTER.emu) / of
    return int(BODY_LEFT.emu + col * (col_w + GUTTER.emu))


def col_w(span: int, of: int = 12) -> int:
    """Width in EMU spanning ``span`` columns of an ``of``-column grid."""
    col = (BODY_WIDTH_EMU - (of - 1) * GUTTER.emu) / of
    return int(span * col + (span - 1) * GUTTER.emu)


__all__ = [
    # canvas
    "SLIDE_WIDTH_EMU", "SLIDE_HEIGHT_EMU", "SLIDE_WIDTH", "SLIDE_HEIGHT",
    # palette — dark
    "BG_DEEP", "SURFACE_1", "SURFACE_2",
    "TEXT_WARM", "TEXT_MUTED", "TEXT_DIM",
    # palette — light
    "CREAM", "CREAM_DEEP", "INK", "INK_MUTED", "INK_DIM",
    # accents
    "AURORA_TEAL", "AURORA_CYAN", "AURORA_VIO",
    "CORAL_HOT", "CORAL_SOFT",
    "NEWELL", "BZ_TEAL", "AE_RED", "MLT_VIOLET",
    # back-compat
    "BG", "BODY", "SECONDARY", "DIVIDER", "MARQUEE",
    "BLUE", "TEAL", "GREEN", "AMBER", "RED", "PURPLE",
    # fonts
    "FONT_DISPLAY", "FONT_DISPLAY_IT", "FONT_BODY", "FONT_UI", "FONT_MONO",
    "FONT_TITLE", "FONT_LIGHT",
    # type scale
    "SIZE_FOOTNOTE", "SIZE_FOOTER", "SIZE_CAPTION", "SIZE_BODY",
    "SIZE_LARGE_BODY", "SIZE_SUBHEAD", "SIZE_HEAD", "SIZE_TITLE",
    "SIZE_DISPLAY", "SIZE_HERO", "SIZE_MEGA", "SIZE_QUOTE", "SIZE_MARQUEE",
    "SIZE_SUBTITLE",
    # layout
    "MARGIN_X", "MARGIN_Y", "GUTTER",
    "BODY_LEFT", "BODY_TOP", "BODY_WIDTH_EMU", "BODY_HEIGHT_EMU",
    "col_x", "col_w",
]
