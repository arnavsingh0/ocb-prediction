"""Slide-construction primitives for the defense deck.

Two layers:
    * ``Low-level helpers`` — add a single textbox / rectangle / image to a
      slide. These are unopinionated about the design system.
    * ``Layout primitives`` — opinionated compositions (hero card, metric
      callout, citation strip, etc.) that enforce the design tokens defined
      in ``palette.py``.

Every primitive is mode-aware via ``mode={"dark","light"}`` so the same
function can render against the cinematic dark canvas or the cream
"research-mode" canvas with no other change. The legacy higher-level
helpers (title_card, figure_slide, etc.) are kept as thin wrappers that now
route through the new system.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

from . import palette as pal


# ---------------------------------------------------------------------------
# Mode (dark vs. light) — drives the resolved palette
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    name: str
    bg: object
    surface_1: object
    surface_2: object
    text_primary: object
    text_muted: object
    text_dim: object
    accent: object
    accent_2: object


DARK = Mode(
    name="dark",
    bg=pal.BG_DEEP, surface_1=pal.SURFACE_1, surface_2=pal.SURFACE_2,
    text_primary=pal.TEXT_WARM, text_muted=pal.TEXT_MUTED, text_dim=pal.TEXT_DIM,
    accent=pal.AURORA_TEAL, accent_2=pal.CORAL_HOT,
)

LIGHT = Mode(
    name="light",
    bg=pal.CREAM, surface_1=pal.CREAM_DEEP, surface_2=pal.CREAM,
    text_primary=pal.INK, text_muted=pal.INK_MUTED, text_dim=pal.INK_DIM,
    accent=pal.AURORA_CYAN, accent_2=pal.CORAL_HOT,
)


def mode_for(name: str) -> Mode:
    return LIGHT if name == "light" else DARK


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def paint_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color
    return slide


def add_blank_slide(prs: Presentation, mode: str = "dark"):
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    m = mode_for(mode)
    paint_bg(slide, m.bg)
    return slide


def _set_tracking(run, hundredths):
    if hundredths is None:
        return
    rPr = run._r.get_or_add_rPr()
    rPr.set("spc", str(int(hundredths)))


def add_text(slide, *, left, top, width, height, text,
             font=pal.FONT_BODY, size=pal.SIZE_BODY, color=pal.TEXT_WARM,
             bold=False, italic=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line_spacing=1.25, tracking=None):
    """Add a textbox.  ``text`` may be a single string, a list of strings (one
    per paragraph), or a list of (string, overrides) tuples for mixed
    formatting."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    tf.word_wrap = True
    tf.vertical_anchor = anchor

    if isinstance(text, str):
        paragraphs = [text]
    elif isinstance(text, list) and text and isinstance(text[0], list):
        paragraphs = text  # already nested list of runs
    else:
        paragraphs = list(text)

    for idx, item in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing

        if isinstance(item, str):
            runs = [(item, {})]
        elif isinstance(item, tuple):
            runs = [item]
        else:
            runs = item

        for run_text, overrides in runs:
            r = p.add_run()
            r.text = run_text
            f = r.font
            f.name = overrides.get("font", font)
            f.size = overrides.get("size", size)
            f.bold = overrides.get("bold", bold)
            f.italic = overrides.get("italic", italic)
            f.color.rgb = overrides.get("color", color)
            tk = overrides.get("tracking", tracking)
            if tk is not None:
                _set_tracking(r, tk)
    return tb


def add_rect(slide, *, left, top, width, height,
             fill=None, line=None, line_width_emu=12_700):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                    left, top, width, height)
    shape.shadow.inherit = False
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Emu(line_width_emu)
    return shape


def add_image(slide, *, path, left, top, width=None, height=None):
    return slide.shapes.add_picture(str(path), left, top,
                                     width=width, height=height)


def fit_image(slide, *, path, left, top, max_width, max_height,
               center=True):
    """Add an image, scaled to fit within ``max_width`` × ``max_height``
    while preserving aspect ratio. By default the image is horizontally
    centered within ``max_width``."""
    pic = slide.shapes.add_picture(str(path), left, top, width=max_width)
    if pic.height.emu > max_height:
        scale = max_height / pic.height.emu
        new_w = int(pic.width.emu * scale)
        pic.width = Emu(new_w)
        pic.height = Emu(max_height)
    if center:
        pic.left = Emu(left.emu + (max_width.emu - pic.width.emu) // 2)
    return pic


def set_creation_id(slide, val):
    cSld = slide._element.find(qn('p:cSld'))
    if cSld is not None:
        cSld.set("name", f"defense_{val}")


# ---------------------------------------------------------------------------
# Design primitives — opinionated layouts
# ---------------------------------------------------------------------------

def chrome(slide, *, mode="dark", page_no=None, total=None,
            section=None, eyebrow=None):
    """Common slide chrome: top section ribbon, eyebrow (top-left), page
    indicator (top-right), thin baseline.  Subtle by design — should be
    invisible at first glance, present at second."""
    m = mode_for(mode)

    # top accent ribbon — 2pt rule at the very top, accent color, full bleed.
    add_rect(slide,
             left=Emu(0), top=Emu(0),
             width=pal.SLIDE_WIDTH, height=Emu(25_400),  # 2pt
             fill=m.accent)

    if eyebrow:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(220_000),
                 width=Emu(pal.BODY_WIDTH_EMU // 2),
                 height=Emu(380_000),
                 text=eyebrow.upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=m.text_dim, tracking=400, bold=True)

    if section:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(pal.SLIDE_HEIGHT_EMU - 540_000),
                 width=Emu(pal.BODY_WIDTH_EMU // 2),
                 height=Emu(380_000),
                 text=section.upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=m.text_dim, tracking=600)

    if page_no is not None and total is not None:
        add_text(slide,
                 left=Emu(pal.SLIDE_WIDTH_EMU // 2),
                 top=Emu(pal.SLIDE_HEIGHT_EMU - 540_000),
                 width=Emu(pal.SLIDE_WIDTH_EMU // 2 - pal.MARGIN_X.emu),
                 height=Emu(380_000),
                 text=f"{page_no:02d} / {total:02d}",
                 font=pal.FONT_MONO, size=pal.SIZE_FOOTNOTE,
                 color=m.text_dim, align=PP_ALIGN.RIGHT, tracking=200)


def citation_strip(slide, *, refs, mode="dark"):
    """Bottom-of-slide citation strip. ``refs`` is a list of short author-year
    strings (e.g., ['Newell et al. 2007', 'Dungey 1961'])."""
    if not refs:
        return
    m = mode_for(mode)
    txt = "    ·    ".join(refs)
    add_text(slide,
             left=pal.MARGIN_X,
             top=Emu(pal.SLIDE_HEIGHT_EMU - 920_000),
             width=Emu(pal.BODY_WIDTH_EMU),
             height=Emu(380_000),
             text=txt,
             font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
             color=m.text_muted, italic=True, align=PP_ALIGN.LEFT,
             tracking=100)


def hero_card(slide, *, eyebrow=None, title, subtitle=None, byline=None,
              mode="dark", title_color=None, hero_serif=True,
              title_size=None):
    """Centered cinematic title card. ``title`` may be a list of lines."""
    m = mode_for(mode)
    color = title_color or m.text_primary
    title_font = pal.FONT_DISPLAY if hero_serif else pal.FONT_BODY
    size = title_size or pal.SIZE_DISPLAY

    cy = pal.SLIDE_HEIGHT_EMU // 2

    if eyebrow:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(cy - 3_400_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(600_000),
                 text=eyebrow.upper(),
                 font=pal.FONT_UI, size=pal.SIZE_CAPTION,
                 color=m.accent, align=PP_ALIGN.CENTER, tracking=900, bold=True)

    title_lines = title if isinstance(title, list) else [title]
    add_text(slide,
             left=pal.MARGIN_X, top=Emu(cy - 2_400_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(5_400_000),
             text=title_lines,
             font=title_font, size=size, color=color,
             align=PP_ALIGN.CENTER, line_spacing=1.05, tracking=-30,
             italic=False)

    if subtitle:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(cy + 2_600_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(800_000),
                 text=subtitle,
                 font=pal.FONT_BODY, size=pal.SIZE_SUBHEAD,
                 color=m.text_muted, align=PP_ALIGN.CENTER, italic=True)

    if byline:
        add_text(slide,
                 left=pal.MARGIN_X,
                 top=Emu(pal.SLIDE_HEIGHT_EMU - 1_700_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(700_000),
                 text=byline,
                 font=pal.FONT_UI, size=pal.SIZE_CAPTION,
                 color=m.text_dim, align=PP_ALIGN.CENTER, tracking=600)


def metric_hero(slide, *, value, label, color=None, mode="dark",
                support_lines=None):
    """One giant Fraunces numeral, an Inter label, and optional support copy.

    Use for the "headline" slide (2.54°) and any other moment that should
    be a single number reaching for the audience."""
    m = mode_for(mode)
    c = color or m.accent_2

    add_text(slide,
             left=pal.MARGIN_X, top=Emu(2_400_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(6_800_000),
             text=value,
             font=pal.FONT_DISPLAY, size=pal.SIZE_MEGA, color=c,
             align=PP_ALIGN.CENTER, line_spacing=0.95, tracking=-200)

    add_text(slide,
             left=pal.MARGIN_X, top=Emu(9_600_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(900_000),
             text=label.upper(),
             font=pal.FONT_UI, size=pal.SIZE_CAPTION,
             color=m.text_muted, align=PP_ALIGN.CENTER, tracking=900, bold=True)

    if support_lines:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(10_700_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(1_400_000),
                 text=support_lines,
                 font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                 color=m.text_primary, italic=True,
                 align=PP_ALIGN.CENTER, line_spacing=1.3)


def slide_title(slide, *, title, eyebrow=None, headline=None, mode="dark",
                 title_size=None):
    """Standard slide title (top-left) + optional eyebrow + right-aligned
    headline accent."""
    m = mode_for(mode)
    # When a headline is present, slightly shrink the title so it stays on
    # one line in the narrower column (otherwise it wraps into the headline).
    if title_size is None:
        size = pal.SIZE_HEAD if headline else pal.SIZE_TITLE
    else:
        size = title_size
    # Reserve generous space for headline so it doesn't collide with title.
    headline_w_emu = 7_400_000  # ~8.1"
    headline_gap = 800_000
    title_w = pal.BODY_WIDTH_EMU
    if headline:
        title_w = pal.BODY_WIDTH_EMU - headline_w_emu - headline_gap

    if eyebrow:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(680_000),
                 width=Emu(pal.BODY_WIDTH_EMU // 2),
                 height=Emu(400_000),
                 text=eyebrow.upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=m.accent, tracking=700, bold=True)

    add_text(slide,
             left=pal.MARGIN_X, top=Emu(1_100_000),
             width=Emu(title_w),
             height=Emu(2_200_000),
             text=title,
             font=pal.FONT_DISPLAY, size=size,
             color=m.text_primary, line_spacing=1.04, tracking=-25,
             italic=False)

    if headline:
        # Inter (FONT_BODY) so Greek/math glyphs render reliably; Fraunces
        # lacks Greek coverage.
        add_text(slide,
                 left=Emu(pal.SLIDE_WIDTH_EMU - pal.MARGIN_X.emu
                          - headline_w_emu),
                 top=Emu(1_350_000),
                 width=Emu(headline_w_emu),
                 height=Emu(1_700_000),
                 text=headline,
                 font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
                 color=m.accent_2,
                 align=PP_ALIGN.RIGHT, italic=True, line_spacing=1.2)


def quote_card(slide, *, quote, attribution=None, mode="dark"):
    """Full-bleed centered editorial quote in Fraunces italic display."""
    m = mode_for(mode)
    add_text(slide,
             left=Emu(2_000_000),
             top=Emu(pal.SLIDE_HEIGHT_EMU // 2 - 3_200_000),
             width=Emu(pal.SLIDE_WIDTH_EMU - 4_000_000),
             height=Emu(6_400_000),
             text=quote,
             font=pal.FONT_DISPLAY, size=pal.SIZE_QUOTE,
             color=m.text_primary, italic=True,
             align=PP_ALIGN.CENTER, line_spacing=1.18, tracking=-25)
    if attribution:
        add_text(slide,
                 left=pal.MARGIN_X,
                 top=Emu(pal.SLIDE_HEIGHT_EMU // 2 + 3_400_000),
                 width=Emu(pal.BODY_WIDTH_EMU),
                 height=Emu(700_000),
                 text=attribution.upper(),
                 font=pal.FONT_UI, size=pal.SIZE_CAPTION,
                 color=m.accent, align=PP_ALIGN.CENTER, tracking=900, bold=True)


def section_divider(slide, *, kicker, title, subtitle=None, mode="dark"):
    """Act break: small kicker eyebrow, giant Fraunces title."""
    m = mode_for(mode)
    cy = pal.SLIDE_HEIGHT_EMU // 2

    add_text(slide,
             left=pal.MARGIN_X, top=Emu(cy - 3_200_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(700_000),
             text=kicker.upper(),
             font=pal.FONT_UI, size=pal.SIZE_CAPTION,
             color=m.accent, align=PP_ALIGN.CENTER, tracking=1100, bold=True)

    add_text(slide,
             left=Emu(800_000), top=Emu(cy - 2_300_000),
             width=Emu(pal.SLIDE_WIDTH_EMU - 1_600_000),
             height=Emu(5_400_000),
             text=title,
             font=pal.FONT_DISPLAY, size=pal.SIZE_MARQUEE,
             color=m.text_primary, align=PP_ALIGN.CENTER,
             line_spacing=1.04, tracking=-40, italic=False)

    if subtitle:
        add_text(slide,
                 left=pal.MARGIN_X, top=Emu(cy + 2_800_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(800_000),
                 text=subtitle,
                 font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                 color=m.text_muted, italic=True,
                 align=PP_ALIGN.CENTER, tracking=-15)


def figure_with_caption(slide, *, image_path, caption=None,
                         left=None, top=None, width=None, height=None,
                         mode="dark"):
    """Place an image at given EMU coords and optionally caption it below."""
    m = mode_for(mode)
    if left is None:
        left = pal.MARGIN_X
    if top is None:
        top = Emu(3_000_000)
    if width is None and height is None:
        # default to full body width
        width = Emu(pal.BODY_WIDTH_EMU)

    pic = add_image(slide, path=image_path, left=left, top=top,
                    width=width, height=height)

    if caption:
        add_text(slide,
                 left=left, top=Emu(top.emu + pic.height.emu + 220_000),
                 width=Emu(pic.width.emu),
                 height=Emu(700_000),
                 text=caption,
                 font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                 color=m.text_muted, italic=True, align=PP_ALIGN.LEFT,
                 line_spacing=1.3)
    return pic


def two_column(slide, *, left_kw, right_kw, gutter=None, mode="dark"):
    """Two equal-width columns. Each kwarg is a dict accepted by ``add_text``.

    ``left_kw`` and ``right_kw`` must each provide at minimum a ``text``
    field. They may also override ``font``/``size``/``color``/``italic``.
    """
    g = gutter or pal.GUTTER
    col_w_emu = (pal.BODY_WIDTH_EMU - g.emu) // 2

    def _draw(side_kw, x_offset):
        default = dict(
            left=Emu(pal.MARGIN_X.emu + x_offset),
            top=Emu(3_000_000),
            width=Emu(col_w_emu),
            height=Emu(pal.BODY_HEIGHT_EMU - 2_400_000),
            font=pal.FONT_BODY, size=pal.SIZE_LARGE_BODY,
            color=mode_for(mode).text_primary, line_spacing=1.4,
        )
        default.update(side_kw)
        add_text(slide, **default)

    _draw(left_kw, 0)
    _draw(right_kw, col_w_emu + g.emu)


def column_stack(slide, *, top, items, mode="dark", n_cols=None,
                  heading_color=None):
    """``items`` is a list of (heading, body) tuples — body may be a string
    or a list of bullet strings. Draws ``len(items)`` evenly-spaced columns."""
    m = mode_for(mode)
    n = n_cols or len(items)
    g = pal.GUTTER.emu
    avail = pal.BODY_WIDTH_EMU - (n - 1) * g
    each = avail // n
    heading_color = heading_color or m.accent

    for idx, (heading, body) in enumerate(items):
        left = pal.MARGIN_X.emu + idx * (each + g)
        # accent rule above heading
        add_rect(slide,
                 left=Emu(left), top=Emu(top),
                 width=Emu(each), height=Emu(20_000),
                 fill=heading_color)
        add_text(slide,
                 left=Emu(left), top=Emu(top + 180_000),
                 width=Emu(each), height=Emu(1_200_000),
                 text=heading,
                 font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                 color=heading_color, line_spacing=1.06, tracking=-15)
        body_text = body if isinstance(body, list) else [body]
        add_text(slide,
                 left=Emu(left), top=Emu(top + 1_700_000),
                 width=Emu(each), height=Emu(pal.BODY_HEIGHT_EMU - 4_400_000),
                 text=body_text,
                 font=pal.FONT_BODY, size=pal.SIZE_BODY,
                 color=m.text_primary, line_spacing=1.4)


def metric_strip(slide, *, top, metrics, mode="dark", value_size=None):
    """A horizontal strip of (value, label) pairs, evenly spaced.

    Each entry is a dict: ``{"value": "2.54°", "label": "RMSE",
    "color": (optional)}`` — value is Fraunces hero size, label is Inter
    caption underneath. Value font auto-scales to column count: ≤3 cols use
    SIZE_HERO; 4 cols use SIZE_DISPLAY; ≥5 cols use SIZE_HEAD."""
    m = mode_for(mode)
    n = len(metrics)
    g = pal.GUTTER.emu
    each = (pal.BODY_WIDTH_EMU - (n - 1) * g) // n
    if value_size is None:
        if n <= 2:
            value_size = pal.SIZE_HERO       # 140
        elif n == 3:
            value_size = pal.SIZE_DISPLAY    # 96
        elif n == 4:
            value_size = pal.SIZE_TITLE      # 64  — keeps "1.21M" inside its cell
        else:
            value_size = pal.SIZE_HEAD       # 48
    label_offset = int(value_size.pt * 12_700 * 1.4)  # ~1.4× line height
    for idx, met in enumerate(metrics):
        left = pal.MARGIN_X.emu + idx * (each + g)
        col = met.get("color") or m.accent_2
        add_text(slide,
                 left=Emu(left), top=Emu(top),
                 width=Emu(each), height=Emu(label_offset),
                 text=met["value"],
                 font=pal.FONT_DISPLAY, size=value_size,
                 color=col, align=PP_ALIGN.CENTER,
                 line_spacing=0.95, tracking=-100)
        add_text(slide,
                 left=Emu(left), top=Emu(top + label_offset),
                 width=Emu(each), height=Emu(800_000),
                 text=met["label"].upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=m.text_muted, align=PP_ALIGN.CENTER,
                 tracking=900, bold=True)


def data_table(slide, *, top, rows, headers=None, mode="dark",
                accent_col=None, col_widths_frac=None):
    """Simple grid of rows for results tables.

    ``rows`` is a list of lists of strings; ``headers`` (optional) is a list
    of header strings; ``col_widths_frac`` is a list of fractions that sum
    to 1.0 — defaults to equal-width."""
    m = mode_for(mode)
    n_cols = max(len(r) for r in rows)
    if col_widths_frac is None:
        col_widths_frac = [1 / n_cols] * n_cols
    accent_col = accent_col or m.accent

    line_h = 580_000  # ~22pt row
    x0 = pal.MARGIN_X.emu

    def draw_row(row_idx, items, top_y, is_header=False):
        x = x0
        for col_idx, txt in enumerate(items):
            w = int(pal.BODY_WIDTH_EMU * col_widths_frac[col_idx])
            if is_header:
                add_text(slide,
                         left=Emu(x), top=Emu(top_y),
                         width=Emu(w), height=Emu(line_h),
                         text=txt.upper(),
                         font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                         color=accent_col, tracking=700, bold=True,
                         anchor=MSO_ANCHOR.MIDDLE)
            else:
                font = pal.FONT_MONO if col_idx > 0 else pal.FONT_BODY
                add_text(slide,
                         left=Emu(x), top=Emu(top_y),
                         width=Emu(w), height=Emu(line_h),
                         text=txt,
                         font=font, size=pal.SIZE_CAPTION,
                         color=m.text_primary, anchor=MSO_ANCHOR.MIDDLE)
            x += w

    y = top
    if headers:
        draw_row(-1, headers, y, is_header=True)
        # under-rule
        add_rect(slide,
                 left=Emu(x0), top=Emu(y + line_h),
                 width=Emu(pal.BODY_WIDTH_EMU),
                 height=Emu(10_000), fill=m.text_dim)
        y += line_h + 200_000
    for i, row in enumerate(rows):
        draw_row(i, row, y)
        if i < len(rows) - 1:
            # subtle row divider
            add_rect(slide,
                     left=Emu(x0), top=Emu(y + line_h - 5_000),
                     width=Emu(pal.BODY_WIDTH_EMU),
                     height=Emu(5_000),
                     fill=m.surface_1)
        y += line_h


def driver_strip(slide, *, top, drivers, mode="dark", value_size=None):
    """Audience-poll style: a horizontal strip of driver dials.

    Each driver: ``{"name": "Newell", "value": "6,950",
    "unit": "m·s⁻¹·nT^{2/3}", "color": (optional RGBColor)}``.

    ``value_size`` auto-scales: ≤3 cols → SIZE_HERO, 4 cols → SIZE_DISPLAY,
    ≥5 cols → SIZE_HEAD."""
    m = mode_for(mode)
    n = len(drivers)
    g = pal.GUTTER.emu
    each = (pal.BODY_WIDTH_EMU - (n - 1) * g) // n
    if value_size is None:
        if n <= 2:
            value_size = pal.SIZE_HERO       # 140
        elif n == 3:
            value_size = pal.SIZE_DISPLAY    # 96
        elif n == 4:
            value_size = pal.SIZE_TITLE      # 64
        else:
            value_size = pal.SIZE_HEAD       # 48
    value_h = int(value_size.pt * 12_700 * 1.2)  # ~1.2× line height
    for idx, d in enumerate(drivers):
        left = pal.MARGIN_X.emu + idx * (each + g)
        color = d.get("color") or m.accent
        add_rect(slide,
                 left=Emu(left), top=Emu(top),
                 width=Emu(each), height=Emu(20_000), fill=color)
        add_text(slide,
                 left=Emu(left), top=Emu(top + 180_000),
                 width=Emu(each), height=Emu(700_000),
                 text=d["name"].upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=color, tracking=700, bold=True)
        add_text(slide,
                 left=Emu(left), top=Emu(top + 1_000_000),
                 width=Emu(each), height=Emu(value_h),
                 text=d["value"],
                 font=pal.FONT_DISPLAY, size=value_size,
                 color=m.text_primary, align=PP_ALIGN.CENTER,
                 line_spacing=0.95, tracking=-80)
        add_text(slide,
                 left=Emu(left), top=Emu(top + 1_000_000 + value_h + 100_000),
                 width=Emu(each), height=Emu(800_000),
                 text=d.get("unit", ""),
                 font=pal.FONT_MONO, size=pal.SIZE_FOOTNOTE,
                 color=m.text_muted, align=PP_ALIGN.CENTER)


def qr_block(slide, *, qr_path, caption=None, left=None, top=None,
              size=Emu(2_400_000), mode="dark"):
    """QR code with a short Inter caption below."""
    m = mode_for(mode)
    if left is None:
        left = Emu(pal.SLIDE_WIDTH_EMU // 2 - size.emu // 2)
    if top is None:
        top = Emu(8_400_000)
    if Path(qr_path).exists():
        add_image(slide, path=qr_path, left=left, top=top,
                  width=size, height=size)
    if caption:
        add_text(slide,
                 left=Emu(left.emu - 800_000),
                 top=Emu(top.emu + size.emu + 200_000),
                 width=Emu(size.emu + 1_600_000),
                 height=Emu(600_000),
                 text=caption,
                 font=pal.FONT_MONO, size=pal.SIZE_FOOTNOTE,
                 color=m.text_muted, align=PP_ALIGN.CENTER, tracking=300)


def full_bleed_image(slide, *, image_path, dim_overlay=True, mode="dark"):
    """Place an image filling the entire slide; if ``dim_overlay``, draw a
    translucent dark rectangle on top to keep titles readable."""
    pic = add_image(slide, path=image_path,
                    left=Emu(0), top=Emu(0),
                    width=pal.SLIDE_WIDTH, height=pal.SLIDE_HEIGHT)
    if dim_overlay:
        rect = add_rect(slide,
                        left=Emu(0), top=Emu(0),
                        width=pal.SLIDE_WIDTH, height=pal.SLIDE_HEIGHT,
                        fill=pal.BG_DEEP)
        # apply alpha — python-pptx doesn't expose .alpha, edit XML
        from lxml import etree
        sppr = rect.fill._xPr
        # The solidFill <a:solidFill><a:srgbClr><a:alpha val="55000"/></...
        ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
        solid = sppr.find(f"{{{ns}}}solidFill")
        if solid is not None:
            srgb = solid.find(f"{{{ns}}}srgbClr")
            if srgb is not None:
                alpha = etree.SubElement(srgb, f"{{{ns}}}alpha", val="55000")
    return pic


def video_placeholder(slide, *, label, time_window,
                       tag="3Blue1Brown", mode="dark"):
    """Rectangular placeholder that post_process.py rewrites into a real
    YouTube hyperlink with a play-icon overlay."""
    m = mode_for(mode)
    box_left = 2_400_000
    box_top = 2_800_000
    box_w = pal.SLIDE_WIDTH_EMU - 2 * box_left
    box_h = 8_400_000

    rect = add_rect(slide, left=Emu(box_left), top=Emu(box_top),
                    width=Emu(box_w), height=Emu(box_h),
                    fill=m.surface_1, line=m.accent, line_width_emu=25_400)
    rect.name = f"VIDEO_PLACEHOLDER::{label}::{time_window}"

    # Big circular play indicator (matches the editorial aesthetic)
    play_d = 1_400_000
    circle = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Emu(box_left + box_w // 2 - play_d // 2),
        Emu(box_top + box_h // 2 - play_d // 2 - 700_000),
        Emu(play_d), Emu(play_d))
    circle.shadow.inherit = False
    circle.fill.solid()
    circle.fill.fore_color.rgb = m.accent
    circle.line.fill.background()
    add_text(slide,
             left=Emu(box_left),
             top=Emu(box_top + box_h // 2 + 100_000),
             width=Emu(box_w), height=Emu(1_200_000),
             text=label,
             font=pal.FONT_DISPLAY, size=pal.SIZE_HEAD,
             color=m.text_primary, italic=True,
             align=PP_ALIGN.CENTER)
    add_text(slide,
             left=Emu(box_left),
             top=Emu(box_top + box_h // 2 + 1_500_000),
             width=Emu(box_w), height=Emu(600_000),
             text=f"{tag.upper()}   ·   {time_window}",
             font=pal.FONT_MONO, size=pal.SIZE_FOOTNOTE,
             color=m.text_muted, align=PP_ALIGN.CENTER, tracking=700)
    return rect


def credits_block(slide, *, sections, mode="dark"):
    """Movie-credits-style two-column roll."""
    m = mode_for(mode)
    add_text(slide,
             left=pal.MARGIN_X, top=Emu(900_000),
             width=Emu(pal.BODY_WIDTH_EMU),
             height=Emu(900_000),
             text="CREDITS",
             font=pal.FONT_UI, size=pal.SIZE_CAPTION,
             color=m.accent, align=PP_ALIGN.CENTER, tracking=1500, bold=True)

    n = len(sections)
    cols = 2
    rows = (n + cols - 1) // cols
    col_w_emu = (pal.BODY_WIDTH_EMU - pal.GUTTER.emu * 2) // cols
    row_h = (pal.BODY_HEIGHT_EMU - 2_400_000) // max(rows, 1)
    top0 = 2_600_000

    for idx, sec in enumerate(sections):
        r, c = divmod(idx, cols)
        left = pal.MARGIN_X.emu + c * (col_w_emu + pal.GUTTER.emu * 2)
        top = top0 + r * row_h
        add_text(slide,
                 left=Emu(left), top=Emu(top),
                 width=Emu(col_w_emu), height=Emu(550_000),
                 text=sec["role"].upper(),
                 font=pal.FONT_UI, size=pal.SIZE_FOOTNOTE,
                 color=m.accent, align=PP_ALIGN.CENTER, tracking=900, bold=True)
        names_txt = sec["names"] if isinstance(sec["names"], list) \
            else [sec["names"]]
        add_text(slide,
                 left=Emu(left), top=Emu(top + 600_000),
                 width=Emu(col_w_emu), height=Emu(row_h - 700_000),
                 text=names_txt,
                 font=pal.FONT_DISPLAY, size=pal.SIZE_LARGE_BODY,
                 color=m.text_primary, italic=False, align=PP_ALIGN.CENTER,
                 line_spacing=1.4)


# ---------------------------------------------------------------------------
# Back-compat shims for legacy build_defense.py (still in tree until rebuild).
# These re-route the old function names to the new system so the old
# build_defense.py keeps working until slides.py + new build_defense take
# over.
# ---------------------------------------------------------------------------

def add_textbox(slide, **kwargs):
    """Back-compat alias for the old add_textbox name."""
    # Map old kwargs to new
    if "font_name" in kwargs:
        kwargs["font"] = kwargs.pop("font_name")
    if "size" not in kwargs:
        kwargs["size"] = pal.SIZE_BODY
    if "color" not in kwargs:
        kwargs["color"] = pal.TEXT_WARM
    return add_text(slide, **kwargs)


def add_footer(slide, *, page_no, total, section_label="ARNAV SINGH · DARTMOUTH PHYSICS · 2026"):
    """Legacy footer."""
    chrome(slide, mode="dark", page_no=page_no, total=total,
            section=section_label)


def title_card(prs, *, eyebrow, title_lines, subtitle, byline):
    slide = add_blank_slide(prs, mode="dark")
    hero_card(slide, eyebrow=eyebrow, title=title_lines, subtitle=subtitle,
               byline=byline, mode="dark")
    return slide


def section_divider_legacy(prs, *, marquee_text, sub=None, accent=None):
    slide = add_blank_slide(prs, mode="dark")
    section_divider(slide, kicker="", title=marquee_text, subtitle=sub,
                     mode="dark")
    return slide


def figure_slide(prs, *, title, figure_path, caption=None, headline=None,
                 figure_height=Emu(8_400_000), title_color=None,
                 figure_offset_y=Emu(1_900_000)):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, headline=headline, mode="dark")
    pic = add_image(slide, path=figure_path,
                    left=Emu(pal.SLIDE_WIDTH_EMU // 2),
                    top=figure_offset_y, height=figure_height)
    pic.left = Emu((pal.SLIDE_WIDTH_EMU - pic.width.emu) // 2)
    if caption:
        add_text(slide, left=pal.MARGIN_X,
                  top=Emu(pal.SLIDE_HEIGHT_EMU - 1_100_000),
                  width=Emu(pal.BODY_WIDTH_EMU), height=Emu(600_000),
                  text=caption, font=pal.FONT_BODY, size=pal.SIZE_CAPTION,
                  color=pal.TEXT_MUTED, align=PP_ALIGN.CENTER, italic=True)
    return slide


def quote_card_legacy(prs, *, quote, attribution=None, color=None,
                      quote_size=None):
    slide = add_blank_slide(prs, mode="dark")
    quote_card(slide, quote=quote, attribution=attribution, mode="dark")
    return slide


def three_column_slide(prs, *, title, columns, accent_colors=None):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, mode="dark")
    items = []
    for c in columns:
        if isinstance(c, dict):
            items.append((c["heading"], c["body"]))
        else:
            items.append(c)
    column_stack(slide, top=3_400_000, items=items, mode="dark")
    return slide


def bullet_slide(prs, *, title, bullets, headline=None, bullet_size=Pt(34)):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, headline=headline, mode="dark")
    items = [(f"—  {b}", {}) if isinstance(b, str) else b for b in bullets]
    add_text(slide, left=pal.MARGIN_X, top=Emu(3_200_000),
             width=Emu(pal.BODY_WIDTH_EMU),
             height=Emu(pal.BODY_HEIGHT_EMU - 4_600_000),
             text=[s[0] if isinstance(s, tuple) else s for s in items],
             font=pal.FONT_BODY, size=bullet_size, color=pal.TEXT_WARM,
             line_spacing=1.4)
    return slide


def stat_slide(prs, *, title, stats):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, mode="dark")
    metric_strip(slide, top=4_400_000,
                 metrics=[{"value": v, "label": l} for v, l in stats],
                 mode="dark")
    return slide


def thank_you_slide(prs, *, title, lines, qr_path=None, qr_label=None):
    slide = add_blank_slide(prs, mode="dark")
    add_text(slide, left=pal.MARGIN_X, top=Emu(1_800_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(2_400_000),
             text=title, font=pal.FONT_DISPLAY, size=pal.SIZE_HERO,
             color=pal.AURORA_VIO, align=PP_ALIGN.CENTER, tracking=400)
    add_text(slide, left=pal.MARGIN_X, top=Emu(5_600_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(3_600_000),
             text=lines, font=pal.FONT_BODY, size=pal.SIZE_SUBHEAD,
             color=pal.TEXT_WARM, align=PP_ALIGN.CENTER, line_spacing=1.5)
    if qr_path:
        qr_block(slide, qr_path=qr_path, caption=qr_label, mode="dark")
    return slide


def credits_slide(prs, *, sections):
    slide = add_blank_slide(prs, mode="dark")
    credits_block(slide, sections=sections, mode="dark")
    return slide


def demo_slide(prs, *, title, headline, demo_url, qr_path=None):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, headline=headline, mode="dark")
    add_text(slide, left=pal.MARGIN_X, top=Emu(3_400_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(3_600_000),
             text=["Slide the dials.", "Watch the OCB move."],
             font=pal.FONT_DISPLAY, size=pal.SIZE_DISPLAY,
             color=pal.TEXT_WARM, italic=True, align=PP_ALIGN.CENTER,
             line_spacing=1.05)
    add_text(slide, left=pal.MARGIN_X, top=Emu(8_300_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(700_000),
             text=demo_url, font=pal.FONT_MONO, size=pal.SIZE_SUBHEAD,
             color=pal.AURORA_VIO, align=PP_ALIGN.CENTER)
    if qr_path:
        qr_block(slide, qr_path=qr_path, top=Emu(9_400_000), mode="dark")
    return slide


def poll_slide(prs, *, title, headline, drivers, slido_code, qr_path=None):
    slide = add_blank_slide(prs, mode="light")
    slide_title(slide, title=title, headline=headline, mode="light")
    # Convert legacy 4-tuple drivers to dict
    d_list = []
    for d in drivers:
        if isinstance(d, dict):
            d_list.append(d)
        else:
            name, value, unit, color = d
            d_list.append({"name": name, "value": value,
                            "unit": unit, "color": color})
    driver_strip(slide, top=3_000_000, drivers=d_list, mode="light")
    add_text(slide, left=pal.MARGIN_X, top=Emu(9_000_000),
             width=Emu(pal.BODY_WIDTH_EMU), height=Emu(1_400_000),
             text=f"Submit your guess at slido.com  ·  code {slido_code}",
             font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
             color=pal.AURORA_CYAN, italic=True, align=PP_ALIGN.CENTER)
    if qr_path:
        qr_block(slide, qr_path=qr_path, top=Emu(10_500_000), mode="light")
    return slide


def two_figure_slide(prs, *, title, figure_paths, captions=None, headline=None):
    slide = add_blank_slide(prs, mode="dark")
    slide_title(slide, title=title, headline=headline, mode="dark")
    n = len(figure_paths)
    avail = pal.BODY_WIDTH_EMU - (n - 1) * pal.GUTTER.emu
    each_w = avail // n
    for idx, p in enumerate(figure_paths):
        left = pal.MARGIN_X.emu + idx * (each_w + pal.GUTTER.emu)
        pic = add_image(slide, path=p, left=Emu(left),
                        top=Emu(2_700_000), width=Emu(each_w))
        if pic.height.emu > 9_200_000:
            ratio = 9_200_000 / pic.height.emu
            pic.height = Emu(9_200_000)
            pic.width = Emu(int(pic.width.emu * ratio))
            pic.left = Emu(left + (each_w - pic.width.emu) // 2)
        if captions and idx < len(captions) and captions[idx]:
            add_text(slide, left=Emu(left),
                     top=Emu(pal.SLIDE_HEIGHT_EMU - 1_100_000),
                     width=Emu(each_w), height=Emu(600_000),
                     text=captions[idx], font=pal.FONT_BODY,
                     size=pal.SIZE_CAPTION, color=pal.TEXT_MUTED,
                     align=PP_ALIGN.CENTER, italic=True)
    return slide


def equation_slide(prs, *, title, headline, equation_img, note=None):
    slide = add_blank_slide(prs, mode="light")
    slide_title(slide, title=title, headline=headline, mode="light")
    pic = add_image(slide, path=equation_img,
                    left=Emu(pal.SLIDE_WIDTH_EMU // 2),
                    top=Emu(4_400_000),
                    height=Emu(5_400_000))
    pic.left = Emu((pal.SLIDE_WIDTH_EMU - pic.width.emu) // 2)
    if note:
        add_text(slide, left=pal.MARGIN_X,
                 top=Emu(pal.SLIDE_HEIGHT_EMU - 1_400_000),
                 width=Emu(pal.BODY_WIDTH_EMU), height=Emu(900_000),
                 text=note, font=pal.FONT_DISPLAY, size=pal.SIZE_SUBHEAD,
                 color=pal.INK_MUTED, italic=True, align=PP_ALIGN.CENTER,
                 line_spacing=1.3)
    return slide
