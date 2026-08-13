"""PPTX → PNG renderer for visual QA of the defense deck.

This reads the *output* defense.pptx (rather than a parallel spec) and
re-renders each slide via matplotlib at 1920×1080. Because the EMU
coordinates of every shape are already canonical in the .pptx, the rendered
PNGs are a faithful approximation of what PowerPoint will display —
provided the same TTFs (Fraunces / Inter / JetBrains Mono) are registered
with matplotlib.

Usage:
    PYTHONPATH=. .venv/bin/python build/preview.py            # render all
    PYTHONPATH=. .venv/bin/python build/preview.py 4 19 24    # specific slides
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import patches, transforms
from matplotlib.image import imread as mpimg_read
from PIL import Image, ImageFont
from lxml import etree


HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent
PPTX = DEFENSE / "defense.pptx"
PREVIEWS = DEFENSE / "previews"
FONTS_DIR = DEFENSE / "assets" / "fonts"

# ---------------------------------------------------------------------------
# Font registration (must happen before any text rendering)
# ---------------------------------------------------------------------------
for ttf in FONTS_DIR.glob("*.ttf"):
    try:
        fm.fontManager.addfont(str(ttf))
    except Exception:
        pass

# Refresh family lookup
_AVAILABLE_FAMILIES = {f.name for f in fm.fontManager.ttflist}

FALLBACKS = {
    "Fraunces":       ["Fraunces", "EB Garamond", "Times New Roman", "serif"],
    "Inter":          ["Inter", "Helvetica Neue", "DejaVu Sans", "sans-serif"],
    "JetBrains Mono": ["JetBrains Mono", "DejaVu Sans Mono", "monospace"],
}

# Direct TTF lookup for PIL text-measurement during wrapping.
_TTF_PATHS = {
    "Fraunces":       FONTS_DIR / "Fraunces.ttf",
    "Fraunces-Italic": FONTS_DIR / "Fraunces-Italic.ttf",
    "Inter":          FONTS_DIR / "Inter-Regular.ttf",
    "Inter-Bold":     FONTS_DIR / "Inter-Bold.ttf",
    "Inter-Italic":   FONTS_DIR / "Inter-Italic.ttf",
    "JetBrains Mono": FONTS_DIR / "JetBrainsMono-Regular.ttf",
}


def font_for(name: str) -> str:
    """Return the best available family from the embedded TTFs or a fallback."""
    if name in _AVAILABLE_FAMILIES:
        return name
    for cand in FALLBACKS.get(name, []):
        if cand in _AVAILABLE_FAMILIES:
            return cand
    return name


def _pil_font(font_name: str, size_pt: float, *, italic=False, bold=False):
    """Load a PIL font for text-measurement. ``size_pt`` is point size and is
    converted to pixels under DPI 100 (1 pt = 1.388 px since slide is rendered
    at 100 dpi but matplotlib treats pt directly). Returns None if the TTF
    isn't available."""
    key = font_name
    if italic and font_name == "Fraunces":
        key = "Fraunces-Italic"
    elif italic and font_name == "Inter":
        key = "Inter-Italic"
    elif bold and font_name == "Inter":
        key = "Inter-Bold"
    path = _TTF_PATHS.get(key)
    if not path or not path.exists():
        path = _TTF_PATHS.get(font_name)
    if not path or not path.exists():
        return None
    try:
        return ImageFont.truetype(str(path), int(size_pt))
    except Exception:
        return None


def _text_width_pt(text: str, font_name: str, size_pt: float,
                    *, italic=False, bold=False) -> float:
    """Return text width in **points** (1pt = 1/72in)."""
    pil_font = _pil_font(font_name, size_pt, italic=italic, bold=bold)
    if pil_font is None:
        return len(text) * size_pt * 0.5
    try:
        bbox = pil_font.getbbox(text)
        return bbox[2] - bbox[0]
    except Exception:
        return len(text) * size_pt * 0.5


def _wrap_text_lines(text: str, max_w_pt: float, font_name: str,
                      size_pt: float, *, italic=False, bold=False) -> list:
    """Wrap ``text`` into a list of lines that each fit within ``max_w_pt``
    when rendered at ``size_pt``. Greedy word-wrap."""
    if not text:
        return [""]
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip() if cur else w
        if _text_width_pt(candidate, font_name, size_pt,
                          italic=italic, bold=bold) <= max_w_pt:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


# ---------------------------------------------------------------------------
# XML namespaces
# ---------------------------------------------------------------------------
NS = {
    "p":  "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a":  "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r":  "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def Q(tag: str) -> str:
    pfx, n = tag.split(":", 1)
    return f"{{{NS[pfx]}}}{n}"


# ---------------------------------------------------------------------------
# Geometry — EMU constants must match palette.py
# ---------------------------------------------------------------------------
SLIDE_W_EMU = 24_384_000
SLIDE_H_EMU = 13_716_000

# Output canvas: 1920×1080 (DPI 100 for ~19.2"×10.8" figure). The PPTX
# canvas is 26.67"×15", so the EMU-to-pixel ratio is:
#   x_px = emu * 1920 / 24_384_000
#   y_px = emu * 1080 / 13_716_000


def emu_to_xfrac(emu: float) -> float:
    return emu / SLIDE_W_EMU


def emu_to_yfrac(emu: float) -> float:
    return emu / SLIDE_H_EMU


# ---------------------------------------------------------------------------
# Shape parsing
# ---------------------------------------------------------------------------

def _hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#").upper()
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)


def _xfrm(sp_xml: etree._Element):
    """Return (x, y, w, h) in EMU for a <p:sp> or <p:pic> child or None if
    not positioned."""
    sp_pr = sp_xml.find("./" + Q("p:spPr")) or sp_xml.find("./p:spPr") or sp_xml.find(".//" + Q("p:spPr"))
    if sp_pr is None:
        return None
    xfrm = sp_pr.find(Q("a:xfrm"))
    if xfrm is None:
        return None
    off = xfrm.find(Q("a:off"))
    ext = xfrm.find(Q("a:ext"))
    if off is None or ext is None:
        return None
    return (
        int(off.get("x", 0)),
        int(off.get("y", 0)),
        int(ext.get("cx", 0)),
        int(ext.get("cy", 0)),
    )


def _solid_fill_color(sp_pr: etree._Element):
    """Extract the solid-fill RGB color (or None) from a <p:spPr> node."""
    sf = sp_pr.find(Q("a:solidFill")) if sp_pr is not None else None
    if sf is None:
        return None
    srgb = sf.find(Q("a:srgbClr"))
    if srgb is not None:
        return _hex_to_rgb("#" + srgb.get("val", "FFFFFF"))
    return None


def _alpha_of(sp_pr: etree._Element) -> float:
    """Extract alpha (0.0–1.0) from <a:solidFill>/<a:srgbClr>/<a:alpha>."""
    sf = sp_pr.find(Q("a:solidFill")) if sp_pr is not None else None
    if sf is None:
        return 1.0
    srgb = sf.find(Q("a:srgbClr"))
    if srgb is None:
        return 1.0
    alpha = srgb.find(Q("a:alpha"))
    if alpha is None:
        return 1.0
    try:
        return int(alpha.get("val", "100000")) / 100_000
    except ValueError:
        return 1.0


def _text_runs(sp: etree._Element):
    """Yield per-paragraph lists of (text, run_props) for a shape."""
    tx = sp.find(".//" + Q("p:txBody"))
    if tx is None:
        return
    for p in tx.findall(Q("a:p")):
        runs = []
        align = "left"
        pPr = p.find(Q("a:pPr"))
        if pPr is not None:
            a = pPr.get("algn")
            if a == "ctr":
                align = "center"
            elif a == "r":
                align = "right"
        for r in p.findall(Q("a:r")):
            t = r.find(Q("a:t"))
            if t is None or t.text is None:
                continue
            rPr = r.find(Q("a:rPr"))
            font = ""
            size = 24
            color = "FFFFFF"
            bold = False
            italic = False
            tracking_em = 0.0
            if rPr is not None:
                if rPr.get("sz") is not None:
                    # OOXML font sizes are in 1/100 pt
                    size = int(rPr.get("sz")) / 100
                bold = rPr.get("b") == "1"
                italic = rPr.get("i") == "1"
                latin = rPr.find(Q("a:latin"))
                if latin is not None:
                    font = latin.get("typeface", "")
                sf = rPr.find(Q("a:solidFill"))
                if sf is not None:
                    srgb = sf.find(Q("a:srgbClr"))
                    if srgb is not None:
                        color = srgb.get("val", "FFFFFF")
                spc = rPr.get("spc")
                if spc is not None:
                    # spc is in 1/100 pt; convert to em-tracking approx.
                    tracking_em = int(spc) / (size * 100) if size else 0
            runs.append({
                "text": t.text or "",
                "font": font, "size": size, "color": color,
                "bold": bold, "italic": italic, "tracking": tracking_em,
                "align": align,
            })
        # also handle paragraph-level break (empty <a:p/>)
        yield (align, runs)


# ---------------------------------------------------------------------------
# Slide rendering
# ---------------------------------------------------------------------------

def _background_color(slide_root: etree._Element) -> tuple:
    bg = slide_root.find(".//" + Q("p:bg"))
    if bg is None:
        return (0.04, 0.04, 0.06)  # default deep
    sf = bg.find(".//" + Q("a:solidFill"))
    if sf is None:
        return (0.04, 0.04, 0.06)
    srgb = sf.find(Q("a:srgbClr"))
    if srgb is None:
        return (0.04, 0.04, 0.06)
    return _hex_to_rgb("#" + srgb.get("val", "0A0A0F"))


def _render_text_box(ax, x_frac, y_frac, w_frac, h_frac, paragraphs,
                      out_pixels=(1920, 1080)):
    """Render a stack of paragraphs inside a box. Honours per-run font,
    size, color, italic/bold, and tracking. Auto-sizes from a top-anchor."""
    if not paragraphs:
        return
    # We render each paragraph in matplotlib points relative to figure size.
    # The figure DPI is 100, slide is 19.2"×10.8" so 1pt = (1/72)"; in axes
    # fractional coords we need to convert via fig height in points.
    fig = ax.figure
    fig_w_pt = fig.get_size_inches()[0] * 72
    fig_h_pt = fig.get_size_inches()[1] * 72

    box_left_pt = x_frac * fig_w_pt
    box_top_pt = (1 - y_frac) * fig_h_pt
    box_w_pt = w_frac * fig_w_pt

    # Walk paragraphs top-down, wrapping each. Use va="top" so the cap of
    # the first line sits at box_top exactly (matches PowerPoint's textbox
    # top anchor behaviour).
    y_cursor_pt = box_top_pt
    for align, runs in paragraphs:
        if not runs:
            y_cursor_pt -= 14  # empty paragraph gap
            continue
        sizes = [r["size"] for r in runs]
        line_h_pt = max(sizes) * 1.25
        primary = runs[0]
        concat_text = "".join(r["text"] for r in runs)
        wrapped = _wrap_text_lines(
            concat_text, box_w_pt,
            primary["font"], primary["size"],
            italic=primary["italic"], bold=primary["bold"])
        for line in wrapped:
            if align == "left":
                x_anchor_pt = box_left_pt
                ha = "left"
            elif align == "right":
                x_anchor_pt = box_left_pt + box_w_pt
                ha = "right"
            else:
                x_anchor_pt = box_left_pt + box_w_pt / 2
                ha = "center"
            ax.text(x_anchor_pt / fig_w_pt, y_cursor_pt / fig_h_pt,
                    line,
                    transform=ax.transAxes,
                    ha=ha, va="top",
                    fontsize=primary["size"],
                    fontfamily=font_for(primary["font"]) if primary["font"] else "sans-serif",
                    color=("#" + primary["color"]),
                    style="italic" if primary["italic"] else "normal",
                    weight=("bold" if primary["bold"] else "normal"),
                    transform_rotates_text=False,
                    zorder=10,
                    wrap=False)
            y_cursor_pt -= line_h_pt


def render_slide(slide_xml: bytes, zip_obj: zipfile.ZipFile,
                 slide_rels_xml: Optional[bytes],
                 out_path: Path) -> None:
    root = etree.fromstring(slide_xml)
    bg_color = _background_color(root)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor(bg_color)

    # Build a rels map for picture lookups
    rels_map = {}
    if slide_rels_xml is not None:
        rels_root = etree.fromstring(slide_rels_xml)
        rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        for r in rels_root.findall(f"{{{rel_ns}}}Relationship"):
            rels_map[r.get("Id")] = r.get("Target")

    # Walk shapes in document order. We render rectangles, pictures, and
    # textboxes; everything else is skipped (the deck doesn't use other
    # shape types).
    sp_tree = root.find(".//" + Q("p:spTree"))
    if sp_tree is None:
        fig.savefig(out_path, dpi=100, facecolor=bg_color)
        plt.close(fig)
        return

    for child in sp_tree:
        tag = etree.QName(child).localname
        if tag == "pic":
            _render_picture(ax, child, zip_obj, rels_map)
        elif tag == "sp":
            _render_shape(ax, child)
        # ignore groups, connectors, etc.

    fig.savefig(out_path, dpi=100, facecolor=bg_color)
    plt.close(fig)


def _render_shape(ax, sp: etree._Element):
    sp_pr = sp.find(Q("p:spPr"))
    if sp_pr is None:
        return
    xfrm = sp_pr.find(Q("a:xfrm"))
    if xfrm is not None:
        off = xfrm.find(Q("a:off"))
        ext = xfrm.find(Q("a:ext"))
        if off is not None and ext is not None:
            x = int(off.get("x", 0))
            y = int(off.get("y", 0))
            w = int(ext.get("cx", 0))
            h = int(ext.get("cy", 0))
            x_f = emu_to_xfrac(x)
            y_f = emu_to_yfrac(y)
            w_f = emu_to_xfrac(w)
            h_f = emu_to_yfrac(h)
            # rectangle?
            prst = sp_pr.find(Q("a:prstGeom"))
            if prst is not None and prst.get("prst") == "rect":
                color = _solid_fill_color(sp_pr)
                alpha = _alpha_of(sp_pr)
                if color is not None:
                    rect = patches.Rectangle(
                        (x_f, 1 - y_f - h_f), w_f, h_f,
                        facecolor=color, edgecolor=None, alpha=alpha,
                        linewidth=0, zorder=2)
                    ax.add_patch(rect)
                # border
                ln = sp_pr.find(Q("a:ln"))
                if ln is not None:
                    line_fill = ln.find(Q("a:solidFill"))
                    if line_fill is not None:
                        srgb = line_fill.find(Q("a:srgbClr"))
                        if srgb is not None:
                            edge = _hex_to_rgb("#" + srgb.get("val", "FFFFFF"))
                            rect = patches.Rectangle(
                                (x_f, 1 - y_f - h_f), w_f, h_f,
                                facecolor=(0, 0, 0, 0), edgecolor=edge,
                                linewidth=int(ln.get("w", 12700)) / 12700,
                                zorder=3)
                            ax.add_patch(rect)
            # text inside the shape
            paragraphs = list(_text_runs(sp))
            if paragraphs:
                _render_text_box(ax, x_f, y_f, w_f, h_f, paragraphs)


def _render_picture(ax, pic: etree._Element, zip_obj, rels_map):
    xy = _xfrm(pic)
    if xy is None:
        return
    x, y, w, h = xy
    x_f = emu_to_xfrac(x)
    y_f = emu_to_yfrac(y)
    w_f = emu_to_xfrac(w)
    h_f = emu_to_yfrac(h)

    # find the embedded blip rId
    blip = pic.find(".//" + Q("a:blip"))
    if blip is None:
        return
    rid = blip.get(Q("r:embed")) or blip.get(f"{{{NS['r']}}}embed")
    if not rid:
        return
    target = rels_map.get(rid)
    if not target:
        return
    # resolve relative to ppt/slides/
    if target.startswith(".."):
        zip_path = "ppt/" + target[3:]
    elif target.startswith("/"):
        zip_path = target[1:]
    else:
        zip_path = "ppt/slides/" + target
    try:
        img_bytes = zip_obj.read(zip_path)
    except KeyError:
        return
    try:
        pil = Image.open(io.BytesIO(img_bytes))
    except Exception:
        return
    arr = pil.convert("RGBA") if pil.mode != "RGBA" else pil
    ax.imshow(arr, extent=(x_f, x_f + w_f, 1 - y_f - h_f, 1 - y_f),
              zorder=1, aspect="auto")


# ---------------------------------------------------------------------------
# Public driver
# ---------------------------------------------------------------------------

def render_all(pptx_path: Path = PPTX, out_dir: Path = PREVIEWS,
                only: Optional[list[int]] = None) -> list[Path]:
    out_dir.mkdir(exist_ok=True, parents=True)
    rendered: list[Path] = []
    SLIDE_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
    with zipfile.ZipFile(pptx_path) as z:
        slide_names = sorted(
            (n for n in z.namelist() if SLIDE_RE.match(n)),
            key=lambda n: int(SLIDE_RE.match(n).group(1)))
        for name in slide_names:
            idx = int(SLIDE_RE.match(name).group(1))
            if only and idx not in only:
                continue
            rels_name = f"ppt/slides/_rels/slide{idx}.xml.rels"
            rels_xml = z.read(rels_name) if rels_name in z.namelist() else None
            out = out_dir / f"slide_{idx:02d}.png"
            render_slide(z.read(name), z, rels_xml, out)
            rendered.append(out)
            print(f"  · slide_{idx:02d}.png")
    return rendered


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else None
    rendered = render_all(only=only)
    print(f"\n  ✓ rendered {len(rendered)} slides to {PREVIEWS}")
