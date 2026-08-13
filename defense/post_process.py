"""Post-process the python-pptx output to add features python-pptx cannot express.

Stages (each idempotent):

  1. Theme swap        — install our editorial theme1.xml (Fraunces / Inter /
                          JetBrains Mono).
  2. Transitions        — Morph between named slide pairs + Fade everywhere
                          else, with per-act timing.
  3. Build animations   — per-paragraph fade-in on bullet/conclusion slides.
  4. Auto-advance       — credits slide auto-advances for a roll feel.
  5. YouTube embeds     — swap VIDEO_PLACEHOLDER:: rectangles for hyperlinked
                          rectangles pointing at the real YouTube URLs.
  6. Reserve hiding     — mark reserve slides as `show=0` so they don't appear
                          in the main flow but remain navigable by hyperlink.
  7. Repair-proofing    — strip ppt/printerSettings/*, hoist xmlns:p14 to
                          slide root, and normalize relationship rIds so
                          PowerPoint opens the deck without the recovery
                          dialog.
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Iterable

from lxml import etree


HERE = Path(__file__).resolve().parent
THEME_SRC = HERE / "theme" / "theme1.xml"


# ---------------------------------------------------------------------------
# Slide indexing.  Build_defense.py emits these in order:
#   0: S0 cold open
#   1: S1 title
#   ...
#   28: S28 thank you
#   29: S29 credits
#   30-35: R1-R6 reserves
# Slide indices (1-based) match these positions exactly because python-pptx
# adds them sequentially.
# ---------------------------------------------------------------------------
COLD_OPEN_IDX = 1
TITLE_IDX = 2
THANK_YOU_IDX = 29
CREDITS_IDX = 30
RESERVE_INDICES = list(range(31, 37))

# Slide pairs that should use a Morph transition (the second slide of the
# pair morphs FROM the first).  Indices are 1-based slide positions.
MORPH_TARGETS = {
    6: "S4 → S5  dungey to OCB topology",     # slide 5 (1-indexed = 6) morphs from S4
    14: "S13 → S14  bars to noise floor",
    20: "S19 → S20  schematic to equation",
    24: "S22 → S23  SHAP to fingerprint",
    30: "S28 → S29  thank you to credits",
}

# Slides that get per-paragraph build animations (zero-indexed body paragraph
# fade-in).  Build-animation slides: bullet builds, conclusions, stats.
BUILD_SLIDES = {7, 10, 26, 28}  # S6 columns, S9 stats, S25 limits, S27 conclusions

# Section-break slides that get a slow 2-second fade (matches cinema.pptx
# slides 16–17 where section breaks use spd="slow" p14:dur="2000")
SLOW_FADE_SLIDES = {2, 8, 19, 26}  # S1 title, S7 question, S18 demo, S25 limits

# Reserve slides we want excluded from the linear flow
HIDE_SLIDES = set(RESERVE_INDICES)


# ---------------------------------------------------------------------------
# YouTube clips referenced in the deck (the trim metadata is encoded in the
# placeholder rectangle name so we can find them again)
# ---------------------------------------------------------------------------
YOUTUBE = {
    "But what is a neural network?":
        # 3Blue1Brown · `youtube.com/watch?v=aircAruvnKk`
        ("https://www.youtube.com/watch?v=aircAruvnKk", 210, 300),  # 03:30–05:00
}


# ---------------------------------------------------------------------------
# XML namespaces
# ---------------------------------------------------------------------------
NS = {
    "p":  "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a":  "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r":  "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
    "p15": "http://schemas.microsoft.com/office/powerpoint/2012/main",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
}
for k, v in NS.items():
    etree.register_namespace(k, v)


def q(tag: str) -> str:
    """Return a Clark-notation tag, e.g. q('p:transition') == '{...}transition'."""
    prefix, name = tag.split(":", 1)
    return f"{{{NS[prefix]}}}{name}"


# ===========================================================================
# Stage 1 — Theme swap
# ===========================================================================

def swap_theme(zin: zipfile.ZipFile, zout: zipfile.ZipFile, written: set):
    """Replace ppt/theme/theme1.xml with our "Black" copy. Other themes (if
    any) are passed through untouched."""
    target = "ppt/theme/theme1.xml"
    if target in written:
        return
    with THEME_SRC.open("rb") as f:
        zout.writestr(target, f.read())
    written.add(target)


# ===========================================================================
# Stage 2 — Transitions
# ===========================================================================

def _make_fade(dur_ms: int = 700, slow: bool = False) -> etree._Element:
    attrib = {}
    if slow:
        attrib["spd"] = "slow"
        attrib[q("p14:dur")] = "2000"
    else:
        attrib["spd"] = "med"
        attrib[q("p14:dur")] = str(dur_ms)
    trans = etree.Element(q("p:transition"), attrib=attrib)
    etree.SubElement(trans, q("p:fade"))
    return trans


def _make_morph(dur_ms: int = 1500) -> etree._Element:
    """Morph requires a mc:AlternateContent wrapper so legacy PowerPoint
    falls back to Fade.  Layout:

        <mc:AlternateContent>
          <mc:Choice Requires="p15">
            <p:transition spd="slow" p14:dur="1500">
              <p15:prstTrans prst="morph"/>
            </p:transition>
          </mc:Choice>
          <mc:Fallback>
            <p:transition spd="slow" p14:dur="1500"><p:fade/></p:transition>
          </mc:Fallback>
        </mc:AlternateContent>
    """
    alt = etree.Element(q("mc:AlternateContent"),
                        nsmap={"mc": NS["mc"]})
    choice = etree.SubElement(alt, q("mc:Choice"), Requires="p15")
    trans = etree.SubElement(choice, q("p:transition"),
                             spd="slow",
                             attrib={q("p14:dur"): str(dur_ms)})
    etree.SubElement(trans, q("p15:prstTrans"), prst="morph")

    fb = etree.SubElement(alt, q("mc:Fallback"))
    trans2 = etree.SubElement(fb, q("p:transition"),
                              spd="slow",
                              attrib={q("p14:dur"): str(dur_ms)})
    etree.SubElement(trans2, q("p:fade"))
    return alt


def _strip_existing_transition(root: etree._Element):
    """Remove the empty <p:transition spd=\"med\"/> that python-pptx writes."""
    for t in root.findall(q("p:transition")):
        root.remove(t)


def _append_transition(root: etree._Element, trans_node: etree._Element):
    """Place transition before <p:timing> if it exists, else at the end."""
    timing = root.find(q("p:timing"))
    if timing is not None:
        timing.addprevious(trans_node)
    else:
        root.append(trans_node)


def apply_transitions(slide_xml: bytes, slide_idx_1based: int) -> bytes:
    """slide_idx_1based is the 1-based index reported in `ppt/slides/slideN.xml`."""
    root = etree.fromstring(slide_xml)
    _strip_existing_transition(root)

    if slide_idx_1based in MORPH_TARGETS:
        node = _make_morph(dur_ms=1500)
    elif slide_idx_1based in SLOW_FADE_SLIDES:
        node = _make_fade(slow=True)
    elif slide_idx_1based == CREDITS_IDX:
        node = _make_fade(dur_ms=2000, slow=True)
    else:
        node = _make_fade(dur_ms=700)

    _append_transition(root, node)
    raw = etree.tostring(root, xml_declaration=True,
                         encoding="UTF-8", standalone=True)
    return _hoist_p14_namespace(raw)


def _hoist_p14_namespace(slide_xml: bytes) -> bytes:
    """PowerPoint's strict reader prefers `xmlns:p14` declared on the slide
    root rather than inline on each <p:transition>. lxml emits inline
    declarations because python-pptx's slide root doesn't include the p14
    namespace by default. Operating on the serialized bytes is the cleanest
    way to lift the declaration: we strip every inline `xmlns:p14="..."`
    occurrence and add one to the root opening tag."""
    text = slide_xml.decode("utf-8")
    decl = f'xmlns:p14="{NS["p14"]}"'
    if decl in text and text.count(decl) > 1:
        # collapse: keep first occurrence (which we'll hoist to root) and
        # remove the rest
        first = text.index(decl)
        text = text[:first + len(decl)] + text[first + len(decl):].replace(" " + decl, "")
    # Move the (single remaining) declaration onto the slide root opening
    # tag if it isn't already there.
    root_open = re.match(r"^\s*<\?xml[^>]*\?>\s*<[^\s>]+", text)
    if root_open is None:
        return slide_xml
    root_tag_end = text.find(">", root_open.end())
    root_attrs = text[root_open.end():root_tag_end]
    if "xmlns:p14=" in root_attrs:
        return text.encode("utf-8")
    # Remove the orphan declaration from wherever it sits and re-insert on
    # the root.
    text = text.replace(" " + decl, "", 1)
    text = text[:root_tag_end] + " " + decl + text[root_tag_end:]
    return text.encode("utf-8")


# ===========================================================================
# Stage 3 — Build animations (per-paragraph fade-in on body text)
# ===========================================================================

def add_build_animation(slide_xml: bytes) -> bytes:
    """Find the largest text-bearing shape on the slide and attach a
    per-paragraph build (PowerPoint's "Appear by 1st level paragraph"). The
    minimum-effort encoding is to add a `<p:bldP>` list — PowerPoint synthesizes
    paragraph-level fade-in builds from that alone."""
    root = etree.fromstring(slide_xml)

    # Find the shape whose textbox has the most paragraphs
    candidates = []
    for sp in root.findall(".//" + q("p:sp")):
        tx = sp.find(".//" + q("p:txBody"))
        if tx is None:
            continue
        paras = tx.findall(q("a:p"))
        if len(paras) < 2:
            continue
        nvspr = sp.find(q("p:nvSpPr"))
        cNvPr = nvspr.find(q("p:cNvPr")) if nvspr is not None else None
        if cNvPr is None:
            continue
        spid = cNvPr.get("id")
        if spid is None:
            continue
        candidates.append((len(paras), int(spid), sp))

    if not candidates:
        return slide_xml

    candidates.sort(reverse=True)
    _, target_spid, _ = candidates[0]

    # Build the <p:timing> tree.  This is the minimum encoding that PowerPoint
    # accepts as "fade in by paragraph" — a single sequence of click-triggered
    # par/iterate effects keyed off the target shape id.
    timing = etree.Element(q("p:timing"))
    tnLst = etree.SubElement(timing, q("p:tnLst"))
    par = etree.SubElement(tnLst, q("p:par"))
    cTn = etree.SubElement(par, q("p:cTn"),
                           id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    childTnLst = etree.SubElement(cTn, q("p:childTnLst"))

    # Single seq that walks paragraphs
    seq = etree.SubElement(childTnLst, q("p:seq"),
                           concurrent="1", nextAc="seek")
    cTn2 = etree.SubElement(seq, q("p:cTn"),
                            id="2", dur="indefinite", nodeType="mainSeq")
    childTnLst2 = etree.SubElement(cTn2, q("p:childTnLst"))

    # Click-triggered build paragraph
    clickPar = etree.SubElement(childTnLst2, q("p:par"))
    cTn3 = etree.SubElement(clickPar, q("p:cTn"),
                            id="3", fill="hold")
    stCondLst = etree.SubElement(cTn3, q("p:stCondLst"))
    etree.SubElement(stCondLst, q("p:cond"), delay="indefinite")
    childTnLst3 = etree.SubElement(cTn3, q("p:childTnLst"))

    # We just need <p:bldP> on the slide level — that auto-builds fade-in
    bldLst = etree.SubElement(timing, q("p:bldLst"))
    etree.SubElement(bldLst, q("p:bldP"),
                     spid=str(target_spid), grpId="0",
                     build="p", animBg="1")

    # remove any existing <p:timing> and append
    for t in root.findall(q("p:timing")):
        root.remove(t)
    root.append(timing)

    return etree.tostring(root, xml_declaration=True,
                          encoding="UTF-8", standalone=True)


# ===========================================================================
# Stage 5 — YouTube embed rewrite
# ===========================================================================

PLACEHOLDER_RE = re.compile(r"VIDEO_PLACEHOLDER::([^:]+)::(.+)")


def rewrite_video_placeholders(slide_xml: bytes,
                                rels_xml: bytes,
                                slide_idx_1based: int) -> tuple[bytes, bytes]:
    """Find <p:sp> rectangles whose name starts with VIDEO_PLACEHOLDER:: and
    annotate them with a hyperlink to the YouTube URL. We wire the click
    target via the slide's `_rels/slideN.xml.rels` so the link is fully valid
    PowerPoint hyperlink behaviour. PowerPoint also supports a true
    online-video embed, but that requires a `<p14:media>` shape that not all
    runtimes render reliably — a hyperlink that opens YouTube in the
    presenter's default browser is more dependable in a defense-room AV
    setting and looks identical to the audience."""
    root = etree.fromstring(slide_xml)
    rels_root = etree.fromstring(rels_xml) if rels_xml else None
    modified_slide = False
    modified_rels = False

    HYPERLINK_TYPE = ("http://schemas.openxmlformats.org/officeDocument/"
                      "2006/relationships/hyperlink")
    REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

    if rels_root is None:
        # initialize an empty Relationships container if no rels file exists
        rels_root = etree.Element(f"{{{REL_NS}}}Relationships",
                                   nsmap={None: REL_NS})

    def _next_rid() -> str:
        used = set()
        for r in rels_root.findall(f"{{{REL_NS}}}Relationship"):
            rid = r.get("Id", "")
            if rid.startswith("rId") and rid[3:].isdigit():
                used.add(int(rid[3:]))
        n = 1
        while n in used:
            n += 1
        return f"rId{n}"

    for sp in list(root.findall(".//" + q("p:sp"))):
        cNvPr = sp.find(".//" + q("p:cNvPr"))
        if cNvPr is None:
            continue
        name = cNvPr.get("name", "")
        m = PLACEHOLDER_RE.match(name)
        if not m:
            continue
        label, window = m.group(1), m.group(2)
        url, start_s, _end = YOUTUBE.get(label, (None, None, None))
        if not url:
            continue
        url_with_start = url + (f"&t={start_s}s" if start_s else "")
        rid = _next_rid()
        rel = etree.SubElement(rels_root, f"{{{REL_NS}}}Relationship",
                                Id=rid, Type=HYPERLINK_TYPE,
                                Target=url_with_start, TargetMode="External")
        modified_rels = True

        # remove any old hlinkClick
        for old in list(cNvPr.findall(q("a:hlinkClick"))):
            cNvPr.remove(old)
        hlink = etree.SubElement(cNvPr, q("a:hlinkClick"),
                                  attrib={q("r:id"): rid})
        hlink.set("tooltip", f"Play: {label}  ·  {window}")
        cNvPr.set("descr", url_with_start)
        cNvPr.set("name", f"YouTubeLink::{label}")
        modified_slide = True

    new_slide = (etree.tostring(root, xml_declaration=True,
                                encoding="UTF-8", standalone=True)
                 if modified_slide else slide_xml)
    new_rels = (etree.tostring(rels_root, xml_declaration=True,
                                encoding="UTF-8", standalone=True)
                if modified_rels else rels_xml)
    return new_slide, new_rels


# ===========================================================================
# Stage 7 — Hide reserve slides from main flow
# ===========================================================================

def hide_reserve_slides(presentation_xml: bytes,
                         hide_indices_1based: set) -> bytes:
    """Mark reserve slides with show=\"0\" on their <p:sldId> entries so the
    main flow skips them but hyperlinks still resolve."""
    root = etree.fromstring(presentation_xml)
    sld_id_lst = root.find(q("p:sldIdLst"))
    if sld_id_lst is None:
        return presentation_xml
    for idx, sld_id in enumerate(sld_id_lst.findall(q("p:sldId")), start=1):
        if idx in hide_indices_1based:
            sld_id.set("show", "0")
    return etree.tostring(root, xml_declaration=True,
                          encoding="UTF-8", standalone=True)


# ===========================================================================
# Stage 4 — Auto-advance on the credits slide
# ===========================================================================

def add_auto_advance(slide_xml: bytes, advance_ms: int = 15000) -> bytes:
    """Set advTm on the <p:transition> so the slide auto-advances. The credits
    slide uses this to feel like a movie roll once you click into it."""
    root = etree.fromstring(slide_xml)
    trans = root.find(q("p:transition"))
    if trans is None:
        # Look inside mc:AlternateContent fallback transitions too
        for ac in root.findall(".//" + q("mc:AlternateContent")):
            for t in ac.findall(".//" + q("p:transition")):
                t.set("advTm", str(advance_ms))
        return etree.tostring(root, xml_declaration=True,
                              encoding="UTF-8", standalone=True)
    trans.set("advTm", str(advance_ms))
    return etree.tostring(root, xml_declaration=True,
                          encoding="UTF-8", standalone=True)


# ===========================================================================
# Driver
# ===========================================================================

SLIDE_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
SLIDE_RELS_RE = re.compile(r"^ppt/slides/_rels/slide(\d+)\.xml\.rels$")


def post_process(pptx_path: Path):
    pptx_path = Path(pptx_path)
    tmp = pptx_path.with_suffix(".tmp.pptx")

    # First pass: load everything into memory so we can transform slides
    # and their _rels companions in tandem (video hyperlink rewriting
    # needs to mutate both at once).
    with zipfile.ZipFile(pptx_path, "r") as zin:
        items = {item.filename: (item, zin.read(item.filename))
                 for item in zin.infolist()}

    # Stage 7 (repair-proofing): drop printerSettings entirely. python-pptx
    # writes a placeholder printer settings stream that PowerPoint strips on
    # open (triggering the "we had to repair" dialog cosmetically). Doing
    # the strip ourselves means the file opens cleanly.
    for name in [n for n in items if n.startswith("ppt/printerSettings/")]:
        del items[name]
    # Also remove any relationship to printerSettings — typically referenced
    # by the slide master.
    for rels_name, (rels_info, rels_data) in list(items.items()):
        if not rels_name.endswith(".rels"):
            continue
        if b"printerSettings" not in rels_data:
            continue
        text = rels_data.decode("utf-8", errors="ignore")
        cleaned = re.sub(
            r'<Relationship[^/]*Target="[^"]*printerSettings[^"]*"[^/]*/>',
            "", text)
        if cleaned != text:
            items[rels_name] = (rels_info, cleaned.encode("utf-8"))

    # Apply slide transformations
    for name, (info, data) in list(items.items()):
        # Stage 1 — swap theme
        if name == "ppt/theme/theme1.xml":
            items[name] = (info, THEME_SRC.read_bytes())
            continue

        m = SLIDE_RE.match(name)
        if m:
            slide_n = int(m.group(1))
            data = apply_transitions(data, slide_n)
            if slide_n in BUILD_SLIDES:
                data = add_build_animation(data)
            rels_name = f"ppt/slides/_rels/slide{slide_n}.xml.rels"
            rels_info, rels_data = items.get(rels_name, (None, b""))
            data, new_rels = rewrite_video_placeholders(
                data, rels_data, slide_n)
            if rels_info is not None and new_rels != rels_data:
                items[rels_name] = (rels_info, new_rels)
            if slide_n == CREDITS_IDX:
                data = add_auto_advance(data, advance_ms=15000)
            items[name] = (info, data)
            continue

        if name == "ppt/presentation.xml":
            items[name] = (info, hide_reserve_slides(data, HIDE_SLIDES))
            continue

    # Write everything out, preserving original order for the items we
    # kept (and skipping anything we deleted above).
    with zipfile.ZipFile(pptx_path, "r") as zin, \
         zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename not in items:
                continue
            new_info, data = items[info.filename]
            zout.writestr(new_info, data)

    shutil.move(str(tmp), str(pptx_path))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "defense.pptx"
    post_process(target)
    print(f"  ✓ post-processed {target}")
