"""Citation engine for the defense deck.

Reads ``thesis.bib`` and produces author-year short refs for every cite key, then
hand-curates a `{slide_id: [short_refs]}` mapping for the slides that should
carry a citation strip.

Why a hand-curated mapping (instead of scanning ``thesis.tex``)?  The slide
narrative is a compressed remix of the thesis — many slides distill several
sections at once, and conversely some thesis sections only land in reserves.
We want the citation list per slide to match the *spoken* references, not the
literal source-section bibliography.  Hand-curation keeps the strip tight (2–4
refs max) and makes proof-reading easy.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List


HERE = Path(__file__).resolve().parent
DEFENSE_ROOT = HERE.parent
THESIS_BIB = DEFENSE_ROOT.parent / "thesis.bib"
CITATIONS_JSON = HERE / "citations.json"


# ---------------------------------------------------------------------------
# BibTeX parser — proper brace-balanced extraction (entries may be on a single
# line or span many lines, and titles/authors may contain nested braces like
# ``{DMSP} Special Sensor {J}``).
# ---------------------------------------------------------------------------


def _clean_value(v: str) -> str:
    """Strip braces/quotes from a BibTeX field value and unmunge LaTeX."""
    v = v.strip()
    while v and v[0] in "{\"" and v[-1] in "}\"":
        v = v[1:-1].strip()
    # accent macros: \'e -> e, \"a -> a, \`o -> o, \H{o} -> o, \^{e} -> e
    v = re.sub(r"\\['`\"^~=.uvHctdbk]\s*\{?([A-Za-z])\}?", r"\1", v)
    # other LaTeX commands: drop them
    v = re.sub(r"\\[a-zA-Z]+\s*", "", v)
    v = v.replace("{", "").replace("}", "")
    v = re.sub(r"\s+", " ", v).strip()
    return v


def _split_fields(body: str) -> Dict[str, str]:
    """Split a balanced BibTeX entry body into ``field=value`` pairs."""
    fields: Dict[str, str] = {}
    i, n = 0, len(body)
    while i < n:
        # skip leading whitespace and commas
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        # parse field name
        j = i
        while j < n and (body[j].isalnum() or body[j] == "_"):
            j += 1
        if j == i:
            i += 1
            continue
        name = body[i:j].lower()
        i = j
        # skip whitespace + '='
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i >= n or body[i] != "=":
            continue
        i += 1
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        # value can be braced, quoted, or a bare token
        if body[i] == "{":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            value = body[i:j]  # includes outer braces
            i = j
        elif body[i] == '"':
            j = i + 1
            while j < n and body[j] != '"':
                j += 1
            value = body[i:j + 1]
            i = j + 1
        else:
            j = i
            while j < n and body[j] not in ",\n":
                j += 1
            value = body[i:j]
            i = j
        fields[name] = _clean_value(value)
    return fields


def parse_bib(bib_path: Path = THESIS_BIB) -> Dict[str, Dict[str, str]]:
    """Return ``{cite_key: {field: value}}`` for every @entry{...} in the bib.

    Uses an explicit brace-balanced scan so entries can be one-liners or
    multi-line, and nested braces in field values are respected.
    """
    text = bib_path.read_text(encoding="utf-8")
    # strip whole-line %% comments
    text = re.sub(r"^\s*%.*$", "", text, flags=re.MULTILINE)
    entries: Dict[str, Dict[str, str]] = {}
    i, n = 0, len(text)
    while i < n:
        # find next "@<type>{"
        at = text.find("@", i)
        if at < 0:
            break
        type_start = at + 1
        type_end = type_start
        while type_end < n and text[type_end].isalpha():
            type_end += 1
        if type_end == type_start:
            i = at + 1
            continue
        # entry start brace
        k = type_end
        while k < n and text[k] in " \t":
            k += 1
        if k >= n or text[k] != "{":
            i = at + 1
            continue
        depth = 1
        j = k + 1
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            if depth == 0:
                break
            j += 1
        # text[k+1:j] is the entry body, ending right before final '}'
        body = text[k + 1:j]
        comma = body.find(",")
        if comma < 0:
            i = j + 1
            continue
        key = body[:comma].strip()
        fields = _split_fields(body[comma + 1:])
        if key:
            entries[key] = fields
        i = j + 1
    return entries


CORPORATE_HINTS = ("National", "Centers", "Institute", "Laboratory",
                    "Administration", "Office", "Bureau", "Centre",
                    "Committee", "Commission", "Council", "Society",
                    "Foundation", "Group", "Agency", "Authority")

CORPORATE_NICKNAMES = {
    "NOAA National Centers for Environmental Information": "NOAA NCEI",
    "NASA": "NASA",
    "NOAA": "NOAA",
}


def _surname(name: str) -> str:
    """Extract a usable display name from a BibTeX author field.

    - ``Last, First`` -> ``Last``
    - ``First Last`` -> ``Last``
    - ``First Middle Last`` -> ``Last``
    - Corporate author (multi-word with no comma, containing institutional
      keywords) -> the nickname if known, else first two capitalised words.
    """
    name = name.strip()
    if not name:
        return name
    if name in CORPORATE_NICKNAMES:
        return CORPORATE_NICKNAMES[name]
    if "," in name:
        return name.split(",", 1)[0].strip()
    parts = name.split()
    # Heuristic: if any word looks like an institutional noun, treat as a
    # corporate name and abbreviate.
    if any(hint in name for hint in CORPORATE_HINTS):
        # try to find a known nickname substring first
        for nick_key, nick_val in CORPORATE_NICKNAMES.items():
            if nick_key in name:
                return nick_val
        # default: drop "for"/"of" and take the first 2 capitalised words
        caps = [w for w in parts if w[:1].isupper()]
        return " ".join(caps[:2]) if len(caps) >= 2 else parts[0]
    return parts[-1]


def short_ref(entry: Dict[str, str], key: str) -> str:
    """Render an author-year short reference like 'Newell et al. 2007'."""
    raw = entry.get("author") or entry.get("editor") or ""
    authors = [a.strip() for a in raw.split(" and ") if a.strip()]
    year = entry.get("year", "n.d.")
    if not authors:
        title = entry.get("title", key)
        first_word = title.split()[0].strip(".,:") if title else key
        return f"{first_word} {year}"
    # "and others" -> et al. with the first author
    if authors[-1].lower() == "others":
        return f"{_surname(authors[0])} et al. {year}"
    if len(authors) == 1:
        return f"{_surname(authors[0])} {year}"
    if len(authors) == 2:
        return f"{_surname(authors[0])} & {_surname(authors[1])} {year}"
    return f"{_surname(authors[0])} et al. {year}"


# ---------------------------------------------------------------------------
# Curated per-slide citation map.  Keyed by the *slide ID* string defined in
# slides.py — keep these in sync.  Values are lists of bib-keys.
# ---------------------------------------------------------------------------

SLIDE_CITATIONS: Dict[str, List[str]] = {
    # Act I — Stakes & Physics
    "S01_cold_open":        [],
    "S02_stakes":           ["Pulkkinen2017_NASA_SWWP_Roadmap"],
    "S03_magnetosphere":    ["Kivelson1995Introduction", "Parker1958Solar"],
    "S04_dungey":           ["dungey1961"],
    "S05_ocb_definition":   ["Sotirelis_Newell_2000", "Chisham2008_OCB_review"],
    "S06_why_predict":      ["CowleyLockwood1992", "Milan2003_PCAP",
                              "Lockwood2021_ECPC", "milan2015"],
    "S07_measurement":      ["Sotirelis_Newell_2000", "Greenwald1995_SuperDARN",
                              "Mende2003_IMAGEFUV", "Anderson2014_AMPERE",
                              "Chisham2022_BoundariesFromAuroralImages"],

    # Act II — Data & Problem Framing
    "S08_dmsp":             ["Redmon2017_DMSP", "NOAA_NCEI_DMSP_2017",
                              "Hardy1985_SSJ"],
    "S09_data_biases":      ["Longden2014_OCB_MLT"],
    "S10_eight_sectors":    [],
    "S11_omni_drivers":     ["King_Papitashvili_2020", "Newell2007",
                              "Akasofu1981_Epsilon"],
    "S12_features":         ["Newell2007", "shepherd2014aacgm"],

    # Intermission
    "S13_3b1b_nn":          [],
    "S14_poll":             [],

    # Act III — Methodology
    "S15_three_paradigms":  ["chen2016", "breiman2001", "tibshirani1996",
                              "Vovk2005_Conformal"],
    "S16_xgboost_quantile": ["chen2016", "pedregosa2011sklearn"],
    "S17_conformal":        ["Vovk2005_Conformal", "Lei2018_DistFree"],
    "S18_piml_residual":    ["raissi2019pinn", "willard2022piml",
                              "CowleyLockwood1992"],

    # Act IV — Results
    "S19_headline":         [],
    "S20_residuals":        [],
    "S21_classification":   ["Boakes2008"],
    "S22_shap":             ["lundberg2017shap"],
    "S23_global_maps":      ["shepherd2014aacgm"],
    "S24_storm":            ["Tulegenov2023_StormtimePCB",
                              "Gruet2018_DstML"],
    "S25_dayside_nightside":["Milan2007_DungeyRates",
                              "Longden2014_OCB_MLT",
                              "Baker1996_NeutralLine"],

    # Act V — Demo, Implications, Close
    "S26_3b1b_grad":        [],
    "S27_demo":             [],
    "S28_limitations":      ["Camporeale2019", "Sotirelis2017"],
    "S29_implications":     ["Pulkkinen2017_NASA_SWWP_Roadmap",
                              "Coughlan2025_Drivers_GroundField",
                              "Feng2025_KpML_AuroralOval"],
    "S30_conclusion":       [],

    # Outro
    "S31_acknowledgements": [],
    "S32_credits":          [],

    # Reserve slides
    "R1_hyperparameters":   ["chen2016", "kingma2015adam"],
    "R2_variants":          ["wolpert1992_stacking"],
    "R3_overfit":           ["chen2016"],
    "R4_per_sector":        [],
    "R5_reconciliation":    ["Boakes2008", "Ding2017_AuroraML",
                              "Tian2020_AuroralDL"],
    "R6_easter_egg":        [],
}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def build_citation_map(bib_path: Path = THESIS_BIB) -> Dict[str, List[str]]:
    """Resolve cite-keys to human-readable short refs per slide."""
    entries = parse_bib(bib_path)
    out: Dict[str, List[str]] = {}
    missing: List[str] = []
    for slide_id, keys in SLIDE_CITATIONS.items():
        resolved = []
        for k in keys:
            if k not in entries:
                missing.append(f"{slide_id} -> {k}")
                continue
            resolved.append(short_ref(entries[k], k))
        out[slide_id] = resolved
    if missing:
        raise RuntimeError("Missing cite keys (fix in thesis.bib or remove "
                           "from SLIDE_CITATIONS): " + "; ".join(missing))
    return out


def write_citations_json() -> Path:
    cmap = build_citation_map()
    CITATIONS_JSON.write_text(json.dumps(cmap, indent=2) + "\n",
                              encoding="utf-8")
    return CITATIONS_JSON


def short_refs_for(slide_id: str) -> List[str]:
    """Used by build_defense.py to grab the citation strip text for a slide."""
    if not CITATIONS_JSON.exists():
        write_citations_json()
    cmap = json.loads(CITATIONS_JSON.read_text(encoding="utf-8"))
    return cmap.get(slide_id, [])


if __name__ == "__main__":
    p = write_citations_json()
    cmap = json.loads(p.read_text())
    n_cited = sum(1 for v in cmap.values() if v)
    n_refs = sum(len(v) for v in cmap.values())
    print(f"  citations.json -> {p}")
    print(f"  slides with citations: {n_cited}/{len(cmap)}")
    print(f"  total refs: {n_refs}")
    for sid, refs in cmap.items():
        if refs:
            print(f"    {sid:25s} {', '.join(refs)}")
