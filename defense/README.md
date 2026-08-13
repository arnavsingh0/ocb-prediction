# Defense deck  ·  Arnav Singh

A 30-minute, **38-slide** (30 visible + 6 reserve + 2 outro) cinematic
thesis defense. The visual system is a deliberate redesign on top of the
vocabulary of [`cinema.pptx`](../cinema.pptx) — the CINEMA mission proposal
this thesis cites as future work — closing the narrative loop without
copying any of its proprietary content.

The deck delivers Acts I–V of the thesis in editorial typography (Fraunces
+ Inter + JetBrains Mono), pairs every claim with a citation from
[`thesis.bib`](../thesis.bib), and is shipped with a **PNG previewer** so
every slide is reviewed visually before it ships to PowerPoint.

## Repo layout

```
defense/
├── build_defense.py            ← entry point  ·  emits defense.pptx
├── post_process.py             ← Morph, builds, theme, p14-hoist, printerSettings-strip,
│                                 YouTube hyperlinks
├── defense.pptx                ← built artifact
│
├── build/                      ← deck-builder helpers
│   ├── palette.py              ← color + typography tokens (dark + light "research" mode)
│   ├── shapes.py               ← layout primitives (chrome, hero_card, metric_strip,
│   │                            driver_strip, citation_strip, video_placeholder, fit_image…)
│   ├── assets.py               ← procedural diagrams + equation images
│   ├── citations.py            ← thesis.bib parser  ·  slide → short-ref map
│   ├── citations.json          ← persisted citation index
│   ├── preview.py              ← matplotlib-based 1920×1080 PNG previewer
│   ├── audit_pptx.py           ← repair-dialog audit  (XML + namespaces + relationships)
│   └── qr.py                   ← QR code generator (Slido, demo URL, repo)
│
├── theme/
│   ├── theme1.xml              ← copied verbatim from cinema.pptx ("Black" palette)
│   └── README.md               ← palette tokens
│
├── assets/
│   ├── fonts/                  ← Fraunces, Inter, JetBrains Mono TTFs (SIL OFL)
│   │   └── LICENSE.md          ← provenance + manual install instructions
│   ├── generated/              ← matplotlib diagrams + equation PNGs
│   └── curated/                ← public-domain still imagery (NASA SVS, Wikimedia, NASA aurora)
│       └── provenance.json     ← URL · license · attribution per file
│
├── figures_link → ../outputs/figures/thesis/
│
├── demo/                       ← Slide 27  ·  live Flask demo  ·  see demo/README.md
├── polls/                      ← Slide 14  ·  Slido poll  ·  see polls/slido_setup.md
├── notes/presenter_script.md   ← per-slide talking points
└── .venv/                      ← isolated venv (Python 3.11 + python-pptx + lxml + matplotlib …)
```

## Build  (one command)

```bash
cd defense
.venv/bin/python build_defense.py
# → defense.pptx  ·  38 slides  ·  ~29 MB (includes embedded video clips)
```

Flags:

  - `--no-regen-assets`   skip the procedural-asset rebuild step
  - `--no-post`           skip Morph / animations / theme swap (raw python-pptx output)

After every build, re-render previews and audit:

```bash
.venv/bin/python build/preview.py     # → previews/slide_NN.png × 38
.venv/bin/python build/audit_pptx.py  # → confirms no repair dialog
```

## Design system

### Typography (SIL OFL)

| Role               | Family            | Notes                                          |
|--------------------|-------------------|------------------------------------------------|
| Display / hero     | **Fraunces**      | Variable serif, opt-size axis. 140 pt hero numbers, 96 pt section titles, 64 pt slide titles. |
| Body / headings    | **Inter**         | 24 pt body. 30 pt large body. 13 pt small caps for UI labels. |
| Data / mono        | **JetBrains Mono**| Tables, code, polling codes (slido.com · code OCB-26). |

> **Fonts are NOT embedded in the .pptx.** PowerPoint's font-embed path is
> a frequent source of "repair dialog" errors and limits the deck to
> Windows-only readers. Instead, the three TTFs live in
> [`assets/fonts/`](assets/fonts/) with a one-step manual install
> documented in [`assets/fonts/LICENSE.md`](assets/fonts/LICENSE.md). On a
> machine without those fonts PowerPoint will substitute Cambria /
> Calibri / Consolas; the deck's grid still holds because every text box
> uses absolute sizing.

### Color palette

Dark "cinematic" base for narrative slides:

  - `BG_DEEP` `#0A0A0F` → `SURFACE_1` `#15151D` → `SURFACE_2` `#1F1F2A`
  - `TEXT_WARM` `#F2F0EC` primary, `TEXT_MUTED` `#9B9BA8` secondary

Light "research" mode for figure / results slides:

  - `CREAM` `#F7F4EE` background, `INK` `#15151D` text, `INK_MUTED` `#5C5C68`

Accents (aurora-inspired + driver palette):

  - `AURORA_TEAL` `#7AE7C7` · `AURORA_CYAN` `#22D3EE` (eyebrows / accents)
  - `CORAL` `#FF8A65` (eyebrow callouts on dark)
  - Driver hues: `Newell #FFB627` · `Bz #5EEAD4` · `AE #FF6B6B` · `MLT #A78BFA`

### Layout primitives (see `build/shapes.py`)

`chrome` · `slide_title` · `eyebrow_strip` · `hero_card` · `metric_strip`
(auto-scales font for column count) · `driver_strip` · `citation_strip` ·
`video_placeholder` (with oval play indicator) · `qr_block` ·
`fit_image` (aspect-preserving fit-in-box) · `data_table` ·
`two_column` · `figure_caption_grid` · `quote_epigraph`.

Every visible slide carries a `chrome` (top eyebrow + act/section ribbon
+ slide number) and a `citation_strip` along the bottom if it makes a
claim. Light/dark mode is selected per slide via `mode="dark"` or
`mode="light"` — the same primitives swap colors automatically.

## Citation policy

`build/citations.py` parses [`thesis.bib`](../thesis.bib) with a
brace-balanced reader, derives an "Author Year" short-ref for every
entry, and maps each slide ID to a hand-curated list of BibTeX keys
inside `SLIDE_CITATIONS`. The result is dumped to
[`build/citations.json`](build/citations.json) on every build for
inspection and version-control.

To add a citation to slide `S15_three_paradigms`:

```python
SLIDE_CITATIONS["S15_three_paradigms"] = [
    "chen2016", "Breiman2001_RF", "Tibshirani1996_Lasso", "Vovk2005_Conformal",
]
```

Rebuild → the strip at the bottom of slide 15 updates automatically.

## Preview workflow

Because matplotlib's text-shaping is slightly different from
PowerPoint's, the previewer registers the same TTFs used in the deck and
implements word-level wrapping using PIL font metrics. Each preview is
1920 × 1080 PNG, rendered straight from the produced `.pptx` (not from a
parallel spec) — what you see is what PowerPoint will show, minus
animations.

```bash
.venv/bin/python build/preview.py
open previews/slide_19.png
```

This is the loop I use to fix typography, spacing, contrast, and
hierarchy issues before the deck ever opens in PowerPoint.

## Repair-dialog audit

`build/audit_pptx.py` verifies, on every artifact:

  1. Every `ppt/slides/*.xml` parses with `lxml`
  2. `ppt/presentation.xml` parses
  3. **No** `ppt/printerSettings/*` entries (these triggered the
     repair-dialog in the original build)
  4. `xmlns:p14` is **hoisted to the slide root** for every slide (no
     inline namespace declarations on `<p:transition>`)
  5. All internal relationship targets exist inside the zip

Run after every clean build:

```bash
.venv/bin/python build/audit_pptx.py
# → audit PASSED — deck should open without the repair dialog
```

## Quick AV checklist (the day of)

1. **Fonts** — install
   [`assets/fonts/`](assets/fonts/) (double-click each TTF on macOS / via
   `Settings → Personalization → Fonts` on Windows). If you don't,
   PowerPoint will substitute and the layout will still hold.
2. **Network** — both the Flask demo (slide 27) and the 3B1B hyperlinks
   (slides 13 + 26) need wifi.
3. **Slido** — open `https://app.sli.do/event/cinemadefense` in a
   browser tab. Edit `defense/build/qr.py` if the URL changed, rerun the
   build.
4. **Live demo** — `cd demo && PYTHONPATH=../.. ../.venv/bin/python app.py`
   then `http://localhost:5000`. Update `qr.py`'s `qr_demo.png` with the
   real laptop IP if you're presenting to a wifi audience.
5. **PowerPoint version** — Morph transitions require PowerPoint 2016+ /
   Keynote 8+ / LibreOffice Impress 7.6+. Older PowerPoint falls back to
   Fade automatically.
6. **Reserve slides** — R1–R6 are hidden from linear flow but still in
   the file. During the talk, type `33 ⏎` for R1 (hyperparameters), `34
   ⏎` for R2 (variant bonus), etc.
7. **Picker** — re-run `cd polls && PYTHONPATH=../.. ../.venv/bin/python
   pick_sample.py` the morning of to choose fresh audience-guess driver
   values for slide 14.

## Fallback ladder

| Failure mode                | Fallback                                  |
|-----------------------------|-------------------------------------------|
| No wifi at venue            | Flask demo works on localhost; offline `demo/reveal/index.html` for the audience screen |
| YouTube blocked at venue    | Pre-downloaded 3B1B clips live in `assets/cinema_clips/` — swap the hyperlink for the local mp4 |
| Slido blocked               | Mentimeter or hand-count fallback (see `polls/slido_setup.md`) |
| Morph not rendering         | Fallback block plays Fade — same emotional beat |
| Custom fonts missing        | PowerPoint substitutes Cambria / Calibri / Consolas; layout still holds |
| PowerPoint "repair" dialog  | Re-run `build/audit_pptx.py` to localize the offending slide |

## Regenerating from a clean checkout

```bash
cd ocb-prediction/defense
python3.11 -m venv .venv
.venv/bin/pip install python-pptx Pillow lxml matplotlib numpy "qrcode[pil]" \
                      xgboost scikit-learn pandas flask scipy joblib
.venv/bin/python -m build.assets
.venv/bin/python -m build.qr
.venv/bin/python build_defense.py
.venv/bin/python build/preview.py
.venv/bin/python build/audit_pptx.py
```

End-to-end build is ~25 seconds on the cluster login node.

## Slide outline (38 total)

**Act I — Stakes & Physics** (1–7)  cold open · stakes · magnetosphere ·
Dungey cycle · open-closed boundary · why predict it · how we currently
measure

**Act II — Data & Problem Framing** (8–12)  three decades of DMSP ·
biases in the data · 8 sectors × 2 hemispheres · OMNI drivers ·
physics-informed feature engineering

**Intermission** (13–14)  3Blue1Brown · "what is a neural network?" ·
You-try-first poll

**Act III — Methodology** (15–18)  three paradigms · XGBoost + quantile
pinball · split-conformal calibration · physics-informed ML (ECPC
flux-balance residual)

**Act IV — Results** (19–25)  headline 2.54° · residual diagnostics ·
reconciliation finding · SHAP attribution · global OCB ring maps ·
storm-stratified · day/night driver dichotomy

**Act V — Demo, Implications, Close** (26–30)  3B1B · gradient descent ·
live demo · what this thesis does not do · operational implications ·
take-home triptych

**Outro** (31–32)  thank-you · cinematic credits

**Reserve** (33–38, hidden)  hyperparameters · variant bonus · overfit
audit · per-sector RMSE · reconciliation detail · the easter egg
