# Fonts shipped with the defense deck

All three families are licensed under the **SIL Open Font License v1.1**, so they can be embedded, modified, and redistributed freely as long as the OFL terms are preserved.

| Family | Designer | Source | License file |
|---|---|---|---|
| Fraunces | Phaedra Charles + Flavia Zimbardi (Undercase Type, Google Fonts) | https://github.com/googlefonts/fraunces | `fraunces-license.txt` |
| Inter | Rasmus Andersson | https://github.com/rsms/inter v4.0 | `inter-license.txt` |
| JetBrains Mono | JetBrains s.r.o. | https://github.com/JetBrains/JetBrainsMono v2.304 | `jbmono-license.txt` |

## Installing on the presentation machine

Install all three families before the defense so PowerPoint renders them instead of substituting Arial/Calibri.

### macOS
```bash
cp /path/to/defense/assets/fonts/*.ttf ~/Library/Fonts/
```
or open each `.ttf` in Finder and click "Install Font".

### Windows
Right-click each `.ttf` and select **Install** (or **Install for all users** if you're admin).

### Linux
```bash
mkdir -p ~/.local/share/fonts
cp /path/to/defense/assets/fonts/*.ttf ~/.local/share/fonts/
fc-cache -f -v
```

## Why not embed inside the .pptx?

PowerPoint's font-embedding format (`<p:embeddedFontLst>` plus obfuscated `.fntdata` blobs) is finicky across versions and was a likely contributor to the earlier "PowerPoint had to repair this file" dialog. Shipping the OFL TTFs alongside the deck and installing them once is simpler, faster, and exactly how the reference deck (`cinema.pptx`) handles its own typography.
