"""Pre-render the 3 preset polar plots so the Reveal.js fallback works
without any Python runtime at the venue.

Output:
  defense/demo/reveal/cache/quiet.png
  defense/demo/reveal/cache/moderate.png
  defense/demo/reveal/cache/strong.png
  defense/demo/reveal/cache/predictions.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent
ROOT = DEFENSE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from app import PRESETS, predict, render_polar


CACHE = HERE / "reveal" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

SECTORS = ["dayside_north", "nightside_north", "dayside_south"]


def main():
    summary = {}
    for sector in SECTORS:
        for name, drivers in PRESETS.items():
            out = predict(sector, drivers)
            png = render_polar(out, sector)
            key = f"{sector}__{name}"
            (CACHE / f"{key}.png").write_bytes(png)
            summary[key] = {
                "sector": sector, "preset": name,
                "p10": out["p10"], "p50": out["p50"], "p90": out["p90"],
                "drivers": drivers,
                "epsilon": out["epsilon"],
                "fallback_at_render_time": out.get("fallback", False),
            }
            print(f"  ✓ {key:36s}  p50={out['p50']:.2f}°  ± [{out['p10']:.2f}, {out['p90']:.2f}]")

    (CACHE / "predictions.json").write_text(json.dumps(summary, indent=2))
    print(f"  → {len(summary)} cached predictions  ·  {CACHE}")


if __name__ == "__main__":
    main()
