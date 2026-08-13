"""Generate QR codes for the deck.

QR codes are kept as PNGs in defense/assets/generated/ so the build step is
deterministic. The URLs they encode are intentionally **placeholders** that the
presenter will update before the talk by editing this file and re-running:

    python -m defense.build.qr
"""

from __future__ import annotations

import qrcode
from qrcode.image.styledpil import StyledPilImage
from qrcode.image.styles.moduledrawers.pil import RoundedModuleDrawer
from PIL import Image, ImageDraw

from pathlib import Path


OUT = Path(__file__).resolve().parent.parent / "assets" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

BG = (0, 0, 0)
FG = (193, 175, 206)  # marquee purple


# URLs (placeholders — edit before presenting)
URLS = {
    "qr_demo.png":   "http://demo.local:5000",
    "qr_slido.png":  "https://app.sli.do/event/cinemadefense",
    "qr_repo.png":   "https://github.com/yourname/ocb-prediction",
}


def make_qr(url: str, out_path: Path):
    qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M,
                       box_size=24, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=StyledPilImage,
                        module_drawer=RoundedModuleDrawer(),
                        fill_color=FG, back_color=BG)
    img = img.convert("RGB")
    img.save(out_path, format="PNG")
    return out_path


def generate_all():
    paths = {}
    for fname, url in URLS.items():
        p = make_qr(url, OUT / fname)
        print(f"  ✓ {fname:18s}  →  {url}")
        paths[fname] = p
    return paths


if __name__ == "__main__":
    generate_all()
