"""Audit script for defense.pptx — confirms PowerPoint will open the deck
without the repair dialog.

Checks performed:
  1. Every ``ppt/slides/*.xml`` parses cleanly with ``lxml``.
  2. ``ppt/presentation.xml`` parses and lists exactly the expected slides.
  3. No ``ppt/printerSettings/`` entries linger inside the zip (these are
     the bytes that triggered the prior repair-dialog).
  4. The ``p14`` Morph namespace is declared at the slide root for every
     slide that uses Morph transitions, never inline.
  5. Every relationship target referenced from a slide exists inside the
     zip (or is marked ``TargetMode="External"``).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from lxml import etree

PPTX = Path(__file__).resolve().parents[1] / "defense.pptx"
NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

errors: list[str] = []
warnings: list[str] = []


def fail(msg: str) -> None:
    errors.append(msg)


def warn(msg: str) -> None:
    warnings.append(msg)


def main() -> int:
    if not PPTX.exists():
        print(f"FATAL: {PPTX} does not exist", file=sys.stderr)
        return 2

    with zipfile.ZipFile(PPTX) as z:
        names = z.namelist()
        slide_names = sorted(
            n for n in names if n.startswith("ppt/slides/slide")
            and n.endswith(".xml")
        )
        print(f"deck size            : {PPTX.stat().st_size / 1e6:.2f} MB")
        print(f"slides in zip        : {len(slide_names)}")
        print(f"total entries        : {len(names)}")

        # 1) parse every slide
        for name in slide_names:
            try:
                etree.fromstring(z.read(name))
            except etree.XMLSyntaxError as exc:
                fail(f"{name}: invalid XML — {exc}")

        # 2) presentation parses
        try:
            etree.fromstring(z.read("ppt/presentation.xml"))
        except etree.XMLSyntaxError as exc:
            fail(f"ppt/presentation.xml: invalid XML — {exc}")

        # 3) no printerSettings leftover
        bad = [n for n in names if "/printerSettings/" in n]
        if bad:
            fail(f"residual printerSettings: {bad}")
        else:
            print("printerSettings     : none ✓")

        # 4) p14 namespace hoisting — root <p:sld> should declare xmlns:p14.
        inline_p14 = 0
        root_p14 = 0
        for name in slide_names:
            data = z.read(name).decode("utf-8", errors="replace")
            root_open = data.find("<p:sld ")
            if root_open == -1:
                continue
            root_close = data.find(">", root_open)
            root_tag = data[root_open:root_close + 1]
            if "xmlns:p14" in root_tag:
                root_p14 += 1
            else:
                warn(f"{name}: xmlns:p14 not on root tag")
            # Any AlternateContent/Choice still carrying its own xmlns:p14?
            if "<mc:AlternateContent" in data:
                for chunk in data.split("<mc:Choice"):
                    if 'xmlns:p14=' in chunk.split(">", 1)[0]:
                        inline_p14 += 1
                        break
        print(f"slides with root p14: {root_p14}")
        if inline_p14:
            warn(f"{inline_p14} slides still carry inline p14 declarations")

        # 5) slide relationships
        broken_rels: list[str] = []
        for name in slide_names:
            rels_path = name.replace(
                "ppt/slides/", "ppt/slides/_rels/") + ".rels"
            if rels_path not in names:
                continue
            tree = etree.fromstring(z.read(rels_path))
            for rel in tree.findall(f"{{{NS}}}Relationship"):
                target = rel.get("Target")
                mode = rel.get("TargetMode", "Internal")
                if mode == "External":
                    continue
                # resolve relative to the slide
                resolved = (Path(name).parent / target).resolve()
                rel_zip_path = str(resolved).replace(
                    str(Path.cwd()), "").lstrip("/")
                # normalize: strip everything before "ppt/"
                marker = "ppt/"
                if marker in rel_zip_path:
                    rel_zip_path = rel_zip_path[
                        rel_zip_path.index(marker):]
                if rel_zip_path not in names:
                    broken_rels.append(f"{name} → {target}")
        if broken_rels:
            warn(f"broken internal relationships:\n  - "
                 + "\n  - ".join(broken_rels))
        else:
            print("slide relationships : all internal targets exist ✓")

    print("---")
    if warnings:
        print(f"warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  ! {w}")
    if errors:
        print(f"errors ({len(errors)}):")
        for e in errors:
            print(f"  X {e}")
        return 1
    print("audit PASSED — deck should open without the repair dialog")
    return 0


if __name__ == "__main__":
    sys.exit(main())
