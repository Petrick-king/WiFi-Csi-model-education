"""Convert the Markdown coursework notes into Word documents.

    python scripts/07_md_to_docx.py

Produces ``ДЛЯ ЧЕГО ЭТО ВСЁ.docx`` and ``docs/НАУЧНАЯ_НОВИЗНА.docx`` with
headings, bullet lists and tables, so the text can be pasted into the report.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402


INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_runs(paragraph, text: str) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(part)


def convert_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j in range(n_cols):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            value = row[j] if j < len(row) else ""
            add_runs(p, value)
            for run in p.runs:
                run.font.size = Pt(9)
                if i == 0:
                    run.bold = True
    doc.add_paragraph()


def convert(md_path: Path, docx_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11.5)
    for section in doc.sections:
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(1.8)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    block.append(cells)
                i += 1
            convert_table(doc, block)
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            doc.add_heading(heading.group(2), level=min(level, 4))
            i += 1
            continue

        if line.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.0)
            add_runs(p, line.lstrip("> ").strip())
            for run in p.runs:
                run.italic = True
            i += 1
            continue

        bullet = re.match(r"^[-*]\s+(.*)$", line)
        if bullet:
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, bullet.group(1))
            i += 1
            continue

        numbered = re.match(r"^\d+\.\s+(.*)$", line)
        if numbered:
            p = doc.add_paragraph(style="List Number")
            add_runs(p, numbered.group(1))
            i += 1
            continue

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, line.strip())
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    print(f"[docx] {md_path} -> {docx_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        default=[
            str(ROOT / "ДЛЯ ЧЕГО ЭТО ВСЁ.md"),
            str(ROOT / "docs" / "НАУЧНАЯ_НОВИЗНА.md"),
            str(ROOT / "docs" / "КАК_РАБОТАЕТ_WIFI_CSI.md"),
            str(ROOT / "docs" / "ИНТЕРПРЕТАЦИЯ_РЕЗУЛЬТАТОВ.md"),
            str(ROOT / "docs" / "ОГРАНИЧЕНИЯ_И_УГРОЗЫ.md"),
            str(ROOT / "results" / "ВЫВОДЫ.md"),
            str(ROOT / "results" / "COMPARISON.md"),
            str(ROOT / "results" / "ERROR_ANALYSIS.md"),
        ],
    )
    args = parser.parse_args()
    for path in args.files:
        md = Path(path)
        if md.exists():
            convert(md, md.with_suffix(".docx"))
        else:
            print(f"[docx] skip missing {md.name}")


if __name__ == "__main__":
    main()
