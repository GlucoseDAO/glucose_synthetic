"""Render the repository report to PDF with ReportLab (optional authoring dependency)."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]


def inline(value: str) -> str:
    # The Markdown report carries the repository links. The print version keeps
    # their human-readable labels and names the repository in its footer.
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = escape(value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    return re.sub(r"`([^`]+)`", r'<font face="Courier" size="8.5">\1</font>', value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/research/SYNTHETIC_MODELING.md")
    parser.add_argument("--out", type=Path, default=ROOT / "temp_docs/Synthetic_Modeling_Full_Report.pdf")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.out), pagesize=A4, leftMargin=43, rightMargin=43,
                            topMargin=48, bottomMargin=43,
                            title="Milestone 9 - Synthetic and Hybrid Modeling",
                            author="Glucose modeling project", subject="Grant milestone findings and evidence")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportBody", fontName="Helvetica", fontSize=9.5, leading=13.5,
                              spaceAfter=6, textColor=colors.HexColor("#23303b"), splitLongWords=True,
                              allowWidows=0, allowOrphans=0))
    styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=22, leading=26,
                              spaceAfter=15, textColor=colors.HexColor("#123b50"), keepWithNext=True))
    styles.add(ParagraphStyle(name="Section", fontName="Helvetica-Bold", fontSize=14, leading=18,
                              spaceBefore=13, spaceAfter=8, textColor=colors.HexColor("#123b50"), keepWithNext=True))
    styles.add(ParagraphStyle(name="Subsection", fontName="Helvetica-Bold", fontSize=11, leading=15,
                              spaceBefore=10, spaceAfter=7, textColor=colors.HexColor("#206777"), keepWithNext=True))
    styles.add(ParagraphStyle(name="Cell", fontName="Helvetica", fontSize=8.1, leading=11,
                              alignment=TA_LEFT, splitLongWords=True))
    styles.add(ParagraphStyle(name="Caption", fontName="Helvetica-Oblique", fontSize=8, leading=11,
                              spaceBefore=5, spaceAfter=10, textColor=colors.HexColor("#526574")))
    styles.add(ParagraphStyle(name="Command", fontName="Courier", fontSize=8, leading=12,
                              backColor=colors.HexColor("#f1f5f7"), borderPadding=8, spaceBefore=5, spaceAfter=10))
    story = []
    lines = args.source.read_text(encoding="utf-8").splitlines()
    text = []

    def flush():
        if text:
            story.append(Paragraph(inline(" ".join(text)), styles["ReportBody"]))
            text.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            flush()
        elif line.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i]); i += 1
            story.append(Preformatted("\n".join(block), styles["Command"]))
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            columns = len(rows[0])
            lengths = [max(min(len(re.sub(r"\*|`", "", row[c])), 60) for row in rows) for c in range(columns)]
            weights = [max(12, n) ** 0.65 for n in lengths]
            widths = [doc.width * w / sum(weights) for w in weights]
            table = Table([[Paragraph(inline(c), styles["Cell"]) for c in row] for row in rows],
                          colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f3")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#648c9d")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#d5dfe3")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([table, Spacer(1, 9)])
        elif line.startswith("!["):
            flush()
            found = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if not found:
                raise ValueError(f"Invalid image reference: {line}")
            picture = Image(str(args.source.parent / found[2]))
            picture.drawHeight *= doc.width / picture.drawWidth
            picture.drawWidth = doc.width
            story.append(KeepTogether([picture, Paragraph(inline(found[1]), styles["Caption"])]))
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            style = "ReportTitle" if level == 1 else "Section" if level == 2 else "Subsection"
            story.append(Paragraph(inline(line[level:].strip()), styles[style]))
        elif line.startswith("- "):
            flush()
            story.append(Paragraph(inline(line[2:]), styles["ReportBody"], bulletText="-"))
        else:
            text.append(line)
        i += 1
    flush()

    def page(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#c1d0d7"))
        canvas.line(43, 36, A4[0] - 43, 36)
        canvas.setFillColor(colors.HexColor("#526574"))
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(43, 24, "Milestone 9 | 5 November 2026 | Sources and runnable commands in the repository")
        canvas.drawRightString(A4[0] - 43, 24, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
