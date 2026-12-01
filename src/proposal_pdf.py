"""Lay PROPOSAL.md out as a PDF: one page of text and references, then two pages of figures with captions.

The text, captions and figure files all come from PROPOSAL.md, so the PDF is rebuilt from it after any edit.

Usage: python -I src/proposal_pdf.py PROPOSAL.md proposal.pdf
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

MARGIN_X, MARGIN_Y = 0.75 * inch, 0.6 * inch
WIDTH = letter[0] - 2 * MARGIN_X - 12  # the page frame pads its contents by 6 points on each side
INK, SECONDARY = HexColor("#0b0b0b"), HexColor("#52514e")
# Sheets too tall for a third of a page are cut down to these rows: (rows to keep, height of one row in pixels).
ROWS = {"best_pairs.jpg": ((2, 5), 270), "mountain_king_changes.jpg": ((1, 4, 8, 11), 180)}
FIGURES_PER_PAGE = 3

TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=3)
BYLINE = ParagraphStyle("byline", fontName="Helvetica-Oblique", fontSize=9.5, leading=12, textColor=SECONDARY, spaceAfter=7)
HEADING = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=7, spaceAfter=3)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.4, leading=12.3, textColor=INK, alignment=TA_LEFT, spaceAfter=5)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CAPTION = ParagraphStyle("caption", fontName="Helvetica", fontSize=8.6, leading=11, textColor=SECONDARY, spaceBefore=4, spaceAfter=12)
REFERENCE = ParagraphStyle("reference", fontName="Helvetica", fontSize=7.8, leading=10, textColor=SECONDARY, leftIndent=8, firstLineIndent=-8)


def marked(text):
    """Markdown emphasis as the tags reportlab understands."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    return re.sub(r"`(.+?)`", r"\1", text)


def sections(markdown):
    """The title, the byline if there is one, and each section as (heading, lines)."""
    lines = [line.rstrip() for line in markdown.splitlines()]
    title = next(line[2:] for line in lines if line.startswith("# "))
    byline = next((line for line in lines if line.startswith("*") and line.endswith("*")), None)
    found = []
    for line in lines:
        if line.startswith("## "):
            found.append((line[3:], []))
        elif found and line:
            found[-1][1].append(line)
    return title, byline, found


def picture(path, scratch):
    """A figure at the text width, cut down to a few rows if it is a tall sheet."""
    image = cv2.imread(str(path))
    if path.name in ROWS:
        keep, height = ROWS[path.name]
        image = np.vstack([image[row * height:(row + 1) * height] for row in keep])
        path = scratch / f"cut_{path.name}"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Image(str(path), width=WIDTH, height=WIDTH * image.shape[0] / image.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proposal", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root = args.proposal.parent
    scratch = root / "outputs" / "figures"
    scratch.mkdir(parents=True, exist_ok=True)
    title, byline, found = sections(args.proposal.read_text())

    story = [Paragraph(marked(title), TITLE)] + ([Paragraph(marked(byline), BYLINE)] if byline else [Spacer(1, 4)])
    figures, references = [], []
    for heading, lines in found:
        if heading == "Figures":
            figures = [re.match(r"(\d+)\. (.*) \(`(.+)`\)$", line).groups() for line in lines]
        elif heading == "References":
            references = [line[2:] for line in lines]
        else:
            story.append(Paragraph(marked(heading), HEADING))
            for line in lines:
                story.append(Paragraph(marked(line[2:]), BULLET, bulletText="•") if line.startswith("- ") else Paragraph(marked(line), BODY))

    # The references close the page of text, which leaves the two figure pages to the figures.
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>References</b>", ParagraphStyle("refhead", parent=REFERENCE, textColor=INK, spaceAfter=2)))
    story.extend(Paragraph(marked(line), REFERENCE) for line in references)
    for index, (number, caption, path) in enumerate(figures):
        if index % FIGURES_PER_PAGE == 0:
            story.append(PageBreak())
        story.append(picture(root / path, scratch))
        story.append(Paragraph(f"<b>Figure {number}.</b> {marked(caption)}", CAPTION))

    doc = SimpleDocTemplate(str(args.out), pagesize=letter, leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=MARGIN_Y,
                            bottomMargin=MARGIN_Y, title=title, author="CS180 final project team")
    doc.build(story)
    print(f"wrote {args.out}: {doc.page} pages")


if __name__ == "__main__":
    main()
