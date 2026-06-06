"""
Convert Q1/Q2/Q3 human draft markdown files to clean PDFs.

Usage (from repo root):
    source .venv_gpu/bin/activate
    python scripts/convert_drafts_pdf.py

Output:
    Q1_HUMAN_DRAFT.pdf
    Q2_HUMAN_DRAFT.pdf
    Q3_HUMAN_DRAFT.pdf
"""

import re
import sys
from io import BytesIO
from pathlib import Path

import cairosvg
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
    HRFlowable, Table, TableStyle, Preformatted, KeepTogether,
    PageBreak, Image as RLImage,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).parent.parent

# ── colours ──────────────────────────────────────────────────────────────────
C_BLACK   = HexColor("#111111")
C_DARK    = HexColor("#1a1a2e")
C_ACCENT  = HexColor("#c0392b")
C_BLUE    = HexColor("#2c3e7a")
C_GREY    = HexColor("#555555")
C_LGREY   = HexColor("#888888")
C_CODEBG  = HexColor("#f4f4f4")
C_TABHEAD = HexColor("#2c3e7a")
C_TABALT  = HexColor("#eef0f8")
C_WHITE   = colors.white

W, H = A4   # 595 x 842 pt

# ── styles ────────────────────────────────────────────────────────────────────
def build_styles():
    base = getSampleStyleSheet()

    def s(name, **kw):
        return ParagraphStyle(name, **kw)

    return {
        "title": s("DocTitle",
            fontName="Helvetica-Bold", fontSize=20, leading=26,
            textColor=C_DARK, spaceAfter=8, alignment=TA_LEFT),

        "subtitle": s("DocSubtitle",
            fontName="Helvetica", fontSize=11, leading=15,
            textColor=C_LGREY, spaceAfter=18, alignment=TA_LEFT),

        "h2": s("H2",
            fontName="Helvetica-Bold", fontSize=14, leading=18,
            textColor=C_BLUE, spaceBefore=16, spaceAfter=6),

        "h3": s("H3",
            fontName="Helvetica-Bold", fontSize=11, leading=14,
            textColor=C_DARK, spaceBefore=10, spaceAfter=4),

        "body": s("Body",
            fontName="Helvetica", fontSize=10, leading=15,
            textColor=C_BLACK, spaceAfter=6, alignment=TA_JUSTIFY),

        "bold_lead": s("BoldLead",
            fontName="Helvetica-Bold", fontSize=11, leading=15,
            textColor=C_DARK, spaceAfter=6, alignment=TA_JUSTIFY),

        "bullet": s("Bullet",
            fontName="Helvetica", fontSize=10, leading=14,
            textColor=C_BLACK, leftIndent=16, bulletIndent=4,
            spaceAfter=3),

        "code": s("Code",
            fontName="Courier", fontSize=8.5, leading=12,
            textColor=C_BLACK, backColor=C_CODEBG,
            leftIndent=8, rightIndent=8,
            spaceBefore=4, spaceAfter=4),

        "table_head": s("THead",
            fontName="Helvetica-Bold", fontSize=9, leading=12,
            textColor=C_WHITE, alignment=TA_LEFT),

        "table_cell": s("TCell",
            fontName="Helvetica", fontSize=9, leading=12,
            textColor=C_BLACK, alignment=TA_LEFT),

        "caption": s("Caption",
            fontName="Helvetica-Oblique", fontSize=8.5, leading=11,
            textColor=C_LGREY, spaceAfter=6),

        "hr": s("HR",
            fontName="Helvetica", fontSize=1, leading=1,
            textColor=C_WHITE, spaceAfter=0),
    }


# ── inline markdown → reportlab XML ──────────────────────────────────────────
def inline(text, style_name="body"):
    """Convert inline markdown (bold, italic, code, links) to reportlab markup."""
    # escape XML specials first
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # code spans (do before bold/italic to avoid nesting issues)
    text = re.sub(r"`([^`]+)`",
        lambda m: f'<font name="Courier" size="8.5" color="#333333">{m.group(1)}</font>',
        text)
    # bold
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    # italic
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    # markdown links → just show text (no hyperlink needed for PDF)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    return text


# ── table parser ─────────────────────────────────────────────────────────────
def parse_table(lines):
    """Parse a markdown pipe-table into a list of row-lists."""
    rows = []
    for line in lines:
        if re.match(r"^\|[-: |]+\|$", line.strip()):
            continue   # separator row
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def svg_to_image_flowable(svg_path, available_width):
    """Convert an SVG file to a reportlab Image flowable scaled to available_width."""
    png_bytes = cairosvg.svg2png(url=str(svg_path), scale=2)
    buf = BytesIO(png_bytes)
    pil = PILImage.open(buf)
    w_px, h_px = pil.size
    aspect = h_px / w_px
    buf.seek(0)
    return RLImage(buf, width=available_width, height=available_width * aspect)


def build_table_flowable(rows, styles):
    if not rows:
        return None
    col_count = max(len(r) for r in rows)
    # pad short rows
    padded = [r + [""] * (col_count - len(r)) for r in rows]

    def cell_para(text, is_header=False):
        sty = styles["table_head"] if is_header else styles["table_cell"]
        return Paragraph(inline(text), sty)

    data = []
    for i, row in enumerate(padded):
        data.append([cell_para(c, is_header=(i == 0)) for c in row])

    col_w = (W - 4 * cm) / col_count
    tbl = Table(data, colWidths=[col_w] * col_count, repeatRows=1)

    ts = TableStyle([
        # header row
        ("BACKGROUND", (0, 0), (-1, 0), C_TABHEAD),
        ("TEXTCOLOR",  (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        # alternating rows
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_TABALT]),
        # borders
        ("GRID",       (0, 0), (-1, -1), 0.3, HexColor("#cccccc")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("VALIGN",     (0, 0), (-1, -1), "TOP"),
    ])
    tbl.setStyle(ts)
    return tbl


# ── markdown → flowable list ─────────────────────────────────────────────────
def md_to_flowables(md_text, styles):
    lines = md_text.splitlines()
    flowables = []
    i = 0

    while i < len(lines):
        line = lines[i]

        # skip HTML comments
        if line.strip().startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue

        # skip italicised "Draft for..." or "Posted to..." meta lines
        if re.match(r"^\*Draft for|^\*Posted to|^\*Last updated", line.strip()):
            i += 1
            continue

        # horizontal rule
        if re.match(r"^---+$", line.strip()):
            flowables.append(Spacer(1, 4))
            flowables.append(HRFlowable(width="100%", thickness=0.5,
                                        color=HexColor("#cccccc"), spaceAfter=4))
            i += 1
            continue

        # H1 → title style
        if line.startswith("# ") and not line.startswith("## "):
            title_text = line[2:].strip()
            flowables.append(Paragraph(inline(title_text), styles["title"]))
            i += 1
            continue

        # H2
        if line.startswith("## "):
            flowables.append(Paragraph(inline(line[3:].strip()), styles["h2"]))
            i += 1
            continue

        # H3
        if line.startswith("### "):
            flowables.append(Paragraph(inline(line[4:].strip()), styles["h3"]))
            i += 1
            continue

        # fenced code block
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1   # consume closing fence
            code_text = "\n".join(code_lines)
            # escape for Preformatted
            code_text = code_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            flowables.append(Preformatted(code_text, styles["code"]))
            flowables.append(Spacer(1, 4))
            continue

        # pipe table
        if line.strip().startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = parse_table(table_lines)
            tbl = build_table_flowable(rows, styles)
            if tbl:
                flowables.append(Spacer(1, 4))
                flowables.append(tbl)
                flowables.append(Spacer(1, 8))
            continue

        # figure caption (italicised line starting with *Figure)
        if re.match(r"^\*Figure", line.strip()) or re.match(r"^\*Figures", line.strip()):
            flowables.append(Paragraph(inline(line.strip().strip("*")), styles["caption"]))
            i += 1
            continue

        # bullet point
        if re.match(r"^[-*] ", line):
            flowables.append(Paragraph(
                "• " + inline(line[2:].strip()),
                styles["bullet"]))
            i += 1
            continue

        # numbered list
        if re.match(r"^\d+\. ", line):
            num, rest = line.split(".", 1)
            flowables.append(Paragraph(
                f"{num.strip()}. " + inline(rest.strip()),
                styles["bullet"]))
            i += 1
            continue

        # **Short version:** bold lead paragraph
        if line.strip().startswith("**Short version:**") or line.strip().startswith("**TL;DR"):
            # collect until blank line
            para_lines = [line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip():
                para_lines.append(lines[i].strip())
                i += 1
            text = " ".join(para_lines)
            flowables.append(Paragraph(inline(text), styles["body"]))
            flowables.append(Spacer(1, 4))
            continue

        # SVG image: ![alt text](path.svg)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+\.(svg|png))\)$", line.strip())
        if m_img:
            alt_text, img_rel = m_img.group(1), m_img.group(2)
            img_path = ROOT / img_rel
            # prefer the SVG sibling for best PDF quality
            svg_sibling = img_path.with_suffix(".svg")
            render_path = svg_sibling if svg_sibling.exists() else img_path
            avail_w = W - 4 * cm
            try:
                img_flow = svg_to_image_flowable(render_path, avail_w)
                flowables.append(Spacer(1, 10))
                flowables.append(img_flow)
                if alt_text.strip():
                    flowables.append(Paragraph(inline(alt_text), styles["caption"]))
                flowables.append(Spacer(1, 10))
            except Exception as exc:
                flowables.append(Paragraph(f"[Figure: {img_rel} — {exc}]",
                                           styles["caption"]))
            i += 1
            continue

        # blank line
        if not line.strip():
            flowables.append(Spacer(1, 4))
            i += 1
            continue

        # regular paragraph — collect continuation lines
        para_lines = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and \
              not lines[i].startswith("#") and \
              not lines[i].strip().startswith("|") and \
              not lines[i].strip().startswith("```") and \
              not lines[i].strip().startswith("---") and \
              not re.match(r"^[-*] ", lines[i]) and \
              not re.match(r"^\d+\. ", lines[i]):
            para_lines.append(lines[i].strip())
            i += 1
        text = " ".join(para_lines)
        if text.strip():
            flowables.append(Paragraph(inline(text), styles["body"]))

    return flowables


# ── page template with header/footer ─────────────────────────────────────────
def make_doc(out_path, title_short):
    margin = 2.2 * cm
    doc = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=margin + 0.5 * cm, bottomMargin=margin + 0.5 * cm,
        title=title_short,
    )

    def header_footer(canvas, doc):
        canvas.saveState()
        # top rule
        canvas.setStrokeColor(C_BLUE)
        canvas.setLineWidth(1)
        canvas.line(margin, H - margin, W - margin, H - margin)
        # top-right: short title
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(C_LGREY)
        canvas.drawRightString(W - margin, H - margin + 4, title_short)
        # bottom rule
        canvas.line(margin, margin, W - margin, margin)
        # bottom-centre: page number
        canvas.drawCentredString(W / 2, margin - 12, f"— {doc.page} —")
        canvas.restoreState()

    frame = Frame(margin, margin, W - 2 * margin, H - 2 * margin,
                  leftPadding=0, rightPadding=0, topPadding=16, bottomPadding=16)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame],
                                       onPage=header_footer)])
    return doc


# ── main ─────────────────────────────────────────────────────────────────────
DRAFTS = [
    ("Q1_DRAFT.md", "Q1_DRAFT.pdf",
     "Q1 · Activation Patching · Pythia-160m"),
    ("Q2_DRAFT.md", "Q2_DRAFT.pdf",
     "Q2 · Probing + Steering · Pythia-160m"),
    ("Q3_DRAFT.md", "Q3_DRAFT.pdf",
     "Q3 · CoT Faithfulness · Pythia-160m"),
    ("ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN_2.md", "ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN_2.pdf",
     "MATS · Current Work & Research Proposal"),
]


def convert(md_path, pdf_path, short_title):
    styles = build_styles()
    md_text = Path(md_path).read_text(encoding="utf-8")
    flowables = md_to_flowables(md_text, styles)
    doc = make_doc(pdf_path, short_title)
    doc.build(flowables)
    print(f"  ✓  {pdf_path}")


if __name__ == "__main__":
    print("Converting drafts to PDF...")
    for md_name, pdf_name, short in DRAFTS:
        md_p  = ROOT / md_name
        pdf_p = ROOT / pdf_name
        if not md_p.exists():
            print(f"  ✗  {md_name} not found, skipping")
            continue
        convert(md_p, pdf_p, short)
    print("Done.")
