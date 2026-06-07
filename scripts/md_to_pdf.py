"""
Convert one or more Markdown files to PDF using reportlab + markdown-it-py.
Usage:
    python scripts/md_to_pdf.py file1.md [file2.md ...]
Output: same path, .pdf extension.
"""

import sys
import re
from pathlib import Path

from markdown_it import MarkdownIt
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable,
    Preformatted, ListFlowable, ListItem, KeepTogether,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

# ── Style sheet ──────────────────────────────────────────────────────────────

BASE  = getSampleStyleSheet()

def make_styles():
    s = {}
    s['normal'] = ParagraphStyle(
        'normal', fontName='Helvetica', fontSize=10.5,
        leading=16, spaceAfter=6, textColor=colors.HexColor('#1a1a1a'),
    )
    s['bold_intro'] = ParagraphStyle(
        'bold_intro', parent=s['normal'],
        fontName='Helvetica-Bold', fontSize=10.5, leading=16,
        spaceAfter=8,
    )
    for lvl, sz, sp in [(1,20,14),(2,16,10),(3,13,8),(4,11,6)]:
        s[f'h{lvl}'] = ParagraphStyle(
            f'h{lvl}', fontName='Helvetica-Bold', fontSize=sz,
            leading=sz*1.3, spaceBefore=sp+4, spaceAfter=sp,
            textColor=colors.HexColor('#1a1a2e'),
        )
    s['code'] = ParagraphStyle(
        'code', fontName='Courier', fontSize=8.5,
        leading=13, spaceAfter=6, textColor=colors.HexColor('#1a1a1a'),
        backColor=colors.HexColor('#f4f4f4'),
        leftIndent=12, rightIndent=12, borderPad=4,
    )
    s['blockquote'] = ParagraphStyle(
        'blockquote', parent=s['normal'],
        leftIndent=24, textColor=colors.HexColor('#555555'),
        borderPad=4,
    )
    s['li'] = ParagraphStyle(
        'li', parent=s['normal'], leftIndent=18, spaceAfter=3,
    )
    s['th'] = ParagraphStyle(
        'th', fontName='Helvetica-Bold', fontSize=9,
        leading=13, textColor=colors.HexColor('#1a1a1a'),
    )
    s['td'] = ParagraphStyle(
        'td', fontName='Helvetica', fontSize=9,
        leading=13, textColor=colors.HexColor('#1a1a1a'),
    )
    return s

STYLES = make_styles()

# ── Inline markup → reportlab XML ────────────────────────────────────────────

def escape_xml(t):
    return t.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')

def inline_to_rl(tokens, md):
    """Render an inline token list to a reportlab XML string."""
    out = []
    link_stack = []  # track 'link' or 'font' for each nesting level
    for tok in tokens:
        if tok.type == 'text':
            out.append(escape_xml(tok.content))
        elif tok.type == 'softbreak':
            out.append(' ')
        elif tok.type == 'hardbreak':
            out.append('<br/>')
        elif tok.type == 'code_inline':
            out.append(f'<font name="Courier" size="9">{escape_xml(tok.content)}</font>')
        elif tok.type == 'strong_open':
            out.append('<b>')
        elif tok.type == 'strong_close':
            out.append('</b>')
        elif tok.type == 'em_open':
            out.append('<i>')
        elif tok.type == 'em_close':
            out.append('</i>')
        elif tok.type == 'link_open':
            href = next((a[1] for a in tok.attrs if a[0]=='href'), '') or ''
            if href.startswith('http') or href.startswith('mailto'):
                out.append(f'<link href="{escape_xml(href)}" color="#1565c0">')
                link_stack.append('link')
            else:
                out.append('<font color="#1565c0">')
                link_stack.append('font')
        elif tok.type == 'link_close':
            tag = link_stack.pop() if link_stack else 'link'
            out.append(f'</{tag}>')
        elif tok.type == 'image':
            alt = tok.attrGet('alt') or ''
            out.append(f'<i>[Figure: {escape_xml(alt)}]</i>')
        # skip html_inline, html_block
    return ''.join(out)


# ── Block renderer ────────────────────────────────────────────────────────────

def tokens_to_flowables(tokens, md):
    flowables = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        # ── headings ─────────────────────────────────────────────────────────
        if tok.type == 'heading_open':
            lvl = int(tok.tag[1])
            i += 1
            inline = tokens[i].children or []
            text = inline_to_rl(inline, md)
            style = STYLES.get(f'h{lvl}', STYLES['h1'])
            flowables.append(Paragraph(text, style))
            if lvl == 1:
                flowables.append(HRFlowable(width='100%', thickness=1.5,
                                             color=colors.HexColor('#1a1a2e'),
                                             spaceAfter=6))
            i += 2  # skip inline_close + heading_close

        # ── paragraphs ───────────────────────────────────────────────────────
        elif tok.type == 'paragraph_open':
            i += 1
            inline = tokens[i].children or []
            text = inline_to_rl(inline, md)
            # detect bold-only first paragraph (short version)
            if text.startswith('<b>') and len(text) < 600:
                flowables.append(Paragraph(text, STYLES['bold_intro']))
            else:
                flowables.append(Paragraph(text, STYLES['normal']))
            i += 2

        # ── fenced code blocks ───────────────────────────────────────────────
        elif tok.type == 'fence' or tok.type == 'code_block':
            raw = tok.content.rstrip('\n')
            # Preformatted wraps long lines; split manually
            lines = raw.split('\n')
            flowables.append(Spacer(1, 4))
            pre = Preformatted('\n'.join(lines), STYLES['code'])
            flowables.append(pre)
            flowables.append(Spacer(1, 4))
            i += 1

        # ── horizontal rule ──────────────────────────────────────────────────
        elif tok.type == 'hr':
            flowables.append(HRFlowable(width='100%', thickness=0.5,
                                         color=colors.HexColor('#aaaaaa'),
                                         spaceBefore=8, spaceAfter=8))
            i += 1

        # ── bullet / ordered lists ───────────────────────────────────────────
        elif tok.type in ('bullet_list_open', 'ordered_list_open'):
            ordered = tok.type == 'ordered_list_open'
            items = []
            i += 1
            depth = 1
            while i < n:
                t = tokens[i]
                if t.type in ('bullet_list_open', 'ordered_list_open'):
                    depth += 1; i += 1
                elif t.type in ('bullet_list_close', 'ordered_list_close'):
                    depth -= 1; i += 1
                    if depth == 0:
                        break
                elif t.type == 'list_item_open':
                    i += 1
                elif t.type == 'list_item_close':
                    i += 1
                elif t.type == 'paragraph_open':
                    i += 1
                    inline = tokens[i].children or []
                    text = inline_to_rl(inline, md)
                    indent = (depth - 1) * 18
                    items.append(ListItem(
                        Paragraph(text, STYLES['li']),
                        leftIndent=indent + 18,
                    ))
                    i += 2
                elif t.type == 'inline':
                    inline = t.children or []
                    text = inline_to_rl(inline, md)
                    indent = (depth - 1) * 18
                    items.append(ListItem(
                        Paragraph(text, STYLES['li']),
                        leftIndent=indent + 18,
                    ))
                    i += 1
                else:
                    i += 1
            if items:
                flowables.append(ListFlowable(
                    items,
                    bulletType='1' if ordered else 'bullet',
                    bulletFontSize=10,
                    leftIndent=0,
                ))

        # ── blockquote ───────────────────────────────────────────────────────
        elif tok.type == 'blockquote_open':
            i += 1
            while i < n and tokens[i].type != 'blockquote_close':
                t = tokens[i]
                if t.type == 'paragraph_open':
                    i += 1
                    inline = tokens[i].children or []
                    text = inline_to_rl(inline, md)
                    flowables.append(Paragraph(text, STYLES['blockquote']))
                    i += 2
                else:
                    i += 1
            i += 1  # blockquote_close

        # ── tables (simple) ──────────────────────────────────────────────────
        elif tok.type == 'table_open':
            from reportlab.platypus import Table, TableStyle
            rows = []
            header_done = False
            i += 1
            while i < n and tokens[i].type != 'table_close':
                t = tokens[i]
                if t.type in ('thead_open','tbody_open','thead_close','tbody_close',
                               'tr_open','tr_close'):
                    if t.type == 'tr_open':
                        rows.append([])
                    i += 1
                elif t.type in ('th_open','td_open'):
                    is_th = t.type == 'th_open'
                    i += 1
                    inline = tokens[i].children or []
                    text = inline_to_rl(inline, md)
                    style = STYLES['th'] if is_th else STYLES['td']
                    if rows:
                        rows[-1].append(Paragraph(text, style))
                    i += 2  # skip inline + close
                else:
                    i += 1
            i += 1  # table_close
            if rows:
                col_count = max(len(r) for r in rows)
                col_w = (6.5 * inch) / max(col_count, 1)
                tbl = Table(rows, colWidths=[col_w]*col_count,
                            repeatRows=1, hAlign='LEFT')
                tbl.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eaf6')),
                    ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
                    ('FONTSIZE',   (0,0), (-1,-1), 9),
                    ('GRID',       (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
                    ('ROWBACKGROUNDS', (0,1), (-1,-1),
                     [colors.white, colors.HexColor('#f9f9f9')]),
                    ('TOPPADDING',    (0,0), (-1,-1), 4),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                    ('LEFTPADDING',   (0,0), (-1,-1), 6),
                    ('RIGHTPADDING',  (0,0), (-1,-1), 6),
                    ('VALIGN',        (0,0), (-1,-1), 'TOP'),
                ]))
                flowables.append(tbl)
                flowables.append(Spacer(1, 8))

        else:
            i += 1

    return flowables


# ── Main converter ────────────────────────────────────────────────────────────

def md_to_pdf(md_path: Path, pdf_path: Path):
    text = md_path.read_text(encoding='utf-8')

    md = MarkdownIt('commonmark', {'typographer': True})
    md.enable(['table'])
    tokens = md.parse(text)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=LETTER,
        leftMargin=1*inch, rightMargin=1*inch,
        topMargin=0.9*inch, bottomMargin=0.9*inch,
        title=md_path.stem,
        author='Damir',
    )

    flowables = tokens_to_flowables(tokens, md)
    if not flowables:
        flowables = [Paragraph('(empty document)', STYLES['normal'])]

    doc.build(flowables)
    print(f'  ✓  {pdf_path}')


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    files = sys.argv[1:]
    if not files:
        print('Usage: python scripts/md_to_pdf.py file1.md [file2.md ...]')
        sys.exit(1)
    for f in files:
        p = Path(f)
        if not p.exists():
            print(f'  ✗  {p} not found, skipping')
            continue
        out = p.with_suffix('.pdf')
        try:
            md_to_pdf(p, out)
        except Exception as e:
            print(f'  ✗  {p}: {e}')
