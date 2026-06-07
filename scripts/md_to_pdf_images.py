"""
Convert Markdown files to PDF with embedded PNG/JPG images.
Resolves relative image paths from the source .md file's directory.

Usage:
    python scripts/md_to_pdf_images.py file1.md [file2.md ...]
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
    Preformatted, ListFlowable, ListItem, Image as RLImage,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

# ── Page geometry ─────────────────────────────────────────────────────────────

PAGE_W, PAGE_H = LETTER
LEFT_MARGIN = RIGHT_MARGIN = 1.0 * inch
MAX_IMG_W = PAGE_W - LEFT_MARGIN - RIGHT_MARGIN   # 6.5 inches
MAX_IMG_H = 4.0 * inch                             # cap height so images don't dominate

# ── Style sheet ───────────────────────────────────────────────────────────────

def make_styles():
    s = {}
    s['normal'] = ParagraphStyle(
        'normal', fontName='Helvetica', fontSize=10.5,
        leading=16, spaceAfter=6, textColor=colors.HexColor('#1a1a1a'),
    )
    s['caption'] = ParagraphStyle(
        'caption', fontName='Helvetica-Oblique', fontSize=8.5,
        leading=12, spaceAfter=8, textColor=colors.HexColor('#555555'),
        alignment=TA_CENTER,
    )
    s['bold_intro'] = ParagraphStyle(
        'bold_intro', parent=s['normal'],
        fontName='Helvetica-Bold', fontSize=10.5, leading=16, spaceAfter=8,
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
        leftIndent=24, textColor=colors.HexColor('#555555'), borderPad=4,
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

# ── Image helper ──────────────────────────────────────────────────────────────

def make_image_flowable(src: str, alt: str, doc_dir: Path):
    """Resolve src relative to doc_dir, return [Image, Caption] flowables or fallback."""
    img_path = (doc_dir / src).resolve()
    if not img_path.exists():
        return [Paragraph(f'<i>[Missing figure: {alt or src}]</i>', STYLES['caption'])]
    try:
        img = RLImage(str(img_path))
        # Scale to fit within MAX_IMG_W × MAX_IMG_H, preserving aspect ratio
        w, h = img.imageWidth, img.imageHeight
        scale = min(MAX_IMG_W / w, MAX_IMG_H / h, 1.0)
        img.drawWidth  = w * scale
        img.drawHeight = h * scale
        img.hAlign = 'CENTER'
        flowables = [Spacer(1, 6), img]
        if alt:
            flowables.append(Paragraph(alt, STYLES['caption']))
        flowables.append(Spacer(1, 6))
        return flowables
    except Exception as e:
        return [Paragraph(f'<i>[Figure error: {alt or src} — {e}]</i>', STYLES['caption'])]


# ── Inline markup → reportlab XML ────────────────────────────────────────────

def escape_xml(t):
    return t.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')

def inline_to_rl(tokens, md, doc_dir=None):
    """Render inline token list to a reportlab XML string. Images → italic caption."""
    out = []
    link_stack = []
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
    return ''.join(out)


def has_image(inline_children):
    return any(t.type == 'image' for t in inline_children)


def split_on_images(inline_children):
    """
    Yield (kind, payload) pairs where kind is 'text' or 'image'.
    'text' → list of inline tokens to render as a paragraph fragment.
    'image' → the single image Token.
    Consecutive image tokens each get their own entry.
    Text runs separated by softbreaks that are immediately adjacent to images
    are trimmed of leading/trailing softbreaks.
    """
    run = []
    for tok in inline_children:
        if tok.type == 'image':
            # flush any preceding text run (strip trailing softbreaks)
            while run and run[-1].type in ('softbreak', 'hardbreak'):
                run.pop()
            if run:
                yield ('text', run)
                run = []
            yield ('image', tok)
        else:
            # skip leading softbreaks right after an image
            if not run and tok.type in ('softbreak', 'hardbreak'):
                continue
            run.append(tok)
    # flush remainder
    while run and run[-1].type in ('softbreak', 'hardbreak'):
        run.pop()
    if run:
        yield ('text', run)


def get_alt_text(img_tok):
    """Extract alt text from image token's children (not attrs['alt'] which is empty at parse time)."""
    children = img_tok.children or []
    return ''.join(c.content for c in children if c.type == 'text').strip()


# ── Block renderer ────────────────────────────────────────────────────────────

def tokens_to_flowables(tokens, md, doc_dir: Path):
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
            text = inline_to_rl(inline, md, doc_dir)
            style = STYLES.get(f'h{lvl}', STYLES['h1'])
            flowables.append(Paragraph(text, style))
            if lvl == 1:
                flowables.append(HRFlowable(
                    width='100%', thickness=1.5,
                    color=colors.HexColor('#1a1a2e'), spaceAfter=6,
                ))
            i += 2

        # ── paragraphs ───────────────────────────────────────────────────────
        elif tok.type == 'paragraph_open':
            i += 1
            inline_tok = tokens[i]
            children = inline_tok.children or []

            if has_image(children):
                # Split paragraph into text fragments and images
                for kind, payload in split_on_images(children):
                    if kind == 'image':
                        src = payload.attrGet('src') or ''
                        alt = get_alt_text(payload)
                        flowables.extend(make_image_flowable(src, alt, doc_dir))
                    else:
                        text = inline_to_rl(payload, md, doc_dir)
                        if text.strip():
                            style = STYLES['bold_intro'] if text.startswith('<b>') and len(text) < 400 else STYLES['normal']
                            flowables.append(Paragraph(text, style))
            else:
                text = inline_to_rl(children, md, doc_dir)
                if text.startswith('<b>') and len(text) < 600:
                    flowables.append(Paragraph(text, STYLES['bold_intro']))
                else:
                    flowables.append(Paragraph(text, STYLES['normal']))
            i += 2

        # ── fenced code blocks ───────────────────────────────────────────────
        elif tok.type in ('fence', 'code_block'):
            raw = tok.content.rstrip('\n')
            flowables.append(Spacer(1, 4))
            flowables.append(Preformatted('\n'.join(raw.split('\n')), STYLES['code']))
            flowables.append(Spacer(1, 4))
            i += 1

        # ── horizontal rule ──────────────────────────────────────────────────
        elif tok.type == 'hr':
            flowables.append(HRFlowable(
                width='100%', thickness=0.5,
                color=colors.HexColor('#aaaaaa'),
                spaceBefore=8, spaceAfter=8,
            ))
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
                elif t.type in ('list_item_open', 'list_item_close'):
                    i += 1
                elif t.type == 'paragraph_open':
                    i += 1
                    inline = tokens[i].children or []
                    text = inline_to_rl(inline, md, doc_dir)
                    items.append(ListItem(
                        Paragraph(text, STYLES['li']),
                        leftIndent=(depth-1)*18 + 18,
                    ))
                    i += 2
                elif t.type == 'inline':
                    inline = t.children or []
                    text = inline_to_rl(inline, md, doc_dir)
                    items.append(ListItem(
                        Paragraph(text, STYLES['li']),
                        leftIndent=(depth-1)*18 + 18,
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
                    text = inline_to_rl(inline, md, doc_dir)
                    flowables.append(Paragraph(text, STYLES['blockquote']))
                    i += 2
                else:
                    i += 1
            i += 1

        # ── tables ───────────────────────────────────────────────────────────
        elif tok.type == 'table_open':
            from reportlab.platypus import Table, TableStyle
            rows = []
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
                    text = inline_to_rl(inline, md, doc_dir)
                    style = STYLES['th'] if is_th else STYLES['td']
                    if rows:
                        rows[-1].append(Paragraph(text, style))
                    i += 2
                else:
                    i += 1
            i += 1
            if rows:
                col_count = max(len(r) for r in rows)
                col_w = (6.5 * inch) / max(col_count, 1)
                tbl = Table(rows, colWidths=[col_w]*col_count, repeatRows=1, hAlign='LEFT')
                tbl.setStyle(__class_table_style())
                flowables.append(tbl)
                flowables.append(Spacer(1, 8))

        else:
            i += 1

    return flowables


def __class_table_style():
    from reportlab.platypus import TableStyle
    return TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#e8eaf6')),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 9),
        ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, colors.HexColor('#f9f9f9')]),
        ('TOPPADDING',    (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('RIGHTPADDING',  (0,0), (-1,-1), 6),
        ('VALIGN',        (0,0), (-1,-1), 'TOP'),
    ])


# ── Main converter ────────────────────────────────────────────────────────────

def md_to_pdf(md_path: Path, pdf_path: Path):
    text = md_path.read_text(encoding='utf-8')
    doc_dir = md_path.parent.resolve()

    md = MarkdownIt('commonmark', {'typographer': True})
    md.enable(['table'])
    tokens = md.parse(text)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=LETTER,
        leftMargin=LEFT_MARGIN, rightMargin=RIGHT_MARGIN,
        topMargin=0.9*inch, bottomMargin=0.9*inch,
        title=md_path.stem,
        author='Damir',
    )

    flowables = tokens_to_flowables(tokens, md, doc_dir)
    if not flowables:
        flowables = [Paragraph('(empty document)', STYLES['normal'])]

    doc.build(flowables)
    print(f'  ✓  {pdf_path}')


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    files = sys.argv[1:]
    if not files:
        print('Usage: python scripts/md_to_pdf_images.py file1.md [file2.md ...]')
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
            import traceback
            print(f'  ✗  {p}: {e}')
            traceback.print_exc()
