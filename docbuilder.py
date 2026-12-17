"""
docbuilder.py
=============
Turns a list of simple content "blocks" into a professional PDF (reportlab) and an
editable Word file (python-docx).  Used by build_reports.py for BOTH the project
report and the project documentation, so they look consistent.

Block types
    ("h1", text)                      main heading
    ("h2", text)                      sub-heading
    ("p", text)                       paragraph
    ("bullets", [text, ...])          bullet list
    ("numbered", [text, ...])         numbered list
    ("formula", text)                 centred highlighted formula
    ("code", text)                    monospace box (commands, folder tree)
    ("table", header, rows, widths)   table; widths = fractions that add up to 1
    ("image", file_name, inches, caption)   picture from reports/figures
"""

from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage            # Pillow is installed together with matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
    Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ACCENT = "B45309"

# ----------------------------------------------------------------------
# Details printed on the cover page of every document
# ----------------------------------------------------------------------
PROJECT_NAME = "Rooftop Solar Yield Estimator for Homeowners"
STUDENT = {
    "Project Name": PROJECT_NAME,
    "Case Study No.": "122",
    "Module": "Module IV – Supervised Learning: Regression (CO3)",
    "Student Name": "Shivam Yadav",
    "Roll Number": "150096725212",
    "Cohort": "Larry Page",
    "Date": date.today().strftime("%d %B %Y"),
}
FOOTER_TEXT = "Rooftop Solar Yield Estimator · Case Study 122 · Shivam Yadav (150096725212) · Cohort: Larry Page"


def _register_fonts():
    """DejaVu fonts ship with matplotlib and contain the rupee sign (₹), ², ×, °, …"""
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                       ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-M", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")


# ======================================================================
# PDF
# ======================================================================
def render_pdf(blocks, path, doc_title, doc_subtitle, fig_dir):
    _register_fonts()
    accent = colors.HexColor("#" + ACCENT)
    dark = colors.HexColor("#1F2937")
    body = ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=14, spaceAfter=6, textColor=dark)
    h1 = ParagraphStyle("h1", parent=body, fontName="DV-B", fontSize=13.5, leading=17, textColor=accent,
                        spaceBefore=12, spaceAfter=6, keepWithNext=True)
    h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=11, leading=14, textColor=dark,
                        spaceBefore=8, spaceAfter=4, keepWithNext=True)
    cap = ParagraphStyle("cap", parent=body, fontName="DV-I", fontSize=8.5, alignment=TA_CENTER,
                         textColor=colors.HexColor("#6B7280"))
    formula = ParagraphStyle("formula", parent=body, fontName="DV-I", alignment=TA_CENTER,
                             backColor=colors.HexColor("#FFF8E7"), borderPadding=6, spaceBefore=4, spaceAfter=10)
    code = ParagraphStyle("code", parent=body, fontName="DV-M", fontSize=7.6, leading=10.2,
                          backColor=colors.HexColor("#F3F4F6"), borderPadding=6, spaceBefore=2, spaceAfter=10)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.4, leading=11, spaceAfter=0)
    cell_h = ParagraphStyle("cell_h", parent=cell, fontName="DV-B", textColor=colors.white)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(colors.HexColor("#6B7280"))
        canvas.drawString(2 * cm, 1.2 * cm, FOOTER_TEXT)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title=f"{doc_title} - {PROJECT_NAME}", author=STUDENT["Student Name"])
    width = A4[0] - 4 * cm
    story = []

    # ---- cover page
    c_title = ParagraphStyle("ct", parent=body, fontName="DV-B", fontSize=25, leading=31, alignment=TA_CENTER, textColor=accent)
    c_doc = ParagraphStyle("cd", parent=body, fontName="DV-B", fontSize=17, leading=22, alignment=TA_CENTER, textColor=dark)
    c_sub = ParagraphStyle("cs", parent=body, fontSize=11.5, leading=17, alignment=TA_CENTER)
    story += [Spacer(1, 2.6 * cm), Paragraph("☀ " + escape(PROJECT_NAME), c_title), Spacer(1, 0.7 * cm),
              Paragraph(escape(doc_title), c_doc), Spacer(1, 0.3 * cm), Paragraph(escape(doc_subtitle), c_sub),
              Spacer(1, 1.6 * cm)]
    rows = [[Paragraph(f"<b>{escape(k)}</b>", cell), Paragraph(escape(v), cell)] for k, v in STUDENT.items()]
    box = Table(rows, colWidths=[width * 0.30, width * 0.70])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#FFF1CC")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5C07B")),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story += [box, PageBreak()]

    def add(flowable):
        """Add a flowable; if a heading was just added, keep heading and flowable on the same page."""
        heads = []
        while story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h1", "h2"):
            heads.insert(0, story.pop())
        story.append(KeepTogether(heads + [flowable]) if heads else flowable)

    # ---- content
    for kind, *rest in blocks:
        if kind == "h1":
            story.append(Paragraph(escape(rest[0]), h1))
        elif kind == "h2":
            story.append(Paragraph(escape(rest[0]), h2))
        elif kind == "p":
            story.append(Paragraph(escape(rest[0]), body))
        elif kind == "formula":
            story.append(Paragraph(escape(rest[0]), formula))
        elif kind == "code":
            add(Preformatted(rest[0], code))
        elif kind in ("bullets", "numbered"):
            items = [ListItem(Paragraph(escape(x), body), leftIndent=14) for x in rest[0]]
            story.append(ListFlowable(items, bulletType="bullet" if kind == "bullets" else "1", bulletFontName="DV",
                                      bulletFontSize=8 if kind == "bullets" else 9.6,
                                      start="•" if kind == "bullets" else 1, leftIndent=16))
            story.append(Spacer(1, 4))
        elif kind == "table":
            header, trows, fracs = rest
            data = [[Paragraph(escape(h), cell_h) for h in header]] + \
                   [[Paragraph(escape(str(c)), cell) for c in r] for r in trows]
            tbl = Table(data, colWidths=[width * f for f in fracs], repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFF8E7")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E5C07B")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            add(KeepTogether([tbl, Spacer(1, 8)]) if len(trows) < 14 else tbl)
            if len(trows) >= 14:
                story.append(Spacer(1, 8))
        elif kind == "image":
            name, inches, caption = rest
            img_path = Path(fig_dir) / name
            w_px, h_px = PILImage.open(img_path).size
            w = inches * 72
            add(KeepTogether([Image(str(img_path), width=w, height=w * h_px / w_px), Spacer(1, 3),
                              Paragraph(escape(caption), cap), Spacer(1, 8)]))
    doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)


# ======================================================================
# DOCX
# ======================================================================
def _shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _page_number_field(paragraph):
    run = paragraph.add_run()
    run.font.size = Pt(8)
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def _paragraph_shading(paragraph, hex_fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    p_pr.append(shd)


def render_docx(blocks, path, doc_title, doc_subtitle, fig_dir):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)     # A4
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for style_name, size, color in (("Heading 1", 15, ACCENT), ("Heading 2", 12, "1F2937")):
        st = doc.styles[style_name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        st.paragraph_format.space_before = Pt(14 if style_name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True

    # ---- cover page
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("☀ " + PROJECT_NAME)
    r.font.size, r.bold, r.font.color.rgb = Pt(26), True, RGBColor.from_string(ACCENT)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(doc_title)
    r.font.size, r.bold = Pt(18), True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(doc_subtitle).font.size = Pt(12)
    doc.add_paragraph()
    box = doc.add_table(rows=0, cols=2)
    box.style = "Table Grid"
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in STUDENT.items():
        cells = box.add_row().cells
        cells[0].text = ""
        cells[0].paragraphs[0].add_run(k).bold = True
        _shade(cells[0], "FFF1CC")
        cells[1].text = v
        cells[0].width, cells[1].width = Inches(1.9), Inches(4.3)
        for c in cells:
            c.paragraphs[0].paragraph_format.space_before = Pt(4)
            c.paragraphs[0].paragraph_format.space_after = Pt(4)
    doc.add_page_break()

    # ---- footer
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.add_run(FOOTER_TEXT + " · Page ").font.size = Pt(8)
    _page_number_field(fp)

    # ---- content
    for kind, *rest in blocks:
        if kind == "h1":
            doc.add_heading(rest[0], level=1)
        elif kind == "h2":
            doc.add_heading(rest[0], level=2)
        elif kind == "p":
            doc.add_paragraph(rest[0])
        elif kind == "formula":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(rest[0]).italic = True
        elif kind == "code":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(8)
            _paragraph_shading(p, "F3F4F6")
            lines = rest[0].split("\n")
            for i, line in enumerate(lines):
                run = p.add_run(line)
                run.font.name = "Consolas"
                run._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Consolas")
                run.font.size = Pt(8.5)
                if i < len(lines) - 1:
                    run.add_break()
        elif kind in ("bullets", "numbered"):
            style = "List Bullet" if kind == "bullets" else "List Number"
            for item in rest[0]:
                doc.add_paragraph(item, style=style).paragraph_format.space_after = Pt(3)
        elif kind == "table":
            header, trows, fracs = rest
            total = 6.27
            tbl = doc.add_table(rows=1, cols=len(header))
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            for i, text in enumerate(header):
                c = tbl.rows[0].cells[i]
                c.text = ""
                run = c.paragraphs[0].add_run(text)
                run.bold, run.font.size, run.font.color.rgb = True, Pt(9.5), RGBColor(255, 255, 255)
                _shade(c, ACCENT)
            for ri, row in enumerate(trows):
                cells = tbl.add_row().cells
                for i, text in enumerate(row):
                    cells[i].text = ""
                    cells[i].paragraphs[0].add_run(str(text)).font.size = Pt(9.5)
                    if ri % 2 == 1:
                        _shade(cells[i], "FFF8E7")
            for row in tbl.rows:
                for i, c in enumerate(row.cells):
                    c.width = Inches(total * fracs[i])
                    c.paragraphs[0].paragraph_format.space_after = Pt(2)
            doc.add_paragraph()
        elif kind == "image":
            name, inches, caption = rest
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(Path(fig_dir) / name), width=Inches(min(inches, 6.2)))
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = cp.add_run(caption)
            rr.italic, rr.font.size = True, Pt(9)
    doc.core_properties.title = f"{doc_title} - {PROJECT_NAME}"
    doc.core_properties.author = STUDENT["Student Name"]
    doc.save(str(path))
