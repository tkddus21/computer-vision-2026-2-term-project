"""REPORT.md 를 PDF 와 Word(.docx) 로 변환한다.

    python tools/build_report.py              # 둘 다
    python tools/build_report.py --pdf        # PDF 만

왜 직접 만들었나
    이 환경에 pandoc 도 LaTeX 도 없다. 그리고 보고서가 전부 한글이라 폰트를
    명시적으로 등록해야 한다 — reportlab 기본 폰트(Helvetica)와 Word 기본
    폰트(Calibri)에는 한글 글리프가 없어 그냥 두면 두부(□)가 된다.

지원하는 Markdown 부분집합
    #/##/### 제목, 문단, - 목록, 1. 목록, > 인용, ``` 코드블록,
    | 표 |, ![캡션](경로), **굵게**, `코드`, --- 구분선
    (REPORT.md 가 실제로 쓰는 것만 처리한다. 그 이상은 의도적으로 안 받는다.)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT_REG = ROOT / "assets" / "fonts" / "KR-Regular.ttf"
FONT_BOLD = ROOT / "assets" / "fonts" / "KR-Bold.ttf"


# ──────────────────────────── Markdown 파서 ────────────────────────────
def parse(md: str) -> list[tuple]:
    """("heading"|"para"|"bullet"|"ordered"|"quote"|"code"|"table"|"image"|"rule", …)"""
    blocks: list[tuple] = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]

        if ln.startswith("```"):                              # 코드블록
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            blocks.append(("code", "\n".join(buf)))
            continue

        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            rows = []                                          # 표
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.match(r"^[\s:|-]+$", "|".join(cells)):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", ln)          # 그림
        if m:
            blocks.append(("image", m.group(2), m.group(1)))
            i += 1
            continue

        if re.match(r"^---+\s*$", ln):
            blocks.append(("rule",)); i += 1; continue

        m = re.match(r"^(#{1,4})\s+(.*)$", ln)                 # 제목
        if m:
            blocks.append(("heading", len(m.group(1)), m.group(2).strip()))
            i += 1
            continue

        if ln.startswith("> "):                                # 인용
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip(">").strip()); i += 1
            blocks.append(("quote", " ".join(buf)))
            continue

        m = re.match(r"^[-*]\s+(.*)$", ln)                     # 글머리
        if m:
            blocks.append(("bullet", m.group(1))); i += 1; continue

        m = re.match(r"^(\d+)\.\s+(.*)$", ln)                  # 번호
        if m:
            blocks.append(("ordered", m.group(1), m.group(2))); i += 1; continue

        if ln.strip():                                         # 문단
            buf = [ln.strip()]
            i += 1
            while (i < len(lines) and lines[i].strip()
                   and not re.match(r"^(\||#|>|```|---|!\[|[-*]\s|\d+\.\s)", lines[i])):
                buf.append(lines[i].strip()); i += 1
            blocks.append(("para", " ".join(buf)))
            continue

        i += 1
    return blocks


# **굵게** / *강조* / `코드`. 한글 폰트에 이탤릭 자형이 없어 *강조* 도 굵게로 찍는다.
_INLINE = re.compile(r"\*\*(.+?)\*\*|\*(?!\*)([^*\n]+?)\*|`(.+?)`")


def inline_runs(text: str, bold: bool = False) -> list[tuple[str, bool, bool]]:
    """(글자, 굵게, 코드) 조각으로 쪼갠다.

    굵게 안의 `코드` 처럼 **중첩**될 수 있으므로 굵게 내용은 재귀로 다시 쪼갠다.
    (안 하면 표 안의 **`check_pairs`** 가 백틱째로 찍힌다 — 실제로 그랬다.)
    """
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], bold, False))
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        if inner is not None:
            out.extend(inline_runs(inner, bold=True))
        else:
            out.append((m.group(3), bold, True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], bold, False))
    return out or [(text, bold, False)]


def _ascii(t: str) -> bool:
    """Courier(base14) 로 안전하게 찍을 수 있는가."""
    return all(ord(c) < 128 for c in t)


def strip_md(text: str) -> str:
    return _INLINE.sub(lambda m: m.group(1) or m.group(2) or m.group(3), text)


# ──────────────────────────────── PDF ────────────────────────────────
def build_pdf(blocks: list[tuple], out: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image,
                                    KeepTogether, PageTemplate, Paragraph,
                                    Spacer, Table, TableStyle)
    from reportlab.lib.utils import ImageReader

    pdfmetrics.registerFont(TTFont("KR", str(FONT_REG)))
    pdfmetrics.registerFont(TTFont("KR-Bold", str(FONT_BOLD)))
    pdfmetrics.registerFontFamily("KR", normal="KR", bold="KR-Bold",
                                  italic="KR", boldItalic="KR-Bold")

    W, H = A4
    MARGIN = 17 * mm
    AVAIL = W - 2 * MARGIN

    def st(name, size, leading, **kw):
        kw.setdefault("fontName", "KR")
        return ParagraphStyle(name, fontSize=size, leading=leading,
                              alignment=TA_LEFT, **kw)

    S = {
        "h1": st("h1", 15, 20, fontName="KR-Bold", spaceBefore=10, spaceAfter=6,
                 textColor=colors.HexColor("#1f3a5f")),
        "h2": st("h2", 12, 16, fontName="KR-Bold", spaceBefore=9, spaceAfter=4,
                 textColor=colors.HexColor("#1f3a5f")),
        "h3": st("h3", 10.2, 14, fontName="KR-Bold", spaceBefore=7, spaceAfter=3,
                 textColor=colors.HexColor("#b4451f")),
        "body": st("body", 8.4, 11.6, spaceAfter=3),
        "bullet": st("bullet", 8.4, 11.6, leftIndent=9, bulletIndent=2, spaceAfter=2),
        "quote": st("quote", 8.4, 11.6, leftIndent=8, borderPadding=4,
                    backColor=colors.HexColor("#f3f5f8"), spaceBefore=3, spaceAfter=4),
        "code": st("code", 7.6, 10.2, fontName="Courier", leftIndent=6,
                   backColor=colors.HexColor("#f5f5f5"), spaceBefore=3, spaceAfter=4),
        # 한글이 섞인 코드블록용 — Courier 에는 한글 글리프가 없다
        "code_kr": st("code_kr", 7.8, 10.6, leftIndent=6,
                      backColor=colors.HexColor("#f5f5f5"), spaceBefore=3, spaceAfter=4),
        "cap": st("cap", 7.4, 10, textColor=colors.HexColor("#5a6570"),
                  spaceBefore=1.5, spaceAfter=6),
        "cell": st("cell", 7.4, 9.6),
        "cellh": st("cellh", 7.4, 9.6, fontName="KR-Bold",
                    textColor=colors.white),
    }

    def rich(text: str, base="body") -> Paragraph:
        """**굵게** 와 `코드` 를 reportlab 태그로 바꾼다."""
        parts = []
        for t, bold, code in inline_runs(text):
            t = (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            if bold:
                t = f'<font name="KR-Bold">{t}</font>'
            if code:
                mono = "Courier" if _ascii(t) else "KR"
                t = f'<font name="{mono}" size="7.9">{t}</font>'
            parts.append(t)
        return Paragraph("".join(parts), S[base])

    story = []
    for b in blocks:
        kind = b[0]

        if kind == "heading":
            lvl, text = b[1], b[2]
            story.append(rich(text, {1: "h1", 2: "h2", 3: "h3"}.get(lvl, "h3")))

        elif kind == "para":
            story.append(rich(b[1]))

        elif kind == "bullet":
            story.append(rich("• " + b[1], "bullet"))

        elif kind == "ordered":
            story.append(rich(f"{b[1]}. {b[2]}", "bullet"))

        elif kind == "quote":
            story.append(rich(b[1], "quote"))

        elif kind == "code":
            esc = b[1].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            style = S["code"] if _ascii(b[1]) else S["code_kr"]
            story.append(Paragraph(esc.replace("\n", "<br/>").replace(" ", "&nbsp;"),
                                   style))

        elif kind == "rule":
            story.append(Spacer(1, 2))
            story.append(HRFlowable(width="100%", thickness=0.5,
                                    color=colors.HexColor("#ccd2d9")))
            story.append(Spacer(1, 3))

        elif kind == "image":
            path = ROOT / b[1]
            if not path.exists():
                story.append(rich(f"[그림 없음: {b[1]}]", "cap")); continue
            iw, ih = ImageReader(str(path)).getSize()
            # 파노라마처럼 아주 넓은 그림은 폭을, 그 외는 높이를 기준으로 맞춘다
            w = AVAIL if iw / ih > 2.2 else AVAIL * 0.60
            h = w * ih / iw
            if h > 58 * mm:                      # 한 쪽을 다 먹지 않게
                h = 58 * mm; w = h * iw / ih
            story.append(KeepTogether([Image(str(path), width=w, height=h),
                                       rich(b[2], "cap")]))

        elif kind == "table":
            rows = b[1]
            data = [[Paragraph(_esc(c), S["cellh" if r == 0 else "cell"])
                     for c in row] for r, row in enumerate(rows)]
            ncol = max(len(r) for r in data)
            data = [r + [Paragraph("", S["cell"])] * (ncol - len(r)) for r in data]
            t = Table(data, colWidths=[AVAIL / ncol] * ncol, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f4f6f8")]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8ced6")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]))
            story.append(t)
            story.append(Spacer(1, 3.5))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("KR", 7.5)
        canvas.setFillColor(colors.HexColor("#8a929b"))
        canvas.drawCentredString(W / 2, 10 * mm, str(canvas.getPageNumber()))
        canvas.restoreState()

    doc = BaseDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN,
                          rightMargin=MARGIN, topMargin=MARGIN,
                          bottomMargin=MARGIN, title="컴퓨터비전 Term Project")
    frame = Frame(MARGIN, MARGIN, AVAIL, H - 2 * MARGIN, id="n",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=footer)])
    doc.build(story)


def _esc(c: str) -> str:
    parts = []
    for t, bold, code in inline_runs(c):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if bold:
            t = f'<font name="KR-Bold">{t}</font>'
        if code:
            mono = "Courier" if _ascii(t) else "KR"
            t = f'<font name="{mono}" size="7.2">{t}</font>'
        parts.append(t)
    return "".join(parts)


# ──────────────────────────────── Word ────────────────────────────────
def build_docx(blocks: list[tuple], out: Path) -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
    from PIL import Image as PILImage

    doc = Document()

    # 한글 폰트 — Word 는 라틴/동아시아 글꼴을 따로 들고 있어 eastAsia 도 지정해야 한다
    KR = "Apple SD 산돌고딕 Neo"
    for name, size in (("Normal", 9.5),):
        stl = doc.styles[name]
        stl.font.name = name == "Normal" and KR or KR
        stl.font.size = Pt(size)
        stl.element.rPr.rFonts.set(qn("w:eastAsia"), KR)
        stl.element.rPr.rFonts.set(qn("w:ascii"), KR)
        stl.element.rPr.rFonts.set(qn("w:hAnsi"), KR)

    sec = doc.sections[0]
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Inches(0.7))
    usable = sec.page_width - sec.left_margin - sec.right_margin

    def set_font(run, bold=False, code=False, size=9.5, color=None):
        run.font.size = Pt(size)
        run.bold = bold
        name = "Consolas" if code else KR
        run.font.name = name
        run._element.rPr.rFonts.set(qn("w:eastAsia"), KR)
        run._element.rPr.rFonts.set(qn("w:ascii"), name)
        run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
        if color:
            run.font.color.rgb = color

    def rich_para(text, p=None, size=9.5, bold_all=False, color=None):
        p = p if p is not None else doc.add_paragraph()
        for t, bold, code in inline_runs(text):
            set_font(p.add_run(t), bold=bold or bold_all, code=code,
                     size=7.8 if code else size, color=color)
        return p

    NAVY, RUST = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xB4, 0x45, 0x1F)

    for b in blocks:
        kind = b[0]

        if kind == "heading":
            lvl, text = b[1], b[2]
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10 if lvl == 1 else 8)
            p.paragraph_format.space_after = Pt(4)
            rich_para(text, p, size={1: 15, 2: 12, 3: 10.5}.get(lvl, 10),
                      bold_all=True, color=NAVY if lvl <= 2 else RUST)

        elif kind == "para":
            rich_para(b[1])

        elif kind == "bullet":
            rich_para(b[1], doc.add_paragraph(style="List Bullet"))

        elif kind == "ordered":
            rich_para(b[2], doc.add_paragraph(style="List Number"))

        elif kind == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            rich_para(b[1], p)

        elif kind == "code":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.15)
            p.paragraph_format.space_after = Pt(6)
            set_font(p.add_run(b[1]), code=True, size=8)

        elif kind == "rule":
            p = doc.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            bd = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
            bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "4")
            bot.set(qn("w:color"), "CCD2D9")
            bd.append(bot); pPr.append(bd)

        elif kind == "image":
            path = ROOT / b[1]
            if not path.exists():
                rich_para(f"[그림 없음: {b[1]}]", size=8); continue
            iw, ih = PILImage.open(path).size
            width = usable if iw / ih > 2.2 else int(usable * 0.72)
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(path), width=width)
            cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.space_after = Pt(8)
            rich_para(b[2], cap, size=8, color=RGBColor(0x5A, 0x65, 0x70))

        elif kind == "table":
            rows = b[1]
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=0, cols=ncol)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(rows):
                cells = t.add_row().cells
                for c in range(ncol):
                    text = row[c] if c < len(row) else ""
                    para = cells[c].paragraphs[0]
                    para.paragraph_format.space_after = Pt(1)
                    rich_para(text, para, size=8, bold_all=(r == 0))
                    if r == 0:
                        sh = OxmlElement("w:shd")
                        sh.set(qn("w:fill"), "1F3A5F")
                        cells[c]._tc.get_or_add_tcPr().append(sh)
                        for run in para.runs:
                            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)

    doc.save(str(out))


def main() -> int:
    ap = argparse.ArgumentParser(description="REPORT.md → PDF / Word")
    ap.add_argument("--src", default=str(ROOT / "REPORT.md"))
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--docx", action="store_true")
    a = ap.parse_args()
    both = not (a.pdf or a.docx)

    md = Path(a.src).read_text(encoding="utf-8")
    blocks = parse(md)
    print(f"블록 {len(blocks)}개 "
          f"(표 {sum(1 for b in blocks if b[0]=='table')}, "
          f"그림 {sum(1 for b in blocks if b[0]=='image')})")

    if a.pdf or both:
        out = ROOT / "REPORT.pdf"
        build_pdf(blocks, out)
        print(f"  → {out}")
    if a.docx or both:
        out = ROOT / "REPORT.docx"
        build_docx(blocks, out)
        print(f"  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
