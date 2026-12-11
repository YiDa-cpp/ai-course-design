# -*- coding: utf-8 -*-
"""生成《银行信贷用户逾期预测》课程设计开发规划 DOCX。"""
import os
import re

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

CN_BODY = "宋体"
CN_HEAD = "微软雅黑"
EN_BODY = "Times New Roman"
EN_CODE = "Consolas"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GRAY = RGBColor(0x59, 0x59, 0x59)
MIDGRAY = RGBColor(0x7F, 0x7F, 0x7F)
DARK = RGBColor(0x26, 0x26, 0x26)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xB0, 0x1F, 0x1F)
CODE_COLOR = RGBColor(0x9C, 0x27, 0x1B)

TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")

LEFT = WD_ALIGN_PARAGRAPH.LEFT
CENTER = WD_ALIGN_PARAGRAPH.CENTER
RIGHT = WD_ALIGN_PARAGRAPH.RIGHT
VCENTER = WD_ALIGN_VERTICAL.CENTER
VTOP = WD_ALIGN_VERTICAL.TOP


def set_run(run, cn=CN_BODY, en=EN_BODY, size=10.5, bold=False, color=DARK, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)


def add_rich(p, text, size=10.5, color=DARK, bold=False, cn=CN_BODY, en=EN_BODY):
    """支持 **加粗**、*斜体* 与 `内联代码` 标记。"""
    for part in TOKEN_RE.split(str(text)):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = p.add_run(part[2:-2])
            set_run(r, cn, en, size, True, color)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = p.add_run(part[1:-1])
            set_run(r, cn, EN_CODE, size - 0.5, bold, CODE_COLOR)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1])
            set_run(r, cn, en, size, bold, color, italic=True)
        else:
            r = p.add_run(part)
            set_run(r, cn, en, size, bold, color)


def para(doc, text="", size=10.5, color=DARK, bold=False, align=None,
         before=0, after=4, line=1.4, indent=0, first=0,
         cn=CN_BODY, en=EN_BODY, keep_next=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if indent:
        pf.left_indent = Cm(indent)
    if first:
        pf.first_line_indent = Cm(first)
    if align is not None:
        p.alignment = align
    if keep_next:
        pf.keep_with_next = True
    if text:
        add_rich(p, text, size, color, bold, cn, en)
    return p


def add_bottom_border(p, color="1F3864", sz=8, space=4):
    pPr = p._p.get_or_add_pPr()
    old = pPr.find(qn("w:pBdr"))
    if old is not None:
        pPr.remove(old)
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)
    anchor = None
    for tag in ("w:shd", "w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr", "w:sectPr"):
        el = pPr.find(qn(tag))
        if el is not None:
            anchor = el
            break
    if anchor is not None:
        anchor.addprevious(pBdr)
    else:
        pPr.append(pBdr)


def set_outline(p, level):
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(level))
    anchor = pPr.find(qn("w:rPr"))
    if anchor is not None:
        anchor.addprevious(ol)
    else:
        pPr.append(ol)


def h1(doc, text, before=18, after=8):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.keep_with_next = True
    pf.line_spacing = 1.2
    r = p.add_run(text)
    set_run(r, CN_HEAD, CN_HEAD, 15, True, NAVY)
    add_bottom_border(p, "1F3864", 8)
    set_outline(p, 0)
    return p


def h2(doc, text, before=12, after=4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.keep_with_next = True
    pf.line_spacing = 1.25
    r = p.add_run(text)
    set_run(r, CN_HEAD, CN_HEAD, 12, True, BLUE)
    set_outline(p, 1)
    return p


def bullets(doc, items, size=10.5, indent=0.55, after=2):
    for it in items:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(indent)
        pf.first_line_indent = Cm(-0.42)
        pf.space_before = Pt(0)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.35
        p.alignment = LEFT
        r = p.add_run("•  ")
        set_run(r, CN_BODY, CN_BODY, size, False, BLUE)
        add_rich(p, it, size, DARK)


def numbered(doc, items, size=10.5, indent=0.6, after=3):
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(indent)
        pf.first_line_indent = Cm(-0.6)
        pf.space_before = Pt(0)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.35
        p.alignment = LEFT
        r = p.add_run("%d.  " % i)
        set_run(r, CN_BODY, EN_BODY, size, True, BLUE)
        add_rich(p, it, size, DARK)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    # shd must come after tcBorders and before noWrap/tcMar/vAlign
    anchor = None
    for tag in ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark"):
        el = tcPr.find(qn(tag))
        if el is not None:
            anchor = el
            break
    if anchor is not None:
        anchor.addprevious(shd)
    else:
        tcPr.append(shd)


def set_table_borders(tbl, color="BFBFBF", sz=4, none=False):
    tblPr = tbl._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        if none:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        borders.append(el)
    anchor = None
    for tag in ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook"):
        el = tblPr.find(qn(tag))
        if el is not None:
            anchor = el
            break
    if anchor is not None:
        anchor.addprevious(borders)
    else:
        tblPr.append(borders)


def set_cell_margins(tbl, top=40, bottom=40, left=95, right=95):
    tblPr = tbl._tbl.tblPr
    old = tblPr.find(qn("w:tblCellMar"))
    if old is not None:
        tblPr.remove(old)
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    anchor = None
    for tag in ("w:tblLook", "w:tblCaption", "w:tblDescription"):
        el = tblPr.find(qn(tag))
        if el is not None:
            anchor = el
            break
    if anchor is not None:
        anchor.addprevious(mar)
    else:
        tblPr.append(mar)


def fix_widths(tbl, widths):
    tbl.autofit = False
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.gridCol_lst, widths):
        gc.set(qn("w:w"), str(int(Cm(w).twips)))


def style_cell(cell, text, size=9, bold=False, color=DARK, align=LEFT,
               valign=VCENTER, cn=CN_BODY):
    cell.vertical_alignment = valign
    lines = str(text).split("\n")
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.15
        add_rich(p, line, size, color, bold, cn, cn)


def make_table(doc, headers, rows, widths, size=9, aligns=None,
               header_align=CENTER, zebra=True, first_bold=False,
               header_fill="1F3864"):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_widths(tbl, widths)
    set_table_borders(tbl)
    set_cell_margins(tbl)
    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.width = Cm(widths[i])
        shade(cell, header_fill)
        style_cell(cell, h, size=size, bold=True, color=WHITE,
                   align=header_align, cn=CN_HEAD)
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cell = tbl.rows[ri].cells[ci]
            cell.width = Cm(widths[ci])
            if zebra and ri % 2 == 0:
                shade(cell, "F4F7FB")
            a = aligns[ci] if aligns else LEFT
            style_cell(cell, val, size=size, bold=(first_bold and ci == 0),
                       color=DARK, align=a)
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for row in tbl.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    return tbl


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, CN_BODY, CN_BODY, 9, True, NAVY)


def callout(doc, title, lines, fill="EDF3FA", accent="2E74B5",
            title_color=NAVY, size=9.5):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_widths(tbl, [16.6])
    set_table_borders(tbl, none=True)
    set_cell_margins(tbl, 90, 90, 140, 120)
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.6)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, val, sz, color in (("top", "nil", 0, "auto"),
                                 ("left", "single", 24, accent),
                                 ("bottom", "nil", 0, "auto"),
                                 ("right", "nil", 0, "auto")):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), val)
        if val != "nil":
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)
    shade(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run(title)
    set_run(r, CN_HEAD, CN_HEAD, 10, True, title_color)
    for line in lines:
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.3
        add_rich(p, line, size, DARK)
    para(doc, "", after=2)


def code_block(doc, lines, size=8.5):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_widths(tbl, [16.6])
    set_table_borders(tbl, color="DCE3EC", sz=4)
    set_cell_margins(tbl, 80, 80, 120, 100)
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.6)
    shade(cell, "F7F9FC")
    cell.vertical_alignment = VTOP
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.15
        r = p.add_run(line if line else " ")
        set_run(r, CN_BODY, EN_CODE, size, False, DARK)
    para(doc, "", after=2)


def meta_line(doc, text):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), "2E74B5")
    pBdr.append(left)
    pPr.append(pBdr)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "EDF3FA")
    pPr.append(shd)
    pf = p.paragraph_format
    pf.left_indent = Cm(0.18)
    pf.space_before = Pt(2)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.25
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, CN_BODY, CN_BODY, 9, False, GRAY)


def phase(doc, title, meta, tasks, dod, risk):
    h2(doc, title)
    meta_line(doc, meta)
    numbered(doc, tasks)
    p = para(doc, "验收标准", 10, NAVY, True, before=5, after=2, keep_next=True)
    bullets(doc, dod, size=10)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.35
    r = p.add_run("风险与应对：")
    set_run(r, CN_BODY, CN_BODY, 10, True, RED)
    add_rich(p, risk, 10, DARK)


# ---------------------------------------------------------------- 文档
doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.3)
sec.bottom_margin = Cm(2.2)
sec.left_margin = Cm(2.2)
sec.right_margin = Cm(2.2)
sec.different_first_page_header_footer = True

normal = doc.styles["Normal"]
normal.font.name = EN_BODY
normal.font.size = Pt(10.5)
normal.font.color.rgb = DARK
normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_BODY)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.4

# 页眉
hp = sec.header.paragraphs[0]
hp.alignment = RIGHT
r = hp.add_run("《银行信贷用户逾期预测》课程设计 · 开发规划")
set_run(r, CN_BODY, CN_BODY, 8.5, False, MIDGRAY)
add_bottom_border(hp, "D9E2F3", 4)

# 页脚
fp = sec.footer.paragraphs[0]
fp.alignment = CENTER


def add_field(p, instr):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "17")
    rPr.append(sz)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "7F7F7F")
    rPr.append(color)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    p._p.append(fld)


r = fp.add_run("第 ")
set_run(r, CN_BODY, CN_BODY, 8.5, False, MIDGRAY)
add_field(fp, "PAGE")
r = fp.add_run(" 页　共 ")
set_run(r, CN_BODY, CN_BODY, 8.5, False, MIDGRAY)
add_field(fp, "NUMPAGES")
r = fp.add_run(" 页")
set_run(r, CN_BODY, CN_BODY, 8.5, False, MIDGRAY)

# ---------------------------------------------------------------- 封面
for _ in range(4):
    doc.add_paragraph()

para(doc, "人工智能课程设计 · 开发规划", 11, GRAY, False, CENTER, after=12, cn=CN_HEAD, en=CN_HEAD)
p = para(doc, "银行信贷用户逾期预测", 28, NAVY, True, CENTER, after=6, cn=CN_HEAD, en=CN_HEAD)
para(doc, "基于集成学习的二分类风控建模", 14, BLUE, False, CENTER, after=4, cn=CN_HEAD, en=CN_HEAD)
para(doc, "10 个工作日开发规划 · v1.0", 10.5, MIDGRAY, False, CENTER, after=8)
p = doc.add_paragraph()
p.alignment = CENTER
p.paragraph_format.space_after = Pt(26)
add_bottom_border(p, "2E74B5", 10)

info = [
    ("选题来源", "课程设计指南 第 2 题（★★ 中等）"),
    ("技术方向", "结构化数据挖掘 · 金融风控"),
    ("计划周期", "10 个工作日（可压缩至 7 天）"),
    ("核心工具", "Python · scikit-learn · LightGBM · SHAP"),
    ("文档版本", "v1.0 · 2026-12-11"),
]
tbl = doc.add_table(rows=len(info), cols=2)
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
fix_widths(tbl, [4.2, 8.8])
set_table_borders(tbl, none=True)
set_cell_margins(tbl, 60, 60, 110, 110)
for i, (k, v) in enumerate(info):
    c0, c1 = tbl.rows[i].cells
    c0.width = Cm(4.2)
    c1.width = Cm(8.8)
    shade(c0, "EDF3FA")
    style_cell(c0, k, 10, True, NAVY, LEFT)
    style_cell(c1, v, 10, False, DARK, LEFT)

for _ in range(7):
    doc.add_paragraph()
para(doc, "姓名：____________　　学号：____________　　班级：____________", 10.5, DARK, False, CENTER, after=6)
para(doc, "2026 年 12 月", 10, GRAY, False, CENTER)
doc.add_page_break()

# ---------------------------------------------------------------- 总览
h1(doc, "总览：一页纸看完全程", before=0)
para(doc, "项目目标：以银行信贷申请数据为输入，预测借款人未来是否发生严重逾期，输出违约概率与 A/B/C/D 风险等级；"
          "完整走通“数据—特征—模型—评估—解释—演示”六步，并形成一份可复现的课程设计报告。",
     after=6)

caption(doc, "表 1　阶段路线图（10 个工作日）")
make_table(
    doc,
    ["阶段", "工期", "核心任务", "关键产出", "里程碑"],
    [
        ["P0 环境与数据", "D1", "建仓库、装依赖、拿数据、写数据字典", "可运行骨架", "一条命令打印数据概况"],
        ["P1 探索性分析", "D2", "分布、缺失、目标关系、泄漏排查", "EDA 图 6–8 张 + 5 条结论", "能讲清哪些特征有用"],
        ["P2 特征工程", "D3", "划分、清洗、分箱、编码、衍生", "Pipeline + 特征清单", "无泄漏、可复现"],
        ["P3 基线模型", "D4", "Dummy / LR / 决策树 + 统一评估", "基线结果表", "指标口径统一"],
        ["P4 集成与调参", "D5–D6", "RF / XGBoost / LightGBM + 调参", "模型对比表 + 最优模型", "CV AUC 达标"],
        ["P5 评估与解释", "D7", "测试集评估、阈值、SHAP、错误分析", "最终指标 + 阈值建议", "能解释阈值与特征"],
        ["P6 系统与测试", "D8", "预测脚本 / 界面 + 测试用例", "可运行 Demo", "三条命令跑通"],
        ["P7 报告与答辩", "D9–D10", "报告、PPT、彩排", "报告 + PPT + 录屏", "脱稿回答 5 问"],
    ],
    [2.7, 1.8, 4.8, 4.0, 3.3],
    size=8.5,
    aligns=[LEFT, CENTER, LEFT, LEFT, LEFT],
    first_bold=True,
)

callout(doc, "三条铁律（违反任何一条都会返工）", [
    "**1. 先跑通，再优化。** D4 之前只做基线，不调参、不堆模型；没有基线就没有改进方向。",
    "**2. 先划分，再特征。** 所有分箱、编码、缩放只在训练折上 fit；全量 fit 再划分是本项目最常见的泄漏来源。",
    "**3. 测试集只碰一次。** 调参与阈值都在验证集完成，测试集只做最终验收；反复看测试集会直接毁掉结果的可信度。",
])

callout(doc, "今天就做的三件事", [
    "① 注册天池，确认数据集 29157 可以下载；不行就先下载 UCI 信用卡违约数据集（免登录）。",
    "② 建仓库、装环境，跑通“读数据 + 打印 shape”这一行代码。",
    "③ 建 `data_dictionary.md`，先写 10 个字段的含义与缺失率。",
], fill="FFF7E6", accent="C58B00", title_color=RGBColor(0x8A, 0x5A, 0x00))

# ---------------------------------------------------------------- 1
h1(doc, "1　项目定义")
h2(doc, "1.1　选题与目标")
para(doc, "**选题：** 银行信贷用户逾期预测（指南第 2 题，★★ 中等，结构化风控建模）。", after=3)
para(doc, "**报告题目建议：** 《基于集成学习的银行信贷用户逾期预测》。", after=3)
para(doc, "**任务定义：** 给定借款人的申请信息与历史还款行为，预测其在未来观察窗口内是否发生严重逾期（如 90 天以上），"
          "输出 [0,1] 违约概率，并按阈值划分风险等级。", after=3)
para(doc, "**范围边界：** 不做实时风控系统，不做深度学习序列模型，不涉及拒绝推断；聚焦表格数据建模全流程、"
          "模型可解释性与可演示性。", after=3)
para(doc, "**预期亮点：** WOE/IV 特征筛选、四类模型横向对比、业务成本驱动的阈值选择、SHAP 个体解释、轻量演示界面。", after=6)

h2(doc, "1.2　交付物清单")
caption(doc, "表 2　交付物清单")
make_table(
    doc,
    ["交付物", "形式", "说明"],
    [
        ["源码仓库", "Git / 文件夹", "含 README、requirements.txt、可执行脚本"],
        ["数据字典", "Markdown / 表格", "字段含义、类型、缺失率、取值范围"],
        ["实验记录", "表格", "每次实验一行：数据版本、特征版本、模型、参数、指标"],
        ["模型文件", ".joblib", "最优模型 + 预处理 Pipeline 一起持久化"],
        ["演示程序", "CLI / Streamlit", "单条输入与批量 CSV 预测"],
        ["实验图表", "PNG", "ROC、PR、KS、混淆矩阵、特征重要性、SHAP"],
        ["课程报告", "DOCX + PDF", "按模板十章撰写"],
        ["答辩材料", "PPTX + 录屏", "12–15 页，含 3 分钟演示脚本"],
    ],
    [3.0, 3.0, 10.6],
    aligns=[LEFT, LEFT, LEFT],
    first_bold=True,
)

h2(doc, "1.3　成功标准")
caption(doc, "表 3　成功标准")
make_table(
    doc,
    ["维度", "及格线", "目标线", "验证方式"],
    [
        ["模型效果", "测试集 AUC ≥ 0.75", "AUC ≥ 0.78，KS ≥ 0.35", "测试集一次性评估"],
        ["稳定性", "5 折 AUC 标准差 ≤ 0.02", "标准差 ≤ 0.015", "分层交叉验证"],
        ["可复现", "固定种子，脚本可重跑", "重跑指标误差 < 0.005", "按 README 重跑一遍"],
        ["工程化", "三条命令跑通训练与预测", "带界面或批量预测", "全新环境验收"],
        ["文档", "十章齐全，无缺项", "图表规范、有错误分析", "对照模板逐节检查"],
    ],
    [2.4, 4.2, 4.2, 5.8],
    aligns=[LEFT, LEFT, LEFT, LEFT],
    first_bold=True,
)
para(doc, "注：表中数字是参考线。D4 基线跑完后，用“基线 + 0.02～0.03”重新锁定目标线，写进报告 2.3 节，避免目标拍脑袋。",
     9, GRAY, after=4, line=1.35)

# ---------------------------------------------------------------- 2
h1(doc, "2　阶段执行计划")
para(doc, "每个阶段都给出四件事：任务清单、产出物、验收标准、风险应对。验收标准不通过，不进入下一阶段。", after=4)

phase(
    doc,
    "2.1　P0 环境与数据（D1）",
    "工期 D1　｜　前置：无　｜　产出：仓库骨架、requirements.txt、数据字典",
    [
        "建仓库与目录（见 4.1），初始化 Git，写 README 骨架。",
        "创建虚拟环境并安装依赖，用 `pip freeze > requirements.txt` 锁定版本。",
        "获取数据：优先指南给的天池数据集 29157；失败则依次切换 Give Me Some Credit、UCI 信用卡违约数据集。原始文件放 `data/raw/`，只读，记录来源链接与文件 MD5。",
        "写 `src/data.py`：读取数据并打印 shape、字段类型、缺失率 Top10、正样本率、重复行数。",
        "写 `data_dictionary.md`：字段名、类型、业务含义、缺失率、取值范围、是否可能泄漏。",
    ],
    [
        "一条命令输出数据概况，且可重复运行。",
        "正样本率、缺失率 Top10、重复行数有明确记录。",
        "划分比例与随机种子（建议 42）写进配置文件。",
    ],
    "天池需登录或实名认证 → 提前一天注册；任何下载问题 30 分钟内切备选，不在数据获取上纠缠。",
)

phase(
    doc,
    "2.2　P1 探索性分析（D2）",
    "工期 D2　｜　前置：P0　｜　产出：EDA notebook、报告图 6–8 张、5 条结论",
    [
        "单变量：数值字段画直方图与箱线图，类别字段画 Top15 频数图。",
        "目标关系：数值字段分 10 箱看逾期率曲线；类别字段看各取值的逾期率。",
        "缺失分析：缺失率排序，比较“缺失/不缺失”两组的逾期率，判断是否随机缺失。",
        "泄漏排查：ID、时间戳、贷后还款与催收字段、与标签定义重叠的字段，一律标记待删。",
        "异常值：负值、超大值、逻辑矛盾（年龄 0 或 150、收入为 0 却有贷款）。",
    ],
    [
        "能回答：哪 5 个特征最有区分度？缺失是否随机？有没有必须删的泄漏字段？",
        "每张要进报告的图都能用一句话说明“所以呢”。",
    ],
    "图越画越多 → 只美化要进报告的图，其余留在 notebook；EDA 阶段不做任何建模。",
)

phase(
    doc,
    "2.3　P2 特征工程（D3）",
    "工期 D3　｜　前置：P1　｜　产出：Pipeline、特征清单（含 IV）、处理前后对比",
    [
        "划分：train / valid / test = 70 / 15 / 15，`stratify=y`，固定种子；测试集封存。",
        "清洗：缺失率 > 80% 删列；数值用中位数填充并加缺失指示变量；类别填 `Unknown`；异常值按 1% / 99% 分位盖帽。",
        "分箱与筛选：决策树分箱或等频分箱 → WOE 编码 → 按 IV 筛选（保留 0.02 < IV < 0.5）。",
        "编码与缩放：低基数字段 One-Hot；高基数字段 WOE；逻辑回归前做标准化。",
        "衍生特征（按实际字段取舍）：负债收入比、月供收入比、历史逾期次数合计、最近一次逾期距今天数、额度使用率。",
        "不平衡：对比 `class_weight`、`scale_pos_weight`、SMOTE 三种策略，SMOTE 只在训练折内做。",
    ],
    [
        "Pipeline 的 fit 只发生在训练集，验证 / 测试只 transform。",
        "处理后的数据无缺失、无无穷值。",
        "特征清单能追溯到原始字段，IV 有记录。",
    ],
    "分箱过拟合 → 分箱规则只在训练折学习；类别过多 → 低频合并为 Other；衍生特征宁少勿滥。",
)

phase(
    doc,
    "2.4　P3 基线模型（D4）",
    "工期 D4　｜　前置：P2　｜　产出：统一评估模块、基线结果表、ROC / PR 图",
    [
        "DummyClassifier（多数类或先验）作为效果下限。",
        "逻辑回归（标准化 / WOE 输入），保留系数用于解释。",
        "限制深度的决策树，作为可解释对照。",
        "写 `src/evaluate.py`：AUC、KS、PR-AUC、F1、Precision、Recall、混淆矩阵、阈值曲线，一次调用输出全部。",
        "5 折 StratifiedKFold，记录均值 ± 标准差与学习曲线。",
    ],
    [
        "所有模型走同一个评估函数，指标口径一致。",
        "结果表可由脚本一键重生成。",
    ],
    "指标口径不一致 → 先写评估函数，再跑任何模型；基线跑不通就不进入 P4。",
)

phase(
    doc,
    "2.5　P4 集成模型与调参（D5–D6）",
    "工期 D5–D6　｜　前置：P3　｜　产出：模型对比表、最优模型、调参记录",
    [
        "随机森林 / ExtraTrees，作为 bagging 对照。",
        "XGBoost 与 LightGBM（主力），开启类别权重与早停。",
        "调参：RandomizedSearchCV，每个模型 30–50 组；先固定学习率 0.05 粗搜，再小范围细化；每组配置都要记录。",
        "特征方案对比：全特征 vs IV 筛选 vs 重要性 Top-K。",
        "可选：LR + LightGBM 软投票，或基于 OOF 预测的 Stacking；没有稳定提升就不写进最终方案。",
    ],
    [
        "最优模型 5 折 AUC 均值 ≥ 基线 + 0.02。",
        "训练集与验证集 AUC 差距 < 0.03。",
        "批量推理 1000 条 < 0.1 秒。",
    ],
    "调参时间失控 → 单模型限时 2 小时，到点即停；过拟合 → 降树深、加正则、早停。",
)

phase(
    doc,
    "2.6　P5 评估、阈值与可解释性（D7）",
    "工期 D7　｜　前置：P4　｜　产出：最终指标、阈值建议、SHAP 图、错误案例",
    [
        "测试集最终评估（此前不打开）。",
        "阈值分析：扫描阈值，画 Precision / Recall / 通过率曲线；假设 FN 成本 : FP 成本 = 5 : 1，选期望损失最小的阈值，并给保守 / 均衡 / 激进三档。",
        "风险分级：按概率分 A / B / C / D 四档，统计各档逾期率与人数占比。",
        "可解释：全局特征重要性、SHAP summary / bar，挑 2 个典型样本做 waterfall。",
        "错误分析：FP、FN 各挑 5 条，归纳共性（如某类职业、某个收入区间）。",
    ],
    [
        "能回答：阈值为什么定在这？模型主要看哪些特征？错在哪类人身上？",
        "报告 6.2 / 6.3 所需图表全部就位。",
    ],
    "反复看测试集调参 → 测试集只允许一次最终评估，之后冻结模型。",
)

phase(
    doc,
    "2.7　P6 系统封装与测试（D8）",
    "工期 D8　｜　前置：P5　｜　产出：可运行 Demo、测试用例表、README",
    [
        "`predict.py`：加载 Pipeline + 模型，支持单条 JSON 与批量 CSV，输出概率、判定结果、风险等级。",
        "输入校验：字段缺失、类型错误、空值、超范围值 → 明确报错信息。",
        "模型与预处理一起用 joblib 持久化，文件名带版本与日期。",
        "可选：Streamlit 页面（单条表单 + 批量上传 + 结果下载）。",
        "设计不少于 10 条测试用例：正常、边界、缺失、异常、空文件、字段错位。",
    ],
    [
        "全新环境按 README 三条命令跑通。",
        "任何异常输入都不崩溃，返回可读提示。",
        "断网也能演示（本地模型 + 本地数据）。",
    ],
    "依赖缺失 → 锁定 requirements；现场故障 → 提前录屏备份。",
)

phase(
    doc,
    "2.8　P7 报告与答辩（D9–D10）",
    "工期 D9–D10　｜　前置：P6　｜　产出：报告终稿、PPT、演示脚本、录屏",
    [
        "写作顺序：先写 4 / 5 / 6 章（素材最全），再补 2 / 3 章，最后写摘要（300 字）与 2.4 节。",
        "图表规范：统一字体与配色，连续编号（图 1、表 1），每图配一句结论。",
        "参考文献 10–15 条：评分卡综述、XGBoost、LightGBM、SMOTE、SHAP、信用风险教材。",
        "PPT 12–15 页：问题—数据—方法—结果—演示—总结。",
        "彩排 2 次，控制在 8–10 分钟；准备第 8 节的 5 个必答问题。",
    ],
    [
        "按模板十章逐项对照，无缺项。",
        "图表编号连续、正文有引用。",
        "能脱稿讲清技术路线与三个关键决策。",
    ],
    "写作拖延 → D7 晚先写第 6 章；格式返工 → 全程用样式，不手动调字号。",
)

# ---------------------------------------------------------------- 3
h1(doc, "3　技术方案要点")
h2(doc, "3.1　数据与字段")
bullets(doc, [
    "**主数据：** 天池数据集 29157（指南第 2 题参考源）。",
    "**备选 A：** Kaggle *Give Me Some Credit*，15 万行、10 个特征，目标列 `SeriousDlqin2yrs`，公开基线 AUC 约 0.75–0.80。",
    "**备选 B：** UCI *Default of Credit Card Clients*，3 万行、23 个特征，免登录可直接下载。",
    "**标签定义：** 明确“逾期”的判定口径（如逾期 90 天以上）与观察窗口，写进报告 4.1；不同数据集口径不同，不能混用。",
    "**泄漏红线：** 贷后还款字段、催收字段、ID、时间戳、与标签同源的计算字段。",
    "**样本量：** 超过 20 万行时，可先对负样本下采样做快速实验，最终模型用全量重训。",
])

h2(doc, "3.2　特征工程清单")
caption(doc, "表 4　特征工程处理清单")
make_table(
    doc,
    ["类别", "方法", "要点"],
    [
        ["缺失值", "删除 / 中位数填充 / 缺失指示变量", "缺失率 > 80% 删列；指示变量保留“缺失”这一信息"],
        ["异常值", "分位盖帽、逻辑修正", "1% / 99% 分位；负值按业务规则处理"],
        ["分箱", "等频或决策树分箱 + WOE", "检查单调性；规则只在训练折学习"],
        ["筛选", "IV、相关性、模型重要性", "0.02 < IV < 0.5；相关性 > 0.8 择一"],
        ["编码", "One-Hot / WOE", "低基数 One-Hot，高基数 WOE"],
        ["缩放", "StandardScaler", "仅逻辑回归等对尺度敏感的模型需要"],
        ["衍生", "比率、计数、时间差", "业务可解释优先，宁少勿滥"],
        ["不平衡", "类别权重 / SMOTE", "SMOTE 只在训练折内，验证集保持真实分布"],
    ],
    [2.2, 5.6, 8.8],
    aligns=[LEFT, LEFT, LEFT],
    first_bold=True,
)

h2(doc, "3.3　模型与调参")
bullets(doc, [
    "**基线：** Dummy、逻辑回归、浅层决策树。",
    "**主力：** LightGBM（速度与精度平衡）；XGBoost 作对照；随机森林作 bagging 对照。",
    "**关键参数：** `n_estimators`、`learning_rate`、`num_leaves` / `max_depth`、`min_child_samples`、`subsample`、"
    "`colsample_bytree`、`reg_lambda`、`scale_pos_weight`。",
    "**调参策略：** 先粗后细，单模型限时；用早停和 5 折交叉验证控制过拟合。",
    "**融合（选做）：** LR + LightGBM 软投票，或基于 OOF 预测的 Stacking；没有稳定提升就不写进最终方案。",
])

h2(doc, "3.4　评价指标与阈值")
bullets(doc, [
    "**主指标：** AUC（排序能力）；辅助 KS（风控常用）、PR-AUC（不平衡场景）、F1 与 Recall@阈值。",
    "**不使用 accuracy：** 逾期样本占比低时，全判“不逾期”也能得到很高的准确率。",
    "**阈值：** 在验证集上按业务成本选择；报告里同时给保守 / 均衡 / 激进三档，以及对应通过率与逾期率。",
    "**稳定性：** 报告 5 折均值 ± 标准差，以及训练集与验证集的指标差距。",
])

h2(doc, "3.5　防泄漏与可复现")
bullets(doc, [
    "先划分，再 fit；所有预处理进 Pipeline，杜绝“全量 fit 再划分”。",
    "固定随机种子；记录数据版本（文件名 + MD5）与代码版本。",
    "每次实验一行记录（见 4.3）；图表由脚本生成，不手工改数字。",
    "若某模型 AUC 异常高（如 > 0.95），先怀疑泄漏，再怀疑模型。",
])

# ---------------------------------------------------------------- 4
h1(doc, "4　工程规范")
h2(doc, "4.1　目录结构")
code_block(doc, [
    "loan-default/",
    "├─ data/",
    "│  ├─ raw/                  # 原始数据，只读",
    "│  └─ processed/            # 清洗后数据",
    "├─ notebooks/",
    "│  ├─ 01_eda.ipynb",
    "│  ├─ 02_features.ipynb",
    "│  ├─ 03_models.ipynb",
    "│  └─ 04_evaluation.ipynb",
    "├─ src/",
    "│  ├─ config.py             # 路径、种子、超参",
    "│  ├─ data.py               # 读取与数据概况",
    "│  ├─ features.py           # Pipeline：清洗 / 分箱 / 编码",
    "│  ├─ train.py              # 训练与交叉验证",
    "│  ├─ evaluate.py           # 指标与图表",
    "│  └─ predict.py            # 单条 / 批量预测",
    "├─ configs/",
    "│  └─ lgbm.yaml",
    "├─ models/                  # .joblib 模型与 Pipeline",
    "├─ reports/",
    "│  ├─ figures/              # 报告用图",
    "│  └─ tables/               # 结果表",
    "├─ tests/",
    "│  └─ test_predict.py",
    "├─ app/",
    "│  └─ streamlit_app.py      # 可选",
    "├─ requirements.txt",
    "└─ README.md",
])

h2(doc, "4.2　环境与依赖")
para(doc, "Python 3.10 或 3.11；Windows 下建议 `py -3.10 -m venv .venv`。依赖：pandas、numpy、scikit-learn、"
          "lightgbm、xgboost、imbalanced-learn、matplotlib、seaborn、shap、joblib；可选 streamlit、jupyterlab。", after=4)
para(doc, "三条命令跑通（虚拟环境激活后）：", 10, NAVY, True, after=3)
code_block(doc, [
    "pip install -r requirements.txt",
    "python -m src.train --config configs/lgbm.yaml",
    "python -m src.predict --input data/raw/sample.csv --output reports/pred.csv",
])
para(doc, "若 lightgbm 安装失败：改用 sklearn 的 HistGradientBoostingClassifier，报告里说明原因即可，不影响选题成立。",
     9.5, GRAY, after=4, line=1.35)

h2(doc, "4.3　实验记录模板")
caption(doc, "表 5　实验记录模板（每次实验追加一行）")
make_table(
    doc,
    ["实验ID", "日期", "数据版本", "特征版本", "模型", "关键参数", "CV AUC", "KS", "备注"],
    [
        ["E001", "D4", "raw-v1", "v1", "Dummy", "—", "0.500", "0.00", "效果下限"],
        ["E002", "D4", "raw-v1", "v1", "LR", "C=1.0", "0.7xx", "0.xx", "基线"],
    ],
    [1.6, 1.2, 1.8, 1.8, 2.2, 4.2, 1.4, 1.1, 2.3],
    size=8.5,
    aligns=[CENTER, CENTER, CENTER, CENTER, LEFT, LEFT, CENTER, CENTER, LEFT],
)

# ---------------------------------------------------------------- 5
h1(doc, "5　报告章节映射")
para(doc, "写报告时不再从零构思：每一节都能从前面阶段的产出里直接取素材。", after=4)
caption(doc, "表 6　报告十章与素材映射")
make_table(
    doc,
    ["模板章节", "写什么", "直接可用的素材"],
    [
        ["一 摘要", "300 字：背景、方法、结果、亮点", "最后写，从 1.1 与 6.2 压缩"],
        ["2.1 背景与意义", "信贷风控行业现状、评分卡价值", "P1 结论 + 行业资料"],
        ["2.2 研究现状", "逻辑回归评分卡 → 树模型 → 集成学习 → 可解释性", "参考文献 10 条"],
        ["2.3 内容与目标", "任务定义、指标目标、范围边界", "本文 1.1、1.3"],
        ["2.4 组织结构", "各章一句话", "最后写"],
        ["3.1 开发环境", "系统、语言、库版本、硬件", "requirements.txt + 机器配置"],
        ["3.2 技术原理", "LR、GBDT、XGBoost、LightGBM、WOE/IV、AUC/KS、SHAP", "3.3 / 3.4 + 教材"],
        ["4.1 数据集", "来源、规模、字段、标签口径", "数据字典"],
        ["4.2 预处理", "清洗、分箱、编码、划分、不平衡", "P2 记录 + 处理前后对比"],
        ["4.3 总体架构", "数据层—特征层—模型层—评估层—应用层", "架构图（draw.io 画）"],
        ["4.4 功能设计", "各模块职责与调用关系", "4.1 目录 + 模块说明"],
        ["5.1 模块实现", "逐模块开发过程", "代码 + 提交记录"],
        ["5.2 核心代码", "Pipeline、训练、评估、预测", "贴关键函数，配注释"],
        ["5.3 问题与解决", "踩坑：泄漏、过拟合、不平衡、环境", "从 D2 起每天记 3 行"],
        ["6.1 评价指标", "定义、公式、为什么选这些", "3.4"],
        ["6.2 结果展示", "指标表、ROC/PR、混淆矩阵、阈值曲线、SHAP", "P4 / P5 图表"],
        ["6.3 对比分析", "模型横向对比、特征方案对比、阈值三档", "模型对比表"],
        ["七 系统测试", "用例表：输入、预期、实际、结论", "P6 测试表"],
        ["八 总结与展望", "完成情况、不足、改进方向", "时间外验证、拒绝推断、在线学习"],
        ["九 参考文献", "10–15 条，GB/T 7714 格式", "Zotero / 知网导出"],
        ["十 附录", "源码、日志、完整结果表", "仓库打包"],
    ],
    [3.4, 7.4, 5.8],
    size=8.5,
    aligns=[LEFT, LEFT, LEFT],
    first_bold=True,
)

# ---------------------------------------------------------------- 6
h1(doc, "6　风险登记表")
caption(doc, "表 7　风险登记表")
make_table(
    doc,
    ["风险", "概率 / 影响", "应对措施", "触发信号"],
    [
        ["数据无法下载或需实名", "中 / 高", "提前注册；备选 UCI 数据集；30 分钟内切换", "下载页打不开、需付费"],
        ["字段含义理解错误", "高 / 中", "对照数据集说明写数据字典；不确定字段先不入模", "字段名含糊、口径不明"],
        ["类别不平衡导致指标虚高", "高 / 中", "类别权重 + 阈值 + PR-AUC；禁用 accuracy", "正样本 < 10%"],
        ["过拟合", "中 / 中", "早停、正则、简化特征、交叉验证监控", "训练 / 验证 AUC 差 > 0.05"],
        ["数据泄漏", "中 / 高", "先划分再 fit；删 ID / 时间 / 贷后字段", "AUC 异常 > 0.95"],
        ["环境依赖冲突", "中 / 中", "venv + 锁定版本；备用 HistGradientBoosting", "lightgbm 安装失败"],
        ["时间不足", "高 / 高", "砍调参与界面，保 LR + LightGBM + 报告", "进度落后 2 天"],
        ["答辩演示故障", "低 / 高", "本地模型 + 离线数据 + 录屏备份", "现场网络或环境异常"],
        ["报告格式返工", "中 / 中", "全程用样式；提前按模板建骨架", "手动调字号、图表编号乱"],
    ],
    [4.4, 2.2, 6.8, 3.2],
    size=8.5,
    aligns=[LEFT, CENTER, LEFT, LEFT],
)

# ---------------------------------------------------------------- 7
h1(doc, "7　里程碑检查清单")
para(doc, "每天收工前对照一遍，未打勾的项次日优先补齐。", after=4)
caption(doc, "表 8　里程碑检查清单")
make_table(
    doc,
    ["时间", "完成标志"],
    [
        ["D1", "☐ 环境可跑　☐ 数据到位　☐ 数据字典初稿"],
        ["D2", "☐ EDA 图 6 张　☐ 5 条结论　☐ 泄漏字段清单"],
        ["D3", "☐ 数据划分完成　☐ Pipeline 通过　☐ 特征表含 IV"],
        ["D4", "☐ 评估函数　☐ 基线三模型　☐ 基线结果表"],
        ["D5", "☐ RF / XGB / LGBM 跑通　☐ 首轮调参"],
        ["D6", "☐ 最优模型确定　☐ 模型对比表　☐ 过拟合检查"],
        ["D7", "☐ 测试集评估　☐ 阈值三档　☐ SHAP 图　☐ 报告第 6 章初稿"],
        ["D8", "☐ predict.py　☐ 测试 10 条　☐ README 跑通　☐ 录屏"],
        ["D9", "☐ 报告 2 / 3 / 4 / 5 章　☐ 图表编号　☐ 参考文献"],
        ["D10", "☐ 摘要与 2.4 节　☐ 格式检查　☐ PPT　☐ 彩排"],
    ],
    [2.2, 14.4],
    size=9,
    aligns=[CENTER, LEFT],
    first_bold=True,
)

# ---------------------------------------------------------------- 8
h1(doc, "8　答辩准备")
h2(doc, "8.1　五个必答问题")
qa = [
    ("为什么选 LightGBM，而不是深度学习？",
     "表格数据、样本量万级，树模型性价比最高；训练快、支持缺失与类别特征、可解释；深度学习在此规模不占优，且难以解释。"),
    ("逾期样本很少，怎么处理不平衡？",
     "类别权重 + 阈值调整 + 选对指标（AUC / PR-AUC / Recall）；SMOTE 只在训练折；不使用 accuracy。"),
    ("阈值怎么定，业务上意味着什么？",
     "漏判（FN）成本高于误判（FP），按 5 : 1 的成本在验证集上最小化期望损失；同时给三档供业务选择。"),
    ("怎么保证没有数据泄漏？",
     "先划分再 fit，预处理全部进 Pipeline；删除 ID / 时间 / 贷后字段；AUC 异常高时优先排查泄漏。"),
    ("模型可解释性如何？",
     "WOE 系数方向 + 特征重要性 + SHAP 个体解释，能说明“为什么这个人被判定为高风险”。"),
]
for i, (q, a) in enumerate(qa, 1):
    p = para(doc, "Q%d　%s" % (i, q), 10.5, NAVY, True, before=5, after=2, keep_next=True)
    para(doc, "A：%s" % a, 10, DARK, after=2, indent=0.4)

h2(doc, "8.2　三分钟演示脚本")
caption(doc, "表 9　三分钟演示脚本")
make_table(
    doc,
    ["时间", "内容", "要点"],
    [
        ["0:00–0:30", "问题与数据", "一句话讲清任务、样本量、正样本率"],
        ["0:30–1:30", "方法与对比", "流水线图 + 模型对比表，突出阈值选择"],
        ["1:30–2:30", "Demo", "单条高风险样本 + 批量 CSV 结果"],
        ["2:30–3:00", "结论与不足", "指标 + 一条改进方向（时间外验证）"],
    ],
    [2.6, 4.6, 9.4],
    size=9,
    aligns=[CENTER, LEFT, LEFT],
)

# ---------------------------------------------------------------- 附
h1(doc, "附：7 天压缩版")
para(doc, "若截止日只剩一周，按下面合并；砍掉的是“加分项”，不是“及格项”。", after=4)
bullets(doc, [
    "D1 数据 + EDA 合并；D2 特征 + 逻辑回归基线；D3 LightGBM + 模型对比；D4 阈值分析 + SHAP（选做）；"
    "D5 预测脚本 + 测试；D6–D7 报告 + PPT。",
    "**砍掉：** XGBoost 全量调参、Streamlit 界面、模型融合。",
    "**必须保留：** LR 与 LightGBM 两组对比、ROC / PR 曲线、阈值分析、测试用例表。",
])

out = "银行信贷逾期预测_开发规划.docx"
doc.save(out)
print("saved:", os.path.abspath(out))
