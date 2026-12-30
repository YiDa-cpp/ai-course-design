# -*- coding: utf-8 -*-
"""生成《银行信贷逾期预测 · 项目操作手册》Word 文档。"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = "银行信贷逾期预测_操作手册.docx"
CN = "宋体"
HEI = "黑体"
MONO = "Consolas"
NAVY = RGBColor(0x1F, 0x38, 0x64)
INK = RGBColor(0x26, 0x26, 0x26)
GRAY = RGBColor(0x66, 0x66, 0x66)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.2)
sec.header_distance = Cm(1.2)
sec.footer_distance = Cm(1.2)

style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), CN)
style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
style.paragraph_format.line_spacing = 1.4
style.paragraph_format.space_after = Pt(4)


def set_run(run, font=CN, size=10.5, bold=False, color=None, italic=False):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_rich(p, text, size=10.5, font=CN, color=INK, bold=False):
    """把 `code` 与 **加粗** 解析成 run，写进已有段落 p。"""
    parts = []
    buf = ""
    is_bold = False
    is_code = False
    idx = 0
    while idx < len(text):
        if not is_code and text.startswith("**", idx):
            if buf:
                parts.append((buf, is_bold, is_code)); buf = ""
            is_bold = not is_bold
            idx += 2
            continue
        if text[idx] == "`":
            if buf:
                parts.append((buf, is_bold, is_code)); buf = ""
            is_code = not is_code
            idx += 1
            continue
        buf += text[idx]
        idx += 1
    if buf:
        parts.append((buf, is_bold, is_code))
    for txt, bd, cd in parts:
        r = p.add_run(txt)
        set_run(r, font=MONO if cd else font,
                size=(size - 0.5) if cd else size,
                bold=bd or bold,
                color=RGBColor(0x9C, 0x27, 0x1B) if cd else color)


def para(text="", size=10.5, bold=False, font=CN, color=INK, align=None,
         first_indent=True, space_before=0, space_after=4, line=1.4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    if text:
        add_rich(p, text, size=size, font=font, color=color, bold=bold)
    return p


def h1(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(16)
    pf.space_after = Pt(8)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, font=HEI, size=15, bold=True, color=NAVY)
    # 底部细线
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "1F3864")
    bdr.append(bottom)
    pPr.append(bdr)


def h2(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, font=HEI, size=12, bold=True, color=INK)


def h3(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, font=HEI, size=10.5, bold=True, color=NAVY)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def set_cell_margins(table, top=50, bottom=50, left=90, right=90):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(val))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)


def table_borders(table, color="B4BCCC", size=4):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(size))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        borders.append(e)
    tblPr.append(borders)


def make_table(headers, rows, widths, font_size=9.5, header_fill="1F3864"):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:type"), "dxa")
    tw.set(qn("w:w"), str(int(sum(widths) * 567)))
    tblPr.append(tw)
    table_borders(t)
    set_cell_margins(t)
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)

    hdr = t.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Cm(widths[i])
        shade(cell, header_fill)
        cell.vertical_alignment = 1
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(h)
        set_run(r, font=HEI, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for ri, row in enumerate(rows):
        tr = t.add_row()
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for i, val in enumerate(row):
            cell = tr.cells[i]
            cell.width = Cm(widths[i])
            if ri % 2 == 1:
                shade(cell, "F3F6FB")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            if i == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            # 支持 **加粗** 与 `code`
            parts = []
            buf = ""
            bold = False
            code = False
            idx = 0
            while idx < len(val):
                if not code and val.startswith("**", idx):
                    if buf:
                        parts.append((buf, bold, code))
                        buf = ""
                    bold = not bold
                    idx += 2
                    continue
                if val[idx] == "`":
                    if buf:
                        parts.append((buf, bold, code))
                        buf = ""
                    code = not code
                    idx += 1
                    continue
                buf += val[idx]
                idx += 1
            if buf:
                parts.append((buf, bold, code))
            for txt, bd, cd in parts:
                r = p.add_run(txt)
                set_run(r, font=MONO if cd else CN, size=font_size if not cd else font_size - 0.5,
                        bold=bd, color=RGBColor(0x9C, 0x27, 0x1B) if cd else INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def code_block(lines, title=None):
    if title:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        set_run(r, size=9.5, bold=True, color=GRAY)
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.15)
    pf.right_indent = Cm(0.15)
    pf.space_before = Pt(2)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F5F6F9")
    pPr.append(shd)
    bdr = OxmlElement("w:pBdr")
    for edge in ("top", "bottom", "left", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "4")
        e.set(qn("w:color"), "DCE1EA")
        bdr.append(e)
    pPr.append(bdr)
    for i, line in enumerate(lines):
        r = p.add_run(line)
        set_run(r, font=MONO, size=8.5, color=RGBColor(0x22, 0x2A, 0x36))
        if i < len(lines) - 1:
            r.add_break()


def callout(lines, fill="EAF2FF", border="2F6FDE", title="提示"):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    cell = t.rows[0].cells[0]
    cell.width = Cm(15.6)
    shade(cell, fill)
    set_cell_margins(t, top=80, bottom=80, left=150, right=150)
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "right", "left"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), fill if edge != "left" else border)
        if edge == "left":
            e.set(qn("w:sz"), "18")
        borders.append(e)
    tblPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.25
    r = p.add_run(title + "　")
    set_run(r, font=HEI, size=9.5, bold=True, color=RGBColor(0x1F, 0x4E, 0x9E))
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        add_rich(p, line, size=9.5, color=INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_page_break():
    doc.add_page_break()


# ---------------- 页眉页脚 ----------------
hp = sec.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("银行信贷用户逾期预测 · 项目操作手册")
set_run(hr, size=8, color=GRAY)

fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("— ")
set_run(r, size=8, color=GRAY)

fld1 = OxmlElement("w:fldSimple")
fld1.set(qn("w:instr"), "PAGE")
r_el = OxmlElement("w:r")
rPr = OxmlElement("w:rPr")
sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rPr.append(sz)
r_el.append(rPr)
t_el = OxmlElement("w:t"); t_el.text = "1"; r_el.append(t_el)
fld1.append(r_el)
fp._p.append(fld1)

r = fp.add_run(" —")
set_run(r, size=8, color=GRAY)

# ================= 封面 =================
for _ in range(4):
    doc.add_paragraph()

para("人工智能课程设计 · 第 2 题", size=12, align=WD_ALIGN_PARAGRAPH.CENTER,
     first_indent=False, color=GRAY, space_after=6)
para("银行信贷逾期预测", size=26, font=HEI, bold=True, color=NAVY,
     align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, space_after=4)
para("项 目 操 作 手 册", size=20, font=HEI, bold=True, color=INK,
     align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, space_after=10)
para("环境准备 · 实时预测 · 全流程复现 · 问题排查", size=11,
     align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, color=GRAY, space_after=28)

# 封面信息表（无边框）
info = [
    ("适用项目", "银行信贷用户逾期预测（XGBoost + 领域特征工程）"),
    ("文档版本", "v2.0 · 2026-12-29"),
    ("适用环境", "Windows 10/11 64 位 · Python 3.12 · 纯 CPU"),
    ("配套材料", "课程设计报告、index.html 展示页、动态 Web 指挥舱（webapp.py）、app.py 实时预测 Demo"),
]
t = doc.add_table(rows=0, cols=2)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for k, v in info:
    row = t.add_row()
    c0, c1 = row.cells
    c0.width, c1.width = Cm(3.2), Cm(11.4)
    p0 = c0.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r0 = p0.add_run(k + "："); set_run(r0, font=HEI, size=10, color=NAVY, bold=True)
    p1 = c1.paragraphs[0]
    r1 = p1.add_run(v); set_run(r1, size=10, color=INK)

for _ in range(5):
    doc.add_paragraph()
para("姓名：____________　　学号：____________　　班级：____________",
     size=11, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, color=INK, space_after=6)
para("2026 年 12 月", size=10, align=WD_ALIGN_PARAGRAPH.CENTER,
     first_indent=False, color=GRAY)
add_page_break()

# ================= 1 手册说明 =================
h1("1　手册说明")
h2("1.1　这本手册解决什么问题")
para("本手册面向课程设计提交与现场演示，说明如何在本机把「银行信贷逾期预测」项目跑起来、怎么操作五种使用方式（动态 Web 指挥舱、离线静态展示页、Streamlit 单笔实时预测、Streamlit 批量预测、命令行批量预测）、如何按阶段重新训练和复现图表，以及遇到常见报错时怎么处理。手册里的命令默认在项目根目录执行：")
code_block([r"cd D:\HuaweiMoveData\Users\34079\Desktop\人工智能大作业"])
para("终端用 Windows PowerShell 或 cmd 均可，文中以 PowerShell 为例；两个系统下写法不同的命令会单独注明。")

h2("1.2　软硬件环境")
make_table(
    ["项目", "要求 / 实测配置", "说明"],
    [
        ["操作系统", "Windows 10/11 64 位", "路径含中文时避免使用老版本 Python 的并行后端"],
        ["处理器 / 内存", "x86-64 8 核 / 16 GB（最低 4 核 8 GB）", "全程 CPU 运行，无需 GPU"],
        ["Python", "3.12（实测 3.12.10）", "虚拟环境位于项目根目录 `.venv`"],
        ["磁盘", "约 2 GB 可用空间", "数据 5 MB、依赖约 1.5 GB、图表/模型约 50 MB"],
        ["浏览器", "Edge / Chrome 新版", "用于 index.html 与 Streamlit 页面"],
    ],
    [3.0, 6.6, 6.0],
)
para("主要依赖及实测版本：pandas 3.1.2、NumPy 2.5.5、scikit-learn 1.10.0、LightGBM 4.7.0、XGBoost 3.4.1（最终模型）、SHAP 0.54.1、imbalanced-learn 0.14.2、Matplotlib 3.11.2、Seaborn 0.13.2、Streamlit 1.68.0，完整列表见 `requirements.txt`。浏览器端模型对拍还需要 Node.js（仅开发验证用）。", first_indent=True, size=9.5)

h2("1.3　入口速览：什么场景用哪个")
make_table(
    ["场景", "入口", "一句话说明"],
    [
        ["答辩/评审现场演示（推荐）", "`webapp.py` + `webapp.html`", "动态 Web 指挥舱：实时预测 + Top8 SHAP + 真实样本测试台 + 阈值实验室 + CSV 批量"],
        ["离线展示/投屏备份", "`index.html`", "双击打开的一页式网页，含结论、图表、可拖动阈值滑块，并在浏览器内嵌入真实模型做离线模拟"],
        ["现场单笔实时预测", "`app.py`", "Streamlit 页面，只填 11 个业务字段，出概率 + A/B/C/D 档 + 风险解释 + 单特征 SHAP"],
        ["单条 + 批量上传演示", "`app/streamlit_app.py`", "Streamlit 完整版：12 个字段的表单 + CSV 批量上传与结果下载"],
        ["批量打分 / 接脚本", "`src.predict`", "命令行读取 CSV，在末尾追加 probability / risk_grade / decision 三列"],
        ["从零训练与复现", "`src.*` 各脚本", "数据概况 → 基线 → 集成 → 复核 → 最终评估，按第 4 章顺序执行"],
    ],
    [4.0, 4.4, 7.2],
)
callout([
    "几种展示入口读的是同一份最终模型（XGBoost，210 特征）与同一套阈值：默认阈值 0.13（均衡档），风险等级 A≥0.519、B≥0.344、C≥0.124、D<0.124。",
    "模型输出的概率未做校准，只用于排序和分档，不能直接当作“真实违约率”对外承诺。",
])

# ================= 2 安装与检查 =================
h1("2　一次性安装与环境检查")
para("项目目录已经带好 `.venv` 虚拟环境和训练好的模型；如果只是演示，通常只需要激活环境并跳到第 3 章。换一台电脑或重新搭建时，按下面的顺序做一遍。")

h2("2.1　激活虚拟环境")
code_block([
    r"cd D:\HuaweiMoveData\Users\34079\Desktop\人工智能大作业",
    r".venv\Scripts\activate",
], "PowerShell（激活成功后提示符前会出现 (.venv)）")
para("如果提示「无法加载 Activate.ps1，因为在此系统上禁止运行脚本」，在同一个窗口执行下面的命令后再激活：", first_indent=True)
code_block([
    r"Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass",
    r".venv\Scripts\activate",
])
para("不想激活也可以：把后文所有 `python` 换成 `.venv\\Scripts\\python.exe`（PowerShell 下写 `.\\\\.venv\\\\Scripts\\\\python.exe`），效果完全相同。", first_indent=True)

h2("2.2　重新安装依赖（新电脑才需要）")
code_block([
    r"py -3.12 -m venv .venv",
    r".venv\Scripts\activate",
    r"python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple",
])
para("如果卡在 `Looking in indexes` 或报 SSL / 超时错误，说明本机连不上该镜像，可换 http 镜像、阿里云镜像或走代理（见 7.2 节）。")

h2("2.3　确认数据与模型就位")
para("数据文件不进 Git，换机器后需要单独拷过来，目录结构如下：", first_indent=True)
code_block([
    r"data\raw\train.csv          11,017 行 × 201 列（必需，批量预测/训练用）",
    r"data\raw\字段解释.xlsx      字段含义表（仅生成数据字典时用）",
    r"models\final_model_full.joblib   最终模型（必需，约 1.4 MB）",
    r"reports\tables\feature_list.csv  210 个入模特征清单（必需）",
    r"reports\tables\threshold_analysis.csv  阈值扫描结果（index.html 滑块用）",
])
para("最终模型与阈值、图表已经随仓库提供；只有重新训练或补数据时才需要重跑第 4 章的脚本。")

h2("2.4　三条命令做环境自检")
code_block([
    r"python -m src.data --input data/raw/train.csv",
    r"python -m unittest discover -s tests -v",
    r"python -m src.predict --input data/raw/train.csv --output reports/pred.csv",
])
make_table(
    ["命令", "预期结果", "耗时"],
    [
        ["src.data", "样本数 11,017、字段数 201、重复行 0、正样本率 19.4608%、有缺失字段 161 个、常量字段 1 个（x_012）", "几秒"],
        ["unittest", "`Ran 11 tests ... OK`（风险分级、特征对齐、阈值判定、空值/异常输入等）", "1–2 秒"],
        ["src.predict", "读取 11,017 行，输出 reports/pred.csv；默认阈值 0.13 下拒贷 5,421 条（49.21%）", "十几秒"],
    ],
    [3.2, 9.6, 2.6],
)

h2("2.5　一键启动（推荐，不想记命令时用）")
para("双击项目根目录的 `启动项目.bat`（或在终端执行 `python start.py`），会弹出菜单：", first_indent=True)
code_block([
    r"1. 启动动态 Web 指挥舱（推荐）：http://127.0.0.1:8600（实时预测 + SHAP + 测试台 + 阈值实验室 + CSV）",
    r"2. 启动完整演示：静态展示页 + app.py（单笔 + SHAP）",
    r"3. 启动完整演示：静态展示页 + app/streamlit_app.py（单条 + 批量上传）",
    r"4. 只打开静态展示页 index.html",
    r"5. 重跑完整训练 / 评估 / 文档流程（约 20–30 分钟）",
    r"6. 环境与产物自检（关键文件、依赖、单元测试）",
    r"0. 退出",
])
para("脚本会自动使用 `.venv` 里的 Python；8600（动态 Web）/ 8501（Streamlit）端口被占用时自动换下一个空闲端口；按 Ctrl+C 或关闭窗口即可停止服务。也可跳过菜单直接传参：", first_indent=True)
code_block([
    r"python start.py web                  # 动态 Web 指挥舱 → http://127.0.0.1:8600",
    r"python start.py demo                 # 静态页 + app.py",
    r"python start.py demo --app full      # 静态页 + app/streamlit_app.py",
    r"python start.py site                 # 只打开 index.html",
    r"python start.py app --port 8502      # 只启动 app.py",
    r"python start.py full --yes           # 重跑全流程（不询问）",
    r"python start.py check                # 自检",
])

# ================= 3 使用方式 =================
h1("3　五种使用方式")
h2("3.1　方式一：动态 Web 指挥舱（推荐现场演示）")
para("`webapp.py` 是仅依赖 Python 标准库的本地 HTTP 服务，`webapp.html` 是深色风控大屏前端。启动器会先做 `/api/health` 健康检查再自动打开浏览器，默认地址 http://127.0.0.1:8600。", first_indent=True)
code_block([
    r"python start.py web                     # 推荐；或双击 启动项目.bat 选 1",
    r"python start.py web --port 8611         # 指定端口",
])
para("页面分五个操作区，均可在现场直接演示：", first_indent=True)
for b in [
    "实时预测：左侧 4 个画像按钮（优质/边缘/高风险/极高风险，约 4.5% / 31.9% / 46.6% / 63.6%，D/C/B/A 档）一键填充；11 个滑块任意拖动，约 70 毫秒返回概率、等级、审批建议与 Top8 SHAP 贡献（红=推高、绿=拉低）。",
    "真实样本测试台：点击「抽一条真实客户」→「用模型打分」→「揭示标签」，先隐藏标签再揭示正确/漏判/误拒；点「批量测 30 条」得到准确率 80.0%、TP13/FN2/FP4/TN11。",
    "阈值实验室：拖动 0.05–0.90 阈值，通过率、通过样本逾期率、召回、期望成本实时变化；拖到 0.30 时通过率约 75.4%、TP 178、成本约 948。",
    "CSV 批量打分：上传含 199 个原始字段的 CSV（可带 `user_id`），页面显示结果预览，可下载带 probability / risk_grade / decision 的 CSV。",
    "运行日志：底部记录每次 `/api/predict` 请求的耗时、概率与等级。",
]:
    para("• " + b, first_indent=True, size=9.5)
para("关闭方式：在启动窗口按 Ctrl+C 或直接关闭窗口。完整测试步骤见 `模型测试指南.md` 第 7.1 节。", first_indent=True)

h2("3.2　方式二：直接打开一页式展示页（离线答辩备份）")
para("仓库根目录的 `index.html` 是自包含的单文件网页：图表已经按相对路径引用 `reports/figures/`，阈值滑块的数据内嵌在页面里，不需要联网、不需要启动 Python。在资源管理器中双击即可，或在终端执行：", first_indent=True)
code_block([r"start index.html"])
para("页面从上到下依次是：概览 KPI、数据（缺失/相关/分箱）、方法（D1–D8 路线与特征策略）、结果（模型对比与测试集）、阈值决策（滑块联动）、可解释（SHAP）、在线试算、模型测试台、结论与局限。顶部导航会随滚动高亮当前章节。")
para("展示页内置了一个导出到浏览器的真实 XGBoost 模型（`reports/tables/web_model.json` 730 KB，纯 JavaScript 推理），在「在线试算」章节可以离线拖动 11 个字段实时看概率变化，也可以一键套用优质 / 边缘 / 高风险 / 极高风险 4 个真实客户画像（概率约 4.5% / 31.9% / 46.6% / 63.6%），并支持「▶ 自动演示」轮播；页面上的 ROC/PR 曲线也由测试集真实预测结果绘制。", first_indent=True)
para("「模型测试台」从测试划分中抽出 30 条真实客户（正负各 15 条）：点击「抽取一条真实客户」查看 11 个关键字段，点击「用模型打分」后揭示真实标签并判断正确拦截 / 漏判 / 误拒；点击「一键批量测完 30 条」可得到 30 条统计（准确率 80.0%，TP 13 / FN 2 / FP 4 / TN 11）以及与 Python 离线预测的最大误差（约 3.7×10⁻⁷）。", first_indent=True)
para("若要部署为在线网址：把仓库推到 GitHub 后，进入 Settings → Pages，Branch 选 `main`、目录选 `/ (root)` 保存，随后访问 `https://YiDa-cpp.github.io/ai-course-design/`。改了图表或指标后，用下面的命令重新生成页面：", first_indent=True)
code_block([r"python tools/build_site.py"])

h2("3.3　方式三：Streamlit 单笔实时预测（app.py）")
para("根目录 `app.py` 是面向演示的精简页面：左侧只填 11 个业务含义直观的字段，右侧输出逾期概率、A/B/C/D 风险等级、红绿灯、文字解释与单特征 SHAP 贡献。启动后浏览器会自动打开 http://localhost:8501：", first_indent=True)
code_block([
    r"streamlit run app.py",
    r"# 8501 被占用时换端口：",
    r"streamlit run app.py --server.port 8502",
])
h3("操作步骤")
para("① 在左侧逐项调整 11 个字段（默认值取自训练集中位数）；② 点击「🚀 开始预测」；③ 右侧查看概率卡片、档位徽章、四色风险灯与业务解释；④ 往下看「输入特征与样本对比」表，确认本次输入与样本中位数的差异；⑤ 演示结束后在终端按 Ctrl+C 停止服务。", first_indent=True)
h3("11 个输入字段说明")
make_table(
    ["字段", "业务含义", "控件与默认值", "风险方向（EDA 结论）"],
    [
        ["x_188", "近 30 天申请贷款机构数", "滑块 0–15，默认 0", "越高越危险：0 家 → 3 家以上，逾期率 11.8% → 35%+"],
        ["x_152", "近 30 天余额不足失败还款机构数", "滑块 0–6，默认 0", "单调上升：0/1/2/3 家为 16.7%/28.4%/38.8%/53.6%"],
        ["x_139", "近 90 天放款总笔数", "滑块 0–20，默认 1", "越高越危险，5 笔以上属高频借款"],
        ["x_142", "近 180 天放款机构数", "滑块 0–14，默认 1", "越高越危险，机构数越多负债越分散难看清"],
        ["x_122", "近 6 个月有金融类交易月份数", "滑块 0–6，默认 4", "SHAP 排名第 3；活跃月份多伴随资金周转需求"],
        ["x_127", "近 6 个月金融类消费金额均值/标准差", "滑块 0–60，默认 8", "SHAP 排名第 4；数值越高历史逾期率越高"],
        ["x_146", "近 180 天最小单笔放款金额（元）", "数字框 0–300000，默认 0", "180 天内单笔放款金额最小值；数值越低、逾期率越高"],
        ["x_125", "近 6 个月金融类消费金额（元）", "数字框 0–500000，默认 10644", "中位数约 1.06 万元，金额越高需求越旺"],
        ["x_035", "全国股份制商业银行卡片数", "滑块 0–10，默认 2", "持卡越多授信渠道越分散，负债越难看清"],
        ["x_002", "年龄（岁）", "滑块 18–70，默认 31", "逾期人群略年轻（30.9 对 32.0 岁），区分度有限"],
        ["x_003", "名下是否有房", "复选框，默认无", "有房客户逾期率反而略高（26.6% 对 18.2%），勿单独作拒贷依据"],
    ],
    [1.5, 4.4, 4.0, 5.7],
    font_size=9,
)
h3("页面背后的三个约定")
para("（1）页面只展示 11 个原始字段，其余 188 个原始字段（199 个原始特征中未在页面出现的）用训练集中位数填充，再统一派生 73 个领域特征，最终 210 列入模；中位数代表“普通客户”。默认参数下模型输出 21.82%（C 档；按 0.13 阈值判定「拒贷」）——如果用 0 填充，0 在业务上等于“没有任何交易和借款记录”的极端样本，概率会被拉高，不利于展示。", first_indent=True)
para("（2）模型按候选顺序查找：`models/final_model_full.joblib` → `models/final_model.joblib`。两者都是当前 XGBoost 最终模型（全量重训与仅训练集拟合）；旧版 LightGBM 模型已清理。", first_indent=True)
para("（3）判定阈值 `DECISION_THRESHOLD` 与 A/B/C/D 分档线 `GRADE_THRESHOLDS` 已从 `reports/tables/final_metrics.json` 动态读取（当前 0.13；A 0.519 / B 0.344 / C 0.124），页面会自动同步；`src/config.py` 中保留同名兜底常量。想改输入字段，编辑 `FEATURES` 列表（key、标签、控件、范围、默认值、提示）即可，页面会基于全量 210 特征自动派生领域特征。", first_indent=True)
callout([
    "实测参考：默认参数概率 21.82%（C 档、拒贷）；只把 x_188 调到 3、x_152 调到 2，概率升到 26.73%（仍 C 档）。原因是其余 199 个特征固定在训练集中位数，11 个字段的可调空间有限，这正好用来说明“评分来自全量特征，页面只是简化入口”。",
    "展示页的 4 个画像预设可直接得到 4.5% / 31.9% / 46.6% / 63.6%（D / C / B / A 档），差异比单字段拖动更明显，适合答辩时先演示画像、再演示滑块与测试台。",
    "想现场看到判定翻转，可把滑块/阈值的对比放到 0.29 激进档：同一客户在 0.29 下变为「通过」——这正好对应报告里“阈值比模型差异更影响业务结果”的结论。",
], fill="FFF7E8", border="E0A03C", title="演示技巧")

h2("3.4　方式四：Streamlit 完整版（app/streamlit_app.py）")
para("`app/streamlit_app.py` 是课程设计原有的完整演示页，提供 12 个字段的单条表单与「批量上传」两个页签，侧边栏可实时切换判定阈值（默认 0.13，范围 0.02–0.90）：", first_indent=True)
code_block([r"streamlit run app/streamlit_app.py"])
para("批量上传页签接受与训练集列名一致的 CSV（`user_id`、`y` 可带可不带，多余列自动忽略，缺少的特征列按缺失处理），结果可下载为 CSV。它与 `app.py` 共用同一套模型和阈值，区别是字段更多、支持批量。")

h2("3.5　方式五：命令行批量预测（src.predict）")
code_block([
    r"# 默认模型（models/final_model_full.joblib），默认阈值 0.13",
    r"python -m src.predict --input data/raw/train.csv --output reports/pred.csv",
    r"",
    r"# 指定模型与阈值",
    r"python -m src.predict --model models/final_model_full.joblib --input data/raw/train.csv --output reports/pred.csv --threshold 0.07",
])
para("输出 CSV 在原表后追加三列：`probability`（违约概率 0–1，未校准）、`risk_grade`（A/B/C/D）、`decision`（概率 ≥ 阈值 → 拒贷，否则通过）。输入列不要求和训练集完全一致：`user_id`、`y` 与多余列忽略，缺少的特征列按缺失处理。")
para("三档阈值口径（验证集，成本按漏判坏客户 : 误拒好客户 = 5 : 1 计）：", first_indent=True)
make_table(
    ["档位", "阈值", "通过率", "通过样本坏账率", "召回率", "适用业务偏好"],
    [
        ["保守", "0.07", "35.3%", "4.45%", "91.9%", "宁可错拒，控制坏账 ≤5%"],
        ["均衡（默认）", "0.13", "51.0%", "5.93%", "84.5%", "成本最低，放贷与坏账兼顾"],
        ["激进", "0.29", "73.4%", "11.70%", "55.9%", "尽量放款，容忍坏账 ≤12%"],
    ],
    [2.4, 1.4, 1.8, 3.2, 1.8, 5.0],
)

# ================= 4 全流程复现 =================
h1("4　全流程复现（重新训练与生成产物）")
para("如果只需要演示，跳过本章直接看第 3 章。下面按开发阶段列出每个脚本、命令与产出，建议按顺序执行；所有脚本固定随机种子 42，数据固定划分 train/valid/test = 70%/15%/15%。")
make_table(
    ["阶段", "命令", "耗时", "主要产出"],
    [
        ["D1 数据概况", "`python -m src.data --input data/raw/train.csv`", "几秒", "屏幕输出；数据字典 `data_dictionary.md` 已由脚本生成"],
        ["D2 探索性分析", "`notebooks/01_eda.ipynb` 已内嵌执行结果（7 张图）", "—", "reports/figures/01–07、missing_stats.csv、top_corr.csv"],
        ["D3 特征工程", "`notebooks/02_features.ipynb` 已内嵌执行结果（3 张图）", "—", "feature_list.csv、iv_summary.csv、feature_strategies.csv、woe_lr_compare.csv、imbalance_compare.csv、图 08–10"],
        ["D4 基线模型", "`python -m src.train --folds 5`", "约 1 分钟", "models/baseline_lr.joblib、baseline_metrics.json、baseline_results.csv、图 11"],
        ["D5 集成与调参", "`python -m src.train_gbm --search-iter 20`", "约 9 分钟", "models/lgbm_tuned.joblib、gbm_metrics.json、experiments.csv、图 12"],
        ["D6 复核与融合", "`python -m src.compare_models`（6 个候选重复 5×3 折 + 融合准入，约 10 分钟）", "约 10 分钟", "model_comparison.csv/json、图 13、final_model.joblib（XGBoost）"],
        ["D7 最终评估", "`python -m src.evaluate_final`", "30 秒", "models/final_model_full.joblib、final_metrics.json、threshold_analysis.csv、risk_grades.csv、shap_top_features.csv、error_cases.csv、图 14–19"],
        ["导出浏览器模型", "`python tools/export_web_model.py`", "几秒", "reports/tables/web_model.json；可选 `node tools/_verify_web_model.mjs` 对拍"],
        ["D8 测试", "`python -m unittest discover -s tests -v`", "1–2 秒", "11 项测试全部通过"],
        ["展示页刷新", "`python tools/build_site.py`", "几秒", "重新生成 index.html（阈值滑块、真实 ROC/PR 曲线与离线模型模拟）"],
        ["课程报告", "`python tools/build_report.py`", "1 分钟", "重新生成 银行信贷逾期预测_课程设计报告.docx"],
        ["架构图", "`python tools/make_arch.py`", "几秒", "reports/figures/20_architecture.png"],
    ],
    [2.7, 6.3, 2.0, 4.6],
    font_size=8.8,
)
para("注意两点：① 基线阶段（D4）Dummy、逻辑回归、决策树都统一走 `src/evaluate.py` 的指标口径，不要各写各的；所有预处理（缺失、分箱、缩放、WOE）都封装在 Pipeline 里、只在训练折 fit，避免把验证集信息漏进训练。② D7 的 `evaluate_final` 会刷新最终模型和全部图表；最终模型由 D6 选出（D6 产物 `models/final_model.joblib`，README 里说明），只做预测的用户不需要重新跑它。")

# ================= 5 关键参数 =================
h1("5　关键参数与口径")
para("集中管理路径与常量的文件是 `src/config.py`；改阈值、改标签列、改种子都在这里，不用改业务脚本。", first_indent=True)
make_table(
    ["参数", "当前值", "含义 / 改法"],
    [
        ["`TARGET_COL` / `ID_COL`", "`y` / `user_id`", "换数据集时只改这两项（当前为天池 29157 脱敏版）"],
        ["`SEED`", "42", "全局随机种子，换种子做稳健性检查"],
        ["`TEST_SIZE` / `VALID_SIZE`", "0.15 / 0.15", "分层划分比例：训练 70%、验证 15%、测试 15%"],
        ["`COST_FN` / `COST_FP`", "5.0 / 1.0", "漏判坏客户（FN）与误拒好客户（FP）的业务成本比"],
        ["`DECISION_THRESHOLD`", "0.13", "均衡档阈值，`predict` 与两个 Streamlit 页面默认值（页面另从 final_metrics.json 动态读取）"],
        ["`RISK_THRESHOLDS`", "A 0.519 / B 0.344 / C 0.124", "按验证集概率分位数划分：A 前 5%、B 5–20%、C 20–50%、D 后 50%"],
    ],
    [4.4, 4.0, 7.2],
)
para("三档阈值的业务解释见 3.4 节表；如果要写进报告或答辩，统一采用：「漏判一个坏客户记 5 分、误拒一个好客户记 1 分，在验证集上扫描阈值使期望成本最小」。当前均衡点期望成本最低（788），保守档 903、激进档 969。")

# ================= 6 产物清单 =================
h1("6　产物清单")
make_table(
    ["位置", "内容", "可否直接用于交付"],
    [
        ["`models/final_model_full.joblib`", "最终 XGBoost 模型 + 预处理 Pipeline（210 特征：137 原始 + 73 领域）", "✅ 预测/演示"],
        ["`reports/tables/`", "27 个 CSV/JSON：实验记录、特征清单、阈值扫描、分级、SHAP、错误样本、web_model.json 等", "✅ 报告素材"],
        ["`reports/figures/`", "21 张 PNG 图（01–20，含特征重要性图，均为脚本生成，可重跑）", "✅ 报告/展示页"],
        ["`data_dictionary.md`", "201 个字段的含义、类型、缺失率与建模约定", "✅ 附录"],
        ["`index.html`", "一页式静态展示页（含阈值滑块、真实 ROC/PR 曲线与浏览器内模型模拟）", "✅ 答辩投屏 / GitHub Pages"],
    ["`webapp.py`、`webapp.html`", "动态 Web 指挥舱：实时预测 / SHAP / 测试台 / 阈值实验室 / CSV", "✅ 推荐现场演示"],
    ["`app.py`、`app/streamlit_app.py`", "单笔实时预测与完整演示页", "✅ 现场演示"],
        ["`银行信贷逾期预测_课程设计报告.docx`", "课程设计报告（按模板十章结构）", "✅ 提交"],
        ["`银行信贷逾期预测_操作手册.docx`", "本文档", "✅ 附录/使用说明"],
        ["`notebooks/`、`src/`、`tests/`、`tools/`", "分析与训练脚本、单元测试、报告/展示页生成脚本", "✅ 代码附录"],
    ],
    [5.2, 7.4, 3.0],
    font_size=8.8,
)

# ================= 7 故障排查 =================
h1("7　常见问题排查")
h2("7.1　启动与环境类")
make_table(
    ["现象", "原因", "解决"],
    [
        ["`无法加载 Activate.ps1`", "PowerShell 执行策略禁止本地脚本", "`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` 后重新激活，或直接用 `.venv\\Scripts\\python.exe`"],
        ["`No module named src`", "不在项目根目录，或没激活 .venv", "`cd` 到项目根目录并确认 `.venv` 已激活（提示符前有 `(.venv)`）"],
        ["`ModuleNotFoundError: streamlit`", "Streamlit 未安装", "`python -m pip install streamlit -i https://pypi.tuna.tsinghua.edu.cn/simple`"],
        ["pip 卡在 `Looking in indexes` 或 SSL 超时", "本机访问 https 镜像失败", "换 http 镜像：`-i http://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn`；或阿里云镜像；或走代理 `--proxy http://127.0.0.1:7890`；或关闭代理后重试"],
        ["`No module named pip` / ensurepip 失败", "沙箱或受限环境禁止写临时目录", "在普通终端重新 `py -3.12 -m venv .venv`；受限沙箱里跑 pip 写临时目录会 `Errno 13`，请在普通终端执行"],
        ["8501 端口被占用", "同时开了两个 Streamlit", "`streamlit run app.py --server.port 8502`，浏览器访问新端口"],
    ],
    [4.6, 4.6, 6.4],
    font_size=8.8,
)
h2("7.2　模型与数据类")
make_table(
    ["现象", "原因", "解决"],
    [
        ["页面报「找不到模型文件」", "模型文件缺失或不在候选路径", "确认 `models/final_model_full.joblib` 存在；若没有，运行 `python -m src.evaluate_final` 重新生成"],
        ["`FileNotFoundError: data/raw/train.csv`", "数据未随 Git 提交", "把 train.csv 放到 `data/raw/`，字段解释.xlsx 放到同一目录"],
        ["页面报「特征不一致」/ 预测报 feature mismatch", "`feature_list.csv` 与模型不是同一版", "重新运行 `python -m src.evaluate_final` 生成配套模型与特征清单，不要混用旧文件"],
        ["预测结果几乎全是 D 档 / 全是拒贷", "阈值过高、输入列名写错或大量字段缺失", "检查 CSV 表头是否用 `x_001`… 列名；把 `--threshold` 调到 0.13 或 0.07 对比；用 `src.data` 确认数据正常"],
        ["CSV 第 2 行起有默认值 / 列全空", "用 Excel 打开或保存过 CSV 后格式被改", "用 WPS/Excel 打开时选 UTF-8 并不要保存回 CSV；预测输出统一用 `utf-8-sig` 编码"],
        ["`UnicodeEncodeError`（joblib loky）", "中文路径导致并行子进程编码异常", "代码里已把交叉验证 `n_jobs` 设为 1；自己新写的并行脚本也请设 `n_jobs=1` 或用英文路径"],
        ["页面能打开但不显示结果", "没有点击「开始预测」，或预测时报错", "先点按钮；看右侧是否出现红色错误卡片与「查看详细报错」折叠区；按 7.1/7.2 排查"],
    ],
    [4.6, 4.6, 6.4],
    font_size=8.8,
)

# ================= 8 验收与演示 =================
h1("8　验收清单与演示建议")
h2("8.1　提交前自检清单")
make_table(
    ["检查项", "操作", "预期"],
    [
        ["环境可用", "`python -m src.data --input data/raw/train.csv`", "打印 11,017 行 × 201 列、正样本率 19.4608%"],
        ["测试通过", "`python -m unittest discover -s tests -v`", "Ran 11 tests … OK"],
        ["批量预测", "`python -m src.predict --input data/raw/train.csv`", "生成 reports/pred.csv，默认拒贷 49.21%（5,421 条）"],
        ["最终指标", "`python -m src.evaluate_final` 后看 final_metrics.json", "测试集 AUC 0.8055、KS 0.4887、PR-AUC 0.4611"],
        ["静态页", "双击 `index.html`，检查阈值滑块、在线试算与自动演示", "滑块联动通过率/坏账率；4 个画像为 4.5% / 31.9% / 46.6% / 63.6%"],
        ["模型测试台", "`index.html` →「模型测试台」→ 一键批量测完 30 条", "准确率 80.0%，TP13 / FN2 / FP4 / TN11，JS 与 Python 误差 < 1e-6"],
        ["测试指南", "查看 `模型测试指南.md` 并按五层方法逐项核对", "单测、全量指标、CV、阈值、交互/批量五层均一致"],
    ["动态指挥舱", "`python start.py web`，切画像、抽测试样本、拖阈值、传 2 行 CSV", "五区均可用，API 200，批量 30 条 80.0%"],
    ["单笔 Demo", "`streamlit run app.py`，默认参数点预测", "概率约 21.82%（C 档、拒贷），无报错"],
        ["完整 Demo", "`streamlit run app/streamlit_app.py`，批量上传 train.csv", "输出带 probability / risk_grade / decision 的 CSV"],
        ["报告与文档", "打开 docx 检查图表与页码", "30 页报告、数据字典、操作手册齐全"],
    ],
    [3.0, 6.4, 6.2],
    font_size=8.8,
)
h2("8.2　5 分钟演示流程（建议顺序）")
para("①（30 秒）执行 `python start.py web` 打开动态 Web 指挥舱（http://127.0.0.1:8600），一句带过“11,017 条、201 列、210 个入模特征（137 原始 + 73 领域）、测试集 AUC 0.8055”。②（1 分钟）在指挥舱依次点「优质客户 / 极高风险客户」画像（4.5% D 档 → 54.5% A 档），拖一个滑块看概率与 Top8 SHAP 贡献实时变化（红推高、绿拉低）。③（45 秒）切到「测试台」：抽一条真实客户 → 用模型打分 → 揭示真实标签；再批量测 30 条（80.0%，TP13/FN2/FP4/TN11）。④（45 秒）在「阈值实验室」拖滑块 0.07→0.13→0.29，说清阈值由 5:1 漏判/误拒成本比推出。⑤（30 秒）上传 2 行 CSV 展示批量打分与下载。⑥（1 分钟）打开 `index.html` 作为离线备份页，讲数据→方法→结果→阈值→可解释。⑦（30 秒）打开 `reports/figures/12_gbm_roc_pr.png` 和 `16_shap_global.png` 收尾：模型看的是“平均交易金额/放款金额 + 多头借贷 + 还款失败”这几类信号，和 EDA、IV 排序一致。")
callout([
    "演示时不要在评审面前现场重训（compare_models 就要 20 分钟）；提前把模型、图表、CSV 都生成好，现场只做推理和阈值切换。",
    "遇到极端的演示输入时，先说明“概率未校准，档位是相对风险”；被问到“为什么拒绝这个人”时，用页面解释 + SHAP waterfall 回答，不要说“模型就是这么算的”。",
])

# ================= 附录 =================
h1("附录 A　命令速查卡")
code_block([
    r"# 基础",
    r"cd D:\HuaweiMoveData\Users\34079\Desktop\人工智能大作业",
    r".venv\Scripts\activate",
    r"",
    r"# 一键启动（推荐）",
    r"python start.py                      # 菜单；或双击 启动项目.bat",
    r"",
    r"# 一页式展示（无需 Python）",
    r"start index.html",
    r"streamlit run app.py                      # 单笔实时预测 11 字段",
    r"streamlit run app/streamlit_app.py        # 完整版：单条 + 批量上传",
    r"",
    r"# 批量预测 / 测试",
    r"python -m src.predict --input data/raw/train.csv --output reports/pred.csv",
    r"python -m src.predict --model models/final_model_full.joblib --input data/raw/train.csv --output reports/pred.csv --threshold 0.07",
    r"python -m unittest discover -s tests -v",
    r"",
    r"# 全流程复现（按顺序）",
    r"python -m src.data --input data/raw/train.csv",
    r"python -m src.train --folds 5",
    r"python -m src.train_gbm --search-iter 20",
    r"python -m src.compare_models",
    r"python -m src.evaluate_final",
    r"python tools/export_web_model.py",
    r"node tools/_verify_web_model.mjs          # 可选：浏览器模型与 Python 对拍",
    r"python tools/build_site.py",
    r"python tools/build_report.py",
])
h1("附录 B　项目目录简图")
code_block([
    r"人工智能大作业/",
    r"├─ data/raw/                 train.csv、字段解释.xlsx（不进 Git）",
    r"├─ models/                   final_model_full / final_model / baseline_lr 共 3 个模型文件",
    r"├─ notebooks/                01_eda、02_features",
    r"├─ reports/figures/          01–20 共 21 张 PNG 图（脚本生成）",
    r"├─ reports/tables/           指标 JSON、实验记录、阈值/分级/SHAP 表",
    r"├─ src/                      config / data / features / train / train_gbm /",
    r"│                           compare_models / evaluate / evaluate_final / predict",
    r"├─ app/streamlit_app.py      完整演示页（12 字段 + 批量上传）",
    r"├─ tests/test_predict.py     11 项单元测试",
    r"├─ tools/                    build_site.py、build_report.py、build_manual.py、export_web_model.py、web_model.js 等",
    r"├─ webapp.py                动态 Web 指挥舱服务（实时预测/SHAP/测试台/阈值/CSV）",
    r"├─ webapp.html              动态 Web 指挥舱前端（深色风控大屏）",
    r"├─ app.py                    Streamlit 单笔实时预测（11 字段）",
    r"├─ start.py                  一键启动器（菜单 / 演示 / 自检 / 重跑全流程）",
    r"├─ 启动项目.bat              Windows 双击入口（等同 python start.py）",
    r"├─ index.html                一页式展示页（自适应手机）",
    r"├─ data_dictionary.md        201 个字段的数据字典",
    r"├─ 使用教程.md                精简版命令教程",
    r"├─ 模型测试指南.md            五层测试方法、对拍结果与通过标准",
    r"├─ 银行信贷逾期预测_课程设计报告.docx",
    r"├─ 银行信贷逾期预测_开发规划.docx",
    r"└─ 银行信贷逾期预测_操作手册.docx",
])

# 保存
doc.save(OUT)
print("saved", OUT)
