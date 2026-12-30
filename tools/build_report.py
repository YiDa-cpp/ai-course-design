# -*- coding: utf-8 -*-
"""生成课程设计报告 docx（银行信贷逾期预测）。

运行：.venv\\Scripts\\python tools/build_report.py
输出：银行信贷逾期预测_课程设计报告.docx
"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "银行信贷逾期预测_课程设计报告.docx"

DOC = Document()
SEC = DOC.sections[0]
SEC.page_width = Cm(21.0)
SEC.page_height = Cm(29.7)
SEC.top_margin = Cm(2.54)
SEC.bottom_margin = Cm(2.54)
SEC.left_margin = Cm(3.0)
SEC.right_margin = Cm(2.5)

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
LATIN_FONT = "Times New Roman"
CODE_FONT = "Consolas"


def set_run_font(run, size=12, bold=False, east=BODY_FONT, latin=LATIN_FONT,
                 color=None, italic=False):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)


def body(text, indent=True, size=12, bold=False, before=0, after=0,
         line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, color=None):
    p = DOC.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(size * 2) if indent else Pt(0)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, color=color)
    return p


def h1(text, page_break=True):
    p = DOC.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(0 if page_break else 18)
    pf.space_after = Pt(12)
    pf.line_spacing = 1.3
    pf.keep_with_next = True
    if page_break:
        pf.page_break_before = True
    r = p.add_run(text)
    set_run_font(r, size=16, bold=True, east=HEAD_FONT, latin="Times New Roman")
    return p


def h2(text):
    p = DOC.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(12)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.35
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size=14, bold=True, east=HEAD_FONT)
    return p


def caption(text, before=6, after=12, keep=False):
    p = DOC.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.2
    pf.keep_with_next = keep
    r = p.add_run(text)
    set_run_font(r, size=10.5, bold=False)
    return p


def shade_cell(cell, hex_color):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcpr.append(shd)


def set_table_borders(table, size=12, color="444444"):
    tbl = table._tbl
    tblpr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:color"), color)
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblpr.append(borders)


def table_cell(cell, text, bold=False, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = 1.15
    pf.space_before = Pt(2)
    pf.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold)


def table(headers, rows, widths, cap=None, font_size=10.5, first_align_left=False):
    if cap:
        caption(cap, before=6, after=4, keep=True)
    t = DOC.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_table_borders(t)
    tblpr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblpr.append(layout)
    tblw = OxmlElement("w:tblW")
    tblw.set(qn("w:type"), "dxa")
    tblw.set(qn("w:w"), str(int(sum(widths) * 567)))
    tblpr.append(tblw)
    margins = OxmlElement("w:tblCellMar")
    for edge, val in (("top", 40), ("bottom", 40), ("left", 70), ("right", 70)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    tblpr.append(margins)
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    hdr = t.rows[0]
    trpr = hdr._tr.get_or_add_trPr()
    tblheader = OxmlElement("w:tblHeader")
    tblheader.set(qn("w:val"), "true")
    trpr.append(tblheader)
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        shade_cell(cell, "E8EEF7")
        table_cell(cell, h, bold=True, size=font_size)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if (first_align_left and i == 0) else WD_ALIGN_PARAGRAPH.CENTER
            table_cell(cells[i], str(val), size=font_size, align=align)
    for row in t.rows:
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trpr.append(cant)
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    p = DOC.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    return t


def figure(name, width_cm, cap):
    p = DOC.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width_cm))
    caption(cap, before=2, after=10)


def code_block(lines, size=8.5):
    p = DOC.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.line_spacing = 1.0
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    pf.left_indent = Cm(0.4)
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F4F5F7")
    ppr.append(shd)
    for i, line in enumerate(lines):
        r = p.add_run(line)
        set_run_font(r, size=size, east=CODE_FONT, latin=CODE_FONT)
        if i < len(lines) - 1:
            r.add_break()
    return p


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(t)
    run._r.append(fld3)
    set_run_font(run, size=9)


# ---------------- 页眉页脚 ----------------
hp = SEC.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("银行信贷用户逾期预测 · 人工智能课程设计")
set_run_font(hr, size=9, color=(120, 120, 120))

fp = SEC.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_page_number(fp)

# ---------------- 封面 ----------------
for _ in range(4):
    p = DOC.add_paragraph()
    p.paragraph_format.space_after = Pt(0)

p = DOC.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("人工智能课程设计报告")
set_run_font(r, size=22, bold=True, east=HEAD_FONT)

p = DOC.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(30)
p.paragraph_format.space_after = Pt(6)
r = p.add_run("基于集成学习的")
r.add_break()
r.add_text("银行信贷用户逾期预测")
set_run_font(r, size=26, bold=True, east=HEAD_FONT)

p = DOC.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(50)
r = p.add_run("Credit Default Prediction with Ensemble Learning")
set_run_font(r, size=14, east=BODY_FONT)

info = [("姓　　名", "张溢轩"), ("学　　号", "2430502168"),
        ("班　　级", "计科241"), ("指导教师", "____________")]
t = DOC.add_table(rows=0, cols=2)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for label, val in info:
    cells = t.add_row().cells
    cells[0].width = Cm(3.2)
    cells[1].width = Cm(6.0)
    table_cell(cells[0], label, size=14, align=WD_ALIGN_PARAGRAPH.RIGHT)
    table_cell(cells[1], val, size=14, align=WD_ALIGN_PARAGRAPH.LEFT)

for _ in range(5):
    DOC.add_paragraph()
p = DOC.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("2026 年 12 月")
set_run_font(r, size=14)

# ---------------- 一、摘要 ----------------
h1("一、课程设计摘要")
body(
    "本文以天池贷款违约预测数据集为对象，完成银行信贷用户逾期预测的全流程建模。数据包含 11017 条申请记录、"
    "201 个字段，逾期样本占 19.46%，且有 74 个字段的缺失率超过一半。本文先建立覆盖全部字段的数据字典，"
    "再在 70%/15%/15% 的分层划分上完成缺失处理与近常量筛查，得到 137 个原始特征，并进一步构造交易结构、放款趋势、"
    "还款质量、申请行为四个维度的 73 个领域特征，最终 210 列入模；"
    "随后对比逻辑回归、决策树、随机森林、XGBoost 与 LightGBM，并用重复 5×3 折交叉验证与配对 t 检验复核模型差异。"
    "领域特征与调参后的 XGBoost 在验证集上 AUC 为 0.7725、KS 为 0.4477，测试集一次性评估的 AUC 为 0.8055、KS 为 0.4887。"
    "最后以 5∶1 的漏判/误拒成本扫描阈值，给出保守、均衡、激进三档业务口径与 A/B/C/D 风险等级，"
    "并用 SHAP 对全局特征与个体决策进行解释。系统提供命令行、Streamlit 页面、深色动态 Web 指挥舱与可离线运行的静态展示页四类交互入口，"
    "展示页内置真实的最终模型，可在浏览器中完成单客户试算、画像预设与 30 条真实样本测试台对拍，"
    "11 项自动化测试全部通过，代码、图表与实验记录均可复现。"
)
body("关键词：信用风险；逾期预测；XGBoost；特征工程；重复交叉验证；SHAP；阈值决策", indent=False, before=12)
body("中图分类号：TP181　　文献标识码：A", indent=False, size=10.5)

# ---------------- 二、绪论 ----------------
h1("二、绪论")

h2("2.1　背景与意义")
body(
    "消费信贷与信用卡业务在近十年快速扩张，借款人违约带来的信用风险是金融机构最核心的风险来源之一。"
    "传统风控依赖专家规则与评分卡，虽然可解释，但规则维护成本高，对高维、非线性、强交互的申请行为数据利用不足。"
    "机器学习模型能够从历史申请与交易记录中自动学习违约模式，在保持一定可解释性的前提下显著提升排序能力，"
    "已成为信贷审批、额度管理与贷后监控的常用工具。"
)
body(
    "从业务视角看，逾期预测并不是单纯的分类问题：漏判一个坏客户带来的损失通常远高于误拒一个好客户，"
    "模型输出的概率还需要被翻译成通过率、坏账率与风险等级，才能被风控人员使用。因此，一个完整的课程设计"
    "不仅要追求 AUC，还要回答“阈值定在哪里”“为什么拒绝这个人”“结果能否复现”三个问题。"
)
body(
    "本课题的意义在于：以真实脱敏数据为载体，完整走通数据理解、特征工程、模型对比、统计复核、业务阈值与"
    "可解释性分析的链路；同时把工程规范（分层划分、Pipeline 防泄漏、测试集只评估一次、实验记录）落到代码中，"
    "为后续课程学习与实习面试提供可展示的项目。"
)

h2("2.2　国内外研究现状")
body(
    "信用评分领域长期以逻辑回归评分卡为主流。Siddiqi 系统总结了评分卡的变量分箱、WOE 编码与评分刻度方法；"
    "Lessmann 等在多个信用数据集上对比了 41 种分类器，发现集成树类模型整体优于单一模型，但差距依赖数据与调参。"
    "国内竞赛与工业实践中，XGBoost、LightGBM 因训练快、支持缺失值、可输出特征重要性，成为表格风控的默认选择。"
)
body(
    "在不平衡学习方面，Chawla 提出的 SMOTE 通过插值合成少数类样本，被广泛用于逾期样本偏少的场景；"
    "但若在划分前全局过采样，会因同一借款人信息泄漏到验证集而高估效果，因此工程上更强调折内采样与类别权重。"
    "在可解释性方面，Lundberg 与 Lee 提出的 SHAP 基于 Shapley 值给出满足可加性的特征贡献，TreeSHAP 使树模型"
    "的个体解释可以在毫秒级完成，已成为风控解释的事实标准。"
)
body(
    "现有工作的不足主要体现在三点：一是很多竞赛方案只报告交叉验证分数，缺少对验证集、测试集与重复交叉验证"
    "差异的统计讨论；二是阈值多按 0.5 或 F1 最大选取，与“漏判成本高于误拒”的业务现实脱节；三是特征高度脱敏时，"
    "特征重要性难以转成业务语言。本文针对这三点分别引入重复交叉验证与配对检验、成本驱动的三档阈值、"
    "以及带业务含义的 SHAP 解释。"
)

h2("2.3　主要研究内容与开发目标")
body("围绕上述问题，本文完成以下五部分工作：", indent=True)
for txt in [
    "（1）数据理解与字典建设：统计样本量、标签分布、缺失结构与字段类型，结合字段说明建立覆盖 199 个特征的数据字典。",
    "（2）特征工程与防泄漏：完成分层划分、缺失与近常量处理、4 组 73 个领域特征构造，以及编码与不平衡策略对比；"
    "所有预处理与派生都逐行完成，不接触标签，训练/验证/测试三档独立计算。",
    "（3）模型对比与统计复核：以逻辑回归、决策树为基线，对比随机森林、XGBoost、LightGBM，并用重复 5×3 折交叉验证与配对 t 检验判断差异是否显著。",
    "（4）业务阈值与风险分级：按 5∶1 的漏判/误拒成本扫描阈值，给出保守、均衡、激进三档口径，并将概率映射为 A/B/C/D 四级。",
    "（5）可解释与工程交付：用 SHAP 解释全局与个体决策，提供命令行、Streamlit 与浏览器内真实模型试算的静态展示页，配套 11 项自动化测试与《模型测试指南》。",
]:
    body(txt)
body(
    "开发目标：验证集 AUC 不低于 0.75（实际达到 0.7725）；固定随机种子后重跑指标误差小于 0.005；"
    "三条命令完成训练、评估与预测；报告中的每张图都能由脚本重新生成。范围边界为：不做实时风控系统、"
    "不做深度学习序列模型、不涉及拒绝推断与在线学习。"
)

h2("2.4　论文组织结构")
body(
    "全文共十章。第一章为摘要；第二章介绍背景、研究现状与目标；第三章说明开发环境与关键技术原理；"
    "第四章介绍数据集、预处理与总体设计；第五章给出模块实现与核心代码，并讨论关键问题；第六章展示实验结果并分析；"
    "第七章介绍系统测试；第八章总结全文并展望；第九章为参考文献；第十章为附录。"
)

# ---------------- 三、环境与原理 ----------------
h1("三、开发环境与关键技术原理")

h2("3.1　软硬件环境")
body(
    "项目在 Windows 11 上开发，使用 Python 3.12 虚拟环境管理依赖，主要库版本见表 1。实验全程使用 CPU，"
    "未依赖 GPU；LightGBM 调参阶段开启多线程，其余脚本固定随机种子 42 以保证可复现。"
)
table(
    ["类别", "项目", "版本 / 配置"],
    [
        ["硬件", "处理器 / 内存", "x86-64 8 核 / 16 GB"],
        ["系统", "操作系统", "Windows 11 64 位"],
        ["语言", "Python", "3.12"],
        ["数据", "pandas / NumPy", "3.1.2 / 2.5.5"],
        ["建模", "scikit-learn", "1.10.0"],
        ["建模", "LightGBM / XGBoost", "4.7.0 / 3.4.1"],
        ["解释", "SHAP", "0.54.1"],
        ["不平衡", "imbalanced-learn", "0.14.2"],
        ["可视化", "Matplotlib / Seaborn", "3.11.2 / 0.13.2"],
        ["演示", "Streamlit", "1.68"],
    ],
    widths=[2.4, 6.0, 7.0],
    cap="表 1　软硬件与主要依赖版本",
)

h2("3.2　核心技术原理")
body(
    "本节只介绍与实现直接相关的原理，公式中的符号在首次出现时说明。"
)

body(
    "（1）逻辑回归与评分卡。逻辑回归假设违约的对数几率是特征的线性函数：log(p/(1-p)) = w·x + b，"
    "其中 p 为违约概率，w 为系数，b 为截距。参数通过最小化对数损失（交叉熵）求解，系数符号可直接解释为"
    "“该特征增大时违约几率上升还是下降”。工业评分卡通常在 WOE 编码后建模，使每个分箱对应一个分数段；"
    "本文用逻辑回归作为可解释基线。"
)
body(
    "（2）决策树与集成学习。CART 以基尼指数或平方误差选择分裂点。随机森林对样本做自助采样、对特征做随机子集，"
    "再对多棵树投票，降低方差；梯度提升树（GBDT）则串行拟合负梯度，逐步逼近目标。XGBoost 在损失函数上做二阶泰勒展开，"
    "并加入叶子数与叶子权重的正则项；LightGBM 采用直方图分裂、leaf-wise 生长、单边梯度采样（GOSS）与互斥特征捆绑（EFB），"
    "在中小规模表格数据上训练更快、内存更省。本文以 LightGBM 为主力模型。"
)
body(
    "（3）不平衡数据与评估指标。逾期样本仅占 19.46%，若使用准确率，全部预测为“不违约”即可获得 80% 以上的分数，"
    "因此本文禁用 accuracy，主用 AUC（排序能力）、KS（风控常用的区分度，等于真正率与假正率之的最大差）、"
    "PR-AUC（不平衡场景下对少数类更敏感）与固定阈值下的 F1、召回率。类别不平衡通过类别权重与折内 SMOTE 处理。"
)
body(
    "（4）分箱、WOE 与 IV。设第 i 个分箱中好、坏客户数分别为 G_i、B_i，则 WOE_i = ln((G_i/G)/(B_i/B))，"
    "IV = Σ (G_i/G − B_i/B) × WOE_i。IV 衡量单变量对好坏样本的区分能力，经验上 0.02–0.1 为弱、0.1–0.3 为中、"
    "0.3 以上为强。本文用决策树分箱后计算 IV，作为特征筛选与解释的辅助。"
)
body(
    "（5）SHAP 可解释性。SHAP 把模型输出分解为基准值与各特征贡献之和：f(x) = φ_0 + Σ φ_i，"
    "其中 φ_i 是特征 i 的 Shapley 值。TreeSHAP 利用树结构精确计算该值。全局重要性用平均绝对 SHAP 衡量，"
    "个体解释用 waterfall 图展示“从基准值到该客户预测值，每个特征推了多少”。"
)
body(
    "（6）数据泄漏与 Pipeline。若先对全量数据做填充、分箱或过采样再划分，验证集信息会进入训练过程，导致分数虚高。"
    "本文把所有预处理封装进 Pipeline，只在训练折上 fit，验证与测试只 transform；ID、时间戳、贷后字段一律不进入特征。"
)

# ---------------- 四、数据集与总体设计 ----------------
h1("四、数据集与项目总体设计")

h2("4.1　数据集介绍")
body(
    "数据来自天池“贷款违约预测”数据集（ID 29157），为脱敏后的个人信贷申请记录。训练集共 11017 行、201 列，"
    "其中 user_id 为样本唯一标识，y 为标签（0 未逾期、1 逾期），x_001–x_199 为脱敏特征。正样本 2144 条，"
    "占 19.46%；无完全重复行；161 个字段存在缺失，74 个字段缺失超过一半，51 个超过 80%；x_012 为常量字段，"
    "另有 10 个近常量字段。"
    "按业务含义，199 个特征可分为身份与财产 19 个、持卡信息 21 个、交易信息 90 个、放款信息 16 个、"
    "还款信息 41 个、申请贷款信息 12 个。"
)
table(
    ["项目", "数值", "说明"],
    [
        ["样本量", "11017", "训练集行数"],
        ["字段数", "201", "1 个 ID + 1 个标签 + 199 个特征"],
        ["逾期样本", "2144（19.46%）", "标签 y=1"],
        ["未逾期样本", "8873（80.54%）", "标签 y=0"],
        ["缺失字段", "161 个", "74 个缺失 ≥50%，51 个 ≥80%"],
        ["常量 / 近常量", "1 / 10", "x_012 全样本仅一个取值；其余占比 ≥99%"],
        ["划分", "7711 / 1653 / 1653", "训练 / 验证 / 测试，分层抽样"],
    ],
    widths=[2.8, 4.8, 7.8],
    cap="表 2　数据集概况",
)
body(
    "初步探索发现三类强信号。第一，放款与申贷频率类字段区分度最高：90 天内放款总笔数（x_139）与 90 天内放款机构数（x_137）"
    "与标签的 Spearman 相关系数分别为 0.282 与 0.280，30 天内申请贷款机构数（x_188）从 0 家增加到 3 家以上时，"
    "逾期率由 11.8% 升至 35% 以上。第二，还款失败类字段呈单调关系：30 天内余额不足失败还款机构数（x_152）为 0、1、2、3 家时，"
    "逾期率分别为 16.7%、28.4%、38.8%、53.6%。第三，缺失本身携带信息：以近 90 天放款总金额（x_138）为例，"
    "缺失组逾期率 9.6%，不缺失组 31.6%，相差 22 个百分点，说明“没有记录”往往意味着“没有发生”。这些结论直接决定了"
    "后文“不能简单删除缺失字段”的处理方式。"
)
figure("01_target_balance.png", 9.0, "图 1　标签分布：逾期样本占 19.46%")
figure("02_corr_top.png", 11.0, "图 2　与标签相关性最高的 15 个字段（Spearman）")
figure("03_numeric_bins.png", 15.0, "图 3　放款、申贷与金融消费类字段的分箱逾期率")
figure("04_category_rates.png", 15.0, "图 4　类别字段的逾期率对比")

h2("4.2　数据预处理过程")
body(
    "预处理遵循“先划分、再拟合”的原则，具体步骤如下。"
)
for txt in [
    "（1）分层划分。按 70%/15%/15% 划分训练、验证、测试集，使用 stratify=y 保持各集合正样本率一致，固定随机种子 42，测试集在最终评估前不打开。",
    "（2）缺失处理。缺失率高于 80% 的 51 个字段直接删除；其余数值字段用训练折中位数填充，是否追加缺失指示作为特征策略实验项对比，"
    "最终树模型默认不追加（树模型可直接学习缺失的划分方向）。",
    "（3）近常量与常量字段。占比 ≥99% 的近常量字段共 11 个（含常量 x_012），在特征版本 S4 中删除。",
    "（4）异常值。对明显违背业务常识的取值（如年龄为负）按规则修正，其余数值按训练折 1%/99% 分位盖帽，避免极端值主导分裂。",
    "（5）编码与缩放。数值字段不做统一标准化（树模型不需要），逻辑回归分支使用 StandardScaler；类别字段按基数选择 One-Hot 或 WOE。",
    "（6）不平衡处理。对比无权重、class_weight、scale_pos_weight 与 SMOTE 四种策略，SMOTE 只在训练折内执行，验证与测试保持真实分布。",
    "（7）领域特征工程。在 137 列原始特征上按业务含义逐行派生 4 组共 73 列领域特征（详见 5.1 节），"
    "派生规则全部来自当期或历史字段的确定性算术组合，不读取标签、不跨样本统计，因此不存在目标泄漏；"
    "最终入模特征为 137 原始 + 73 领域 = 210 列。",
]:
    body(txt)
body(
    "经过缺失与近常量筛查，199 个原始特征筛选为 137 个；加上 73 个领域特征后共 210 列入模，训练集 7711 行、正样本率 19.48%。"
    "特征策略的对比结果见第六章表 4。"
)

h2("4.3　总体架构设计")
body(
    "项目按“数据—特征—模型—应用”四层组织，如图 5 所示。数据层负责原始数据读取、概况统计与分层划分；"
    "特征层完成清洗、筛查与折内编码；模型层覆盖基线、集成、调参与重复交叉验证复核；应用层输出阈值、风险等级、"
    "SHAP 解释与四类交付形态（命令行、Streamlit、动态 Web 指挥舱、离线静态展示页）。每层都有独立脚本与落盘产物，层与层之间只通过数据文件与配置交互，便于单步调试与复现。"
)
figure("20_architecture.png", 13.5, "图 5　项目总体架构")

h2("4.4　核心功能设计")
body(
    "系统由 13 个核心模块组成，职责与对应文件见表 3；路径与常量集中在 src/config.py，"
    "换数据集时只需修改标签列与主键列。"
)
table(
    ["模块", "主要文件", "职责"],
    [
        ["数据概况", "src/data.py", "读取原始数据，输出样本量、缺失、正样本率与字段类型"],
        ["数据字典", "data_dictionary.md", "201 个字段的含义、类型、缺失率与建模约定"],
        ["特征工程", "src/features.py", "划分、清洗、WOE/IV、Pipeline 构建"],
        ["领域特征", "src/feature_engineering.py", "4 组 73 列业务衍生特征（交易结构、放款趋势、还款质量、申请行为）"],
        ["基线训练", "src/train.py", "Dummy、逻辑回归、决策树与统一评估"],
        ["集成对比", "src/train_gbm.py", "随机森林、XGBoost、LightGBM 与随机搜索调参"],
        ["模型复核", "src/compare_models.py", "重复 5×3 折 CV、配对 t 检验、软投票准入"],
        ["最终评估", "src/evaluate_final.py", "阈值扫描、风险分级、SHAP、误差分析与测试集评估"],
        ["批量预测", "src/predict.py", "加载模型、特征对齐、概率与风险等级输出"],
        ["交互演示", "app/streamlit_app.py", "单条表单、批量上传与结果下载"],
        ["动态指挥舱", "webapp.py / webapp.html", "本地 HTTP 服务 + 深色监控大屏：实时预测、Top8 SHAP、真实样本测试台、阈值实验室、CSV 批量"],
        ["静态展示", "index.html", "一页式展示：交互阈值滑块、连线 ROC/PR 曲线与浏览器内真实模型试算"],
        ["模型导出", "tools/export_web_model.py / tools/web_model.js", "把最终树模型导出为 JSON 与浏览器端推理实现"],
    ],
    widths=[2.6, 5.6, 7.2],
    cap="表 3　模块职责划分",
    first_align_left=True,
    font_size=9,
)

# ---------------- 五、实现 ----------------
h1("五、系统详细实现与核心代码")

h2("5.1　各功能模块实现")
body(
    "数据模块（src/data.py）提供 load_raw 与 describe 两个函数，后者输出样本量、重复行、缺失率 Top10、正样本率、"
    "数值/非数值字段数、缺失字段数与常量字段列表，并把关键指标以字典返回，便于写入报告。"
)
body(
    "特征模块（src/features.py）实现 split_xy、split_data、infer_columns、high_missing_columns、near_constant_columns、"
    "basic_clean、build_preprocessor、WoEEncoder 与 woe_table。build_preprocessor 针对数值列构建“中位数填充 + 可选缺失指示 + 可选缩放”"
    "的 ColumnTransformer，针对类别列构建“众数填充 + One-Hot”，并整体封装为 Pipeline，保证 fit 只发生在训练折。"
)
body(
    "领域特征模块（src/feature_engineering.py）在 137 列原始特征上派生 73 列业务特征，分为四组："
    "① 交易结构：14 个行为标记求和、保险/投资类计数、银行卡张数与股份制银行卡片集中度、交易额结构占比等；"
    "② 放款趋势：180 天/90 天/30 天放款金额、笔数、机构数的均值、极值与走势组合；"
    "③ 还款质量：还款失败率、余额不足失败率及 30→90→180 天的趋势差；"
    "④ 申请行为：近 6 个月申请次数、放款笔数与申请笔数的比值等“资金饥渴”指标，外加原始字段缺失个数。"
    "所有派生均为逐行算术（求和、比值、汇总统计、一阶差分），不读取标签，也不用全量统计量，"
    "由 transform_feature_set 统一完成列顺序对齐；浏览器端推理（tools/web_model.js）使用同一份公式规格，保证前后端一致。"
)
body(
    "训练模块（src/train.py、src/train_gbm.py）统一以 5 折 StratifiedKFold 计算交叉验证 AUC，再在验证集上评估 KS、PR-AUC 与 F1。"
    "集成模块把 LightGBM、XGBoost、随机森林放进同一评估口径，支持随机搜索与早停；调参结果与最佳迭代轮数写入实验记录表。"
)
body(
    "复核模块（src/compare_models.py）用 RepeatedStratifiedKFold(5×3) 对候选模型重复评估，计算与基线 LightGBM 的配对 t 检验 p 值，"
    "并对最佳单模型与融合候选做同一组折的配对比较，按“至少提升 0.002 且 p<0.05”的准入规则决定是否采用软投票。"
    "该规则避免了“为了融合而融合”的过拟合。"
)
body(
    "评估模块（src/evaluate_final.py）完成阈值扫描、三档业务口径、A/B/C/D 分级、SHAP 全局与个体解释、FP/FN 错例分析，"
    "并只在最后对测试集做一次评估。预测模块（src/predict.py）会读取模型保存的特征名并对输入列做重排与补缺，"
    "缺失字段给出提示而不是静默出错。"
)
body(
    "演示层包括深色动态 Web 指挥舱（webapp.py / webapp.html，标准库 HTTP 服务 + 浏览器前端）、"
    "离线静态展示页与两个 Streamlit 应用。动态指挥舱把客户画像、实时预测、Top8 SHAP 归因、请求日志、模型资产、"
    "真实样本测试台、阈值实验室（在测试集 1,653 条上实时重算通过率/召回/成本 5×FN+1×FP）与 CSV 批量打分放在同一屏；"
    "Streamlit 应用分别提供 12 个真实字段的单条表单/批量 CSV 上传与结果下载，"
    "以及 11 个关键字段 + SHAP 的单笔试算；静态展示页把关键结论、交互阈值滑块、测试集连线 ROC/PR 曲线、"
    "SHAP 个体解释与全部图表放在一个 HTML 中，并内置由 tools/export_web_model.py 导出的最终 XGBoost 树结构，"
    "在浏览器本地完成真实推理与 11 个关键字段的滑块试算，还提供 4 个真实客户画像预设、自动演示，"
    "以及 30 条真实样本的模型测试台（正负各 15 条，现场打分并对照真实标签，可一键批量统计混淆矩阵）；"
    "可直接双击打开，也可部署到 GitHub Pages。"
)

h2("5.2　核心代码展示")
body("（1）特征筛选与预处理 Pipeline。先按缺失率与常量性筛选列，再按列类型构建预处理器，避免在划分前拟合。")
code_block([
    "def select_feature_columns(X, missing_threshold=0.8):",
    "    drop = high_missing_columns(X, missing_threshold)",
    "    drop += [c for c in near_constant_columns(X) if c not in drop]",
    "    return [c for c in X.columns if c not in drop]",
    "",
    "def build_preprocessor(X, add_indicator=False, scale=False):",
    "    num = X.select_dtypes(include='number').columns.tolist()",
    "    cat = [c for c in X.columns if c not in num]",
    "    num_steps = [('imputer', SimpleImputer(strategy='median',",
    "                                          add_indicator=add_indicator))]",
    "    if scale:",
    "        num_steps.append(('scaler', StandardScaler()))",
    "    return ColumnTransformer([",
    "        ('num', Pipeline(num_steps), num),",
    "        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),",
    "                          ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat),",
    "    ])",
])
body("（2）重复交叉验证、软投票与配对检验。用同一组重复折评估候选模型，投票模型只在平均 AUC 提升且检验显著时采纳。")
code_block([
    "cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=C.SEED)",
    "scores = {name: cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc',",
    "                                n_jobs=1).tolist() for name, pipe in pipes.items()}",
    "vote = VotingClassifier([('lgbm', lgbm), ('xgb', xgb)], voting='soft')",
    "p_value = stats.ttest_rel(scores['vote_lgbm_xgb'], scores[best_single]).pvalue",
    "accept = (mean(vote) - mean(best_single) >= 0.002) and (p_value < 0.05)",
])
body("（3）领域特征与导出校验。领域特征由无标签的逐行公式构成，示例：")
code_block([
    "FE_RATIOS = [('fe_tx_amt_per_cnt', 'x_045', 'x_041'),",
    "             ('fe_night_share', 'x_067', 'x_045'), ...]",
    "FE_SUMS = [('fe_flag_sum', ['x_006', 'x_007', ..., 'x_019']), ...]",
    "# 导出后与 Python 模型逐样本对拍：max |js - python| < 1e-6",
    "verify_max_diff = 3.66e-7  # tools/_verify_web_model.mjs",
])
body("（4）业务阈值扫描。按漏判成本 5、误拒成本 1 计算期望成本，同时给出保守（通过样本坏账 ≤5%）、均衡（成本最低）"
     "与激进（坏账 ≤12%）三档口径。")
code_block([
    "cost = C.COST_FN * fn + C.COST_FP * fp",
    "balanced = df.loc[cost.idxmin()]",
    "conservative = df[df['通过样本逾期率'] <= 0.05].iloc[-1]",
    "aggressive = df[df['通过样本逾期率'] <= 0.12].iloc[-1]",
])

h2("5.3　关键问题与解决")
for txt in [
    "（1）中文路径导致并行训练崩溃。joblib 的 loky 后端在包含中文的工作目录下启动子进程时抛出 UnicodeEncodeError。"
    "解决办法是把交叉验证的 n_jobs 设为 1，并在 README 中记录原因，避免为了速度牺牲可复现性。",
    "（2）LightGBM 新版本 API 变化。4.7 版本中 sklearn 接口的 eval_set 参数被弃用并触发警告，改为 eval_X/eval_y 后消除。",
    "（3）pandas 3.1 的分箱对象变化。cut 返回的 Interval 不再提供 min/max 属性，改用 left/right 访问边界。",
    "（4）类别权重会让概率整体偏高。class_weight=balanced 把正样本权重放大，输出的“概率”不再等于真实违约率，"
    "因此风险分级采用验证集分位数而非绝对概率，并在报告中明确说明概率未校准。",
    "（5）WOE 与 SMOTE 的泄漏风险。分箱边界、WOE 映射与合成样本都只在训练折内拟合，验证与测试只做 transform。",
    "（6）测试集只评估一次。模型选择、阈值与分级全部在验证集完成，测试集仅用于最终验收，避免反复调参导致的乐观偏差。",
    "（7）XGBoost 树结构导出与浏览器端一致性。XGBoost 内部以 float32 比较阈值，而 Python/JS 默认 float64，"
    "导致概率分数（如 7/9）与阈值 0.777777791 的判定方向相反；导出推理改用 float32 比较后，最大偏差从 9.0e-2 降到 5.96e-6，"
    "Node 对拍 8 个样本最大误差 3.66e-7。",
    "（8）XGBoost 接口版本差异。XGBoost 3.4 的 Booster.predict 不接受 sklearn 风格的 raw_score 参数且要求 DMatrix，"
    "改为 DMatrix(..., feature_names=...) + output_margin=True，保证导出时 raw score 与叶子求和可逐样本核对。",
]:
    body(txt)

# ---------------- 六、实验 ----------------
h1("六、实验结果与分析")

h2("6.1　评价指标与实验口径")
body(
    "实验分三层口径：第一层是 5 折分层交叉验证的 AUC 均值与标准差，用于模型初筛；第二层是验证集上的 AUC、KS、PR-AUC、"
    "F1 与业务成本，用于调参与阈值选择；第三层是测试集的一次性评估，只报告最终模型。指标定义见 3.2 节。"
    "所有实验固定随机种子，实验记录逐行写入 reports/tables/experiments.csv。"
)

h2("6.2　结果展示")
body(
    "（1）特征策略对比。在 5 折交叉验证（LightGBM 固定参数）下，全特征加中位数填充（S1）AUC 为 0.7797，"
    "再加缺失指示（S2）为 0.7767，反而下降 0.0030，落在噪声范围内；删除 80% 以上缺失字段并保留指示（S3）为 0.7795，"
    "与 S1 基本持平；在此基础上再删 11 个近常量字段（S4，137 个原始特征）达到 0.7830，为四组最佳。"
    "S4 相对 S1 提升 +0.0033，小于约 0.014 的标准差，说明删列是安全的但不是主要提分项；"
    "缺失指示对树模型没有额外收益——树模型本身就能利用缺失的划分方向，最终入模的 137 原始 + 73 领域共 210 列不追加缺失指示。"
)
table(
    ["策略", "缺失处理", "特征数", "5 折 CV AUC", "结论"],
    [
        ["S1", "全特征 + 中位数填充", "199", "0.7797 ± 0.0136", "基线"],
        ["S2", "全特征 + 缺失指示", "199", "0.7767 ± 0.0139", "比 S1 低 0.0030（噪声内）"],
        ["S3", "删 ≥80% 缺失 + 指示", "148", "0.7795 ± 0.0150", "与 S1 持平（−0.0002）"],
        ["S4", "S3 再删近常量（保留指示）", "137", "0.7830 ± 0.0145", "最佳特征版本"],
    ],
    widths=[1.6, 4.6, 1.8, 4.0, 3.2],
    cap="表 4　特征策略对比（5 折 CV，LightGBM）",
)
body(
    "（2）基线模型。Dummy（按先验概率）的 AUC 为 0.5000；逻辑回归交叉验证 AUC 0.7657、验证集 0.7481、KS 0.3993；"
    "限制深度的决策树交叉验证 0.7437、验证集 0.7280、KS 0.3878。逻辑回归全面优于浅层决策树，说明该数据中多数特征"
    "与违约风险呈近似单调关系，单棵树的硬切分反而损失了信息。"
)
body(
    "表 5 中随机森林、XGBoost 与 LightGBM 各行是 D5 阶段的单次 5 折结果（137 个原始特征、无领域特征），"
    "当时随机森林在验证集上略高，但单次验证集只有 1653 条、波动可达 0.02，因此 D6 改用重复 5×3 折与配对检验复核，"
    "并在加入领域特征后重新比较，结果见 (3)。"
)
table(
    ["模型", "5 折 CV AUC", "验证 AUC", "KS", "PR-AUC", "F1@0.5"],
    [
        ["Dummy", "0.5000", "0.5000", "0.035", "0.195", "0.326"],
        ["逻辑回归", "0.7657 ± 0.0170", "0.7481", "0.399", "0.382", "0.465"],
        ["决策树（深度 4）", "0.7437 ± 0.0134", "0.7280", "0.388", "0.349", "0.460"],
        ["随机森林", "0.7855 ± 0.0155", "0.7667", "0.443", "0.409", "—"],
        ["XGBoost", "0.7774 ± 0.0112", "0.7596", "0.401", "0.405", "—"],
        ["LightGBM（默认）", "0.7639 ± 0.0130", "0.7542", "0.392", "0.409", "—"],
        ["LightGBM（调参）", "0.7854 ± 0.0101", "0.7653", "0.418", "0.406", "—"],
    ],
    widths=[3.4, 3.6, 2.4, 1.8, 2.2, 2.0],
    cap="表 5　基线模型与集成模型对比（D5 口径：137 个原始特征）",
)
body(
    "（3）模型复核。由于验证集只有 1653 条，单次评估的波动较大，本文用重复 5×3 折交叉验证进一步复核。"
    "本文在同一组重复 5×3 折（15 折）上比较六个候选：旧版 137 特征 LightGBM 平均 AUC 0.7902；"
    "加入 73 个领域特征后，LightGBM 原参数为 0.7938、调参后为 0.7932；XGBoost 调参后为 0.7943，是表现最好的单模型；"
    "5 种子平均 LightGBM 为 0.7941；LGBM+XGBoost 软投票为 0.7948，相对最佳单模型仅提升 0.0005（p=0.236），"
    "未达到“Δ≥0.002 且 p<0.05”的准入条件，因此最终保留最佳单模型 XGBoost。"
    "相对旧版基线，XGBoost 的提升为 +0.0041，配对 t 检验 p=3.5×10⁻⁵，说明领域特征与调参带来的增益是稳定的。"
)
table(
    ["方案", "重复 5×3 折 AUC", "与最佳单模型的差", "p 值", "是否采纳"],
    [
        ["软投票 LGBM+XGB", "0.7948 ± 0.0156", "+0.0005", "0.236", "否（不显著）"],
        ["XGBoost（调参+领域特征）", "0.7943 ± 0.0155", "基准", "—", "是（最佳单模型）"],
        ["多随机种子 LightGBM", "0.7941 ± 0.0154", "−0.0003", "0.636", "否"],
        ["LightGBM（原参数+领域特征）", "0.7938 ± 0.0156", "−0.0005", "0.277", "否"],
        ["LightGBM（调参+领域特征）", "0.7932 ± 0.0158", "−0.0012", "0.149", "否"],
        ["旧版基线 LightGBM（137 特征）", "0.7902 ± 0.0162", "−0.0041", "3.5×10⁻⁵", "否（旧版）"],
    ],
    widths=[4.2, 3.6, 2.8, 2.0, 2.6],
    cap="表 6　重复 5×3 折交叉验证与配对 t 检验（含领域特征后）",
)
figure("08_feature_strategies.png", 14.0, "图 6　四种特征策略的 5 折 CV AUC")
figure("11_baseline_roc_pr.png", 15.0, "图 7　基线模型在验证集上的 ROC 与 PR 曲线")
figure("12_gbm_roc_pr.png", 15.0, "图 8　集成模型在验证集上的 ROC 与 PR 曲线")
figure("13_repeated_cv.png", 13.0, "图 9　重复 5×3 折交叉验证的 AUC 对比")

body(
    "（4）业务阈值。在验证集上以 5∶1 的成本扫描阈值，得到三档口径：保守阈值 0.07，通过率 35.3%，通过样本坏账率 4.45%，"
    "召回率 91.9%，期望成本 903；均衡阈值 0.13，通过率 51.0%，坏账率 5.93%，召回率 84.5%，期望成本 788（最低）；"
    "激进阈值 0.29，通过率 73.4%，坏账率 11.70%，召回率 55.9%，期望成本 969。三档覆盖了“宁可错拒”与“尽量放款”"
    "两种业务偏好，报告建议默认采用均衡档。"
)
table(
    ["业务口径", "阈值", "通过率", "通过样本坏账率", "召回率", "期望成本"],
    [
        ["保守（坏账 ≤5%）", "0.07", "35.3%", "4.45%", "91.9%", "903"],
        ["均衡（成本最低）", "0.13", "51.0%", "5.93%", "84.5%", "788"],
        ["激进（坏账 ≤12%）", "0.29", "73.4%", "11.70%", "55.9%", "969"],
    ],
    widths=[4.0, 1.6, 2.2, 3.4, 2.2, 2.2],
    cap="表 7　三档业务阈值（验证集）",
)
figure("14_threshold_cost.png", 15.0, "图 10　阈值扫描：召回、精确、通过率与业务成本")

body(
    "（5）风险分级。按验证集概率分位数划分：A 档（前 5%，p≥0.519）实际逾期率 47.0%，B 档（5%–20%，p≥0.344）为 41.9%，"
    "C 档（20%–50%，p≥0.124）为 26.4%，D 档（后 50%）为 5.8%，全样本为 19.5%。四档违约率严格单调，说明分级可用；"
    "A 档人数少但坏账集中，适合人工复核与额度压降。"
)
table(
    ["等级", "概率区间", "人数占比", "实际逾期率", "业务含义"],
    [
        ["A", "p ≥ 0.519", "5%", "47.0%", "高风险，人工复核 / 拒贷"],
        ["B", "0.344 ≤ p < 0.519", "15%", "41.9%", "较高风险，降额或增加担保"],
        ["C", "0.124 ≤ p < 0.344", "30%", "26.4%", "中等风险，正常审批但关注"],
        ["D", "p < 0.124", "50%", "5.8%", "低风险，可快速通道"],
    ],
    widths=[1.6, 4.4, 2.6, 2.6, 4.0],
    cap="表 8　A/B/C/D 风险分级（验证集）",
    first_align_left=False,
)
figure("15_risk_grades.png", 12.0, "图 11　风险分级的实际逾期率校验")

body(
    "（6）可解释性。全局 SHAP 排序前五为：平均交易金额 fe_tx_amt_per_cnt、180 天平均放款金额 fe_loan_amt_per_cnt_180、"
    "近 6 个月金融类交易月份数 x_122、金融类消费金额均值/标准差 x_127 与 180 天内单笔放款金额最小值 x_146。"
    "领域特征占据了前两位，说明“交易结构的汇总统计”比单个原始字段更贴近违约风险，也与 EDA 中“资金饥渴”类特征最强的结论一致。"
    "个体层面，A 档客户在放款笔数、金融消费金额等特征上同时推高违约分数；"
    "D 档客户则相反。需要注意的是，SHAP 值作用于 log-odds 空间，概率需经 sigmoid 转换后才能与业务阈值比较。"
)
figure("16_shap_global.png", 14.0, "图 12　全局特征重要性（验证集平均 |SHAP|）")
figure("17_shap_waterfall_high.png", 13.0, "图 13　A 档客户的个体 SHAP 解释")

body(
    "（7）测试集最终评估。在均衡阈值 0.13 下，测试集 AUC 0.8055、KS 0.4887、PR-AUC 0.4611、F1 0.4956、"
    "召回率 87.0%、精确率 34.7%，通过率 51.1%，通过样本坏账率 4.97%（全样本 19.48%）。测试集略高于验证集，"
    "一方面说明模型没有在验证集上过拟合，另一方面也提示千级样本的单次评估存在 0.02–0.03 的波动，"
    "因此报告中同时给出交叉验证区间，而不把测试集分数当作精确值。"
)
figure("19_test_roc_pr.png", 15.0, "图 14　测试集 ROC 与 PR 曲线（一次性评估）")
figure("20_feature_importance.png", 14.0, "图 15　最终 XGBoost 模型 Top15 重要特征（含领域衍生特征）")

h2("6.3　对比分析")
body(
    "从模型维度看，逻辑回归（CV 0.7657）已经显著优于浅层决策树，说明该数据的主要信号是单调的；集成模型进一步把 CV 提升到"
    "0.785–0.790。加入 73 个领域特征后，D6 复核显示最佳单模型为 XGBoost（0.7943），明显高于旧版基线 LightGBM 0.7902"
    "（配对 t 检验 p=3.5×10⁻⁵）；LGBM+XGBoost 软投票虽略高（0.7948），但未过准入（Δ=0.0005，p=0.236）。"
    "各模型族之间的差距只有 0.001–0.004，说明主要增益来自领域特征而不是模型选型；XGBoost 原生支持缺失、训练与推理快、"
    "对异常值稳健，因此最终选择 XGBoost。"
)
body(
    "从数据维度看，最强的信号集中在“资金饥渴”与“还款失败”两类特征：放款机构数、放款笔数、申请机构数、余额不足失败次数。"
    "它们与违约的单调关系符合业务直觉——短期内在多家机构频繁借款，往往意味着现金流紧张。相对地，性别、是否有房等"
    "静态属性的区分度有限，有房客户逾期率反而更高（26.6% 对 18.2%），提示“有房”可能对应更高的杠杆而不是更强的还款能力，"
    "这类反直觉结论在报告中应谨慎解读，不能直接作为拒贷规则。"
)
body(
    "从业务维度看，阈值的影响远大于模型差异：同一模型从 0.07 调到 0.29，通过率从 35% 升到 73%，通过样本坏账率从 4.8% 升到 11.7%，"
    "召回率从 91.9% 降到 55.9%。这意味着风控策略的制定必须与机构的获客成本、资金成本与风险偏好一起讨论，"
    "模型只提供排序，阈值才决定业务结果。"
)
body(
    "从解释维度看，SHAP 的全局排序与 EDA 的相关性、IV 排序高度一致（x_122、x_125、x_127、x_146 均在前列），"
    "且平均交易金额、180 天平均放款金额两个领域特征位居前两位，说明模型学到的不是偶然的噪声，"
    "领域汇总统计确实捕捉到了原始字段间的关系；个体解释也符合直觉，A 档客户在多个“资金饥渴”特征上同时取高值。"
    "但脱敏字段的业务含义仍有限，报告中只能给出“金融类交易”“放款金额”这类描述，无法进一步落到具体产品，"
    "这是数据脱敏带来的固有局限。"
)

# ---------------- 七、测试 ----------------
h1("七、系统测试与功能验证")

h2("7.1　测试方法")
body(
    "测试按五个层级组织（方法与通过标准详见配套的《模型测试指南》）：单元测试覆盖风险分级、特征对齐、阈值判定与缺字段补齐；"
    "全量评估核对测试集 AUC/KS/PR-AUC 与混淆矩阵；重复 5×3 折交叉验证复核候选模型排名与配对检验；阈值与分级表核对业务口径；"
    "交互与批量层验证命令行预测、Streamlit 页面、动态 Web 指挥舱接口（/api/meta、/api/predict、/api/threshold、/api/test/run、/api/upload）"
    "以及浏览器内模型与 Python 的逐条对拍。所有单元测试命令为 python -m unittest discover -s tests -v，"
    "一键自检为 python start.py check。"
)

h2("7.2　测试用例与结果")
table(
    ["编号", "测试场景", "输入 / 操作", "预期结果", "实际"],
    [
        ["T01", "分级边界", "概率取 A/B/C 阈值及 ±1e-6", "边界归入更高档，0→D、1→A", "通过"],
        ["T02", "分级单调", "概率从 C 下方向上增大", "依次 D→C→B→A，不逆转", "通过"],
        ["T03", "空值概率", "risk_grade(NaN)", "返回 D 档", "通过"],
        ["T04", "列顺序对齐", "打乱列序 c,a,b；两行输入", "按模型特征名对齐，概率 0.9/0.2", "通过"],
        ["T05", "缺失特征", "只给 a 列", "missing_features=['b','c']，模型收到 3 列", "通过"],
        ["T06", "多余列", "加入 noise、user_id、y", "多列保留在输出、不进模型", "通过"],
        ["T07", "阈值覆盖", "阈值 0.95", "全部判定为通过", "通过"],
        ["T08", "默认阈值", "阈值取 config 0.13 两侧", "0.08 通过 / 0.18 拒贷", "通过"],
        ["T09", "无特征名回退", "无 feature_name_ 的假模型", "回退原列顺序，概率 0.3", "通过"],
        ["T10", "输入不可变", "调用前后对比输入表", "输入 DataFrame 未被修改", "通过"],
        ["T11", "端到端补充", "11017 条批量 + 网页测试台 30 条", "行数一致；TP13/FN2/FP4/TN11（80.0%），JS 误差 3.7×10⁻⁷", "通过"],
        ["T12", "动态 Web 指挥舱", "启动 webapp.py，调用 /api/meta、/api/predict、/api/threshold、/api/test/run 与 /api/upload", "返回 11 字段与 4 预设，预测/阈值/测试台/批量结果与 Python 一致", "通过"],
    ],
    widths=[1.2, 3.2, 5.2, 4.2, 1.4],
    cap="表 9　系统测试用例与结果",
    font_size=9.5,
    first_align_left=False,
)
body(
    "在真实数据上的端到端预测中，模型加载 210 个特征，输入 201 列，自动丢弃标签与主键、补齐缺失字段并派生领域特征；"
    "按默认阈值 0.13 共拒贷 5421 条（49.21%），风险分级为 A 781 条、B 1450 条、C 3307 条、D 5479 条，"
    "占比分别为 7.1%、13.2%、30.0%、49.7%，与验证集上的分位数设计基本一致（A/B 略多来自全量数据含训练集）。"
)
body(
    "浏览器内模型还对拍了 Python 推理：tools/export_web_model.py 导出 700 棵树、27,480 个节点的最终 XGBoost，"
    "在 Node 中用 8 条基准输入与 30 条测试台样本（正负各 15 条）对比预测概率，最大误差分别为 3.66×10⁻⁷ 与 3.68×10⁻⁷；"
    "测试台 30 条样本在阈值 0.13 下得到准确率 80.0%（TP 13、FN 2、FP 4、TN 11），与 Python 离线结果一致。"
)

h2("7.3　本章小结")
body(
    "11 项自动化单测全部通过，覆盖分级、对齐、阈值、缺字段与输入不可变等关键路径；五个层级的验证结果均与离线口径一致。"
    "Streamlit 页面在无头模式下无异常，动态 Web 指挥舱接口与页面在无头浏览器中冒烟通过，命令行预测可稳定处理万级数据。测试与集成中发现并修复了 joblib 中文路径、"
    "LightGBM eval_set 弃用、pandas 分箱接口变化、XGBoost 树导出的 float32 比较不一致以及 Streamlit 滑杆数值类型不一致等问题，"
    "相关问题已记录在 README 的“已知问题”一节。"
)

# ---------------- 八、总结 ----------------
h1("八、总结与展望")

h2("8.1　项目总结")
body(
    "本文完成了一个可复现、可解释、可演示的银行信贷逾期预测项目。数据侧建立了覆盖 201 个字段的数据字典，"
    "识别出高缺失、近常量与强信号特征；特征侧在严格防泄漏的前提下把 199 个原始特征筛选为 137 个，"
    "并派生 73 个领域特征，最终 210 列入模；"
    "模型侧用基线、集成与重复交叉验证确认 XGBoost（调参+领域特征）的最佳表现"
    "（重复 5×3 折 AUC 0.7943，相对旧版基线 p=3.5×10⁻⁵，软投票未过准入）；"
    "业务侧给出三档阈值与四级风险，并通过 SHAP 把模型结论翻译成可读的特征贡献；"
    "工程侧提供命令行、Streamlit、深色动态 Web 指挥舱与可离线运行、内置真实模型的静态展示页（含 4 个画像预设、自动演示与 30 条真实样本测试台），"
    "11 项测试全部通过，并配套五层《模型测试指南》。"
)
body(
    "项目仍有不足：其一，类别权重使输出概率偏高，虽然分级采用分位数规避了该问题，但若要做精确的期望损失计算，"
    "仍需概率校准；其二，测试集只有 1653 条，单次评估存在 0.02–0.03 的波动，结论应以交叉验证区间为主；"
    "其三，数据为脱敏后的单期截面，缺少时间外验证，无法评估模型在客群漂移下的表现；其四，特征含义有限，"
    "SHAP 解释只能停留在“金融类交易”“放款金额”层面；其五，领域特征依赖人工业务假设，虽带来约 +0.004 的 CV 增益，"
    "但仍可进一步引入自动特征交叉与目标编码。"
)

h2("8.2　未来展望")
body(
    "后续可以从四个方向改进：一是引入 Platt 缩放或等渗回归做概率校准，使输出概率可直接用于期望损失与定价；"
    "二是按申请时间做时间外验证与滚动回测，评估模型在客群漂移下的稳定性；三是引入拒绝推断，处理“只看到已放款客户”的选择偏差；"
    "四是把模型封装为 API 并加入监控指标（PSI、KS 衰减），形成从训练到上线的闭环。"
)

# ---------------- 九、参考文献 ----------------
h1("九、参考文献")
refs = [
    "[1] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.",
    "[2] 李航. 统计学习方法[M]. 2 版. 北京: 清华大学出版社, 2019.",
    "[3] SIDDIQI N. Credit risk scorecards: developing and implementing intelligent credit scoring[M]. Hoboken: John Wiley & Sons, 2006.",
    "[4] BREIMAN L. Random forests[J]. Machine Learning, 2001, 45(1): 5-32.",
    "[5] FRIEDMAN J H. Greedy function approximation: a gradient boosting machine[J]. Annals of Statistics, 2001, 29(5): 1189-1232.",
    "[6] CHEN T, GUESTRIN C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 785-794.",
    "[7] KE G, MENG Q, FINLEY T, et al. LightGBM: a highly efficient gradient boosting decision tree[C]//Advances in Neural Information Processing Systems 30. 2017: 3146-3154.",
    "[8] LUNDBERG S M, LEE S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems 30. 2017: 4765-4774.",
    "[9] CHAWLA N V, BOWYER K W, HALL L O, et al. SMOTE: synthetic minority over-sampling technique[J]. Journal of Artificial Intelligence Research, 2002, 16: 321-357.",
    "[10] LESSMANN S, BAESENS B, SEOW H V, et al. Benchmarking state-of-the-art classification algorithms for credit scoring: an update of research[J]. European Journal of Operational Research, 2015, 247(1): 124-136.",
    "[11] PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
    "[12] 阿里云天池. 贷款违约预测数据集[EB/OL]. (2020)[2026-12-13]. https://tianchi.aliyun.com/dataset/29157.",
]
for r in refs:
    p = body(r, indent=False, size=10.5, line=1.35, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.74)

# ---------------- 十、附录 ----------------
h1("十、附录")
h2("附录 A　仓库结构")
TREE = [
    ("loan-default/", ""),
    ("├─ data/", "原始数据与说明（数据不进 Git）"),
    ("├─ notebooks/", "EDA 与特征工程 notebook（已执行）"),
    ("├─ src/", "数据、特征、训练、复核、评估、预测脚本"),
    ("├─ app/", "streamlit_app.py 交互演示"),
    ("├─ tools/", "导出、报告/展示页/手册生成与网页模型对拍脚本"),
    ("├─ tests/", "11 项单元与集成测试"),
    ("├─ reports/figures/", "报告图表（21 张，可脚本重建）"),
    ("├─ reports/tables/", "指标 JSON、实验记录、阈值与分级表"),
    ("├─ models/", "基线、调参模型、最终 XGBoost 与全量重训模型"),
    ("├─ data_dictionary.md", "201 个字段的数据字典"),
    ("├─ index.html", "一页式静态展示页"),
    ("├─ webapp.py 与 webapp.html", "动态 Web 指挥舱（实时推理 + SHAP + 测试台 + 阈值 + CSV）"),
    ("├─ start.py 与 启动项目.bat", "一键启动器与双击菜单"),
    ("├─ 使用教程.md", "启动器与五种使用方式"),
    ("├─ 模型测试指南.md", "五层测试方法与通过标准"),
    ("└─ README.md", "快速开始、结果与已知问题"),
]
code_block([(p + " " * max(1, 24 - len(p)) + d).rstrip() for p, d in TREE])
h2("附录 B　复现命令")
code_block([
    "py -3.12 -m venv .venv",
    ".venv\\Scripts\\activate",
    "pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple",
    "python -m src.data --input data/raw/train.csv",
    "python -m src.train_gbm",
    "python -m src.compare_models",
    "python tools/export_web_model.py",
    "python -m src.evaluate_final",
    "python tools/build_site.py",
    "python start.py web",
    "python -m src.predict --input data/raw/train.csv --output reports/pred.csv",
    "python -m unittest discover -s tests -v",
    "python start.py check",
])
h2("附录 C　主要产物清单")
body(
    "models/final_model.joblib 与 final_model_full.joblib（最终模型与全量重训模型）；reports/tables/final_metrics.json（测试集与分级指标）；"
    "reports/tables/threshold_analysis.csv（86 个阈值点）；reports/tables/experiments.csv（E01–E11 实验记录）；"
    "reports/tables/web_model.json 与 web_test_cases.json（浏览器端可推理的模型与 30 条测试台样本）；"
    "reports/figures/01–19、20_architecture.png 与 20_feature_importance.png（报告图表）；"
    "index.html（静态展示页）；webapp.py 与 webapp.html（动态 Web 指挥舱）；start.py 与 启动项目.bat（一键启动器）；"
    "银行信贷逾期预测_课程设计报告.docx、银行信贷逾期预测_操作手册.docx 与模型测试指南.md。",
    size=10.5,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    indent=False,
)

DOC.core_properties.title = "基于集成学习的银行信贷用户逾期预测"
DOC.core_properties.author = "人工智能课程设计"
DOC.save(OUT)
print("saved", OUT)
