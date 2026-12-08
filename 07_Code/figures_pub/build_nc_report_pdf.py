#!/usr/bin/env python3
"""Generate a publication-grade multi-page PDF summary report for the
ChromaMethyl Nature Communications Figure Suite (Fig 1-6 + ExtFig 1-2).
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\out")
PDF_PATH = OUT_DIR / "ChromaMethyl_NC_Figures_Report.pdf"

A4_W, A4_H = 8.27, 11.69  # inches

PAL = {
    "teal": "#00897B",
    "teal_dark": "#006056",
    "teal_light": "#D6EFEA",
    "blue": "#3C5488",
    "blue_light": "#DCE4F2",
    "sky": "#4DBBD5",
    "amber": "#DF8F26",
    "amber_light": "#FBEBD2",
    "coral": "#DC493A",
    "coral_light": "#FADCD8",
    "slate": "#52606D",
    "slate_light": "#E4E8EC",
    "ink": "#1A202C",
    "muted": "#52606D",
    "border": "#CBD5E0",
    "bg": "#F8FAFC",
    "white": "#FFFFFF",
}

FIGURES = [
    {
        "id": "Figure 1",
        "stem": "Fig1_Framework_NC",
        "script": "fig_framework_merged.py",
        "title": "Unified ChromaMethyl framework and real chr10 regulatory locus",
        "charts": "Biological workflow schematic + Real genome-browser locus track (ATAC/H3K27ac + CpG β)",
        "data": "paired_dev_v1.npz (chr10 dev ablation) + site_chromatin_state.npz (chr10:114.492-114.500 Mb)",
        "legend_en": (
            "a, Normal 39-track reference-panel completion and matched attribution (1.54 M parameters; M0 DNA-only vs. "
            "M3 DNA + 4 chromatin marks across 39 tracks). b, Pan-cancer tumour methylome completion and 404-donor "
            "out-of-fold (OOF) atlas (1.19 M parameters; 4ch DNA-only vs. 5ch DNA + ATAC). c, Held-out chr10 regulatory "
            "locus (chr10:114.492-114.500 Mb) showing B-cell-specific ATAC/H3K27ac accessibility peaks and CpG-resolution "
            "methylation (Observed beta vs. chromatin-informed and DNA-only chr10 development ablation)."
        ),
        "notes_zh": "核心亮点：将机制示意图与真实 chr10 远端增强子轨道图结合；去除了全幅底色，仅在 B 细胞低甲基化核区加轻淡垂直带，清晰展示染色质通道捕捉 B 细胞特异低甲基化而纯序列模型漏检。",
    },
    {
        "id": "Figure 2",
        "stem": "Fig2_Benchmark_Attribution_NC",
        "script": "fig_benchmark_attribution.py",
        "title": "Normal 39-track benchmark, chromatin ablation, ROC, KDE, and lineage PCA",
        "charts": "Raincloud (Violin + Boxplot + Dots) · ROC + Zoom Inset · KDE · 39-Track PCA · Dot Plot · Dumbbell",
        "data": "paired_dev_v1.npz (chr10 39-track dev ablation) + chr89_pred_39.npz + Merged_v1 Tables 1-2",
        "legend_en": (
            "a, Per-track Spearman raincloud distributions across 39 tracks in the chr10 development chromatin ablation "
            "(DNA-only, +ATAC, +H3K27ac, +4 marks; 39/39 tracks improved, paired Wilcoxon). b, CpG-resolution ROC curves "
            "(beta >= 0.5) with high-sensitivity zoom inset. c, Kernel density estimates (KDE) of Observed vs. predicted "
            "CpG beta values. d, PCA of 39 completed cell-type methylomes coloured by five biological lineages. "
            "e, Held-out chr8/9 macro Spearman against Melody (40.3 M) and short-window baselines. f, Multi-split M3 vs. M0 "
            "generalization and usable-track completion yield (Spearman >= 0.70)."
        ),
        "notes_zh": "核心亮点：覆盖小提琴+箱线雨云图、真实 ROC 曲线、KDE 核密度图与 39 细胞谱系 PCA；数据标注严格区分开发期 4 臂消融（a–c）与最终 300k 步 M0/M3 基准（e–f），去除截断柱线。",
    },
    {
        "id": "Figure 3",
        "stem": "Fig3_Regulatory_Motif_NC",
        "script": "fig_contrast_sankey.py",
        "title": "Error decomposition, active-regulatory localization, and directional motif grammar",
        "charts": "Zero-Crossing Vector Sankey · 8-Contrast Forest (95% CI) · Sqrt-Scale Volcano · TF Heatmap · 3-Set Venn",
        "data": "regulatory_data.json (787 JASPAR 2024 motifs) + distal_extra_pairs.json (8 immune contrasts)",
        "legend_en": (
            "a, Vector Sankey decomposition of M0-to-M3 MSE gain into shared mean (74.4%) and cell-type contrast (25.6%), "
            "showing that 71.9% of contrast gain is irreducible under nonlinear recalibration. b, Mantel-Haenszel odds ratios "
            "(95% CI) for ENCODE4 dELS, PLS, and CpG islands across all 8 immune contrasts (3 initial, 5 additional). "
            "c, Directional TF motif volcano plot (B - Monocyte; sqrt -log10 q scale) separating B-lineage hypomethylated "
            "motifs (EBF1, TCF3) from myeloid/AP-1 hypermethylated motifs (CEBPB/E/A, SPI1/B, JUNB); PAX5 is null. "
            "d, Lineage TF directional enrichment heatmap (log2 OR, RdBu_r). e, Three-set Venn diagram of enriched motifs "
            "across B-Mono, T-Mono, and Gran-Mono (60 shared core motifs)."
        ),
        "notes_zh": "核心亮点：零交叉桑基图 + 8 组免疫对比 95% CI 森林图 + 平方根纵轴方向性火山图 + 谱系 TF 热图 + 三集合韦恩图（共享 60 个核心 Motif）。",
    },
    {
        "id": "Figure 4",
        "stem": "Fig4_PanCancer_23Cancers_NC",
        "script": "fig_pancancer_23cancers.py",
        "title": "Pan-cancer methylome completion across 23 TCGA cohorts and chromatin classes",
        "charts": "23-Cancer Dumbbell · Paired Raincloud (n=54) · 7-Class CI Forest · Joint Scatter + Marginal KDE (n=169)",
        "data": "tcga_pancancer339.json + tcga_atac_biology.json + tcga_purity_cnv_patient_points.csv",
        "legend_en": (
            "a, Per-cancer test macro Spearman for 5ch (DNA + ATAC, macro 0.843) versus 4ch (DNA-only, macro 0.785) across "
            "all 23 TCGA cohorts (23/23 improved). b, Per-patient Spearman raincloud distributions (n = 54 held-out tumours; "
            "54/54 improved, Delta = +0.058; zero-ATAC control macro 0.615). c, Mean per-window Delta MSE (patient-bootstrap "
            "95% CI) and fraction of patient-windows improved across 7 annotated chromatin classes. d, Joint per-patient "
            "Delta Spearman versus Delta MAE across 169 six-cancer patients (169/169 positive) with marginal KDEs."
        ),
        "notes_zh": "核心亮点：支持 `--oof-summary` 一键切换 339 例 5-fold OOF 终版；Panel c 采用双色克制配色（铬绿 vs 灰），Panel d 双侧边缘核密度统一铬绿。",
    },
    {
        "id": "Figure 5",
        "stem": "Fig5_CrossContext_Purity_NC",
        "script": "fig_cross_context_tumour.py",
        "title": "Cross-cancer LOCO, external AML calibration, ENCODE cell lines, and purity/CNV controls",
        "charts": "6-Cancer LOCO Dumbbell · Calibration Slopegraph · Multi-Arm Dot Plot · Tertile Boxplots + Patient Dots",
        "data": "tcga_atac_full.json + tcga_external_calibration.json + tcga_cellline_3lines.json + tcga_purity_cnv_*.csv",
        "legend_en": (
            "a, Leave-one-cancer-out (LOCO) macro Spearman for 5ch versus 4ch across six held-out cancers (6/6 improved). "
            "b, External AML (GSE152136, n = 12) MAE before and after train-only quantile mapping (12/12 improved, -8.4% MAE, "
            "Spearman 0.428 unchanged). c, Zero-shot WGBS Spearman across HepG2, A549, and K562 cell lines (real ATAC vs. "
            "panel-mean, 4ch DNA-only, and zero-ATAC). d,e, Per-patient Delta Spearman across ABSOLUTE tumour purity tertiles "
            "(positive trend, interaction P = 0.0012) and GISTIC FGA tertiles (flat, P = 0.48) with covariate-adjusted means."
        ),
        "notes_zh": "核心亮点：纯度与 CNV/FGA 三分位采用空心浅灰箱线 + 小号散点 + 校正前后趋势线，并在底部配共享 6 癌种图例，视觉减负且信息完整。",
    },
    {
        "id": "Figure 6",
        "stem": "Fig6_Atlas_Resource_NC",
        "script": "fig_atlas_sankey.py",
        "title": "404-donor pan-cancer methylome atlas cohort flow and resource summary",
        "charts": "Zero-Crossing 4-Col Sankey · 23-Cancer Stacked Coverage · Cohort Layer Funnel · Top-12 Metrics Heatmap",
        "data": "donors_manifest_summary.json + tcga_pancancer339.json",
        "legend_en": (
            "a, Four-column vector Sankey diagram tracing 485 GDC TCGA-ATAC sample rows through QC (404 passed, 81 failed) "
            "into 339 measured 450K + ATAC (5-fold OOF) and 65 ATAC-only predicted donors across 23 cancers. b, Cohort "
            "coverage across all 23 cancers. c, Horizontal cohort filtering funnel summarizing atlas layers (404 x 486,427 CpGs; "
            "102,928 windows). d, Column-normalized performance and predicted-only coverage heatmap for the top 12 cohorts "
            "(grey cells denote 0% predicted-only)."
        ),
        "notes_zh": "核心亮点：重排右列癌种顺序实现桑基图零交叉；Panel c 以横向队列漏斗条图替代低密度嵌套椭圆；Panel d 缺失格改中性浅灰并仅加粗 5ch Sp 主指标。",
    },
    {
        "id": "Extended Data Fig. 1",
        "stem": "ExtFig1_Donor_Quality_NC",
        "script": "fig_donor_quality.py",
        "title": "Donor identity versus chromatin input quality across 6 BLUEPRINT donors",
        "charts": "LODO Forest (95% CI) · Non-Clipped 12-Point Scatter · Dual-CI Regression · 4-Mark Quality Z-Score Heatmap",
        "data": "quality.json (BLUEPRINT 3 macrophage + 3 monocyte donors)",
        "legend_en": (
            "a, Per-donor own versus leave-one-donor-out (LODO) reference Delta Spearman with 95% CIs for binary and "
            "continuous chromatin inputs (8/12 reference >= own). b, Own versus LODO reference absolute Spearman across all "
            "6 donors (12 points; prediction r = 0.93-0.97). c, Chromatin panel-compatibility score (Q_int) predicts per-donor "
            "Delta Spearman (binary r = +0.77, continuous r = +0.94; shaded 90% bootstrap CI bands). d, Per-mark input quality "
            "z-score heatmap (DNase/ATAC, H3K27ac, H3K4me1, H3K27me3) explaining negative residuals in C0010K and C005VG."
        ),
        "notes_zh": "核心亮点：修复了旧版 b 图裁切全部 3 个 Monocyte 供体的隐性 Bug；为 Binary 与 Continuous 两条回归线对称添加 90% Bootstrap CI 置信带。",
    },
    {
        "id": "Extended Data Fig. 2",
        "stem": "ExtFig2_External_Reliability_NC",
        "script": "fig_reliability_external_normal.py",
        "title": "External normal cohort transfer, 39-track correlation, and reliability map",
        "charts": "Horizontal External Dumbbells · Unified-Teal Error Regimes · 2D Reliability Heatmap · 39x39 Correlation Heatmap",
        "data": "error_stratification.json + chr89_pred_39.npz + Merged_v1 Table 4",
        "legend_en": (
            "a, Horizontal dumbbell plots of external single-profile (GSE110554, exploratory BLUEPRINT AML/CLL) and paired-"
            "contrast (GSE166844, Zenodo pancreas alpha/beta) transfer (7/7 positive). b, Stratified M3 and M0 MAE across "
            "methylation and CpG-density quintiles on held-out chr8/9 (shaded MAE <= 0.135 absolute-beta regime). "
            "c, Two-dimensional reliability map across chromatin classes, TSS distance bins, and methylation quintiles with "
            "recommended readout regimes. d, Hierarchically clustered 39 x 39 cell-type methylome correlation heatmap (YlGnBu)."
        ),
        "notes_zh": "核心亮点：Panel a 统一为横向哑铃图；Panel b 修复 M3 误用红色问题（两条 M3 统一铬绿以线型区分）；Panel d 相关性热图统一切换为 YlGnBu。",
    },
    {
        "id": "Extended Data Fig. 3",
        "stem": "ExtFig3_Ablation_Shuffle_NC",
        "script": "fig_ext3_ablation_shuffle.py",
        "title": "Systematic chromatin mark ablation and negative shuffle controls",
        "charts": "Mark Ablation Dot Plot · Shuffle Negative Controls · Panel-Size Sensitivity · Multi-Metric Heatmap",
        "data": "panel_ablation.json + shuffle_control.json",
        "legend_en": (
            "a, Macro Spearman across systematic chromatin mark ablations (full 4 marks vs. leave-one-mark-out and single-mark "
            "arms, 39 tracks). b, Negative chromatin shuffle controls comparing intact M3 (0.743) against permuted chromatin "
            "protocols and matched M0 DNA-only (0.689). c, Sensitivity to reference-panel size. d, Multi-metric heatmap "
            "(Spearman, AUC, inverted MAE) across top ablation arms."
        ),
        "notes_zh": "核心亮点：系统消融 4 种染色质标记并给出严格置乱阴性对照，证明增益来自真实染色质对齐而非模型容量或噪声。",
    },
    {
        "id": "Extended Data Fig. 4",
        "stem": "ExtFig4_Downstream_Utility_NC",
        "script": "fig_ext4_downstream_utility.py",
        "title": "Downstream biological and clinical utility of the 404-donor tumour atlas",
        "charts": "Pan-Cancer DMC Concordance · Cell-Type Deconvolution Fidelity · Fraction Calibration · OS Cox Forest",
        "data": "downstream_dmc.json + downstream_deconvolution.json + tcga_outcome.json",
        "legend_en": (
            "a, Downstream differentially methylated CpG (DMC) effect-size Pearson r and top-1% sign concordance across TCGA "
            "cohorts. b, Cell-type deconvolution Pearson r across 339 TCGA tumours (immune r = 0.746). c, Mean predicted vs. "
            "measured cell-type fractions across 39 cell types (median RMSE = 0.023). d, Univariable overall survival (OS) "
            "Cox hazard ratios (95% CI, n = 168) confirming absence of spurious residual confounding."
        ),
        "notes_zh": "核心亮点：从 DMC 差异甲基化、免疫细胞去卷积到临床生存残差检验，完整证明 404 例肿瘤图谱的下游转化价值。",
    },
    {
        "id": "Extended Data Fig. 5",
        "stem": "ExtFig5_TFChIP_Validation_NC",
        "script": "fig_ext5_tfchip_validation.py",
        "title": "Orthogonal experimental ENCODE TF ChIP-seq binding validation",
        "charts": "Directional ChIP-seq Lollipop · Hypo vs Hyper Scatter · Cross-Contrast ChIP-seq Heatmap",
        "data": "tfchip_data.json (ENCODE TF ChIP-seq peaks across 3 immune contrasts)",
        "legend_en": (
            "a, Directional log2(OR_hyper / OR_hypo) enrichment of experimental ENCODE TF ChIP-seq peaks in B - Monocyte "
            "contrast CpGs, confirming B-lineage EBF1 hypomethylation (OR_neg = 2.61 vs. OR_pos = 0.59). b, Paired hypo-tail "
            "versus hyper-tail ChIP-seq odds ratios across B-Mono, T-Mono, and Gran-Mono. c, Cross-contrast directional "
            "ChIP-seq enrichment heatmap (RdBu_r)."
        ),
        "notes_zh": "核心亮点：用独立 ENCODE 实测 ChIP-seq 结合峰正交验证 Fig 3 的 JASPAR motif 方向性语法，大幅增强生物学机制说服力。",
    },
    {
        "id": "Extended Data Fig. 6",
        "stem": "ExtFig6_OOF_RNAseq_Validation_NC",
        "script": "fig_ext6_oof_rnaseq.py",
        "title": "Strict 5-fold OOF downstream utility and orthogonal 62/65 predicted-only TCGA RNA-seq validation",
        "charts": "OOF Clustering & DMC Bar · Coarse TME Deconvolution · 4-Cancer Promoter Repression · Negative-Gene %",
        "data": "Strict 5-fold OOF (n=339) + 62/65 ATAC-only TCGA RNA-seq (BRCA/COAD/SKCM/UCEC, 200 permutations)",
        "legend_en": (
            "a, Strict 5-fold OOF downstream biological fidelity across 339 measured donors spanning cohort DMC "
            "(top-1% sign consistency 93.3%, median Pearson Δβ 0.529), pan-cancer KMeans clustering (k=23, 50k HVGs: "
            "NMI 0.830, ARI 0.652) and coarse TME deconvolution (epithelial/tumour r=0.648, stromal r=0.559, total "
            "immune r=0.496). b,c, Orthogonal paired TCGA RNA-seq validation in 62/65 ATAC-only predicted-only donors "
            "without 450K arrays (BRCA n=31, COAD n=15, SKCM n=9, UCEC n=7): promoter-methylation vs expression "
            "correlation r = -0.209 to -0.250 (b) and 67.4%-79.9% negative genes (c), all 4/4 cancers permutation "
            "P = 0.005."
        ),
        "notes_zh": "核心亮点：对应最新严格 5-fold OOF 下游指标与 62/65 无 450K 肿瘤独立 RNA-seq 正交验证（4/4 癌种 P=0.005），按发布会原则聚焦核心优势证据。",
    },
]


def setup_fonts() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
    })


def add_cover_page(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(A4_W, A4_H), facecolor=PAL["white"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)

    # Top header banner
    ax.add_patch(Rectangle((0, 121.0), 100, 20.4, fc=PAL["blue"], ec="none"))
    ax.add_patch(Rectangle((0, 119.8), 100, 1.2, fc=PAL["teal"], ec="none"))
    ax.text(6.0, 134.0, "ChromaMethyl — Nature Communications Figure Suite Report",
            fontsize=15.0, fontweight="bold", color=PAL["white"], va="center")
    ax.text(6.0, 128.0, "全套 12 张顶刊主图与扩展数据图（Fig 1–6 + ExtFig 1–6）设计规范与质检汇总",
            fontsize=9.2, color="#DCE4F2", va="center")
    ax.text(6.0, 123.5, "183 mm Double-Column Standard  |  NPG Semantic Palette  |  Vector PDF/SVG + 600 DPI PNG  |  12 Figures",
            fontsize=7.6, color=PAL["teal_light"], va="center")

    # Section 1: Overview Table
    ax.text(6.0, 115.0, "1. 全套成图总览（100% 真实数据驱动，含最新 5-fold OOF 与 RNA-seq 正交验证）",
            fontsize=10.2, fontweight="bold", color=PAL["ink"], va="center")

    y = 110.2
    row_h = 5.4
    # Table header
    ax.add_patch(Rectangle((6.0, y - 2.2), 88.0, 4.4, fc=PAL["slate_light"], ec="none"))
    ax.text(7.2, y, "图号", fontsize=7.6, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(22.5, y, "文件前缀", fontsize=7.6, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(51.5, y, "实测尺寸 (mm)", fontsize=7.6, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(66.5, y, "核心图表类型", fontsize=7.6, fontweight="bold", color=PAL["ink"], va="center")
    y -= row_h

    for idx, f in enumerate(FIGURES):
        png_p = OUT_DIR / f"{f['stem']}.png"
        if png_p.exists():
            w_px, h_px = Image.open(png_p).size
            dim_s = f"{w_px/600*25.4:.1f} × {h_px/600*25.4:.1f}"
        else:
            dim_s = "—"
        if idx % 2 == 1:
            ax.add_patch(Rectangle((6.0, y - 2.5), 88.0, 5.0, fc=PAL["bg"], ec="none"))
        ax.text(7.2, y, f["id"], fontsize=7.3, fontweight="bold", color=PAL["teal_dark"], va="center")
        ax.text(22.5, y, f["stem"], fontsize=7.0, color=PAL["ink"], va="center")
        ax.text(51.5, y, dim_s, fontsize=7.0, color=PAL["muted"], va="center")
        short_ch = f["charts"][:38] + ("..." if len(f["charts"]) > 38 else "")
        ax.text(66.5, y, short_ch, fontsize=6.6, color=PAL["muted"], va="center")
        y -= row_h

    # Section 2: NPG Semantic Colour Palette
    y_pal = 61.5
    ax.text(6.0, y_pal, "2. 语义锁定 NPG 色板（figstyle_pub.py 与 BioRender 通用）",
            fontsize=10.2, fontweight="bold", color=PAL["ink"], va="center")
    swatches = [
        ("ChromaMethyl / M3 / 5ch", "#00897B", "#D6EFEA"),
        ("M0 / 4ch (DNA-only)", "#52606D", "#E4E8EC"),
        ("4 Chromatin / Reference", "#3C5488", "#DCE4F2"),
        ("Tumour ATAC / Melody", "#DF8F26", "#FBEBD2"),
        ("Enhancer / Hyper / Gain", "#DC493A", "#FADCD8"),
        ("Hypo-β / Single Mark", "#4DBBD5", "#D9F0F6"),
    ]
    for i, (lbl, hx, lhx) in enumerate(swatches):
        col_i = i % 3
        row_i = i // 3
        sx = 6.0 + col_i * 29.8
        sy = y_pal - 6.8 - row_i * 7.5
        ax.add_patch(FancyBboxPatch((sx, sy - 2.2), 28.0, 5.4, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=lhx, ec=hx, lw=0.9))
        ax.add_patch(Rectangle((sx + 0.8, sy - 1.3), 3.6, 3.6, fc=hx, ec="none"))
        ax.text(sx + 5.4, sy + 1.0, lbl, fontsize=6.5, fontweight="bold", color=PAL["ink"], va="center")
        ax.text(sx + 5.4, sy - 1.0, f"{hx}  /  fill {lhx}", fontsize=6.0, color=PAL["muted"], va="center")

    # Section 3: Key Audit & Optimization Highlights
    y_aud = 41.5
    ax.text(6.0, y_aud, "3. 关键质量核查与顶刊美学优化记录",
            fontsize=10.2, fontweight="bold", color=PAL["ink"], va="center")
    bullets = [
        "• 数据溯源纠偏：核实 paired_dev_v1.npz 为 chr10 开发期 4 臂消融（39/39 track ↑），已在 Fig 1c 与 Fig 2a–c 准确标注为 dev ablation，杜绝与最终 300k 步 M0/M3 混标。",
        "• 修复历史数据裁切 Bug：旧版 Donor Quality 散点图坐标上限 0.625 裁掉了全部 3 位 Monocyte 供体，ExtFig 1b 已完整呈现 6 供体 × 2 输入全部 12 点。",
        "• 全套 9 类高阶科研图表覆盖：热图（Fig 3d/6d/Ext1d/Ext2c）、火山图（Fig 3c）、PCA（Fig 2d）、箱线图（Fig 4b/5d-e）、小提琴雨云图（Fig 2a/4b）、KDE 核密度（Fig 2c/4d）、39×39 相关性热图（Ext2d）、韦恩图（Fig 3e）、ROC 曲线（Fig 2b），外加真实基因组轨道图（Fig 1c）与零交叉桑基图（Fig 3a/6a）。",
        "• 跨图统一语法：全局 Arial 5.1–7.0 pt + 8.4 pt 加粗小写字母共基线对齐；连续色图统一 YlGnBu，发散色图统一 RdBu_r；正向 Δ 标签统一深铬绿 #006056 解除红色过载。",
        "• 5-fold OOF 无缝切换：待全量 OOF 推理完成后，运行 fig_pancancer_23cancers.py --oof-summary <json> 即可自动输出 339 例 OOF 终版 Fig 4。",
    ]
    yb = y_aud - 4.2
    for b in bullets:
        wrapped = fill(b, width=74)
        ax.text(6.5, yb, wrapped, fontsize=7.1, color=PAL["ink"], va="top", linespacing=1.42)
        yb -= 3.2 * (wrapped.count("\n") + 1) + 1.4

    ax.text(50.0, 3.0, "Generated automatically from e:/antigravity/melody/figures_pub/out/  ·  Page 1 of 10",
            fontsize=6.5, color=PAL["muted"], ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def add_figure_page(pdf: PdfPages, info: dict, page_num: int) -> None:
    fig = plt.figure(figsize=(A4_W, A4_H), facecolor=PAL["white"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)

    # Top bar
    ax.add_patch(Rectangle((0, 132.5), 100, 8.9, fc=PAL["bg"], ec="none"))
    ax.add_patch(Rectangle((0, 132.2), 100, 0.4, fc=PAL["teal"], ec="none"))
    ax.text(5.5, 137.8, f"{info['id']}  |  {info['title']}",
            fontsize=10.5, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(5.5, 134.2, f"Script: figures_pub/{info['script']}   ·   Output: {info['stem']}.{{pdf,svg,png}}",
            fontsize=6.8, color=PAL["muted"], va="center")

    # Embed PNG image cleanly centered in upper-middle area
    png_path = OUT_DIR / f"{info['stem']}.png"
    img = Image.open(png_path)
    iw, ih = img.size
    aspect = ih / iw
    # Available box: x in [5.5, 94.5] (w=89), y in [46, 129] (h=83)
    box_w, box_h = 89.0, 82.0
    if box_w * aspect <= box_h:
        draw_w = box_w
        draw_h = box_w * aspect
    else:
        draw_h = box_h
        draw_w = box_h / aspect
    x0 = (100.0 - draw_w) * 0.5
    y0 = 46.5 + (box_h - draw_h) * 0.5

    # Convert to figure fraction for inset axes
    ax_img = fig.add_axes([x0 / 100.0, y0 / 141.4, draw_w / 100.0, draw_h / 141.4])
    ax_img.imshow(img)
    ax_img.axis("off")
    # Subtle frame around figure preview
    ax.add_patch(Rectangle((x0 - 0.4, y0 - 0.4), draw_w + 0.8, draw_h + 0.8,
                           fc="none", ec=PAL["border"], lw=0.6))

    # Bottom caption & metadata card
    ax.add_patch(FancyBboxPatch((5.5, 7.5), 89.0, 36.2, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=PAL["bg"], ec=PAL["border"], lw=0.6))
    ax.text(7.5, 41.2, f"Chart Types: {info['charts']}",
            fontsize=7.0, fontweight="bold", color=PAL["teal_dark"], va="top")
    ax.text(7.5, 37.8, f"Verified Data: {info['data']}",
            fontsize=6.7, color=PAL["blue"], va="top")

    leg_wrapped = fill(f"Draft NC Legend — {info['legend_en']}", width=108)
    ax.text(7.5, 33.8, leg_wrapped, fontsize=6.7, color=PAL["ink"], va="top", linespacing=1.35)

    zh_wrapped = fill(info["notes_zh"], width=70)
    ax.text(7.5, 16.5, zh_wrapped, fontsize=7.0, color=PAL["muted"], va="top", linespacing=1.38)

    ax.text(50.0, 3.0, f"ChromaMethyl NC Figure Suite  ·  {info['id']}  ·  Page {page_num} of 10",
            fontsize=6.5, color=PAL["muted"], ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def add_biorender_page(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(A4_W, A4_H), facecolor=PAL["white"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)

    ax.add_patch(Rectangle((0, 132.5), 100, 8.9, fc=PAL["bg"], ec="none"))
    ax.add_patch(Rectangle((0, 132.2), 100, 0.4, fc=PAL["teal"], ec="none"))
    ax.text(5.5, 137.8, "Appendix: BioRender Fig 1a–b Icon & Layout Quick-Reference",
            fontsize=11.0, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(5.5, 134.2, "Canvas: 183 mm × 88 mm (Illustration mode)  ·  Font: Arial 5.5–7 pt (a/b 8.5 pt bold)  ·  Arrows: 0.8 pt",
            fontsize=7.0, color=PAL["muted"], va="center")

    rows = [
        ("Panel a · Col 1 上", "DNA sequence", "DNA double helix / DNA strand", "#52606D", "10-kb GRCh38 (4 ch)"),
        ("Panel a · Col 1 下", "4 chromatin marks (156 ch)", "nucleosome / open chromatin / ChIP-seq", "#3C5488", "ATAC · H3K27ac · K4me1 · K27me3"),
        ("Panel a · Col 2 上", "M0 (DNA-only arm)", "DNA + no symbol (可选)", "#52606D", "Chromatin channels zeroed"),
        ("Panel a · Col 2 下", "M3 (Chromatin arm)", "chromatin / epigenetics", "#3C5488", "DNA + 156 chromatin channels"),
        ("Panel a · Col 3 中", "Compact Encoder–Decoder", "neural network / deep learning", "#00897B", "1.54 M params · 100 bp → 1 bp"),
        ("Panel a · Col 4 上", "39 methylation tracks", "DNA methylation / heatmap", "#00897B", "CpG-resolution β profiles"),
        ("Panel a · Col 4 下", "Auditable attribution", "transcription factor / bar graph", "#DC493A", "Mean vs contrast · Motifs · Quality"),
        ("Panel b · Col 1 下", "Tumour ATAC-seq (1 ch)", "tumor / cancer cells + peak", "#DF8F26", "log1p + fold-train z-score"),
        ("Panel b · Col 2 下", "5ch (DNA + ATAC)", "复用 Panel a 骨架改色", "#00897B", "Stratified 5-fold OOF"),
        ("Panel b · Col 3 中", "Pan-Cancer Model", "复用 Panel a 神经网络图标", "#00897B", "1.19 M params · 473,789 CpGs"),
        ("Panel b · Col 4 上", "404-donor tumour atlas", "human body / cohort / patients", "#00897B", "339 measured + 65 ATAC-only"),
        ("Panel b · Col 4 下", "Cross-context validation", "leukemia / cell culture dish", "#DF8F26", "LOCO · External AML · Cell lines"),
    ]

    y = 125.0
    ax.add_patch(Rectangle((5.5, y - 2.4), 89.0, 4.8, fc=PAL["slate_light"], ec="none"))
    ax.text(6.8, y, "位置", fontsize=7.4, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(22.0, y, "框标题", fontsize=7.4, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(44.0, y, "BioRender 英文搜索词", fontsize=7.4, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(70.5, y, "主色", fontsize=7.4, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(79.0, y, "副文", fontsize=7.4, fontweight="bold", color=PAL["ink"], va="center")
    y -= 6.8

    for idx, (pos, title, kw, hx, sub) in enumerate(rows):
        if idx % 2 == 1:
            ax.add_patch(Rectangle((5.5, y - 3.2), 89.0, 6.4, fc=PAL["bg"], ec="none"))
        ax.text(6.8, y, pos, fontsize=6.8, fontweight="bold", color=PAL["muted"], va="center")
        ax.text(22.0, y, title, fontsize=6.8, fontweight="bold", color=PAL["ink"], va="center")
        ax.text(44.0, y, kw, fontsize=6.6, color=PAL["blue"], va="center")
        ax.add_patch(Rectangle((70.5, y - 1.4), 2.8, 2.8, fc=hx, ec="none"))
        ax.text(74.0, y, hx, fontsize=6.0, color=PAL["muted"], va="center")
        ax.text(79.0, y, sub, fontsize=6.2, color=PAL["muted"], va="center")
        y -= 7.2

    ax.add_patch(FancyBboxPatch((5.5, 12.0), 89.0, 17.5, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=PAL["teal_light"], ec=PAL["teal"], lw=0.7))
    ax.text(7.8, 26.8, "拼合与投稿提示（Nature Communications）：", fontsize=8.0, fontweight="bold", color=PAL["teal_dark"], va="top")
    tips = (
        "1. 在 BioRender 导出 600 DPI PNG（透明底）或 PDF，同时下载 Publication License 证书；在 Fig 1 图注末尾注明 Created with BioRender.com。\n"
        "2. 用 Adobe Illustrator / Inkscape 新建 183 mm × 140 mm 画布，上半放 BioRender 的 a–b，下半放代码导出的 Fig 1c 真实 chr10 轨道。\n"
        "3. Fig 2–6 与 Extended Data Fig 1–2 全部直接采用本目录矢量 PDF/SVG 投稿，确保所有统计误差棒、曲线与坐标 100% 精确无损。"
    )
    ax.text(7.8, 22.8, tips, fontsize=6.9, color=PAL["ink"], va="top", linespacing=1.48)

    ax.text(50.0, 3.0, "ChromaMethyl NC Figure Suite  ·  BioRender Appendix  ·  Page 10 of 10",
            fontsize=6.5, color=PAL["muted"], ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    setup_fonts()
    with PdfPages(PDF_PATH) as pdf:
        add_cover_page(pdf)
        for i, info in enumerate(FIGURES, start=2):
            add_figure_page(pdf, info, i)
        add_biorender_page(pdf)
    print(f"WROTE PDF REPORT: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB, 10 pages)")


if __name__ == "__main__":
    main()
