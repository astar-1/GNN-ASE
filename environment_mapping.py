# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pycirclize import Circos
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 💎 Nature 子刊全局审美配置 (NPG Style)
# ==========================================
plt.rcParams['font.family'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['pdf.fonttype'] = 42

NPG_COLORS = {
    'Blood': '#E64B35',  # 血液 (核心 Hub) - NPG Red
    'Water': '#4DBBD5',  # 水相 - NPG Cyan
    'Lipid': '#00A087',  # 脂相 - NPG Teal
    'Membrane': '#8491B4',  # 膜环境 (Caco-2) - NPG Grey Blue
    'Binding': '#F39B7F',  # 蛋白结合环境 - NPG Peach
    'Metabolism': '#7E6148',  # 代谢/肝脏 - NPG Brown
    'Toxicity': '#91D1C2',  # 毒性靶点 - NPG Mint
    'Start': '#3C5488'  # 起点环境 (对应溶解度) - NPG Dark Blue
}

# ==========================================
# 1. 严格对应 config.py 的转移矩阵 (Source -> Target)
# ==========================================
envs = ['Start', 'Water', 'Lipid', 'Membrane', 'Blood', 'Binding', 'Metabolism', 'Toxicity']

matrix_data = [
    [0, 1, 0, 0, 0, 0, 0, 0],  # Start -> Water
    [0, 0, 1, 1, 2, 0, 0, 1],  # Water -> Lipid, Memb, Blood, Tox(Ames)
    [0, 0, 0, 0, 0, 0, 0, 0],  # Lipid
    [0, 0, 0, 0, 0, 0, 0, 0],  # Membrane
    [0, 0, 2, 0, 0, 5, 6, 3],  # Blood -> Lipo, Binding, Meta, Tox(hERG, DILI, LD50)
    [0, 0, 0, 0, 0, 0, 0, 0],  # Binding
    [0, 0, 0, 0, 0, 0, 0, 0],  # Metabolism
    [0, 0, 0, 0, 0, 0, 0, 0],  # Toxicity
]
df = pd.DataFrame(matrix_data, index=envs, columns=envs)

# ==========================================
# 🎨 图片 1: 纯净版和弦图 (左侧)
# ==========================================
circos = Circos.initialize_from_matrix(
    df, space=5, cmap=NPG_COLORS,
    label_kws=dict(size=14, r=105, orientation="horizontal", weight='bold'),
    link_kws=dict(direction=1, alpha=0.65, ec="black", lw=0.5)
)

fig_chord = circos.plotfig()
fig_chord.set_size_inches(8, 8)
fig_chord.set_facecolor('white')

ax_chord = circos.ax
ax_chord.set_title("Environment-Endpoint Mapping\n(Abraham-Inspired Transfer Energy)",
                   fontsize=16, fontweight='bold', pad=30)

plt.savefig("Fig1_Component_A_Chord.pdf", bbox_inches='tight', facecolor='white')
plt.savefig("Fig1_Component_A_Chord.png", bbox_inches='tight', dpi=400, facecolor='white')
plt.close(fig_chord)

# ==========================================
# 📝 图片 2: 独立文字图例面板 (右侧 - 彻底拆分 Lipid 与 Membrane)
# ==========================================
# 🚨 画布拉长至 13.5 以完美容纳多出来的环境分支
fig_text = plt.figure(figsize=(7, 13.5), facecolor='white')
ax_text = fig_text.add_axes([0, 0, 1, 1])
ax_text.axis('off')

# 标题
ax_text.text(0.05, 0.98, "Comprehensive Task-Specific\nTransfer Pathways (22 Endpoints)",
             fontsize=17, fontweight='bold', va='top', color='#333333')
ax_text.text(0.05, 0.945, "Directed links denote phase-transfer\nproxies for all evaluated ADMET endpoints.",
             fontsize=12, style='italic', va='top', color='#666666')

# 🚨 严格按照物理化学机制拆分任务
pathways = [
    ("Start → Water", "Aqueous Environment",
     ['Solubility (AqSolDB)'], NPG_COLORS['Start']),

    # 拆分 1: 水 -> 脂相 (脂溶性)
    ("Water → Lipid", "Partitioning & Lipophilicity",
     ['Lipophilicity (AstraZeneca)'], NPG_COLORS['Water']),

    # 拆分 2: 水 -> 细胞膜 (渗透性)
    ("Water → Membrane", "Epithelial Permeability",
     ['Caco-2 Permeability (Wang)'], NPG_COLORS['Water']),

    ("Water → Blood", "Systemic Absorption",
     ['HIA (Human Intestinal Absorption, Hou)', 'Bioavailability (Ma)'], NPG_COLORS['Water']),

    ("Blood → Lipid", "Distribution (Tissue & BBB)",
     ['BBB Penetration (Martins)', 'VDss (Volume of Distribution, Lombardo)'], NPG_COLORS['Blood']),

    ("Blood → Binding", "Distribution (Protein Binding)",
     ['PPBR (Plasma Protein Bound, AZ)', 'P-gp Inhibition (Broccatelli)',
      'CYP2C9 Inhibition (Veith)', 'CYP2D6 Inhibition (Veith)', 'CYP3A4 Inhibition (Veith)'], NPG_COLORS['Blood']),

    ("Blood → Metabolism", "Hepatic Clearance & CYP Subs.",
     ['Clearance (Hepatocyte, AZ)', 'Clearance (Microsome, AZ)', 'Half-life (Obach)',
      'CYP2C9 Substrate (Carbonmangels)', 'CYP2D6 Substrate (Carbonmangels)', 'CYP3A4 Substrate (Carbonmangels)'],
     NPG_COLORS['Blood']),

    ("Blood → Toxicity", "Systemic Toxicity",
     ['hERG Blockage', 'DILI (Drug-Induced Liver Injury)', 'Acute Toxicity LD50 (Zhu)'], NPG_COLORS['Blood']),

    ("Water → Toxicity", "In Vitro Toxicity",
     ['Ames Mutagenicity'], NPG_COLORS['Water'])
]

y_pos = 0.89
for path_title, category, endpoints, color in pathways:
    # 颜色块 (跟随 Source 颜色)
    ax_text.add_patch(plt.Rectangle((0.05, y_pos - 0.012), 0.035, 0.02, facecolor=color, edgecolor='black', lw=0.5))

    # 路径
    ax_text.text(0.11, y_pos, path_title, fontsize=13, fontweight='bold', va='center')
    y_pos -= 0.023

    # 类别
    ax_text.text(0.11, y_pos, f"[{category}]", fontsize=11, fontweight='bold', color='#666666', va='center')
    y_pos -= 0.020

    # 任务点
    for ep in endpoints:
        ax_text.text(0.14, y_pos, f"• {ep}", fontsize=11, va='center', color='#222222')
        y_pos -= 0.018

    y_pos -= 0.020  # 组间留白

plt.savefig("Fig1_Component_B_Legend_SplitTox.pdf", bbox_inches='tight', facecolor='white')
plt.savefig("Fig1_Component_B_Legend_SplitTox.png", bbox_inches='tight', dpi=400, facecolor='white')
plt.close(fig_text)
print("✅ 组件 B (Lipo 与 Caco-2 拆分版) 已生成: Fig1_Component_B_Legend_SplitTox")