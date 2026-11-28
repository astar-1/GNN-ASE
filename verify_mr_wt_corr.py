import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from tdc.benchmark_group import admet_group
import warnings

warnings.filterwarnings('ignore')


def calculate_mr_labute(smiles_list):
    labute_list, mr_list = [], []
    valid_smiles = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                labute = rdMolDescriptors.CalcLabuteASA(mol)
                mr = Descriptors.MolMR(mol)
                labute_list.append(labute)
                mr_list.append(mr)
                valid_smiles.append(smi)
        except Exception:
            continue
    return pd.DataFrame({'SMILES': valid_smiles, 'LabuteASA': labute_list, 'MolMR': mr_list})


def main():
    print("=" * 60)
    print("🧪 验证 MolMR 与 LabuteASA 的内禀物理相关性")
    print("=" * 60)

    # 这里以 AstraZeneca 脂溶性数据集为例 (分子量与表面积分布广，代表性强)
    # 你可以替换成 'caco2_wang' 或 'hia_hou' 等其他数据集
    task_name = 'lipophilicity_astrazeneca'
    print(f"[*] 正在加载 {task_name} 数据集...")

    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    df_full = pd.concat([benchmark['train_val'], benchmark['test']], ignore_index=True)
    df_test = benchmark['test'].copy()

    print(f"[*] 开始计算全量集 ({len(df_full)} 个分子) 的 LabuteASA 和 MolMR ...")
    res_df = calculate_mr_labute(df_full['Drug'].tolist())
    corr, p_value = pearsonr(res_df['LabuteASA'], res_df['MolMR'])

    # 同步计算测试集相关性（与 Figure 4a 评估分子集严格一致）
    res_test_df = calculate_mr_labute(df_test['Drug'].tolist())
    corr_test, p_value_test = pearsonr(res_test_df['LabuteASA'], res_test_df['MolMR'])

    print("\n✅ 计算完成！")
    print(f"📈 [Full Set, N={len(res_df)}] Pearson 相关系数 (R) = {corr:.4f} (p-value = {p_value:.2e})")
    print(f"📈 [Test Set, N={len(res_test_df)}] Pearson 相关系数 (R) = {corr_test:.4f} (p-value = {p_value_test:.2e})")

    if corr > 0.9:
        print("💡 结论: 两者存在极强的正相关性！完美支撑分子尺寸(LabuteASA)与折射率(MolMR)内禀相关的物理解释。")

    # 绘制高水平的 Rebuttal 散点图（默认展示全量集；若需仅画测试集可将 data=res_df 改为 data=res_test_df）
    plt.figure(figsize=(6, 5))
    plt.rcParams.update({'font.sans-serif': ['Arial', 'Helvetica', 'sans-serif']})

    sns.regplot(
        data=res_df, x='LabuteASA', y='MolMR',
        scatter_kws={'alpha': 0.4, 'color': '#4C72B0', 's': 20, 'edgecolor': 'none'},
        line_kws={'color': '#C44E52', 'linewidth': 2}
    )

    plt.title('Intrinsic Correlation: LabuteASA vs. Molar Refractivity', fontsize=12, pad=12, fontweight='bold')
    plt.xlabel('Labute Approximate Surface Area (LabuteASA)', fontsize=11, fontweight='bold')
    plt.ylabel('Molar Refractivity (MolMR)', fontsize=11, fontweight='bold')

    p_str = "$p < 0.0001$" if p_value < 1e-4 else f"$p = {p_value:.2e}$"
    plt.text(0.05, 0.90, f"Pearson $R = {corr:.3f}$\n{p_str}",
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))

    plt.tight_layout()
    out_path = 'LabuteASA_vs_MolMR_Correlation.png'
    plt.savefig(out_path, dpi=300)
    print(f"\n📊 散点图已保存至: {out_path}")


if __name__ == "__main__":
    main()