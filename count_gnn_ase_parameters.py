# -*- coding: utf-8 -*-
"""
统计 GNN-ASE Full Model 与 Data-Only Model 的参数量。

用法：
1. 把本文件放在 model.py、model_data_only.py、config.py 所在目录。
2. 确保 conv_layer.py（以及选用 PaiNN 时的 painn_encoder.py）可导入。
3. 在 PyCharm 直接运行本文件，无需加载 checkpoint 或分子数据。
4. 如需匹配某次实验，修改下方 TASK / NUM_LAYERS / NUM_ATOM_FEATURES 等配置。

说明：
- NUM_ENVIRONMENTS 必须和该次实验一致；例如训练脚本中 TOTAL_ENVS=9。
- hidden_dim / dropout 按 config.get_task_params(TASK) 优先选择，与训练脚本一致。
- 同时统计 total 和 trainable，不能把它们混为一谈。
"""
import csv
from collections import defaultdict
from pathlib import Path

import torch
import config as cfg
from model import GNN_ASE
from model_data_only import DataOnlyModel

# ==================== 只需检查这里 ====================
TASK = "bbb_martins"           # 可换成 22 个任务中的任意一个
NUM_ATOM_FEATURES = 37         # 最好用训练时 actual_node_dim 的真实值
NUM_LAYERS = 3                 # 对应训练参数 --num_layers
NUM_ENVIRONMENTS = 9           # 对应训练代码 TOTAL_ENVS
DEFAULT_HIDDEN_DIM = 128       # 对应 --hidden_dim
DEFAULT_DROPOUT = 0.5
OUTPUT_CSV = "parameter_comparison.csv"
# ======================================================


def count_parameters(model):
    """返回总参数量、可训练参数量、不可训练参数量。"""
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    return total, trainable, total - trainable


def by_module(model):
    """按一级模块（encoder_3d、encoder_2d、abraham_engine 等）分组统计。"""
    result = defaultdict(lambda: [0, 0])
    for name, param in model.named_parameters():
        key = name.split(".", 1)[0]
        result[key][0] += param.numel()
        if param.requires_grad:
            result[key][1] += param.numel()
    return dict(result)


def fmt(n):
    return f"{n:,} ({n / 1e6:.4f} M)"


def main():
    if TASK not in cfg.TASK_MAP:
        raise ValueError(f"未知任务 {TASK!r}；请检查 config.TASK_MAP。")

    task_params = cfg.get_task_params(TASK)
    hidden_dim = task_params.get("hidden_dim", DEFAULT_HIDDEN_DIM)
    dropout = task_params.get("dropout", DEFAULT_DROPOUT)
    encoder_type = cfg.ModelConfig.ENCODER_TYPE

    common_args = dict(
        num_atom_features=NUM_ATOM_FEATURES,
        hidden_dim=hidden_dim,
        num_layers=NUM_LAYERS,
        num_environments=NUM_ENVIRONMENTS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=encoder_type,
        dropout=dropout,
    )

    print("=" * 76)
    print(f"Task: {TASK} | encoder: {encoder_type}")
    print(f"atom_features={NUM_ATOM_FEATURES}, hidden_dim={hidden_dim}, "
          f"layers={NUM_LAYERS}, envs={NUM_ENVIRONMENTS}, dropout={dropout}")
    print(f"Number of prediction tasks: {len(cfg.TASK_MAP)}")
    print("=" * 76)

    # 仅初始化架构，不需要训练权重、GPU 和样本输入
    full_model = GNN_ASE(**common_args)
    data_model = DataOnlyModel(**common_args)

    full_total, full_train, full_frozen = count_parameters(full_model)
    data_total, data_train, data_frozen = count_parameters(data_model)

    print(f"{'Metric':<25}{'Full GNN-ASE':>24}{'Data-Only':>24}")
    print("-" * 76)
    print(f"{'Total parameters':<25}{full_total:>24,}{data_total:>24,}")
    print(f"{'Trainable parameters':<25}{full_train:>24,}{data_train:>24,}")
    print(f"{'Non-trainable parameters':<25}{full_frozen:>24,}{data_frozen:>24,}")
    print("-" * 76)
    delta = full_total - data_total
    print(f"Full minus Data-Only: {fmt(delta)}")
    print(f"Relative increase over Data-Only: {delta / data_total * 100:.2f}%")

    a, b = by_module(full_model), by_module(data_model)
    print("\nPer-module parameters (total):")
    print(f"{'Module':<32}{'Full':>16}{'Data-Only':>16}{'Difference':>16}")
    print("-" * 80)

    rows = []
    for module in sorted(set(a) | set(b)):
        fa, da = a.get(module, [0, 0])[0], b.get(module, [0, 0])[0]
        print(f"{module:<32}{fa:>16,}{da:>16,}{fa-da:>16,}")
        rows.append({
            "module": module,
            "full_total": fa,
            "full_trainable": a.get(module, [0, 0])[1],
            "data_only_total": da,
            "data_only_trainable": b.get(module, [0, 0])[1],
            "difference_total": fa - da,
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nModule breakdown saved to: {Path(OUTPUT_CSV).resolve()}")
    print("\n论文中可报告 Total trainable parameters；"
          "只有计算出的数字相同才能称为 parameter-matched。")


if __name__ == "__main__":
    main()
