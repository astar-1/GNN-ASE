import os
import argparse
import copy
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T
from rdkit import Chem
from tqdm import tqdm

# 新增：直接使用 sklearn 官方工具计算指标
from sklearn.metrics import roc_auc_score, mean_squared_error

# TDC 官方库
from tdc.benchmark_group import admet_group

# 基线模型 (MolMCL) 组件导入
from molmcl.finetune.model import GNNPredictor
from molmcl.utils.data import *
from scripts.finetune import get_optimizer, train, set_seed


# ==========================================
# 针对基线模型定制的 PyG 数据集读取器
# ==========================================
class TDCPyGDataset(torch.utils.data.Dataset):
    def __init__(self, df, task_type, feat_type='basic'):
        self.smiles = []
        self.labels = []
        self.mol_data = []

        raw_smiles = df['Drug'].tolist()
        raw_labels = df['Y'].values

        transform = T.AddRandomWalkPE(walk_length=20, attr_name='pe')

        for i, smi in enumerate(tqdm(raw_smiles, desc="Converting SMILES to PyG Graphs")):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:
                    data = eval(f'mol_to_graph_data_obj_{feat_type}')(mol)
                    data = transform(data)

                    label = raw_labels[i]
                    if task_type == 'classification':
                        label = 1.0 if label == 1 else -1.0

                    self.smiles.append(smi)
                    self.labels.append(label)
                    self.mol_data.append(data)
                except Exception as e:
                    pass

        self.num_task = 1

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        graph = self.mol_data[idx]
        graph.label = torch.Tensor([self.labels[idx]])
        graph.smi = self.smiles[idx]
        return graph


# ==========================================
# 提取符合 TDC 官方要求的预测概率/数值
# ==========================================
def get_tdc_predictions(model, loader, config):
    model.eval()
    y_scores = []
    for batch in loader:
        batch = batch.to(config['device'])
        with torch.no_grad():
            predict = model(batch, channel_idx=-1)['predict']
            if config['dataset']['task'] == 'classification':
                predict = torch.sigmoid(predict)
        y_scores.append(predict.cpu().numpy())
    return np.concatenate(y_scores, axis=0).flatten()


# ==========================================
# 核心修复：自定义的安全评估函数，通吃回归与分类
# ==========================================
def custom_evaluate(model, loader, config):
    model.eval()
    y_true, y_scores = [], []
    for batch in loader:
        batch = batch.to(config['device'])
        with torch.no_grad():
            predict = model(batch, channel_idx=-1)['predict']
        y_true.append(batch.label.view(predict.shape).cpu().numpy())
        y_scores.append(predict.cpu().numpy())

    y_true = np.concatenate(y_true, axis=0)
    y_scores = np.concatenate(y_scores, axis=0)

    if config['dataset']['task'] == 'regression':
        # 回归任务：计算负 RMSE，兼容所有版本的 scikit-learn
        rmse = np.sqrt(mean_squared_error(y_true, y_scores))
        return -rmse
    else:
        # 分类任务：将 -1 和 1 还原为 0 和 1 并计算 ROC-AUC
        y_true_bin = (y_true + 1) / 2
        return roc_auc_score(y_true_bin, y_scores)


# ==========================================
# 主运行逻辑
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='Evaluate Baseline on TDC')
    parser.add_argument('--tdc_task', type=str, default='ld50_zhu')
    parser.add_argument('--dataroot', type=str, default="./data/tdc_baseline_temp")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--feat_type', type=str, default='basic', choices=['basic', 'rich', 'super_rich'])
    parser.add_argument('--backbone', type=str, default='gnn', choices=['gnn', 'gps'])
    parser.add_argument('--gpus', type=str, default='2')
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    print(f"[*] Fetching {args.tdc_task} from TDC...")
    group = admet_group(path='data/')
    benchmark_data = group.get(args.tdc_task)
    name = benchmark_data['name']

    regression_tasks = ['caco2_wang', 'lipophilicity_astrazeneca', 'solubility_aqsoldb', 'ppbr_az', 'vdss_lombardo',
                        'half_life_obach', 'clearance_hepatocyte_az', 'clearance_microsome_az', 'ld50_zhu']
    task_type = 'regression' if name.lower() in regression_tasks else 'classification'

    config = {
        'device': 'cuda:2' if torch.cuda.is_available() else 'cpu',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'verbose': False,
        'dataset': {'task': task_type, 'data_name': name},
        'model': {
            'num_layer': 5,
            'emb_dim': 300,
            'dropout_ratio': 0.5,
            'attn_dropout_ratio': 0.5,
            'temperature': 0.1,
            'use_prompt': False,
            'heads': 4,
            'layernorm': True,
            'backbone': args.backbone,
            'checkpoint': '',
            'normalize': False
        },
        'optim': {
            'finetune_lr': 0.001,
            'pretrain_lr': 0.0001,
            'prompt_lr': 0.001,
            'decay': 0.0001,
            'scheduler': 'none',
            'gradient_clip': -1
        }
    }

    if args.feat_type == 'basic':
        atom_feat_dim, bond_feat_dim = None, None
    elif args.feat_type == 'rich':
        atom_feat_dim, bond_feat_dim = 143, 14
    elif args.feat_type == 'super_rich':
        atom_feat_dim, bond_feat_dim = 170, 14

    os.makedirs(args.dataroot, exist_ok=True)
    cache_path = os.path.join(args.dataroot, f"{name}_{args.feat_type}.pkl")

    df_full = pd.concat([benchmark_data['train_val'], benchmark_data['test']]).drop_duplicates(
        subset=['Drug']).reset_index(drop=True)

    if os.path.exists(cache_path):
        print(f"[*] Loading cached PyG dataset from {cache_path}")
        with open(cache_path, 'rb') as f:
            full_dataset = pickle.load(f)
    else:
        print(f"[*] Processing SMILES to PyG graphs...")
        full_dataset = TDCPyGDataset(df_full, task_type, args.feat_type)
        with open(cache_path, 'wb') as f:
            pickle.dump(full_dataset, f)

    smiles_to_idx = {smi: idx for idx, smi in enumerate(full_dataset.smiles)}

    if task_type == 'regression':
        criterion = nn.MSELoss(reduction='none')
    else:
        criterion = nn.BCEWithLogitsLoss(reduction='none')

    predictions_list = []

    for seed in [1, 2, 3, 4, 5]:
        print(f"\n{'=' * 15} Starting Baseline Seed {seed} {'=' * 15}")
        set_seed(seed)

        benchmark = group.get(args.tdc_task)
        train_df, valid_df = group.get_train_valid_split(benchmark=name, split_type='default', seed=seed)
        test_df = benchmark['test']

        train_idx = [smiles_to_idx[smi] for smi in train_df['Drug'].tolist() if smi in smiles_to_idx]
        valid_idx = [smiles_to_idx[smi] for smi in valid_df['Drug'].tolist() if smi in smiles_to_idx]
        test_idx = [smiles_to_idx[smi] for smi in test_df['Drug'].tolist() if smi in smiles_to_idx]

        train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(Subset(full_dataset, valid_idx), batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=args.batch_size, shuffle=False)

        model = GNNPredictor(
            num_layer=config['model']['num_layer'],
            emb_dim=config['model']['emb_dim'],
            num_tasks=1,
            normalize=config['model']['normalize'],
            atom_feat_dim=atom_feat_dim,
            bond_feat_dim=bond_feat_dim,
            drop_ratio=config['model']['dropout_ratio'],
            attn_drop_ratio=config['model']['attn_dropout_ratio'],
            temperature=config['model']['temperature'],
            use_prompt=config['model']['use_prompt'],
            model_head=config['model']['heads'],
            layer_norm_out=config['model']['layernorm'],
            backbone=config['model']['backbone']
        )
        model.to(config['device'])

        if config['model']['use_prompt']:
            model.freeze_aggr_module()

        optimizer = get_optimizer(model, config['optim'])
        scheduler = None

        best_score = -float('inf')
        best_checkpoint = None

        for epoch in range(1, config['epochs'] + 1):
            train_loss, _ = train(model, train_loader, criterion, optimizer, scheduler, config)

            # 使用我们自定义的安全评估函数
            val_score = custom_evaluate(model, val_loader, config)

            if val_score > best_score:
                best_score = val_score
                best_checkpoint = copy.deepcopy(model.state_dict())
                print(f"Epoch {epoch:03d} | New best validation score: {val_score:.4f}")

        model.load_state_dict(best_checkpoint)
        y_pred_test = get_tdc_predictions(model, test_loader, config)

        predictions_list.append({name: y_pred_test})
        torch.cuda.empty_cache()

    print("\n" + "=" * 40)
    print("TDC Official Results (Baseline):")
    results = group.evaluate_many(predictions_list)
    print(results)
    print("=" * 40 + "\n")


if __name__ == '__main__':
    main()