import os
import sys
import argparse
import pickle
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# TDC 官方库
from tdc.benchmark_group import admet_group

# SCAGE 组件
import _config
from _config import task_configs, pdir
from datasets.dataloader import FinetuneDataset as FinetuneDataset_pkl
from utils.global_var_util import GlobalVar, set_dist_bar_three, set_dist_bar_two, RoutineControl
from utils.userconfig_util import config_current_user, config_dataset_form, drop_last_flag
from utils.public_util import set_seed

# 引入 RDKit 和特征提取函数用于并行处理
from rdkit.Chem import AllChem
from data_process.compound_tools import mol_to_data_pkl
import finetune_mpp
from finetune_mpp import Trainer

# ==========================================
# 猴子补丁 (Monkey Patch) 拦截底层崩溃函数
# ==========================================
import data_process.data_collator

original_padding_pair = data_process.data_collator.padding_pair_distances_loong


def safe_padding_wrapper(pair_distances, edges, max_edges, padding_value):
    safe_edges = []
    if edges is not None:
        for edge in edges:
            try:
                u = int(float(np.array(edge[0]).item()))
                v = int(float(np.array(edge[1]).item()))
                safe_edges.append([u, v])
            except Exception:
                safe_edges.append([0, 0])
    if not safe_edges:
        safe_edges = [[0, 0]]

    try:
        return original_padding_pair(pair_distances, safe_edges, max_edges, padding_value)
    except Exception:
        return np.full((max_edges,), padding_value)


data_process.data_collator.padding_pair_distances_loong = safe_padding_wrapper

original_padding_fg = data_process.data_collator.padding_function_group_index


def safe_padding_fg_wrapper(fg_index, max_len):
    safe_fg = []
    if fg_index is not None:
        if isinstance(fg_index, (list, tuple, np.ndarray)):
            for group in fg_index:
                safe_group = []
                if isinstance(group, (list, tuple, np.ndarray)):
                    for item in group:
                        try:
                            safe_group.append(int(float(np.array(item).item())))
                        except:
                            pass
                elif isinstance(group, dict):
                    for k in group.keys():
                        try:
                            safe_group.append(int(float(k)))
                        except:
                            pass
                else:
                    try:
                        safe_group.append(int(float(group)))
                    except:
                        pass

                if not safe_group:
                    safe_group = [0]
                safe_fg.append(safe_group)
        else:
            safe_fg = [[0]]
    else:
        safe_fg = [[0]]

    try:
        return original_padding_fg(safe_fg, max_len)
    except Exception:
        length = len(safe_fg) if len(safe_fg) > 0 else 1
        return np.zeros((length, max_len), dtype=int)


data_process.data_collator.padding_function_group_index = safe_padding_fg_wrapper

# ==========================================

from data_process.data_collator import collator_finetune_pkl


# 【修复2】：拦截 Label 维度，阻断 PyTorch 幽灵广播 Bug
def safe_collator(batch):
    for item in batch:
        if 'label' in item and not isinstance(item['label'], (list, tuple, np.ndarray)):
            item['label'] = [float(item['label'])]
    return collator_finetune_pkl(batch)


def _process_tdc_smiles_parallel(args):
    smi, label = args
    mol = AllChem.MolFromSmiles(smi)
    if mol is not None:
        data = mol_to_data_pkl(mol)
        data['smiles'] = smi
        data['label'] = label
        return data
    return None


class TDCTrainer(Trainer):
    def __init__(self, config, file_path, train_dataset, val_dataset, test_dataset):
        self.tdc_train = train_dataset
        self.tdc_val = val_dataset
        self.tdc_test = test_dataset
        super().__init__(config, file_path)

    def get_data_loaders(self):
        num_workers = self.config['dataloader_num_workers']
        bsz = self.config['batch_size']
        # 挂载修复了 Label 维度的 safe_collator
        train_loader = DataLoader(self.tdc_train, batch_size=bsz, shuffle=True,
                                  num_workers=num_workers, collate_fn=safe_collator,
                                  pin_memory=True, drop_last=drop_last_flag(len(self.tdc_train), bsz))
        val_loader = DataLoader(self.tdc_val, batch_size=bsz, shuffle=False,
                                num_workers=num_workers, collate_fn=safe_collator,
                                pin_memory=True, drop_last=drop_last_flag(len(self.tdc_val), bsz))
        test_loader = DataLoader(self.tdc_test, batch_size=bsz, shuffle=False,
                                 num_workers=num_workers, collate_fn=safe_collator,
                                 drop_last=drop_last_flag(len(self.tdc_test), bsz))
        return train_loader, val_loader, test_loader

    def get_test_predictions(self):
        self.net.eval()
        y_pred_list = []
        with torch.no_grad():
            for batch in self.test_loader:
                batch = {key: value.to('cuda') for key, value in batch.items() if
                         value is not None and not isinstance(value, list)}
                batch['edge_weight'] = None
                _, pred = self._step(self.net, batch)
                if self.config['task'] == 'classification':
                    pred = torch.sigmoid(pred)
                y_pred_list.append(pred.cpu().numpy())
        return np.concatenate(y_pred_list, axis=0).flatten()


def setup_scage_config(args, task_name):
    path = Path(pdir) / "config" / "config_finetune.yaml"
    config = yaml.load(open(path, "r"), Loader=yaml.FullLoader)

    # 【修复1】：增加 .lower() 忽略大小写，精准识别回归任务
    regression_tasks = ['caco2_wang', 'lipophilicity_astrazeneca', 'solubility_aqsoldb', 'ppbr_az', 'vdss_lombardo',
                        'half_life_obach', 'clearance_hepatocyte_az', 'clearance_microsome_az']
    task_type = 'regression' if task_name.lower() in regression_tasks else 'classification'
    loss_type = 'mse' if task_type == 'regression' else 'bce'

    _config.task_configs[task_name] = (['Y'], task_type, loss_type)

    config['task_name'] = task_name
    config = _config.get_downstream_task_names(config)

    user = 'mpp'
    config['userconfig'][user]['dataset_dir'] = args.dataroot
    config['userconfig'][user]['split_dir'] = "tdc_dynamic"
    config = config_current_user(user, config)
    config = config_dataset_form('pkl', config)
    config['batch_size'] = args.batch_size
    config['optim']['init_lr'] = args.lr
    config['optim']['type'] = args.optim_type
    config['optim']['weight_decay'] = args.weight_decay
    config['dropout'] = args.dropout
    config['dataloader_num_workers'] = args.dataloader_num_workers
    config['checkpoint'] = f'./weights/pretrain/{args.ckpt}.pth' if args.ckpt != 'None' else None
    GlobalVar.use_ckpt = (args.ckpt != 'None')
    GlobalVar.patience = args.patience
    config['patience'] = GlobalVar.patience
    RoutineControl.save_best_ckpt = False

    if len(args.dist_bar) == 2:
        set_dist_bar_two(args.dist_bar[0], args.dist_bar[1])
    elif len(args.dist_bar) == 1:
        GlobalVar.dist_bar = [args.dist_bar[0]]
    else:
        set_dist_bar_three(args.dist_bar[0], args.dist_bar[1], args.dist_bar[2])

    GlobalVar.transformer_dim = args.emdedding_dim
    GlobalVar.ffn_dim = args.hidden_dim
    GlobalVar.num_heads = args.num_heads
    GlobalVar.freeze_layers = 0
    GlobalVar.parallel_train = False

    config['model']['atom_embed_dim'] = GlobalVar.transformer_dim
    config['model']['bond_embed_dim'] = GlobalVar.transformer_dim
    config['model']['hidden_size'] = GlobalVar.ffn_dim
    config['model']['num_heads'] = GlobalVar.num_heads
    config['model']['layer_num'] = args.layer_num
    config['fg_num_'] = _config.nfg() + 1
    config['freeze_layers'] = GlobalVar.freeze_layers
    config['loss_style'] = GlobalVar.loss_style

    return config, path


def main():
    parser = argparse.ArgumentParser(description='End-to-End SCAGE TDC Evaluation')
    parser.add_argument('--tdc_task', type=str, default='DILI', help='TDC benchmark name')
    parser.add_argument('--dataroot', type=str, default="./data/tdc_temp", help='Temp dir for auto-processing')
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--lr', default=0.00005, type=float)
    parser.add_argument('--weight_decay', default=0.0001, type=float)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--optim_type', default='adam', type=str, choices=['adam', 'rms', 'sgd'])
    parser.add_argument('--dataloader_num_workers', default=4, type=int)
    parser.add_argument('--emdedding_dim', default=512, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--layer_num', default=6, type=int)
    parser.add_argument('--num_heads', default=16, type=int)
    parser.add_argument('--patience', default=10, type=int)
    parser.add_argument('--gpus', type=str, default='0')
    parser.add_argument('--ckpt', type=str, default='pretrain')
    parser.add_argument('--dist_bar', nargs='+', type=int, default=[20, 100], help="selecting distance bars")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    print(f"[*] Fetching {args.tdc_task} from TDC...")
    group = admet_group(path='data/')
    benchmark_data = group.get(args.tdc_task)
    name = benchmark_data['name']

    os.makedirs(args.dataroot, exist_ok=True)
    temp_pkl_path = os.path.join(args.dataroot, f"{name}.pkl")

    df_full = pd.concat([benchmark_data['train_val'], benchmark_data['test']]).drop_duplicates(
        subset=['Drug']).reset_index(drop=True)

    if not os.path.exists(temp_pkl_path):
        print(f"[*] Auto-converting SMILES to SCAGE graphs (Multi-processing)...")
        args_list = [(row['Drug'], row['Y']) for _, row in df_full.iterrows()]
        num_cores = max(1, multiprocessing.cpu_count() - 2)
        print(f"[*] Using {num_cores} CPU cores for parallel processing.")

        with ProcessPoolExecutor(max_workers=num_cores) as executor:
            results = list(tqdm(executor.map(_process_tdc_smiles_parallel, args_list), total=len(args_list)))

        total_data = [res for res in results if res is not None]
        with open(temp_pkl_path, 'wb') as f:
            pickle.dump(total_data, f)
    else:
        print(f"[*] Found pre-processed graphs at {temp_pkl_path}")

    full_scage_dataset = FinetuneDataset_pkl(root=args.dataroot, task_name=name)
    smiles_to_idx = {smi: idx for idx, smi in enumerate(df_full['Drug'].tolist())}

    config, yaml_path = setup_scage_config(args, name)
    finetune_mpp.config = config

    predictions_list = []
    for seed in [1, 2, 3, 4, 5]:
        print(f"\n{'=' * 15} Starting Seed {seed} {'=' * 15}")
        benchmark = group.get(args.tdc_task)
        predictions = {}
        name = benchmark['name']

        train_val, test = benchmark['train_val'], benchmark['test']
        train, valid = group.get_train_valid_split(benchmark=name, split_type='default', seed=seed)

        train_idx = [smiles_to_idx[smi] for smi in train['Drug'].tolist() if smi in smiles_to_idx]
        valid_idx = [smiles_to_idx[smi] for smi in valid['Drug'].tolist() if smi in smiles_to_idx]
        test_idx = [smiles_to_idx[smi] for smi in test['Drug'].tolist() if smi in smiles_to_idx]

        train_dataset = Subset(full_scage_dataset, train_idx)
        val_dataset = Subset(full_scage_dataset, valid_idx)
        test_dataset = Subset(full_scage_dataset, test_idx)

        set_seed(seed)
        config['seed'] = seed
        finetune_mpp.config['seed'] = seed

        trainer = TDCTrainer(config, yaml_path, train_dataset, val_dataset, test_dataset)
        trainer.train()

        y_pred_test = trainer.get_test_predictions()
        predictions[name] = y_pred_test
        predictions_list.append(predictions)

        torch.cuda.empty_cache()

    print("\n" + "=" * 40)
    print("TDC Official Results:")
    results = group.evaluate_many(predictions_list)
    print(results)
    print("=" * 40 + "\n")


if __name__ == '__main__':
    main()
