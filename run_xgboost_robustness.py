# run_xgboost_robustness.py
"""
XGBoost 版 TDC 数据稀疏鲁棒性实验
对齐 run_tdc_robustness.py 的语义：
  - 固定 test，对 train 按 ratio 下采样
  - 每个 seed 得到一次 test 预测
  - 5 个 seed 的预测交由 TDC group.evaluate_many 汇总
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '4'

import json
import argparse
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

import rdkit.Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger

import xgboost as xgb
import sklearn.impute
import sklearn.preprocessing
import sklearn.metrics
from sklearn.model_selection import ParameterGrid

from tdc.benchmark_group import admet_group

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

desc_funcs = [func for name, func in Descriptors.descList]
num_descs = len(desc_funcs)


# ==========================================
# 特征 / 预处理 / 任务类型
# ==========================================
def get_rdkit_descriptors_safe(data: pd.DataFrame):
    X = []
    for smiles in data['Drug']:
        try:
            mol = rdkit.Chem.MolFromSmiles(smiles)
            row = [f(mol) for f in desc_funcs] if mol is not None else [np.nan] * num_descs
        except Exception:
            row = [np.nan] * num_descs
        X.append(row)
    X = np.array(X, dtype=np.float32)
    return np.nan_to_num(X, nan=np.nan, posinf=np.nan, neginf=np.nan)


def preprocess_data(data, task_type, imputer=None, scaler_X=None, scaler_y=None,
                    fit_mode=True):
    X = get_rdkit_descriptors_safe(data)
    y = data['Y'].values.reshape(-1, 1)

    if fit_mode:
        imputer = sklearn.impute.SimpleImputer(missing_values=np.nan, strategy='mean')
        X = imputer.fit_transform(X)
        scaler_X = sklearn.preprocessing.RobustScaler()
        X = scaler_X.fit_transform(X)
    else:
        X = imputer.transform(X)
        X = scaler_X.transform(X)

    if task_type == 'regression':
        if fit_mode:
            scaler_y = sklearn.preprocessing.RobustScaler()
            # 小数据极端情况保底：y 无方差时 RobustScaler 会出问题
            try:
                y = scaler_y.fit_transform(y)
            except Exception:
                scaler_y = sklearn.preprocessing.RobustScaler(quantile_range=(0.25, 0.75))
                y = scaler_y.fit_transform(y)
        else:
            y = scaler_y.transform(y)

    return X, y, imputer, scaler_X, scaler_y


def get_task_type(y_array):
    u = set(np.unique(y_array[~np.isnan(y_array)]))
    return 'classification' if u == {0, 1} or u == {0.0, 1.0} else 'regression'


# ==========================================
# 划分方式：random / scaffold
# ==========================================
def random_split(df, seed, valid_frac=0.1):
    train = df.sample(frac=1 - valid_frac, random_state=seed)
    valid = df.drop(train.index).reset_index(drop=True)
    return train.reset_index(drop=True), valid


def scaffold_split(df, seed, valid_frac=0.1):
    scaffolds = defaultdict(list)
    for idx, row in df.iterrows():
        s = row.get('Drug')
        try:
            mol = rdkit.Chem.MolFromSmiles(str(s)) if s else None
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ''
        except Exception:
            sc = ''
        scaffolds[sc].append(idx)

    sc_sets = sorted(scaffolds.values(), key=len, reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(sc_sets)

    n_val_target = max(1, int(len(df) * valid_frac))
    val_idx = []
    for s in sc_sets:
        if len(val_idx) + len(s) <= n_val_target or not val_idx:
            val_idx.extend(s)
        else:
            break
    train_idx = list(set(df.index) - set(val_idx))
    return df.loc[train_idx].reset_index(drop=True), df.loc[val_idx].reset_index(drop=True)


# ==========================================
# 参数搜索
# ==========================================
def tune_params(X_tr, y_tr, X_val, y_val, task_type, seed, param_grid):
    best_score = float('inf') if task_type == 'regression' else -float('inf')
    best_params = {}

    for params in ParameterGrid(param_grid):
        try:
            if task_type == 'classification':
                model = xgb.XGBClassifier(
                    random_state=seed, n_jobs=4, eval_metric='logloss')
                model.set_params(**params)
                model.fit(X_tr, y_tr.ravel())
                pred = model.predict_proba(X_val)[:, 1]
                score = sklearn.metrics.roc_auc_score(y_val, pred)
                if score > best_score:
                    best_score, best_params = score, params
            else:
                model = xgb.XGBRegressor(random_state=seed, n_jobs=4)
                model.set_params(**params)
                model.fit(X_tr, y_tr.ravel())
                pred = model.predict(X_val).reshape(-1, 1)
                score = sklearn.metrics.mean_absolute_error(y_val, pred)
                if score < best_score:
                    best_score, best_params = score, params
        except Exception as e:
            print(f"      ⚠ param {params} skipped: {e}")
            continue

    return best_params


def fit_and_predict(X_tr, y_tr, X_test, task_type, best_params, seed, scaler_y):
    if task_type == 'classification':
        model = xgb.XGBClassifier(random_state=seed, n_jobs=4, eval_metric='logloss')
    else:
        model = xgb.XGBRegressor(random_state=seed, n_jobs=4)
    model.set_params(**best_params)
    model.fit(X_tr, y_tr.ravel())

    if task_type == 'classification':
        return model.predict_proba(X_test)[:, 1]
    return scaler_y.inverse_transform(
        model.predict(X_test).reshape(-1, 1)).reshape(-1)


# ==========================================
# 主流程
# ==========================================
def run_one_task(task_name, group, ratios, n_seeds, param_grid,
                 tune_mode, tune_on_full_ratio, split_mode):
    benchmark = group.get(task_name)
    train_val = benchmark['train_val'].reset_index(drop=True)
    test = benchmark['test']
    task_type = get_task_type(train_val['Y'].values)

    print(f"\n{'=' * 64}")
    print(f"🚀 Task: {task_name} | Type: {task_type.upper()} | Split: {split_mode}")
    print(f"   Ratios: {ratios} | Seeds: {n_seeds} | Tune mode: {tune_mode}")
    print(f"{'=' * 64}")

    # ratio -> list of {task_name: test_pred}  (长度 == n_seeds)
    preds_by_ratio = {r: [] for r in ratios}
    # 缓存 reuse 模式下 100% 数据的调参结果
    cached_params = {}

    for seed in range(1, n_seeds + 1):
        print(f"\n🌱 Seed {seed}")

        if split_mode == 'random':
            train_full, valid = random_split(train_val, seed=seed)
        else:
            train_full, valid = scaffold_split(train_val, seed=seed)

        for ratio in ratios:
            # ---- 1. 下采样训练集 ----
            if ratio < 1.0:
                n_keep = max(2, int(len(train_full) * ratio))
                train_sub = train_full.sample(n=n_keep, random_state=seed)
            else:
                train_sub = train_full

            # ---- 2. 预处理（该 ratio 独立 fit，模拟真实低数据场景）----
            X_tr, y_tr, imp, sX, sy = preprocess_data(
                train_sub, task_type, fit_mode=True)
            X_val, y_val, _, _, _ = preprocess_data(
                valid, task_type, imp, sX, sy, fit_mode=False)
            X_test, _, _, _, _ = preprocess_data(
                test, task_type, imp, sX, sy, fit_mode=False)

            # ---- 3. 超参选择 ----
            use_cache = (tune_mode == 'reuse'
                         and ratio != tune_on_full_ratio
                         and seed in cached_params)
            if use_cache:
                best_params = cached_params[seed]
            else:
                print(f"   🔧 Tuning | ratio={ratio} seed={seed} "
                      f"n_train={len(train_sub)} ...")
                best_params = tune_params(
                    X_tr, y_tr, X_val, y_val, task_type, seed, param_grid)
                if tune_mode == 'reuse' and ratio == tune_on_full_ratio:
                    cached_params[seed] = best_params

            # ---- 4. 训练最终模型 + 预测 test ----
            y_pred = fit_and_predict(
                X_tr, y_tr, X_test, task_type, best_params, seed, sy)
            preds_by_ratio[ratio].append({task_name: y_pred})

            print(f"   ✅ ratio={ratio:>4} | seed={seed} "
                  f"| n_train={len(train_sub):>4} | params={best_params}")

    # ---- 5. 每个 ratio 交给 TDC 官方 evaluate_many ----
    results = {}
    for ratio in ratios:
        try:
            res = group.evaluate_many(preds_by_ratio[ratio])
        except Exception as e:
            res = {'error': str(e)}
        results[ratio] = res
        print(f"\n📊 [ratio={ratio}] {res}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='bioavailability_ma')
    parser.add_argument('--all_tasks', action='store_true',
                        help='Run all 22 TDC ADMET tasks sequentially')
    parser.add_argument('--ratios', type=str,
                        default='0.8,0.6,0.4,0.2',
                        help='Comma-separated train ratios (e.g. 1.0,0.5,0.1)')
    parser.add_argument('--num_seeds', type=int, default=5)
    parser.add_argument('--split_mode', type=str, default='random',
                        choices=['random', 'scaffold'])
    parser.add_argument('--tune_mode', type=str, default='reuse',
                        choices=['reuse', 'independent'])
    parser.add_argument('--tune_on_full_ratio', type=float, default=1.0)
    parser.add_argument('--out_dir', type=str,
                        default='./result_xgb_robustness')
    args = parser.parse_args()

    ratios = [float(x) for x in args.ratios.split(',')]

    os.makedirs(args.out_dir, exist_ok=True)
    group = admet_group(path='data/')

    param_grid = {
        'subsample': [0.6, 0.8],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [150, 250],
        'max_depth': [3, 5],
    }

    tasks = group.dataset_names if args.all_tasks else [args.task]

    all_results = {}
    for task in tasks:
        try:
            all_results[task] = run_one_task(
                task, group, ratios, args.num_seeds, param_grid,
                args.tune_mode, args.tune_on_full_ratio, args.split_mode)
        except Exception as e:
            import traceback
            print(f"❌ Task {task} failed: {e}")
            traceback.print_exc()

    # ---- 汇总 ----
    print("\n" + "=" * 64)
    print("🏆 XGBOOST ROBUSTNESS SUMMARY")
    print("=" * 64)
    for task, res_by_ratio in all_results.items():
        print(f"\nTask: {task}")
        for ratio in sorted(res_by_ratio.keys()):
            print(f"  ratio={ratio:<4} | {res_by_ratio[ratio]}")

    out_json = os.path.join(args.out_dir, 'robustness_results.json')
    with open(out_json, 'w') as f:
        json.dump(
            {t: {str(r): v for r, v in rs.items()}
             for t, rs in all_results.items()},
            f, indent=2, default=str)
    print(f"\n💾 Saved to {out_json}")


if __name__ == '__main__':
    main()