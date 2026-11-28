import os

# 强行允许 OpenMP 库副本，限制底层线程数，防止 XGBoost 假死
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '4'

import numpy as np
import pandas as pd
import warnings

import rdkit.Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

import xgboost as xgb
import sklearn.impute
import sklearn.preprocessing
import sklearn.metrics
from sklearn.model_selection import ParameterGrid

from tdc.benchmark_group import admet_group

# 屏蔽 RDKit 的无用警告
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# 提取 RDKit 中所有的描述符计算函数
desc_funcs = [func for name, func in Descriptors.descList]
num_descs = len(desc_funcs)


# ==========================================
# 1. 核心特征提取：生成 208 维 RDKit 描述符
# ==========================================
def get_rdkit_descriptors_safe(data: pd.DataFrame):
    """提取 RDKit 的 208 个物理化学描述符。遇到错误自动返回 NaN，后续由 Imputer 填补"""
    X = []
    for smiles in data['Drug']:
        try:
            mol = rdkit.Chem.MolFromSmiles(smiles)
            if mol is not None:
                row = [func(mol) for func in desc_funcs]
            else:
                row = [np.nan] * num_descs
        except:
            row = [np.nan] * num_descs
        X.append(row)

    # 转换为 NumPy 矩阵，并将无穷大替换为 NaN
    X = np.array(X, dtype=np.float32)
    X = np.nan_to_num(X, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return X


# ==========================================
# 2. 数据预处理 (与 TDC 官方 Notebook 逻辑一致)
# ==========================================
def preprocess_data(data: pd.DataFrame, task_type: str, imputer=None, scaler_X=None, scaler_y=None, fit_mode=True):
    # 1. 提取物理化学描述符
    X = get_rdkit_descriptors_safe(data)
    y = data['Y'].values.reshape(-1, 1)

    # 2. 缺失值填补 (Imputer)
    if imputer is None and fit_mode:
        imputer = sklearn.impute.SimpleImputer(missing_values=np.nan, strategy='mean')
    if imputer is not None:
        if fit_mode:
            X = imputer.fit_transform(X)
        else:
            X = imputer.transform(X)

    # 3. 特征缩放 (RobustScaler for X)
    if scaler_X is None and fit_mode:
        scaler_X = sklearn.preprocessing.RobustScaler()
    if scaler_X is not None:
        if fit_mode:
            X = scaler_X.fit_transform(X)
        else:
            X = scaler_X.transform(X)

    # 4. 标签缩放 (RobustScaler for y - 仅限回归任务)
    if task_type == 'regression':
        if scaler_y is None and fit_mode:
            scaler_y = sklearn.preprocessing.RobustScaler()
        if scaler_y is not None:
            if fit_mode:
                y = scaler_y.fit_transform(y)
            else:
                y = scaler_y.transform(y)

    return X, y, imputer, scaler_X, scaler_y


# ==========================================
# 3. 自动识别任务类型 (分类 or 回归)
# ==========================================
def get_task_type(y_array):
    unique_vals = set(np.unique(y_array[~np.isnan(y_array)]))
    if unique_vals == {0, 1} or unique_vals == {0.0, 1.0}:
        return 'classification'
    return 'regression'


# ==========================================
# 4. 核心训练与评估流程
# ==========================================
def run_benchmark():
    group = admet_group(path='data/')

    # XGBoost 超参网格
    params_grid = [
        {
            'subsample': [0.6, 0.8],
            'learning_rate': [0.05, 0.1],
            'n_estimators': [150, 250],
            'max_depth': [3, 5]
        }
    ]

    final_results = {}

    # 直接获取 22 个任务的名称列表
    tasks = group.dataset_names
    # 若只想单独测 Caco2_Wang，可以取消下面这行的注释
    # tasks = ['caco2_wang']

    for task_name in tasks:
        print(f"\n{'=' * 60}")
        print(f"🚀 Processing Task: {task_name}")
        print(f"{'=' * 60}")

        benchmark = group.get(task_name)
        train_val, test = benchmark['train_val'], benchmark['test']

        task_type = get_task_type(train_val['Y'].values)
        print(f"📌 Task Type auto-detected: {task_type.upper()}")

        predictions_list = []

        # 5-Fold Scaffold Split
        for seed in [1, 2, 3, 4, 5]:
            print(f"\n🌱 --- Seed {seed} ---")

            train = train_val.sample(frac=0.9, random_state=seed)
            valid = train_val.drop(train.index)

            print("   [1/3] Preprocessing (RDKit Descriptors + Imputer + Scaler)...")
            X_train, y_train, imputer, scaler_X, scaler_y = preprocess_data(train, task_type, fit_mode=True)
            X_val, y_val, _, _, _ = preprocess_data(valid, task_type, imputer, scaler_X, scaler_y, fit_mode=False)
            X_test, y_test, _, _, _ = preprocess_data(test, task_type, imputer, scaler_X, scaler_y, fit_mode=False)

            print("   [2/3] Hyperparameter Tuning on Validation Set...")
            best_score = float('inf') if task_type == 'regression' else -float('inf')
            best_params = {}

            for param_set in ParameterGrid(params_grid):
                if task_type == 'classification':
                    model = xgb.XGBClassifier(random_state=seed, n_jobs=4, eval_metric='logloss')
                else:
                    model = xgb.XGBRegressor(random_state=seed, n_jobs=4)

                model.set_params(**param_set)
                model.fit(X_train, y_train.ravel())

                # 验证集评估
                if task_type == 'classification':
                    y_val_pred = model.predict_proba(X_val)[:, 1]
                    score = sklearn.metrics.roc_auc_score(y_val, y_val_pred)
                    if score > best_score:
                        best_score = score
                        best_params = param_set
                else:
                    y_val_pred_scaled = model.predict(X_val)
                    y_val_pred = scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1))
                    score = sklearn.metrics.mean_absolute_error(y_val, y_val_pred)
                    if score < best_score:
                        best_score = score
                        best_params = param_set

            print(f"         Best Params: {best_params}")

            print("   [3/3] Evaluating on Test Set...")
            if task_type == 'classification':
                final_model = xgb.XGBClassifier(random_state=seed, n_jobs=4, eval_metric='logloss')
            else:
                final_model = xgb.XGBRegressor(random_state=seed, n_jobs=4)

            final_model.set_params(**best_params)
            final_model.fit(X_train, y_train.ravel())

            if task_type == 'classification':
                y_pred_test = final_model.predict_proba(X_test)[:, 1]
            else:
                y_pred_test_scaled = final_model.predict(X_test)
                y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).reshape(-1)

            predictions_list.append({task_name: y_pred_test})

        print(f"\n📊 TDC Official Evaluation for {task_name}:")
        results = group.evaluate_many(predictions_list)
        print(results)
        final_results[task_name] = results

    print("\n" + "=" * 60)
    print("🏆 FINAL XGBOOST BENCHMARK SUMMARY (RDKit Descriptors)")
    print("=" * 60)
    for task, res in final_results.items():
        print(f"{task}: {res}")


if __name__ == "__main__":
    run_benchmark()