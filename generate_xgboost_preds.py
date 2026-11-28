import os
import argparse
import numpy as np
import pandas as pd
import warnings

# 防止 XGBoost 假死
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '4'

import rdkit.Chem
from rdkit.Chem import Descriptors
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


def get_rdkit_descriptors_safe(data: pd.DataFrame):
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
    X = np.array(X, dtype=np.float32)
    X = np.nan_to_num(X, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return X


def preprocess_data(data: pd.DataFrame, task_type: str, imputer=None, scaler_X=None, scaler_y=None, fit_mode=True):
    X = get_rdkit_descriptors_safe(data)
    y = data['Y'].values.reshape(-1, 1)

    if imputer is None and fit_mode:
        imputer = sklearn.impute.SimpleImputer(missing_values=np.nan, strategy='mean')
    if imputer is not None:
        X = imputer.fit_transform(X) if fit_mode else imputer.transform(X)

    if scaler_X is None and fit_mode:
        scaler_X = sklearn.preprocessing.RobustScaler()
    if scaler_X is not None:
        X = scaler_X.fit_transform(X) if fit_mode else scaler_X.transform(X)

    if task_type == 'regression':
        if scaler_y is None and fit_mode:
            scaler_y = sklearn.preprocessing.RobustScaler()
        if scaler_y is not None:
            y = scaler_y.fit_transform(y) if fit_mode else scaler_y.transform(y)

    return X, y, imputer, scaler_X, scaler_y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/user/zwh/Molecule/task_34/data")
    parser.add_argument("--out_dir", type=str,
                        default="/home/user/zwh/Molecule/task_34/ood_mixed_consistency_complete/endpoint_prediction_cache")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    task_configs = {
        "lipophilicity_astrazeneca": "regression", "solubility_aqsoldb": "regression",
        "caco2_wang": "regression", "ppbr_az": "regression", "vdss_lombardo": "regression",
        "half_life_obach": "regression", "clearance_hepatocyte_az": "regression",
        "clearance_microsome_az": "regression", "ld50_zhu": "regression",
        "hia_hou": "classification", "bbb_martins": "classification", "pgp_broccatelli": "classification"
    }

    group = admet_group(path=args.data_dir)
    params_grid = [{'subsample': [0.8], 'learning_rate': [0.1], 'n_estimators': [200], 'max_depth': [5]}]

    for i, (task_name, task_type) in enumerate(task_configs.items(), 1):
        print(f"\n[{i}/{len(task_configs)}] 正在处理 XGBoost 任务: {task_name}")
        benchmark = group.get(task_name)
        test_df = benchmark['test'].copy()
        target_smiles = test_df['Drug'].tolist()

        seed_preds = []
        for seed in range(1, 6):
            print(f"    -> [XGBoost] Seed {seed}/5...")
            # 严格对齐数据切分
            train_df, valid_df = group.get_train_valid_split(benchmark=benchmark['name'], split_type='default',
                                                             seed=seed)
            target_df = pd.DataFrame({'Drug': target_smiles, 'Y': 0})

            X_train, y_train, imputer, scaler_X, scaler_y = preprocess_data(train_df, task_type, fit_mode=True)
            X_val, y_val, _, _, _ = preprocess_data(valid_df, task_type, imputer, scaler_X, scaler_y, fit_mode=False)
            X_test, _, _, _, _ = preprocess_data(target_df, task_type, imputer, scaler_X, scaler_y, fit_mode=False)

            best_score = float('inf') if task_type == 'regression' else -float('inf')
            best_params = params_grid[0]

            for param_set in ParameterGrid(params_grid):
                model = xgb.XGBClassifier(random_state=seed, n_jobs=4,
                                          eval_metric='logloss') if task_type == 'classification' else xgb.XGBRegressor(
                    random_state=seed, n_jobs=4)
                model.set_params(**param_set)
                model.fit(X_train, y_train.ravel())

                if task_type == 'classification':
                    y_val_pred = model.predict_proba(X_val)[:, 1]
                    score = sklearn.metrics.roc_auc_score(y_val, y_val_pred)
                    if score > best_score: best_score, best_params = score, param_set
                else:
                    y_val_pred = scaler_y.inverse_transform(model.predict(X_val).reshape(-1, 1))
                    score = sklearn.metrics.mean_absolute_error(y_val, y_val_pred)
                    if score < best_score: best_score, best_params = score, param_set

            final_model = xgb.XGBClassifier(random_state=seed, n_jobs=4,
                                            eval_metric='logloss') if task_type == 'classification' else xgb.XGBRegressor(
                random_state=seed, n_jobs=4)
            final_model.set_params(**best_params)
            final_model.fit(X_train, y_train.ravel())

            if task_type == 'classification':
                y_pred_test = final_model.predict_proba(X_test)[:, 1]
            else:
                y_pred_test = scaler_y.inverse_transform(final_model.predict(X_test).reshape(-1, 1)).reshape(-1)

            seed_preds.append(y_pred_test)

        avg_preds = np.mean(seed_preds, axis=0)
        res_df = pd.DataFrame({
            "smiles": test_df["Drug"], "endpoint": task_name, "y_true": test_df["Y"],
            "y_pred": avg_preds, "seed": 0, "model": "xgboost"
        })

        save_path = os.path.join(args.out_dir, f"xgboost__{task_name}.csv")
        res_df.to_csv(save_path, index=False)
        print(f"   ✅ 完成！结果已保存至: {save_path}")


if __name__ == "__main__":
    main()