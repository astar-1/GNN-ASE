# -*- coding: utf-8 -*-


import os
import re
import json
import argparse
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tdc.benchmark_group import admet_group

import config as cfg
import run_tdc_leaderboard as runner
from model import GNN_ASE
from data_processor import MFEFADMETDataset, pad_collate_fn

MODES = [
    "hybrid",
    "data_native",
    "phys_native",
    "data_branch",
    "phys_branch",
]

DISPLAY_NAMES = {
    "hybrid": "Hybrid",
    "data_native": "DataNative",
    "phys_native": "PhysNative",
    "data_branch": "DataBranch",
    "phys_branch": "PhysBranch",
}

# Keeps the familiar ADMET ordering when these tasks are present.
CANONICAL_TASK_ORDER = [
    "caco2_wang",
    "bioavailability_ma",
    "lipophilicity_astrazeneca",
    "solubility_aqsoldb",
    "hia_hou",
    "pgp_broccatelli",
    "bbb_martins",
    "ppbr_az",
    "vdss_lombardo",
    "cyp2c9_veith",
    "cyp2d6_veith",
    "cyp3a4_veith",
    "cyp2c9_substrate_carbonmangels",
    "cyp2d6_substrate_carbonmangels",
    "cyp3a4_substrate_carbonmangels",
    "half_life_obach",
    "clearance_hepatocyte_az",
    "clearance_microsome_az",
    "ld50_zhu",
    "herg",
    "ames",
    "dili",
]


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def official_metric_name(task_name):
    task_type = cfg.TASK_TYPES.get(task_name, "regression")
    return runner.OFFICIAL_METRIC_MAP.get(
        task_name.lower(),
        "auroc" if task_type == "classification" else "mae",
    ).lower()


def discover_checkpoints(save_dir):
    """
    Returns:
        discovered[task][seed][fold] = checkpoint_path
    """
    pattern = re.compile(r"^best_seed(\d+)_fold(\d+)\.pt$")
    discovered = defaultdict(lambda: defaultdict(dict))

    if not os.path.isdir(save_dir):
        raise FileNotFoundError(f"Checkpoint root does not exist: {save_dir}")

    for task_name in os.listdir(save_dir):
        task_dir = os.path.join(save_dir, task_name)
        if not os.path.isdir(task_dir):
            continue

        for fn in os.listdir(task_dir):
            m = pattern.match(fn)
            if not m:
                continue

            seed = int(m.group(1))
            fold = int(m.group(2))
            discovered[task_name][seed][fold] = os.path.join(task_dir, fn)

    return discovered


def ordered_discovered_tasks(discovered):
    known = [t for t in CANONICAL_TASK_ORDER if t in discovered]
    extra = sorted([t for t in discovered if t not in CANONICAL_TASK_ORDER])
    return known + extra


def build_fold_context(group, task_name, seed, fold_idx, args):
    """
    Reproduce the data/split/normalization logic in run_tdc_leaderboard.py.
    """
    benchmark = group.get(task_name)
    test_df_tdc = benchmark["test"]

    train_df_raw, valid_df_raw = group.get_train_valid_split(
        benchmark=benchmark["name"],
        split_type="default",
        seed=seed,
    )

    full_tv_df = pd.concat(
        [train_df_raw, valid_df_raw]
    ).reset_index(drop=True)

    cv_splits = runner.scaffold_kfold_split(
        full_tv_df,
        smiles_col="Drug",
        k=args.cv_folds,
        seed=seed,
    )

    if fold_idx < 1 or fold_idx > len(cv_splits):
        raise ValueError(
            f"{task_name}: requested fold {fold_idx}, "
            f"but cv_folds={len(cv_splits)}."
        )

    train_fold, valid_fold = cv_splits[fold_idx - 1]

    task_params = cfg.get_task_params(task_name)
    aux_tasks = task_params.get("aux_tasks", [])
    active_tasks = [task_name] + aux_tasks

    proc_train_df = runner.extract_df_by_tdc_list(train_fold, task_name)
    proc_valid_df = runner.extract_df_by_tdc_list(valid_fold, task_name)
    proc_test_df = runner.extract_df_by_tdc_list(test_df_tdc, task_name)

    used_smiles_set = set(
        proc_train_df["canon_smiles"].tolist()
        + proc_valid_df["canon_smiles"].tolist()
        + proc_test_df["canon_smiles"].tolist()
    )

    raw_bg = runner.MASTER_DF[
        ~runner.MASTER_DF["canon_smiles"].isin(used_smiles_set)
    ].copy()

    available_cols = [
        t for t in active_tasks
        if t in raw_bg.columns
    ]
    raw_bg = raw_bg.dropna(
        subset=available_cols,
        how="all",
    )

    final_train_df = pd.concat(
        [proc_train_df, raw_bg],
        ignore_index=True,
    )

    # Exactly match the regression normalization used in training.
    reg_stats = {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == "regression":
            vals = final_train_df[t].dropna().values.astype(float)
            if len(vals) > 0:
                reg_stats[t] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }

    test_norm = proc_test_df.copy()

    for t, stats in reg_stats.items():
        if t not in test_norm.columns:
            continue

        mask = test_norm[t].notna()
        test_norm.loc[mask, t] = (
                                         test_norm.loc[mask, t] - stats["mean"]
                                 ) / stats["std"]

    test_loader = DataLoader(
        MFEFADMETDataset(test_norm, active_tasks),
        batch_size=args.batch_size_eval,
        shuffle=False,
        collate_fn=pad_collate_fn,
        drop_last=False,
        num_workers=0,
    )

    actual_node_dim = final_train_df.iloc[0]["atom_features"].shape[1]

    return {
        "benchmark": benchmark,
        "task_params": task_params,
        "active_tasks": active_tasks,
        "reg_stats": reg_stats,
        "test_loader": test_loader,
        "actual_node_dim": actual_node_dim,
    }


def build_model(task_name, ctx, args, device):
    task_params = ctx["task_params"]

    model = GNN_ASE(
        num_atom_features=ctx["actual_node_dim"],
        hidden_dim=task_params.get("hidden_dim", args.hidden_dim),
        num_layers=args.num_layers,
        num_environments=runner.TOTAL_ENVS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=task_params.get("dropout", 0.5),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)

    return model


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def infer_one_checkpoint(
        model,
        loader,
        task_name,
        reg_stats,
        device,
        verify_tol,
):
    model.eval()

    task_type = cfg.TASK_TYPES.get(task_name, "regression")
    head = model.heads[model.head_map[task_name]]

    w = torch.sigmoid(head.fusion_logit).detach()
    w_phys = 1.0 - w

    y_true_all = []

    pred_lists = OrderedDict(
        (mode, []) for mode in MODES
    )

    c_data_all = []
    c_phys_all = []
    max_reconstruction_error = 0.0

    amp_enabled = (device.type == "cuda")

    captured = {"data_raw": None}

    def _capture_data_stream(module, inputs, output):
        captured["data_raw"] = output

    hook_handle = head.data_stream.register_forward_hook(
        _capture_data_stream
    )

    try:
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            for batch_data, labels, masks in loader:
                captured["data_raw"] = None

                painn_data = (
                    batch_data["painn_data"][0].to(device),
                    batch_data["painn_data"][1].to(device),
                )
                gin_data = tuple(
                    x.to(device) for x in batch_data["gin_data"]
                )
                fp_data = batch_data["fp"].to(device)

                out = model(
                    painn_data,
                    gin_data,
                    fp_data,
                )

                hybrid = out["preds"][task_name]

                if captured["data_raw"] is None:
                    raise RuntimeError(
                        f"[{task_name}] failed to capture data_stream output."
                    )

                data_raw = captured["data_raw"].squeeze(-1)

                c_data = w * data_raw
                c_phys = hybrid - c_data

                if float(w_phys.float().cpu().item()) < 1e-8:
                    raise RuntimeError(
                        f"[{task_name}] physical gate weight is too close to zero "
                        "to recover phys_branch safely."
                    )

                phys_raw = c_phys / w_phys

                reconstructed = c_data + c_phys
                err = (
                        reconstructed.float()
                        - hybrid.float()
                ).abs().max().item()

                max_reconstruction_error = max(
                    max_reconstruction_error,
                    err,
                )

                mask = masks[task_name].to(device).bool().view(-1)
                if not mask.any():
                    continue

                y = labels[task_name].to(device).view(-1)[mask]

                mode_scores = {
                    "hybrid": hybrid[mask],
                    "data_native": c_data[mask],
                    "phys_native": c_phys[mask],
                    "data_branch": data_raw[mask],
                    "phys_branch": phys_raw[mask],
                }

                if task_type == "classification":
                    for mode, z in mode_scores.items():
                        pred_lists[mode].extend(
                            torch.sigmoid(z)
                            .float()
                            .cpu()
                            .numpy()
                            .tolist()
                        )

                    y_true_all.extend(
                        y.float().cpu().numpy().tolist()
                    )

                else:
                    stats = reg_stats.get(
                        task_name,
                        {"mean": 0.0, "std": 1.0},
                    )
                    mu = stats["mean"]
                    sd = stats["std"]

                    for mode, z in mode_scores.items():
                        raw = z.float().cpu().numpy()
                        raw = raw * sd + mu
                        pred_lists[mode].extend(
                            raw.tolist()
                        )

                    y_raw = (
                            y.float().cpu().numpy() * sd + mu
                    )
                    y_true_all.extend(
                        y_raw.tolist()
                    )

                c_data_all.extend(
                    c_data[mask]
                    .float()
                    .cpu()
                    .numpy()
                    .tolist()
                )
                c_phys_all.extend(
                    c_phys[mask]
                    .float()
                    .cpu()
                    .numpy()
                    .tolist()
                )

    finally:
        hook_handle.remove()

    if max_reconstruction_error > verify_tol:
        raise RuntimeError(
            f"[{task_name}] branch reconstruction mismatch: "
            f"max_error={max_reconstruction_error:.6e} "
            f"> tolerance={verify_tol:.6e}"
        )

    return {
        "y_true": np.asarray(y_true_all, dtype=float),
        "preds": {
            k: np.asarray(v, dtype=float)
            for k, v in pred_lists.items()
        },
        "c_data": np.asarray(c_data_all, dtype=float),
        "c_phys": np.asarray(c_phys_all, dtype=float),
        "w_data": float(w.float().cpu().item()),
        "w_phys": float(w_phys.float().cpu().item()),
        "head_energy_scale": float(
            head.energy_scale.detach().float().cpu().item()
        ),
        "max_reconstruction_error": float(
            max_reconstruction_error
        ),
    }


def metric_score(y_true, y_pred, metric_name):
    return float(
        runner.get_metric_score(
            y_true,
            y_pred,
            metric_name,
        )
    )


def mean_sd(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=1)),
    )


def ensemble_one_seed(
        fold_results,
        metric_name,
):
    if not fold_results:
        raise ValueError("No fold results.")

    y_true = fold_results[0]["y_true"]

    for r in fold_results[1:]:
        if len(r["y_true"]) != len(y_true):
            raise RuntimeError("Fold test prediction lengths differ.")
        if not np.allclose(
                r["y_true"],
                y_true,
                equal_nan=True,
                rtol=1e-2,
                atol=1e-2
        ):
            raise RuntimeError("Fold test labels/order differ.")

    ensemble_preds = {}
    seed_metrics = {}

    for mode in MODES:
        fold_matrix = np.vstack([
            r["preds"][mode]
            for r in fold_results
        ])

        ensemble_pred = np.mean(
            fold_matrix,
            axis=0,
        )
        ensemble_preds[mode] = ensemble_pred

        seed_metrics[mode] = metric_score(
            y_true,
            ensemble_pred,
            metric_name,
        )

    all_c_data = np.stack([
        r["c_data"]
        for r in fold_results
    ], axis=0)

    all_c_phys = np.stack([
        r["c_phys"]
        for r in fold_results
    ], axis=0)

    mean_abs_c_data = float(np.mean(np.abs(all_c_data)))
    mean_abs_c_phys = float(np.mean(np.abs(all_c_phys)))

    denom = (
            mean_abs_c_data
            + mean_abs_c_phys
            + 1e-12
    )

    direct_data_share = mean_abs_c_data / denom
    direct_phys_share = mean_abs_c_phys / denom

    same_sign_fraction = float(
        np.mean(
            np.sign(all_c_data)
            == np.sign(all_c_phys)
        )
    )

    opposite_sign_fraction = float(1.0 - same_sign_fraction)

    c_data_mean = np.mean(all_c_data, axis=0)
    c_phys_mean = np.mean(all_c_phys, axis=0)

    return {
        "y_true": y_true,
        "preds": ensemble_preds,
        "metrics": seed_metrics,
        "mean_abs_c_data": mean_abs_c_data,
        "mean_abs_c_phys": mean_abs_c_phys,
        "direct_data_share": direct_data_share,
        "direct_phys_share": direct_phys_share,
        "same_sign_fraction": same_sign_fraction,
        "opposite_sign_fraction": opposite_sign_fraction,
        "c_data_mean": c_data_mean,
        "c_phys_mean": c_phys_mean,
    }


def _is_number(x):
    return isinstance(
        x,
        (int, float, np.integer, np.floating),
    ) and np.isfinite(float(x))


def extract_official_mean_sd(obj, preferred_metric=None):
    if obj is None:
        return None, None

    if isinstance(obj, dict):
        if preferred_metric is not None:
            for k, v in obj.items():
                if str(k).lower() == preferred_metric.lower():
                    m, s = extract_official_mean_sd(v, preferred_metric=None)
                    if m is not None:
                        return m, s

        for v in obj.values():
            m, s = extract_official_mean_sd(v, preferred_metric=preferred_metric)
            if m is not None:
                return m, s

        return None, None

    if isinstance(obj, (list, tuple, np.ndarray)):
        vals = list(obj)
        if len(vals) >= 2 and _is_number(vals[0]) and _is_number(vals[1]):
            return float(vals[0]), float(vals[1])
        if len(vals) == 1 and _is_number(vals[0]):
            return float(vals[0]), 0.0
        for v in vals:
            m, s = extract_official_mean_sd(v, preferred_metric=preferred_metric)
            if m is not None:
                return m, s
        return None, None

    if _is_number(obj):
        return float(obj), 0.0

    return None, None


def official_evaluate_many(
        group,
        predictions_list,
        metric_name,
        manual_seed_scores,
):
    raw = None
    official_mean = None
    official_sd = None

    try:
        raw = group.evaluate_many(predictions_list)
        official_mean, official_sd = extract_official_mean_sd(
            raw,
            preferred_metric=metric_name,
        )
    except Exception as exc:
        raw = {"evaluate_many_error": repr(exc)}

    manual_mean, manual_sd = mean_sd(manual_seed_scores)

    if official_mean is None:
        official_mean = manual_mean
        official_sd = manual_sd
        source = "manual_fallback"
    else:
        source = "tdc_evaluate_many"

    return {
        "mean": official_mean,
        "sd": official_sd,
        "manual_mean": manual_mean,
        "manual_sd": manual_sd,
        "source": source,
        "raw": raw,
    }


def json_safe(obj):
    try:
        return json.dumps(
            obj,
            ensure_ascii=False,
            default=lambda x: (x.item() if hasattr(x, "item") else str(x)),
        )
    except Exception:
        return repr(obj)


def format_pm(mean, sd, digits=4):
    if mean is None or not np.isfinite(float(mean)):
        return "NA"
    if sd is None or not np.isfinite(float(sd)):
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} +/- {float(sd):.{digits}f}"


def evaluate_task(group, task_name, seed_fold_paths, args, device):
    metric_name = official_metric_name(task_name)
    benchmark = group.get(task_name)
    benchmark_name = benchmark["name"]

    expected_folds = set(args.expected_folds)
    complete_seeds = []
    incomplete_seed_info = []

    for seed in sorted(seed_fold_paths):
        available = set(seed_fold_paths[seed].keys())

        if args.allow_partial_seeds:
            use_folds = sorted(available)
            if use_folds:
                complete_seeds.append((seed, use_folds))
        else:
            if expected_folds.issubset(available):
                complete_seeds.append((seed, sorted(expected_folds)))
            else:
                incomplete_seed_info.append(
                    (seed, sorted(available), sorted(expected_folds - available))
                )

    if not complete_seeds:
        return {
            "status": "skipped_no_complete_seed",
            "task": task_name,
            "metric": metric_name,
            "incomplete_seed_info": incomplete_seed_info,
        }

    predictions_lists = {mode: [] for mode in MODES}
    checkpoint_rows = []
    seed_rows = []
    prediction_rows = []

    for seed, folds_to_use in complete_seeds:
        runner.set_seed(seed)
        fold_results = []

        for fold in folds_to_use:
            path = seed_fold_paths[seed][fold]
            ctx = build_fold_context(group, task_name, seed, fold, args)
            model = build_model(task_name, ctx, args, device)
            load_checkpoint(model, path, device)

            result = infer_one_checkpoint(
                model=model,
                loader=ctx["test_loader"],
                task_name=task_name,
                reg_stats=ctx["reg_stats"],
                device=device,
                verify_tol=args.verify_tol,
            )

            fold_results.append(result)

            fold_abs_data = float(np.mean(np.abs(result["c_data"])))
            fold_abs_phys = float(np.mean(np.abs(result["c_phys"])))
            fold_denom = fold_abs_data + fold_abs_phys + 1e-12

            checkpoint_rows.append({
                "task": task_name,
                "metric": metric_name,
                "seed": seed,
                "fold": fold,
                "checkpoint": path,
                "n_test": len(result["y_true"]),
                "w_data": result["w_data"],
                "w_phys": result["w_phys"],
                "head_energy_scale": result["head_energy_scale"],
                "mean_abs_c_data": fold_abs_data,
                "mean_abs_c_phys": fold_abs_phys,
                "direct_data_share": fold_abs_data / fold_denom,
                "direct_phys_share": fold_abs_phys / fold_denom,
                "max_reconstruction_error": result["max_reconstruction_error"],
            })

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        seed_result = ensemble_one_seed(fold_results, metric_name)
        seed_row = {
            "task": task_name,
            "metric": metric_name,
            "seed": seed,
            "n_folds": len(folds_to_use),
            "folds_used": ",".join(str(x) for x in folds_to_use),
            "mean_abs_c_data": seed_result["mean_abs_c_data"],
            "mean_abs_c_phys": seed_result["mean_abs_c_phys"],
            "direct_data_share": seed_result["direct_data_share"],
            "direct_phys_share": seed_result["direct_phys_share"],
            "same_sign_fraction": seed_result["same_sign_fraction"],
            "opposite_sign_fraction": seed_result["opposite_sign_fraction"],
        }

        for mode in MODES:
            seed_row[mode] = seed_result["metrics"][mode]
            predictions_lists[mode].append({
                benchmark_name: seed_result["preds"][mode].tolist()
            })

        try:
            seed_official_raw = group.evaluate({
                benchmark_name: seed_result["preds"]["hybrid"].tolist()
            })
            seed_row["hybrid_seed_official_raw"] = json_safe(seed_official_raw)
        except Exception as exc:
            seed_row["hybrid_seed_official_raw"] = json_safe({"error": repr(exc)})

        seed_rows.append(seed_row)

        if args.save_predictions:
            for i in range(len(seed_result["y_true"])):
                row = {
                    "task": task_name,
                    "seed": seed,
                    "index": i,
                    "y_true": seed_result["y_true"][i],
                    "c_data_fold_mean": seed_result["c_data_mean"][i],
                    "c_phys_fold_mean": seed_result["c_phys_mean"][i],
                }
                for mode in MODES:
                    row[f"pred_{mode}"] = seed_result["preds"][mode][i]
                prediction_rows.append(row)

    official_stats = {}
    for mode in MODES:
        manual_seed_scores = [row[mode] for row in seed_rows]
        official_stats[mode] = official_evaluate_many(
            group=group,
            predictions_list=predictions_lists[mode],
            metric_name=metric_name,
            manual_seed_scores=manual_seed_scores,
        )

    direct_data_mean, direct_data_sd = mean_sd([r["direct_data_share"] for r in seed_rows])
    direct_phys_mean, direct_phys_sd = mean_sd([r["direct_phys_share"] for r in seed_rows])
    mean_abs_data_mean, mean_abs_data_sd = mean_sd([r["mean_abs_c_data"] for r in seed_rows])
    mean_abs_phys_mean, mean_abs_phys_sd = mean_sd([r["mean_abs_c_phys"] for r in seed_rows])
    gate_mean, gate_sd = mean_sd([r["w_data"] for r in checkpoint_rows])
    max_recon_error = max(r["max_reconstruction_error"] for r in checkpoint_rows)

    task_summary = {
        "status": "ok",
        "task": task_name,
        "metric": metric_name,
        "n_seeds_used": len(seed_rows),
        "n_models_used": len(checkpoint_rows),
        "seeds_used": ",".join(str(r["seed"]) for r in seed_rows),
        "expected_folds": ",".join(str(x) for x in args.expected_folds),
        "allow_partial_seeds": bool(args.allow_partial_seeds),
        "gate_w_data_mean": gate_mean,
        "gate_w_data_sd": gate_sd,
        "direct_data_share_mean": direct_data_mean,
        "direct_data_share_sd": direct_data_sd,
        "direct_phys_share_mean": direct_phys_mean,
        "direct_phys_share_sd": direct_phys_sd,
        "mean_abs_c_data_mean": mean_abs_data_mean,
        "mean_abs_c_data_sd": mean_abs_data_sd,
        "mean_abs_c_phys_mean": mean_abs_phys_mean,
        "mean_abs_c_phys_sd": mean_abs_phys_sd,
        "max_reconstruction_error": max_recon_error,
    }

    for mode in MODES:
        s = official_stats[mode]
        task_summary[f"{mode}_mean"] = s["mean"]
        task_summary[f"{mode}_sd"] = s["sd"]
        task_summary[f"{mode}_manual_mean"] = s["manual_mean"]
        task_summary[f"{mode}_manual_sd"] = s["manual_sd"]
        task_summary[f"{mode}_result_source"] = s["source"]
        task_summary[f"{mode}_official_raw"] = json_safe(s["raw"])

    return {
        "status": "ok",
        "task_summary": task_summary,
        "seed_rows": seed_rows,
        "checkpoint_rows": checkpoint_rows,
        "prediction_rows": prediction_rows,
        "incomplete_seed_info": incomplete_seed_info,
    }


def print_task_line(summary):
    line = (
        f"{summary['task']} | "
        f"{summary['metric']} | "
        f"seeds={summary['n_seeds_used']} | "
        f"models={summary['n_models_used']} | "
        f"Hybrid={format_pm(summary['hybrid_mean'], summary['hybrid_sd'])} | "
        f"DataNative={format_pm(summary['data_native_mean'], summary['data_native_sd'])} | "
        f"PhysNative={format_pm(summary['phys_native_mean'], summary['phys_native_sd'])} | "
        f"DataBranch={format_pm(summary['data_branch_mean'], summary['data_branch_sd'])} | "
        f"PhysBranch={format_pm(summary['phys_branch_mean'], summary['phys_branch_sd'])} | "
        f"DirectShare(D/P)="
        f"{100.0 * summary['direct_data_share_mean']:.2f}"
        f" +/- {100.0 * summary['direct_data_share_sd']:.2f}%"
        f" / "
        f"{100.0 * summary['direct_phys_share_mean']:.2f}"
        f" +/- {100.0 * summary['direct_phys_share_sd']:.2f}%"
    )
    print(line)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = resolve_device(args.device)

    print("=" * 110)
    print("Exact-TDC branch ablation for all tasks with existing checkpoints (hook-exact decomposition)")
    print(f"Checkpoint root : {args.save_dir}")
    print(f"Output dir      : {args.out_dir}")
    print(f"Device          : {device}")
    print("=" * 110)

    discovered = discover_checkpoints(args.save_dir)

    if not discovered:
        raise RuntimeError(f"No best_seed*_fold*.pt checkpoints found under {args.save_dir}")

    tasks = ordered_discovered_tasks(discovered)
    print(f"Discovered {len(tasks)} task(s) with checkpoint files.")

    runner.load_perfect_master_cache()
    group = admet_group(path=args.tdc_path)

    all_task_summaries = []
    all_seed_rows = []
    all_checkpoint_rows = []
    all_prediction_rows = []
    skipped_rows = []

    print("\n" + "=" * 110)
    print("ONE-LINE RESULTS")
    print("=" * 110)

    for task_name in tasks:
        if task_name not in cfg.TASK_MAP or task_name not in cfg.TASK_TYPES:
            print(f"{task_name}: skipped (not in configs)")
            skipped_rows.append({"task": task_name, "reason": "not_in_config"})
            continue

        try:
            result = evaluate_task(
                group=group,
                task_name=task_name,
                seed_fold_paths=discovered[task_name],
                args=args,
                device=device,
            )
        except Exception as exc:
            print(f"{task_name}: ERROR -> {exc}")
            skipped_rows.append({"task": task_name, "reason": "exception", "detail": repr(exc)})
            if args.fail_fast:
                raise
            continue

        if result["status"] != "ok":
            print(f"{task_name}: skipped (no complete seed with folds {args.expected_folds})")
            continue

        summary = result["task_summary"]
        all_task_summaries.append(summary)
        all_seed_rows.extend(result["seed_rows"])
        all_checkpoint_rows.extend(result["checkpoint_rows"])
        all_prediction_rows.extend(result["prediction_rows"])

        print_task_line(summary)

    if not all_task_summaries:
        raise RuntimeError("No task could be evaluated.")

    # ---------------------------------------------------------------------
    # Build paper-ready formatted table
    # ---------------------------------------------------------------------
    formatted_rows = []
    for summary in all_task_summaries:
        formatted_rows.append({
            "Task": summary['task'],
            "Metric": summary['metric'].upper(),
            "Models (Seeds x Folds)": f"{summary['n_models_used']} ({summary['n_seeds_used']}x{len(args.expected_folds)})",
            "Hybrid": format_pm(summary['hybrid_mean'], summary['hybrid_sd']),
            "Data-Native": format_pm(summary['data_native_mean'], summary['data_native_sd']),
            "Phys-Native": format_pm(summary['phys_native_mean'], summary['phys_native_sd']),
            "Data-Branch (No Gate)": format_pm(summary['data_branch_mean'], summary['data_branch_sd']),
            "Phys-Branch (No Gate)": format_pm(summary['phys_branch_mean'], summary['phys_branch_sd']),
            "Direct Share (Data %)": f"{100.0 * summary['direct_data_share_mean']:.2f} +/- {100.0 * summary['direct_data_share_sd']:.2f}%",
            "Direct Share (Phys %)": f"{100.0 * summary['direct_phys_share_mean']:.2f} +/- {100.0 * summary['direct_phys_share_sd']:.2f}%"
        })

    formatted_df = pd.DataFrame(formatted_rows)
    formatted_path = os.path.join(args.out_dir, "paper_ready_branch_ablation_table.csv")
    formatted_df.to_csv(formatted_path, index=False)

    # ---------------------------------------------------------------------
    # Raw detailed diagnostic logs saving (kept for deep analysis)
    # ---------------------------------------------------------------------
    summary_df = pd.DataFrame(all_task_summaries)
    seed_df = pd.DataFrame(all_seed_rows)
    checkpoint_df = pd.DataFrame(all_checkpoint_rows)

    summary_path = os.path.join(args.out_dir, "branch_ablation_all_tasks_summary_RAW.csv")
    seed_path = os.path.join(args.out_dir, "branch_ablation_all_tasks_seed_metrics.csv")
    checkpoint_path = os.path.join(args.out_dir, "branch_ablation_all_tasks_checkpoint_diagnostics.csv")

    summary_df.to_csv(summary_path, index=False)
    seed_df.to_csv(seed_path, index=False)
    checkpoint_df.to_csv(checkpoint_path, index=False)

    print("\n" + "=" * 110)
    print("COMPLETED - RESULTS SAVED")
    print("=" * 110)
    print(f"Evaluated tasks : {len(summary_df)}")
    print(f"Paper Table CSV : {formatted_path}")
    print(f"Raw Summary CSV : {summary_path}")
    print(f"Seed CSV        : {seed_path}")
    print(f"Checkpoint CSV  : {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default="result_review")
    parser.add_argument("--out_dir", type=str, default="branch_new")
    parser.add_argument("--tdc_path", type=str, default="data/")
    parser.add_argument("--expected_folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--allow_partial_seeds", action="store_true")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--batch_size_eval", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verify_tol", type=float, default=1e-6)
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--fail_fast", action="store_true")

    main(parser.parse_args())