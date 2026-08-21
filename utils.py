# utils.py
import torch
import torch.nn.functional as F
from config import TASK_TYPES, get_task_params, TASK_MAP

CLASSIFICATION_TASKS = {t for t, type_ in TASK_TYPES.items() if type_ == 'classification'}

OFFICIAL_METRIC_MAP = {
    'caco2_wang': 'MAE', 'lipophilicity_astrazeneca': 'MAE',
    'solubility_aqsoldb': 'MAE', 'ppbr_az': 'MAE', 'ld50_zhu': 'MAE',
    'vdss_lombardo': 'Spearman', 'half_life_obach': 'Spearman',
    'clearance_hepatocyte_az': 'Spearman', 'clearance_microsome_az': 'Spearman',
    'bioavailability_ma': 'AUROC', 'hia_hou': 'AUROC',
    'pgp_broccatelli': 'AUROC', 'bbb_martins': 'AUROC',
    'cyp3a4_substrate_carbonmangels': 'AUROC', 'herg': 'AUROC',
    'ames': 'AUROC', 'dili': 'AUROC',
    'cyp2c9_veith': 'AUPRC', 'cyp2d6_veith': 'AUPRC',
    'cyp3a4_veith': 'AUPRC', 'cyp2c9_substrate_carbonmangels': 'AUPRC',
    'cyp2d6_substrate_carbonmangels': 'AUPRC',
}

def focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    inputs = inputs.view(-1)
    targets = targets.view(-1)
    bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    pt = torch.exp(-bce_loss)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    f_loss = alpha_t * (1 - pt) ** gamma * bce_loss
    return f_loss.mean() if reduction == 'mean' else f_loss.sum()

def soft_anchor_loss(pred, target):
    pred_norm = F.normalize(pred, p=2, dim=-1)
    target_norm = F.normalize(target, p=2, dim=-1)
    cos_l = 1.0 - (pred_norm * target_norm).sum(dim=-1).mean()
    raw_huber = F.huber_loss(pred, target, delta=1.0, reduction='none').mean(dim=-1)
    mag_l = torch.log1p(raw_huber).mean()
    return cos_l + mag_l

def cycle_consistency_loss(transfer_matrix):
    """
    Cycle consistency loss based on transfer energy matrix
    transfer_matrix: (B, N, N) where transfer_matrix[b,i,j] is the energy from environment i to j
    Constraint: transfer_matrix[b,i,k] = transfer_matrix[b,i,j] + transfer_matrix[b,j,k] for all distinct i,j,k
    """
    B, N, _ = transfer_matrix.shape
    device = transfer_matrix.device
    total_loss = 0.0
    count = 0
    for i in range(N):
        for j in range(N):
            if i == j: continue
            for k in range(N):
                if i == k or j == k: continue
                direct = transfer_matrix[:, i, k]
                indirect = transfer_matrix[:, i, j] + transfer_matrix[:, j, k]
                loss = F.mse_loss(direct, indirect, reduction='none')
                total_loss += loss.sum()
                count += B
    if count == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / count

# =====================================================================
# New physical regularization terms: prevent trivial solution collapse
# =====================================================================
def reversibility_loss(transfer_matrix):
    """
    Thermodynamic reversibility constraint (antisymmetric matrix constraint)
    M_{i,j} = -M_{j,i}, prevents the model from outputting uniform negative constants
    """
    sym_sum = transfer_matrix + transfer_matrix.transpose(1, 2)
    return torch.mean(sym_sum ** 2)

def variance_margin_loss(transfer_matrix, margin=0.1):
    """
    Variance margin constraint
    Forces the variance of energy differences in the same phase transfer for different molecules within the same batch to be at least margin
    transfer_matrix: (batch_size, n_env, n_env)
    """
    batch_size, n_env, _ = transfer_matrix.shape
    batch_var = torch.var(transfer_matrix, dim=0, unbiased=False)  # (n_env, n_env)
    diag_mask = torch.eye(n_env, device=transfer_matrix.device).bool()
    loss = F.relu(margin - batch_var)
    loss = loss.masked_fill(diag_mask, 0.0)
    return loss.mean()

# =====================================================================
# mfef_loss_function with strong anti-collapse regularization
# =====================================================================
def mfef_loss_function(predictions, labels, masks, model,
                       task_params, outputs, cls_stats=None, anchors=None, task_name=None):
    """
    Args:
        predictions: dict {task_name: pred_tensor (B,)}
        labels: dict {task_name: label_tensor (B,)}
        masks: dict {task_name: mask_tensor (B,)}
        model: MFEFModel instance
        task_params: dict of hyperparameters for the primary task
        outputs: dict from model forward (contains 'transfer_matrix', 'static_descriptors', etc.)
        cls_stats: dict for classification tasks (alpha values)
        anchors: optional anchor descriptors for physical loss
        task_name: primary task name (used for energy alignment)
    Returns:
        total_loss, task_loss, phys_loss, phys_items
    """
    if not predictions:
        return torch.tensor(0.0, requires_grad=True), torch.tensor(0.0), torch.tensor(0.0), {}

    device = next(iter(predictions.values())).device
    total_task_loss = torch.tensor(0.0, device=device)
    num_tasks = 0

    # ==================== 1. Data-driven loss ====================
    for task, pred in predictions.items():
        if task not in labels or task not in masks:
            continue
        mask = masks[task].bool()
        if mask.sum() == 0:
            continue
        pred_val = pred[mask].view(-1)
        target = labels[task][mask].view(-1).to(device)

        task_cfg = get_task_params(task)
        if TASK_TYPES.get(task) == 'classification':
            # Classification: focal loss
            alpha = cls_stats[task]['alpha'] if (cls_stats and task in cls_stats) else 0.5
            gamma = task_cfg.get('gamma', 2.0)
            raw_l = focal_loss(pred_val, target, alpha=alpha, gamma=gamma)
        else:
            # Regression: MSE or Huber
            loss_type = task_cfg.get('loss_type', 'huber')
            if loss_type == 'mse':
                raw_l = F.mse_loss(pred_val, target)
            else:
                raw_l = F.huber_loss(pred_val, target, delta=1.5)

        # Uncertainty weighting (if enabled)
        disable_uncertainty = task_cfg.get('disable_uncertainty', False)
        if hasattr(model, 'task_log_vars') and task in model.task_log_vars and not disable_uncertainty:
            log_var = 6.0 * torch.sigmoid(model.task_log_vars[task]) - 1.0
            precision = torch.exp(-log_var)
            total_task_loss += (precision * raw_l + log_var).mean()
        else:
            total_task_loss += raw_l
        num_tasks += 1

    avg_task_loss = total_task_loss / max(1, num_tasks)
    total_task_loss = avg_task_loss

    # ==================== 3. Physical regularisation ====================
    phys_weight = task_params.get('phys_weight', 0.01)   # reduced to avoid interference
    anchor_l = torch.tensor(0.0, device=device)
    cycle_l = torch.tensor(0.0, device=device)
    reversibility_l = torch.tensor(0.0, device=device)
    var_l = torch.tensor(0.0, device=device)

    if phys_weight > 0:
        # Anchor loss (Abraham descriptor matching)
        if anchors is not None and outputs.get('static_descriptors') is not None:
            static_D = outputs['static_descriptors']
            valid_mask = ~torch.isnan(anchors).any(dim=1)
            if valid_mask.sum() > 0:
                anchor_l = soft_anchor_loss(static_D[valid_mask], anchors[valid_mask].to(device).float())

        # Cycle consistency, reversibility, variance margin
        transfer_matrix = outputs.get('transfer_matrix')
        if transfer_matrix is not None:
            cycle_l = cycle_consistency_loss(transfer_matrix)
            reversibility_l = reversibility_loss(transfer_matrix)
            var_l = variance_margin_loss(transfer_matrix, margin=0.1)

    total_phys_loss = (anchor_l + cycle_l + 0.5 * reversibility_l + 0.5 * var_l) * phys_weight
    total_loss = total_task_loss + total_phys_loss

    # Logging
    phys_items = {
        "anchor": anchor_l.item(),
        "cycle": cycle_l.item(),
        "reversibility": reversibility_l.item(),
        "variance": var_l.item(),
    }
    return total_loss, total_task_loss, total_phys_loss, phys_items
