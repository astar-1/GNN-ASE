# config.py
# MFEF Configuration: Physics Constants + Domain Adaptive Hyperparameters

from typing import Dict, Tuple, List, Any
import torch

# ==========================================
# 1. Physical Environments
# ==========================================
ENV_WATER = 0
ENV_LIPO = 1
ENV_META = 2
ENV_BLOOD = 3
ENV_MEMB = 4
ENV_START = 5
ENV_TOX = 6
ENV_BINDING = 7

# Explicitly define the total number of environments (0-7)
NUM_ENVIRONMENTS = 8

# ==========================================
# 2. Task Types (22 Tasks)
# ==========================================
TASK_TYPES: Dict[str, str] = {
    'clearance_microsome_az': 'regression',
    'vdss_lombardo': 'regression',
    'ld50_zhu': 'regression',
    'half_life_obach': 'regression',
    'lipophilicity_astrazeneca': 'regression',
    'clearance_hepatocyte_az': 'regression',
    'ppbr_az': 'regression',
    'solubility_aqsoldb': 'regression',
    'caco2_wang': 'regression',
    'cyp2d6_veith': 'classification',
    'dili': 'classification',
    'cyp3a4_veith': 'classification',
    'herg': 'classification',
    'pgp_broccatelli': 'classification',
    'bioavailability_ma': 'classification',
    'cyp2c9_substrate_carbonmangels': 'classification',
    'cyp2d6_substrate_carbonmangels': 'classification',
    'bbb_martins': 'classification',
    'hia_hou': 'classification',
    'ames': 'classification',
    'cyp2c9_veith': 'classification',
    'cyp3a4_substrate_carbonmangels': 'classification',
}

# ==========================================
# 3. Task to Environment Mapping
# ==========================================
TASK_MAP = {
    'solubility_aqsoldb': (ENV_START, ENV_WATER),
    'lipophilicity_astrazeneca': (ENV_WATER, ENV_LIPO),
    'caco2_wang': (ENV_WATER, ENV_MEMB),
    'hia_hou': (ENV_WATER, ENV_BLOOD),
    'bioavailability_ma': (ENV_WATER, ENV_BLOOD),
    'pgp_broccatelli': (ENV_BLOOD, ENV_BINDING),
    'bbb_martins': (ENV_BLOOD, ENV_LIPO),
    'ppbr_az': (ENV_BLOOD, ENV_BINDING),
    'vdss_lombardo': (ENV_BLOOD, ENV_LIPO),
    'half_life_obach': (ENV_BLOOD, ENV_META),
    'cyp2c9_veith': (ENV_BLOOD, ENV_BINDING),
    'cyp2d6_veith': (ENV_BLOOD, ENV_BINDING),
    'cyp3a4_veith': (ENV_BLOOD, ENV_BINDING),
    'cyp2c9_substrate_carbonmangels': (ENV_BLOOD, ENV_META),
    'cyp2d6_substrate_carbonmangels': (ENV_BLOOD, ENV_META),
    'cyp3a4_substrate_carbonmangels': (ENV_BLOOD, ENV_META),
    'clearance_hepatocyte_az': (ENV_BLOOD, ENV_META),
    'clearance_microsome_az': (ENV_BLOOD, ENV_META),
    'ld50_zhu': (ENV_BLOOD, ENV_TOX),
    'dili': (ENV_BLOOD, ENV_TOX),
    'herg': (ENV_BLOOD, ENV_TOX),
    'ames': (ENV_WATER, ENV_TOX),
}

# ==========================================
# 4. Global Model and Training Configuration
# ==========================================
class ModelConfig:
    IN_FEAT = 37
    ENCODER_TYPE = 'E3GNN'
    # hidden_dim and num_layers are controlled by CLI in train.py

class TrainingConfig:
    BATCH_SIZE = 16
    ACCUMULATION_STEPS = 4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    DROPOUT = 0.5

# Global fallback parameters
DEFAULT_PARAMS = {
    'lr': 1e-4,
    'weight_decay': 1e-3,
    'dropout': 0.5,
    'max_epochs': 60,
    'hidden_dim': 64,
    'head_depth': 2,
    'gamma': 2.0,
    'phys_weight': 0.1,
    'bio_weight': 0.05,
    'constraint_mode': 'basic',
    'aux_tasks': [],
    'evidence_weight': 0.01,
}

# ==========================================
# 5. Domain Adaptive Parameters
# ==========================================
TASK_SPECIFIC_PARAMS = {
    'lipophilicity_astrazeneca': {
        'lr': 1e-4,
        'weight_decay': 5e-5,
        'dropout': 0.2,
        'max_epochs': 120,
        'hidden_dim': 256,
        'head_depth': 2,
        'loss_type': 'mse',
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'physics_only',
        'aux_tasks': [],
    },
    'solubility_aqsoldb': {
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'dropout': 0.15,
        'max_epochs': 150,
        'batch_size': 32,
        'hidden_dim': 256,
        'head_depth': 3,
        'loss_type': 'huber',
        'disable_uncertainty': True,
        'phys_weight': 0.1,
        'constraint_mode': 'basic',
        'aux_tasks': ['lipophilicity_astrazeneca'],
    },
    'ppbr_az': {
        'lr': 1.5e-4,
        'weight_decay': 1e-4,
        'dropout': 0.2,
        'max_epochs': 100,
        'batch_size': 32,
        'hidden_dim': 128,
        'head_depth': 3,
        'loss_type': 'huber',
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'basic',
        'aux_tasks': ['lipophilicity_astrazeneca', 'vdss_lombardo'],
    },
    'caco2_wang': {
        'lr': 8e-5,
        'weight_decay': 4e-3,
        'dropout': 0.5,
        'max_epochs': 60,
        'batch_size': 32,
        'hidden_dim': 64,
        'head_depth': 2,
        'loss_type': 'huber',
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'absorption',
        'aux_tasks': ['hia_hou'],
    },
    'hia_hou': {
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'dropout': 0.15,
        'max_epochs': 80,
        'batch_size': 32,
        'hidden_dim': 128,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'absorption',
        'aux_tasks': ['solubility_aqsoldb', 'caco2_wang', 'lipophilicity_astrazeneca'],
    },
    'bioavailability_ma': {
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'dropout': 0.2,
        'max_epochs': 80,
        'hidden_dim': 128,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'absorption',
        'aux_tasks': ['hia_hou', 'bbb_martins', 'lipophilicity_astrazeneca'],
    },
    'pgp_broccatelli': {
        'lr': 8e-5,
        'weight_decay': 1e-3,
        'dropout': 0.35,
        'max_epochs': 50,
        'batch_size': 64,
        'hidden_dim': 256,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': True,
        'phys_weight': 0.2,
        'aux_tasks': ['bbb_martins', 'lipophilicity_astrazeneca'],
    },
    'bbb_martins': {
        'lr': 1e-4,
        'weight_decay': 1e-3,
        'dropout': 0.35,
        'max_epochs': 60,
        'batch_size': 32,
        'hidden_dim': 256,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'cns_focused',
        'aux_tasks': ['lipophilicity_astrazeneca', 'hia_hou'],
    },
    'clearance_microsome_az': {
        'lr': 6e-5,
        'weight_decay': 3e-3,
        'dropout': 0.4,
        'max_epochs': 35,
        'batch_size': 16,
        'hidden_dim': 128,
        'head_depth': 2,
        'loss_type': 'huber',
        'disable_uncertainty': True,
        'phys_weight': 0.3,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['lipophilicity_astrazeneca', 'ppbr_az'],
    },
    'clearance_hepatocyte_az': {
        'lr': 8e-5,
        'weight_decay': 1e-4,
        'dropout': 0.2,
        'max_epochs': 150,
        'hidden_dim': 256,
        'head_depth': 3,
        'loss_type': 'huber',
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['clearance_microsome_az', 'caco2_wang', 'lipophilicity_astrazeneca'],
    },
    'half_life_obach': {
        'lr': 1e-4,
        'weight_decay': 1.2e-3,
        'dropout': 0.3,
        'max_epochs': 50,
        'batch_size': 32,
        'hidden_dim': 128,
        'head_depth': 2,
        'loss_type': 'huber',
        'disable_uncertainty': True,
        'phys_weight': 0.12,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['vdss_lombardo', 'lipophilicity_astrazeneca'],
    },
    'vdss_lombardo': {
        'lr': 8e-5,
        'weight_decay': 2e-3,
        'dropout': 0.3,
        'max_epochs': 60,
        'batch_size': 32,
        'hidden_dim': 128,
        'head_depth': 2,
        'loss_type': 'huber',
        'disable_uncertainty': False,
        'phys_weight': 0.08,
        'constraint_mode': 'basic',
        'aux_tasks': ['ppbr_az', 'lipophilicity_astrazeneca'],
    },
    'cyp2c9_veith': {
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'dropout': 0.15,
        'max_epochs': 100,
        'batch_size': 32,
        'hidden_dim': 256,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['cyp3a4_veith', 'cyp2d6_veith', 'lipophilicity_astrazeneca'],
    },
    'cyp2d6_veith': {
        'lr': 8e-5,
        'weight_decay': 2e-3,
        'dropout': 0.5,
        'max_epochs': 40,
        'batch_size': 64,
        'hidden_dim': 128,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'basic',
        'aux_tasks': ['cyp3a4_veith', 'cyp2c9_veith'],
    },
    'cyp3a4_veith': {
        'lr': 2e-4,
        'weight_decay': 1e-5,
        'dropout': 0.1,
        'max_epochs': 100,
        'batch_size': 64,
        'hidden_dim': 256,
        'head_depth': 3,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.05,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['cyp2c9_veith', 'cyp2d6_veith', 'lipophilicity_astrazeneca'],
    },
    'cyp2c9_substrate_carbonmangels': {
        'lr': 1e-4,
        'weight_decay': 2e-4,
        'dropout': 0.30,
        'max_epochs': 60,
        'batch_size': 16,
        'hidden_dim': 128,
        'head_depth': 2,
        'gamma': 1.5,
        'disable_uncertainty': True,
        'phys_weight': 0.1,
        'constraint_mode': 'basic',
        'aux_tasks': ['cyp2d6_substrate_carbonmangels', 'cyp3a4_substrate_carbonmangels'],
    },
    'cyp2d6_substrate_carbonmangels': {
        'lr': 1e-4,
        'weight_decay': 2e-3,
        'dropout': 0.5,
        'max_epochs': 60,
        'batch_size': 64,
        'hidden_dim': 256,
        'head_depth': 2,
        'gamma': 2.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'aux_tasks': ['cyp2d6_veith', 'cyp3a4_veith', 'lipophilicity_astrazeneca'],
    },
    'cyp3a4_substrate_carbonmangels': {
        'lr': 1e-4,
        'weight_decay': 5e-4,
        'dropout': 0.35,
        'max_epochs': 80,
        'batch_size': 16,
        'hidden_dim': 64,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'liver_metabolism',
        'aux_tasks': ['cyp3a4_veith', 'lipophilicity_astrazeneca'],
    },
    'herg': {
        'lr': 1.5e-4,
        'weight_decay': 8e-4,
        'dropout': 0.25,
        'max_epochs': 60,
        'batch_size': 32,
        'hidden_dim': 128,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.08,
        'constraint_mode': 'toxicity',
        'aux_tasks': ['lipophilicity_astrazeneca', 'bbb_martins'],
    },
    'dili': {
        'lr': 8e-5,
        'weight_decay': 5e-4,
        'dropout': 0.3,
        'max_epochs': 30,
        'batch_size': 32,
        'hidden_dim': 256,
        'head_depth': 2,
        'gamma': 0.0,
        'disable_uncertainty': False,
        'phys_weight': 0.1,
        'constraint_mode': 'toxicity',
        'aux_tasks': ['herg'],
    },
    'ames': {
        'lr': 8e-5,
        'weight_decay': 1e-4,
        'dropout': 0.2,
        'max_epochs': 50,
        'hidden_dim': 256,
        'head_depth': 5,
        'gamma': 0.0,
        'phys_weight': 0.1,
        'constraint_mode': 'basic',
        'aux_tasks': ['dili', 'ld50_zhu'],
    },
    'ld50_zhu': {
        'lr': 8e-5,
        'weight_decay': 5e-4,
        'dropout': 0.2,
        'max_epochs': 60,
        'hidden_dim': 256,
        'head_depth': 2,
        'loss_type': 'huber',
        'disable_uncertainty': True,
        'phys_weight': 0.1,
        'constraint_mode': 'toxicity',
        'aux_tasks': ['ames', 'dili', 'herg'],
    },
}


def get_task_params(task_name: str) -> Dict[str, Any]:
    """Get the final hyperparameter configuration for a task."""
    params = DEFAULT_PARAMS.copy()
    if task_name in TASK_SPECIFIC_PARAMS:
        params.update(TASK_SPECIFIC_PARAMS[task_name])

    return params
