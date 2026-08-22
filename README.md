Based on the screenshot you provided, your GitHub repository is named **`GNN-ASE`**, and it contains all the specific experiment scripts we formatted.

Here is the complete, plain-text Markdown content. You can copy everything inside the code block below and paste it directly into that GitHub editor window.

```markdown
# GNN-ASE: Manifold-Constrained Feature Engineering Framework for ADMET Prediction

This repository provides the official implementation for the **Manifold-Constrained Feature Engineering Framework (MFEF)**, implemented here as **GNN-ASE** (Graph Neural Network with Abraham Solvation Engine). It is a graph neural network system constrained by physical and thermodynamic laws designed for accurate, robust, and generalizable multi-task ADMET (Absorption, Distribution, Metabolism, Excretion, and Toxicity) property predictions.

This codebase contains all necessary scripts to train the model, perform high-throughput virtual screening, and completely reproduce the figures and experiments presented in the associated Nature Communications manuscript.

---

## 1. System Requirements & Installation

We highly recommend using `conda` to construct the virtual environment to prevent package conflicts.

### Dependencies
* **Python** >= 3.8
* **PyTorch** >= 1.13.0
* **PyTorch Geometric (PyG)** >= 2.3.0
* **RDKit** >= 2023.03.1
* **TDC (Therapeutics Data Commons)** >= 0.4.1
* **Data Processing & Visualization:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `tqdm`

### Installation Guide
```bash
conda create -n gnn_ase python=3.9 -y
conda activate gnn_ase

# Install PyTorch (ensure the CUDA version matches your hardware, e.g., cu117)
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia

# Install PyTorch Geometric and RDKit
conda install pyg -c pyg
conda install rdkit -c conda-forge

# Install remaining dependencies
pip install PyTDC pandas scikit-learn seaborn plotly tqdm

```

---

## 2. Directory Structure

```text
├── config.py                          # Global hyperparameters, environments, and task mappings
├── data_processor.py                  # Feature extractor (3D coordinates, graph edges, Morgan FPs)
├── model.py                           # Core network (E3GNN, Abraham Solvation Engine, Interaction layers)
├── conv_layer.py                      # Graph Isomorphism Network (GIN) node layer implementations
├── utils.py                           # Custom constrained loss functions (Variance margin, cycle consistency)
│
├── run_tdc_leaderboard.py             # Official TDC benchmark training pipeline (5x5 cross-validation)
├── test_model.py                      # Custom script to load pre-trained weights and evaluate new .csv datasets
│
├── prepare_broad_repurposing_data.py  # Data parser for the Broad Institute Drug Repurposing Hub
├── cns_screen.py                      # High-throughput Central Nervous System (CNS) virtual screening logic
│
├── experiment_calibration.py          # Figure: Surrogate calibration vs. Experimental / RDKit baselines
├── experiment_sankey.py               # Figure: Sankey diagram for thermodynamic information flow
├── experiment_bio.py                  # Figure: Case A/B scatter plots for biological boundary constraints
├── experiment_env_visualization.py    # Figure: Radar and split-violin charts for environment affinity
├── experiment_explaination.py         # Figure: Deletion tests, AUROC interpretability vs GIN baselines
├── experiment_physics_anchor.py       # Figure: Physical descriptor extraction and alignment checks
├── experiment_radar_visualization.py  # Figure: Mechanism mapping for specific CNS candidates
│
├── data/                              # Directory for raw data (TDC benchmarks, Broad Hub txt files)
└── result/                            # Directory containing pre-trained weights (e.g., result/bbb_martins/best_fold1.pt)

```

---

## 3. Step-by-Step Execution Guide

To reproduce the findings or evaluate the model, please follow the execution sequence below.

### Step 3.1: Data Preprocessing (Mandatory First Step)

Before running training or virtual screening, the raw datasets must be processed.

1. **For TDC ADMET Benchmark Training:**
The script `run_tdc_leaderboard.py` automatically utilizes `data_processor.py` to extract 3D coordinates, Morgan fingerprints (210-dim), and physical anchors. It caches the processed dataset as `cached_admet_22_with_fp.pt` in the data directory to accelerate subsequent runs.
2. **For Virtual Screening (Broad Institute Data):**
You must parse the raw `.txt` files first. Place the Broad Institute dataset files (`repo-sample-annotation-20240610.txt` and `repo-drug-annotation-20200324.txt`) in the `./data/` folder, then run:
```bash
python prepare_broad_repurposing_data.py

```


*Output: Generates `broad_screening_ready.csv`, which is required for Step 3.4.*

### Step 3.2: Model Training from Scratch
To train the model on the TDC leaderboard tasks using our 5-run, 5-fold cross-validation scheme:

```bash
python run_tdc_leaderboard.py --task bbb_martins --epochs 60 --batch_size 32
--task: Specify the task name (e.g., bbb_martins, caco2_wang, lipophilicity_astrazeneca).
```
Weights for each fold will be saved automatically in the ./result/<task_name>/ directory (e.g., best_fold1.pt).

The training pipeline automatically caches the processed dataset as cached_admet_22_with_fp.pt in the ./data/ directory after the first run. If you encounter issues with data downloading or preprocessing, you can download the pre-packaged dataset cache and detailed dataset descriptions from our Google Drive repository: [GNN-ASE Dataset & Weights](https://drive.google.com/drive/folders/1MVYp9lC_13_B_eZ4yaoT3lbyhJtxB1ae?usp=drive_link). This folder contains all TDC benchmark datasets used in our experiments, pre-processed and ready for training.

### Step 3.3: Direct Evaluation using Pre-trained Weights (Fast Track)
For reviewers or researchers wishing to bypass the computationally expensive training process, pre-trained weights can be evaluated directly.

Ensure your trained weights are placed in the correct directory (e.g., ./result/bbb_martins/best_fold1.pt). We provide a dedicated script to load these weights and predict on any custom .csv file containing a smiles column:

```bash
python test_model.py
```
(Note: Modify the TEST_DATA_CSV, MODEL_WEIGHT, and TASK variables inside test_model.py to point to your specific files).

To skip training entirely, you can download the pre-trained model weights for all TDC benchmark tasks from our Google Drive repository: [GNN-ASE Dataset & Weights](https://drive.google.com/drive/folders/1MVYp9lC_13_B_eZ4yaoT3lbyhJtxB1ae?usp=drive_link). Place the downloaded .pt files into the corresponding ./result/<task_name>/ directories (e.g., ./result/bbb_martins/best_fold1.pt), and then run test_model.py or any of the experiment scripts directly.

### Step 3.4: High-Throughput CNS Virtual Screening

Once the data is prepared (Step 3.1) and the weights for `bbb_martins` and `pgp_broccatelli` are available in the `./result/` folder, execute the Central Nervous System (CNS) virtual screening:

```bash
python cns_screen.py

```

This script computes the delta energy manifold trajectory alongside traditional classification thresholds to identify viable CNS candidates.
*Output: `cns_manifold_screening.csv`.*

---

## 4. Reproducing Manuscript Figures (Experiments)

We provide standalone scripts to reproduce every analytical figure presented in the manuscript. **All of these scripts bypass training and directly read the pre-trained weights from the `./result/` directory.**

1. **Surrogate Calibration & Mechanism Alignment:**
```bash
python experiment_calibration.py

```


*Output:* `experiment_surrogate_calibration_merged.png` (Compares calibrated predictions and RDKit baselines).
2. **Thermodynamic Information Flow (Sankey Diagram):**
```bash
python experiment_sankey.py

```


*Output:* Interactive `.html` and high-resolution `.png` Sankey diagrams mapping physical anchors to latent thermodynamic features.
3. **Biological Boundary Constraints (Case A/B):**
```bash
python experiment_bio.py

```


*Output:* Generates scatter plots (`experiment_bio_A/B_scatter.png`) and statistical text boxes analyzing constraint violations.
4. **Environment Affinity Visualization:**
```bash
python experiment_env_visualization.py

```


*Output:* Generates radar charts and split-violin plots demonstrating learned affinities across macroscopic environments (e.g., Water, Lipid, Blood).
5. **Interpretability & Toxicophore Recovery:**
```bash
python experiment_explaination.py

```


*Output:* `experiment_attention_cross_system.png` mapping Atom-level AUROC and deletion test curves.
6. **Candidate Mechanism Mapping:**
```bash
python experiment_radar_visualization.py

```


*Output:* Generates separated mechanism component charts for specific target candidates (e.g., Dyphylline vs. FK-33-824).

---

## License & Citation

If you utilize GNN-ASE / MFEF or parts of this codebase in your research, please cite our Nature Communications publication appropriately. For any queries relating to execution, data processing, or hyperparameter details, please open an issue in the repository.

```

```# GNN-ASE
