# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
from collections import OrderedDict
import warnings
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
import matplotlib.pyplot as plt

# Suppress repetitive RDKit warnings
RDLogger.DisableLog("rdApp.error")

TASKS = [
    "hia_hou", "lipophilicity_astrazeneca", "caco2_wang",
    "pgp_broccatelli", "bbb_martins",
    "cyp3a4_substrate_carbonmangels", "herg", "ames", "dili",
    "cyp2c9_veith", "cyp2d6_veith", "cyp3a4_veith",
    "cyp2c9_substrate_carbonmangels", "cyp2d6_substrate_carbonmangels",
    "solubility_aqsoldb", "ppbr_az", "ld50_zhu",
    "vdss_lombardo", "half_life_obach",
    "clearance_hepatocyte_az", "clearance_microsome_az",
    "bioavailability_ma",
]
SEEDS = (1, 2, 3, 4, 5)


def canonical(s):
    mol = Chem.MolFromSmiles(str(s))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {s!r}")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def validate_frame(df, label):
    # Deliberately identical to run_mole_multitask_ase.py
    if not {"Drug", "Y"}.issubset(df):
        raise ValueError(f"{label} needs TDC Drug,Y columns: {list(df.columns)}")

    clean = df[["Drug", "Y"]].dropna().reset_index(drop=True).copy()
    clean["Drug"] = clean["Drug"].astype(str)
    clean["Y"] = pd.to_numeric(clean["Y"], errors="raise")

    invalid = [s for s in clean["Drug"] if Chem.MolFromSmiles(s) is None]
    if invalid:
        raise ValueError(f"{label}: invalid SMILES e.g. {invalid[:3]}")
    if len(clean) < 2:
        raise ValueError(f"{label}: need >=2 molecules")

    return clean


def local_scaffold_split(df, seed, train_fraction=.8):
    # Exact local fallback used by run_mole_multitask_ase.py
    scaffolds = {}
    for idx, smi in enumerate(df["Drug"]):
        mol = Chem.MolFromSmiles(smi)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.setdefault(scaffold, []).append(idx)

    groups = sorted(scaffolds.values(), key=len, reverse=True)
    np.random.RandomState(int(seed)).shuffle(groups)
    limit = int(len(df) * train_fraction)
    train_idx, valid_idx = [], []

    for group in groups:
        (train_idx if len(train_idx) + len(group) <= limit else valid_idx).extend(group)

    if not train_idx or not valid_idx:
        inds = np.random.RandomState(seed).permutation(len(df))
        cut = max(1, min(len(df) - 1, limit))
        train_idx, valid_idx = inds[:cut].tolist(), inds[cut:].tolist()
        print("    Note: Scaffold split was degenerate; used random fallback.")

    return (df.iloc[train_idx].reset_index(drop=True),
            df.iloc[valid_idx].reset_index(drop=True))


def get_train_valid(df, seed, name):
    try:
        from tdc.utils.load import create_scaffold_split
        train_idx, valid_idx, _ = create_scaffold_split(
            df, seed=seed, frac=[0.8, 0.2, 0.0], smiles_col="Drug"
        )
        return (df.iloc[train_idx].reset_index(drop=True),
                df.iloc[valid_idx].reset_index(drop=True))
    except ImportError:
        print(f"    TDC create_scaffold_split unavailable; local scaffold split for {name}.")
        return local_scaffold_split(df, seed)


def load_benchmark(root, task):
    folder = Path(root) / task
    p_train, p_test = folder / "train_val.csv", folder / "test.csv"

    if not p_train.is_file() or not p_test.is_file():
        raise FileNotFoundError(f"Missing TDC local benchmark: {p_train} or {p_test}")

    return (validate_frame(pd.read_csv(p_train), f"{task}/train_val"),
            validate_frame(pd.read_csv(p_test), f"{task}/test"))


def ids(df):
    return set(df["Drug"].map(canonical))


def collect(tdc_root, output_dir, seeds=SEEDS):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    audits = []
    membership = OrderedDict()
    seed_rows = []

    print("=" * 85)
    print("TDC ADMET Dataset Statistics & Audits")
    print("=" * 85)
    print(f"{'Task':<37} | {'Records':>8} | {'Unique':>8} | {'Overlap':>8}")
    print("-" * 85)

    for task in TASKS:
        tv, te = load_benchmark(tdc_root, task)
        tv_set, te_set = ids(tv), ids(te)
        all_set = tv_set | te_set
        membership[task] = all_set

        # Independent of scaffold seed: same train_val pool and fixed test.
        row = {
            "task": task,
            "train_val_records": len(tv),
            "test_records": len(te),
            "total_records": len(tv) + len(te),
            "train_val_unique_canonical": len(tv_set),
            "test_unique_canonical": len(te_set),
            "total_unique_canonical": len(all_set),
            "duplicate_records_within_train_val": len(tv) - len(tv_set),
            "duplicate_records_within_test": len(te) - len(te_set),
            "train_val_test_molecule_overlap": len(tv_set & te_set),
        }
        rows.append(row)

        for seed in seeds:
            tr, va = get_train_valid(tv, int(seed), task)
            tr_set, va_set = ids(tr), ids(va)

            assert len(tr) + len(va) == len(tv), f"Split does not partition train_val for {task}, seed {seed}"
            assert (tr_set | va_set) == tv_set, f"Split molecule membership changed for {task}, seed {seed}"

            split_row = {
                "task": task,
                "seed": int(seed),
                "train_records": len(tr),
                "valid_records": len(va),
                "test_records": len(te),
                "total_records": len(tv) + len(te),
                "train_unique_canonical": len(tr_set),
                "valid_unique_canonical": len(va_set),
                "test_unique_canonical": len(te_set),
                "train_valid_molecule_overlap": len(tr_set & va_set),
                "train_test_molecule_overlap": len(tr_set & te_set),
                "valid_test_molecule_overlap": len(va_set & te_set),
            }
            audits.append(split_row)
            seed_rows.append(split_row.copy())

        print(
            f"{task:<37} | {row['total_records']:>8} | {row['total_unique_canonical']:>8} | {row['train_val_test_molecule_overlap']:>8}")

    print("=" * 85)

    inventory = pd.DataFrame(rows)
    split = pd.DataFrame(seed_rows)
    audit = pd.DataFrame(audits)

    molecule_ids = sorted(set().union(*membership.values()))
    matrix = pd.DataFrame(index=pd.Index(molecule_ids, name="canon_smiles"))
    for task in TASKS:
        matrix[task] = matrix.index.isin(membership[task])

    # Central integrity check: same membership backs figure and SI's unique counts.
    for row in rows:
        assert int(matrix[row["task"]].sum()) == row["total_unique_canonical"]

    inventory.to_csv(output_dir / "SI_dataset_inventory.csv", index=False)
    split.to_csv(output_dir / "SI_seed_specific_splits.csv", index=False)
    audit.to_csv(output_dir / "cross_partition_overlap_audit.csv", index=False)
    matrix.to_csv(output_dir / "task_membership.csv.gz", compression="gzip")

    # Choose one fixed seed for the printed Train/Valid/Test table;
    # retain all five seeds in the companion table.
    seed_one = split[split["seed"] == int(seeds[0])]
    summary = seed_one.merge(
        inventory[["task", "train_val_records", "total_unique_canonical"]],
        on="task", validate="one_to_one"
    )
    summary = summary[[
        "task", "seed", "train_records", "valid_records", "test_records",
        "total_records", "total_unique_canonical",
        "train_valid_molecule_overlap", "train_test_molecule_overlap",
        "valid_test_molecule_overlap"
    ]]
    summary.to_csv(output_dir / "SI_table_seed1.csv", index=False)

    metadata = {
        "source": "<tdc_root>/<task>/train_val.csv and test.csv",
        "validation": "dropna(Drug,Y); numeric Y; invalid SMILES cause failure",
        "scaffold_split": "create_scaffold_split frac=[0.8,0.2,0.0] per seed",
        "seeds": list(map(int, seeds)),
        "displayed_seed_for_TrainValidTest": int(seeds[0]),
        "counting_units": {
            "SI_records": "labeled records after validate_frame, no deduplication",
            "UpSet": "unique RDKit canonical isomeric SMILES per task"
        },
        "total_records_over_22_tasks": int(inventory["total_records"].sum()),
        "sum_unique_task_memberships": int(inventory["total_unique_canonical"].sum()),
        "unique_canonical_molecules_across_tasks": len(matrix),
        "plot_min_intersection_size": 30
    }

    (output_dir / "statistics_method.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return inventory, split, matrix


def resolve_tdc_root(explicit=None):
    """Find the local train_val.csv/test.csv layout from the script directory."""
    here = Path(__file__).resolve().parent
    candidates = ([Path(explicit).expanduser()] if explicit else [
        here / "data" / "admet_group",
        here / "admet_group",
        here.parent / "admet_group",
        Path.cwd() / "data" / "admet_group",
        Path.cwd() / "admet_group",
    ])

    for root in candidates:
        if (root / "hia_hou" / "train_val.csv").is_file() and (root / "hia_hou" / "test.csv").is_file():
            return root.resolve()

    tested = "\n".join(f"  {p}" for p in candidates)
    raise FileNotFoundError(
        "Cannot find local TDC splits. Expected <root>/<task>/train_val.csv "
        "and test.csv. Checked:\n" + tested +
        "\nPass --tdc-root /absolute/path/to/admet_group"
    )


def make_upset(membership, output_dir, with_text):
    try:
        from upsetplot import UpSet
    except ImportError as exc:
        raise ImportError("Missing 'upsetplot'. Run: pip install upsetplot") from exc

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 10,
        "figure.dpi": 250
    })

    indexed = membership[TASKS].astype(bool).set_index(TASKS)
    fig = plt.figure(figsize=(18, 10))
    obj = UpSet(
        indexed,
        subset_size="count",
        min_subset_size=30,
        sort_by="cardinality",
        sort_categories_by="cardinality",
        show_counts="%d" if with_text else None,
        facecolor="#4879B6",
        shading_color="#E8EFF7",
        other_dots_color="#CDD5DF",
        intersection_plot_elements=6,
        element_size=38
    )

    axes = obj.plot(fig=fig)
    if with_text:
        axes["intersections"].set_ylabel("Intersection size")
        axes["totals"].set_xlabel("Unique canonical molecules")
    else:
        # No text: leave all bars/dots, hide labels, counts, ticks and legend.
        for ax in fig.axes:
            ax.set_title("")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(length=0)
            for txt in ax.texts:
                txt.set_visible(False)

    name = "ADMET_UpSet_with_text.png" if with_text else "ADMET_UpSet_no_text.png"
    dest = Path(output_dir) / name
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {dest}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tdc-root", default=None)
    p.add_argument("--output-dir", default="mole_admet_statistics")
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()

    path = Path(args.output_dir) / "task_membership.csv.gz"
    if args.rebuild or not path.is_file():
        _, _, membership = collect(resolve_tdc_root(args.tdc_root), args.output_dir)
    else:
        membership = pd.read_csv(path, index_col="canon_smiles")
        membership = membership[TASKS].astype(bool)

    inventory = pd.read_csv(Path(args.output_dir) / "SI_dataset_inventory.csv")
    lookup = inventory.set_index("task")["total_unique_canonical"]

    for task in TASKS:
        assert int(membership[task].sum()) == int(lookup[task]), task

    make_upset(membership, args.output_dir, with_text=True)
    make_upset(membership, args.output_dir, with_text=False)


if __name__ == "__main__":
    main()