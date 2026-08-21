import pandas as pd
import os


def prepare_broad_repurposing_data():
    print(">>> Start processing Broad Institute Drug Repurposing Hub data...")

    # 1. Read sample structure data (contains SMILES)
    # Note: TXT is tab-separated, need to handle comment lines (lines starting with !)
    sample_file = './data/repo-sample-annotation-20240610.txt'

    # Skip comment lines starting with !
    sample_df = pd.read_csv(sample_file, sep='\t', comment='!', dtype=str)
    print(f"-> Successfully read sample table: {len(sample_df)} records")

    # We only need drug name, SMILES, and pubchem_cid
    sample_sub = sample_df[['pert_iname', 'smiles', 'pubchem_cid']].copy()

    # Remove invalid rows without SMILES
    sample_sub = sample_sub.dropna(subset=['smiles'])

    # Deduplicate: The same drug may correspond to multiple batches, keep the first valid SMILES
    sample_sub = sample_sub.drop_duplicates(subset=['pert_iname'], keep='first')
    print(f"-> Number of unique compounds with valid SMILES: {len(sample_sub)}")

    # 2. Read drug annotation data (contains clinical phase, indication)
    drug_file = './data/repo-drug-annotation-20200324.txt'
    drug_df = pd.read_csv(drug_file, sep='\t', dtype=str)
    print(f"-> Successfully read drug annotation table: {len(drug_df)} records")

    # We need drug name, clinical phase, MOA, target, indication
    drug_sub = drug_df[['pert_iname', 'clinical_phase', 'moa', 'target', 'indication']].copy()
    drug_sub = drug_sub.drop_duplicates(subset=['pert_iname'], keep='first')

    # 3. Data merging (Inner Join)
    merged_df = pd.merge(sample_sub, drug_sub, on='pert_iname', how='inner')

    # Clean up formatting issues
    merged_df['smiles'] = merged_df['smiles'].str.replace('"', '').str.strip()

    # Discard extremely long or abnormal SMILES that cannot be parsed by RDKit (limit length to prevent OOM)
    merged_df = merged_df[merged_df['smiles'].str.len() < 200]
    merged_df = merged_df.reset_index(drop=True)

    print(
        f"-> Merging complete! Final number of valid molecules for high-throughput virtual screening: {len(merged_df)}")

    # Count the number of each clinical phase
    print("\n--- Clinical Phase Distribution ---")
    print(merged_df['clinical_phase'].value_counts())

    # Save results
    out_path = './data/broad_screening_ready.csv'
    merged_df.to_csv(out_path, index=False)
    print(f"\nData successfully saved to: {out_path}")


if __name__ == "__main__":
    prepare_broad_repurposing_data()
