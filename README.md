# bbbp-molecular-gnn

Predicting Blood-Brain Barrier Permeability (BBBP) for small-molecule drugs using classical molecular fingerprint baselines and Graph Neural Networks (GNNs) evaluated under **Bemis-Murcko scaffold splitting**.

## Dataset
- **Source:** MoleculeNet `BBBP.csv` (`https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv`)
- **Raw shape:** 2,050 rows × 4 columns (`smiles`, `p_np`, etc.)
- **Target (`p_np`):** Binary (`1` = permeable, `0` = non-permeable); positive rate ≈ `0.7644` (class-imbalanced)
- **RDKit sanity check (Day 1):** 2,039 / 2,050 SMILES parse cleanly; 11 rows trigger valence/sanitization errors and are logged before filtering.

> Raw CSV files (`data/*.csv`) are excluded via `.gitignore`.

## Project Structure
```text
bbbp-molecular-gnn/
├── data/                   # Local dataset cache (ignored by Git)
├── src/
│   ├── __init__.py
│   ├── featurize.py        # SMILES validation, canonicalization, Morgan fingerprints
│   ├── splitters.py        # Bemis-Murcko scaffold split (80/10/10)
│   └── baseline.py         # Random Forest & XGBoost baselines
├── results/                # Saved metrics & ROC plots
├── requirements.txt
└── README.md
