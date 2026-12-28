from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def canonicalize_smiles(smiles: object)->str | None:   #Parse,sanitize and cononicalize
    if not isinstance(smiles,str):
        return None
    cleaned=smiles.strip()
    if not cleaned :
        return None
    mol=Chem.MolFromSmiles(cleaned)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol,canonical=True)
def clean_bbbp_dataframe(    #dataset cleanup
    df:pd.DataFrame,
    smiles_col:str="smiles",
    label_col:str="p_np",
    drop_duplicates:bool=False  #optional deduplication - set to false as default
    )-> tuple[pd.DataFrame,dict[str,int]]:
        #always copy and count the raw input
        # prevents inplace editing
        work=df.copy()
        raw_rows=len(work)

        #Canoncalize & drop invalid SMILES
        work["canonical_smiles"]=work[smiles_col].map(canonicalize_smiles)
        valid_mask=work["canonical_smiles"].notna()
        invalid_dropped=int((~valid_mask).sum())  # "~valid_maks"-->flips boolean
        work=work.loc[valid_mask].copy()

        #Duplicate & Conflict audit
        dup_mask=work.duplicated(subset=["canonical_smiles"],keep=False)  #marks every row involved in collision (does not count unique collisions, but counts all)
        duplicate_rows=int(dup_mask.sum())
        conflicting_groups=0
        if label_col in work.columns and duplicate_rows>0:
            nunique_per_smiles=work.groupby("canonical_smiles")[label_col].nunique()   #groups all same smiles strings and check the p_np column(check comment at the end for more detail)
            conflicting_groups=int((nunique_per_smiles>1).sum())             #if no of unique value of p_np >1 -->count how many distinct molecules (groups not rows) have conflicting labels

        #optional deduplication & reset
        duplicates_dropped=0
        if drop_duplicates:
            before_dedup=len(work)
            work=work.drop_duplicates(subset=["canonical_smiles"],keep="first").reset_index(drop=True)
            duplicates_dropped=before_dedup-len(work)
        work=work.reset_index(drop=True)
        stats={
            "raw_rows":raw_rows,
            "invalid_dropped":invalid_dropped,
            "valid_rows":len(work),
            "duplicate_rows":duplicate_rows,
            "conflicting_groups":conflicting_groups,
            "duplicates_dropped":duplicates_dropped,
        }
        return work,stats

def smiles_to_morgan_fp(
    smiles:str,
    radius:int=2,
    n_bits:int=2048,
    )-> np.ndarray:
        if not isinstance(smiles,str) or not smiles.strip():  #Validation   
            raise ValueError("Input SMILES must be a non-empty string.")
        mol=Chem.MolFromSmiles(smiles)  #Parse
        if mol is None:
            raise ValueError(f"Invalid SMILES cannot be parsed:{smiles!r}")
        fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=radius,fpSize=n_bits)
        fp=fpgen.GetFingerprintAsNumPy(mol)
        return fp.astype(np.uint8)      
def build_morgan_matrix(
    smiles_list:Iterable[str],
    radius:int=2,
    n_bits:int=2048,  #Compact and fast for now ,can change later as data increases 
    )->np.ndarray:
        rows=[smiles_to_morgan_fp(smi,radius=radius,n_bits=n_bits) for smi in smiles_list]
        if not rows:
            return np.empty((0,n_bits),dtype=np.uint8)
        matrix=np.vstack(rows)
        assert matrix.shape==(len(rows),n_bits),(
            f"Expected shape {(len(rows),n_bits)},got {matrix.shape}"
        )
        assert matrix.dtype==np.uint8,f"Expected dtype uint8, got {matrix.dtype}"
        return matrix
        
def main()->None:
    data_path=Path("data/BBBP.csv")
    if not data_path.exists():
        raise FileNotFoundError("Missing data/BBBP.csv file")
    df=pd.read_csv(data_path)
    cleaned_df,stats=clean_bbbp_dataframe(df,drop_duplicates=False)
    print("BBBP cleaning summary:")
    for key ,val in stats.items():
        print(f" {key}:{val}")
    print(f" clean_shape:   {cleaned_df.shape}")
    X_fp=build_morgan_matrix(cleaned_df["canonical_smiles"],radius=2,n_bits=2048)
    print(f"fp_shape:{X_fp.shape} | dtype:{X_fp.dtype} | mean_density:{X_fp.mean():.4f}")


if __name__ =="__main__":
    main()
