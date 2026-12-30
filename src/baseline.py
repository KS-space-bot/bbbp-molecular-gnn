from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.featurize import build_morgan_matrix, clean_bbbp_dataframe
from src.splitters import assert_no_scaffold_leakage, get_bemis_murcko_scaffold, scaffold_split_indices

def evaluate_binary_probs(y_true:np.ndarray,y_prob:np.ndarray)-> dict[str,float]:
    y_true=np.asarray(y_true)
    y_prob=np.asarray(y_prob)
    if np.unique(y_true).size<2:
        return {"roc_auc":float("nan"),"pr_auc":float("nan")}
    return {
        "roc_auc":float(roc_auc_score(y_true,y_prob)), #type:ignore 
        "pr_auc":float(average_precision_score(y_true,y_prob)),
    }
def run_random_forest_baseline(
    data_path:Path=Path("data/BBBP.csv"),
    radius:int=2,
    n_bits:int=2048,
    n_estimators:int=300,
    random_state:int=42,
    )-> dict[str,dict[str,float]]:
        df=pd.read_csv(data_path)
        cleaned_df,_=clean_bbbp_dataframe(df,drop_duplicates=False)
        
        smiles=cleaned_df["canonical_smiles"].tolist()
        y=cleaned_df["p_np"].to_numpy(dtype=np.int64)

        X=build_morgan_matrix(smiles,radius=radius,n_bits=n_bits)
        
        train_idx,val_idx,test_idx=scaffold_split_indices(smiles)
        scaffolds=[get_bemis_murcko_scaffold(s)for s in smiles]
        assert_no_scaffold_leakage(scaffolds,train_idx,val_idx,test_idx)

        X_train,y_train=X[train_idx],y[train_idx]
        X_val,y_val=X[val_idx],y[val_idx]
        X_test,y_test=X[test_idx],y[test_idx]

        clf=RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
        clf.fit(X_train,y_train)
        results={
            "train":evaluate_binary_probs(y_train,clf.predict_proba(X_train)[:,1]),
            "val":evaluate_binary_probs(y_val,clf.predict_proba(X_val)[:,1]),
            "test":evaluate_binary_probs(y_test,clf.predict_proba(X_test)[:,1]),
        }
        return results

def main()->None:
    metrics=run_random_forest_baseline()
    print("Random Forest(Morgan FP, Scaffold split):")
    for split,scores in metrics.items():
        print(
            f"{split:5s} | roc_auc={scores['roc_auc']:.4f} | pr_auc={scores['pr_auc']:.4f}"
        )

if __name__ == "__main__":
    main()

