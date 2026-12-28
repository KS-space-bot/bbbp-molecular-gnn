from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def get_bemis_murcko_scaffold(smiles:str)->str:
    if not isinstance(smiles,str) or not smiles.strip():
        raise ValueError("Input SMILES must be a non empty string.")
    mol=Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError("Input SMILES cannot be parsed")
    scaffold_mol=MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold_mol is None or scaffold_mol.GetNumAtoms()==0:
        return ""
    return Chem.MolToSmiles(scaffold_mol,canonical=True)

def _choose_split_for_bucket(
    bucket_idxs:list[int],
    labels:Sequence[int] | None,
    splits: dict[str,list[int]],
    targets:dict[str,float],
    split_labels:dict[str,set[int]],
    )-> str:
        bucket_set={labels[i] for i in bucket_idxs} if labels is not None else set()
        best_name="train"
        best_score:float |None=None
        for name in ("train","val","test"):
            cur=len(splits[name])
            deficit=targets[name]-cur
            overshoot_penalty=max(0.0,(cur+len(bucket_idxs))-targets[name]) *2.0
            helps_missing_class=0.0
            if labels is not None and bucket_set:
                missing={0,1}-split_labels[name]
                if missing & bucket_set:
                    helps_missing_class=0.25*targets[name]
            score=deficit+helps_missing_class-overshoot_penalty 
            if best_score is None or score > best_score:
                best_score=score
                best_name=name
        return best_name
                
def scaffold_split_indices(
    smiles_list:Sequence[str],
    frac_train:float=0.8,
    frac_val:float=0.1,
    frac_test:float=0.1,
    labels:Sequence[int] | None=None,
    )->tuple[list[int],list[int],list[int]]:
        if not abs((frac_train+frac_val+frac_test)-1.0)<1e-6:
            raise ValueError("Split fractions must sum up to 1.0")
        if labels is not None and len(labels)!=len(smiles_list):
            raise ValueError("All labels must have same length as smiles_list")
        buckets:dict[str,list[int]]=defaultdict(list)
        for idx,smi in enumerate(smiles_list):
            scaffold=get_bemis_murcko_scaffold(smi)
            buckets[scaffold].append(idx)
        ordered_groups=sorted(buckets.values(),key=lambda g:(-len(g),g[0]))
        
        n_total=len(smiles_list)
        targets={
            "train":n_total*frac_train,
            "val":n_total*frac_val,
            "test":n_total*frac_test,
        }
        splits:dict[str,list[int]]= {"train":[],"val":[],"test":[]}
        split_labels:dict[str,set[int]]={"train":set(),"val":set(),"test":set()}
        for idxs in ordered_groups:
            chosen=_choose_split_for_bucket(
                bucket_idxs=idxs,
                labels=labels,
                splits=splits,
                targets=targets,
                split_labels=split_labels,
            )
            splits[chosen].extend(idxs)
            if labels is not None:
                split_labels[chosen].update(labels[i]for i in idxs)
        train_idx=splits["train"]
        val_idx=splits["val"]
        test_idx=splits["test"]
        if len(train_idx)+len(val_idx)+len(test_idx)!=n_total:
            raise ValueError("Row count does not add up to n_total")
        return train_idx,val_idx,test_idx
def assert_no_scaffold_leakage(
    scaffolds:Sequence[str],
    train_idx:Sequence[int],
    val_idx:Sequence[int],
    test_idx:Sequence[int],
    )->None:
        train_s={scaffolds[i] for i in train_idx}
        val_s={scaffolds[i] for i in val_idx}
        test_s={scaffolds[i] for i in test_idx}
        assert train_s.isdisjoint(val_s), "Scaffold leakage between train and val"
        assert train_s.isdisjoint(test_s), "Scaffold leakage between train and test"
        assert val_s.isdisjoint(test_s), "Scaffold leakage between val and test"
                    
                
        