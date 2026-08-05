import os 
import json 
from typing import Dict, List
from dataclasses import dataclass

import pandas as pd

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path

def load_vocabs(exp) -> Dict[str, Dict[str, List[str]]]:
    """Load the concept-specific vocabularies, defined by each dataset.
    
    Args:
        exp: Experiment settings.

    Returns:
        Combined concept-specific vocabulary corpus for given dataset.
    """
    # NB: Here, Vocab size excludes #special tokens, #ATT tokens, #BMI tokens (vocab size != tokenizer.get_vocab_size())
    vocabs_version = {}
    for traj in exp.trajectories:
        for variant in exp.variants:
            path = f"{exp.base_dir}/data/{exp.dataset}/{traj}/{variant}"

            with open(f"{path}/vocab/condition_vocab.json") as f:
                dx_vocab = json.load(f)

            with open(f"{path}/vocab/vital_vocab.json") as f:
                vital_vocab = json.load(f)

            with open(f"{path}/vocab/lab_vocab.json") as f:
                lab_vocab = json.load(f)

            with open(f"{path}/vocab/procedure_vocab.json") as f:
                proc_vocab = json.load(f)   

            with open(f"{path}/vocab/med_vocab.json") as f:
                med_vocab = json.load(f)
            
            vocabs = {
                'DX': dx_vocab,
                'VIT': vital_vocab,
                'LAB': lab_vocab,
                'MED': med_vocab,
                'PRO': proc_vocab,
            }

            vocabs_version[f"{traj}_{variant}"] = vocabs
            
    return vocabs_version

if __name__ == '__main__':
    # ------------------------------------------
    # 0. Preparation
    # ------------------------------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    @dataclass(frozen=True)
    class Experiment:
        base_dir: str = f"{args.root}/{args.project}"
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = ("initial", "recent")
        variants: tuple[str, ...] = (
            'seq_bin5_dx3', 'seq_bin10_dx3', 'seq_bin5_dx4', 'seq_bin10_dx4' 
        )

    exp = Experiment()

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    VOCAB_DIR = f"{OUTPUT_DIR}/stats/vocab" 
    os.makedirs(VOCAB_DIR, exist_ok=True)

    # ------------------------------------------
    # 1. Calculate vocabulary sizes
    # ------------------------------------------
    variant_vocabs = load_vocabs(exp)

    variant_vocab_sizes = {}
    for ver_name, ver in variant_vocabs.items():
        variant_vocab_sizes[ver_name] = {k: len(v) for k, v in ver.items()}

    concepts = list(variant_vocab_sizes[f"{exp.trajectories[0]}_{exp.variants[0]}"].keys())

    df_vocab_size = pd.DataFrame.from_dict(variant_vocab_sizes).T.reset_index()
    df_vocab_size.insert(1, 'Total', df_vocab_size[concepts].sum(axis=1))
    df_vocab_size.rename(columns={'index': 'Dataset'}, inplace=True)
    df_vocab_size.to_csv(os.path.join(VOCAB_DIR, 'vocab_size.csv'), index=False)

    print(">> EDA for vocabularies done!")
