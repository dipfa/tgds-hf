import os
from pathlib import Path
import time
import shutil

import numpy as np
import pandas as pd

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_seq_data_path
from odyssey.data.seq._tokens import TokenConfig

def copy_vocab_excl(vocab_list: list, vocabs: dict, ct_name: str): 
    """Copy the vocabulary excluding the concept for ablation."""
    vocab_list_sub = [vc for vc in vocab_list if vc.name != vocabs[ct_name]]
    for src in vocab_list_sub:
        dest = Path(str(src).replace("/vocab/", f"/vocab_no{ct_name}/")) # Modify destination path
        dest.parent.mkdir(parents=True, exist_ok=True) # Ensure target directory exists
        shutil.copyfile(src, dest) # Copy file

def copy_vocab_incl(vocab_list: list, vocab_list_sub, ct_name: str): 
    """Copy the vocabulary including the concept for ablation."""
    vocab_list_sub = [vc for vc in vocab_list if vc.name in vocab_list_sub]
    for src in vocab_list_sub:
        dest = Path(str(src).replace("/vocab/", f"/vocab_{ct_name}/")) # Modify destination path
        dest.parent.mkdir(parents=True, exist_ok=True) # Ensure target directory exists
        shutil.copyfile(src, dest) # Copy file

def remove_concepts(df: pd.DataFrame, var_tokens: dict, token: int, max_len: int) -> pd.DataFrame:
    """Remove token id of concept from all encounters."""
    df_abl = df.copy()
    
    pat_data_lst = []
    # For each patient
    for idx, row in df_abl.iterrows():
        indices_hit = np.where(np.isin(row[f'type_tokens_{max_len}'], token))[0]
        indices_nohit = np.where(~np.isin(row[f'type_tokens_{max_len}'], token))[0]
    
        mask = np.ones(len(row[f'event_tokens_{max_len}']), dtype=bool)
        mask[indices_hit] = False 

        for vt in var_tokens:
            if vt in [f'event_tokens_{max_len}', f'elapsed_tokens_{max_len}']:
                row[vt] = row[vt][mask]
            else:
                arr = row[vt][indices_nohit] # apply masking
                row[vt] = np.pad(arr, (0, 512-len(arr)), mode='constant', constant_values=0) # apply padding
    
        row['token_length'] = len(row[f'type_tokens_{max_len}'])
        row['length'] = row['token_length'] - 4 * row['num_visits']

        pat_data_lst.append(row)

    df_abl = pd.DataFrame(pat_data_lst)

    return df_abl

def split_concepts(df: pd.DataFrame, var_tokens: dict, split_info: dict, token_map: dict, max_len: int) -> pd.DataFrame:
    """Split dataframe into two sets of indepent concepts across all encounters."""
    df_abl = df.copy()
    
    token_idx_a = [token_map[t] for t in split_info['split_a']]
    token_idx_b = [token_map[t] for t in split_info['split_b']]
    token_idx_ign = [token_map[t] for t in split_info['ignore']]

    pat_data_lst_a = []
    pat_data_lst_b = []
    # For each patient
    for _, row in df_abl.iterrows():
        indices_a = np.where(np.isin(row[f'type_tokens_{max_len}'], token_idx_a + token_idx_ign))[0]
        indices_b = np.where(np.isin(row[f'type_tokens_{max_len}'], token_idx_b + token_idx_ign))[0]

        indices_a_no_hit = np.where(~np.isin(row[f'type_tokens_{max_len}'], token_idx_a + token_idx_ign))[0]
        indices_b_no_hit = np.where(~np.isin(row[f'type_tokens_{max_len}'], token_idx_b + token_idx_ign))[0]
        
        mask_a = np.ones(len(row[f'event_tokens_{max_len}']), dtype=bool)
        mask_b = np.ones(len(row[f'event_tokens_{max_len}']), dtype=bool)
        mask_a[indices_a] = False # keep only a
        mask_b[indices_b] = False # keep only b

        row_b = row.copy()

        for vt in var_tokens:
            # We don't padd event_tokens and elapsed_tokens
            if vt in [f'event_tokens_{max_len}', f'elapsed_tokens_{max_len}']:
                row[vt] = row[vt][mask_a]
                row_b[vt] = row_b[vt][mask_b]
            else:
                arr = row[vt][indices_a_no_hit] # apply masking
                row[vt] = np.pad(arr, (0, max_len-len(arr)), mode='constant', constant_values=0) # apply padding
                arr_b = row_b[vt][indices_b_no_hit] # apply masking
                row_b[vt] = np.pad(arr_b, (0, max_len-len(arr_b)), mode='constant', constant_values=0) # apply padding
        
        row['token_length'] = len(row[f'type_tokens_{max_len}'])
        row['length'] = row['token_length'] - 4 * row['num_visits']

        row_b['token_length'] = len(row_b[f'type_tokens_{max_len}'])
        row_b['length'] = row_b['token_length'] - 4 * row_b['num_visits']
        
        pat_data_lst_a.append(row)
        pat_data_lst_b.append(row_b)

    df_abl_a = pd.DataFrame(pat_data_lst_a)
    df_abl_b = pd.DataFrame(pat_data_lst_b)

    return df_abl_b, df_abl_a # swap

def extract_concepts(df: pd.DataFrame, var_tokens: dict, tokens_keep: dict, token_map: dict, max_len: int) -> pd.DataFrame:
    """Extract a set of concepts from given df."""
    df_abl = df.copy()
    
    token_special = list(range(1, 5+1)) # preserve special tokens [CLS], [VS], [VE], [ATT], [REG]
    token_idx = [token_map[t] for t in tokens_keep]

    pat_data_lst = []
    # For each patient
    for _, row in df_abl.iterrows():
        indices = np.where(np.isin(row[f'type_tokens_{max_len}'], token_special + token_idx))[0]

        mask = np.zeros(len(row[f'event_tokens_{max_len}']), dtype=bool)
        mask[indices] = True # keep only

        for vt in var_tokens:
            # We don't padd event_tokens and elapsed_tokens
            if vt in [f'event_tokens_{max_len}', f'elapsed_tokens_{max_len}']:
                row[vt] = row[vt][mask]
            else:
                arr = row[vt][indices] # apply masking
                row[vt] = np.pad(arr, (0, max_len-len(arr)), mode='constant', constant_values=0) # apply padding
        
        row['token_length'] = len(row[f'type_tokens_{max_len}'])
        row['length'] = row['token_length'] - 4 * row['num_visits']

        pat_data_lst.append(row)

    df_abl = pd.DataFrame(pat_data_lst)

    return df_abl

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-remove", "--remove", dest='remove', action='store_true', help="If True, remove specfic concepts from sequence")
    parser.add_argument("-split", "--split", dest='split', action='store_true', help="If True, split sequence into two sequence of non-overlapping concepts")
    parser.add_argument("-extract", "--extract", dest='extract', action='store_true', help="If True, extract only specfic concepts from sequence")
    args = parser.parse_args()
    print(args)

    SEQ_DATA_DIR = get_seq_data_path(args)
    SEQ_DIR = os.path.join(SEQ_DATA_DIR, "parquet_files/patient_sequences")

    vocabs = {
        'cau': 'cause_vocab.json',
        'dx': 'condition_vocab.json',
        'vit': 'vital_vocab.json',
        'lab': 'lab_vocab.json',
        'proc': 'procedure_vocab.json',
        'med': 'med_vocab.json'
    }
    vocab_shared = ['bmi_vocab.json', 'common_conditions.json', 'rare_conditions.json']
    vocab_list = sorted(list(Path(f"{SEQ_DATA_DIR}/vocab").glob('*.json')))

    var_tokens_all = [
        'event_tokens',
        'type_tokens',
        'sex_tokens',
        'age_tokens',
        'bmi_tokens',
        'time_tokens',
        'visit_tokens',
        'position_tokens',
        'elapsed_tokens'
    ]

    token_cfg = TokenConfig()
    token_map = token_cfg.token_type_mapping
    
    concept_types = ['cau', 'dx', 'vit', 'lab', 'proc', 'med']

    # ---------------------
    # 1. Remove concepts from sequence
    # ---------------------
    if args.remove:
        t0 = time.time()

        df = pd.read_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}.parquet")
        var_tokens = [f"{vt}_{args.max_length}" for vt in var_tokens_all]
        
        # For each concept
        for ct in concept_types:
            token = token_map[ct] # fetch token

            df_abl = remove_concepts(df, var_tokens, token, args.max_length)
            df_abl.to_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}_no{ct}parquet")
        
            copy_vocab_excl(vocab_list, vocabs, ct)
            
        t1 = time.time()
        print(f">> Concepts removed ({t1-t0:.2f} secs)!")

    # ---------------------
    # 2. Split concepts from sequence
    # ---------------------
    if args.split:
        split_info = {
            'split_a': ['dx', 'vit', 'lab'], # concept only in split a
            'split_b': ['med'], # concept only in split b
            'ignore': ['cau', 'proc'] # concepts to ignore
        }
        sfx_name_a = "a"
        sfx_name_b = "b"

        t0 = time.time()
        df = pd.read_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}.parquet")
        var_tokens = [f"{vt}_{args.max_length}" for vt in var_tokens_all]
        
        df_abl_a, df_abl_b = split_concepts(df, var_tokens, split_info, token_map, args.max_length)

        df_abl_a.to_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}_{sfx_name_a}.parquet")
        df_abl_b.to_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}_{sfx_name_b}.parquet")

        # Copy vocabs
        vocab_info_split_a = [vocabs[t] for t in split_info['split_a']]
        vocab_info_split_b = [vocabs[t] for t in split_info['split_b']]
        copy_vocab_incl(vocab_list, vocab_info_split_a + vocab_shared, sfx_name_a)
        copy_vocab_incl(vocab_list, vocab_info_split_b + vocab_shared, sfx_name_b)

        t1 = time.time()
        print(f">> Concepts splitted ({t1-t0:.2f} secs)!")

    # ---------------------
    # 3. Extract concepts from sequence
    # ---------------------
    if args.extract:
        concepts_extraction = [
            {
                'sfx_name': 'ex1', # suffix of extraction set name
                'tokens_keep': ['dx'], # token types to keep
            },
            {
                'sfx_name': 'ex2',
                'tokens_keep': ['dx', 'vit'],
            },
            {
                'sfx_name': 'ex3',
                'tokens_keep': ['dx', 'lab'],
            },
            {
                'sfx_name': 'ex4',
                'tokens_keep': ['dx', 'proc'],
            },
            {
                'sfx_name': 'ex5',
                'tokens_keep': ['dx', 'med'],
            },
            {
                'sfx_name': 'ex6',
                'tokens_keep': ['dx', 'vit', 'lab'],
            },
            {
                'sfx_name': 'ex7',
                'tokens_keep': ['dx', 'vit', 'lab', 'med'],
            }
        ]

        t0 = time.time()
        df = pd.read_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}.parquet")
        var_tokens = [f"{vt}_{args.max_length}" for vt in var_tokens_all]

        for cncpt in concepts_extraction:
            sfx_name = cncpt['sfx_name']
            tokens_keep = cncpt['tokens_keep']
            vocab_info_ex = [vocabs[t] for t in cncpt['tokens_keep']]
            df_seq_ex = extract_concepts(df, var_tokens, tokens_keep, token_map, args.max_length)
            df_seq_ex.to_parquet(f"{SEQ_DIR}/patient_sequences_{args.max_length}_{sfx_name}.parquet")
            copy_vocab_incl(vocab_list, vocab_info_ex + vocab_shared, sfx_name)
        
        t1 = time.time()
        print(f">> Concepts extracted ({t1-t0:.2f} secs)!")
