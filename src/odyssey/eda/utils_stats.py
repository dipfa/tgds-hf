from typing import Dict, List

import numpy as np
import pandas as pd

def _calc_encounter_gap(df_seq, encounters):
    # Find encounter ids
    df_seq['encounter_id_first'] = df_seq['encounter_ids'].apply(lambda row: row[0])
    df_seq['encounter_id_last'] = df_seq['encounter_ids'].apply(lambda row: row[-1])

    # Add matching time
    df_seq['starts'] = encounters[encounters['encounter_ids'].isin(df_seq['encounter_id_first'])].reset_index(drop=True)['starts']
    df_seq['ends'] = encounters[encounters['encounter_ids'].isin(df_seq['encounter_id_last'])].reset_index(drop=True)['ends']

    # Calc duration
    df_seq['duration'] = (pd.to_datetime(df_seq['ends']) - pd.to_datetime(df_seq['starts'])).dt.days
    df_seq['duration_year'] = df_seq['duration'] // 365

    return df_seq

def _get_iqr(df, feature):
    return f"{df[feature].median():.0f} ({np.quantile(df[feature], 0.25):.0f}, {np.quantile(df[feature], 0.75):.0f})"

def _get_meanstd(df, feature):
    return f"{df[feature].mean():.1f}$\pm${df[feature].std():.1f}"

def _extract_info(df, col, max_len=512):
    feat_col = f'{col}_tokens' if max_len is None else f'{col}_tokens_{max_len}'
    df[f'{col}_start'] = df[feat_col].apply(lambda f: f[1])
    df[f'{col}_end']  = df[feat_col].apply(lambda f: f[np.nonzero(f)[0][-1]])
    df[f'{col}_delta'] = df[f'{col}_end'] - df[f'{col}_start']
    return df

def _add_hospital_info(df: pd.DataFrame, hosp_strat: pd.DataFrame):
    """Helper function to add hospital info to patient sequence for a given visit (activity_id).

    Args:
        df_seq: Patient sequence data.
        hosp_strat: Hospital-specific stratification for given patient-activity pair.

    Returns:
        Patient sequences with added hospital info.
    """
    # Use last encounter id to determine hospital
    df['activity_id'] = df['encounter_ids'].apply(lambda x: x[-1]) 

    df = df.merge(hosp_strat, on=['patient_id', 'activity_id'])

    return df

def _stratify_by_hopsitals(df_seqs: pd.DataFrame, hosp_info: Dict[str, List[str]]) -> Dict[str, pd.DataFrame]:
    # 1. Cross-hospital validation
    df_seq_strats_cross = {
        'all': df_seqs
    }

    #   Internal hospitals
    df_seq_strats_cross['internal'] = {
        data: df[df['hospital'].isin(hosp_info['cross']['internal'])]
        for data, df in df_seqs.items()
    }

    #   Internal-cross hospitals (unseen)
    for i, hospitals in enumerate(hosp_info['cross']['cross'], start=1):
        df_seq_strats_cross[f'cross_{i}'] = {
            data: df[df['hospital'].isin(hospitals)]
            for data, df in df_seqs.items()
        }

    # 2. Single-hospital validation
    df_seq_strats_single = {
        'all': df_seqs
    }

    # NB: standardize hospital names for key
    hosp_map = hosp_info['map']
    hospitals = sorted(hosp_map, key=hosp_map.get)
    
    for hosp in hospitals:
        df_seq_strats_single[hosp_map[hosp]] = {
            data: df[df['hospital']==hosp]
            for data, df in df_seqs.items()
        }

    dict_df_seq_strats = {}
    dict_df_seq_strats['cross'] = df_seq_strats_cross
    dict_df_seq_strats['single'] = df_seq_strats_single

    return dict_df_seq_strats
