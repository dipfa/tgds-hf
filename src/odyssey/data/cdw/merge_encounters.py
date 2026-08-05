import os
import time

import numpy as np
import pandas as pd

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_seq_data_path
from odyssey.utils.utils import parallel_apply

def merge_consecutive_encounters(df: pd.DataFrame, gap: int=1):
    """Merge the encounters to track the final end date."""
    # Initialize lists to track final results
    patient_ids = []
    final_starts = []
    final_ends = []
    final_encounter_ids = []
    final_sub_encounter_ids = []
    
    # Iterate through the dataframe
    i = 0  # Starting index
    while i < len(df):
        # Take the current row as the initial start and end
        patient_id = df.iloc[i]['patient_id']
        start = df.iloc[i]['starts']
        end = df.iloc[i]['ends']
        encounter_id = df.iloc[i]['encounter_ids']
        time_next_visit = df.iloc[i]['time_until_next_visit']
        
        # Initialize j to point to the current row
        j = i

        # Merge consecutive rows with diff <= gap (using the shifted logic)
        sub_encounter_ids = []
        while j + 1 < len(df) and df.iloc[j]['time_until_next_visit'] <= gap:
            j += 1  # Move to the next row
            sub_encounter_ids.append(df.iloc[j]['encounter_ids'])
        
        end = df.iloc[j]['ends']
        # Append the current encounter info
        patient_ids.append(patient_id)
        final_starts.append(start)
        final_ends.append(end)
        final_encounter_ids.append(encounter_id)
        final_sub_encounter_ids.append(sub_encounter_ids)

        # Move to the next unmerged visit (either the next one in line or the one after merged group)
        i = j + 1
    
    # Create a new DataFrame with the final start/end dates and encounter_ids
    result_df = pd.DataFrame({
        'patient_id': patient_ids,
        'encounter_ids': final_encounter_ids,
        'sub_encounter_ids': final_sub_encounter_ids,
        'starts': final_starts,
        'ends': final_ends,
    })
    result_df['days_duration'] = (pd.to_datetime(result_df['ends']) - pd.to_datetime(result_df['starts'])).dt.days
    
    return result_df

def calculate_days_since_first_visit(group):
    first_visit = group["starts"].iloc[0]
    group["days_since_first_visit"] = (group["starts"] - first_visit).dt.days
    
    return group

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()
    print(args)

    # Load data
    SEQ_DATA_DIR = get_seq_data_path(args)
    df_encounters_all = pd.read_parquet(os.path.join(SEQ_DATA_DIR, "files/encounters.parquet"))

    # ---------------------
    # 1. Merge encounters
    # ---------------------
    T0 = time.time()
    
    df_encounters_all_exp = df_encounters_all.explode(['encounter_ids', 'starts', 'ends'])
    # Add difference w.r.t. to next visit
    df_encounters_all_exp['starts_next'] = df_encounters_all_exp.groupby('patient_id')['starts'].shift(-1)
    df_encounters_all_exp['time_until_next_visit'] = (
        pd.to_datetime(df_encounters_all_exp['starts_next']) - pd.to_datetime(df_encounters_all_exp['ends'])
    ).dt.days
    
    patient_id_chunks = np.array_split(df_encounters_all_exp['patient_id'].unique(), args.cpus)
    df_encounters_chunks_exp = [df_encounters_all_exp[df_encounters_all_exp['patient_id'].isin(pat_chunk)] for pat_chunk in patient_id_chunks]
    
    t0 = time.time()
    encounters_adj = parallel_apply(df_encounters_chunks_exp, merge_consecutive_encounters, args.cpus, use_star=False)
    t1 = time.time()
    print(f"Execution time (encounter merge): {t1-t0:.2f} secs.")
    
    for t in ['starts', 'ends']:
        encounters_adj[t] = pd.to_datetime(encounters_adj[t])
    
    t0 = time.time()
    encounters_adj = encounters_adj.groupby("patient_id").apply(calculate_days_since_first_visit)
    t1 = time.time()
    print(f"Execution time (days since 1st visit): {t1-t0:.2f} secs.")

    # NB: This is different from `time_until_next_visit` as the sub encounters are now merged
    t0 = time.time()
    encounters_adj['days_until_next_visit'] = (
        encounters_adj.groupby('patient_id')['days_since_first_visit']
        .apply(lambda x: x.shift(-1) - x)
    )
    encounters_adj['days_until_next_visit'].fillna(0, inplace=True)
    encounters_adj['days_until_next_visit'] = encounters_adj['days_until_next_visit'].astype(int)
    t1 = time.time()
    print(f"Execution time (days until next visit): {t1-t0:.2f} secs.")
    
    encounters_adj.to_csv(os.path.join(SEQ_DATA_DIR, "files/encounters_merged.csv"), index=False)

    T1 = time.time()

    print(f">> Encounters processed! {T1-T0:.2f} secs.")
    