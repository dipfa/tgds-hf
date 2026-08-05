import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from odyssey.data.cdw.utils_format import stack_feature, fill_missing_patients

def _get_aggregated_values(group):
    # Create a DataFrame with all metrics
    metrics_df = pd.DataFrame({
        'patient_id': group['patient_id'].iloc[0],
        'codes': group['codes'].iloc[0],
        'values': [np.round(group['values'].mean(), 2)],
        'dates': [pd.to_datetime(group['dates']).mean().strftime('%Y-%m-%dT%H:%M:%S')],
        'encounter_ids': group['encounter_ids'].iloc[0],
        'custom_start': group['custom_period'].iloc[0],
        'type': ['mean']
    })
    
    return metrics_df

def _summarize_features(feature_chunk: pd.DataFrame, encounters_chunk: pd.DataFrame, win=3):
    """Summarize the 
    
    win: window size in days for which measurements will be summarized.
    """ 
    df_feat_encounters = feature_chunk
    ehr_encounters = encounters_chunk
    
    features_all = []
    # For each patient that has a feature measurement
    for pat_id in df_feat_encounters['patient_id'].unique():
        ehr_encounters_pat = ehr_encounters[ehr_encounters['patient_id']==pat_id] # encounters info of patient
        df_feat_pat = df_feat_encounters[df_feat_encounters['patient_id']==pat_id] # feature info of patient

        enc_ids = ehr_encounters_pat.encounter_ids.iloc[0] # get corresponding encounter ids
        # NOTE: Not every counter has to have feature measurements, hence, feat_enc_ids can be a subset of enc_ids
        feat_enc_ids = df_feat_pat['encounter_ids'].unique() # get corresponding encounter ids with feature measurements
        
        # For each feature value linked to encounter id
        features_enc = []
        for feat_enc_id in feat_enc_ids:
            df_feat_pat_enc = df_feat_pat[df_feat_pat['encounter_ids']==feat_enc_id] # patient feature at encounter id
            df_feat = df_feat_pat_enc.copy()
            start_time = ehr_encounters_pat.starts.iloc[0][enc_ids.index(feat_enc_id)] # fetch start time as admission

            # Summarize feature values within shifting >win< days 
            df_feat['custom_period'] = ((pd.to_datetime(df_feat['dates']) - pd.to_datetime(start_time)).dt.days // win) + 1

            # Apply the function to each group
            result = df_feat.groupby(['codes', 'custom_period']).apply(_get_aggregated_values).reset_index(drop=True)

            # Drop duplicate values within each week
            feat_enc = result.drop_duplicates(subset=['codes', 'custom_start', 'values'])
            feat_enc = feat_enc.drop(['custom_start', 'type'], axis=1)

            features_enc.append(feat_enc)

        df_features_enc = pd.concat(features_enc)
        features_all.append(df_features_enc)
    df_features_all = pd.concat(features_all)
    
    return df_features_all

def parallelize_summarization(parameters, n_cpus):
    # Create a pool with exactly N_processes processes
    pool = Pool(processes=n_cpus)

    # Use the pool to map the process_patient function to each patient_id
    results = pool.starmap(_summarize_features, parameters)
    
    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    # Combine all results into a single DataFrame
    final_df = pd.concat(results, ignore_index=True)
    final_df = final_df.sort_values(by=['patient_id', 'dates'])
    
    return final_df

def downsample_ehr_concept(ehr_data, ehr_encounters, feat_name, win, n_cpus):
    ehr_data = ehr_data[ehr_data[f'{feat_name}_dates'].apply(lambda x: len(x) > 0)]
    df_feat_encounters = ehr_data.explode(column=list(ehr_data.columns[2:]))

    df_feat_encounters = df_feat_encounters.rename(columns = {
        f'{feat_name}_codes': 'codes',
        f'{feat_name}_dates': 'dates',
        f'{feat_name}_values': 'values'
    })

    patient_id_chunks = np.array_split(ehr_encounters['patient_id'], n_cpus)

    df_feat_encounters_chunks = [df_feat_encounters[df_feat_encounters['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks]
    df_encounters_chunks = [ehr_encounters[ehr_encounters['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks]
    win_chunks = [win] * len(df_encounters_chunks)
    parameters = zip(df_feat_encounters_chunks, df_encounters_chunks, win_chunks)

    t0 = time.time()
    df_encounters_filtered = parallelize_summarization(parameters, n_cpus) # summarize data given rolling window
    t1 = time.time()
    print(f"Downsampling time {feat_name}: {t1-t0:.2f} secs.") 

    ehr_data_filt = stack_feature(df_encounters_filtered, feat_name=feat_name)
    ehr_data_filt = fill_missing_patients(ehr_encounters, ehr_data_filt) # Add missing patient
    
    return ehr_data_filt

def filter_feat_encounters_ids(df_feat, feat_name, encounter_ids):
    df_feat_exp = df_feat.explode(list(df_feat.columns[2:]))
    df_feat_exp_filt = df_feat_exp[df_feat_exp['encounter_ids'].isin(encounter_ids)]
    
    df_feat_filt = df_feat_exp_filt.groupby("patient_id").agg({
        "length": list,
        f"{feat_name}_codes": list,
        f"{feat_name}_values": list,
        f"{feat_name}_dates": list,
        "encounter_ids": list
    }).reset_index()
    df_feat_filt['length'] = df_feat_filt['length'].apply(lambda x: x[0])
    
    return df_feat_filt
