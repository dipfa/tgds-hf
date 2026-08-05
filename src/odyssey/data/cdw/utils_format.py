import os
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

# === Prefix mapper ===
def map_proc_prefix(code):
    """Map prefix codes with number to same category.
    Example: AF{0, ..., 9} -> AFZ
    
    NB: In thoery, this is not ideal as codes like AFZ could exist, however, a special char
    is not desired. In pratice, the only code with a Z at 3rd position is ZSZ00.
    """
    if code[2].isdigit():
        return code[:2] + 'Z'
    return code

def map_med_prefix(df_meds, med_level, adm_mapping):
    pfx = df_meds['atc_code'].str[:med_level] + '_' +  df_meds['administration'].map(adm_mapping)
    return pfx

# === Formats ===
def format_patients(df_patients):
    df_patients['deceasedBoolean'] = df_patients['deceased_date'].apply(lambda x: 0 if pd.isna(x) else 1)
    df_patients = df_patients.rename(columns={
        'birth_date': 'birthDate',
        'deceased_date': 'deceasedDateTime'
    })

    base_cols = [
        'patient_id',
        'birthDate',
        'sex',
        'deceasedBoolean',
        'deceasedDateTime'
    ]

    extra_cols = [
        'diagnosis_id',
        'first_hf_diagnosis_date',
        'value',
        'hospital',
        'operation'
    ]

    cols = base_cols + [
        col for col in extra_cols
        if col in df_patients.columns
]

    ehr_inpatient = df_patients[cols]
    
    return ehr_inpatient

def format_causes(df_hos_visits: pd.DataFrame, df_cau: pd.DataFrame, cause_dict: dict):
    """Format the cause (reason for admission) for each encounter."""
    
    # Fetch cause mapper to standardise
    cause_mapper = {v: k for k, values in cause_dict.items() for v in values}
    
    # Consider only first cause
    df_causes_first = df_cau.drop_duplicates(subset=['patient_id', 'activity_id'], keep='first')
    # Find encounters w.o. cause
    df_causes_unknown = df_hos_visits[~(df_hos_visits['activity_id'].isin(df_cau['activity_id'].unique()))] 
    
    df_causes_unknown = df_causes_unknown.copy()
    df_causes_unknown['start_time'] = df_causes_unknown['start_datetime'].dt.strftime("%H:%M:%S")
    df_causes_unknown.rename(columns={
            'start_date': 'cause_date',
            'start_time': 'cause_time'
        },
        inplace=True
    )
    
    # Fill unkonwn causes with 'B'
    df_causes_unknown['cause_code'] = 'B' 
   
    df_causes_unknown = df_causes_unknown[['patient_id', 'activity_id', 'cause_date', 'cause_time', 'cause_code']]
    
    # Merge causes, replace codes with mapper
    df_causes = pd.concat([df_causes_first, df_causes_unknown], axis=0)
    
    # Replace causes with similar concepts with most frequent one
    df_causes['cause_code'] = df_causes['cause_code'].replace(cause_mapper)
    
    # Replace causes with standardised concepts as some cause codes are equal to Dx, proc or BMI
    sorted_unique_codes = sorted(df_causes['cause_code'].unique())
    standardized_codes = {code: f"CAU{str(index + 1).zfill(4)}" for index, code in enumerate(sorted_unique_codes)}
    df_causes_standardized = pd.DataFrame(standardized_codes.items(), columns=['cdw_code', 'cau_code'])
    df_causes['cause_code'] = df_causes['cause_code'].map(standardized_codes)
    
    # Sort df
    t0 = time.time()
    df_causes['starts'] = df_causes['cause_date'].dt.date.astype(str) + 'T' + df_causes['cause_time'].astype(str)
    t1 = time.time()
    print(f"CAU: TFX {t1-t0:.4f} secs.")
    df_causes = df_causes.sort_values(by=['patient_id', 'starts']).reset_index(drop=True)
    
    # Format EHR for causes
    causes = df_causes.groupby('patient_id').agg(list).reset_index()
    causes['length'] = causes['cause_code'].agg(len)

    causes.rename(columns={
        'activity_id': 'encounter_ids',
        'cause_code': 'cau_codes',
        'starts': 'cau_dates',
        }, inplace=True
    )

    causes = causes[['patient_id', 'length', 'cau_codes', 'cau_dates', 'encounter_ids']]
    
    return causes, df_causes_standardized

def format_conditions(df_dia_visits):
    # Group by 'patient_id' and 'activity_id' and aggregate 'diagnosis_pfx' into lists
    # Do not sort by activity_id to preserve already sorted order
    grouped = df_dia_visits.groupby(['patient_id', 'activity_id'], sort=False).agg({
        'diagnosis_pfx': lambda x: list(x)
    }).reset_index()

    # Group by 'patient_id' and convert to dictionary with 'activity_id' as keys
    ehr_conditions = grouped.groupby('patient_id').apply(
        lambda x: dict(zip(x['activity_id'], x['diagnosis_pfx']))
    ).reset_index(name='encounter_conditions')

    # Add length
    ehr_conditions['length'] = ehr_conditions['encounter_conditions'].apply(lambda row: sum(len(v) for v in row.values()))
    ehr_conditions = ehr_conditions[['patient_id', 'length', 'encounter_conditions']]

    return ehr_conditions

def format_encounters(df_hos_visits):
    # Iso format
    t0 = time.time()
    df_hos_visits['start_datetime'] = df_hos_visits['start_datetime'].dt.strftime("%Y-%m-%dT%H:%M:%S")
    df_hos_visits['end_datetime'] = df_hos_visits['end_datetime'].dt.strftime("%Y-%m-%dT%H:%M:%S")
    t1 = time.time()
    print(f"ENC: TFX {t1-t0:.4f} secs.")
    
    # Append patients to list
    df_hos_starts = df_hos_visits.groupby('patient_id')['start_datetime'].apply(list).reset_index(name='starts')
    df_hos_ends = df_hos_visits.groupby('patient_id')['end_datetime'].apply(list).reset_index(name='ends')
    df_hos_ids = df_hos_visits.groupby('patient_id')['activity_id'].apply(list).reset_index(name='encounter_ids')
    df_hos_len = df_hos_visits.groupby('patient_id')['activity_id'].size().reset_index(name='length')

    # Add info to length
    ehr_encounters = df_hos_len.copy()
    ehr_encounters['encounter_ids'] = df_hos_ids['encounter_ids']
    ehr_encounters['starts'] = df_hos_starts['starts']
    ehr_encounters['ends'] = df_hos_ends['ends']

    return ehr_encounters
    
def format_diagnoses(df_dia_visits, code_col):
    t0 = time.time()
    df_dia_visits['dates'] = df_dia_visits['diagnosis_date'].dt.date.astype(str) + 'T' + df_dia_visits['diagnosis_time'].astype(str)
    t1 = time.time()
    print(f"DX: TFX {t1-t0:.4f} secs.")
    
    df_dia_visits_agg = df_dia_visits.groupby(['patient_id']).agg({
        code_col: list,
        'dates': list,
        'activity_id': list,
    }).reset_index()

    ehr_diagnoses = df_dia_visits_agg.rename(columns={
        code_col: 'dx_codes',
        'dates': 'dx_dates',
        'activity_id': 'encounter_ids'
    })

    # Compute the length of codes
    ehr_diagnoses['length'] = ehr_diagnoses['dx_codes'].apply(len)

    # Insert the 'length' column as the second column for format consistenct
    ehr_diagnoses.insert(1, 'length', ehr_diagnoses.pop('length'))

    return ehr_diagnoses

def format_procedures(df_proc, ehr_encounters, code_col):
    t0 = time.time()
    df_proc['dates'] = df_proc['procedure_date'].dt.date.astype(str) + 'T' + df_proc['procedure_time'].astype(str)
    t1 = time.time()
    print(f"PROC: TFX {t1-t0:.4f} secs.")
    
    # Merge procedures with encounters
    encounters = ehr_encounters.explode(['encounter_ids', 'starts', 'ends'])
    encounters = encounters.rename(columns={'encounter_ids': 'activity_id'})
    df_proc_encounters = df_proc.merge(encounters, on=['patient_id', 'activity_id'])

    df_proc_agg = df_proc_encounters.groupby(['patient_id']).agg({
        code_col: list,
        'dates': list,
        'activity_id': list,
    }).reset_index()

    ehr_procedures = df_proc_agg.rename(columns={
        code_col: 'proc_codes',
        'dates': 'proc_dates',
        'activity_id': 'encounter_ids'
    })

    # Compute the length of codes
    ehr_procedures['length'] = ehr_procedures[f'proc_codes'].apply(len)

    # Insert the 'length' column as the second column for format consistenct
    ehr_procedures.insert(1, 'length', ehr_procedures.pop('length'))

    # Add procedures for missing patients
    ehr_procedures = fill_missing_patients(ehr_encounters, ehr_procedures) # Add procedure values ([]) for missing patients

    return ehr_procedures

def format_features(df_feats, ehr_encounters, feat_dict, n_cpus):
    """Medications have no activity id and need to be linked like vitals/labs."""
    patient_id_chunks = np.array_split(ehr_encounters['patient_id'], n_cpus)

    df_feats_chunks = [df_feats[df_feats['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks]
    df_encounters_chunks = [ehr_encounters[ehr_encounters['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks]

    feat_name = feat_dict['name']
    feat_dict.pop('name')
    
    parameters = zip(df_feats_chunks, df_encounters_chunks)
    df_feat_encounters = _parallelize_encounter_matching(_find_encounter_id_to_measurement, parameters, n_cpus=n_cpus)

    df_feat_encounters = df_feat_encounters.copy()
    df_feat_encounters.rename(columns=feat_dict, inplace=True)

    ehr_feats = stack_feature(df_feat_encounters, feat_name)
    
    # Fill missing patients with Add empty values ([])
    ehr_feats = fill_missing_patients(ehr_encounters, ehr_feats)
    
    return ehr_feats

def format_bmis(df_bmi, ehr_inpatient, ehr_encounters, BMI_ranges, n_cpus):
    """NOTE: This BMI version only matches a single BMI measurements to encounters (similar to an age embedding)
    # This version does not account for multi BMI measurements like lab measurements even though the df format is like lab.
    """
    BMI_lower = BMI_ranges['lower']
    BMI_upper = BMI_ranges['upper']
    df_bmi = df_bmi.merge(ehr_inpatient[['patient_id', 'sex']], on='patient_id')
    t0 = time.time()
    df_bmi = fill_height(df_bmi)
    df_bmi = df_bmi[(df_bmi['BMI'] >= BMI_lower) & (df_bmi['BMI'] <= BMI_upper)] # remove outliers
    t1 = time.time()
    print(f"Execution time BMI height filling: {t1-t0:.2f} secs.")

    # Calculate median BMI for male and female
    median_BMI = df_bmi.groupby('sex')['BMI'].median().to_dict()

    pat_id_chunks =  np.array_split(ehr_encounters['patient_id'].unique(), n_cpus)
    df_bmi_chunks = [df_bmi[df_bmi['patient_id'].isin(c)] for c in pat_id_chunks]
    encounter_chunks = [ehr_encounters[ehr_encounters['patient_id'].isin(c)] for c in pat_id_chunks]
    inpatient_chunks = [ehr_inpatient[ehr_inpatient['patient_id'].isin(c)] for c in pat_id_chunks]

    t0 = time.time()
    parameters = zip(df_bmi_chunks, encounter_chunks, inpatient_chunks, [median_BMI]*len(encounter_chunks))
    ehr_BMIs = _parallelize_encounter_matching(match_bmi, parameters, n_cpus=n_cpus)
    t1 = time.time()
    print(f"Execution time BMI: {t1-t0:.2f} secs.") 

    return ehr_BMIs

# === Helper ===
def _find_encounter_id_to_measurement(feature_chunk, encounters_chunk):
    """Find the matching encounter for each measurement event."""
    lst_features_pat = []
    for pat_id in encounters_chunk['patient_id'].unique():
    
        encounters_pat = encounters_chunk[encounters_chunk['patient_id'] == pat_id]
        feature_pat = feature_chunk[feature_chunk['patient_id'] == pat_id]

        # Explode encounter_ids, starts, and ends
        encounters_pat = encounters_pat.explode(['encounter_ids', 'starts', 'ends'])
        feature_pat = feature_pat.copy()
        feature_pat['encounter_ids'] = None

        # For each encounter, find matching measurements
        for _, row in encounters_pat.iterrows():
            mask = (feature_pat['measure_datetime'] >= row['starts']) & (feature_pat['measure_datetime'] <= row['ends'])
            feature_pat.loc[mask, 'encounter_ids'] = row['encounter_ids']

        # Drop rows where encounter_ids is still None (no match)
        feature_pat = feature_pat.dropna(subset=['encounter_ids'])
        feature_pat['encounter_ids'] = feature_pat['encounter_ids'].astype(int)

        lst_features_pat.append(feature_pat)
        
    df_chunk_feature = pd.concat(lst_features_pat)
    
    return df_chunk_feature

def _parallelize_encounter_matching(func, parameters, n_cpus):
    # Create a pool with exactly n_cpus processes
    pool = Pool(processes=n_cpus)

    # Use the pool to map the process_patient function to each patient_id
    results = pool.starmap(func, parameters)

    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    # Combine all results into a single DataFrame
    final_df = pd.concat(results, ignore_index=True)
    
    return final_df

def stack_feature(df_feature: pd.DataFrame, feat_name: str):
    df_feature = df_feature.copy()
    
    ehr_grouped = df_feature.groupby('patient_id').agg({
        'codes': lambda x: x.tolist(),
        'values': lambda x: x.tolist(),
        'dates': lambda x: x.tolist(),
        'encounter_ids': lambda x: x.tolist()
    }).reset_index()

    # Rename the aggregated columns
    ehr_grouped.columns = ['patient_id', f'{feat_name}_codes', f'{feat_name}_values', f'{feat_name}_dates', 'encounter_ids']

    # Compute the length of 'codes'
    ehr_grouped['length'] = ehr_grouped[f'{feat_name}_codes'].apply(len)

    # Insert the 'length' column as the second column for format consistenct
    ehr_grouped.insert(1, 'length', ehr_grouped.pop('length'))

    # Resulting DataFrame
    return ehr_grouped

def fill_missing_patients(ehr_conditions, ehr_features):
    """Fill patient that do not have any feature values during all encounters with empty list."""
    patient_ids_no_features = ehr_conditions[~(ehr_conditions['patient_id'].isin(ehr_features['patient_id']))]['patient_id'].values
    ehr_no_features = pd.DataFrame(columns=ehr_features.columns)
    ehr_no_features['patient_id'] = patient_ids_no_features
    ehr_no_features['length'] = 0
    ehr_no_features = ehr_no_features.applymap(lambda x: [] if pd.isna(x) else x) # fill patients w.o. measurement with empty list
    ehr_features = pd.concat([ehr_features, ehr_no_features], axis=0)
    ehr_features = ehr_features.sort_values(by='patient_id').reset_index(drop=True)
    
    return ehr_features

# === Vocabulary ===
def process_feature_values(feature, feature_vocab, num_bins: int, feat_name) -> None:
    """Bin lab values into discrete values.

    Parameters
    ----------
    num_bins : int, optional
        number of bins

    """
    def _assign_to_quantile_bins(row: pd.Series) -> pd.Series:
        if row["length"] == 0:
            row["binned_values"] = []
            return row
        binned_values = []
        for value, code in zip(row[f"{feat_name}_values"], row[f"{feat_name}_codes"]):
            bin_index = np.digitize(value, quantile_bins[code].right, right=False)
            binned_values.append(bin_index)
        row["binned_values"] = binned_values
        return row

    quantile_bins = {}
    for code in feature_vocab:
        all_values = [
            value
            for sublist, sublist_codes in zip(feature[f"{feat_name}_values"], feature[f"{feat_name}_codes"])
            for value, sublist_code in zip(sublist, sublist_codes)
            if sublist_code == code
        ]
        if len(all_values) > 0:
            quantile_bins[code] = pd.qcut(
                all_values,
                q=num_bins,
                duplicates="drop",
            ).categories
        else:
            quantile_bins[code] = []

    feature = feature.apply(_assign_to_quantile_bins, axis=1)

    # Feature vocab is expected to be of format FEATURE_BIN
    feature_vocab_binned = []
    feature_vocab_binned.extend(
        [f"{code.upper()}_{i}" for code in feature_vocab for i in range(num_bins+1)],
    )
    
    return feature, feature_vocab_binned

def fill_height(df):
    # Convert start_date to datetime
    df['start_date'] = pd.to_datetime(df['start_date'])

    # Sort by patient_id and start_date to ensure correct filling
    df = df.sort_values(by=['patient_id', 'start_date'])

    # Fill NaN values in the height column based on the latest available height for the same patient_id
    df['height'] = df.groupby('patient_id')['height'].fillna(method='ffill')
    df['weight'] = df.groupby('patient_id')['weight'].fillna(method='ffill')
    df['height'] = df.groupby('patient_id')['height'].fillna(method='bfill')
    df['weight'] = df.groupby('patient_id')['weight'].fillna(method='bfill')

    # Calculate the median height based on sex
    median_height = df.groupby(['sex'])['height'].median()
    median_weight = df.groupby(['sex'])['weight'].median()
    
    # Fill remaining NaN heights with the median height based on age and sex
    for index, row in df.iterrows():
        if pd.isna(row['height']):
            # Find median height for this patient's sex
            median_value = median_height.get(row['sex'], np.nan)
            df.at[index, 'height'] = median_value
            
    # Fill remaining NaN heights with the median height based on age and sex
    for index, row in df.iterrows():
        if pd.isna(row['weight']):
            # Find median height for this patient's sex
            median_value = median_weight.get(row['sex'], np.nan)
            df.at[index, 'weight'] = median_value

    # Update BMI caluclation
    df['BMI'] = (df['weight'] / ((df['height']/100)**2)).round(2)
    
    return df

def match_bmi(df_bmi_chunk, df_encounter_chunk, inpatient_chunk, median_BMI):
    # Iterate over each patient in df_encounter_chunk
    results = []
    for _, row in df_encounter_chunk.iterrows():
        patient_id = row['patient_id']
        dates_lst = row['starts']
        encounters_lst = row['encounter_ids']  # Reference encounters_lst from the row
        
        # Get BMIs for the current patient from bmi chunk
        patient_data = df_bmi_chunk[df_bmi_chunk['patient_id'] == patient_id].copy()
        sex = inpatient_chunk[inpatient_chunk['patient_id'] == patient_id]['sex'].iloc[0]
        
        # Find closest BMI for each date in dates_lst
        if all(df_bmi_chunk[df_bmi_chunk['patient_id'] == patient_id]['BMI'].isna()):
            # If no BMI data is available, use the median for the patient's sex
            closest_bmi = median_BMI.get(sex, np.nan)
            closest_bmis = [closest_bmi] * len(row['encounter_ids'])
        else:
            closest_bmis = []
            for date in dates_lst:
                date = pd.to_datetime(date)
                # Find the BMI closest to the current date 
                bool_time = (
                    patient_data['start_date'] >= (date - pd.DateOffset(years=2))) \
                    & (patient_data['start_date'] <= (date + pd.DateOffset(days=90))
                )
                valid_entries = patient_data[bool_time]

                if not valid_entries.empty:
                    # Use the BMI from the closest valid entry
                    # Find the closest date entry
                    closest_index = (valid_entries['start_date'] - date).abs().idxmin()
                    closest_bmi = valid_entries.loc[closest_index, 'BMI']
                else:
                    # Use median BMI for the gender of the patient if no valid entries found
                    closest_bmi = median_BMI.get(sex, np.nan)
                closest_bmi = closest_bmi
                closest_bmis.append(closest_bmi)
        
        binned_bmi_values = [int(np.round(bmi)) for bmi in closest_bmis]
        
        results.append({
            'patient_id': patient_id,
            'length': len(closest_bmis),
            'BMI_codes': ['BMI']*len(closest_bmis),
            'BMI_dates': dates_lst,
            'BMI_values': closest_bmis,
            'encounter_ids': encounters_lst,
            'binned_values': binned_bmi_values
        })
    
    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)
    return results_df

def get_ehr_vocab_files(ehr_files, num_bins, params_setup):
    cau_vocab = set(code for row in ehr_files['causes']['cau_codes'] for code in row)
    cau_vocab = list(sorted(cau_vocab))                   
    
    # Vocab unique dxs
    dx_vocab = set(code for row in ehr_files['diagnoses']['dx_codes'] for code in row)
    dx_vocab = list(sorted(dx_vocab))
    
    # Vocab conditions to predict
    common_conditions = params_setup['conditions']['common_conditions']
    rare_conditions = params_setup['conditions']['rare_conditions']

    # Vocab procedures
    proc_codes = ehr_files['procedures'].explode('proc_codes')['proc_codes']
    proc_codes = proc_codes[~(proc_codes.isna())] # for vocabulary, remove nan entries for patients who received no proc code
    proc_vocab = sorted(set(proc_codes))

    # Vocab vitals
    vitals_vocab = sorted(list(params_setup['abbreviations']['vital_parameters'].values()))
    t0 = time.time()
    ehr_vitals_binned, vitals_vocab_binned = process_feature_values(
        ehr_files['vitals'], vitals_vocab, num_bins, feat_name="vit"
    )
    t1 = time.time()
    print(f"Binning time vit: {t1-t0:.2f} secs.") 
    
    # Vocab labs
    labs_vocab = sorted(list(params_setup['abbreviations']['lab_results'].values()))
    t0 = time.time()
    ehr_labs_binned, labs_vocab_binned = process_feature_values(
        ehr_files['labs'], labs_vocab, num_bins, feat_name="lab"
    )
    t1 = time.time()
    print(f"Binning time lab: {t1-t0:.2f} secs.")

    # Vocab meds
    med_codes = ehr_files['meds'].explode('med_codes')['med_codes']
    med_codes = med_codes[~(med_codes.isna())] # for vocabulary, remove nan entries for patients who received no med code
    med_vocab = sorted(set(med_codes))

    t0 = time.time()
    ehr_meds_binned, meds_vocab_binned = process_feature_values(
        ehr_files['meds'], med_vocab, num_bins, feat_name="med"
    )
    t1 = time.time()
    print(f"Binning time med: {t1-t0:.2f} secs.")
    
    # Vocab BMIs
    bmi_range = np.arange(params_setup['BMI_ranges']['lower'], params_setup['BMI_ranges']['upper']+1)
    bmi_vocab = [str(bmi) for bmi in bmi_range]

    # add binned ehrfiles
    ehr_files['vitals_binned'] = ehr_vitals_binned
    ehr_files['labs_binned'] = ehr_labs_binned
    ehr_files['meds_binned'] = ehr_meds_binned

    # add vocabulary
    vocab_files = {
        'cause_vocab': cau_vocab,
        'condition_vocab': dx_vocab,
        'procedure_vocab': proc_vocab,
        'common_conditions': common_conditions,
        'rare_conditions': rare_conditions,
        'vital_vocab': vitals_vocab_binned,
        'lab_vocab': labs_vocab_binned,
        'med_vocab': meds_vocab_binned,
        'bmi_vocab': bmi_vocab
    }

    return ehr_files, vocab_files

def save_files(ehr_files, vocab_files, files_dir, vocab_dir):
    for ef_k, ef_v in ehr_files.items():
        if ef_k == 'conditions':
            ef_v.to_csv(os.path.join(files_dir, f"{ef_k}.csv"), index=False)
        else:
            ef_v.to_parquet(os.path.join(files_dir, f"{ef_k}.parquet"), engine='pyarrow')

    # json files
    for voc_k, voc_v in vocab_files.items():
        with open(os.path.join(vocab_dir, f"{voc_k}.json"), "w") as f:
            if voc_k in ["common_conditions", "rare_conditions"]:
                json.dump(voc_v, f, indent=4)
            else:
                json.dump(voc_v, f) 
