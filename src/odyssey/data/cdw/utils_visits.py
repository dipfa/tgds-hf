import os
import json
from datetime import timedelta
from multiprocessing import Pool

import numpy as np
import pandas as pd

def _merge_encounters(df):
    merged_results = []
    days_merge = 1 # days within hospital events are merged
    days_death = 7 # days within a delayed deceased date is accepted for an 'AVL' event (inhospital death)
    for patient_id, group in df.groupby("patient_id"):
        # Ignore intra-visits that start after AVL encounter
        group = group.reset_index(drop=True)
        avl_index = group[group['to_site'] == 'AVL'].index[0]
        group = group.iloc[:avl_index + 1]

        # Merge
        merged_encounters = [group.iloc[0]["activity_id"]]
        end_time = group.iloc[0]["end_date"]
        for i in range(1, len(group)):
            if (group.iloc[i]["start_date"] - end_time) <= timedelta(days=days_merge):
                # Merge encounter
                merged_encounters.append(group.iloc[i]["activity_id"])
                end_time = group.iloc[i]["end_date"]
            else:
                # Save previous merge and start new
                if end_time == group.iloc[i-1]["deceased_date"]:
                    merged_results.append((patient_id, merged_encounters))
                merged_encounters = [group.iloc[i]["activity_id"]]
                end_time = group.iloc[i]["end_date"]

        # Consider delayed deaths with reported 'AVL' as in-hospital
        if abs((group.iloc[-1]["deceased_date"] - end_time).days) <= days_death:
            merged_results.append((group.iloc[0]["patient_id"], merged_encounters))

    return merged_results

def parallelize_visits_merging(visits_dead, N_processes=32):
    # Chunking
    patient_id_chunks = np.array_split(visits_dead['patient_id'], N_processes)

    visits_dead = visits_dead.copy()
    for col in ['start_date', 'end_date', 'deceased_date']:
        visits_dead[col] = pd.to_datetime(visits_dead[col])

    df_feats_chunks = [visits_dead[
        visits_dead['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks
    ]

    # Pooling
    with Pool(processes=N_processes) as pool:
        results = pool.map(_merge_encounters, df_feats_chunks)
    
    # Flatten results
    merged_data = [item for sublist in results for item in sublist]
    df_merged_visits = pd.DataFrame(merged_data, columns=['patient_id', 'encounter_ids'])

    txt = "mismatch inhospital death patients"
    assert np.array_equal(visits_dead['patient_id'].unique(), df_merged_visits['patient_id'].unique()), txt

    return df_merged_visits

def _filter_study_period(visits, params_setup):
    """Filter patients-visits based on study period."""
    visits_filt = visits[
        (visits['end_date'] >= params_setup['STUDY_START']) & (visits['start_date'] <= params_setup['STUDY_END'])
    ]

    chart = {
        'stage_0': {
            'N_study_pre': visits['patient_id'].nunique(),
            'V_study_pre': len(visits)
        },
        'stage_1': {
            'N_study_post': visits_filt['patient_id'].nunique(),
            'V_study_post': len(visits_filt)
        }
    }

    return visits_filt, chart

def _filter_pediatrics(visits, patients, params_setup):
    """Filter any activity, and thus possibly, patient that is younger than `AGE_MIN`."""

    visits_birth = visits.merge(patients[['patient_id', 'birth_date']], on='patient_id')

    # Calucate age at index
    visits_birth['age_at_index'] = (visits_birth['end_date'] - visits_birth['birth_date']).dt.days // 365

    visits = visits_birth[visits_birth['age_at_index'] >= params_setup['AGE_MIN']] # filter for age
    
    visits = visits.copy()
    visits.drop(['birth_date', 'age_at_index'], axis=1, inplace=True) # drop age

    # Store flowchart
    chart = {
        'stage_2': {
            'N_age_post': visits['patient_id'].nunique(), # number of patients excluding pediatrics
            'V_age_post': len(visits) # number of visits excluding pediatrics
        }
    } 

    return visits, chart

def _filter_inhospital_deaths(visits, inpatient, days_death=7, remove_death=True):
    """If remove_death, filter out inhospital death events."""
    visits_info = visits.merge(inpatient[['patient_id', 'deceased_date']], on='patient_id')

    # Exclude patients that have an 'AVL' status but no deceased time
    ex_pids_deceased_unknown = visits_info[
        (visits_info['to_site']=='AVL') & (visits_info['deceased_date'].isna())
    ]['patient_id']

    # Now consider only hospitalisations
    visits_info = visits_info[visits_info['activity_type'].isin(['IVA', 'Slutenvårdsvistelse'])]

    # Exclude patients that have an inhospital 'AVL' status but their deceased date is later than `days_death`
    ex_pids_deceased_delayed = visits_info[
        (visits_info['to_site']=='AVL') 
        & ((pd.to_datetime(visits_info['deceased_date']) - visits_info['end_date']).dt.days > days_death)
    ]['patient_id']

    # Find patients that will die inhospital
    pids_deceased_inhospital = visits_info[
        (visits_info['to_site']=='AVL')
        & ~visits_info['patient_id'].isin(pd.concat([ex_pids_deceased_unknown, ex_pids_deceased_delayed]))
    ]['patient_id']

    # Find inhospital visits for those patients
    visits_deceased_inhospital = visits_info[visits_info['patient_id'].isin(pids_deceased_inhospital)]
    visits_deceased_inhospital['patient_id'].nunique()

    # Merge hospital visits backwards
    df_visits_merged = parallelize_visits_merging(visits_deceased_inhospital, N_processes=32)

    # Find patients that have only (merged) hospitalizations that lead to death
    df_visits_merged = df_visits_merged.copy()
    df_visits_merged['num_visits_merged'] = df_visits_merged['encounter_ids'].apply(len)
    visits_deceased_count = visits_deceased_inhospital.groupby('patient_id').size().reset_index(name='num_visits')

    visits_deceased_count_cmb = visits_deceased_count.merge(df_visits_merged)

    # Exclude patients whose only hospitalizations lead to death
    ex_pids_pure_inhospital_death = visits_deceased_count_cmb[
        visits_deceased_count_cmb['num_visits_merged'] == visits_deceased_count_cmb['num_visits']
    ]['patient_id']

    # Patients to exclude due to unknown/delayed deceased information or pure in-hospital death
    ex_pids = pd.concat([ex_pids_deceased_unknown, ex_pids_deceased_delayed, ex_pids_pure_inhospital_death])

    visits_filt = visits[~visits['patient_id'].isin(ex_pids)]

    if remove_death:
        df_merged_visits_adj = df_visits_merged[
            ~df_visits_merged['patient_id'].isin(ex_pids_pure_inhospital_death) # visits_deceased_inhospital_adj
        ]

        visits_filt = visits_filt[
            ~visits_filt['activity_id'].isin(df_merged_visits_adj['encounter_ids'].explode())
            & ~visits_filt['patient_id'].isin(ex_pids_pure_inhospital_death)
        ]

        # Exclude remaining intra hospitalisations that ends in a 2nd reported AVL
        ex_activity_ids_avl_twice = visits_filt[
            (visits_filt['activity_type'].isin(['IVA', 'Slutenvårdsvistelse']))
            & (visits_filt['to_site'] =='AVL')
        ]['activity_id']

        visits_filt = visits_filt[~visits_filt['activity_id'].isin(ex_activity_ids_avl_twice)]

    chart = {
        'stage_3': {
            'ex_death_unknown': len(ex_pids_deceased_unknown),
            'ex_death_delayed': len(ex_pids_deceased_delayed),
            'ex_inhospital_death': len(ex_pids_pure_inhospital_death),
            'N_hosp_post': visits_filt['patient_id'].nunique(),
            'V_hosp_post': len(visits_filt),
        }
    }

    visits_filt = visits_filt.reset_index(drop=True)

    return visits_filt, chart

def _filter_inhospital_visits(df_dxs, df_visits, params_setup):
    # 1. Only hospital visits
    df_hos_visits = df_visits[df_visits['activity_type'].isin(['IVA', 'Slutenvårdsvistelse'])]
    df_hos_visits = df_hos_visits[df_hos_visits['care_giver'].isin(['LÄK', 'Läkare', '-'])]

    # 2. Remove hospitalsiations that have a duration of less than HOS_DAY_DURATION day
    df_hos_visits['diff'] = (
        pd.to_datetime(df_hos_visits['end_datetime']) - pd.to_datetime(df_hos_visits['start_datetime'])
    ).dt.days
    df_hos_visits = df_hos_visits[df_hos_visits['diff'] >= params_setup['HOS_DAY_DURATION']].reset_index(drop=True)
    df_hos_visits = df_hos_visits.drop('diff', axis=1)
    
    df_dxs_visits = df_dxs[df_dxs['activity_id'].isin(df_hos_visits['activity_id'])]
    
    # 3. Rematch
    # rematch visits to only patients that have a disease
    # rematch visits to stays that include at least one diagnosis
    # NOTE: This removes visits (and corresponding information) of stays that include no diagnosis
    # An alternative would be merge to those stays as they occur close in time, however, 
    # there is no evidence that the initial information contributes to a better performance.
    df_hos_visits = df_hos_visits[df_hos_visits['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_hos_visits = df_hos_visits[df_hos_visits['activity_id'].isin(df_dxs_visits['activity_id'])]

    # 4. Exlcude patients that do not fullfil HF criteria
    df_dxs_visits_hf = df_dxs_visits[df_dxs_visits['diagnosis'].str.contains("|".join(params_setup['HF_DX_CRITERIA']))] # find all HF Dx
    df_dxs_visits_hf_first = df_dxs_visits_hf.groupby('patient_id').first().reset_index() # get first HF Dx
    df_dxs_visits_hf_first = df_dxs_visits_hf_first[
        (df_dxs_visits_hf_first['diagnosis_date'] >= params_setup['STUDY_START']) & (df_dxs_visits_hf_first['diagnosis_date'] <= params_setup['STUDY_END'])
    ] # find first HF Dx within time frame

    df_dxs_visits = df_dxs_visits[df_dxs_visits['patient_id'].isin(df_dxs_visits_hf_first['patient_id'])]
    df_hos_visits = df_hos_visits[df_hos_visits['patient_id'].isin(df_dxs_visits_hf_first['patient_id'])]

    chart = {
        'stage_4': {
            'N_hosp_dx': df_hos_visits['patient_id'].nunique(),
            'V_hosp_dx': len(df_hos_visits),
        }
    }

    return df_dxs_visits, df_hos_visits, chart

def filter_visits(visits, patients, diagnoses, params_setup, remove_death, output_dir):
    visits, flowchart_study = _filter_study_period(visits, params_setup) 
    # Remove patients and activities younger than AGE_MIN
    visits, flowchart_age = _filter_pediatrics(visits, patients, params_setup) 
    # Remove patients with in-hospital death
    visits, flowchart_hosp_death = _filter_inhospital_deaths(visits, patients, remove_death=remove_death) 
    # Filter for relevant visits types and respective Dxs
    diagnoses, visits, flowchart_hosp = _filter_inhospital_visits(diagnoses, visits, params_setup) 

    flowchart = {**flowchart_study, **flowchart_age, **flowchart_hosp_death, **flowchart_hosp} # Combine flow charts

    parent_dir = os.path.join(os.path.abspath(os.path.join(output_dir, '..')), 'flowchart.json')
    with open(parent_dir, 'w') as json_file:
        json.dump(flowchart, json_file, indent=4)

    return diagnoses, visits

def _split_visits_first_hf_dx(df):
    """Split visits w.r.t first HF Dx into (1) encounters up to first HF Dx and (2) enconuters after Hf Dx"""
    result = []
    for patient_id, group in df.groupby("patient_id"):
        group = group.sort_values("start_datetime").reset_index(drop=True)
        diagnosis_datetime = group.loc[0, "diagnosis_datetime"]
        
        set_1, set_2 = [], []
        merged_visits = []
        
        for i, row in group.iterrows():
            if not merged_visits:
                merged_visits.append(row)
            else:
                last_visit = merged_visits[-1]
                if row["start_datetime"] - last_visit["end_datetime"] <= timedelta(hours=24):
                    merged_visits.append(row)
                else:
                    # Determine the set for merged visits
                    start = merged_visits[0]["start_datetime"]
                    activities = [v["activity_id"] for v in merged_visits]
                    
                    if start <= diagnosis_datetime:
                        set_1.append(activities)
                    else:
                        set_2.append(activities)
                    
                    merged_visits = [row]  # Start new merge group
        
        # Final merge group processing
        if merged_visits:
            start = merged_visits[0]["start_datetime"]
            activities = [v["activity_id"] for v in merged_visits]
            
            if start <= diagnosis_datetime:
                set_1.append(activities)
            else:
                set_2.append(activities)
        
        result.append({"patient_id": patient_id, "encounters_upto_first_hf": set_1, "encounters_after_first_hf": set_2})
    
    return pd.DataFrame(result)

def _parallelize_split_visits_first_hf_dx(parameters, n_cpus):
    
    # Create a pool with exactly n_cpus processes
    pool = Pool(processes=n_cpus)

    # Use the pool to map the process_patient function to each patient_id
    results = pool.map(_split_visits_first_hf_dx, parameters)

    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    # Combine all results into a single DataFrame
    
    final_df = pd.concat(results)
    
    return final_df

def get_visits_incl_init_hf(df_dxs_visits, df_hos_visits, n_cpus, params_setup):
    """Split the patient history at the initial first HF Dx into: 
    1) events up to and incl initial HF Dx vs. and 2) events after initial HF.
    """
    df_dxs_visits_hf = df_dxs_visits[df_dxs_visits['diagnosis'].str.contains("|".join(params_setup['HF_DX_CRITERIA']))] # find all HF Dx
    df_dxs_visits_hf_first = df_dxs_visits_hf.groupby('patient_id').first().reset_index() # get first HF Dx

    df_hos_visits_merged = df_hos_visits.merge(df_dxs_visits_hf_first[['patient_id', 'diagnosis_date', 'diagnosis_time']], on='patient_id')
    df_hos_visits_merged['diagnosis_datetime'] = df_hos_visits_merged['diagnosis_date'] + pd.to_timedelta(df_hos_visits_merged['diagnosis_time'].astype(str))


    patient_id_chunks = np.array_split(df_hos_visits_merged['patient_id'], n_cpus)
    df_hos_visits_chunks = [df_hos_visits_merged[df_hos_visits_merged['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks]

    df_split_data = _parallelize_split_visits_first_hf_dx(df_hos_visits_chunks, n_cpus=n_cpus)

    df_split_data['encounters_upto_first_hf'] = df_split_data['encounters_upto_first_hf'].apply(lambda row: sum(row, []))
    df_split_data['encounters_after_first_hf'] = df_split_data['encounters_after_first_hf'].apply(lambda row: sum(row, []))

    df_hos_visits_upto_first_hf = df_hos_visits[df_hos_visits['activity_id'].isin(df_split_data['encounters_upto_first_hf'].explode())]
    # df_hos_visits_after_first_hf = df_hos_visits[~df_hos_visits['activity_id'].isin(df_split_data['encounters_upto_first_hf'].explode())]

    df_hos_visits = df_hos_visits[df_hos_visits['activity_id'].isin(df_hos_visits_upto_first_hf['activity_id'])]
    df_dxs_visits = df_dxs_visits[df_dxs_visits['activity_id'].isin(df_hos_visits_upto_first_hf['activity_id'])]

    return df_dxs_visits, df_hos_visits
