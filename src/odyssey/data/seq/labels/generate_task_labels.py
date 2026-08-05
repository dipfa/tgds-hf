import os
from multiprocessing import Pool
import pickle

import pandas as pd
import numpy as np

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_data_path, get_seq_data_path
from odyssey.utils.utils import parallel_apply, save_object_to_disk
from odyssey.models.model_utils import split_patient_wise

# === Mortality ===
def get_mortality_label(df_seq, task_year):
    """Get mortality label"""
    df_seq_tmp = df_seq.copy()
    df_seq_tmp[f"label_mortality_{task_year}year"] = df_seq_tmp['death_after_end'].apply(lambda x: 1 if x < (task_year*365) else 0)
    mortality_label = df_seq_tmp[['patient_id', f"label_mortality_{task_year}year"]]

    return mortality_label

# === Instability ===
def _get_encounters_after_first_hf_dx(encounters_last_chunk, df_visits_chunk, t_year):
    time_delta = pd.Timedelta(days=365*t_year)

    # Initialize an empty list to store results
    results = []

    # Iterate over rows in df1 and find matching visits in df2
    for _, row1 in encounters_last_chunk.iterrows():
        patient_id = row1['patient_id']
        end_date = pd.to_datetime(row1['ends'])

        # Filter df2 for the same patient_id and visits that are within the specified time window after the visit in df1
        df_visits_pat = df_visits_chunk[df_visits_chunk['patient_id']==patient_id]

        df2_filtered = df_visits_pat[
            (df_visits_pat['patient_id'] == patient_id) & (df_visits_pat['start_datetime'] > end_date) & (df_visits_pat['start_datetime'] <= end_date + time_delta)
        ]
        
        # Append results for each visit in df2
        for _, row2 in df2_filtered.iterrows():
            results.append({'patient_id': row2['patient_id'], 'activity_id': row2['activity_id']})

    # Create a DataFrame from the results
    result_df = pd.DataFrame(results)

    return result_df

def get_hospitalizations(df_seq, visits, encounters_merged, task_year, params_setup, n_cpus):
    """Get hospitalizations that occur within task_year after initial HF Dx.
    
    TODO: Merging can be removed if only occurence of event is of relevance.
    """

    ## Prepare visits
    # For patients of interest
    df_visits = visits[visits['patient_id'].isin(df_seq['patient_id'])]

    # For visit type of interest
    df_visits = df_visits[df_visits['activity_type'].isin(['IVA', 'Slutenvårdsvistelse'])]

    # Within study time + 1 year to account for Dx/instability task
    df_visits = df_visits[
        (df_visits['end_date'] >= params_setup['STUDY_START']) & (df_visits['start_date'] <= (pd.to_datetime(params_setup['STUDY_END']) + pd.Timedelta(days=365)))
    ]

    ## Prepare parallelization
    # Get last encounter
    encounter_ids_last = df_seq['encounter_ids'].apply(lambda row: row[-1])
    # Get end time for last encounter due to merging
    encounters_merged_last = encounters_merged[encounters_merged['encounter_ids'].isin(encounter_ids_last)]
    # Chunking
    patient_id_chunks = np.array_split(encounters_merged_last['patient_id'], n_cpus)
    encounters_merged_last_chunks = [encounters_merged_last[
        encounters_merged_last['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks
    ]
    df_visits_chunks = [df_visits[
        df_visits['patient_id'].isin(pid_chunk)] for pid_chunk in patient_id_chunks
    ]
    parameters = zip(encounters_merged_last_chunks, df_visits_chunks, [task_year] * len(df_visits_chunks))
    # Run parallelization
    last_visits_ids = parallel_apply(parameters, _get_encounters_after_first_hf_dx, n_cpus)
    df_visits_instab_last = df_visits[df_visits['activity_id'].isin(last_visits_ids['activity_id'])] # Candidates to determine instability

    return df_visits_instab_last

def find_instability_hospitalizations(df_visits_instab_last, procedures, params_setup):
    """Find hospitalizations that are relevant for predicting instability.

    1. Exclusion by duration
    2. Inclusion of wards related to medicine etc.
    3. Inclusion of "non-medical" wards if they fulfill a specific procedure
    """
    wards = params_setup['instability']['wards']
    proc_codes = [_ for _ in params_setup['instability']['procedures'].values()]
    proc_codes = sum(proc_codes, [])

    # Find all procedures activity that are eligible 
    df_proc_incl = procedures[procedures['procedure_code'].str.startswith(tuple(proc_codes))]

    ## Exclude hospitalization less than dura_min
    df_visits_instab = df_visits_instab_last[
        (pd.to_datetime(df_visits_instab_last['end_datetime']) - pd.to_datetime(df_visits_instab_last['start_datetime'])).dt.days > task_setup['instability']['dura_min']
    ]

    ## Cases
    # Case 1: Include hospitalization that fulfill medical ward criteria
    df_visits_wards = df_visits_instab[df_visits_instab['division'].isin(wards)] 
    # Case 2.1: Check for non-medical hospitalization if hosp. fullfils procedure criteria
    df_visits_wards_excl = df_visits_instab[~df_visits_instab['division'].isin(wards)] 
    # Case 2.2.: Non-medical hospitalization that fullfil procedure criteria
    df_visits_wards_proc = df_visits_wards_excl[df_visits_wards_excl['activity_id'].isin(df_proc_incl['activity_id'])]

    # Concat case 1 and case 2.2
    df_visits_instab_final = pd.concat([df_visits_wards, df_visits_wards_proc], axis=0)

    return df_visits_instab_final

def get_instability_label(df_seq, df_visits_instab_final, task_year):
    """Construct instability label and groups"""
    ids_hosp_events = df_visits_instab_final['patient_id'].unique()
    ids_hosp_events_not = np.setdiff1d(df_seq['patient_id'].unique(), ids_hosp_events)

    df_seq_events = df_seq[df_seq['patient_id'].isin(ids_hosp_events)]
    df_seq_events_not = df_seq[df_seq['patient_id'].isin(ids_hosp_events_not)]

    ids_hosp_events_deceased = df_seq_events[df_seq_events['death_after_end'] < (365*task_year)]['patient_id'].unique()
    ids_hosp_events_survived = df_seq_events[~(df_seq_events['death_after_end'] < (365*task_year))]['patient_id'].unique()
    ids_no_hosp_events_deceased = df_seq_events_not[df_seq_events_not['death_after_end'] < (365*task_year)]['patient_id'].unique()
    ids_no_hosp_events_survived = df_seq_events_not[~(df_seq_events_not['death_after_end'] < (365*task_year))]['patient_id'].unique()

    # Order: (within `task_year`: (0) deceased w.o. hosp, (1) deceased w. hosp, (2) survived w. hosp, (3) survived w.o. hosp)
    instability_label = pd.DataFrame([
        np.hstack([ids_no_hosp_events_deceased, ids_hosp_events_deceased, ids_hosp_events_survived, ids_no_hosp_events_survived]),
        np.hstack([[0]*len(ids_no_hosp_events_deceased), [1]*len(ids_hosp_events_deceased), [1]*len(ids_hosp_events_survived), [0]*len(ids_no_hosp_events_survived)]),
    ]).T

    grp_instability_label = pd.DataFrame([
        np.hstack([ids_no_hosp_events_deceased, ids_hosp_events_deceased, ids_hosp_events_survived, ids_no_hosp_events_survived]),
        np.hstack([[0]*len(ids_no_hosp_events_deceased), [1]*len(ids_hosp_events_deceased), [2]*len(ids_hosp_events_survived), [3]*len(ids_no_hosp_events_survived)])
    ]).T

    instability_label.columns=["patient_id", f"label_instability_{task_year}year"]
    grp_instability_label.columns=["patient_id", f"group_instability_{task_year}year"]

    return instability_label, grp_instability_label

## === Diagnosis ===
def _check_diagnosis(diagnosis_list, dx_candidates):
    # Function to check for matches
    result = {}
    for key, values in dx_candidates.items():
        # Check if any diagnosis code in the list matches the diagnosis candidates
        result[key] = int(any(any(candidate in diagnosis for diagnosis in diagnosis_list) for candidate in values))
    return result

def get_diagnosis_label(df_seq, df_dxs_last, dx_candidates, max_len):
    df_dxs_last = df_dxs_last.groupby(['patient_id'])['diagnosis'].apply(list).reset_index()

    # Apply the function to the dataframe and expand the result into separate columns
    df_dxs_last_outcome = df_dxs_last.join(df_dxs_last['diagnosis'].apply(lambda x: pd.Series(_check_diagnosis(x, dx_candidates))))

    # Merge with no Dx
    features = df_dxs_last_outcome[['patient_id'] + list(dx_candidates.keys())]
    df_seq_dx = df_seq[['patient_id', f'event_tokens_{max_len}']].merge(features, on='patient_id', how='left')

    # Fill missing values
    df_seq_dx = df_seq_dx.copy()
    for dx_label in dx_candidates.keys():
        df_seq_dx[dx_label].fillna(0, inplace=True)

    # Update labels for chronic Dx w.o. hosp within t years after init hospitalization
    # Assumption: Dx will be assigned at first HF Dx if chronic
    for dx_label, dx_codes in dx_candidates.items():
        # Check if chronic Dx is found for patients that have no hospitalization event after first HF Dx, but Dx within their history
        df_seq_dx_no = df_seq_dx[df_seq_dx[dx_label]==0]
        df_seq_dx_no = df_seq_dx_no.copy()
        df_seq_dx_no['label_tmp'] = df_seq_dx_no[f'event_tokens_{max_len}'].apply(lambda row: 1 if any(item in dx_codes for item in row) else 0)

        # Merge labels
        df_seq_dx = df_seq_dx.merge(df_seq_dx_no[['patient_id', 'label_tmp']], on='patient_id', how='left')

        # We know that missing values for 'label_tmp' are 1 since we conditioned on no hosp (label=0)
        df_seq_dx['label_tmp'].fillna(1, inplace=True)

        # Overwrite label
        df_seq_dx[dx_label] = df_seq_dx['label_tmp']

        # Drop the temporary column used for the merge
        df_seq_dx.drop(columns=['label_tmp'], inplace=True)

    # Fix int
    for dx_label in dx_candidates.keys():
        df_seq_dx[dx_label] = df_seq_dx[dx_label].astype(int)

    diagnosis_label = df_seq_dx[['patient_id'] + list(dx_candidates.keys())]

    return diagnosis_label

## === Patient split ===
def _check_multi_dataset_ratios(multi_data_set_dict: dict, label: str) -> None:
    """Print the distrubtion of each dataset split."""
    # Get the unique patient IDs from both sets
    pretrain_patients = set(multi_data_set_dict['pretrain']['patient_id'].unique())
    finetune_patients = set(multi_data_set_dict['finetune']['patient_id'].unique())
    test_patients = set(multi_data_set_dict['test']['patient_id'].unique())

    n_patients = len(pretrain_patients) + len(finetune_patients) + len(test_patients)

    # Find the intersection (common patient_ids)
    common_patients1 = pretrain_patients.intersection(test_patients)
    common_patients2 = finetune_patients.intersection(pretrain_patients)
    common_patients3 = finetune_patients.intersection(test_patients)

    print("Intersection of patients: ", common_patients1, common_patients2, common_patients3)

    print("Ratio pretrain: ", np.round(len(pretrain_patients) / n_patients, 4))
    print("Ratio finetune: ", np.round(len(finetune_patients) / n_patients, 4))
    print("Ratio testing:  ", np.round(len(test_patients) / n_patients, 4))

    print(f"Label pretrain: {multi_data_set_dict['pretrain'][label].mean():.4f}")
    print(f"Label finetune: {multi_data_set_dict['finetune'][label].mean():.4f}")
    print(f"Label testing: {multi_data_set_dict['test'][label].mean():.4f}")

def generate_patient_split(multi_dataset: pd.DataFrame, args, label: str, output_dir: str) -> dict:
    """Generate patient split based on label.
    
    Train size stratification: pretrain size != finetune size
    """
    patient_ids_dict = {
        "pretrain": [],
        "finetune": {"few_shot": {}, "kfold": {}},
        "test": [],
    }
    train_df, test_df = split_patient_wise(multi_dataset, args, f"label_{label}")
    pretrain_ids = train_df['patient_id'].unique().tolist()
    test_ids = test_df['patient_id'].unique().tolist()
    patient_ids_dict['pretrain'] = pretrain_ids
    patient_ids_dict['test'] = test_ids

    assert set(patient_ids_dict["pretrain"] + patient_ids_dict["test"]) == set(multi_dataset["patient_id"]), "patient_id mismatch"

    with open(f"{output_dir}/patient_ids_dict_FT_{label}.pkl", "wb") as file:
        pickle.dump(patient_ids_dict, file)

    # Split multi_dataset
    multi_dataset_pretrain = multi_dataset[
        multi_dataset["patient_id"].isin(patient_ids_dict["pretrain"])
    ]
    multi_dataset_test = multi_dataset[
        multi_dataset["patient_id"].isin(patient_ids_dict["test"])
    ]

    ### Split 2: Patient independency in pretrain-finetune-test
    args.val_size = 0.28/(1-0.15) # achieve finetune size as in EHRMamba
    
    multi_dataset_pretrain, multi_dataset_finetune = split_patient_wise(multi_dataset_pretrain, args, f"label_{label}")

    multi_data_set_dict = {
        'pretrain': multi_dataset_pretrain,
        'finetune': multi_dataset_finetune,
        'test': multi_dataset_test
    }

    patient_ids_dict["finetune"]["few_shot"]["all"] = multi_data_set_dict['finetune']['patient_id'].unique().tolist()
    patient_ids_dict["pretrain"] = multi_data_set_dict['pretrain']['patient_id'].unique().tolist()

    save_object_to_disk(
        patient_ids_dict, f"{output_dir}/dataset_FT_{label}.pkl"
    )

    _check_multi_dataset_ratios(multi_data_set_dict, f"label_{label}")

def generate_patient_split_equal(multi_dataset: pd.DataFrame, args, label: str, output_dir: str) -> dict:
    """Generate patient split based on label.
    
    Train size stratification: pretrain size == finetune size
    """
    patient_ids_dict = {
        "pretrain": [],
        "finetune": {"few_shot": {}, "kfold": {}},
        "test": [],
    }
    train_df, test_df = split_patient_wise(multi_dataset, args, f"label_{label}")
    pretrain_ids = train_df['patient_id'].unique().tolist()
    test_ids = test_df['patient_id'].unique().tolist()
    patient_ids_dict['pretrain'] = pretrain_ids
    patient_ids_dict['test'] = test_ids

    assert set(patient_ids_dict["pretrain"] + patient_ids_dict["test"]) == set(multi_dataset["patient_id"]), "patient_id mismatch"
    
    with open(f"{output_dir}/patient_ids_dict_EQ_{label}.pkl", "wb") as file:
        pickle.dump(patient_ids_dict, file)

    # Split multi_dataset
    multi_dataset_pretrain = multi_dataset[
        multi_dataset["patient_id"].isin(patient_ids_dict["pretrain"])
    ]
    multi_dataset_test = multi_dataset[
        multi_dataset["patient_id"].isin(patient_ids_dict["test"])
    ]

    ### Split 1: Patient independency in pretrain-test
    multi_data_set_dict = {
        'pretrain': multi_dataset_pretrain,
        'finetune': multi_dataset_pretrain,
        'test': multi_dataset_test
    }
    
    patient_ids_dict["finetune"]["few_shot"]["all"] = multi_data_set_dict['finetune']['patient_id'].unique().tolist()
    patient_ids_dict["pretrain"] = multi_data_set_dict['pretrain']['patient_id'].unique().tolist()

    save_object_to_disk(
        patient_ids_dict, f"{output_dir}/dataset_EQ_{label}.pkl"
    )

    print("Ratio pretrain: ", np.round(len(multi_data_set_dict['pretrain']) / len(multi_dataset), 4))
    print("Ratio finetune: ", np.round(len(multi_data_set_dict['finetune']) / len(multi_dataset), 4))
    print("Ratio testing:  ", np.round(len(multi_data_set_dict['test']) / len(multi_dataset), 4))
    
    lab = f"label_{label}"
    print(f"Label pretrain: {multi_data_set_dict['pretrain'][lab].mean():.4f}")
    print(f"Label finetune: {multi_data_set_dict['finetune'][lab].mean():.4f}")
    print(f"Label testing: {multi_data_set_dict['test'][lab].mean():.4f}")

def generate_patient_split_equal_cross_hosp(
        multi_dataset: pd.DataFrame, 
        hosp_strat: dict, 
        args, 
        label: str, 
        output_dir: str
    ) -> dict:
    """Generate patient split based on label for cross-hospital valdidation.
    
    Train size stratification: pretrain size == finetune size
    """
    # 1. Stratify patients for interal dataset
    multi_dataset_internal = multi_dataset[multi_dataset['hospital'].isin(hosp_strat['internal'])] # internal stratification

    patient_ids_dict = {
        "pretrain": [],
        "finetune": {"few_shot": {}, "kfold": {}},
        "test": [],
    }
    print(hosp_strat['internal'])
    print(multi_dataset['hospital'].value_counts())
    train_df, test_df = split_patient_wise(multi_dataset_internal, args, f"label_{label}")
    pretrain_ids = train_df['patient_id'].unique().tolist()
    test_ids = test_df['patient_id'].unique().tolist()
    patient_ids_dict['pretrain'] = pretrain_ids
    patient_ids_dict['test'] = test_ids

    assert set(patient_ids_dict["pretrain"] + patient_ids_dict["test"]) == set(multi_dataset_internal["patient_id"]), "patient_id mismatch"

    with open(f"{output_dir}/patient_ids_dict_EQ_{label}_internal.pkl", "wb") as file:
        pickle.dump(patient_ids_dict, file)

    # Split multi_dataset
    multi_dataset_pretrain = multi_dataset_internal[
        multi_dataset_internal["patient_id"].isin(patient_ids_dict["pretrain"])
    ]
    multi_dataset_test = multi_dataset_internal[
        multi_dataset_internal["patient_id"].isin(patient_ids_dict["test"])
    ]

    multi_data_set_dict = {
        'pretrain': multi_dataset_pretrain,
        'finetune': multi_dataset_pretrain,
        'test': multi_dataset_test
    }

    patient_ids_dict["finetune"]["few_shot"]["all"] = multi_data_set_dict['finetune']['patient_id'].unique().tolist()
    patient_ids_dict["pretrain"] = multi_data_set_dict['pretrain']['patient_id'].unique().tolist()

    save_object_to_disk(
        patient_ids_dict, f"{output_dir}/dataset_EQ_{label}_cross_int.pkl" # internal
    )

    print("Ratio pretrain: ", np.round(len(multi_data_set_dict['pretrain']) / len(multi_dataset_internal), 4))
    print("Ratio finetune: ", np.round(len(multi_data_set_dict['finetune']) / len(multi_dataset_internal), 4))
    print("Ratio testing:  ", np.round(len(multi_data_set_dict['test']) / len(multi_dataset_internal), 4))
    
    lab = f"label_{label}"
    print(f"Label pretrain: {multi_data_set_dict['pretrain'][lab].mean():.4f}")
    print(f"Label finetune: {multi_data_set_dict['finetune'][lab].mean():.4f}")
    print(f"Label testing: {multi_data_set_dict['test'][lab].mean():.4f}")

    # 2. Stratify patients for cross-hospital validation
    for i, hosp_cross in enumerate(hosp_strat['cross'], 1):
        multi_dataset_cross = multi_dataset[multi_dataset['hospital'].isin(hosp_cross)] # cross-hospital stratification

        patient_ids_dict_cross = {
            "pretrain": [],
            "finetune": {"few_shot": {}, "kfold": {}},
            "test": [],
        }
        patient_ids_dict_cross['pretrain'] = pretrain_ids # internal development set
        patient_ids_dict_cross['test'] = multi_dataset_cross['patient_id'].unique().tolist() # cross-hospital test set

        with open(f"{output_dir}/patient_ids_dict_EQ_{label}_cross_ex_{i}.pkl", "wb") as file:
            pickle.dump(patient_ids_dict_cross, file)

        multi_data_set_dict_cross = {
            'pretrain': multi_dataset_pretrain, # internal pretrain set set
            'finetune': multi_dataset_pretrain,
            'test': multi_dataset_cross
        }

        patient_ids_dict_cross["finetune"]["few_shot"]["all"] = multi_data_set_dict_cross['finetune']['patient_id'].unique().tolist()
        patient_ids_dict_cross["pretrain"] = multi_data_set_dict_cross['pretrain']['patient_id'].unique().tolist()

        save_object_to_disk(
            patient_ids_dict_cross, f"{output_dir}/dataset_EQ_{label}_cross_ex_{i}.pkl"
        )

def generate_patient_split_equal_single_hosp(
        multi_dataset: pd.DataFrame, 
        hosp_strat: dict, 
        hosp_map: dict,
        args, 
        label: str, 
        output_dir: str
    ) -> dict:
    """Generate patient split based on label for single-hospital valdidation.
    
    Train size stratification: pretrain size == finetune size
    """
    for hosp in hosp_strat:
        # hospital id
        h_id = hosp_map[hosp]

        # 1. Stratify patients for single-hospital dataset
        multi_dataset_hosp = multi_dataset[multi_dataset['hospital']==hosp]

        patient_ids_dict = {
            "pretrain": [],
            "finetune": {"few_shot": {}, "kfold": {}},
            "test": [],
        }
        train_df, test_df = split_patient_wise(multi_dataset_hosp, args, f"label_{label}")
        pretrain_ids = train_df['patient_id'].unique().tolist()
        test_ids = test_df['patient_id'].unique().tolist()
        patient_ids_dict['pretrain'] = pretrain_ids
        patient_ids_dict['test'] = test_ids

        assert set(patient_ids_dict["pretrain"] + patient_ids_dict["test"]) == set(multi_dataset_hosp["patient_id"]), "patient_id mismatch"

        with open(f"{output_dir}/patient_ids_dict_EQ_{label}_single_{h_id}.pkl", "wb") as file:
            pickle.dump(patient_ids_dict, file)

        # Split multi_dataset
        multi_dataset_pretrain = multi_dataset_hosp[
            multi_dataset_hosp["patient_id"].isin(patient_ids_dict["pretrain"])
        ]
        multi_dataset_test = multi_dataset_hosp[
            multi_dataset_hosp["patient_id"].isin(patient_ids_dict["test"])
        ]

        multi_data_set_dict = {
            'pretrain': multi_dataset_pretrain,
            'finetune': multi_dataset_pretrain,
            'test': multi_dataset_test
        }

        patient_ids_dict["finetune"]["few_shot"]["all"] = multi_data_set_dict['finetune']['patient_id'].unique().tolist()
        patient_ids_dict["pretrain"] = multi_data_set_dict['pretrain']['patient_id'].unique().tolist()

        save_object_to_disk(
            patient_ids_dict, f"{output_dir}/dataset_EQ_{label}_single_{h_id}.pkl"
        )

        print("Ratio pretrain: ", np.round(len(multi_data_set_dict['pretrain']) / len(multi_dataset_hosp), 4))
        print("Ratio finetune: ", np.round(len(multi_data_set_dict['finetune']) / len(multi_dataset_hosp), 4))
        print("Ratio testing:  ", np.round(len(multi_data_set_dict['test']) / len(multi_dataset_hosp), 4))
        
        lab = f"label_{label}"
        print(f"Label pretrain: {multi_data_set_dict['pretrain'][lab].mean():.4f}")
        print(f"Label finetune: {multi_data_set_dict['finetune'][lab].mean():.4f}")
        print(f"Label testing: {multi_data_set_dict['test'][lab].mean():.4f}")

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-valsize", "--val_size", type=float, dest="val_size", default=0.15, help="Size of test size")
    parser.add_argument("-seed", "--seed", type=int, dest="seed", default=42, help="Random seed")
    args = parser.parse_args()
    print(args)

    params = load_params()

    val_size = args.val_size # to prevent overwrite if more than one task is generated
    tasks_selected = ['instability', 'mortality'] # selected tasks for experiments

    # Load data
    DATA_DIR = get_data_path(args)
    SEQ_DATA_DIR = get_seq_data_path(args)
    visits = pd.read_parquet(f"{DATA_DIR}/visits.parquet")
    procedures = pd.read_parquet(f"{DATA_DIR}/procedures.parquet")
    diagnoses = pd.read_parquet(f"{DATA_DIR}/diagnosis.parquet")

    df_seq = pd.read_parquet(f"{SEQ_DATA_DIR}/parquet_files/patient_sequences/patient_sequences_{args.max_length}.parquet")
    encounters_merged = pd.read_csv(f"{SEQ_DATA_DIR}/files/encounters_merged.csv")

    # Create data dir
    TRAJECTORY_DIR = os.path.dirname(SEQ_DATA_DIR)
    ANN_DIR = f"{TRAJECTORY_DIR}/annotations"
    PATID_DIR = f"{TRAJECTORY_DIR}/patient_ids"
    os.makedirs(ANN_DIR, exist_ok=True)
    os.makedirs(PATID_DIR, exist_ok=True)

    # ---------------------
    # 1. Get task labels
    # ---------------------
    # Multi task labels
    task_setup = params['tasks']

    # Get mortality label
    mortality_label = get_mortality_label(df_seq, task_setup['mortality']['time'])

    # Get instability label
    df_visits_instab_last = get_hospitalizations(df_seq, visits, encounters_merged, task_setup['instability']['time'], params, args.cpus)
    df_visits_instab_final = find_instability_hospitalizations(df_visits_instab_last, procedures, params)
    instability_label, grp_instability_label = get_instability_label(df_seq, df_visits_instab_final, task_setup['instability']['time'])

    # Get diagnosis label
    df_dxs_last = diagnoses[diagnoses['activity_id'].isin(df_visits_instab_last['activity_id'])]
    dx_candidates = {f"label_dx{i+1}_{task_setup['diagnosis']['time']}year": v for i, v in enumerate(params['diagnosis'].values())}
    diagnosis_label = get_diagnosis_label(df_seq, df_dxs_last, dx_candidates, args.max_length)

    # Get hospital information
    #   Use last encounter id to determine hospital
    df_seq['activity_id'] = df_seq['encounter_ids'].apply(lambda x: x[-1])

    #   Add hospital information
    df_seq = df_seq.merge(visits[['patient_id', 'activity_id', 'hospital']], on=['patient_id', 'activity_id'])

    # Merge task labels
    label_task = mortality_label.merge(instability_label, on='patient_id')
    label_task = label_task.merge(diagnosis_label, on='patient_id')
    label_task = label_task.merge(grp_instability_label, on='patient_id')

    df_seq = df_seq.merge(label_task, on='patient_id')

    # ---------------------
    # 2. Generate task-specific patient splits and validation stratifications
    # ---------------------
    label_task.to_parquet(f"{ANN_DIR}/labels.parquet")
    df_visits_instab_final.to_parquet(f"{ANN_DIR}/visits_instability_1year.parquet")
    df_seq[['patient_id', 'encounter_ids', 'activity_id', 'hospital']].to_parquet(f"{ANN_DIR}/hospital_info.parquet")

    # Generate patient split based on label
    for lab in tasks_selected:
        label = f"{lab}_{task_setup[lab]['time']}year"

        # train size != pretrain size != finetune size
        args.val_size = val_size # prevent overwritting
        generate_patient_split(df_seq, args, label, output_dir=PATID_DIR)
        print(f">> [{lab}] | Patient split generated.")

        # train size == pretrain size == finetune size
        args.val_size = val_size # prevent overwritting
        generate_patient_split_equal(df_seq, args, label, output_dir=PATID_DIR)
        print(f">> [{lab}] | Patient split generated: equal pre-train and fine-tune split.")

        # cross-hospital validation for equal train size
        args.val_size = val_size # prevent overwritting
        hosp_strat = params['hosp_validation']['cross']
        generate_patient_split_equal_cross_hosp(df_seq, hosp_strat, args, label, output_dir=PATID_DIR)
        print(f">> [{lab}] | Patient split generated: cross-hospital validation.")

        # single-hospital validation for equal train size
        args.val_size = val_size # prevent overwritting
        hosp_strat = params['hosp_validation']['single']
        hosp_map = params['hosp_validation']['map']
        generate_patient_split_equal_single_hosp(df_seq, hosp_strat, hosp_map, args, label, output_dir=PATID_DIR)
        print(f">> [{lab}] | Patient split generated: single-hospital validation.")
