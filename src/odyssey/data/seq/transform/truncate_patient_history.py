import os
import json
import shutil
import time
from ast import literal_eval

import numpy as np
import pandas as pd

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_seq_data_path
from odyssey.utils.utils import parallel_apply
from odyssey.data.seq._tokens import TokenConfig

def _extract_encounters(dataset_chunks, encounters_merged_chunks, years):
    """For each patient identify the encounters within the `years` after the latest hospitalisation."""
    encounters_merged_pats = {}
    for pat_id in dataset_chunks['patient_id'].unique():
        pat_data = dataset_chunks[dataset_chunks['patient_id']==pat_id]

        pat_encounters_merged = encounters_merged_chunks[encounters_merged_chunks['encounter_ids'].isin(pat_data['encounter_ids'].iloc[0])]
        # Consider only patient encounter pairs that have more than 1 visit
        if len(pat_encounters_merged) > 1:
            last_starts = pat_encounters_merged.iloc[-1]['starts']

            # filter for date
            pat_encounters_merged_incl = pat_encounters_merged[pat_encounters_merged['starts'] >= (last_starts - pd.DateOffset(years=years))]

            # get encounter ids
            encs = pat_encounters_merged_incl['encounter_ids'].tolist()
            sub_encs = sum(pat_encounters_merged_incl['sub_encounter_ids'], [])
        else:
            encs = pat_encounters_merged['encounter_ids'].tolist()
            sub_encs = sum(pat_encounters_merged['sub_encounter_ids'], [])

        encounters_merged_pats[pat_id] = encs + sub_encs

    df = pd.DataFrame(list(encounters_merged_pats.items()), columns=['patient_id', 'encounter_ids'])

    return df

def _get_patient_chunks(features, pat_chunks):
    """Get features for patient chunks."""
    return [features[features['patient_id'].isin(pat_id)] for pat_id in pat_chunks]

def find_matching_encounters(inpatient, dataset, encounters_merged, years, n_cpus):
    """Find matching encounters within years."""
    # Chunk features
    pat_chunks = np.array_split(inpatient['patient_id'], n_cpus)
    dataset_chunks = _get_patient_chunks(dataset[['patient_id', 'encounter_ids']], pat_chunks)
    encounters_merged['starts'] = pd.to_datetime(encounters_merged['starts'])
    encounters_merged_chunks = _get_patient_chunks(encounters_merged, pat_chunks)
    year_chunks = [years] * n_cpus

    parameters = zip(dataset_chunks, encounters_merged_chunks, year_chunks)
    df_match = parallel_apply(parameters, _extract_encounters, n_cpus)

    return df_match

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

def match_encounters(features, df_match_exp, codes):
    """Match featurs for respective encounters."""
    # find matching encounters
    matching_encounters = features[features['encounter_ids'].isin(df_match_exp['encounter_ids'])]
    # restore aggretation
    matches_agg = matching_encounters.groupby('patient_id').agg(list).reset_index()
    matches_agg['length'] = matches_agg[codes].apply(len) # recalculate length

    df_patient_ids = pd.DataFrame(df_match_exp['patient_id'].unique(), columns=['patient_id'])

    matches_agg = fill_missing_patients(df_patient_ids, matches_agg)

    return matches_agg

def match_dict_ids(row):
    """Match features per encounter stored in dict."""
    dict_data = row['encounter_conditions']
    id_list = row['encounter_ids']
    
    # Get matching keys in the dict (the ids that are present in both the dict keys and id_list)
    matched_dict = {key: dict_data[key] for key in dict_data if key in id_list}
    
    return matched_dict

def truncate_to_zero_history(df_multi_visits, max_len):
    """Truncate the event to the last avialable visit."""
    token_cfg = TokenConfig()
    token_map = token_cfg.token_type_mapping

    vs_token_idx = token_map['VS']
    reg_token_idx = token_map['REG']

    pat_trunc = []
    for _, row in df_multi_visits.iterrows():
        row_trunc = row.copy() # overwrite

        # find first complete visit right-sided
        start_idx = np.where(row[f'type_tokens_{max_len}']==vs_token_idx)[0][-1]
        end_idx = np.where(row[f'type_tokens_{max_len}']==reg_token_idx)[0][-1] + 1

        # truncate events
        row_trunc[f'event_tokens_{max_len}'] = np.concatenate(([row[f'event_tokens_{max_len}'][0]], row[f'event_tokens_{max_len}'][start_idx:end_idx]))
        type_tokens_new = np.concatenate(([row[f'type_tokens_{max_len}'][0]], row[f'type_tokens_{max_len}'][start_idx:end_idx]))
        sex_tokens_new = np.concatenate(([row[f'sex_tokens_{max_len}'][0]], row[f'sex_tokens_{max_len}'][start_idx:end_idx]))
        age_tokens_new = np.concatenate(([row[f'age_tokens_{max_len}'][0]], row[f'age_tokens_{max_len}'][start_idx:end_idx]))
        bmi_tokens_new = np.concatenate(([row[f'bmi_tokens_{max_len}'][0]], row[f'bmi_tokens_{max_len}'][start_idx:end_idx]))
        time_tokens_new = np.concatenate(([row[f'time_tokens_{max_len}'][0]], row[f'time_tokens_{max_len}'][start_idx:end_idx]))
        visit_tokens_new = np.concatenate(([row[f'visit_tokens_{max_len}'][0]], row[f'visit_tokens_{max_len}'][start_idx:end_idx]))
        position_tokens_new = np.concatenate(([row[f'position_tokens_{max_len}'][0]], row[f'position_tokens_{max_len}'][start_idx:end_idx]))
        row_trunc[f'elapsed_tokens_{max_len}']  = np.concatenate(([row[f'elapsed_tokens_{max_len}'][0]], row[f'elapsed_tokens_{max_len}'][start_idx:end_idx]))

        if 1 in visit_tokens_new:
            visit_tokens_new *= 2 # visit to 2

        position_tokens_new = position_tokens_new // position_tokens_new.max() # position to 1

        # length adjustments
        row_trunc['token_length'] = len(type_tokens_new)
        row_trunc['length'] = len(type_tokens_new)  - 4

        # padding
        row_trunc[f'type_tokens_{max_len}'] = np.pad(type_tokens_new, (0, max_len - len(type_tokens_new)), mode='constant')
        row_trunc[f'sex_tokens_{max_len}']  = np.pad(sex_tokens_new, (0, max_len - len(sex_tokens_new)), mode='constant')
        row_trunc[f'age_tokens_{max_len}']  = np.pad(age_tokens_new, (0, max_len - len(age_tokens_new)), mode='constant')
        row_trunc[f'bmi_tokens_{max_len}'] = np.pad(bmi_tokens_new, (0, max_len - len(bmi_tokens_new)), mode='constant')
        row_trunc[f'time_tokens_{max_len}'] = np.pad(time_tokens_new, (0, max_len - len(time_tokens_new)), mode='constant')
        row_trunc[f'visit_tokens_{max_len}'] = np.pad(visit_tokens_new, (0, max_len - len(visit_tokens_new)), mode='constant')
        row_trunc[f'position_tokens_{max_len}'] = np.pad(position_tokens_new, (0, max_len - len(position_tokens_new)), mode='constant')

        # adjustments
        row_trunc['encounter_ids'] = np.array([row['encounter_ids'][-1]])
        row_trunc['num_visits'] = 1

        pat_trunc.append(row_trunc)

    df_pat_trunc = pd.DataFrame(pat_trunc)

    return df_pat_trunc

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-years_abs", "--years_absolute", type=int, nargs="+", dest="years_absolute", default=[1, 3], help="Absolute years to truncate history.")
    args = parser.parse_args()
    print(args)

    # Load data
    SEQ_DATA_DIR = get_seq_data_path(args)
    df_dataset = pd.read_parquet(f"{SEQ_DATA_DIR}/parquet_files/patient_sequences/patient_sequences_{args.max_length}.parquet")

    bmis = pd.read_parquet(f"{SEQ_DATA_DIR}/files/bmis.parquet")
    causes_codes_standardized = pd.read_csv(f"{SEQ_DATA_DIR}/files/causes_codes_standardized.csv")
    causes = pd.read_parquet(f"{SEQ_DATA_DIR}/files/causes.parquet")
    conditions = pd.read_csv(f"{SEQ_DATA_DIR}/files/conditions.csv")
    diagnoses = pd.read_parquet(f"{SEQ_DATA_DIR}/files/diagnoses.parquet")
    encounters = pd.read_parquet(f"{SEQ_DATA_DIR}/files/encounters.parquet")
    encounters_merged = pd.read_csv(f"{SEQ_DATA_DIR}/files/encounters_merged.csv")
    inpatient = pd.read_parquet(f"{SEQ_DATA_DIR}/files/inpatient.parquet")
    labs_binned = pd.read_parquet(f"{SEQ_DATA_DIR}/files/labs_binned.parquet")
    labs = pd.read_parquet(f"{SEQ_DATA_DIR}/files/labs.parquet")
    meds_binned = pd.read_parquet(f"{SEQ_DATA_DIR}/files/meds_binned.parquet")
    meds = pd.read_parquet(f"{SEQ_DATA_DIR}/files/meds.parquet")
    procedures = pd.read_parquet(f"{SEQ_DATA_DIR}/files/procedures.parquet")
    vitals_binned = pd.read_parquet(f"{SEQ_DATA_DIR}/files/vitals_binned.parquet")
    vitals = pd.read_parquet(f"{SEQ_DATA_DIR}/files/vitals.parquet")

    encounters_merged['sub_encounter_ids'] = encounters_merged['sub_encounter_ids'].apply(literal_eval)

    # Explode dfs
    bmis_exp = bmis.explode(column=list(bmis.columns[2:]))
    causes_exp = causes.explode(column=list(causes.columns[2:]))
    diagnoses_exp = diagnoses.explode(column=list(diagnoses.columns[2:]))
    encounters_exp = encounters.explode(column=list(encounters.columns[2:]))
    labs_binned_exp = labs_binned.explode(column=list(labs_binned.columns[2:]))
    labs_exp = labs.explode(column=list(labs.columns[2:]))
    meds_binned_exp = meds_binned.explode(column=list(meds_binned.columns[2:]))
    meds_exp = meds.explode(column=list(meds.columns[2:]))
    procedures_exp = procedures.explode(column=list(procedures.columns[2:]))
    vitals_binned_exp = vitals_binned.explode(column=list(vitals_binned.columns[2:]))
    vitals_exp = vitals.explode(column=list(vitals.columns[2:]))

    # ---------------------
    # 1. Truncate to zero history 
    #    (only events during initial/recent encounter)
    # ---------------------
    t0 = time.time()
    df_vfreq_single = df_dataset[df_dataset['num_visits'] == 1] # keep the single visit 
    df_vfreq_multi = df_dataset[df_dataset['num_visits'] > 1]
    df_vfreq_multi_truncated = truncate_to_zero_history(df_vfreq_multi, args.max_length)
    df_vfreq_truncated = pd.concat([df_vfreq_single, df_vfreq_multi_truncated], axis=0)
    df_vfreq_truncated = df_vfreq_truncated.sort_values(by='patient_id')
    t1 = time.time()
    print(f">> Execution time truncating to zero history: {t1-t0:.2} secs.")

    output_dir = os.path.join(f"{SEQ_DATA_DIR}_t0")
    vocab_dir = os.path.join(output_dir, "vocab")
    os.makedirs(vocab_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/parquet_files/patient_sequences", exist_ok=True)

    vocab_files_to_copy = [
        'bmi_vocab.json', 'cause_vocab.json', 'condition_vocab.json', 
        'lab_vocab.json', 'med_vocab.json', 'procedure_vocab.json', 'vital_vocab.json',
        'common_conditions.json', 'rare_conditions.json',
    ]

    other_files_to_copy = ['args.json']

    # Store vocabulary
    # NB: We copy and do not replace the vocabulary of the full time!
    # copy shared vocab files
    for v in vocab_files_to_copy:
        shutil.copyfile(os.path.join(SEQ_DATA_DIR, 'vocab', v), os.path.join(vocab_dir, v))

    # copy args/flow chart files also relevent for truncated dataset
    for f in other_files_to_copy:
        shutil.copyfile(os.path.join(SEQ_DATA_DIR, f), os.path.join(output_dir, f))

    # Store file
    df_vfreq_truncated[f"type_tokens_{args.max_length}"] = df_vfreq_truncated[f"type_tokens_{args.max_length}"].apply(lambda arr: arr.astype(np.int32))
    df_vfreq_truncated.to_parquet(f"{output_dir}/parquet_files/patient_sequences/patient_sequences_{args.max_length}.parquet")

    # ---------------------
    # 2. Truncate history to absolute years
    # ---------------------
    for year in args.years_absolute:
        ## Create output dir
        output_dir = os.path.join(f"{SEQ_DATA_DIR}_t{year}")
        files_dir = os.path.join(output_dir, "files")
        vocab_dir = os.path.join(output_dir, "vocab")

        for dir in [files_dir, vocab_dir]:
            os.makedirs(dir, exist_ok=True)

        ## Truncate history
        t0 = time.time()
        df_match = find_matching_encounters(inpatient, df_dataset, encounters_merged, year, n_cpus=args.cpus)
        t1 = time.time()
        print(f">> Execution time finding matching encounters for year {year}: {t1-t0:.2} secs.")
        df_match_exp = df_match.explode(['encounter_ids'])

        ## Find encounters in other features
        bmi_matches = match_encounters(bmis_exp, df_match_exp, 'BMI_codes')
        causes_matches = match_encounters(causes_exp, df_match_exp, 'cau_codes')
        conditions_matches = pd.merge(df_match, conditions, on='patient_id')
        conditions_matches['encounter_conditions'] = conditions_matches.apply(match_dict_ids, axis=1)
        conditions_matches['length'] = conditions_matches['encounter_conditions'].apply(lambda x: len(sum(x.values(), [])))
        diagnoses_matches = match_encounters(diagnoses_exp, df_match_exp, 'dx_codes')
        encounters_matches = encounters_exp[encounters_exp['encounter_ids'].isin(df_match_exp['encounter_ids'])]
        encounters_matches = encounters_matches.groupby('patient_id').agg(list).reset_index()
        encounters_matches['length'] = encounters_matches['encounter_ids'].apply(len) # recalculate length
        encounters_merged_matches = encounters_merged[encounters_merged['encounter_ids'].isin(df_match_exp['encounter_ids'])]
        labs_binned_matches = match_encounters(labs_binned_exp, df_match_exp, 'lab_codes')
        labs_matches = match_encounters(labs_exp, df_match_exp, 'lab_codes')
        meds_binned_matches = match_encounters(meds_binned_exp, df_match_exp, 'med_codes')
        meds_matches = match_encounters(meds_exp, df_match_exp, 'med_codes')
        procedures_matches = match_encounters(procedures_exp, df_match_exp, 'proc_codes')
        vitals_binned_matches = match_encounters(vitals_binned_exp, df_match_exp, 'vit_codes')
        vitals_matches = match_encounters(vitals_exp, df_match_exp, 'vit_codes')

        ## Store data
        # Store flowchart
        flowchart_encounters = {
            'encounters_before': encounters_exp['encounter_ids'].nunique(),
            'encounters_after': df_match_exp['encounter_ids'].nunique()
        }

        with open(os.path.join(output_dir, f"flowchart_encounters.json"), "w") as f:
            json.dump(flowchart_encounters, f, indent=4)

        # Store vocabulary
        # NB: We copy and do not replace the vocabulary of the full time!
        # copy shared vocab files
        for v in vocab_files_to_copy:
            shutil.copyfile(os.path.join(SEQ_DATA_DIR, 'vocab', v), os.path.join(vocab_dir, v))

        # copy args/flow chart files also relevent for truncated dataset
        for f in other_files_to_copy + ['flowchart.json']:
            shutil.copyfile(os.path.join(SEQ_DATA_DIR, f), os.path.join(output_dir, f))

        # Store files
        files = {
            'bmis': bmi_matches,
            'causes_codes_standardized': causes_codes_standardized,
            'causes': causes_matches,
            'conditions': conditions_matches,
            'diagnoses': diagnoses_matches,
            'encounters_merged': encounters_merged_matches,
            'encounters': encounters_matches,
            'inpatient': inpatient,
            'labs_binned': labs_binned_matches,
            'labs': labs_matches,
            'meds_binned': meds_binned_matches,
            'meds': meds_matches,
            'procedures': procedures_matches,
            'vitals_binned': vitals_binned_matches,
            'vitals': vitals_matches
        }

        for k, v in files.items():
            if k in ['conditions', 'encounters_merged']:
                v.to_csv(os.path.join(files_dir, f"{k}.csv"), index=False)
            else:
                v.to_parquet(os.path.join(files_dir, f"{k}.parquet"), index=False)
        