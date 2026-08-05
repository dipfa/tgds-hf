import os
from typing import Dict
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.data.seq._tokens import TokenConfig
from odyssey.eda.utils_stats import (
    _extract_info,
    _calc_encounter_gap,
    _get_iqr,
    _get_meanstd,
    _add_hospital_info,
    _stratify_by_hopsitals
)

def prepare_patient_data(exp, add_tasks: bool=False) -> Dict[str, pd.DataFrame]:
    """Load patient sequence data and add patient-specific descriptive information (e.g., sex).
    
    Args:
        exp: Experiment settings.
        add_tasks: Optionally, add task label.

    Returns:
        Patient sequences with additional information for descriptive analysis.
    """
    df_seqs = {}
    for tr_id, traj in enumerate(exp.trajectories):
        for v_id, variant in enumerate(exp.variants):
            path = f"{exp.base_dir}/data/{exp.dataset}/{traj}"

            # add task loads max len
            if exp.max_len:
                fn = f"patient_sequences_{exp.max_len}"
                sex_tokens = f"sex_tokens_{exp.max_len}"
            else:
                fn = f"patient_sequences"
                sex_tokens = f"sex_tokens" 

            # Load data
            df_seq = pd.read_parquet(f"{path}/{variant}/parquet_files/patient_sequences/{fn}.parquet")
            encounters = pd.read_csv(f"{path}/{variant}/files/encounters_merged.csv")
            hosp_strat = pd.read_parquet(f"{path}/annotations/hospital_info.parquet")

            # Add features
            df_seq = _extract_info(df_seq, col='age', max_len=exp.max_len)
            df_seq = _extract_info(df_seq, col='bmi', max_len=exp.max_len)
            df_seq['sex'] = df_seq[sex_tokens].apply(lambda row: 0 if row[1] == 1 else 1) # M: 1->0, F: 2->1; mean -> % women
            df_seq = _calc_encounter_gap(df_seq, encounters)

            # Add hospital information
            df_seq = _add_hospital_info(df_seq, hosp_strat)

            # Add task label information
            if add_tasks:
                labels = pd.read_parquet(f"{path}/annotations/labels.parquet")
                df_seq = df_seq.merge(labels, on='patient_id')

            df_seqs[f"{traj}_{variant}"] = df_seq

    return df_seqs

def calc_descriptive_stats(df_seqs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Calculate selected descriptive statistical information for given patient seqeuences.
    
    Args:
        df_seqs: Dict containing dataset-dataframe pairs with additional descriptive information.

    Returns:
        DataFrame containing descriptive analysis.
    """
    datasets_stats_desc = []
    for d_id, (data, df_seq) in enumerate(df_seqs.items()):
        stats = {
            'Dataset': data,
            'D_ID': d_id,
            'N': len(df_seq),
            'Age': _get_iqr(df_seq, 'age_end'),
            'Sex': 100*df_seq['sex'].mean().round(3),
            'BMI': _get_iqr(df_seq, 'bmi_end'),
            'T': _get_iqr(df_seq, 'token_length'), # tokens
            'E': _get_iqr(df_seq, 'length'), # events
            'V': _get_iqr(df_seq, 'num_visits'), # visits
            'Gap': _get_iqr(df_seq, 'duration'),
            'Age_min':  18,
            'Age_max': df_seq['age_end'].max(),
            'BMI_min':  df_seq['bmi_end'].min(),
            'BMI_max': df_seq['bmi_end'].max(),
            'T_min': df_seq['token_length'].min(),
            'T_max': df_seq['token_length'].max(),
            'E_min': df_seq['length'].min(),
            'E_max': df_seq['length'].max(),
            'Gap_min': df_seq['duration'].min(),
            'Gap_max': df_seq['duration'].max(),
            'V_min': df_seq['num_visits'].min(),
            'V_max': df_seq['num_visits'].max(),
            'Age_mean': _get_meanstd(df_seq, 'age_end'),
            'BMI_mean': _get_meanstd(df_seq, 'bmi_end'),
            'T_mean': _get_meanstd(df_seq, 'token_length'),
            'E_mean': _get_meanstd(df_seq, 'length'),
            'V_mean': _get_meanstd(df_seq, 'num_visits'),
        }
        datasets_stats_desc.append(stats)

    df_datastats = pd.DataFrame(datasets_stats_desc)

    return df_datastats

def summarize_demographic_stats(df_datastats: pd.DataFrame, col_names: Dict[str, str]) -> pd.DataFrame:
    """Summarize the descriptive demographic statistics for given datasets.
    
    Args:
        df_datastats: Dataframe with descriptive information.
        col_names: Shared column names for DataFrame.
    
    Returns:
        DataFrame with demographic statistics.
    """
    info_col = col_names['info']
    traj_1 = col_names['traj_1']
    traj_2 = col_names['traj_2']

    # Combine continuous features
    features = ['Age', 'E', 'V'] # continuous featuers (Age, Events, Visits)

    lst_all = {}
    for feat in features:
        lst = []
        for d_id in range(len(df_datastats)):
            df_d_id = df_datastats[df_datastats['D_ID']==d_id]
            stats_string = f"IQR: {df_d_id[feat].iloc[0]}, min: {df_d_id[f'{feat}_min'].iloc[0]}, max: {df_d_id[f'{feat}_max'].iloc[0]}"
            lst.append(stats_string)
        lst_all[feat] = lst

    df_summary_demo = pd.DataFrame(lst_all).T.reset_index()
    df_summary_demo.columns = [info_col, traj_1, traj_2]

    # Add non-continous features
    lst_all = {}
    for feat in ['N', 'Sex']:
        lst = []
        for d_id in range(len(df_datastats)):
            df_d_id = df_datastats[df_datastats['D_ID'] == d_id]
            value = df_d_id[feat].iloc[0]
            if feat == 'Sex':
                value = f'{value}\\%'
            lst.append(value)
        lst_all[feat] = lst

    for feat, values in lst_all.items():
        df_summary_demo.loc[len(df_summary_demo)] = {
            info_col: feat,
            traj_1: values[0],
            traj_2: values[1]
        }

    return df_summary_demo     

def summarize_token_stats(df_seqs, col_names) -> pd.DataFrame:
    """Summarize the descriptive token statistics for relevant clinical concepts.
    
    Args:
        df_seqs: Dict containing dataset-dataframe pairs with additional descriptive information.
        col_names: Shared column names for DataFrame.
    
    Returns:
        DataFrame with token statistics.
    """
    concepts = ['dx', 'vit', 'lab', 'proc', 'med']

    token_cfg = TokenConfig()
    token_map = token_cfg.token_type_mapping

    N_token_types = len(token_map) # Number of token types

    token_mapper = {token_map[c]: c.upper() for c in concepts} # {int: str}

    # Define the full token range
    all_tokens = list(range(N_token_types))

    # Apply Counter to each row, reindex to ensure all tokens are present
    df_token_counts = {}
    for dataset, df_seq in df_seqs.items():
        df_counts = df_seq['type_tokens'].apply(lambda arr: pd.Series(Counter(arr)).reindex(all_tokens, fill_value=0))

        # Optional: Rename columns for clarity
        df_counts.columns = [f'token_{i}' for i in all_tokens]

        df_token_counts[dataset] = df_counts

    token_count_dataset = {}
    for dataset, df_tok_cnt in df_token_counts.items():
        token_summary = {}
        for i, concept in token_mapper.items():
            stats_string = f"IQR: {_get_iqr(df_tok_cnt, f'token_{i}')}, min: {df_tok_cnt[f'token_{i}'].min()}, max: {df_tok_cnt[f'token_{i}'].max()}"
            token_summary[concept] = stats_string
        token_count_dataset[dataset] = token_summary

    df_summary_tokens = pd.DataFrame(token_count_dataset).reset_index()
    df_summary_tokens.columns = [col_names['info'], col_names['traj_1'], col_names['traj_2']]

    return df_summary_tokens

def concat_statistics(dict_df: Dict[str, pd.DataFrame], col_names: Dict[str, str]) -> pd.DataFrame:
    info_col = col_names['info']

    df_concat = None

    for strat_name, df in dict_df.items():
        df_tmp = df.copy()

        # Rename columns with stratification name
        rename_cols = {
            col: f"{col} ({strat_name})"
            for col in df_tmp.columns
            if col != info_col
        }
        df_tmp = df_tmp.rename(columns=rename_cols)

        if df_concat is None:
            df_concat = df_tmp
        else:
            # merge using Info
            df_concat = df_concat.merge(
                df_tmp,
                on=info_col,
                how="outer"
            )

    # Adjust column order
    ordered_cols = [info_col]

    traj_cols = [
        value for key, value in col_names.items()
        if key.startswith("traj_")
    ]

    for base_col in traj_cols:
        for strat_name in dict_df_summary.keys():
            ordered_cols.append(f"{base_col} ({strat_name})")

    df_concat = df_concat[ordered_cols]

    return df_concat

def calc_encounter_overlap(df_seqs: Dict[str, pd.DataFrame], variant: str, num_visit: int) -> pd.DataFrame:
    """Calculate the overlap between patients at different trajectories with the same number of encounters.
    
    Args:
        df_seqs: Dict containing dataset-dataframe pairs with additional descriptive information.
        variant: Name of dataset variant.
        num_visit: Number of visit to check overlap.
    
    Returns:
        DataFrame containing overlapping information.
    """


    N_patients = df_seqs[f"initial_{variant}"]['patient_id'].nunique()

    overlap_info = {
        f"N init ({num_visit} visit)": len(df_seqs[f"initial_{variant}"][df_seqs[f"initial_{variant}"]['num_visits']==num_visit]),
        f"N recent ({num_visit} visit)": len(df_seqs[f"recent_{variant}"][df_seqs[f"recent_{variant}"]['num_visits']==num_visit]),
        f"% Overlap ({num_visit} visit)": round(100*len(df_seqs[f"recent_{variant}"][df_seqs[f"recent_{variant}"]['num_visits']==num_visit]) / N_patients, 1)
    }

    df_overlap_info = pd.DataFrame(overlap_info.items(), columns=['Variable', 'Stats'])

    return df_overlap_info

def calc_task_stats(df_seqs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    datasets_stats_task = []
    for d_id, (data, df_seq) in enumerate(df_seqs.items()):
        stats = {
            'Dataset': data,
            'D_ID': d_id,
            'N': len(df_seq),
            'P (Instability 1 year)': 100*df_seq['label_instability_1year'].mean(),
            'P (Mortality 1 year)': 100*df_seq['label_mortality_1year'].mean(),
            'T': _get_iqr(df_seq, 'token_length'),
            'V': _get_iqr(df_seq, 'num_visits'),
        }
        datasets_stats_task.append(stats)

    df_datasets_stats_task = pd.DataFrame(datasets_stats_task)

    return df_datasets_stats_task

if __name__ == '__main__':
    # ------------------------------------------
    # 0. Preparation
    # ------------------------------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    @dataclass(frozen=True)
    class Experiment:
        base_dir = f"{args.root}/{args.project}"
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = ("initial", "recent")
        variants: tuple[str, ...] = ("seq_bin10_dx3", )
        max_len: int = None

    @dataclass(frozen=True)
    class ExperimentTask:
        base_dir: str = f"{args.root}/{args.project}"
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = ("initial", "recent")
        variants: tuple[str, ...] = ("seq_bin10_dx3", )
        max_len: int = 512

    variant_overlap = "seq_bin10_dx3" # variant to check visit overlap

    exp = Experiment()
    exp_task = Experiment()

    # Load parameters
    params = load_params()

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    COHORT_DIR = f"{OUTPUT_DIR}/stats/cohort" 
    TASK_DIR = f"{OUTPUT_DIR}/stats/task" 
    os.makedirs(COHORT_DIR, exist_ok=True)
    os.makedirs(TASK_DIR, exist_ok=True)

    # ------------------------------------------
    # 1. Prepare patient sequences
    # ------------------------------------------
    df_seqs = prepare_patient_data(exp)
    
    # Stratify by hospitals for cross-validation
    dict_df_seq_strats = _stratify_by_hopsitals(df_seqs, hosp_info=params['hosp_validation'])

    # shared column names
    col_names = {
        'info': 'Info',
        'traj_1': 'Init HF Dx',
        'traj_2': 'Recent Dx'
    }

    for val_name, dict_df_seqs_hosp in dict_df_seq_strats.items():
        cohort_val_dir = f"{COHORT_DIR}/{val_name}"
        os.makedirs(cohort_val_dir, exist_ok=True)

        # ------------------------------------------
        # 2.1. Calculate descriptive statistics
        # ------------------------------------------
        dict_df_datastats = {}
        for strat_name, df_seqs_strat in dict_df_seqs_hosp.items():
            df_datastats = calc_descriptive_stats(df_seqs_strat)
            dict_df_datastats[strat_name] = df_datastats

            # Save individual stratification
            df_datastats.T.to_csv(os.path.join(cohort_val_dir, f"cohort_concept_detailed_{strat_name}.csv"))

        # ------------------------------------------
        # 2.2. Summarize descriptive statistics
        # ------------------------------------------
        # N: sample size, V: number of visits, E: number of events
        custom_order = ['N', 'Age', 'Sex', 'V', 'E', 'DX', 'VIT', 'LAB', 'MED', 'PRO']

        dict_df_summary = {}
        for df_seq, df_data in zip(dict_df_seqs_hosp.items(), dict_df_datastats.items()):
            strat_name = df_seq[0]

            df_summary_demo = summarize_demographic_stats(df_data[1], col_names)
            df_summary_tokens = summarize_token_stats(df_seq[1], col_names)

            # Combine summary DataFrames
            df_summary = pd.concat([df_summary_demo, df_summary_tokens], axis=0)

            # Convert column to categorical with custom order
            df_summary[col_names['info']] = pd.Categorical(df_summary[col_names['info']], categories=custom_order, ordered=True)
            df_summary = df_summary.sort_values(col_names['info'])

            dict_df_summary[strat_name] = df_summary

            # Save individual stratification
            df_summary.to_csv(os.path.join(cohort_val_dir, f"cohort_concept_summarized_{strat_name}.csv"), index=False)

        # Combine all stratifications
        df_summary_combined = concat_statistics(dict_df_summary, col_names)
        df_summary_combined.to_csv(os.path.join(cohort_val_dir, f"cohort_concept_summarized_combined.csv"), index=False)

        # ------------------------------------------
        # 3. Calculate overlap of patients with `num_visit` encounters
        # ------------------------------------------
        num_visit = 1
        df_overlap_info = calc_encounter_overlap(dict_df_seqs_hosp['all'], variant=variant_overlap, num_visit=num_visit)
        df_overlap_info.to_csv(os.path.join(cohort_val_dir, f"overlap_{num_visit}visit.csv"), index=False)

    # ------------------------------------------
    # 4. Calculate task-specific information (i.e., task prevalence)
    # ------------------------------------------
    df_seqs_task = prepare_patient_data(exp_task, add_tasks=True)

    # Stratify by hospitals for cross-validation
    dict_df_seq_strats_task = _stratify_by_hopsitals(df_seqs_task, hosp_info=params['hosp_validation'])

    lst_df_datasets_stats_task = []
    for val_name, df_seq_strat in dict_df_seq_strats_task.items():
        for strat_name, df_seq_hosp in df_seq_strat.items():
            task_val_dir = f"{TASK_DIR}/{val_name}"
            os.makedirs(task_val_dir, exist_ok=True)

            df_datasets_stats_task = calc_task_stats(df_seq_hosp)
            df_datasets_stats_task.insert(0, 'Val', val_name)
            df_datasets_stats_task.insert(1, 'Strat', strat_name)

            lst_df_datasets_stats_task.append(df_datasets_stats_task)

            # Save individual stratification
            df_datasets_stats_task.round(1).to_csv(os.path.join(task_val_dir, f"tasks_info_{strat_name}.csv"), index=False)
        
    # Combine all stratifications
    df_datasets_stats_task_cmb = pd.concat(
        lst_df_datasets_stats_task,
        axis=0,
        ignore_index=True
    )
    df_datasets_stats_task_cmb = df_datasets_stats_task_cmb.sort_values(by=['Dataset', 'Val', 'Strat'])

    for val_name in dict_df_seq_strats_task.keys():
        task_val_dir = f"{TASK_DIR}/{val_name}"
        df_datasets_stats_task_cmb_tmp = df_datasets_stats_task_cmb[df_datasets_stats_task_cmb['Val']==val_name]
        df_datasets_stats_task_cmb_tmp.round(1).to_csv(os.path.join(task_val_dir, f"tasks_info_combined.csv"), index=False)

    print(">> EDA for cohort and tasks done!")
