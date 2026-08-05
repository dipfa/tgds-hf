"""NOTE: This script assumes that the EHR data was already preprocessed in the correct format."""

import os
import time

import pandas as pd

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_data_path, get_seq_data_path
from odyssey.utils.utils import save_args
from odyssey.data.cdw.utils_format import *
from odyssey.data.cdw.utils_visits import filter_visits, get_visits_incl_init_hf

if __name__ == "__main__":
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-dx_level", "--dx_level", type=int, dest="dx_level", default=3, help="Hierarchical diagnosis level.")
    parser.add_argument("-num_bins", "--num_bins", type=int, dest="num_bins", default=10, help="Number of bins to transform continuous features.")
    args = parser.parse_args()
    print(args)

    params = load_params()

    remove_death = True # If True, remove in-hospital death from sequence
    num_bins = args.num_bins # Number of bins to bin numerical features
    dx_level = args.dx_level # Level 3: I509 -> I50
    pro_level = 3 # AF021 -> AF0
    med_level = 4 # C03CA01 -> C03C
    
    # Load data
    DATA_DIR = get_data_path(args)

    df_patients = pd.read_parquet(os.path.join(DATA_DIR, "patients.parquet"))
    df_caus = pd.read_parquet(os.path.join(DATA_DIR, "causes.parquet"))
    df_dxs = pd.read_parquet(os.path.join(DATA_DIR, "diagnosis.parquet"))
    df_visits = pd.read_parquet(os.path.join(DATA_DIR, "visits.parquet"))
    df_procs = pd.read_parquet(os.path.join(DATA_DIR, "procedures.parquet"))
    df_vitals = pd.read_parquet(os.path.join(DATA_DIR, "vital_parameters.parquet"))
    df_labs = pd.read_parquet(os.path.join(DATA_DIR, "lab_results.parquet"))
    df_meds = pd.read_parquet(os.path.join(DATA_DIR, "medications.parquet"))
    df_bmis = pd.read_parquet(os.path.join(DATA_DIR, "body_measurements.parquet"))

    # Create data dir
    SEQ_DATA_DIR = get_seq_data_path(args)
    FILES_DIR = os.path.join(SEQ_DATA_DIR, "files")
    VOCAB_DIR = os.path.join(SEQ_DATA_DIR, "vocab")
    os.makedirs(FILES_DIR, exist_ok=True)
    os.makedirs(VOCAB_DIR, exist_ok=True)

    T0 = time.time()
    # ---------------------
    # 1. Preprocessing
    # ---------------------
    # Map prefixes
    #  DX: I509 -> I50
    df_dxs['diagnosis_pfx'] = df_dxs['diagnosis'].str[:dx_level]

    #  PRO: AF021 -> AFZ
    df_procs['procedure_pfx'] = df_procs['procedure_code'].str[:pro_level]
    df_procs['procedure_pfx'] = df_procs['procedure_pfx'].apply(map_proc_prefix)

    #  MED: C03CA01 and intravenous -> 'C03C_J' based on alphabetical order of adm. type
    df_meds['atc_pfx_adm'] = map_med_prefix(
        df_meds, med_level, params['abbreviations']['medications']['administrations']
    )

    # Replace feature names with abbreviations to reduce string length for readability
    df_vitals['vital_parameter_group'].replace(params['abbreviations']['vital_parameters'], inplace=True)
    df_labs['substance_group'].replace(params['abbreviations']['lab_results'], inplace=True)
    
    # Filter data
    #  Pre-filter all visits
    df_dxs_visits, df_hos_visits = filter_visits(df_visits, df_patients, df_dxs, params, remove_death, FILES_DIR)

    #  Check pre-filter stage
    print("Unique patients Dx :", df_dxs_visits['patient_id'].nunique())
    print("Unique patients Enc:", df_hos_visits['patient_id'].nunique())
    text = 'We have not the same unique patients in diagnosis and visits'
    assert df_dxs_visits['patient_id'].nunique() == df_hos_visits['patient_id'].nunique(), text
    
    if args.trajectory == 'initial':
        df_dxs_visits, df_hos_visits = get_visits_incl_init_hf(df_dxs_visits, df_hos_visits, args.cpus, params)
        assert df_dxs_visits['patient_id'].nunique() == df_hos_visits['patient_id'].nunique(), text

    df_cau_visits = df_caus[df_caus['activity_id'].isin(df_hos_visits['activity_id'])]
                                  
    df_patients = df_patients[df_patients['patient_id'].isin(df_dxs_visits['patient_id'])] # Update patients

    df_procs = df_procs[df_procs['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_procs = df_procs[(df_procs['procedure_date'] >= params['STUDY_START']) & (df_procs['procedure_date'] <= params['STUDY_END'])]

    df_vitals = df_vitals[df_vitals['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_vitals = df_vitals[(df_vitals['measure_date'] >= params['STUDY_START']) & (df_vitals['measure_date'] <= params['STUDY_END'])]

    df_labs = df_labs[df_labs['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_labs = df_labs[(df_labs['test_date'] >= params['STUDY_START']) & (df_labs['test_date'] <= params['STUDY_END'])]
    
    df_meds = df_meds[df_meds['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_meds = df_meds[(df_meds['signed_date'] >= params['STUDY_START']) & (df_meds['signed_date'] <= params['STUDY_END'])]

    # Format time data
    t0 = time.time()
    df_vitals['measure_datetime'] = df_vitals['measure_date'].dt.strftime("%Y-%m-%d") + 'T' + df_vitals['measure_time'].astype(str)
    df_labs['measure_datetime'] = df_labs['test_date'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df_meds['measure_datetime'] = df_meds['signed_date'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    t1 = time.time()
    print(f">> VIT/LAB/MED: TFX time: {t1-t0:.4f} secs.")
    
    # ---------------------
    # 2. Format sequential data
    # ---------------------
    med_dict = {
        'name': 'med',
        'atc_pfx_adm': 'codes',
        'measure_datetime': 'dates',
        'total_amount': 'values'
    }
    lab_dict = {
        'name': 'lab',
        'substance_group': 'codes',
        'measure_datetime': 'dates',
        'result': 'values'
    }
    vit_dict = {
        'name': 'vit',
        'vital_parameter_group': 'codes',
        'measure_datetime': 'dates',
        'value': 'values'
    }

    t0 = time.time()
    ehr_inpatient = format_patients(df_patients)
    ehr_causes, causes_standardized = format_causes(df_hos_visits, df_cau_visits, params['causes'])
    ehr_conditions = format_conditions(df_dxs_visits)
    ehr_encounters = format_encounters(df_hos_visits)
    ehr_diagnoses = format_diagnoses(df_dxs_visits, code_col='diagnosis_pfx')
    ehr_procedures = format_procedures(df_procs, ehr_encounters, code_col='procedure_pfx')
    ehr_vitals = format_features(df_vitals, ehr_encounters, vit_dict, args.cpus)
    ehr_labs = format_features(df_labs, ehr_encounters, lab_dict, args.cpus)
    ehr_meds = format_features(df_meds, ehr_encounters, med_dict, args.cpus)
    ehr_bmis = format_bmis(df_bmis, ehr_inpatient, ehr_encounters, params['BMI_ranges'], args.cpus)
    t1 = time.time()

    print(f">> Formatting time: {t1-t0:.2f} secs.")
    
    # ---------------------
    # 3. Build vocabulary
    # ---------------------
    ehr_files = {
        'inpatient': ehr_inpatient,
        'causes': ehr_causes,
        'conditions': ehr_conditions,
        'encounters': ehr_encounters,
        'diagnoses': ehr_diagnoses,
        'procedures': ehr_procedures,
        'vitals': ehr_vitals,
        'labs': ehr_labs,
        'meds': ehr_meds,
        'bmis': ehr_bmis
    }
    
    ehr_files, vocab_files = get_ehr_vocab_files(ehr_files, num_bins, params)

    # ---------------------
    # 4. Store files
    # ---------------------
    causes_standardized.to_csv(os.path.join(FILES_DIR, "causes_codes_standardized.csv"), index=False)
    save_files(ehr_files, vocab_files, FILES_DIR, VOCAB_DIR)
    save_args(SEQ_DATA_DIR, args)
    
    T1 = time.time()
    
    print(f">> Data formatted! ({T1-T0:.2f} sec)")
    