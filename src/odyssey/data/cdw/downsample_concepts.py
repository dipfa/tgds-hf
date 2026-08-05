import os
import time

import pandas as pd

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_data_path, get_seq_data_path
from odyssey.utils.utils import save_args
from odyssey.data.cdw.utils_format import *
from odyssey.data.cdw.utils_visits import filter_visits, get_visits_incl_init_hf
from odyssey.data.cdw.utils_downsample import downsample_ehr_concept

if __name__ == "__main__":
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-dx_level", "--dx_level", type=int, dest="dx_level", default=3, help="Hierarchical diagnosis level.")
    parser.add_argument("-down_sfx", "--down-sfx", type=str, 
    dest="down_sfx", default='down_sfx', help="Suffix of downsampled dir.")
    parser.add_argument("-num_bins", "--num_bins", type=int, dest="num_bins", default=10, help="Number of bins to transform continuous features.")
    parser.add_argument("-use_agg", "--use-aggregation", dest="use_agg", action="store_true", help="Enable aggregation")
    parser.add_argument("-w_vit", "--win-vit", type=float, dest="win_vit", default=1, help="Window size to average VIT events in days.")
    parser.add_argument("-w_lab", "--win-lab", type=float, dest="win_lab", default=1, help="Window size to average LAB events in days.")
    parser.add_argument("-w_med", "--win-med", type=float, dest="win_med", default=1, help="Window size to average MED events in days.")
    args = parser.parse_args()
    print(args)

    params = load_params()

    remove_death = True # If True, remove in-hospital death from sequence
    num_bins = args.num_bins # Number of bins to bin numerical features
    dx_level = args.dx_level # Level 3: I509 -> I50
    pro_level = 3 # AF021 -> AF0

    if args.use_agg:
        windows = {
            'vit': args.win_vit, 
            'lab': args.win_lab,
            'med': args.win_med,
        }
    
    # Load data
    DATA_DIR = get_data_path(args)
    SEQ_DATA_DIR = get_seq_data_path(args)
    FILES_DIR = os.path.join(SEQ_DATA_DIR, "files")
    VOCAB_DIR = os.path.join(SEQ_DATA_DIR, "vocab")

    df_patients = pd.read_parquet(os.path.join(DATA_DIR, "patients.parquet"))
    df_caus = pd.read_parquet(os.path.join(DATA_DIR, "causes.parquet"))
    df_dxs = pd.read_parquet(os.path.join(DATA_DIR, "diagnosis.parquet"))
    df_visits = pd.read_parquet(os.path.join(DATA_DIR, "visits.parquet"))
    df_procs = pd.read_parquet(os.path.join(DATA_DIR, "procedures.parquet"))
    ehr_inpatient = pd.read_parquet(os.path.join(FILES_DIR, "inpatient.parquet"))
    ehr_vitals = pd.read_parquet(os.path.join(FILES_DIR, "vitals.parquet"))
    ehr_labs = pd.read_parquet(os.path.join(FILES_DIR, "labs.parquet"))
    ehr_meds = pd.read_parquet(os.path.join(FILES_DIR, "meds.parquet"))
    ehr_bmis = pd.read_parquet(os.path.join(FILES_DIR, "bmis.parquet"))

    # Create data dir
    FILES_DIR_FILT = os.path.join(f"{SEQ_DATA_DIR}_{args.down_sfx}", "files")
    VOCAB_DIR_FILT = os.path.join(f"{SEQ_DATA_DIR}_{args.down_sfx}", "vocab")
    os.makedirs(FILES_DIR_FILT, exist_ok=True)
    os.makedirs(VOCAB_DIR_FILT, exist_ok=True)

    T0 = time.time()
    # ---------------------
    # 1. Preprocessing
    # ---------------------
    # Map prefixes
    #  DX
    df_dxs['diagnosis_pfx'] = df_dxs['diagnosis'].str[:dx_level]

    #  PRO: AF021 -> AFZ
    df_procs['procedure_pfx'] = df_procs['procedure_code'].str[:pro_level]
    df_procs['procedure_pfx'] = df_procs['procedure_pfx'].apply(map_proc_prefix)
    
    # Filter data
    #  Pre-filter all visits
    df_dxs_visits, df_hos_visits = filter_visits(df_visits, df_patients, df_dxs, params, remove_death, FILES_DIR_FILT)
    
    #  Check pre-filter stage
    print("Unique patients Dx :", df_dxs_visits['patient_id'].nunique())
    print("Unique patients Enc:", df_hos_visits['patient_id'].nunique())
    text = 'We have not the same unique patients in diagnosis and visits'
    assert df_dxs_visits['patient_id'].nunique() == df_hos_visits['patient_id'].nunique(), text
    
    if args.trajectory == "initial":
        df_dxs_visits, df_hos_visits = get_visits_incl_init_hf(df_dxs_visits, df_hos_visits, args.cpus, params)
        assert df_dxs_visits['patient_id'].nunique() == df_hos_visits['patient_id'].nunique(), text

    df_cau_visits = df_caus[df_caus['activity_id'].isin(df_hos_visits['activity_id'])]
                                  
    df_procs = df_procs[df_procs['patient_id'].isin(df_dxs_visits['patient_id'])]
    df_procs = df_procs[(df_procs['procedure_date'] >= params['STUDY_START']) & (df_procs['procedure_date'] <= params['STUDY_END'])]

    # ---------------------
    # 2. Format and downsample sequential data
    # ---------------------
    ehr_causes, causes_standardized = format_causes(df_hos_visits, df_cau_visits, params['causes'])
    ehr_conditions = format_conditions(df_dxs_visits)
    ehr_encounters = format_encounters(df_hos_visits) # NB: Encounters can be adjusted (e.g., single rare Dx event is removed)
    ehr_diagnoses = format_diagnoses(df_dxs_visits, code_col='diagnosis_pfx')
    ehr_procedures = format_procedures(df_procs, ehr_encounters, code_col='procedure_pfx')
    
    # Summarize statistics
    if args.use_agg:
        ehr_vitals = downsample_ehr_concept(ehr_vitals, ehr_encounters, feat_name='vit', win=windows['vit'], n_cpus=args.cpus)
        ehr_labs = downsample_ehr_concept(ehr_labs, ehr_encounters, feat_name='lab', win=windows['lab'], n_cpus=args.cpus)
        ehr_meds = downsample_ehr_concept(ehr_meds, ehr_encounters, feat_name='med', win=windows['med'], n_cpus=args.cpus)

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
    causes_standardized.to_csv(os.path.join(FILES_DIR_FILT, "causes_codes_standardized.csv"), index=False)
    save_files(ehr_files, vocab_files, FILES_DIR_FILT, VOCAB_DIR_FILT)
    save_args(f"{SEQ_DATA_DIR}_{args.down_sfx}", args)
    
    T1 = time.time()
    
    print(f">> Data downsampled! ({T1-T0:.2f} secs)!")
    