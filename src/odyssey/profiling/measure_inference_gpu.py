import os
import time
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import utils

utils.logging.set_verbosity_error()  # Suppress standard warnings

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_seq_data_path
from odyssey.data.dataset import PretrainDataset, PretrainDatasetDecoder
from odyssey.data.dataset import FinetuneDataset, FinetuneDatasetDecoder
from odyssey.data.tokenizer import ConceptTokenizer
from odyssey.models.model_utils import (
    load_config,
    load_pretrain_data,
    load_finetune_data,
    load_model,
    split_patient_wise
)

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()

    # Add arguments
    parser.add_argument('--project_dir', type=str, default='/workspace/data/ehrformer', help='Project dir.')
    parser.add_argument('--weight_dir', type=str, default='model_weights', help='Weight dir that stores model .ckpt')
    parser.add_argument('--task', type=str, default='mortality_1year', choices=['instability_1year', 'mortality_1year'], help='Clinical prediction tasks')
    parser.add_argument('--cfg', type=str, default='medium.yaml', choices=['tiny.yaml', 'small.yaml', 'medium.yaml'],  help='Model configuration')
    parser.add_argument('--model_type', type=str, default='cehr_bert', choices=['cehr_bert', 'cehr_xlnet', 'cehr_modernbert', 'ehr_llama', 'ehr_mamba', 'ehr_mamba2'], help='Trained model architecture')
    parser.add_argument('--batch_size', type=float, default=32, help='Chosen batch size')
    parser.add_argument('--seed', type=int, default=42, help='Seed split for reproducability')
    parser.add_argument('--val_size', type=float, default=0.1, help='Validation split size')
    parser.add_argument('--runs', type=int, default=5, help='Number of experiment runs')
    parser.add_argument('--mode', type=str, default='FT', choices=['PT', 'FT'], help='Model mode (pretrain or finetune)')

    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    SEQ_DATA_DIR = get_seq_data_path(args)
    TRAJ_DIR = os.path.dirname(SEQ_DATA_DIR)
    
    PROJECT_DIR = args.project_dir
    TOKENIZER_PATH = None
    CONFIG_DIR = os.path.join("./src/odyssey/configs/models", args.model_type, args.cfg)
    exp_name = f"{args.mode}_EQ_{args.max_length}_cfg{args.cfg.split('.')[0]}"
    MODEL_PATH = f"{PROJECT_DIR}/{args.weight_dir}/{args.dataset}/{args.trajectory}/{args.variant}/{args.task}/{args.model_type}/{exp_name}/best.ckpt"
    VOCAB_DIR = f"{SEQ_DATA_DIR}/vocab"
    CODES_DIR= ''
    ID_FILE = f"{TRAJ_DIR}/patient_ids/dataset_EQ_{args.task}.pkl"
    SEQUENCE_FILE = f"{SEQ_DATA_DIR}/parquet_files/patient_sequences/patient_sequences_{args.max_length}.parquet"
    LABELS_FILE = f"{TRAJ_DIR}/annotations/labels.parquet"
    VALID_SCHEME = "few_shot"
    LABEL_NAME = f"label_{args.task}"
    NUM_FINETUNE_PATIENTS = "all"
    WITH_TASKS = True

    # Create output dir
    INF_DIR = os.path.join(PROJECT_DIR, "inference_gpu", args.dataset, args.trajectory, args.variant, args.task, args.model_type)
    os.makedirs(INF_DIR, exist_ok=True)

    # ---------------------
    # 1. Loading phase
    # ---------------------
    # Load tokenizer
    if TOKENIZER_PATH is not None:
        tokenizer = ConceptTokenizer.load(TOKENIZER_PATH)
    else:
        tokenizer = ConceptTokenizer(data_dir=VOCAB_DIR)
        tokenizer.fit_on_vocab(with_tasks=WITH_TASKS)

    conv = 1024**2 # conversation factor: bytes into memory in MiB
    
    # Load config
    config = load_config(CONFIG_DIR)
    config['model']['max_seq_length'] = args.max_length

    # Load model
    if args.mode == 'PT':
        # Prepare train inputs
        pre_data = load_pretrain_data(
            ID_FILE,
            SEQUENCE_FILE,
            LABELS_FILE
        )

        pre_train, _ = split_patient_wise(pre_data, args, f"label_{args.task}")

        if args.model_type in ['ehr_mamba', 'ehr_mamba2']:
            dataset = PretrainDatasetDecoder(
                data=pre_train,
                tokenizer=tokenizer,
                max_len=args.max_length,
            )
        else:
            dataset = PretrainDataset(
                data=pre_train,
                tokenizer=tokenizer,
                max_len=args.max_length,
                mask_prob=config['train']['mask_prob']
            )
    elif args.mode == 'FT':
        # Prepare test inputs
        _, fine_test = load_finetune_data(
            ID_FILE,
            SEQUENCE_FILE,
            LABELS_FILE,
            VALID_SCHEME,
            NUM_FINETUNE_PATIENTS,
        )

        if args.model_type in ['ehr_mamba', 'ehr_mamba2']:
            dataset = FinetuneDatasetDecoder(
                data=fine_test,
                tokenizer=tokenizer,
                tasks=[args.task],
                balance_guide=None,
                max_len=args.max_length,
            )
        else:
            fine_test.rename(columns={LABEL_NAME: "label"}, inplace=True)
            
            dataset = FinetuneDataset(
                data=fine_test,
                tokenizer=tokenizer,
                max_len=args.max_length,
            )

    # Create dataloader
    data_loader = DataLoader(dataset, batch_size=args.batch_size)
    batch = next(iter(data_loader)) # first batch
    
    patient_inputs = (
        batch["concept_ids"].to(DEVICE),
        batch["type_ids"].to(DEVICE),
        batch["time_stamps"].to(DEVICE),
        batch["sexs"].to(DEVICE),
        batch["ages"].to(DEVICE),
        batch["bmis"].to(DEVICE),
        batch["visit_orders"].to(DEVICE),
        batch["visit_segments"].to(DEVICE),
    )
    patient_labels = batch["labels"].to(DEVICE)

    if args.model_type not in ['ehr_mamba', 'ehr_mamba2']:
        patient_attention_mask = batch["attention_mask"].to(DEVICE)

    model = load_model(
        model_type=args.model_type,
        model_path=MODEL_PATH,
        tokenizer=tokenizer,
        pre_model_config=config["model"],
        fine_model_config=config["model_finetune"],
        device=DEVICE,
        load_finetune=True if args.mode == 'FT' else False
    )
    
    # ---------------------
    # 2. Experiment phase
    # ---------------------
    lst = []
    for n in range(args.runs+1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)

        memory_before = torch.cuda.memory_allocated(DEVICE)
        
        with torch.no_grad():
            if args.model_type in ['cehr_bert', 'cehr_xlnet', 'cehr_modernbert']:
                t0 = time.time()
                if args.model_type not in ['ehr_mamba', 'ehr_mamba2']:
                    y_pred = model(
                        patient_inputs,
                        attention_mask=patient_attention_mask,
                        labels=patient_labels,
                        output_hidden_states=True,
                        return_dict=True
                    )
                else:
                    y_pred = model(
                        patient_inputs,
                        labels=patient_labels,
                        output_hidden_states=True,
                        return_dict=True
                    )                 
                t1 = time.time()
            elif args.model_type in [ 'ehr_llama', 'ehr_mamba', 'ehr_mamba2']:
                t0 = time.time()
                y_pred = model(
                    patient_inputs,
                    labels=patient_labels,
                    output_hidden_states=True,
                    return_dict=True,
                )
                t1 = time.time()
                
        memory_after = torch.cuda.memory_allocated(DEVICE)  
        memory_peak = torch.cuda.max_memory_allocated(DEVICE)
        memory_peak_reserved = torch.cuda.max_memory_reserved(DEVICE)

        metrics = {
            'r_id': n,
            'model': args.model_type,
            'cfg': args.cfg.split('.')[0],
            'time': (t1-t0),
            'memory_before': memory_before / conv,
            'memory_after': memory_after / conv,
            'memory_peak': memory_peak / conv,
            'memory_peak_reserved': memory_peak_reserved / conv
        }
        lst.append(metrics)

    df_metrics = pd.DataFrame(lst)
    for mem in ['memory_before', 'memory_after', 'memory_peak', 'memory_peak_reserved']:
        df_metrics[mem] = df_metrics[mem].round(0).astype(int)
    df_metrics['time'] = df_metrics['time'].round(4)
    
    df_metrics.to_csv(os.path.join(INF_DIR, f"{exp_name}.csv"), index=False)

    print(">> GPU memory and inference measured!")
    