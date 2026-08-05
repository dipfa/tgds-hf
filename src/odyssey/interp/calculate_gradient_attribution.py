# Modified by dipfa

import os
import time

import numpy as np
import pandas as pd
import torch

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.data.tokenizer import ConceptTokenizer
from odyssey.interp.attribution import Attribution
from odyssey.interp.utils import get_type_id_mapping
from odyssey.models.model_utils import (
    load_config,
    load_finetune_data,
    load_model,
)
from odyssey.utils.utils import seed_everything

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    OUTPUT_DIR = get_output_path(args)

    # Overwrite args with experiment args
    class exp:
        base_dir = f"{args.root}/{args.project}"
        weight_dir = "model_weights" # source dir that stores model ckpt
        task = "mortality_1year"
        dataset = args.datset
        trajectory = "initial"
        variant = "seq_bin10_dx3"
        model_type = "cehr_bert" # {cehr_bert, ehr_mamba}
        cfg = "medium.yaml"
        max_len = 512
        batch_size = 32
        n_samples = 10 # Number of test patients used for calculation
        n_steps = 100 # Number of steps to integrate along
        seed = 23

    exp_name = f"FT_EQ_{exp.max_len}_cfg{exp.cfg.split('.')[0]}"
    TRAJ_DIR = f"{exp.project_dir}/data/{exp.dataset}/{exp.trajectory}"
    MODEL_PATH = f"{exp.project_dir}/{exp.weight_dir}/{exp.dataset}/{exp.trajectory}/{exp.variant}/{exp.task}/{exp.model_type}/{exp_name}/best.ckpt"
    TOKENIZER_PATH = None
    CONFIG_DIR = os.path.join("./src/odyssey/configs/models", exp.model_type, exp.cfg)
    DATA_DIR = f"{TRAJ_DIR}/{exp.variant}/parquet_files"
    VOCAB_DIR = f"{TRAJ_DIR}/{exp.variant}/vocab"
    CODES_DIR= ''
    ID_FILE = f"{TRAJ_DIR}/patient_ids/dataset_EQ_{exp.task}.pkl"
    SEQUENCE_FILE = f"{TRAJ_DIR}/{exp.variant}/parquet_files/patient_sequences/patient_sequences_{exp.max_len}.parquet"
    LABELS_FILE=f"{TRAJ_DIR}/annotations/labels.parquet"
    VALID_SCHEME = "few_shot"
    LABEL_NAME = f"label_{exp.task}"
    NUM_FINETUNE_PATIENTS = "all"
    WITH_TASKS = True

    # Create output dir
    ATT_DIR = f"{OUTPUT_DIR}/attention/{exp.trajectory}/{exp.variant}/{exp.task}/{exp.model_type}"
    os.makedirs(ATT_DIR, exist_ok=True)

    seed_everything(exp.seed)
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("medium")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ====================
    # 1. Load data
    # ====================
    # Load config
    config = load_config(CONFIG_DIR)

    # Load tokenizer
    if TOKENIZER_PATH is not None:
        tokenizer = ConceptTokenizer.load(TOKENIZER_PATH)
    else:
        tokenizer = ConceptTokenizer(data_dir=VOCAB_DIR)
        tokenizer.fit_on_vocab(with_tasks=WITH_TASKS)

    # Load test data
    _, test_data = load_finetune_data(
        ID_FILE,
        SEQUENCE_FILE,
        LABELS_FILE,
        VALID_SCHEME,
        NUM_FINETUNE_PATIENTS,
    )
    test_data.rename(columns={LABEL_NAME: "label"}, inplace=True)

    # Load model
    model = load_model(
        exp.model_type,
        MODEL_PATH,
        tokenizer=tokenizer,
        pre_model_config=config["model"],
        fine_model_config=config["model_finetune"],
        device=DEVICE,
        load_finetune=True
    )
    
    # ====================
    # 2. Calculate gradients
    # ====================
    # Take sample data points
    np.random.seed(exp.seed)
    test_data_sample = test_data.sample(exp.n_samples)

    gradient_attr = Attribution(
        test_data_sample,
        model,
        tokenizer,
        DEVICE,
        type_id_mapping=get_type_id_mapping(),
        max_len=exp.max_len,
        batch_size=exp.batch_size,
        n_steps=exp.n_steps,
        codes_dir=CODES_DIR,
    )

    # Average attribution for tokens
    t0 = time.time()
    token_avg = gradient_attr.average_tokens_attr()
    t1 = time.time()
    print(f">> Calculate gradient attributions for tokens: ({t1-t0:.4f} secs)")
    
    # Average attribution for embeddings
    t0 = time.time()
    embedding_avg = gradient_attr.average_embeddings_attr()
    t1 = time.time()
    print(f">> Calculate gradient attributions for embeddings: ({t1-t0:.4f} secs)")
    
    df_token_avg = pd.DataFrame(token_avg.items(), columns=['token', 'attr_avg']).round(4)
    df_embedding_avg = pd.DataFrame(embedding_avg.items(), columns=['embeddings', 'attr_avg']).round(4)
    df_token_avg.to_csv(os.path.join(ATT_DIR, "gradient_tokens.csv"), index=False)
    df_embedding_avg.to_csv(os.path.join(ATT_DIR, "gradient_embeddings.csv"), index=False)
    
    # ====================
    # 3. Visualize gradients
    # ====================
    vis_int = gradient_attr.visualize_integrated_gradients(
        max_rows=10,
        task_name=f"post-discharge {exp.task.split('_')[0]}",
    )
    
    vis_exp = gradient_attr.visualize_expected_gradients(
        max_rows=10,
        num_baselines=5,
        task_name=f"post-discharge {exp.task.split('_')[0]}",
    )
    
    # Save visualisations
    with open(os.path.join(ATT_DIR, f"vis_int.html"), "w") as file:
        file.write(vis_int.data)
    
    with open(os.path.join(ATT_DIR, f"vis_exp.html"), "w") as file:
        file.write(vis_exp.data)
