import os
import time
from typing import List

import numpy as np
import pandas as pd
import torch
from ptflops import get_model_complexity_info

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.utils.utils import seed_everything
from odyssey.data.tokenizer import ConceptTokenizer
from odyssey.models.cehr_bert.model import BertFinetune, BertPretrain
from odyssey.models.cehr_xlnet.model import XlnetFinetune, XlnetPretrain
from odyssey.models.cehr_modernbert.model import ModernbertFinetune, ModernbertPretrain
from odyssey.models.ehr_llama.model import LlamaFinetune, LlamaPretrain
from odyssey.models.ehr_mamba.model import MambaFinetune, MambaPretrain
from odyssey.models.ehr_mamba2.model import Mamba2Finetune, Mamba2Pretrain
from odyssey.models.model_utils import load_config
from odyssey.eval.utils_cfg import LEG_MODELS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(args, config, tokenizer):
    pre_model_config = config["model"]
    pre_model_config["max_seq_length"] = args.max_len
    fine_model_config = config["model_finetune"]

    num_tasks = len(list(args.tasks))
    
    # Create model
    if args.model_type == "cehr_bert":
        pretrained_model = BertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **pre_model_config,
        )
        model = BertFinetune(
            pretrained_model=pretrained_model,
            **fine_model_config,
        )
    elif args.model_type == "cehr_xlnet":
        pretrained_model = XlnetPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **pre_model_config,
        )
        model = XlnetFinetune(
            pretrained_model=pretrained_model,
            num_labels=args.num_labels,
            problem_type=args.problem_type,
            **fine_model_config,
        )
    elif args.model_type == "cehr_modernbert":
        pretrained_model = ModernbertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **pre_model_config,
        )
        model = ModernbertFinetune(
            pretrained_model=pretrained_model,
            num_labels=args.num_labels,
            problem_type=args.problem_type,
            **fine_model_config,
        )
    elif args.model_type == "ehr_llama":
        pretrained_model = LlamaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **pre_model_config,
        )
        model = LlamaFinetune(
            pretrained_model=pretrained_model,
            num_labels=args.num_labels,
            problem_type=args.problem_type,
            **fine_model_config,
        )
    
    elif args.model_type == "ehr_mamba":
        pretrained_model = MambaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            **pre_model_config,
        )
        model = MambaFinetune(
            pretrained_model=pretrained_model,
            num_labels=args.num_labels,
            num_tasks=num_tasks,
            problem_type=args.problem_type,
            **fine_model_config,
        )
    
    elif args.model_type == "ehr_mamba2":
        pretrained_model = Mamba2Pretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            eos_idx=tokenizer.get_eos_token_id(),
            **pre_model_config,
        )
        model = Mamba2Finetune(
            pretrained_model=pretrained_model,
            num_labels=args.num_labels,
            num_tasks=num_tasks,
            problem_type=args.problem_type,
            **fine_model_config,
        )
    
    model.eval()
    model.to(DEVICE)

    return model

def prepare_input(resolution):
    N = 8 # number of keys: concept_ids, type_ids,time_stamps, sexs, bmis, visit_orders, visit_segments
    bs = resolution[0] # batch size
    max_length = resolution[1] # max context length
    inp = tuple(torch.ones(bs, max_length, dtype=torch.long, device=DEVICE) for _ in range(N))

    return inp

def compute_variant_complexity(args):
    TOKENIZER_PATH = None
    WITH_TASKS = True

    complexity_lst = []
    for trajectory in args.trajectories:
        for variant in args.variants:
            for model_type in args.model_types:
                for cfg in args.cfgs:
                    for max_len in args.max_lengths:
                        # Overwrite args
                        args.model_type = model_type
                        args.max_len = max_len
        
                        # Load path
                        CONFIG_DIR = os.path.join("./src/odyssey/configs/models", args.model_type, cfg)
                        VOCAB_DIR = f"{args.project_dir}/data/{args.dataset}/{trajectory}/{variant}/vocab"
            
                        # Load config
                        config = load_config(CONFIG_DIR)
            
                        # Load tokenizer
                        if TOKENIZER_PATH is not None:
                            tokenizer = ConceptTokenizer.load(TOKENIZER_PATH)
                        else:
                            tokenizer = ConceptTokenizer(data_dir=VOCAB_DIR)
                            tokenizer.fit_on_vocab(with_tasks=WITH_TASKS)
                        
                        vocab_size = tokenizer.get_vocab_size()
                        
                        model = get_model(args, config, tokenizer)

                        print(sum(p.numel() for p in model.parameters()))
                        
                        # Calculate complexity
                        macs, params = get_model_complexity_info(
                            model, input_res=(args.batch_size, args.max_len), 
                            input_constructor=prepare_input,
                            as_strings=False, 
                            backend='pytorch',
                            print_per_layer_stat=False,
                            verbose=False
                        )

                        print("---", model_type, cfg, max_len, params, "---")
                        
                        complexity = {
                            'Trajectory': trajectory,
                            'Variant': variant,
                            'Vocab_size': vocab_size,
                            'Model': model_type,
                            'Size': cfg.split('.')[0],
                            'C': max_len,
                            'MACs': macs,
                            'Params': params,
                            'GMACs': np.round(macs/10**9, 1),
                            'GMACs/tokens': np.round((macs/10**9) / max_len, 3),
                            'MParams': np.round(params/10**6, 1)
                        }

                        complexity_lst.append(complexity)
        
    df_complexity = pd.DataFrame(complexity_lst)
    
    return df_complexity

def format_complexity(df_cmp: pd.DataFrame, trajectories: List[str], variants: List[str], max_len: int, metrics: List[str]):
    df_lst = []
    for trajectory in trajectories:
        for variant in variants:
            df_cmp_sub = df_cmp[
                (df_cmp['Trajectory']==trajectory) 
                & (df_cmp['Variant']==variant) 
                & (df_cmp['C']==max_len)
            ]
        
            paras_dict = {}
            for model in df_cmp['Model'].unique():
                df_cmp_sub_model = df_cmp_sub[df_cmp_sub['Model']==model]
                metrics_dict = {}
                for metric in metrics:
                    paras = df_cmp_sub_model[metric].astype(str).tolist()
                    metrics_dict[metric] = "/".join(paras)
        
                paras_dict[LEG_MODELS[model]] = metrics_dict
        
            df_lst.append(paras_dict)
    
    df_init = pd.DataFrame(df_lst[0]).T.reset_index()
    df_recent = pd.DataFrame(df_lst[1]).T.reset_index()
    df = df_init.merge(df_recent, on='index', suffixes=('_Initial', '_Recent'))
    df.rename(columns={'index': 'Model'}, inplace=True)

    return df

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    BASE_DIR = f"{args.root}/{args.project}"
    
    class exp:
        seed = 42
        
        project_dir = BASE_DIR

        dataset = "cdw"

        trajectories = [
            'initial',
            'recent'
        ]

        variants = [
            "seq_bin5_dx3",
            "seq_bin10_dx3",
            "seq_bin5_dx4",
            "seq_bin10_dx4"
        ]

        model_types = [
            "cehr_bert", 
            "cehr_xlnet", 
            "cehr_modernbert", 
            "ehr_llama", 
            "ehr_mamba", 
            "ehr_mamba2"
        ]

        cfgs = ["tiny.yaml", "small.yaml", "medium.yaml"]
        max_lengths = [128, 256, 512]
        batch_size = 32

        num_labels = 2
        problem_type = "single_label_classification"
        tasks = "mortality_1year"
    
    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    CMPLX_DIR = f"{OUTPUT_DIR}/profiling/complexity"
    os.makedirs(CMPLX_DIR, exist_ok=True)

    # ---------------------
    # 1. Measure model complexity (Parameters and GMACs)
    # ---------------------
    seed_everything(seed=exp.seed)

    t0 = time.time()
    df_complexity = compute_variant_complexity(exp)
    t1 = time.time()
    print(f">> Execution time of complexity: {t1-t0:.2f} secs!")
    
    df_complexity.to_csv(os.path.join(CMPLX_DIR, "complexity.csv"), index=False)

    # Format for specific configuration
    variants = ['initial', 'recent']
    datasets = ['seq_bin5_dx3']
    max_len = 512
    metrics = ['MParams', 'GMACs']

    df_complexity_fmt = format_complexity(df_complexity, variants, datasets, max_len, metrics)
    df_complexity_fmt.to_csv(os.path.join(CMPLX_DIR, "complexity_formatted.csv"), index=False)
