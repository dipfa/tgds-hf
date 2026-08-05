import os
from typing import Tuple

import pandas as pd

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eval.utils_cfg import LEG_MODELS

def get_train_time(df: pd.DataFrame, mode: str) -> Tuple[pd.Series, int]:
    train_epoch_time = df[~df['train_epoch_time'].isna()]['train_epoch_time'].reset_index(drop=True)
    
    # NB: FT logger stores already epoch +1 due to test set
    offset = 0 if mode == 'FT' else 1 
    epochs = int(df['epoch'].max() + offset)

    return train_epoch_time, epochs

def load_time_measurements(args):
    fac = 60 # in minutes

    time_metrics_lst = []
    for t_id, (task, trajectory, variant) in enumerate(zip(args.tasks, args.trajectories, args.variants)):
        for model in args.models:
            for cfg in args.configs:
                for max_len in args.max_lengths:
                    exp_dir = "model_weights" if (cfg == 'medium') & (max_len == 512) else args.exp_dir
                    time_metrics = {
                        "T_ID": t_id,
                        "Model": LEG_MODELS[model],
                        "S": cfg.capitalize(),
                        "C": max_len,
                    }

                    for mode in args.modes:
                        exp_name = f"{mode}_EQ_{max_len}_cfg{cfg}"

                        file = (
                            f"{args.base_dir}/"
                            f"{exp_dir}/"
                            f"{args.dataset}/"
                            f"{trajectory}/"
                            f"{variant}/"
                            f"{task}/"
                            f"{model}/"
                            f"{exp_name}/"
                            f"logger/{mode}/metrics.csv"
                        )

                        df_logger = pd.read_csv(file)

                        epoch_time, epochs = get_train_time(df_logger, mode)

                        time_metrics[f"{mode}_epochs"] = epochs
                        time_metrics[f"{mode}_time_total_min"] = epoch_time.sum() / fac
                        time_metrics[f"{mode}_time_avg_sec"] = epoch_time.mean()
                                        
                    time_metrics_lst.append(time_metrics)

    df_time = pd.DataFrame(time_metrics_lst)

    df_time[['PT_epochs', 'FT_epochs']] = df_time[['PT_epochs', 'FT_epochs']].astype(int)

    return df_time

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    class exp:
        base_dir = f"{args.root}/{args.project}"
        exp_dir = "exp_ablation_context"
        tasks = ["instability_1year", "mortality_1year"]
        dataset = args.dataset
        trajectories = ["initial", "initial"]
        variants = ["seq_bin10_dx3", "seq_bin10_dx3"]
        models = ["cehr_bert", "cehr_modernbert", "cehr_xlnet", "ehr_llama", "ehr_mamba", "ehr_mamba2"]
        configs = ["tiny", "small", "medium"]
        max_lengths = [128, 256, 512]
        modes = ["PT", "FT"]

    # Create output_dir
    OUTPUT_DIR = get_output_path(args)
    PROF_DIR = f"{OUTPUT_DIR}/profiling/execution_time"
    os.makedirs(PROF_DIR, exist_ok=True)

    # ---------------------
    # 1. Load time measurements
    # ---------------------
    df_time_measurements = load_time_measurements(exp)

    df_time_measurements['Model'] = pd.Categorical(df_time_measurements['Model'], categories=[LEG_MODELS[m] for m in exp.models], ordered=True)
    df_time_measurements['S'] = pd.Categorical(df_time_measurements['S'], categories=[c.capitalize() for c in exp.configs], ordered=True)

    df_time_measurements = df_time_measurements.round(1)

    df_time_measurements.to_csv(f"{PROF_DIR}/time_measurements.csv", index=False)

    for mode in exp.modes:
        df_time_measurements_pivot = df_time_measurements.pivot(
            index=['T_ID', 'C', 'S'], 
            columns='Model', 
            values=[f"{mode}_time_total_min", f"{mode}_epochs"]
        )

        df_time_measurements_pivot.to_csv(f"{PROF_DIR}/{mode}_time_measurements.csv")
    