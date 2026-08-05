import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eval.utils_cfg import LEG_MODELS, DPI

def format_inference(df: pd.DataFrame, args) -> pd.DataFrame:
    """Preserve the order defined in args."""
    df['model'] = df['model'].apply(lambda x: LEG_MODELS[x])

    df["model"] = pd.Categorical(
        df["model"],
        categories=[LEG_MODELS[m] for m in args.models],
        ordered=True
    )

    df["mode"] = pd.Categorical(
        df["mode"],
        categories=args.modes,
        ordered=True
    )

    df["cfg"] = pd.Categorical(
        df["cfg"],
        categories=args.configs,
        ordered=True
    )

    return df

def load_inference_measurements(args) -> pd.DataFrame:
    """Load the inference measurements for given arguments args."""
    inference_lst = []
    for mode in args.modes:
        for model in args.models:
            for cfg in args.configs:
                for max_len in args.max_lengths:
                    # Load data
                    fn = f"{mode}_EQ_{max_len}_cfg{cfg}.csv"

                    file = (
                        f"{args.base_dir}/"
                        f"{args.exp_dir}/"
                        f"{args.dataset}/"
                        f"{args.trajectory}/"
                        f"{args.variant}/"
                        f"{args.task}/"
                        f"{model}/"
                        f"{fn}"
                    )

                    df_gpu_tmp = pd.read_csv(file)

                    # Exclude initial warm-up run
                    df_gpu_tmp = df_gpu_tmp[1:]

                    # Add information
                    df_gpu_tmp['C'] = max_len
                    df_gpu_tmp['mode'] = mode

                    # Add to list
                    inference_lst.append(df_gpu_tmp)

    df_inference = pd.concat(inference_lst)

    df_inference = format_inference(df_inference, args)

    return df_inference

def construct_inference_time(df: pd.DataFrame) -> pd.DataFrame:
    df_time_mean = df.groupby(['mode', 'model', 'cfg', 'C'])['time'].mean().reset_index()
    df_time_std = df.groupby(['mode', 'model', 'cfg', 'C'])['time'].std().reset_index()

    df_time = df_time_mean.copy()
    df_time.rename(columns={'time': 'mean'}, inplace=True)
    df_time['std'] = df_time_std['time']

    # sec -> msec
    df_time[['mean', 'std']] *= 1000
    df_time[['mean', 'std']] = df_time[['mean', 'std']].round(1)

    df_time['mean_std'] = (df_time['mean'].astype(str) + "±" + df_time['std'].astype(str))

    return df_time

def construct_inference_gpu(df: pd.DataFrame, r_id: int=1) -> pd.DataFrame:
    df = df[df['r_id']==1]
    return df

def plot_inference_time(df: pd.DataFrame, mode: str, res_dir: str) -> None:
    df = df.copy()

    df = df[df['mode']==mode]
    
    df['setup'] = (df['cfg'].str.capitalize() + "-" + df['C'].astype(str))
    df["setup"] = pd.Categorical(
        df["setup"],
        categories=df["setup"].unique(),
        ordered=True
    )

    # Pivot data
    df_mean = df.pivot(index=['setup'], columns=['model'], values='mean')
    df_std = df.pivot(index=['setup'], columns=['model'], values='std')
    df_mean.columns.name = None
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        df_mean,
        cmap="coolwarm",
        annot=False,
        linewidths=0.5,
        cbar_kws={"label": "Mean inference time in ms/batch"},
        ax=ax,
    )

    # Add custom annotations
    for i in range(df_mean.shape[0]):
        for j in range(df_mean.shape[1]):
            mean = df_mean.iloc[i, j]
            std = df_std.iloc[i, j]

            # Mean
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{mean:.1f}",
                ha="center",
                va="center",
                color='k',
            )

            # ± std
            ax.text(
                j + 0.5,
                i + 0.8,
                f"±{std:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color='k',
            )

    ax.set_ylabel("Configuration")
    ax.set_xlabel("Model")

    plt.tight_layout()

    plt.savefig(f"{res_dir}/{mode}_inference_time.pdf", bbox_inches='tight', dpi=DPI)

def plot_inference_gpu(df: pd.DataFrame, mode: str, models: str, res_dir: str) -> None:
    values = 'memory_peak_reserved'
    cbar_label = "Peak GPU memory in MB"

    df = df[df['mode']==mode]

    df = df.pivot(index=['cfg', 'C'], columns=['model'], values=values)
    df.columns = [LEG_MODELS[m] for m in models]

    df_plot = df.copy()
    df_plot.index = [f"{cfg.capitalize()}-{c}" for cfg, c in df.index]

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        df_plot,
        annot=True,
        fmt="d",
        cmap="coolwarm",
        linewidths=0.5,
        cbar_kws={"label": cbar_label}, 
        annot_kws={"color": "black"}
    )

    plt.ylabel("Configuration")
    plt.xlabel("Model")

    plt.tight_layout()

    plt.savefig(f"{res_dir}/{mode}_inference_gpu.pdf", bbox_inches='tight', dpi=DPI)

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    class exp:
        base_dir = f"{args.root}/{args.project}"
        exp_dir = "inference_gpu"
        task = "mortality_1year"
        dataset = args.dataset
        trajectory = "initial"
        variant = "seq_bin10_dx3"
        models = [
            "cehr_bert", "cehr_modernbert", "cehr_xlnet", 
            "ehr_llama", "ehr_mamba", "ehr_mamba2"
        ]
        max_lengths = [128, 256, 512]
        configs = ['tiny', 'small', 'medium']
        modes = ['PT', 'FT']

    # Create output_dir
    OUTPUT_DIR = get_output_path(args)
    PROF_DIR = f"{OUTPUT_DIR}/profiling/inference"
    os.makedirs(PROF_DIR, exist_ok=True)

    # ---------------------
    # 1. Load inference data
    # ---------------------
    df_inference = load_inference_measurements(exp)
    df_inference_time = construct_inference_time(df_inference)
    df_inference_gpu = construct_inference_gpu(df_inference)

    # ---------------------
    # 2. Process inference data
    # ---------------------
    df_inference_time_pivot = df_inference_time.pivot(index=['mode', 'cfg', 'C'], columns=['model'], values='mean_std').reset_index()
    df_inference_gpu_pivot = df_inference_gpu.pivot(index=['mode', 'cfg', 'C'], columns=['model'], values='memory_peak_reserved').reset_index()

    df_inference_time_pivot.to_csv(f"{PROF_DIR}/inference_time.csv", index=False)
    df_inference_gpu_pivot.to_csv(f"{PROF_DIR}/inference_gpu.csv", index=False)

    for mode in exp.modes:
        plot_inference_time(df_inference_time, mode, PROF_DIR)

    for mode in exp.modes:
        plot_inference_gpu(df_inference_gpu, mode, exp.models, PROF_DIR)
