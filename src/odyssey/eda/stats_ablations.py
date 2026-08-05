import os
from typing import List
import re
from dataclasses import dataclass

import pandas as pd
import matplotlib.pyplot as plt

from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eda.utils_stats import (
    _extract_info,
    _calc_encounter_gap,
    _get_iqr
)

DPI = 600
FS_TXT = 8

def calc_stats_context_length(exp, stats_dir: str) -> pd.DataFrame:
    """Calculate the descriptive statistics for the ablation of context length."""
    variants_stats_context = []
    for tr_id, traj in enumerate(exp.trajectories):
        for v_id, variant in enumerate(exp.ctx_variants):
            for max_len in exp.ctx_max_lengths:
                path = f"{exp.base_dir}/data/{exp.dataset}/{traj}"

                df_seq = pd.read_parquet(f"{path}/{variant}/parquet_files/patient_sequences/patient_sequences_{max_len}.parquet")
                encounters = pd.read_csv(f"{path}/{variant}/files/encounters_merged.csv")
                
                df_seq = _extract_info(df_seq, col='age', max_len=max_len)
                df_seq = _calc_encounter_gap(df_seq, encounters)

                stats = {
                    'TR_ID': tr_id, 
                    'V_ID': v_id,
                    'Traj': traj,
                    'Variant': variant,
                    'C': max_len,
                    'T': _get_iqr(df_seq, 'token_length'),
                    'V': _get_iqr(df_seq, 'num_visits'),
                    'Gap': _get_iqr(df_seq, 'duration'), # duration in days
                    #'Age (right-sided)': _get_iqr(df_seq, 'age_end'),
                    #'ΔAge': _get_iqr(df_seq, 'age_delta'),
                }
                variants_stats_context.append(stats)

        df_variants_stats_context = pd.DataFrame(variants_stats_context)
        df_variants_stats_context.round(3).to_csv(os.path.join(stats_dir, 'ablation_context_length.csv'), index=False)

    return df_variants_stats_context

def calc_stats_history(exp, stats_dir: str) -> pd.DataFrame:
    """Calculate the descriptive statistics for the ablation of temporal preprocessing techniques (history)."""
    variant_base = 'seq_bin10_dx3'

    max_len = exp.hist_max_len

    variants_stats_time = []
    for tr_id, traj in enumerate(exp.trajectories):
        for v_id, variant in enumerate(exp.hist_variants):
            path = f"{exp.base_dir}/data/{exp.dataset}/{traj}"

            df_seq = pd.read_parquet(f"{path}/{variant}/parquet_files/patient_sequences/patient_sequences_{max_len}.parquet")
            encounters = pd.read_csv(f"{path}/{variant_base}/files/encounters_merged.csv")
            
            df_seq = _extract_info(df_seq, col='age', max_len=max_len)
            df_seq = _calc_encounter_gap(df_seq, encounters)

            stats = {
                'TR_ID': tr_id, 
                'V_ID': v_id,
                'Traj': traj,
                'Variant': variant,
                'C': max_len,
                'T': _get_iqr(df_seq, 'token_length'),
                'V': _get_iqr(df_seq, 'num_visits'),
                'Gap': _get_iqr(df_seq, 'duration'), # duration in days
                #'Age (right-sided)': _get_iqr(df_seq, 'age_end'),
                #'ΔAge': _get_iqr(df_seq, 'age_delta'),
            }
            variants_stats_time.append(stats)

        df_variants_stats_time = pd.DataFrame(variants_stats_time)
        df_variants_stats_time.round(3).to_csv(os.path.join(stats_dir, 'ablation_time.csv'), index=False)

    return df_variants_stats_time

def plot_stats_context(df_tmp: pd.DataFrame, traj_names: List[str], stats_dir: str):
    yticks = [
        '128', '256', '512', '1024'
    ]
    ylabel = 'Context length'

    df_tmp = df_tmp.copy()

    features = ['T', 'Gap']*2
    xlabels = ['Tokens', 'Longitudinal gap $\Delta$Days']*2

    _, axes = plt.subplots(2, 2, figsize=(4, 3), sharey=True)
    for j, ax in enumerate(axes.flat):
        tr_id = 0 if j < 2 else 1
        df_feat = df_tmp[df_tmp['TR_ID']==tr_id].reset_index()

        for i, row in df_feat.iterrows():
            s = row[features[j]]
            iqr_values = tuple(map(int, re.findall(r'\d+', s)))
            median, low, high = iqr_values
            y = len(df_feat)-1-i  # vertical position
            ax.hlines(y, low, high, color='skyblue', linewidth=2)  # IQR line
            ax.plot(median, y, '.', color='k')                     # median dot
            bracket_height = 0.2
            ax.vlines(low, y - bracket_height, y + bracket_height, color='black', linewidth=1)
            ax.vlines(high, y - bracket_height, y + bracket_height, color='black', linewidth=1)
            ax.set_title(f"Trajectory: {traj_names[tr_id]}", fontsize=FS_TXT)
        
        # Formatting
        ax.set_yticks(range(len(df_feat)))
        ax.set_yticklabels(yticks[::-1])
        if j % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_TXT)
        if j > 1:
            ax.set_xlabel(xlabels[j], fontsize=FS_TXT)
        ax.tick_params(axis='x', labelsize=FS_TXT) 
        ax.tick_params(axis='y', labelsize=FS_TXT) 

        ax.grid(True, axis='x', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(stats_dir, 'ablation_context_length_cmp.pdf'), dpi=DPI, bbox_inches='tight')

def plot_stats_history(df_tmp: pd.DataFrame, traj_names: List[str], stats_dir: str):
    yticks = [
        '$H_{t=0}$', '$H_{t\leq1\mathrm{y}}$', '$H_{t\leq3\mathrm{y}}$',
        '$H_{t\leq C}$', '$H_{t\leq C,w=1\mathrm{d}}$', '$H_{t\leq C,w=2\mathrm{d}}$'
    ]
    ylabel = '' # No label required

    df_tmp = df_tmp.copy()

    features = ['T', 'Gap']*2
    xlabels = ['Tokens', 'Longitudinal gap $\Delta$Days']*2

    _, axes = plt.subplots(2, 2, figsize=(4, 3), sharey=True)
    for j, ax in enumerate(axes.flat):
        tr_id = 0 if j < 2 else 1
        df_feat = df_tmp[df_tmp['TR_ID']==tr_id].reset_index()

        for i, row in df_feat.iterrows():
            s = row[features[j]]
            iqr_values = tuple(map(int, re.findall(r'\d+', s)))
            median, low, high = iqr_values
            y = len(df_feat)-1-i  # vertical position
            ax.hlines(y, low, high, color='skyblue', linewidth=2)  # IQR line
            ax.plot(median, y, '.', color='k')                     # median dot
            bracket_height = 0.2
            ax.vlines(low, y - bracket_height, y + bracket_height, color='black', linewidth=1)
            ax.vlines(high, y - bracket_height, y + bracket_height, color='black', linewidth=1)
            ax.set_title(f"Trajectory: {traj_names[tr_id]}", fontsize=FS_TXT)
        
        # Formatting
        ax.set_yticks(range(len(df_feat)))
        ax.set_yticklabels(yticks[::-1])
        if j % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_TXT)
        if j > 1:
            ax.set_xlabel(xlabels[j], fontsize=FS_TXT)
        ax.tick_params(axis='x', labelsize=FS_TXT) 
        ax.tick_params(axis='y', labelsize=FS_TXT) 

        ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(stats_dir, 'ablation_time_cmp.pdf'), dpi=DPI, bbox_inches='tight')

if __name__ == '__main__':
    # ------------------------------------------
    # 0. Preparation
    # ------------------------------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    @dataclass(frozen=True)
    class Experiment:
        base_dir: str = f"{args.root}/{args.project}"
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = ("initial", "recent")
        ctx_variants: tuple[str, ...] = ("seq_bin10_dx3", )
        ctx_max_lengths: tuple[int, ...] = (128, 256, 512, 1024)
        hist_variants: tuple[str, ...] = (
            "seq_bin10_dx3_t0",
            "seq_bin10_dx3_t1",
            "seq_bin10_dx3_t3",
            "seq_bin10_dx3",
            "seq_bin10_dx3_w1",
            "seq_bin10_dx3_w2",
        )
        hist_max_len: int = 512

    exp = Experiment()

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    ABL_DIR = f"{OUTPUT_DIR}/stats/ablations" 
    os.makedirs(ABL_DIR, exist_ok=True)

    # ------------------------------------------
    # 1. Calculate ablation-specific statistics
    # ------------------------------------------
    # Ablation: context length
    df_datasets_stats_context = calc_stats_context_length(exp, ABL_DIR)

    # Abation: temporal preprocessing
    df_datasets_stats_time = calc_stats_history(exp, ABL_DIR)

    # Visualizations
    traj_names = ['Init HF Dx', 'Recent Dx']
    plot_stats_context(df_datasets_stats_context, traj_names, ABL_DIR)
    plot_stats_history(df_datasets_stats_time, traj_names, ABL_DIR)

    print(">> EDA for ablations done!")
