import os
from dataclasses import dataclass

from joblib import Parallel, delayed
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eval.utils_cfg import *
from odyssey.eval.utils_eval import (
    get_metric_scorers,
    load_probabilties, 
    bootstrap_results
)

def create_combinations(args, ablations, strat_dict, scorer):
    # Create list of all combinations
    combinations = []
    for t_id, (task, trajectory) in enumerate(zip(args.tasks, args.trajectories)):
            for strat in strat_dict.keys():
                for (abl_id, abl, variant, model, exp_name, voc, hist) in ablations:
                        for score, score_func in scorer.items():
                            cmb = {
                                "base_dir": args.base_dir,
                                "exp_dir": args.exp_dir,
                                "task": task,
                                "dataset": args.dataset, 
                                "trajectory": trajectory,
                                "variant": variant,
                                "exp_name": exp_name,
                                "abl": abl,
                                "strat": strat,
                                "t_id": t_id, 
                                "abl_id": abl_id,
                                "model": model, 
                                "voc": voc,
                                "hist": hist,
                                "score": score, 
                                "score_func": score_func
                            }

                            combinations.append(cmb)

    return combinations

def process_combination_hosp_cross(
        base_dir: str, 
        exp_dir: str, 
        task: str, 
        dataset: str,
        trajectory: str,
        variant: str,
        exp_name: str,
        abl: str,
        strat: str,
        t_id: int, 
        abl_id: str,
        model: str, 
        voc: str, 
        hist: str, 
        score: str, 
        score_func
    ):

    file = (
        f"{base_dir}/"
        f"{exp_dir}/"
        f"{dataset}/"
        f"{trajectory}/"
        f"{variant}/"
        f"{task}/"
        f"{model}/"
        f"{exp_name}/"
        f"{strat}/test_outputs.pkl"
    )

    if not os.path.exists(file):
        return None, file

    res = load_probabilties(file, model)

    boot = bootstrap_results(res['labels'], res['probas'][:, 1], score_func=score_func)

    row = {
        "T_ID": t_id,
        "abl_id": abl_id,
        "abl": abl,
        "exp_name": exp_name,
        "strat": strat,
        "Variant": variant, 
        "Task": task,
        "Model": model,
        "C": exp_name.split("_")[2],
        "S": exp_name.split("cfg")[1].capitalize(),
        "Vocabulary": voc,
        "History": hist,
        "Score": score,
        **boot
    }

    return pd.DataFrame([row]), None

def plot_line_comparison(df: pd.DataFrame, score: str, best_model: str, out_dir: str) -> None:
    # Custom configurations
    W = 8
    H = 3.5
    MS = 8
    ALPHA = 0.67

    X_LIMITS = {
        'AUPRC': {0: [0.48, 0.58], 1: [0.48, 0.58]},
        'AUROC': {0: [0.63, 0.68], 1: [0.74, 0.82]},
        'Brier': {0: [0.215, 0.23], 1: [0.14, 0.17]}
    }

    xgap = 0.005

    MARKER_ABL = {
        'Coarse': 'v',
        'Fine': '^',

        'Trunc. (1y)': 'X',
        'Agg. (1d)': 'P',
        
        'Tiny': 's',
        'Small': 'D',
        'Medium': 'o'
    }

    # Prepare data
    LEG_MODELS_reserved = {v: k for k, v in LEG_MODELS.items()}
    df['model'] = df['Model'].map(LEG_MODELS_reserved)

    df_scr = df[df['Score']==score]

    n_tasks = df_scr['T_ID'].nunique()
    strats = df_scr['strat'].unique()
    models = df_scr['model'].unique()

    # sort plot order: plot first listed on model on top ordered by first to last stratification
    strats = strats[::-1]
    models = models[::-1]

    # Plot scores
    fig, axes = plt.subplots(1, n_tasks, figsize=(W, H), sharey=True)
    for t_id in range((n_tasks)):
        ax = axes[t_id]

        y_ticks_lst = []
        y_pos_lst = []
        for j, strat in enumerate(strats):
            for i, model in enumerate(models):
                df_tmp = df_scr[
                    (df_scr['T_ID']==t_id)
                    & (df_scr['model']==model) 
                    & (df_scr['strat']==strat)
                ]

                x_pos = df_tmp['mean'].values
                y_pos = [i+j*0.25] * len(x_pos)

                ax.plot(x_pos, y_pos, '-', c=COLORS_MODELS[model])

                # highlight configuration specific marker
                for a, abl in enumerate(df_tmp['abl']):
                    ax.plot(
                        x_pos[a], y_pos[a], c=COLORS_MODELS[model], 
                        mec='k', marker=MARKER_ABL[abl], ms=MS, alpha=ALPHA
                    )

                y_pos_lst.extend([y_pos[-1]])

            yticks = [f"{LEG_MODELS[m]} ({strat})" for m in models]
            y_ticks_lst.extend(yticks)
                
        ax.set_xlabel(score, fontsize=FS_TXT)
        ax.set_yticks(y_pos_lst, y_ticks_lst)
        ax.set_title(TITLES_LONG[t_id], fontsize=FS_TXT)
        ax.tick_params(axis='x', labelsize=FS_TXT) 
        ax.tick_params(axis='y', labelsize=FS_TXT) 
        ax.grid(axis='y')

        xmin = X_LIMITS[score][t_id][0]
        xmax = X_LIMITS[score][t_id][1]

        if score == 'Brier':
            ax.set_xlim(xmin, xmax)
        else:
            ax.set_xlim(xmin-xgap, xmax+xgap)

        if t_id == 0:
            ax.set_ylabel('Model architecture', fontsize=FS_TXT)
        
    # Add custom legend
    legend_elements_vocab = [
        Line2D([0], [0], marker='v', color='black', linestyle='None',
            markersize=MS-2, label='Coarse'),
        Line2D([0], [0], marker='^', color='black', linestyle='None',
            markersize=MS-2, label='Fine')
    ]

    legend_elements_time = [
        Line2D([0], [0], marker='X', color='black', linestyle='None',
            markersize=MS-2, label='Truncation (1y)'),
        Line2D([0], [0], marker='P', color='black', linestyle='None',
            markersize=MS-2, label='Aggregation (1d)')
    ]

    legend_elements_cfg = [
        Line2D([0], [0], marker='s', color='black', linestyle='None',
            markersize=MS-2, label='Tiny ($C=128$)'),
        Line2D([0], [0], marker='D', color='black', linestyle='None',
            markersize=MS-2, label='Small ($C=256$)'),
        Line2D([0], [0], marker='o', color='black', linestyle='None',
            markersize=MS-2, label='Medium ($C=512$)'),
        Line2D([0], [0], marker='o', color=COLORS_MODELS[best_model], linestyle='None',
            markersize=MS-2, label='TGDS-HF', mec='k'),
    ]

    fig.legend(
        handles=legend_elements_vocab, 
        ncols=1, 
        loc='upper left', 
        fontsize=FS_TXT, 
        title_fontsize=FS_TXT,
        title='Tokenization strategy', 
        bbox_to_anchor=(0.125, 1.15)
    )

    fig.legend(
        handles=legend_elements_time, 
        ncols=1, 
        loc='upper center', 
        title='Temporal preprocessing', 
        fontsize=FS_TXT, 
        title_fontsize=FS_TXT,
        bbox_to_anchor=(0.45, 1.15)
    )

    fig.legend(
        handles=legend_elements_cfg, 
        ncols=2, 
        loc='upper right', 
        title='Model configuration', 
        fontsize=FS_TXT, 
        title_fontsize=FS_TXT,
        bbox_to_anchor=(0.975, 1.15)
    )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cross_hosp_{score}.pdf"), dpi=DPI, bbox_inches='tight')

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    params = load_params()
    params_eval = params['eval']

    @dataclass(frozen=True)
    class Experiment:
        base_dir: str = f"{args.root}/{args.project}"
        exp_dir: str = "val_hosp_cross" # experiment_dir
        tasks: tuple[str, ...] = tuple(params_eval['tasks'])
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = tuple(params_eval['trajectories'])

    exp = Experiment()
    
    strat_dict = {
        'test': 'H1-H4',
        'test_cross_1': 'H5',
        'test_cross_2': 'H6'
    }

    # Selected ablations
    ablations = [
        # Architecture
        ('A1_1', 'Medium', 'seq_bin10_dx3', 'cehr_bert', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),
        ('A1_2', 'Medium', 'seq_bin10_dx3', 'cehr_xlnet', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),
        ('A1_3', 'Medium', 'seq_bin10_dx3', 'cehr_modernbert', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),
        ('A1_4', 'Medium', 'seq_bin10_dx3', 'ehr_llama', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),
        ('A1_5', 'Medium', 'seq_bin10_dx3', 'ehr_mamba', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),
        ('A1_6', 'Medium', 'seq_bin10_dx3', 'ehr_mamba2', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histcontext{}'),

        # Tokenization
        ('A2_1', 'Coarse', 'seq_bin5_dx3', 'cehr_modernbert', 'FT_EQ_512_cfgmedium', '\\vocone{}', '\\histcontext{}'),
        ('A2_2', 'Coarse', 'seq_bin5_dx3', 'ehr_llama', 'FT_EQ_512_cfgmedium', '\\vocone{}', '\\histcontext{}'),
        ('A2_3', 'Fine', 'seq_bin10_dx4', 'cehr_xlnet', 'FT_EQ_512_cfgmedium', '\\vocfour{}', '\\histcontext{}'),
        ('A2_4', 'Fine', 'seq_bin10_dx4', 'ehr_mamba2', 'FT_EQ_512_cfgmedium', '\\vocfour{}', '\\histcontext{}'),

        # Temporal preprocessing
        ('A3_1', 'Trunc. (1y)', 'seq_bin10_dx3_t1', 'cehr_modernbert', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histtone{}'),
        ('A3_2', 'Trunc. (1y)', 'seq_bin10_dx3_t1', 'ehr_mamba', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histtone{}'),
        ('A3_3', 'Agg. (1d)', 'seq_bin10_dx3_w1', 'cehr_bert', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histwinone{}'),
        ('A3_4', 'Agg. (1d)', 'seq_bin10_dx3_w1', 'ehr_mamba2', 'FT_EQ_512_cfgmedium', '\\voctwo{}', '\\histwinone{}'),

        # Model size and context length
        ('A4_1', 'Tiny', 'seq_bin10_dx3', 'cehr_bert', 'FT_EQ_128_cfgtiny', '\\voctwo{}', '\\histcontext{}'),
        ('A4_2', 'Tiny', 'seq_bin10_dx3', 'ehr_llama', 'FT_EQ_128_cfgtiny', '\\voctwo{}', '\\histcontext{}'),
        ('A4_3', 'Small', 'seq_bin10_dx3', 'cehr_xlnet', 'FT_EQ_256_cfgsmall', '\\voctwo{}', '\\histcontext{}'),
        ('A4_4', 'Small', 'seq_bin10_dx3', 'ehr_mamba', 'FT_EQ_256_cfgsmall', '\\voctwo{}', '\\histcontext{}')
    ]

    # Create eval dir
    OUTPUT_DIR = get_output_path(args)
    EVAL_DIR = f"{OUTPUT_DIR}/evaluation/validation_hospital/hosp_cross" 
    os.makedirs(EVAL_DIR, exist_ok=True)

    # ---------------------
    # 1. Evaluate cross-hospital validation
    # ---------------------
    # Load scorer
    scorer = get_metric_scorers()

    combinations = create_combinations(exp, ablations, strat_dict, scorer)

    # Parallel execution
    results = Parallel(n_jobs=args.cpus)(
        delayed(process_combination_hosp_cross)(**kwargs) for kwargs in combinations
    )

    files_missing = [err for _, err in results if err is not None]
    print("Missing files:\n", files_missing)

    lst_boot = [r for r, _ in results if r is not None]
    df_boot = pd.concat(lst_boot).reset_index(drop=True)
    df_boot["Model"] = df_boot["Model"].map(LEG_MODELS)
    df_boot["strat"] = df_boot["strat"].map(strat_dict)
    df_boot['CI'] = df_boot.apply(lambda x: f"{x['mean']:.3f} ({x['lb']:.3f}--{x['ub']:.3f})", axis=1)

    df_boot.round(3).to_csv(f"{EVAL_DIR}/cross_hosp.csv", index=False)

    # ---------------------
    # 2. Paper ready version
    # ---------------------
    idx_cols = ['T_ID', 'abl_id', 'abl', 'exp_name', 'Variant', 'Model', 'C', 'S', 'Vocabulary', 'History']

    df_boot_paper = df_boot.copy()
    for score in scorer.keys():
        df_scr = df_boot_paper[df_boot_paper['Score']==score]

        # Pivot: per hospital
        df_scr_pivot = df_scr.pivot_table(index=idx_cols, columns='strat', values='CI', aggfunc=lambda x: ' '.join(x))
        df_scr_pivot = df_scr_pivot.reset_index()
        df_scr_pivot.to_csv(f"{EVAL_DIR}/cross_hosp_{score}.csv", index=False)

        # plot comparison
        plot_line_comparison(df_boot, score, best_model='ehr_llama', out_dir=EVAL_DIR)
    