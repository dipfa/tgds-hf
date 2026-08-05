import os
from typing import Dict, List, Tuple
from dataclasses import dataclass

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eval.utils_cfg import *
from odyssey.eval.utils_eval import BaseCombination, BaseExperimentConfig
from odyssey.eval.utils_eval import (
    get_metric_scorers,
    load_probabilties, 
    bootstrap_results, 
    _adjust_column_order
)

@dataclass
class TrainRatioCombination(BaseCombination):
    t_id: int
    v_id: int

@dataclass
class TrainRatioExperimentConfig(BaseExperimentConfig):
    variants: List[str]
    cfgs: List[str]
    n_chunks: int # train ratio chunks

def create_combinations_train_ratio(args, scorer) -> List[Dict[str, str]]:
    # Create list of all combinations
    ml_models = ['LR', 'XGB']

    combinations = []
    for t_id, (task, trajectory, variant) in enumerate(zip(args.tasks, args.trajectories, args.variants)):
        for model in args.models:
                for cfg in args.cfgs:
                    # select cfg
                    if (model in ml_models) and (cfg != 'base'):
                        continue # ML models have only base config
                    elif (model not in ml_models) and (cfg == 'base'):
                        continue # Seq models have not base config

                    for v_id in range(args.n_chunks):
                        for score, score_func in scorer.items():
                            cmb = TrainRatioCombination(
                                base_dir=args.base_dir,
                                exp_dir=args.exp_dir,
                                task=task,
                                dataset=args.dataset,
                                trajectory=trajectory,
                                variant=variant,
                                t_id=t_id,
                                v_id=v_id,
                                model=model, 
                                max_len=args.max_len,
                                cfg=cfg,
                                score=score, 
                                score_func=score_func
                            )

                            combinations.append(cmb)

    return combinations

def process_combination_train_ratio(cmb: TrainRatioCombination) -> Tuple[pd.DataFrame, None]:
    cfg = 'base' if cmb.model in ['LR', 'XGB'] else cmb.cfg

    if cfg in ['base', 'medium'] and cmb.v_id == 3:  # n_chunks - 1
        exp_dir = "exp_ablation_token"
        exp_name = f"FT_EQ_{cmb.max_len}_cfg{cfg}"
    elif cfg in ['tiny', 'small'] and cmb.v_id == 3: # n_chunks - 1
        # NB: reuse results
        exp_dir = "exp_ablation_context"
        exp_name = f"FT_EQ_{cmb.max_len}_cfg{cfg}"
    else:
        exp_dir = cmb.exp_dir
        exp_name = f"FT_EQ_{cmb.max_len}_cid{cmb.v_id}_cfg{cfg}"

    file = (
        f"{cmb.base_dir}/"
        f"{exp_dir}/"
        f"{cmb.dataset}/"
        f"{cmb.trajectory}/"
        f"{cmb.variant}/"
        f"{cmb.task}/"
        f"{cmb.model}/"
        f"{exp_name}/"
        "test/test_outputs.pkl"
    )

    if not os.path.exists(file):
        return None, file

    res = load_probabilties(file, cmb.model)

    boot = bootstrap_results(res['labels'], res['probas'][:, 1], score_func=cmb.score_func)

    df_tmp = pd.DataFrame([boot])
    df_tmp[['T_ID', 'V_ID', 'Task', 'Variant', 'Model', 'C', 'S', 'Score']] = [
        cmb.t_id,
        cmb.v_id,
        cmb.task,
        cmb.variant,
        cmb.model,
        cmb.max_len,
        cfg,
        cmb.score
    ]

    return df_tmp, None

def export_metrics_train_ratio(df: pd.DataFrame, scores: List[str], mapper_data: Dict[int, str], name: str, out_dir: str) -> None:
    """Export bootstrapped metrics for manuscript."""
    df_paper = df.copy()
    df_paper['Model'] = df_paper['Model'].map(LEG_MODELS)
    df_paper['V_ID'] = df_paper['V_ID'].map(mapper_data)
    df_paper['Model'] = pd.Categorical(df_paper['Model'], categories=list(LEG_MODELS.values()), ordered=True)
    df_paper['V_ID'] = pd.Categorical(df_paper['V_ID'], categories=list(mapper_data.values()), ordered=True)

    for score in scores:
        df_scr = df_paper[df_paper['Score']==score]
        df_scr_pivot = df_scr.pivot_table(index=['T_ID', 'V_ID'], columns='Model', values='CI', aggfunc=lambda x: ' '.join(x))
        df_scr_pivot = df_scr_pivot.reset_index()
        df_scr_pivot.to_csv(os.path.join(out_dir, f"{name}_{score}.csv"), index=False)

def plot_metrics_train_ratio(
    df_metrics: pd.DataFrame, 
    models: List[str], 
    scores: List[str], 
    xticks: List[str], 
    name: str, 
    out_dir: str, 
    add_boot: bool=True
    ):
    """Plot metrics for manuscript."""
    # ID selection
    task_col = 'T_ID'
    index = 'V_ID'
    n_tasks = df_metrics[task_col].nunique()

    # Set custom configuration
    #  data, labels
    configs = ['base', 'medium']
    df_metrics = df_metrics[df_metrics['S'].isin(configs)]
    sfx_name = 'medium'

    #  figure size
    W = 4
    H = 3 if n_tasks == 2 else 4

    #  adjustments for y-axis limits
    ygap = 0.02
    gap = ygap if add_boot else 0
    Y_LIMITS = {
        'AUROC': {0: [0.60, 0.68+gap], 1: [0.72, 0.82+gap], 2: [0.80, 0.88+gap], },
        'AUPRC': {0: [0.44, 0.58+gap], 1: [0.44, 0.58+gap], 2: [0.74, 0.86+gap], },
        'Brier': {0: [0.20, 0.24+gap], 1: [0.12, 0.16+gap], 2: [0.12, 0.16+gap], }
    }

    #  bar width and position configuration
    base_index = 3 # highlight baseline setup across all experiments
    bar_width = 0.1
    num_bars_per_group = len(models)
    x = np.arange(len(xticks))

    # Plot metrics
    for score in scores:
        fig, axes = plt.subplots(n_tasks, 1, figsize=(W, H), sharex=True)
        for t_id, ax in enumerate(axes.flat):
            df_task = df_metrics[df_metrics[task_col]==t_id]
            df_task_models = df_task[df_task['Score']==score]

            data = df_task_models.pivot(values='mean', index=index, columns=['Model']).values
            lb = df_task_models.pivot(values='lb', index=index, columns=['Model']).values
            ub = df_task_models.pivot(values='ub', index=index, columns=['Model']).values

            yerr = np.array([data-lb, ub-data])

            for i in range(num_bars_per_group):
                ax.bar(x + i * bar_width, data[:, i], width=bar_width, color=COLORS_MODELS[models[i]], zorder=2)

                if add_boot:
                    ax.errorbar(
                        x + i * bar_width,
                        data[:, i],
                        yerr=yerr[:, :, i],
                        fmt='none',
                        ecolor='k', # dimgray
                        elinewidth=1,
                        capsize=1.5,
                        capthick=0.5
                    )

            # Background patch for baseline setup
            group_width = bar_width * num_bars_per_group
            highlight_start = x[base_index] - bar_width / 2
            highlight_end = highlight_start + group_width
            ax.axvspan(
                highlight_start-0.1, highlight_end+0.1,
                facecolor=BG_COLOR, alpha=BG_ALPHA, zorder=0
            )

            # Setting labels and title
            ax.set_xticks(x + bar_width * (num_bars_per_group - 1) / 2)
            ax.set_xticklabels(xticks, rotation=0, fontsize=FS_TXT)
            ax.set_ylabel(score, fontsize=FS_TXT)
            ymin = Y_LIMITS[score][t_id][0]
            ymax = Y_LIMITS[score][t_id][1]

            yticks = np.arange(ymin, ymax+ygap, ygap)
            ax.set_yticks(np.round(yticks, 2))  # optional rounding for cleaner labels
            ax.set_ylim(ymin, ymax)

            if (t_id in [0, 1] and score == 'AUPRC') or (t_id in [1, 2] and score == 'Brier'):
                ax.set_ylim(ymin, ymax+0.0025)
            else:
                ax.set_ylim(ymin, ymax)

            if t_id == n_tasks-1:
                ax.set_xlabel('Size of training data in %', fontsize=FS_TXT)

            ax.set_title(TITLES_LONG[t_id], fontsize=FS_TXT)
            ax.tick_params(axis='x', labelsize=FS_TXT) 
            ax.tick_params(axis='y', labelsize=FS_TXT) 
            ax.grid(axis='y')

        color_handles = [Patch(facecolor=COLORS_MODELS[m], alpha=1, edgecolor='None') for m in models]
        leg_models = [LEG_MODELS[m] for m in models]

        errorbar_legend = mlines.Line2D(
            [], [], 
            color='k',         # black line (same as ecolor)
            linewidth=1,       # match elinewidth
            linestyle='-',     # solid line (or '--' for dashed)
        )

        if add_boot:
            color_handles.insert(0, errorbar_legend)
            leg_models.insert(0, '$95\%$ CI')
        else:
            blank_patch = mlines.Line2D([], [], color='none')
            color_handles.insert(1, blank_patch)
            leg_models.insert(1, '')

        fig.legend(handles=color_handles, labels=leg_models, ncol=4, fontsize=FS_LEG,
                loc='upper center', bbox_to_anchor=(0.525, 1.1), frameon=False)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}_{score}_{sfx_name}.pdf"), bbox_inches='tight', dpi=DPI)

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    params = load_params()
    params_eval = params['eval']

    mapper_data = {0: '$25\%$', 1: '$50\%$', 2: '$75\%$', 3: '$100\%$'}
    labels = ['25', '50', '75', '100']

    exp = TrainRatioExperimentConfig(
        base_dir=f"{args.root}/{args.project}",
        exp_dir="exp_ablation_train_ratio",
        name="abl5_train_ratio",
        tasks=params_eval['tasks'],
        dataset=args.dataset,
        trajectories=params_eval['trajectories'],
        models=params_eval['models'],
        max_len=params_eval['max_len'],
        cfg=params_eval['cfg'],
        variants=['seq_bin10_dx3', 'seq_bin10_dx3'], # 'seq_bin10_dx3' # recent
        cfgs=['base', params_eval['cfg']],
        n_chunks=4
    )

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    EVAL_DIR = f"{OUTPUT_DIR}/evaluation/ablations"
    FIG_DIR = f"{EVAL_DIR}/figs_CI"
    os.makedirs(FIG_DIR, exist_ok=True)

    # ---------------------
    # 1. Ablation: Context
    # ---------------------
    # Load scorer
    scorer = get_metric_scorers()

    # Setup combinations
    combinations = create_combinations_train_ratio(exp, scorer)
    
    # Parallel execution
    results = Parallel(n_jobs=args.cpus)(
        delayed(process_combination_train_ratio)(cmb) for cmb in combinations
    )

    # Collect results
    files_missing = [err for r, err in results if err is not None]
    print("Missing files:\n", files_missing)

    lst = [r for r, err in results if r is not None]

    df_boot = pd.concat(lst).reset_index(drop=True)
    df_boot['Model'] = pd.Categorical(df_boot['Model'], categories=params_eval['models'], ordered=True)
    df_boot['CI'] = df_boot.apply(lambda x: f"{x['mean']:.3f} ({x['lb']:.3f}--{x['ub']:.3f})", axis=1)
    df_boot = _adjust_column_order(df_boot, cols_to_move=['mean', 'lb', 'ub', 'CI'])

    df_boot.round(3).to_csv(os.path.join(EVAL_DIR, f"{exp.name}.csv"), index=False)

    # ---------------------
    # 2. Paper results preparation
    # ---------------------
    scores = list(scorer.keys())

    # Export metrics as tables
    export_metrics_train_ratio(df_boot, scores, mapper_data, exp.name, EVAL_DIR)

    # Plot metrics
    plot_metrics_train_ratio(
        df_metrics=df_boot, 
        models=exp.models, 
        scores=scores, 
        xticks=labels,
        name=exp.name, 
        out_dir=FIG_DIR, 
        add_boot=True
    )
