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
class ContextCombination(BaseCombination):
    t_id: int
    v_id: int

@dataclass
class ContextExperimentConfig(BaseExperimentConfig):
    variants: List[str]
    max_lens: List[int]
    cfgs: List[str]

def create_combinations_context(args, scorer) -> List[Dict[str, str]]:
    # Create list of all combinations
    combinations = []
    for t_id, (task, trajectory, variants) in enumerate(
        zip(args.tasks, args.trajectories, args.variants)
    ):
        for v_id, variant in enumerate(variants):
            for model in args.models:
                for cfg in args.cfgs:
                    for max_len in args.max_lens:
                        for score, score_func in scorer.items():
                            cmb = ContextCombination(
                                base_dir=args.base_dir,
                                exp_dir=args.exp_dir,
                                task=task,
                                dataset=args.dataset,
                                trajectory=trajectory,
                                variant=variant,
                                t_id=t_id,
                                v_id=v_id,
                                model=model, 
                                max_len=max_len,
                                cfg=cfg,
                                score=score, 
                                score_func=score_func
                            )

                            combinations.append(cmb)

    return combinations

def process_combination_context(cmb: ContextCombination) -> Tuple[pd.DataFrame, None]:
    cfg = 'base' if cmb.model in ['LR', 'XGB'] else cmb.cfg
    exp_dir = "exp_ablation_token" if (cmb.max_len == 512 and cfg in ['base', 'medium']) else cmb.exp_dir
    exp_name = f"FT_EQ_{cmb.max_len}_cfg{cfg}"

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

def export_metrics_context(df: pd.DataFrame, scores: List[str], mapper_data: Dict[int, str], name: str, out_dir: str) -> None:
    """Export bootstrapped metrics for manuscript."""
    df_paper = df.copy()
    df_paper['Model'] = df_paper['Model'].map(LEG_MODELS)
    df_paper['Model'] = pd.Categorical(df_paper['Model'], categories=list(LEG_MODELS.values()), ordered=True)
    df_paper['S'] = df_paper['S'].map(LEG_SIZE)
    df_paper['S'] = df_paper['S'].replace('Default', 'Tiny') # overwrite
    df_paper['S'] = pd.Categorical(df_paper['S'], categories=list(LEG_SIZE.values()), ordered=True)
    df_paper['S'] = df_paper['S'].apply(lambda s: s[0])

    for score in scores:
        df_scr = df_paper[df_paper['Score']==score]
        df_scr_pivot = df_scr.pivot_table(index=['T_ID', 'C', 'S'], columns='Model', values='CI', aggfunc=lambda x: ' '.join(x))
        df_scr_pivot['XGBoost'] = df_scr_pivot['XGBoost'].fillna('-')
        df_scr_pivot = df_scr_pivot.reset_index()
        df_scr_pivot.rename(columns=mapper_data, inplace=True)
        df_scr_pivot.to_csv(os.path.join(out_dir, f"{name}_{score}.csv"), index=False)

def plot_metrics_context(
    df_metrics: pd.DataFrame, 
    models: List[str], 
    scores: List[str], 
    name: str, 
    out_dir: str, 
    add_boot: bool=True
    ):
    """Plot metrics for manuscript."""
    # ID selection
    task_col = 'T_ID'
    index = 'T_ID'
    n_tasks = df_metrics[task_col].nunique()

    # Set custom configuration
    #  data, labels
    group_labels = ['D', 'T', 'S', 'M'] # D: Default
    context_lengths = [128, 256, 512]
    sizes = ['base', 'tiny', 'small', 'medium']

    models.remove('XGB')
    models_lst = [['XGB']] + [models for _ in range(len(context_lengths))]

    #  figure size
    W = 4.5
    H = 3 if n_tasks == 2 else 4

    #  adjustments for y-axis limits
    ygap = 0.02
    gap = ygap if add_boot else 0
    Y_LIMITS = {
        'AUROC': {0: [0.60, 0.68+gap], 1: [0.74, 0.82+gap], 2: [0.82, 0.88+gap]},
        'AUPRC': {0: [0.48, 0.58+gap], 1: [0.48, 0.58+gap], 2: [0.78, 0.86+gap]},
        'Brier': {0: [0.20, 0.22+gap], 1: [0.12, 0.16+gap], 2: [0.12, 0.16+gap]}
    }

    #  bar width and position configuration
    base_index = 3 # highlight baseline setup across all experiments 
    context_index = 2 # highlight baseline context across all experiments 
    group_spacing = 2  # space between groups
    bar_width = 0.8

    # Plot metrics
    for score in scores:
        fig, axes = plt.subplots(n_tasks, len(context_lengths), figsize=(W, H), sharey='row')
        for i in range(n_tasks):
            dt_id = i
            for j in range(len(context_lengths)):
                ax = axes[i, j]

                C = context_lengths[j]

                df_task_models = df_metrics[
                    (df_metrics[index]==dt_id) & (df_metrics['C']==C) & (df_metrics['Score']==score)
                ]

                bar_heights = [df_task_models[(df_task_models['S']==s)]['mean'].values for s in sizes]
                lb_bar_heights = [df_task_models[(df_task_models['S']==s)]['mean'].values - df_task_models[(df_task_models['S']==s)]['lb'].values for s in sizes]
                ub_bar_heights = [df_task_models[(df_task_models['S']==s)]['ub'].values - df_task_models[(df_task_models['S']==s)]['mean'].values for s in sizes]

                # Calculate x positions
                x_positions = []
                current_x = 0
                for group in bar_heights:
                    start = current_x
                    xs = [start + i * bar_width for i in range(len(group))]
                    x_positions.append(xs)
                    current_x = xs[-1] + group_spacing # space after last bar of current group

                for xs, heights, lb_heights, ub_heights, model in zip(x_positions, bar_heights, lb_bar_heights, ub_bar_heights, models_lst):
                    # adjust color
                    for x, h, h_lb, h_ub, m in zip(xs, heights, lb_heights, ub_heights, model):
                        c = COLORS_MODELS[m]
                        ax.bar(x, h, width=bar_width, color=c, zorder=2)

                        y = np.array([[h_lb, h_ub]]).T
                        if add_boot:
                            ax.errorbar(
                                x,
                                h,
                                yerr=y,
                                fmt='none',
                                ecolor='k',
                                elinewidth=1,
                                capsize=1,
                                capthick=0.5
                            )

                # Background patch for baseline setup
                if j == context_index:
                    highlight_start = x_positions[base_index][0]
                    highlight_end = x_positions[base_index][-1]
                    ax.axvspan(
                        highlight_start-1, highlight_end+1,
                        facecolor=BG_COLOR, alpha=BG_ALPHA, zorder=0
                    )

                # Set x-ticks in the middle of each group
                group_centers = [np.mean(xs) for xs in x_positions]

                ax.grid(axis='y')

                ax.tick_params(axis='x', labelsize=FS_TXT) 
                ax.tick_params(axis='y', labelsize=FS_TXT)
                ymin = Y_LIMITS[score][dt_id][0]
                ymax = Y_LIMITS[score][dt_id][1]

                yticks = np.arange(ymin, ymax+ygap, ygap)
                ax.set_yticks(np.round(yticks, 2)) # rounding for cleaner labels
                ax.set_ylim(ymin, ymax)

                if dt_id == n_tasks-1:
                    ax.set_xticks(group_centers)
                    ax.set_xticklabels(group_labels)
                    ax.set_xlabel('Model size', fontsize=FS_TXT)
                else:
                    ax.set_xticks([])
                    ax.set_xticklabels([])

                ax.set_title(f"$T_{{{dt_id+1}}}$ with $C={{{C}}}$", fontsize=FS_TXT)

                if (dt_id in [0, 1] and score == 'AUPRC'):
                    ax.set_ylim(ymin, ymax+0.005)
                else:
                    ax.set_ylim(ymin, ymax)

                if j == 0:
                    ax.set_ylabel(score, fontsize=FS_LEG)

        models_leg = models_lst[0] + models_lst[-1]
        color_handles = [Patch(facecolor=COLORS_MODELS[m], alpha=1, edgecolor='None') for m in models_leg]
        leg_models = [LEG_MODELS[m] for m in models_leg]

        errorbar_legend = mlines.Line2D(
            [], [], 
            color='k',
            linewidth=1,
            linestyle='-'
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
        plt.savefig(os.path.join(out_dir, f"{name}_{score}.pdf"), bbox_inches='tight', dpi=DPI)

if __name__ == '__main__':
    # --------------------- 
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()

    params = load_params()
    params_eval = params['eval']

    mapper_data = {'C': '$C$', 'S': '$S$'}

    exp = ContextExperimentConfig(
        base_dir=f"{args.root}/{args.project}",
        exp_dir="exp_ablation_context",
        name="abl3_context",
        tasks=params_eval['tasks'],
        dataset=args.dataset,
        trajectories=params_eval['trajectories'],
        models=params_eval['models'],
        max_len=params_eval['max_len'],
        cfg=params_eval['cfg'],
        variants=[
            ['seq_bin10_dx3'], 
            ['seq_bin10_dx3']
            # ['seq_bin10_dx3] # recent
        ], 
        max_lens=[128, 256, 512],
        cfgs=['tiny', 'small', 'medium']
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
    combinations = create_combinations_context(exp, scorer)
    
    # Parallel execution
    results = Parallel(n_jobs=args.cpus)(
        delayed(process_combination_context)(cmb) for cmb in combinations
    )

    # Collect results
    files_missing = [err for r, err in results if err is not None]
    print("Missing files:\n", files_missing)

    lst = [r for r, err in results if r is not None]

    df_boot = pd.concat(lst).reset_index(drop=True)
    df_boot['Model'] = pd.Categorical(df_boot['Model'], categories=params_eval['models'], ordered=True)
    df_boot['CI'] = df_boot.apply(lambda x: f"{x['mean']:.3f} ({x['lb']:.3f}--{x['ub']:.3f})", axis=1)
    df_boot = _adjust_column_order(df_boot, cols_to_move=['mean', 'lb', 'ub', 'CI'])
    df_boot = df_boot.drop_duplicates().reset_index(drop=True)

    df_boot.round(3).to_csv(os.path.join(EVAL_DIR, f"{exp.name}.csv"), index=False)

    # ---------------------
    # 2. Paper results preparation
    # ---------------------
    scores = list(scorer.keys())

    # Export metrics as tables
    export_metrics_context(df_boot, scores, mapper_data, exp.name, EVAL_DIR)
    
    # Plot metrics
    plot_metrics_context(
        df_metrics=df_boot, 
        models=exp.models, 
        scores=scores, 
        name=exp.name, 
        out_dir=FIG_DIR, 
        add_boot=True
    )
