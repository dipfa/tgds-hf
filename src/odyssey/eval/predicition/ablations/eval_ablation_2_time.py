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
class TimeCombination(BaseCombination):
    t_id: int
    v_id: int

@dataclass
class TimeExperimentConfig(BaseExperimentConfig):
    variants: List[str]

def create_combinations_time(args, scorer) -> List[Dict[str, str]]:
    # Create list of all combinations
    combinations = []
    for t_id, (task, trajectory, variants) in enumerate(
        zip(args.tasks, args.trajectories, args.variants)
    ):
        for v_id, variant in enumerate(variants):
            for model in args.models:
                for score, score_func in scorer.items():
                    cmb = TimeCombination(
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
                        cfg=args.cfg, 
                        score=score,
                        score_func=score_func
                    )

                    combinations.append(cmb)

    return combinations

def process_combination_time(cmb: TimeCombination) -> Tuple[pd.DataFrame, None]:
    cfg = 'base' if cmb.model in ['LR', 'XGB'] else cmb.cfg
    exp_dir = "exp_ablation_token" if cmb.variant in ['seq_bin10_dx3'] else cmb.exp_dir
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

def export_metrics_time(df: pd.DataFrame, scores: List[str], mapper_data: Dict[int, str], name: str, out_dir: str) -> None:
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

def plot_metrics_time(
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
    #  figure size
    W = 4
    H = 3 if n_tasks == 2 else 4

    #  adjustments for y-axis limits
    ygap = 0.02
    gap = ygap if add_boot else 0
    Y_LIMITS = {
        'AUPRC': {0: [0.48, 0.60+gap], 1: [0.48, 0.60+gap], 2: [0.78, 0.86+gap]},
        'AUROC': {0: [0.60, 0.68+gap], 1: [0.74, 0.82+gap], 2: [0.82, 0.88+gap]},
        'Brier': {0: [0.20, 0.22+gap], 1: [0.12, 0.16+gap], 2: [0.12, 0.16+gap]}
    }

    #  bar width and position configuration
    base_index = 3 # highlight baseline setup across all experiments
    bar_width = 0.1
    num_bars_per_group = len(models)
    x = np.arange(len(xticks))

    # Plot metrics
    for score in scores: 
        fig, axes = plt.subplots(n_tasks, 1, figsize=(W, H), sharex=True)
        for dt_id, ax in enumerate(axes.flat):
            df_task = df_metrics[df_metrics[task_col]==dt_id]
            df_task_models = df_task[(df_task['Score']==score)]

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
            ax.set_xticklabels(xticks, rotation=45, fontsize=FS_TXT)
            ax.set_ylabel(score, fontsize=FS_TXT)
            ymin = Y_LIMITS[score][dt_id][0]
            ymax = Y_LIMITS[score][dt_id][1]

            yticks = np.arange(ymin, ymax+ygap, ygap)
            ax.set_yticks(np.round(yticks, 2)) # rounding for cleaner labels

            if dt_id in [0, 1] and score == 'AUPRC':
                ax.set_ylim(ymin, ymax+0.0075)
            else:
                ax.set_ylim(ymin, ymax)

            ax.set_ylim(ymin, ymax)

            ax.set_title(TITLES_LONG[dt_id], fontsize=FS_TXT)
            ax.tick_params(axis='x', labelsize=FS_TXT) 
            ax.tick_params(axis='y', labelsize=FS_TXT) 
            ax.grid(axis='y')

            if (dt_id in [0, 1] and score == 'AUPRC'):
                ax.set_ylim(ymin, ymax+0.005)
            else:
                ax.set_ylim(ymin, ymax)

        color_handles = [Patch(facecolor=COLORS_MODELS[m], alpha=1, edgecolor='None') for m in models]
        leg_models = [LEG_MODELS[m] for m in models]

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

    mapper_data = {0: '\\histtzero{}', 1: '\\histtone{}', 2: '\\histtthree{}', 3: '\\histcontext{}', 4: '\\histwinone{}', 5: '\\histwintwo{}'}
    labels = [
        '$H_{t=0}$', '$H_{t\leq1\mathrm{y}}$', '$H_{t\leq3\mathrm{y}}$',
        '$H_{t\leq C}$', '$H_{t\leq C,w=1\mathrm{d}}$', '$H_{t\leq C,w=2\mathrm{d}}$'
    ]

    exp = TimeExperimentConfig(
        base_dir=f"{args.root}/{args.project}",
        exp_dir="exp_ablation_time",
        name="abl2_time",
        tasks=params_eval['tasks'],
        dataset=args.dataset,
        trajectories=params_eval['trajectories'],
        models=params_eval['models'],
        max_len=params_eval['max_len'],
        cfg=params_eval['cfg'],
        variants=[
            ['seq_bin10_dx3_t0', 'seq_bin10_dx3_t1', 'seq_bin10_dx3_t3', 'seq_bin10_dx3', 'seq_bin10_dx3_w1', 'seq_bin10_dx3_w2'],
            ['seq_bin10_dx3_t0', 'seq_bin10_dx3_t1', 'seq_bin10_dx3_t3', 'seq_bin10_dx3', 'seq_bin10_dx3_w1', 'seq_bin10_dx3_w2']
            # ['seq_bin10_dx3_t0', 'seq_bin10_dx3_t1', 'seq_bin10_dx3_t3', 'seq_bin10_dx3', 'seq_bin10_dx3_w1', 'seq_bin10_dx3_w2'] # recent
        ]
    )

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    EVAL_DIR = f"{OUTPUT_DIR}/evaluation/ablations"
    FIG_DIR = f"{EVAL_DIR}/figs_CI"
    os.makedirs(FIG_DIR, exist_ok=True)

    # ---------------------
    # 1. Ablation: Time
    # ---------------------
    # Load scorer
    scorer = get_metric_scorers()

    # Setup combinations
    combinations = create_combinations_time(exp, scorer)

    # Parallel execution
    results = Parallel(n_jobs=args.cpus)(
        delayed(process_combination_time)(cmb) for cmb in combinations
    )

    # Collect results
    files_missing = [err for r, err in results if err is not None]
    print("Missing files:\n", files_missing)

    lst = [r for r, err in results if r is not None]

    df_boot = pd.concat(lst).reset_index(drop=True)
    df_boot['Model'] = pd.Categorical(df_boot['Model'], categories=params_eval['models'], ordered=True)
    df_boot = df_boot.drop_duplicates().reset_index(drop=True)
    df_boot['CI'] = df_boot.apply(lambda x: f"{x['mean']:.3f} ({x['lb']:.3f}--{x['ub']:.3f})", axis=1)
    df_boot = _adjust_column_order(df_boot, cols_to_move=['mean', 'lb', 'ub', 'CI'])

    df_boot.round(3).to_csv(os.path.join(EVAL_DIR, f"{exp.name}.csv"), index=False)

    # ---------------------
    # 2. Paper results preparation
    # ---------------------
    scores = list(scorer.keys())

    # Export metrics as tables
    export_metrics_time(df_boot, scores, mapper_data, exp.name, EVAL_DIR)

    # Plot metrics
    plot_metrics_time(
        df_metrics=df_boot, 
        models=exp.models, 
        scores=scores, 
        xticks=labels,
        name=exp.name, 
        out_dir=FIG_DIR, 
        add_boot=True
    )
