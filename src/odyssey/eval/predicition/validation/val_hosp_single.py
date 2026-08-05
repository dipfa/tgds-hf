import os
from dataclasses import dataclass

from joblib import Parallel, delayed
import pandas as pd

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_output_path
from odyssey.eval.utils_cfg import LEG_MODELS
from odyssey.eval.utils_eval import (
    get_metric_scorers,
    load_probabilties, 
    bootstrap_results
)

def create_combinations(args, scorer):
    # Create list of all combinations
    combinations = []
    for t_id, (task, trajectory, variants) in enumerate(zip(args.tasks, args.trajectories, args.variants)):
            for v_id, variant in enumerate(variants):
                for h_id in args.hospitals:
                    for model in args.models:
                        for score, score_func in scorer.items():
                            cmb = {
                                "base_dir": args.base_dir,
                                "exp_dir": args.exp_dir,
                                "task": task,
                                "dataset": args.dataset,
                                "trajectory": trajectory,
                                "variant": variant, 
                                "t_id": t_id, 
                                "v_id": v_id,
                                "h_id": h_id,
                                "model": model, 
                                "score": score, 
                                "score_func": score_func
                            }

                            combinations.append(cmb)

    return combinations

def process_combination_hosp_single(
        base_dir: str, 
        exp_dir: str, 
        task: str,
        dataset: str, 
        trajectory: str,
        variant: str,
        t_id: int, 
        v_id: int, 
        h_id: int, 
        model: str, 
        score: str, 
        score_func
    ):
    cfg = 'base' if model in ['LR', 'XGB'] else 'medium'
    exp_name = f"FT_EQ_512_cfg{cfg}_single_H{h_id}"
    
    file = (
        f"{base_dir}/"
        f"{exp_dir}/"
        f"{dataset}/"
        f"{trajectory}/"
        f"{variant}/"
        f"{task}/"
        f"{model}/"
        f"{exp_name}/"
        "test/test_outputs.pkl"
    )

    if not os.path.exists(file):
        return None, file

    res = load_probabilties(file, model)

    boot = bootstrap_results(res['labels'], res['probas'][:, 1], score_func=score_func)

    row = {
        "T_ID": t_id,
        "V_ID": v_id,
        "H_ID": h_id,
        "Task": task,
        "Model": model,
        "Size": cfg,
        "Score": score,
        **boot,
    }

    return pd.DataFrame([row]), None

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
        exp_dir: str = "val_hosp_single" # experiment_dir
        tasks: tuple[str, ...] = tuple(params_eval['tasks'])
        dataset: str = args.dataset
        trajectories: tuple[str, ...] = tuple(params_eval['trajectories'])
        models: tuple[str, ...] = tuple(params_eval['models'])
        variants: tuple[tuple[str, ...], ...] = (
            ("seq_bin10_dx3",),
            ("seq_bin10_dx3",),
        )
        hospitals: tuple[int, ...] = tuple([1, 2, 3, 4, 5, 6]) # 6 hospitals

    exp = Experiment()

    # Create output dir
    OUTPUT_DIR = get_output_path(args)
    EVAL_DIR = f"{OUTPUT_DIR}/evaluation/validation_hospital/hosp_single" 
    os.makedirs(EVAL_DIR, exist_ok=True)

    # ---------------------
    # 1. Evaluate single-hospital validation
    # ---------------------
    # Load scorer
    scorer = get_metric_scorers()

    combinations = create_combinations(exp, scorer)

    # Parallel execution
    results = Parallel(n_jobs=args.cpus)(
        delayed(process_combination_hosp_single)(**kwargs) for kwargs in combinations
    )

    files_missing = [err for _, err in results if err is not None]
    print("Missing files:\n", files_missing)

    lst_boot = [r for r, _ in results if r is not None]
    df_boot = pd.concat(lst_boot).reset_index(drop=True)
    df_boot["Model"] = df_boot["Model"].map(LEG_MODELS)
    df_boot['Model'] = pd.Categorical(df_boot['Model'], categories=[LEG_MODELS[m] for m in exp.models], ordered=True)
    df_boot['CI'] = df_boot.apply(lambda x: f"{x['mean']:.3f} ({x['lb']:.3f}--{x['ub']:.3f})", axis=1)

    df_boot.round(3).to_csv(f"{EVAL_DIR}/single_hosp.csv", index=False)

    # ---------------------
    # 2. Paper ready version
    # ---------------------
    df_boot_paper = df_boot.copy()
    for score in scorer.keys():
        df_scr = df_boot_paper[df_boot_paper['Score']==score]

        # Pivot: per hospital
        df_scr_pivot = df_scr.pivot_table(index=['T_ID', 'V_ID', 'H_ID'], columns='Model', values='CI', aggfunc=lambda x: ' '.join(x))
        df_scr_pivot = df_scr_pivot.reset_index()
        df_scr_pivot.to_csv(f"{EVAL_DIR}/single_hosp_{score}.csv", index=False)

        # Pivot: mean per hospital
        df_scr_agg = df_scr.groupby(['Model', 'T_ID']).agg(
            mean=('mean', 'mean'),
            std=('mean', 'std'),
        ).reset_index()

        df_scr_agg['mean_std'] = df_scr_agg['mean'].round(3).astype(str) + "±" + df_scr_agg['std'].round(3).astype(str)

        df_scr_agg_pivot = df_scr_agg.pivot_table(index='T_ID', columns='Model', values='mean_std', aggfunc=lambda x: ' '.join(x))
        df_scr_agg_pivot.to_csv(f"{EVAL_DIR}/single_hosp_{score}_agg.csv")
