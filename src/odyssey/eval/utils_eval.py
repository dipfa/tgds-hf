import pickle 
from typing import Callable, Dict, List
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.utils import resample
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_auc_score, auc, brier_score_loss
from sklearn.metrics import precision_score, recall_score, f1_score
import torch.nn.functional as F
import torch

@dataclass
class BaseCombination:
    base_dir: str
    exp_dir: str
    task: str
    dataset: str
    trajectory: str
    variant: str
    model: str
    max_len: int
    cfg: str
    score: str
    score_func: Callable

@dataclass
class BaseExperimentConfig:
    base_dir: str
    exp_dir: str # Experient dir name
    name: str # Experient name
    tasks: List[str]
    dataset: str 
    trajectories: List[str]
    models: List[str]
    max_len: int
    cfg: str

def load_probabilties(path, model):
    res = pickle.load(open(path, "rb"))

    # Overwrite probas with softmax
    if model not in ['LR', 'XGB']:
        res['probas'] = F.softmax(torch.Tensor(res['logits']), dim=1).numpy()
        res['preds'] = np.argmax(res['probas'], axis=1)

    return res

def auprc_scorer_fnc(y_true, y_pred_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    auprc = auc(recall, precision)
    return auprc

def _calc_metrics(results: dict):
    preds = np.where(results['probas'][:, 1] >= 0.5, 1, 0)

    metrics = {
        'AUROC': roc_auc_score(results['labels'], results['probas'][:, 1]),
        'AUPRC': auprc_scorer_fnc(results['labels'], results['probas'][:, 1]),
        'Brier': brier_score_loss(results['labels'], results['probas'][:, 1]),
        'Precision': precision_score(results['labels'], preds),
        'Recall': recall_score(results['labels'], preds),
        'F1': f1_score(results['labels'], preds),
        'N': len(results['labels']),
        'P': results['labels'].mean()
    }

    return metrics

def get_metric_scorers() -> Dict[str, Callable]:
    scorer = {
        'AUROC': roc_auc_score,
        'AUPRC': auprc_scorer_fnc,
        'Brier': brier_score_loss
    }
    return scorer

def load_metrics(path, dataset, model):
    res = load_probabilties(path, model)

    metrics = _calc_metrics(res)

    df = pd.DataFrame({
        'Dataset': [dataset], 
        'Model': [model], 
        **metrics,
    })

    return df

def bootstrap_results(y_true, y_scores, score_func, n_bootstraps=1000, seed=42):
    np.random.seed(seed)

    # Bootstrapping
    scores = []
    for _ in range(n_bootstraps):
        # Resample with replacement
        indices = resample(np.arange(len(y_true)), replace=True)
        y_true_boot = y_true[indices]
        y_scores_boot = y_scores[indices]

        # Compute score
        if len(np.unique(y_true_boot)) == 2:  # Ensure both classes are present
            scores.append(score_func(y_true_boot, y_scores_boot))

    # Compute mean and 95% Confidence Interval
    ci_scores = {
        'mean': np.mean(scores),
        'lb': np.percentile(scores, 2.5),
        'ub': np.percentile(scores, 97.5),
    }

    return ci_scores

def _adjust_column_order(df: pd.DataFrame, cols_to_move: List[str]) -> pd.DataFrame:
    df = df[
        [c for c in df.columns if c not in cols_to_move] + cols_to_move
    ]
    return df
