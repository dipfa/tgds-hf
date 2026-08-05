# Modified by dipfa

"""General utility functions and constants for the project."""
import os
import pickle
import random
from typing import Any, Callable, List
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

def seed_everything(seed: int) -> None:
    """Seed all components of the model.

    Parameters
    ----------
    seed: int
        Seed value to use

    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pl.seed_everything(seed)

def save_object_to_disk(obj: Any, save_path: str) -> None:
    """Save an object to disk using pickle.

    Parameters
    ----------
    obj: Any
        Object to save
    save_path: str
        Path to save the object

    """
    with open(save_path, "wb") as f:
        pickle.dump(obj, f)
        print(f"File saved to disk: {save_path}")

def save_args(output_dir, args):
    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

def parallel_apply_v0(chunks: List[pd.DataFrame], func: Callable, n_processes: int) -> pd.DataFrame:
    """Parallelize the processing of grouped patient encounter data.
    
    Parameters:
        df_chunks: Grouped DataFrame by patient_id.
        n_processes: Number of processes to use.
        
    Returns:
        pd.DataFrame: Concatenated result from parallel processes.
    """
    # Use multiprocessing Pool to parallelize
    with Pool(processes=n_processes) as pool:
        result_dfs = pool.map(func, chunks)

    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    # Concatenate the results into a single DataFrame
    df_final = pd.concat(result_dfs).reset_index(drop=True)
    
    return df_final

def parallel_apply(parameters, func: Callable, n_processes: int, use_star: bool=True) -> pd.DataFrame:
    """Parallelization of absolute time matching"""
    # Use multiprocessing Pool to parallelize
    with Pool(processes=n_processes) as pool:
        if use_star:
            results = pool.starmap(func, parameters)
        else:
            results = pool.map(func, parameters)

    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    # Concatenate the results into a single DataFrame
    df_final = pd.concat(results, ignore_index=True).sort_values(by='patient_id')

    return df_final
