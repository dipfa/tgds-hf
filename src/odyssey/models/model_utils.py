# Modified by dipfa

"""Utility functions for the model module."""

import os
import pickle
import uuid
from typing import Any, Dict, Optional, Union

import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold

from odyssey.data.tokenizer import ConceptTokenizer
from odyssey.models.cehr_bert.model import BertFinetune, BertPretrain
from odyssey.models.cehr_xlnet.model import XlnetFinetune, XlnetPretrain
from odyssey.models.cehr_modernbert.model import ModernbertFinetune, ModernbertPretrain
from odyssey.models.ehr_llama.model import LlamaFinetune, LlamaPretrain
from odyssey.models.ehr_mamba.model import MambaFinetune, MambaPretrain
from odyssey.models.ehr_mamba2.model import Mamba2Finetune, Mamba2Pretrain


def load_config(config_file: str) -> Any:
    """Load the model configuration.

    Parameters
    ----------
    config_file: str
        File containing the model configuration

    Returns
    -------
    Any
        Model configuration

    """
    with open(config_file, "r") as file:
        return yaml.safe_load(file)

def save_config(config_data, output_dir, sfx) -> None:
    """Save the model configuration to a specific directory.

    Parameters
    ----------
    config_data: Any
        Model configuration data to be saved

    output_dir: str
        Directory where the configuration will be stored

    filename: str
        Name of the output file (including '.yaml' extension)
    """
    # Save the config data as a YAML file
    with open(os.path.join(output_dir, f"config_{sfx}.yaml"), 'w') as file:
        yaml.safe_dump(config_data, file, default_flow_style=False)

def load_pretrain_data(
    id_file: str,
    sequence_file: str,
    labels_file: str
) -> pd.DataFrame:
    """Load the pretraining data.

    Parameters
    ----------
    id_file: str
        ID file path
    sequence_file: str
        Sequence file path
    labels_file: str
        Task labels file path

    Returns
    -------
    pd.DataFrame
        Pretraining data

    """
    if not os.path.exists(id_file):
        raise FileNotFoundError(f"ID file not found: {id_file}")

    if not os.path.exists(sequence_file):
        raise FileNotFoundError(f"Sequence file not found: {sequence_file}")

    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"Task labels file not found: {labels_file}")

    with open(id_file, "rb") as file:
        patient_ids = pickle.load(file)

    data = pd.read_parquet(sequence_file)
    labels = pd.read_parquet(labels_file)
    data = data.merge(labels, on='patient_id') # add task labels

    return data.loc[data["patient_id"].isin(patient_ids["pretrain"])]


def load_finetune_data(
    id_file: str,
    sequence_file: str,
    labels_file: str,
    valid_scheme: str,
    num_finetune_patients: str
) -> pd.DataFrame:
    """Load the finetuning data.

    Parameters
    ----------
    id_file: str
        ID file path
    sequence_file: str
        Sequence file path
    labels_file: str
        Task labels file path
    valid_scheme: str
        Validation scheme
    num_finetune_patients: str
        Number of finetune patients

    Returns
    -------
    pd.DataFrame
        Finetuning data

    """
    if not os.path.exists(id_file):
        raise FileNotFoundError(f"ID file not found: {id_file}")

    if not os.path.exists(sequence_file):
        raise FileNotFoundError(f"Sequence file not found: {sequence_file}")

    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"Task labels file not found: {labels_file}")

    with open(id_file, "rb") as file:
        patient_ids = pickle.load(file)

    data = pd.read_parquet(sequence_file)
    labels = pd.read_parquet(labels_file)
    data = data.merge(labels, on='patient_id') # add task labels

    fine_tune = data.loc[
        data["patient_id"].isin(
            patient_ids["finetune"][valid_scheme][num_finetune_patients],
        )
    ]
    fine_test = data.loc[data["patient_id"].isin(patient_ids["test"])]

    return fine_tune, fine_test

def get_run_id(
    checkpoint_dir: str,
    retrieve: bool = False,
    run_id_file: str = "wandb_run_id.txt",
    length: int = 8,
) -> str:
    """Fetch the run ID for the current run.

    If the run ID file exists, retrieve the run ID from the file.
    Otherwise, generate a new run ID and save it to the file.

    Parameters
    ----------
    checkpoint_dir: str
        Directory to store the run ID file
    retrieve: bool, optional
        Retrieve the run ID from the file, by default False
    run_id_file: str, optional
        Run ID file name, by default "wandb_run_id.txt"
    length: int, optional
        String length of the run ID, by default 8

    Returns
    -------
    str
        Run ID for the current run

    """
    run_id_path = os.path.join(checkpoint_dir, run_id_file)
    if retrieve and os.path.exists(run_id_path):
        with open(run_id_path, "r") as file:
            run_id = file.read().strip()
    else:
        run_id = str(uuid.uuid4())[:length]
        with open(run_id_path, "w") as file:
            file.write(run_id)
    return run_id

def load_model(
    model_type: str,
    model_path: str,
    tokenizer: ConceptTokenizer,
    pre_model_config: Optional[Dict[str, Any]] = None,
    fine_model_config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
    load_finetune: bool = True,
) -> torch.nn.Module:
    """
    Return a loaded model from model_path, using tokenizer information.

    If config arguments are not provided, the default configs built into the
    PyTorch classes are used.

    Parameters
    ----------
    model_path : str
        Path to the fine-tuned model to load.
    tokenizer : tokenizer object
        Loaded tokenizer object that is used with the model.
    pre_model_config : dict, optional
        Config to override default values of a pretrained model.
    fine_model_config : dict, optional
        Config to override default values of a finetuned model.
    device : str, optional
        CUDA device to use for loading the model. Defaults to GPU if not specified.
    load_finetune: bool, optional:
        If True, load the the finetuned model.

    Returns
    -------
    torch.nn.Module
    The loaded PyTorch model.
    """
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create the skeleton of a pretrained and finetuned model
    if model_type == "cehr_bert":
        pretrained_model = BertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = BertFinetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {}),
        )
    elif model_type == "cehr_xlnet":
        pretrained_model = XlnetPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = XlnetFinetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {}),
        )
    elif model_type == "cehr_modernbert":
        pretrained_model = ModernbertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = ModernbertFinetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {}),
        )
    elif model_type == "ehr_llama":
        pretrained_model = LlamaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = LlamaFinetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {}),
        )
    elif model_type == "ehr_mamba":
        pretrained_model = MambaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = MambaFinetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {})
        )
    elif model_type == "ehr_mamba2":
        pretrained_model = Mamba2Pretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            **(pre_model_config or {}),
        )
        pretrained_model.eval()
        finetuned_model = Mamba2Finetune(
            pretrained_model=pretrained_model,
            **(fine_model_config or {})
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Select model to load
    model = finetuned_model if load_finetune else pretrained_model

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint["state_dict"]

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model

def get_model_embeddings(
    model: Union[BertFinetune],
) -> torch.nn.Module:
    """
    Retrieve the embedding module from a given model.

    Parameters
    ----------
    model : torch.nn.Module
        The model from which embeddings are to be extracted.

    Returns
    -------
    torch.nn.Module
        The embeddings component of the specified model.

    Raises
    ------
    ValueError
        If the model type is not supported, raises a ValueError.
    """
    if isinstance(model, BertFinetune):
        return model.pretrained_model.embeddings
    if isinstance(model, MambaFinetune):
        return model.embeddings
    raise ValueError("Model not supported")


def get_model_embeddings_list(
    model: Union[BertFinetune],
) -> Dict[str, torch.nn.Module]:
    """
    Extract specific embedding components from a given model.

    Parameters
    ----------
    model : torch.nn.Module
        The model from which specific embeddings are to be extracted.

    Returns
    -------
    Dict[str, torch.nn.Module]
        A dictionary mapping the names of embedding types to
        their respective torch.nn.Module components.

    Raises
    ------
    ValueError
        If the model type is not supported, a ValueError is raised.
    """
    if isinstance(model, BertFinetune):
        return {
            "concept_embeddings": model.pretrained_model.embeddings.concept_embedding,
            "token_type_embeddings": model.pretrained_model.embeddings.token_type_embeddings,
            "time_embeddings": model.pretrained_model.embeddings.time_embedding,
            "sex_embeddings": model.pretrained_model.embeddings.sex_embedding,
            "age_embeddings": model.pretrained_model.embeddings.age_embedding,
            "bmi_embeddings": model.pretrained_model.embeddings.bmi_embedding,
            "visit_order_embeddings": model.pretrained_model.embeddings.positional_embedding,
            "visit_segment_embeddings": model.pretrained_model.embeddings.visit_embedding,
        }
    if isinstance(model, MambaFinetune):
        return {
            "concept_embeddings": model.embeddings.word_embeddings,
            "token_type_embeddings": model.embeddings.token_type_embeddings,
            "time_embeddings": model.embeddings.time_embeddings,
            "sex_embeddings": model.embeddings.sex_embeddings,
            "age_embeddings": model.embeddings.age_embeddings,
            "bmi_embeddings": model.embeddings.bmi_embeddings,
            "visit_order_embeddings": model.embeddings.visit_order_embeddings,
            "visit_segment_embeddings": model.embeddings.visit_segment_embeddings,
        }
    raise ValueError("Model not supported")

def split_patient_wise(df: pd.DataFrame, args: 'Namespace.argparse', label_col: str):
    # Step 1: Get patient-level labels
    # Create a summary dataframe where each patient has a single label
    # For example, if any event has "death in 1 year" label, the whole patient is labeled as 1
    patient_labels = df.groupby('patient_id')[label_col].max().reset_index()

    # Step 2: Split patients into train and test sets with stratification
    train_patients, test_patients = train_test_split(
        patient_labels['patient_id'], 
        test_size=args.val_size, 
        random_state=args.seed, 
        stratify=patient_labels[label_col]  # stratify based on the patient-level label
    )

    # Step 3: Create train and test sets by filtering the original dataframe
    train_df = df[df['patient_id'].isin(train_patients)]
    test_df = df[df['patient_id'].isin(test_patients)]

    return train_df, test_df

def progressive_stratified_split(train_df: pd.DataFrame, args: 'Namespace.argparse', label_col: str) -> pd.DataFrame:
    """Split the pretrain dataset into progressively larger subsets with equal label distribution.
    Stratify the data by the outcome column.

    Parameters:
        train_df: The dataframe to split.
        args: User parser arguments.
        label: The outcome column to stratify by.

    Returns:
        Dataframe with predefined size stratified by the outcome.
    """
    # Shuffle and stratify the dataset based on the outcome column
    train_df = train_df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    # Initialize StratifiedKFold to create stratified chunks given number of chunks `n_chunk`
    stratified_kfold = StratifiedKFold(n_splits=args.n_chunk, shuffle=True, random_state=args.seed)

    # Stratify the data into `n_chunk` while preserving class distribution
    chunks = []
    for _, test_index in stratified_kfold.split(train_df, train_df[label_col]):
        chunks.append(train_df.iloc[test_index])

    # Combine chunks progressively
    splits = []
    for i in range(1, args.n_chunk):
        # Concatenate the first `i` chunks
        subset = pd.concat(chunks[:i]).reset_index(drop=True)
        splits.append(subset)
    splits.append(train_df) # add full train set
    
    split = splits[args.idx_chunk] # Select size;  e.g., for n_chunk=4: 0 -> 0.25, 1: -> 0.5 -> 2: 0.75)).

    return split
