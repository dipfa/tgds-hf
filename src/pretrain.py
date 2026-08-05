# Modified by dipfa

"""Train the model."""

import argparse
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.strategies.ddp import DDPStrategy
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from odyssey.data.dataset import PretrainDataset, PretrainDatasetDecoder
from odyssey.data.tokenizer import ConceptTokenizer
from odyssey.models.cehr_bert.model import BertPretrain
from odyssey.models.cehr_xlnet.model import XlnetPretrain
from odyssey.models.cehr_modernbert.model import ModernbertPretrain
from odyssey.models.ehr_llama.model import LlamaPretrain
from odyssey.models.ehr_mamba.model import MambaPretrain
from odyssey.models.ehr_mamba2.model import Mamba2Pretrain
from odyssey.models.model_utils import (
    get_run_id,
    load_config,
    save_config,
    load_pretrain_data,
    split_patient_wise,
    progressive_stratified_split
)
from odyssey.utils.utils import seed_everything, save_args


def main(args: argparse.Namespace, model_config: Dict[str, Any]) -> None:
    """Train the model."""
    seed_everything(args.seed)
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("medium")

    logger_type = "csv" # {'csv', 'wandb', False}; False=don't log
    
    # Prepare pretrain data
    pre_data = load_pretrain_data(
        args.id_file,
        args.sequence_file,
        args.labels_file
    )
    
    pre_train, pre_val = split_patient_wise(pre_data, args, f"label_{args.tasks}")

    # If args.n_chunk is greater than 1, the train set is splitted progressively
    if args.n_chunk > 1:
        assert args.idx_chunk <= (args.n_chunk-1), "Can't access an `idx_chunk` that is greater than `n_chunk`-1"
        # Reduce size of train set progressively
        pre_train = progressive_stratified_split(pre_train, args, f"label_{args.tasks}")
    
    # Train Tokenizer
    tokenizer = ConceptTokenizer(data_dir=args.vocab_dir)
    tokenizer.fit_on_vocab()

    # Load datasets
    if args.is_decoder:  # e.g. Mamba
        train_dataset = PretrainDatasetDecoder(
            data=pre_train,
            tokenizer=tokenizer,
            max_len=args.max_len,
        )
        val_dataset = PretrainDatasetDecoder(
            data=pre_val,
            tokenizer=tokenizer,
            max_len=args.max_len,
        )
    else:
        train_dataset = PretrainDataset(
            data=pre_train,
            tokenizer=tokenizer,
            max_len=args.max_len,
            mask_prob=args.mask_prob,
        )
        val_dataset = PretrainDataset(
            data=pre_val,
            tokenizer=tokenizer,
            max_len=args.max_len,
            mask_prob=args.mask_prob,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=args.persistent_workers,
        shuffle=True,
        pin_memory=args.pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=args.persistent_workers,
        pin_memory=args.pin_memory,
    )

    callbacks = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            filename="best",
            save_top_k=1,
            save_last=False,
            verbose=True,
            dirpath=args.checkpoint_dir,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            verbose=True,
            mode="min",
        ),
    ]

    # Create model
    if args.model_type == "cehr_bert":
        model = BertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **model_config,
        )
    elif args.model_type == "cehr_xlnet":
        model = XlnetPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **model_config,
        )
    elif args.model_type == "cehr_modernbert":
        model = ModernbertPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **model_config,
        )
    elif args.model_type == "ehr_llama":
        model = LlamaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            **model_config,
        )
    elif args.model_type == "ehr_mamba":
        model = MambaPretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            **model_config,
        )
    elif args.model_type == "ehr_mamba2":
        model = Mamba2Pretrain(
            vocab_size=tokenizer.get_vocab_size(),
            padding_idx=tokenizer.get_pad_token_id(),
            cls_idx=tokenizer.get_class_token_id(),
            eos_idx=tokenizer.get_eos_token_id(),
            **model_config,
        )

    if logger_type == 'csv': 
        logger = CSVLogger(
            save_dir=args.checkpoint_dir, 
            name='logger',
            version='PT'
        )
    elif logger_type == 'wandb':
        logger = WandbLogger(
            project=args.exp_name,
            save_dir=args.log_dir,
            entity=args.workspace_name,
            id=get_run_id(args.checkpoint_dir),
            resume="allow",
        )
    else:
        logger = None
    
    # Setup PyTorchLightning trainer
    trainer = pl.Trainer(
        accelerator="gpu",
        num_nodes=args.nodes,
        devices=args.gpus,
        strategy=DDPStrategy(find_unused_parameters=True)
        if args.gpus > 1
        else "auto",  # DeepSpeedStrategy(stage=2, offload_optimizer=False)
        precision="16-mixed",
        check_val_every_n_epoch=1,
        max_epochs=args.max_epochs,
        callbacks=callbacks,
        deterministic=False,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=logger,
        log_every_n_steps=args.log_every_n_steps,
        accumulate_grad_batches=args.acc,
        gradient_clip_val=1.0,
    )

    # Train the model
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume_checkpoint,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # project configuration
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=[
            "cehr_bert",
            "cehr_xlnet",
            "cehr_modernbert",
            "ehr_llama",
            "ehr_mamba",
            "ehr_mamba2",
    ],
        help="Model type to select",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        required=True,
        help="Path to model config file",
    )
    parser.add_argument(
        "--workspace-name",
        type=str,
        default=None,
        help="Name of the Wandb workspace",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        required=True,
        help="Path to model config file",
    )
    parser.add_argument(
        "--is-decoder",
        type=bool,
        default=False,
        help="Is the model a decoder (e.g. Mamba) or not",
    )

    # data-related arguments
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to the data directory",
    )
    parser.add_argument(
        "--id-file",
        type=str,
        required=True,
        help="Path to the patient id file",
    )
    parser.add_argument(
        "--sequence-file",
        type=str,
        required=True,
        help="Path to the patient sequence file",
    )
    parser.add_argument(
        "--labels-file",
        type=str,
        required=True,
        help="Path to the task labels file",
    )
    parser.add_argument(
        "--vocab-dir",
        type=str,
        required=True,
        help="Path to the vocabulary directory of json files",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.1,
        help="Validation set size for splitting the data",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=512,
        help="Context length of data",
    )

    # checkpointing and loggig arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to the checkpoint directory",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Path to the log directory",
    )
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default=None,
        help="Checkpoint to resume pretraining from",
    )
    parser.add_argument(
        "--log_every_n_steps",
        type=int,
        default=10,
        help="Number of steps to log the training",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Define the finetune tasks for multi model",
    )

    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--n_chunk",
        type=int,
        default=0,
        help="Number of chunks to split train data into.",
    )
    parser.add_argument(
        "--idx_chunk",
        type=int,
        default=0,
        help="Index of progressive train split data.",
    )

    # Process arguments
    args = parser.parse_args()

    args.vocab_dir = os.path.join(args.data_dir, args.vocab_dir)
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.exp_name)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    config = load_config(args.config_file)
    save_config(config, args.checkpoint_dir, sfx='pt')

    train_config = config["train"]
    for key, value in train_config.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)

    model_config = config["model"]
    model_config["max_seq_length"] = args.max_len # set max_len via args
    
    save_args(args.checkpoint_dir, args)

    main(args, model_config)
