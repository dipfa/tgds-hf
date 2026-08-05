# Modified by dipfa

"""Mamba2 model."""
import time
from typing import Any, Dict, Optional, Tuple, Union

import pytorch_lightning as pl
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from torch import nn
from torch.cuda.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import Mamba2Config, Mamba2ForCausalLM

from odyssey.models.ehr_mamba2.mamba_utils import (
    Mamba2ForMultiHeadSequenceClassification,
    Mamba2ForSequenceClassification,
    Mamba2SequenceClassifierOutput,
)
from odyssey.models.embeddings import MambaEmbeddingsForCEHR

class Mamba2Pretrain(pl.LightningModule):
    """Mamba2 model for pretraining."""

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 768,
        time_embeddings_size: int = 32,
        visit_order_size: int = 3,
        type_vocab_size: int = 12,
        sex_vocab_size: int = 3,
        bmi_vocab_size: int = 56,
        max_num_visits: int = 512,
        max_seq_length: int = 2048,
        state_size: int = 64,
        num_heads: int = 24,
        head_dim: int = 64,
        num_hidden_layers: int = 32,
        expand: int = 2,
        conv_kernel: int = 4,
        learning_rate: float = 5e-5,
        dropout_prob: float = 0.1,
        padding_idx: int = 0,
        cls_idx: int = 5, # used as bos token
        eos_idx: int = 4,
        n_groups: int = 1,
        chunk_size: int = 256,
        use_mambapy: bool = True
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.time_embeddings_size = time_embeddings_size
        self.visit_order_size = visit_order_size
        self.type_vocab_size = type_vocab_size
        self.sex_vocab_size = sex_vocab_size
        self.bmi_vocab_size = bmi_vocab_size
        self.max_num_visits = max_num_visits
        self.max_seq_length = max_seq_length
        self.state_size = state_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_hidden_layers = num_hidden_layers
        self.expand = expand
        self.conv_kernel = conv_kernel
        self.learning_rate = learning_rate
        self.dropout_prob = dropout_prob
        self.padding_idx = padding_idx
        self.cls_idx = cls_idx
        self.eos_idx = eos_idx
        self.n_groups = n_groups
        self.chunk_size = chunk_size
        self.use_mambapy = use_mambapy

        self.config = Mamba2Config(
            vocab_size=self.vocab_size,
            hidden_size=self.embedding_size,
            state_size=self.state_size,
            num_hidden_layers=self.num_hidden_layers,
            expand=self.expand,
            conv_kernel=self.conv_kernel,
            pad_token_id=self.padding_idx,
            bos_token_id=self.cls_idx,
            eos_token_id=self.eos_idx,
            n_groups=self.n_groups,
            chunk_size=self.chunk_size,
            dropout=self.dropout_prob,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            max_position_embeddings=self.max_seq_length,
            use_mambapy=self.use_mambapy
        )

        self.embeddings = MambaEmbeddingsForCEHR(
            config=self.config,
            type_vocab_size=self.type_vocab_size,
            sex_vocab_size=self.sex_vocab_size,
            bmi_vocab_size=self.bmi_vocab_size,
            max_num_visits=self.max_num_visits,
            time_embeddings_size=self.time_embeddings_size,
            visit_order_size=self.visit_order_size,
            hidden_dropout_prob=self.dropout_prob,
        )
        # Initialize weights and apply final processing
        self.post_init()

        # Mamba has its own initialization
        self.model = Mamba2ForCausalLM(config=self.config)

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Initialize the weights."""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def post_init(self) -> None:
        """Apply weight initialization."""
        self.apply(self._init_weights)

    def forward(
        self,
        inputs: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        labels: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[bool] = False,
        return_dict: Optional[bool] = True,
    ) -> Union[Tuple[torch.Tensor, ...], 'MambaCausalLMOutput']:
        """Forward pass for the model."""
        concept_ids, type_ids, time_stamps, sexs, ages, bmis, visit_orders, visit_segments = inputs
        inputs_embeds = self.embeddings(
            input_ids=concept_ids,
            token_type_ids_batch=type_ids,
            time_stamps=time_stamps,
            sexs=sexs,
            ages=ages,
            bmis=bmis,
            visit_orders=visit_orders,
            visit_segments=visit_segments,
        )

        if labels is None:
            labels = concept_ids

        return self.model(
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
    
    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Any:
        """Train model on training dataset."""
        inputs = (
            batch["concept_ids"],
            batch["type_ids"],
            batch["time_stamps"],
            batch["sexs"],
            batch["ages"],
            batch["bmis"],
            batch["visit_orders"],
            batch["visit_segments"],
        )
        labels = batch["labels"]

        # Ensure use of mixed precision
        t0 = time.time()
        with autocast():
            loss = self(
                inputs,
                labels=labels,
                return_dict=True,
            ).loss
        t1 = time.time()
        self.log("train_loss", loss)
        self.log("train_step_time", t1-t0)
        return loss

    def on_train_epoch_end(self):
        # Track the epoch time
        epoch_time = time.time() - self.epoch_start_time
        
        self.log('train_epoch_time', epoch_time, on_epoch=True)

    def on_train_epoch_start(self):
        # Track epoch start time
        self.epoch_start_time = time.time()

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Any:
        """Evaluate model on validation dataset."""
        inputs = (
            batch["concept_ids"],
            batch["type_ids"],
            batch["time_stamps"],
            batch["sexs"],
            batch["ages"],
            batch["bmis"],
            batch["visit_orders"],
            batch["visit_segments"],
        )
        labels = batch["labels"]

        # Ensure use of mixed precision
        t0 = time.time()
        with autocast():
            loss = self(
                inputs,
                labels=labels,
                return_dict=True,
            ).loss
        t1 = time.time()
        self.log("val_loss", loss, sync_dist=True)
        self.log("val_step_time", t1-t0, sync_dist=True)
        return loss

    def configure_optimizers(
        self,
    ) -> Tuple[list[Any], list[dict[str, SequentialLR | str]]]:
        """Configure optimizers and learning rate scheduler."""
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
        )

        n_steps = self.trainer.estimated_stepping_batches
        n_warmup_steps = int(0.1 * n_steps)
        n_decay_steps = int(0.9 * n_steps)

        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=n_warmup_steps,
        )
        decay = CosineAnnealingLR(
            optimizer,
            T_max=n_decay_steps,
            eta_min=self.learning_rate * 0.01,
        )
        scheduler = SequentialLR(
            optimizer=optimizer,
            schedulers=[warmup, decay],
            milestones=[n_warmup_steps],
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

class Mamba2Finetune(pl.LightningModule):
    """Mamba2 model for fine-tuning."""

    def __init__(
        self,
        pretrained_model: Mamba2Pretrain,
        problem_type: str = "single_label_classification",
        num_labels: int = 2,
        num_tasks: int = 6,
        learning_rate: float = 5e-5,
        classifier_dropout: float = 0.1,
        multi_head: bool = False,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.num_tasks = num_tasks
        self.learning_rate = learning_rate
        self.classifier_dropout = classifier_dropout
        self.multi_head = multi_head
        self.test_outputs = []

        self.config = pretrained_model.config
        self.config.num_labels = self.num_labels
        self.config.classifier_dropout = self.classifier_dropout
        self.config.problem_type = problem_type

        if self.multi_head:
            self.model = Mamba2ForMultiHeadSequenceClassification(
                config=self.config, num_tasks=self.num_tasks
            )
        else:
            self.model = Mamba2ForSequenceClassification(config=self.config)

        # self.post_init()

        self.pretrained_model = pretrained_model
        self.embeddings = self.pretrained_model.embeddings
        self.model.backbone = self.pretrained_model.model.backbone

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Initialize the weights."""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def post_init(self) -> None:
        """Apply weight initialization."""
        self.apply(self._init_weights)

    def forward(
        self,
        inputs: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        labels: Optional[torch.Tensor] = None,
        task_indices: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[bool] = False,
        return_dict: Optional[bool] = True,
    ) -> Union[Tuple[torch.Tensor, ...], Mamba2SequenceClassifierOutput]:
        """Forward pass for the model."""
        concept_ids, type_ids, time_stamps, sexs, ages, bmis, visit_orders, visit_segments = inputs
        inputs_embeds = self.embeddings(
            input_ids=concept_ids,
            token_type_ids_batch=type_ids,
            time_stamps=time_stamps,
            sexs=sexs,
            ages=ages,
            bmis=bmis,
            visit_orders=visit_orders,
            visit_segments=visit_segments,
        )

        return self.model(
            input_ids=concept_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            task_indices=task_indices,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Any:
        """Train model on training dataset."""
        inputs = (
            batch["concept_ids"],
            batch["type_ids"],
            batch["time_stamps"],
            batch["sexs"],
            batch["ages"],
            batch["bmis"],
            batch["visit_orders"],
            batch["visit_segments"],
        )
        labels = batch["labels"]
        task_indices = batch["task_indices"]

        # Ensure use of mixed precision
        t0 = time.time()
        with autocast():
            loss = self(
                inputs,
                labels=labels,
                task_indices=task_indices,
                return_dict=True,
            ).loss
        t1 = time.time()
        self.log("train_loss", loss)
        self.log('train_step_time', t1-t0, on_step=True)
        return loss

    def on_train_epoch_end(self):
        # Track the epoch time
        epoch_time = time.time() - self.epoch_start_time
        
        self.log('train_epoch_time', epoch_time, on_epoch=True)

    def on_train_epoch_start(self):
        # Track epoch start time
        self.epoch_start_time = time.time()

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Any:
        """Evaluate model on validation dataset."""
        inputs = (
            batch["concept_ids"],
            batch["type_ids"],
            batch["time_stamps"],
            batch["sexs"],
            batch["ages"],
            batch["bmis"],
            batch["visit_orders"],
            batch["visit_segments"],
        )
        labels = batch["labels"]
        task_indices = batch["task_indices"]

        # Ensure use of mixed precision
        t0 = time.time()
        with autocast():
            loss = self(
                inputs,
                labels=labels,
                task_indices=task_indices,
                return_dict=True,
            ).loss
        t1 = time.time()
        self.log("val_loss", loss, sync_dist=True)
        self.log("val_step_time", t1-t0, sync_dist=True)
        return loss

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> Any:
        """Test step."""
        inputs = (
            batch["concept_ids"],
            batch["type_ids"],
            batch["time_stamps"],
            batch["sexs"],
            batch["ages"],
            batch["bmis"],
            batch["visit_orders"],
            batch["visit_segments"],
        )
        labels = batch["labels"]
        task_indices = batch["task_indices"]

        # Ensure use of mixed precision
        with autocast():
            outputs = self(
                inputs,
                labels=labels,
                task_indices=task_indices,
                return_dict=True,
            )

        loss = outputs[0]
        logits = outputs[1]
        preds = torch.argmax(logits, dim=1)
        probas = torch.sigmoid(logits)
        log = {
            "loss": loss, 
            "labels": labels,
            "preds": preds, 
            "probas": probas,
            "logits": logits,
        }
        self.test_outputs.append(log)
        return log

    def on_test_epoch_end(self) -> Any:
        """Evaluate after the test epoch."""
        loss = torch.stack([x["loss"] for x in self.test_outputs]).mean().cpu()
        labels = torch.cat([x["labels"] for x in self.test_outputs]).cpu()
        preds = torch.cat([x["preds"] for x in self.test_outputs]).cpu()
        probas = torch.cat([x["probas"] for x in self.test_outputs]).cpu()
        logits = torch.cat([x["logits"] for x in self.test_outputs]).cpu()

        # Update the saved outputs to include all concatanted batches
        self.test_outputs = {
            "loss": loss, 
            "labels": labels,
            "preds": preds, 
            "probas": probas,
            "logits": logits,
        }

        if self.config.problem_type == "multi_label_classification":
            preds_one_hot = np.eye(labels.shape[1])[preds]
            auc = roc_auc_score(labels, preds_one_hot, average="micro")
            ap = average_precision_score(labels, probas[:,1])
            accuracy = accuracy_score(labels, preds_one_hot)
            f1 = f1_score(labels, preds_one_hot, average="micro")
            precision = precision_score(labels, preds_one_hot, average="micro")
            recall = recall_score(labels, preds_one_hot, average="micro")

        else:  # single_label_classification
            auc = roc_auc_score(labels, probas[:,1])
            ap = average_precision_score(labels, probas[:,1])
            accuracy = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds)
            precision = precision_score(labels, preds)
            recall = recall_score(labels, preds)

        self.log("test_loss", loss)
        self.log("test_auc", auc)
        self.log("test_ap", ap)
        self.log("test_acc", accuracy)
        self.log("test_f1", f1)
        self.log("test_precision", precision)
        self.log("test_recall", recall)

        return loss

    def configure_optimizers(
        self,
    ) -> Tuple[list[Any], list[dict[str, SequentialLR | str]]]:
        """Configure optimizers and learning rate scheduler."""
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
        )

        n_steps = self.trainer.estimated_stepping_batches
        n_warmup_steps = int(0.1 * n_steps)
        n_decay_steps = int(0.9 * n_steps)

        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=n_warmup_steps,
        )
        decay = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.01,
            total_iters=n_decay_steps,
        )
        scheduler = SequentialLR(
            optimizer=optimizer,
            schedulers=[warmup, decay],
            milestones=[n_warmup_steps],
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
