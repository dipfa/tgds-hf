# Modified by dipfa

"""CEHR-ModernBERT model."""
import time
from typing import Any, Optional, Sequence, Tuple, Union
import math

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
from torch import nn, optim
from torch.cuda.amp import autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from transformers import ModernBertConfig
from transformers.modeling_outputs import CausalLMOutput, SequenceClassifierOutput
from transformers.models.modernbert.modeling_modernbert import ModernBertForMaskedLM

from odyssey.models.embeddings import EmbeddingsForCEHR
from odyssey.models.cehr_modernbert.modernbert_utils import CustomModernBertForSequenceClassification

class ModernbertPretrain(pl.LightningModule):
    """Modernbert model for pretraining."""

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 768,
        time_embeddings_size: int = 32,
        type_vocab_size: int = 12,
        sex_vocab_size: int = 3,
        bmi_vocab_size: int = 56,
        max_seq_length: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        intermediate_size: int = 3072,
        learning_rate: float = 5e-5,
        eta_min: float = 1e-8,
        num_iterations: int = 10,
        increase_factor: float = 2,
        dropout_prob: float = 0.1,
        padding_idx: int = 0,
        use_adamw: bool = True,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.time_embeddings_size = time_embeddings_size
        self.type_vocab_size = type_vocab_size
        self.sex_vocab_size = sex_vocab_size
        self.bmi_vocab_size = bmi_vocab_size
        self.max_seq_length = max_seq_length
        self.depth = depth
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.learning_rate = learning_rate
        self.eta_min = eta_min
        self.num_iterations = num_iterations
        self.increase_factor = increase_factor
        self.dropout_prob = dropout_prob
        self.padding_idx = padding_idx
        self.use_adamw = use_adamw

        self.config = ModernBertConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.embedding_size,
            num_hidden_layers=self.depth,
            num_attention_heads=self.num_heads,
            intermediate_size=self.intermediate_size,
            mlp_dropout=self.dropout_prob,
            attention_dropout=self.dropout_prob,
            max_position_embeddings=self.max_seq_length,
            pad_token_id=self.padding_idx,
            cls_token_id=1,
            hidden_activation='gelu',
            local_attention=128
        )
        
        # ModernBertForMaskedLM
        ## ModernBertModel
        self.embeddings = EmbeddingsForCEHR(
            vocab_size=self.vocab_size,
            embedding_size=self.embedding_size,
            time_embeddings_size=self.time_embeddings_size,
            type_vocab_size=self.type_vocab_size,
            sex_vocab_size=self.sex_vocab_size,
            bmi_vocab_size=self.bmi_vocab_size,
            max_len=self.max_seq_length,
            padding_idx=self.padding_idx,
        )
        
        self.transformer = ModernBertForMaskedLM(self.config)
        
        # Initialize weights and apply final processing
        self.post_init()
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize the weights."""
        cutoff_factor = self.config.initializer_cutoff_factor
        if cutoff_factor is None:
            cutoff_factor = 3

        def init_weight(module: nn.Module, std: float):
            nn.init.trunc_normal_(
                module.weight,
                mean=0.0,
                std=std,
                a=-cutoff_factor * std,
                b=cutoff_factor * std,
            )

            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        stds = {
            "in": self.config.initializer_range,
            "out": self.config.initializer_range / math.sqrt(2.0 * self.config.num_hidden_layers),
            "embedding": self.config.initializer_range,
            "final_out": self.config.hidden_size**-0.5,
        }

        if isinstance(module, ModernBertForMaskedLM):
            init_weight(module.decoder, stds["out"])
        elif isinstance(module, CustomModernBertForSequenceClassification):
            init_weight(module.classifier, stds["final_out"])
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            if module.bias is not None:
                module.bias.data.zero_()

    def post_init(self) -> None:
        """Apply post initialization."""
        self.apply(self._init_weights)

    def forward(
        self,
        input_: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor, ...], CausalLMOutput]:
        """Forward pass for the model."""
        concept_ids, type_ids, time_stamps, sexs, ages, bmis, visit_orders, visit_segments = input_
        inputs_embeds  = self.embeddings(
            concept_ids,
            type_ids,
            time_stamps,
            sexs,
            ages,
            bmis,
            visit_orders,
            visit_segments,
        )
        
        if labels is None:
            labels = concept_ids

        return self.transformer(
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
    
    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Compute training step."""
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

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Compute validation step."""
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

    def configure_optimizers(self) -> Tuple[Sequence[optim.Optimizer], Sequence[Any]]:
        """Configure optimizers and learning rate scheduler."""
        if self.use_adamw:
            optimizer = optim.AdamW(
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

            linear_decay = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=n_decay_steps,
            )

            scheduler = SequentialLR(
                optimizer=optimizer,
                schedulers=[warmup, linear_decay],
                milestones=[n_warmup_steps],
            )

            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        optimizer = optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
        )
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.num_iterations,
            T_mult=self.increase_factor,
            eta_min=self.eta_min,
        )
        return [optimizer], [{"scheduler": scheduler}]

class ModernbertFinetune(pl.LightningModule):
    """Modernbert model for finetuning."""

    def __init__(
        self,
        pretrained_model: ModernbertPretrain,
        problem_type: str = "single_label_classification",
        num_labels: int = 2,
        hidden_size: int = 768,
        learning_rate: float = 5e-5,
        classifier_dropout: float = 0.1,
        multi_head: bool = False
    ):
        super().__init__()
        self.num_labels = num_labels
        self.learning_rate = learning_rate
        self.classifier_dropout = classifier_dropout
        self.hidden_size = hidden_size
        self.problem_type = problem_type
        self.test_outputs = []
        
        self.config = pretrained_model.config
        self.config.num_labels = self.num_labels
        self.config.classifier_dropout = self.classifier_dropout
        self.config.problem_type = self.problem_type
        self.config.classifier_dropout = 0.1
        self.config.problem_type = "single_label_classification"
        
        self.model = CustomModernBertForSequenceClassification(self.config, self.num_labels)

        self.post_init()
        self.pretrained_model = pretrained_model
        self.embeddings = self.pretrained_model.embeddings
        self.model.backbone = self.pretrained_model.transformer

        self.use_adamw = True

    def _init_weights(self, module: nn.Module):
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
            if module.bias is not None:
                module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def post_init(self):
        """Apply post initialization."""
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
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor, ...], 'SequenceClassifierOutput']:
        """Forward pass for the model."""
        concept_ids, type_ids, time_stamps, sexs, ages, bmis, visit_orders, visit_segments = inputs
        inputs_embeds = self.embeddings(
            concept_ids,
            type_ids,
            time_stamps,
            sexs,
            ages,
            bmis,
            visit_orders,
            visit_segments,
        )

        return self.model(
            input_ids=concept_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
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
        self.log('train_step_time', t1-t0, on_step=True)
        return loss

    def on_train_epoch_end(self):
        # Track the epoch time
        epoch_time = time.time() - self.epoch_start_time
        
        self.log('train_epoch_time', epoch_time, on_epoch=True)

    def on_train_epoch_start(self):
        # Track epoch start time
        self.epoch_start_time = time.time()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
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

    def test_step(self, batch: torch.Tensor, batch_idx: int):
        """Compute test step."""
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
        with autocast():
            outputs = self(
                inputs,
                labels=labels,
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

    def on_test_epoch_end(self):
        """Compute metrics on test set."""
        labels = torch.cat([x["labels"] for x in self.test_outputs]).cpu()
        preds = torch.cat([x["preds"] for x in self.test_outputs]).cpu()
        probas = torch.cat([x["probas"] for x in self.test_outputs]).cpu()
        loss = torch.stack([x["loss"] for x in self.test_outputs]).mean().cpu()
        self.log("test_loss", loss)
        self.log("test_auc", roc_auc_score(labels, probas[:,1]))
        self.log("test_ap", average_precision_score(labels, probas[:,1]))
        self.log("test_acc", accuracy_score(labels, preds))
        self.log("test_f1", f1_score(labels, preds))
        self.log("test_precision", precision_score(labels, preds))
        self.log("test_recall", recall_score(labels, preds))
        return loss

    def configure_optimizers(self) -> Tuple[Sequence[optim.Optimizer], Sequence[Any]]:
        """Configure optimizers and learning rate scheduler."""
        if self.use_adamw:
            optimizer = optim.AdamW(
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

            linear_decay = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=n_decay_steps,
            )

            scheduler = SequentialLR(
                optimizer=optimizer,
                schedulers=[warmup, linear_decay],
                milestones=[n_warmup_steps],
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.num_iterations,
            T_mult=self.increase_factor,
            eta_min=self.eta_min,
        )
        return [optimizer], [{"scheduler": scheduler}]
