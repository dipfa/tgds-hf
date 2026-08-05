# Modified by dipfa

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers.models.xlnet.modeling_xlnet import (
    XLNetPreTrainedModel,
    XLNetLMHeadModel
)
from transformers.utils import ModelOutput

class XlnetClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        """Initialize the head."""
        super().__init__()
        hidden_size = config.hidden_size
        classifier_dropout = 0.1
        num_labels = 2
        
        self.dense = nn.Linear(config.vocab_size, hidden_size)
        self.dropout = nn.Dropout(classifier_dropout)
        self.out_proj = nn.Linear(hidden_size, num_labels)
        self.config = config
        self.relu = nn.ReLU()

    def forward(self, features, **kwargs):
        """Forward pass."""
        x = features  # Pooling is done by the forward pass
        x = self.dropout(x)
        x = self.dense(x)
        x = self.relu(x)
        x = self.dropout(x)

        return self.out_proj(x)

@dataclass
class CustomXLNetSequenceClassifierOutput(ModelOutput):
    """
    Base class for outputs of XLNet sentence classification models.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None

class CustomXLNetForSequenceClassification(XLNetPreTrainedModel):
    def __init__(self, config, num_labels):
        super().__init__(config)
        self.num_labels = num_labels
        self.config = config
        self.backbone = XLNetLMHeadModel(config)
        self.classifier = XlnetClassificationHead(config)
    
        # Initialize weights and apply final processing
        self.post_init()
        
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        task_indices: Optional[torch.LongTensor] = None,  # Add task_indices
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union['SequenceClassifierOutput', Tuple[torch.FloatTensor]]:
        if inputs_embeds is not None:
            sequence_outputs = self.backbone(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        else:
            sequence_outputs = self.backbone(
                input_ids=input_ids,
                inputs_embeds=None,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        
        last_hidden_states = sequence_outputs[0]
        batch_size = last_hidden_states.shape[0]

        # Pool the hidden states for the last tokens before padding
        # to use for classification
        last_token_indexes = (
            torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
        )
        pooled_last_hidden_states = last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            last_token_indexes,
        ]
        
        logits = self.classifier(pooled_last_hidden_states)
        
        loss = None
        if labels is not None:
            if self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + sequence_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CustomXLNetSequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=sequence_outputs.hidden_states,
        )
    