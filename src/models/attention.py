"""
models/attention.py
-------------------
Bahdanau (additive) attention mechanism.

Reference: Bahdanau et al., 2015 — "Neural Machine Translation by Jointly
Learning to Align and Translate".

Given a decoder hidden state and the full encoder output sequence, this
module computes a context vector as a weighted sum of encoder outputs.
"""

from typing import Optional

import torch
import torch.nn as nn

from src.config import HIDDEN_DIM


class BahdanauAttention(nn.Module):
    """Additive attention mechanism.

    Args:
        hidden_dim: Dimensionality of both the encoder and decoder hidden
                    states (default: :data:`~src.config.HIDDEN_DIM`).
    """

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.V  = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute context vector and attention weights.

        Args:
            hidden:          Decoder hidden state of shape
                             ``(1, batch, hidden_dim)``.
            encoder_outputs: All encoder outputs of shape
                             ``(batch, T, hidden_dim)``.
            mask:            Optional boolean mask of shape ``(batch, T)``
                             where ``True`` indicates valid (non-padded) frames.

        Returns:
            ``(context, attention_weights)`` where

            * ``context``            has shape ``(batch, 1, hidden_dim)``
            * ``attention_weights``  has shape ``(batch, T, 1)``
        """
        # Expand hidden to (batch, 1, hidden_dim) for broadcasting
        hidden = hidden.permute(1, 0, 2)           # (batch, 1, hidden_dim)

        # Score function: V * tanh(W1(encoder) + W2(hidden))
        score = self.V(
            torch.tanh(
                self.W1(encoder_outputs) + self.W2(hidden)
            )
        )  # (batch, T, 1)

        if mask is not None:
            score = score.masked_fill(~mask.unsqueeze(-1), -1e9)

        attention_weights = torch.softmax(score, dim=1)  # (batch, T, 1)
        context = (attention_weights * encoder_outputs).sum(dim=1, keepdim=True)
        # context: (batch, 1, hidden_dim)

        return context, attention_weights
