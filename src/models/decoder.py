"""
models/decoder.py
-----------------
GRU Decoder with Bahdanau attention for the BISINDO SLT pipeline.

Architecture (single step)
~~~~~~~~~~~~~~~~~~~~~~~~~~
token_in (batch,) → Embedding → (batch, hidden_dim)
  ↓ concat with context (batch, 1, hidden_dim)  → (batch, 1, hidden_dim*2)
  ↓ GRU(hidden_dim*2, hidden_dim)
  ↓ FC(hidden_dim → vocab_size)
output: logits (batch, vocab_size)
"""

from typing import Optional

import torch
import torch.nn as nn

from src.config import HIDDEN_DIM, DROPOUT
from src.models.attention import BahdanauAttention


class Decoder(nn.Module):
    """Single-step GRU decoder with Bahdanau attention.

    Args:
        vocab_size: Number of tokens in the vocabulary.
        hidden_dim: GRU hidden state size (default: :data:`~src.config.HIDDEN_DIM`).
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_dim)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        self.fc  = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        token: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one decoder step.

        Args:
            token:           Current input token ids, shape ``(batch,)``.
            hidden:          Previous decoder hidden state,
                             shape ``(1, batch, hidden_dim)``.
            encoder_outputs: All encoder outputs,
                             shape ``(batch, T, hidden_dim)``.
            mask:            Optional boolean source mask ``(batch, T)``.

        Returns:
            ``(logits, hidden)`` where

            * ``logits``  has shape ``(batch, vocab_size)``
            * ``hidden``  has shape ``(1, batch, hidden_dim)``
        """
        token = token.unsqueeze(1)                         # (batch, 1)
        embedded = self.dropout(self.embedding(token))     # (batch, 1, hidden_dim)

        context, _ = self.attention(hidden, encoder_outputs, mask=mask)
        # context: (batch, 1, hidden_dim)

        gru_input = torch.cat([embedded, context], dim=2) # (batch, 1, hidden_dim*2)
        output, hidden = self.gru(gru_input, hidden)      # (batch, 1, hidden_dim)

        logits = self.fc(self.dropout(output.squeeze(1))) # (batch, vocab_size)
        return logits, hidden
