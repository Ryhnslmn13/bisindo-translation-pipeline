"""
models/encoder.py
-----------------
CNN-GRU Encoder for the BISINDO SLT pipeline.

Architecture
~~~~~~~~~~~~
Input: (batch, T, INPUT_DIM)
  └─ Conv1D (kernel=3, out=256, padding=1)  -- local temporal patterns
  └─ ReLU
  └─ GRU (hidden=HIDDEN_DIM)
Output: encoder_outputs (batch, T, HIDDEN_DIM),
        hidden           (1, batch, HIDDEN_DIM)
"""

from typing import Optional

import torch
import torch.nn as nn

from src.config import INPUT_DIM, HIDDEN_DIM, DROPOUT


class Encoder(nn.Module):
    """1-D CNN followed by a single-layer GRU.

    The CNN captures local temporal patterns in the keypoint sequence before
    passing the feature map to the GRU for sequential modelling.

    Args:
        input_dim:  Feature dimensionality per time step (default: :data:`~src.config.INPUT_DIM`).
        hidden_dim: GRU hidden state size (default: :data:`~src.config.HIDDEN_DIM`).
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels=input_dim,
            out_channels=256,
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(256, hidden_dim, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x:       Input tensor of shape ``(batch, T, input_dim)``.
            lengths: Optional 1-D tensor of valid sequence lengths ``(batch,)``.

        Returns:
            ``(encoder_outputs, hidden)`` where

            * ``encoder_outputs`` has shape ``(batch, T, hidden_dim)``
            * ``hidden`` has shape ``(1, batch, hidden_dim)``
        """
        # Conv1d expects (batch, channels, length)
        x = x.permute(0, 2, 1)        # → (batch, input_dim, T)
        x = self.dropout(self.relu(self.conv1d(x)))  # → (batch, 256, T)
        x = x.permute(0, 2, 1)        # → (batch, T, 256)

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, hidden = self.gru(packed)
            encoder_outputs, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
        else:
            encoder_outputs, hidden = self.gru(x)
        return encoder_outputs, hidden
