"""
models/seq2seq.py
-----------------
Seq2Seq model combining the CNN-GRU Encoder and the attention-based Decoder.

During training, teacher forcing is applied: the ground-truth target token
at position ``t`` is used as the decoder input at step ``t+1``.
"""

import torch
import torch.nn as nn

from src.models.encoder import Encoder
from src.models.decoder import Decoder


class Seq2Seq(nn.Module):
    """End-to-end sequence-to-sequence translation model.

    Args:
        encoder: An :class:`~src.models.encoder.Encoder` instance.
        decoder: A :class:`~src.models.decoder.Decoder` instance.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src: torch.Tensor,
        trg: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with teacher forcing.

        Args:
            src: Source keypoint sequences, shape ``(batch, T, INPUT_DIM)``.
            trg: Target token sequences (including SOS / EOS),
                 shape ``(batch, S)``.

        Returns:
            Logit tensor of shape ``(batch, S-1, vocab_size)``.  The first
            token (SOS) is consumed as initial decoder input and is not
            predicted, hence the ``S-1`` output steps.
        """
        encoder_outputs, hidden = self.encoder(src)  # encode the full sequence

        # First decoder input is the <SOS> token
        input_token = trg[:, 0]  # (batch,)
        outputs = []

        for t in range(1, trg.shape[1]):
            logits, hidden = self.decoder(input_token, hidden, encoder_outputs)
            outputs.append(logits.unsqueeze(1))   # (batch, 1, vocab_size)
            input_token = trg[:, t]               # teacher forcing

        return torch.cat(outputs, dim=1)          # (batch, S-1, vocab_size)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(vocab_size: int, input_dim: int, hidden_dim: int) -> Seq2Seq:
    """Instantiate a :class:`Seq2Seq` model from scalar hyperparameters.

    Args:
        vocab_size: Total vocabulary size (including special tokens).
        input_dim:  Feature dimensionality per time step.
        hidden_dim: GRU hidden state size.

    Returns:
        A freshly initialised :class:`Seq2Seq` model.
    """
    encoder = Encoder(input_dim=input_dim, hidden_dim=hidden_dim)
    decoder = Decoder(vocab_size=vocab_size, hidden_dim=hidden_dim)
    return Seq2Seq(encoder, decoder)
