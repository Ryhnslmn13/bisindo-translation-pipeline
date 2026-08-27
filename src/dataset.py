"""
dataset.py
----------
PyTorch Dataset and DataLoader utilities for the BISINDO SLT pipeline.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.augmentation import augment as apply_augment
from src.config import BATCH_SIZE, PAD_TOKEN


class SignDataset(Dataset):
    """Map-style dataset for sign language keypoint sequences.

    Args:
        X:       List of feature arrays, each of shape ``(T, INPUT_DIM)``.
        Y:       List of token-id lists (including SOS / EOS).
        augment: If ``True`` random augmentations are applied during
                 ``__getitem__`` (intended for the training split only).
    """

    def __init__(self, X: List[np.ndarray], Y: List[List[int]], augment: bool = False) -> None:
        self.X = X
        self.Y = Y
        self.augment = augment

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.X)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = np.asarray(self.X[idx], dtype=np.float32)
        tokens = np.asarray(self.Y[idx], dtype=np.int64)

        if self.augment:
            seq = apply_augment(seq)

        return torch.from_numpy(seq), torch.from_numpy(tokens)


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of ``(sequence, tokens)`` pairs to equal length.

    Sequences are zero-padded; token sequences are padded with the ``<PAD>``
    index (0 by convention, but resolved at call time via the closure below).

    This function is passed as ``collate_fn`` to :class:`torch.utils.data.DataLoader`.
    """
    seqs, token_lists = zip(*batch)
    seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    tokens_padded = pad_sequence(token_lists, batch_first=True, padding_value=0)
    return seqs_padded, tokens_padded


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_collate_fn(pad_idx: int):
    """Return a collate function that uses *pad_idx* for token padding.

    Args:
        pad_idx: Integer index of the ``<PAD>`` token.

    Returns:
        A collate function compatible with :class:`torch.utils.data.DataLoader`.
    """
    def _collate(batch):
        seqs, token_lists = zip(*batch)
        seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
        tokens_padded = pad_sequence(token_lists, batch_first=True, padding_value=pad_idx)
        return seqs_padded, tokens_padded
    return _collate


def build_dataloaders(
    train_data: dict,
    val_data: dict,
    test_data: dict,
    pad_idx: int,
    batch_size: int = BATCH_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Construct train / val / test :class:`DataLoader` objects.

    Args:
        train_data: Dict with keys ``"X"`` and ``"Y"`` (training split).
        val_data:   Dict with keys ``"X"`` and ``"Y"`` (validation split).
        test_data:  Dict with keys ``"X"`` and ``"Y"`` (test split).
        pad_idx:    Index of the ``<PAD>`` token in the vocabulary.
        batch_size: Mini-batch size (default from :mod:`src.config`).

    Returns:
        A ``(train_loader, val_loader, test_loader)`` tuple.
    """
    collate = make_collate_fn(pad_idx)

    train_dataset = SignDataset(train_data["X"], train_data["Y"], augment=True)
    val_dataset   = SignDataset(val_data["X"],   val_data["Y"],   augment=False)
    test_dataset  = SignDataset(test_data["X"],  test_data["Y"],  augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  collate_fn=collate)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, collate_fn=collate)

    return train_loader, val_loader, test_loader
