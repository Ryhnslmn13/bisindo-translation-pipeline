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
from src.config import BATCH_SIZE, RAW_DIM
from src.preprocessing.video import compute_velocity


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
            # Augment body-normalised positions first, then recompute velocity
            pos = apply_augment(seq[:, :RAW_DIM])
            seq = compute_velocity(pos)

        return torch.from_numpy(seq), torch.from_numpy(tokens)


# ---------------------------------------------------------------------------
# Collation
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
        src_lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
        tokens_padded = pad_sequence(token_lists, batch_first=True, padding_value=pad_idx)
        return seqs_padded, src_lengths, tokens_padded
    return _collate


def build_dataloaders(
    train_data: Optional[dict] = None,
    val_data: Optional[dict] = None,
    test_data: Optional[dict] = None,
    pad_idx: int = 0,
    batch_size: int = BATCH_SIZE,
) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """Construct train / val / test :class:`DataLoader` objects.

    Args:
        train_data: Dict with keys ``"X"`` and ``"Y"`` (training split), or ``None``.
        val_data:   Dict with keys ``"X"`` and ``"Y"`` (validation split), or ``None``.
        test_data:  Dict with keys ``"X"`` and ``"Y"`` (test split), or ``None``.
        pad_idx:    Index of the ``<PAD>`` token in the vocabulary.
        batch_size: Mini-batch size (default from :mod:`src.config`).

    Returns:
        A ``(train_loader, val_loader, test_loader)`` tuple (``None`` for omitted splits).
    """
    collate = make_collate_fn(pad_idx)

    train_loader = (
        DataLoader(
            SignDataset(train_data["X"], train_data["Y"], augment=True),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate,
        )
        if train_data is not None
        else None
    )
    val_loader = (
        DataLoader(
            SignDataset(val_data["X"], val_data["Y"], augment=False),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        if val_data is not None
        else None
    )
    test_loader = (
        DataLoader(
            SignDataset(test_data["X"], test_data["Y"], augment=False),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        if test_data is not None
        else None
    )

    return train_loader, val_loader, test_loader
