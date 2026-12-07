"""
train.py
--------
Training entry point for the BISINDO Sign Language Translation pipeline.

Usage
~~~~~
::

    python src/train.py

Environment variables (all optional — fall back to src/config.py defaults):

    BISINDO_DATA_ROOT    Path to raw dataset directory
    BISINDO_FEATURE_DIR  Path to pre-extracted .npz feature files
"""

import os
import sys

# Allow running directly via `python src/train.py` from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.config import (
    DEVICE,
    FEATURE_DIR,
    VOCAB_PATH,
    MODEL_PATH,
    INPUT_DIM,
    HIDDEN_DIM,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    PAD_TOKEN,
)
from src.dataset import build_dataloaders
from src.models.seq2seq import build_model
from src.preprocessing.text import load_vocab


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss stops improving.

    Args:
        patience: Number of epochs to wait without improvement before
                  triggering early stopping.
    """

    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE) -> None:
        self.patience = patience
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, loss: float) -> bool:
        """Update state and return ``True`` if training should stop.

        Args:
            loss: Current epoch's validation loss.

        Returns:
            ``True`` if *patience* epochs have passed without improvement.
        """
        if loss < self.best_loss:
            self.best_loss = loss
            self.counter = 0
            return False   # continue training
        self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(model, val_loader, criterion, device) -> float:
    """Compute average loss on the validation set.

    Args:
        model:      The :class:`~src.models.seq2seq.Seq2Seq` model.
        val_loader: Validation :class:`~torch.utils.data.DataLoader`.
        criterion:  Loss function (typically ``nn.CrossEntropyLoss``).
        device:     Torch device.

    Returns:
        Mean validation loss over all batches.
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for src, src_lengths, trg in val_loader:
            src, trg = src.to(device), trg.to(device)
            out = model(src, trg, src_lengths=src_lengths) # (batch, S-1, vocab_size)

            vocab_size = out.shape[-1]
            out = out.reshape(-1, vocab_size)
            trg = trg[:, 1:].reshape(-1)                  # skip SOS

            total_loss += criterion(out, trg).item()

    return total_loss / len(val_loader)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train() -> None:
    """Run the full training loop and save the best model checkpoint."""
    # --- Vocabulary ---
    word2idx, idx2word = load_vocab(VOCAB_PATH)
    vocab_size = len(word2idx)
    pad_idx    = word2idx[PAD_TOKEN]

    # --- Data ---
    train_data = np.load(os.path.join(FEATURE_DIR, "train.npz"), allow_pickle=True)
    val_data   = np.load(os.path.join(FEATURE_DIR, "val.npz"),   allow_pickle=True)

    train_loader, val_loader, _ = build_dataloaders(
        train_data=train_data, val_data=val_data, pad_idx=pad_idx, batch_size=BATCH_SIZE
    )

    # --- Model ---
    model = build_model(vocab_size, INPUT_DIM, HIDDEN_DIM).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    early = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)

    print(f"Device: {DEVICE}")
    print(f"Vocab size: {vocab_size}  |  Input dim: {INPUT_DIM}  |  Hidden dim: {HIDDEN_DIM}")
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")
    print("-" * 60)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        for src, src_lengths, trg in train_loader:
            src, trg = src.to(DEVICE), trg.to(DEVICE)
            optimizer.zero_grad()

            out = model(src, trg, src_lengths=src_lengths)
            vocab_size_out = out.shape[-1]
            loss = criterion(out.reshape(-1, vocab_size_out), trg[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_train = epoch_loss / len(train_loader)
        avg_val   = validate(model, val_loader, criterion, DEVICE)

        train_losses.append(avg_train)
        val_losses.append(avg_val)

        print(f"Epoch {epoch:3d}/{NUM_EPOCHS}  |  "
              f"Train Loss: {avg_train:.4f}  |  Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")

        if early.step(avg_val):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved → {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
