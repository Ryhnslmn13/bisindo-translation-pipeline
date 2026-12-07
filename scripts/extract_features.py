"""
scripts/extract_features.py
---------------------------
Run the full MediaPipe feature extraction pipeline for all video splits and
save the results as compressed NumPy archives.

This script should be run **once** after the dataset is in place and before
training.  It reads the annotation CSV, splits the data (70 / 15 / 15),
processes each video, and writes three ``.npz`` files:

    features/train.npz
    features/val.npz
    features/test.npz

Each archive contains:
    * ``X`` — array of shape ``(N,)`` of dtype ``object``, each element a
              float32 array of shape ``(TARGET_LEN, INPUT_DIM)``.
    * ``Y`` — array of shape ``(N,)`` of dtype ``object``, each element a
              list of integer token ids.

Usage
~~~~~
::

    python scripts/extract_features.py

Environment variables (optional):

    BISINDO_DATA_ROOT    Path to dataset root (default: ``data/``)
    BISINDO_FEATURE_DIR  Output directory     (default: ``features/``)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    DATA_ROOT,
    FEATURE_DIR,
    VOCAB_PATH,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.preprocessing.text import clean_text, load_vocab, tokenize
from src.preprocessing.video import process_video


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_split(X, Y, name: str) -> None:
    """Save a (X, Y) split to ``FEATURE_DIR/<name>.npz``."""
    path = os.path.join(FEATURE_DIR, f"{name}.npz")
    X_arr = np.empty(len(X), dtype=object)
    Y_arr = np.empty(len(Y), dtype=object)
    for i, (x, y) in enumerate(zip(X, Y)):
        X_arr[i] = x
        Y_arr[i] = y
    np.savez_compressed(path, X=X_arr, Y=Y_arr)
    print(f"  Saved {len(X)} samples → {path}")


def extract_split(dataframe: pd.DataFrame, word2idx: dict, split_name: str):
    """Extract features for all videos in *dataframe* and return (X, Y) lists."""
    X, Y = [], []
    skipped = 0

    for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc=split_name):
        seq = process_video(row["video_path"])
        if seq is None:
            skipped += 1
            continue
        X.append(seq)
        Y.append(tokenize(row["clean"], word2idx))

    if skipped:
        print(f"  Warning: {skipped} video(s) skipped.")
    return X, Y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(FEATURE_DIR, exist_ok=True)

    # ------------------------------------------------------------------ load
    csv_path = os.path.join(DATA_ROOT, "sentence_list.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"CSV not found at '{csv_path}'.\n"
            f"Set the BISINDO_DATA_ROOT environment variable to your dataset directory."
        )

    df = pd.read_csv(csv_path)
    # Reconstruct absolute video paths
    df["video_path"] = df["video_path"].apply(
        lambda x: os.path.join(DATA_ROOT, x + ".mp4") if not x.endswith(".mp4") else x
    )
    df["clean"] = df["sentence"].apply(clean_text)

    print(f"Total samples: {len(df)}")
    print(f"Unique sentences: {df['sentence'].nunique()}")

    # ----------------------------------------------------------------- vocab
    if not os.path.isfile(VOCAB_PATH):
        raise FileNotFoundError(
            f"Vocabulary not found at '{VOCAB_PATH}'.\n"
            "Run  python scripts/build_vocab.py  first."
        )
    word2idx, _ = load_vocab(VOCAB_PATH)
    print(f"Vocabulary size: {len(word2idx)}")

    # ----------------------------------------------------------------- split
    test_size  = VAL_RATIO + (1 - TRAIN_RATIO - VAL_RATIO)
    val_frac   = VAL_RATIO / test_size

    train_df, temp_df = train_test_split(
        df, test_size=round(1 - TRAIN_RATIO, 6),
        random_state=RANDOM_SEED, stratify=df["sentence"],
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=round(1 - val_frac, 6),
        random_state=RANDOM_SEED, stratify=temp_df["sentence"],
    )

    print(f"\nSplit — Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    # --------------------------------------------------------------- extract
    print("\n=== Extracting training features ===")
    X_train, Y_train = extract_split(train_df, word2idx, "train")
    save_split(X_train, Y_train, "train")

    print("\n=== Extracting validation features ===")
    X_val, Y_val = extract_split(val_df, word2idx, "val")
    save_split(X_val, Y_val, "val")

    print("\n=== Extracting test features ===")
    X_test, Y_test = extract_split(test_df, word2idx, "test")
    save_split(X_test, Y_test, "test")

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
