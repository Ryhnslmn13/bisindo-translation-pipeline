"""
scripts/build_vocab.py
----------------------
Build and persist the vocabulary from the sentence annotation CSV.

This script is intended to be run **once** before feature extraction and
training.  It reads ``sentence_list.csv``, cleans all sentences, constructs
the word-to-index mapping, and saves it as ``features/vocab.pkl``.

Usage
~~~~~
::

    python scripts/build_vocab.py

Output
~~~~~~
``features/vocab.pkl`` — pickled dict with keys ``word2idx`` and ``idx2word``.
"""

import os
import sys

# Allow running the script from the project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.config import DATA_ROOT, VOCAB_PATH
from src.preprocessing.text import build_vocab, clean_text, save_vocab


def main() -> None:
    # ------------------------------------------------------------------ load
    csv_path = os.path.join(DATA_ROOT, "sentence_list.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"CSV not found at '{csv_path}'.\n"
            f"Set the BISINDO_DATA_ROOT environment variable to your dataset directory."
        )

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from '{csv_path}'")
    print(f"Unique sentences: {df['sentence'].nunique()}")

    # ----------------------------------------------------------------- clean
    df["clean"] = df["sentence"].apply(clean_text)

    # --------------------------------------------------------------- build
    word2idx, idx2word = build_vocab(df["clean"].tolist())

    # ----------------------------------------------------------------- save
    save_vocab(word2idx, idx2word, VOCAB_PATH)

    # ---------------------------------------------------------------- summary
    print(f"\nVocabulary sample (first 10 tokens):")
    for word, idx in list(word2idx.items())[:10]:
        print(f"  [{idx:>3}] {word}")


if __name__ == "__main__":
    main()
