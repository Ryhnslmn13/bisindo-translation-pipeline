"""
preprocessing/text.py
---------------------
Text cleaning, vocabulary construction, and tokenisation utilities.

All functions are pure (no global state) so they are easy to test and reuse.
"""

import re
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from src.config import SPECIAL_TOKENS, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase and strip punctuation from *text*.

    Args:
        text: Raw sentence string (e.g. "Aku bangun jam sepuluh.").

    Returns:
        Cleaned string (e.g. "aku bangun jam sepuluh").
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

def build_vocab(sentences: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build word-to-index and index-to-word mappings from a list of *sentences*.

    Special tokens ``<PAD>``, ``<SOS>``, ``<EOS>`` are prepended at indices
    0, 1, 2 respectively.  The remaining tokens are sorted alphabetically for
    deterministic behaviour.

    Args:
        sentences: Iterable of already-cleaned sentences.

    Returns:
        A ``(word2idx, idx2word)`` tuple.
    """
    words: set = set()
    for sentence in sentences:
        for word in sentence.split():
            words.add(word)

    vocab = SPECIAL_TOKENS + sorted(words)
    word2idx: Dict[str, int] = {w: i for i, w in enumerate(vocab)}
    idx2word: Dict[int, str] = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


def save_vocab(word2idx: Dict[str, int], idx2word: Dict[int, str], path: str) -> None:
    """Persist *word2idx* and *idx2word* as a pickle file at *path*."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"word2idx": word2idx, "idx2word": idx2word}, f)
    print(f"Vocab saved → {path}  ({len(word2idx)} tokens)")


def load_vocab(path: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load a vocabulary pickle saved by :func:`save_vocab`.

    Args:
        path: File path to the ``.pkl`` file.

    Returns:
        A ``(word2idx, idx2word)`` tuple.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["word2idx"], data["idx2word"]


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

def tokenize(sentence: str, word2idx: Dict[str, int]) -> List[int]:
    """Convert a cleaned *sentence* to a list of token indices.

    Wraps the sentence with ``<SOS>`` and ``<EOS>`` tokens.

    Args:
        sentence: Cleaned sentence string.
        word2idx: Vocabulary mapping produced by :func:`build_vocab`.

    Returns:
        List of integer token ids including SOS and EOS.

    Raises:
        KeyError: If a word in *sentence* is not in the vocabulary.
    """
    tokens = [SOS_TOKEN] + sentence.split() + [EOS_TOKEN]
    return [word2idx[t] for t in tokens]


def decode_tokens(token_ids: List[int], idx2word: Dict[int, str]) -> str:
    """Convert a list of token indices back to a sentence string.

    Strips ``<SOS>``, ``<EOS>``, and ``<PAD>`` tokens automatically.

    Args:
        token_ids: List of integer token ids.
        idx2word: Index-to-word mapping produced by :func:`build_vocab`.

    Returns:
        Human-readable sentence string.
    """
    skip = {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN}
    words = [idx2word.get(i, "") for i in token_ids if idx2word.get(i, "") not in skip]
    return " ".join(words)
