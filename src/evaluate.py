"""
evaluate.py
-----------
Evaluation utilities and the evaluation entry point.

Metrics
~~~~~~~
* **BLEU-1 / BLEU-2 / BLEU-4** — standard MT quality metrics via NLTK.
* **WER**  — Word Error Rate via jiwer.
* **Exact Match** — percentage of perfectly predicted sentences.

Usage
~~~~~
::

    python src/evaluate.py

Loads the best model checkpoint and vocabulary from the paths defined in
``src/config.py`` and evaluates on the test split.
"""

import os
import sys
from typing import Dict, List, Tuple

# Allow running directly via `python src/evaluate.py` from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jiwer
import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from src.config import (
    DEVICE,
    FEATURE_DIR,
    VOCAB_PATH,
    MODEL_PATH,
    INPUT_DIM,
    HIDDEN_DIM,
    MAX_DECODE_LEN,
    BATCH_SIZE,
    PAD_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
)
from src.dataset import build_dataloaders
from src.models.seq2seq import build_model
from src.preprocessing.text import load_vocab, decode_tokens

_smooth = SmoothingFunction()


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def compute_bleu(ref: str, pred: str) -> Tuple[float, float, float]:
    """Compute BLEU-1, BLEU-2, and BLEU-4 for a single prediction.

    Args:
        ref:  Reference sentence string.
        pred: Predicted sentence string.

    Returns:
        ``(bleu1, bleu2, bleu4)`` floats in ``[0, 1]``.
    """
    ref_tokens  = ref.split()
    pred_tokens = pred.split()

    bleu1 = sentence_bleu([ref_tokens], pred_tokens,
                           weights=(1, 0, 0, 0),
                           smoothing_function=_smooth.method1)
    bleu2 = sentence_bleu([ref_tokens], pred_tokens,
                           weights=(0.5, 0.5, 0, 0),
                           smoothing_function=_smooth.method1)
    bleu4 = sentence_bleu([ref_tokens], pred_tokens,
                           weights=(0.25, 0.25, 0.25, 0.25),
                           smoothing_function=_smooth.method1)
    return bleu1, bleu2, bleu4


def compute_wer(ref: str, pred: str) -> float:
    """Compute Word Error Rate for a single prediction.

    Returns 1.0 (100 % error) for empty predictions.

    Args:
        ref:  Reference sentence string.
        pred: Predicted sentence string.

    Returns:
        WER float in ``[0, ∞)``.
    """
    if not pred.strip():
        return 1.0
    return jiwer.wer(ref, pred)


def compute_exact_match(ref: str, pred: str) -> int:
    """Return 1 if *pred* exactly matches *ref*, else 0.

    Args:
        ref:  Reference sentence string.
        pred: Predicted sentence string.

    Returns:
        1 or 0.
    """
    return int(ref.strip() == pred.strip())


# ---------------------------------------------------------------------------
# Greedy decoding
# ---------------------------------------------------------------------------

def greedy_decode(
    seq: torch.Tensor,
    model,
    word2idx: Dict[str, int],
    idx2word: Dict[int, str],
    device: torch.device,
    max_len: int = MAX_DECODE_LEN,
) -> str:
    """Greedily decode a single keypoint sequence into a sentence string.

    Args:
        seq:      Keypoint sequence tensor of shape ``(T, INPUT_DIM)``.
        model:    Trained :class:`~src.models.seq2seq.Seq2Seq` model.
        word2idx: Vocabulary mapping (word → index).
        idx2word: Vocabulary mapping (index → word).
        device:   Torch device.
        max_len:  Maximum number of tokens to generate.

    Returns:
        Decoded sentence string (without SOS / EOS / PAD tokens).
    """
    model.eval()
    with torch.no_grad():
        src = seq.unsqueeze(0).to(device)                     # (1, T, INPUT_DIM)
        encoder_outputs, hidden = model.encoder(src)

        input_token = torch.tensor([word2idx[SOS_TOKEN]], device=device)
        predicted_ids: List[int] = []

        for _ in range(max_len):
            logits, hidden = model.decoder(input_token, hidden, encoder_outputs)
            top_token = logits.argmax(dim=-1)                 # (1,)
            tok_id = top_token.item()

            if idx2word.get(tok_id) == EOS_TOKEN:
                break

            predicted_ids.append(tok_id)
            input_token = top_token

    return decode_tokens(predicted_ids, idx2word)


# ---------------------------------------------------------------------------
# Full evaluation run
# ---------------------------------------------------------------------------

def run_evaluation(
    model,
    test_loader,
    word2idx: Dict[str, int],
    idx2word: Dict[int, str],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate *model* on *test_loader* and print a summary.

    Args:
        model:       Trained :class:`~src.models.seq2seq.Seq2Seq` model.
        test_loader: Test :class:`~torch.utils.data.DataLoader`.
        word2idx:    Vocabulary mapping (word → index).
        idx2word:    Vocabulary mapping (index → word).
        device:      Torch device.

    Returns:
        Dict with keys ``bleu1``, ``bleu2``, ``bleu4``, ``wer``,
        ``exact_match`` (mean values across the test set).
    """
    bleu1_list, bleu2_list, bleu4_list = [], [], []
    wer_list, exact_list = [], []

    for src, src_lengths, trg in test_loader:
        src = src.to(device)
        for i in range(len(src)):
            pred = greedy_decode(src[i, :src_lengths[i]], model, word2idx, idx2word, device)

            ref_ids   = trg[i].numpy()
            ref_words = [idx2word.get(int(t), "") for t in ref_ids]
            ref = " ".join(
                w for w in ref_words
                if w not in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN) and w
            )

            b1, b2, b4 = compute_bleu(ref, pred)
            bleu1_list.append(b1)
            bleu2_list.append(b2)
            bleu4_list.append(b4)
            wer_list.append(compute_wer(ref, pred))
            exact_list.append(compute_exact_match(ref, pred))

    results = {
        "bleu1":       float(np.mean(bleu1_list)),
        "bleu2":       float(np.mean(bleu2_list)),
        "bleu4":       float(np.mean(bleu4_list)),
        "wer":         float(np.mean(wer_list)),
        "exact_match": float(np.mean(exact_list)),
    }

    print("\n=== Evaluation Results ===")
    print(f"  BLEU-1:      {results['bleu1']:.4f}")
    print(f"  BLEU-2:      {results['bleu2']:.4f}")
    print(f"  BLEU-4:      {results['bleu4']:.4f}")
    print(f"  WER:         {results['wer']:.4f}")
    print(f"  Exact Match: {results['exact_match']:.4f}")
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def evaluate() -> None:
    """Load best checkpoint and run evaluation on the test split."""
    word2idx, idx2word = load_vocab(VOCAB_PATH)
    vocab_size = len(word2idx)
    pad_idx    = word2idx[PAD_TOKEN]

    test_data = np.load(os.path.join(FEATURE_DIR, "test.npz"), allow_pickle=True)

    _, _, test_loader = build_dataloaders(
        test_data=test_data, pad_idx=pad_idx, batch_size=BATCH_SIZE
    )

    model = build_model(vocab_size, INPUT_DIM, HIDDEN_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    print(f"Loaded model from {MODEL_PATH}")

    run_evaluation(model, test_loader, word2idx, idx2word, DEVICE)


if __name__ == "__main__":
    evaluate()
