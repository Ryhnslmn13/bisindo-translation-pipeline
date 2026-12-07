"""
predict.py
----------
Inference entry point for the BISINDO Sign Language Translation pipeline.

Usage
~~~~~
::

    python src/predict.py --video path/to/video.mp4

Loads the best model checkpoint and vocabulary, processes the input video
through the full feature extraction pipeline, and outputs the predicted
sentence together with per-token confidence scores.
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

# Allow running directly via `python src/predict.py` from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.config import (
    DEVICE,
    VOCAB_PATH,
    MODEL_PATH,
    INPUT_DIM,
    HIDDEN_DIM,
    MAX_DECODE_LEN,
    TARGET_LEN,
    PAD_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
)
from src.models.seq2seq import build_model
from src.preprocessing.text import load_vocab
from src.preprocessing.video import process_video


# ---------------------------------------------------------------------------
# Inference with confidence scores
# ---------------------------------------------------------------------------

def predict_video_with_confidence(
    video_path: str,
    model,
    word2idx: Dict[str, int],
    idx2word: Dict[int, str],
    device: torch.device,
    max_len: int = MAX_DECODE_LEN,
    target_len: int = TARGET_LEN,
) -> Tuple[str, float, List[float]]:
    """Translate a sign language video into text with per-token confidence.

    The video is processed through the complete feature extraction pipeline
    (MediaPipe → resample → velocity → normalise) before inference.

    Args:
        video_path: Path to the input video file.
        model:      Trained :class:`~src.models.seq2seq.Seq2Seq` model.
        word2idx:   Vocabulary mapping (word → index).
        idx2word:   Vocabulary mapping (index → word).
        device:     Torch device.
        max_len:    Maximum number of tokens to generate.
        target_len: Number of frames to resample each video to.

    Returns:
        ``(sentence, sentence_confidence, token_confidences)`` where

        * ``sentence`` is the full predicted sentence string.
        * ``sentence_confidence`` is the mean confidence across generated
          tokens.
        * ``token_confidences`` is a list of per-token confidence values.

    Raises:
        ValueError: If the video cannot be opened or contains no frames.
    """
    sequence = process_video(video_path, target_len=target_len)
    if sequence is None:
        raise ValueError(f"Could not process video: '{video_path}'")

    model.eval()
    src = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src)
        input_token = torch.tensor([word2idx[SOS_TOKEN]], device=device)

        words: List[str] = []
        confidences: List[float] = []

        for _ in range(max_len):
            logits, hidden = model.decoder(input_token, hidden, encoder_outputs)
            probs = F.softmax(logits, dim=-1)              # (1, vocab_size)
            top_prob, top_token = probs.max(dim=-1)

            tok_id   = top_token.item()
            tok_word = idx2word.get(tok_id, "")

            if tok_word == EOS_TOKEN:
                break

            if tok_word not in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN):
                words.append(tok_word)
                confidences.append(float(top_prob.item()))

            input_token = top_token

    sentence = " ".join(words)
    sentence_confidence = (
        sum(confidences) / len(confidences) if confidences else 0.0
    )
    return sentence, sentence_confidence, confidences


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the Indonesian translation of a BISINDO sign language video."
    )
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to the input video file (e.g. data/videos/raw/S01-01.mp4).",
    )
    parser.add_argument(
        "--model", "-m",
        default=MODEL_PATH,
        help=f"Path to model checkpoint (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--vocab",
        default=VOCAB_PATH,
        help=f"Path to vocabulary pickle (default: {VOCAB_PATH}).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=MAX_DECODE_LEN,
        help=f"Maximum number of output tokens (default: {MAX_DECODE_LEN}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if not os.path.isfile(args.video):
        raise FileNotFoundError(f"Video not found: '{args.video}'")

    word2idx, idx2word = load_vocab(args.vocab)
    vocab_size = len(word2idx)

    model = build_model(vocab_size, INPUT_DIM, HIDDEN_DIM).to(DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE, weights_only=True))
    print(f"Model loaded from {args.model}")

    print(f"\nProcessing video: {args.video}")
    sentence, sentence_confidence, token_confs = predict_video_with_confidence(
        video_path=args.video,
        model=model,
        word2idx=word2idx,
        idx2word=idx2word,
        device=DEVICE,
        max_len=args.max_len,
    )

    print(f"\nPrediction: {sentence}")
    print(f"\nConfidence: {sentence_confidence * 100:.2f}%")
    print("\nPer-token confidence:")
    for word, conf in zip(sentence.split(), token_confs):
        print(f"  {word:<25} {conf:.4f}")


if __name__ == "__main__":
    main()
