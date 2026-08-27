# BISINDO Sign Language Translation Pipeline

> **Translating Indonesian Sign Language (BISINDO) gestures into natural text
> using spatial-temporal pose representations and an attention-based Seq2Seq
> model.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-00C853)](https://mediapipe.dev/)

---

## Overview

This project implements a complete **Vision-and-Language pipeline** for Sign
Language Translation (SLT) of *Bahasa Isyarat Indonesia* (BISINDO).  Given a
video of a signer, the system extracts body and hand keypoints using MediaPipe,
encodes the temporal sequence with a CNN-GRU encoder, and decodes the output
into an Indonesian sentence using a GRU decoder with Bahdanau attention.

```
Video → MediaPipe landmarks → Feature Engineering → CNN-GRU Encoder
                                                          ↓
                                             GRU Decoder + Bahdanau Attention
                                                          ↓
                                               Indonesian sentence
```

### Key features

| Feature | Details |
|---|---|
| Landmark extraction | MediaPipe Pose (33 pts) + Hands (21 pts × 2) |
| Feature dimension | 450 (position + velocity, after resampling to 100 frames) |
| Encoder | 1D-CNN → GRU |
| Decoder | Embedding → GRU + Bahdanau Attention |
| Training | Adam, CrossEntropyLoss, EarlyStopping |
| Evaluation | BLEU-1/2/4, WER, Exact Match |
| Augmentation | Spatial jitter, temporal stretch, frame drop |

---

## Dataset

- **Language:** BISINDO (Bahasa Isyarat Indonesia)
- **Size:** 900 videos · 30 unique sentences · ~30 recordings per sentence
- **Sentence length:** 2–6 words
- **Split:** 70 % train / 15 % val / 15 % test (stratified by sentence)

> The dataset is **not** included in this repository.
> See [`data/README.md`](data/README.md) for the expected directory structure.

---

## Project Structure

```
bisindo-slt/
├── src/
│   ├── config.py               # All hyperparameters & paths
│   ├── preprocessing/
│   │   ├── text.py             # Text cleaning, vocab, tokenisation
│   │   └── video.py            # MediaPipe extraction, resampling, normalisation
│   ├── augmentation.py         # Spatial jitter, temporal stretch, frame drop
│   ├── dataset.py              # SignDataset + DataLoader factories
│   ├── models/
│   │   ├── encoder.py          # CNN-GRU Encoder
│   │   ├── attention.py        # Bahdanau Attention
│   │   ├── decoder.py          # GRU Decoder
│   │   └── seq2seq.py          # Seq2Seq + build_model()
│   ├── train.py                # Training loop (CLI entry point)
│   ├── evaluate.py             # Metrics + evaluation (CLI entry point)
│   └── predict.py              # Inference on new videos (CLI entry point)
├── scripts/
│   ├── build_vocab.py          # Build vocab.pkl from CSV (run once)
│   └── extract_features.py     # Extract .npz features from videos (run once)
├── notebooks/
│   └── SLTpipeline.ipynb       # EDA notebook
├── data/
│   └── README.md               # Dataset setup instructions
├── results/
│   └── README.md               # Metric results
├── requirements.txt
└── .gitignore
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/bisindo-slt.git
cd bisindo-slt
pip install -r requirements.txt
```

### 2. Download MediaPipe model assets

```bash
wget -q https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
wget -q https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### 3. Set up the dataset

Place your videos and annotation CSV as described in [`data/README.md`](data/README.md).

### 4. Build the vocabulary

```bash
python scripts/build_vocab.py
```

### 5. Extract features (MediaPipe → .npz)

```bash
python scripts/extract_features.py
```

This step takes a while — it runs MediaPipe on every video.

### 6. Train

```bash
python src/train.py
```

The best model checkpoint is saved to `features/best_model.pth`.

### 7. Evaluate

```bash
python src/evaluate.py
```

### 8. Predict on a new video

```bash
python src/predict.py --video path/to/your/video.mp4
```

Example output:

```
Prediction: aku bangun jam sepuluh

Per-token confidence:
  aku                       0.9821
  bangun                    0.9134
  jam                       0.8702
  sepuluh                   0.9011
```

---

## Configuration

All hyperparameters live in [`src/config.py`](src/config.py).  The most
important ones:

| Parameter | Default | Description |
|---|---|---|
| `TARGET_LEN` | 100 | Frames per video after resampling |
| `HIDDEN_DIM` | 256 | GRU hidden state size |
| `BATCH_SIZE` | 32 | Training batch size |
| `LEARNING_RATE` | 1e-4 | Adam learning rate |
| `NUM_EPOCHS` | 100 | Maximum training epochs |
| `EARLY_STOPPING_PATIENCE` | 10 | Epochs without improvement before stopping |

You can also override paths via environment variables:

```bash
export BISINDO_DATA_ROOT=/path/to/dataset
export BISINDO_FEATURE_DIR=/path/to/features
```

---

## Results

See [`results/README.md`](results/README.md) for the latest evaluation metrics.

---

## Architecture Details

### Feature Engineering

Each video frame yields a **225-dimensional** raw keypoint vector:
- **Pose**: 33 landmarks × (x, y, z) = 99 values
- **Hands**: 2 hands × 21 landmarks × (x, y, z) = 126 values

After **temporal resampling** to 100 frames and **velocity concatenation**:
- Feature dimension: 225 × 2 = **450**
- Z-score normalisation is applied per feature across the time axis.

### Model

```
Encoder
  Input:  (batch, 100, 450)
  Conv1D(450 → 256, kernel=3) + ReLU
  GRU(256, hidden=256)
  Output: encoder_outputs (batch, 100, 256),
          hidden           (1, batch, 256)

Decoder (one step)
  token (batch,) → Embedding(256)
  BahdanauAttention(hidden, encoder_outputs) → context (batch, 1, 256)
  GRU([embedded; context], hidden=256) → output (batch, 1, 256)
  Linear(256 → vocab_size) → logits (batch, vocab_size)
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Acknowledgements

- [MediaPipe](https://mediapipe.dev/) for pose and hand landmark detection.
- [NLTK](https://www.nltk.org/) for BLEU score computation.
- [jiwer](https://github.com/jitsi/jiwer) for Word Error Rate.
