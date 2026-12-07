"""
config.py
---------
Central configuration for the BISINDO Sign Language Translation pipeline.

All hyperparameters and file paths live here so that every other module
can import from a single source of truth.  Adjust these values before
running training or feature extraction.
"""

import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Root of the raw dataset (must contain sentence_list.csv and videos/raw/)
DATA_ROOT = os.getenv("BISINDO_DATA_ROOT", "data/")

# Directory where pre-extracted .npz feature files are stored
FEATURE_DIR = os.getenv("BISINDO_FEATURE_DIR", "features/")

# Vocabulary pickle produced by scripts/build_vocab.py
VOCAB_PATH = os.path.join(FEATURE_DIR, "vocab.pkl")

# Where the best model checkpoint is saved during training
MODEL_PATH = os.path.join(FEATURE_DIR, "best_model.pth")

# MediaPipe model assets (downloaded during setup)
POSE_MODEL_PATH = os.getenv("POSE_MODEL_PATH", "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.getenv("HAND_MODEL_PATH", "hand_landmarker.task")

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
# Number of frames each video is resampled to
TARGET_LEN = 100

# Raw keypoint dimension per frame:
#   Pose: 33 landmarks × 3 coords = 99
#   Hands: 21 landmarks × 3 coords × 2 hands = 126
# After velocity concatenation the dimension doubles → 450
POSE_DIM = 33 * 3       # 99
HAND_DIM = 21 * 3 * 2  # 126
RAW_DIM = POSE_DIM + HAND_DIM  # 225
INPUT_DIM = RAW_DIM * 2        # 450  (position + velocity)

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
HIDDEN_DIM = 256
DROPOUT = 0.3
MAX_DECODE_LEN = 30

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

# Dataset split ratios (train / val / test)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------
SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>"]
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
