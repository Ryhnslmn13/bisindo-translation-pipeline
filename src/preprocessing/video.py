"""
preprocessing/video.py
----------------------
Video feature extraction utilities using MediaPipe.

Pipeline for a single video:
    1. Read frames with OpenCV.
    2. Run MediaPipe Pose + Hand landmarkers on each frame.
    3. Concatenate keypoints into a (T, RAW_DIM) numpy array.
    4. Temporally resample to a fixed length.
    5. Compute per-frame velocity and concatenate → (T, INPUT_DIM).
    6. Z-score normalise across the time axis.

The two MediaPipe detectors are initialised once as module-level singletons
to avoid re-loading the model files on every call.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.config import (
    POSE_MODEL_PATH,
    HAND_MODEL_PATH,
    POSE_DIM,
    HAND_DIM,
    TARGET_LEN,
)

# ---------------------------------------------------------------------------
# Initialise MediaPipe detectors (module-level singletons)
# ---------------------------------------------------------------------------

def _build_hand_detector() -> vision.HandLandmarker:
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    return vision.HandLandmarker.create_from_options(options)


def _build_pose_detector() -> vision.PoseLandmarker:
    base_options = python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    options = vision.PoseLandmarkerOptions(base_options=base_options)
    return vision.PoseLandmarker.create_from_options(options)


_hand_detector: vision.HandLandmarker | None = None
_pose_detector: vision.PoseLandmarker | None = None


def _get_detectors():
    """Lazily initialise and return the (pose, hand) detector pair."""
    global _hand_detector, _pose_detector
    if _hand_detector is None:
        _hand_detector = _build_hand_detector()
    if _pose_detector is None:
        _pose_detector = _build_pose_detector()
    return _pose_detector, _hand_detector


# ---------------------------------------------------------------------------
# Frame-level keypoint extraction
# ---------------------------------------------------------------------------

def extract_keypoints(frame: np.ndarray) -> np.ndarray:
    """Extract pose + hand keypoints from a single BGR *frame*.

    Args:
        frame: OpenCV BGR image (H × W × 3, uint8).

    Returns:
        1-D float array of shape ``(RAW_DIM,)`` = ``(POSE_DIM + HAND_DIM,)``.
        Missing landmarks are filled with zeros.
    """
    pose_detector, hand_detector = _get_detectors()

    # Convert BGR → RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_result = pose_detector.detect(image)
    hand_result = hand_detector.detect(image)

    # --- Pose keypoints (33 landmarks × 3 coords) ---
    pose_kp = np.zeros(POSE_DIM, dtype=np.float32)
    if pose_result.pose_landmarks:
        pts = [[lm.x, lm.y, lm.z] for lm in pose_result.pose_landmarks[0]]
        pose_kp = np.array(pts, dtype=np.float32).flatten()

    # --- Hand keypoints (21 landmarks × 3 coords × 2 hands) ---
    hand_kp = np.zeros(HAND_DIM, dtype=np.float32)
    for hand_idx, hand_landmarks in enumerate(hand_result.hand_landmarks[:2]):
        pts = [[lm.x, lm.y, lm.z] for lm in hand_landmarks]
        offset = hand_idx * 21 * 3
        hand_kp[offset : offset + 21 * 3] = np.array(pts, dtype=np.float32).flatten()

    return np.concatenate([pose_kp, hand_kp])  # shape: (RAW_DIM,)


# ---------------------------------------------------------------------------
# Sequence-level feature engineering
# ---------------------------------------------------------------------------

def temporal_resample(seq: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    """Resample *seq* to exactly *target_len* frames using linear indexing.

    Args:
        seq: Array of shape ``(T, D)``.
        target_len: Desired number of frames.

    Returns:
        Array of shape ``(target_len, D)``.
    """
    idx = np.linspace(0, len(seq) - 1, target_len).astype(int)
    return seq[idx]


def compute_velocity(seq: np.ndarray) -> np.ndarray:
    """Append per-frame velocity (finite differences) to *seq*.

    The velocity at frame 0 is defined as zero to preserve the shape.

    Args:
        seq: Array of shape ``(T, D)``.

    Returns:
        Array of shape ``(T, 2*D)`` — ``[position | velocity]``.
    """
    vel = np.diff(seq, axis=0)
    vel = np.vstack([np.zeros((1, seq.shape[1]), dtype=seq.dtype), vel])
    return np.concatenate([seq, vel], axis=1)


def normalize(seq: np.ndarray) -> np.ndarray:
    """Z-score normalise *seq* across the time axis (per feature).

    Features with zero standard deviation are left as zero to avoid
    division-by-zero.

    Args:
        seq: Array of shape ``(T, D)``.

    Returns:
        Normalised array of the same shape.
    """
    mean = seq.mean(axis=0)
    std = seq.std(axis=0)
    std[std == 0] = 1.0  # guard against constant features
    return (seq - mean) / std


# ---------------------------------------------------------------------------
# Full video processing pipeline
# ---------------------------------------------------------------------------

def process_video(path: str, target_len: int = TARGET_LEN) -> np.ndarray:
    """Extract, resample, add velocity, and normalise keypoints for *path*.

    Args:
        path: Path to the video file.
        target_len: Number of frames to resample to.

    Returns:
        Float32 array of shape ``(target_len, INPUT_DIM)`` ready for the model,
        or ``None`` if the video cannot be opened / has no frames.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Warning: cannot open video '{path}'")
        return None

    frames_kp = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_kp.append(extract_keypoints(frame))
    cap.release()

    if len(frames_kp) == 0:
        print(f"Warning: no frames extracted from '{path}'")
        return None

    seq = np.array(frames_kp, dtype=np.float32)   # (T, RAW_DIM)
    seq = temporal_resample(seq, target_len)       # (target_len, RAW_DIM)
    seq = compute_velocity(seq)                    # (target_len, INPUT_DIM)
    seq = normalize(seq)                           # (target_len, INPUT_DIM)
    return seq
