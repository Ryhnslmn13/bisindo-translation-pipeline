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
    RAW_DIM,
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
    # Slot 0 = Left hand, Slot 1 = Right hand (fallback to detection index)
    hand_kp = np.zeros(HAND_DIM, dtype=np.float32)
    for hand_idx, hand_landmarks in enumerate(hand_result.hand_landmarks[:2]):
        offset = hand_idx * 21 * 3
        if hand_result.handedness and hand_idx < len(hand_result.handedness):
            label = hand_result.handedness[hand_idx][0].category_name
            if label == "Left":
                offset = 0
            elif label == "Right":
                offset = 21 * 3
        pts = [[lm.x, lm.y, lm.z] for lm in hand_landmarks]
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


def interpolate_missing_hands(seq: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Linearly interpolate short hand-tracking dropouts up to *max_gap* frames.

    Longer gaps are left as zeros so undetected hands are not hallucinated.
    """
    seq = seq.copy()
    hand_dim_single = 21 * 3
    for start in (POSE_DIM, POSE_DIM + hand_dim_single):
        end = start + hand_dim_single
        hand = seq[:, start:end]
        valid_idx = np.where(np.any(hand != 0, axis=1))[0]
        if len(valid_idx) < 2:
            continue
        for i in range(len(valid_idx) - 1):
            t0, t1 = valid_idx[i], valid_idx[i + 1]
            gap = t1 - t0 - 1
            if 0 < gap <= max_gap:
                for step in range(1, gap + 1):
                    alpha = step / (gap + 1)
                    hand[t0 + step] = (1.0 - alpha) * hand[t0] + alpha * hand[t1]
    return seq


def body_normalize(seq: np.ndarray) -> np.ndarray:
    """Normalize pose and hand coordinates relative to mid-shoulder and shoulder width.

    Detected landmarks are translated so mid-shoulder is at (0, 0, 0) and
    scaled by 2D shoulder width.  Undetected (all-zero) hands remain zero.
    """
    seq = seq.copy()
    T = len(seq)
    hand_dim_single = 21 * 3

    pose = seq[:, :POSE_DIM].reshape(T, 33, 3)
    lh = seq[:, POSE_DIM : POSE_DIM + hand_dim_single].reshape(T, 21, 3)
    rh = seq[:, POSE_DIM + hand_dim_single :].reshape(T, 21, 3)

    # First pass: find a valid fallback (center, scale) from the sequence
    last_center = np.zeros(3, dtype=np.float32)
    last_scale = np.float32(1.0)
    for t in range(T):
        if np.any(pose[t] != 0):
            last_center = (pose[t, 11] + pose[t, 12]) / 2.0
            s = np.linalg.norm(pose[t, 11, :2] - pose[t, 12, :2])
            if s > 1e-4:
                last_scale = np.float32(s)
            break

    for t in range(T):
        if np.any(pose[t] != 0):
            center = (pose[t, 11] + pose[t, 12]) / 2.0
            s = np.linalg.norm(pose[t, 11, :2] - pose[t, 12, :2])
            scale = np.float32(s) if s > 1e-4 else last_scale
            last_center, last_scale = center, scale
            pose[t] = (pose[t] - center) / scale
        else:
            center, scale = last_center, last_scale

        if np.any(lh[t] != 0):
            lh[t] = (lh[t] - center) / scale
        if np.any(rh[t] != 0):
            rh[t] = (rh[t] - center) / scale

    return np.concatenate(
        [pose.reshape(T, POSE_DIM), lh.reshape(T, hand_dim_single), rh.reshape(T, hand_dim_single)],
        axis=1,
    )


def compute_velocity(seq: np.ndarray) -> np.ndarray:
    """Append per-frame velocity (finite differences) to *seq*.

    The velocity at frame 0 and across missing-landmark transitions is zeroed
    to avoid artificial spikes from tracking dropouts.

    Args:
        seq: Array of shape ``(T, RAW_DIM)``.

    Returns:
        Array of shape ``(T, 2*RAW_DIM)`` — ``[position | velocity]``.
    """
    vel = np.diff(seq, axis=0)
    vel = np.vstack([np.zeros((1, seq.shape[1]), dtype=seq.dtype), vel])

    hand_dim_single = 21 * 3
    slices = [
        (0, POSE_DIM),
        (POSE_DIM, POSE_DIM + hand_dim_single),
        (POSE_DIM + hand_dim_single, RAW_DIM),
    ]
    for start, end in slices:
        if end <= seq.shape[1]:
            valid = np.any(seq[:, start:end] != 0, axis=1)
            pair_valid = np.zeros(len(seq), dtype=bool)
            pair_valid[1:] = valid[1:] & valid[:-1]
            vel[~pair_valid, start:end] = 0.0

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
    std = seq.std(axis=0) + 1e-6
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
    seq = interpolate_missing_hands(seq)           # (target_len, RAW_DIM)
    seq = body_normalize(seq)                      # (target_len, RAW_DIM)
    seq = compute_velocity(seq)                    # (target_len, INPUT_DIM)
    return seq
