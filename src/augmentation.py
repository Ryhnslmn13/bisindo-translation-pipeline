"""
augmentation.py
---------------
On-the-fly data augmentation strategies for sign language keypoint sequences.

All functions accept a float32 numpy array of shape (T, D) and return an
augmented array of the same dtype.  They are designed to be composed freely
and are called inside SignDataset.__getitem__ during training.
"""

import numpy as np


def spatial_jitter(seq: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    """Add Gaussian noise to detected (non-zero) coordinates in *seq*.

    Simulates small, natural variations in the signer's position or
    imperfect landmark detection while keeping undetected landmarks at zero.
    """
    mask = seq != 0
    noise = np.random.normal(0, sigma, seq.shape).astype(seq.dtype)
    return seq + noise * mask


def spatial_scale(seq: np.ndarray, low: float = 0.85, high: float = 1.15) -> np.ndarray:
    """Uniformly scale coordinates in *seq* to simulate camera distance variation."""
    factor = np.float32(np.random.uniform(low, high))
    return seq * factor


def spatial_shift(seq: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """Apply a random (dx, dy) translation to all detected landmarks in *seq*."""
    T, D = seq.shape
    pts = seq.reshape(T, D // 3, 3).copy()
    valid = np.any(pts != 0, axis=2, keepdims=True)
    shift = np.zeros((1, 1, 3), dtype=seq.dtype)
    shift[0, 0, :2] = np.random.normal(0, sigma, size=2).astype(seq.dtype)
    pts = pts + shift * valid
    return pts.reshape(T, D)


def temporal_stretch(seq: np.ndarray, factor: float | None = None) -> np.ndarray:
    """Randomly stretch or compress the temporal dimension of *seq*.

    A factor > 1.0 slows the sequence down (more frames sampled), while
    a factor < 1.0 speeds it up.  The output length is determined by the
    stretch factor; batches are padded by the dataset collator.

    Args:
        seq:    Keypoint sequence, shape ``(T, D)``.
        factor: Stretch factor.  If ``None`` a random value from
                ``Uniform(0.8, 1.2)`` is used.

    Returns:
        Stretched / compressed sequence.
    """
    if factor is None:
        factor = np.random.uniform(0.8, 1.2)
    T = len(seq)
    new_len = max(1, int(T * factor))
    idx = np.linspace(0, T - 1, new_len).astype(int)
    return seq[idx]


def frame_drop(seq: np.ndarray, drop_rate: float = 0.1) -> np.ndarray:
    """Randomly remove a fraction of frames from *seq*.

    Simulates temporary occlusion or tracking loss.

    Args:
        seq:       Keypoint sequence, shape ``(T, D)``.
        drop_rate: Probability of dropping each frame.

    Returns:
        Sequence with dropped frames removed. If every frame is selected for
        removal, the original sequence is returned.
    """
    keep = np.random.rand(len(seq)) > drop_rate
    if keep.sum() == 0:
        return seq
    return seq[keep]


def augment(seq: np.ndarray) -> np.ndarray:
    """Apply a random combination of augmentations to *seq*.

    This is the convenience function used by :class:`~src.dataset.SignDataset`.
    Each augmentation is applied with 50 % probability so that not every
    sample receives all transforms.

    Args:
        seq: Keypoint position sequence, shape ``(T, RAW_DIM)``.

    Returns:
        Augmented sequence.
    """
    if np.random.rand() < 0.5:
        seq = spatial_scale(seq)
    if np.random.rand() < 0.5:
        seq = spatial_shift(seq)
    if np.random.rand() < 0.5:
        seq = spatial_jitter(seq)
    if np.random.rand() < 0.5:
        seq = temporal_stretch(seq)
    if np.random.rand() < 0.5:
        seq = frame_drop(seq)
    return seq
