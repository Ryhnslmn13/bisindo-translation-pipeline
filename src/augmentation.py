"""
augmentation.py
---------------
On-the-fly data augmentation strategies for sign language keypoint sequences.

All functions accept a float32 numpy array of shape (T, D) and return an
augmented array of the same dtype.  They are designed to be composed freely
and are called inside SignDataset.__getitem__ during training.
"""

import numpy as np


def spatial_jitter(seq: np.ndarray, sigma: float = 0.01) -> np.ndarray:
    """Add Gaussian noise to every coordinate in *seq*.

    Simulates small, natural variations in the signer's position or
    imperfect landmark detection.

    Args:
        seq:   Keypoint sequence, shape ``(T, D)``.
        sigma: Standard deviation of the Gaussian noise.

    Returns:
        Jittered sequence, same shape as *seq*.
    """
    noise = np.random.normal(0, sigma, seq.shape).astype(seq.dtype)
    return seq + noise


def temporal_stretch(seq: np.ndarray, factor: float | None = None) -> np.ndarray:
    """Randomly stretch or compress the temporal dimension of *seq*.

    A factor > 1.0 slows the sequence down (more frames sampled), while
    a factor < 1.0 speeds it up.  The output is subsequently resampled back
    to the original length using uniform index selection.

    Args:
        seq:    Keypoint sequence, shape ``(T, D)``.
        factor: Stretch factor.  If ``None`` a random value from
                ``Uniform(0.8, 1.2)`` is used.

    Returns:
        Stretched / compressed sequence with the same number of frames as *seq*.
    """
    if factor is None:
        factor = np.random.uniform(0.8, 1.2)
    T = len(seq)
    new_len = max(1, int(T * factor))
    idx = np.linspace(0, T - 1, new_len).astype(int)
    stretched = seq[idx]
    # Resample back to original length
    idx_back = np.linspace(0, new_len - 1, T).astype(int)
    return stretched[idx_back]


def frame_drop(seq: np.ndarray, drop_rate: float = 0.1) -> np.ndarray:
    """Randomly zero-out a fraction of frames in *seq*.

    Simulates temporary occlusion or tracking loss.

    Args:
        seq:       Keypoint sequence, shape ``(T, D)``.
        drop_rate: Probability of dropping each frame (setting it to zero).

    Returns:
        Sequence with some frames zeroed, same shape as *seq*.
    """
    mask = np.random.rand(len(seq)) > drop_rate          # True = keep
    result = seq.copy()
    result[~mask] = 0.0
    return result


def augment(seq: np.ndarray) -> np.ndarray:
    """Apply a random combination of augmentations to *seq*.

    This is the convenience function used by :class:`~src.dataset.SignDataset`.
    Each augmentation is applied with 50 % probability so that not every
    sample receives all three transforms.

    Args:
        seq: Keypoint sequence, shape ``(T, D)``.

    Returns:
        Augmented sequence, same shape as *seq*.
    """
    if np.random.rand() < 0.5:
        seq = spatial_jitter(seq)
    if np.random.rand() < 0.5:
        seq = temporal_stretch(seq)
    if np.random.rand() < 0.5:
        seq = frame_drop(seq)
    return seq
