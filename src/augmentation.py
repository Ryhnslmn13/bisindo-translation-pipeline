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
    sample receives all three transforms.

    Args:
        seq: Keypoint sequence, shape ``(T, D)``.

    Returns:
        Augmented sequence.
    """
    if np.random.rand() < 0.5:
        seq = spatial_jitter(seq)
    if np.random.rand() < 0.5:
        seq = temporal_stretch(seq)
    if np.random.rand() < 0.5:
        seq = frame_drop(seq)
    return seq
