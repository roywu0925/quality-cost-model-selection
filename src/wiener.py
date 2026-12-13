"""Wiener deconvolution baseline (cheap method)."""

import numpy as np

from src.common import kernel_otf


def wiener_deblur(y, kernel, K):
    """Restore y (H x W x 3 float) blurred by `kernel` with circular convolution.

    Per channel in the Fourier domain:  X_hat = conj(H) / (|H|^2 + K) * Y.
    H comes from the same helper used to make the observations, so blur and
    deblur are exactly consistent (centered, circular, no shift).
    Returns float64, not clipped.
    """
    otf = kernel_otf(kernel, y.shape[:2])
    gain = np.conj(otf) / (np.abs(otf) ** 2 + K)
    Y = np.fft.rfft2(np.asarray(y, dtype=np.float64), axes=(0, 1))
    return np.fft.irfft2(Y * gain[:, :, None], s=y.shape[:2], axes=(0, 1))
