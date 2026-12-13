"""Shared forward-model helpers: one definition of the blur operator H.

Used by scripts/make_observations.py (to blur) and src/wiener.py (to deblur),
so both use exactly the same centered, circular, no-shift frequency response.
"""

import numpy as np


def kernel_otf(kernel, shape):
    """Frequency response (rfft2) of `kernel` for circular convolution on an
    image of size `shape` (H, W).

    The kernel is zero-padded to the image size and its center pixel
    (index size // 2 on each axis, so kernels must be odd-sized) is rolled to
    (0, 0). Convolving with this response therefore does not shift the image.
    """
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError(f"kernel must be odd-sized, got {kernel.shape}")
    pad = np.zeros(shape)
    pad[:kh, :kw] = kernel
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def circular_blur(img, otf):
    """img: (H, W, C) float. Per-channel circular convolution via FFT."""
    spec = np.fft.rfft2(img, axes=(0, 1))
    return np.fft.irfft2(spec * otf[:, :, None], s=img.shape[:2], axes=(0, 1))
