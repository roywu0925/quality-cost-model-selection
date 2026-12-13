"""Quality metric shared by all methods."""

import numpy as np


def psnr(x_true, x_est):
    """PSNR in dB. x_est is clipped to [0, 1]; peak = 1.0; MSE over all pixels
    and channels."""
    x_true = np.asarray(x_true, dtype=np.float64)
    x_est = np.clip(np.asarray(x_est, dtype=np.float64), 0.0, 1.0)
    mse = np.mean((x_true - x_est) ** 2)
    return 10.0 * np.log10(1.0 / mse)
