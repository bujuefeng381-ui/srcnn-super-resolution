import os

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def save_rgb(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8)).save(path)


def rgb_to_y(rgb):
    """Matlab rgb2ycbcr luma (ITU-R BT.601, studio swing [16, 235]).

    Matches the evaluation convention used in SR papers: PSNR is computed
    on Y values in [16, 235] against a maximum of 255.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def rgb_to_ycbcr(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    cb = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0
    cr = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    y = (y - 16.0) * 255.0 / 219.0
    cb = (cb - 128.0) * 255.0 / 224.0
    cr = (cr - 128.0) * 255.0 / 224.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=-1)


def norm_y(y):
    return (y - 16.0) / 219.0


def denorm_y(z):
    return z * 219.0 + 16.0


def calc_psnr(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    return 10.0 * np.log10(255.0 ** 2 / mse)


def calc_ssim(y_true, y_pred):
    return ssim_fn(
        y_true, y_pred, data_range=255.0,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    )
