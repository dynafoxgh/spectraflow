"""Color space conversion utilities."""

import numpy as np
import cv2

from .config import QUANT_BITS

# ─────────────────────────── OKLab Color Matrices ────────────────────────────
# Source: Björn Ottosson — https://bottosson.github.io/posts/oklab/

_M1 = np.array([                        # Linear sRGB → LMS
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)

_M2 = np.array([                        # LMS^(1/3) → OKLab
    [ 0.2104542553,  0.7936177850, -0.0040720468],
    [ 1.9779984951, -2.4285922050,  0.4505937099],
    [ 0.0259040371,  0.7827717662, -0.8086757660],
], dtype=np.float32)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """
    Vectorized sRGB uint8 → OKLab float32.

    Parameters
    ----------
    rgb : (N, 3) uint8

    Returns
    -------
    (N, 3) float32  — columns are (L, a, b)
    """
    f = rgb.astype(np.float32) * (1.0 / 255.0)

    # sRGB → linear (IEC 61966-2-1 piecewise gamma)
    lin = np.where(
        f <= 0.04045,
        f * (1.0 / 12.92),
        ((f + 0.055) * (1.0 / 1.055)) ** 2.4,
    ).astype(np.float32)

    # Linear RGB → LMS
    lms = lin @ _M1.T                   # (N, 3)
    np.clip(lms, 0.0, None, out=lms)   # guard against floating-point negatives

    # Cube-root nonlinearity (in-place, no temp)
    np.cbrt(lms, out=lms)

    # LMS' → OKLab
    return (lms @ _M2.T).astype(np.float32)


def rgb_to_positions(rgb: np.ndarray, color_space: str) -> np.ndarray:
    """Map representative RGB points into the selected 3D color space."""
    if color_space == "RGB":
        return (rgb.astype(np.float32) * (1.0 / 255.0)).astype(np.float32)

    if color_space == "HSV":
        hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
        out = np.empty_like(hsv, dtype=np.float32)
        out[:, 0] = hsv[:, 0] * (1.0 / 179.0)
        out[:, 1] = hsv[:, 1] * (1.0 / 255.0)
        out[:, 2] = hsv[:, 2] * (1.0 / 255.0)
        return out

    if color_space == "CIELab":
        lab = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        out = np.empty_like(lab, dtype=np.float32)
        out[:, 0] = lab[:, 0] * (1.0 / 255.0)
        out[:, 1] = (lab[:, 1] - 128.0) * (1.0 / 127.0)
        out[:, 2] = (lab[:, 2] - 128.0) * (1.0 / 127.0)
        return out

    return rgb_to_oklab(rgb)
