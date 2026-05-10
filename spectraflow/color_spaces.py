"""Color space conversion utilities."""

import numpy as np
import cv2

from .config import QUANT_BITS, HSL_SPACE_SCALE, HSV_SPACE_SCALE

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


def rgb_to_hsl(rgb: np.ndarray) -> np.ndarray:
    """
    Vectorized sRGB uint8 → HSL float32.
    
    Parameters
    ----------
    rgb : (N, 3) uint8
    
    Returns
    -------
    (N, 3) float32  — columns are (H, S, L) normalized to [0, 1]
    """
    r = rgb[:, 0].astype(np.float32) * (1.0 / 255.0)
    g = rgb[:, 1].astype(np.float32) * (1.0 / 255.0)
    b = rgb[:, 2].astype(np.float32) * (1.0 / 255.0)
    
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    l = (maxc + minc) * 0.5
    
    hsl = np.zeros((rgb.shape[0], 3), dtype=np.float32)
    hsl[:, 2] = l
    
    delta = maxc - minc
    mask = delta > 1e-7
    
    # Saturation
    s = np.zeros(rgb.shape[0], dtype=np.float32)
    s[mask] = np.where(
        l[mask] < 0.5,
        delta[mask] / (maxc[mask] + minc[mask]),
        delta[mask] / (2.0 - maxc[mask] - minc[mask])
    )
    hsl[:, 1] = s
    
    # Hue
    h = np.zeros(rgb.shape[0], dtype=np.float32)
    
    # R is max
    mask_r = (maxc == r) & mask
    if np.any(mask_r):
        h[mask_r] = (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0) / 6.0
    
    # G is max
    mask_g = (maxc == g) & mask
    if np.any(mask_g):
        h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g] + 2.0) / 6.0
    
    # B is max
    mask_b = (maxc == b) & mask
    if np.any(mask_b):
        h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b] + 4.0) / 6.0
    
    hsl[:, 0] = h
    return hsl


def hsl_to_bicone_positions(hsl: np.ndarray) -> np.ndarray:
    """Project normalized HSL into a cylindrical bicone coordinate system."""
    h = hsl[:, 0].astype(np.float32)
    s = hsl[:, 1].astype(np.float32)
    l = hsl[:, 2].astype(np.float32)

    theta = (2.0 * np.pi * h).astype(np.float32)
    chroma = (s * (1.0 - np.abs(2.0 * l - 1.0))).astype(np.float32)

    out = np.empty_like(hsl, dtype=np.float32)
    out[:, 0] = chroma * np.cos(theta)
    out[:, 1] = chroma * np.sin(theta)
    out[:, 2] = l
    out *= float(HSL_SPACE_SCALE)
    return out


def hsv_to_cylinder_positions(hsv: np.ndarray) -> np.ndarray:
    """Project normalized HSV into a cylindrical coordinate system."""
    h = hsv[:, 0].astype(np.float32)
    s = hsv[:, 1].astype(np.float32)
    v = hsv[:, 2].astype(np.float32)

    theta = (2.0 * np.pi * h).astype(np.float32)

    out = np.empty_like(hsv, dtype=np.float32)
    out[:, 0] = s * np.cos(theta)
    out[:, 1] = s * np.sin(theta)
    out[:, 2] = v
    out *= float(HSV_SPACE_SCALE)
    return out


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    Vectorized sRGB uint8 → YCbCr float32 (ITU-R BT.601).
    
    Parameters
    ----------
    rgb : (N, 3) uint8
    
    Returns
    -------
    (N, 3) float32  — columns are (Y, Cb, Cr) normalized to [0, 1]
    """
    # Use OpenCV's YCrCb conversion then swap Cb/Cr channels
    ycrcb = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2YCrCb).reshape(-1, 3).astype(np.float32)
    out = np.empty_like(ycrcb, dtype=np.float32)
    out[:, 0] = ycrcb[:, 0] * (1.0 / 255.0)           # Y
    out[:, 1] = (ycrcb[:, 2] - 128.0) * (1.0 / 127.0)  # Cb (was index 2 in YCrCb)
    out[:, 2] = (ycrcb[:, 1] - 128.0) * (1.0 / 127.0)  # Cr (was index 1 in YCrCb)
    return out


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
        return hsv_to_cylinder_positions(out)

    if color_space == "HSL":
        hsl = rgb_to_hsl(rgb)
        return hsl_to_bicone_positions(hsl)

    if color_space == "CIELab":
        lab = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        out = np.empty_like(lab, dtype=np.float32)
        out[:, 0] = lab[:, 0] * (1.0 / 255.0)
        out[:, 1] = (lab[:, 1] - 128.0) * (1.0 / 127.0)
        out[:, 2] = (lab[:, 2] - 128.0) * (1.0 / 127.0)
        return out

    if color_space == "YCbCr":
        return rgb_to_ycbcr(rgb)

    return rgb_to_oklab(rgb)
