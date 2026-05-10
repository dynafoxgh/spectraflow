"""Frame processing pipeline."""

import cv2
import numpy as np

from .config import (
    DOWNSAMPLE_H, DOWNSAMPLE_W, QUANT_BITS, MAX_POINTS,
    MIN_DOT_SIZE, MAX_DOT_SIZE, DOT_ALPHA, MIN_RENDER_VALUE,
    DEFAULT_COLOR_SPACE
)
from .color_spaces import rgb_to_positions


def process_frame(frame_bgr: np.ndarray, color_space: str = DEFAULT_COLOR_SPACE):
    """
    Full per-frame pipeline (runs in worker thread):
        BGR frame → downsample → quantize → count → OKLab

    Returns
    -------
    lab   : (MAX_POINTS, 3) float32  — OKLab positions; padding is (0,0,0)
    sizes : (MAX_POINTS,)   float32  — dot diameters; padding is 0 (invisible)
    rgba  : (MAX_POINTS, 4) float32  — true sRGB colours + alpha; padding alpha=0
    ids   : (MAX_POINTS,)   uint32   — quantized color IDs; padding is 0
    n     : int             — number of valid points in this frame
    """
    # ── Resize + colour-space flip ──────────────────────────────────────────
    small = cv2.resize(frame_bgr, (DOWNSAMPLE_W, DOWNSAMPLE_H),
                       interpolation=cv2.INTER_AREA)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pixels = rgb_small.reshape(-1, 3)           # (H*W, 3) uint8

    # ── Quantize each channel then pack into one uint32 ─────────────────────
    shift = 8 - QUANT_BITS
    q = (pixels >> shift).astype(np.uint32)
    packed = (q[:, 0] << (2 * QUANT_BITS)) | (q[:, 1] << QUANT_BITS) | q[:, 2]

    unique_p, counts = np.unique(packed, return_counts=True)

    # ── Keep only the MAX_POINTS most-frequent colours ───────────────────────
    if len(unique_p) > MAX_POINTS:
        top = np.argpartition(counts, -MAX_POINTS)[-MAX_POINTS:]
        unique_p = unique_p[top]
        counts   = counts[top]

    n = len(unique_p)

    # ── Reconstruct representative uint8 RGB (bucket mid-points) ────────────
    mask = (1 << QUANT_BITS) - 1
    half = (1 << shift) >> 1            # half-step offset for mid-point
    r16 = ((unique_p >> (2 * QUANT_BITS)) & mask).astype(np.uint16)
    g16 = ((unique_p >>      QUANT_BITS)  & mask).astype(np.uint16)
    b16 = ( unique_p                      & mask).astype(np.uint16)
    rgb_repr = ((np.stack([r16, g16, b16], axis=1) << shift) + half).clip(0, 255).astype(np.uint8)

    # ── Selected color-space positions ───────────────────────────────────────
    lab_n = rgb_to_positions(rgb_repr, color_space)   # (n, 3) float32

    # ── Log-scaled dot sizes proportional to frequency ───────────────────────
    log_c = np.log1p(counts.astype(np.float32))
    mx = log_c.max()
    if mx > 0:
        sizes_n = np.clip(log_c * (MAX_DOT_SIZE / mx), MIN_DOT_SIZE, MAX_DOT_SIZE)
    else:
        sizes_n = np.full(n, MIN_DOT_SIZE, dtype=np.float32)

    # Optional threshold: values below this won't be rendered
    if MIN_RENDER_VALUE > 0.0:
        keep = sizes_n >= MIN_RENDER_VALUE
        sizes_n = np.where(keep, sizes_n, 0.0).astype(np.float32)

    # ── RGBA: true sRGB colour + fixed alpha ─────────────────────────────────
    rgba_n = np.empty((n, 4), dtype=np.float32)
    rgba_n[:, :3] = rgb_repr.astype(np.float32) * (1.0 / 255.0)
    rgba_n[:, 3]  = DOT_ALPHA
    if MIN_RENDER_VALUE > 0.0:
        rgba_n[:, 3] = np.where(keep, rgba_n[:, 3], 0.0).astype(np.float32)

    # ── Pack into fixed-size output buffers (padding stays zero = invisible) ─
    lab   = np.zeros((MAX_POINTS, 3), dtype=np.float32)
    sizes = np.zeros(MAX_POINTS,      dtype=np.float32)
    rgba  = np.zeros((MAX_POINTS, 4), dtype=np.float32)
    ids   = np.zeros(MAX_POINTS,      dtype=np.uint32)

    lab[:n]   = lab_n
    sizes[:n] = sizes_n
    rgba[:n]  = rgba_n
    ids[:n]   = unique_p

    return lab, sizes, rgba, ids, int(n)
