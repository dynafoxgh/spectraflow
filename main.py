#!/usr/bin/env python3
import hashlib
import os
from multiprocessing import freeze_support
import subprocess
import tempfile
import queue
import sys
import time
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import cv2
import numpy as np
from vispy import app
from vispy.scene import SceneCanvas, visuals

try:
    from PyQt5 import QtCore, QtWidgets, QtMultimedia, QtGui
    QT_AVAILABLE = True
except ImportError:
    QtCore = None
    QtWidgets = None
    QtMultimedia = None
    QtGui = None
    QT_AVAILABLE = False

# ─────────────────────────────── Configuration ───────────────────────────────

MAX_FRAMES   = None          # Maximum video frames to process; None = unlimited

# Frame processing
DOWNSAMPLE_H = 720          # Resize each frame to this height before processing
DOWNSAMPLE_W = 1280         # Resize each frame to this width before processing
QUANT_BITS   = 5            # Bits per channel after quantization (5 → 32 levels)
MAX_POINTS   = 6000         # Max unique color points rendered per frame
OUTPUT_POINTS = MAX_POINTS * 2  # Union buffer for enter+exit colors during transitions

# Rendering
RENDER_FPS   = 165           # Target display frame rate
POINT_SCALE  = 1.0          # Global point size multiplier
MIN_DOT_SIZE = 3.0          # Minimum dot diameter (pixels)
MAX_DOT_SIZE = 16.0          # Maximum dot diameter (pixels)
DOT_ALPHA    = 1         # Opacity of every dot (0–1)
MIN_RENDER_VALUE = 0.2      # Hide dots with normalized size below this value

# Camera
CANVAS_SIZE  = (1280, 720)  # Window resolution
BASE_CAMERA_DISTANCE = 2.0  # Reference camera distance for dot sizing
ZOOM_SIZE_EXP = 1.0         # 1.0 = linear with inverse distance
ZOOM_SIZE_MIN = 0.6         # Lower clamp for zoom-based size factor
ZOOM_SIZE_MAX = 4.0         # Upper clamp for zoom-based size factor

# Optional synced video preview window
SHOW_VIDEO_WINDOW = True
VIDEO_WINDOW_NAME = "SpectraFlow Video (Synced)"
VIDEO_PREVIEW_MAX_WIDTH = 720
EMBED_VIDEO_IN_CLOUD_WINDOW = True   # Put video panel in same Qt window as cloud

# Playback controls/audio
SHOW_CLOUD_PLAYBAR = True            # Embed seek slider in cloud window (Qt backend)
ENABLE_VIDEO_AUDIO = True            # Play video audio when preview window is shown
AUDIO_VOLUME = 100                   # 0..100
AUDIO_VIDEO_OFFSET_MS = -220         # Negative delays audio; positive advances audio
ENABLE_AUDIO_TRANSCODE_FALLBACK = True  # Extract WAV if direct MP4 audio fails

# Optional OKLab gamut outline
SHOW_GHOST_BOUNDS = True
GHOST_BOUNDS_COLOR = (1.0, 1.0, 1.0, 0.16)
GHOST_BOUNDS_WIDTH = 1.0
SHOW_TRANSPARENT_BOUNDS_BOX = False
TRANSPARENT_BOUNDS_BOX_COLOR = (0.85, 0.9, 1.0, 0.09)

# Pipeline
QUEUE_DEPTH  = 8            # Number of pre-processed frames to buffer
NUM_WORKERS  = max(1, (os.cpu_count() or 2) - 1)   # Thread-pool workers

# Color-space selection
COLOR_SPACE_OPTIONS = ("OKLab", "RGB", "HSV", "CIELab")
DEFAULT_COLOR_SPACE = "OKLab"


def get_app_root() -> Path:
    """Return the app directory for source runs and frozen executables."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_ROOT = get_app_root()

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


# ──────────────────────────── Color Conversion ───────────────────────────────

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


# ────────────────────────── Frame Processor ──────────────────────────────────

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


# ──────────────────────────── Video Reader Thread ────────────────────────────

def _reader(path: str, out_q: queue.Queue, control_q: queue.Queue,
            stop: threading.Event, pool: ThreadPoolExecutor,
            frame_limit: int, color_space_getter=None) -> None:
    """
    Dedicated thread: reads frames sequentially from the video file and
    submits them to the thread pool for processing.  Maintains strict
    output ordering and applies backpressure when the render queue is full.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}", file=sys.stderr)
        stop.set()
        out_q.put(None)
        return

    frame_n  = 0
    generation = 0
    pending  = []       # ordered list of (Future, preview_frame_bgr, generation, frame_idx)

    try:
        while not stop.is_set():
            # Consume latest seek request, if any
            seek_req = None
            while True:
                try:
                    seek_req = control_q.get_nowait()
                except queue.Empty:
                    break

            if seek_req is not None:
                seek_frame, seek_generation = seek_req
                seek_frame = int(np.clip(seek_frame, 0, max(0, frame_limit - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)
                frame_n = seek_frame
                generation = int(seek_generation)
                pending.clear()

                # Drop queued frames from older generations.
                while True:
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break

            if frame_n >= frame_limit:
                break

            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > VIDEO_PREVIEW_MAX_WIDTH:
                scale = VIDEO_PREVIEW_MAX_WIDTH / float(w)
                preview = cv2.resize(
                    frame,
                    (VIDEO_PREVIEW_MAX_WIDTH, max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                preview = frame

            frame_idx = frame_n
            color_space = DEFAULT_COLOR_SPACE
            if color_space_getter is not None:
                try:
                    color_space = str(color_space_getter())
                except Exception:
                    color_space = DEFAULT_COLOR_SPACE
            pending.append((pool.submit(process_frame, frame, color_space), preview, generation, frame_idx))
            frame_n += 1

            # Flush in-order completed futures into the queue
            while pending and pending[0][0].done():
                fut, preview, gen, idx = pending.pop(0)
                try:
                    out_q.put((gen, idx, fut.result(), preview), timeout=15)
                except Exception as exc:
                    print(f"[WARN] Frame processing error: {exc}", file=sys.stderr)

            # Backpressure — don't read too far ahead of the renderer
            while out_q.full() and not stop.is_set():
                time.sleep(0.005)

    finally:
        cap.release()
        # Drain any in-flight futures before sending the sentinel
        for fut, preview, gen, idx in pending:
            try:
                out_q.put((gen, idx, fut.result(timeout=15), preview))
            except Exception:
                pass
        out_q.put(None)     # end-of-stream sentinel


# ───────────────────────────── Visualiser ────────────────────────────────────

class SpectraFlowVisualizer:
    """
    VisPy-based renderer.

    Frame-consumption strategy
    --------------------------
    A real-time clock drives frame advances at the video's native FPS.
    Between advances the point cloud is linearly interpolated (lerped) from
    the previous frame to the next, so the transition completes exactly when
    the next video frame is due.  All lerp buffers are pre-allocated and
    updated in-place to avoid per-frame memory allocation.
    """

    def __init__(self):
        # ── Default timing/source state (can be replaced by menu opens) ─────
        self._vid_fps = 30.0
        self._frame_limit = 1
        self._frame_interval = 1.0 / self._vid_fps
        self._source_path = None
        self._source_kind = "none"
        self._video_ended = False

        # ── Pipeline setup ───────────────────────────────────────────────────
        self._q    = queue.Queue(maxsize=QUEUE_DEPTH)
        self._control_q = queue.Queue()
        self._stop = threading.Event()
        self._reader_stop = threading.Event()
        self._reader_thread = None
        self._pool = ThreadPoolExecutor(max_workers=NUM_WORKERS)
        self._generation = 0
        self._current_frame_idx = 0
        self._pending_seek_idx = None
        self._ignore_seek_slider = False
        self._seek_dragging = False
        self._audio_player = None
        self._audio_started = False
        self._is_paused = False
        self._is_loading_source = False
        self._audio_source_path = ""
        self._pending_packet = None
        self._color_space = DEFAULT_COLOR_SPACE
        self._color_space_action_group = None
        self._qt_window = None
        self._cloud_settings_button = None
        self._wireframe_action = None
        self._transparent_box_action = None
        self._play_pause_button = None
        self._seek_slider = None
        self._volume_slider = None
        self._video_label = None
        self._use_embedded_video = bool(SHOW_VIDEO_WINDOW and EMBED_VIDEO_IN_CLOUD_WINDOW and QT_AVAILABLE)

        # ── VisPy canvas — pure black, no axes, no grid ──────────────────────
        self._canvas = SceneCanvas(
            title="SpectraFlow",
            size=CANVAS_SIZE,
            bgcolor=(0.0, 0.0, 0.0, 1.0),
            show=False,
        )
        view = self._canvas.central_widget.add_view()

        view.camera            = "turntable"
        view.camera.fov        = 45
        view.camera.distance   = BASE_CAMERA_DISTANCE
        view.camera.center     = (0.5, 0.0, 0.0)   # centre of OKLab L-axis
        view.camera.elevation  = 22
        view.camera.azimuth    = 0
        view.camera.interactive = True              # allow mouse orbit/zoom

        self._view = view
        self._preview_frame = None
        self._show_ghost_bounds = bool(SHOW_GHOST_BOUNDS)
        self._show_transparent_bounds_box = bool(SHOW_TRANSPARENT_BOUNDS_BOX)

        # ── Render settings (instance variables for thread-safe access) ──────
        self._point_scale = POINT_SCALE
        self._dot_alpha = DOT_ALPHA
        self._render_fps = RENDER_FPS
        self._min_dot_size = MIN_DOT_SIZE
        self._max_dot_size = MAX_DOT_SIZE

        self._ghost_box = self._create_ghost_bounds_visual(view)
        self._transparent_bounds_box = self._create_transparent_bounds_box_visual(view)
        self._update_overlay_visibility()

        # Build a single cloud window with controls when Qt is available.
        if SHOW_CLOUD_PLAYBAR and QT_AVAILABLE:
            self._qt_window = QtWidgets.QMainWindow()
            # Load icon from bundled location (EXE) or current directory (dev)
            icon_path = 'icon.ico'
            if hasattr(sys, '_MEIPASS'):
                icon_path = os.path.join(sys._MEIPASS, 'icon.ico')
            self._qt_window.setWindowIcon(QtGui.QIcon(icon_path))
            self._qt_window.setObjectName("mainWindow")
            self._qt_window.setStyleSheet(
                "QMainWindow#mainWindow { background-color: #090909; }"
                "QWidget { background-color: #090909; color: #d8d8d8; font-size: 11px; }"
                "QLabel#panelTitle { color: #aaaaaa; padding: 4px 6px; }"
                "QLabel#videoPanel { background-color: #000000; border: 1px solid #1f1f1f; }"
                "QSlider::groove:horizontal { height: 6px; background: #1f1f1f; border-radius: 3px; }"
                "QSlider::handle:horizontal { width: 12px; margin: -4px 0; border-radius: 6px; background: #d6d6d6; }"
                "QPushButton { background-color: #1f1f1f; border: 1px solid #2b2b2b; border-radius: 4px; padding: 4px 10px; }"
                "QPushButton:checked { background-color: #d6d6d6; color: #090909; }"
            )

            root = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(root)
            layout.setContentsMargins(6, 6, 6, 6)
            layout.setSpacing(6)

            split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            split.setChildrenCollapsible(False)

            left = QtWidgets.QWidget()
            left_l = QtWidgets.QVBoxLayout(left)
            left_l.setContentsMargins(0, 0, 0, 0)
            left_l.setSpacing(0)

            cloud_header = QtWidgets.QWidget()
            cloud_header_l = QtWidgets.QHBoxLayout(cloud_header)
            cloud_header_l.setContentsMargins(0, 0, 0, 0)
            cloud_header_l.setSpacing(6)

            cloud_title = QtWidgets.QLabel("Color Cloud")
            cloud_title.setObjectName("panelTitle")
            cloud_header_l.addWidget(cloud_title, 0)

            self._cloud_settings_button = QtWidgets.QToolButton()
            self._cloud_settings_button.setText("Cloud Settings")
            self._cloud_settings_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            settings_menu = QtWidgets.QMenu(self._cloud_settings_button)

            self._wireframe_action = QtWidgets.QAction("Show Wireframe", settings_menu)
            self._wireframe_action.setCheckable(True)
            self._wireframe_action.setChecked(self._show_ghost_bounds)
            self._wireframe_action.toggled.connect(self._on_wireframe_toggled)
            settings_menu.addAction(self._wireframe_action)

            self._transparent_box_action = QtWidgets.QAction("Show Transparent Box", settings_menu)
            self._transparent_box_action.setCheckable(True)
            self._transparent_box_action.setChecked(self._show_transparent_bounds_box)
            self._transparent_box_action.toggled.connect(self._on_transparent_box_toggled)
            settings_menu.addAction(self._transparent_box_action)

            self._cloud_settings_button.setMenu(settings_menu)
            cloud_header_l.addStretch(1)
            cloud_header_l.addWidget(self._cloud_settings_button, 0)

            left_l.addWidget(cloud_header, 0)
            left_l.addWidget(self._canvas.native, 1)

            right = QtWidgets.QWidget()
            right_l = QtWidgets.QVBoxLayout(right)
            right_l.setContentsMargins(0, 0, 0, 0)
            right_l.setSpacing(0)
            video_title = QtWidgets.QLabel("Video/Image Preview")
            video_title.setObjectName("panelTitle")
            right_l.addWidget(video_title, 0)

            self._video_label = QtWidgets.QLabel()
            self._video_label.setObjectName("videoPanel")
            self._video_label.setAlignment(QtCore.Qt.AlignCenter)
            self._video_label.setMinimumSize(320, 180)
            self._video_label.setText("No file loaded\nUse File -> Open Video/Open Image")
            right_l.addWidget(self._video_label, 1)

            split.addWidget(left)
            split.addWidget(right)
            split.setSizes([768, 512])
            layout.addWidget(split, 1)

            self._seek_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self._seek_slider.setRange(0, max(1, self._frame_limit - 1))
            self._seek_slider.setValue(0)
            self._seek_slider.setEnabled(False)
            self._seek_slider.sliderPressed.connect(self._on_seek_slider_pressed)
            self._seek_slider.sliderReleased.connect(self._on_seek_slider_released)

            controls = QtWidgets.QHBoxLayout()
            controls.setContentsMargins(4, 0, 4, 0)
            controls.setSpacing(8)
            self._play_pause_button = QtWidgets.QPushButton("Play")
            self._play_pause_button.clicked.connect(self._on_play_pause_clicked)
            self._play_pause_button.setFixedWidth(80)
            self._play_pause_button.setEnabled(False)
            controls.addWidget(self._play_pause_button, 0)
            seek_label = QtWidgets.QLabel("Timeline")
            controls.addWidget(seek_label, 0)
            controls.addWidget(self._seek_slider, 1)

            vol_label = QtWidgets.QLabel("Volume")
            self._volume_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self._volume_slider.setRange(0, 100)
            self._volume_slider.setValue(int(np.clip(AUDIO_VOLUME, 0, 100)))
            self._volume_slider.valueChanged.connect(self._on_volume_slider)
            self._volume_slider.setFixedWidth(160)
            controls.addWidget(vol_label, 0)
            controls.addWidget(self._volume_slider, 0)
            layout.addLayout(controls)

            self._qt_window.setCentralWidget(root)
            self._qt_window.setWindowTitle("SpectraFlow - No file loaded")
            self._build_menu_bar()
            self._qt_window.resize(CANVAS_SIZE[0] + 420, CANVAS_SIZE[1] + 90)
            self._qt_window.show()
        else:
            self._canvas.show()

        if SHOW_VIDEO_WINDOW and not self._use_embedded_video:
            cv2.namedWindow(VIDEO_WINDOW_NAME, cv2.WINDOW_NORMAL)

        # Optional audio playback, enabled only when preview window is active.
        if SHOW_VIDEO_WINDOW and ENABLE_VIDEO_AUDIO and QT_AVAILABLE and QtMultimedia is not None:
            try:
                self._audio_player = QtMultimedia.QMediaPlayer()
                self._audio_player.setVolume(int(np.clip(AUDIO_VOLUME, 0, 100)))
                self._audio_player.error.connect(self._on_audio_error)
                self._audio_player.pause()
            except Exception as exc:
                print(f"[WARN] Audio init failed: {exc}", file=sys.stderr)
                self._audio_player = None

        # Markers visual — antialias=0 for maximum performance
        self._scatter = visuals.Markers()
        self._scatter.antialias = 0
        view.add(self._scatter)

        # ── Current frame buffers (latest decoded frame) ─────────────────────
        def _z3(): return np.zeros((MAX_POINTS, 3), dtype=np.float32)
        def _z1(): return np.zeros(MAX_POINTS,      dtype=np.float32)
        def _z4(): return np.zeros((MAX_POINTS, 4), dtype=np.float32)

        self._cur_lab = _z3(); self._cur_sz = _z1(); self._cur_col = _z4()
        self._cur_ids = np.zeros(MAX_POINTS, dtype=np.uint32)
        self._cur_n = 0

        # ── Transition buffers (ID-matched union of old/new colors) ─────────
        def _z3o(): return np.zeros((OUTPUT_POINTS, 3), dtype=np.float32)
        def _z1o(): return np.zeros(OUTPUT_POINTS,      dtype=np.float32)
        def _z4o(): return np.zeros((OUTPUT_POINTS, 4), dtype=np.float32)

        self._start_lab = _z3o(); self._start_sz = _z1o(); self._start_col = _z4o()
        self._end_lab   = _z3o(); self._end_sz   = _z1o(); self._end_col   = _z4o()
        self._out_lab   = _z3o(); self._out_sz   = _z1o(); self._out_col   = _z4o()

        self._alpha          = 1.0      # 0 = start state, 1 = end state
        self._transition_start = 0.0    # perf_counter when transition began
        self._has_frame  = False        # True after first frame received
        self._last_frame_t = 0.0        # perf_counter timestamp of last frame load

        # ── Render timer ─────────────────────────────────────────────────────
        self._timer = app.Timer(
            interval=1.0 / RENDER_FPS,
            connect=self._tick,
            start=True,
        )
        self._canvas.events.close.connect(self._on_close)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _on_close(self, _event):
        self._stop.set()
        self._stop_reader_thread()
        self._timer.stop()
        self._pool.shutdown(wait=False)
        if self._audio_player is not None:
            try:
                self._audio_player.stop()
            except Exception:
                pass
        if SHOW_VIDEO_WINDOW and not self._use_embedded_video:
            try:
                cv2.destroyWindow(VIDEO_WINDOW_NAME)
            except cv2.error:
                pass

    def _build_menu_bar(self):
        if self._qt_window is None or QtWidgets is None:
            return

        menu_bar = self._qt_window.menuBar()
        file_menu = menu_bar.addMenu("File")
        settings_menu = menu_bar.addMenu("Settings")
        color_menu = menu_bar.addMenu("Color Space")

        open_video_action = QtWidgets.QAction("Open Video...", self._qt_window)
        open_video_action.setShortcut("Ctrl+O")
        open_video_action.triggered.connect(self._open_video_dialog)
        file_menu.addAction(open_video_action)

        open_image_action = QtWidgets.QAction("Open Image...", self._qt_window)
        open_image_action.setShortcut("Ctrl+Shift+O")
        open_image_action.triggered.connect(self._open_image_dialog)
        file_menu.addAction(open_image_action)

        file_menu.addSeparator()
        exit_action = QtWidgets.QAction("Exit", self._qt_window)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self._qt_window.close)
        file_menu.addAction(exit_action)

        # Settings menu
        render_settings_action = QtWidgets.QAction("Render Settings...", self._qt_window)
        render_settings_action.triggered.connect(self._open_render_settings_dialog)
        settings_menu.addAction(render_settings_action)

        self._color_space_action_group = QtWidgets.QActionGroup(self._qt_window)
        self._color_space_action_group.setExclusive(True)
        for space in COLOR_SPACE_OPTIONS:
            action = QtWidgets.QAction(space, self._qt_window)
            action.setCheckable(True)
            action.setChecked(space == self._color_space)
            action.triggered.connect(lambda checked, s=space: self._on_color_space_selected(s, checked))
            self._color_space_action_group.addAction(action)
            color_menu.addAction(action)

    def _on_color_space_selected(self, color_space: str, checked: bool):
        if not checked or color_space == self._color_space:
            return

        self._color_space = color_space
        self._rebuild_space_overlays()
        self._update_overlay_visibility()
        print(f"[INFO] Color space set to: {self._color_space}")
        self._run_with_loading("Applying color space...", self._reload_current_source)

    def _reload_current_source(self):
        if self._source_kind == "video" and self._source_path:
            resume_frame = self._current_frame_idx
            if self._audio_player is not None and self._audio_started:
                try:
                    audio_pos_ms = int(self._audio_player.position())
                    video_clock_ms = audio_pos_ms - int(AUDIO_VIDEO_OFFSET_MS)
                    resume_frame = int(np.clip((video_clock_ms * self._vid_fps) / 1000.0, 0, max(0, self._frame_limit - 1)))
                except Exception:
                    pass
            return self._load_video_source(
                self._source_path,
                start_frame=resume_frame,
                start_paused=self._is_paused,
            )
        if self._source_kind == "image" and self._source_path:
            return self._load_image_source(self._source_path)
        return True

    def _update_overlay_visibility(self):
        if self._ghost_box is not None:
            self._ghost_box.visible = bool(self._show_ghost_bounds)
        if self._transparent_bounds_box is not None:
            self._transparent_bounds_box.visible = bool(self._show_transparent_bounds_box)

    def _rebuild_space_overlays(self):
        if self._view is None:
            return

        if self._ghost_box is not None:
            try:
                self._ghost_box.parent = None
            except Exception:
                pass
            self._ghost_box = None

        if self._transparent_bounds_box is not None:
            try:
                self._transparent_bounds_box.parent = None
            except Exception:
                pass
            self._transparent_bounds_box = None

        self._ghost_box = self._create_ghost_bounds_visual(self._view)
        self._transparent_bounds_box = self._create_transparent_bounds_box_visual(self._view)
        self._update_overlay_visibility()

    def _on_wireframe_toggled(self, checked: bool):
        self._show_ghost_bounds = bool(checked)
        self._update_overlay_visibility()

    def _on_transparent_box_toggled(self, checked: bool):
        self._show_transparent_bounds_box = bool(checked)
        self._update_overlay_visibility()

    def _open_video_dialog(self):
        if QtWidgets is None:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._qt_window,
            "Open Video",
            str(APP_ROOT),
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All Files (*.*)",
        )
        if path:
            self._run_with_loading("Opening video...", self._load_video_source, path)

    def _open_image_dialog(self):
        if QtWidgets is None:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._qt_window,
            "Open Image",
            str(APP_ROOT),
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All Files (*.*)",
        )
        if path:
            self._run_with_loading("Opening image...", self._load_image_source, path)

    def _open_render_settings_dialog(self):
        """Open a dialog to edit render settings."""
        if QtWidgets is None:
            return

        dialog = QtWidgets.QDialog(self._qt_window)
        dialog.setWindowTitle("Render Settings")
        dialog.setGeometry(200, 200, 400, 280)

        layout = QtWidgets.QVBoxLayout(dialog)

        # Point Scale
        point_scale_layout = QtWidgets.QHBoxLayout()
        point_scale_layout.addWidget(QtWidgets.QLabel("Point Scale:"))
        point_scale_spin = QtWidgets.QDoubleSpinBox()
        point_scale_spin.setValue(self._point_scale)
        point_scale_spin.setMinimum(0.1)
        point_scale_spin.setMaximum(10.0)
        point_scale_spin.setSingleStep(0.1)
        point_scale_layout.addWidget(point_scale_spin)
        layout.addLayout(point_scale_layout)

        # Dot Alpha
        dot_alpha_layout = QtWidgets.QHBoxLayout()
        dot_alpha_layout.addWidget(QtWidgets.QLabel("Dot Opacity:"))
        dot_alpha_spin = QtWidgets.QDoubleSpinBox()
        dot_alpha_spin.setValue(self._dot_alpha)
        dot_alpha_spin.setMinimum(0.0)
        dot_alpha_spin.setMaximum(1.0)
        dot_alpha_spin.setSingleStep(0.05)
        dot_alpha_layout.addWidget(dot_alpha_spin)
        layout.addLayout(dot_alpha_layout)

        # Render FPS
        fps_layout = QtWidgets.QHBoxLayout()
        fps_layout.addWidget(QtWidgets.QLabel("Render FPS:"))
        fps_spin = QtWidgets.QSpinBox()
        fps_spin.setValue(int(self._render_fps))
        fps_spin.setMinimum(1)
        fps_spin.setMaximum(300)
        fps_spin.setSingleStep(10)
        fps_layout.addWidget(fps_spin)
        layout.addLayout(fps_layout)

        # Min Dot Size
        min_dot_layout = QtWidgets.QHBoxLayout()
        min_dot_layout.addWidget(QtWidgets.QLabel("Min Dot Size:"))
        min_dot_spin = QtWidgets.QDoubleSpinBox()
        min_dot_spin.setValue(self._min_dot_size)
        min_dot_spin.setMinimum(1.0)
        min_dot_spin.setMaximum(20.0)
        min_dot_spin.setSingleStep(0.5)
        min_dot_layout.addWidget(min_dot_spin)
        layout.addLayout(min_dot_layout)

        # Max Dot Size
        max_dot_layout = QtWidgets.QHBoxLayout()
        max_dot_layout.addWidget(QtWidgets.QLabel("Max Dot Size:"))
        max_dot_spin = QtWidgets.QDoubleSpinBox()
        max_dot_spin.setValue(self._max_dot_size)
        max_dot_spin.setMinimum(1.0)
        max_dot_spin.setMaximum(50.0)
        max_dot_spin.setSingleStep(0.5)
        max_dot_layout.addWidget(max_dot_spin)
        layout.addLayout(max_dot_layout)

        layout.addStretch()

        # Buttons
        button_layout = QtWidgets.QHBoxLayout()
        ok_button = QtWidgets.QPushButton("OK")
        cancel_button = QtWidgets.QPushButton("Cancel")
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        def apply_settings():
            self._point_scale = point_scale_spin.value()
            self._dot_alpha = dot_alpha_spin.value()
            self._render_fps = float(fps_spin.value())
            self._min_dot_size = min_dot_spin.value()
            self._max_dot_size = max_dot_spin.value()
            dialog.accept()

        ok_button.clicked.connect(apply_settings)
        cancel_button.clicked.connect(dialog.reject)

        dialog.exec_()

    def _run_with_loading(self, message: str, fn, *args):
        self._is_loading_source = True
        self._update_play_pause_button()
        dialog = None
        if self._qt_window is not None and QtWidgets is not None and QtCore is not None:
            dialog = QtWidgets.QProgressDialog(message, None, 0, 0, self._qt_window)
            dialog.setWindowTitle("Loading")
            dialog.setWindowModality(QtCore.Qt.ApplicationModal)
            dialog.setCancelButton(None)
            dialog.setMinimumDuration(0)
            dialog.setAutoClose(False)
            dialog.setAutoReset(False)
            dialog.show()
            QtWidgets.QApplication.processEvents()

        try:
            return fn(*args)
        finally:
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
                QtWidgets.QApplication.processEvents()
            self._is_loading_source = False
            self._update_play_pause_button()

    def _update_play_pause_button(self):
        if self._play_pause_button is None:
            return
        if self._is_loading_source:
            self._play_pause_button.setEnabled(False)
            self._play_pause_button.setText("Loading...")
            return
        enabled = self._source_kind == "video"
        self._play_pause_button.setEnabled(enabled)
        if not enabled:
            self._play_pause_button.setText("Play")
            return
        self._play_pause_button.setText("Play" if self._is_paused else "Pause")

    def _start_audio_playback(self):
        if self._audio_player is None:
            return
        try:
            frame_idx = self._current_frame_idx if self._has_frame else 0
            target_ms = int((frame_idx * 1000.0) / self._vid_fps) + int(AUDIO_VIDEO_OFFSET_MS)
            self._audio_player.setPosition(max(0, target_ms))
            try:
                self._audio_player.setPlaybackRate(1.0)
            except Exception:
                pass
            self._audio_player.play()
            self._audio_started = True
        except Exception:
            pass

    def _on_play_pause_clicked(self):
        if self._source_kind != "video":
            return

        self._is_paused = not self._is_paused
        if self._audio_player is not None:
            try:
                if self._is_paused:
                    self._audio_player.pause()
                else:
                    if self._audio_started:
                        self._audio_player.play()
                    else:
                        self._start_audio_playback()
            except Exception:
                pass

        self._update_play_pause_button()

    def _probe_video_metadata(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fps = max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_limit = total_frames if MAX_FRAMES is None else min(MAX_FRAMES, total_frames)
        return fps, max(1, int(frame_limit))

    def _stop_reader_thread(self):
        self._reader_stop.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None

    def _start_reader_thread(self, video_path: str):
        self._reader_stop = threading.Event()
        self._q = queue.Queue(maxsize=QUEUE_DEPTH)
        self._control_q = queue.Queue()
        # Align reader generation with the current visual state generation.
        self._control_q.put((0, self._generation))
        self._pending_packet = None
        self._reader_thread = threading.Thread(
            target=_reader,
            args=(
                video_path,
                self._q,
                self._control_q,
                self._reader_stop,
                self._pool,
                self._frame_limit,
                (lambda: self._color_space),
            ),
            daemon=True,
        )
        self._reader_thread.start()

    def _reset_visual_state(self):
        self._generation += 1
        self._current_frame_idx = 0
        self._pending_seek_idx = None
        self._pending_packet = None
        self._is_paused = False
        self._ignore_seek_slider = False
        self._seek_dragging = False
        self._preview_frame = None
        self._has_frame = False
        self._alpha = 1.0
        self._last_frame_t = 0.0
        self._video_ended = False

        self._cur_lab.fill(0.0); self._cur_sz.fill(0.0); self._cur_col.fill(0.0)
        self._cur_ids.fill(0); self._cur_n = 0
        self._start_lab.fill(0.0); self._start_sz.fill(0.0); self._start_col.fill(0.0)
        self._end_lab.fill(0.0); self._end_sz.fill(0.0); self._end_col.fill(0.0)
        self._out_lab.fill(0.0); self._out_sz.fill(0.0); self._out_col.fill(0.0)

        if self._seek_slider is not None:
            self._seek_slider.setRange(0, max(0, self._frame_limit - 1))
            self._seek_slider.setValue(0)
            self._seek_slider.setEnabled(self._source_kind == "video")
        self._update_play_pause_button()
        self._update_overlay_visibility()

        self._scatter.set_data(
            self._cur_lab,
            size=self._cur_sz,
            face_color=self._cur_col,
            edge_width=0,
            symbol="o",
        )

    def _configure_audio_for_video(self, video_path: str):
        if self._audio_player is None:
            return
        try:
            self._audio_player.stop()
            self._audio_source_path = os.path.abspath(video_path)
            if ENABLE_AUDIO_TRANSCODE_FALLBACK:
                self._audio_source_path = self._prepare_audio_source(self._audio_source_path)
            media_url = QtCore.QUrl.fromLocalFile(self._audio_source_path)
            self._audio_player.setMedia(QtMultimedia.QMediaContent(media_url))
            self._audio_player.setPosition(0)
            try:
                self._audio_player.setPlaybackRate(1.0)
            except Exception:
                pass
            self._audio_started = False
        except Exception as exc:
            print(f"[WARN] Audio media load failed: {exc}", file=sys.stderr)

    def _load_video_source(self, video_path: str, start_frame: int = 0, start_paused: bool = False) -> bool:
        video_path = os.path.abspath(video_path)
        meta = self._probe_video_metadata(video_path)
        if meta is None:
            print(f"[ERROR] Cannot open video: {video_path}", file=sys.stderr)
            return False

        fps, frame_limit = meta
        self._stop_reader_thread()

        self._source_path = video_path
        self._source_kind = "video"
        self._vid_fps = float(fps)
        self._frame_limit = int(frame_limit)
        self._frame_interval = 1.0 / self._vid_fps
        start_frame = int(np.clip(start_frame, 0, max(0, self._frame_limit - 1)))

        self._reset_visual_state()
        self._configure_audio_for_video(video_path)
        self._start_reader_thread(video_path)

        self._current_frame_idx = start_frame
        self._pending_packet = None
        self._control_q.put((start_frame, self._generation))

        self._is_paused = bool(start_paused)
        if self._audio_player is not None:
            target_ms = int((start_frame * 1000.0) / self._vid_fps) + int(AUDIO_VIDEO_OFFSET_MS)
            try:
                self._audio_player.setPosition(max(0, target_ms))
                if self._is_paused:
                    self._audio_player.pause()
                else:
                    self._audio_player.play()
                self._audio_started = True
            except Exception:
                self._audio_started = False
        elif not self._is_paused:
            self._audio_started = False

        print(f"[INFO] Video: {self._vid_fps:.2f} fps — processing up to {self._frame_limit} frames")
        print(f"[INFO] Opened video: {video_path}")
        if self._qt_window is not None:
            self._qt_window.setWindowTitle(f"SpectraFlow - {os.path.basename(video_path)}")
        self._update_play_pause_button()
        return True

    def _load_image_source(self, image_path: str) -> bool:
        image_path = os.path.abspath(image_path)
        frame = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[ERROR] Cannot open image: {image_path}", file=sys.stderr)
            return False

        self._stop_reader_thread()
        self._source_path = image_path
        self._source_kind = "image"
        self._vid_fps = 30.0
        self._frame_limit = 1
        self._frame_interval = 1.0 / self._vid_fps
        self._reset_visual_state()

        if self._audio_player is not None:
            try:
                self._audio_player.stop()
            except Exception:
                pass
            self._audio_started = False

        lab, sz, col, ids, n = process_frame(frame, self._color_space)
        np.copyto(self._cur_lab, lab)
        np.copyto(self._cur_sz, sz)
        np.copyto(self._cur_col, col)
        np.copyto(self._cur_ids, ids)
        self._cur_n = int(n)
        self._has_frame = True

        h, w = frame.shape[:2]
        if w > VIDEO_PREVIEW_MAX_WIDTH:
            scale = VIDEO_PREVIEW_MAX_WIDTH / float(w)
            self._preview_frame = cv2.resize(
                frame,
                (VIDEO_PREVIEW_MAX_WIDTH, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self._preview_frame = frame

        print(f"[INFO] Opened image: {image_path}")
        if self._qt_window is not None:
            self._qt_window.setWindowTitle(f"SpectraFlow - {os.path.basename(image_path)}")
        self._update_play_pause_button()
        return True

    def _prepare_audio_source(self, video_path: str) -> str:
        """Return an audio source path compatible with Qt (transcode fallback)."""
        try:
            import imageio_ffmpeg
        except Exception:
            return video_path

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        try:
            mtime = os.path.getmtime(video_path)
        except OSError:
            return video_path

        sig = f"{video_path}|{mtime}".encode("utf-8")
        name = hashlib.sha1(sig).hexdigest()[:12]
        wav_path = os.path.join(tempfile.gettempdir(), f"spectraflow_audio_{name}.wav")
        if os.path.exists(wav_path):
            return wav_path

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            wav_path,
        ]

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode == 0 and os.path.exists(wav_path):
                print(f"[INFO] Audio fallback prepared: {wav_path}")
                return wav_path
        except Exception:
            return video_path

        return video_path

    def _on_audio_error(self, *_args):
        if self._audio_player is None:
            return

        err = self._audio_player.error()
        if err == QtMultimedia.QMediaPlayer.NoError:
            return

        err_txt = self._audio_player.errorString()
        print(f"[WARN] Audio playback error ({err}): {err_txt}", file=sys.stderr)

    def _create_ghost_bounds_visual(self, view):
        """Create wireframe bounds for the active color space."""
        verts, edges, _faces = self._build_space_overlay_geometry()

        segs = np.empty((edges.shape[0] * 2, 3), dtype=np.float32)
        connect = np.empty((edges.shape[0], 2), dtype=np.uint32)
        for i, (u, v) in enumerate(edges):
            segs[2 * i] = verts[u]
            segs[2 * i + 1] = verts[v]
            connect[i] = (2 * i, 2 * i + 1)

        line = visuals.Line(
            pos=segs,
            connect=connect,
            color=GHOST_BOUNDS_COLOR,
            width=GHOST_BOUNDS_WIDTH,
            method="gl",
        )
        line.set_gl_state(blend=True, depth_test=False)
        view.add(line)
        return line

    def _create_transparent_bounds_box_visual(self, view):
        """Create a transparent fill that uses the same corners/faces as the wireframe."""
        verts, _edges, faces = self._build_space_overlay_geometry()

        mesh = visuals.Mesh(
            vertices=verts,
            faces=faces,
            color=TRANSPARENT_BOUNDS_BOX_COLOR,
            shading=None,
        )
        # Disable depth test so the box never occludes point rendering.
        mesh.set_gl_state(blend=True, depth_test=False, cull_face=False)
        view.add(mesh)
        return mesh

    def _build_space_overlay_geometry(self):
        """Return (vertices, wireframe_edges, mesh_faces) for the active color space."""
        if self._color_space == "OKLab":
            corner_rgb_255 = np.array([
                [0, 0, 0],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [255, 255, 0],
                [255, 0, 255],
                [0, 255, 255],
                [255, 255, 255],
            ], dtype=np.uint8)
            verts = rgb_to_positions(corner_rgb_255, self._color_space).astype(np.float32)
            polygons = self._convex_hull_face_polygons(verts)
            edges = self._polygons_to_edges(polygons)
            faces = self._polygons_to_triangles(polygons)
            return verts, edges, faces

        # HSV and RGB are naturally bounded in a box, and CIELab uses a sampled box
        # to avoid visible out-of-bounds points.
        if self._color_space in ("RGB", "HSV"):
            mn = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            mx = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        else:
            samples = self._sample_color_space_points(self._color_space)
            mn = samples.min(axis=0).astype(np.float32)
            mx = samples.max(axis=0).astype(np.float32)

        verts = np.array([
            [mn[0], mn[1], mn[2]],
            [mx[0], mn[1], mn[2]],
            [mx[0], mx[1], mn[2]],
            [mn[0], mx[1], mn[2]],
            [mn[0], mn[1], mx[2]],
            [mx[0], mn[1], mx[2]],
            [mx[0], mx[1], mx[2]],
            [mn[0], mx[1], mx[2]],
        ], dtype=np.float32)

        edges = np.array([
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ], dtype=np.uint32)

        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ], dtype=np.uint32)

        return verts, edges, faces

    def _sample_color_space_points(self, color_space: str, levels: int = 17) -> np.ndarray:
        """Sample RGB cube and map into selected color space (used for stable bounds)."""
        vals = np.linspace(0.0, 255.0, levels, dtype=np.float32)
        rr, gg, bb = np.meshgrid(vals, vals, vals, indexing="ij")
        rgb = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3).astype(np.uint8)
        return rgb_to_positions(rgb, color_space).astype(np.float32)

    def _convex_hull_face_polygons(self, points: np.ndarray, tolerance: float = 1e-5):
        """Return ordered hull face polygons for a small 3D point set."""
        points = np.asarray(points, dtype=np.float32)
        if points.shape[0] < 2:
            return []

        faces = []
        seen_faces = set()

        for i, j, k in combinations(range(points.shape[0]), 3):
            a = points[i]
            b = points[j]
            c = points[k]
            normal = np.cross(b - a, c - a)
            norm = float(np.linalg.norm(normal))
            if norm <= tolerance:
                continue

            normal /= norm
            signed = (points - a) @ normal
            if np.any(signed > tolerance) and np.any(signed < -tolerance):
                continue

            face_idx = tuple(np.flatnonzero(np.abs(signed) <= tolerance).tolist())
            if len(face_idx) < 3 or face_idx in seen_faces:
                continue

            seen_faces.add(face_idx)
            faces.append(face_idx)

        polygons = []

        for face_idx in faces:
            face_pts = points[list(face_idx)]
            face_center = face_pts.mean(axis=0)
            face_rel = face_pts - face_center

            if face_pts.shape[0] >= 3:
                _, _, vh = np.linalg.svd(face_rel, full_matrices=False)
                normal = vh[-1]
            else:
                continue

            normal_norm = float(np.linalg.norm(normal))
            if normal_norm <= tolerance:
                continue
            normal /= normal_norm

            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if abs(float(np.dot(ref, normal))) > 0.9:
                ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            axis_x = np.cross(normal, ref)
            axis_x_norm = float(np.linalg.norm(axis_x))
            if axis_x_norm <= tolerance:
                continue
            axis_x /= axis_x_norm
            axis_y = np.cross(normal, axis_x)

            angles = np.arctan2(face_rel @ axis_y, face_rel @ axis_x)
            order = np.argsort(angles)
            ordered = [face_idx[idx] for idx in order]
            if len(ordered) >= 3:
                polygons.append(ordered)

        return polygons

    def _polygons_to_edges(self, polygons):
        edge_set = set()
        for poly in polygons:
            for idx in range(len(poly)):
                u = int(poly[idx])
                v = int(poly[(idx + 1) % len(poly)])
                if u != v:
                    edge_set.add((u, v) if u < v else (v, u))
        if not edge_set:
            return np.empty((0, 2), dtype=np.uint32)
        return np.array(sorted(edge_set), dtype=np.uint32)

    def _polygons_to_triangles(self, polygons):
        tri_list = []
        for poly in polygons:
            if len(poly) < 3:
                continue
            root = int(poly[0])
            for i in range(1, len(poly) - 1):
                tri_list.append([root, int(poly[i]), int(poly[i + 1])])
        if not tri_list:
            return np.empty((0, 3), dtype=np.uint32)
        return np.array(tri_list, dtype=np.uint32)

    def _on_seek_slider(self, value: int):
        if self._ignore_seek_slider:
            return
        self._pending_seek_idx = int(value)

    def _on_seek_slider_pressed(self):
        self._seek_dragging = True

    def _on_seek_slider_released(self):
        self._seek_dragging = False
        if self._seek_slider is not None:
            self._pending_seek_idx = int(self._seek_slider.value())

    def _on_volume_slider(self, value: int):
        if self._audio_player is None:
            return
        try:
            self._audio_player.setVolume(int(np.clip(value, 0, 100)))
        except Exception:
            pass

    def _prepare_transition(self, nxt_lab, nxt_sz, nxt_col, nxt_ids, nxt_n):
        """Build start/end buffers by matching shared color IDs across frames."""
        cur_n = int(self._cur_n)
        nxt_n = int(nxt_n)

        # Reset transition buffers (stale tail entries must be invisible)
        self._start_lab.fill(0.0); self._start_sz.fill(0.0); self._start_col.fill(0.0)
        self._end_lab.fill(0.0);   self._end_sz.fill(0.0);   self._end_col.fill(0.0)

        cur_ids = self._cur_ids[:cur_n]
        nxt_ids_v = nxt_ids[:nxt_n]
        k = 0

        if cur_n > 0 and nxt_n > 0:
            cur_order = np.argsort(cur_ids)
            nxt_order = np.argsort(nxt_ids_v)
            cur_sorted = cur_ids[cur_order]
            nxt_sorted = nxt_ids_v[nxt_order]

            _, cur_pos, nxt_pos = np.intersect1d(
                cur_sorted, nxt_sorted, return_indices=True
            )

            if cur_pos.size > 0:
                cur_idx = cur_order[cur_pos]
                nxt_idx = nxt_order[nxt_pos]
                m = min(int(cur_idx.size), OUTPUT_POINTS - k)

                if m > 0:
                    sl = slice(k, k + m)
                    self._start_lab[sl] = self._cur_lab[cur_idx[:m]]
                    self._start_sz[sl] = self._cur_sz[cur_idx[:m]]
                    self._start_col[sl] = self._cur_col[cur_idx[:m]]

                    self._end_lab[sl] = nxt_lab[nxt_idx[:m]]
                    self._end_sz[sl] = nxt_sz[nxt_idx[:m]]
                    self._end_col[sl] = nxt_col[nxt_idx[:m]]
                    k += m

                cur_keep = np.ones(cur_n, dtype=bool)
                nxt_keep = np.ones(nxt_n, dtype=bool)
                cur_keep[cur_idx] = False
                nxt_keep[nxt_idx] = False
            else:
                cur_keep = np.ones(cur_n, dtype=bool)
                nxt_keep = np.ones(nxt_n, dtype=bool)
        else:
            cur_keep = np.ones(cur_n, dtype=bool)
            nxt_keep = np.ones(nxt_n, dtype=bool)

        # Colors that disappear: keep position/color, fade size+alpha to zero
        if k < OUTPUT_POINTS and cur_n > 0:
            cur_only_idx = np.nonzero(cur_keep)[0]
            m = min(int(cur_only_idx.size), OUTPUT_POINTS - k)
            if m > 0:
                idx = cur_only_idx[:m]
                sl = slice(k, k + m)
                self._start_lab[sl] = self._cur_lab[idx]
                self._start_sz[sl] = self._cur_sz[idx]
                self._start_col[sl] = self._cur_col[idx]

                self._end_lab[sl] = self._cur_lab[idx]
                self._end_col[sl] = self._cur_col[idx]
                self._end_sz[sl] = 0.0
                self._end_col[sl, 3] = 0.0
                k += m

        # Colors that appear: keep final position/color, fade in from zero
        if k < OUTPUT_POINTS and nxt_n > 0:
            nxt_only_idx = np.nonzero(nxt_keep)[0]
            m = min(int(nxt_only_idx.size), OUTPUT_POINTS - k)
            if m > 0:
                idx = nxt_only_idx[:m]
                sl = slice(k, k + m)
                self._start_lab[sl] = nxt_lab[idx]
                self._start_col[sl] = nxt_col[idx]
                self._start_sz[sl] = 0.0
                self._start_col[sl, 3] = 0.0

                self._end_lab[sl] = nxt_lab[idx]
                self._end_sz[sl] = nxt_sz[idx]
                self._end_col[sl] = nxt_col[idx]

    # ── Per-frame render tick ─────────────────────────────────────────────────

    def _tick(self, _event):
        now = time.perf_counter()

        # Send seek requests raised by the playbar to the reader thread.
        if self._pending_seek_idx is not None:
            target = int(np.clip(self._pending_seek_idx, 0, max(0, self._frame_limit - 1)))
            if target != self._current_frame_idx:
                self._generation += 1
                self._pending_packet = None
                self._control_q.put((target, self._generation))
                if self._audio_player is not None:
                    target_ms = int((target * 1000.0) / self._vid_fps) + int(AUDIO_VIDEO_OFFSET_MS)
                    try:
                        self._audio_player.setPosition(max(0, target_ms))
                        try:
                            self._audio_player.setPlaybackRate(1.0)
                        except Exception:
                            pass
                        if (not self._audio_started) and (not self._is_paused):
                            self._start_audio_playback()
                    except Exception:
                        pass
                self._pending_seek_idx = None
            else:
                self._pending_seek_idx = None

        # ── Present video frames on the audio clock (audio is timing master) ─
        if self._source_kind == "video":
            target_idx = None

            if (not self._is_paused) and self._audio_player is not None and self._audio_started:
                try:
                    audio_pos_ms = int(self._audio_player.position())
                    video_clock_ms = audio_pos_ms - int(AUDIO_VIDEO_OFFSET_MS)
                    target_idx = int(np.clip((video_clock_ms * self._vid_fps) / 1000.0, 0, max(0, self._frame_limit - 1)))
                except Exception:
                    target_idx = None

            # Fallback clock when audio is unavailable/not started yet.
            if (not self._is_paused) and target_idx is None and (now - self._last_frame_t) >= self._frame_interval:
                target_idx = int(np.clip(self._current_frame_idx + 1, 0, max(0, self._frame_limit - 1)))

            # While paused, still fetch one frame at the current index if none is displayed yet.
            if self._is_paused and (not self._has_frame):
                target_idx = int(np.clip(self._current_frame_idx, 0, max(0, self._frame_limit - 1)))

            if target_idx is not None:
                selected = None
                stream_ended = False

                # Consume in-order frames up to the target and keep one future frame buffered.
                steps = 0
                max_steps = 24
                while steps < max_steps:
                    if self._pending_packet is not None:
                        data = self._pending_packet
                        self._pending_packet = None
                    else:
                        try:
                            data = self._q.get_nowait()
                        except queue.Empty:
                            break

                    if data is None:
                        stream_ended = True
                        break

                    gen, idx, frame_data, preview = data
                    if gen < self._generation:
                        continue

                    self._generation = gen

                    if (not self._has_frame) or (idx <= target_idx):
                        selected = (idx, frame_data, preview)
                        steps += 1
                        continue

                    # Save first packet after target for a later tick.
                    self._pending_packet = data
                    break

                if selected is not None:
                    idx, frame_data, preview = selected
                    self._current_frame_idx = idx

                    # Start audio at first actually-presented frame to lock clocks.
                    if self._audio_player is not None and not self._audio_started:
                        if not self._is_paused:
                            self._start_audio_playback()

                    if self._seek_slider is not None and not self._seek_dragging:
                        self._ignore_seek_slider = True
                        self._seek_slider.setValue(
                            int(np.clip(self._current_frame_idx, 0, max(1, self._frame_limit - 1)))
                        )
                        self._ignore_seek_slider = False

                    lab, sz, col, ids, n = frame_data
                    self._preview_frame = preview
                    if not self._has_frame:
                        np.copyto(self._cur_lab, lab)
                        np.copyto(self._cur_sz, sz)
                        np.copyto(self._cur_col, col)
                        np.copyto(self._cur_ids, ids)
                        self._cur_n = int(n)
                        self._has_frame = True
                        self._alpha = 1.0
                    else:
                        self._prepare_transition(lab, sz, col, ids, n)
                        self._alpha = 0.0
                        self._transition_start = now

                        np.copyto(self._cur_lab, lab)
                        np.copyto(self._cur_sz, sz)
                        np.copyto(self._cur_col, col)
                        np.copyto(self._cur_ids, ids)
                        self._cur_n = int(n)

                    self._last_frame_t = now

                if stream_ended and not self._video_ended:
                    print("[INFO] Video stream ended.")
                    self._video_ended = True
                    if self._audio_player is not None:
                        try:
                            self._audio_player.stop()
                        except Exception:
                            pass

        if not self._has_frame:
            return      # still waiting for the very first frame

        # ── Time-based interpolation over one video frame interval ───────────
        if self._alpha < 1.0:
            elapsed = now - self._transition_start
            t = float(np.clip(elapsed / self._frame_interval, 0.0, 1.0))
            self._alpha = t * t * (3.0 - 2.0 * t)

            a = np.float32(self._alpha)
            for out, start, end in (
                (self._out_lab, self._start_lab, self._end_lab),
                (self._out_col, self._start_col, self._end_col),
            ):
                np.subtract(end, start, out=out)
                np.multiply(out, a, out=out)
                np.add(out, start, out=out)

            np.subtract(self._end_sz, self._start_sz, out=self._out_sz)
            np.multiply(self._out_sz, a, out=self._out_sz)
            np.add(self._out_sz, self._start_sz, out=self._out_sz)

            pos, sizes, colors = self._out_lab, self._out_sz, self._out_col
        else:
            pos, sizes, colors = self._cur_lab, self._cur_sz, self._cur_col

        # ── Upload to GPU ────────────────────────────────────────────────────
        cam_dist = max(1e-3, float(self._view.camera.distance))
        zoom_factor = (BASE_CAMERA_DISTANCE / cam_dist) ** ZOOM_SIZE_EXP
        zoom_factor = float(np.clip(zoom_factor, ZOOM_SIZE_MIN, ZOOM_SIZE_MAX))

        self._scatter.set_data(
            pos,
            size       = sizes * POINT_SCALE * zoom_factor,
            face_color = colors,
            edge_width = 0,
            symbol     = "o",
        )

        if SHOW_VIDEO_WINDOW and self._preview_frame is not None:
            if self._use_embedded_video and self._video_label is not None and QtGui is not None:
                rgb = cv2.cvtColor(self._preview_frame, cv2.COLOR_BGR2RGB)
                h, w, c = rgb.shape
                qimg = QtGui.QImage(rgb.data, w, h, c * w, QtGui.QImage.Format_RGB888)
                pix = QtGui.QPixmap.fromImage(qimg)
                self._video_label.setPixmap(
                    pix.scaled(
                        self._video_label.size(),
                        QtCore.Qt.KeepAspectRatio,
                        QtCore.Qt.SmoothTransformation,
                    )
                )
            elif not self._use_embedded_video:
                cv2.imshow(VIDEO_WINDOW_NAME, self._preview_frame)
                cv2.waitKey(1)

        self._canvas.update()

    # ── Entry point ───────────────────────────────────────────────────────────

    def run(self) -> None:
        app.run()


# ─────────────────────────────── Entry Point ─────────────────────────────────

def main() -> None:
    freeze_support()
    viz = SpectraFlowVisualizer()
    viz.run()


if __name__ == "__main__":
    main()
