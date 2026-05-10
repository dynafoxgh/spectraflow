"""SpectraFlow 3D color cloud visualizer."""

import hashlib
import os
import sys
import time
import threading
import queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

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

from .config import (
    MAX_POINTS, OUTPUT_POINTS, QUEUE_DEPTH, NUM_WORKERS,
    RENDER_FPS, POINT_SCALE, MIN_DOT_SIZE, MAX_DOT_SIZE, DOT_ALPHA,
    CANVAS_SIZE, BASE_CAMERA_DISTANCE, ZOOM_SIZE_EXP, ZOOM_SIZE_MIN, ZOOM_SIZE_MAX,
    SHOW_VIDEO_WINDOW, VIDEO_WINDOW_NAME, VIDEO_PREVIEW_MAX_WIDTH,
    EMBED_VIDEO_IN_CLOUD_WINDOW, SHOW_CLOUD_PLAYBAR, ENABLE_VIDEO_AUDIO,
    AUDIO_VOLUME, AUDIO_VIDEO_OFFSET_MS, SHOW_GHOST_BOUNDS, GHOST_BOUNDS_COLOR,
    GHOST_BOUNDS_WIDTH, SHOW_TRANSPARENT_BOUNDS_BOX, TRANSPARENT_BOUNDS_BOX_COLOR,
    DEFAULT_COLOR_SPACE, COLOR_SPACE_OPTIONS, MAX_FRAMES
)
from .frame_processor import process_frame
from .video_reader import reader, probe_video_metadata
from .audio_handler import configure_audio_player, start_audio_playback, get_audio_tracks
from .geometry import build_space_overlay_geometry
from .visualizer_palette import VisualizerPaletteMixin
from .visualizer_interactions import VisualizerInteractionsMixin


# ── Video-label mouse event filter ───────────────────────────────────────────
if QT_AVAILABLE and QtCore is not None:
    class _VideoLabelEventFilter(QtCore.QObject):
        """Captures mouse events on the video preview label for region selection."""
        def __init__(self, visualizer):
            super().__init__()
            self._vis = visualizer

        def eventFilter(self, obj, event):
            t = event.type()
            if t == QtCore.QEvent.MouseButtonPress:
                self._vis._on_video_mouse_press(event)
            elif t == QtCore.QEvent.MouseMove:
                self._vis._on_video_mouse_move(event)
            elif t == QtCore.QEvent.MouseButtonRelease:
                self._vis._on_video_mouse_release(event)
            return False
else:
    _VideoLabelEventFilter = None


def get_app_root() -> Path:
    """Return the app directory for source runs and frozen executables."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_ROOT = get_app_root()


class SpectraFlowVisualizer(VisualizerPaletteMixin, VisualizerInteractionsMixin):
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
        self._app_root = str(APP_ROOT)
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
        self._audio_tracks = []
        self._selected_audio_track = 0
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
        self._audio_track_combo = None
        self._play_icon = None
        self._pause_icon = None
        self._video_label = None
        self._use_embedded_video = bool(SHOW_VIDEO_WINDOW and EMBED_VIDEO_IN_CLOUD_WINDOW and QT_AVAILABLE)

        # ── Interaction & filter state ────────────────────────────────────────
        self._filter_enabled = False
        self._filter_hue_min = 0.0
        self._filter_hue_max = 1.0
        self._filter_sat_min = 0.0
        self._filter_sat_max = 1.0
        self._filter_val_min = 0.0
        self._filter_val_max = 1.0
        self._selected_rgb = None           # uint8 ndarray [R,G,B] of clicked cloud point
        self._region_packed_set = None      # frozenset of uint32 quantized colors from region
        self._highlight_frame_cache = None  # BGR frame with highlight overlay baked in
        self._highlight_cache_key = None    # (frame_idx, tuple(rgb)) for cache invalidation
        self._status_label = None
        self._video_event_filter = None     # Holds reference to prevent GC
        self._rubber_band = None
        self._video_select_start = None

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

        self._ghost_box = None
        self._transparent_bounds_box = None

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
            self._video_label.setMouseTracking(True)
            right_l.addWidget(self._video_label, 1)

            # ── Filter panel ─────────────────────────────────────────────────
            filter_panel = self._build_filter_panel()
            right_l.addWidget(filter_panel, 0)

            # Install region-selection event filter on video label
            if _VideoLabelEventFilter is not None:
                self._video_event_filter = _VideoLabelEventFilter(self)
                self._video_label.installEventFilter(self._video_event_filter)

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
            self._play_pause_button = QtWidgets.QPushButton()
            self._play_pause_button.clicked.connect(self._on_play_pause_clicked)
            self._play_pause_button.setFixedSize(40, 40)
            self._play_pause_button.setEnabled(False)
            self._play_pause_button.setToolTip("Play (Space)")
            # Create simple icons using unicode
            play_icon = QtGui.QIcon()
            pause_icon = QtGui.QIcon()
            # Create small pixmaps with play/pause symbols
            play_pixmap = QtGui.QPixmap(24, 24)
            play_pixmap.fill(QtCore.Qt.transparent)
            play_painter = QtGui.QPainter(play_pixmap)
            play_painter.setPen(QtCore.Qt.NoPen)
            play_painter.setBrush(QtGui.QColor("#d6d6d6"))
            play_painter.drawPolygon([QtCore.QPoint(6, 4), QtCore.QPoint(6, 20), QtCore.QPoint(18, 12)])
            play_painter.end()
            play_icon.addPixmap(play_pixmap)
            self._play_icon = play_icon
            
            pause_pixmap = QtGui.QPixmap(24, 24)
            pause_pixmap.fill(QtCore.Qt.transparent)
            pause_painter = QtGui.QPainter(pause_pixmap)
            pause_painter.setPen(QtCore.Qt.NoPen)
            pause_painter.setBrush(QtGui.QColor("#d6d6d6"))
            pause_painter.drawRect(6, 4, 4, 16)
            pause_painter.drawRect(14, 4, 4, 16)
            pause_painter.end()
            pause_icon.addPixmap(pause_pixmap)
            self._pause_icon = pause_icon
            
            self._play_pause_button.setIcon(play_icon)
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

            self._status_label = QtWidgets.QLabel("")
            self._status_label.setStyleSheet(
                "QLabel { color: #888888; font-size: 10px; padding: 2px 6px; border-top: 1px solid #1a1a1a; }"
            )
            self._status_label.setFixedHeight(22)
            layout.addWidget(self._status_label, 0)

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

        # Build overlays after the canvas/widget is shown so blend state is
        # initialized consistently from startup (not only after source reloads).
        self._rebuild_space_overlays()
        try:
            # Force one immediate refresh so startup blend state matches post-load state.
            self._canvas.update()
            app.process_events()
        except Exception:
            pass

        # ── Current frame buffers (latest decoded frame) ─────────────────────
        def _z3(): return np.zeros((MAX_POINTS, 3), dtype=np.float32)
        def _z1(): return np.zeros(MAX_POINTS,      dtype=np.float32)
        def _z4(): return np.zeros((MAX_POINTS, 4), dtype=np.float32)

        self._cur_lab = _z3(); self._cur_sz = _z1(); self._cur_col = _z4()
        self._cur_ids = np.zeros(MAX_POINTS, dtype=np.uint32)
        self._cur_n = 0

        # Pre-allocated display buffer — used to apply filter masks without
        # corrupting the lerp buffers (_start_col / _end_col / _out_col).
        self._disp_col = np.zeros((OUTPUT_POINTS, 4), dtype=np.float32)
        self._disp_sz = np.zeros(OUTPUT_POINTS, dtype=np.float32)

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
        self._canvas.events.mouse_move.connect(self._on_canvas_mouse_move)
        self._canvas.events.mouse_press.connect(self._on_canvas_mouse_press)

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
        export_menu = menu_bar.addMenu("Export")
        settings_menu = menu_bar.addMenu("Settings")
        color_menu = menu_bar.addMenu("Color Space")
        audio_menu = menu_bar.addMenu("Audio")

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

        # Audio menu with track selector
        audio_track_label = QtWidgets.QLabel("Audio Track: ")
        audio_track_label.setStyleSheet("color: #d8d8d8; padding: 0px 4px;")
        self._audio_track_combo = QtWidgets.QComboBox()
        self._audio_track_combo.setFixedWidth(220)
        self._audio_track_combo.currentIndexChanged.connect(self._on_audio_track_changed)
        self._audio_track_combo.setEnabled(False)
        self._audio_track_combo.setStyleSheet(
            "QComboBox { color: #d8d8d8; background-color: #1f1f1f; border: 1px solid #2b2b2b; "
            "border-radius: 3px; padding: 3px; } "
            "QComboBox::drop-down { border: none; } "
            "QComboBox::down-arrow { image: none; }"
        )
        
        audio_track_widget = QtWidgets.QWidget()
        audio_track_layout = QtWidgets.QHBoxLayout(audio_track_widget)
        audio_track_layout.setContentsMargins(0, 0, 0, 0)
        audio_track_layout.addWidget(audio_track_label, 0)
        audio_track_layout.addWidget(self._audio_track_combo, 0)
        audio_track_layout.addStretch(1)
        
        audio_action = QtWidgets.QWidgetAction(audio_menu)
        audio_action.setDefaultWidget(audio_track_widget)
        audio_menu.addAction(audio_action)

        export_palette_action = QtWidgets.QAction("Export Palette...", self._qt_window)
        export_palette_action.setShortcut("Ctrl+E")
        export_palette_action.triggered.connect(self._open_export_palette_dialog)
        export_menu.addAction(export_palette_action)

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

    def _apply_visual_draw_order(self):
        """Keep overlays behind the point cloud regardless of rebuild timing."""
        if self._ghost_box is not None:
            self._ghost_box.order = -20
        if self._transparent_bounds_box is not None:
            self._transparent_bounds_box.order = -10
        if getattr(self, "_scatter", None) is not None:
            self._scatter.order = 10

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
        self._apply_visual_draw_order()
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
            self._play_pause_button.setToolTip("Loading...")
            return
        enabled = self._source_kind == "video"
        self._play_pause_button.setEnabled(enabled)
        if not enabled:
            self._play_pause_button.setIcon(self._play_icon)
            self._play_pause_button.setToolTip("Play (Space)")
            return
        if self._is_paused:
            self._play_pause_button.setIcon(self._play_icon)
            self._play_pause_button.setToolTip("Play (Space)")
        else:
            self._play_pause_button.setIcon(self._pause_icon)
            self._play_pause_button.setToolTip("Pause (Space)")

    def _start_audio_playback(self):
        if self._audio_player is None:
            return
        frame_idx = self._current_frame_idx if self._has_frame else 0
        if start_audio_playback(self._audio_player, frame_idx, self._vid_fps):
            self._audio_started = True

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
            target=reader,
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

    def _load_video_source(self, video_path: str, start_frame: int = 0, start_paused: bool = False) -> bool:
        video_path = os.path.abspath(video_path)
        meta = probe_video_metadata(video_path, MAX_FRAMES)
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

    def _configure_audio_for_video(self, video_path: str):
        if self._audio_player is None:
            return
        try:
            volume = int(np.clip(AUDIO_VOLUME, 0, 100))
            if self._volume_slider is not None:
                volume = int(np.clip(self._volume_slider.value(), 0, 100))
            else:
                try:
                    volume = int(np.clip(self._audio_player.volume(), 0, 100))
                except Exception:
                    pass

            # Detect available audio tracks
            self._audio_tracks = get_audio_tracks(video_path)
            
            # Update combo box
            if self._audio_track_combo is not None:
                self._audio_track_combo.blockSignals(True)
                self._audio_track_combo.clear()
                
                if self._audio_tracks:
                    for track in self._audio_tracks:
                        self._audio_track_combo.addItem(track['display_name'], userData=track['index'])
                    self._audio_track_combo.setEnabled(True)
                    self._audio_track_combo.setCurrentIndex(self._selected_audio_track)
                else:
                    self._audio_track_combo.addItem("(No audio)")
                    self._audio_track_combo.setEnabled(False)
                
                self._audio_track_combo.blockSignals(False)
            
            # Configure player with selected track
            track_index = self._selected_audio_track if self._audio_tracks else 0
            self._audio_source_path = configure_audio_player(
                self._audio_player, video_path, volume, track_index
            ) or ""
            self._audio_started = False
            
            if self._audio_tracks:
                print(f"[INFO] Found {len(self._audio_tracks)} audio track(s)")
        except Exception as exc:
            print(f"[WARN] Audio configuration failed: {exc}", file=sys.stderr)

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
        verts, edges, _faces = build_space_overlay_geometry(self._color_space)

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
        verts, _edges, faces = build_space_overlay_geometry(self._color_space)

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

    def _on_audio_track_changed(self, index: int):
        """Handle audio track selection change."""
        if index < 0 or index >= len(self._audio_tracks):
            return
        
        self._selected_audio_track = index
        track_info = self._audio_tracks[index]
        print(f"[INFO] Selected audio track: {track_info['display_name']}")
        
        # Reload audio configuration with new track if video is loaded
        if self._source_kind == "video" and self._source_path and self._audio_player is not None:
            try:
                self._configure_audio_for_video(self._source_path)
                # Resume playback if it was playing
                if self._audio_started and not self._is_paused:
                    try:
                        self._audio_player.play()
                    except Exception:
                        pass
            except Exception as exc:
                print(f"[WARN] Failed to switch audio track: {exc}", file=sys.stderr)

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

        # ── Apply filter / region / highlight masks ───────────────────────────
        needs_mask = (
            self._filter_enabled
            or self._region_packed_set is not None
        )
        if needs_mask:
            n_pts = pos.shape[0]
            mask = self._compute_display_mask(colors, n_pts)
            # Write masked colors/sizes into pre-allocated display buffers so
            # filtered-out dots do not participate in rasterization at all.
            disp = self._disp_col
            disp_sz = self._disp_sz
            np.copyto(disp[:n_pts], colors[:n_pts])
            np.copyto(disp_sz[:n_pts], sizes[:n_pts])
            disp[:n_pts, 3] = np.where(mask, colors[:n_pts, 3], 0.0)
            disp_sz[:n_pts] = np.where(mask, sizes[:n_pts], 0.0)
            display_colors = disp[:n_pts]
            display_sizes = disp_sz[:n_pts]
        else:
            display_colors = colors
            display_sizes = sizes

        # ── Upload to GPU ────────────────────────────────────────────────────
        cam_dist = max(1e-3, float(self._view.camera.distance))
        zoom_factor = (BASE_CAMERA_DISTANCE / cam_dist) ** ZOOM_SIZE_EXP
        zoom_factor = float(np.clip(zoom_factor, ZOOM_SIZE_MIN, ZOOM_SIZE_MAX))

        self._scatter.set_data(
            pos,
            size       = display_sizes * POINT_SCALE * zoom_factor,
            face_color = display_colors,
            edge_width = 0,
            symbol     = "o",
        )

        if SHOW_VIDEO_WINDOW and self._preview_frame is not None:
            if self._use_embedded_video and self._video_label is not None and QtGui is not None:
                # Build highlight frame when selected color changes or frame changes
                if self._selected_rgb is not None:
                    cache_key = (self._current_frame_idx, tuple(self._selected_rgb.tolist()))
                    if self._highlight_cache_key != cache_key:
                        self._highlight_frame_cache = self._compute_highlight_frame()
                        self._highlight_cache_key = cache_key
                    frame_to_show = self._highlight_frame_cache if self._highlight_frame_cache is not None else self._preview_frame
                else:
                    self._highlight_frame_cache = None
                    self._highlight_cache_key = None
                    frame_to_show = self._preview_frame

                rgb = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGB)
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
