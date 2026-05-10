"""Interaction and filter component methods for SpectraFlow visualizer."""

import cv2
import numpy as np

try:
    from PyQt5 import QtCore, QtWidgets
    QT_AVAILABLE = True
except ImportError:
    QtCore = None
    QtWidgets = None
    QT_AVAILABLE = False

from . import color_spaces
from .config import QUANT_BITS, OUTPUT_POINTS


class VisualizerInteractionsMixin:
    def _build_filter_panel(self):
        """Build the HSV filter strip shown below the video preview."""
        panel = QtWidgets.QWidget()
        panel.setStyleSheet("QWidget { background-color: #0d0d0d; border-top: 1px solid #1a1a1a; }")
        outer = QtWidgets.QVBoxLayout(panel)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(3)

        title_row = QtWidgets.QHBoxLayout()
        filter_check = QtWidgets.QCheckBox("Filters")
        filter_check.setChecked(False)
        filter_check.toggled.connect(self._on_filter_toggle)
        title_row.addWidget(filter_check, 0)
        title_row.addStretch(1)

        clear_sel_btn = QtWidgets.QPushButton("Clear Selection")
        clear_sel_btn.setMaximumWidth(110)
        clear_sel_btn.clicked.connect(self._clear_selection)
        title_row.addWidget(clear_sel_btn, 0)

        reset_btn = QtWidgets.QPushButton("Reset Filters")
        reset_btn.setMaximumWidth(100)
        reset_btn.clicked.connect(self._reset_filters)
        title_row.addWidget(reset_btn, 0)
        outer.addLayout(title_row)

        self._filter_sliders = {}
        for dim, lo_txt, hi_txt in (("Hue", "0°", "360°"), ("Sat", "0%", "100%"), ("Bright", "0%", "100%")):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(4)
            lbl = QtWidgets.QLabel(f"{dim}:")
            lbl.setFixedWidth(38)
            row.addWidget(lbl, 0)

            min_sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            min_sl.setRange(0, 100)
            min_sl.setValue(0)
            min_sl.setFixedHeight(14)

            max_sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            max_sl.setRange(0, 100)
            max_sl.setValue(100)
            max_sl.setFixedHeight(14)

            val_lbl = QtWidgets.QLabel(f"{lo_txt} – {hi_txt}")
            val_lbl.setFixedWidth(90)
            val_lbl.setStyleSheet("color: #888888; font-size: 10px;")

            row.addWidget(min_sl, 1)
            row.addWidget(max_sl, 1)
            row.addWidget(val_lbl, 0)
            outer.addLayout(row)

            self._filter_sliders[dim] = (min_sl, max_sl, val_lbl, lo_txt, hi_txt)

            def _make_cb(d=dim, is_min=True):
                def cb(_v):
                    self._on_filter_slider_changed(d, is_min)
                return cb

            min_sl.valueChanged.connect(_make_cb(dim, True))
            max_sl.valueChanged.connect(_make_cb(dim, False))

        return panel

    def _on_filter_toggle(self, checked: bool):
        self._filter_enabled = bool(checked)
        self._request_visual_refresh()

    def _on_filter_slider_changed(self, dim: str, is_min: bool = True):
        sliders = self._filter_sliders.get(dim)
        if sliders is None:
            return

        min_sl, max_sl, val_lbl, lo_txt, hi_txt = sliders
        lo = min_sl.value() / 100.0
        hi = max_sl.value() / 100.0

        if lo > hi:
            if is_min:
                max_sl.blockSignals(True)
                max_sl.setValue(min_sl.value())
                max_sl.blockSignals(False)
                hi = lo
            else:
                min_sl.blockSignals(True)
                min_sl.setValue(max_sl.value())
                min_sl.blockSignals(False)
                lo = hi

        if dim == "Hue":
            self._filter_hue_min, self._filter_hue_max = lo, hi
            val_lbl.setText(f"{int(lo*360)}° – {int(hi*360)}°")
        elif dim == "Sat":
            self._filter_sat_min, self._filter_sat_max = lo, hi
            val_lbl.setText(f"{int(lo*100)}% – {int(hi*100)}%")
        else:
            self._filter_val_min, self._filter_val_max = lo, hi
            val_lbl.setText(f"{int(lo*100)}% – {int(hi*100)}%")

        self._request_visual_refresh()

    def _reset_filters(self):
        self._filter_hue_min, self._filter_hue_max = 0.0, 1.0
        self._filter_sat_min, self._filter_sat_max = 0.0, 1.0
        self._filter_val_min, self._filter_val_max = 0.0, 1.0
        for _dim, (min_sl, max_sl, val_lbl, lo_txt, hi_txt) in self._filter_sliders.items():
            min_sl.blockSignals(True)
            max_sl.blockSignals(True)
            min_sl.setValue(0)
            max_sl.setValue(100)
            min_sl.blockSignals(False)
            max_sl.blockSignals(False)
            val_lbl.setText(f"{lo_txt} – {hi_txt}")
        self._request_visual_refresh()

    def _clear_selection(self):
        self._selected_rgb = None
        self._region_packed_set = None
        self._highlight_frame_cache = None
        self._highlight_cache_key = None
        if self._status_label is not None:
            self._status_label.setText("")
        self._request_visual_refresh()

    def _request_visual_refresh(self):
        """Refresh cloud/video immediately for paused video and still images."""
        self._highlight_frame_cache = None
        self._highlight_cache_key = None
        if not self._has_frame:
            self._canvas.update()
            return
        if self._is_paused or self._source_kind != "video":
            self._tick(None)
            return
        self._canvas.update()

    def _compute_display_mask(self, colors, n: int) -> np.ndarray:
        """Return bool mask[n] — True = point is visible after all filters."""
        alpha_ok = colors[:n, 3] > 1e-4
        if not (self._filter_enabled or self._region_packed_set is not None):
            return alpha_ok

        rgb_f = colors[:n, :3].astype(np.float32)

        if self._filter_enabled:
            r, g, b = rgb_f[:, 0], rgb_f[:, 1], rgb_f[:, 2]
            mx = np.maximum(np.maximum(r, g), b)
            mn = np.minimum(np.minimum(r, g), b)
            delta = mx - mn

            v = mx
            s = np.where(mx > 1e-9, delta / mx, 0.0)

            eps = 1e-9
            h = np.zeros(n, dtype=np.float32)
            dm = delta > eps
            rmx = dm & (mx == r)
            gmx = dm & (mx == g)
            bmx = dm & (mx == b)
            h[rmx] = (((g[rmx] - b[rmx]) / delta[rmx]) % 6.0) / 6.0
            h[gmx] = ((b[gmx] - r[gmx]) / delta[gmx] + 2.0) / 6.0
            h[bmx] = ((r[bmx] - g[bmx]) / delta[bmx] + 4.0) / 6.0

            hlo, hhi = self._filter_hue_min, self._filter_hue_max
            if hlo <= hhi:
                hue_ok = (h >= hlo) & (h <= hhi)
            else:
                hue_ok = (h >= hlo) | (h <= hhi)

            sat_ok = (s >= self._filter_sat_min) & (s <= self._filter_sat_max)
            val_ok = (v >= self._filter_val_min) & (v <= self._filter_val_max)
            hsv_mask = hue_ok & sat_ok & val_ok
        else:
            hsv_mask = np.ones(n, dtype=bool)

        if self._region_packed_set is not None:
            rgb_u8 = np.clip(rgb_f * 255.0, 0, 255).astype(np.uint32)
            packed = (rgb_u8[:, 0] << 16) | (rgb_u8[:, 1] << 8) | rgb_u8[:, 2]
            region_mask = np.isin(packed, np.array(list(self._region_packed_set), dtype=np.uint32))
        else:
            region_mask = np.ones(n, dtype=bool)

        return alpha_ok & hsv_mask & region_mask

    def _on_canvas_mouse_move(self, event):
        if not self._has_frame:
            return
        if hasattr(event, "buttons") and 2 in event.buttons:
            return

        sx, sy = float(event.pos[0]), float(event.pos[1])
        idx = self._find_nearest_cloud_point(sx, sy, max_dist_px=25)
        if idx is None:
            if self._status_label is not None and not self._selected_rgb is not None:
                self._status_label.setText("")
            return

        info = self._get_point_info(idx)
        if info and self._status_label is not None:
            r, g, b = info["rgb"]
            self._status_label.setText(
                f"RGB: ({r}, {g}, {b})   HEX: {info['hex']}   "
                f"OKLab: ({info['oklab'][0]:.3f}, {info['oklab'][1]:.3f}, {info['oklab'][2]:.3f})   "
                f"HSV: {info['hsv_h']}°, {info['hsv_s']}%, {info['hsv_v']}%"
            )

    def _on_canvas_mouse_press(self, event):
        if not self._has_frame:
            return
        if hasattr(event, "button") and event.button != 1:
            return

        sx, sy = float(event.pos[0]), float(event.pos[1])
        idx = self._find_nearest_cloud_point(sx, sy, max_dist_px=25)
        if idx is None:
            self._selected_rgb = None
            self._highlight_frame_cache = None
            self._highlight_cache_key = None
            self._request_visual_refresh()
            return

        info = self._get_point_info(idx)
        if info is None:
            return

        rgb = np.array(info["rgb"], dtype=np.uint8)
        self._selected_rgb = rgb
        self._highlight_frame_cache = None
        self._highlight_cache_key = None
        if self._status_label is not None:
            r, g, b_v = info["rgb"]
            self._status_label.setText(
                f"Selected: RGB ({r}, {g}, {b_v})   HEX: {info['hex']}   "
                f"OKLab: ({info['oklab'][0]:.3f}, {info['oklab'][1]:.3f}, {info['oklab'][2]:.3f})"
            )
        self._request_visual_refresh()

    def _find_nearest_cloud_point(self, screen_x: float, screen_y: float, max_dist_px: float = 25):
        """Return index into the active color array of the nearest visible point, or None."""
        if self._alpha < 1.0:
            positions = self._out_lab
            colors = self._out_col
            n = OUTPUT_POINTS
        else:
            positions = self._cur_lab
            colors = self._cur_col
            n = self._cur_n

        if n == 0:
            return None

        visible = self._compute_display_mask(colors, n)
        if not np.any(visible):
            return None

        vis_pos = positions[:n][visible]
        vis_indices = np.where(visible)[0]

        try:
            tr = self._scatter.transforms.get_transform(map_from="visual", map_to="canvas")
            mapped = tr.map(vis_pos)
            if mapped.ndim == 2 and mapped.shape[1] >= 4:
                w = mapped[:, 3:4]
                w = np.where(np.abs(w) < 1e-9, 1e-9, w)
                pts2d = mapped[:, :2] / w
            elif mapped.ndim == 2 and mapped.shape[1] >= 2:
                pts2d = mapped[:, :2]
            else:
                return None
        except Exception:
            return None

        dx = pts2d[:, 0] - screen_x
        dy = pts2d[:, 1] - screen_y
        dists = np.hypot(dx, dy)
        nearest = int(np.argmin(dists))
        if dists[nearest] > max_dist_px:
            return None
        return int(vis_indices[nearest])

    def _get_point_info(self, idx: int) -> dict:
        """Return color info dict for a point index."""
        if self._alpha < 1.0:
            colors = self._out_col
        else:
            colors = self._cur_col

        if idx >= colors.shape[0]:
            return None

        rgba = colors[idx]
        if rgba[3] < 1e-4:
            return None

        r = int(np.clip(round(rgba[0] * 255), 0, 255))
        g = int(np.clip(round(rgba[1] * 255), 0, 255))
        b = int(np.clip(round(rgba[2] * 255), 0, 255))

        rgb_norm = np.array([[rgba[0], rgba[1], rgba[2]]], dtype=np.float32)
        oklab = color_spaces.rgb_to_oklab(rgb_norm)[0]

        mx = max(rgba[0], rgba[1], rgba[2])
        mn = min(rgba[0], rgba[1], rgba[2])
        delta = mx - mn
        hsv_v = int(round(mx * 100))
        hsv_s = int(round((delta / mx * 100) if mx > 1e-9 else 0))
        if delta < 1e-9:
            hsv_h = 0
        elif mx == rgba[0]:
            hsv_h = int(round((((rgba[1] - rgba[2]) / delta) % 6.0) * 60))
        elif mx == rgba[1]:
            hsv_h = int(round(((rgba[2] - rgba[0]) / delta + 2.0) * 60))
        else:
            hsv_h = int(round(((rgba[0] - rgba[1]) / delta + 4.0) * 60))

        return {
            "rgb": [r, g, b],
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "oklab": [float(oklab[0]), float(oklab[1]), float(oklab[2])],
            "hsv_h": hsv_h,
            "hsv_s": hsv_s,
            "hsv_v": hsv_v,
        }

    def _compute_highlight_frame(self):
        """Return a BGR frame copy with selected-color pixels tinted orange."""
        frame = self._preview_frame
        if frame is None or self._selected_rgb is None:
            return None

        sel = self._selected_rgb.astype(np.uint32)
        shift = 8 - QUANT_BITS
        sel_packed = ((sel[0] >> shift) << (2 * QUANT_BITS)) | ((sel[1] >> shift) << QUANT_BITS) | (sel[2] >> shift)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pixels = rgb_frame.reshape(-1, 3).astype(np.uint32)
        q = pixels >> shift
        packed = (q[:, 0] << (2 * QUANT_BITS)) | (q[:, 1] << QUANT_BITS) | q[:, 2]
        mask = (packed == sel_packed).reshape(frame.shape[:2])

        if not np.any(mask):
            return frame

        out = frame.astype(np.float32)
        tint = np.array([0.0, 140.0, 255.0], dtype=np.float32)
        out[mask] = out[mask] * 0.35 + tint * 0.65
        return np.clip(out, 0, 255).astype(np.uint8)

    def _label_to_frame_coords(self, lx: int, ly: int):
        """Map video-label pixel position to preview-frame pixel position."""
        if self._preview_frame is None or self._video_label is None:
            return None, None

        lw = self._video_label.width()
        lh = self._video_label.height()
        fw = self._preview_frame.shape[1]
        fh = self._preview_frame.shape[0]
        scale = min(lw / fw, lh / fh)
        rw = int(fw * scale)
        rh = int(fh * scale)
        x_off = (lw - rw) // 2
        y_off = (lh - rh) // 2
        fx = (lx - x_off) / scale
        fy = (ly - y_off) / scale
        if fx < 0 or fy < 0 or fx >= fw or fy >= fh:
            return None, None
        return int(fx), int(fy)

    def _on_video_mouse_press(self, event):
        if not QT_AVAILABLE or QtCore is None or QtWidgets is None:
            return
        if event.button() != QtCore.Qt.LeftButton:
            return
        self._video_select_start = event.pos()
        if self._rubber_band is None:
            self._rubber_band = QtWidgets.QRubberBand(
                QtWidgets.QRubberBand.Rectangle, self._video_label
            )
        self._rubber_band.setGeometry(QtCore.QRect(self._video_select_start, QtCore.QSize()))
        self._rubber_band.show()

    def _on_video_mouse_move(self, event):
        if self._video_select_start is None or self._rubber_band is None:
            return
        self._rubber_band.setGeometry(
            QtCore.QRect(self._video_select_start, event.pos()).normalized()
        )

    def _on_video_mouse_release(self, event):
        if not QT_AVAILABLE or QtCore is None:
            return

        start = self._video_select_start
        self._video_select_start = None
        if self._rubber_band is not None:
            self._rubber_band.hide()
        if start is None:
            return

        end = event.pos()
        dx = abs(end.x() - start.x())
        dy = abs(end.y() - start.y())

        if dx < 5 and dy < 5:
            self._region_packed_set = None
            self._request_visual_refresh()
            return

        x1, y1 = min(start.x(), end.x()), min(start.y(), end.y())
        x2, y2 = max(start.x(), end.x()), max(start.y(), end.y())
        fx1, fy1 = self._label_to_frame_coords(x1, y1)
        fx2, fy2 = self._label_to_frame_coords(x2, y2)
        if fx1 is None or fx2 is None:
            return
        self._apply_region_selection(fx1, fy1, fx2, fy2)

    def _apply_region_selection(self, fx1: int, fy1: int, fx2: int, fy2: int):
        """Extract quantized unique colors from a frame region and use as cloud filter."""
        if self._preview_frame is None:
            return

        h, w = self._preview_frame.shape[:2]
        x1, y1 = max(0, fx1), max(0, fy1)
        x2, y2 = min(w, fx2), min(h, fy2)
        if x1 >= x2 or y1 >= y2:
            return

        region_bgr = self._preview_frame[y1:y2, x1:x2]
        region_rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
        pixels = region_rgb.reshape(-1, 3).astype(np.uint32)
        shift = 8 - QUANT_BITS
        q = pixels >> shift
        packed = (q[:, 0] << (2 * QUANT_BITS)) | (q[:, 1] << QUANT_BITS) | q[:, 2]
        unique_colors = frozenset(np.unique(packed).tolist())
        self._region_packed_set = unique_colors

        if self._status_label is not None:
            self._status_label.setText(
                f"Region: {len(unique_colors)} colors isolated — click video to clear"
            )
        self._request_visual_refresh()
