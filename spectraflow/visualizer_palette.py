"""Palette export component methods for SpectraFlow visualizer."""

import json
import os

import numpy as np

try:
    from PyQt5 import QtCore, QtWidgets, QtGui
except ImportError:
    QtCore = None
    QtWidgets = None
    QtGui = None

from . import color_spaces


class VisualizerPaletteMixin:
    def _get_palette_from_current_frame(self, max_colors: int = 12, randomize: bool = False):
        """Return diverse RGB palette for the current rendered frame, sorted by hue."""
        max_colors = int(np.clip(max_colors, 2, 64))
        if not self._has_frame:
            return []

        if self._alpha < 1.0:
            colors = self._out_col
            sizes = self._out_sz
        else:
            colors = self._cur_col
            sizes = self._cur_sz

        rgba = np.asarray(colors, dtype=np.float32)
        if rgba.ndim != 2 or rgba.shape[1] < 4:
            return []

        weights = np.asarray(sizes, dtype=np.float32).reshape(-1)
        if weights.shape[0] != rgba.shape[0]:
            return []

        alpha = rgba[:, 3]
        mask = np.isfinite(weights) & (weights > 1e-6) & np.isfinite(alpha) & (alpha > 1e-4)
        if np.any(mask):
            mask &= self._compute_display_mask(rgba, rgba.shape[0])
        if not np.any(mask):
            return []

        rgb_u8 = np.clip(np.rint(rgba[mask, :3] * 255.0), 0, 255).astype(np.uint8)
        w = weights[mask].astype(np.float64)

        if rgb_u8.size == 0:
            return []

        packed = (
            (rgb_u8[:, 0].astype(np.uint32) << 16)
            | (rgb_u8[:, 1].astype(np.uint32) << 8)
            | rgb_u8[:, 2].astype(np.uint32)
        )

        uniq, inv = np.unique(packed, return_inverse=True)
        agg = np.zeros(uniq.shape[0], dtype=np.float64)
        np.add.at(agg, inv, w)

        rgb_candidates = np.zeros((uniq.shape[0], 3), dtype=np.uint8)
        for i, val in enumerate(uniq):
            rgb_candidates[i, 0] = (val >> 16) & 0xFF
            rgb_candidates[i, 1] = (val >> 8) & 0xFF
            rgb_candidates[i, 2] = val & 0xFF

        top = self._greedy_diverse_selection(rgb_candidates, agg, max_colors, randomize=randomize)

        palette = []
        total = float(np.sum(agg[top]))
        if total <= 0.0:
            total = 1.0

        for idx in top:
            val = int(uniq[idx])
            r = (val >> 16) & 0xFF
            g = (val >> 8) & 0xFF
            b = val & 0xFF
            weight = float(agg[idx])
            palette.append({
                "rgb": [r, g, b],
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "weight": weight,
                "ratio": weight / total,
            })

        palette.sort(key=lambda item: self._get_hue_angle(item["rgb"]))

        return palette

    def _greedy_diverse_selection(self, rgb_candidates, weights, max_count, randomize=False):
        """Greedy selection: pick most diverse colors using perceptual OKLab distance, weighted by frequency.
        If randomize=True, add noise to distances for stochastic selection."""
        max_count = min(int(max_count), rgb_candidates.shape[0])
        if max_count <= 0:
            return np.array([], dtype=np.int32)

        rgb_norm = rgb_candidates.astype(np.float32) / 255.0
        oklab = color_spaces.rgb_to_oklab(rgb_norm)

        selected = []
        remaining = set(range(rgb_candidates.shape[0]))

        if remaining:
            best_idx = int(np.argmax(weights))
            selected.append(best_idx)
            remaining.discard(best_idx)

        while len(selected) < max_count and remaining:
            selected_lab = oklab[selected].astype(np.float32)
            remaining_indices = list(remaining)
            remaining_lab = oklab[remaining_indices].astype(np.float32)

            min_dist = np.min(np.linalg.norm(remaining_lab[:, None, :] - selected_lab[None, :, :], axis=2), axis=1)

            if randomize:
                noise = np.random.normal(0.0, 0.1 * np.mean(min_dist), min_dist.shape)
                min_dist = min_dist + noise

            best_local_idx = int(np.argmax(min_dist))
            best_idx = remaining_indices[best_local_idx]
            selected.append(best_idx)
            remaining.discard(best_idx)

        return np.array(selected, dtype=np.int32)

    def _get_hue_angle(self, rgb):
        """Compute HSV hue angle (0-360) for RGB color for sorting."""
        r = float(rgb[0]) / 255.0
        g = float(rgb[1]) / 255.0
        b = float(rgb[2]) / 255.0

        mx = max(r, g, b)
        mn = min(r, g, b)
        delta = mx - mn

        if delta < 1e-9:
            return 0.0

        if mx == r:
            h = (((g - b) / delta) % 6.0) / 6.0
        elif mx == g:
            h = ((b - r) / delta + 2.0) / 6.0
        else:
            h = ((r - g) / delta + 4.0) / 6.0

        return float(h * 360.0)

    def _build_palette_preview_pixmap(self, palette, width: int = 420, height: int = 64):
        """Create a swatch strip preview pixmap for a palette."""
        width = max(120, int(width))
        height = max(24, int(height))
        pix = QtGui.QPixmap(width, height)
        pix.fill(QtGui.QColor("#101010"))

        if not palette:
            return pix

        painter = QtGui.QPainter(pix)
        try:
            total = sum(max(0.0, float(p.get("ratio", 0.0))) for p in palette)
            if total <= 1e-9:
                total = float(len(palette))

            x = 0
            for i, item in enumerate(palette):
                rgb = item.get("rgb", [0, 0, 0])
                frac = float(item.get("ratio", 0.0))
                if frac <= 0.0:
                    frac = 1.0 / float(len(palette))

                if i == len(palette) - 1:
                    w = width - x
                else:
                    w = max(1, int(round((frac / total) * width)))

                color = QtGui.QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
                painter.fillRect(x, 0, w, height, color)
                x += w
        finally:
            painter.end()

        return pix

    def _save_palette_preview_image(self, palette):
        if QtWidgets is None or QtGui is None:
            return
        if not palette:
            QtWidgets.QMessageBox.information(self._qt_window, "No palette", "No colors available to export.")
            return

        default_name = "palette_preview.png"
        base_dir = self._app_root
        if self._source_path:
            base_dir = os.path.dirname(self._source_path)
            stem = os.path.splitext(os.path.basename(self._source_path))[0]
            default_name = f"{stem}_palette.png"

        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self._qt_window,
            "Save Palette Preview",
            os.path.join(base_dir, default_name),
            "PNG Image (*.png)",
        )
        if not save_path:
            return

        pix = self._build_palette_preview_pixmap(palette, width=960, height=120)
        if not pix.save(save_path, "PNG"):
            QtWidgets.QMessageBox.warning(self._qt_window, "Export failed", "Failed to save palette preview image.")
            return
        QtWidgets.QMessageBox.information(self._qt_window, "Palette saved", f"Saved preview to:\n{save_path}")

    def _save_palette_json(self, palette):
        if QtWidgets is None:
            return
        if not palette:
            QtWidgets.QMessageBox.information(self._qt_window, "No palette", "No colors available to export.")
            return

        default_name = "palette.json"
        base_dir = self._app_root
        source_name = ""
        if self._source_path:
            base_dir = os.path.dirname(self._source_path)
            source_name = os.path.basename(self._source_path)
            stem = os.path.splitext(source_name)[0]
            default_name = f"{stem}_palette.json"

        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self._qt_window,
            "Save Palette JSON",
            os.path.join(base_dir, default_name),
            "JSON Files (*.json)",
        )
        if not save_path:
            return

        payload = {
            "source": source_name,
            "color_space": self._color_space,
            "frame_index": int(self._current_frame_idx),
            "palette": palette,
        }

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self._qt_window, "Export failed", f"Failed to save palette JSON:\n{exc}")
            return

        QtWidgets.QMessageBox.information(self._qt_window, "Palette saved", f"Saved palette JSON to:\n{save_path}")

    def _open_export_palette_dialog(self):
        if QtWidgets is None or QtGui is None:
            return
        if not self._has_frame:
            QtWidgets.QMessageBox.information(
                self._qt_window,
                "No frame available",
                "Load a video/image and wait for a rendered frame before exporting a palette.",
            )
            return

        dialog = QtWidgets.QDialog(self._qt_window)
        dialog.setWindowTitle("Export Palette")
        dialog.setMinimumWidth(520)

        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(QtWidgets.QLabel("Colors:"), 0)
        count_spin = QtWidgets.QSpinBox()
        count_spin.setRange(2, 64)
        count_spin.setValue(12)
        top_row.addWidget(count_spin, 0)
        regenerate_btn = QtWidgets.QPushButton("Regenerate")
        regenerate_btn.setMaximumWidth(120)
        top_row.addWidget(regenerate_btn, 0)
        top_row.addStretch(1)
        layout.addLayout(top_row)

        preview_label = QtWidgets.QLabel()
        preview_label.setFixedHeight(70)
        preview_label.setAlignment(QtCore.Qt.AlignCenter)
        preview_label.setStyleSheet("QLabel { border: 1px solid #2b2b2b; background: #101010; }")
        layout.addWidget(preview_label)

        text_preview = QtWidgets.QPlainTextEdit()
        text_preview.setReadOnly(True)
        text_preview.setFixedHeight(120)
        layout.addWidget(text_preview)

        button_row = QtWidgets.QHBoxLayout()
        save_png_btn = QtWidgets.QPushButton("Save Preview PNG...")
        save_json_btn = QtWidgets.QPushButton("Save Palette JSON...")
        close_btn = QtWidgets.QPushButton("Close")
        button_row.addWidget(save_png_btn)
        button_row.addWidget(save_json_btn)
        button_row.addStretch(1)
        button_row.addWidget(close_btn)
        layout.addLayout(button_row)

        state = {"palette": []}

        def refresh_preview(randomize_for_regen=False):
            palette = self._get_palette_from_current_frame(count_spin.value(), randomize=randomize_for_regen)
            state["palette"] = palette
            pix = self._build_palette_preview_pixmap(palette)
            preview_label.setPixmap(pix)

            lines = []
            for i, item in enumerate(palette, 1):
                pct = 100.0 * float(item.get("ratio", 0.0))
                lines.append(f"{i:02d}. {item['hex']}  ({item['rgb'][0]}, {item['rgb'][1]}, {item['rgb'][2]})  {pct:5.2f}%")
            text_preview.setPlainText("\n".join(lines) if lines else "No colors available.")

        count_spin.valueChanged.connect(lambda _v: refresh_preview(randomize_for_regen=False))
        regenerate_btn.clicked.connect(lambda: refresh_preview(randomize_for_regen=True))
        save_png_btn.clicked.connect(lambda: self._save_palette_preview_image(state["palette"]))
        save_json_btn.clicked.connect(lambda: self._save_palette_json(state["palette"]))
        close_btn.clicked.connect(dialog.accept)

        refresh_preview()
        dialog.exec_()
