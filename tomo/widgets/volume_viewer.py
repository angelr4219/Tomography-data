"""
volume_viewer.py — 3-D volume display for tomography data.

Tabs
----
Projection   : single angle frame, slider to scrub through angles
Sinogram     : horizontal slice through all angles (shape: angles × width)
              slider to move the slice row up/down
0° / 180°   : side-by-side comparison used to estimate the
              Centre-of-Rotation (COR) offset

The volume is assumed to have shape  (n_angles, height, width).
"""

import numpy as np

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
    QPushButton, QTabWidget, QSizePolicy, QComboBox, QGroupBox,
)
from PyQt5.QtCore import Qt


# ── small helpers ─────────────────────────────────────────────────────────────

def _make_canvas(parent=None, figsize=(6, 4)):
    fig    = Figure(figsize=figsize, dpi=100, tight_layout=True)
    canvas = FigureCanvas(fig)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    nav    = NavToolbar(canvas, parent)
    return fig, canvas, nav


def _norm8(arr: np.ndarray) -> np.ndarray:
    """Normalise to uint8 for display (handles NaN / inf)."""
    a = arr.astype(float)
    lo, hi = np.nanpercentile(a, 1), np.nanpercentile(a, 99)
    if hi == lo:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _estimate_cor(proj0: np.ndarray, proj180: np.ndarray) -> tuple[float, float]:
    """
    Estimate the Centre-of-Rotation offset (in pixels) from the 0° and 180°
    projections.

    Strategy
    --------
    The 180° projection, when flipped horizontally, should look like the 0°
    projection.  Any remaining shift equals  2 × COR_offset.

    Returns (cor, shift_px) where cor is measured from the left edge.
    """
    p0  = proj0.astype(float)
    p1  = np.fliplr(proj180.astype(float))

    # Collapse to 1-D by summing rows (robust to noise)
    r0  = np.sum(p0,  axis=0)
    r1  = np.sum(p1,  axis=0)

    n   = len(r0)
    # FFT cross-correlation
    F0  = np.fft.rfft(r0, n=2 * n)
    F1  = np.fft.rfft(r1, n=2 * n)
    cc  = np.fft.irfft(F0 * np.conj(F1))

    shift = int(np.argmax(cc[:n]))
    if shift > n // 2:
        shift -= n                 # wrap to negative

    cor = n / 2 - shift / 2       # COR from left edge
    return float(cor), float(shift)


# ── VolumeViewer ──────────────────────────────────────────────────────────────

class VolumeViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._volume: np.ndarray | None = None
        self._cmap   = "gray"
        self._build_ui()

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        # Info bar
        self._info_label = QLabel("No volume loaded")
        root.addWidget(self._info_label)

        # Colour-map selector
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Colormap:"))
        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(["gray", "viridis", "inferno", "plasma",
                                   "magma", "RdBu_r", "turbo"])
        self._cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        ctrl.addWidget(self._cmap_combo)
        ctrl.addStretch()
        root.addLayout(ctrl)

        # Tabs
        self._tabs = QTabWidget()
        root.addWidget(self._tabs, stretch=1)

        self._tabs.addTab(self._build_projection_tab(), "Projection")
        self._tabs.addTab(self._build_sinogram_tab(),   "Sinogram")
        self._tabs.addTab(self._build_comparison_tab(), "0° / 180°")

        self._tabs.currentChanged.connect(self._on_tab_changed)

    # ── Projection tab ───────────────────────────────────────────────────────

    def _build_projection_tab(self):
        w      = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        self._proj_fig, self._proj_canvas, self._proj_nav = _make_canvas(w)
        self._proj_ax  = self._proj_fig.add_subplot(111)
        self._proj_im  = None

        layout.addWidget(self._proj_nav)
        layout.addWidget(self._proj_canvas, stretch=1)

        # Slider row
        sl_row = QHBoxLayout()
        self._proj_label  = QLabel("Angle: 0 / —")
        self._proj_slider = QSlider(Qt.Horizontal)
        self._proj_slider.setMinimum(0)
        self._proj_slider.setValue(0)
        self._proj_slider.valueChanged.connect(self._update_projection)
        sl_row.addWidget(QLabel("◀"))
        sl_row.addWidget(self._proj_slider, stretch=1)
        sl_row.addWidget(QLabel("▶"))
        sl_row.addWidget(self._proj_label)
        layout.addLayout(sl_row)

        return w

    # ── Sinogram tab ─────────────────────────────────────────────────────────

    def _build_sinogram_tab(self):
        w      = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        self._sino_fig, self._sino_canvas, self._sino_nav = _make_canvas(w)
        self._sino_ax  = self._sino_fig.add_subplot(111)
        self._sino_im  = None

        layout.addWidget(self._sino_nav)
        layout.addWidget(self._sino_canvas, stretch=1)

        sl_row = QHBoxLayout()
        self._sino_label  = QLabel("Row: 0 / —")
        self._sino_slider = QSlider(Qt.Horizontal)
        self._sino_slider.setMinimum(0)
        self._sino_slider.setValue(0)
        self._sino_slider.valueChanged.connect(self._update_sinogram)
        sl_row.addWidget(QLabel("Top"))
        sl_row.addWidget(self._sino_slider, stretch=1)
        sl_row.addWidget(QLabel("Bot"))
        sl_row.addWidget(self._sino_label)
        layout.addLayout(sl_row)

        return w

    # ── 0°/180° comparison tab ───────────────────────────────────────────────

    def _build_comparison_tab(self):
        w      = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        # COR result box
        cor_box = QGroupBox("Centre-of-Rotation Estimate")
        cor_lay = QHBoxLayout(cor_box)
        self._cor_result = QLabel("—  (load a volume first)")
        self._cor_result.setStyleSheet("font-size: 13px; font-weight: bold;")
        cor_lay.addWidget(self._cor_result)
        btn = QPushButton("Re-compute COR")
        btn.clicked.connect(self._compute_cor)
        cor_lay.addStretch()
        cor_lay.addWidget(btn)
        layout.addWidget(cor_box)

        # Two canvases side by side
        canv_row = QHBoxLayout()

        self._cmp_fig0, self._cmp_canvas0, self._cmp_nav0 = _make_canvas(w, figsize=(4, 4))
        self._cmp_ax0 = self._cmp_fig0.add_subplot(111)
        self._cmp_ax0.set_title("0°", fontsize=9)
        left_w = QWidget()
        lw_lay = QVBoxLayout(left_w)
        lw_lay.setContentsMargins(0, 0, 0, 0)
        lw_lay.addWidget(self._cmp_nav0)
        lw_lay.addWidget(self._cmp_canvas0)
        canv_row.addWidget(left_w)

        self._cmp_fig180, self._cmp_canvas180, self._cmp_nav180 = _make_canvas(w, figsize=(4, 4))
        self._cmp_ax180 = self._cmp_fig180.add_subplot(111)
        self._cmp_ax180.set_title("180° (flipped)", fontsize=9)
        right_w = QWidget()
        rw_lay  = QVBoxLayout(right_w)
        rw_lay.setContentsMargins(0, 0, 0, 0)
        rw_lay.addWidget(self._cmp_nav180)
        rw_lay.addWidget(self._cmp_canvas180)
        canv_row.addWidget(right_w)

        layout.addLayout(canv_row, stretch=1)

        # Overlay difference canvas
        self._diff_fig, self._diff_canvas, self._diff_nav = _make_canvas(w, figsize=(6, 3))
        self._diff_ax = self._diff_fig.add_subplot(111)
        self._diff_ax.set_title("Difference  (0° − 180°flipped)", fontsize=9)
        layout.addWidget(self._diff_nav)
        layout.addWidget(self._diff_canvas)

        return w

    # ── public API ───────────────────────────────────────────────────────────

    def set_volume(self, volume: np.ndarray, name: str = ""):
        """Set the 3-D volume and refresh all tabs.  volume: (N, H, W)."""
        if volume.ndim != 3:
            return
        self._volume = volume
        n, h, w = volume.shape
        self._info_label.setText(
            f"{name}   shape: {volume.shape}   dtype: {volume.dtype}   "
            f"[angles × height × width]"
        )

        # Configure projection slider
        self._proj_slider.setMaximum(n - 1)
        self._proj_slider.setValue(0)

        # Configure sinogram slider
        self._sino_slider.setMaximum(h - 1)
        self._sino_slider.setValue(h // 2)

        # Draw initial frames
        self._init_projection()
        self._init_sinogram()
        self._draw_comparison()

    # ── internal draw methods ─────────────────────────────────────────────────

    def _init_projection(self):
        if self._volume is None:
            return
        n, h, w  = self._volume.shape
        frame    = self._volume[0]
        self._proj_ax.clear()
        self._proj_im = self._proj_ax.imshow(
            frame, cmap=self._cmap, aspect="auto", origin="upper",
            vmin=frame.min(), vmax=frame.max()
        )
        self._proj_ax.set_xlabel("Detector column")
        self._proj_ax.set_ylabel("Detector row")
        self._proj_fig.colorbar(self._proj_im, ax=self._proj_ax, fraction=0.046, pad=0.04)
        self._proj_canvas.draw_idle()
        self._proj_label.setText(f"Angle: 0 / {n - 1}")

    def _update_projection(self, idx: int):
        if self._volume is None or self._proj_im is None:
            return
        n = self._volume.shape[0]
        frame = self._volume[idx]
        self._proj_im.set_data(frame)
        self._proj_im.set_clim(frame.min(), frame.max())
        self._proj_canvas.draw_idle()
        self._proj_label.setText(f"Angle: {idx} / {n - 1}")

    def _init_sinogram(self):
        if self._volume is None:
            return
        n, h, w = self._volume.shape
        row     = h // 2
        sino    = self._volume[:, row, :]       # (n_angles, width)
        self._sino_ax.clear()
        self._sino_im = self._sino_ax.imshow(
            sino, cmap=self._cmap, aspect="auto", origin="upper",
            vmin=sino.min(), vmax=sino.max()
        )
        self._sino_ax.set_xlabel("Detector column")
        self._sino_ax.set_ylabel("Angle index")
        self._sino_fig.colorbar(self._sino_im, ax=self._sino_ax, fraction=0.046, pad=0.04)
        self._sino_canvas.draw_idle()
        self._sino_label.setText(f"Row: {row} / {h - 1}")

    def _update_sinogram(self, row: int):
        if self._volume is None or self._sino_im is None:
            return
        h    = self._volume.shape[1]
        sino = self._volume[:, row, :]
        self._sino_im.set_data(sino)
        self._sino_im.set_clim(sino.min(), sino.max())
        self._sino_canvas.draw_idle()
        self._sino_label.setText(f"Row: {row} / {h - 1}")

    def _draw_comparison(self):
        if self._volume is None:
            return
        n     = self._volume.shape[0]
        p0    = self._volume[0]
        p180  = self._volume[n // 2]   # assumes 180° scan; adjust if 360°
        p180f = np.fliplr(p180)

        for ax, arr, canvas, title in [
            (self._cmp_ax0,   p0,    self._cmp_canvas0,   "0°"),
            (self._cmp_ax180, p180f, self._cmp_canvas180, "180° (flipped)"),
        ]:
            ax.clear()
            ax.imshow(arr, cmap=self._cmap, aspect="auto", origin="upper")
            ax.set_title(title, fontsize=9)
            canvas.draw_idle()

        # Difference
        self._diff_ax.clear()
        diff = p0.astype(float) - p180f.astype(float)
        im   = self._diff_ax.imshow(diff, cmap="RdBu_r", aspect="auto", origin="upper")
        self._diff_fig.colorbar(im, ax=self._diff_ax, fraction=0.046, pad=0.04)
        self._diff_canvas.draw_idle()

        # Auto COR estimate
        self._compute_cor()

    def _compute_cor(self):
        if self._volume is None:
            return
        n    = self._volume.shape[0]
        p0   = self._volume[0]
        p180 = self._volume[n // 2]
        try:
            cor, shift = _estimate_cor(p0, p180)
            w          = self._volume.shape[2]
            offset     = cor - w / 2
            sign       = "right" if offset > 0 else "left"
            self._cor_result.setText(
                f"COR ≈ {cor:.1f} px from left edge   "
                f"(offset: {abs(offset):.1f} px {sign} of centre)   "
                f"raw shift: {shift:+d} px"
            )
        except Exception as exc:
            self._cor_result.setText(f"COR estimation failed: {exc}")

    # ── slots ─────────────────────────────────────────────────────────────────

    def _on_cmap_changed(self, cmap: str):
        self._cmap = cmap
        if self._volume is None:
            return
        for im, canvas in [
            (self._proj_im,  self._proj_canvas),
            (self._sino_im,  self._sino_canvas),
        ]:
            if im is not None:
                im.set_cmap(cmap)
                canvas.draw_idle()
        self._draw_comparison()

    def _on_tab_changed(self, idx: int):
        # Lazy-draw comparison tab only when it's first shown
        if idx == 2 and self._volume is not None:
            self._draw_comparison()
