import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


class PlotCanvas(QWidget):
    """Thin wrapper: a matplotlib Figure + navigation toolbar."""

    def __init__(self, parent=None, figsize=(6, 4), dpi=100):
        super().__init__(parent)
        self.fig    = Figure(figsize=figsize, dpi=dpi, tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.nav    = NavToolbar(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.nav)
        layout.addWidget(self.canvas)

    # ── convenience ──────────────────────────────────────────────────────────

    def clear(self):
        self.fig.clear()
        self.canvas.draw_idle()

    def plot_dataframe(self, df: pd.DataFrame, title: str = ""):
        self.fig.clear()
        numeric = df.select_dtypes(include="number")
        ax = self.fig.add_subplot(111)
        if numeric.empty:
            ax.text(0.5, 0.5, "No numeric columns to plot",
                    ha="center", va="center", transform=ax.transAxes)
        elif len(numeric.columns) == 1:
            ax.plot(numeric.iloc[:, 0], lw=1)
            ax.set_xlabel("Index")
            ax.set_ylabel(str(numeric.columns[0]))
        else:
            for col in numeric.columns[:12]:
                ax.plot(numeric[col], label=str(col), lw=1)
            ax.legend(fontsize=8)
        if title:
            ax.set_title(title, fontsize=9)
        self.canvas.draw_idle()

    def plot_array(self, arr: np.ndarray, title: str = "", cmap: str = "gray"):
        self.fig.clear()
        arr = np.squeeze(arr)
        ax  = self.fig.add_subplot(111)
        if arr.ndim == 1:
            ax.plot(arr, lw=1)
            ax.set_xlabel("Index")
        elif arr.ndim == 2:
            im = ax.imshow(arr, aspect="auto", cmap=cmap, origin="upper")
            self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        elif arr.ndim == 3:
            mid = arr.shape[0] // 2
            im  = ax.imshow(arr[mid], aspect="auto", cmap=cmap, origin="upper")
            self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f"Slice {mid}/{arr.shape[0]}", fontsize=8)
        else:
            ax.text(0.5, 0.5, f"Cannot display {arr.ndim}-D array",
                    ha="center", va="center", transform=ax.transAxes)
        if title:
            self.fig.suptitle(title, fontsize=9)
        self.canvas.draw_idle()
