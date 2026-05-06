"""
main_window.py — top-level application window.

Layout
------
  ┌────────────────────────────────────────────────────────────────┐
  │  [Drop Area]                            [Load TIFF Folder]     │
  ├──────────────────┬─────────────────────────────────────────────┤
  │                  │                                              │
  │  InfoPanel       │  Tab: Table | Plot | Raw                    │
  │   — or —         │   — or —                                     │
  │  HDF5 Browser    │  VolumeViewer: Projection | Sinogram | COR  │
  │                  │                                              │
  └──────────────────┴─────────────────────────────────────────────┘
  │ Status bar                                                      │
  └─────────────────────────────────────────────────────────────────┘

The right panel is a QStackedWidget:
  index 0 → regular tabs  (tabular / array / image data)
  index 1 → VolumeViewer  (3-D tomography stack)

The left panel is a QStackedWidget:
  index 0 → InfoPanel     (metadata tree)
  index 1 → HDF5Browser   (HDF5 tree; only for .h5/.hdf5/.nxs)
"""

import os

import numpy as np
import pandas as pd

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QTabWidget, QTableView, QTextEdit,
    QPushButton, QLabel, QFileDialog, QStatusBar,
    QStackedWidget, QComboBox, QAbstractItemView,
    QSizePolicy,
)
from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex, QVariant, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPalette

from tomo.loaders import LoadedFile, load_file, load_tiff_stack
from tomo.widgets.drop_area    import DropArea
from tomo.widgets.plot_canvas  import PlotCanvas
from tomo.widgets.hdf5_browser import HDF5Browser
from tomo.widgets.volume_viewer import VolumeViewer


# ── table model ───────────────────────────────────────────────────────────────

class PandasModel(QAbstractTableModel):
    MAX_ROWS = 5_000

    def __init__(self, df: pd.DataFrame, parent=None):
        super().__init__(parent)
        self._df = df.head(self.MAX_ROWS)

    def rowCount(self, parent=QModelIndex()):    return len(self._df)
    def columnCount(self, parent=QModelIndex()): return len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return QVariant()
        if role == Qt.DisplayRole:
            v = self._df.iloc[index.row(), index.column()]
            return f"{v:.6g}" if isinstance(v, float) else str(v)
        if role == Qt.BackgroundRole and index.row() % 2 == 0:
            return QColor(245, 248, 252)
        return QVariant()

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return QVariant()
        return (str(self._df.columns[section])
                if orientation == Qt.Horizontal else str(section))


# ── info panel ────────────────────────────────────────────────────────────────

from PyQt5.QtWidgets import QTreeWidget, QTreeWidgetItem


class InfoPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        title = QLabel("File Info")
        title.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(title)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Key", "Value"])
        self._tree.setColumnWidth(0, 120)
        layout.addWidget(self._tree)

    def update_info(self, lf: LoadedFile):
        self._tree.clear()

        def row(k, v):
            self._tree.addTopLevelItem(QTreeWidgetItem([str(k), str(v)]))

        row("File",      lf.name)
        row("Path",      lf.path)
        try:
            row("Size", f"{os.path.getsize(lf.path) / 1024:.1f} KB")
        except Exception:
            pass
        row("Type",      lf.ext or "(folder)")
        row("Detected",  lf.file_type)
        if lf.dataframes:
            row("Tables",   ", ".join(lf.dataframes))
        if lf.arrays:
            for k, v in lf.arrays.items():
                row(f"  [{k}]", f"shape={v.shape}  dtype={v.dtype}")
        for k, v in lf.metadata.items():
            if k != "files":
                row(k, str(v)[:120])
        if lf.error:
            item = QTreeWidgetItem(["ERROR", "— see Raw tab"])
            item.setForeground(0, QColor("red"))
            self._tree.addTopLevelItem(item)
        self._tree.expandAll()


# ── worker thread for loading ─────────────────────────────────────────────────

class _LoadWorker(QThread):
    done = pyqtSignal(object)   # LoadedFile

    def __init__(self, path: str, is_folder: bool):
        super().__init__()
        self._path      = path
        self._is_folder = is_folder

    def run(self):
        if self._is_folder:
            lf = load_tiff_stack(self._path)
        else:
            lf = load_file(self._path)
        self.done.emit(lf)


# ── main window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tomography Data Viewer")
        self.resize(1280, 800)
        self._loaded: LoadedFile | None = None
        self._worker: _LoadWorker | None = None
        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(6)
        root.setContentsMargins(8, 8, 8, 8)

        # Top bar: drop area + folder button
        top_bar = QHBoxLayout()
        self.drop_area = DropArea()
        self.drop_area.setFixedHeight(100)
        self.drop_area.file_dropped.connect(self._on_file_dropped)
        self.drop_area.folder_dropped.connect(self._on_folder_dropped)
        top_bar.addWidget(self.drop_area, stretch=1)

        folder_btn = QPushButton("📂  Load TIFF Folder")
        folder_btn.setFixedWidth(160)
        folder_btn.setFixedHeight(100)
        folder_btn.setStyleSheet("""
            QPushButton {
                background: #eaf2ff;
                border: 2px dashed #7aaff0;
                border-radius: 12px;
                font-size: 13px;
                color: #1a5276;
            }
            QPushButton:hover { background: #d6eaf8; }
        """)
        folder_btn.clicked.connect(self._browse_folder)
        top_bar.addWidget(folder_btn)
        root.addLayout(top_bar)

        # Main splitter
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, stretch=1)
        splitter.setHandleWidth(4)

        # Left: stacked (info | hdf5 browser)
        self._left = QStackedWidget()
        self._left.setMinimumWidth(200)
        self._left.setMaximumWidth(340)

        self.info_panel  = InfoPanel()
        self.hdf5_browser = HDF5Browser()
        self.hdf5_browser.dataset_selected.connect(self._on_hdf5_dataset)

        self._left.addWidget(self.info_panel)    # 0
        self._left.addWidget(self.hdf5_browser)  # 1
        splitter.addWidget(self._left)

        # Right: stacked (regular tabs | volume viewer)
        self._right = QStackedWidget()

        self._regular_tabs = self._build_regular_tabs()
        self.volume_viewer  = VolumeViewer()

        self._right.addWidget(self._regular_tabs)  # 0
        self._right.addWidget(self.volume_viewer)   # 1
        splitter.addWidget(self._right)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready — drop a file or folder to begin.")

    def _build_regular_tabs(self) -> QTabWidget:
        tabs = QTabWidget()

        # ── Table tab ──────────────────────────────────────────────────────
        tbl_w  = QWidget()
        tbl_l  = QVBoxLayout(tbl_w)
        tbl_l.setContentsMargins(0, 4, 0, 0)

        tbl_ctrl = QHBoxLayout()
        tbl_ctrl.addWidget(QLabel("Dataset:"))
        self._tbl_selector = QComboBox()
        self._tbl_selector.currentTextChanged.connect(self._on_tbl_selected)
        tbl_ctrl.addWidget(self._tbl_selector)
        tbl_ctrl.addStretch()
        tbl_l.addLayout(tbl_ctrl)

        self.table_view = QTableView()
        self.table_view.setAlternatingRowColors(True)
        self.table_view.horizontalHeader().setStretchLastSection(True)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl_l.addWidget(self.table_view)
        tabs.addTab(tbl_w, "Table")

        # ── Plot tab ───────────────────────────────────────────────────────
        plt_w = QWidget()
        plt_l = QVBoxLayout(plt_w)
        plt_l.setContentsMargins(0, 4, 0, 0)

        plt_ctrl = QHBoxLayout()
        plt_ctrl.addWidget(QLabel("Dataset:"))
        self._plt_selector = QComboBox()
        self._plt_selector.currentTextChanged.connect(self._on_plt_selected)
        plt_ctrl.addWidget(self._plt_selector)
        plt_ctrl.addStretch()
        plt_l.addLayout(plt_ctrl)

        self.plot_canvas = PlotCanvas()
        plt_l.addWidget(self.plot_canvas)
        tabs.addTab(plt_w, "Plot")

        # ── Raw tab ────────────────────────────────────────────────────────
        self.raw_view = QTextEdit()
        self.raw_view.setReadOnly(True)
        self.raw_view.setFont(QFont("Courier", 10))
        tabs.addTab(self.raw_view, "Raw")

        return tabs

    # ── file loading ──────────────────────────────────────────────────────────

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select TIFF stack folder")
        if folder:
            self._on_folder_dropped(folder)

    def _on_file_dropped(self, path: str):
        self._start_load(path, is_folder=False)

    def _on_folder_dropped(self, path: str):
        self._start_load(path, is_folder=True)

    def _start_load(self, path: str, is_folder: bool):
        label = os.path.basename(path)
        self.status.showMessage(f"Loading {label} …")
        self.drop_area.setEnabled(False)

        self._worker = _LoadWorker(path, is_folder)
        self._worker.done.connect(self._on_load_done)
        self._worker.start()

    def _on_load_done(self, lf: LoadedFile):
        self.drop_area.setEnabled(True)
        self._loaded = lf
        self._display(lf)

    # ── display routing ───────────────────────────────────────────────────────

    def _display(self, lf: LoadedFile):
        # Update info panel (always)
        self.info_panel.update_info(lf)

        if lf.error and not lf.has_volume and not lf.dataframes:
            self._show_error(lf)
            return

        ft = lf.file_type

        if ft == "hdf5":
            self.hdf5_browser.load(lf.path)
            self._left.setCurrentIndex(1)
            self._right.setCurrentIndex(0)
            self._raw_from(lf)
            self._regular_tabs.setCurrentIndex(2)
            self.status.showMessage(f"HDF5 loaded: {lf.name} — click a dataset in the tree")

        elif ft == "volume" or lf.has_volume:
            self._left.setCurrentIndex(0)
            self._right.setCurrentIndex(1)
            self.volume_viewer.set_volume(lf.volume, name=lf.name)
            self.status.showMessage(
                f"Volume loaded: {lf.name}  shape={lf.volume.shape}  "
                f"dtype={lf.volume.dtype}"
            )

        else:
            self._left.setCurrentIndex(0)
            self._right.setCurrentIndex(0)
            self._populate_selectors(lf)
            self._refresh_table()
            self._refresh_plot()
            self._raw_from(lf)
            self.status.showMessage(
                f"Loaded: {lf.name}  |  "
                f"tables: {len(lf.dataframes)}  arrays: {len(lf.arrays)}"
            )

    def _show_error(self, lf: LoadedFile):
        self._left.setCurrentIndex(0)
        self._right.setCurrentIndex(0)
        self.raw_view.setPlainText(f"Error loading {lf.name}:\n\n{lf.error}")
        self._regular_tabs.setCurrentIndex(2)
        self.status.showMessage(f"Error loading {lf.name}")

    # ── HDF5 dataset clicked ──────────────────────────────────────────────────

    def _on_hdf5_dataset(self, name: str, arr: np.ndarray, attrs: dict):
        if arr.ndim == 3:
            self._right.setCurrentIndex(1)
            self.volume_viewer.set_volume(arr, name=name)
            self.status.showMessage(
                f"HDF5 dataset: {name}  shape={arr.shape}  dtype={arr.dtype}"
            )
        else:
            self._right.setCurrentIndex(0)
            # Show in table + plot
            if arr.ndim <= 2:
                arr2d = arr if arr.ndim == 2 else arr.reshape(-1, 1)
                df    = pd.DataFrame(arr2d[:5000])
                self._show_df(df)
                self.plot_canvas.plot_array(arr, title=name)
            self.status.showMessage(
                f"HDF5 dataset: {name}  shape={arr.shape}  dtype={arr.dtype}"
            )

    # ── table / plot helpers ──────────────────────────────────────────────────

    def _populate_selectors(self, lf: LoadedFile):
        for combo in (self._tbl_selector, self._plt_selector):
            combo.blockSignals(True)
            combo.clear()

        for k in lf.dataframes:
            self._tbl_selector.addItem(f"df:{k}")
            self._plt_selector.addItem(f"df:{k}")

        for k in lf.arrays:
            self._tbl_selector.addItem(f"arr:{k}")
            self._plt_selector.addItem(f"arr:{k}")

        for combo in (self._tbl_selector, self._plt_selector):
            combo.blockSignals(False)

    def _on_tbl_selected(self, key: str):
        self._refresh_table(key)

    def _on_plt_selected(self, key: str):
        self._refresh_plot(key)

    def _refresh_table(self, key: str = ""):
        if not self._loaded:
            return
        key = key or self._tbl_selector.currentText()
        if not key:
            return
        lf = self._loaded
        if key.startswith("df:"):
            dk = key[3:]
            if dk in lf.dataframes:
                self._show_df(lf.dataframes[dk])
        elif key.startswith("arr:"):
            ak = key[4:]
            if ak in lf.arrays:
                arr = lf.arrays[ak]
                flat = arr.reshape(arr.shape[0], -1)[:5000]
                self._show_df(pd.DataFrame(flat))

    def _show_df(self, df: pd.DataFrame):
        self.table_view.setModel(PandasModel(df))
        self.table_view.resizeColumnsToContents()

    def _refresh_plot(self, key: str = ""):
        if not self._loaded:
            return
        key = key or self._plt_selector.currentText()
        if not key:
            return
        lf = self._loaded
        if key.startswith("df:"):
            dk = key[3:]
            if dk in lf.dataframes:
                self.plot_canvas.plot_dataframe(lf.dataframes[dk], title=f"{lf.name} — {dk}")
        elif key.startswith("arr:"):
            ak = key[4:]
            if ak in lf.arrays:
                self.plot_canvas.plot_array(lf.arrays[ak], title=f"{lf.name} — {ak}")

    def _raw_from(self, lf: LoadedFile):
        lines = [f"File: {lf.path}", f"Type: {lf.file_type}", ""]
        if lf.error:
            lines += ["─── ERROR ───", lf.error, ""]
        if lf.metadata:
            lines += ["─── Metadata ───"]
            for k, v in lf.metadata.items():
                if k != "files":
                    lines.append(f"  {k}: {v}")
        if lf.dataframes:
            lines += ["", "─── DataFrames ───"]
            for k, df in lf.dataframes.items():
                lines.append(f"\n[{k}]  shape={df.shape}")
                lines.append(df.head(20).to_string())
        if lf.arrays:
            lines += ["", "─── Arrays ───"]
            for k, arr in lf.arrays.items():
                lines.append(f"\n[{k}]  shape={arr.shape}  dtype={arr.dtype}")
                lines.append("  " + str(arr.ravel()[:20]))
        if "preview" in lf.metadata:
            lines += ["", "─── Preview ───", lf.metadata["preview"]]
        self.raw_view.setPlainText("\n".join(lines))

    def closeEvent(self, event):
        self.hdf5_browser.close_file()
        super().closeEvent(event)
