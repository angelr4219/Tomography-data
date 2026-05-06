import os
from PyQt5.QtWidgets import QLabel, QFileDialog
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QDragEnterEvent, QDropEvent


class DropArea(QLabel):
    """
    Drag-and-drop zone.  Emits:
      file_dropped(path)   — for single files
      folder_dropped(path) — for directories (TIFF stacks)
    Also exposes browse buttons via mouse click (file) and a dedicated
    "Load Folder" button created externally.
    """
    file_dropped   = pyqtSignal(str)
    folder_dropped = pyqtSignal(str)

    _IDLE  = (
        "Drop a file or TIFF folder here\n\n"
        "or  click  to browse a file\n\n"
        "Supported: CSV · TSV · TXT · NPY · NPZ · HDF5 · MRC · JSON · XLSX · TIFF stack · images"
    )
    _HOVER_FILE   = "Release to load file"
    _HOVER_FOLDER = "Release to load TIFF stack"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText(self._IDLE)
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self._apply_idle_style()

    # ── style helpers ────────────────────────────────────────────────────────

    def _apply_idle_style(self):
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #7aaff0;
                border-radius: 12px;
                background: #f5f9ff;
                color: #555;
                font-size: 13px;
                padding: 16px;
            }
        """)

    def _apply_hover_style(self):
        self.setStyleSheet("""
            QLabel {
                border: 2px solid #2471a3;
                border-radius: 12px;
                background: #d6eaf8;
                color: #1a5276;
                font-size: 14px;
                font-weight: bold;
                padding: 16px;
            }
        """)

    # ── drag / drop ──────────────────────────────────────────────────────────

    def dragEnterEvent(self, event: QDragEnterEvent):
        if not event.mimeData().hasUrls():
            return
        event.acceptProposedAction()
        urls = event.mimeData().urls()
        path = urls[0].toLocalFile() if urls else ""
        self.setText(self._HOVER_FOLDER if os.path.isdir(path) else self._HOVER_FILE)
        self._apply_hover_style()

    def dragLeaveEvent(self, event):
        self.setText(self._IDLE)
        self._apply_idle_style()

    def dropEvent(self, event: QDropEvent):
        self.setText(self._IDLE)
        self._apply_idle_style()
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isdir(path):
                self.folder_dropped.emit(path)
            elif os.path.isfile(path):
                self.file_dropped.emit(path)
            break

    # ── click → file browser ─────────────────────────────────────────────────

    def mousePressEvent(self, event):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open data file", "",
            "All Files (*);;"
            "CSV / Text (*.csv *.tsv *.txt *.dat);;"
            "NumPy (*.npy *.npz);;"
            "HDF5 / NeXus (*.h5 *.hdf5 *.nxs);;"
            "MRC (*.mrc *.rec *.st *.ali);;"
            "Excel (*.xlsx *.xls);;"
            "JSON (*.json);;"
            "Images (*.png *.jpg *.jpeg *.tif *.tiff);;"
            "EDF (*.edf)",
        )
        if path:
            self.file_dropped.emit(path)
