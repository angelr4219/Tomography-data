"""
hdf5_browser.py — tree browser for HDF5 / NeXus files.

Emits dataset_selected(name, array, attrs) when the user clicks a dataset.
"""

import numpy as np

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QSplitter, QTextEdit,
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QColor


class HDF5Browser(QWidget):
    dataset_selected = pyqtSignal(str, object, dict)   # name, ndarray, attrs

    def __init__(self, parent=None):
        super().__init__(parent)
        self._file_path = None
        self._h5_handle = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QLabel("HDF5 Browser")
        title.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(title)

        splitter = QSplitter(Qt.Vertical)
        layout.addWidget(splitter)

        # Tree
        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Name", "Shape / Value", "dtype"])
        self._tree.setColumnWidth(0, 160)
        self._tree.setColumnWidth(1, 110)
        self._tree.itemClicked.connect(self._on_item_clicked)
        self._tree.setAlternatingRowColors(True)
        splitter.addWidget(self._tree)

        # Attribute viewer
        self._attr_box = QTextEdit()
        self._attr_box.setReadOnly(True)
        self._attr_box.setFont(QFont("Courier", 9))
        self._attr_box.setMaximumHeight(160)
        self._attr_box.setPlaceholderText("Click a node to see its attributes…")
        splitter.addWidget(self._attr_box)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

    # ── public API ───────────────────────────────────────────────────────────

    def load(self, file_path: str):
        """Parse the HDF5 file and populate the tree."""
        try:
            import h5py
        except ImportError:
            self._tree.clear()
            err = QTreeWidgetItem(["h5py not installed", "pip install h5py", ""])
            err.setForeground(0, QColor("red"))
            self._tree.addTopLevelItem(err)
            return

        if self._h5_handle is not None:
            try:
                self._h5_handle.close()
            except Exception:
                pass

        import h5py
        self._file_path = file_path
        self._h5_handle = h5py.File(file_path, "r")
        self._tree.clear()
        self._populate_tree(self._h5_handle, self._tree.invisibleRootItem())
        self._tree.expandToDepth(1)

    def close_file(self):
        if self._h5_handle is not None:
            try:
                self._h5_handle.close()
            except Exception:
                pass
            self._h5_handle = None

    # ── tree building ─────────────────────────────────────────────────────────

    def _populate_tree(self, node, parent_item):
        import h5py
        for key in node.keys():
            child = node[key]
            if isinstance(child, h5py.Group):
                item = QTreeWidgetItem([key, f"[group, {len(child)} items]", ""])
                item.setFont(0, QFont("Arial", 9, QFont.Bold))
                item.setForeground(0, QColor("#1a5276"))
                item.setData(0, Qt.UserRole, child.name)
                item.setData(0, Qt.UserRole + 1, "group")
                parent_item.addChild(item)
                self._populate_tree(child, item)
            elif isinstance(child, h5py.Dataset):
                shape_str = str(child.shape)
                dtype_str = str(child.dtype)
                if child.shape == ():
                    val = str(child[()])
                    shape_str = f"scalar: {val[:30]}"
                item = QTreeWidgetItem([key, shape_str, dtype_str])
                item.setData(0, Qt.UserRole, child.name)
                item.setData(0, Qt.UserRole + 1, "dataset")
                # colour large datasets
                try:
                    nbytes = child.nbytes if hasattr(child, "nbytes") else 0
                    if nbytes > 100_000_000:
                        item.setForeground(1, QColor("#922b21"))
                except Exception:
                    pass
                parent_item.addChild(item)

    # ── click handler ─────────────────────────────────────────────────────────

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int):
        if self._h5_handle is None:
            return
        node_type = item.data(0, Qt.UserRole + 1)
        h5_path   = item.data(0, Qt.UserRole)
        if h5_path is None:
            return

        node = self._h5_handle[h5_path]

        # Build attribute text
        attrs = {}
        try:
            attrs = dict(node.attrs)
        except Exception:
            pass
        attr_lines = [f"{k}: {v}" for k, v in attrs.items()]
        self._attr_box.setPlainText(
            f"Path: {h5_path}\n\n" +
            ("Attributes:\n" + "\n".join(attr_lines) if attr_lines else "No attributes")
        )

        if node_type != "dataset":
            return

        import h5py
        if not isinstance(node, h5py.Dataset):
            return

        # Load data
        try:
            arr = node[()]
            if not isinstance(arr, np.ndarray):
                arr = np.array(arr)
            self.dataset_selected.emit(str(h5_path), arr, attrs)
        except Exception as exc:
            self._attr_box.append(f"\nError loading: {exc}")
