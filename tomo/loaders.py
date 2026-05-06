"""
loaders.py — file and folder loading for all supported formats.

LoadedFile.file_type drives which panel the main window shows:
  'tabular'  → table + plot tabs
  'array'    → plot + table tabs
  'image'    → plot tab (single 2-D/3-D image)
  'volume'   → VolumeViewer (3-D stack: angles × height × width)
  'hdf5'     → HDF5Browser on the left; right panel chosen after user picks dataset
  'unknown'  → raw-text tab
"""

import os
import re
import json
import traceback

import numpy as np
import pandas as pd


# ── helpers ──────────────────────────────────────────────────────────────────

def _natural_key(s: str):
    """Sort key that handles embedded numbers: proj_9 < proj_10."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def _tiff_files_in(folder: str) -> list[str]:
    exts = {".tif", ".tiff"}
    files = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in exts]
    return sorted(files, key=_natural_key)


# ── data container ───────────────────────────────────────────────────────────

class LoadedFile:
    def __init__(self, path: str):
        self.path      = path
        self.name      = os.path.basename(path)
        self.ext       = os.path.splitext(path)[1].lower()
        self.file_type = "unknown"

        self.dataframes: dict[str, pd.DataFrame] = {}
        self.arrays:     dict[str, np.ndarray]   = {}
        self.volume:     np.ndarray | None        = None   # (angles, H, W)
        self.metadata:   dict                     = {}
        self.error:      str | None               = None

    # convenience
    @property
    def has_volume(self) -> bool:
        return self.volume is not None and self.volume.ndim == 3


# ── single-file loader ───────────────────────────────────────────────────────

def load_file(path: str) -> LoadedFile:
    lf  = LoadedFile(path)
    ext = lf.ext
    try:
        # ── tabular ──────────────────────────────────────────────────────────
        if ext in (".csv", ".tsv", ".txt", ".dat"):
            sep = "\t" if ext == ".tsv" else None
            try:
                df = pd.read_csv(path, sep=sep, engine="python")
            except Exception:
                df = pd.read_csv(path, sep=r"\s+", engine="python")
            lf.dataframes["data"] = df
            lf.file_type = "tabular"
            lf.metadata.update(rows=len(df), cols=len(df.columns))

        elif ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(path, sheet_name=None)
            lf.dataframes.update(sheets)
            lf.file_type = "tabular"
            lf.metadata["sheets"] = list(sheets.keys())

        elif ext == ".json":
            with open(path) as fh:
                obj = json.load(fh)
            if isinstance(obj, list):
                lf.dataframes["data"] = pd.DataFrame(obj)
            elif isinstance(obj, dict):
                try:
                    lf.dataframes["data"] = pd.DataFrame(obj)
                except Exception:
                    lf.metadata.update(obj)
            lf.file_type = "tabular"

        # ── numpy ─────────────────────────────────────────────────────────────
        elif ext == ".npy":
            arr = np.load(path, allow_pickle=True)
            if arr.ndim == 0:
                arr = np.atleast_1d(arr.item())
            lf.arrays["data"] = arr
            lf.file_type = "volume" if arr.ndim == 3 else "array"
            if arr.ndim == 3:
                lf.volume = arr
            lf.metadata.update(shape=str(arr.shape), dtype=str(arr.dtype))

        elif ext == ".npz":
            npz = np.load(path, allow_pickle=True)
            for k in npz.files:
                lf.arrays[k] = npz[k]
            lf.file_type = "array"
            lf.metadata["keys"] = list(npz.files)
            # promote first 3-D array to volume
            for k, arr in lf.arrays.items():
                if arr.ndim == 3:
                    lf.volume = arr
                    lf.file_type = "volume"
                    break

        # ── HDF5 ─────────────────────────────────────────────────────────────
        elif ext in (".h5", ".hdf5", ".nxs"):
            try:
                import h5py  # noqa: F401 — just check it exists
            except ImportError:
                lf.error = "h5py is not installed.\nRun:  pip install h5py"
                return lf
            lf.file_type = "hdf5"
            lf.metadata["path"] = path

        # ── MRC (electron tomography) ─────────────────────────────────────────
        elif ext in (".mrc", ".rec", ".st", ".ali"):
            try:
                import mrcfile
                with mrcfile.open(path, mode="r", permissive=True) as mrc:
                    data = mrc.data.copy()
                    lf.metadata["voxel_size"] = str(mrc.voxel_size)
                    lf.metadata["mode"]       = int(mrc.header.mode)
            except ImportError:
                lf.error = "mrcfile is not installed.\nRun:  pip install mrcfile"
                return lf
            lf.arrays["data"] = data
            lf.file_type = "volume" if data.ndim == 3 else "array"
            if data.ndim == 3:
                lf.volume = data
            lf.metadata.update(shape=str(data.shape), dtype=str(data.dtype))

        # ── images ────────────────────────────────────────────────────────────
        elif ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            arr = _load_image(path)
            lf.arrays["image"] = arr
            lf.file_type = "volume" if arr.ndim == 3 and arr.shape[0] > 4 else "image"
            if lf.file_type == "volume":
                lf.volume = arr
            lf.metadata.update(shape=str(arr.shape), dtype=str(arr.dtype))

        # ── EDF (ESRF) ────────────────────────────────────────────────────────
        elif ext == ".edf":
            try:
                import fabio
                edf = fabio.open(path)
                arr = edf.data
                lf.arrays["data"] = arr
                lf.metadata.update(edf.header)
                lf.file_type = "array"
            except ImportError:
                lf.error = "fabio is not installed.\nRun:  pip install fabio"
                return lf

        # ── fallback: try as text ──────────────────────────────────────────
        else:
            with open(path, "r", errors="replace") as fh:
                preview = fh.read(40_000)
            lf.metadata["preview"] = preview
            lf.file_type = "unknown"

    except Exception:
        lf.error = traceback.format_exc()

    return lf


# ── TIFF stack loader (folder) ───────────────────────────────────────────────

def load_tiff_stack(folder: str) -> LoadedFile:
    """Load all TIFF files in *folder* as a 3-D array (angles × H × W)."""
    lf      = LoadedFile(folder)
    lf.name = os.path.basename(folder) + "/"
    lf.ext  = ".tiff_stack"

    try:
        files = _tiff_files_in(folder)
        if not files:
            lf.error = f"No TIFF files found in:\n{folder}"
            return lf

        # Estimate memory before loading
        first_arr = _load_image(os.path.join(folder, files[0]))
        n         = len(files)
        est_mb    = n * first_arr.nbytes / 1e6
        lf.metadata["n_projections"] = n
        lf.metadata["frame_shape"]   = str(first_arr.shape)
        lf.metadata["dtype"]         = str(first_arr.dtype)
        lf.metadata["est_size_MB"]   = f"{est_mb:.0f}"
        lf.metadata["files"]         = files

        if est_mb > 8_000:
            lf.error = (
                f"Stack would use ~{est_mb/1000:.1f} GB of RAM.\n"
                "Load aborted. Consider downsampling first."
            )
            return lf

        # Load all frames
        frames = [first_arr]
        for fname in files[1:]:
            frames.append(_load_image(os.path.join(folder, fname)))

        volume      = np.stack(frames, axis=0)   # (N, H, W) or (N, H, W, C)
        if volume.ndim == 4 and volume.shape[-1] in (1, 3, 4):
            # collapse colour axis — use luminance
            volume = volume.mean(axis=-1).astype(first_arr.dtype)

        lf.volume      = volume
        lf.arrays["volume"] = volume
        lf.file_type   = "volume"
        lf.metadata["shape"] = str(volume.shape)

    except Exception:
        lf.error = traceback.format_exc()

    return lf


# ── private helpers ───────────────────────────────────────────────────────────

def _load_image(path: str) -> np.ndarray:
    """Load a single image file; prefer tifffile for TIFF, PIL otherwise."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        try:
            import tifffile
            return tifffile.imread(path)
        except ImportError:
            pass
    from PIL import Image
    return np.array(Image.open(path))
