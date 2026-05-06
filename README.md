# Tomography Data Viewer

A PyQt5 desktop application for loading and exploring tomography data from various file formats. Built for researchers working with 2D/3D scientific imaging data (electron tomography, synchrotron, etc.).

## Features

- **Drag-and-drop** file loading — drop any supported file directly into the window
- **TIFF stack loading** — load a folder of TIFF projections as a 3D volume
- **Volume viewer** — slice through 3D volumes with Projection, Sinogram, and Center-of-Rotation (COR) views
- **HDF5 browser** — navigate HDF5/NeXus file trees and inspect individual datasets
- **Table view** — display tabular data (CSV, Excel, JSON) with a paginated table
- **Plot tab** — plot 1D/2D arrays and dataframe columns
- **Raw tab** — view metadata and raw text previews

## Supported Formats

| Format | Extensions |
|--------|-----------|
| CSV / TSV / text | `.csv`, `.tsv`, `.txt`, `.dat` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| NumPy | `.npy`, `.npz` |
| HDF5 / NeXus | `.h5`, `.hdf5`, `.nxs` |
| MRC (electron tomography) | `.mrc`, `.rec`, `.st`, `.ali` |
| Images | `.png`, `.jpg`, `.tif`, `.tiff` |
| EDF (ESRF beamline) | `.edf` |
| TIFF stack (folder) | folder of `.tif` / `.tiff` files |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Then either:
- Drag and drop a file onto the drop area
- Click **Load TIFF Folder** to select a directory of TIFF projections

## Project Structure

```
main.py                  # Entry point
requirements.txt
tomo/
  loaders.py             # File I/O — returns LoadedFile objects
  main_window.py         # Top-level QMainWindow + layout
  widgets/
    drop_area.py         # Drag-and-drop target
    plot_canvas.py       # Matplotlib embed
    hdf5_browser.py      # HDF5 dataset tree
    volume_viewer.py     # 3D slice viewer (Projection / Sinogram / COR)
```

## Notes

- TIFF stacks larger than ~8 GB are rejected to avoid OOM errors
- HDF5 files open a tree browser; select a dataset to view it as a table, plot, or volume
- The table view caps at 5,000 rows for performance
