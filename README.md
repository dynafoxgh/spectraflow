# SpectraFlow

SpectraFlow is a real-time 3D color-space visualizer for video and images.
It samples frame colors, maps them into a selectable color space, and renders an animated point cloud with VisPy.

## What It Does

- Visualizes color distribution for videos and still images as a 3D cloud.
- Supports multiple spaces: OKLab, RGB, HSV, and CIELab.
- Includes optional synced video preview and audio playback (Qt backend).
- Uses threaded frame processing to keep rendering responsive.

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

In the app, use the File menu to open a video or image.

## Build A Windows EXE

Use the provided build script:

```powershell
.\build_exe.ps1
```

This script:

- installs or updates `pip` and `pyinstaller` in `.venv`
- bundles required libraries (OpenCV, NumPy, VisPy, PyQt5)
- creates a windowed, one-file executable named `SpectraFlow`

Typical output path:

```text
dist\SpectraFlow.exe
```

## Project Files

- `main.py`: application entrypoint and visualizer code.
- `build_exe.ps1`: one-command Windows build script for `.exe` packaging.
- `requirements.txt`: Python runtime dependencies.

## Repository Hygiene

- Do not commit `.venv` or `__pycache__`.
- Sample media files are optional and can be removed from the repo.

## Troubleshooting

- If the app launches but audio fails, run without relying on audio sync first; media codec support can vary by machine.
- If build fails, ensure `.venv` exists and dependencies install successfully before running `build_exe.ps1`.
