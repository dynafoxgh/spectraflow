Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    throw 'Virtual environment not found. Create .venv first, then rerun this script.'
}

& $python -m pip install --upgrade pip pyinstaller
& $python -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name SpectraFlow `
    --icon icon.ico `
    --collect-all cv2 `
    --collect-all numpy `
    --collect-all vispy `
    --collect-all PyQt5 `
    --hidden-import imageio_ffmpeg `
    --add-data 'icon.ico:.' `
    main.py
