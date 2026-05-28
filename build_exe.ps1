param(
    [string]$ModelPath = "runs\unet_glioma\best_model.pt"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model tidak ditemukan: $ModelPath. Jalankan train_unet.py terlebih dahulu."
}

python -m PyInstaller --noconfirm --clean --windowed `
    --name GliomaDetector `
    --add-data "$ModelPath;." `
    glioma_gui.py

Write-Host "EXE dibuat di dist\GliomaDetector\GliomaDetector.exe"
