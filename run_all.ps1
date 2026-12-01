# Full experiment pipeline for the WiMANS CSI coursework.
# Usage (PowerShell):  .\run_all.ps1
# Fast demo:           .\run_all.ps1 -Quick

param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($Quick) {
    Write-Host "=== QUICK DEMO (one room, 8 epochs) ===" -ForegroundColor Cyan
    python scripts/01_build_cache.py --out cache/quick --bands 2.4 --environments classroom --fs 50 --workers 8
    python scripts/02_train.py --cache cache/quick --out results_quick `
        --variants amp_raw amp_butter amp_wavelet amp_phase `
        --models cnn1d cnn2d cnn_lstm tcn --epochs 8
    python scripts/03_benchmark.py --results results_quick --threads 1
    python scripts/04_report.py --results results_quick
    exit 0
}

Write-Host "=== 1/4 build cache (3564 single-user windows, 4 variants) ===" -ForegroundColor Cyan
python scripts/01_build_cache.py --out cache/main --fs 50 --workers 10

Write-Host "=== 2/4 train 4 architectures x 5 preprocessing variants ===" -ForegroundColor Cyan
python scripts/02_train.py --cache cache/main --out results `
    --variants amp_raw amp_butter amp_wavelet amp_phase phase_only `
    --models cnn1d cnn2d cnn_lstm tcn `
    --epochs 30 --split within_clip --skip-existing

Write-Host "=== 3/4 benchmark on one CPU thread (edge-device proxy) ===" -ForegroundColor Cyan
python scripts/03_benchmark.py --results results --threads 1

Write-Host "=== 4/4 tables and figures ===" -ForegroundColor Cyan
python scripts/04_report.py --results results
python scripts/05_preprocess_demo.py
