# Full experiment pipeline for the WiMANS CSI coursework.
# Install: pip install -r requirements.txt -r requirements-dev.txt [-r requirements-extra.txt]
# Usage:
#   .\run_all.ps1            # base matrix + benchmark + report + tests
#   .\run_all.ps1 -Quick     # small one-room demo
#   .\run_all.ps1 -Full      # base + fixed-split baselines + band-aware experiments
#   .\run_all.ps1 -Full -Device auto   # GPU (CUDA/DirectML) training, CPU latency
#
# 2.x experiments (multi-user, ONNX, video, streaming) are run separately;
# see README section 11.2.

param(
    [switch]$Quick,
    [switch]$Full,
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== 0/6 unit tests ===" -ForegroundColor Cyan
python -m pytest

if ($Quick) {
    Write-Host "=== QUICK DEMO (one room, 8 epochs) ===" -ForegroundColor Cyan
    python scripts/01_build_cache.py --out cache/quick --bands 2.4 --environments classroom --fs 50 --workers 8
    python scripts/02_train.py --cache cache/quick --out results_quick `
        --variants amp_raw amp_butter amp_wavelet amp_phase `
        --models cnn1d cnn2d cnn_lstm tcn --epochs 8 --device $Device
    python scripts/03_benchmark.py --results results_quick --threads 1
    python scripts/04_report.py --results results_quick
    exit 0
}

Write-Host "=== 1/6 build cache (3564 single-user windows, 5 variants) ===" -ForegroundColor Cyan
python scripts/01_build_cache.py --out cache/main --fs 50 --workers 10

Write-Host "=== 2/6 train base matrix (4 architectures x 5 variants) ===" -ForegroundColor Cyan
python scripts/02_train.py --cache cache/main --out results `
    --variants amp_raw amp_butter amp_wavelet amp_phase phase_only `
    --models cnn1d cnn2d cnn_lstm tcn `
    --epochs 30 --split within_clip --skip-existing --device $Device

Write-Host "=== 3/6 benchmark on one CPU thread (edge-device proxy) ===" -ForegroundColor Cyan
python scripts/03_benchmark.py --results results --threads 1

Write-Host "=== 4/6 tables and figures ===" -ForegroundColor Cyan
python scripts/04_report.py --results results
python scripts/05_preprocess_demo.py

if ($Full) {
    Write-Host "=== 5/6 fixed-split baselines (clip and strict session split) ===" -ForegroundColor Cyan
    python scripts/10_multiseed.py --cache cache/main --out results_fixed_clip `
        --variants amp_butter --models cnn2d `
        --seeds 39 40 41 42 43 --epochs 30 --patience 15 `
        --split within_clip --split-seed 39 --skip-existing --device $Device
    python scripts/11_stats.py --results results_fixed_clip --out results_fixed_clip
    python scripts/16_ensemble.py --results results_fixed_clip

    python scripts/10_multiseed.py --cache cache/main --out results_fixed_within `
        --variants amp_butter --models cnn2d `
        --seeds 39 40 41 42 43 --epochs 30 --patience 15 `
        --split within --split-seed 39 --skip-existing --device $Device
    python scripts/11_stats.py --results results_fixed_within --out results_fixed_within
    python scripts/16_ensemble.py --results results_fixed_within

    Write-Host "=== 6/6 band-aware (clip split and strict session split) ===" -ForegroundColor Cyan
    python scripts/30_band_models.py --bands 2.4 5 --seeds 39 40 41 42 43 `
        --epochs 40 --patience 12 --split within_clip --split-seed 39 `
        --out results_band --skip-existing --device $Device
    python scripts/31_band_eval.py --results results_band `
        --baseline-results results_fixed_clip

    python scripts/30_band_models.py --bands 2.4 5 --seeds 39 40 41 42 43 `
        --epochs 40 --patience 12 --split within --split-seed 39 `
        --out results_band_within --skip-existing --device $Device
    python scripts/31_band_eval.py --results results_band_within --out results_band_within `
        --baseline-results results_fixed_within
}

Write-Host "=== done ===" -ForegroundColor Green
