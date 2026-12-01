"""Project paths and global constants."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

WIMANS_REPO = ROOT / "WiMANS"
DATASET_DIR = WIMANS_REPO / "dataset"
ANNOTATION_CSV = DATASET_DIR / "annotation.csv"
MAT_DIR = DATASET_DIR / "wifi_csi" / "mat"
AMP_DIR = DATASET_DIR / "wifi_csi" / "amp"

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
# WiMANS annotates activities in the user_1_activity ... user_6_activity
# columns.  For the single-user task we keep the 9 body activities.
ACTIVITIES = [
    "jump",
    "lie_down",
    "nothing",
    "pick_up",
    "rotation",
    "sit_down",
    "stand_up",
    "walk",
    "wave",
]
ACTIVITY_TO_INDEX = {name: i for i, name in enumerate(ACTIVITIES)}

# ---------------------------------------------------------------------------
# Preprocessing variants (ablation matrix of the coursework)
# ---------------------------------------------------------------------------
# amp_filter : "none" | "butter" | "wavelet"
# use_phase  : append phase-sanitized channels to the amplitude channels
VARIANTS = {
    "amp_raw": {
        "amp_filter": "none",
        "use_phase": False,
        "description": "CSI amplitude, only timestamp-aware resampling (baseline)",
    },
    "amp_butter": {
        "amp_filter": "butter",
        "use_phase": False,
        "description": "CSI amplitude + zero-phase Butterworth band-pass",
    },
    "amp_wavelet": {
        "amp_filter": "wavelet",
        "use_phase": False,
        "description": "CSI amplitude + wavelet soft-threshold denoising",
    },
    "amp_phase": {
        "amp_filter": "butter",
        "use_phase": True,
        "description": "Butterworth-filtered amplitude + sanitized phase (2 x 270 ch)",
    },
    "amp_wavelet_phase": {
        "amp_filter": "wavelet",
        "use_phase": True,
        "description": "Wavelet-denoised amplitude + sanitized phase",
    },
    "phase_only": {
        "amp_filter": "butter",
        "use_phase": True,
        "phase_only": True,
        "description": "Sanitized phase only (motion-only channel)",
    },
}

DEFAULT_VARIANTS = ["amp_raw", "amp_butter", "amp_wavelet", "amp_phase"]

# ---------------------------------------------------------------------------
# Models under comparison
# ---------------------------------------------------------------------------
MODELS = ["cnn1d", "cnn2d", "cnn_lstm", "tcn"]
MODEL_LABELS = {
    "cnn1d": "1D-CNN",
    "cnn2d": "2D-CNN",
    "cnn_lstm": "CNN+LSTM",
    "tcn": "TCN",
}
