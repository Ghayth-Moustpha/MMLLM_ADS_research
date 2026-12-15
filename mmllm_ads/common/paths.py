"""Canonical locations. Override the data root with $MMLLM_ADS_DATA."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MMLLM_ADS_DATA", REPO_ROOT / ".data"))
PROCESSED = DATA_ROOT / "processed"
RESULTS = Path(os.environ.get("MMLLM_ADS_RESULTS", REPO_ROOT / "results"))
CHECKPOINTS = Path(os.environ.get("MMLLM_ADS_CKPT", REPO_ROOT / "checkpoints"))

GTSRB_DIR = DATA_ROOT / "gtsrb"
BDDX_DIR = DATA_ROOT / "bddx"
DRIVELM_DIR = DATA_ROOT / "drivelm"
