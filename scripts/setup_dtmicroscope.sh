#!/usr/bin/env bash
# Fetch the pycroscopy/DTMicroscope AFM digital twin and its reference dataset.
# Usage: source scripts/setup_dtmicroscope.sh   (exports the two env vars below)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"
if [ ! -d "$TP/DTMicroscope" ]; then
  git clone --depth 1 https://github.com/pycroscopy/DTMicroscope "$TP/DTMicroscope"
fi
if [ ! -f "$TP/dset_spm1.h5" ]; then
  curl -sSL -o "$TP/dset_spm1.h5" \
    https://raw.githubusercontent.com/pycroscopy/DTMicroscope/boris_dev/DTMicroscope/test/datasets/dset_spm1.h5
fi
python -m pip install numba SciFiReaders
export DTMICROSCOPE_PATH="$TP/DTMicroscope"
export DTMICROSCOPE_DATASET="$TP/dset_spm1.h5"
echo "DTMICROSCOPE_PATH=$DTMICROSCOPE_PATH"
echo "DTMICROSCOPE_DATASET=$DTMICROSCOPE_DATASET"
