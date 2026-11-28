#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python}"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install "git+https://github.com/xavriley/ADTOF-pytorch.git"
echo
echo "Installed. Verify with: adtof --help"
