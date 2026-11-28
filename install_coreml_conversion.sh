#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python}"
# Run this in the same environment in which ADTOF-PyTorch already works.
"$PYTHON" -m pip install -U "coremltools>=8,<10"
"$PYTHON" - <<'PY'
import torch, coremltools
import adtof_pytorch
print("torch:", torch.__version__)
print("coremltools:", coremltools.__version__)
print("adtof_pytorch:", adtof_pytorch.__file__)
PY
