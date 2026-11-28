#!/usr/bin/env bash
set -euo pipefail
ENV_NAME="${1:-adtof-coreml}"
conda create -y -n "$ENV_NAME" python=3.11 numpy=1.26.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
python -m pip install --upgrade pip
python -m pip install "torch>=2.2,<2.6" "coremltools>=8,<9" "git+https://github.com/xavriley/ADTOF-pytorch.git"
python - <<'PY'
import numpy, torch, coremltools, adtof_pytorch
print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("coremltools", coremltools.__version__)
print("adtof_pytorch", adtof_pytorch.__file__)
PY
printf '\nActivate with: conda activate %s\n' "$ENV_NAME"
