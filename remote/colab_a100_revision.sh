#!/usr/bin/env bash
# remote/colab_a100_revision.sh - Run the complete 6-stage Stanford peer-review
# revision suite on a Colab A100-SXM4-40GB VM (~60-80 min, ~7-9 CU).
#
# Run from a Colab A100 notebook cell AFTER mounting Drive:
#   from google.colab import drive; drive.mount('/content/drive')
#   !git clone -q -b version-2 https://github.com/MdAhbab/Holo-GeoN /content/Holo-GeoN 2>/dev/null || git -C /content/Holo-GeoN pull -q --ff-only
#   !bash /content/Holo-GeoN/remote/colab_a100_revision.sh
set -euo pipefail

REPO="${REPO:-/content/Holo-GeoN}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/holo_geon_g4}"
RUN_NAME="${RUN_NAME:-a100_revision}"

export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/content/hf_cache}"

cd "$REPO"
echo "[rev-a100] repo $(git rev-parse --abbrev-ref HEAD 2>/dev/null) @ $(git rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

pip install -q 'transformers>=4.40,<5' torch_geometric ViennaRNA pyyaml pyarrow scikit-learn scipy pandas tqdm uv

python -m remote.gpu_jobs.revision_a100_suite \
  --drive-root "$DRIVE_ROOT" \
  --run-name "$RUN_NAME" \
  "$@"

echo "[rev-a100] COMPLETE -> $DRIVE_ROOT/runs/$RUN_NAME"
ls -la "$DRIVE_ROOT/runs/$RUN_NAME"
