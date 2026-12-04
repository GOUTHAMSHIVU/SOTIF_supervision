#!/usr/bin/env bash
# =============================================================================
# setup_jarvis.sh — one-time setup for JarvisLabs instances
#
# Run once after creating the instance:
#   bash scripts/setup_jarvis.sh
#
# Then start training with:
#   source ~/.sotif_env && python -u scripts/train_branch_a.py \
#       --config configs/branch_a.yaml --phase 1 2>&1 | tee logs/phase1.log
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# 1. Paths — edit WORKSPACE to match your JarvisLabs persistent disk path
# ---------------------------------------------------------------------------
WORKSPACE="${HOME}/SOTIF_workspace"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"   # auto-detects repo root

echo "=== JarvisLabs SOTIF setup ==="
echo "  Repo     : ${REPO_DIR}"
echo "  Workspace: ${WORKSPACE}"
echo ""

# ---------------------------------------------------------------------------
# 2. Create workspace directory structure
# ---------------------------------------------------------------------------
mkdir -p "${WORKSPACE}/data"
mkdir -p "${WORKSPACE}/checkpoints/branch_a"
mkdir -p "${WORKSPACE}/mlflow/artifacts"
mkdir -p "${WORKSPACE}/logs"
mkdir -p "${WORKSPACE}/results"
echo "[OK] Workspace directories created"

# ---------------------------------------------------------------------------
# 3. Install Python dependencies
# ---------------------------------------------------------------------------
echo ""
echo "=== Installing dependencies ==="
pip install -r "${REPO_DIR}/requirements.txt" -q
pip install mlflow --upgrade -q
echo "[OK] Dependencies installed"

# ---------------------------------------------------------------------------
# 4. Write persistent env vars to ~/.sotif_env
#    Source this file at the start of every session:
#        source ~/.sotif_env
# ---------------------------------------------------------------------------
_NW=$(python3 -c "import os; n = os.cpu_count() or 2; print(min(n - 1, 12))")
# Cap at 12 — with preload_to_ram=1, workers just index numpy arrays so more than
# 12 gives diminishing returns while increasing process-spawn overhead.
# On this instance (28 vCPU, 124 GB RAM) this gives 12 workers.
_PRELOAD="1"   # Safe: 124 GB RAM >> 16 GB dataset. Set to "0" only if RAM < 20 GB.

cat > ~/.sotif_env << EOF
# SOTIF training environment — source this file at session start
export SOTIF_WORKSPACE="${WORKSPACE}"
export SOTIF_H5_PATH="${WORKSPACE}/data/branch_a_features.h5"
export SOTIF_MLFLOW_URI="sqlite:////${WORKSPACE}/mlflow/mlflow.db"
export SOTIF_NUM_WORKERS="${_NW}"
export SOTIF_PRELOAD_RAM="${_PRELOAD}"
export PYTHONPATH="${REPO_DIR}"
EOF

echo "[OK] Env vars written to ~/.sotif_env"
echo "     SOTIF_NUM_WORKERS=${_NW}  (auto-detected)"
echo "     SOTIF_PRELOAD_RAM=${_PRELOAD}  (set to 0 if RAM < 20 GB)"

# ---------------------------------------------------------------------------
# 5. Verify GPU
# ---------------------------------------------------------------------------
echo ""
echo "=== GPU check ==="
python3 - << 'PY'
import torch
if torch.cuda.is_available():
    d = torch.cuda.get_device_properties(0)
    print(f"[OK] {d.name}  {d.total_memory/1024**3:.1f} GB VRAM")
else:
    print("[WARN] No CUDA GPU detected — training will run on CPU")
PY

# ---------------------------------------------------------------------------
# 6. Verify HDF5 file (must be copied manually to WORKSPACE/data/ first)
# ---------------------------------------------------------------------------
echo ""
echo "=== HDF5 check ==="
H5="${WORKSPACE}/data/branch_a_features.h5"
if [ -f "${H5}" ]; then
    SIZE=$(du -sh "${H5}" | cut -f1)
    echo "[OK] HDF5 found: ${H5}  (${SIZE})"
else
    echo "[WARN] HDF5 not found at ${H5}"
    echo "       Copy it manually:"
    echo "         scp user@your-machine:/path/to/branch_a_features.h5 ${H5}"
    echo "       Or from Google Drive:"
    echo "         pip install gdown && gdown <FILE_ID> -O ${H5}"
fi

# ---------------------------------------------------------------------------
# 7. Done
# ---------------------------------------------------------------------------
echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Copy HDF5 to: ${WORKSPACE}/data/branch_a_features.h5"
echo "  2. Source env:   source ~/.sotif_env"
echo "  3. Run in tmux:  tmux new -s sotif"
echo "     Phase 1:      python -u scripts/train_branch_a.py --config configs/branch_a.yaml --phase 1 2>&1 | tee ${WORKSPACE}/logs/phase1.log"
echo "     Phase 2:      python -u scripts/train_branch_a.py --config configs/branch_a.yaml --phase 2 2>&1 | tee ${WORKSPACE}/logs/phase2.log"
echo "     MLflow UI:    mlflow ui --backend-store-uri sqlite:////${WORKSPACE}/mlflow/mlflow.db --port 5000"
echo "     (Tunnel:      ssh -L 5000:localhost:5000 <jarvis-instance-ssh>)"
