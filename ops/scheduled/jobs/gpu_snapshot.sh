#!/usr/bin/env bash
# Log GPU usage snapshot (standalone, no project imports).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env.sh
source "${SCRIPT_DIR}/env.sh"

log_job "gpu_snapshot" "---"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
else
    log_job "gpu_snapshot" "nvidia-smi not found"
fi
