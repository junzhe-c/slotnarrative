#!/usr/bin/env bash
# Evict Linux page cache for ActivityNet video files (posix_fadvise).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env.sh
source "${SCRIPT_DIR}/env.sh"

cd "$PROJECT_ROOT"
activate_conda
exec python scripts/evict_video_page_cache.py
