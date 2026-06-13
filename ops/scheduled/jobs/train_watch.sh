#!/usr/bin/env bash
# Check Stage3 train.log mtime and running python processes (standalone).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env.sh
source "${SCRIPT_DIR}/env.sh"

TRAIN_LOG="${PROJECT_ROOT}/outputs/stage3_dual/train.log"
if [[ -f "$TRAIN_LOG" ]]; then
    log_job "train_watch" "train.log: $(wc -l < "$TRAIN_LOG") lines, mtime $(stat -c '%y' "$TRAIN_LOG" 2>/dev/null || stat -f '%Sm' "$TRAIN_LOG")"
    log_job "train_watch" "last lines:"
    tail -n 3 "$TRAIN_LOG" | while read -r line; do log_job "train_watch" "  $line"; done
else
    log_job "train_watch" "no train.log at $TRAIN_LOG"
fi

if pgrep -af "train_stage3_vqa.py" >/dev/null 2>&1; then
    log_job "train_watch" "train_stage3_vqa.py: running"
    pgrep -af "train_stage3_vqa.py" | head -3 | while read -r line; do
        log_job "train_watch" "  $line"
    done
else
    log_job "train_watch" "train_stage3_vqa.py: not running"
fi
