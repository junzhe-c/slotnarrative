#!/usr/bin/env bash
# Run a job script from ops/scheduled/jobs/<name>.sh
# Usage: bash ops/scheduled/run_job.sh <job_name>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

JOB="${1:-}"
if [[ -z "$JOB" ]]; then
    echo "Usage: $0 <job_name>" >&2
    echo "Available jobs:" >&2
    ls -1 "${JOBS_DIR}"/*.sh 2>/dev/null | xargs -n1 basename | sed 's/\.sh$//' >&2 || true
    exit 1
fi

JOB_SCRIPT="${JOBS_DIR}/${JOB}.sh"
if [[ ! -f "$JOB_SCRIPT" ]]; then
    echo "Job not found: $JOB_SCRIPT" >&2
    exit 1
fi

LOG_FILE="${LOG_DIR}/${JOB}.log"
{
    log_job "$JOB" "start"
    bash "$JOB_SCRIPT"
    log_job "$JOB" "done"
} >> "$LOG_FILE" 2>&1
