#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Jobs in ${SCRIPT_DIR}/jobs/:"
for f in "${SCRIPT_DIR}/jobs/"*.sh; do
    [[ -f "$f" ]] || continue
    echo "  $(basename "$f" .sh)"
done
echo ""
echo "Run manually: bash ${SCRIPT_DIR}/run_job.sh <job_name>"
echo "Logs: ${SCRIPT_DIR}/logs/"
