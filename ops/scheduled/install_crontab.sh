#!/usr/bin/env bash
# Install ops/scheduled/crontab.user into the current user's crontab.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRON_FILE="${SCRIPT_DIR}/crontab.user"

chmod +x "${SCRIPT_DIR}/run_job.sh"
chmod +x "${SCRIPT_DIR}/jobs/"*.sh

if [[ ! -f "$CRON_FILE" ]]; then
    echo "Missing $CRON_FILE" >&2
    exit 1
fi

# Strip comment-only lines are kept by cron; blank lines OK.
crontab "$CRON_FILE"
echo "Installed crontab from: $CRON_FILE"
echo "---"
crontab -l
