#!/usr/bin/env bash
# Remove all crontab entries for the current user.
set -euo pipefail

crontab -r 2>/dev/null || true
echo "Crontab cleared for $(whoami)."
