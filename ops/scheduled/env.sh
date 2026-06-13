# Shared environment for scheduled jobs (not imported by training code).
PROJECT_ROOT="/root/cjz/slotnarrative"
CONDA_ENV="slotvlm"
CONDA_BIN="/root/miniconda3/bin/activate"
LOG_DIR="${PROJECT_ROOT}/ops/scheduled/logs"
JOBS_DIR="${PROJECT_ROOT}/ops/scheduled/jobs"

mkdir -p "$LOG_DIR"

activate_conda() {
    # shellcheck disable=SC1090
    source "$CONDA_BIN" "$CONDA_ENV"
}

log_job() {
    local name="$1"
    local msg="$2"
    echo "$(date '+%Y-%m-%d %H:%M:%S') [$name] $msg"
}
