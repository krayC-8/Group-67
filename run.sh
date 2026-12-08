#!/usr/bin/env bash
# Run the whole pipeline: train the three models, rebuild the reports, compare the models.
# Options are passed on to run.py (--skip-train, --skip-reports, --dry-run).
#
#   ./run.sh                  # everything
#   ./run.sh --skip-train     # reuse the models in saved_model/
#
# Works from any folder; set PYTHON to use a specific interpreter (default: python).
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python}" run.py "$@"
