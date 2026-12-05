#!/usr/bin/env bash
# Run the unit tests (no GPU or server needed).
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python -m pytest "$@"
