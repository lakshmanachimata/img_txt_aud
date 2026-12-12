#!/bin/bash
# One process only. A second worker would load another copy of the speech model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/logs data/jobs
exec "$ROOT/venv/bin/python" -m app
