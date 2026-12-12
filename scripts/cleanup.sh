#!/bin/bash
# Backup sweep for job files. The server also deletes them on its own schedule.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MINUTES="${RETENTION_MINUTES:-60}"
if [[ -d "$ROOT/data/jobs" ]]; then
  find "$ROOT/data/jobs" -mindepth 1 -maxdepth 1 -mmin +"$MINUTES" -exec rm -rf {} +
fi
