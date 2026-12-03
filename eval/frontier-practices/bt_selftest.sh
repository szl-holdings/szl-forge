#!/usr/bin/env bash
# Bradley-Terry selftest: recover known synthetic strengths.
# Local only. No network, no spend, no publish.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONHASHSEED=0
# In-process selftest uses 400 paired bootstraps so it finishes in seconds
# and still checks ranking recovery. The CLI default for real fits remains
# 10,000 resamples (see BRADLEY-TERRY.md).
python3 "$ROOT/bt.py" --selftest
