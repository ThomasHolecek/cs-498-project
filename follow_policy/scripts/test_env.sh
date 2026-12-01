#!/usr/bin/env bash
# test_env.sh
# Quick check that the following task starts and trains in Isaac Lab.
# 64 robots, 3 iterations. Takes a couple of minutes, most of it Isaac Sim starting.
#
# Usage:  bash scripts/test_env.sh

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
mkdir -p "$WORKSPACE/logs"
OUT="$WORKSPACE/logs/test_env_$(date +%Y%m%d_%H%M%S).txt"

FOLLOW_NO_VIDEO=1 bash "$HERE/train.sh" --num_envs 64 --max_iterations 3 > "$OUT" 2>&1
STATUS=$?
ITERS="$(grep -c 'Learning iteration' "$OUT" || true)"

echo "================ FOLLOW TASK CHECK ================"
grep -E "Active Action Terms|Active Observation Terms|Active Reward Terms|Active Curriculum Terms|Observation shape|Learning iteration|Mean reward|placeholder" "$OUT" | tail -n 14
echo "---------------------------------------------------"
if [ "${ITERS:-0}" -ge 3 ] && [ "$STATUS" -eq 0 ]; then
  echo "Result: PASS ($ITERS iterations)"
else
  echo "Result: FAIL ($ITERS iterations, exit code $STATUS)"
  echo "Last lines of the output:"
  grep -v "^\s*$" "$OUT" | tail -n 40
fi
echo "Full output: $OUT"
echo "==================================================="
echo "Copy this block back to Claude."
