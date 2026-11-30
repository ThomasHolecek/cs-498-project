#!/usr/bin/env bash
# fix_versions.sh
# Puts the Python packages back to the versions Isaac Sim 5.1.0 and Isaac Lab
# v2.3.2 need, locks them there, and checks the result. Safe to run again.
#
# Usage:  bash fix_versions.sh

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
# shellcheck disable=SC1091
source "$WORKSPACE/activate_isaaclab.sh" || { echo "Run setup_pod.sh first."; exit 1; }

echo "== 1. Locking versions =="
cp "$HERE/constraints.txt" "$WORKSPACE/constraints.txt"
# Make every later pip or uv install respect the lock.
if ! grep -q "PIP_CONSTRAINT" "$WORKSPACE/activate_isaaclab.sh"; then
  {
    echo "export PIP_CONSTRAINT=\"$WORKSPACE/constraints.txt\""
    echo "export UV_CONSTRAINT=\"$WORKSPACE/constraints.txt\""
  } >> "$WORKSPACE/activate_isaaclab.sh"
fi
export PIP_CONSTRAINT="$WORKSPACE/constraints.txt" UV_CONSTRAINT="$WORKSPACE/constraints.txt"

echo "== 2. Installing the pinned versions =="
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  "numpy==1.26.0" "psutil==5.9.8" "typing_extensions==4.12.2" "pillow==11.3.0" \
  "tensordict==0.8.3" "rsl-rl-lib==3.1.2" 2>&1 | grep -v "^Requirement already satisfied" | tail -n 15

echo; echo "== 3. Conflict check (pip check) =="
python -m pip check; PIPCHECK=$?

echo; echo "== 4. Isaac Lab packages can be found =="
python - <<'PY'; FOUND=$?
import importlib.util, importlib.metadata as md, sys
ok = True
for mod in ("isaacsim", "isaaclab", "isaaclab_rl", "isaaclab_tasks", "isaaclab_assets"):
    found = importlib.util.find_spec(mod) is not None
    ok &= found
    print(f"{mod:16s} {'found' if found else 'MISSING'}")
for dist in ("torch", "numpy", "tensordict", "rsl-rl-lib", "isaacsim"):
    try: print(f"{dist:16s} {md.version(dist)}")
    except Exception: print(f"{dist:16s} not installed"); ok = False
sys.exit(0 if ok else 1)
PY

echo; echo "== 5. Quick PPO training test (no simulator) =="
python "$HERE/check_rl_stack.py" 2>&1 | grep -E "^(torch|torchvision|numpy|tensordict|rsl-rl-lib|device) |Learning iteration|RL STACK OK|Error|error|Traceback" ; RL=${PIPESTATUS[0]}

echo
echo "================ VERSION FIX SUMMARY ================"
r() { [ "$1" -eq 0 ] && echo PASS || echo FAIL; }
echo "No package conflicts     $(r $PIPCHECK)"
echo "Isaac Lab packages found $(r $FOUND)"
echo "PPO training test        $(r $RL)"
echo "====================================================="
echo "Copy everything from '== 3.' down to here back to Claude."
