#!/usr/bin/env bash
# fix_versions.sh
# Puts the Python packages back to the versions Isaac Sim 5.1.0 and Isaac Lab
# v2.3.2 need, locks them there, installs Isaac Lab's core package, and checks
# the result. Safe to run again.
#
# Usage:  bash fix_versions.sh

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
LAB_DIR="${LAB_DIR:-$WORKSPACE/IsaacLab}"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
# shellcheck disable=SC1091
source "$WORKSPACE/activate_isaaclab.sh" || { echo "Run setup_pod.sh first."; exit 1; }
quiet() { grep -v -E "^Requirement already satisfied|^\s*$" | tail -n "${1:-8}"; }

echo "== 1. Locking versions =="
cp "$HERE/constraints.txt" "$WORKSPACE/constraints.txt"
echo "setuptools<81" > "$WORKSPACE/build_constraints.txt"
if ! grep -q "PIP_BUILD_CONSTRAINT" "$WORKSPACE/activate_isaaclab.sh"; then
  sed -i '/PIP_CONSTRAINT\|UV_CONSTRAINT/d' "$WORKSPACE/activate_isaaclab.sh"
  {
    echo "export PIP_CONSTRAINT=\"$WORKSPACE/constraints.txt\""
    echo "export UV_CONSTRAINT=\"$WORKSPACE/constraints.txt\""
    echo "export PIP_BUILD_CONSTRAINT=\"$WORKSPACE/build_constraints.txt\""
    echo "export UV_BUILD_CONSTRAINT=\"$WORKSPACE/build_constraints.txt\""
  } >> "$WORKSPACE/activate_isaaclab.sh"
fi
export PIP_CONSTRAINT="$WORKSPACE/constraints.txt" UV_CONSTRAINT="$WORKSPACE/constraints.txt"
export PIP_BUILD_CONSTRAINT="$WORKSPACE/build_constraints.txt" UV_BUILD_CONSTRAINT="$WORKSPACE/build_constraints.txt"

echo "== 2. Build tools =="
python -m pip install "setuptools<81" "wheel==0.45.1" 2>&1 | quiet 3

echo "== 3. flatdict (the package that stopped Isaac Lab's core from installing) =="
python -m pip install --no-build-isolation "flatdict==4.0.1" 2>&1 | quiet 3

echo "== 4. Pinned versions =="
python -m pip install \
  "numpy==1.26.0" "psutil==5.9.8" "typing_extensions==4.12.2" "pillow==11.3.0" \
  "filelock==3.13.1" "fsspec==2024.6.1" "markupsafe==2.1.3" "networkx==3.3" "sympy==1.13.3" \
  "tensordict==0.8.3" "rsl-rl-lib==3.1.2" "packaging<24" 2>&1 | quiet 6
python -m pip install --no-deps --index-url "$TORCH_INDEX" "torchaudio==2.7.0" 2>&1 | quiet 3
if python -m pip show ipython >/dev/null 2>&1; then python -m pip install "ipython<9" 2>&1 | quiet 3; fi

echo "== 5. Isaac Lab core package =="
python -m pip install -e "$LAB_DIR/source/isaaclab" 2>&1 | grep -v "already satisfied" | grep -E "ERROR|error:|Successfully|No module" | tail -n 8

echo; echo "== 6. Conflict check (pip check) =="
python -m pip check; PIPCHECK=$?

echo; echo "== 7. Isaac Lab packages can be found =="
python - <<'PY'; FOUND=$?
import importlib.util, importlib.metadata as md, sys
ok = True
for mod in ("isaacsim", "isaaclab", "isaaclab_rl", "isaaclab_tasks", "isaaclab_assets"):
    found = importlib.util.find_spec(mod) is not None
    ok &= found
    print(f"{mod:16s} {'found' if found else 'MISSING'}")
for dist in ("torch", "numpy", "tensordict", "rsl-rl-lib", "isaacsim", "setuptools"):
    try: print(f"{dist:16s} {md.version(dist)}")
    except Exception: print(f"{dist:16s} not installed"); ok = False
sys.exit(0 if ok else 1)
PY

echo; echo "== 8. Quick PPO training test (no simulator) =="
python "$HERE/check_rl_stack.py" 2>&1 | grep -E "^(torch|torchvision|numpy|tensordict|rsl-rl-lib|device) |RL STACK OK|Error|error|Traceback" ; RL=${PIPESTATUS[0]}

echo
echo "================ VERSION FIX SUMMARY ================"
r() { [ "$1" -eq 0 ] && echo PASS || echo FAIL; }
echo "No package conflicts     $(r $PIPCHECK)"
echo "Isaac Lab packages found $(r $FOUND)"
echo "PPO training test        $(r $RL)"
echo "====================================================="
echo "Copy everything from '== 5.' down to here back to Claude."
