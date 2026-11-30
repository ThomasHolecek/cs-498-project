#!/usr/bin/env bash
# smoke_test.sh
# Proves that Isaac Lab can train on this pod. It trains Isaac Lab's built-in
# Ant task for a few iterations, headless. Nothing here is project code yet.
#
# Usage:  bash smoke_test.sh
# The first run can take 10 to 20 minutes while Isaac Sim builds its caches.

set -uo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
[ -f "$WORKSPACE/activate_isaaclab.sh" ] || { echo "Run setup_pod.sh first."; exit 1; }
# shellcheck disable=SC1091
source "$WORKSPACE/activate_isaaclab.sh"

LAB_DIR="$WORKSPACE/IsaacLab"
LOG_DIR="$WORKSPACE/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/smoke_test_$(date +%Y%m%d_%H%M%S).log"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-2700}"   # seconds

declare -a NAMES RESULTS NOTES
record() { NAMES+=("$1"); RESULTS+=("$2"); NOTES+=("$3"); }

echo "Log file: $LOG"
exec > >(tee -a "$LOG") 2>&1

# 1. GPU
echo; echo "== 1. GPU =="
if GPU="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1)"; then
  echo "$GPU"; record "GPU" "PASS" "$GPU"
else
  echo "$GPU"; record "GPU" "FAIL" "nvidia-smi failed"
fi

# 2. Driver capabilities (needed for Isaac Sim's renderer, not for physics)
echo; echo "== 2. Driver capabilities =="
CAPS="${NVIDIA_DRIVER_CAPABILITIES:-<not set>}"
echo "NVIDIA_DRIVER_CAPABILITIES=$CAPS"
case "$CAPS" in
  *all*|*graphics*) record "Driver capabilities" "PASS" "$CAPS" ;;
  *)                record "Driver capabilities" "WARN" "$CAPS (want: all)" ;;
esac

# 3. Vulkan (needed for rendered videos only)
echo; echo "== 3. Vulkan =="
if command -v vulkaninfo >/dev/null && VK="$(vulkaninfo --summary 2>&1)" && echo "$VK" | grep -qi nvidia; then
  echo "$VK" | grep -iE 'deviceName|driverInfo' | head -n 4
  record "Vulkan" "PASS" "NVIDIA device visible"
else
  echo "${VK:-vulkaninfo not available}" | tail -n 5
  record "Vulkan" "WARN" "no NVIDIA Vulkan device. Rendered videos may not work."
fi

# 4. PyTorch sees the GPU
echo; echo "== 4. PyTorch =="
if TORCH="$(python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))' 2>&1)"; then
  echo "$TORCH"; record "PyTorch CUDA" "PASS" "$TORCH"
else
  echo "$TORCH"; record "PyTorch CUDA" "FAIL" "torch cannot use the GPU"
fi

# 5. Isaac Lab trains headless
echo; echo "== 5. Isaac Lab headless training (Isaac-Ant-v0, 10 iterations) =="
START="$(date +%s)"
MARKER="$LOG_DIR/.smoke_start_$START"; touch "$MARKER"
TRAIN_OUT="$LOG_DIR/smoke_train_$START.txt"
(
  cd "$LAB_DIR" || exit 1
  timeout "$TRAIN_TIMEOUT" ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task=Isaac-Ant-v0 --headless --num_envs 1024 --max_iterations 10
) 2>&1 | tee "$TRAIN_OUT"
TRAIN_STATUS="${PIPESTATUS[0]}"
ELAPSED="$(( $(date +%s) - START ))"

ITERS="$(grep -c 'Learning iteration' "$TRAIN_OUT" || true)"
CKPT="$(find "$LAB_DIR/logs/rsl_rl" -name 'model_*.pt' -newer "$MARKER" 2>/dev/null | head -n1)"
rm -f "$MARKER"

if [ "${ITERS:-0}" -ge 10 ] && [ -n "$CKPT" ]; then
  record "Isaac Lab training" "PASS" "$ITERS iterations in ${ELAPSED}s, exit code $TRAIN_STATUS"
elif [ "${ITERS:-0}" -ge 1 ]; then
  record "Isaac Lab training" "WARN" "$ITERS iterations in ${ELAPSED}s but no checkpoint, exit code $TRAIN_STATUS"
else
  record "Isaac Lab training" "FAIL" "no training iterations in ${ELAPSED}s, exit code $TRAIN_STATUS"
fi

# Summary
echo
echo "================ SMOKE TEST SUMMARY ================"
OVERALL="PASS"
for i in "${!NAMES[@]}"; do
  printf '%-22s %-5s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}" "${NOTES[$i]}"
  [ "${RESULTS[$i]}" = "FAIL" ] && OVERALL="FAIL"
done
echo "----------------------------------------------------"
echo "Overall: $OVERALL"
echo "Full log: $LOG"
echo "Training output: $TRAIN_OUT"
echo "===================================================="
echo "Copy this summary back to Claude. If anything failed, also send the last 60 lines of the training output:"
echo "    tail -n 60 $TRAIN_OUT"
[ "$OVERALL" = "PASS" ]
