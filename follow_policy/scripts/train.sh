#!/usr/bin/env bash
# train.sh
# Trains the following policy in Isaac Lab on the pod.
#
# Usage:
#   bash scripts/train.sh                                   full run: 4096 robots, 300 iterations
#   bash scripts/train.sh --num_envs 64 --max_iterations 3  quick check
#   bash scripts/train.sh --logger wandb                    log to Weights & Biases
#
# Any other flag is passed on to Isaac Lab's own train script.
# Results go to /workspace/follow_runs/logs/rsl_rl/k1_follow/<date_time>/
# A replay video of the result is saved there too, with a copy at /workspace/latest_replay.mp4

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # the follow_policy folder
WORKSPACE="${WORKSPACE:-/workspace}"
# shellcheck disable=SC1091
source "$WORKSPACE/activate_isaaclab.sh"

# Isaac Lab's train script only knows Isaac Lab's own tasks. Make a copy that
# also imports ours. The copy is rebuilt every run, so it always matches the
# installed Isaac Lab version.
SRC="$WORKSPACE/IsaacLab/scripts/reinforcement_learning/rsl_rl"
GEN="$ROOT/scripts/_gen"
mkdir -p "$GEN"
cp "$SRC/cli_args.py" "$GEN/"
for name in train play; do
  sed 's/^import isaaclab_tasks  # noqa: F401$/&\nimport follow_task  # noqa: F401/' "$SRC/$name.py" > "$GEN/$name.py"
  grep -q "^import follow_task" "$GEN/$name.py" || { echo "ERROR: could not hook follow_task into $name.py"; exit 1; }
done

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
mkdir -p "$WORKSPACE/follow_runs"
cd "$WORKSPACE/follow_runs"
RUNS="$WORKSPACE/follow_runs/logs/rsl_rl/k1_follow"
STAMP="$(mktemp)"                      # anything newer than this file was made by this run
python "$GEN/train.py" --task K1-Follow-v0 --headless "$@" || true

# Isaac Sim often exits quietly after an error, so check that this run really saved a policy.
NEW_MODEL="$(find "$RUNS" -name 'model_*.pt' -newer "$STAMP" 2>/dev/null | head -n 1 || true)"
rm -f "$STAMP"
if [ -z "$NEW_MODEL" ]; then
  echo
  echo "=================================================================="
  echo "TRAINING FAILED. No new policy was saved, so there is nothing to replay."
  echo "Look for the error above. It is usually a typo in rewards.py or env_cfg.py:"
  echo "    grep -n -B 2 -A 12 'Traceback\|Error' <your log file> | head -60"
  echo "=================================================================="
  exit 1
fi

# After training, replay the newest policy and save a top-down video. This needs no
# Isaac Sim, so it only takes about a minute. Set FOLLOW_NO_VIDEO=1 to skip it.
if [ "${FOLLOW_NO_VIDEO:-0}" != "1" ]; then
  python -c "import matplotlib" 2>/dev/null || python -m pip install -q matplotlib
  if python "$ROOT/scripts/make_video.py"; then
    # newest replay, mp4 or gif. (find does not fail when one of the two kinds is missing, ls did.)
    NEWEST="$(find "$RUNS" \( -name 'replay_*.mp4' -o -name 'replay_*.gif' \) -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2- || true)"
    if [ -n "$NEWEST" ]; then
      cp "$NEWEST" "$WORKSPACE/latest_replay.${NEWEST##*.}"
      echo "Copy for download: $WORKSPACE/latest_replay.${NEWEST##*.}"
    fi
  else
    echo "WARNING: the replay video failed. Training itself finished and is saved."
  fi
fi
