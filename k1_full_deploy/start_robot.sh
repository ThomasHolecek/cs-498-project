#!/usr/bin/env bash
# Starts everything on the robot.
#
#   bash start_robot.sh            head tracking + gestures + FOLLOWING (the robot walks)
#   bash start_robot.sh head       head tracking + gestures only. Walking is refused. Use this first.
#
# Put the robot in walking mode with its remote BEFORE running the first form. This never changes the mode.
# Ctrl+C stops everything and tells the robot to stand still.
# Watch the camera view at  http://<robot-ip>:8082  (VIEW_PORT in config.sh).
set -o pipefail      # not -u: the ROS setup file does not work with it
cd "$(dirname "$0")"
source ./config.sh
MODE="${1:-follow}"
mkdir -p logs
# shellcheck disable=SC1090
[ -f "$ROS_SETUP" ] && source "$ROS_SETUP"

for f in models/gesture_gru.pt gesture_recognizer.task pose_landmarker_full.task "$POLICY"; do
  [ -f "$f" ] || { echo "Missing $f. Run:  bash get_models.sh <the old project folder>"; exit 1; }
done

BASE="http://127.0.0.1:$HEAD_PORT"
WALK_FLAG=""; FOLLOW_FLAGS=""
if [ "$MODE" = "follow" ]; then
  WALK_FLAG="--walk"
  FOLLOW_FLAGS="--follow http --camera-delay $CAMERA_DELAY --policy $POLICY"
  [ -n "${DEPTH_URL:-}" ] && FOLLOW_FLAGS="$FOLLOW_FLAGS --depth-url $DEPTH_URL"
fi

cleanup() {
  echo; echo "[start_robot] stopping"
  $PY tools.py get "$BASE/stop" 2>/dev/null || true
  [ -n "${HEAD_PID:-}" ] && kill "$HEAD_PID" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "[start_robot] head server ($MODE), log in logs/head_server.log"
$PY head_tracking/k1_head_server.py --iface "$IFACE" --port "$HEAD_PORT" --head-ms "$HEAD_MS" --sound "$SOUND" --speed-scale "$SPEED_SCALE" --turn-scale "$TURN_SCALE" $WALK_FLAG ${DRY_RUN:+--dry-run} \
    > logs/head_server.log 2>&1 &
HEAD_PID=$!
$PY tools.py wait "$BASE/" 20 || { echo "The head server did not start. Last lines of its log:"; tail -n 15 logs/head_server.log; exit 1; }

echo "[start_robot] gestures + head tracking$([ "$MODE" = follow ] && echo ' + following')"
$PY gesture_head_track.py --source ros2 --topic "$COLOR_TOPIC" --head http --head-url "$BASE" \
    --no-window --control-port "$VIEW_PORT" --say "$SAY" --head-mode "${HEAD_MODE:-smooth}" $FOLLOW_FLAGS
