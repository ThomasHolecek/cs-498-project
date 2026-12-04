#!/usr/bin/env bash
# Builds k1_full_deploy/: one folder with everything the robot needs, and nothing else.
#
#   bash make_k1_full_deploy.sh
#
# The files in k1_full_deploy/ are COPIES. Do not edit them there.
# Edit the real file in the repo, then run this script again to refresh the copies.
set -euo pipefail
cd "$(dirname "$0")"
OUT=k1_full_deploy

FILES="
gesture_head_track.py
gesture_common.py
gesture_model.py
record_gestures.py
k1_camera_stream.py
k1_depth_server.py
head_tracking/head_track.py
head_tracking/k1_head_server.py
head_tracking/sounds/following.wav
head_tracking/sounds/stopped.wav
head_tracking/sounds/not_following.wav
follow_policy/deploy/__init__.py
follow_policy/deploy/follow_runner.py
follow_policy/deploy/policy_k1_follow.npz
follow_policy/deploy/policy_k1_follow_v2.npz
"
for f in $FILES; do
  mkdir -p "$OUT/$(dirname "$f")"
  cp "$f" "$OUT/$f"
done

# The gesture model and the two MediaPipe files are not in git (see .gitignore). Copy them if they are here.
missing=""
for f in models/gesture_gru.pt gesture_recognizer.task pose_landmarker_full.task; do
  if [ -f "$f" ]; then mkdir -p "$OUT/$(dirname "$f")"; cp "$f" "$OUT/$f"; else missing="$missing $f"; fi
done

echo "k1_full_deploy/ refreshed: $(echo $FILES | wc -w | tr -d ' ') code and sound files copied."
if [ -n "$missing" ]; then
  echo "NOT copied (not found here):$missing"
  echo "  On the robot, run:  bash get_models.sh <the old project folder>"
else
  echo "The gesture model and the two .task files were copied too."
  echo "They are ignored by git. To send them to GitHub with the folder, add them by force:"
  echo "  git add -f k1_full_deploy/models/gesture_gru.pt k1_full_deploy/*.task"
fi
