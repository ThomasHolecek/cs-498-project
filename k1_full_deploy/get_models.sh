#!/usr/bin/env bash
# Copies the gesture model and the two MediaPipe files from the old project folder on the robot.
#
#   bash get_models.sh /path/to/the/old/project/folder
cd "$(dirname "$0")"
OLD="${1:?give the old project folder, e.g.  bash get_models.sh ~/cs-498-project}"
mkdir -p models
for f in models/gesture_gru.pt gesture_recognizer.task pose_landmarker_full.task; do
  if [ -f "$OLD/$f" ]; then cp "$OLD/$f" "$f" && echo "copied $f"; else echo "NOT FOUND: $OLD/$f"; fi
done
