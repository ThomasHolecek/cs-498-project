#!/usr/bin/env bash
# Prints what the depth camera sends for a few seconds. Stand 1 to 2 m in front of the robot.
# "centre" should be your distance in metres. If "usable" is near 0%, the depth camera is not usable yet.
#
#   bash check_depth.sh           look, then exit
#   bash check_depth.sh serve     keep running as the depth server. Then start the robot with:
#                                     DEPTH_URL=http://127.0.0.1:8083 bash start_robot.sh
cd "$(dirname "$0")"
source ./config.sh
# shellcheck disable=SC1090
[ -f "$ROS_SETUP" ] && source "$ROS_SETUP"
TOPIC_FLAG=""; [ -n "$DEPTH_TOPIC" ] && TOPIC_FLAG="--depth-topic $DEPTH_TOPIC"
if [ "${1:-probe}" = "serve" ]; then
  $PY k1_depth_server.py $TOPIC_FLAG --port "$DEPTH_PORT"
else
  $PY k1_depth_server.py $TOPIC_FLAG --probe
fi
