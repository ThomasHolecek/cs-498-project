#!/usr/bin/env bash
# Shows the camera topics on the robot, for COLOR_TOPIC and DEPTH_TOPIC in config.sh.
cd "$(dirname "$0")"
source ./config.sh
# shellcheck disable=SC1090
[ -f "$ROS_SETUP" ] && source "$ROS_SETUP"
$PY k1_depth_server.py --list
