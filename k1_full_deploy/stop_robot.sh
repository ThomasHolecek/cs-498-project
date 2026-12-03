#!/usr/bin/env bash
# Tells the robot to stand still and shuts the programs down. Safe to run at any time, from another terminal.
cd "$(dirname "$0")"
source ./config.sh
$PY tools.py get "http://127.0.0.1:$HEAD_PORT/stop" || echo "(the head server is not answering)"
pkill -f gesture_head_track.py 2>/dev/null
sleep 0.5
pkill -f k1_head_server.py 2>/dev/null
echo "stopped"
