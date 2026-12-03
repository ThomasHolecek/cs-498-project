#!/usr/bin/env bash
# Plays the three mode sounds on the robot. start_robot.sh must be running in another terminal.
cd "$(dirname "$0")"
source ./config.sh
for name in following stopped not_following; do
  $PY tools.py get "http://127.0.0.1:$HEAD_PORT/say?name=$name"
  sleep 1.5
done
echo "Heard nothing? Set SOUND=sdk (or SOUND=player) in config.sh, restart start_robot.sh and try again."
