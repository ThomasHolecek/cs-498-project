#!/usr/bin/env bash
# Walking by hand, no policy. start_robot.sh (without "head") must be running in another terminal,
# and the robot must be in walking mode with clear space around it.
#
#   bash test_walk.sh            forward 0.3 m/s for 1.5 s, then stop
#   bash test_walk.sh turn       turn left 0.4 rad/s for 1.5 s, then stop
#   bash test_walk.sh slow       forward 0.15 m/s for 2 s. Does the robot move at all at this speed?
#   bash test_walk.sh timeout    one forward command, then silence. The robot must stop by itself in 0.5 s
cd "$(dirname "$0")"
source ./config.sh
BASE="http://127.0.0.1:$HEAD_PORT"
case "${1:-forward}" in
  forward) $PY tools.py walk "$BASE" 0.3 0 0 1.5 ;;
  turn)    $PY tools.py walk "$BASE" 0 0 0.4 1.5 ;;
  slow)    $PY tools.py walk "$BASE" 0.15 0 0 2.0 ;;
  timeout) $PY tools.py get "$BASE/move?vx=0.3&vy=0&wz=0"; echo "sent one command. Watch: it should stop by itself."; sleep 1.5; $PY tools.py get "$BASE/" ;;
  *) echo "use: forward, turn, slow or timeout" ;;
esac
