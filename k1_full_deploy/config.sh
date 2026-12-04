# Settings for this robot. Edit these four lines at the robot if they are wrong.
# (bash list_topics.sh  shows the camera topics.   ip a  shows the network interface names.)

IFACE=127.0.0.1                          # what the Booster SDK connects on. 127.0.0.1 worked on the robot (Dec 3)
COLOR_TOPIC=/boostercamera/head/rgb      # colour camera topic
DEPTH_TOPIC=/boostercamera/head/depth    # depth camera topic
ROS_SETUP=/opt/ros/humble/setup.bash     # ROS 2 setup file
VENV=/home/booster/cs498rt/team16/venv/bin/activate    # python environment on the robot. Turned on automatically if it exists

# Things you may want to change during testing
# Which following policy runs.
#   follow_policy/deploy/policy_k1_follow_v2.npz   Dec 3 night. Faces the person, almost no sideways walking (seed 7, 1000 rounds)
#   follow_policy/deploy/policy_k1_follow.npz      the one that ran on the robot on Dec 3. Stands about 20 degrees off centre
POLICY=follow_policy/deploy/policy_k1_follow_v2.npz
SPEED_SCALE=0.4      # the real robot walked about 2.5 times faster than commanded (Dec 3 videos). 0.4 corrects that.
                     # Lower = slower. 1.0 = no correction. Check: "bash test_walk.sh" should move the robot about 0.45 m
TURN_SCALE=1.0       # the same for turning. Not measured yet. Check: "bash test_walk.sh turn" should turn about 35 degrees
CAMERA_DELAY=0.3     # seconds. Stops the robot rocking when the picture is old. 0 turns it off
HEAD_MS=0            # 0 = head jumps to each angle (as before). 150 = head glides over 150 ms (smoother)
HEAD_MODE=smooth     # smooth = head follows at the person's pace. classic = the original small fixed steps.
                     # Can also be switched live on the browser page (Settings -> classic head)
SAY=http             # http = say the mode on the robot's speaker. off = silent
SOUND=auto           # auto, player (paplay/aplay) or sdk (the SDK's PlaySound)
HEAD_PORT=8081       # head and walking server
VIEW_PORT=8082       # the browser page that shows the camera view
DEPTH_PORT=8083      # depth server
PY=python3

# shellcheck disable=SC1090
[ -f "$VENV" ] && source "$VENV"
