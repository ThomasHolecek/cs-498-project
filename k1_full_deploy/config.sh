# Settings for this robot. Edit these four lines at the robot if they are wrong.
# (bash list_topics.sh  shows the camera topics.   ip a  shows the network interface names.)

IFACE=eth0                               # network interface the Booster SDK uses
COLOR_TOPIC=/camera/color/image_raw      # colour camera topic
DEPTH_TOPIC=                             # depth camera topic. Empty = pick the first one with "depth" in its name
ROS_SETUP=/opt/ros/humble/setup.bash     # ROS 2 setup file

# Things you may want to change during testing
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
