"""follow_runner.py  -  runs the trained following policy next to the head tracker.

What it does, ten times a second:
    distance, bearing, mode  ->  policy  ->  forward, sideways and turn speed  ->  the walker

It needs only numpy, so it runs on the Mac or on the robot.

The same rules as the simulation are applied here, in this order:
  1. Stop rule. Outside FOLLOWING the command is zero on every axis, whatever the policy says.
  2. Speed caps. Forward 0.4, backward 0.3, sideways 0.2 m/s, turn 1.0 rad/s (read from the policy file).
  3. Lost rule (robot only). If there is no fresh sighting of the person for `lost_hold_s`,
     the command goes to zero until they are seen again.

Optional, off unless asked for (`camera_delay_s`, --camera-delay):
  Camera delay. The picture the policy acts on is a little old (camera, video stream, person detector).
  In that time the robot has already moved. With this on, the runner subtracts the robot's own
  commanded motion over that time from the distance and bearing before the policy sees them.
  In the simulation a 0.4 s old picture made the robot rock back and forth by 0.35 m. With this on
  it was 0.08 m, and it also helped when the guess for the delay was wrong.

`gesture_head_track.py` uses the `FollowHook` class at the bottom. Everything above it can be
tested without a robot (see follow_policy/tests/test_deploy.py).
"""

import json
import math
import os
import shutil
import subprocess
import threading
import time
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_POLICY = os.path.join(HERE, "policy_k1_follow.npz")

# Modes, numbered as in follow_task/sim_core.py
IDLE, FOLLOW, STOP = 0, 1, 2
MODE_NAMES = ("idle", "follow", "stop")
# The gesture code's names (gesture_common.py) -> the policy's modes
MODE_FROM_GESTURE_STATE = {"NOT FOLLOWING": IDLE, "FOLLOWING": FOLLOW, "STOPPED": STOP}

# K1 head camera: 544 x 448, rectilinear, about 106.6 degrees wide.            VERIFY on the robot
K1_HFOV_DEG = 106.6

# MediaPipe Pose landmark numbers
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24


# ============================================================================
# The policy
# ============================================================================

class Policy:
    """The trained network, loaded from the .npz file made by export_policy.py."""

    def __init__(self, path=DEFAULT_POLICY):
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"]))
        self.mean = data["obs_mean"].astype(np.float64)
        self.std = data["obs_std"].astype(np.float64)
        self.eps = float(self.meta["normalizer_eps"])
        n = int(self.meta["num_layers"])
        self.layers = [(data["w%d" % i].astype(np.float64), data["b%d" % i].astype(np.float64)) for i in range(n)]
        caps = self.meta["caps"]
        self.max_forward = float(caps["forward"])
        self.max_backward = float(caps["backward"])
        self.max_lateral = float(caps["lateral"])
        self.max_yaw = float(caps["yaw"])
        self.hz = float(self.meta["policy_hz"])
        self.num_obs = int(self.mean.shape[-1])

    def __call__(self, obs):
        """obs: the 8 inputs. Returns the 3 raw outputs (not yet clipped or scaled)."""
        x = (np.asarray(obs, dtype=np.float64).reshape(-1) - self.mean.reshape(-1)) / (self.std.reshape(-1) + self.eps)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))   # ELU
        return x

    def scale(self, action):
        """Raw outputs -> (forward m/s, sideways m/s, turn rad/s), inside the caps. Same as sim_core.scale_action."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        forward = a[0] * self.max_forward if a[0] >= 0 else a[0] * self.max_backward
        return float(forward), float(a[1] * self.max_lateral), float(a[2] * self.max_yaw)


# ============================================================================
# Walkers: where the command goes.  Each has  send(vx, vy, wz)  and  stop()
# ============================================================================

class PrintWalker:
    """No robot. Prints the command a few times a second."""

    def __init__(self, every_s=0.5):
        self._every, self._last = every_s, 0.0
        self.last = (0.0, 0.0, 0.0)

    def send(self, vx, vy, wz):
        self.last = (vx, vy, wz)
        now = time.monotonic()
        if now - self._last >= self._every:
            self._last = now
            print("walk  fwd=%+.2f m/s  side=%+.2f m/s  turn=%+.2f rad/s" % (vx, vy, wz))

    def stop(self):
        self.last = (0.0, 0.0, 0.0)


class HttpWalker:
    """Sends the command to k1_head_server.py on the robot, which calls the SDK there (the Mac path)."""

    def __init__(self, base_url, timeout=0.3):
        self._base, self._timeout = base_url.rstrip("/"), timeout
        with urlopen(self._base + "/", timeout=2) as r:
            print("[http-walk] " + r.read().decode().strip())

    def send(self, vx, vy, wz):
        with urlopen("%s/move?vx=%.3f&vy=%.3f&wz=%.3f" % (self._base, vx, vy, wz), timeout=self._timeout) as r:
            body = r.read().decode().strip()
            if not body.startswith("ok"):
                raise RuntimeError(body)

    def stop(self):
        with urlopen(self._base + "/stop", timeout=1.0) as r:
            r.read()


class BoosterWalker:
    """Calls the Booster SDK in this process (when everything runs on the robot).
    Pass the B1LocoClient that the head already uses, so there is only one."""

    def __init__(self, client):
        self._client = client

    def send(self, vx, vy, wz):
        self._client.Move(float(vx), float(vy), float(wz))

    def stop(self):
        self._client.Move(0.0, 0.0, 0.0)


# ============================================================================
# The runner
# ============================================================================

class FollowRunner:
    """Holds the latest sighting and mode, and makes one decision per tick.

    Call `set_mode` when the gesture state changes and `update_perception` every camera frame.
    Then either call `start()` to tick on a background thread, or call `step()` yourself.
    """

    def __init__(self, policy, walker, lost_hold_s=1.0, camera_delay_s=0.0, clock=time.monotonic):
        self.policy, self.walker = policy, walker
        self.lost_hold_s = lost_hold_s
        self.camera_delay_s = camera_delay_s
        self.speed_scale = 1.0      # the command sent to the walker is multiplied by this (0..1), e.g. to test slowly
        self._history = []          # (time, command) of recent ticks, for the camera delay correction
        self._clock = clock
        self._lock = threading.Lock()
        self._mode = IDLE
        self._distance = None
        self._bearing = None
        self._seen_at = None
        self._last_cmd = (0.0, 0.0, 0.0)
        self._thread = None
        self._running = False
        self.status = "idle"
        self.send_errors = 0
        self.steps = 0

    # -------------------------------------------------------------- inputs
    def set_mode(self, mode):
        """mode: 0/1/2, or the gesture code's "NOT FOLLOWING" / "FOLLOWING" / "STOPPED"."""
        if isinstance(mode, str):
            mode = MODE_FROM_GESTURE_STATE[mode]
        with self._lock:
            if mode == FOLLOW and self._mode != FOLLOW:
                self._seen_at = None      # an old sighting must not drive a new follow
            self._mode = int(mode)

    def update_perception(self, distance, bearing, now=None):
        """distance in metres, bearing in radians (0 = straight ahead of the body, positive = to the left).
        Pass None for either when the person is not seen this frame."""
        if distance is None or bearing is None:
            return
        if not (math.isfinite(distance) and math.isfinite(bearing)) or distance <= 0:
            return
        with self._lock:
            self._distance, self._bearing = float(distance), float(bearing)
            self._seen_at = self._clock() if now is None else now

    # -------------------------------------------------------------- one decision
    def decide(self, now=None):
        """The command for this tick, without sending it. Returns (vx, vy, wz)."""
        now = self._clock() if now is None else now
        p = self.policy
        with self._lock:
            mode, dist, bear, seen_at, last = self._mode, self._distance, self._bearing, self._seen_at, self._last_cmd
        if mode != FOLLOW:                                   # stop rule
            self.status = MODE_NAMES[mode]
            cmd = (0.0, 0.0, 0.0)
        elif seen_at is None or now - seen_at > self.lost_hold_s:   # lost rule
            self.status = "follow, person not seen"
            cmd = (0.0, 0.0, 0.0)
        else:
            dist, bear = self._undo_own_motion(dist, bear, seen_at, now)
            one_hot = [1.0 if mode == m else 0.0 for m in (IDLE, FOLLOW, STOP)]
            last_scaled = [last[0] / p.max_forward, last[1] / p.max_lateral, last[2] / p.max_yaw]
            obs = [dist, bear] + one_hot + last_scaled
            cmd = p.scale(p(obs))
            self.status = "follow  %.2f m  %+.0f deg" % (dist, math.degrees(bear))
        with self._lock:
            self._last_cmd = cmd
            self._history.append((now, cmd))
            del self._history[:-30]
        return cmd

    def _undo_own_motion(self, dist, bear, seen_at, now):
        """The sighting is `camera_delay_s` old when it arrives, plus however long ago it arrived.
        Take away what the robot itself was told to do in that time. Off when camera_delay_s is 0."""
        if self.camera_delay_s <= 0:
            return dist, bear
        since = seen_at - self.camera_delay_s        # when the picture was really taken
        period = 1.0 / self.policy.hz
        closed = turned = 0.0
        for t, (vx, vy, wz) in self._history:
            if t >= since - 1e-9:                    # this command ran after the picture was taken
                closed += (vx * math.cos(bear) + vy * math.sin(bear)) * period
                turned += wz * period
        return max(0.05, dist - closed), bear - turned

    def step(self, now=None):
        """One decision, sent to the walker. Returns the command."""
        cmd = self.decide(now)
        try:
            self.walker.send(*(c * self.speed_scale for c in cmd))
        except Exception as e:  # noqa: BLE001  (a dropped packet must not kill the loop)
            self.send_errors += 1
            if self.send_errors in (1, 10) or self.send_errors % 100 == 0:
                print("[follow] could not send the command (%d so far): %s: %s" % (self.send_errors, type(e).__name__, e))
        self.steps += 1
        return cmd

    @property
    def last_command(self):
        return self._last_cmd

    # -------------------------------------------------------------- background ticking
    def start(self):
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        period = 1.0 / self.policy.hz
        next_t = time.monotonic()
        while self._running:
            self.step()
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()      # fell behind, do not try to catch up

    def stop(self):
        """Stop ticking and tell the walker to stand still."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._mode = IDLE
            self._last_cmd = (0.0, 0.0, 0.0)
        for _ in range(3):
            try:
                self.walker.stop()
                break
            except Exception as e:  # noqa: BLE001
                print("[follow] stop failed, trying again: %s: %s" % (type(e).__name__, e))
                time.sleep(0.1)


# ============================================================================
# Bearing: where the person is, relative to the robot's body
# ============================================================================

def bearing_from_head(head_yaw_rad, person_cx, hfov_deg=K1_HFOV_DEG, sign=1.0):
    """head_yaw_rad: the head's turn (positive = left). person_cx: where the person is across the
    picture, 0 = left edge, 1 = right edge. Returns radians, positive = person is to the body's left.
    `sign` is -1 if the robot's head yaw turns out to be positive to the right."""
    half = math.tan(math.radians(hfov_deg) / 2.0)
    in_picture = math.atan((0.5 - person_cx) * 2.0 * half)     # right of centre -> negative
    return sign * head_yaw_rad + in_picture


# ============================================================================
# Distance: from the size of the person in the picture, and from the depth camera
# ============================================================================

class DistanceEstimator:
    """Two ways to get the distance, joined into one number.

    Picture: a person looks smaller when farther away. distance = A / torso + B, where torso is the
    shoulder-to-hip length as a share of the picture height. A and B were fitted on the team's own K1
    recordings (two people, 1 to 4 m, 6,800 frames). Tested on the person it was not fitted on, it was
    within about 0.1 m at 1 and 2 m. It assumes the person is standing and is of roughly adult height.

    Depth: the depth camera's reading at the person's torso, when a depth server is running.
    """

    A, B = 0.2511, -0.0833
    MIN_M, MAX_M = 0.3, 8.0

    def __init__(self, smooth=0.5, depth_max_age_s=0.4, agree_m=0.3, agree_ratio=0.3):
        self.smooth, self.depth_max_age_s = smooth, depth_max_age_s
        self.agree_m, self.agree_ratio = agree_m, agree_ratio
        self._value, self._at = None, None
        self.source = "none"

    @staticmethod
    def torso_points(landmarks, min_visibility=0.5):
        """The four torso landmarks as (x, y) in 0..1, or None if any is not seen."""
        pts = []
        for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP):
            lm = landmarks[i]
            vis = getattr(lm, "visibility", None)
            if vis is not None and vis < min_visibility:
                return None
            pts.append((float(lm.x), float(lm.y)))
        return pts

    def from_picture(self, landmarks, img_w, img_h):
        """Metres from the torso's size in the picture, or None."""
        pts = self.torso_points(landmarks)
        if pts is None:
            return None
        (lsx, lsy), (rsx, rsy), (lhx, lhy), (rhx, rhy) = pts
        dx = ((lsx + rsx) / 2.0 - (lhx + rhx) / 2.0) * img_w
        dy = ((lsy + rsy) / 2.0 - (lhy + rhy) / 2.0) * img_h
        torso = math.hypot(dx, dy) / float(img_h)
        if torso < 0.02:                       # too small to trust (farther than about 10 m, or a bad detection)
            return None
        d = self.A / torso + self.B
        return d if self.MIN_M <= d <= self.MAX_M else None

    def fuse(self, picture, depth, depth_age_s=None):
        """Pick between the two readings. Returns (metres or None, which one was used)."""
        depth_ok = (depth is not None and self.MIN_M <= depth <= self.MAX_M
                    and (depth_age_s is None or depth_age_s <= self.depth_max_age_s))
        if depth_ok and picture is not None:
            # the depth reading can land on the wall behind the person. Only trust it when the two agree.
            if abs(depth - picture) <= max(self.agree_m, self.agree_ratio * picture):
                return depth, "depth"
            return picture, "picture (depth disagreed)"
        if depth_ok:
            return depth, "depth"
        if picture is not None:
            return picture, "picture"
        return None, "none"

    def update(self, landmarks, img_w, img_h, depth=None, depth_age_s=None, now=None):
        """One frame. Returns the smoothed distance in metres, or None when there is no reading."""
        now = time.monotonic() if now is None else now
        value, self.source = self.fuse(self.from_picture(landmarks, img_w, img_h), depth, depth_age_s)
        if value is None:
            return None
        if self._value is None or self._at is None or now - self._at > 1.0:
            self._value = value                # first reading, or the first after a gap
        else:
            self._value = (1.0 - self.smooth) * self._value + self.smooth * value
        self._at = now
        return self._value

    def reset(self):
        self._value, self._at, self.source = None, None, "none"


class DepthClient:
    """Asks k1_depth_server.py on the robot for the depth at the person's torso.
    It asks on its own thread, so a slow answer never holds up the camera loop."""

    def __init__(self, base_url, hz=10.0, timeout=0.3):
        self._base, self._timeout, self._period = base_url.rstrip("/"), timeout, 1.0 / hz
        self._lock = threading.Lock()
        self._points, self._points_at = None, 0.0
        self._depth, self._depth_at = None, None
        self.errors = 0
        self.info = ""
        try:
            with urlopen(self._base + "/info", timeout=2) as r:
                self.info = r.read().decode().strip()
                print("[depth] " + self.info.replace("\n", "  "))
        except Exception as e:  # noqa: BLE001
            print("[depth] no answer from %s (%s). Using the picture estimate only until it answers." % (self._base, e))
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_points(self, points):
        """points: list of (x, y) in 0..1 on the person's torso, or None when nobody is tracked."""
        with self._lock:
            self._points, self._points_at = points, time.monotonic()

    def latest(self):
        """(depth in metres or None, age of that reading in seconds or None)."""
        with self._lock:
            if self._depth_at is None:
                return None, None
            return self._depth, time.monotonic() - self._depth_at

    def _loop(self):
        while self._running:
            t0 = time.monotonic()
            with self._lock:
                pts = self._points if t0 - self._points_at < 0.5 else None
            if pts:
                q = quote(";".join("%.4f,%.4f" % p for p in pts), safe=",;")
                try:
                    with urlopen("%s/depth?pts=%s" % (self._base, q), timeout=self._timeout) as r:
                        ans = json.loads(r.read().decode())
                    with self._lock:
                        self._depth = ans.get("depth_m")
                        self._depth_at = time.monotonic() - float(ans.get("age_ms") or 0.0) / 1000.0
                except Exception:  # noqa: BLE001
                    self.errors += 1
                    with self._lock:
                        self._depth = None
            left = self._period - (time.monotonic() - t0)
            time.sleep(left if left > 0 else 0.0)

    def close(self):
        self._running = False


# ============================================================================
# Announcer: says the mode out loud
# ============================================================================

SOUND_FOR_STATE = {"FOLLOWING": "following", "STOPPED": "stopped", "NOT FOLLOWING": "not_following"}


class Announcer:
    """how: "off", "http" (k1_head_server.py plays it on the robot), "local" (this computer's speaker,
    handy for testing on the Mac), or "booster" (the SDK's PlaySound, when running on the robot)."""

    def __init__(self, how="off", base_url=None, client=None, sounds_dir=None):
        self.how, self._client = how, client
        self._base = base_url.rstrip("/") if base_url else None
        self._dir = sounds_dir or os.path.join(HERE, "..", "..", "head_tracking", "sounds")
        self._player = next((p for p in ("afplay", "paplay", "aplay") if shutil.which(p)), None)

    def say(self, state_name):
        name = SOUND_FOR_STATE.get(state_name, state_name)
        threading.Thread(target=self._say, args=(name,), daemon=True).start()   # never hold up the camera loop

    def _say(self, name):
        try:
            if self.how == "http":
                with urlopen("%s/say?name=%s" % (self._base, quote(name)), timeout=2.0) as r:
                    r.read()
            elif self.how == "booster":
                self._client.PlaySound(os.path.abspath(os.path.join(self._dir, name + ".wav")))
            elif self.how == "local" and self._player:
                subprocess.Popen([self._player, os.path.abspath(os.path.join(self._dir, name + ".wav"))],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:  # noqa: BLE001  (a missing sound must never stop the robot code)
            print("[say] %s: %s" % (type(e).__name__, e))


# ============================================================================
# The hook that gesture_head_track.py uses
# ============================================================================

def add_arguments(ap):
    """The command line options for following. gesture_head_track.py calls this."""
    g = ap.add_argument_group("following (off unless --follow is given)")
    g.add_argument("--follow", choices=["off", "print", "http", "booster"], default="off",
                   help="walk after the locked person. print = no robot, just show the commands. "
                        "http = through k1_head_server.py (--walk-url). booster = the SDK in this process")
    g.add_argument("--walk-url", default=None, help="k1_head_server.py address for walking (default: --head-url)")
    g.add_argument("--policy", default=DEFAULT_POLICY, help="the exported policy file")
    g.add_argument("--depth-url", default=None,
                   help="k1_depth_server.py address, e.g. http://<robot-ip>:8083. Without it the distance comes "
                        "from the size of the person in the picture")
    g.add_argument("--hfov-deg", type=float, default=K1_HFOV_DEG, help="camera's horizontal field of view")
    g.add_argument("--bearing-sign", type=float, default=1.0, choices=[1.0, -1.0],
                   help="-1 if a positive head yaw turns the head to the RIGHT on the robot")
    g.add_argument("--lost-hold", type=float, default=1.0,
                   help="keep walking on the last sighting for this many seconds, then stand still")
    g.add_argument("--camera-delay", type=float, default=0.0,
                   help="seconds between the camera seeing something and this program knowing it. 0 = no "
                        "correction. With a value (try 0.3), the robot's own motion over that time is taken "
                        "off the distance and bearing, which stops it rocking when the picture is old")
    g.add_argument("--say", choices=["off", "http", "local", "booster"], default="off",
                   help="say the mode out loud when it changes. http = the robot's speaker through k1_head_server.py")


class FollowHook:
    """Everything gesture_head_track.py needs, behind three calls: on_mode, on_frame, close."""

    def __init__(self, args, head=None):
        self.enabled = args.follow != "off"
        client = getattr(head, "_client", None)            # the SDK client of head_track.BoosterHead, if any
        head_url = getattr(args, "head_url", None)
        self.announcer = Announcer(args.say, base_url=args.walk_url or head_url, client=client)
        self.runner = self.depth = None
        self.estimator = DistanceEstimator()
        self.hfov_deg, self.bearing_sign = args.hfov_deg, args.bearing_sign
        self.distance = self.bearing = None
        if not self.enabled:
            return
        policy = Policy(args.policy)
        if args.follow == "print":
            walker = PrintWalker()
        elif args.follow == "http":
            walker = HttpWalker(args.walk_url or head_url)
        else:
            if client is None:
                raise SystemExit("--follow booster needs --head booster, so both use the same SDK connection")
            walker = BoosterWalker(client)
        self.runner = FollowRunner(policy, walker, lost_hold_s=args.lost_hold,
                                   camera_delay_s=getattr(args, "camera_delay", 0.0))
        if args.depth_url:
            self.depth = DepthClient(args.depth_url)
        self.runner.start()
        m = policy.meta
        print("[follow] policy %s  caps fwd %.2f back %.2f side %.2f turn %.2f  walker %s  distance from %s" % (
            m.get("name", "?"), policy.max_forward, policy.max_backward, policy.max_lateral, policy.max_yaw,
            args.follow, "depth + picture" if self.depth else "picture"))

    def on_mode(self, state_name):
        """Call when the gesture state changes ("FOLLOWING", "STOPPED" or "NOT FOLLOWING")."""
        self.announcer.say(state_name)
        if self.runner is not None:
            self.runner.set_mode(state_name)
            if state_name != "FOLLOWING":
                self.estimator.reset()

    def on_frame(self, target, head_yaw_rad, img_w, img_h, now=None):
        """Call every camera frame. target: the locked head_track.Person, or None when not seen."""
        if self.runner is None:
            return
        if target is None or not getattr(target, "landmarks", None):
            if self.depth is not None:
                self.depth.set_points(None)
            self.distance = self.bearing = None
            return
        depth = age = None
        if self.depth is not None:
            self.depth.set_points(self.estimator.torso_points(target.landmarks))
            depth, age = self.depth.latest()
        self.distance = self.estimator.update(target.landmarks, img_w, img_h, depth, age, now)
        self.bearing = bearing_from_head(head_yaw_rad, target.cx, self.hfov_deg, self.bearing_sign)
        self.runner.update_perception(self.distance, self.bearing, now)

    def status_text(self):
        if self.runner is None:
            return ""
        vx, vy, wz = self.runner.last_command
        dist = "--" if self.distance is None else "%.2f m (%s)" % (self.distance, self.estimator.source)
        return "walk %+.2f %+.2f %+.2f  dist %s" % (vx, vy, wz, dist)

    def close(self):
        if self.runner is not None:
            self.runner.stop()
        if self.depth is not None:
            self.depth.close()
