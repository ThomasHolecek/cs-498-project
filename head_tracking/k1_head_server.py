#!/usr/bin/env python3
"""
k1_head_server.py  -  runs ON the Booster K1 (or any Linux box with the Booster SDK).

Accepts head angles over HTTP and forwards them to B1LocoClient.RotateHead, so a
laptop that cannot install the Booster SDK (e.g. a Mac) can still drive the head.
Mirror image of k1_camera_stream.py: that one sends frames out, this one takes
commands in.

    robot:   python3 k1_head_server.py --iface eth0          # see `ip a` for the name
    laptop:  python head_track.py --source url --head http --head-url http://<robot-ip>:8081

Endpoints:
    GET /head?pitch=<rad>&yaw=<rad>     set head pose (radians by default)
    GET /center                         pitch=0, yaw=0
    GET /                               status

Walking (added for the following policy, OFF unless the server is started with --walk):
    GET /move?vx=<m/s>&vy=<m/s>&wz=<rad/s>   forward, sideways (left is +), turn (left is +)
    GET /stop                                stand still now
    The robot must already be in walking mode. This server never changes the robot's mode.
    If no /move arrives for 0.5 s, the server sends a stop by itself (the laptop froze, Wi-Fi dropped).

Smoother head (optional): start with --head-ms 150 and every head command glides to its angle over
150 ms (the SDK's RotateHeadWithTime) instead of jumping there (RotateHead).

Sound:
    GET /say?name=following             play sounds/following.wav on the robot's speaker
                                        (following, stopped, not_following come with the repo)

Safety: every command is clamped to the limits below before it reaches the SDK,
regardless of what the laptop sends. Adjust the limits once you know the real ones.
"""

import argparse
import math
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))

# Limits in degrees. Keep these conservative; the laptop has its own clamp too.   VERIFY
YAW_LIMIT_DEG = 45.0
PITCH_MIN_DEG = -20.0
PITCH_MAX_DEG = 20.0

# Walking limits. The same caps the following policy was trained with (follow_task/sim_core.py).
MAX_FORWARD = 0.4     # m/s
MAX_BACKWARD = 0.3    # m/s
MAX_SIDEWAYS = 0.2    # m/s
MAX_TURN = 1.0        # rad/s
WALK_TIMEOUT_S = 0.5  # no /move for this long -> the server sends a stop
# The real walker may not move at the speed it is told. Each command is multiplied by these just before the SDK.
# 1.0 = send the command as it is. 0.4 = send 40% of it (for a robot that walks 2.5 times too fast).
_scale = {"speed": 1.0, "turn": 1.0}

_client = None
_lock = threading.Lock()
_state = {"pitch": 0.0, "yaw": 0.0, "n": 0, "last_rc": None, "units": "radians", "head_ms": 0}
_walk = {"enabled": False, "cmd": (0.0, 0.0, 0.0), "at": 0.0, "n": 0, "timeouts": 0, "errors": 0, "last_error": ""}
_sound = {"dir": os.path.join(HERE, "sounds"), "backend": "auto", "n": 0, "last": ""}
_calls = []           # dry run only: every SDK call that would have been made, for tests


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def rotate_head(pitch_rad, yaw_rad):
    yaw_rad = _clamp(yaw_rad, -math.radians(YAW_LIMIT_DEG), math.radians(YAW_LIMIT_DEG))
    pitch_rad = _clamp(pitch_rad, math.radians(PITCH_MIN_DEG), math.radians(PITCH_MAX_DEG))
    p, y = pitch_rad, yaw_rad
    if _state["units"] == "degrees":
        p, y = math.degrees(p), math.degrees(y)
    with _lock:
        try:
            if _client is None:
                rc = None
                _calls.append(("RotateHeadWithTime", p, y, _state["head_ms"]) if _state["head_ms"] else ("RotateHead", p, y))
            elif _state["head_ms"]:      # glide to the new angle over head_ms instead of jumping to it
                rc = _client.RotateHeadWithTime(p, y, int(_state["head_ms"]))
            else:
                rc = _client.RotateHead(p, y)
        except Exception as e:  # noqa: BLE001  (the Python SDK raises on a failed call; don't drop the connection)
            rc = "%s: %s" % (type(e).__name__, e)
        _state.update(pitch=pitch_rad, yaw=yaw_rad, last_rc=rc)
        _state["n"] += 1
    return rc


# ---------------------------------------------------------------- walking

def _send_move(vx, vy, wz):
    """The one place that calls the SDK's Move. Returns "" on success or the error text."""
    try:
        with _lock:
            if _client is not None:
                _client.Move(float(vx), float(vy), float(wz))
            else:
                _calls.append(("Move", round(vx, 4), round(vy, 4), round(wz, 4)))
        return ""
    except Exception as e:  # noqa: BLE001
        _walk["errors"] += 1
        _walk["last_error"] = "%s: %s" % (type(e).__name__, e)
        return _walk["last_error"]


def move(vx, vy, wz):
    """Clamp and send a walking command. Returns (ok, text)."""
    if not _walk["enabled"]:
        return False, "walking is off. Start the server with --walk to allow it."
    if not all(math.isfinite(v) for v in (vx, vy, wz)):
        return False, "vx, vy and wz must be numbers"
    vx = _clamp(vx, -MAX_BACKWARD, MAX_FORWARD)
    vy = _clamp(vy, -MAX_SIDEWAYS, MAX_SIDEWAYS)
    wz = _clamp(wz, -MAX_TURN, MAX_TURN)
    sx, sy, sw = vx * _scale["speed"], vy * _scale["speed"], wz * _scale["turn"]
    err = _send_move(sx, sy, sw)
    _walk.update(cmd=(vx, vy, wz), at=time.monotonic())
    _walk["n"] += 1
    return (False, err) if err else (True, "ok vx=%.3f vy=%.3f wz=%.3f  sent %.3f %.3f %.3f" % (vx, vy, wz, sx, sy, sw))


def stop_walking(why="stop"):
    """Stand still. Sent even when walking is off, so it is always safe to call."""
    err = _send_move(0.0, 0.0, 0.0)
    _walk.update(cmd=(0.0, 0.0, 0.0), at=time.monotonic())
    return "stop failed: " + err if err else "ok stopped (%s)" % why


def _watchdog():
    """If the laptop goes quiet while the robot is walking, stop the robot."""
    while True:
        time.sleep(0.05)
        if any(_walk["cmd"]) and time.monotonic() - _walk["at"] > WALK_TIMEOUT_S:
            _walk["timeouts"] += 1
            print("[walk] no command for %.1f s, stopping" % WALK_TIMEOUT_S)
            stop_walking("timeout")


# ---------------------------------------------------------------- sound

def say(name):
    """Play sounds/<name>.wav on the robot. Returns text describing what happened."""
    if not name or any(c in name for c in "/\\.") or len(name) > 40:
        return "bad sound name"
    path = os.path.join(_sound["dir"], name + ".wav")
    if not os.path.exists(path):
        return "no such sound: " + path
    _sound["n"] += 1
    _sound["last"] = name
    backend = _sound["backend"]
    player = next((p for p in ("paplay", "aplay") if shutil.which(p)), None)
    if backend == "auto":
        backend = "player" if player else "sdk"
    if _client is None and backend == "sdk":
        _calls.append(("PlaySound", path))
        return "ok (dry run) " + name
    if backend == "player":
        if player is None:
            return "no paplay or aplay on this machine. Try --sound sdk"
        subprocess.Popen([player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "ok %s %s" % (player, name)

    def _play():          # the SDK call can take a moment, so keep it off the request thread
        try:
            with _lock:
                _client.PlaySound(path)
        except Exception as e:  # noqa: BLE001
            print("[say] PlaySound failed: %s: %s" % (type(e).__name__, e))
    threading.Thread(target=_play, daemon=True).start()
    return "ok sdk " + name


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, body):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            s = _state
            vx, vy, wz = _walk["cmd"]
            self._reply(200, f"ok  pitch={math.degrees(s['pitch']):+.1f}deg  yaw={math.degrees(s['yaw']):+.1f}deg  "
                             f"commands={s['n']}  last_rc={s['last_rc']}  sdk={'live' if _client else 'DRY RUN'}  "
                             f"walking={'ON' if _walk['enabled'] else 'off'}  move={vx:+.2f},{vy:+.2f},{wz:+.2f}  "
                             f"moves={_walk['n']}  timeouts={_walk['timeouts']}  errors={_walk['errors']}\n")
            return
        if url.path == "/center":
            rc = rotate_head(0.0, 0.0)
            self._reply(200, f"centered rc={rc}\n")
            return
        if url.path == "/head":
            q = parse_qs(url.query)
            try:
                pitch = float(q["pitch"][0])
                yaw = float(q["yaw"][0])
            except (KeyError, ValueError, IndexError):
                self._reply(400, "need /head?pitch=<rad>&yaw=<rad>\n")
                return
            rc = rotate_head(pitch, yaw)
            self._reply(200, f"rc={rc}\n")
            return
        if url.path == "/move":
            q = parse_qs(url.query)
            try:
                vx, vy, wz = float(q["vx"][0]), float(q["vy"][0]), float(q["wz"][0])
            except (KeyError, ValueError, IndexError):
                self._reply(400, "need /move?vx=<m/s>&vy=<m/s>&wz=<rad/s>\n")
                return
            ok, text = move(vx, vy, wz)
            self._reply(200 if ok else 403 if not _walk["enabled"] else 500, text + "\n")
            return
        if url.path == "/stop":
            self._reply(200, stop_walking() + "\n")
            return
        if url.path == "/say":
            q = parse_qs(url.query)
            self._reply(200, say(q.get("name", [""])[0]) + "\n")
            return
        self._reply(404, "not found\n")

    def log_message(self, *args):
        pass


def main():
    global _client
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0", help="network interface the SDK should bind to")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--degrees", action="store_true", help="pass degrees to RotateHead instead of radians")
    ap.add_argument("--dry-run", action="store_true", help="no SDK, just log commands (test the plumbing)")
    ap.add_argument("--head-ms", type=int, default=0,
                    help="0 (default) = RotateHead, the head jumps to each new angle. A value such as 150 = "
                         "RotateHeadWithTime, the head glides to each new angle over that many milliseconds")
    ap.add_argument("--walk", action="store_true",
                    help="allow /move to make the robot walk. Without this, walking commands are refused")
    ap.add_argument("--speed-scale", type=float, default=1.0,
                    help="multiply forward and sideways commands by this before the SDK (0 to 1). "
                         "Use it when the real robot walks faster than commanded")
    ap.add_argument("--turn-scale", type=float, default=1.0, help="the same for the turn command (0 to 1)")
    ap.add_argument("--sounds", default=_sound["dir"], help="folder with the .wav files for /say")
    ap.add_argument("--sound", choices=["auto", "player", "sdk"], default="auto",
                    help="how to play sounds: player = paplay/aplay, sdk = the SDK's PlaySound, "
                         "auto = player if one is installed, else sdk")
    args = ap.parse_args()
    _state["units"] = "degrees" if args.degrees else "radians"
    _state["head_ms"] = max(0, args.head_ms)
    _walk["enabled"] = args.walk
    _scale.update(speed=_clamp(args.speed_scale, 0.0, 1.0), turn=_clamp(args.turn_scale, 0.0, 1.0))
    _sound.update(dir=os.path.abspath(args.sounds), backend=args.sound)

    if not args.dry_run:
        from booster_robotics_sdk_python import ChannelFactory, B1LocoClient   # VERIFY names against SDK example
        ChannelFactory.Instance().Init(0, args.iface)
        _client = B1LocoClient()
        _client.Init()
        print(f"[sdk] connected on {args.iface}")
    else:
        print("[sdk] DRY RUN, commands will be logged only")
    print("[walk] speed scale %.2f, turn scale %.2f" % (_scale["speed"], _scale["turn"]))
    print("[walk] " + ("ON. Put the robot in walking mode yourself. This server will not change its mode."
                       if args.walk else "off (start with --walk to allow /move)"))

    threading.Thread(target=_watchdog, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    print(f"head server on http://0.0.0.0:{args.port}   (Ctrl+C to stop)")
    last = None
    try:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        while True:
            time.sleep(1.0)
            now = (_state["n"], _walk["n"])
            if now != last:
                last = now
                vx, vy, wz = _walk["cmd"]
                print(f"  pitch={math.degrees(_state['pitch']):+6.1f}  yaw={math.degrees(_state['yaw']):+6.1f}  "
                      f"n={_state['n']}  rc={_state['last_rc']}   move={vx:+.2f},{vy:+.2f},{wz:+.2f}  moves={_walk['n']}")
    except KeyboardInterrupt:
        pass
    finally:
        if _walk["enabled"]:
            print(stop_walking("server closing"))
        if _client is not None:
            rotate_head(0.0, 0.0)
        server.shutdown()


if __name__ == "__main__":
    main()
