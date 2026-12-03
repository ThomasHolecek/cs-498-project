#!/usr/bin/env python3
"""
k1_depth_server.py  -  runs ON the Booster K1 (needs ROS 2 and numpy).

Answers one question over HTTP: how far away is the thing at these points in the picture?
The following policy uses it for the distance to the person. The laptop sends the person's
torso landmarks, this returns the depth camera's reading there.

    robot:   source /opt/ros/humble/setup.bash
             python3 k1_depth_server.py --list                  # show image topics
             python3 k1_depth_server.py --probe                 # print what the depth camera really sends, then exit
             python3 k1_depth_server.py --depth-topic <depth topic>
    laptop:  python gesture_head_track.py ... --follow http --depth-url http://<robot-ip>:8083

Endpoints:
    GET /depth?pts=0.48,0.40;0.55,0.41;...   points are x,y in 0..1 of the picture (MediaPipe's normalised
                                              landmarks). Answers JSON: {"depth_m": 1.23, "valid": 4, "age_ms": 31}
                                              depth_m is null when no point has a valid reading.
    GET /info                                 what the depth image looks like right now (size, units, how much is valid)

READ THIS FIRST. In both K1 recording sessions in data/ (14 and 18 Nov) the depth columns are empty:
depth frames arrived, but not one landmark got a valid reading. So the depth path has never been seen
to work on this robot. `--probe` prints the raw numbers the camera sends so the cause can be found in
a minute. Two likely causes are handled here:
  - a 32FC1 image in millimetres (every value was above the 10 m cut-off): detected and converted
  - the depth image not lining up with the colour image: /info reports the valid share so it shows up
Until --probe shows sensible distances, the follow code falls back to estimating the distance
from the size of the person in the picture, which does work.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

MIN_M, MAX_M = 0.15, 10.0     # readings outside this are treated as "no reading"


class DepthStore:
    """Keeps the newest depth image and answers point queries. No ROS in here, so it can be tested anywhere."""

    def __init__(self, patch=3):
        self.patch = patch
        self._lock = threading.Lock()
        self._depth = None          # float32 metres
        self._at = None
        self._raw = {}
        self.frames = 0

    def set_raw(self, array, encoding):
        """array: the image as the camera sent it (uint16 or float32). encoding: the ROS encoding name."""
        enc = encoding.lower()
        raw = np.asarray(array)
        finite = raw[np.isfinite(raw)] if raw.dtype.kind == "f" else raw.reshape(-1)
        positive = finite[finite > 0]
        med = float(np.median(positive)) if positive.size else 0.0
        if enc in ("16uc1", "mono16"):
            metres, units = raw.astype(np.float32) * 0.001, "millimetres (16UC1)"
        elif enc == "32fc1":
            if med > 20.0:          # nobody stands 20 m away indoors: these are millimetres
                metres, units = raw.astype(np.float32) * 0.001, "millimetres (32FC1, converted)"
            else:
                metres, units = raw.astype(np.float32), "metres (32FC1)"
        else:
            raise ValueError("unsupported depth encoding %r (expected 16UC1 or 32FC1)" % encoding)
        valid = np.isfinite(metres) & (metres > MIN_M) & (metres < MAX_M)
        with self._lock:
            self._depth, self._at = metres, time.monotonic()
            self.frames += 1
            self._raw = {
                "encoding": encoding, "units": units, "height": int(raw.shape[0]), "width": int(raw.shape[1]),
                "raw_min": float(positive.min()) if positive.size else 0.0,
                "raw_median": med, "raw_max": float(positive.max()) if positive.size else 0.0,
                "zero_or_invalid_share": round(1.0 - float(positive.size) / max(1, raw.size), 3),
                "usable_share": round(float(valid.mean()), 3),
                "centre_m": self._sample(metres, 0.5, 0.5, 6),
            }

    def _sample(self, depth, xn, yn, radius):
        h, w = depth.shape
        x, y = int(round(xn * (w - 1))), int(round(yn * (h - 1)))
        if not (0 <= x < w and 0 <= y < h):
            return None
        patch = depth[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        vals = patch[np.isfinite(patch) & (patch > MIN_M) & (patch < MAX_M)]
        return round(float(np.median(vals)), 3) if vals.size else None

    def query(self, points):
        """points: list of (x, y) in 0..1. Returns {"depth_m", "valid", "age_ms"}: the median over the points."""
        with self._lock:
            depth, at = self._depth, self._at
        if depth is None:
            return {"depth_m": None, "valid": 0, "age_ms": None, "error": "no depth image yet"}
        vals = [v for v in (self._sample(depth, x, y, self.patch) for x, y in points) if v is not None]
        return {"depth_m": round(float(np.median(vals)), 3) if vals else None, "valid": len(vals),
                "age_ms": round((time.monotonic() - at) * 1000.0, 1)}

    def info(self):
        with self._lock:
            d = dict(self._raw)
            d["frames"] = self.frames
            d["age_ms"] = None if self._at is None else round((time.monotonic() - self._at) * 1000.0, 1)
        return d


def parse_points(text):
    """"0.48,0.40;0.55,0.41" -> [(0.48, 0.40), (0.55, 0.41)]. At most 16 points."""
    pts = []
    for part in text.split(";")[:16]:
        x, y = part.split(",")
        pts.append((float(x), float(y)))
    return pts


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, obj):
            data = (json.dumps(obj) + "\n").encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/info"):
                self._reply(200, store.info())
                return
            if url.path == "/depth":
                try:
                    pts = parse_points(parse_qs(url.query)["pts"][0])
                except (KeyError, ValueError, IndexError):
                    self._reply(400, {"error": "need /depth?pts=x,y;x,y with x and y between 0 and 1"})
                    return
                self._reply(200, store.query(pts))
                return
            self._reply(404, {"error": "not found"})

        def log_message(self, *args):
            pass
    return Handler


def serve(store, port):
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(store))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def image_array(msg):
    """sensor_msgs/Image -> numpy array in the camera's own units (no conversion)."""
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
    if enc == "32fc1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
    raise ValueError("unsupported depth encoding %r (expected 16UC1 or 32FC1)" % msg.encoding)


def main():
    ap = argparse.ArgumentParser(description="Serve the K1 depth camera's distance at given picture points.")
    ap.add_argument("--depth-topic", help="ROS 2 depth image topic (default: the first one with 'depth' in its name)")
    ap.add_argument("--list", action="store_true", help="list image topics and exit")
    ap.add_argument("--probe", action="store_true", help="print what the depth camera sends for a few seconds, then exit")
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--patch", type=int, default=3, help="patch radius in pixels around each point (median of the patch)")
    args = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from k1_camera_stream import image_topics

    rclpy.init()
    node = Node("k1_depth_server")
    topics = image_topics(node)
    if args.list or not topics:
        print("image topics:" if topics else "no image topics found - is the camera bridge running?")
        for n, t in topics:
            print("  %s  [%s]" % (n, t))
        node.destroy_node()
        rclpy.shutdown()
        return
    types = dict(topics)
    topic = args.depth_topic or next((n for n, _ in topics if "depth" in n.lower()), None)
    if topic is None or topic not in types:
        raise SystemExit("depth topic %r not found. Found: %s" % (topic, [n for n, _ in topics]))
    if types[topic].endswith("CompressedImage"):
        raise SystemExit("compressed depth topics aren't supported. Use the raw sensor_msgs/Image depth topic.")

    store = DepthStore(args.patch)
    warned = [False]

    def on_depth(msg):
        try:
            store.set_raw(image_array(msg), msg.encoding)
        except ValueError as e:
            if not warned[0]:
                print(e)
                warned[0] = True

    node.create_subscription(Image, topic, on_depth, qos_profile_sensor_data)
    if not args.probe:
        serve(store, args.port)
        print("depth %s on http://0.0.0.0:%d/depth?pts=x,y;x,y   (Ctrl+C to stop)" % (topic, args.port))

    t0 = last = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if time.time() - last >= (1.0 if args.probe else 5.0):
                last = time.time()
                i = store.info()
                if not i.get("encoding"):
                    print("  no depth image yet on %s" % topic)
                else:
                    print("  %(width)dx%(height)d %(encoding)s  read as %(units)s  raw min/median/max "
                          "%(raw_min).1f / %(raw_median).1f / %(raw_max).1f  usable %(usable_share).0f%%  "
                          "centre %(centre_m)s m" % dict(i, usable_share=100 * i["usable_share"]))
            if args.probe and time.time() - t0 > 6:
                print("\nStand 1 to 2 m in front of the robot and run --probe again. 'centre' should be your distance.\n"
                      "If 'usable' is near 0%, the depth image is empty or in units this script does not know.")
                break
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
