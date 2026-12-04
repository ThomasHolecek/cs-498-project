"""
gesture_head_track.py  -  the gesture classifier drives the head tracker

One camera, one MediaPipe pass per frame (pose for up to 4 people + hands), then:
    come_here  ->  lock the head onto the person who gestured       state FOLLOWING
    stop       ->  stay locked, the head keeps tracking them        state STOPPED
    come_here  ->  (while STOPPED) resume                           state FOLLOWING
    shoo       ->  release the lock, head back to center            state NOT FOLLOWING
STOPPED stays STOPPED until come_here or shoo. It does not time out (gesture_common.STOP_TIMEOUT_S = None).
Gestures are recognised at once, but the state changes at most once per gesture_common.MIN_STATE_S;
a gesture that comes sooner waits and is applied when that time is up.
(the transitions are gesture_common.next_state, shared with live_gestures.py)
If the locked person is out of view for --lost-release seconds, the lock is released too.

Whose gestures get read:
    no lock  ->  whoever is nearest the frame center (same pick as the 'l' key)
    locked   ->  only the locked person, so a bystander can't stop or shoo the robot

Walking: add --follow to walk after the locked person with the trained following policy
(follow_policy/deploy/follow_runner.py). It is off by default, so without it nothing here changed.
    FOLLOWING      the policy drives: keep about 1.0 to 1.3 m from the person
    STOPPED        stand still (the head keeps tracking)
    NOT FOLLOWING  stand still
  No robot, just print the walking commands:
       python gesture_head_track.py --source webcam --head print --follow print
  The Mac path. On the robot (the robot must already be in walking mode):
       python3 head_tracking/k1_head_server.py --iface <iface> --walk
       python3 k1_depth_server.py --depth-topic <depth topic>        (optional, see that file)
     then on the laptop add:   --follow http --say http [--depth-url http://<robot-ip>:8083]
  On the robot, headless:      --head booster --follow booster --say booster

Runs the same three ways as head_tracking/head_track.py:
  1. Laptop, no robot:
       python gesture_head_track.py --source webcam --head print
  2. Laptop brain (the Mac path). On the robot:
       python3 k1_camera_stream.py --topic <color topic>
       python3 head_tracking/k1_head_server.py --iface <iface>
     then on the laptop:
       python gesture_head_track.py --source url --url http://<robot-ip>:8080/stream.mjpg \
                                    --head http --head-url http://<robot-ip>:8081
  3. On the robot, headless (needs torch installed on the robot):
       python3 gesture_head_track.py --source ros2 --topic <color topic> --head booster --iface <iface> --no-window
     and open http://<robot-ip>:8082 on the laptop to watch.

Needs the same files as live_gestures.py: pose_landmarker_full.task and gesture_recognizer.task
in this folder, and models/gesture_gru.pt from train_gestures.py.

Keys (window) or buttons at http://<this-machine>:8082:
    l lock onto the person nearest center   r release   c center the head   q quit
"""

import argparse
import csv
import logging
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "head_tracking"))

import head_track as ht  # noqa: E402
from gesture_common import (FOLLOWING, MODEL_DIR, NOT_FOLLOWING, STATE_COLORS, STOPPED, StateHold,  # noqa: E402
                            clip_features, draw_landmarks, next_state, open_camera, state_text, stop_left)
from gesture_model import load_checkpoint  # noqa: E402
from record_gestures import COLUMNS, POSE_MODEL, Detector, assign_hands, make_row  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "follow_policy", "deploy"))
import follow_runner  # noqa: E402  (the following policy: numpy only)

MAX_PEOPLE = 2     # enough to tell the locked person from a bystander. Measured on a laptop: 1 -> 2 costs ~30%
                   # per frame (54 -> 71 ms), 2 -> 4 costs nothing more with 1-2 people in view
COOLDOWN_S = 1.5   # don't fire the same command again within this time (same as live_gestures.py)
STOP_GRACE_S = 1.0  # ignore "shoo" this long after "stop" fired: lowering the hand after stop reads as shoo
MIN_BODY = 0.5      # classify only if the body is in at least half the window, like train_gestures --min-detect;
                    # the model never saw empty windows and calls them "stop"
NO_POSE = SimpleNamespace(pose_landmarks=[])
NO_HANDS = SimpleNamespace(hand_landmarks=[], handedness=[], gestures=[])


class MultiDetector(Detector):
    """record_gestures.Detector (the same models the classifier was trained on), except the
    pose model finds up to MAX_PEOPLE people so the head tracker can tell them apart."""

    @staticmethod
    def _make(which):
        if which != "pose":
            return Detector._make(which)
        vision = mp.tasks.vision
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=MAX_PEOPLE,
        ))


def to_person(lms):
    """One person's pose landmarks -> head_track.Person (same as PoseDetector.detect does)."""
    visible = [lm for lm in lms if (lm.visibility or 0.0) > 0.5]
    if not visible:
        return None
    ls, rs = lms[ht.LEFT_SHOULDER], lms[ht.RIGHT_SHOULDER]
    return ht.Person(
        cx=(ls.x + rs.x) / 2.0, cy=(ls.y + rs.y) / 2.0,
        x0=max(0.0, min(lm.x for lm in visible)), y0=max(0.0, min(lm.y for lm in visible)),
        x1=min(1.0, max(lm.x for lm in visible)), y1=min(1.0, max(lm.y for lm in visible)),
        landmarks=lms,
    )


def hands_of(person, people, hands, w, h):
    """Only this person's hands (at most one per arm), so a bystander's hand is never read as theirs.
    Each hand is matched to the person's elbow -> wrist, and a hand that fits someone else's arm
    better is left to them (record_gestures.assign_hands)."""
    others = [p.landmarks for p in people if p is not person]
    sides = assign_hands(SimpleNamespace(pose_landmarks=[person.landmarks]), hands, w, h, others)
    keep = sorted(sides.values())
    return SimpleNamespace(hand_landmarks=[hands.hand_landmarks[k] for k in keep],
                           handedness=[hands.handedness[k] for k in keep],
                           gestures=[hands.gestures[k] for k in keep] if hands.gestures else [])


def add_settings(control, tracker, hold, tune, args, follow):
    """Sliders on the browser page (Settings button) for the numbers worth tuning at the robot.
    Changes apply at once and are written to the run log; they are lost on restart."""
    def attr(obj, name, scale=1.0):
        return (lambda: getattr(obj, name) / scale), (lambda v: setattr(obj, name, v * scale))

    def key(d, k):
        return (lambda: d[k]), (lambda v: d.__setitem__(k, v))

    deg = math.radians(1.0)
    head = "Head tracking"
    control.add_setting("classic_head", "classic head (0 = smooth, 1 = classic)", 0, 1, 1,
                        lambda: float(tracker.mode == "classic"),
                        lambda v: tracker.use_mode("classic" if v >= 0.5 else "smooth"), head,
                        "1 = the original controller (small fixed steps), to compare. The sliders below are for smooth")
    control.add_setting("delay_s", "picture delay (s)", 0.0, 0.6, 0.01, *attr(tracker, "delay_s"), head,
                        "how old a picture is when it arrives. Too high: overshoots. Too low: lags behind")
    control.add_setting("catch_up", "catch-up (1/s)", 0.2, 5.0, 0.1, *attr(tracker, "catch_up"), head,
                        "how hard it closes the gap to the person, on top of matching their speed")
    control.add_setting("filter_pos_s", "position smoothing (s)", 0.05, 1.5, 0.05, *attr(tracker, "filter_pos_s"), head,
                        "higher = smoother but laggier")
    control.add_setting("filter_vel_s", "speed smoothing (s)", 0.3, 6.0, 0.1, *attr(tracker, "filter_vel_s"), head,
                        "higher = steadier head speed, slower to react to direction changes")
    control.add_setting("max_rate_deg", "max head speed (deg/s)", 10, 180, 5, *attr(tracker, "max_rate", deg), head)
    control.add_setting("max_accel_deg", "max head accel (deg/s^2)", 30, 900, 10, *attr(tracker, "max_accel", deg), head,
                        "lower = gentler starts and stops")
    control.add_setting("hold_deg", "hold still within (deg)", 0.0, 10.0, 0.5, *attr(tracker, "hold_deg"), head,
                        "a person standing this close to the centre does not move the head")
    g = "Gestures"
    control.add_setting("threshold", "gesture threshold", 0.5, 0.99, 0.01, *key(tune, "threshold"), g,
                        "confidence needed to fire a command")
    control.add_setting("cooldown_s", "repeat cooldown (s)", 0.2, 4.0, 0.1, *key(tune, "cooldown"), g,
                        "the same command does not fire again within this time")
    control.add_setting("min_state_s", "min time between states (s)", 0.0, 4.0, 0.1, *attr(hold, "hold_s"), g)
    control.add_setting("lost_release", "release after lost (s, 0 = never)", 0.0, 10.0, 0.5, *attr(args, "lost_release"), g)
    if follow.runner is not None:
        w = "Walking"
        control.add_setting("speed_scale", "walking speed (x policy)", 0.0, 1.0, 0.05, *attr(follow.runner, "speed_scale"), w,
                            "multiplies every walking command. Start low for the first tests")
        control.add_setting("camera_delay", "walk camera delay (s)", 0.0, 0.8, 0.05, *attr(follow.runner, "camera_delay_s"), w,
                            "takes the robot's own motion off old pictures; stops it rocking")
        control.add_setting("lost_hold_s", "stand still after lost (s)", 0.2, 3.0, 0.1, *attr(follow.runner, "lost_hold_s"), w)


class FrameLog:
    """run_logs/<run>_frames.csv: one row per frame with what every part saw and did, for looking into a run later."""

    def __init__(self, path, labels):
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._labels = labels
        self._w.writerow(["t_s", "fps", "state", "locked", "target_seen", "people", "reader_seen"]
                         + [f"p_{lb}" for lb in labels]
                         + ["fired", "applied", "head_pitch_deg", "head_yaw_deg", "person_yaw_deg", "person_yaw_speed_dps",
                            "dist_m", "dist_source", "bearing_deg", "walk_vx", "walk_vy", "walk_wz", "walk_status"])
        self._n = 0
        print("[log] per-frame log:", path)

    def write(self, t, fps, state, tracker, target, people, reader_seen, probs, fired, applied, follow):
        est = tracker.pursuit_estimate()
        r = follow.runner
        vx, vy, wz = r.last_command if r is not None else ("", "", "")
        f3 = lambda v: "" if v is None or v == "" else f"{v:.3f}"   # noqa: E731
        self._w.writerow([f"{t:.3f}", f"{fps:.1f}", state, int(tracker.locked), int(target is not None), len(people),
                          int(reader_seen)] + [f"{p:.3f}" for p in probs]
                         + [fired or "", applied or "", f"{math.degrees(tracker.pitch):.2f}", f"{math.degrees(tracker.yaw):.2f}",
                            f"{est[0]:.2f}" if est else "", f"{est[1]:.2f}" if est else "",
                            f3(follow.distance), follow.estimator.source if follow.enabled else "",
                            "" if follow.bearing is None else f"{math.degrees(follow.bearing):.2f}",
                            f3(vx), f3(vy), f3(wz), r.status if r is not None else ""])
        self._n += 1
        if self._n % 30 == 0:
            self._f.flush()

    def close(self):
        self._f.close()


def moved(a, b):
    """How far apart two Persons' boxes are (normalized), same measure as HeadTracker.choose_target."""
    (ax, ay), (bx, by) = a.box_center, b.box_center
    return math.hypot(ax - bx, ay - by)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["webcam", "url", "ros2"], default="webcam")
    ap.add_argument("--cam", type=int, default=0, help="webcam index")
    ap.add_argument("--url", default="http://192.168.10.102:8080/stream.mjpg",
                    help="MJPEG stream URL from k1_camera_stream.py on the robot")
    ap.add_argument("--topic", default="/camera/color/image_raw", help="ROS2 image topic (on the robot)")
    ap.add_argument("--head", choices=["print", "booster", "http"], default="print")
    ap.add_argument("--head-mode", choices=["smooth", "classic"], default="smooth",
                    help="smooth = follows at the person's pace (default). classic = the original small fixed steps. "
                         "Also switchable live on the browser page (Settings)")
    ap.add_argument("--iface", default="eth0", help="network interface for the Booster SDK (--head booster)")
    ap.add_argument("--head-url", default="http://192.168.10.102:8081", help="k1_head_server.py address (--head http)")
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "gesture_gru.pt"))
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--lost-release", type=float, default=3.0,
                    help="release the lock after the locked person is out of view this many seconds (0 = never)")
    ap.add_argument("--no-window", action="store_true", help="headless; use the browser page instead")
    ap.add_argument("--no-control", action="store_true", help="disable the HTTP control/view server")
    ap.add_argument("--control-port", type=int, default=8082)
    ap.add_argument("--save", action="store_true", help="save the annotated view to run_logs/*.mp4")
    follow_runner.add_arguments(ap)   # --follow, --walk-url, --depth-url, --say ...
    args = ap.parse_args()
    args.model = os.path.abspath(args.model)
    os.chdir(HERE)   # Detector loads the .task models from this folder

    if not os.path.exists(args.model):
        raise SystemExit(f"No gesture model at {args.model}. Train one with train_gestures.py first.")
    model, ckpt = load_checkpoint(args.model)
    labels, window_s, seq_len = ckpt["labels"], ckpt["window_s"], ckpt["seq_len"]
    mean, std = ckpt["mean"], ckpt["std"]
    elbow, palm = ckpt.get("elbow", False), ckpt.get("palm", False)   # features the model was trained with

    # Frames. url/webcam use open_camera, which always hands back the NEWEST frame from a
    # stream; a stale backlog would make the head chase where you were a second ago.
    if args.source == "ros2":
        source = ht.Ros2ImageSource(args.topic)
    else:
        source = open_camera(str(args.cam) if args.source == "webcam" else args.url)
        if not source.isOpened():
            raise SystemExit(f"Could not open {args.source} {args.cam if args.source == 'webcam' else args.url}")

    if args.head == "print":
        head = ht.PrintHead()
    elif args.head == "booster":
        head = ht.BoosterHead(args.iface)
    else:
        head = ht.HttpHead(args.head_url)

    follow = follow_runner.FollowHook(args, head)   # does nothing unless --follow / --say is given
    detect = MultiDetector()
    tracker = ht.HeadTracker()
    tracker.use_mode(args.head_mode)
    control = None if args.no_control else ht.RemoteControl(args.control_port)

    log_dir = os.path.join(HERE, "run_logs")
    os.makedirs(log_dir, exist_ok=True)
    run_name = datetime.now().strftime("gesture_head_%Y%m%d_%H%M%S")
    logging.basicConfig(filename=os.path.join(log_dir, run_name + ".log"),
                        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger()
    logger.info("source %s, head %s, model %s", args.source, args.head, args.model)

    state = {"mode": NOT_FOLLOWING, "stopped_at": 0.0}   # stopped_at: when the last stop fired (stop timer)
    hold = StateHold()   # recognise gestures at once, but don't flip the state back and forth
    tune = {"threshold": args.threshold, "cooldown": COOLDOWN_S}   # changeable from the browser page
    if control is not None:
        add_settings(control, tracker, hold, tune, args, follow)

        def log_setting(name, old, new):
            print(f"[setting] {name}: {old:g} -> {new:g}")
            logger.info("setting %s: %g -> %g", name, old, new)
        control.on_setting = log_setting
    frame_log = FrameLog(os.path.join(log_dir, run_name + "_frames.csv"), labels)

    def set_mode(new, why):
        if new != state["mode"]:
            print(f"[state] {state['mode']} -> {new}  ({why})")
            logger.info("state %s -> %s (%s)", state["mode"], new, why)
            state["mode"] = new
            hold.changed(time.monotonic())
            follow.on_mode(new)   # FOLLOWING = the policy walks, STOPPED / NOT FOLLOWING = stand still

    def send(pitch, yaw):
        try:
            head.send(pitch, yaw)
        except Exception as e:  # noqa: BLE001  (a flaky SDK/HTTP call should not kill the loop)
            print(f"[head] send failed: {type(e).__name__}: {e}")

    def lock(person, why):
        tracker.lock_on(person)
        set_mode(FOLLOWING, why)

    def release(why):
        tracker.release()
        send(*tracker.center())
        set_mode(NOT_FOLLOWING, why)
        # shoo only releases the lock and stops. The robot does not back away (decided 1 Dec 2026).

    def on_gesture(cmd, person, now):
        new = next_state(state["mode"], cmd)
        if new == STOPPED and cmd == "stop":
            state["stopped_at"] = now      # start / restart the stop timer
        if new == state["mode"]:
            return
        if new == FOLLOWING and not tracker.locked:
            lock(person, cmd)
        elif new == NOT_FOLLOWING:
            release(cmd)
        else:
            set_mode(new, cmd)

    def do(cmd, people):
        """Manual commands from a key or the browser page."""
        if cmd == "lock":
            p = ht.nearest_to_center(people)
            if p is not None:
                lock(p, "manual")
            else:
                print("[lock] nobody in frame to lock onto")
        elif cmd == "release":
            release("manual")
        elif cmd == "center":
            send(*tracker.center())
        return cmd == "quit"

    buf = deque()                  # last window_s of landmark rows for the person being read
    probs = np.zeros(len(labels))
    reader = None                  # the person whose gestures are being read
    last_fired, last_fired_at = None, -1e9
    stop_seen_at = -1e9
    lost_since = None
    writer = None
    start = last_t = time.monotonic()
    fps = 0.0
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                if args.source == "ros2":   # no frame from the topic yet
                    time.sleep(0.01)
                    continue
                break
            now = time.monotonic()
            ts = int((now - start) * 1000)
            h, w = frame.shape[:2]
            pose, hands = detect(frame)
            people = [p for p in map(to_person, pose.pose_landmarks) if p is not None]

            quit_now = False
            if control is not None:
                for cmd in control.pop_commands():
                    quit_now |= do(cmd, people)

            # ---- head: same as head_track.py
            target = tracker.choose_target(people) if tracker.locked else None
            send(*tracker.update(target))
            if tracker.locked and target is None:
                lost_since = lost_since or now
                if args.lost_release and now - lost_since > args.lost_release:
                    release("lost")
            else:
                lost_since = None

            # ---- following: where the person is (distance, bearing) for the walking policy
            # the head yaw when this picture was taken, not the one just sent: the head keeps turning
            follow.on_frame(target, tracker.pose_when_taken(now)[1], w, h, now)

            # ---- gestures: read one person (see top of file), same classifier loop as live_gestures.py
            cur = target if tracker.locked else ht.nearest_to_center(people)
            if cur is not None:
                if reader is not None and moved(cur, reader) > tracker.max_jump:
                    buf.clear()            # now reading someone else; don't mix their motion
                    probs[:] = 0
                reader = cur
                pose_cur = SimpleNamespace(pose_landmarks=[cur.landmarks])
                hands_cur = hands_of(cur, people, hands, w, h)
            else:
                pose_cur, hands_cur = NO_POSE, NO_HANDS
            buf.append(make_row({}, len(buf), ts, w, h, pose_cur, hands_cur))
            while buf and ts - buf[0]["t_ms"] > window_s * 1000:
                buf.popleft()

            command = None
            body = sum("pose0_x" in r for r in buf) / len(buf)   # make_row only fills pose columns when there's a body
            if body < MIN_BODY:
                probs[:] = 0
            elif len(buf) > 2 and ts - buf[0]["t_ms"] >= 0.9 * window_s * 1000:
                x = (clip_features(pd.DataFrame(list(buf), columns=COLUMNS), seq_len, elbow, palm) - mean) / std
                with torch.no_grad():
                    p = torch.softmax(model(torch.tensor(x[None], dtype=torch.float32)), 1)[0].numpy()
                probs = 0.5 * probs + 0.5 * p   # smooth over frames
                top = int(probs.argmax())
                if labels[top] != "none" and probs[top] >= tune["threshold"]:
                    command = labels[top]
                if command == "stop":
                    stop_seen_at = now
                elif command == "shoo" and now - stop_seen_at < STOP_GRACE_S:
                    command = None             # the hand coming down after "stop", not a real shoo
                    buf.clear()                # drop that motion so it isn't read again
                    probs[:] = 0

            fired = None
            if command and (command != last_fired or now - last_fired_at > tune["cooldown"]):
                fired = command
                print(f"command: {command} (p={probs.max():.2f})")
                logger.info("command %s (p=%.2f)", command, probs.max())
                last_fired, last_fired_at = command, now
                if command != "stop":
                    buf.clear()            # don't re-detect the same motion
                    probs[:] = 0
                hold.push(command)
            apply = hold.pop(state["mode"], now)   # the command, once the state is allowed to change
            if apply:
                on_gesture(apply, reader, now)
            if state["mode"] == STOPPED and stop_left(STOPPED, state["stopped_at"], now) <= 0:
                set_mode(FOLLOWING, "stop timer ran out")
            frame_log.write(now - start, fps, state["mode"], tracker, target, people, cur is not None, probs,
                            fired, apply, follow)

            # ---- view
            now2 = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now2 - last_t))
            last_t = now2
            draw_landmarks(frame, pose_cur, hands_cur)   # skeleton = the person being read
            ht.draw_overlay(frame, people, target, tracker, fps)
            for i, lb in enumerate(labels):
                y = 60 + 24 * i
                cv2.rectangle(frame, (110, y - 14), (110 + int(150 * probs[i]), y + 2), (0, 200, 0), -1)
                cv2.putText(frame, lb, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            mode_txt = state_text(state["mode"], state["stopped_at"], now)
            cv2.putText(frame, mode_txt, (10, 66 + 24 * len(labels)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, STATE_COLORS[state["mode"]], 2)
            if follow.enabled:
                cv2.putText(frame, follow.status_text(), (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if last_fired and now - last_fired_at < 1.0:
                cv2.putText(frame, last_fired.upper(), (10, h - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

            if control is not None:
                lock_txt = "LOCKED" if tracker.locked else "no lock"
                if tracker.locked and target is None:
                    lock_txt = "LOCKED (lost)"
                control.publish_frame(frame, f"{mode_txt}  {lock_txt}  yaw {math.degrees(tracker.yaw):+.1f}  "
                                             f"pitch {math.degrees(tracker.pitch):+.1f}  {fps:.0f} fps  "
                                             f"{len(people)} people  last {last_fired or '-'}  {follow.status_text()}")
            if args.save:
                if writer is None:
                    path = os.path.join(log_dir, run_name + ".mp4")
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                    print("saving to", path)
                writer.write(frame)
            if not args.no_window:
                cv2.imshow("K1 gestures + head tracking", frame)
                key = cv2.waitKey(1) & 0xFF
                keymap = {ord("l"): "lock", ord("r"): "release", ord("c"): "center", ord("q"): "quit"}
                if key in keymap:
                    quit_now |= do(keymap[key], people)
            if quit_now:
                break
    finally:
        follow.close()            # stop walking first
        send(*tracker.center())
        frame_log.close()
        source.release()
        if control is not None:
            control.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()