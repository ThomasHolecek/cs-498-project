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
            follow.on_frame(target, tracker.yaw, w, h, now)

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
                if labels[top] != "none" and probs[top] >= args.threshold:
                    command = labels[top]
                if command == "stop":
                    stop_seen_at = now
                elif command == "shoo" and now - stop_seen_at < STOP_GRACE_S:
                    command = None             # the hand coming down after "stop", not a real shoo
                    buf.clear()                # drop that motion so it isn't read again
                    probs[:] = 0

            if command and (command != last_fired or now - last_fired_at > COOLDOWN_S):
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
        source.release()
        if control is not None:
            control.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()