# Run the trained gesture classifier live on a camera, using a sliding window
# the same length as the training crops. Without a trained model it still shows
# the landmarks and MediaPipe's built-in gestures, to check detection.
#
#   python live_gestures.py [--camera 0] [--threshold 0.8] [--save]
#   python live_gestures.py --camera http://<robot-ip>:8080/stream.mjpg --save   # K1 camera
#
# On the robot (no screen): run it there and open http://<robot-ip>:8080 in your laptop's browser to see
# the camera, the landmarks and what gesture it currently thinks you are doing:
#   python live_gestures.py --web --ros-topic <colour topic>      # ROS2 sourced; list topics: ros2 topic list
#   python live_gestures.py --web --camera 0                      # or any webcam, to try it on a laptop

import argparse
import logging
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch

from gesture_common import (FOLLOWING, HERE, MODEL_DIR, NOT_FOLLOWING, STATE_COLORS, STOPPED, StateHold,
                            clip_features, draw_landmarks, next_state, open_camera, stop_left, state_text)
from gesture_model import load_checkpoint
from record_gestures import COLUMNS, Detector, WebUI, make_row, ros_frames

COOLDOWN_S = 1.5  # don't fire the same command again within this time

LIVE_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>live gestures</title>
<style>body{margin:0;background:#111;color:#eee;font:16px sans-serif;text-align:center}
img{width:100%;max-width:960px;display:block;margin:0 auto}
#big{font-size:56px;font-weight:700;margin:8px 0 0;letter-spacing:1px}
#sub{color:#aaa;min-height:22px}
#bars{max-width:560px;margin:12px auto;text-align:left}
.row{display:flex;align-items:center;margin:5px 0}.row span{width:110px}
.track{flex:1;background:#2a2a2a;height:18px;border-radius:4px;overflow:hidden}
.fill{height:100%;background:#3a3;width:0}.pct{width:52px;text-align:right}
#fired{height:34px;font-size:26px;color:#ff0}small{color:#888}
#state{font-size:30px;font-weight:700;margin-top:10px}</style>
<img src="/stream.mjpg">
<div id=state>-</div><div id=big>-</div><div id=sub></div><div id=fired></div><div id=bars></div>
<small id=info></small>
<script>
const bars=document.getElementById("bars");let built=false;
function build(labels){bars.innerHTML="";for(const l of labels){const r=document.createElement("div");r.className="row";
  r.innerHTML="<span>"+l+"</span><div class=track><div class=fill id=f_"+l+"></div></div><div class=pct id=p_"+l+">0%</div>";bars.appendChild(r);}built=true;}
async function poll(){try{const s=await (await fetch("/status")).json();
  if(s.labels&&!built)build(s.labels);
  const st=document.getElementById("state");st.textContent="robot: "+s.state_text;
  st.style.color={"FOLLOWING":"#3d3","STOPPED":"#f33"}[s.state]||"#aaa";
  const g=document.getElementById("big");
  if(!s.model){g.textContent="no model";document.getElementById("sub").textContent="showing landmarks only - train one with train_gestures.py";}
  else{g.textContent=s.gesture.toUpperCase();g.style.color=s.firing?"#ff0":(s.gesture==="none"?"#888":"#6d6");
    document.getElementById("sub").textContent=s.gesture==="none"?"":"confidence "+Math.round(s.conf*100)+"%"+(s.firing?"":" (below threshold "+Math.round(s.threshold*100)+"%)");}
  document.getElementById("fired").textContent=s.last_command&&s.since_command<2?"command: "+s.last_command:"";
  if(s.probs)for(const l in s.probs){const f=document.getElementById("f_"+l),p=document.getElementById("p_"+l);
    if(f){f.style.width=(s.probs[l]*100)+"%";p.textContent=Math.round(s.probs[l]*100)+"%";}}
  document.getElementById("info").textContent=s.fps.toFixed(0)+" fps   body "+(s.body?"OK":"--")+"   "+(s.hands||"no hand");
  }catch(e){}setTimeout(poll,100);}
poll();
</script>"""


def frame_source(args):
    """Yield BGR frames from the K1 ROS2 image topic if given, else from a webcam index / stream URL."""
    if args.ros_topic:
        for frame, _, _ in ros_frames(args.ros_topic):
            yield frame
        return
    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0",
                    help="webcam index, or a stream URL like http://<robot-ip>:8080/stream.mjpg")
    ap.add_argument("--ros-topic", help="read the K1 head camera from this ROS2 image topic instead (run on the robot)")
    ap.add_argument("--web", action="store_true",
                    help="no window: serve the live view to a browser at http://<this-machine-ip>:<port> (for a robot you SSH into)")
    ap.add_argument("--port", type=int, default=8080, help="port for --web (default 8080)")
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "gesture_gru.pt"))
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--save", action="store_true", help="save the annotated view to run_logs/*.mp4")
    args = ap.parse_args()
    os.chdir(HERE)  # Detector loads the .task models from the current folder

    if os.path.exists(args.model):
        model, ckpt = load_checkpoint(args.model)
        labels, window_s, seq_len = ckpt["labels"], ckpt["window_s"], ckpt["seq_len"]
        mean, std = ckpt["mean"], ckpt["std"]
        elbow, palm = ckpt.get("elbow", False), ckpt.get("palm", False)
    else:
        print(f"no model at {args.model} - showing landmarks and built-in gestures only")
        model, labels, window_s, seq_len = None, [], 1.0, 0

    log_dir = os.path.join(HERE, "run_logs")
    os.makedirs(log_dir, exist_ok=True)
    run_name = datetime.now().strftime("live_%Y%m%d_%H%M%S")
    logging.basicConfig(filename=os.path.join(log_dir, run_name + ".log"),
                        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger()
    logger.info("camera %s, model %s", args.camera, args.model)

    web = WebUI(args.port, LIVE_PAGE) if args.web else None
    if web:
        print(f"open http://<this-machine-ip>:{args.port} in a browser (Ctrl+C to stop)")
    detect = Detector()
    writer = None
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0

    buf = deque()
    probs = np.zeros(len(labels))
    last_fired, last_fired_at = None, 0.0
    robot_state = NOT_FOLLOWING   # what the robot would be doing: FOLLOWING / STOPPED / NOT FOLLOWING
    stopped_at = 0.0              # when the last stop fired (starts / restarts the stop timer)
    hold = StateHold()            # recognise gestures at once, but don't flip the state back and forth
    start = time.monotonic()

    def set_state(new, why, now):
        nonlocal robot_state
        if new != robot_state:
            logger.info("state %s -> %s (%s)", robot_state, new, why)
            print(f"[state] {robot_state} -> {new}  ({why})")
            robot_state = new
            hold.changed(now)

    for frame in frame_source(args):
        now = time.monotonic()
        ts = int((now - start) * 1000)
        pose, hands = detect(frame)
        h, w = frame.shape[:2]
        buf.append(make_row({}, len(buf), ts, w, h, pose, hands))
        while buf and ts - buf[0]["t_ms"] > window_s * 1000:
            buf.popleft()

        command = None
        if model and len(buf) > 2 and ts - buf[0]["t_ms"] >= 0.9 * window_s * 1000:
            x =(clip_features(pd.DataFrame(list(buf), columns=COLUMNS), seq_len, elbow, palm) - mean) / std
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(x[None], dtype=torch.float32)), 1)[0].numpy()
            probs = 0.5 * probs + 0.5 * p  # smooth over frames
            top = int(probs.argmax())
            if labels[top] != "none" and probs[top] >= args.threshold:
                command = labels[top]

        if command and (command != last_fired or now - last_fired_at > COOLDOWN_S):
            logger.info("command %s (p=%.2f)", command, probs.max())
            print("command:", command)
            last_fired, last_fired_at = command, now
            hold.push(command)
            if command != "stop":
                buf.clear()  # don't re-detect the same motion
                probs[:] = 0
        apply = hold.pop(robot_state, now)   # the command, once the state is allowed to change
        if apply:
            set_state(next_state(robot_state, apply), apply, now)
            if robot_state == STOPPED and apply == "stop":
                stopped_at = now          # start / restart the stop timer
        if robot_state == STOPPED and stop_left(robot_state, stopped_at, now) <= 0:
            set_state(FOLLOWING, "stop timer ran out", now)

        disp = frame.copy()
        draw_landmarks(disp, pose, hands)
        disp = cv2.flip(disp, 1)
        for i, lb in enumerate(labels):
            y = 30 + 28 * i
            cv2.rectangle(disp, (130, y - 16), (130 + int(200 * probs[i]), y + 4), (0, 200, 0), -1)
            cv2.putText(disp, lb, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        row = buf[-1] if buf else {}
        builtin = [f"{s.upper()}: {row[f'{s}hand_gesture']} {row[f'{s}hand_score']:.2f}"
                   for s in ("l", "r") if f"{s}hand_gesture" in row]
        status = f"body {'OK' if pose.pose_landmarks else '--'}  " + ("  ".join(builtin) or "no hand")
        cv2.putText(disp, status, (10, 30 + 28 * len(labels)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(disp, state_text(robot_state, stopped_at, now), (10, 66 + 28 * len(labels)), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    STATE_COLORS[robot_state], 2)
        if now - last_fired_at < 1.0 and last_fired:
            cv2.putText(disp, last_fired.upper(), (10, disp.shape[0] - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        fps_n += 1
        if now - fps_t >= 1.0:
            fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        cv2.putText(disp, f"{fps:.0f} fps", (disp.shape[1] - 90, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if args.save:
            if writer is None:
                path = os.path.join(log_dir, run_name + ".mp4")
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                         (disp.shape[1], disp.shape[0]))
                print("saving to", path)
            writer.write(disp)
        if web:
            top = int(probs.argmax()) if model else 0
            web.show(disp)
            web.status = {
                "model": bool(model), "labels": labels, "threshold": args.threshold,
                "gesture": labels[top] if model else "", "conf": float(probs[top]) if model else 0.0,
                "firing": bool(model and labels[top] != "none" and probs[top] >= args.threshold),
                "probs": {lb: float(probs[i]) for i, lb in enumerate(labels)},
                "last_command": last_fired, "since_command": now - last_fired_at, "state": robot_state,
                "state_text": state_text(robot_state, stopped_at, now),
                "fps": fps, "body": bool(pose.pose_landmarks), "hands": "  ".join(builtin),
            }
        else:
            cv2.imshow("live gestures (q to quit)", disp)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    if writer:
        writer.release()
    if not web:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
