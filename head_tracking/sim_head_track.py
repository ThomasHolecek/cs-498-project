"""
sim_head_track.py - closed-loop simulation of HeadTracker, no camera, MediaPipe or robot.

World: people move at angles (azimuth right-positive, elevation down-positive, degrees)
relative to the robot body. The camera sits on the head, so where a person lands in
the image depends on the head pose the controller commanded (rectilinear camera,
head_track's field of view, and its YAW_SIGN / PITCH_SIGN):

    cx = 0.5 + tan(azimuth   - YAW_SIGN   * head_yaw)   / (2 tan(HFOV/2))
    cy = 0.5 + tan(elevation - PITCH_SIGN * head_pitch) / (2 tan(VFOV/2))

Run:
    python sim_head_track.py                      # run all scenarios, print pass/fail
    python sim_head_track.py --fps 6 --latency 2  # like the robot: few frames, each a couple of frames old
    python sim_head_track.py --plot               # also save sim_results.png (needs matplotlib)
"""

import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import head_track as ht  # noqa: E402

HFOV = ht.CAM_HFOV_DEG   # degrees, camera horizontal field of view
VFOV = ht.CAM_VFOV_DEG
FPS = 30.0
LATENCY = 2     # frames between command and what the camera shows
NOISE = 0.01    # detection jitter: std of the person's position in the picture, as a fraction of its width
HEAD_MODE = "smooth"  # or "classic"
_rng = random.Random(0)


def head_az(yaw_rad):
    """Where the head points, in the world's degrees (right-positive)."""
    return math.degrees(yaw_rad) * ht.YAW_SIGN


def head_el(pitch_rad):
    return math.degrees(pitch_rad) * ht.PITCH_SIGN


def project(az, el, yaw_rad, pitch_rad):
    dx, dy = az - head_az(yaw_rad), el - head_el(pitch_rad)
    if abs(dx) >= HFOV / 2 or abs(dy) >= VFOV / 2:
        return None, None
    return (0.5 + math.tan(math.radians(dx)) / (2 * math.tan(math.radians(HFOV / 2))),
            0.5 + math.tan(math.radians(dy)) / (2 * math.tan(math.radians(VFOV / 2))))


def make_person(az, el, half_w=0.07, half_h=0.25, head_yaw=0.0, head_pitch=0.0, noise=0.0):
    """Project a world-space person into a normalized image-space Person (or None if off screen).
    noise: detection jitter added to where they land in the picture."""
    cx, cy = project(az, el, head_yaw, head_pitch)
    if cx is None:
        return None
    if noise:
        cx, cy = cx + _rng.gauss(0.0, noise), cy + _rng.gauss(0.0, noise)
    return ht.Person(cx=cx, cy=cy,
                     x0=max(0.0, cx - half_w), y0=max(0.0, cy - half_h),
                     x1=min(1.0, cx + half_w), y1=min(1.0, cy + half_h))


def where(f, t):
    """A path gives (az_deg, el_deg) or (az_deg, el_deg, distance_m). Distance defaults to 2 m."""
    p = f(t)
    return p[0], p[1], (p[2] if len(p) > 2 else 2.0)


def person_from(az, el, dist, head_yaw, head_pitch, noise=0.0):
    """A person at `dist` metres: closer looks bigger (the default box is someone about 2 m away)."""
    s = 2.0 / dist
    return make_person(az, el, half_w=min(0.4, 0.07 * s), half_h=min(0.5, 0.25 * s),
                       head_yaw=head_yaw, head_pitch=head_pitch, noise=noise)


def run(name, paths, seconds, lock_at=0.0, target_idx=0, release_at=None, dark=None):
    """
    paths: list of f(t) -> (az_deg, el_deg[, distance_m]), one per person. paths[target_idx] is the one we lock.
    dark: optional (t0, t1) window where detection returns nobody (occlusion / lost frames).
    Returns a dict of metrics and a trace.
    """
    tracker = ht.HeadTracker()
    tracker.use_mode(HEAD_MODE)
    _rng.seed(0)                 # same noise every run, so runs compare fairly
    n = int(seconds * FPS)
    pose_hist = [(tracker.pitch, tracker.yaw)] * (LATENCY + 1)   # camera sees pose from LATENCY frames ago
    trace, locked = [], False
    for i in range(n):
        t = i / FPS
        cam_pitch, cam_yaw = pose_hist[0]
        people, tgt_obj = [], None
        for k, f in enumerate(paths):
            p = person_from(*where(f, t), cam_yaw, cam_pitch, noise=NOISE)
            if p is not None and not (dark and dark[0] <= t < dark[1]):
                people.append(p)
                if k == target_idx:
                    tgt_obj = p
        if not locked and t >= lock_at and tgt_obj is not None:
            tracker.lock_on(tgt_obj)
            locked = True
        if release_at is not None and t >= release_at:
            tracker.release()

        target = tracker.choose_target(people, now=t) if tracker.locked else None
        pitch, yaw = tracker.update(target, now=t)
        pose_hist = pose_hist[1:] + [(pitch, yaw)]

        az, el, _ = where(paths[target_idx], t)
        err_az = az - head_az(yaw)
        err_el = el - head_el(pitch)
        trace.append((t, az, head_az(yaw), err_az, el, head_el(pitch), err_el,
                      target is not None, tgt_obj is not None,
                      [where(f, t) for f in paths]))
    return {"name": name, "trace": trace, "locked": locked}


def metrics(res, settle_after=0.0):
    tr = [r for r in res["trace"] if r[0] >= settle_after]
    errs = [abs(r[3]) for r in tr if r[8]]
    in_view = sum(1 for r in tr if r[8]) / max(1, len(tr))
    yaw_steps = [abs(res["trace"][i][2] - res["trace"][i - 1][2]) for i in range(1, len(res["trace"]))]
    # jitter: how often the head changes direction (left <-> right or up <-> down), per second
    turns, last = 0, {}
    for i in range(1, len(res["trace"])):
        for axis, col in (("yaw", 2), ("pitch", 5)):
            d = res["trace"][i][col] - res["trace"][i - 1][col]
            if abs(d) > 1e-9:
                s = d > 0
                turns += last.get(axis, s) != s
                last[axis] = s
    # smoothness: head speed vs the person's speed around the robot, and how abruptly the head's speed changes
    T = res["trace"]
    hs = [(T[i][2] - T[i - 1][2]) * FPS for i in range(1, len(T))]   # head, deg/s
    ps = [(T[i][1] - T[i - 1][1]) * FPS for i in range(1, len(T))]   # person, deg/s
    pace = [abs(h - p) for h, p, r in zip(hs, ps, T[1:]) if r[7]]
    return {
        "pace_err": sum(pace) / len(pace) if pace else float("nan"),
        "speed_change": sum(abs(hs[i] - hs[i - 1]) for i in range(1, len(hs))) / max(1, len(hs) - 1),
        "reversals_per_s": turns / max(1e-9, res["trace"][-1][0]),
        "moving_frac": sum(1 for s in yaw_steps if s > 1e-9) / max(1, len(yaw_steps)),
        "mean_abs_yaw_err": sum(errs) / len(errs) if errs else float("nan"),
        "max_abs_yaw_err": max(errs) if errs else float("nan"),
        "frac_target_in_view": in_view,
        "max_yaw_step_deg": max(yaw_steps),
        "final_yaw": res["trace"][-1][2],
        "tracking_at_end": res["trace"][-1][7],
    }


# ---------------------------------------------------------------- scenarios
def still(az, el=0.0):
    return lambda t: (az, el)


def walk_across(t):             # slow walk left to right, 8 deg/s
    return (-30.0 + 8.0 * t, 5.0)


def walk_fast(t):               # brisk walk, 25 deg/s
    return (-40.0 + 25.0 * t, 5.0)


def walk_up_down(t):            # sways vertically too
    return (20.0 * math.sin(0.5 * t), 10.0 * math.sin(0.8 * t))


def crosser(t):                 # second person crossing the other way
    return (30.0 - 10.0 * t, 5.0)


def close_circling(t):
    """Someone 0.8 to 1.5 m away walking back and forth around the robot, side to side about +-50 deg
    (up to ~45 deg/s, about 0.8 m/s at 1 m). Up close they are big in the picture and above the camera:
    shoulders ~1.4 m high, the K1's head camera ~0.9 m, so the head has to look up."""
    dist = 1.15 + 0.35 * math.sin(0.5 * t + 1.0)
    az = 50.0 * math.sin(0.9 * t)
    el = -math.degrees(math.atan2(1.4 - 0.9, dist))    # negative = above the camera
    return (az, el, dist)


SCENARIOS = [
    # name, kwargs, checks(metrics)->list[(label, ok)]
    ("stand still, off to the right",
     dict(paths=[still(25.0, 5.0)], seconds=8),
     lambda m, r: [("centers within 5 deg", abs(m["final_yaw"] - 25.0) < 5.0)]),
    ("slow walk across the room",
     dict(paths=[walk_across], seconds=10, ),
     lambda m, r: [("stays in view >95%", m["frac_target_in_view"] > 0.95),
                ("mean error < 8 deg", m["mean_abs_yaw_err"] < 8.0)]),
    ("fast walk (25 deg/s)",
     dict(paths=[walk_fast], seconds=4),
     lambda m, r: [("stays in view >80%", m["frac_target_in_view"] > 0.80)]),
    ("moves up and down and sideways",
     dict(paths=[walk_up_down], seconds=12),
     lambda m, r: [("stays in view >95%", m["frac_target_in_view"] > 0.95)]),
    ("second person crosses; do not swap targets",
     dict(paths=[walk_across, crosser], seconds=10),
     lambda m, r: [("never swapped to the crosser (mean err < 8)", m["mean_abs_yaw_err"] < 8.0),
                ("head speed <= max_rate", m["max_yaw_step_deg"] * FPS <= math.degrees(ht.HeadTracker().max_rate) + 1e-6)]),
    ("target occluded 1s then returns",
     dict(paths=[still(15.0, 0.0)], seconds=6, dark=(2.0, 3.0)),
     lambda m, r: [("head holds still while lost", yaw_const(r, 2.1, 3.0)),
                ("re-acquires after", m["tracking_at_end"])]),
    ("person walks out of the head's range",
     dict(paths=[lambda t: (20.0 + 10.0 * t, 0.0)], seconds=10),
     lambda m, r: [("yaw clamped at limit", abs(m["final_yaw"]) <= ht.YAW_LIMIT_DEG + 1e-6)]),
    ("release drops the lock",
     dict(paths=[still(20.0)], seconds=6, release_at=2.0),
     lambda m, r: [("head stops moving after release", yaw_const(r, 2.2, 6.0))]),
    ("close range (0.8-1.5 m), walking around the robot",
     dict(paths=[close_circling], seconds=15),
     lambda m, r: [("stays in view >95%", m["frac_target_in_view"] > 0.95),
                ("still locked at the end", m["tracking_at_end"]),
                ("mean error < 10 deg", m["mean_abs_yaw_err"] < 10.0)]),
]


def yaw_const(res, t0, t1, tol_deg=1e-6):
    ys = [r[2] for r in res["trace"] if t0 <= r[0] < t1]
    return max(ys) - min(ys) < tol_deg


def view(res, scale=1.0):
    """Replay one scenario in a window: camera view (left) and top-down map (right). space=pause, q=quit."""
    import cv2
    import numpy as np
    W, H = 480, 360
    MAP = 360
    pause = False
    i = 0
    tr = res["trace"]
    while True:
        t, az, yaw, err_az, el, pitch, err_el, tracking, in_view, people = tr[i]
        cam = np.full((H, W, 3), 30, np.uint8)
        cv2.drawMarker(cam, (W // 2, H // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        for k, (pa, pe, pd) in enumerate(people):
            p = person_from(pa, pe, pd, math.radians(yaw * ht.YAW_SIGN), math.radians(pitch * ht.PITCH_SIGN))
            if p is not None:
                cx, cy = p.cx, p.cy
                color = (0, 255, 0) if k == 0 else (160, 160, 160)
                x0, x1 = int(p.x0 * W), int(p.x1 * W)
                y0, y1 = int(p.y0 * H), int(p.y1 * H)
                cv2.rectangle(cam, (x0, y0), (x1, y1), color, 2)
                cv2.circle(cam, (int(cx * W), int(cy * H)), 6, color, -1)
        status = "TRACKING" if tracking else "target not seen"
        cv2.putText(cam, "robot camera", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(cam, f"{status}   err {err_az:+.1f} deg", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        top = np.full((MAP, MAP, 3), 30, np.uint8)
        rc = (MAP // 2, MAP - 40)                      # robot position, facing up
        R = 280
        def pt(angle_deg, r):
            a = math.radians(angle_deg)
            return (int(rc[0] + r * math.sin(a)), int(rc[1] - r * math.cos(a)))
        for a in (yaw - HFOV / 2, yaw + HFOV / 2):     # field-of-view edges
            cv2.line(top, rc, pt(a, R), (90, 90, 90), 1)
        cv2.line(top, rc, pt(yaw, R), (0, 200, 255), 2)  # where the head points
        for k, (pa, pe, pd) in enumerate(people):
            cv2.circle(top, pt(pa, min(R, 100 * pd)), 9, (0, 255, 0) if k == 0 else (160, 160, 160), -1)   # 100 px per metre
        cv2.circle(top, rc, 100, (60, 60, 60), 1)        # 1 m ring
        cv2.circle(top, rc, 10, (255, 255, 255), -1)
        cv2.putText(top, "top-down (yellow = head, grey = view)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(top, f"t={t:4.1f}s  head yaw {yaw:+5.1f}  person {az:+5.1f}", (10, MAP - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        top = cv2.resize(top, (MAP, H))
        frame = np.hstack([cam, top])
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale)
        cv2.imshow("sim: " + res["name"] + "  (space=pause, r=restart, q=quit)", frame)
        key = cv2.waitKey(int(1000 / FPS)) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            pause = not pause
        if key == ord("r"):
            i = 0
        if not pause:
            i = min(i + 1, len(tr) - 1)
    cv2.destroyAllWindows()


def main():
    global FPS, LATENCY, NOISE, HEAD_MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--view", type=int, nargs="?", const=0, default=None, metavar="N",
                    help="watch scenario N (0-8) in a window instead of running checks")
    ap.add_argument("--fps", type=float, default=FPS, help="camera frames per second (the robot runs ~5-10)")
    ap.add_argument("--latency", type=int, default=LATENCY, help="frames between a head command and the camera seeing it")
    ap.add_argument("--head-mode", choices=["smooth", "classic"], default=HEAD_MODE, help="which head controller to test")
    ap.add_argument("--noise", type=float, default=NOISE, help="detection jitter, fraction of the picture width (0 = none)")
    args = ap.parse_args()
    FPS, LATENCY, NOISE, HEAD_MODE = args.fps, args.latency, args.noise, args.head_mode

    if args.view is not None:
        name, kw, _ = SCENARIOS[args.view]
        view(run(name, **kw))
        return

    results, failures = [], 0
    for name, kw, check in SCENARIOS:
        try:
            res = run(name, **kw)
        except Exception as e:      # noqa: BLE001
            print(f"[ERROR] {name}: {type(e).__name__}: {e}")
            failures += 1
            continue
        m = metrics(res)
        checks = check(m, res)
        ok = all(c[1] for c in checks)
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"        mean|err|={m['mean_abs_yaw_err']:.1f} deg  max|err|={m['max_abs_yaw_err']:.1f} deg  "
              f"in view={m['frac_target_in_view']*100:.0f}%  max step={m['max_yaw_step_deg']:.2f} deg/frame  "
              f"direction changes={m['reversals_per_s']:.1f}/s  "
              f"head speed off the person's by {m['pace_err']:.1f} deg/s  speed change {m['speed_change']:.1f} deg/s per frame")
        for label, good in checks:
            print(f"        {'ok ' if good else 'BAD'} {label}")
        results.append(res)

    if args.plot and results:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(results), 1, figsize=(8, 2.2 * len(results)), sharex=False)
        for ax, r in zip(axes, results):
            t = [x[0] for x in r["trace"]]
            ax.plot(t, [x[1] for x in r["trace"]], label="person azimuth")
            ax.plot(t, [x[2] for x in r["trace"]], label="head yaw")
            ax.set_title(r["name"], fontsize=9)
            ax.set_ylabel("deg")
        axes[0].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_results.png"), dpi=110)
        print("saved sim_results.png")

    print(f"\n{len(SCENARIOS) - failures}/{len(SCENARIOS)} scenarios passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
