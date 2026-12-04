"""Checks for the robot side of the following policy. No robot needed.

Run from the repo root:   python -m pytest follow_policy/tests/test_deploy.py -q

The head server is started in dry-run mode, so every SDK call is only recorded.
"""

import glob
import json
import math
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "follow_policy"))
sys.path.insert(0, os.path.join(REPO, "follow_policy", "deploy"))
sys.path.insert(0, os.path.join(REPO, "head_tracking"))
sys.path.insert(0, REPO)

import follow_runner as fr  # noqa: E402

POLICY = fr.DEFAULT_POLICY


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def get(url, timeout=2.0):
    try:
        with urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode().strip()
    except HTTPError as e:
        return e.code, e.read().decode().strip()


@pytest.fixture
def head_server():
    """k1_head_server.py in dry-run mode with walking allowed, on a free port."""
    port = free_port()
    proc = subprocess.Popen([sys.executable, os.path.join(REPO, "head_tracking", "k1_head_server.py"),
                             "--dry-run", "--walk", "--port", str(port), "--sound", "sdk"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    for _ in range(50):
        try:
            get(base + "/")
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    yield base
    proc.terminate()
    proc.wait(timeout=5)


class FakeLandmark:
    def __init__(self, x, y, visibility=1.0):
        self.x, self.y, self.z, self.visibility = x, y, 0.0, visibility


def person_at(distance_m, cx=0.5, img_w=544, img_h=448):
    """A fake standing person whose torso is the size the K1 camera shows at this distance."""
    torso = fr.DistanceEstimator.A / (distance_m - fr.DistanceEstimator.B)     # share of the picture height
    lms = [FakeLandmark(cx, 0.5) for _ in range(33)]
    half = 0.03
    lms[fr.L_SHOULDER], lms[fr.R_SHOULDER] = FakeLandmark(cx + half, 0.4), FakeLandmark(cx - half, 0.4)
    lms[fr.L_HIP], lms[fr.R_HIP] = FakeLandmark(cx + half, 0.4 + torso), FakeLandmark(cx - half, 0.4 + torso)
    return SimpleNamespace(cx=cx, cy=0.4, landmarks=lms)


# ============================================================================ the policy file

def test_policy_file_loads_and_has_the_training_caps():
    p = fr.Policy(POLICY)
    assert p.num_obs == 8 and len(p.layers) == 3
    assert (p.max_forward, p.max_backward, p.max_lateral, p.max_yaw) == (0.4, 0.3, 0.2, 1.0)
    assert p.hz == 10


def test_caps_match_the_simulation():
    from follow_task.sim_core import FollowSimCfg
    cfg, p = FollowSimCfg(), fr.Policy(POLICY)
    assert (p.max_forward, p.max_backward, p.max_lateral, p.max_yaw) == (
        cfg.max_forward, cfg.max_backward, cfg.max_lateral, cfg.max_yaw_rate)


def test_policy_does_the_sensible_thing():
    """Far away -> walk forward. Too close -> back up. In the zone -> nearly still."""
    p = fr.Policy(POLICY)

    def cmd(dist):
        return p.scale(p([dist, 0.0, 0, 1, 0, 0, 0, 0]))
    assert cmd(3.0)[0] > 0.3
    assert cmd(0.6)[0] < -0.2
    assert abs(cmd(1.15)[0]) < 0.15
    for d in (0.5, 1.0, 2.0, 4.0):
        vx, vy, wz = cmd(d)
        assert -0.3 - 1e-9 <= vx <= 0.4 + 1e-9 and abs(vy) <= 0.2 + 1e-9 and abs(wz) <= 1.0 + 1e-9


def test_scale_matches_the_simulation():
    import torch
    from follow_task.sim_core import FollowSim, FollowSimCfg
    p, sim = fr.Policy(POLICY), FollowSim(FollowSimCfg(), 1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(-2, 2, 3)
        want = sim.scale_action(torch.tensor(a[None], dtype=torch.float32))[0].numpy()
        assert np.allclose(p.scale(a), want, atol=1e-6)


# ============================================================================ the runner's rules

class Recorder:
    def __init__(self):
        self.sent, self.stops = [], 0

    def send(self, vx, vy, wz):
        self.sent.append((vx, vy, wz))

    def stop(self):
        self.stops += 1


def make_runner(**kw):
    clock = {"t": 0.0}
    r = fr.FollowRunner(fr.Policy(POLICY), Recorder(), clock=lambda: clock["t"], **kw)
    return r, clock


def test_stop_rule_idle_and_stopped_send_zero():
    r, _ = make_runner()
    r.update_perception(3.0, 0.0)
    for mode in ("NOT FOLLOWING", "STOPPED", fr.IDLE, fr.STOP):
        r.set_mode(mode)
        assert r.step() == (0.0, 0.0, 0.0)


def test_follow_walks_toward_a_far_person_and_stops_on_stop():
    r, clock = make_runner()
    r.set_mode("FOLLOWING")
    r.update_perception(3.0, 0.0)
    assert r.step()[0] > 0.3
    r.set_mode("STOPPED")
    assert r.step() == (0.0, 0.0, 0.0)
    r.set_mode("FOLLOWING")              # come_here again: needs a fresh sighting first
    assert r.step() == (0.0, 0.0, 0.0)
    r.update_perception(3.0, 0.0)
    assert r.step()[0] > 0.3


def test_lost_rule_stops_after_the_hold_time():
    r, clock = make_runner(lost_hold_s=1.0)
    r.set_mode("FOLLOWING")
    r.update_perception(3.0, 0.0)
    clock["t"] = 0.9
    assert r.step()[0] > 0.3             # still inside the hold time
    clock["t"] = 1.2
    assert r.step() == (0.0, 0.0, 0.0)   # person not seen for too long
    r.update_perception(3.0, 0.0)
    assert r.step()[0] > 0.3             # seen again


def test_no_sighting_means_no_walking():
    r, _ = make_runner()
    r.set_mode("FOLLOWING")
    assert r.step() == (0.0, 0.0, 0.0)
    for bad in ((None, 0.0), (2.0, None), (float("nan"), 0.0), (-1.0, 0.0)):
        r.update_perception(*bad)
        assert r.step() == (0.0, 0.0, 0.0)


def test_the_policy_gets_the_inputs_in_the_training_order():
    seen = {}
    p = fr.Policy(POLICY)
    real_call = fr.Policy.__call__

    class Spy(fr.Policy):
        def __call__(self, obs):
            seen["obs"] = list(obs)
            return real_call(self, obs)
    spy = Spy(POLICY)
    r = fr.FollowRunner(spy, Recorder(), clock=lambda: 0.0)
    r.set_mode("FOLLOWING")
    r.update_perception(2.5, 0.3)
    first = r.step()
    assert seen["obs"] == [2.5, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    r.step()
    assert np.allclose(seen["obs"][5:], [first[0] / p.max_forward, first[1] / p.max_lateral, first[2] / p.max_yaw])


def test_camera_delay_correction_is_off_by_default_and_right_when_on():
    r, clock = make_runner()
    assert r.camera_delay_s == 0.0 and r._undo_own_motion(2.0, 0.1, 0.0, 0.0) == (2.0, 0.1)
    r, clock = make_runner(camera_delay_s=0.3)
    r.set_mode("FOLLOWING")
    r.update_perception(3.0, 0.0)
    sent = []
    for k in range(5):                               # five ticks at full forward (0.4 m/s), 0.1 s apart
        clock["t"] = 0.1 * k
        r.update_perception(3.0, 0.0)
        sent.append(r.step())
        assert sent[-1][0] == pytest.approx(0.4, abs=0.02)
    clock["t"] = 0.5
    # a sighting that arrives now was taken 0.3 s ago: the commands at t = 0.2, 0.3 and 0.4 came after it
    d, b = r._undo_own_motion(3.0, 0.0, seen_at=0.5, now=0.5)
    assert d == pytest.approx(3.0 - sum(c[0] for c in sent[2:]) * 0.1, abs=1e-6)
    assert d == pytest.approx(3.0 - 0.12, abs=0.01)
    assert b == pytest.approx(0.0 - sum(c[2] for c in sent[2:]) * 0.1, abs=1e-6)


def test_camera_delay_correction_stops_the_rocking_in_the_simulation():
    """A camera that is 0.4 s behind makes the robot rock. The correction should take most of that away."""
    import collections
    import torch
    from follow_task.sim_core import FOLLOW, FollowSim, FollowSimCfg

    def run(camera_delay_s):
        torch.manual_seed(5)
        n = 20
        sim = FollowSim(FollowSimCfg(), n)
        policy = fr.Policy(POLICY)
        clock = {"t": 0.0}
        runners = [fr.FollowRunner(policy, Recorder(), lost_hold_s=1e9, camera_delay_s=camera_delay_s,
                                   clock=lambda: clock["t"]) for _ in range(n)]
        queue, follow_run, dists, settled = collections.deque(), torch.zeros(n), [], []
        for step in range(300):
            queue.append((clock["t"] + 0.4, sim.measured_distance.clone(), sim.measured_bearing.clone(),
                          sim.person_visible.clone()))
            while queue and queue[0][0] <= clock["t"] + 1e-9:        # this picture is now 0.4 s old
                _, d, b, vis = queue.popleft()
                for i, r in enumerate(runners):
                    if bool(vis[i]):
                        r.update_perception(float(d[i]), float(b[i]))
            cmds = []
            for i, r in enumerate(runners):
                r.set_mode(int(sim.mode[i]))
                cmds.append(r.decide())
            command = torch.tensor(cmds, dtype=torch.float32)
            for _ in range(5):
                sim.step(command)
            clock["t"] += 0.1
            follow_run = torch.where(sim.mode == FOLLOW, follow_run + 1, torch.zeros(n))
            dists.append(sim.distance.clone())
            settled.append(follow_run > 50)
        dists, settled = torch.stack(dists), torch.stack(settled)
        return float(((dists >= 1.0) & (dists <= 1.3))[settled].float().mean())

    without, with_it = run(0.0), run(0.4)
    assert with_it > without + 0.1, "in the zone %.0f%% without, %.0f%% with" % (100 * without, 100 * with_it)
    assert with_it > 0.8


def test_stop_tells_the_walker_to_stand_still():
    r, _ = make_runner()
    r.set_mode("FOLLOWING")
    r.update_perception(3.0, 0.0)
    r.step()
    r.stop()
    assert r.walker.stops == 1 and r.last_command == (0.0, 0.0, 0.0)


# ============================================================================ runner + simulation, closed loop

def test_runner_follows_in_the_simulation_like_the_trained_policy():
    """Drive the simulated world through the robot-side runner, one runner per robot.
    If the runner built the inputs wrongly, the robots would not hold the zone."""
    import torch
    from follow_task.sim_core import FOLLOW, FollowSim, FollowSimCfg
    torch.manual_seed(3)
    n = 24
    sim = FollowSim(FollowSimCfg(), n)
    policy = fr.Policy(POLICY)
    clock = {"t": 0.0}
    runners = [fr.FollowRunner(policy, Recorder(), lost_hold_s=1e9, clock=lambda: clock["t"]) for _ in range(n)]
    in_zone = settled = still_steps = stop_steps = 0
    follow_run = torch.zeros(n)
    for step in range(300):
        cmds = []
        for i, r in enumerate(runners):
            r.set_mode(int(sim.mode[i]))
            if bool(sim.person_visible[i]):
                r.update_perception(float(sim.measured_distance[i]), float(sim.measured_bearing[i]))
            cmds.append(r.decide())
        command = torch.tensor(cmds, dtype=torch.float32)
        stopped = sim.mode != FOLLOW                  # the mode the runners just decided on
        stop_steps += int(stopped.sum())
        still_steps += int((stopped & (command.abs().sum(1) == 0)).sum())
        for _ in range(5):
            sim.step(command)
        clock["t"] += 0.1
        following = sim.mode == FOLLOW
        follow_run = torch.where(following, follow_run + 1, torch.zeros(n))
        ok = follow_run > 50
        settled += int(ok.sum())
        in_zone += int((ok & (sim.distance >= 1.0) & (sim.distance <= 1.5)).sum())
    assert settled > 500
    assert in_zone / settled > 0.9, "robots should hold 1.0 to 1.5 m once settled, got %.2f" % (in_zone / settled)
    assert still_steps == stop_steps, "the runner must send zero whenever the mode is not follow"


# ============================================================================ bearing

def test_bearing_signs():
    assert fr.bearing_from_head(0.0, 0.5) == pytest.approx(0.0)
    assert fr.bearing_from_head(0.0, 0.8) < 0                     # right of centre -> negative (to the right)
    assert fr.bearing_from_head(0.0, 0.2) > 0                     # left of centre -> positive (to the left)
    assert fr.bearing_from_head(0.3, 0.5) == pytest.approx(0.3)   # head turned left, person centred
    assert fr.bearing_from_head(0.3, 0.5, sign=-1.0) == pytest.approx(-0.3)
    edge = fr.bearing_from_head(0.0, 0.0, hfov_deg=106.6)         # the left edge is half the field of view away
    assert math.degrees(edge) == pytest.approx(53.3, abs=0.01)


# ============================================================================ distance

def test_picture_distance_round_trip():
    est = fr.DistanceEstimator()
    for d in (0.8, 1.0, 1.3, 2.0, 3.5):
        assert est.from_picture(person_at(d).landmarks, 544, 448) == pytest.approx(d, abs=1e-6)


def test_picture_distance_on_the_teams_k1_recordings():
    """The fit, checked on the real recordings in data/ (labelled 1 to 4 m)."""
    pd = pytest.importorskip("pandas")
    files = sorted(glob.glob(os.path.join(REPO, "data", "*_k1_*.csv")))
    if not files:
        pytest.skip("no K1 recordings in data/")
    est, errs = fr.DistanceEstimator(), {1: [], 2: [], 3: [], 4: []}
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df = df[df["pose11_x"].notna()].iloc[::7]
        for _, row in df.iterrows():
            lms = [FakeLandmark(row["pose%d_x" % i], row["pose%d_y" % i], row["pose%d_v" % i]) for i in range(33)]
            d = est.from_picture(lms, int(row["img_w"]), int(row["img_h"]))
            if d is not None:
                errs[int(row["distance_m"])].append(d - float(row["distance_m"]))
    for label, tol in ((1, 0.15), (2, 0.20)):
        e = np.array(errs[label])
        assert len(e) > 50
        assert np.abs(e).mean() < tol, "at %d m the mean error was %.2f m" % (label, np.abs(e).mean())
        assert np.percentile(np.abs(e), 95) < 2 * tol


def test_distance_needs_the_torso_in_view():
    est = fr.DistanceEstimator()
    p = person_at(1.5)
    p.landmarks[fr.L_HIP].visibility = 0.1
    assert est.from_picture(p.landmarks, 544, 448) is None


def test_fuse_prefers_depth_only_when_it_agrees():
    est = fr.DistanceEstimator()
    assert est.fuse(1.50, 1.45) == (1.45, "depth")
    assert est.fuse(1.50, 4.00)[0] == 1.50                 # depth hit the wall behind the person
    assert est.fuse(1.50, None) == (1.50, "picture")
    assert est.fuse(None, 1.45) == (1.45, "depth")
    assert est.fuse(1.50, 1.45, depth_age_s=2.0) == (1.50, "picture")   # stale depth
    assert est.fuse(None, None) == (None, "none")
    assert est.fuse(1.50, 0.0)[0] == 1.50                  # a zero reading is not a reading


def test_distance_smoothing_and_gap_reset():
    est = fr.DistanceEstimator(smooth=0.5)
    assert est.update(person_at(2.0).landmarks, 544, 448, now=0.0) == pytest.approx(2.0)
    assert est.update(person_at(1.0).landmarks, 544, 448, now=0.1) == pytest.approx(1.5)
    assert est.update(person_at(1.0).landmarks, 544, 448, now=5.0) == pytest.approx(1.0)   # after a gap: start fresh


# ============================================================================ depth server core

def test_depth_store_units_and_queries():
    sys.path.insert(0, REPO)
    import k1_depth_server as ds
    for arr, enc, units in (
        (np.full((448, 544), 1500, np.uint16), "16UC1", "millimetres (16UC1)"),
        (np.full((448, 544), 1.5, np.float32), "32FC1", "metres (32FC1)"),
        (np.full((448, 544), 1500.0, np.float32), "32FC1", "millimetres (32FC1, converted)"),
    ):
        store = ds.DepthStore()
        store.set_raw(arr, enc)
        ans = store.query([(0.5, 0.5), (0.4, 0.6)])
        assert ans["depth_m"] == pytest.approx(1.5) and ans["valid"] == 2
        assert store.info()["units"] == units and store.info()["usable_share"] == 1.0


def test_depth_store_ignores_holes_and_reports_them():
    import k1_depth_server as ds
    arr = np.zeros((448, 544), np.uint16)          # an all-zero image, like an empty depth frame
    store = ds.DepthStore()
    store.set_raw(arr, "16UC1")
    assert store.query([(0.5, 0.5)])["depth_m"] is None
    assert store.info()["usable_share"] == 0.0
    arr[200:260, 250:300] = 1200                   # a person-sized patch at 1.2 m
    store.set_raw(arr, "16UC1")
    assert store.query([(0.5, 0.5)])["depth_m"] == pytest.approx(1.2)
    assert store.query([(0.05, 0.05)])["depth_m"] is None
    assert store.query([(2.0, 2.0)])["valid"] == 0  # outside the picture


def test_depth_http_round_trip_with_the_client():
    import k1_depth_server as ds
    store = ds.DepthStore()
    store.set_raw(np.full((448, 544), 1300, np.uint16), "16UC1")
    port = free_port()
    server = ds.serve(store, port)
    try:
        code, body = get("http://127.0.0.1:%d/depth?pts=0.5,0.5;0.52,0.6" % port)
        assert code == 200 and json.loads(body)["depth_m"] == pytest.approx(1.3)
        assert get("http://127.0.0.1:%d/depth" % port)[0] == 400
        client = fr.DepthClient("http://127.0.0.1:%d" % port, hz=50)
        client.set_points([(0.5, 0.5)])
        time.sleep(0.3)
        depth, age = client.latest()
        client.close()
        assert depth == pytest.approx(1.3) and age < 0.5
    finally:
        server.shutdown()


# ============================================================================ the head server (dry run)

def test_head_server_refuses_to_walk_without_the_flag():
    port = free_port()
    proc = subprocess.Popen([sys.executable, os.path.join(REPO, "head_tracking", "k1_head_server.py"),
                             "--dry-run", "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    try:
        for _ in range(50):
            try:
                get(base + "/")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        code, body = get(base + "/move?vx=0.3&vy=0&wz=0")
        assert code == 403 and "walking is off" in body
        assert "walking=off" in get(base + "/")[1]
        assert get(base + "/head?pitch=0.1&yaw=0.2")[0] == 200      # the head still works as before
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_head_server_clamps_walking_commands(head_server):
    code, body = get(head_server + "/move?vx=5&vy=-5&wz=9")
    assert code == 200 and body.startswith("ok vx=0.400 vy=-0.200 wz=1.000")
    assert get(head_server + "/move?vx=-5&vy=0&wz=-9")[1].startswith("ok vx=-0.300 vy=0.000 wz=-1.000")
    assert get(head_server + "/move?vx=0.2")[0] == 400
    assert get(head_server + "/move?vx=nan&vy=0&wz=0")[0] != 200
    assert "walking=ON" in get(head_server + "/")[1]


def test_head_server_speed_scale_shrinks_what_is_sent():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "head_tracking")))
    import importlib
    hs = importlib.import_module("k1_head_server")
    old = (dict(hs._walk), dict(hs._scale), hs._client)
    try:
        hs._client = None; hs._walk["enabled"] = True; hs._scale.update(speed=0.4, turn=0.5)
        ok, text = hs.move(9, -9, 9)                      # clamped to 0.4, -0.2, 1.0 and then scaled
        assert ok and hs._calls[-1] == ("Move", 0.16, -0.08, 0.5)
        assert hs._walk["cmd"] == (0.4, -0.2, 1.0)        # the status still shows the unscaled command
        hs.stop_walking(); assert hs._calls[-1] == ("Move", 0.0, 0.0, 0.0)
    finally:
        hs._walk.clear(); hs._walk.update(old[0]); hs._scale.update(old[1]); hs._client = old[2]


def test_head_server_stops_by_itself_when_commands_stop_arriving(head_server):
    get(head_server + "/move?vx=0.3&vy=0&wz=0.2")
    assert "move=+0.30,+0.00,+0.20" in get(head_server + "/")[1]
    time.sleep(0.9)                                   # the laptop "froze"
    status = get(head_server + "/")[1]
    assert "move=+0.00,+0.00,+0.00" in status and "timeouts=1" in status


def test_head_server_keeps_walking_while_commands_keep_arriving(head_server):
    for _ in range(12):                               # 1.2 s of commands at 10 a second
        get(head_server + "/move?vx=0.3&vy=0&wz=0")
        time.sleep(0.1)
    status = get(head_server + "/")[1]
    assert "move=+0.30" in status and "timeouts=0" in status
    assert get(head_server + "/stop")[1].startswith("ok stopped")
    assert "move=+0.00" in get(head_server + "/")[1]


def test_head_server_say(head_server):
    assert get(head_server + "/say?name=following")[1].startswith("ok")
    assert get(head_server + "/say?name=stopped")[1].startswith("ok")
    assert get(head_server + "/say?name=not_following")[1].startswith("ok")
    assert "no such sound" in get(head_server + "/say?name=nope")[1]
    assert get(head_server + "/say?name=../../etc/passwd")[1] == "bad sound name"


def test_the_three_mode_sounds_exist_and_are_real_audio():
    import wave
    for name in fr.SOUND_FOR_STATE.values():
        w = wave.open(os.path.join(REPO, "head_tracking", "sounds", name + ".wav"))
        assert w.getnchannels() == 1 and 0.5 < w.getnframes() / w.getframerate() < 3.0
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
        assert np.sqrt((audio ** 2).mean()) > 1000        # not silence


# ============================================================================ everything together, fake robot

def hook_args(**kw):
    base = dict(follow="print", walk_url=None, head_url=None, policy=POLICY, depth_url=None,
                hfov_deg=fr.K1_HFOV_DEG, bearing_sign=1.0, lost_hold=1.0, say="off")
    base.update(kw)
    return SimpleNamespace(**base)


def test_hook_is_inert_when_follow_is_off():
    hook = fr.FollowHook(hook_args(follow="off"))
    assert not hook.enabled and hook.runner is None
    hook.on_mode("FOLLOWING")
    hook.on_frame(person_at(2.0), 0.0, 544, 448)
    assert hook.status_text() == ""
    hook.close()


def test_hook_end_to_end_through_the_head_server(head_server):
    """Laptop side (hook + runner + policy) -> HTTP -> head server (dry run). The whole Mac path."""
    hook = fr.FollowHook(hook_args(follow="http", head_url=head_server, say="http"))
    try:
        # no lock yet: stand still
        time.sleep(0.3)
        assert "move=+0.00,+0.00,+0.00" in get(head_server + "/")[1]
        # come_here from 3 m: walk forward, inside the cap
        hook.on_mode("FOLLOWING")
        t_end = time.time() + 0.8
        while time.time() < t_end:
            hook.on_frame(person_at(3.0), 0.0, 544, 448)
            time.sleep(0.05)
        status = get(head_server + "/")[1]
        vx = float(status.split("move=")[1].split(",")[0])
        assert 0.3 < vx <= 0.4, status
        assert "3.0" in hook.status_text() or "2.9" in hook.status_text()
        # stop: zero within two ticks, and it stays zero
        hook.on_mode("STOPPED")
        time.sleep(0.35)
        assert "move=+0.00,+0.00,+0.00" in get(head_server + "/")[1]
        hook.on_frame(person_at(3.0), 0.0, 544, 448)
        time.sleep(0.3)
        assert "move=+0.00,+0.00,+0.00" in get(head_server + "/")[1]
        # come_here again, person close: back up, inside the cap
        hook.on_mode("FOLLOWING")
        t_end = time.time() + 0.8
        while time.time() < t_end:
            hook.on_frame(person_at(0.6), 0.0, 544, 448)
            time.sleep(0.05)
        vx = float(get(head_server + "/")[1].split("move=")[1].split(",")[0])
        assert -0.3 <= vx < -0.1
        # person walks out of view: stand still after the hold time
        t_end = time.time() + 1.6
        while time.time() < t_end:
            hook.on_frame(None, 0.0, 544, 448)
            time.sleep(0.05)
        assert "move=+0.00,+0.00,+0.00" in get(head_server + "/")[1]
        assert "timeouts=0" in get(head_server + "/")[1]       # the runner kept talking the whole time
    finally:
        hook.close()
    time.sleep(0.2)
    assert "move=+0.00,+0.00,+0.00" in get(head_server + "/")[1]


def test_hook_on_real_k1_recordings():
    """Feed the hook the landmarks the K1 camera really recorded, frame by frame, as gesture_head_track.py would.
    A person standing 2 m away must make it walk forward. A person at 1 m must not."""
    pd = pytest.importorskip("pandas")
    files = sorted(glob.glob(os.path.join(REPO, "data", "*_k1_*.csv")))
    if not files:
        pytest.skip("no K1 recordings in data/")
    df = pd.read_csv(files[0], low_memory=False)
    df = df[df["pose11_x"].notna() & (df["facing"] == "front") & (df["label"] == "none")]
    results = {}
    for metres in (1, 2, 4):
        rows = df[df["distance_m"] == metres].head(40)
        hook = fr.FollowHook(hook_args())
        try:
            hook.on_mode("FOLLOWING")
            seen = []
            for _, row in rows.iterrows():
                lms = [FakeLandmark(row["pose%d_x" % i], row["pose%d_y" % i], row["pose%d_v" % i]) for i in range(33)]
                person = SimpleNamespace(cx=(lms[11].x + lms[12].x) / 2, cy=(lms[11].y + lms[12].y) / 2, landmarks=lms)
                hook.on_frame(person, 0.0, int(row["img_w"]), int(row["img_h"]))
                seen.append(hook.distance)
                time.sleep(0.03)
            results[metres] = (float(np.median(seen)), hook.runner.last_command[0])
        finally:
            hook.close()
    assert results[1][0] == pytest.approx(1.0, abs=0.2) and results[2][0] == pytest.approx(2.0, abs=0.25)
    assert results[4][0] == pytest.approx(4.0, abs=0.6)
    assert abs(results[1][1]) < 0.2, "at 1 m the robot should be nearly still, got %+.2f m/s" % results[1][1]
    assert results[2][1] > 0.25 and results[4][1] > 0.3, "at 2 m and 4 m it should walk forward"


def test_hook_turns_toward_a_person_off_to_the_side():
    hook = fr.FollowHook(hook_args())
    try:
        hook.on_mode("FOLLOWING")
        for _ in range(8):                                       # person at 1.15 m, far to the left of the picture
            hook.on_frame(person_at(1.15, cx=0.1), math.radians(40), 544, 448)
            time.sleep(0.05)
        assert hook.bearing > math.radians(60)
        assert hook.runner.last_command[2] > 0.2                 # turning left, toward them
        hook.on_mode("NOT FOLLOWING")
        time.sleep(0.25)
        assert hook.runner.last_command == (0.0, 0.0, 0.0)
    finally:
        hook.close()


# ============================================================================ the gesture state: stop stays stopped

def test_stopped_never_times_out():
    gc = pytest.importorskip("gesture_common")
    assert gc.STOP_TIMEOUT_S is None
    assert gc.stop_left(gc.STOPPED, stopped_at=0.0, now=10_000.0) == float("inf")
    assert gc.state_text(gc.STOPPED, 0.0, 10_000.0) == "STOPPED"
    assert gc.next_state(gc.STOPPED, "come_here") == gc.FOLLOWING
    assert gc.next_state(gc.STOPPED, "shoo") == gc.NOT_FOLLOWING
    assert gc.next_state(gc.STOPPED, "stop") == gc.STOPPED
    assert gc.next_state(gc.NOT_FOLLOWING, "stop") == gc.NOT_FOLLOWING
