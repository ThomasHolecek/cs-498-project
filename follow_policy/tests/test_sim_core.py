"""Checks for the follow world. Run with:  python -m pytest tests -q   (no GPU or Isaac Sim needed)"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from follow_task import mdp  # noqa: E402
from follow_task.sim_core import FOLLOW, IDLE, STOP, FollowSim, FollowSimCfg  # noqa: E402
from follow_task.local_env import LocalFollowEnv  # noqa: E402
from follow_task.sim_core import FOLLOW as _FOLLOW  # noqa: E402


def _test_reward(env):
    """A simple reward used only by these checks, so they do not depend on rewards.py."""
    sim = env.follow_sim
    return -torch.abs(sim.distance - 1.25) * (sim.mode == _FOLLOW).float()


def quiet_cfg(**kw):
    """A world with no delay, noise or randomness in the body, for exact checks."""
    base = dict(
        delay_range=(0.0, 0.0),
        lag_range=(0.2, 0.2),
        speed_scale_range=(1.0, 1.0),
        distance_noise=0.0,
        bearing_noise=0.0,
        dropout_prob=0.0,
        stop_rule=False,  # most checks drive the body directly, in any mode
    )
    base.update(kw)
    return FollowSimCfg(**base)


def test_starts_idle_then_come_here_locks_on():
    torch.manual_seed(0)
    sim = FollowSim(FollowSimCfg(), 512)
    assert (sim.mode == IDLE).all()
    zero = torch.zeros(512, 3)
    for _ in range(int(4.0 / sim.cfg.dt)):  # first gesture by 2.0 s, mode change by 3.5 s
        sim.step(zero)
    assert (sim.mode != IDLE).any()
    assert ((sim.mode == FOLLOW) | (sim.mode == STOP) | (sim.mode == IDLE)).all()
    # nobody can reach stop without passing through follow first
    assert sim.ep_follow_steps[sim.mode == STOP].gt(0).all()


def test_start_distance_and_bearing_match_level():
    torch.manual_seed(0)
    for level, (lo, hi) in enumerate(lv.start_distance for lv in FollowSimCfg().levels):
        sim = FollowSim(FollowSimCfg(start_level=level), 2000)
        assert sim.distance.min() >= lo - 1e-4 and sim.distance.max() <= hi + 1e-4
        assert sim.bearing.abs().max() <= sim.cfg.start_bearing + 1e-4


def test_robot_reaches_commanded_speed_with_lag():
    sim = FollowSim(quiet_cfg(), 4)
    cmd = torch.tensor([[0.4, 0.0, 0.0]]).repeat(4, 1)
    sim.step(cmd)
    assert (sim.robot_vel[:, 0] < 0.1).all()  # not instant
    for _ in range(int(2.0 / sim.cfg.dt)):
        sim.step(cmd)
    assert torch.allclose(sim.robot_vel[:, 0], torch.full((4,), 0.4), atol=1e-3)
    assert torch.allclose(sim.robot_vel[:, 1:], torch.zeros(4, 2), atol=1e-6)


def test_delay_holds_back_the_command():
    sim = FollowSim(quiet_cfg(delay_range=(0.2, 0.2)), 4)
    cmd = torch.tensor([[0.4, 0.0, 0.0]]).repeat(4, 1)
    for _ in range(int(0.2 / sim.cfg.dt)):
        sim.step(cmd)
        assert (sim.robot_vel.abs() < 1e-9).all()
    sim.step(cmd)
    assert (sim.robot_vel[:, 0] > 0).all()


def test_forward_moves_along_heading_and_turn_is_left_positive():
    sim = FollowSim(quiet_cfg(), 1)
    sim.robot_yaw[:] = math.pi / 2  # facing +y
    for _ in range(100):
        sim.step(torch.tensor([[0.4, 0.0, 0.0]]))
    assert sim.robot_pos[0, 1] > 0.5 and abs(sim.robot_pos[0, 0]) < 1e-3
    yaw0 = sim.robot_yaw.clone()
    sim.step(torch.tensor([[0.0, 0.0, 1.0]]))
    assert _wrap(sim.robot_yaw - yaw0)[0] > 0


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def test_bearing_sign():
    sim = FollowSim(quiet_cfg(), 1)
    sim.robot_pos[:] = 0.0
    sim.robot_yaw[:] = 0.0
    sim.person_pos[0] = torch.tensor([1.0, 1.0])  # ahead and to the left
    assert abs(sim.bearing[0] - math.pi / 4) < 1e-5
    assert abs(sim.distance[0] - math.sqrt(2)) < 1e-5


def test_action_scaling_respects_caps():
    sim = FollowSim(FollowSimCfg(), 3)
    out = sim.scale_action(torch.tensor([[5.0, 5.0, 5.0], [-5.0, -5.0, -5.0], [0.5, 0.0, -0.5]]))
    c = sim.cfg
    assert torch.allclose(out[0], torch.tensor([c.max_forward, c.max_lateral, c.max_yaw_rate]))
    assert torch.allclose(out[1], torch.tensor([-c.max_backward, -c.max_lateral, -c.max_yaw_rate]))
    assert torch.allclose(out[2], torch.tensor([0.5 * c.max_forward, 0.0, -0.5 * c.max_yaw_rate]))


def test_shoo_releases_straight_to_idle():
    """Shoo unlocks the robot. The mode goes follow -> idle with no back-up phase, and only 3 modes exist."""
    torch.manual_seed(1)
    cfg = quiet_cfg(prob_shoo=1.0, first_gesture_time=(0.1, 0.1), gesture_delay=(0.1, 0.1))
    sim = FollowSim(cfg, 64)
    zero = torch.zeros(64, 3)
    followed = torch.zeros(64, dtype=torch.bool)
    released = torch.zeros(64, dtype=torch.bool)
    start = sim.robot_pos.clone()
    for _ in range(int(29.0 / sim.cfg.dt)):
        sim.step(zero)
        assert sim.mode.max() <= STOP  # there is no fourth mode
        released |= followed & (sim.mode == IDLE)
        followed |= sim.mode == FOLLOW
    assert followed.all() and released.all()
    assert not (sim.mode == STOP).any()  # with shoo certain, stop is never reached
    assert torch.equal(sim.robot_pos, start)  # nothing in the world moves the robot on shoo


def test_partial_reset_only_touches_given_envs():
    torch.manual_seed(0)
    sim = FollowSim(FollowSimCfg(), 8)
    for _ in range(200):
        sim.step(torch.rand(8, 3) - 0.5)
    before = sim.robot_pos.clone()
    sim.reset(torch.tensor([1, 5]))
    assert (sim.robot_pos[[1, 5]] == 0).all() and (sim.ep_steps[[1, 5]] == 0).all()
    keep = [0, 2, 3, 4, 6, 7]
    assert torch.equal(sim.robot_pos[keep], before[keep]) and (sim.ep_steps[keep] == 200).all()


def test_observation_shapes_and_finite_values():
    env = LocalFollowEnv(32, rewards=[(_test_reward, 1.0)])
    obs = env.get_observations()["policy"]
    assert obs.shape == (32, 8)
    for _ in range(700):  # more than two full episodes
        obs, rew, done, _ = env.step(torch.rand(32, 3) * 2 - 1)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
    assert rew.shape == (32,) and done.shape == (32,)


def test_levels_change_the_person():
    torch.manual_seed(0)
    speeds = []
    for level in (0, 3):
        sim = FollowSim(FollowSimCfg(start_level=level, prob_shoo=0.0), 2000)
        top = torch.zeros(2000)
        for _ in range(int(15.0 / sim.cfg.dt)):
            sim.step(torch.zeros(2000, 3))
            top = torch.maximum(top, sim.person_speed)
        assert top.max() <= sim.cfg.levels[level].person_speed_max + 1e-4
        speeds.append(top.mean().item())
    assert speeds[1] > speeds[0]


def test_state_survives_inference_mode():
    """The training library steps inside inference mode, then resets and evaluates outside it."""
    sim = FollowSim(FollowSimCfg(), 16)
    with torch.inference_mode():
        for _ in range(20):
            sim.step(torch.zeros(16, 3))
        sim.reset(torch.tensor([0, 3]))
    sim.reset(torch.tensor([1, 2]))
    sim.step(torch.zeros(16, 3))
    sim.level[torch.tensor([4])] += 1
    assert not any(t.is_inference() for t in vars(sim).values() if isinstance(t, torch.Tensor))


def _place_person(sim, bearing_deg, dist=1.2):
    sim.robot_pos[:] = 0.0
    sim.robot_yaw[:] = 0.0
    ang = math.radians(bearing_deg)
    sim.person_pos[:] = torch.tensor([dist * math.cos(ang), dist * math.sin(ang)])


def test_view_limit_freezes_readings_in_follow_mode_only():
    cfg = quiet_cfg(first_gesture_time=(100.0, 100.0), person_segment_time=(100.0, 100.0))
    zero = torch.zeros(4, 3)

    # (the person drifts a few millimetres per step while followed, so the checks allow a small error)
    # follow mode, person in front: seen, readings are fresh
    sim = FollowSim(cfg, 4)
    sim.mode[:] = FOLLOW
    _place_person(sim, 30.0)
    sim.step(zero)
    assert sim.person_visible.all()
    assert torch.allclose(sim.measured_bearing, torch.full((4,), math.radians(30.0)), atol=5e-3)

    # follow mode, person past the limit: lost, readings keep their old values
    _place_person(sim, 120.0, dist=2.5)
    sim.step(zero)
    assert (~sim.person_visible).all() and (sim.ep_lost_steps == 1).all()
    assert torch.allclose(sim.measured_bearing, torch.full((4,), math.radians(30.0)), atol=5e-3)
    assert torch.allclose(sim.measured_distance, torch.full((4,), 1.2), atol=5e-3)

    # just inside the limit on the other side: seen again
    _place_person(sim, -89.0)
    sim.step(zero)
    assert sim.person_visible.all()
    assert torch.allclose(sim.measured_bearing, torch.full((4,), math.radians(-89.0)), atol=5e-3)

    # stop mode: the limit does not apply, even with the person behind the robot
    sim.mode[:] = STOP
    _place_person(sim, 170.0)
    sim.step(zero)
    assert sim.person_visible.all()
    assert torch.allclose(sim.measured_bearing, torch.full((4,), math.radians(170.0)), atol=5e-3)


def test_stop_rule_zeroes_the_command_outside_follow():
    cfg = quiet_cfg(stop_rule=True)
    sim = FollowSim(cfg, 6)
    full = torch.tensor([[0.5, 0.2, 1.0]]).repeat(6, 1)
    sim.mode[:2] = IDLE
    sim.mode[2:4] = FOLLOW
    sim.mode[4:] = STOP
    sim._gesture_timer[:] = 1e6  # no gestures during the check
    for _ in range(100):
        sim.step(full)
    follow, other = slice(2, 4), [0, 1, 4, 5]
    assert torch.allclose(sim.command[follow], full[follow])
    assert (sim.command[other] == 0).all()
    assert (sim.robot_vel[other].abs() < 1e-6).all() and (sim.robot_pos[other].abs() < 1e-6).all()
    assert (sim.robot_vel[follow, 0] > 0.3).all()

    # a robot already moving slows down through the body's lag, it does not freeze in one step
    sim.mode[2:4] = STOP
    sim.step(full)
    assert (sim.robot_vel[follow, 0] > 0.2).all()
    for _ in range(200):
        sim.step(full)
    assert (sim.robot_vel[follow].abs() < 0.01).all()

    # with the rule off, the policy drives in every mode
    sim2 = FollowSim(quiet_cfg(stop_rule=False), 2)
    sim2.mode[:] = STOP
    sim2._gesture_timer[:] = 1e6
    sim2.step(full[:2])
    assert torch.allclose(sim2.command, full[:2])
