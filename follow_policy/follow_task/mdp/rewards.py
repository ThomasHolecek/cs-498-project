"""rewards.py

Reward functions. Each one takes ``env`` and returns one number per environment,
as a tensor of shape (num_envs,). No loops over environments.

WILL: this file is yours. ``placeholder_distance`` exists only so the
environment can run end to end. Replace it with your own terms.

Useful things on ``sim = env.follow_sim`` (all have one row per environment):

    sim.distance          true distance to the person, metres
    sim.bearing           true angle to the person, radians. 0 is straight ahead
    sim.in_band           True where the distance is inside the target band
    sim.cfg.band          the band itself, (1.0, 1.5)
    sim.mode              0 idle, 1 follow, 2 stop, 3 shoo  (IDLE, FOLLOW, STOP, SHOO)
    sim.time_in_mode      seconds since the mode last changed
    sim.command           the velocity command just given: forward, left, turn
    sim.robot_vel         the robot's true velocity: forward, left, turn
    sim.person_speed      how fast the person is walking, m/s
    sim.person_visible    False where the person is outside the view limit (follow mode only)
    sim.cfg.view_limit    the view limit, radians to either side

``env.action_manager.action`` and ``env.action_manager.prev_action`` hold the
policy's raw outputs for this step and the one before, shape (num_envs, 3).

To add a term, write the function here, then list it in ``RewardsCfg`` in
``env_cfg.py`` with a weight.
"""

from __future__ import annotations

from numpy import exp

import torch

import math

from ..sim_core import FOLLOW, IDLE, STOP  # noqa: F401  (for Will's terms)


def distance_reward(env, near: float = 1.0 , far: float = 1.3, width: float = 0.25)-> torch.Tensor:
    "Reward for being in the correct distance range"
    sim = env.follow_sim
    distance = sim.distance
    nearest = torch.clamp(distance, min=near, max = far)
    error = torch.abs(distance - nearest)
    score = torch.exp(-(error / width) ** 2)
    following = (sim.mode == FOLLOW).float()
    return score * following

def face_target_reward(env,  wall:float = math.radians(10), width: float = math.radians(30))-> torch.Tensor:
    "Reward for facing the Target(person)"
    sim = env.follow_sim
    bearing = torch.abs(sim.bearing)
    cut_off = torch.clamp(bearing, min=0.0, max=wall)
    error = torch.abs(bearing - cut_off)
    score = torch.exp(-(error / width) ** 2)
    following = (sim.mode == FOLLOW).float()
    return score * following

def depth_penalty(env, limit: float = 1.0)-> torch.Tensor:
    "penalty for being too close to the target"
    sim = env.follow_sim
    distance = sim.distance
    offset= torch.clamp(distance, min= limit)
    depth = torch.abs(distance - offset)
    penalty = depth**2
    following = (sim.mode == FOLLOW).float()
    return penalty * following

def stand_still_penalty(env)-> torch.Tensor:
    "penalty for moving when in stop or idle mode"
    sim = env.follow_sim
    commanded_vel = sim.command
    relative_vel = commanded_vel / sim.command_caps
    penalty = (relative_vel**2).sum(dim=1)
    stopidle = (sim.mode != FOLLOW).float()
    return penalty * stopidle
    
def smoothness_penalty(env)-> torch.Tensor:
    "penalty for changing the command too quickly"
    curr_action = env.action_manager.action
    prev_action = env.action_manager.prev_action
    jump = curr_action - prev_action
    penalty = (jump**2).sum(dim=1)
    following = (env.follow_sim.mode == FOLLOW).float()
    return penalty * following

def movement_penalty(env)-> torch.Tensor:
    "penalty for moving when in Following mode"
    sim = env.follow_sim
    commanded_vel = sim.command
    relative_vel = commanded_vel / sim.command_caps
    penalty = (relative_vel**2).sum(dim=1)
    following = (sim.mode == FOLLOW).float()
    return penalty * following

def side_movement_penalty(env)-> torch.Tensor:
    "penalty for moving laterally when in Following mode"
    sim = env.follow_sim
    commanded_side_vel = sim.command[:,1]
    relative_vel = commanded_side_vel / sim.command_caps[1]
    penalty = (relative_vel**2)
    following = (sim.mode == FOLLOW).float()
    return penalty * following
# ---------------------------------------------------------------------------
# WILL: your reward terms go below. Ideas from the plan, none of them written:
#   - stay inside the band while in follow mode
#   - face the person, in follow mode only (in stop mode the body stays still)
#   - do not come closer than 1.0 m
#   - change the command smoothly
#   - match the person's speed once inside the band
#   - stand still in stop mode and in idle mode
#   - back away in shoo mode
# ---------------------------------------------------------------------------
