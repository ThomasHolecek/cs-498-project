"""local_env.py

Runs the follow world without Isaac Sim. It is used to replay a trained policy
for videos and numbers, and for quick checks on any computer.

It follows the same order of operations as Isaac Lab's environment step and
uses the same observation and reward functions.

OBS_TERMS must list the same inputs, in the same order, as ``PolicyCfg`` in
``env_cfg.py``. If you change the policy's inputs there, change them here too.
"""

from __future__ import annotations

import types

import torch
from tensordict import TensorDict

from . import mdp
from .sim_core import FollowSim, FollowSimCfg

OBS_TERMS = (mdp.distance, mdp.bearing, mdp.mode, mdp.last_command)


class LocalFollowEnv:
    def __init__(
        self, num_envs, rewards=(), cfg=None, device="cpu", policy_hz=10, episode_length_s=30.0, curriculum=None
    ):
        self.cfg = cfg or FollowSimCfg()
        self.num_envs, self.device, self.num_actions = num_envs, device, 3
        self.follow_sim = FollowSim(self.cfg, num_envs, device)
        self.decimation = round(1.0 / (policy_hz * self.cfg.dt))
        self.step_dt = self.decimation * self.cfg.dt
        self.max_episode_length = int(episode_length_s / self.step_dt)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.rewards, self.curriculum = rewards, curriculum
        zeros = torch.zeros(num_envs, 3, device=device)
        self.action_manager = types.SimpleNamespace(action=zeros.clone(), prev_action=zeros.clone())

    def get_observations(self):
        obs = torch.cat([f(self) for f in OBS_TERMS], dim=1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def step(self, actions):
        sim, am = self.follow_sim, self.action_manager
        am.prev_action, am.action = am.action, actions.clone()
        command = sim.scale_action(actions)
        for _ in range(self.decimation):
            sim.step(command)
        self.episode_length_buf += 1
        time_outs = self.episode_length_buf >= self.max_episode_length
        reward = torch.zeros(self.num_envs, device=self.device)
        for func, weight in self.rewards:
            reward = reward + weight * func(self) * self.step_dt
        ids = time_outs.nonzero().flatten()
        if len(ids) > 0:
            if self.curriculum is not None:
                self.curriculum(self, ids)
            am.action[ids] = 0.0
            am.prev_action[ids] = 0.0
            sim.reset(ids)
            self.episode_length_buf[ids] = 0
        return self.get_observations(), reward, time_outs.float(), {"time_outs": time_outs}
