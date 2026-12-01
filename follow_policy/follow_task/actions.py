"""actions.py

Connects the policy's output to the simulated world.

The policy outputs three numbers per robot, each in -1..1. This action term
scales them to a velocity command (forward, left, turn) and steps the world in
``sim_core.py``. It also restarts environments when their episodes end.
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.envs.utils.io_descriptors import GenericActionIODescriptor
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils import configclass

from .sim_core import FollowSim, FollowSimCfg


class VelocityCommandAction(ActionTerm):
    """Scales the policy's output to a velocity command and steps the follow world."""

    cfg: VelocityCommandActionCfg

    def __init__(self, cfg: VelocityCommandActionCfg, env):
        # ActionTerm's own constructor looks up a robot in the scene. Our robot lives in
        # FollowSim, not in the scene, so we run the grandparent constructor and set up
        # the two fields ActionTerm expects ourselves.
        ManagerTermBase.__init__(self, cfg, env)
        self._asset = None
        self._debug_vis_handle = None
        self._IO_descriptor = GenericActionIODescriptor()
        self._export_IO_descriptor = False

        self.sim = FollowSim(cfg.sim, env.num_envs, env.device)
        if abs(env.physics_dt - cfg.sim.dt) > 1e-9:
            raise ValueError(f"The simulation step ({env.physics_dt}) must equal FollowSimCfg.dt ({cfg.sim.dt}).")
        # observations, rewards and the curriculum reach the world through this
        env.follow_sim = self.sim

        self._raw_actions = torch.zeros(env.num_envs, 3, device=env.device)
        self._processed_actions = torch.zeros(env.num_envs, 3, device=env.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        """Called once per policy step."""
        self._raw_actions[:] = actions
        self._processed_actions[:] = self.sim.scale_action(actions)

    def apply_actions(self):
        """Called once per simulation step."""
        self.sim.step(self._processed_actions)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device)
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self.sim.reset(env_ids)


@configclass
class VelocityCommandActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = VelocityCommandAction
    asset_name: str = "unused"
    sim: FollowSimCfg = MISSING
