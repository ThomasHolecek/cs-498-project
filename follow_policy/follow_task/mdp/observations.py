"""observations.py

What the policy sees. Each function returns one row per environment.

``env.follow_sim`` is the simulated world from ``sim_core.py``.
The final choice of inputs is Will's. These are the ones in the project plan.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..sim_core import NUM_MODES


def distance(env) -> torch.Tensor:
    """Measured distance to the person, in metres. Shape (num_envs, 1)."""
    return env.follow_sim.measured_distance.unsqueeze(1)


def bearing(env) -> torch.Tensor:
    """Measured angle to the person, in radians. Zero is straight ahead, positive is left. Shape (num_envs, 1)."""
    return env.follow_sim.measured_bearing.unsqueeze(1)


def mode(env) -> torch.Tensor:
    """The gesture state as four numbers, one of which is 1: idle, follow, stop, shoo. Shape (num_envs, 4)."""
    return F.one_hot(env.follow_sim.mode, NUM_MODES).float()


def last_command(env) -> torch.Tensor:
    """The previous velocity command, each axis divided by its cap. Shape (num_envs, 3)."""
    sim = env.follow_sim
    return sim.command / sim.command_caps
