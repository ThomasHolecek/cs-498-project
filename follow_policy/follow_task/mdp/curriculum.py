"""curriculum.py

Moves environments between difficulty levels.

Isaac Lab calls a curriculum function when episodes end, just before those
environments restart. ``env_ids`` lists the environments that are restarting.
The function should set ``sim.level[env_ids]``. The restart then uses the new level.

WILL: this file is yours. ``placeholder_levels`` changes nothing. It only
reports the average level so the logs have a number.

Useful things on ``sim = env.follow_sim``:

    sim.level                  current level of each environment, 0 is the easiest
    sim.num_levels             how many levels exist (see ``levels`` in sim_core.py)
    sim.band_fraction()        share of follow-mode time spent in the band this episode
    sim.ep_follow_steps        steps spent in follow mode this episode
    sim.ep_min_distance        closest the robot got to the person this episode
    sim.ep_lost_steps          steps this episode with the person out of sight

One thing to handle: the very first call happens before any episode has run,
so the episode numbers are all zero then. ``sim.ep_steps[env_ids] > 0`` tells
you which environments have really finished an episode.
"""

from __future__ import annotations

import torch


def placeholder_levels(env, env_ids) -> torch.Tensor:
    """PLACEHOLDER, to be replaced. Leaves every level alone and returns the average level for logging."""
    return env.follow_sim.level.float().mean()


# ---------------------------------------------------------------------------
# WILL: your level rule goes below. From the plan:
#   - move up one level after a good episode
#   - move down one level after a poor one
#   - send environments that clear the top level to a random level
# ---------------------------------------------------------------------------
