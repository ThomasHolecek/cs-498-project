"""train_local.py

Trains PPO on the follow world without Isaac Sim, using the placeholder reward.
This is a plumbing check. It shows that the world can be learned at all.

Usage:  python tests/train_local.py [iterations]
"""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from follow_task import mdp  # noqa: E402
from follow_task.local_env import LocalFollowEnv  # noqa: E402
from follow_task.sim_core import FOLLOW as _FOLLOW  # noqa: E402


def _test_reward(env):
    """A simple reward used only by these checks, so they do not depend on rewards.py."""
    sim = env.follow_sim
    return -torch.abs(sim.distance - 1.25) * (sim.mode == _FOLLOW).float()


CFG = {
    "num_steps_per_env": 24,
    "save_interval": 10_000,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 1.0,
        "actor_obs_normalization": True,
        "critic_obs_normalization": True,
        "actor_hidden_dims": [64, 64],
        "critic_hidden_dims": [64, 64],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.005,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1.0e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
}


def band_fraction(env, policy, steps=300):
    """Average share of follow time spent in the band, over one episode per environment."""
    env.follow_sim.reset(None)
    env.episode_length_buf[:] = 0
    obs = env.get_observations()
    results = torch.zeros(env.num_envs)
    with torch.inference_mode():
        for t in range(steps):
            if t == steps - 1:
                results = env.follow_sim.band_fraction().clone()
            obs, _, _, _ = env.step(policy(obs))
    return results.mean().item()


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    torch.manual_seed(0)
    env = LocalFollowEnv(1024, rewards=[(_test_reward, 1.0)])
    runner = OnPolicyRunner(env, CFG, log_dir=tempfile.mkdtemp(), device="cpu")
    still = lambda obs: torch.zeros(env.num_envs, 3)  # noqa: E731
    before = band_fraction(env, still)
    sys.stdout = open(os.devnull, "w")
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    sys.stdout = sys.__stdout__
    after = band_fraction(env, runner.get_inference_policy(device="cpu"))
    print(f"time in band, standing still: {before:.2f}")
    print(f"time in band, after {iterations} iterations: {after:.2f}")


if __name__ == "__main__":
    main()
