"""check_rl_stack.py

Trains PPO for 3 iterations on a tiny fake environment. It needs no Isaac Sim,
so it takes seconds. It proves that torch, tensordict and rsl_rl work together
before we spend time starting the simulator.

Usage:  python check_rl_stack.py
"""

import importlib.metadata as md
import tempfile

import numpy
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner


class TinyEnv(VecEnv):
    """A point that is rewarded for moving toward zero. Same interface Isaac Lab uses."""

    def __init__(self, num_envs, device):
        self.num_envs, self.num_actions, self.device = num_envs, 2, device
        self.max_episode_length = 50
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cfg = {}
        self.pos = torch.randn(num_envs, 2, device=device)

    def get_observations(self):
        return TensorDict({"policy": self.pos.clone()}, batch_size=[self.num_envs])

    def step(self, actions):
        self.pos = self.pos + 0.1 * actions.clamp(-1, 1)
        self.episode_length_buf += 1
        reward = -self.pos.norm(dim=1)
        time_outs = self.episode_length_buf >= self.max_episode_length
        ids = time_outs.nonzero().flatten()
        self.pos[ids] = torch.randn(len(ids), 2, device=self.device)
        self.episode_length_buf[ids] = 0
        return self.get_observations(), reward, time_outs.float(), {"time_outs": time_outs}


CFG = {
    "num_steps_per_env": 24,
    "save_interval": 100,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 1.0,
        "actor_obs_normalization": False,
        "critic_obs_normalization": False,
        "actor_hidden_dims": [32, 32],
        "critic_hidden_dims": [32, 32],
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


def main():
    for name in ("torch", "torchvision", "numpy", "tensordict", "rsl-rl-lib"):
        print(f"{name:12s} {md.version(name)}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device       {device}")
    assert numpy.__version__.startswith("1.26"), "numpy must be 1.26.x for Isaac Sim 5.1"

    env = TinyEnv(num_envs=256, device=device)
    runner = OnPolicyRunner(env, CFG, log_dir=tempfile.mkdtemp(), device=device)
    runner.learn(num_learning_iterations=3)
    print("\nRL STACK OK")


if __name__ == "__main__":
    main()
