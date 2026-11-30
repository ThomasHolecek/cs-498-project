"""Following policy task for the Booster K1 class project.

Importing this package registers the task with Gymnasium, so Isaac Lab's
train and play scripts can find it by name.
"""

import gymnasium as gym

TASK_NAME = "K1-Follow-v0"

gym.register(
    id=TASK_NAME,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:FollowEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FollowPPORunnerCfg",
    },
)
