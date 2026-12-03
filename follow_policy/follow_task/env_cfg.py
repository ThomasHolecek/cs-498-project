"""env_cfg.py

Puts the task together, in the same layout as HW3: a scene, actions,
observations, rewards, terminations and a curriculum.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import time_out
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp
from .actions import VelocityCommandActionCfg
from .sim_core import FollowSimCfg

SIM_CFG = FollowSimCfg()
POLICY_HZ = 10
"""How many times per second the policy picks a command."""


@configclass
class FollowSceneCfg(InteractiveSceneCfg):
    """Flat ground and a light. The robot and person live in FollowSim, so the scene is empty."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))
    light = AssetBaseCfg(
        prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0)
    )


@configclass
class ActionsCfg:
    velocity = VelocityCommandActionCfg(sim=SIM_CFG)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Inputs to the policy, in this order. 9 numbers in total."""

        distance = ObsTerm(func=mdp.distance)
        bearing = ObsTerm(func=mdp.bearing)
        mode = ObsTerm(func=mdp.mode)
        last_command = ObsTerm(func=mdp.last_command)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """WILL: list your reward terms here, each with a weight."""

    distance = RewTerm(func=mdp.distance_reward, weight=1.0, params={"width": 0.25})
    facing = RewTerm(func=mdp.face_target_reward, weight=0.5)
    too_close = RewTerm(func=mdp.depth_penalty, weight=-5.0)
    stand_still = RewTerm(func=mdp.stand_still_penalty, weight= -3.0)
    smoothness = RewTerm(func=mdp.smoothness_penalty, weight=-0.05)
    movement = RewTerm(func=mdp.movement_penalty, weight=-0.02)
    side_movement = RewTerm(func=mdp.side_movement_penalty, weight=-0.03)



@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=time_out, time_out=True)


@configclass
class CurriculumCfg:
    """WILL: swap the placeholder for your level rule."""

    levels = CurrTerm(func=mdp.placeholder_levels)


@configclass
class FollowEnvCfg(ManagerBasedRLEnvCfg):
    scene: FollowSceneCfg = FollowSceneCfg(num_envs=4096, env_spacing=1.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.sim.dt = SIM_CFG.dt
        self.decimation = round(1.0 / (POLICY_HZ * SIM_CFG.dt))
        self.sim.render_interval = self.decimation
        self.episode_length_s = 30.0
