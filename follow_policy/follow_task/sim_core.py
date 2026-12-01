"""sim_core.py

The simulated world for the following policy, in plain PyTorch.

Every environment holds one robot and one person on flat ground.

* The robot is a "sliding dot". It moves at the commanded velocity, after a
  delay and with some lag, so it reacts like a walking robot would.
* The person walks a random path and makes gestures on a random schedule.
* A small state machine turns gestures into a mode: idle, follow, stop, shoo.

Nothing in this file needs Isaac Sim, so it can be tested on any computer.
Isaac Lab wraps it in ``actions.py``.

All tensors have one row per environment.

Note for anyone editing: state is always updated in place (``x.copy_(...)`` or
``x[ids] = ...``), never replaced (``self.x = ...``). The training library steps
the world inside ``torch.inference_mode()``. A tensor created there cannot be
edited later outside it, which would break resets and evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

# Modes set by the gesture state machine.
IDLE, FOLLOW, STOP, SHOO = 0, 1, 2, 3
MODE_NAMES = ("idle", "follow", "stop", "shoo")
NUM_MODES = 4


@dataclass
class LevelCfg:
    """One curriculum level. Harder levels start farther away and move more."""

    start_distance: tuple[float, float]
    """Range of the person's starting distance from the robot, in metres."""
    person_speed_max: float
    """Fastest the person walks, in m/s."""
    person_turn_max: float
    """Fastest the person turns while walking, in rad/s."""
    person_pause_prob: float
    """Chance that the person stands still for one stretch of walking."""
    gesture_interval: tuple[float, float]
    """Range of the time between gestures, in seconds."""


@dataclass
class FollowSimCfg:
    """Every number here is a starting value from the project plan. They are Will's to tune."""

    dt: float = 0.02
    """Time step of the simulated body, in seconds (50 times per second)."""

    # --- speed caps: the policy's output of -1..1 is scaled to these
    max_forward: float = 0.5
    max_backward: float = 0.3
    max_lateral: float = 0.2
    max_yaw_rate: float = 1.0

    # --- how the body responds to a command (picked at random per episode)
    delay_range: tuple[float, float] = (0.0, 0.3)
    """Seconds before a command starts to take effect."""
    lag_range: tuple[float, float] = (0.2, 0.6)
    """Time constant, in seconds, for the body to reach a new speed."""
    speed_scale_range: tuple[float, float] = (0.8, 1.1)
    """The real speed is the command times this."""
    max_lin_accel: float = 1.0
    max_yaw_accel: float = 3.0

    # --- the task
    band: tuple[float, float] = (1.0, 1.5)
    """Target distance from the person, in metres."""
    shoo_backoff: float = 1.0
    """How far the robot should back away on shoo, in metres."""
    shoo_timeout: float = 6.0
    """Shoo ends after this many seconds even if the robot did not back away."""

    # --- gestures
    first_gesture_time: tuple[float, float] = (0.5, 2.0)
    """Range of the time until the first "come here", in seconds."""
    gesture_delay: tuple[float, float] = (0.5, 1.5)
    """Seconds from a gesture to the mode change (the classifier's window)."""
    prob_shoo: float = 0.3
    """When a gesture could be shoo, the chance that it is."""
    prob_keep_walking_on_stop: float = 0.5
    """Chance that the person keeps walking after showing stop."""

    # --- the person
    start_bearing: float = 0.6
    """The person starts within this angle of straight ahead, in radians."""
    person_segment_time: tuple[float, float] = (1.0, 4.0)
    """The person picks a new speed and turn rate this often, in seconds."""
    person_speed_lag: float = 0.5

    # --- what the robot can see
    view_limit: float = math.radians(90.0)
    """In follow mode, the person is lost when they are farther than this to either side of the
    robot's body, in radians. It stands for the head's turning range plus the camera's width.
    There is no moving head in the sim. In idle, stop and shoo the person always counts as seen."""

    # --- sensor noise
    distance_noise: float = 0.03
    bearing_noise: float = 0.03
    dropout_prob: float = 0.05
    """Chance per step that the sensor gives no new reading."""

    # --- curriculum levels (level 0 is the easiest)
    levels: list[LevelCfg] = field(
        default_factory=lambda: [
            LevelCfg((1.5, 2.0), 0.2, 0.2, 0.3, (8.0, 15.0)),
            LevelCfg((1.5, 2.0), 0.4, 0.5, 0.2, (6.0, 12.0)),
            LevelCfg((2.0, 4.0), 0.5, 0.8, 0.2, (4.0, 9.0)),
            LevelCfg((2.0, 4.0), 0.5, 1.5, 0.2, (2.5, 6.0)),
        ]
    )
    start_level: int = 0
    """Level every environment starts at."""


def _uniform(n: int, lo, hi, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=device)


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    """Wrap an angle to the range -pi..pi."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class FollowSim:
    """Robots following people. One robot and one person per environment."""

    def __init__(self, cfg: FollowSimCfg, num_envs: int, device: str | torch.device = "cpu"):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        n, d = num_envs, self.device

        z = lambda *shape: torch.zeros(n, *shape, device=d)  # noqa: E731

        # robot: position and heading on the ground, and its true velocity in its own frame
        self.robot_pos = z(2)
        self.robot_yaw = z()
        self.robot_vel = z(3)  # forward m/s, left m/s, turn rad/s
        self.command = z(3)  # last command given, same units, after the speed caps

        # per-episode response of the body
        self.delay_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.lag = torch.ones(n, device=d)
        self.speed_scale = torch.ones(n, device=d)
        self._max_delay_steps = int(math.ceil(cfg.delay_range[1] / cfg.dt))
        self._cmd_history = z(self._max_delay_steps + 1, 3)  # index 0 is the newest

        # person
        self.person_pos = z(2)
        self.person_heading = z()
        self.person_speed = z()
        self._person_target_speed = z()
        self._person_turn_rate = z()
        self._person_segment_timer = z()
        self._person_walks_on_stop = torch.zeros(n, dtype=torch.bool, device=d)

        # gestures and mode
        self.mode = torch.full((n,), IDLE, dtype=torch.long, device=d)
        self.time_in_mode = z()
        self._pending_mode = torch.full((n,), -1, dtype=torch.long, device=d)
        self._pending_timer = z()
        self._gesture_timer = z()
        self._shoo_start_distance = z()

        # what the sensors report (noisy, sometimes stale)
        self.measured_distance = z()
        self.measured_bearing = z()
        self.person_visible = torch.ones(n, dtype=torch.bool, device=d)

        # curriculum level of each environment
        self.level = torch.full((n,), cfg.start_level, dtype=torch.long, device=d)
        self._level_table = torch.tensor(
            [
                [
                    lv.start_distance[0],
                    lv.start_distance[1],
                    lv.person_speed_max,
                    lv.person_turn_max,
                    lv.person_pause_prob,
                    lv.gesture_interval[0],
                    lv.gesture_interval[1],
                ]
                for lv in cfg.levels
            ],
            device=d,
        )

        # episode statistics, for grading and logging
        self.ep_steps = z()
        self.ep_follow_steps = z()
        self.ep_in_band_steps = z()
        self.ep_lost_steps = z()
        self.ep_min_distance = torch.full((n,), float("inf"), device=d)

        self.reset(torch.arange(n, device=d))

    # ------------------------------------------------------------------ properties
    @property
    def num_levels(self) -> int:
        return len(self.cfg.levels)

    @property
    def command_caps(self) -> torch.Tensor:
        """Largest command on each axis: forward, left, turn."""
        c = self.cfg
        return torch.tensor([c.max_forward, c.max_lateral, c.max_yaw_rate], device=self.device)

    @property
    def distance(self) -> torch.Tensor:
        """True distance from robot to person, in metres."""
        return torch.linalg.norm(self.person_pos - self.robot_pos, dim=1)

    @property
    def bearing(self) -> torch.Tensor:
        """True angle to the person from the robot's heading. Zero is straight ahead, positive is left."""
        delta = self.person_pos - self.robot_pos
        return _wrap(torch.atan2(delta[:, 1], delta[:, 0]) - self.robot_yaw)

    @property
    def in_band(self) -> torch.Tensor:
        """True where the robot is inside the target distance band."""
        dist = self.distance
        return (dist >= self.cfg.band[0]) & (dist <= self.cfg.band[1])

    def _level_params(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self._level_table[self.level[env_ids].clamp(0, self.num_levels - 1)]

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids: torch.Tensor) -> None:
        """Start new episodes for the given environments, using each one's current level."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        m = len(env_ids)
        if m == 0:
            return
        c, d = self.cfg, self.device
        p = self._level_params(env_ids)

        # robot at the centre of its environment, facing a random way
        self.robot_pos[env_ids] = 0.0
        self.robot_yaw[env_ids] = _uniform(m, -math.pi, math.pi, d)
        self.robot_vel[env_ids] = 0.0
        self.command[env_ids] = 0.0
        self._cmd_history[env_ids] = 0.0

        self.delay_steps[env_ids] = torch.round(_uniform(m, *c.delay_range, d) / c.dt).long()
        self.lag[env_ids] = _uniform(m, *c.lag_range, d)
        self.speed_scale[env_ids] = _uniform(m, *c.speed_scale_range, d)

        # person roughly in front of the robot, standing still
        dist = _uniform(m, p[:, 0], p[:, 1], d)
        angle = self.robot_yaw[env_ids] + _uniform(m, -c.start_bearing, c.start_bearing, d)
        self.person_pos[env_ids] = torch.stack((dist * torch.cos(angle), dist * torch.sin(angle)), dim=1)
        self.person_heading[env_ids] = _uniform(m, -math.pi, math.pi, d)
        self.person_speed[env_ids] = 0.0
        self._person_target_speed[env_ids] = 0.0
        self._person_turn_rate[env_ids] = 0.0
        self._person_segment_timer[env_ids] = 0.0
        self._person_walks_on_stop[env_ids] = False

        # every episode starts idle. The first gesture is always "come here".
        self.mode[env_ids] = IDLE
        self.time_in_mode[env_ids] = 0.0
        self._pending_mode[env_ids] = -1
        self._pending_timer[env_ids] = 0.0
        self._gesture_timer[env_ids] = _uniform(m, *c.first_gesture_time, d)
        self._shoo_start_distance[env_ids] = 0.0

        self.ep_steps[env_ids] = 0.0
        self.ep_follow_steps[env_ids] = 0.0
        self.ep_in_band_steps[env_ids] = 0.0
        self.ep_lost_steps[env_ids] = 0.0
        self.ep_min_distance[env_ids] = float("inf")

        self._measure(env_ids, force=True)

    # ------------------------------------------------------------------ step
    def scale_action(self, action: torch.Tensor) -> torch.Tensor:
        """Turn a policy output in -1..1 into a velocity command inside the speed caps."""
        c = self.cfg
        a = action.clamp(-1.0, 1.0)
        forward = torch.where(a[:, 0] >= 0, a[:, 0] * c.max_forward, a[:, 0] * c.max_backward)
        return torch.stack((forward, a[:, 1] * c.max_lateral, a[:, 2] * c.max_yaw_rate), dim=1)

    def step(self, command: torch.Tensor) -> None:
        """Advance every environment by one time step.

        Args:
            command: velocity command per environment: forward m/s, left m/s, turn rad/s.
        """
        self.command.copy_(command)
        self._step_robot(command)
        self._step_gestures()
        self._step_person()
        self._measure(None)
        self._update_stats()

    def _step_robot(self, command: torch.Tensor) -> None:
        c, dt = self.cfg, self.cfg.dt
        # delay: the body acts on the command from `delay_steps` ago
        self._cmd_history.copy_(torch.roll(self._cmd_history, shifts=1, dims=1))
        self._cmd_history[:, 0] = command
        delayed = self._cmd_history[torch.arange(self.num_envs, device=self.device), self.delay_steps]
        # lag and acceleration limit: the true velocity moves toward the target
        target = delayed * self.speed_scale.unsqueeze(1)
        change = (target - self.robot_vel) * (dt / self.lag).clamp(max=1.0).unsqueeze(1)
        limit = torch.tensor([c.max_lin_accel, c.max_lin_accel, c.max_yaw_accel], device=self.device) * dt
        self.robot_vel.copy_(self.robot_vel + torch.maximum(torch.minimum(change, limit), -limit))
        # move
        vx, vy, wz = self.robot_vel.unbind(dim=1)
        cos, sin = torch.cos(self.robot_yaw), torch.sin(self.robot_yaw)
        self.robot_pos.copy_(self.robot_pos + torch.stack((vx * cos - vy * sin, vx * sin + vy * cos), dim=1) * dt)
        self.robot_yaw.copy_(_wrap(self.robot_yaw + wz * dt))

    def _step_gestures(self) -> None:
        c, dt, d, n = self.cfg, self.cfg.dt, self.device, self.num_envs
        self.time_in_mode += dt
        p = self._level_table[self.level.clamp(0, self.num_levels - 1)]

        # 1. the person makes a gesture when the timer runs out
        self._gesture_timer -= dt
        gesture_now = (self._gesture_timer <= 0) & (self._pending_mode < 0) & (self.mode != SHOO)
        if gesture_now.any():
            shoo = torch.rand(n, device=d) < c.prob_shoo
            from_follow = torch.where(shoo, SHOO, STOP)
            from_stop = torch.where(shoo, SHOO, FOLLOW)
            new_mode = torch.where(self.mode == IDLE, FOLLOW, torch.where(self.mode == FOLLOW, from_follow, from_stop))
            self._pending_mode.copy_(torch.where(gesture_now, new_mode, self._pending_mode))
            self._pending_timer.copy_(torch.where(gesture_now, _uniform(n, *c.gesture_delay, d), self._pending_timer))

        # 2. the mode changes a moment later, when the classifier has seen the gesture
        self._pending_timer -= dt
        switch = (self._pending_mode >= 0) & (self._pending_timer <= 0)
        if switch.any():
            self.mode.copy_(torch.where(switch, self._pending_mode, self.mode))
            self.time_in_mode.copy_(torch.where(switch, torch.zeros_like(self.time_in_mode), self.time_in_mode))
            self._gesture_timer.copy_(torch.where(switch, _uniform(n, p[:, 5], p[:, 6], d), self._gesture_timer))
            self._shoo_start_distance.copy_(torch.where(switch, self.distance, self._shoo_start_distance))
            keep_walking = torch.rand(n, device=d) < c.prob_keep_walking_on_stop
            self._person_walks_on_stop.copy_(torch.where(switch, keep_walking, self._person_walks_on_stop))
            self._pending_mode.copy_(torch.where(switch, torch.full_like(self._pending_mode, -1), self._pending_mode))

        # 3. shoo ends once the robot has backed away, or after a time limit. Then the robot is idle.
        backed_off = self.distance - self._shoo_start_distance >= c.shoo_backoff
        shoo_done = (self.mode == SHOO) & (backed_off | (self.time_in_mode >= c.shoo_timeout))
        if shoo_done.any():
            self.mode.copy_(torch.where(shoo_done, torch.full_like(self.mode, IDLE), self.mode))
            self.time_in_mode.copy_(torch.where(shoo_done, torch.zeros_like(self.time_in_mode), self.time_in_mode))
            self._gesture_timer.copy_(
                torch.where(shoo_done, _uniform(n, *c.first_gesture_time, d), self._gesture_timer)
            )

    def _step_person(self) -> None:
        c, dt, d, n = self.cfg, self.cfg.dt, self.device, self.num_envs
        p = self._level_table[self.level.clamp(0, self.num_levels - 1)]

        # pick a new speed and turn rate every few seconds
        self._person_segment_timer -= dt
        new_segment = self._person_segment_timer <= 0
        if new_segment.any():
            pause = torch.rand(n, device=d) < p[:, 4]
            speed = torch.where(pause, torch.zeros(n, device=d), _uniform(n, 0.3, 1.0, d) * p[:, 2])
            turn = _uniform(n, -1.0, 1.0, d) * p[:, 3]
            self._person_target_speed.copy_(torch.where(new_segment, speed, self._person_target_speed))
            self._person_turn_rate.copy_(torch.where(new_segment, turn, self._person_turn_rate))
            self._person_segment_timer.copy_(
                torch.where(new_segment, _uniform(n, *c.person_segment_time, d), self._person_segment_timer)
            )

        # the person walks while being followed, and sometimes after showing stop
        walking = (self.mode == FOLLOW) | ((self.mode == STOP) & self._person_walks_on_stop)
        target = torch.where(walking, self._person_target_speed, torch.zeros(n, device=d))
        self.person_speed.copy_(self.person_speed + (target - self.person_speed) * min(dt / c.person_speed_lag, 1.0))
        self.person_heading.copy_(_wrap(self.person_heading + torch.where(walking, self._person_turn_rate, 0.0) * dt))
        step = torch.stack((torch.cos(self.person_heading), torch.sin(self.person_heading)), dim=1)
        self.person_pos.copy_(self.person_pos + step * (self.person_speed * dt).unsqueeze(1))

    def _measure(self, env_ids: torch.Tensor | None, force: bool = False) -> None:
        """Update what the sensors report. Adds noise, and keeps the old reading on a dropout or when out of sight."""
        c = self.cfg
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        m = len(env_ids)
        dist = self.distance[env_ids] + c.distance_noise * torch.randn(m, device=self.device)
        bearing = self.bearing[env_ids] + c.bearing_noise * torch.randn(m, device=self.device)
        fresh = (
            torch.ones(m, dtype=torch.bool, device=self.device)
            if force
            else (torch.rand(m, device=self.device) >= c.dropout_prob)
        )
        # view limit: while following, a person too far to the side is out of sight and the readings freeze
        visible = (self.mode[env_ids] != FOLLOW) | (self.bearing[env_ids].abs() <= c.view_limit)
        self.person_visible[env_ids] = visible
        if not force:
            fresh = fresh & visible
        self.measured_distance[env_ids] = torch.where(fresh, dist.clamp(min=0.0), self.measured_distance[env_ids])
        self.measured_bearing[env_ids] = torch.where(fresh, _wrap(bearing), self.measured_bearing[env_ids])

    def _update_stats(self) -> None:
        following = self.mode == FOLLOW
        self.ep_steps += 1.0
        self.ep_follow_steps += following.float()
        self.ep_in_band_steps += (following & self.in_band).float()
        self.ep_lost_steps += (~self.person_visible).float()
        self.ep_min_distance.copy_(torch.minimum(self.ep_min_distance, self.distance))

    # ------------------------------------------------------------------ helpers for grading
    def band_fraction(self) -> torch.Tensor:
        """Share of this episode's follow-mode time spent inside the band. Zero if never in follow mode."""
        return self.ep_in_band_steps / self.ep_follow_steps.clamp(min=1.0)
