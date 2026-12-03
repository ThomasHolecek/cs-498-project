"""make_video.py

Replays a trained policy in the follow world and saves a top-down video plus a
few numbers. It needs no Isaac Sim, so it starts in seconds.

Usage:
    python make_video.py                     newest run, newest checkpoint
    python make_video.py --run <run folder>  a specific run
    python make_video.py --level 2           a different curriculum level
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from follow_task.local_env import LocalFollowEnv  # noqa: E402
from follow_task.sim_core import FOLLOW, MODE_NAMES, FollowSimCfg  # noqa: E402

MODE_COLORS = {"idle": "#7f7f7f", "follow": "#2ca02c", "stop": "#d62728"}
PANELS = 4  # robots shown in the video
VIEW = 2.6  # metres from the centre of each panel to its edge


def newest_run(root: str) -> str:
    runs = sorted(d for d in glob.glob(os.path.join(root, "*")) if glob.glob(os.path.join(d, "model_*.pt")))
    if not runs:
        raise SystemExit(f"No finished runs with a checkpoint under {root}")
    return runs[-1]


def newest_checkpoint(run: str) -> str:
    files = glob.glob(os.path.join(run, "model_*.pt"))
    return max(files, key=lambda f: int(re.search(r"model_(\d+)\.pt", f).group(1)))


def load_policy(run: str, checkpoint: str, env, device: str):
    """Rebuild the policy from the run's saved settings and load its weights."""
    from rsl_rl.runners import OnPolicyRunner

    with open(os.path.join(run, "params", "agent.yaml")) as f:
        agent_cfg = yaml.unsafe_load(f)  # our own file, written by Isaac Lab during training
    runner = OnPolicyRunner(env, agent_cfg, log_dir=None, device=device)
    runner.load(checkpoint, map_location=device)
    return runner.get_inference_policy(device=device)


def rollout(env, policy, steps: int):
    """Run one episode. Returns a list of per-step snapshots for the first few robots, and summary numbers."""
    sim = env.follow_sim
    obs = env.get_observations()
    frames = []
    top_speed = torch.zeros(env.num_envs, device=env.device)
    jerk_sum = torch.zeros(env.num_envs, device=env.device)
    prev_cmd = sim.command.clone()
    k = PANELS
    with torch.inference_mode():
        for t in range(steps):
            frames.append(
                dict(
                    t=t * env.step_dt,
                    robot=sim.robot_pos[:k].cpu().clone(),
                    yaw=sim.robot_yaw[:k].cpu().clone(),
                    person=sim.person_pos[:k].cpu().clone(),
                    mode=sim.mode[:k].cpu().clone(),
                    dist=sim.distance[:k].cpu().clone(),
                    cmd=sim.command[:k].cpu().clone(),
                    seen=sim.person_visible[:k].cpu().clone(),
                )
            )
            if t == steps - 1:  # read the episode numbers just before the world restarts
                stats = dict(
                    band=sim.band_fraction().mean().item(),
                    followed=(sim.ep_follow_steps > 0).float().mean().item(),
                    closest=sim.ep_min_distance.min().item(),
                    closest_typical=sim.ep_min_distance.median().item(),
                    lost=(sim.ep_lost_steps / sim.ep_steps.clamp(min=1)).mean().item(),
                )
            obs, _, _, _ = env.step(policy(obs))
            speed = torch.linalg.norm(sim.robot_vel[:, :2], dim=1)
            top_speed = torch.maximum(top_speed, speed)
            jerk_sum += torch.linalg.norm(sim.command - prev_cmd, dim=1)
            prev_cmd = sim.command.clone()
    stats["top_speed"] = top_speed.max().item()
    stats["command_change"] = (jerk_sum / steps).mean().item()
    return frames, stats


def draw_video(frames, cfg: FollowSimCfg, path: str, fps: int, title: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle, Polygon, Wedge
    from matplotlib.ticker import MultipleLocator

    fig, axes = plt.subplots(2, 2, figsize=(9, 9.4), dpi=80)
    fig.suptitle(title + "\ngreen ring = target distance   red disc = too close   grid = 1 m", fontsize=11)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.03, top=0.91, wspace=0.06, hspace=0.12)
    art = []
    for i, ax in enumerate(axes.flat):
        ax.set_aspect("equal")
        # a faint 1 m grid fixed to the floor, so movement is visible while the view follows the pair
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        ax.grid(True, color="#d9d9d4", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelbottom=False, labelleft=False)
        ax.set_facecolor("#f7f7f5")
        band = Wedge((0, 0), cfg.band[1], 0, 360, width=cfg.band[1] - cfg.band[0], color="#2ca02c", alpha=0.18)
        too_close = Circle((0, 0), cfg.band[0], color="#d62728", alpha=0.07)
        person = Circle((0, 0), 0.15, color="#1f77b4")
        robot = Polygon([[0, 0]], closed=True, color="#7f7f7f")
        (p_trail,) = ax.plot([], [], color="#1f77b4", lw=1, alpha=0.5)
        (r_trail,) = ax.plot([], [], color="#444444", lw=1, alpha=0.6)
        (sight,) = ax.plot([], [], color="#d62728", lw=1, ls=":")
        for patch in (too_close, band, person, robot):
            ax.add_patch(patch)
        text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=9, family="monospace")
        art.append(
            dict(
                ax=ax,
                band=band,
                too_close=too_close,
                person=person,
                robot=robot,
                p_trail=p_trail,
                r_trail=r_trail,
                sight=sight,
                text=text,
            )
        )

    def robot_shape(x, y, yaw, size=0.22):
        pts = [(size, 0.0), (-0.6 * size, 0.6 * size), (-0.6 * size, -0.6 * size)]  # a triangle pointing forward
        c, s = math.cos(yaw), math.sin(yaw)
        return [[x + px * c - py * s, y + px * s + py * c] for px, py in pts]

    def update(n):
        f = frames[n]
        lo = max(0, n - 40)
        for i, a in enumerate(art):
            px, py = f["person"][i].tolist()
            rx, ry = f["robot"][i].tolist()
            mode = MODE_NAMES[int(f["mode"][i])]
            a["band"].set_center((px, py))
            a["too_close"].set_center((px, py))
            a["person"].set_center((px, py))
            a["robot"].set_xy(robot_shape(rx, ry, float(f["yaw"][i])))
            a["robot"].set_color(MODE_COLORS[mode])
            a["p_trail"].set_data(
                [g["person"][i, 0].item() for g in frames[lo : n + 1]],
                [g["person"][i, 1].item() for g in frames[lo : n + 1]],
            )
            a["r_trail"].set_data(
                [g["robot"][i, 0].item() for g in frames[lo : n + 1]],
                [g["robot"][i, 1].item() for g in frames[lo : n + 1]],
            )
            a["sight"].set_data([rx, px], [ry, py]) if not bool(f["seen"][i]) else a["sight"].set_data([], [])
            cx, cy = (px + rx) / 2, (py + ry) / 2  # keep both in view
            a["ax"].set_xlim(cx - VIEW, cx + VIEW)
            a["ax"].set_ylim(cy - VIEW, cy + VIEW)
            vx, vy, wz = f["cmd"][i].tolist()
            a["text"].set_text(
                f"t {f['t']:5.1f}s   mode {mode.upper()}\n"
                f"distance {float(f['dist'][i]):4.2f} m\n"
                f"command  fwd {vx:+.2f}  side {vy:+.2f}  turn {wz:+.2f}"
            )
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    ffmpeg = None
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil

        ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
        out = path + ".mp4"
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=1200))
    else:
        out = path + ".gif"
        anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default="/workspace/follow_runs/logs/rsl_rl/k1_follow")
    ap.add_argument("--run", default=None, help="Run folder. Default: the newest one.")
    ap.add_argument("--checkpoint", default=None, help="Checkpoint file. Default: the newest in the run.")
    ap.add_argument("--level", type=int, default=0, help="Curriculum level to replay.")
    ap.add_argument("--num_envs", type=int, default=512, help="Robots used for the numbers.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_video", action="store_true")
    args = ap.parse_args()

    run = args.run or newest_run(args.runs_root)
    checkpoint = args.checkpoint or newest_checkpoint(run)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    cfg = FollowSimCfg(start_level=args.level)
    env = LocalFollowEnv(args.num_envs, cfg=cfg, device=device)
    policy = load_policy(run, checkpoint, env, device)
    env.follow_sim.reset(None)
    env.episode_length_buf[:] = 0
    frames, stats = rollout(env, policy, env.max_episode_length)

    name = os.path.basename(checkpoint).replace(".pt", "")
    print()
    print("================ POLICY REPLAY ================")
    print(f"Run:        {os.path.basename(run)}   ({name}, level {args.level}, {args.num_envs} robots, 1 episode each)")
    print(f"Time in band (1.0 to 1.5 m, follow mode):  {100 * stats['band']:.0f}%")
    print(f"Closest approach, typical robot:           {stats['closest_typical']:.2f} m")
    print(f"Closest approach, worst robot:             {stats['closest']:.2f} m")
    print(f"Top speed reached:                         {stats['top_speed']:.2f} m/s")
    print(f"Average command change per step:           {stats['command_change']:.3f}")
    print(f"Time with the person out of view:          {100 * stats['lost']:.1f}%")
    if not args.no_video:
        out = draw_video(
            frames,
            cfg,
            os.path.join(run, f"replay_{name}_level{args.level}"),
            fps=10,
            title=f"{os.path.basename(run)}  {name}  level {args.level}",
        )
        print(f"Video:      {out}")
    print("===============================================")


if __name__ == "__main__":
    main()
