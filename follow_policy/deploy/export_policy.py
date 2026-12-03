"""export_policy.py  -  turns a training checkpoint into the small file the robot code loads.

The robot side (follow_runner.py) only needs numpy. This script needs torch, so run it on the pod
or on any computer that has torch:

    python follow_policy/deploy/export_policy.py <run folder>/model_999.pt
    python follow_policy/deploy/export_policy.py model_999.pt --out follow_policy/deploy/policy_k1_follow.npz

The speed caps are read from follow_task/sim_core.py, so the robot uses the same caps as training.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def main():
    import torch

    from follow_task.sim_core import FollowSimCfg

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="model_*.pt from a training run")
    ap.add_argument("--out", default=os.path.join(HERE, "policy_k1_follow.npz"))
    ap.add_argument("--name", default=None, help="a label stored in the file (default: the checkpoint's path)")
    args = ap.parse_args()

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    weights = sorted((k for k in sd if k.startswith("actor.") and k.endswith(".weight")),
                     key=lambda k: int(k.split(".")[1]))
    arrays = {}
    for i, k in enumerate(weights):
        arrays["w%d" % i] = sd[k].numpy().astype(np.float32)
        arrays["b%d" % i] = sd[k.replace(".weight", ".bias")].numpy().astype(np.float32)
    arrays["obs_mean"] = sd["actor_obs_normalizer._mean"].numpy().astype(np.float32).reshape(-1)
    arrays["obs_std"] = sd["actor_obs_normalizer._std"].numpy().astype(np.float32).reshape(-1)

    cfg = FollowSimCfg()
    meta = {
        "name": args.name or os.path.abspath(args.checkpoint),
        "num_layers": len(weights),
        "activation": "elu",
        "normalizer_eps": 1e-2,           # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)
        "obs": ["distance_m", "bearing_rad", "mode_idle", "mode_follow", "mode_stop",
                "last_forward/cap", "last_sideways/cap", "last_turn/cap"],
        "caps": {"forward": cfg.max_forward, "backward": cfg.max_backward,
                 "lateral": cfg.max_lateral, "yaw": cfg.max_yaw_rate},
        "policy_hz": 10,
        "stop_rule": bool(getattr(cfg, "stop_rule", True)),
    }
    if arrays["obs_mean"].shape[0] != len(meta["obs"]):
        raise SystemExit("This checkpoint has %d inputs, but the robot code expects %d."
                         % (arrays["obs_mean"].shape[0], len(meta["obs"])))
    np.savez(args.out, meta=json.dumps(meta), **arrays)
    print("saved", args.out)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
