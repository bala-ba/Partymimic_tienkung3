"""Audit Stage 8 checkpoint imports, the policy's actual scan, and the result of a training smoke test."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from partymimic import networks, terrain
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat


def make_policy(options, mdp, robot, device, residual):
    kw = policy_kwargs({**options, "terrain_controlnet": residual}, robot)
    widths = lambda name: [int(x) for x in options[name].split(",")]
    return Policy(mdp.obs_dim, mdp.motion.goal_dim(options["goal_frames"]), robot.num_joints,
                  hist=options["hist"], enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                  **kw).to(device).eval()


def ray_scan(model, pose):
    """Independent MuJoCo rays in the same order as the 11 by 5 policy input."""
    data = mujoco.MjData(model)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    pos = data.xpos[model.body("robot/pelvis").id]
    rot = data.xmat[model.body("robot/pelvis").id].reshape(3, 3)
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    values = []
    for x in np.linspace(-.45, 1.05, 11):
        for y in np.linspace(-.30, .30, 5):
            origin = np.array([pos[0] + c*x - s*y, pos[1] + s*x + c*y, 2.])
            hit = np.zeros(1, dtype=np.int32)
            dist = mujoco.mj_ray(model, data, origin, np.array([0., 0., -1.]), group, True, -1, hit)
            assert dist >= 0 and model.geom(hit[0]).name.startswith("stage8_")
            values.append(origin[2] - dist - pos[2])
    return np.array(values)


def plot_scan(scans, path):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.3), layout="constrained")
    for ax, scan, title in zip(axes, scans, ("Reset on centre platform", "Stair edge, heading 37 degrees")):
        im = ax.imshow(scan.reshape(11, 5).T, origin="lower", extent=(-.525, 1.125, -.375, .375),
                       vmin=scans.min(), vmax=scans.max(), cmap="viridis", interpolation="nearest")
        ax.set(ylabel="Left (m)", title=title)
        ax.set_xticks(np.linspace(-.45, 1.05, 11))
        ax.set_yticks(np.linspace(-.30, .30, 5))
    axes[-1].set_xlabel("Forward from pelvis (m)")
    fig.colorbar(im, ax=axes, label="Surface minus pelvis height (m)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def rollout(env, pi, options):
    m = env.motion
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(env.N, device=env.device), m.clip_start)
    total = torch.zeros(env.N, device=env.device)
    steps = torch.zeros_like(total)
    height_fall = torch.zeros_like(env.done_eval)
    tilt_fall = torch.zeros_like(env.done_eval)
    lost_track = torch.zeros_like(env.done_eval)
    last_clearance = torch.zeros_like(total)
    hist = None
    while not bool(env.done_eval.all()):
        o = env.observe()
        hist = o[:, None].expand(-1, options["hist"], -1) if hist is None else torch.cat((hist[:, 1:], o[:, None]), 1)
        scan = terrain.scan(env.state(), None) if pi.terrain_mlp is not None else None
        action = pi(hist, m.goal(env.f, options["goal_frames"]), terrain_scan=scan)
        alive = ~env.done_eval.clone()
        out = env.step(action)
        total += torch.where(alive, out["r"], 0.)
        steps += alive.float()
        height, tilt = env.mdp.termination_margins(env.state(), env.f, out["terms"]["support_z"])
        height_fall |= alive & out["term"] & (height > 0)
        tilt_fall |= alive & out["term"] & (tilt > 0)
        lost_track |= alive & out["lost_track"]
        last_clearance = torch.where(alive, out["terms"]["root_clearance"], last_clearance)
        env.f = torch.minimum(env.f, m.clip_end - 1)
    return dict(normalized_return=float((total / ((m.clip_len - 1) * .1)).mean()),
                completed=int((~env.failed_eval).sum()), steps=steps.int().tolist(),
                height_fall=height_fall.tolist(), tilt_fall=tilt_fall.tolist(), lost_track=lost_track.tolist(),
                final_pelvis_clearance_m=last_clearance.tolist())


def audit(run, extra_base, device, initial_only=False):
    options = json.loads((run / "args.json").read_text())
    terrain.configure(options)
    assert terrain.controlnet
    robot = get_robot(options["robot"])
    kin = Kinematics(robot, device)
    motions = MotionLib.from_dir(options["motion_dir"], robot, kin, device)
    layout = XiLayout(robot, device)
    mdp = MDP(kin, motions, torch.tensor(robot.default_joint_pos_list(), device=device), layout.dim, robot.sensing)
    training = TrackingSim(make_sim(robot), len(motions.names), robot, motions, mdp, device, randomize=False)
    pose = training.sim.data.qpos.clone()
    mask = torch.arange(training.N, device=device) % 2 == 0
    training.track_steps.fill_(24)
    training.reset_masked(mask, frames=motions.clip_end - 1)
    assert (training.track_steps[mask] == 0).all() and (training.track_steps[~mask] == 24).all()
    assert torch.equal(training.f[mask], motions.clip_start[mask])
    assert torch.count_nonzero(training.state()[0][:, :2]) == 0
    assert torch.equal(pose[~mask], training.sim.data.qpos[~mask])
    training.reset((~mask).nonzero().flatten(), motions.clip_start[~mask])
    assert (training.track_steps == 0).all()
    del training
    env = TrackingSim(make_sim(robot), len(motions.names), robot, motions, mdp, device, eval_mode=True, randomize=False)
    ids = torch.arange(env.N, device=device)
    env.reset(ids, motions.clip_start)
    state = env.state()
    assert torch.equal(state[0][:, :2], torch.zeros_like(state[0][:, :2]))
    scan = terrain.scan(state, None)
    measured = np.stack([ray_scan(env.sim.mj_model, pose) for pose in env.sim.data.qpos.cpu().numpy()])
    np.testing.assert_allclose(scan.cpu().numpy(), measured, rtol=0, atol=2e-6)
    # Off-centre, non-cardinal pose breaks the square pit's rotational symmetry.
    pose = env.sim.data.qpos[0].cpu().numpy().copy()
    half_yaw = np.deg2rad(37.) / 2
    pose[:2], pose[3:7] = (.73, .31), (np.cos(half_yaw), 0., 0., np.sin(half_yaw))
    root = torch.tensor(pose[:7], dtype=torch.float32, device=device)
    edge = terrain.scan((root[:3], quat_to_mat(root[3:])), None).cpu().numpy()
    edge_measured = ray_scan(env.sim.mj_model, pose)
    np.testing.assert_allclose(edge, edge_measured, rtol=0, atol=2e-6)
    plot_scan(np.stack((scan[0].cpu().numpy(), edge)), run / "height_scan.png")
    error = max(np.abs(edge-edge_measured).max(), np.abs(scan.cpu().numpy()-measured).max())
    report = dict(clips=motions.names, spawn_xyz_m=state[0].tolist(), masked_reset_passed=True, ray_count=measured.size + edge.size,
                  scan_first_m=scan[0].view(11, 5).tolist(), ray_max_error_m=float(error),
                  imports={})
    obs = env.observe()
    torch.manual_seed(0)
    base_path = options.get("controlnet_base") or options.get("init_policy")
    if not base_path:
        raise ValueError("Missing base policy in run metadata. Audit a run initialized with --init_policy.")
    for path in [base_path, *extra_base]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        source = ck["args"]
        networks.AMP_DTYPE = torch.bfloat16 if source.get("amp") == "bf16" and device.startswith("cuda") else None
        base = make_policy(source, mdp, robot, device, False)
        base.load_state_dict(ck["pi"])
        policy = make_policy(source, mdp, robot, device, True)
        policy.load_base_policy(ck["pi"])
        assert all(p.requires_grad == n.startswith("terrain_mlp.") for n, p in policy.named_parameters())
        assert not policy.terrain_mlp[-1].weight.any() and not policy.terrain_mlp[-1].bias.any()
        assert policy.terrain_mlp[0].weight.norm() > 0
        hist = obs[:, None].expand(-1, source["hist"], -1)
        goal = motions.goal(env.f, source["goal_frames"])
        captured = {}
        def capture(name):
            def hook(module, inputs):
                captured[name] = inputs[0].detach().float()
            return hook
        hooks = [policy.dec[-1].register_forward_pre_hook(capture("hidden")),
                 policy.terrain_mlp.register_forward_pre_hook(capture("residual_input"))]
        with torch.no_grad():
            original = base(hist, goal)
            for inp in (scan + .35, scan):
                torch.testing.assert_close(policy(hist, goal, terrain_scan=inp), original, rtol=0, atol=0)
            torch.testing.assert_close(captured["residual_input"], torch.cat((captured["hidden"], scan), -1), rtol=0, atol=0)
        for hook in hooks:
            hook.remove()
        report["imports"][str(path)] = dict(iteration=ck["iteration"], action_max_error=0.,
                trainable=sum(p.numel() for p in policy.parameters() if p.requires_grad))
        if str(path) == base_path:
            initial = base
            frozen_state = ck["pi"]
    if initial_only:
        print(json.dumps(report, indent=2))
        return
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    policy = make_policy(options, mdp, robot, device, True)
    networks.AMP_DTYPE = torch.bfloat16 if options["amp"] == "bf16" and device.startswith("cuda") else None
    for name in ("pi_live", "pi"):
        policy.load_state_dict(ck[name])
        for key, tensor in frozen_state.items():
            assert torch.equal(tensor.reshape(-1).view(torch.uint8),
                               ck[name][key].reshape(-1).view(torch.uint8)), (name, key)
    opt = ck["opt_pi"]["state"]
    assert len(opt) == 4
    moments = [float(v["exp_avg"].norm()) for v in opt.values()]
    assert all(np.isfinite(moments)) and min(moments) > 0
    with (run / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[-1]["iteration"]) == ck["iteration"]
    training_metrics = ["pi_loss", "pi_gradnorm", "v_loss", "wm_loss"]
    assert all(np.isfinite(float(row[key])) for row in rows for key in training_metrics)
    assert int(rows[-1]["nonfinite"]) == 0
    with torch.no_grad():
        hist = obs[:, None].expand(-1, options["hist"], -1)
        goal = motions.goal(motions.clip_start, options["goal_frames"])
        live = make_policy(options, mdp, robot, device, True)
        live.load_state_dict(ck["pi_live"])
        action = live(hist, goal, terrain_scan=scan)
        flat = scan.amin(-1, keepdim=True).expand_as(scan)
        sensitivity = (action - live(hist, goal, terrain_scan=flat)).abs().max().item()
        residual = (action - initial(hist, goal)).abs().max().item()
        assert sensitivity > 0 and residual > 0 and torch.isfinite(action).all()
    report.update(iteration=ck["iteration"], transitions=ck["sim_steps"], nonfinite_updates=int(rows[-1]["nonfinite"]),
                  optimizer_steps=[int(v["step"]) for v in opt.values()], adam_first_moment_norms=moments,
                  live_and_ema_base_tensors_bitwise_equal=len(frozen_state),
                  live_max_abs_residual=residual, live_max_abs_change_flat_scan=sensitivity,
                  before=rollout(env, initial, options), after_ema=rollout(env, policy, options))
    (run / "controlnet_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "scan_first_m"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--extra-base", action="append", default=[])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--initial-only", action="store_true", help="check imports and scan before a trained checkpoint exists")
    args = parser.parse_args()
    audit(args.run, args.extra_base, args.device, args.initial_only)
