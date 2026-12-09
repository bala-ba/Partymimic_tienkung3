"""Tracking-accuracy and contact metrics for a set of checkpoints (same rollout protocol as the evaluator:
each clip once from its first frame, friction 1.0, no randomization or noise, deterministic policy).

Per checkpoint, averaged over all alive control steps of all clips:
  body_pos_cm   RMS error of the 14 tracked bodies (reference re-anchored to the robot root, as in the reward)
  shared_body_pos_cm  the same RMS position metric on each clip's common surviving prefix across checkpoints
  body_ori_deg  RMS orientation error of the tracked bodies
  root_pos_cm   global root position error (drift)
  joint_deg     mean absolute joint-angle error
  slip_cm_s     horizontal foot speed in contact (Stage 8 uses sole proximity to the local tread)
  ref_slip_cm_s the same on the reference motion (retargeting artifacts set a floor)
  contact_acc   fraction of foot-frames whose contact state matches the reference
  pen_mm        mean sole penetration on Stage 8, otherwise ankle-height deficit below flat-foot height
plus normalized return and failed clips.

    uv run python tools/eval_metrics.py logs/<run_a>/ckpt_003500.pt logs/<run_b>/ckpt_003500.pt --out results/metrics
"""

import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--robot", type=str, default="g1")
parser.add_argument("--motion_dir", help="evaluate only the clips under this directory")
parser.add_argument("--out", type=str, default="results/metrics")
args = parser.parse_args()

import torch

import partymimic.networks as networks
from partymimic import stage8_terrain
import partymimic.terrain as terrain
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MAX_STEP_REWARD, MDP
from partymimic.motion import MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot

torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
robot = get_robot(args.robot)
kin = Kinematics(robot, dev)
_args_json = os.path.join(os.path.dirname(args.ckpts[0]), "args.json")  # one interface for all checkpoints (load_policy)
run_args = json.load(open(_args_json)) if os.path.exists(_args_json) else {}
terrain.configure(run_args)
motion = MotionLib.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev)
if terrain.enabled:
    motion.set_terrain(args.motion_dir or robot.motion_dir)
motion.set_interface(run_args.get("interface", "joint"), robot.tracked_bodies, run_args.get("obs_err", "none"))
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
C = len(motion.names)
FEET = mdp.feet
if terrain.stage8_stairs:
    motion.set_ref_contact(FEET)


def load_policy(ck):
    a_ = ck["args"]
    assert a_.get("interface", "joint") == motion.interface, "all checkpoints need the same --interface"
    widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))  # noqa: E731
    pi = Policy(mdp.obs_dim, motion.goal_dim(a_["goal_frames"]), robot.num_joints, hist=a_["hist"],
                enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["pi"])
    return pi.eval()


@torch.no_grad()
def run(cks):
    M = len(cks)
    N = C * M
    env = TrackingSim(make_sim(robot), N, robot, motion, mdp, dev, eval_mode=True, randomize=False)
    pis = [load_policy(ck) for ck in cks]
    K, Hh = cks[0]["args"]["goal_frames"], cks[0]["args"]["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if cks[0]["args"].get("amp", "none") == "bf16" else None
    clip_of = torch.arange(N, device=dev) % C
    env.reset(torch.arange(N, device=dev), motion.clip_start[clip_of].clone())
    clip_end = motion.clip_end[clip_of]
    keys = ("n", "ret", "pos", "ori", "root", "joint", "slip", "slip_n", "ref_slip", "ref_slip_n", "c_ok", "c_n", "pen")
    acc = {k: torch.zeros(N, device=dev) for k in keys}
    if terrain.stage8_stairs:
        height_fall, tilt_fall = torch.zeros_like(env.done_eval), torch.zeros_like(env.done_eval)
        lost_track = torch.zeros_like(env.done_eval)
    shared_n = torch.zeros_like(acc["n"])
    shared_body = torch.zeros_like(shared_n)
    hist, a = None, torch.zeros(N, robot.num_joints, device=dev)
    while not bool(env.done_eval.all()):
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        g = motion.goal(env.f, K)
        scan = terrain.scan(env.state(), None) if terrain.controlnet else None
        for m, pi in enumerate(pis):
            sl = slice(m * C, (m + 1) * C)
            a[sl] = pi(hist[sl], g[sl], terrain_scan=scan[sl] if scan is not None else None)
        alive = (~env.done_eval).float()
        f1 = torch.minimum(env.f + 1, clip_end)
        out = env.step(a)
        S1 = env.state()
        t = out["terms"]
        bp, _, bv, _ = kin.forward(*S1)
        fv = bv[:, FEET, :2].norm(dim=-1)
        rv = motion.body_v[f1][:, FEET, :2].norm(dim=-1)
        if terrain.stage8_stairs:
            gap = t["sole_clearance"]
            c_sim = stage8_terrain.contact_proximity(gap) >= .5
            c_ref = motion.ref_contact[f1].bool()
            penetration = (-gap).clamp_min(0)
            height, tilt = mdp.termination_margins(S1, f1, t["support_z"])
            ended = alive.bool() & out["term"]
            height_fall |= ended & (height > 0)
            tilt_fall |= ended & (tilt > 0)
            lost_track |= ended & out["lost_track"]
        else:
            fz = motion.height_above_ground(bp[:, FEET], f1)
            rz = motion.reference_foot_height(motion.body_p[f1][:, FEET], f1)
            c_sim, c_ref = fz < robot.contact_height, rz < robot.contact_height
            penetration = (robot.flat_ankle_height - fz).clamp_min(0)
        # Comparisons across checkpoints use exactly the same clip frames.
        common = alive.reshape(M, C).amin(0).repeat(M).bool()
        shared_n += common
        shared_body += torch.where(common, t["e_body_pos"], 0.0)
        acc["n"] += alive
        acc["ret"] += alive * out["r"]
        acc["pos"] += alive * t["e_body_pos"]
        acc["ori"] += alive * t["e_body_ori"]
        acc["root"] += alive * t["e_root_pos"].sqrt()
        acc["joint"] += alive * (S1[4] - motion.q[f1]).abs().mean(-1)
        acc["slip"] += alive * (fv * c_sim).sum(-1)
        acc["slip_n"] += alive * c_sim.float().sum(-1)
        acc["ref_slip"] += alive * (rv * c_ref).sum(-1)
        acc["ref_slip_n"] += alive * c_ref.float().sum(-1)
        acc["c_ok"] += alive * (c_sim == c_ref).float().sum(-1)
        acc["c_n"] += alive * 2
        acc["pen"] += alive * penetration.mean(-1)

    clip_len = motion.clip_len[clip_of]
    res = []
    for m in range(M):
        s = {k: v[m * C : (m + 1) * C].sum().item() for k, v in acc.items()}
        n = s["n"]
        sl = slice(m * C, (m + 1) * C)
        res.append({
            "shared_body_pos_cm": 100 * (shared_body[sl].sum() / shared_n[sl].sum()).sqrt().item(),
            "shared_frames": int(shared_n[sl].sum()),
            "per_clip": {name: {"frames": int(acc["n"][sl][i]), "failed": bool(env.failed_eval[sl][i]),
                                "return": float(acc["ret"][sl][i] / ((clip_len[sl][i] - 1) * MAX_STEP_REWARD))}
                         for i, name in enumerate(motion.names)},
            "norm_return": (acc["ret"][m * C : (m + 1) * C] / ((clip_len[m * C : (m + 1) * C] - 1).float() * MAX_STEP_REWARD)).mean().item(),
            "n_failed": int(env.failed_eval[m * C : (m + 1) * C].sum().item()),
            "body_pos_cm": 100 * (s["pos"] / n) ** 0.5,
            "body_ori_deg": 57.2958 * (s["ori"] / n) ** 0.5,
            "root_pos_cm": 100 * s["root"] / n,
            "joint_deg": 57.2958 * s["joint"] / n,
            "slip_cm_s": 100 * s["slip"] / max(s["slip_n"], 1),
            "ref_slip_cm_s": 100 * s["ref_slip"] / max(s["ref_slip_n"], 1),
            "contact_acc": s["c_ok"] / s["c_n"],
            "pen_mm": 1000 * s["pen"] / n,
        })  # fmt: skip
        if terrain.stage8_stairs:
            causes = zip(height_fall[sl].tolist(), tilt_fall[sl].tolist(), lost_track[sl].tolist())
            for clip, (height, tilt, lost) in zip(motion.names, causes):
                res[-1]["per_clip"][clip].update(height_fall=height, tilt_fall=tilt, lost_track=lost)
    return res


cks = [torch.load(p, map_location=dev) for p in args.ckpts]
res = run(cks)
cols = ["norm_return", "n_failed", "shared_body_pos_cm", "body_pos_cm", "body_ori_deg", "root_pos_cm", "joint_deg", "slip_cm_s", "ref_slip_cm_s", "contact_acc", "pen_mm"]
lines = ["| checkpoint | train h | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
for p, ck, r in zip(args.ckpts, cks, res):
    name = f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}"
    lines.append(f"| {name} | {ck.get('wall_time', 0) / 3600:.2f} | " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
table = "\n".join(lines)
print(table)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
open(args.out + ".md", "w").write(table + "\n")
json.dump({p: r for p, r in zip(args.ckpts, res)}, open(args.out + ".json", "w"), indent=1)
