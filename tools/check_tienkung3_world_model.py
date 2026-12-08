"""Validate the Stage 5 MDP and compare learned dynamics on identical held-out physical trajectories."""

import argparse
import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from partymimic import networks
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg
from partymimic.mirror import Mirror
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.networks import WorldModel
from partymimic.robot import training_robot
from partymimic.rotations import yaw_mat


def check_feet(robot):
    spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    spec.worldbody.add_geom(name="audit_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("home").qpos
    floor = model.geom("audit_floor").id
    result = []
    for dz in (-.002, .04):
        data.qpos[2] = model.key("home").qpos[2] + dz
        mujoco.mj_forward(model, data)
        counts = []
        heights = []
        for ankle in robot.feet:
            bid = model.body(ankle).id
            heights.append(float(data.xpos[bid, 2]))
            counts.append(sum(floor in pair and bid in model.geom_bodyid[pair]
                              for pair in data.contact.geom[:data.ncon]))
        assert [c > 0 for c in counts] == [h < robot.contact_height for h in heights] == [dz < 0] * 2
        result.append({"ankle_z_m": heights, "contact_counts": list(map(int, counts))})
    return result


def check_mdp(env, frames):
    motion, mdp = env.motion, env.mdp
    S = env.state()
    ref = motion.ref_state(frames)
    reset_error = [float((x - y).abs().max()) for x, y in zip(S, ref)]
    assert max(reset_error) < 1e-5, reset_error
    _, R, _, w, q, qd = S
    local_w = (R.mT @ w.unsqueeze(-1)).squeeze(-1)
    obs = torch.cat([q - env.default_q, qd, local_w, -R[:, 2], env.a_prev,
                     (R.mT @ ref[1])[:, :, :2].reshape(env.N, 6)], -1)
    torch.testing.assert_close(env.observe(), obs, atol=2e-6, rtol=1e-5)
    raised = S[0].clone()
    raised[:, 2] += mdp.cfg.term_height + .01
    tilt = R.clone()
    tilt[:, 2, :] *= -1
    tilt[:, 1, :] *= -1
    assert not mdp.termination(S, frames).any()
    assert mdp.termination((raised, *S[1:]), frames).all()
    upright = ref[1][:, 2, 2].abs() > .5
    assert upright.any() and mdp.termination((S[0], tilt, *S[2:]), frames)[upright].all()
    robot = env.spec
    mirror = Mirror(robot, env.layout.slices, env.device)
    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    axes = np.array([d.xaxis[m.joint(n).id] for n in robot.joint_names])
    mirrored = axes[mirror.perm.cpu()] * mirror.sign.cpu().numpy()[:, None]
    angle = np.rad2deg(np.arccos(np.clip((mirrored * axes * [-1, 1, -1]).sum(1), -1, 1)))
    # The compiled joint frames of the two legs are slightly asymmetric.
    assert angle.max() < .25, angle
    torch.testing.assert_close(mirror.joints(mirror.joints(q)), q)
    motion.set_interface("sparse5", robot.tracked_bodies)
    assert motion.kp == [0, robot.tracked_bodies.index(robot.upper_body), *mdp.wrists, *mdp.feet]
    motion.set_interface("joint", robot.tracked_bodies)
    return {"rsi_max_abs_by_component": reset_error, "obs_dim": obs.shape[-1], "feet": check_feet(robot),
            "mirror_axis_max_deg": float(angle.max()), "mirror_axis_max_joint": robot.joint_names[angle.argmax()]}


def check_reward(env, tr):
    from partymimic.mdp import unflatten_state

    mdp, m = env.mdp, env.motion
    c, f = mdp.cfg, env.f
    S = unflatten_state(tr["s1"])
    p, R = S[:2]
    bp, br, bv, bw = mdp.kin.forward(*S)
    rp, rr, rv, rw = m.bodies(f)
    anchor = torch.cat([p[:, :2], m.root_p[f, 2:]], -1)
    rot = yaw_mat(R @ m.root_R[f].mT)
    pos_err = anchor[:, None] + (rot[:, None] @ (rp - m.root_p[f, None]).unsqueeze(-1)).squeeze(-1) - bp

    def geodesic(a, b):
        return ((torch.einsum("...ij,...ij->...", a, b) - 1) / 2).clamp(-1+1e-6, 1-1e-6).acos().square()

    def kernel(e, std):
        return (-e / std**2).exp()

    pos = pos_err.square().sum(-1)
    track = (kernel(pos.mean(-1), c.body_pos_std)
             + kernel(geodesic(rot[:, None] @ rr, br).mean(-1), c.body_ori_std)
             + kernel((rv-bv).square().sum(-1).mean(-1), c.body_linvel_std)
             + kernel((rw-bw).square().sum(-1).mean(-1), c.body_angvel_std)
             + .5 * kernel((m.root_p[f]-p).square().sum(-1), c.root_pos_std)
             + .5 * kernel(geodesic(m.root_R[f], R), c.root_ori_std)
             + c.w_wrist * kernel(pos[:, mdp.wrists].mean(-1), c.wrist_std))
    rate = (tr["a"]-tr["a_prev"]).square().sum(-1)
    lim = ((S[4]-mdp.soft_hi).clamp_min(0) + (mdp.soft_lo-S[4]).clamp_min(0)).sum(-1)
    ref = m.ref_contact[f]
    sim = ((mdp.contact_height - bp[:, mdp.feet, 2]) / .005).sigmoid()
    contact = (1 - (sim-ref).square() + ref * kernel(bv[:, mdp.feet, :2].square().sum(-1), .3)).mean(-1)
    totals = (track + c.w_action_rate * rate + c.w_joint_limit * lim) * CONTROL_DT
    torch.testing.assert_close(totals, tr["r"], atol=4e-5, rtol=1e-4)
    expected = totals + .25 * contact * CONTROL_DT
    actual = mdp.reward(S, f, tr["a"], tr["a_prev"], w_contact=.25)
    torch.testing.assert_close(actual, expected, atol=4e-5, rtol=1e-4)
    return float((actual - expected).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--motion-dir", required=True)
    parser.add_argument("--randomized", action="store_true", help="use the final checkpoint DR and lag for all physical windows")
    parser.add_argument("--mdp-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(519)
    device = "cuda:0"
    ck0 = torch.load(args.checkpoints[-1], map_location="cpu")["args"]
    robot = training_robot("tienkung3", ck0)
    kin = Kinematics(robot, device)
    m = MotionLib.from_dir(args.motion_dir, robot, kin, device)
    layout = XiLayout(robot, device)
    r = RewardCfg()
    scale = ck0["std_scale"]
    cfg = dataclasses.replace(r, body_pos_std=r.body_pos_std*scale, body_ori_std=r.body_ori_std*scale,
                              root_pos_std=r.root_pos_std*scale, root_ori_std=r.root_ori_std*scale,
                              w_wrist=ck0["wrist_kernel"], wrist_std=r.body_pos_std*scale*ck0["wrist_std_mult"])
    mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list(), device=device), layout.dim, robot.sensing, cfg)
    m.set_ref_contact(mdp.feet)
    N = 16 * len(m.names)
    env = TrackingSim(make_sim(robot), N, robot, m, mdp, device, eval_mode=True, randomize=args.randomized)
    if args.randomized:
        env.set_act_lag(*map(int, ck0["act_lag"].split(",")))
    ids = torch.arange(N, device=device)
    clips = ids % len(m.names)
    start = m.clip_start[clips] + (ids // len(m.names)) * (m.clip_len[clips] - 9) // 15
    env.reset(ids, start)
    result = {"lag": [env.lag_lo, env.lag_hi]} if args.randomized else check_mdp(env, start)
    states, actions, previous = [env.state()], [], []
    for _ in range(8):
        a = (m.q[env.f+1] - env.default_q) / env.alpha + .1 * torch.randn_like(env.a_prev)
        previous.append(env.a_prev.clone())
        actions.append(a)
        tr = env.step(a)
        torch.testing.assert_close(tr["a_prev"], previous[-1])
        states.append(env.state())
    live = ~env.failed_eval
    assert live.any()
    result.update(valid_windows=int(live.sum()), total_windows=N, reward_max_abs=check_reward(env, tr))
    def position_errors(root, joints, target):
        return {"root_mm": float((root - target[0])[live].detach().norm(dim=-1).mean() * 1000),
                "joint_mae_deg": float((joints - target[4])[live].detach().abs().mean().rad2deg())}

    p0, _, v0, _, q0, qd0 = states[0]
    result["constant_velocity"] = {
        k: position_errors(p0 + k * CONTROL_DT * v0, q0 + k * CONTROL_DT * qd0, states[k])
        for k in (1, 4, 8)
    }
    result["checkpoints"] = {}
    for path in ([] if args.mdp_only else args.checkpoints):
        ck = torch.load(path, map_location=device)
        opt = ck["args"]
        assert opt["wrist_payload"] == ck0["wrist_payload"]
        model_robot = training_robot("tienkung3", opt)
        model_layout = XiLayout(model_robot, device)
        context = torch.cat([layout.get(env.xi, name) for name in model_layout.slices], -1)
        if model_robot.com_body != robot.com_body:
            # A checkpoint trained on the waist must see the waist's actual displacement.
            bid = env.sim.mj_model.body("robot/" + model_robot.com_body).id
            context[:, model_layout.slices["com"]] = env.sim.model.body_ipos[:, bid] - env.sim.get_default_field("body_ipos")[bid]
        xi_n = model_layout.normalize(context)
        wm = WorldModel(robot.num_joints, model_layout.dim, robot.has_action_delay or int(opt["act_lag"].split(",")[1]) > 0,
                        hidden=tuple(map(int, opt["wm_hidden"].split(","))), structured=opt["wm_structured"],
                        dt=CONTROL_DT).to(device)
        wm.load_state_dict(ck["wm"])
        wm.eval().requires_grad_(False)
        networks.AMP_DTYPE = torch.bfloat16 if opt["amp"] == "bf16" else None
        first = actions[0].detach().requires_grad_()
        pred = states[0]
        errors = {}
        for k, a in enumerate(actions):
            pred = wm.step(pred, first if k == 0 else a, previous[k], xi_n)
            if k+1 in (1, 4, 8):
                errors[k+1] = position_errors(pred[0], pred[4], states[k+1])
        rew8 = mdp.reward(pred, start+8, actions[-1], previous[-1], w_contact=.25)[live].mean()
        grad = torch.autograd.grad(rew8, first)[0].norm().item()
        assert 0 < grad < float("inf"), grad
        entry = {"steps": errors, "d_reward8_d_action0_l2": grad}
        if args.randomized:
            assert wm.use_prev_action
            prev = previous[1].detach().requires_grad_()
            inputs = wm.inputs(states[1], actions[1], prev, xi_n)
            j = robot.num_joints
            torch.testing.assert_close(inputs[:, -(model_layout.dim+j):-model_layout.dim], prev)
            pos = wm.step(states[1], actions[1], prev, xi_n)[4]
            sensitivity = torch.autograd.grad(pos.square().mean(), prev)[0].norm().item()
            assert 0 < sensitivity < float("inf")
            entry["d_next_joint_loss_d_prev_action_l2"] = sensitivity
        result["checkpoints"][str(path)] = entry
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
