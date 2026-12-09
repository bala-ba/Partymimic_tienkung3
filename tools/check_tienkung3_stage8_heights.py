"""Check Stage 8 height rewards and fall detection on controlled poses and a passive MuJoCo fall."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from partymimic import stage8_terrain as stairs, terrain
from partymimic.buffer import ReplayBuffer
from partymimic.env import make_scene_cfg
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.objective import actor_objective
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat
from partymimic.tienkung3.tienkung3_constants import HOME


def close(actual, expected, atol=2e-6):
    torch.testing.assert_close(actual, torch.as_tensor(expected).expand_as(actual), atol=atol, rtol=0)


def fixture(kin, mode):
    terrain.configure({mode: True} if mode else {})
    pose = np.tile(HOME, (30, 1))
    # Pauses at the pit floor, rim, either side of the first edge, and above the floor.
    for i, x in enumerate((0., 3.15, .499, .501, 0.)):
        pose[6*i:6*i+6, 0] = x
    if mode == "stage8_stairs":
        pose[:6, 2] += stairs.BOTTOM
    pose[24:, 2] += .10
    m = MotionLib(["poses"], kin, "cpu", lambda _: (pose[:, :3], pose[:, 3:7], pose[:, 7:], 50))
    return MDP(kin, m, torch.tensor(kin.robot.default_joint_pos_list()), 0, cfg=RewardCfg(w_wrist=.5))


def state(m, f):
    return tuple(x[f].clone() for x in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd))


def surface_checks(kin):
    # Ankle at x=.40 is still over the pit floor. The projected toe is already over the first tread.
    foot = torch.tensor([[[.40, .12, -.842], [0., -.12, -.842]]])
    rot = torch.eye(3).expand(1, 2, 3, 3)
    gap, ground = stairs.sole_surface(foot, rot, kin.sole_samples)
    close(stairs.height(foot[0, 0, 0], foot[0, 0, 1]), -.9)
    close(ground, [[-.8, -.9]])
    assert -.101 < gap[0, 0] < -.096
    assert stairs.contact_proximity(gap)[0, 0] < 1e-6
    toe_penetration = -gap[0, 0].item()
    foot[0, 0, 0], foot[0, 0, 2] = .60, -.742
    gap, ground = stairs.sole_surface(foot, rot, kin.sole_samples)
    close(gap, 0.)
    root = torch.zeros(1, 3)
    close(stairs.support_height(root, gap, ground), -.85)
    close(stairs.support_height(root, torch.tensor([[.13, 0.]]), ground), -.9)
    close(stairs.support_height(root, torch.tensor([[0., .13]]), ground), -.8)
    close(stairs.support_height(root, gap + .13, ground), -.9)
    return toe_penetration


def tracking_checks(mdp, flat_source):
    m = mdp.motion
    f = torch.tensor([2, 8])
    S = state(m, f)
    if flat_source:
        S[0][1, 2] -= stairs.BOTTOM  # Same standing posture at the rim, following a flat clip.
    a = torch.zeros_like(S[4])
    r, t = mdp.reward(S, f, a, a, terms=True, w_contact=.25)
    close(t["support_z"], [-.9, 0.])
    close(t["root_clearance"][0], t["root_clearance"][1])
    close(r[0], r[1])
    assert not mdp.termination(S, f).any()
    close(mdp.soft_termination(S, f), mdp.soft_termination(S, f, support_z=t["support_z"]))
    if not flat_source:
        return
    # With fixed simulated feet, crossing the reference pelvis over an edge cannot alter z targets.
    f = torch.tensor([14, 20])
    S = state(m, torch.tensor([2, 2]))
    bp, bR, _, _ = mdp.kin.forward(*S)
    mbp, _, mbv, _ = m.bodies(f)
    body, root, _, _ = mdp._position_errors(*S[:2], bp, bR, f, mbp, mbv)
    close(root[0, 2], root[1, 2])
    close(body[0, :, 2], body[1, :, 2])
    # A vertical weight shift is evaluated once at the pelvis. The wrist posture remains correct.
    f = torch.tensor([2, 2])
    S = state(m, f)
    S[0][:, 2] += torch.tensor([.04, .08])
    bp, bR, _, _ = mdp.kin.forward(*S)
    mbp, _, mbv, _ = m.bodies(f)
    body, root, _, _ = mdp._position_errors(*S[:2], bp, bR, f, mbp, mbv)
    close(root[:, 2], [0., -.03])
    close(body[:, mdp.wrists, 2], 0.)
    # Free the common ascent velocity of the upper body. Only the two stance feet pay for it.
    n = len(mdp.kin.tracked_idx)
    f = torch.tensor([2])
    S = state(m, f)
    a = torch.zeros_like(S[4])
    r0 = mdp.reward(S, f, a, a)
    S[2][:, 2] += .4
    r1 = mdp.reward(S, f, a, a)
    expected = .02 * (1 - np.exp(-.4**2 * 2 / n))
    np.testing.assert_allclose(float(r0 - r1), expected, atol=1e-7)

    # Isolate swing clearance: approach an ascending edge with the ankle 20 cm from the riser.
    f = torch.tensor([26])
    S = state(m, f)
    bp, bR, _, _ = mdp.kin.forward(*S)
    mbp, _, mbv, _ = m.bodies(f)
    mbv = mbv.clone()
    i = mdp.feet[0]
    bp[:, i, 0] = .30
    bR[:, i] = torch.eye(3)
    bp[:, i, 2] = stairs.BOTTOM - mdp.kin.sole_samples[0, :, 2].min() + m.stair_sole_clearance[f, 0]
    mbv[:, i, 0] = 2.5
    def foot_error():
        return mdp._position_errors(*S[:2], bp, bR, f, mbp, mbv)[0][0, i, 2]
    close(foot_error(), .10)
    bp[:, i, 2] += .10
    close(foot_error(), 0.)
    bp[:, i, 2] += .13
    close(foot_error(), -.03)
    # Heading downhill, the next tread is lower. There is no extra upward clearance target.
    bp[:, i, 0] = .60
    bp[:, i, 2] = -.80 - mdp.kin.sole_samples[0, :, 2].min() + m.stair_sole_clearance[f, 0]
    mbv[:, i, 0] = -2.5
    close(foot_error(), 0.)


def horizontal_tracking_check(mdp):
    # Two identical standing poses on the same surface, turned 90 degrees from the reference.
    m, c = mdp.motion, mdp.cfg
    f = torch.tensor([2, 2])
    S = state(m, f)
    S[1][:] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ S[1]
    S[0][1, :2] += torch.tensor([.12, -.10])
    a = torch.zeros_like(S[4])
    r, terms = mdp.reward(S, f, a, a, terms=True)
    root_sq = (m.root_p[f, :2] - S[0][:, :2]).square().sum(-1)
    expected = .5 * torch.exp(-root_sq / c.root_pos_std**2)
    if m.stair_root_clearance is not None:
        bp, _, _, _ = mdp.kin.forward(*S)
        xy_sq = (m.body_p[f][..., :2] - bp[..., :2]).square().sum(-1).mean(-1)
        close(terms["e_body_pos"], xy_sq)
        expected += torch.exp(-xy_sq / c.body_pos_std**2)
    # The separate wrist-posture kernel cancels, including with a nonzero wrist weight.
    close(r[0] - r[1], (expected[0] - expected[1]) * CONTROL_DT)


def lost_track_checks(mdp):
    # First 24 misses. One world recovers exactly on the boundary; another stays outside diagonally.
    f = torch.full((50, 3), 2, dtype=torch.long)
    pos = mdp.motion.root_p[f].clone()
    pos[..., :2] += torch.tensor([.8, .8])
    pos[24, 1, :2] = torch.tensor([1., 0.])
    pos[:, 2, :2] = torch.tensor([.6, .7])
    history = mdp.track_history(torch.zeros(3, dtype=torch.uint8), pos, f)
    assert history[24].tolist() == [24, 24, 0]
    assert history[25].tolist() == [25, 0, 0] and history[49, 1] == 24 and history[50, 1] == 25

    # Starts drawn from a wrapped replay preserve the count before the sampled transition.
    buf = ReplayBuffer(10, 3, "cpu", mdp.num_j, 0, track_steps=True)
    buf.use_device_ptr(device_size=True)
    tr = {key: x[0].clone() for key, x in buf.data.items()}
    for t in range(26):
        tr.update(track_steps=history[t], ep_step=torch.full((3,), t))
        buf.add_device(tr)
        buf.advance_host()
    start, _ = buf.starts_at(torch.full((3,), 4), torch.arange(3), hist=2)
    predicted = mdp.track_history(start["track_steps"], pos[20:28], f[20:28])
    assert torch.equal(predicted, history[20:29])
    window = list(state(mdp.motion, f[20:28]))
    window[0] = pos[20:28]
    done = mdp.soft_termination(window, f[20:28], previous_track_steps=predicted[:-1])
    rewards = torch.ones_like(done, requires_grad=True)
    bootstrap = torch.ones(3, requires_grad=True)
    objective, _, _ = actor_objective(rewards, done, bootstrap, .99, loop_cumprod=True)
    dr, dv = torch.autograd.grad(objective.sum(), (rewards, bootstrap))
    assert dr[4, 0] > 0 and not dr[5:, 0].any() and dv[0] == 0
    assert (dv[1:] > 0).all()

    S = list(state(mdp.motion, f[24]))
    S[0] = pos[24].clone().requires_grad_()
    hard = mdp.termination(S, f[24], lost_track=history[25] >= mdp.cfg.stair_track_steps)
    soft = mdp.soft_termination(S, f[24], previous_track_steps=history[24])
    assert hard.tolist() == [True, False, False] and torch.equal(soft > .5, hard)
    assert soft[0] == 1  # no future reward or bootstrap after the 25th miss
    assert torch.autograd.grad(soft.sum(), S[0])[0][1, 0] > 0
    assert mdp.soft_termination(S, f[24], previous_track_steps=history[23])[0] < .5


def fall_checks(mdp):
    m = mdp.motion
    clearances = torch.tensor([.30, .545, .555, .70, 1.40])
    f = torch.full_like(clearances, 2, dtype=torch.long)
    S = state(m, f)
    S[0][:, 2] = stairs.BOTTOM + clearances
    S = tuple(x.requires_grad_() for x in S)
    a = torch.zeros_like(S[4])
    r, t = mdp.reward(S, f, a, a, terms=True, w_contact=.25)
    hard = mdp.termination(S, f)
    assert hard.tolist() == [True, True, False, False, False]
    assert torch.equal(hard, mdp.termination(S, f, support_z=t["support_z"]))
    soft = mdp.soft_termination(S, f)
    close(soft, mdp.soft_termination(S, f, support_z=t["support_z"]))
    assert torch.equal(soft > .5, hard)
    for grad in torch.autograd.grad((r - soft).sum(), S):
        assert torch.isfinite(grad).all()
    # A low reference posture lowers the threshold. A side fall still triggers the tilt branch.
    f = torch.tensor([2])
    S = state(m, f)
    S[0][:, 2] = stairs.BOTTOM + .43
    nominal = m.stair_root_clearance[f].clone()
    m.stair_root_clearance[f] = .65
    assert not mdp.termination(S, f).item()
    m.stair_root_clearance[f] = nominal
    S[0][:, 2] = stairs.BOTTOM + 1.
    S[1][:] = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    assert mdp.termination(S, f).item() and mdp.soft_termination(S, f).item() > .5

    model = Scene(make_scene_cfg(mdp.kin.robot, 1), device="cpu").compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    data = mujoco.MjData(model)
    data.qpos[:] = HOME
    data.qpos[2] += stairs.BOTTOM
    data.qvel[1] = 1.5
    poses = []
    for _ in range(round(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        poses.append(data.qpos.copy())
    pose = torch.from_numpy(np.stack(poses)).float()
    f = torch.full((len(poses),), 2, dtype=torch.long)
    _, _, v, w, _, qd = state(m, f)
    S = pose[:, :3], quat_to_mat(pose[:, 3:7]), v, w, pose[:, 7:], qd
    height_margin, _ = mdp.termination_margins(S, f)
    fallen = (height_margin > 0).nonzero()
    assert len(fallen) and not mdp.termination(S, f)[0]
    first = int(fallen[0].item())
    assert mdp.termination(S, f)[first] and mdp.soft_termination(S, f)[first] > .5
    return dict(height_crossing_s=(first + 1) * model.opt.timestep,
                minimum_pelvis_clearance_m=float(mdp.cfg.stair_fall_clearance - height_margin.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    kin = Kinematics(get_robot("tienkung3"), "cpu")
    toe = surface_checks(kin)
    native = fixture(kin, "stage8_stairs")
    tracking_checks(native, flat_source=False)
    horizontal_tracking_check(native)
    mdp = fixture(kin, "terrain_controlnet")
    tracking_checks(mdp, flat_source=True)
    horizontal_tracking_check(mdp)
    lost_track_checks(mdp)
    fall = fall_checks(mdp)
    flat = fixture(kin, None)
    horizontal_tracking_check(flat)
    f = torch.tensor([2, 2])
    S = state(flat.motion, f)
    S[0][:, 2] += torch.tensor([.24, .26])
    assert flat.termination(S, f).tolist() == [False, True]
    report = dict(sole_samples_per_foot=kin.sole_samples.shape[1], toe_overlap_m=toe,
                  double_support_m=-.85, fall=fall, native_stairs=True, flat_source=True, flat_termination=True)
    result = json.dumps(report, indent=2)
    print(result)
    if args.out:
        args.out.write_text(result + "\n")


if __name__ == "__main__":
    main()
