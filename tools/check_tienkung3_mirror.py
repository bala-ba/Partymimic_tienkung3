"""Check Stage 6 symmetry against MuJoCo FK and mirrored pairs of native rollouts."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene

from partymimic.dr import XiLayout
from partymimic.env import make_scene_cfg, make_sim
from partymimic.mirror import Mirror
from partymimic.robot import training_robot
from partymimic.rotations import so3_exp


def main(out):
    robot = training_robot("tienkung3", {"dr_profile": "extended", "wrist_payload": 2})
    layout = XiLayout(robot, "cpu")
    mirror = Mirror(robot, layout.slices, "cpu")
    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    make_sim(robot).mujoco.apply(model)
    reflection = np.diag([1., -1., 1.])
    perm, sign = mirror.perm.numpy(), mirror.sign.numpy()
    home = np.array(robot.default_joint_pos_list())
    scale = np.array(robot.action_scale_list())
    joints = [model.joint("robot/" + n).id for n in robot.joint_names]
    actuators = [np.flatnonzero(model.actuator_trnid[:, 0] == j).item() for j in joints]
    bodies = [model.body("robot/" + n).id for n in robot.tracked_bodies]
    partners = [robot.tracked_bodies.index(robot.mirror_partner(n)) for n in robot.tracked_bodies]
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    axes = data.xaxis[joints]
    dot = np.sum(axes[perm] * (-axes @ reflection), axis=-1)
    expected_sign = np.sign(dot)
    axis_error = np.rad2deg(np.arccos(np.clip(np.abs(dot), 0, 1))).max()
    assert axis_error < .25
    np.testing.assert_array_equal(sign, expected_sign)
    assert sum(perm != np.arange(29)) == 26
    np.testing.assert_array_equal(perm[perm], np.arange(29))

    rng = np.random.default_rng(609)
    torch.manual_seed(609)
    xi = torch.randn(7, 8, layout.dim)
    mirrored = mirror.xi(xi)
    torch.testing.assert_close(mirror.xi(mirrored), xi)
    for name, section in layout.slices.items():
        value = xi[..., section]
        if name == "payload":
            value = value.flip(-1)
        elif name == "joint_offset":
            value = value[..., perm] * torch.as_tensor(expected_sign, dtype=value.dtype)
        elif name in ("armature", "damping"):
            value = value[..., perm]
        elif name == "body_mass_scale":
            names = robot.mass_body_names
            # Reflected world positions independently cover both l/r joints and left/right TCP names.
            positions = data.xpos[[model.body("robot/" + n).id for n in names]]
            body_perm = mirror.body_perm.numpy()
            np.testing.assert_array_equal(body_perm[body_perm], np.arange(len(names)))
            paired = np.array([bool({"l", "r", "left", "right"}.intersection(n.split("_"))) for n in names])
            np.testing.assert_array_equal(body_perm != np.arange(len(names)), paired)
            errors = np.linalg.norm((positions @ reflection) - positions[body_perm], axis=-1)
            assert np.all(errors[paired] < .005)
            assert names[body_perm[names.index("left_tcp_link")]] == "right_tcp_link"
            value = value[..., body_perm]
        elif name == "com":
            value = value * torch.tensor([1, -1, 1])
        torch.testing.assert_close(mirrored[..., section], value)

    state = (torch.randn(7, 3), so3_exp(torch.randn(7, 3)), torch.randn(7, 3),
             torch.randn(7, 3), torch.randn(7, 29), torch.randn(7, 29))
    for actual, expected in zip(mirror.state(mirror.state(state)), state):
        torch.testing.assert_close(actual, expected)
    for action in (rng.normal(size=(16, 29)), rng.normal(size=(16, 29))):
        action_m = mirror.joints(torch.from_numpy(action)).numpy()
        np.testing.assert_allclose(home + scale * action_m, (home + scale * action)[:, perm] * sign)

    def initial_data(z, q, qd, base_vel, flip, orientation=None):
        d = mj.MjData(model)
        d.qpos[:] = model.key_qpos[0]
        d.qpos[2] += z
        if orientation is not None:
            rotation = reflection @ orientation @ reflection if flip else orientation
            mj.mju_mat2Quat(d.qpos[3:7], rotation.ravel())
        d.qpos[7:] = q[perm] * sign if flip else q
        if flip:
            d.qvel[:] = np.r_[base_vel[:3] @ reflection, -base_vel[3:] @ reflection, qd[perm] * sign]
        else:
            d.qvel[:] = np.r_[base_vel, qd]
        mj.mj_forward(model, d)
        return d

    # Sample angles feasible in both the original and the reflected robot.
    limits = model.jnt_range[joints]
    reflected_limits = np.sort(limits[perm] * sign[:, None], axis=1)
    lower = np.maximum(limits[:, 0], reflected_limits[:, 0])
    upper = np.minimum(limits[:, 1], reflected_limits[:, 1])

    def sample_pose(radius):
        return rng.uniform(np.maximum(home - radius, lower), np.minimum(home + radius, upper))

    positions_mm, angles_deg = [], []
    for _ in range(64):
        q = sample_pose(.25)
        orientation = so3_exp(torch.tensor(rng.uniform(-.8, .8, 3))).numpy()
        a, b = (initial_data(.4, q, np.zeros(29), np.zeros(6), flip, orientation) for flip in (False, True))
        delta = b.xpos[bodies] - a.xpos[bodies][partners] @ reflection
        positions_mm.append(np.linalg.norm(delta, axis=-1).max() * 1000)
        left = a.xmat[bodies][partners].reshape(-1, 3, 3)
        right = b.xmat[bodies].reshape(-1, 3, 3)
        cosine = (np.sum((reflection @ left @ reflection) * right, axis=(1, 2)) - 1) / 2
        angles_deg.append(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).max())

    result = {
        "joint_map": [[name, robot.joint_names[k], int(s)] for name, k, s in zip(robot.joint_names, perm, sign)],
        "joint_axis_max_deg": axis_error,
        "xi_fields": list(layout.slices),
        "fk_max_mm": max(positions_mm),
        "fk_max_deg": max(angles_deg),
    }
    if "body_mass_scale" in layout.slices:
        result["body_mass_mirror"] = dict(zip(robot.mass_body_names, (robot.mass_body_names[i] for i in mirror.body_perm)))
    assert max(positions_mm) < 5 and max(angles_deg) < 1
    for name, z in (("flight", .6), ("flat_contact", 0)):
        roots, rms, contacts = [], [], 0
        for _ in range(16):
            q = sample_pose(.015)
            qd, vel = rng.uniform(-.1, .1, 29), rng.uniform(-.04, .04, 6)
            a, b = (initial_data(z, q, qd, vel, flip) for flip in (False, True))
            for _ in range(20):
                target = home + scale * rng.uniform(-.4, .4, 29)
                a.ctrl[actuators], b.ctrl[actuators] = target, target[perm] * sign
                mj.mj_step(model, a)
                mj.mj_step(model, b)
                contacts += a.ncon + b.ncon
                roots.append(1000 * np.linalg.norm(b.qpos[:3] - a.qpos[:3] @ reflection))
                rms.append(np.sqrt(np.mean((b.qpos[7:] - a.qpos[7:][perm] * sign) ** 2)))
        result[name] = {"max_root_mm": max(roots), "max_joint_rms_rad": max(rms), "contacts": contacts}
        assert max(roots) < 5 and max(rms) < .05
    assert result["flat_contact"]["contacts"] > 0 and result["flight"]["contacts"] == 0
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(result | {"joint_map": "see JSON"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
